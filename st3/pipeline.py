"""End-to-end Pro-Grade SemEval-2027 Task 12 (ArtEmotion-28) — Subtask 3 (ST3) Pipeline.

100% Pure-Pixel Multi-Backbone Vision (CLIP ViT-B/32 + SigLIP ViT-B/16 + SigLIP-2 Base +
DINOv2-Base CLS+Patch + optional CLIP ViT-L/14 + zero-shot probes + color/HSV/texture)
with 8-Emotion Multi-Task Supervision, Cross-Cultural Covariance Wiener Smoothing,
Differentiable Cultural-Contrast Neural Net, Poly-Cosine RKHS Kernel, CatBoost & LightGBM.

Usage:
  python -m st3.pipeline --phase dev
  python -m st3.pipeline --phase test
"""
from __future__ import annotations

import argparse
import json
import time
import zipfile
import numpy as np
import pandas as pd

from st3.data import (
    LANGUAGE_REGIONS,
    MIN_EVAL_ANNOTATORS,
    RESULTS_DIR,
    load_st3_auxiliary_train_targets,
    load_st3_phase_input,
    load_st3_tables,
    make_painting_folds,
)
from st3.metrics import evaluate_st3_predictions, painting_bootstrap_st3_ci
from st3.models import (
    CulturalCovarianceWienerSmoother,
    EightEmotionHierarchicalModel,
    HierarchicalDualBackboneLR,
    MultiBackboneCompactSVD,
    MultiBackboneFullNormTransform,
    PolyCosineKernelHierarchicalModel,
    _build_painting_matrices,
    apply_st3_convex_ensemble,
    build_st3_meta_features,
    fit_predict_contrast_multitask_net,
    fit_predict_official_st3_baseline,
    fit_predict_residual_st3_catboost,
    fit_predict_residual_st3_gbdt,
    fit_predict_residual_st3_xgb,
    fit_st3_convex_ensemble,
    load_multi_pure_pixel_bank,
)


def _extract_row_preds_from_matrix(
    df_rows: pd.DataFrame,
    mat: np.ndarray,
    uniq_imgs: list[str],
    l2i: dict[str, int],
) -> tuple[np.ndarray, np.ndarray]:
    u2loc = {im: i for i, im in enumerate(uniq_imgs)}
    p_loc = df_rows["image"].map(u2loc).to_numpy(dtype=np.int64)
    l_loc = df_rows["language"].map(l2i).to_numpy(dtype=np.int64)
    row_p = mat[p_loc, l_loc].astype(np.float32)
    paint_mean = mat.mean(axis=1)[p_loc].astype(np.float32)
    return row_p, paint_mean


def _extract_row_emo8(
    df_rows: pd.DataFrame,
    emo8_mat: np.ndarray,
    uniq_imgs: list[str],
    l2i: dict[str, int],
) -> np.ndarray:
    u2loc = {im: i for i, im in enumerate(uniq_imgs)}
    p_loc = df_rows["image"].map(u2loc).to_numpy(dtype=np.int64)
    l_loc = df_rows["language"].map(l2i).to_numpy(dtype=np.int64)
    return emo8_mat[p_loc, l_loc].astype(np.float32)


def run_st3_pipeline(phase: str = "dev", seed: int = 42) -> dict:
    t0 = time.time()
    out_dir = RESULTS_DIR / phase
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"=== SemEval-2027 ArtEmotion-28 ST3 Pro Pipeline (phase={phase}) ===")
    train_all, val_gold = load_st3_tables()
    emo_counts_df, paint_meta_df = load_st3_auxiliary_train_targets()
    phase_input = load_st3_phase_input(phase)

    if phase == "test":
        fit_df = pd.concat([train_all, val_gold], ignore_index=True)
        eval_dfs = {"phase": phase_input}
    else:
        fit_df = train_all.copy()
        val_aligned = phase_input[["painting", "language", "image", "region", "is_african"]].merge(
            val_gold[["painting", "language", "k", "n", "p_positive", "art_style"]],
            on=["painting", "language"],
            how="left",
        )
        assert not val_aligned["k"].isna().any(), "Mismatch between st3_test.csv (dev) and val gold!"
        eval_dfs = {"val": val_aligned, "phase": phase_input}

    langs = sorted(fit_df["language"].unique().tolist())
    regs = sorted(fit_df["region"].unique().tolist())
    l2i = {l: i for i, l in enumerate(langs)}

    bank = load_multi_pure_pixel_bank(required_images=phase_input["image"].unique().tolist())
    img2idx = bank["img2idx"]
    loaded_bb = [k for k in ("clip_image", "siglip_image", "siglip2_image", "dinov2_cls", "clip_large_image") if k in bank]
    print(f"[1/5] 100% Pure-Pixel Multi-Backbone Bank ready: {len(bank['image_names']):,} images | backbones={loaded_bb}")

    p2f = make_painting_folds(fit_df["painting"].unique().tolist(), n_splits=5, seed=seed)
    folds = fit_df["painting"].map(p2f).to_numpy(dtype=np.int64)
    elig_mask = fit_df["n"].to_numpy() >= MIN_EVAL_ANNOTATORS

    all_keys = (
        "prior_only",
        "official_clip_lr_n5",
        "s1",
        "s1w",
        "s2",
        "s3",
        "s4",
        "s5_catboost",
        "s6_lightgbm",
        "s7_xgboost",
    )
    oof = {k: np.zeros(len(fit_df), dtype=np.float32) for k in all_keys}
    oof_pm = {k: np.zeros(len(fit_df), dtype=np.float32) for k in ("s1", "s1w", "s2", "s3", "s4")}
    oof_emo8 = np.zeros((len(fit_df), 8), dtype=np.float32)

    eval_preds = {en: {k: np.zeros(len(edf), dtype=np.float32) for k in all_keys} for en, edf in eval_dfs.items()}
    eval_pm = {en: {k: np.zeros(len(edf), dtype=np.float32) for k in ("s1", "s1w", "s2", "s3", "s4")} for en, edf in eval_dfs.items()}
    eval_emo8 = {en: np.zeros((len(edf), 8), dtype=np.float32) for en, edf in eval_dfs.items()}

    # --- Stage 1: 5-Fold Painting-Disjoint CV for S1, S1_wiener, S2 (8-Emo), S3 (Contrast Net), S4 (RKHS Kernel) ---
    t_cv = time.time()
    for f in range(5):
        m_tr, m_va = folds != f, folds == f
        tr_sub = fit_df.iloc[np.where(m_tr)[0]].reset_index(drop=True)
        va_sub = fit_df.iloc[np.where(m_va)[0]].reset_index(drop=True)

        lp_map = ((tr_sub.groupby("language")["k"].sum() + 1.0) / (tr_sub.groupby("language")["n"].sum() + 2.0)).to_dict()
        oof["prior_only"][m_va] = va_sub["language"].map(lp_map).fillna(0.69).to_numpy(dtype=np.float32)
        oof["official_clip_lr_n5"][m_va] = fit_predict_official_st3_baseline(tr_sub, va_sub, bank, langs, C=0.3)

        tr_pack = _build_painting_matrices(tr_sub, langs, regs, img2idx, emo_counts_df, paint_meta_df)
        va_imgs = sorted(va_sub["image"].unique().tolist())
        va_bidx = np.array([img2idx[im] for im in va_imgs], dtype=np.int64)

        full_tf = MultiBackboneFullNormTransform()
        X_tr = full_tf.fit_transform(bank, tr_pack["bank_idx"])
        X_va = full_tf.transform(bank, va_bidx)

        # S1: Full Multi-Backbone 3-Level Hierarchical Binomial LR (+ sub5 bias correction!) + Wiener Smoothing
        s1 = HierarchicalDualBackboneLR(reg_g=0.18, reg_r=0.09, reg_l=0.05, sub5_weight=0.80, use_sub5_offset=True, seed=seed + f).fit(
            X_tr, tr_pack["k_mat"], tr_pack["n_mat"], tr_pack["l_to_r"], len(regs)
        )
        wiener = CulturalCovarianceWienerSmoother(gamma=0.22).fit(tr_pack["k_mat"], tr_pack["n_mat"], tr_pack["l_to_r"])
        mat_s1_va = s1.predict_matrix(X_va)
        mat_s1w_va = wiener.smooth_probs(mat_s1_va)
        oof["s1"][m_va], oof_pm["s1"][m_va] = _extract_row_preds_from_matrix(va_sub, mat_s1_va, va_imgs, l2i)
        oof["s1w"][m_va], oof_pm["s1w"][m_va] = _extract_row_preds_from_matrix(va_sub, mat_s1w_va, va_imgs, l2i)

        # S2: 8-Emotion Multi-Task 3-Level Hierarchical Model (224 emotion heads!)
        s2 = EightEmotionHierarchicalModel(reg_g=0.06, reg_r=0.04, reg_l=0.075, seed=seed + f).fit(
            X_tr, tr_pack["emo8_mat"], tr_pack["l_to_r"], len(regs)
        )
        emo8_va, mat_s2_va = s2.predict_emo8_and_pos(X_va)
        oof["s2"][m_va], oof_pm["s2"][m_va] = _extract_row_preds_from_matrix(va_sub, mat_s2_va, va_imgs, l2i)
        oof_emo8[m_va] = _extract_row_emo8(va_sub, emo8_va, va_imgs, l2i)

        # S3: Full-Dim Multi-Task Contrast + 8-Emo + Aux Style/Genre Neural Net (3 seeds)
        [mat_s3_va] = fit_predict_contrast_multitask_net(
            X_tr, tr_pack["k_mat"], tr_pack["n_mat"], tr_pack["emo8_mat"],
            tr_pack["style_ids"], tr_pack["genre_ids"], tr_pack["n_styles"], tr_pack["n_genres"],
            [X_va], lambda_contrast=0.38, seeds=(seed + f, seed + f + 100, seed + f + 200),
        )
        oof["s3"][m_va], oof_pm["s3"][m_va] = _extract_row_preds_from_matrix(va_sub, mat_s3_va, va_imgs, l2i)

        # S4: Non-Linear Degree-3 Multi-Backbone Poly-Cosine RKHS Kernel
        s4 = PolyCosineKernelHierarchicalModel(degree=3.0, n_basis=360, seed=seed + f).fit(
            bank, tr_pack["bank_idx"], tr_pack["k_mat"], tr_pack["n_mat"], tr_pack["l_to_r"], len(regs)
        )
        mat_s4_va = s4.predict_matrix(bank, va_bidx)
        oof["s4"][m_va], oof_pm["s4"][m_va] = _extract_row_preds_from_matrix(va_sub, mat_s4_va, va_imgs, l2i)

        print(f"  Fold {f+1}/5 (S1+S1w+S2_emo8+S3_net+S4_rkhs) complete ({time.time()-t_cv:.1f}s)", flush=True)

    # --- Full-Train Fit for S1..S4 ---
    t_full = time.time()
    lp_full = ((fit_df.groupby("language")["k"].sum() + 1.0) / (fit_df.groupby("language")["n"].sum() + 2.0)).to_dict()
    full_pack = _build_painting_matrices(fit_df, langs, regs, img2idx, emo_counts_df, paint_meta_df)

    full_tf_all = MultiBackboneFullNormTransform()
    X_tr_all = full_tf_all.fit_transform(bank, full_pack["bank_idx"])

    s1_full = HierarchicalDualBackboneLR(reg_g=0.18, reg_r=0.09, reg_l=0.05, sub5_weight=0.80, use_sub5_offset=True, seed=seed).fit(
        X_tr_all, full_pack["k_mat"], full_pack["n_mat"], full_pack["l_to_r"], len(regs)
    )
    wiener_full = CulturalCovarianceWienerSmoother(gamma=0.22).fit(full_pack["k_mat"], full_pack["n_mat"], full_pack["l_to_r"])
    s2_full = EightEmotionHierarchicalModel(reg_g=0.06, reg_r=0.04, reg_l=0.075, seed=seed).fit(
        X_tr_all, full_pack["emo8_mat"], full_pack["l_to_r"], len(regs)
    )
    s4_full = PolyCosineKernelHierarchicalModel(degree=3.0, n_basis=360, seed=seed).fit(
        bank, full_pack["bank_idx"], full_pack["k_mat"], full_pack["n_mat"], full_pack["l_to_r"], len(regs)
    )

    eval_names = list(eval_dfs.keys())
    eval_uimgs = {en: sorted(edf["image"].unique().tolist()) for en, edf in eval_dfs.items()}
    eval_bidxs = {en: np.array([img2idx[im] for im in eval_uimgs[en]], dtype=np.int64) for en in eval_names}
    eval_Xs = [full_tf_all.transform(bank, eval_bidxs[en]) for en in eval_names]

    s3_eval_mats = fit_predict_contrast_multitask_net(
        X_tr_all, full_pack["k_mat"], full_pack["n_mat"], full_pack["emo8_mat"],
        full_pack["style_ids"], full_pack["genre_ids"], full_pack["n_styles"], full_pack["n_genres"],
        eval_Xs, lambda_contrast=0.38, seeds=(seed, seed + 101, seed + 202, seed + 303, seed + 404),
    )

    for en, Xe, mat_s3_e in zip(eval_names, eval_Xs, s3_eval_mats):
        edf = eval_dfs[en]
        eval_preds[en]["prior_only"] = edf["language"].map(lp_full).fillna(0.69).to_numpy(dtype=np.float32)
        eval_preds[en]["official_clip_lr_n5"] = fit_predict_official_st3_baseline(fit_df, edf, bank, langs, C=0.3)

        mat_s1_e = s1_full.predict_matrix(Xe)
        mat_s1w_e = wiener_full.smooth_probs(mat_s1_e)
        emo8_e, mat_s2_e = s2_full.predict_emo8_and_pos(Xe)
        mat_s4_e = s4_full.predict_matrix(bank, eval_bidxs[en])

        eval_preds[en]["s1"], eval_pm[en]["s1"] = _extract_row_preds_from_matrix(edf, mat_s1_e, eval_uimgs[en], l2i)
        eval_preds[en]["s1w"], eval_pm[en]["s1w"] = _extract_row_preds_from_matrix(edf, mat_s1w_e, eval_uimgs[en], l2i)
        eval_preds[en]["s2"], eval_pm[en]["s2"] = _extract_row_preds_from_matrix(edf, mat_s2_e, eval_uimgs[en], l2i)
        eval_preds[en]["s3"], eval_pm[en]["s3"] = _extract_row_preds_from_matrix(edf, mat_s3_e, eval_uimgs[en], l2i)
        eval_preds[en]["s4"], eval_pm[en]["s4"] = _extract_row_preds_from_matrix(edf, mat_s4_e, eval_uimgs[en], l2i)
        eval_emo8[en] = _extract_row_emo8(edf, emo8_e, eval_uimgs[en], l2i)

    # --- Stage 2: Leak-Free Out-of-Fold Residual CatBoost (S5), LightGBM (S6) & XGBoost (S7) ---
    p_anc_oof = 0.28 * oof["s1"] + 0.14 * oof["s1w"] + 0.22 * oof["s2"] + 0.18 * oof["s3"] + 0.18 * oof["s4"]
    p_anc_eval = [
        0.28 * eval_preds[en]["s1"] + 0.14 * eval_preds[en]["s1w"] + 0.22 * eval_preds[en]["s2"]
        + 0.18 * eval_preds[en]["s3"] + 0.18 * eval_preds[en]["s4"]
        for en in eval_names
    ]
    s5_eval_acc = [np.zeros(len(eval_dfs[en]), dtype=np.float32) for en in eval_names]
    s6_eval_acc = [np.zeros(len(eval_dfs[en]), dtype=np.float32) for en in eval_names]
    s7_eval_acc = [np.zeros(len(eval_dfs[en]), dtype=np.float32) for en in eval_names]

    for f in range(5):
        m_tr, m_va = folds != f, folds == f
        tr_sub = fit_df.iloc[np.where(m_tr)[0]].reset_index(drop=True)
        va_sub = fit_df.iloc[np.where(m_va)[0]].reset_index(drop=True)

        tr_bidx_f = np.array([img2idx[im] for im in sorted(tr_sub["image"].unique().tolist())], dtype=np.int64)
        svd_f = MultiBackboneCompactSVD(n_per_backbone=20, seed=seed + f).fit(bank, tr_bidx_f)

        X_tr_m = build_st3_meta_features(
            tr_sub, bank, svd_f,
            {k: oof[k][m_tr] for k in ("s1", "s1w", "s2", "s3", "s4")},
            {k: oof_pm[k][m_tr] for k in ("s1", "s1w", "s2", "s3", "s4")},
            oof_emo8[m_tr], langs, regs,
        )
        X_va_m = build_st3_meta_features(
            va_sub, bank, svd_f,
            {k: oof[k][m_va] for k in ("s1", "s1w", "s2", "s3", "s4")},
            {k: oof_pm[k][m_va] for k in ("s1", "s1w", "s2", "s3", "s4")},
            oof_emo8[m_va], langs, regs,
        )
        X_ev_m = [
            build_st3_meta_features(
                eval_dfs[en], bank, svd_f,
                {k: eval_preds[en][k] for k in ("s1", "s1w", "s2", "s3", "s4")},
                {k: eval_pm[en][k] for k in ("s1", "s1w", "s2", "s3", "s4")},
                eval_emo8[en], langs, regs,
            )
            for en in eval_names
        ]

        out_cb = fit_predict_residual_st3_catboost(
            X_tr_m, p_anc_oof[m_tr], tr_sub["k"].to_numpy(), tr_sub["n"].to_numpy(), tr_sub["painting"].to_numpy(),
            [X_va_m] + X_ev_m, [p_anc_oof[m_va]] + p_anc_eval, seed=seed + f,
        )
        out_lgb = fit_predict_residual_st3_gbdt(
            X_tr_m, p_anc_oof[m_tr], tr_sub["k"].to_numpy(), tr_sub["n"].to_numpy(), tr_sub["painting"].to_numpy(),
            [X_va_m] + X_ev_m, [p_anc_oof[m_va]] + p_anc_eval, seed=seed + f,
        )
        out_xgb = fit_predict_residual_st3_xgb(
            X_tr_m, p_anc_oof[m_tr], tr_sub["k"].to_numpy(), tr_sub["n"].to_numpy(), tr_sub["painting"].to_numpy(),
            [X_va_m] + X_ev_m, [p_anc_oof[m_va]] + p_anc_eval, seed=seed + f,
        )
        oof["s5_catboost"][m_va] = out_cb[0]
        oof["s6_lightgbm"][m_va] = out_lgb[0]
        oof["s7_xgboost"][m_va] = out_xgb[0]
        for i_e in range(len(eval_names)):
            s5_eval_acc[i_e] += out_cb[1 + i_e] / 5.0
            s6_eval_acc[i_e] += out_lgb[1 + i_e] / 5.0
            s7_eval_acc[i_e] += out_xgb[1 + i_e] / 5.0

    for en, pcb, plgb, pxgb in zip(eval_names, s5_eval_acc, s6_eval_acc, s7_eval_acc):
        eval_preds[en]["s5_catboost"] = pcb
        eval_preds[en]["s6_lightgbm"] = plgb
        eval_preds[en]["s7_xgboost"] = pxgb

    # --- Stage 3: Strict Painting-Disjoint Nested-CV Ranking-Aligned Convex Ensemble ---
    fit_elig = fit_df.iloc[np.where(elig_mask)[0]].reset_index(drop=True)
    model_keys = ["s1", "s1w", "s2", "s3", "s4", "s5_catboost", "s6_lightgbm", "s7_xgboost"]

    w_ens, t_ens = fit_st3_convex_ensemble(
        [oof[k][elig_mask] for k in model_keys], fit_elig, alpha_logloss=0.18, diversity_reg=0.015
    )
    print(f"[2/5] 5F-CV complete in {time.time()-t_cv:.1f}s | Learned Ensemble weights: "
          f"{dict(zip(model_keys, np.round(w_ens, 3).tolist()))}, T={t_ens:.3f}")

    oof_nested_elig = np.zeros(len(fit_elig), dtype=np.float32)
    elig_folds = folds[elig_mask]
    for f in range(5):
        mt, mv = elig_folds != f, elig_folds == f
        wf, tf = fit_st3_convex_ensemble(
            [oof[k][elig_mask][mt] for k in model_keys], fit_elig.iloc[np.where(mt)[0]], alpha_logloss=0.18, diversity_reg=0.015
        )
        oof_nested_elig[mv] = apply_st3_convex_ensemble([oof[k][elig_mask][mv] for k in model_keys], wf, tf)

    cv_rows = []
    for name, arr in [
        ("00_predict_0.5", np.full(len(fit_elig), 0.5)),
        ("01_target_prior_only", oof["prior_only"][elig_mask]),
        ("02_official_baseline_clip_lr_n5", oof["official_clip_lr_n5"][elig_mask]),
        ("03_s1_hier_multibackbone_lr", oof["s1"][elig_mask]),
        ("04_s1w_sigma_wiener_smoothed", oof["s1w"][elig_mask]),
        ("05_s2_8emotion_multitask_hier", oof["s2"][elig_mask]),
        ("06_s3_contrast_multitask_net", oof["s3"][elig_mask]),
        ("07_s4_poly_cosine_rkhs_kernel", oof["s4"][elig_mask]),
        ("08_s5_residual_catboost", oof["s5_catboost"][elig_mask]),
        ("09_s6_residual_lightgbm", oof["s6_lightgbm"][elig_mask]),
        ("09b_s7_residual_xgboost", oof["s7_xgboost"][elig_mask]),
        ("10_FINAL_ENSEMBLE_OOF_NESTED", oof_nested_elig),
    ]:
        ev = evaluate_st3_predictions(fit_elig, arr)
        cv_rows.append({
            "system": name,
            "cv_cultural_contrast": round(ev["cultural_contrast"], 4),
            "cv_african_contrast": round(ev["african_contrast"], 4),
            "cv_official_log_loss": round(ev["official_log_loss"], 4),
            "cv_all_lang_log_loss": round(ev["all_lang_log_loss"], 4),
        })
    cv_df = pd.DataFrame(cv_rows)
    cv_df.to_csv(out_dir / "cv_summary.csv", index=False)
    print("\n=== 5-FOLD PAINTING-DISJOINT CV SUMMARY (1,572 PAINTINGS, n>=5 ELIGIBLE) ===")
    print(cv_df.to_string(index=False))

    final_eval = {
        en: apply_st3_convex_ensemble([eval_preds[en][k] for k in model_keys], w_ens, t_ens)
        for en in eval_names
    }
    print(f"[3/5] Full-train fit & leak-free stacking done in {time.time()-t_full:.1f}s")

    sub_df = pd.DataFrame({
        "painting": phase_input["painting"],
        "language": phase_input["language"],
        "p_positive": np.round(final_eval["phase"], 6),
    })
    pred_csv = out_dir / "predictions.csv"
    sub_df.to_csv(pred_csv, index=False)

    zip_path = RESULTS_DIR / f"st3_{phase}_submission.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(pred_csv, arcname="predictions.csv")
    print(f"[4/5] Wrote Codabench archive: {zip_path} ({zip_path.stat().st_size / 1024:.1f} KB)")

    summary: dict = {
        "phase": phase,
        "backbones": loaded_bb,
        "elapsed_seconds": round(time.time() - t0, 2),
        "ensemble_weights": {k: round(float(w), 4) for k, w in zip(model_keys, w_ens)},
        "ensemble_temp": round(float(t_ens), 4),
    }

    if phase == "dev":
        val_aligned = eval_dfs["val"]
        dev_rows = []
        for sname, arr in [
            ("00_predict_0.5", np.full(len(val_aligned), 0.5)),
            ("01_target_prior_only", eval_preds["val"]["prior_only"]),
            ("02_official_baseline_clip_lr_n5", eval_preds["val"]["official_clip_lr_n5"]),
            ("03_s1_hier_multibackbone_lr", eval_preds["val"]["s1"]),
            ("04_s1w_sigma_wiener_smoothed", eval_preds["val"]["s1w"]),
            ("05_s2_8emotion_multitask_hier", eval_preds["val"]["s2"]),
            ("06_s3_contrast_multitask_net", eval_preds["val"]["s3"]),
            ("07_s4_poly_cosine_rkhs_kernel", eval_preds["val"]["s4"]),
            ("08_s5_residual_catboost", eval_preds["val"]["s5_catboost"]),
            ("09_s6_residual_lightgbm", eval_preds["val"]["s6_lightgbm"]),
            ("09b_s7_residual_xgboost", eval_preds["val"]["s7_xgboost"]),
            ("10_FINAL_ST3_ENSEMBLE", final_eval["val"]),
        ]:
            ev = evaluate_st3_predictions(val_aligned, arr)
            dev_rows.append({
                "system": sname,
                "cultural_contrast": round(ev["cultural_contrast"], 4),
                "african_contrast": round(ev["african_contrast"], 4),
                "official_log_loss": round(ev["official_log_loss"], 4),
                "all_lang_log_loss": round(ev["all_lang_log_loss"], 4),
                "flat_log_loss": round(ev["flat_log_loss"], 4),
                "african_log_loss": round(ev["african_log_loss"], 4),
            })
        dev_bench = pd.DataFrame(dev_rows)
        dev_bench.to_csv(out_dir / "heldout_dev_benchmark.csv", index=False)

        ev_base = evaluate_st3_predictions(val_aligned, eval_preds["val"]["official_clip_lr_n5"])
        ev_ours = evaluate_st3_predictions(val_aligned, final_eval["val"])
        boot_ci = painting_bootstrap_st3_ci(val_aligned, eval_preds["val"]["official_clip_lr_n5"], final_eval["val"], n_boot=2000, seed=seed)

        pl = ev_ours["per_language"].merge(
            ev_base["per_language"][["language", "log_loss", "across_painting_r"]],
            on="language",
            suffixes=("", "_base"),
        )
        pl["region"] = pl["language"].map(LANGUAGE_REGIONS)
        pl["ll_gain_bits"] = pl["log_loss_base"] - pl["log_loss"]
        pl["r_gain"] = pl["across_painting_r"] - pl["across_painting_r_base"]
        pl = pl.sort_values("ll_gain_bits", ascending=False).reset_index(drop=True)
        pl.to_csv(out_dir / "heldout_dev_per_language.csv", index=False)

        pp = ev_ours["per_painting"].merge(ev_base["per_painting"], on=["painting", "n_langs"], suffixes=("_ours", "_base"))
        pp["contrast_gain"] = pp["contrast_r_ours"] - pp["contrast_r_base"]
        pp = pp.sort_values("contrast_gain", ascending=False).reset_index(drop=True)
        pp.to_csv(out_dir / "heldout_dev_per_painting_contrast.csv", index=False)

        det = val_aligned.copy()
        det["baseline_p"] = eval_preds["val"]["official_clip_lr_n5"]
        det["pred_p"] = final_eval["val"]
        det.to_csv(out_dir / "val_predictions_detailed.csv", index=False)

        n_p_win = int((pp["contrast_gain"] > 0).sum())
        n_l_win = int((pl["ll_gain_bits"] > 0).sum())
        summary["dev_metrics"] = {
            "baseline_contrast": round(ev_base["cultural_contrast"], 4),
            "our_contrast": round(ev_ours["cultural_contrast"], 4),
            "contrast_gain": round(ev_ours["cultural_contrast"] - ev_base["cultural_contrast"], 4),
            "baseline_official_log_loss": round(ev_base["official_log_loss"], 4),
            "our_official_log_loss": round(ev_ours["official_log_loss"], 4),
            "log_loss_gain_bits": round(ev_base["official_log_loss"] - ev_ours["official_log_loss"], 4),
            "african_contrast_base": round(ev_base["african_contrast"], 4),
            "african_contrast_ours": round(ev_ours["african_contrast"], 4),
            "african_log_loss_base": round(ev_base["african_log_loss"], 4),
            "african_log_loss_ours": round(ev_ours["african_log_loss"], 4),
            "paintings_improved_contrast": f"{n_p_win} / {len(pp)}",
            "languages_improved_logloss": f"{n_l_win} / {len(pl)}",
            "bootstrap_95_ci": boot_ci,
        }

        print("\n=== HELD-OUT DEV SUMMARY (OFFICIAL ST3 METRICS: CONTRAST ↑ & LOG-LOSS ↓) ===")
        print(dev_bench.to_string(index=False))
        print(f"\n  Cultural Contrast Gain: {ev_base['cultural_contrast']:.4f} -> {ev_ours['cultural_contrast']:.4f} "
              f"({ev_ours['cultural_contrast']-ev_base['cultural_contrast']:+.4f}) | "
              f"95% CI: [{boot_ci['contrast_ci_low_95']:+.4f}, {boot_ci['contrast_ci_high_95']:+.4f}] (P>0={boot_ci['contrast_prob_positive']:.3f})")
        print(f"  Official Log-Loss Gain: {ev_base['official_log_loss']:.4f} -> {ev_ours['official_log_loss']:.4f} "
              f"({ev_base['official_log_loss']-ev_ours['official_log_loss']:+.4f} bits) | "
              f"Languages improved: {n_l_win} / {len(pl)} | Paintings improved contrast: {n_p_win} / {len(pp)}")

    (out_dir / "st3_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[5/5] Completed ST3 Pro pipeline in {time.time()-t0:.1f}s. Artifacts saved to {out_dir}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="SemEval-2027 ArtEmotion-28 ST3 Pro Pipeline")
    parser.add_argument("--phase", default="dev", choices=["dev", "test"])
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    run_st3_pipeline(phase=args.phase, seed=args.seed)


if __name__ == "__main__":
    main()
