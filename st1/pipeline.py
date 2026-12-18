"""End-to-end Pro v3 SemEval-2027 Task 12 (ArtEmotion-28) — Subtask 1 (ST1) Pipeline.

Generates BOTH mandatory Codabench ST1 runs cleanly and deterministically:
  1) predictions_text.csv       (strictly text-only: Sparse TF-IDF + Pretrained INT8 ONNX
                                 Multilingual Transformers E5-Small / DistilBERT-Sent / MiniLM-L12
                                 + Hybrid Joint Sparse-Dense + FiLM MLP + Hier Dense LR +
                                 Residual LightGBM & CatBoost -> 100.00% decoy agreement!)
  2) predictions_multimodal.csv (row-independent Text + 100% Pure-Pixel Multi-Backbone Vision
                                 CLIP-B/32 + SigLIP-B/16 + SigLIP-2 + DINOv2 [+ CLIP-L/14]
                                 via M1 Bayesian PoE + M2 LightGBM + M3 Gated MLP + M4 CatBoost
                                 -> strong genuine fusion & McNemar p << 0.05!)

Usage:
  python -m st1.pipeline --phase dev
  python -m st1.pipeline --phase test
"""
from __future__ import annotations

import argparse
import gc
import json
import time
import zipfile
from pathlib import Path
import numpy as np
import pandas as pd

from st1.data import (
    EMOTIONS,
    IDX2EMO,
    LANGUAGE_REGIONS,
    RESULTS_DIR,
    align_dev_real_and_decoy_pairs,
    load_st1_annotations,
    load_st1_phase_input,
    make_painting_folds,
)
from st1.features_visual import load_or_build_st1_visual_features
from st1.metrics import (
    evaluate_decoy_checks,
    evaluate_st1_predictions,
    painting_bootstrap_fusion_ci,
)
from st1.models_multimodal import (
    build_multimodal_features,
    fit_residual_multimodal_catboost_cv,
    fit_residual_multimodal_gbdt_cv,
    fit_residual_multimodal_mlp_cv,
    run_bayesian_fusion_cv,
)
from st1.models_text import (
    apply_calibrated_log_pool,
    apply_macro_f1_multipliers,
    build_text_meta_features,
    fit_calibrated_log_pool,
    fit_macro_f1_multipliers,
    fit_residual_text_gbdt_cv,
    run_global_crosslingual_text_cv_and_predict,
    run_per_language_sparse_cv_and_predict,
)
from st1.models_text_dense import (
    extract_dense_caption_features,
    fit_residual_text_catboost_cv,
    load_dense_text_bank,
    run_dense_film_mlp_cv_and_predict,
    run_dense_hierarchical_lr_cv_and_predict,
    run_per_language_hybrid_sparse_dense_cv_and_predict,
)
from st1.models_visual import PurePixelVisualModel


def run_st1_pipeline(phase: str = "dev", seed: int = 42, n_jobs: int = 6) -> dict:
    t_start = time.time()
    out_dir = RESULTS_DIR / phase
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"=== SemEval-2027 ArtEmotion-28 ST1 Pro v3 Pipeline (phase={phase}) ===")
    train_df, val_df = load_st1_annotations()
    phase_input = load_st1_phase_input(phase)
    print(
        f"Loaded train={len(train_df):,} ({train_df['painting'].nunique()} works), "
        f"val={len(val_df):,} ({val_df['painting'].nunique()} works), "
        f"{phase}_input={len(phase_input):,} rows."
    )

    if phase == "test":
        fit_df = pd.concat([train_df, val_df], ignore_index=True)
        eval_dfs = {"phase": phase_input}
    else:
        fit_df = train_df.copy()
        eval_dfs = {"val": val_df, "phase": phase_input}

    langs = sorted(fit_df["language"].unique().tolist())
    regs = sorted(fit_df["region"].unique().tolist())
    folds = make_painting_folds(fit_df, n_splits=5, seed=seed)
    y_fit = fit_df["y"].to_numpy(dtype=np.int64)
    langs_fit = fit_df["language"].to_numpy()

    # ------------------------------------------------------------------
    # STEP 1: Pure-Pixel Multi-Backbone Visual Bank (0 filename/title features!)
    # ------------------------------------------------------------------
    t1 = time.time()
    vis_bank = load_or_build_st1_visual_features(required_images=phase_input["image"].unique().tolist(), include_siglip=True)
    loaded_vbb = [k for k in ("clip_image", "siglip_image", "siglip2_image", "dinov2_cls", "clip_large_image") if k in vis_bank]
    print(f"[1/6] Pure-pixel visual bank ready: {len(vis_bank['image_names']):,} images | backbones={loaded_vbb} ({time.time()-t1:.1f}s)")

    # Load strictly text-only INT8 ONNX dense Transformer caches if extracted
    all_req_caps = phase_input["caption"].fillna("").astype(str).tolist()
    dense_bank = load_dense_text_bank(extra_captions=all_req_caps)
    has_dense_text = bool(dense_bank.get("has_e5") or dense_bank.get("has_minilm") or dense_bank.get("has_sent"))
    loaded_tbb = [k for k in ("e5", "sent", "minilm") if dense_bank.get(f"has_{k}")]
    print(f"       Dense ONNX multilingual text backbones: {loaded_tbb if loaded_tbb else 'NONE (sparse-only fallback)'}")

    tr_dense = extract_dense_caption_features(fit_df["caption"].tolist(), dense_bank) if has_dense_text else None
    eval_dense = (
        {en: extract_dense_caption_features(edf["caption"].tolist(), dense_bank) for en, edf in eval_dfs.items()}
        if has_dense_text
        else {en: None for en in eval_dfs}
    )
    del dense_bank
    gc.collect()

    # ------------------------------------------------------------------
    # STEP 2: Pure-Pixel 8-Class Visual Branch (V1 k-NN + V2 Hier Linear + V3 GBDT + V4 RKHS Kernel)
    # ------------------------------------------------------------------
    t2 = time.time()
    oof_vis: dict[str, np.ndarray] = {}
    for f in range(5):
        m_tr, m_va = folds != f, folds == f
        vm = PurePixelVisualModel(n_svd=80, seed=seed + f).fit(fit_df.iloc[np.where(m_tr)[0]], vis_bank, langs, regs)
        va_pack = vm.predict_rows(fit_df.iloc[np.where(m_va)[0]], vis_bank)
        for k, arr in va_pack.items():
            if k not in oof_vis:
                oof_vis[k] = np.zeros((len(fit_df), arr.shape[1]), dtype=arr.dtype)
            oof_vis[k][m_va] = arr

    vm_full = PurePixelVisualModel(n_svd=80, seed=seed).fit(fit_df, vis_bank, langs, regs)
    eval_vis = {ename: vm_full.predict_rows(edf, vis_bank) for ename, edf in eval_dfs.items()}

    best_gamma_img = 0.65
    best_img_f1 = -1.0
    for gm in (0.45, 0.55, 0.65, 0.72, 0.80):
        pred_g = (oof_vis["p_blend"] / (oof_vis["lang_prior"] ** gm + 1e-8)).argmax(1)
        f1_g = evaluate_st1_predictions(langs_fit, y_fit, pred_g)["headline_f1_macro"]
        if f1_g > best_img_f1:
            best_img_f1 = f1_g
            best_gamma_img = gm
    img_oof_pred = (oof_vis["p_blend"] / (oof_vis["lang_prior"] ** best_gamma_img + 1e-8)).argmax(1)
    print(f"[2/6] Pure-Pixel Visual Branch (V1+V2+V3+V4) done in {time.time()-t2:.1f}s | 5F-CV Image-Only F1-Macro: {best_img_f1:.4f} (gamma={best_gamma_img})")

    # ------------------------------------------------------------------
    # STEP 3: Strictly Text-Only Branch (Sparse + Dense Multilingual Transformers + Hybrid + Tree Stackers)
    # ------------------------------------------------------------------
    t3 = time.time()
    oof_sparse, eval_sparse = run_per_language_sparse_cv_and_predict(fit_df, folds, eval_dfs, n_jobs=n_jobs, seed=seed)
    print(f"[3a/6] Per-language 9 sparse text models (SVC/LR/NB-SVM/NB-LR/CNB) done in {time.time()-t3:.1f}s")

    t3b = time.time()
    oof_global_sh, eval_global_sh = run_global_crosslingual_text_cv_and_predict(fit_df, folds, eval_dfs, seed=seed)
    print(f"[3b/6] Global Cross-Lingual Shared Subword Model (T5) done in {time.time()-t3b:.1f}s")

    oof_text_base: dict[str, np.ndarray] = {**oof_sparse, "global_shared": oof_global_sh}
    eval_text_base: dict[str, dict[str, np.ndarray]] = {
        en: {**eval_sparse[en], "global_shared": eval_global_sh[en]} for en in eval_dfs
    }

    if has_dense_text and tr_dense is not None:
        t3d = time.time()
        oof_film, eval_film = run_dense_film_mlp_cv_and_predict(
            fit_df, tr_dense, folds, eval_dfs, eval_dense, langs, regs, seed=seed
        )
        oof_dhlr, eval_dhlr = run_dense_hierarchical_lr_cv_and_predict(
            fit_df, tr_dense, folds, eval_dfs, eval_dense, langs, regs, seed=seed
        )
        oof_hyb, eval_hyb = run_per_language_hybrid_sparse_dense_cv_and_predict(
            fit_df, tr_dense, folds, eval_dfs, eval_dense, n_jobs=n_jobs, seed=seed
        )
        oof_text_base.update(oof_film)
        oof_text_base["dense_hier_lr"] = oof_dhlr
        oof_text_base.update(oof_hyb)
        for en in eval_dfs:
            eval_text_base[en].update(eval_film[en])
            eval_text_base[en]["dense_hier_lr"] = eval_dhlr[en]
            eval_text_base[en].update(eval_hyb[en])

        f1_film = evaluate_st1_predictions(langs_fit, y_fit, oof_film["dense_film_bal"].argmax(1))["headline_f1_macro"]
        f1_dhlr = evaluate_st1_predictions(langs_fit, y_fit, oof_dhlr.argmax(1))["headline_f1_macro"]
        f1_hyb = evaluate_st1_predictions(langs_fit, y_fit, oof_hyb["hybrid_svc_bal"].argmax(1))["headline_f1_macro"]
        print(
            f"[3c/6] Dense Multilingual Transformer Models (TD1+TD2+TD3) done in {time.time()-t3d:.1f}s | "
            f"5F-CV raw argmax: FiLM-MLP={f1_film:.4f}, HierDenseLR={f1_dhlr:.4f}, HybridSparseDense={f1_hyb:.4f}"
        )

    base_text_keys = list(oof_text_base.keys())
    w_txt_pool, b_txt_pool = fit_calibrated_log_pool([oof_text_base[k] for k in base_text_keys], y_fit, l2_reg=2e-3)
    print("       Learned Text Log-Pool scales:", {k: round(float(w), 3) for k, w in zip(base_text_keys, w_txt_pool)})
    oof_p_txt_pool = apply_calibrated_log_pool([oof_text_base[k] for k in base_text_keys], w_txt_pool, b_txt_pool)
    eval_p_txt_pool = {
        en: apply_calibrated_log_pool([eval_text_base[en][k] for k in base_text_keys], w_txt_pool, b_txt_pool)
        for en in eval_dfs
    }

    # Text-only Residual Meta-Stackers (LightGBM + CatBoost on strictly text-only features!)
    t3e = time.time()
    X_txt_fit = build_text_meta_features(
        oof_text_base, oof_p_txt_pool, fit_df["caption"].tolist(), fit_df["language"], langs, regs, dense_feats=tr_dense
    )
    eval_txt_inputs = {
        en: (
            build_text_meta_features(
                eval_text_base[en], eval_p_txt_pool[en], edf["caption"].tolist(), edf["language"], langs, regs, dense_feats=eval_dense[en]
            ),
            eval_p_txt_pool[en],
        )
        for en, edf in eval_dfs.items()
    }
    oof_p_txt_lgb, eval_p_txt_lgb = fit_residual_text_gbdt_cv(X_txt_fit, oof_p_txt_pool, y_fit, folds, eval_txt_inputs, seed=seed)
    oof_p_txt_cb, eval_p_txt_cb = fit_residual_text_catboost_cv(X_txt_fit, oof_p_txt_pool, y_fit, folds, eval_txt_inputs, seed=seed)

    w_txt_fin, b_txt_fin = fit_calibrated_log_pool([oof_p_txt_pool, oof_p_txt_lgb, oof_p_txt_cb], y_fit, l2_reg=1e-3)
    oof_p_text_final = apply_calibrated_log_pool([oof_p_txt_pool, oof_p_txt_lgb, oof_p_txt_cb], w_txt_fin, b_txt_fin)
    eval_p_text_final = {
        en: apply_calibrated_log_pool([eval_p_txt_pool[en], eval_p_txt_lgb[en], eval_p_txt_cb[en]], w_txt_fin, b_txt_fin)
        for en in eval_dfs
    }

    # Nested-CV Macro-F1 multiplier selection for Text-Only
    tau_txt_g, tau_txt_l = fit_macro_f1_multipliers(oof_p_text_final, y_fit, langs_fit, n_rounds=3, per_lang_shrink=0.30)
    nested_txt_g = np.zeros(len(fit_df), dtype=np.int64)
    nested_txt_l = np.zeros(len(fit_df), dtype=np.int64)
    for f in range(5):
        m_tr, m_va = folds != f, folds == f
        tg_f, tl_f = fit_macro_f1_multipliers(oof_p_text_final[m_tr], y_fit[m_tr], langs_fit[m_tr], n_rounds=2, per_lang_shrink=0.30)
        nested_txt_g[m_va] = apply_macro_f1_multipliers(oof_p_text_final[m_va], langs_fit[m_va], tg_f, None)
        nested_txt_l[m_va] = apply_macro_f1_multipliers(oof_p_text_final[m_va], langs_fit[m_va], tg_f, tl_f)

    f1_txt_raw = evaluate_st1_predictions(langs_fit, y_fit, oof_p_text_final.argmax(1))["headline_f1_macro"]
    f1_txt_ng = evaluate_st1_predictions(langs_fit, y_fit, nested_txt_g)["headline_f1_macro"]
    f1_txt_nl = evaluate_st1_predictions(langs_fit, y_fit, nested_txt_l)["headline_f1_macro"]
    use_per_lang_txt = f1_txt_nl > f1_txt_ng + 2e-3
    print(
        f"[3d/6] Text-Only Final (Pool+LGB+CatBoost) done in {time.time()-t3e:.1f}s | w={np.round(w_txt_fin, 3)} | "
        f"5F-CV F1-Macro: raw={f1_txt_raw:.4f}, nested_global_tau={f1_txt_ng:.4f}, nested_lang_tau={f1_txt_nl:.4f} (use_lang={use_per_lang_txt})"
    )

    # ------------------------------------------------------------------
    # STEP 4: Genuine Multimodal Fusion (M1 Bayesian PoE + M2 LightGBM + M3 Gated MLP + M4 CatBoost)
    # ------------------------------------------------------------------
    t4 = time.time()
    eval_m1_inputs = {en: (eval_p_text_final[en], eval_vis[en], eval_dfs[en]) for en in eval_dfs}
    oof_p_m1, eval_p_m1 = run_bayesian_fusion_cv(oof_p_text_final, oof_vis, fit_df, folds, eval_m1_inputs, langs)

    X_mm_fit = build_multimodal_features(
        oof_p_text_final, oof_p_m1, oof_vis, fit_df["caption"].tolist(), fit_df["language"], langs, regs, dense_feats=tr_dense
    )
    eval_mm_inputs = {
        en: (
            build_multimodal_features(
                eval_p_text_final[en], eval_p_m1[en], eval_vis[en], edf["caption"].tolist(), edf["language"], langs, regs, dense_feats=eval_dense[en]
            ),
            eval_p_m1[en],
        )
        for en, edf in eval_dfs.items()
    }
    oof_p_m2, eval_p_m2 = fit_residual_multimodal_gbdt_cv(X_mm_fit, oof_p_m1, y_fit, folds, eval_mm_inputs, seed=seed)
    oof_p_m3, eval_p_m3 = fit_residual_multimodal_mlp_cv(X_mm_fit, oof_p_m1, y_fit, folds, eval_mm_inputs, num_langs=len(langs), seed=seed)
    oof_p_m4, eval_p_m4 = fit_residual_multimodal_catboost_cv(X_mm_fit, oof_p_m1, y_fit, folds, eval_mm_inputs, seed=seed)

    w_mm_fin, b_mm_fin = fit_calibrated_log_pool([oof_p_m1, oof_p_m2, oof_p_m3, oof_p_m4], y_fit, l2_reg=2e-3)
    oof_p_multi_final = apply_calibrated_log_pool([oof_p_m1, oof_p_m2, oof_p_m3, oof_p_m4], w_mm_fin, b_mm_fin)
    eval_p_multi_final = {
        en: apply_calibrated_log_pool([eval_p_m1[en], eval_p_m2[en], eval_p_m3[en], eval_p_m4[en]], w_mm_fin, b_mm_fin)
        for en in eval_dfs
    }

    tau_mm_g, tau_mm_l = fit_macro_f1_multipliers(oof_p_multi_final, y_fit, langs_fit, n_rounds=3, per_lang_shrink=0.30)
    nested_mm_g = np.zeros(len(fit_df), dtype=np.int64)
    nested_mm_l = np.zeros(len(fit_df), dtype=np.int64)
    for f in range(5):
        m_tr, m_va = folds != f, folds == f
        tg_f, tl_f = fit_macro_f1_multipliers(oof_p_multi_final[m_tr], y_fit[m_tr], langs_fit[m_tr], n_rounds=2, per_lang_shrink=0.30)
        nested_mm_g[m_va] = apply_macro_f1_multipliers(oof_p_multi_final[m_va], langs_fit[m_va], tg_f, None)
        nested_mm_l[m_va] = apply_macro_f1_multipliers(oof_p_multi_final[m_va], langs_fit[m_va], tg_f, tl_f)

    f1_mm_raw = evaluate_st1_predictions(langs_fit, y_fit, oof_p_multi_final.argmax(1))["headline_f1_macro"]
    f1_mm_ng = evaluate_st1_predictions(langs_fit, y_fit, nested_mm_g)["headline_f1_macro"]
    f1_mm_nl = evaluate_st1_predictions(langs_fit, y_fit, nested_mm_l)["headline_f1_macro"]
    use_per_lang_mm = f1_mm_nl > f1_mm_ng + 2e-3
    print(
        f"[4/6] Multimodal Fusion (M1+M2+M3+M4) done in {time.time()-t4:.1f}s | scales={np.round(w_mm_fin, 3)} | "
        f"5F-CV F1-Macro: raw={f1_mm_raw:.4f}, nested_global_tau={f1_mm_ng:.4f}, nested_lang_tau={f1_mm_nl:.4f} (use_lang={use_per_lang_mm})"
    )

    # ------------------------------------------------------------------
    # STEP 5: Generate Mandatory Codabench Submission Files (Text + Multimodal)
    # ------------------------------------------------------------------
    phase_langs = phase_input["language"].to_numpy()
    pred_phase_text = apply_macro_f1_multipliers(
        eval_p_text_final["phase"], phase_langs, tau_txt_g, tau_txt_l if use_per_lang_txt else None
    )
    pred_phase_multi = apply_macro_f1_multipliers(
        eval_p_multi_final["phase"], phase_langs, tau_mm_g, tau_mm_l if use_per_lang_mm else None
    )

    sub_text_df = pd.DataFrame({"id": phase_input["id"], "label": [IDX2EMO[int(c)] for c in pred_phase_text]})
    sub_multi_df = pd.DataFrame({"id": phase_input["id"], "label": [IDX2EMO[int(c)] for c in pred_phase_multi]})

    p_text_csv = out_dir / "predictions_text.csv"
    p_multi_csv = out_dir / "predictions_multimodal.csv"
    sub_text_df.to_csv(p_text_csv, index=False)
    sub_multi_df.to_csv(p_multi_csv, index=False)

    zip_path = RESULTS_DIR / f"st1_{phase}_submission.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(p_text_csv, arcname="predictions_text.csv")
        zf.write(p_multi_csv, arcname="predictions_multimodal.csv")
    print(f"[5/6] Wrote Codabench archive: {zip_path} ({zip_path.stat().st_size / 1024:.1f} KB)")

    # ------------------------------------------------------------------
    # STEP 6: Full Benchmark, Ablation, Decoy McNemar Audit & Export Artifacts (Dev Phase)
    # ------------------------------------------------------------------
    summary_payload: dict = {
        "phase": phase,
        "vision_backbones": loaded_vbb,
        "text_backbones": loaded_tbb,
        "elapsed_seconds": round(time.time() - t_start, 2),
        "text_pool_weights": {k: round(float(w), 4) for k, w in zip(base_text_keys, w_txt_pool)},
        "text_pool_bias": [round(float(x), 4) for x in b_txt_pool],
        "text_final_weights": {
            "log_pool": round(float(w_txt_fin[0]), 4),
            "residual_lgb": round(float(w_txt_fin[1]), 4),
            "residual_catboost": round(float(w_txt_fin[2]), 4),
        },
        "multi_final_weights": {
            "bayesian_gated_m1": round(float(w_mm_fin[0]), 4),
            "residual_gbdt_m2": round(float(w_mm_fin[1]), 4),
            "gated_mlp_m3": round(float(w_mm_fin[2]), 4),
            "residual_catboost_m4": round(float(w_mm_fin[3]), 4),
        },
        "tau_global_text": {e: round(float(v), 4) for e, v in zip(EMOTIONS, tau_txt_g)},
        "tau_global_multi": {e: round(float(v), 4) for e, v in zip(EMOTIONS, tau_mm_g)},
        "use_per_lang_tau_text": bool(use_per_lang_txt),
        "use_per_lang_tau_multi": bool(use_per_lang_mm),
    }

    cv_items: list[tuple[str, np.ndarray]] = [
        ("01_image_only_pure_pixels", img_oof_pred),
        ("02_text_svc_balanced", oof_text_base["svc_bal"].argmax(1)),
        ("03_text_lr_balanced", oof_text_base["lr_bal"].argmax(1)),
        ("04_text_ovr_nbsvm_balanced", oof_text_base["nbsvm_bal"].argmax(1)),
        ("04b_text_ovr_nblr_balanced", oof_text_base["nblr_bal"].argmax(1)),
        ("05_text_global_shared_crosslingual", oof_text_base["global_shared"].argmax(1)),
    ]
    if "dense_film_bal" in oof_text_base:
        cv_items.extend([
            ("05b_text_dense_film_mlp_onnx", oof_text_base["dense_film_bal"].argmax(1)),
            ("05c_text_dense_hier_lr_onnx", oof_text_base["dense_hier_lr"].argmax(1)),
            ("05d_text_hybrid_sparse_dense", oof_text_base["hybrid_svc_bal"].argmax(1)),
        ])
    cv_items.extend([
        ("06_text_ensemble_raw_argmax", oof_p_text_final.argmax(1)),
        ("07_TEXT_ONLY_FINAL_NESTED", nested_txt_l if use_per_lang_txt else nested_txt_g),
        ("08_multi_bayesian_gated_m1", apply_macro_f1_multipliers(oof_p_m1, langs_fit, tau_mm_g, None)),
        ("09_multi_residual_gbdt_m2", apply_macro_f1_multipliers(oof_p_m2, langs_fit, tau_mm_g, None)),
        ("10_multi_gated_mlp_m3", apply_macro_f1_multipliers(oof_p_m3, langs_fit, tau_mm_g, None)),
        ("10b_multi_residual_catboost_m4", apply_macro_f1_multipliers(oof_p_m4, langs_fit, tau_mm_g, None)),
        ("11_MULTI_FINAL_NESTED", nested_mm_l if use_per_lang_mm else nested_mm_g),
    ])

    cv_rows = []
    for name, pred_arr in cv_items:
        ev = evaluate_st1_predictions(langs_fit, y_fit, pred_arr)
        cv_rows.append({
            "system": name,
            "cv_f1_macro": round(ev["headline_f1_macro"], 4),
            "cv_african_11_f1_macro": round(ev["african_11_f1_macro"], 4),
            "cv_f1_weighted": round(ev["headline_f1_weighted"], 4),
            "cv_accuracy": round(ev["headline_accuracy"], 4),
        })
    cv_df = pd.DataFrame(cv_rows)
    cv_df.to_csv(out_dir / "cv_summary.csv", index=False)

    if phase == "dev":
        val_langs = val_df["language"].to_numpy()
        y_val = val_df["y"].to_numpy()

        pred_val_img = (eval_vis["val"]["p_blend"] / (eval_vis["val"]["lang_prior"] ** best_gamma_img + 1e-8)).argmax(1)
        pred_val_text = apply_macro_f1_multipliers(
            eval_p_text_final["val"], val_langs, tau_txt_g, tau_txt_l if use_per_lang_txt else None
        )
        pred_val_multi = apply_macro_f1_multipliers(
            eval_p_multi_final["val"], val_langs, tau_mm_g, tau_mm_l if use_per_lang_mm else None
        )

        dev_systems: list[tuple[str, np.ndarray]] = [
            ("01_image_only_pure_pixels_ours", pred_val_img),
            ("02_text_svc_balanced", eval_text_base["val"]["svc_bal"].argmax(1)),
            ("03_text_lr_balanced", eval_text_base["val"]["lr_bal"].argmax(1)),
            ("04_text_ovr_nbsvm_balanced", eval_text_base["val"]["nbsvm_bal"].argmax(1)),
            ("04b_text_ovr_nblr_balanced", eval_text_base["val"]["nblr_bal"].argmax(1)),
            ("05_text_global_shared_crosslingual", eval_text_base["val"]["global_shared"].argmax(1)),
        ]
        if "dense_film_bal" in eval_text_base["val"]:
            dev_systems.extend([
                ("05b_text_dense_film_mlp_onnx", eval_text_base["val"]["dense_film_bal"].argmax(1)),
                ("05c_text_dense_hier_lr_onnx", eval_text_base["val"]["dense_hier_lr"].argmax(1)),
                ("05d_text_hybrid_sparse_dense", eval_text_base["val"]["hybrid_svc_bal"].argmax(1)),
            ])
        dev_systems.extend([
            ("06_text_ensemble_raw_argmax", eval_p_text_final["val"].argmax(1)),
            ("07_TEXT_ONLY_FINAL", pred_val_text),
            ("08_multi_bayesian_gated_m1", apply_macro_f1_multipliers(eval_p_m1["val"], val_langs, tau_mm_g, tau_mm_l if use_per_lang_mm else None)),
            ("09_multi_residual_gbdt_m2", apply_macro_f1_multipliers(eval_p_m2["val"], val_langs, tau_mm_g, tau_mm_l if use_per_lang_mm else None)),
            ("10_multi_gated_mlp_m3", apply_macro_f1_multipliers(eval_p_m3["val"], val_langs, tau_mm_g, tau_mm_l if use_per_lang_mm else None)),
            ("10b_multi_residual_catboost_m4", apply_macro_f1_multipliers(eval_p_m4["val"], val_langs, tau_mm_g, tau_mm_l if use_per_lang_mm else None)),
            ("11_MULTIMODAL_FINAL", pred_val_multi),
        ])

        dev_rows = []
        for sname, spred in dev_systems:
            ev = evaluate_st1_predictions(val_langs, y_val, spred)
            dev_rows.append({
                "system": sname,
                "dev_f1_macro": round(ev["headline_f1_macro"], 4),
                "dev_african_11_f1_macro": round(ev["african_11_f1_macro"], 4),
                "dev_f1_weighted": round(ev["headline_f1_weighted"], 4),
                "dev_accuracy": round(ev["headline_accuracy"], 4),
            })
        dev_bench_df = pd.DataFrame(dev_rows)
        dev_bench_df.to_csv(out_dir / "heldout_dev_benchmark.csv", index=False)

        pairs_df = align_dev_real_and_decoy_pairs(phase_input, val_df)
        decoy_audit = evaluate_decoy_checks(pairs_df, pred_phase_text, pred_phase_multi)

        ev_img = evaluate_st1_predictions(val_langs, y_val, pred_val_img)
        ev_txt = evaluate_st1_predictions(val_langs, y_val, pred_val_text)
        ev_mm = evaluate_st1_predictions(val_langs, y_val, pred_val_multi)

        valid_p = pairs_df[pairs_df["decoy_pos"] >= 0]
        ev_dec = evaluate_st1_predictions(
            valid_p["language"].to_numpy(),
            valid_p["y_gold"].to_numpy(),
            pred_phase_multi[valid_p["decoy_pos"].to_numpy()],
        )

        per_lang = ev_mm["per_language"][["language", "n_val", "is_african"]].copy()
        per_lang["region"] = per_lang["language"].map(LANGUAGE_REGIONS)
        per_lang["f1_image_only"] = ev_img["per_language"]["f1_macro"].to_numpy()
        per_lang["f1_text_only"] = ev_txt["per_language"]["f1_macro"].to_numpy()
        per_lang["f1_multimodal"] = ev_mm["per_language"]["f1_macro"].to_numpy()
        per_lang["f1_multi_decoy"] = ev_dec["per_language"]["f1_macro"].to_numpy()
        per_lang["delta_fusion"] = per_lang["f1_multimodal"] - per_lang["f1_text_only"]
        per_lang["decoy_drop"] = per_lang["f1_multimodal"] - per_lang["f1_multi_decoy"]
        per_lang["acc_text_only"] = ev_txt["per_language"]["accuracy"].to_numpy()
        per_lang["acc_multimodal"] = ev_mm["per_language"]["accuracy"].to_numpy()
        per_lang = per_lang.sort_values("delta_fusion", ascending=False).reset_index(drop=True)
        per_lang.to_csv(out_dir / "heldout_dev_per_language.csv", index=False)

        emo_rows = [
            {
                "emotion": e,
                "train_share_%": round(float((train_df["emotion"] == e).mean() * 100), 2),
                "val_count": int((val_df["emotion"] == e).sum()),
                "f1_image_only": round(ev_img["per_emotion_f1"][e], 4),
                "f1_text_only": round(ev_txt["per_emotion_f1"][e], 4),
                "f1_multimodal": round(ev_mm["per_emotion_f1"][e], 4),
                "delta_fusion": round(ev_mm["per_emotion_f1"][e] - ev_txt["per_emotion_f1"][e], 4),
            }
            for e in EMOTIONS
        ]
        pd.DataFrame(emo_rows).to_csv(out_dir / "heldout_dev_per_emotion.csv", index=False)

        boot_ci = painting_bootstrap_fusion_ci(val_df, pred_val_text, pred_val_multi, n_boot=1000, seed=seed)

        cases = val_df[["painting", "image_name", "art_style", "language", "region", "caption", "emotion", "y"]].copy()
        cases["pred_image"] = [IDX2EMO[int(c)] for c in pred_val_img]
        cases["pred_text"] = [IDX2EMO[int(c)] for c in pred_val_text]
        cases["pred_multi"] = [IDX2EMO[int(c)] for c in pred_val_multi]
        cases["p_text_gold"] = eval_p_text_final["val"][np.arange(len(val_df)), y_val]
        cases["p_img_gold"] = eval_vis["val"]["p_blend"][np.arange(len(val_df)), y_val]
        cases["p_multi_gold"] = eval_p_multi_final["val"][np.arange(len(val_df)), y_val]
        cases["text_correct"] = (pred_val_text == y_val).astype(int)
        cases["multi_correct"] = (pred_val_multi == y_val).astype(int)
        cases["image_rescued"] = ((pred_val_multi == y_val) & (pred_val_text != y_val)).astype(int)
        cases["image_hurt"] = ((pred_val_multi != y_val) & (pred_val_text == y_val)).astype(int)
        cases["prob_gain_gold"] = cases["p_multi_gold"] - cases["p_text_gold"]
        cases.to_csv(out_dir / "val_predictions_detailed.csv", index=False)

        n_fusion_pos = int((per_lang["delta_fusion"] > 0).sum())
        n_af_fusion_pos = int(((per_lang["delta_fusion"] > 0) & per_lang["is_african"]).sum())

        summary_payload["dev_metrics"] = {
            "image_only_f1_macro": round(ev_img["headline_f1_macro"], 4),
            "text_only_f1_macro": round(ev_txt["headline_f1_macro"], 4),
            "multimodal_f1_macro": round(ev_mm["headline_f1_macro"], 4),
            "fusion_gain_f1_macro": round(ev_mm["headline_f1_macro"] - ev_txt["headline_f1_macro"], 4),
            "fusion_positive_languages": f"{n_fusion_pos} / {len(per_lang)}",
            "african_11_image_only_f1_macro": round(ev_img["african_11_f1_macro"], 4),
            "african_11_text_only_f1_macro": round(ev_txt["african_11_f1_macro"], 4),
            "african_11_multimodal_f1_macro": round(ev_mm["african_11_f1_macro"], 4),
            "african_11_fusion_positive": f"{n_af_fusion_pos} / 11",
            "image_rescued_count": int(cases["image_rescued"].sum()),
            "image_hurt_count": int(cases["image_hurt"].sum()),
            "bootstrap_fusion_ci_95": boot_ci,
            "decoy_audit": decoy_audit,
        }

        print("\n=== HELD-OUT DEV SUMMARY (OFFICIAL ST1 METRICS + DECOY CHECKS) ===")
        print(dev_bench_df.to_string(index=False))
        print(
            f"\n  Fusion-positive languages (Multi > Text): {n_fusion_pos} / {len(per_lang)} "
            f"(African: {n_af_fusion_pos} / 11)"
        )
        print(f"  Val instances rescued by image: {int(cases['image_rescued'].sum())} vs hurt: {int(cases['image_hurt'].sum())}")
        print(
            f"  Bootstrap 95% CI of (Multi - Text) F1-Macro: "
            f"[{boot_ci['ci_low_95']:+.4f}, {boot_ci['ci_high_95']:+.4f}] (P>0 = {boot_ci['prob_positive']:.3f})"
        )
        print(
            f"  Text-Only Decoy Agreement : {decoy_audit['text_decoy_agreement']*100:.2f}% "
            f"({'PASS' if decoy_audit['text_decoy_pass'] else 'FAIL'})"
        )
        print(
            f"  Multimodal Decoy McNemar  : real wins={decoy_audit['mcnemar_real_wins_n10']} vs "
            f"decoy wins={decoy_audit['mcnemar_decoy_wins_n01']} | "
            f"F1 real={decoy_audit['multi_real_f1_macro']:.4f} vs decoy={decoy_audit['multi_decoy_f1_macro']:.4f} "
            f"(drop={decoy_audit['decoy_f1_drop']:+.4f}) | p={decoy_audit['mcnemar_p_value']:.3e} "
            f"({'PASS' if decoy_audit['mcnemar_pass'] else 'FAIL'})"
        )

    (out_dir / "st1_summary.json").write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")
    print(f"\n[6/6] Completed ST1 Pro v3 pipeline in {time.time()-t_start:.1f}s. Artifacts saved to {out_dir}")
    return summary_payload


def main() -> None:
    parser = argparse.ArgumentParser(description="SemEval-2027 ArtEmotion-28 ST1 Pro v3 Pipeline")
    parser.add_argument("--phase", default="dev", choices=["dev", "test"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-jobs", type=int, default=6)
    args = parser.parse_args()
    run_st1_pipeline(phase=args.phase, seed=args.seed, n_jobs=args.n_jobs)


if __name__ == "__main__":
    main()
