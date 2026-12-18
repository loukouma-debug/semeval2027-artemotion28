"""Export `Pro v3` (`loukouma` CPU) 5F-CV OOF, Dev, and Phase logits as a diversity member.

Reads `st1/` read-only (zero modifications to `st1/`) using the exact function signatures
of `st1.pipeline`, exporting `prov3_sparse_gbdt_text` and `prov3_sparse_gbdt_multi`
directly into `st1_gpu_top2/oof/` for Family 4 Meta-Stacking diversity.

Usage:
  python -m st1_gpu_top2.export_prov3_member --phase dev
"""
from __future__ import annotations

import argparse
import gc
import numpy as np
import pandas as pd

from st1.data import load_st1_annotations, load_st1_phase_input, make_painting_folds
from st1.features_visual import load_or_build_st1_visual_features
from st1.models_multimodal import (
    build_multimodal_features,
    fit_residual_multimodal_catboost_cv,
    fit_residual_multimodal_gbdt_cv,
    fit_residual_multimodal_mlp_cv,
    run_bayesian_fusion_cv,
)
from st1.models_text import (
    apply_calibrated_log_pool,
    build_text_meta_features,
    fit_calibrated_log_pool,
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
from st1_gpu_top2.experiment_logger import save_run_predictions


def _probs_to_logits(p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    p = p / p.sum(axis=1, keepdims=True)
    logp = np.log(p)
    return (logp - logp.mean(axis=1, keepdims=True)).astype(np.float32)


def export_prov3_diversity_member(phase: str = "dev", seed: int = 42, n_jobs: int = 6) -> None:
    print(f"=== Exporting Pro v3 (Sparse+GBDT) Diversity Member (phase={phase}) ===")
    train_df, val_df = load_st1_annotations()
    phase_input = load_st1_phase_input(phase)

    fit_df = pd.concat([train_df, val_df], ignore_index=True) if phase == "test" else train_df.copy()
    eval_dfs = {"phase": phase_input} if phase == "test" else {"val": val_df, "phase": phase_input}

    langs = sorted(fit_df["language"].unique().tolist())
    regs = sorted(fit_df["region"].unique().tolist())
    folds = make_painting_folds(fit_df, n_splits=5, seed=seed)
    y_fit = fit_df["y"].to_numpy(dtype=np.int64)

    vis_bank = load_or_build_st1_visual_features(required_images=phase_input["image"].unique().tolist(), include_siglip=True)
    dense_bank = load_dense_text_bank(extra_captions=phase_input["caption"].fillna("").astype(str).tolist())
    has_dense = bool(dense_bank.get("has_e5") or dense_bank.get("has_minilm") or dense_bank.get("has_sent"))
    tr_dense = extract_dense_caption_features(fit_df["caption"].tolist(), dense_bank) if has_dense else None
    eval_dense = (
        {en: extract_dense_caption_features(edf["caption"].tolist(), dense_bank) for en, edf in eval_dfs.items()}
        if has_dense
        else {en: None for en in eval_dfs}
    )
    del dense_bank
    gc.collect()

    # Step 1: Pure-pixel visual OOF & eval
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
    eval_vis = {en: vm_full.predict_rows(edf, vis_bank) for en, edf in eval_dfs.items()}

    # Step 2: Text models (sparse + optional dense ONNX)
    oof_sp, eval_sp = run_per_language_sparse_cv_and_predict(fit_df, folds, eval_dfs, n_jobs=n_jobs, seed=seed)
    oof_gl, eval_gl = run_global_crosslingual_text_cv_and_predict(fit_df, folds, eval_dfs, seed=seed)
    oof_base = {**oof_sp, "global_shared": oof_gl}
    eval_base = {en: {**eval_sp[en], "global_shared": eval_gl[en]} for en in eval_dfs}

    if has_dense and tr_dense is not None:
        o_film, e_film = run_dense_film_mlp_cv_and_predict(fit_df, tr_dense, folds, eval_dfs, eval_dense, langs, regs, seed=seed)
        o_dhlr, e_dhlr = run_dense_hierarchical_lr_cv_and_predict(fit_df, tr_dense, folds, eval_dfs, eval_dense, langs, regs, seed=seed)
        o_hyb, e_hyb = run_per_language_hybrid_sparse_dense_cv_and_predict(fit_df, tr_dense, folds, eval_dfs, eval_dense, n_jobs=n_jobs, seed=seed)
        oof_base.update(o_film)
        oof_base["dense_hier_lr"] = o_dhlr
        oof_base.update(o_hyb)
        for en in eval_dfs:
            eval_base[en].update(e_film[en])
            eval_base[en]["dense_hier_lr"] = e_dhlr[en]
            eval_base[en].update(e_hyb[en])

    keys = list(oof_base.keys())
    wt_p, bt_p = fit_calibrated_log_pool([oof_base[k] for k in keys], y_fit, l2_reg=2e-3)
    oof_pool = apply_calibrated_log_pool([oof_base[k] for k in keys], wt_p, bt_p)
    eval_pool = {en: apply_calibrated_log_pool([eval_base[en][k] for k in keys], wt_p, bt_p) for en in eval_dfs}

    x_t_fit = build_text_meta_features(oof_base, oof_pool, fit_df["caption"].tolist(), fit_df["language"], langs, regs, dense_feats=tr_dense)
    eval_t_in = {
        en: (
            build_text_meta_features(eval_base[en], eval_pool[en], edf["caption"].tolist(), edf["language"], langs, regs, dense_feats=eval_dense[en]),
            eval_pool[en],
        )
        for en, edf in eval_dfs.items()
    }
    oof_lgb, ev_lgb = fit_residual_text_gbdt_cv(x_t_fit, oof_pool, y_fit, folds, eval_t_in, seed=seed)
    oof_cb, ev_cb = fit_residual_text_catboost_cv(x_t_fit, oof_pool, y_fit, folds, eval_t_in, seed=seed)
    wt_f, bt_f = fit_calibrated_log_pool([oof_pool, oof_lgb, oof_cb], y_fit, l2_reg=1e-3)
    oof_p_text = apply_calibrated_log_pool([oof_pool, oof_lgb, oof_cb], wt_f, bt_f)
    eval_p_text = {en: apply_calibrated_log_pool([eval_pool[en], ev_lgb[en], ev_cb[en]], wt_f, bt_f) for en in eval_dfs}

    # Step 3: Multimodal M1-M4
    eval_m1_in = {en: (eval_p_text[en], eval_vis[en], eval_dfs[en]) for en in eval_dfs}
    oof_m1, ev_m1 = run_bayesian_fusion_cv(oof_p_text, oof_vis, fit_df, folds, eval_m1_in, langs)
    x_m_fit = build_multimodal_features(oof_p_text, oof_m1, oof_vis, fit_df["caption"].tolist(), fit_df["language"], langs, regs, dense_feats=tr_dense)
    eval_m_in = {
        en: (
            build_multimodal_features(eval_p_text[en], ev_m1[en], eval_vis[en], edf["caption"].tolist(), edf["language"], langs, regs, dense_feats=eval_dense[en]),
            ev_m1[en],
        )
        for en, edf in eval_dfs.items()
    }
    oof_m2, ev_m2 = fit_residual_multimodal_gbdt_cv(x_m_fit, oof_m1, y_fit, folds, eval_m_in, seed=seed)
    oof_m3, ev_m3 = fit_residual_multimodal_mlp_cv(x_m_fit, oof_m1, y_fit, folds, eval_m_in, num_langs=len(langs), seed=seed)
    oof_m4, ev_m4 = fit_residual_multimodal_catboost_cv(x_m_fit, oof_m1, y_fit, folds, eval_m_in, seed=seed)

    wm_f, bm_f = fit_calibrated_log_pool([oof_m1, oof_m2, oof_m3, oof_m4], y_fit, l2_reg=2e-3)
    oof_p_multi = apply_calibrated_log_pool([oof_m1, oof_m2, oof_m3, oof_m4], wm_f, bm_f)
    eval_p_multi = {en: apply_calibrated_log_pool([ev_m1[en], ev_m2[en], ev_m3[en], ev_m4[en]], wm_f, bm_f) for en in eval_dfs}

    t_ph_l = _probs_to_logits(eval_p_text["phase"])
    save_run_predictions(
        run_name="prov3_sparse_gbdt_text",
        family="CPU Diversity (Pro v3)",
        mode="text",
        oof_logits=_probs_to_logits(oof_p_text),
        dev_logits=_probs_to_logits(eval_p_text["val"]) if "val" in eval_p_text else None,
        phase_logits=t_ph_l,
        phase=phase,
        extra_meta={"notes": "Sparse TF-IDF + ONNX + GBDT diversity member"},
    )
    save_run_predictions(
        run_name="prov3_sparse_gbdt_multi",
        family="CPU Diversity (Pro v3)",
        mode="multimodal",
        oof_logits=_probs_to_logits(oof_p_multi),
        dev_logits=_probs_to_logits(eval_p_multi["val"]) if "val" in eval_p_multi else None,
        phase_logits=_probs_to_logits(eval_p_multi["phase"]),
        phase=phase,
        reference_text_phase_logits=t_ph_l,
        extra_meta={"notes": "Pro v3 multimodal M1-M4 diversity member"},
    )
    print("Exported Pro v3 OOF/Dev/Phase logits cleanly into st1_gpu_top2/oof/.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Export Pro v3 OOF logits as GPU meta-stacker diversity member")
    parser.add_argument("--phase", default="dev", choices=["dev", "test"])
    args = parser.parse_args()
    export_prov3_diversity_member(phase=args.phase)


if __name__ == "__main__":
    main()
