"""End-to-end Pro v3 Training, 5-Fold Painting-Level CV, Evaluation & Codabench Pipeline for ST2.

Architecture (ST2 Pro v3 — Zero-Leakage Painting-Disjoint 5-Fold CV):
  1. Multi-Backbone 4-Model Visual Prior Ensemble (CLIP-B/32 + SigLIP-B/16 + SigLIP-2 + DINOv2
     CLS+Patch [+ CLIP-L/14] + Title + Probes + Color + Style/Artist):
       - HierarchicalVisualModel (3-level sparse L-BFGS)
       - EightEmotionVisualPrior (224 fine-grained emotion heads -> p_positive + 8-emotion shifts!)
       - PolyCosineKernelVisualPrior (Degree-3 non-linear multi-backbone RKHS kernel)
       - VisualKNNPriorModel (Multi-backbone cosine nearest neighbors)
  2. Empirical-Bayes Multivariate Binomial-Logit GLMMs (with exact Bayesian per-language source count E[n|l,p]):
       - Delta-Method Visual GLMM (Full & Low-Rank=7)
       - Exact Laplace-EM Visual GLMM (Full & Low-Rank=7, zero Taylor bias on 0/5 and 5/5!)
       - Pure Cross-Cultural GLMM & Multi-Source Affinity
  3. MaskedCulturalTransferNet: Set-Conditioned Artwork-Aware Multi-Head Cross-Attention Neural Network
     trained with dynamic random (S, T) language masks every epoch under exact Binomial Log-Loss!
  4. 4 Diverse Residual Meta-Learners (anchored at calibrated GLMM+Attention log-odds):
       - Residual LightGBM, Residual CatBoost (oblivious trees), Residual XGBoost, Residual Neural MLP
  5. Simplex-Constrained Calibrated Hybrid Log/Linear Opinion Pool (verified via nested 5-fold CV).

Usage:
    .venv/bin/python -m st2.pipeline --phase dev
    .venv/bin/python -m st2.pipeline --phase test
"""
from __future__ import annotations

import argparse
import json
import os
import time
import zipfile
from pathlib import Path
import numpy as np
import pandas as pd

from st2.cv import make_painting_folds, simulate_st2_triples
from st2.data import (
    LANGUAGE_REGIONS,
    PHASE_INPUTS_DIR,
    REPO_ROOT,
    aggregate_shares,
    build_painting_catalog,
    load_annotations,
)
from st2.ensemble import CalibratedST2Ensemble
from st2.features_visual import load_or_extract_visual_features
from st2.metrics import evaluate_st2
from st2.models_affinity import MultiSourceAffinityModel
from st2.models_gbdt import (
    ResidualCulturalCatBoost,
    ResidualCulturalGBDT,
    ResidualCulturalXGBoost,
)
from st2.models_glmm import CrossCulturalGLMM
from st2.models_masked_net import MaskedCulturalTransferNet
from st2.models_mlp import ResidualCulturalMLP
from st2.models_visual import (
    EightEmotionVisualPrior,
    HierarchicalMultiBackboneVisualPrior,
    HierarchicalVisualModel,
    PolyCosineKernelVisualPrior,
    VisualKNNPriorModel,
)

ALL_28_LANGUAGES = sorted(LANGUAGE_REGIONS.keys())
L2I = {l: i for i, l in enumerate(ALL_28_LANGUAGES)}


def _fit_visual_prior_pack(
    ann_sub: pd.DataFrame,
    agg_sub: pd.DataFrame,
    visual_bundle: dict[str, np.ndarray],
    catalog_df: pd.DataFrame,
    backbone_mode: str = "multi",
    seed: int = 42,
) -> dict:
    """Fit all 4 complementary visual prior models strictly on one painting subset."""
    v_mode = backbone_mode if ("siglip_image" in visual_bundle or backbone_mode == "clip") else "clip"
    hier_m = HierarchicalMultiBackboneVisualPrior(reg_g=0.18, reg_r=0.09, reg_l=0.05, sub5_weight=0.80, seed=seed).fit(
        agg_sub, visual_bundle
    )
    rkhs_m = PolyCosineKernelVisualPrior(degree=3.0, n_basis=340, seed=seed).fit(agg_sub, visual_bundle)
    emo8_m = EightEmotionVisualPrior(seed=seed).fit(ann_sub, visual_bundle)
    knn_m = VisualKNNPriorModel(backbone_mode=v_mode, tau=15.0).fit(agg_sub, visual_bundle)
    return {"hier": hier_m, "rkhs": rkhs_m, "emo8": emo8_m, "knn": knn_m}


def _predict_visual_prior_pack(
    vpack: dict,
    paintings: list[str],
    visual_bundle: dict[str, np.ndarray],
    catalog_df: pd.DataFrame,
    weights: tuple[float, float, float, float] = (0.48, 0.30, 0.18, 0.04),
) -> tuple[pd.DataFrame, np.ndarray, dict[str, np.ndarray]]:
    """Predict blended visual prior DataFrame, (P, 28) prior matrix, and painting -> (28, 8) emo8 dict."""
    uniq_p = sorted(set(paintings))
    grid = (
        pd.MultiIndex.from_product([uniq_p, ALL_28_LANGUAGES], names=["painting", "language"])
        .to_frame()
        .reset_index(drop=True)
    )
    p_hier = vpack["hier"].predict_matrices(uniq_p, visual_bundle)
    p_rkhs = vpack["rkhs"].predict_matrices(uniq_p, visual_bundle)
    p_emo8, emo8_probs = vpack["emo8"].predict_matrices(uniq_p, visual_bundle)
    p_knn = vpack["knn"].predict_pairs(grid, visual_bundle).reshape(len(uniq_p), 28)

    w_hier, w_rkhs, w_emo8, w_knn = weights
    p_blend = np.clip(w_hier * p_hier + w_rkhs * p_rkhs + w_emo8 * p_emo8 + w_knn * p_knn, 0.015, 0.985)

    grid["p_prior"] = p_blend.ravel()
    grid["p_lin"] = p_hier.ravel()
    grid["p_emo8"] = p_emo8.ravel()
    grid["p_rkhs"] = p_rkhs.ravel()
    grid["p_knn"] = p_knn.ravel()
    emo8_map = {p: emo8_probs[i] for i, p in enumerate(uniq_p)}
    return grid, p_blend, emo8_map


def verify_submission_zip(zip_path: Path, test_input_df: pd.DataFrame) -> None:
    """Strictly validate Codabench ST2 submission zip integrity and format."""
    assert zip_path.exists(), f"Missing submission zip: {zip_path}"
    with zipfile.ZipFile(zip_path, "r") as zf:
        names = zf.namelist()
        assert names == ["predictions.csv"], f"Zip must contain only top-level 'predictions.csv', got {names}"
        with zf.open("predictions.csv") as fh:
            sub = pd.read_csv(fh)

    expected_cols = ["painting", "source_language", "target_language", "p_positive"]
    assert list(sub.columns) == expected_cols, f"Invalid columns: {list(sub.columns)} != {expected_cols}"
    assert len(sub) == len(test_input_df), f"Row count mismatch: {len(sub)} != {len(test_input_df)}"

    for col in ["painting", "source_language", "target_language"]:
        assert (sub[col].to_numpy() == test_input_df[col].to_numpy()).all(), f"Key mismatch in column {col}"

    p_vals = sub["p_positive"].to_numpy(dtype=np.float64)
    assert np.all(np.isfinite(p_vals)), "Submission contains NaN or infinite predictions!"
    assert np.all((p_vals >= 0.0) & (p_vals <= 1.0)), "Predictions outside [0, 1]!"
    assert sub.duplicated(subset=["painting", "source_language", "target_language"]).sum() == 0, "Duplicate triples!"


def fit_cv_and_models(
    fit_ann: pd.DataFrame,
    catalog_df: pd.DataFrame,
    visual_bundle: dict[str, np.ndarray],
    n_splits: int = 5,
    n_repeats: int = 3,
    seed: int = 42,
    public_only_as_source: bool = False,
    backbone_mode: str = "multi",
    cov_min_n: int = 2,
    verbose: bool = True,
) -> dict:
    """Run strict painting-level 5-fold CV on `fit_ann` and fit all full-split base models + CV meta-models."""
    t0 = time.time()
    loaded_bb = [
        k for k in ("clip_image", "siglip_image", "siglip2_image", "dinov2_cls", "clip_large_image")
        if k in visual_bundle
    ]
    if verbose:
        print(f"[ST2 Pro v3] Loaded vision backbones: {loaded_bb}", flush=True)

    pg_kw = {"cov_scale": 0.94, "prior_temp": 1.0, "cov_min_n": cov_min_n}
    vg_kw = {"cov_scale": 0.90, "prior_temp": 1.05, "cov_min_n": cov_min_n}
    em_kw = {
        "cov_scale": 0.96,
        "prior_temp": 1.05,
        "cov_min_n": cov_min_n,
        "use_laplace_em": True,
        "em_iters": 4,
        "em_prior_weight": 0.16,
    }

    fit_shares = aggregate_shares(fit_ann, min_annotators=5)
    fit_all_agg = aggregate_shares(fit_ann, min_annotators=1)

    fold_map = make_painting_folds(fit_shares, catalog_df, n_splits=n_splits, seed=seed)
    # Assign deterministic fold to any painting present in fit_ann but not in fit_shares (n < 5 only)
    all_p_fold = dict(fold_map)
    for p in fit_ann["painting"].unique():
        if p not in all_p_fold:
            all_p_fold[p] = int(abs(hash(p)) % n_splits)

    sim_triples = simulate_st2_triples(
        fit_shares,
        n_repeats=n_repeats,
        seed=seed,
        public_only_as_source=public_only_as_source,
    )
    triple_folds = sim_triples["painting"].map(fold_map).to_numpy()
    ann_folds = fit_ann["painting"].map(all_p_fold).to_numpy(dtype=int)
    agg_folds = fit_all_agg["painting"].map(all_p_fold).to_numpy(dtype=int)

    N = len(sim_triples)
    oof_baseline = np.zeros(N, dtype=np.float64)
    oof_vis_only = np.zeros(N, dtype=np.float64)
    oof_emo8_only = np.zeros(N, dtype=np.float64)
    oof_rkhs_only = np.zeros(N, dtype=np.float64)
    oof_knn_only = np.zeros(N, dtype=np.float64)
    oof_pure_glmm = np.zeros(N, dtype=np.float64)
    oof_pure_eta = np.zeros(N, dtype=np.float64)
    oof_pure_var = np.zeros(N, dtype=np.float64)
    oof_lr_glmm = np.zeros(N, dtype=np.float64)
    oof_vis_glmm = np.zeros(N, dtype=np.float64)
    oof_vis_eta = np.zeros(N, dtype=np.float64)
    oof_vis_var = np.zeros(N, dtype=np.float64)
    oof_vis_lr_glmm = np.zeros(N, dtype=np.float64)
    oof_em_vis_glmm = np.zeros(N, dtype=np.float64)
    oof_em_vis_eta = np.zeros(N, dtype=np.float64)
    oof_em_vis_var = np.zeros(N, dtype=np.float64)
    oof_em_vis_lr_glmm = np.zeros(N, dtype=np.float64)
    oof_pure_aff = np.zeros(N, dtype=np.float64)
    oof_vis_aff = np.zeros(N, dtype=np.float64)
    oof_masked_net = np.zeros(N, dtype=np.float64)

    # ------------------------------------------------------------------
    # Step 1: Precompute (or load cached) 10 pair-excluded inner-OOF 4-model visual packs {f, g}
    #         Guarantees ZERO leakage into vis_glmm, em_vis_glmm, and MaskedTransferNet!
    # ------------------------------------------------------------------
    import pickle
    inner_cache_tag = f"v3c_n{len(fit_ann)}_bb{'_'.join(loaded_bb)}_s{seed}"
    inner_cache_path = REPO_ROOT / "st2" / "cache" / f"inner_oof_vpack_{inner_cache_tag}.pkl"
    if inner_cache_path.exists():
        with open(inner_cache_path, "rb") as fh:
            cached_inner = pickle.load(fh)
        pair_inner_grid = cached_inner["pair_inner_grid"]
        pair_inner_emo8 = cached_inner["pair_inner_emo8"]
        if verbose:
            print(f"[CV] Loaded cached 10 leak-free inner-OOF 4-model visual packs -> {inner_cache_path.name}", flush=True)
    else:
        pair_inner_grid = {}
        pair_inner_emo8 = {}
        t_inner = time.time()
        pair_cnt = 0
        for f in range(n_splits):
            for g in range(f + 1, n_splits):
                pair_cnt += 1
                sub_ann = fit_ann.loc[(ann_folds != f) & (ann_folds != g)].reset_index(drop=True)
                sub_agg = fit_all_agg.loc[(agg_folds != f) & (agg_folds != g)].reset_index(drop=True)
                vpack_fg = _fit_visual_prior_pack(
                    sub_ann, sub_agg, visual_bundle, catalog_df, backbone_mode=backbone_mode, seed=seed + 10 * f + g
                )
                for target_fold in (f, g):
                    other_fold = g if target_fold == f else f
                    tf_paintings = sorted({p for p, fld in all_p_fold.items() if fld == target_fold})
                    tf_grid, _tf_mat, tf_emo8 = _predict_visual_prior_pack(
                        vpack_fg, tf_paintings, visual_bundle, catalog_df
                    )
                    pair_inner_grid[(other_fold, target_fold)] = tf_grid[["painting", "language", "p_prior"]]
                    pair_inner_emo8[(other_fold, target_fold)] = tf_emo8
                if verbose:
                    print(f"  [inner visual {pair_cnt}/10] ({time.time() - t_inner:.1f}s)", flush=True)
        inner_cache_path.parent.mkdir(parents=True, exist_ok=True)
        with open(inner_cache_path, "wb") as fh:
            pickle.dump({"pair_inner_grid": pair_inner_grid, "pair_inner_emo8": pair_inner_emo8}, fh)
        if verbose:
            print(
                f"[CV] Precomputed & cached 10 leak-free inner-OOF 4-model visual packs in {time.time() - t_inner:.1f}s",
                flush=True,
            )

    # ------------------------------------------------------------------
    # Step 2: 5-Fold Outer Painting-Disjoint CV (GLMMs, Laplace-EM, Affinity, MaskedNet)
    # ------------------------------------------------------------------
    oof_vis_prior_frames: list[pd.DataFrame] = []
    oof_emo8_map: dict[str, np.ndarray] = {}
    masked_nets: list[MaskedCulturalTransferNet] = []

    for f in range(n_splits):
        f_t0 = time.time()
        va_all_paintings = sorted({p for p, fld in all_p_fold.items() if fld == f})
        va_share_paintings = sorted({p for p, fld in fold_map.items() if fld == f})
        tr_share_paintings = sorted({p for p, fld in fold_map.items() if fld != f})

        tr_ann_f = fit_ann.loc[ann_folds != f].reset_index(drop=True)
        tr_agg_f = fit_all_agg.loc[agg_folds != f].reset_index(drop=True)
        tr_shares_f = fit_shares[~fit_shares["painting"].isin(set(va_share_paintings))].reset_index(drop=True)
        va_shares_f = fit_shares[fit_shares["painting"].isin(set(va_share_paintings))].reset_index(drop=True)

        mask_va = triple_folds == f
        va_triples = sim_triples.loc[mask_va].reset_index(drop=True)

        prior_f = tr_shares_f.groupby("language")["k"].sum() / tr_shares_f.groupby("language")["n"].sum()
        overall_f = tr_shares_f["k"].sum() / tr_shares_f["n"].sum()
        oof_baseline[mask_va] = (
            0.55 * va_triples["source_p_positive"].to_numpy()
            + 0.45 * va_triples["target_language"].map(prior_f).fillna(overall_f).to_numpy()
        )

        # Assemble leak-free inner-OOF visual prior & emo8 for all training paintings of fold f
        inner_vis_prior = pd.concat(
            [pair_inner_grid[(f, g)] for g in range(n_splits) if g != f], ignore_index=True
        )
        inner_emo8_map: dict[str, np.ndarray] = {}
        for g in range(n_splits):
            if g != f:
                inner_emo8_map.update(pair_inner_emo8[(f, g)])

        # Fit 4-model visual prior pack on 80% train folds -> predict held-out fold f
        vpack_f = _fit_visual_prior_pack(
            tr_ann_f, tr_agg_f, visual_bundle, catalog_df, backbone_mode=backbone_mode, seed=seed + f
        )
        va_vis_grid, _va_mat_all, va_emo8_map = _predict_visual_prior_pack(
            vpack_f, va_all_paintings, visual_bundle, catalog_df
        )
        oof_vis_prior_frames.append(va_vis_grid[["painting", "language", "p_prior"]])
        oof_emo8_map.update(va_emo8_map)

        va_tgt_merged = va_triples[["painting", "target_language"]].merge(
            va_vis_grid, left_on=["painting", "target_language"], right_on=["painting", "language"], how="left"
        )
        oof_vis_only[mask_va] = va_tgt_merged["p_prior"].to_numpy(dtype=np.float64)
        oof_emo8_only[mask_va] = va_tgt_merged["p_emo8"].to_numpy(dtype=np.float64)
        oof_rkhs_only[mask_va] = va_tgt_merged["p_rkhs"].to_numpy(dtype=np.float64)
        oof_knn_only[mask_va] = va_tgt_merged["p_knn"].to_numpy(dtype=np.float64)

        # Pure GLMMs (no vision)
        pure_glmm = CrossCulturalGLMM(**pg_kw).fit(tr_shares_f, all_annotations_df=tr_ann_f, prior_probs_df=None)
        det_pure = pure_glmm.predict_triples(va_triples, prior_probs_df=None, return_details=True)
        oof_pure_glmm[mask_va] = det_pure["q_glmm"].to_numpy()
        oof_pure_eta[mask_va] = det_pure["eta_glmm"].to_numpy()
        oof_pure_var[mask_va] = det_pure["var_glmm"].to_numpy()

        lr_glmm = CrossCulturalGLMM(**pg_kw, low_rank=6).fit(tr_shares_f, all_annotations_df=tr_ann_f, prior_probs_df=None)
        oof_lr_glmm[mask_va] = lr_glmm.predict_triples(va_triples, prior_probs_df=None)

        # Delta-Method Visual GLMMs
        vis_glmm = CrossCulturalGLMM(**vg_kw).fit(tr_shares_f, all_annotations_df=tr_ann_f, prior_probs_df=inner_vis_prior)
        det_vis = vis_glmm.predict_triples(va_triples, prior_probs_df=va_vis_grid, return_details=True)
        oof_vis_glmm[mask_va] = det_vis["q_glmm"].to_numpy()
        oof_vis_eta[mask_va] = det_vis["eta_glmm"].to_numpy()
        oof_vis_var[mask_va] = det_vis["var_glmm"].to_numpy()

        vis_lr_glmm = CrossCulturalGLMM(**vg_kw, low_rank=7).fit(
            tr_shares_f, all_annotations_df=tr_ann_f, prior_probs_df=inner_vis_prior
        )
        oof_vis_lr_glmm[mask_va] = vis_lr_glmm.predict_triples(va_triples, prior_probs_df=va_vis_grid)

        # Exact Laplace-EM Visual GLMMs (zero Taylor bias on 0/5 and 5/5!)
        em_vis_glmm = CrossCulturalGLMM(**em_kw).fit(tr_shares_f, all_annotations_df=tr_ann_f, prior_probs_df=inner_vis_prior)
        det_em = em_vis_glmm.predict_triples(va_triples, prior_probs_df=va_vis_grid, return_details=True)
        oof_em_vis_glmm[mask_va] = det_em["q_glmm"].to_numpy()
        oof_em_vis_eta[mask_va] = det_em["eta_glmm"].to_numpy()
        oof_em_vis_var[mask_va] = det_em["var_glmm"].to_numpy()

        em_vis_lr_glmm = CrossCulturalGLMM(**em_kw, low_rank=7).fit(
            tr_shares_f, all_annotations_df=tr_ann_f, prior_probs_df=inner_vis_prior
        )
        oof_em_vis_lr_glmm[mask_va] = em_vis_lr_glmm.predict_triples(va_triples, prior_probs_df=va_vis_grid)

        # Multi-Source Cultural Affinity Models
        pure_aff = MultiSourceAffinityModel().fit(tr_shares_f, all_annotations_df=tr_ann_f, prior_probs_df=None)
        oof_pure_aff[mask_va] = pure_aff.predict_triples(va_triples, prior_probs_df=None)

        vis_aff = MultiSourceAffinityModel().fit(tr_shares_f, all_annotations_df=tr_ann_f, prior_probs_df=inner_vis_prior)
        oof_vis_aff[mask_va] = vis_aff.predict_triples(va_triples, prior_probs_df=va_vis_grid)

        # Set-Conditioned Artwork-Aware Cross-Attention Neural Transfer Network!
        tr_p_map = {p: i for i, p in enumerate(tr_share_paintings)}
        va_p_map = {p: i for i, p in enumerate(va_share_paintings)}

        tr_vis_mat = np.full((len(tr_share_paintings), 28), 0.70, dtype=np.float32)
        for row in inner_vis_prior.itertuples(index=False):
            pi = tr_p_map.get(row.painting)
            li = L2I.get(row.language)
            if pi is not None and li is not None:
                tr_vis_mat[pi, li] = float(row.p_prior)
        tr_emo8_mat = np.stack([inner_emo8_map[p] for p in tr_share_paintings], axis=0)

        va_vis_mat = np.full((len(va_share_paintings), 28), 0.70, dtype=np.float32)
        for row in va_vis_grid.itertuples(index=False):
            pi = va_p_map.get(row.painting)
            li = L2I.get(row.language)
            if pi is not None and li is not None:
                va_vis_mat[pi, li] = float(row.p_prior)
        va_emo8_mat = np.stack([va_emo8_map[p] for p in va_share_paintings], axis=0)

        mnet_f = MaskedCulturalTransferNet(n_seeds=2, epochs=65, seed=seed + 100 * f)
        mnet_f.fit_one_fold(
            tr_share_paintings, tr_shares_f, tr_vis_mat, tr_emo8_mat,
            va_share_paintings, va_shares_f, va_vis_mat, va_emo8_mat,
            visual_bundle, fold_seed=seed + 100 * f,
        )
        oof_masked_net[mask_va] = mnet_f.predict_triples(va_triples, va_vis_grid, va_emo8_map, visual_bundle)
        masked_nets.append(mnet_f)

        if verbose:
            print(f"[CV] Fold {f + 1}/{n_splits} completed in {time.time() - f_t0:.1f}s", flush=True)

    full_oof_vis_grid = pd.concat(oof_vis_prior_frames, ignore_index=True)

    # ------------------------------------------------------------------
    # Step 3: Fit Full-Split Base Models on 100% of fit_ann (using full_oof_vis_grid for residual Sigma!)
    # ------------------------------------------------------------------
    full_pure_glmm = CrossCulturalGLMM(**pg_kw).fit(fit_shares, all_annotations_df=fit_ann, prior_probs_df=None)
    full_lr_glmm = CrossCulturalGLMM(**pg_kw, low_rank=6).fit(fit_shares, all_annotations_df=fit_ann, prior_probs_df=None)
    full_vis_glmm = CrossCulturalGLMM(**vg_kw).fit(fit_shares, all_annotations_df=fit_ann, prior_probs_df=full_oof_vis_grid)
    full_vis_lr_glmm = CrossCulturalGLMM(**vg_kw, low_rank=7).fit(
        fit_shares, all_annotations_df=fit_ann, prior_probs_df=full_oof_vis_grid
    )
    full_em_vis_glmm = CrossCulturalGLMM(**em_kw).fit(
        fit_shares, all_annotations_df=fit_ann, prior_probs_df=full_oof_vis_grid
    )
    full_em_vis_lr_glmm = CrossCulturalGLMM(**em_kw, low_rank=7).fit(
        fit_shares, all_annotations_df=fit_ann, prior_probs_df=full_oof_vis_grid
    )
    full_pure_aff = MultiSourceAffinityModel().fit(fit_shares, all_annotations_df=fit_ann, prior_probs_df=None)
    full_vis_aff = MultiSourceAffinityModel().fit(
        fit_shares, all_annotations_df=fit_ann, prior_probs_df=full_oof_vis_grid
    )
    full_vpack = _fit_visual_prior_pack(
        fit_ann, fit_all_agg, visual_bundle, catalog_df, backbone_mode=backbone_mode, seed=seed
    )

    # ------------------------------------------------------------------
    # Step 4: Fit 4 Diverse 5-Fold Residual Meta-Learners (LightGBM, CatBoost, XGBoost, Neural MLP)
    # ------------------------------------------------------------------
    gbdt = ResidualCulturalGBDT().fit_aux(fit_ann, fit_shares, full_pure_glmm, visual_bundle)
    pure_det_all = pd.DataFrame({"q_glmm": oof_pure_glmm, "eta_glmm": oof_pure_eta, "var_glmm": oof_pure_var})
    vis_det_all = pd.DataFrame({"q_glmm": oof_vis_glmm, "eta_glmm": oof_vis_eta, "var_glmm": oof_vis_var})
    em_det_all = pd.DataFrame({"q_glmm": oof_em_vis_glmm, "eta_glmm": oof_em_vis_eta, "var_glmm": oof_em_vis_var})

    meta_df, X_meta, base_logits, inv_idx = gbdt.build_scenario_target_table(
        sim_triples,
        pure_det_all,
        vis_det_all,
        oof_pure_aff,
        oof_vis_aff,
        full_oof_vis_grid,
        visual_bundle,
        em_vis_details=em_det_all,
        q_masked_net=oof_masked_net,
        emo8_map=oof_emo8_map,
    )
    t_meta = time.time()
    oof_lgb_scen = gbdt.fit_cv_boosters(meta_df, X_meta, base_logits, fold_map, n_splits=n_splits)
    oof_lgb = oof_lgb_scen[inv_idx]

    catb = ResidualCulturalCatBoost(random_state=seed)
    oof_cat_scen = catb.fit_cv_models(meta_df, X_meta, base_logits, fold_map, n_splits=n_splits)
    oof_cat = oof_cat_scen[inv_idx]

    xgbm = ResidualCulturalXGBoost(random_state=seed)
    oof_xgb_scen = xgbm.fit_cv_models(meta_df, X_meta, base_logits, fold_map, n_splits=n_splits)
    oof_xgb = oof_xgb_scen[inv_idx]

    mlp = ResidualCulturalMLP(seed=seed)
    oof_mlp_scen = mlp.fit_cv_models(meta_df, X_meta, base_logits, fold_map, n_splits=n_splits)
    oof_mlp = oof_mlp_scen[inv_idx]

    if verbose:
        print(
            f"[CV] Fitted 5-fold Residual LightGBM + CatBoost + XGBoost + Neural MLP in {time.time() - t_meta:.1f}s",
            flush=True,
        )

    # ------------------------------------------------------------------
    # Step 5: Simplex-Constrained Calibrated Hybrid Opinion Pool over the 5 Strongest Stage-2 Families
    #         (Stage-1 GLMM, Laplace-EM GLMM, Affinity & Multi-Backbone Vision already feed into all 5!)
    # ------------------------------------------------------------------
    candidate_models = {
        "masked_transfer_net": oof_masked_net,
        "residual_lightgbm": oof_lgb,
        "residual_catboost": oof_cat,
        "residual_xgboost": oof_xgb,
        "residual_mlp": oof_mlp,
    }

    oof_ens_nested = np.zeros(N, dtype=np.float64)
    for f in range(n_splits):
        m_tr = triple_folds != f
        m_va = triple_folds == f
        ens_f = CalibratedST2Ensemble(diversity_l2=3e-4).fit(
            sim_triples.loc[m_tr].reset_index(drop=True),
            {k: v[m_tr] for k, v in candidate_models.items()},
        )
        oof_ens_nested[m_va] = ens_f.predict({k: v[m_va] for k, v in candidate_models.items()})

    full_ensemble = CalibratedST2Ensemble(diversity_l2=3e-4).fit(sim_triples, candidate_models)

    eval_catalog = {
        "00_copy_source": sim_triples["source_p_positive"].to_numpy(),
        "01_official_blend_055": oof_baseline,
        "02_knn_visual_only": oof_knn_only,
        "03_emo8_visual_only": oof_emo8_only,
        "04_rkhs_visual_only": oof_rkhs_only,
        "05_blended_visual_only": oof_vis_only,
        "06_pure_glmm": oof_pure_glmm,
        "07_vis_affinity": oof_vis_aff,
        "08_vis_glmm_full": oof_vis_glmm,
        "09_em_vis_glmm_full": oof_em_vis_glmm,
        "10_em_vis_glmm_lowrank": oof_em_vis_lr_glmm,
        "11_masked_transfer_net": oof_masked_net,
        "12_residual_mlp": oof_mlp,
        "13_residual_xgboost": oof_xgb,
        "14_residual_catboost": oof_cat,
        "15_residual_lightgbm": oof_lgb,
        "16_calibrated_ensemble_oof": oof_ens_nested,
    }
    rows = []
    for name, q_arr in eval_catalog.items():
        ev = evaluate_st2(sim_triples, q_arr)
        rows.append(
            {
                "model": name,
                "hier_log_loss": round(ev.hierarchical_log_loss, 5),
                "flat_log_loss": round(ev.flat_log_loss, 5),
                "hier_jsd": round(ev.hierarchical_jsd, 5),
                "shift_pearson_r": round(ev.shift_pearson_r, 5),
            }
        )
    cv_summary_df = pd.DataFrame(rows)
    if verbose:
        print(f"\n=== 5-Fold Painting-Level Out-of-Fold CV ({N:,} triples, {time.time() - t0:.1f}s) ===", flush=True)
        print(cv_summary_df.to_string(index=False), flush=True)
        print("\nCalibrated Ensemble Weights:", json.dumps(full_ensemble.summary_dict(), indent=2), flush=True)

    return {
        "cv_summary_df": cv_summary_df,
        "vpack": full_vpack,
        "pure_glmm": full_pure_glmm,
        "lr_glmm": full_lr_glmm,
        "vis_glmm": full_vis_glmm,
        "vis_lr_glmm": full_vis_lr_glmm,
        "em_vis_glmm": full_em_vis_glmm,
        "em_vis_lr_glmm": full_em_vis_lr_glmm,
        "pure_aff": full_pure_aff,
        "vis_aff": full_vis_aff,
        "masked_nets": masked_nets,
        "gbdt": gbdt,
        "catb": catb,
        "xgbm": xgbm,
        "mlp": mlp,
        "ensemble": full_ensemble,
        "fit_shares": fit_shares,
    }


def predict_test_triples(
    models_bundle: dict,
    test_df: pd.DataFrame,
    visual_bundle: dict[str, np.ndarray],
    catalog_df: pd.DataFrame,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Generate final ensemble and component predictions for a phase input file (`st2_test.csv`)."""
    test_paintings = sorted(test_df["painting"].unique())
    vis_grid, _vis_mat, emo8_map = _predict_visual_prior_pack(
        models_bundle["vpack"], test_paintings, visual_bundle, catalog_df
    )

    tgt_vis = test_df[["painting", "target_language"]].merge(
        vis_grid, left_on=["painting", "target_language"], right_on=["painting", "language"], how="left"
    )
    q_vis_only = tgt_vis["p_prior"].to_numpy(dtype=np.float64)

    det_pure = models_bundle["pure_glmm"].predict_triples(test_df, prior_probs_df=None, return_details=True)
    q_pure_glmm = det_pure["q_glmm"].to_numpy()
    q_lr_glmm = models_bundle["lr_glmm"].predict_triples(test_df, prior_probs_df=None)

    det_vis = models_bundle["vis_glmm"].predict_triples(test_df, prior_probs_df=vis_grid, return_details=True)
    q_vis_glmm = det_vis["q_glmm"].to_numpy()
    q_vis_lr_glmm = models_bundle["vis_lr_glmm"].predict_triples(test_df, prior_probs_df=vis_grid)

    det_em = models_bundle["em_vis_glmm"].predict_triples(test_df, prior_probs_df=vis_grid, return_details=True)
    q_em_glmm = det_em["q_glmm"].to_numpy()
    q_em_lr_glmm = models_bundle["em_vis_lr_glmm"].predict_triples(test_df, prior_probs_df=vis_grid)

    q_pure_aff = models_bundle["pure_aff"].predict_triples(test_df, prior_probs_df=None)
    q_vis_aff = models_bundle["vis_aff"].predict_triples(test_df, prior_probs_df=vis_grid)

    q_masked_net = np.mean(
        [
            mnet.predict_triples(test_df, vis_grid, emo8_map, visual_bundle)
            for mnet in models_bundle["masked_nets"]
        ],
        axis=0,
    )

    _meta, X_test, base_logits, inv_idx = models_bundle["gbdt"].build_scenario_target_table(
        test_df,
        det_pure,
        det_vis,
        q_pure_aff,
        q_vis_aff,
        vis_grid[["painting", "language", "p_prior"]],
        visual_bundle,
        em_vis_details=det_em,
        q_masked_net=q_masked_net,
        emo8_map=emo8_map,
    )
    q_lgb = models_bundle["gbdt"].predict(X_test, base_logits)[inv_idx]
    q_cat = models_bundle["catb"].predict(X_test, base_logits)[inv_idx]
    q_xgb = models_bundle["xgbm"].predict(X_test, base_logits)[inv_idx]
    q_mlp = models_bundle["mlp"].predict(X_test, base_logits)[inv_idx]

    cand_preds = {
        "masked_transfer_net": q_masked_net,
        "residual_lightgbm": q_lgb,
        "residual_catboost": q_cat,
        "residual_xgboost": q_xgb,
        "residual_mlp": q_mlp,
    }
    q_final = np.round(models_bundle["ensemble"].predict(cand_preds), 6)

    all_components = {
        "vis_only": q_vis_only,
        "pure_glmm": q_pure_glmm,
        "lowrank_glmm": q_lr_glmm,
        "vis_affinity": q_vis_aff,
        "vis_glmm_full": q_vis_glmm,
        "vis_glmm_lowrank": q_vis_lr_glmm,
        "em_vis_glmm_full": q_em_glmm,
        "em_vis_glmm_lowrank": q_em_lr_glmm,
        "masked_transfer_net": q_masked_net,
        "residual_mlp": q_mlp,
        "residual_xgboost": q_xgb,
        "residual_catboost": q_cat,
        "residual_lightgbm": q_lgb,
        "final_ensemble": q_final,
    }
    return q_final, all_components


def run_phase(phase: str = "dev", out_root: Path | None = None) -> dict:
    """Execute full training, validation, prediction, and Codabench zip packaging for `dev` or `test`."""
    assert phase in {"dev", "test"}, f"phase must be 'dev' or 'test', got {phase}"
    out_base = out_root or (REPO_ROOT / "st2" / "results")

    input_csv = PHASE_INPUTS_DIR / phase / "st2_test.csv"
    if not input_csv.exists():
        raise FileNotFoundError(f"Phase input file not found: {input_csv}")
    test_df = pd.read_csv(input_csv)
    test_df["painting"] = test_df["painting"].astype(str).str.strip()
    print(f"[ST2] Loaded {len(test_df):,} triples ({test_df['painting'].nunique()} artworks) from {input_csv}", flush=True)

    ann = load_annotations()
    st3_csv = PHASE_INPUTS_DIR / phase / "st3_test.csv"
    if st3_csv.exists():
        st3_df = pd.read_csv(st3_csv)
        if {"painting", "image"}.issubset(st3_df.columns):
            extra_cat = pd.DataFrame(
                {
                    "painting": st3_df["painting"].astype(str).str.strip(),
                    "image_name": st3_df["image"].astype(str).str.strip(),
                    "art_style": st3_df["image"].astype(str).str.strip().str.split("/").str[0],
                }
            ).drop_duplicates()
            ann_for_cat = pd.concat([ann[["painting", "image_name", "art_style"]], extra_cat], ignore_index=True)
        else:
            ann_for_cat = ann
    else:
        ann_for_cat = ann

    catalog_df = build_painting_catalog(annotations_df=ann_for_cat)
    visual_bundle = load_or_extract_visual_features(catalog_df)

    if phase == "dev":
        fit_ann = ann[ann["split"] == "train"].reset_index(drop=True)
        pub_source_only = False
        print(
            f"[ST2] Phase=dev -> Training strictly on `train` split ({fit_ann['painting'].nunique()} paintings, {len(fit_ann):,} captions)",
            flush=True,
        )
    else:
        fit_ann = ann.reset_index(drop=True)
        pub_source_only = True
        print(
            f"[ST2] Phase=test -> Training on `train + val` combined ({fit_ann['painting'].nunique()} paintings, {len(fit_ann):,} captions)",
            flush=True,
        )

    models_bundle = fit_cv_and_models(
        fit_ann,
        catalog_df,
        visual_bundle,
        n_splits=5,
        n_repeats=3,
        seed=42,
        public_only_as_source=pub_source_only,
        verbose=True,
    )

    q_final, comp_preds = predict_test_triples(models_bundle, test_df, visual_bundle, catalog_df)

    phase_dir = out_base / phase
    phase_dir.mkdir(parents=True, exist_ok=True)
    pred_csv_path = phase_dir / "predictions.csv"

    sub_df = test_df[["painting", "source_language", "target_language"]].copy()
    sub_df["p_positive"] = q_final
    sub_df.to_csv(pred_csv_path, index=False)

    zip_path = out_base / f"st2_{phase}_submission.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(pred_csv_path, arcname="predictions.csv")

    verify_submission_zip(zip_path, test_df)
    print(f"\n[ST2] Verified and wrote Codabench submission -> {zip_path} ({os.path.getsize(zip_path):,} bytes)", flush=True)

    models_bundle["cv_summary_df"].to_csv(phase_dir / "cv_summary.csv", index=False)
    with open(phase_dir / "ensemble_config.json", "w", encoding="utf-8") as fh:
        json.dump(models_bundle["ensemble"].summary_dict(), fh, indent=2)

    dev_eval_df = None
    if phase == "dev":
        val_shares = aggregate_shares(ann[ann["split"] == "val"], min_annotators=5)
        gold_dev = test_df.merge(
            val_shares[["painting", "language", "k", "n"]],
            left_on=["painting", "target_language"],
            right_on=["painting", "language"],
            how="inner",
        ).rename(columns={"k": "k_target", "n": "n_target"})

        tr_sh = models_bundle["fit_shares"]
        prior_tr = tr_sh.groupby("language")["k"].sum() / tr_sh.groupby("language")["n"].sum()
        overall_tr = tr_sh["k"].sum() / tr_sh["n"].sum()

        bench = {
            "00_copy_source": gold_dev["source_p_positive"].to_numpy(),
            "01_predict_0.5": np.full(len(gold_dev), 0.5),
            "02_target_prior_only": gold_dev["target_language"].map(prior_tr).fillna(overall_tr).to_numpy(),
            "03_official_baseline_blend": np.round(
                0.55 * gold_dev["source_p_positive"].to_numpy()
                + 0.45 * gold_dev["target_language"].map(prior_tr).fillna(overall_tr).to_numpy(),
                6,
            ),
            "04_visual_only": comp_preds["vis_only"],
            "05_pure_glmm": comp_preds["pure_glmm"],
            "06_vis_affinity": comp_preds["vis_affinity"],
            "07_vis_glmm_full": comp_preds["vis_glmm_full"],
            "08_em_vis_glmm_full": comp_preds["em_vis_glmm_full"],
            "09_em_vis_glmm_lowrank": comp_preds["em_vis_glmm_lowrank"],
            "10_masked_transfer_net": comp_preds["masked_transfer_net"],
            "11_residual_mlp": comp_preds["residual_mlp"],
            "12_residual_xgboost": comp_preds["residual_xgboost"],
            "13_residual_catboost": comp_preds["residual_catboost"],
            "14_residual_lightgbm": comp_preds["residual_lightgbm"],
            "15_FINAL_ENSEMBLE": comp_preds["final_ensemble"],
        }
        dev_rows = []
        final_ev = None
        base_ev = None
        for b_name, b_q in bench.items():
            ev = evaluate_st2(gold_dev, b_q)
            if b_name == "15_FINAL_ENSEMBLE":
                final_ev = ev
            if b_name == "03_official_baseline_blend":
                base_ev = ev
            dev_rows.append(
                {
                    "system": b_name,
                    "hier_log_loss": round(ev.hierarchical_log_loss, 4),
                    "flat_log_loss": round(ev.flat_log_loss, 4),
                    "hier_jsd": round(ev.hierarchical_jsd, 4),
                    "shift_pearson_r": round(ev.shift_pearson_r, 4),
                }
            )
        dev_eval_df = pd.DataFrame(dev_rows)
        dev_eval_df.to_csv(phase_dir / "heldout_dev_benchmark.csv", index=False)

        if final_ev is not None and base_ev is not None:
            per_lang = final_ev.per_target.merge(
                base_ev.per_target[["target_language", "log_loss"]].rename(columns={"log_loss": "baseline_log_loss"}),
                on="target_language",
            )
            per_lang["gain_bits"] = per_lang["baseline_log_loss"] - per_lang["log_loss"]
            per_lang.to_csv(phase_dir / "heldout_dev_per_language.csv", index=False)

        print("\n=== Held-Out Development Split (`val`, 83 unseen paintings, 2,320 triples) ===", flush=True)
        print(dev_eval_df.to_string(index=False), flush=True)
        if final_ev is not None and base_ev is not None:
            wins = int((per_lang["gain_bits"] > 0).sum())
            print(f"\nPer-language wins vs Official Baseline: {wins}/{len(per_lang)} languages improved!", flush=True)
            print(
                per_lang[["target_language", "n_paintings", "n_partners", "baseline_log_loss", "log_loss", "gain_bits"]]
                .round(4)
                .to_string(index=False),
                flush=True,
            )

    return {
        "zip_path": zip_path,
        "pred_csv_path": pred_csv_path,
        "cv_summary": models_bundle["cv_summary_df"],
        "dev_benchmark": dev_eval_df,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="ArtEmotion-28 ST2 Pro v3 Multimodal Cross-Cultural Pipeline")
    parser.add_argument("--phase", default="dev", choices=["dev", "test"], help="Competition phase: dev or test")
    parser.add_argument("--out-dir", default=None, help="Optional custom output directory")
    args = parser.parse_args()
    out_root = Path(args.out_dir) if args.out_dir else None
    run_phase(phase=args.phase, out_root=out_root)


if __name__ == "__main__":
    main()
