"""Residual-Boosted Multimodal Cross-Cultural Tree Models (LightGBM, CatBoost, XGBoost) for ST2 Pro v3.

All three tree families operate at the unique `(scenario_id, target_language)` level using exact
residual anchoring (`init_score` / `baseline` / `base_margin`) over our calibrated Bayesian GLMM +
MaskedCrossAttention anchor log-odds, learning non-linear cross-cultural adjustments from:
  - Visual GLMM (Delta-method & Exact Laplace-EM) + Pure GLMM + Multi-Source Affinity + MaskedTransferNet
  - Cross-source cultural disagreement / polarization among revealed languages
  - Same-region and same-language-family revealed partner shifts + Bayesian expected counts E[n_s | lang, p_s]
  - Predicted 8-emotion cultural distributions E_hat(a, target), E_hat(a, sources), and 8-emotion shift vector!
  - Artwork-level 28-language visual polarization & target percentile rank
  - Multi-backbone visual SVD (CLIP + SigLIP + SigLIP-2 + DINOv2 [+ CLIP-L/14]), probes, and color aesthetics
  - Target language, region, and family categorical features (strongly regularized).
"""
from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from catboost import CatBoostClassifier, Pool
from sklearn.decomposition import TruncatedSVD

from st2.data import (
    EIGHT_EMOTIONS,
    LANGUAGE_FAMILIES,
    LANGUAGE_REGIONS,
    fit_lang_n_priors,
    infer_source_counts_bayes,
)
from st2.models_glmm import logit, sigmoid

ALL_28_LANGUAGES = sorted(LANGUAGE_REGIONS.keys())
ALL_REGIONS = sorted(set(LANGUAGE_REGIONS.values()))
ALL_FAMILIES = sorted(set(LANGUAGE_FAMILIES.values()))
L2I = {l: i for i, l in enumerate(ALL_28_LANGUAGES)}
R2I = {r: i for i, r in enumerate(ALL_REGIONS)}
F2I = {f: i for i, f in enumerate(ALL_FAMILIES)}


class CulturalLanguageProfiler:
    """Extracts leak-free per-language 8-emotion profiles & internal consensus stats from train annotations."""

    def __init__(self) -> None:
        self.profile_map_: dict[str, np.ndarray] = {}
        self.default_profile_: np.ndarray = np.zeros(10, dtype=np.float64)

    def fit(self, train_annotations: pd.DataFrame, train_shares: pd.DataFrame) -> "CulturalLanguageProfiler":
        emo_counts_global = train_annotations["emotion"].value_counts()
        total_global = max(float(len(train_annotations)), 1.0)
        global_8 = np.array([emo_counts_global.get(e, 0.0) / total_global for e in EIGHT_EMOTIONS], dtype=np.float64)

        global_p = float(train_shares["k"].sum() / max(train_shares["n"].sum(), 1.0))
        global_pol = float(np.mean(train_shares["p"] * (1.0 - train_shares["p"])))
        self.default_profile_ = np.r_[global_p, global_pol, global_8]

        emo_piv = (
            train_annotations.groupby(["language", "emotion"])
            .size()
            .unstack(fill_value=0)
            .reindex(columns=EIGHT_EMOTIONS, fill_value=0)
        )
        pol_by_lang = (
            train_shares.assign(pol=train_shares["p"] * (1.0 - train_shares["p"]))
            .groupby("language")["pol"]
            .agg(["mean", "count"])
        )
        p_by_lang = train_shares.groupby("language").agg(k=("k", "sum"), n=("n", "sum"))

        all_langs = set(LANGUAGE_REGIONS.keys()) | set(train_annotations["language"].unique())
        for lang in all_langs:
            if lang in emo_piv.index:
                cnts = emo_piv.loc[lang].to_numpy(dtype=np.float64)
                tot = float(cnts.sum())
                emo_vec = (cnts + 20.0 * global_8) / (tot + 20.0)
            else:
                emo_vec = global_8.copy()

            if lang in p_by_lang.index:
                kl, nl = float(p_by_lang.loc[lang, "k"]), float(p_by_lang.loc[lang, "n"])
                p_mean = (kl + 15.0 * global_p) / (nl + 15.0)
            else:
                p_mean = global_p

            if lang in pol_by_lang.index:
                pm, pc = float(pol_by_lang.loc[lang, "mean"]), float(pol_by_lang.loc[lang, "count"])
                pol = (pc * pm + 15.0 * global_pol) / (pc + 15.0)
            else:
                pol = global_pol

            self.profile_map_[lang] = np.r_[p_mean, pol, emo_vec]
        return self

    def get(self, lang: str) -> np.ndarray:
        return self.profile_map_.get(lang, self.default_profile_)


def _expand_binomial_rows(
    X: np.ndarray,
    base_logits: np.ndarray,
    k_arr: np.ndarray,
    n_arr: np.ndarray,
    lang_mult: np.ndarray,
    idxs: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Expand fractional Binomial targets (k/n) into exact weighted binary rows (exact log-loss gradient!)."""
    w_pos = (k_arr[idxs] / n_arr[idxs]) * lang_mult[idxs]
    w_neg = ((n_arr[idxs] - k_arr[idxs]) / n_arr[idxs]) * lang_mult[idxs]
    pm = w_pos > 0
    nm = w_neg > 0
    X_sub = np.vstack([X[idxs][pm], X[idxs][nm]])
    y_sub = np.r_[np.ones(pm.sum(), dtype=np.float64), np.zeros(nm.sum(), dtype=np.float64)]
    w_sub = np.r_[w_pos[pm], w_neg[nm]]
    init_sub = np.r_[base_logits[idxs][pm], base_logits[idxs][nm]]
    return X_sub, y_sub, w_sub, init_sub


def _compute_lang_mult(meta_df: pd.DataFrame) -> np.ndarray:
    lang_counts = meta_df["target_language"].value_counts().to_dict()
    mean_cnt = float(np.mean(list(lang_counts.values())))
    return np.array(
        [np.clip(np.sqrt(mean_cnt / max(lang_counts[l], 10)), 0.5, 2.5) for l in meta_df["target_language"]],
        dtype=np.float64,
    )


class ResidualCulturalGBDT:
    """LightGBM residual booster & shared scenario-target feature builder for ST2 Pro v3."""

    def __init__(
        self,
        n_svd: int = 6,
        learning_rate: float = 0.025,
        num_leaves: int = 12,
        max_depth: int = 4,
        min_child_samples: int = 120,
        subsample: float = 0.80,
        colsample_bytree: float = 0.60,
        reg_alpha: float = 3.5,
        reg_lambda: float = 18.0,
        n_estimators: int = 400,
        random_state: int = 42,
    ) -> None:
        self.n_svd = n_svd
        self.learning_rate = learning_rate
        self.num_leaves = num_leaves
        self.max_depth = max_depth
        self.min_child_samples = min_child_samples
        self.subsample = subsample
        self.colsample_bytree = colsample_bytree
        self.reg_alpha = reg_alpha
        self.reg_lambda = reg_lambda
        self.n_estimators = n_estimators
        self.random_state = random_state

        self.backbone_svds_: dict[str, TruncatedSVD] = {}
        self.profiler_ = CulturalLanguageProfiler()
        self.corr_lookup_: dict[tuple[str, str], float] = {}
        self.lang_baseline_: dict[str, float] = {}
        self.lang_n_priors_: dict[str, dict[int, float]] | None = None
        self.feature_names_: list[str] = []
        self.boosters_: list[lgb.Booster] = []

    def fit_aux(
        self,
        train_annotations: pd.DataFrame,
        train_shares: pd.DataFrame,
        pure_glmm,
        visual_bundle: dict[str, np.ndarray],
    ) -> "ResidualCulturalGBDT":
        """Fit leak-free language profiles, correlation lookup, and multi-backbone SVDs strictly on train paintings."""
        self.profiler_.fit(train_annotations, train_shares)
        self.lang_n_priors_ = fit_lang_n_priors(train_shares)
        for i, li in enumerate(pure_glmm.languages_):
            self.lang_baseline_[li] = float(sigmoid(pure_glmm.alpha_logit_[i]))
            d_i = np.sqrt(max(pure_glmm.sigma_[i, i], 1e-8))
            for j, lj in enumerate(pure_glmm.languages_):
                d_j = np.sqrt(max(pure_glmm.sigma_[j, j], 1e-8))
                self.corr_lookup_[(li, lj)] = float(pure_glmm.sigma_[i, j] / (d_i * d_j))

        tr_paintings = set(train_annotations["painting"].unique())
        mask_p = np.array([str(p) in tr_paintings for p in visual_bundle["paintings"]], dtype=bool)
        self.backbone_svds_ = {}
        for bb in ("clip_image", "siglip_image", "siglip2_image", "dinov2_cls", "clip_large_image"):
            if bb in visual_bundle:
                self.backbone_svds_[bb] = TruncatedSVD(n_components=self.n_svd, random_state=self.random_state).fit(
                    visual_bundle[bb][mask_p]
                )
        return self

    def build_scenario_target_table(
        self,
        triples_df: pd.DataFrame,
        pure_details: pd.DataFrame,
        vis_details: pd.DataFrame,
        q_aff_pure: np.ndarray,
        q_aff_vis: np.ndarray,
        vis_prior_df: pd.DataFrame,
        visual_bundle: dict[str, np.ndarray],
        em_vis_details: pd.DataFrame | None = None,
        q_masked_net: np.ndarray | None = None,
        emo8_map: dict[str, np.ndarray] | None = None,
    ) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray]:
        """Collapse `triples_df` to unique `(scenario_id, target_language)` rows + feature matrix + base_logit."""
        group_col = "scenario_id" if "scenario_id" in triples_df.columns else "painting"
        paintings = triples_df["painting"].to_numpy()
        srcs = triples_df["source_language"].to_numpy()
        tgts = triples_df["target_language"].to_numpy()
        src_ps = triples_df["source_p_positive"].to_numpy(dtype=np.float64)

        has_gold = {"k_target", "n_target"}.issubset(triples_df.columns)
        k_tgts = triples_df["k_target"].to_numpy(dtype=np.float64) if has_gold else None
        n_tgts = triples_df["n_target"].to_numpy(dtype=np.float64) if has_gold else None

        svd_parts = [svd.transform(visual_bundle[bb]) for bb, svd in self.backbone_svds_.items()]
        svd_all = np.hstack(svd_parts)
        probes_all = visual_bundle["clip_probes"]
        colors_all = visual_bundle["color_features"]
        p_vis_idx = {str(p): idx for idx, p in enumerate(visual_bundle["paintings"])}

        vis_prior_map: dict[tuple[str, str], float] = {
            (p, l): float(v)
            for p, l, v in zip(vis_prior_df["painting"], vis_prior_df["language"], vis_prior_df["p_prior"])
        }
        # Painting-level 28-language visual spread statistics
        p_vis_stats: dict[str, tuple[float, float, np.ndarray]] = {}
        for p_name, grp_v in vis_prior_df.groupby("painting", sort=False):
            vals = grp_v["p_prior"].to_numpy(dtype=np.float64)
            p_vis_stats[str(p_name)] = (float(np.std(vals)), float(np.max(vals) - np.min(vals)), np.sort(vals))

        q_gp = pure_details["q_glmm"].to_numpy(dtype=np.float64)
        eta_gp = pure_details["eta_glmm"].to_numpy(dtype=np.float64)
        var_gp = pure_details["var_glmm"].to_numpy(dtype=np.float64)

        q_gv = vis_details["q_glmm"].to_numpy(dtype=np.float64)
        eta_gv = vis_details["eta_glmm"].to_numpy(dtype=np.float64)
        var_gv = vis_details["var_glmm"].to_numpy(dtype=np.float64)

        has_em = em_vis_details is not None
        q_em = em_vis_details["q_glmm"].to_numpy(dtype=np.float64) if has_em else q_gv
        eta_em = em_vis_details["eta_glmm"].to_numpy(dtype=np.float64) if has_em else eta_gv
        var_em = em_vis_details["var_glmm"].to_numpy(dtype=np.float64) if has_em else var_gv

        has_mn = q_masked_net is not None
        q_mn = np.asarray(q_masked_net, dtype=np.float64) if has_mn else q_gv

        has_e8 = emo8_map is not None
        default_e8 = np.full(8, 1.0 / 8.0, dtype=np.float64)

        scen_indices = triples_df.groupby(group_col, sort=False).indices
        meta_rows: list[dict] = []
        feat_rows: list[np.ndarray] = []
        base_logits: list[float] = []
        inv_idx = np.zeros(len(triples_df), dtype=int)

        for gid, r_idxs in scen_indices.items():
            painting = paintings[r_idxs[0]]
            v_i = p_vis_idx[painting]
            prb = probes_all[v_i]
            col = colors_all[v_i]
            svd_vec = svd_all[v_i]
            v_std28, v_rng28, v_sorted28 = p_vis_stats.get(painting, (0.10, 0.35, np.array([0.70])))

            prb_summary = np.array(
                [
                    float(np.mean(prb[0:4])),
                    float(np.mean(prb[4:8])),
                    float(np.mean(prb[8:11])),
                    float(0.5 * (prb[11] + prb[12])),
                    float(np.mean([prb[13], prb[14], prb[26]])),
                    float(prb[15]),
                    float(0.5 * (prb[16] + prb[17])),
                    float(0.5 * (prb[21] + prb[22])),
                    float(prb[25]),
                ],
                dtype=np.float64,
            )
            col_summary = np.array([col[0], col[1], col[5], col[7], col[9], col[13]], dtype=np.float64)

            src_map: dict[str, float] = {}
            tgt_first_row: dict[str, int] = {}
            tgt_rows_map: dict[str, list[int]] = {}
            for r in r_idxs:
                src_map[srcs[r]] = src_ps[r]
                tl = tgts[r]
                if tl not in tgt_first_row:
                    tgt_first_row[tl] = r
                    tgt_rows_map[tl] = []
                tgt_rows_map[tl].append(r)

            s_langs = list(src_map.keys())
            s_ps = np.array([src_map[l] for l in s_langs], dtype=np.float64)
            _, s_ns = infer_source_counts_bayes(s_ps, languages=s_langs, lang_n_priors=self.lang_n_priors_)
            s_base = np.array([self.lang_baseline_.get(l, 0.70) for l in s_langs], dtype=np.float64)
            s_vis = np.array([vis_prior_map.get((painting, l), s_base[idx]) for idx, l in enumerate(s_langs)], dtype=np.float64)
            s_res_lang = s_ps - s_base
            s_res_vis = s_ps - s_vis

            n_src = float(len(s_langs))
            tot_n_src = float(np.sum(s_ns))
            src_p_mean = float(np.mean(s_ps))
            src_p_std = float(np.std(s_ps)) if len(s_ps) > 1 else 0.0
            src_p_range = float(np.max(s_ps) - np.min(s_ps))
            src_zero_frac = float(np.mean(s_ps <= 0.01))
            src_one_frac = float(np.mean(s_ps >= 0.99))

            res_lang_mean = float(np.mean(s_res_lang))
            res_lang_std = float(np.std(s_res_lang)) if len(s_ps) > 1 else 0.0
            res_vis_mean = float(np.mean(s_res_vis))
            res_vis_std = float(np.std(s_res_vis)) if len(s_ps) > 1 else 0.0
            s_vis_mean = float(np.mean(s_vis))

            s_regs = [LANGUAGE_REGIONS.get(l, "Other") for l in s_langs]
            s_fams = [LANGUAGE_FAMILIES.get(l, "Other") for l in s_langs]

            # 8-emotion source mean vector on this painting
            e8_p = emo8_map.get(painting) if has_e8 else None
            if e8_p is not None:
                s_e8_idxs = [L2I[l] for l in s_langs if l in L2I]
                src_e8_mean = np.mean(e8_p[s_e8_idxs], axis=0).astype(np.float64) if s_e8_idxs else default_e8
            else:
                src_e8_mean = default_e8

            for tl, r0 in tgt_first_row.items():
                t_reg = LANGUAGE_REGIONS.get(tl, "Other")
                t_fam = LANGUAGE_FAMILIES.get(tl, "Other")
                t_base = self.lang_baseline_.get(tl, 0.70)
                t_vis = vis_prior_map.get((painting, tl), t_base)
                t_vis_rank = float(np.searchsorted(v_sorted28, t_vis) / max(len(v_sorted28), 1))
                t_prof = self.profiler_.get(tl)

                reg_mask = [i for i, rg in enumerate(s_regs) if rg == t_reg]
                fam_mask = [i for i, fm in enumerate(s_fams) if fm == t_fam]
                same_reg_cnt = float(len(reg_mask))
                same_reg_res = float(np.mean(s_res_vis[reg_mask])) if reg_mask else np.nan
                same_fam_cnt = float(len(fam_mask))
                same_fam_res = float(np.mean(s_res_vis[fam_mask])) if fam_mask else np.nan

                corrs = np.array([max(self.corr_lookup_.get((tl, sl), 0.35), 0.01) for sl in s_langs], dtype=np.float64)
                cw = corrs * s_ns
                corr_w_res_vis = float(np.sum(cw * s_res_vis) / np.sum(cw))
                corr_w_res_lang = float(np.sum(cw * s_res_lang) / np.sum(cw))
                top_idx = int(np.argmax(corrs))
                max_corr = float(corrs[top_idx])
                top_res_vis = float(s_res_vis[top_idx])

                if e8_p is not None and tl in L2I:
                    tgt_e8 = e8_p[L2I[tl]].astype(np.float64)
                else:
                    tgt_e8 = default_e8
                diff_e8 = tgt_e8 - src_e8_mean

                # Calibrated multi-family anchor probability (weighted by 5F-CV strength!)
                q_anchor = np.clip(
                    0.42 * q_gv[r0] + 0.34 * q_mn[r0] + 0.12 * q_em[r0] + 0.08 * q_aff_vis[r0] + 0.04 * q_gp[r0],
                    0.015,
                    0.985,
                )
                b_logit = float(logit(q_anchor))

                core_scalars = np.array(
                    [
                        q_gv[r0],
                        eta_gv[r0],
                        var_gv[r0],
                        q_em[r0],
                        eta_em[r0],
                        var_em[r0],
                        eta_em[r0] - eta_gv[r0],
                        q_mn[r0],
                        float(logit(np.clip(q_mn[r0], 0.015, 0.985))),
                        q_mn[r0] - q_em[r0],
                        q_gp[r0],
                        eta_gp[r0],
                        var_gp[r0],
                        eta_gv[r0] - eta_gp[r0],
                        q_aff_vis[r0],
                        q_aff_pure[r0],
                        t_vis,
                        float(logit(np.clip(t_vis, 0.015, 0.985))),
                        t_vis - s_vis_mean,
                        t_vis - t_base,
                        v_std28,
                        v_rng28,
                        t_vis_rank,
                        n_src,
                        tot_n_src,
                        src_p_mean,
                        src_p_std,
                        src_p_range,
                        src_zero_frac,
                        src_one_frac,
                        res_lang_mean,
                        res_lang_std,
                        res_vis_mean,
                        res_vis_std,
                        same_reg_cnt,
                        same_reg_res,
                        same_fam_cnt,
                        same_fam_res,
                        corr_w_res_vis,
                        corr_w_res_lang,
                        max_corr,
                        top_res_vis,
                    ],
                    dtype=np.float64,
                )
                cat_ids = np.array(
                    [
                        float(L2I.get(tl, 0)),
                        float(R2I.get(t_reg, 0)),
                        float(F2I.get(t_fam, 0)),
                    ],
                    dtype=np.float64,
                )
                feat = np.concatenate(
                    [core_scalars, t_prof, tgt_e8, diff_e8, prb_summary, col_summary, svd_vec, cat_ids]
                )

                cur_idx = len(feat_rows)
                for rr in tgt_rows_map[tl]:
                    inv_idx[rr] = cur_idx

                row_meta = {"scenario_id": gid, "painting": painting, "target_language": tl}
                if has_gold:
                    row_meta["k_target"] = float(k_tgts[r0])
                    row_meta["n_target"] = float(n_tgts[r0])
                meta_rows.append(row_meta)
                feat_rows.append(feat)
                base_logits.append(b_logit)

        if not self.feature_names_:
            base_names = [
                "q_gv", "eta_gv", "var_gv", "q_em", "eta_em", "var_em", "eta_diff_em_gv",
                "q_mn", "logit_q_mn", "diff_mn_em",
                "q_gp", "eta_gp", "var_gp", "eta_diff_vis_pure",
                "q_aff_vis", "q_aff_pure", "t_vis", "logit_t_vis", "t_vis_minus_s_vis", "t_vis_minus_base",
                "v_std28", "v_rng28", "t_vis_rank",
                "n_src", "tot_n_src", "src_p_mean", "src_p_std", "src_p_range", "src_zero_frac", "src_one_frac",
                "res_lang_mean", "res_lang_std", "res_vis_mean", "res_vis_std",
                "same_reg_cnt", "same_reg_res", "same_fam_cnt", "same_fam_res",
                "corr_w_res_vis", "corr_w_res_lang", "max_corr", "top_res_vis",
            ]
            prof_names = ["t_prof_p", "t_prof_pol"] + [f"t_emo_{e}" for e in EIGHT_EMOTIONS]
            e8_names = [f"vis_e8_tgt_{e}" for e in EIGHT_EMOTIONS] + [f"vis_e8_diff_{e}" for e in EIGHT_EMOTIONS]
            prb_names = [
                "prb_pos", "prb_neg", "prb_joy_nat", "prb_poverty_suff",
                "prb_violence_macabre", "prb_nudity", "prb_religious", "prb_abstract", "prb_winter",
            ]
            col_names = ["lum_mean", "lum_std", "dark_frac", "sat_mean", "red_dom", "colorfulness"]
            svd_names = [f"{bb}_svd_{i}" for bb in self.backbone_svds_.keys() for i in range(self.n_svd)]
            cat_names = ["cat_target_lang", "cat_target_region", "cat_target_family"]
            self.feature_names_ = base_names + prof_names + e8_names + prb_names + col_names + svd_names + cat_names

        return pd.DataFrame(meta_rows), np.vstack(feat_rows), np.array(base_logits, dtype=np.float64), inv_idx

    def fit_cv_boosters(
        self,
        meta_df: pd.DataFrame,
        X: np.ndarray,
        base_logits: np.ndarray,
        painting_fold_map: dict[str, int],
        n_splits: int = 5,
    ) -> np.ndarray:
        """Train 5 out-of-fold residual LightGBM boosters and return OOF probabilities."""
        folds = meta_df["painting"].map(painting_fold_map).to_numpy()
        k_arr = meta_df["k_target"].to_numpy(dtype=np.float64)
        n_arr = meta_df["n_target"].to_numpy(dtype=np.float64)
        lang_mult = _compute_lang_mult(meta_df)
        cat_cols = [X.shape[1] - 3, X.shape[1] - 2, X.shape[1] - 1]

        oof_q = np.zeros(len(meta_df), dtype=np.float64)
        self.boosters_ = []

        params = {
            "objective": "binary",
            "metric": "binary_logloss",
            "learning_rate": self.learning_rate,
            "num_leaves": self.num_leaves,
            "max_depth": self.max_depth,
            "min_child_samples": self.min_child_samples,
            "subsample": self.subsample,
            "subsample_freq": 1,
            "colsample_bytree": self.colsample_bytree,
            "reg_alpha": self.reg_alpha,
            "reg_lambda": self.reg_lambda,
            "cat_smooth": 25.0,
            "verbose": -1,
            "n_jobs": 6,
            "seed": self.random_state,
        }

        for f in range(n_splits):
            tr_idx = np.flatnonzero(folds != f)
            va_idx = np.flatnonzero(folds == f)
            X_tr, y_tr, w_tr, init_tr = _expand_binomial_rows(X, base_logits, k_arr, n_arr, lang_mult, tr_idx)
            X_va, y_va, w_va, init_va = _expand_binomial_rows(X, base_logits, k_arr, n_arr, lang_mult, va_idx)

            dtrain = lgb.Dataset(
                X_tr, label=y_tr, weight=w_tr, init_score=init_tr,
                feature_name=self.feature_names_, categorical_feature=cat_cols,
            )
            dval = lgb.Dataset(
                X_va, label=y_va, weight=w_va, init_score=init_va,
                feature_name=self.feature_names_, categorical_feature=cat_cols, reference=dtrain,
            )
            booster = lgb.train(
                params,
                dtrain,
                num_boost_round=self.n_estimators,
                valid_sets=[dval],
                callbacks=[lgb.early_stopping(stopping_rounds=35, verbose=False)],
            )
            self.boosters_.append(booster)
            oof_q[va_idx] = sigmoid(base_logits[va_idx] + booster.predict(X[va_idx], raw_score=True))

        return oof_q

    def predict(self, X: np.ndarray, base_logits: np.ndarray) -> np.ndarray:
        assert len(self.boosters_) > 0, "ResidualCulturalGBDT boosters not fitted."
        margins = np.mean([b.predict(X, raw_score=True) for b in self.boosters_], axis=0)
        return sigmoid(base_logits + margins)


class ResidualCulturalCatBoost:
    """Oblivious-tree Residual CatBoost anchored at exact baseline log-odds."""

    def __init__(
        self,
        iterations: int = 550,
        learning_rate: float = 0.035,
        depth: int = 5,
        l2_leaf_reg: float = 20.0,
        random_state: int = 42,
    ) -> None:
        self.iterations = iterations
        self.learning_rate = learning_rate
        self.depth = depth
        self.l2_leaf_reg = l2_leaf_reg
        self.random_state = random_state
        self.models_: list[CatBoostClassifier] = []

    @staticmethod
    def _to_df(X: np.ndarray) -> tuple[pd.DataFrame, list[int]]:
        n_c = X.shape[1]
        cat_cols = [n_c - 3, n_c - 2, n_c - 1]
        df = pd.DataFrame(X)
        for c in cat_cols:
            df[c] = df[c].astype(int)
        return df, cat_cols

    def fit_cv_models(
        self,
        meta_df: pd.DataFrame,
        X: np.ndarray,
        base_logits: np.ndarray,
        painting_fold_map: dict[str, int],
        n_splits: int = 5,
    ) -> np.ndarray:
        folds = meta_df["painting"].map(painting_fold_map).to_numpy()
        k_arr = meta_df["k_target"].to_numpy(dtype=np.float64)
        n_arr = meta_df["n_target"].to_numpy(dtype=np.float64)
        lang_mult = _compute_lang_mult(meta_df)

        oof_q = np.zeros(len(meta_df), dtype=np.float64)
        self.models_ = []

        for f in range(n_splits):
            tr_idx = np.flatnonzero(folds != f)
            va_idx = np.flatnonzero(folds == f)
            X_tr, y_tr, w_tr, init_tr = _expand_binomial_rows(X, base_logits, k_arr, n_arr, lang_mult, tr_idx)
            X_va, y_va, w_va, init_va = _expand_binomial_rows(X, base_logits, k_arr, n_arr, lang_mult, va_idx)

            df_tr, cat_cols = self._to_df(X_tr)
            df_va, _ = self._to_df(X_va)
            df_va_raw, _ = self._to_df(X[va_idx])

            p_tr = Pool(df_tr, label=y_tr, weight=w_tr, baseline=init_tr, cat_features=cat_cols)
            p_va = Pool(df_va, label=y_va, weight=w_va, baseline=init_va, cat_features=cat_cols)
            p_pred = Pool(df_va_raw, baseline=base_logits[va_idx], cat_features=cat_cols)

            cb = CatBoostClassifier(
                loss_function="Logloss",
                eval_metric="Logloss",
                iterations=self.iterations,
                learning_rate=self.learning_rate,
                depth=self.depth,
                l2_leaf_reg=self.l2_leaf_reg,
                random_strength=1.5,
                subsample=0.80,
                rsm=0.65,
                thread_count=6,
                random_seed=self.random_state + f,
                verbose=False,
            )
            cb.fit(p_tr, eval_set=p_va, early_stopping_rounds=40, verbose=False)
            self.models_.append(cb)
            oof_q[va_idx] = cb.predict_proba(p_pred)[:, 1]

        return oof_q

    def predict(self, X: np.ndarray, base_logits: np.ndarray) -> np.ndarray:
        assert len(self.models_) > 0, "ResidualCulturalCatBoost not fitted."
        df_q, cat_cols = self._to_df(X)
        p_q = Pool(df_q, baseline=base_logits, cat_features=cat_cols)
        raw_logits = np.mean([m.predict(p_q, prediction_type="RawFormulaVal") for m in self.models_], axis=0)
        return sigmoid(raw_logits)


class ResidualCulturalXGBoost:
    """Depth-regularized Residual XGBoost anchored at exact base_margin log-odds."""

    def __init__(
        self,
        n_estimators: int = 400,
        learning_rate: float = 0.025,
        max_depth: int = 4,
        min_child_weight: float = 65.0,
        subsample: float = 0.80,
        colsample_bytree: float = 0.55,
        reg_alpha: float = 3.5,
        reg_lambda: float = 20.0,
        random_state: int = 42,
    ) -> None:
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.min_child_weight = min_child_weight
        self.subsample = subsample
        self.colsample_bytree = colsample_bytree
        self.reg_alpha = reg_alpha
        self.reg_lambda = reg_lambda
        self.random_state = random_state
        self.boosters_: list[xgb.Booster] = []

    def fit_cv_models(
        self,
        meta_df: pd.DataFrame,
        X: np.ndarray,
        base_logits: np.ndarray,
        painting_fold_map: dict[str, int],
        n_splits: int = 5,
    ) -> np.ndarray:
        folds = meta_df["painting"].map(painting_fold_map).to_numpy()
        k_arr = meta_df["k_target"].to_numpy(dtype=np.float64)
        n_arr = meta_df["n_target"].to_numpy(dtype=np.float64)
        lang_mult = _compute_lang_mult(meta_df)

        oof_q = np.zeros(len(meta_df), dtype=np.float64)
        self.boosters_ = []

        params = {
            "objective": "binary:logistic",
            "eval_metric": "logloss",
            "tree_method": "hist",
            "learning_rate": self.learning_rate,
            "max_depth": self.max_depth,
            "min_child_weight": self.min_child_weight,
            "subsample": self.subsample,
            "colsample_bytree": self.colsample_bytree,
            "reg_alpha": self.reg_alpha,
            "reg_lambda": self.reg_lambda,
            "nthread": 6,
            "seed": self.random_state,
        }

        for f in range(n_splits):
            tr_idx = np.flatnonzero(folds != f)
            va_idx = np.flatnonzero(folds == f)
            X_tr, y_tr, w_tr, init_tr = _expand_binomial_rows(X, base_logits, k_arr, n_arr, lang_mult, tr_idx)
            X_va, y_va, w_va, init_va = _expand_binomial_rows(X, base_logits, k_arr, n_arr, lang_mult, va_idx)

            dtr = xgb.DMatrix(X_tr, label=y_tr, weight=w_tr, base_margin=init_tr)
            dva = xgb.DMatrix(X_va, label=y_va, weight=w_va, base_margin=init_va)
            dpred = xgb.DMatrix(X[va_idx], base_margin=base_logits[va_idx])

            bst = xgb.train(
                params,
                dtr,
                num_boost_round=self.n_estimators,
                evals=[(dva, "val")],
                early_stopping_rounds=35,
                verbose_eval=False,
            )
            self.boosters_.append(bst)
            oof_q[va_idx] = bst.predict(dpred)

        return oof_q

    def predict(self, X: np.ndarray, base_logits: np.ndarray) -> np.ndarray:
        assert len(self.boosters_) > 0, "ResidualCulturalXGBoost not fitted."
        dpred = xgb.DMatrix(X, base_margin=base_logits)
        logits = np.mean([b.predict(dpred, output_margin=True) for b in self.boosters_], axis=0)
        return sigmoid(logits)
