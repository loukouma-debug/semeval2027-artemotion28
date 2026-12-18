"""Probability-space Beta-Binomial & Pairwise Cultural Affinity Model (Model Family 3).

Provides an independent non-logit probability-space formulation to complement the
Logit-Normal GLMMs:
  - Estimates shrunk pairwise linear transfer slopes beta_{s->t} in centered probability
    space: E[p_t - mu_t | p_s] = beta_{s->t} * (p_s - mu_s).
  - Combines predictions from all revealed sources s in S_a using inverse-variance
    precision weights accounting for both source annotator count n_s and pairwise
    residual variance, shrunk toward the multimodal/language prior!
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from st2.data import LANGUAGE_FAMILIES, LANGUAGE_REGIONS, infer_source_counts


class MultiSourceAffinityModel:
    """Precision-weighted multi-source linear probability-shift model."""

    def __init__(
        self,
        pair_shrinkage: float = 30.0,
        prior_precision: float = 1.6,
        default_slope: float = 0.36,
        region_bonus_slope: float = 0.10,
        family_bonus_slope: float = 0.06,
    ) -> None:
        self.pair_shrinkage = pair_shrinkage
        self.prior_precision = prior_precision
        self.default_slope = default_slope
        self.region_bonus_slope = region_bonus_slope
        self.family_bonus_slope = family_bonus_slope

        self.languages_: list[str] = []
        self.lang_to_idx_: dict[str, int] = {}
        self.lang_mean_: np.ndarray = np.array([])
        self.global_mean_: float = 0.70
        self.slope_mat_: np.ndarray = np.array([])  # shape (L_target, L_source)
        self.r2_mat_: np.ndarray = np.array([])     # shape (L_target, L_source)

    def fit(
        self,
        shares_df: pd.DataFrame,
        all_annotations_df: pd.DataFrame | None = None,
        prior_probs_df: pd.DataFrame | None = None,
    ) -> "MultiSourceAffinityModel":
        langs_set = set(LANGUAGE_REGIONS.keys()) | set(shares_df["language"].unique())
        if all_annotations_df is not None:
            langs_set |= set(all_annotations_df["language"].unique())
        self.languages_ = sorted(langs_set)
        self.lang_to_idx_ = {l: i for i, l in enumerate(self.languages_)}
        L = len(self.languages_)

        self.global_mean_ = float(shares_df["k"].sum() / max(shares_df["n"].sum(), 1.0))
        k_map = shares_df.groupby("language")["k"].sum().to_dict()
        n_map = shares_df.groupby("language")["n"].sum().to_dict()
        all_k = all_annotations_df.groupby("language")["positive"].sum().to_dict() if all_annotations_df is not None else {}
        all_n = all_annotations_df.groupby("language")["positive"].size().to_dict() if all_annotations_df is not None else {}

        self.lang_mean_ = np.zeros(L, dtype=np.float64)
        for i, l in enumerate(self.languages_):
            k5, n5 = k_map.get(l, 0.0), n_map.get(l, 0.0)
            if n5 >= 100:
                self.lang_mean_[i] = (k5 + 10.0 * self.global_mean_) / (n5 + 10.0)
            elif all_n.get(l, 0.0) > 0:
                self.lang_mean_[i] = (k5 + 0.5 * all_k[l] + 15.0 * self.global_mean_) / (n5 + 0.5 * all_n[l] + 15.0)
            else:
                self.lang_mean_[i] = self.global_mean_

        work = shares_df[["painting", "language", "p", "n"]].copy()
        if prior_probs_df is not None:
            work = work.merge(prior_probs_df[["painting", "language", "p_prior"]], on=["painting", "language"], how="left")
            miss = work["p_prior"].isna()
            if miss.any():
                lmap = {l: float(self.lang_mean_[i]) for i, l in enumerate(self.languages_)}
                work.loc[miss, "p_prior"] = work.loc[miss, "language"].map(lmap)
        else:
            lmap = {l: float(self.lang_mean_[i]) for i, l in enumerate(self.languages_)}
            work["p_prior"] = work["language"].map(lmap)

        paintings = sorted(work["painting"].unique())
        p_to_row = {p: i for i, p in enumerate(paintings)}
        P = len(paintings)

        mask = np.zeros((P, L), dtype=bool)
        res = np.zeros((P, L), dtype=np.float64)
        r_idx = work["painting"].map(p_to_row).to_numpy()
        c_idx = work["language"].map(self.lang_to_idx_).to_numpy()
        mask[r_idx, c_idx] = True
        res[r_idx, c_idx] = work["p"].to_numpy(dtype=np.float64) - work["p_prior"].to_numpy(dtype=np.float64)

        co_n = mask.astype(np.float64).T @ mask.astype(np.float64)  # (L, L)
        cross = res.T @ res  # sum r_t * r_s
        # For each pair (t, s), sum of r_s^2 over paintings where BOTH t and s are observed:
        res_sq = res ** 2
        sum_src_sq_given_tgt = mask.astype(np.float64).T @ res_sq  # [t, s] = sum_{p: mask[p,t]} res[p,s]^2
        sum_tgt_sq_given_src = res_sq.T @ mask.astype(np.float64)  # [t, s] = sum_{p: mask[p,s]} res[p,t]^2

        self.slope_mat_ = np.zeros((L, L), dtype=np.float64)
        self.r2_mat_ = np.zeros((L, L), dtype=np.float64)

        for ti, lt in enumerate(self.languages_):
            for si, ls in enumerate(self.languages_):
                if ti == si:
                    self.slope_mat_[ti, si] = 1.0
                    self.r2_mat_[ti, si] = 1.0
                    continue
                prior_b = self.default_slope
                if LANGUAGE_REGIONS.get(lt) == LANGUAGE_REGIONS.get(ls):
                    prior_b += self.region_bonus_slope
                if LANGUAGE_FAMILIES.get(lt) == LANGUAGE_FAMILIES.get(ls):
                    prior_b += self.family_bonus_slope

                n_pair = co_n[ti, si]
                denom_s = sum_src_sq_given_tgt[ti, si]
                denom_t = sum_tgt_sq_given_src[ti, si]
                if n_pair >= 5 and denom_s > 1e-4:
                    emp_b = np.clip(cross[ti, si] / denom_s, -0.3, 1.1)
                    b = (n_pair * emp_b + self.pair_shrinkage * prior_b) / (n_pair + self.pair_shrinkage)
                    emp_r2 = np.clip((cross[ti, si] ** 2) / max(denom_s * denom_t, 1e-8), 0.0, 0.85)
                    r2 = (n_pair * emp_r2 + self.pair_shrinkage * (prior_b ** 2)) / (n_pair + self.pair_shrinkage)
                else:
                    b = prior_b
                    r2 = prior_b ** 2
                self.slope_mat_[ti, si] = b
                self.r2_mat_[ti, si] = r2
        return self

    def predict_triples(
        self,
        triples_df: pd.DataFrame,
        prior_probs_df: pd.DataFrame | None = None,
    ) -> np.ndarray:
        group_col = "scenario_id" if "scenario_id" in triples_df.columns else "painting"
        prior_map: dict[tuple[str, str], float] = {}
        if prior_probs_df is not None:
            for p_name, lang_name, pv in zip(prior_probs_df["painting"], prior_probs_df["language"], prior_probs_df["p_prior"]):
                prior_map[(p_name, lang_name)] = float(np.clip(pv, 0.02, 0.98))

        def get_p0(painting: str, lang: str) -> float:
            if (painting, lang) in prior_map:
                return prior_map[(painting, lang)]
            idx = self.lang_to_idx_.get(lang)
            return float(self.lang_mean_[idx]) if idx is not None else self.global_mean_

        q_out = np.zeros(len(triples_df), dtype=np.float64)
        paintings_col = triples_df["painting"].to_numpy()
        src_col = triples_df["source_language"].to_numpy()
        tgt_col = triples_df["target_language"].to_numpy()
        src_p_col = triples_df["source_p_positive"].to_numpy(dtype=np.float64)

        for _gid, row_idxs in triples_df.groupby(group_col, sort=False).indices.items():
            painting = paintings_col[row_idxs[0]]
            src_dict = {src_col[r]: src_p_col[r] for r in row_idxs if src_col[r] in self.lang_to_idx_}
            tgt_set = {tgt_col[r] for r in row_idxs}

            src_langs = list(src_dict.keys())
            if not src_langs:
                for r in row_idxs:
                    q_out[r] = get_p0(painting, tgt_col[r])
                continue

            s_idxs = np.array([self.lang_to_idx_[l] for l in src_langs], dtype=int)
            p_s = np.array([src_dict[l] for l in src_langs], dtype=np.float64)
            _, n_s = infer_source_counts(p_s)
            p0_s = np.array([get_p0(painting, l) for l in src_langs], dtype=np.float64)
            # Shrink observed source proportion slightly for finite-n reliability
            rel_s = n_s / (n_s + 2.0)
            res_s = (p_s - p0_s) * rel_s

            t_pred_map: dict[str, float] = {}
            for tl in tgt_set:
                p0_t = get_p0(painting, tl)
                ti = self.lang_to_idx_.get(tl)
                if ti is None:
                    t_pred_map[tl] = p0_t
                    continue
                slopes = self.slope_mat_[ti, s_idxs]
                r2_weights = np.maximum(self.r2_mat_[ti, s_idxs], 0.02) * rel_s
                # Sub-linear saturation of total source weight so redundant correlated sources don't over-shift!
                raw_w_sum = float(np.sum(r2_weights))
                # Effective independent information grows roughly like raw_w_sum / (1 + 0.55 * (len(s_idxs) - 1) * mean_r2)
                eff_gain = raw_w_sum / (self.prior_precision + raw_w_sum)
                weighted_shift = float(np.sum(r2_weights * slopes * res_s) / max(raw_w_sum, 1e-8))
                # Note: slopes already has magnitude ~0.4-0.6; scale cleanly via eff_gain / mean_slope_norm
                pred_shift = (
                    np.sum(r2_weights * slopes * res_s)
                    / (self.prior_precision * 0.35 + np.sum(r2_weights * np.abs(slopes)))
                ) * min(1.0, 0.55 + 0.12 * np.sqrt(len(s_idxs)))
                t_pred_map[tl] = float(np.clip(p0_t + pred_shift, 0.02, 0.98))

            for r in row_idxs:
                q_out[r] = t_pred_map[tgt_col[r]]

        return q_out
