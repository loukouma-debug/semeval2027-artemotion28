"""Multivariate Binomial-Logit Normal Empirical Bayes GLMM for Cross-Cultural ST2.

Models the latent log-odds vector across all 28 languages on artwork `a` as:
    eta_a = mu_a + eps_a,    eps_a ~ N(0, Sigma)
    k_{a,l} | eta_{a,l} ~ Binomial(n_{a,l}, sigmoid(eta_{a,l}))

Supports both:
  - Pure Cross-Cultural GLMM (`mu_{a,l} = alpha_l`, learned language baselines)
  - Visual-Conditioned Cross-Cultural GLMM (`mu_{a,l} = logit(p_vis_{a,l})`,
    where `p_vis` comes from a multimodal visual/metadata model, and `Sigma`
    captures cross-cultural residual covariance!)

Inference for a painting's revealed source set S uses exact Newton-Raphson MAP
on the strictly concave Binomial-Gaussian log-posterior, propagates Laplace
posterior variance to each hidden target language t, and computes the Bayes-optimal
expected probability E[sigmoid(eta_{a,t}) | data] via 11-point Gauss-Hermite quadrature.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from numpy.polynomial.hermite import hermgauss

from st2.data import (
    EIGHT_EMOTIONS,
    LANGUAGE_FAMILIES,
    LANGUAGE_REGIONS,
    fit_lang_n_priors,
    infer_source_counts_bayes,
)

# Precompute 11-point Gauss-Hermite nodes and normalized weights for standard normal Z ~ N(0, 1)
_GH_X, _GH_W = hermgauss(11)
_GH_Z = np.sqrt(2.0) * _GH_X  # shape (11,)
_GH_PROB = _GH_W / np.sqrt(np.pi)  # sums to 1.0


def sigmoid(x: np.ndarray | float) -> np.ndarray | float:
    x_c = np.clip(x, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-x_c))


def logit(p: np.ndarray | float, eps: float = 1e-5) -> np.ndarray | float:
    p_c = np.clip(p, eps, 1.0 - eps)
    return np.log(p_c / (1.0 - p_c))


def gauss_hermite_sigmoid_mean(mean: np.ndarray, var: np.ndarray) -> np.ndarray:
    """Compute E[sigmoid(X)] for X ~ N(mean, var) via 11-point Gauss-Hermite quadrature."""
    std = np.sqrt(np.maximum(var, 0.0))[..., None]
    pts = mean[..., None] + std * _GH_Z[None, :]
    return np.sum(sigmoid(pts) * _GH_PROB[None, :], axis=-1)


class CrossCulturalGLMM:
    """Empirical Bayes Multivariate Binomial-Logit Normal model."""

    def __init__(
        self,
        shrinkage_kappa: float = 25.0,
        var_shrinkage_kappa: float = 20.0,
        prior_corr_global: float = 0.42,
        prior_corr_region: float = 0.11,
        prior_corr_family: float = 0.07,
        prior_corr_emo8: float = 0.08,
        prior_temp: float = 1.06,
        cov_scale: float = 0.92,
        low_rank: int | None = None,
        min_eig: float = 0.02,
        cov_min_n: int = 5,
        use_laplace_em: bool = False,
        em_iters: int = 4,
        em_prior_weight: float = 0.16,
    ) -> None:
        self.shrinkage_kappa = shrinkage_kappa
        self.var_shrinkage_kappa = var_shrinkage_kappa
        self.prior_corr_global = prior_corr_global
        self.prior_corr_region = prior_corr_region
        self.prior_corr_family = prior_corr_family
        self.prior_corr_emo8 = prior_corr_emo8
        self.prior_temp = prior_temp
        self.cov_scale = cov_scale
        self.low_rank = low_rank
        self.min_eig = min_eig
        self.cov_min_n = cov_min_n
        self.use_laplace_em = use_laplace_em
        self.em_iters = em_iters
        self.em_prior_weight = em_prior_weight

        self.languages_: list[str] = []
        self.lang_to_idx_: dict[str, int] = {}
        self.alpha_logit_: np.ndarray = np.array([])
        self.global_logit_: float = 0.8
        self.sigma_: np.ndarray = np.array([])
        self.lang_n_priors_: dict[str, dict[int, float]] | None = None

    def fit(
        self,
        shares_df: pd.DataFrame,
        all_annotations_df: pd.DataFrame | None = None,
        prior_probs_df: pd.DataFrame | None = None,
    ) -> "CrossCulturalGLMM":
        """Estimate language baselines and L x L latent logit covariance Sigma.

        Args:
            shares_df: Eligible (painting, language) DataFrame with columns [painting, language, k, n, p].
            all_annotations_df: Optional full train annotations (including n < 5) to stabilize
                baseline priors for low-resource languages.
            prior_probs_df: Optional DataFrame with [painting, language, p_prior] (e.g. OOF visual
                predictions). When provided, Sigma models the residual covariance around logit(p_prior).
        """
        langs_set = set(LANGUAGE_REGIONS.keys()) | set(shares_df["language"].unique())
        if all_annotations_df is not None:
            langs_set |= set(all_annotations_df["language"].unique())
        self.languages_ = sorted(langs_set)
        self.lang_to_idx_ = {l: i for i, l in enumerate(self.languages_)}
        self.lang_n_priors_ = fit_lang_n_priors(shares_df)
        L = len(self.languages_)

        # 1. Global & per-language smoothed baseline probabilities
        total_k = float(shares_df["k"].sum())
        total_n = float(shares_df["n"].sum())
        global_p = total_k / max(total_n, 1.0)
        self.global_logit_ = float(logit(global_p))

        # Combine n>=5 shares with weak weight on all annotations for low-resource languages
        k_by_lang = shares_df.groupby("language")["k"].sum().to_dict()
        n_by_lang = shares_df.groupby("language")["n"].sum().to_dict()
        if all_annotations_df is not None:
            all_k = all_annotations_df.groupby("language")["positive"].sum().to_dict()
            all_n = all_annotations_df.groupby("language")["positive"].size().to_dict()
        else:
            all_k, all_n = {}, {}

        alpha_p = np.zeros(L, dtype=np.float64)
        for i, lang in enumerate(self.languages_):
            k5 = k_by_lang.get(lang, 0.0)
            n5 = n_by_lang.get(lang, 0.0)
            ka = all_k.get(lang, 0.0)
            na = all_n.get(lang, 0.0)
            # If n>=5 count is plentiful, rely primarily on n>=5; else blend with all-annotator rate + global prior
            if n5 >= 100:
                p_hat = (k5 + 10.0 * global_p) / (n5 + 10.0)
            elif na > 0:
                p_hat = (k5 + 0.5 * ka + 15.0 * global_p) / (n5 + 0.5 * na + 15.0)
            else:
                p_hat = global_p
            alpha_p[i] = np.clip(p_hat, 0.05, 0.95)
        self.alpha_logit_ = logit(alpha_p)

        # 2. Build painting x language matrices of k, n, p_obs, and p_prior
        if self.cov_min_n < 5 and all_annotations_df is not None:
            work = (
                all_annotations_df.groupby(["painting", "language"], as_index=False)["positive"]
                .agg(k="sum", n="size")
            )
            work = work[work["n"] >= self.cov_min_n].copy()
            work["p"] = work["k"] / work["n"]
        else:
            work = shares_df[["painting", "language", "k", "n", "p"]].copy()
        if prior_probs_df is not None:
            work = work.merge(prior_probs_df[["painting", "language", "p_prior"]], on=["painting", "language"], how="left")
            missing_prior = work["p_prior"].isna()
            if missing_prior.any():
                fallback_map = {l: float(sigmoid(self.alpha_logit_[i])) for i, l in enumerate(self.languages_)}
                work.loc[missing_prior, "p_prior"] = work.loc[missing_prior, "language"].map(fallback_map)
            raw_p = np.clip(work["p_prior"].to_numpy(dtype=np.float64), 0.015, 0.985)
            if abs(self.prior_temp - 1.0) > 1e-6:
                raw_p = sigmoid(self.global_logit_ + self.prior_temp * (logit(raw_p) - self.global_logit_))
            work["p_prior"] = np.clip(raw_p, 0.015, 0.985)
        else:
            fallback_map = {l: float(sigmoid(self.alpha_logit_[i])) for i, l in enumerate(self.languages_)}
            work["p_prior"] = work["language"].map(fallback_map)

        paintings = sorted(work["painting"].unique())
        p_to_row = {p: idx for idx, p in enumerate(paintings)}
        P = len(paintings)

        obs_mask = np.zeros((P, L), dtype=bool)
        p_obs = np.zeros((P, L), dtype=np.float64)
        n_mat = np.ones((P, L), dtype=np.float64)
        p0_mat = np.zeros((P, L), dtype=np.float64)

        rows_idx = work["painting"].map(p_to_row).to_numpy()
        cols_idx = work["language"].map(self.lang_to_idx_).to_numpy()
        obs_mask[rows_idx, cols_idx] = True
        p_obs[rows_idx, cols_idx] = work["p"].to_numpy(dtype=np.float64)
        n_mat[rows_idx, cols_idx] = work["n"].to_numpy(dtype=np.float64)
        p0_mat[rows_idx, cols_idx] = work["p_prior"].to_numpy(dtype=np.float64)

        # Probability residual r = p_obs - p_prior, and slope v0 = p_prior * (1 - p_prior)
        resid_p = np.where(obs_mask, p_obs - p0_mat, 0.0)
        # Delta-method logit-scale residual: z_approx = (p_obs - p_prior) / (p_prior * (1 - p_prior))
        # Using damped slope (v0 + 0.02) avoids blowing up extreme prior predictions near 0 or 1
        slope = np.where(obs_mask, p0_mat * (1.0 - p0_mat) + 0.02, 1.0)
        z_delta = np.where(obs_mask, resid_p / slope, 0.0)
        # Exact unbiased Binomial variance on probability scale: p_obs*(1 - p_obs)/(n - 1) (valid for ALL n >= 2!)
        binom_var_p = np.where(
            obs_mask & (n_mat > 1),
            p_obs * (1.0 - p_obs) / np.maximum(n_mat - 1.0, 1.0),
            0.0,
        )
        binom_var_z = np.where(obs_mask, binom_var_p / (slope ** 2), 0.0)

        # Precision weights: uniform 1.0 when cov_min_n>=5 (exact backward compatibility),
        # or smooth precision weight n/(n+3) normalized to 1 at n=5 when cov_min_n<5!
        if self.cov_min_n < 5:
            w_obs = np.where(obs_mask, (n_mat / (n_mat + 3.0)) / (5.0 / 8.0), 0.0)
            w_obs = np.minimum(w_obs, 1.25)
        else:
            w_obs = obs_mask.astype(np.float64)
        w_sqrt = np.sqrt(w_obs)

        # 3. Unbiased diagonal latent logit variance per language
        counts_diag = w_obs.sum(axis=0).astype(np.float64)
        raw_var_z = np.sum(w_obs * (z_delta ** 2), axis=0) / np.maximum(counts_diag, 1.0)
        noise_var_z = np.sum(w_obs * binom_var_z, axis=0) / np.maximum(counts_diag, 1.0)
        unbiased_var_z = np.maximum(raw_var_z - noise_var_z, 0.08)

        # Global weighted median/mean latent variance as shrinkage target
        valid_langs = counts_diag >= 30
        prior_var = float(np.average(unbiased_var_z[valid_langs], weights=counts_diag[valid_langs])) if np.any(valid_langs) else 1.2
        shrunk_var = (
            counts_diag * unbiased_var_z + self.var_shrinkage_kappa * prior_var
        ) / (counts_diag + self.var_shrinkage_kappa)
        std_vec = np.sqrt(np.maximum(shrunk_var, 0.08))

        # 4. Off-diagonal unbiased cross-cultural covariance & hierarchical correlation shrinkage
        co_counts = w_sqrt.T @ w_sqrt
        z_weighted = w_sqrt * z_delta
        cross_sum = z_weighted.T @ z_weighted
        emp_cov = cross_sum / np.maximum(co_counts, 1.0)
        denom_std = np.outer(std_vec, std_vec)
        emp_corr = np.clip(emp_cov / np.maximum(denom_std, 1e-6), -0.95, 0.98)

        # Optional 8-emotion profile cosine similarity matrix across languages
        emo_cos = np.zeros((L, L), dtype=np.float64)
        if all_annotations_df is not None and self.prior_corr_emo8 > 0.0 and "emotion" in all_annotations_df.columns:
            piv = (
                all_annotations_df.groupby(["language", "emotion"])
                .size()
                .unstack(fill_value=0)
                .reindex(index=self.languages_, columns=EIGHT_EMOTIONS, fill_value=0)
                .to_numpy(dtype=np.float64)
            )
            row_sums = np.maximum(piv.sum(axis=1, keepdims=True), 1.0)
            freq = piv / row_sums
            mean_freq = freq.mean(axis=0, keepdims=True)
            centered = freq - mean_freq
            norms = np.maximum(np.linalg.norm(centered, axis=1, keepdims=True), 1e-8)
            normed = centered / norms
            emo_cos = np.clip(normed @ normed.T, -0.5, 1.0)

        # Structured cultural prior correlation matrix (global + regional + language family + 8-emotion similarity)
        prior_corr = np.full((L, L), self.prior_corr_global, dtype=np.float64)
        for i, li in enumerate(self.languages_):
            for j, lj in enumerate(self.languages_):
                if i == j:
                    prior_corr[i, j] = 1.0
                    continue
                c = self.prior_corr_global + self.prior_corr_emo8 * emo_cos[i, j]
                if LANGUAGE_REGIONS.get(li) == LANGUAGE_REGIONS.get(lj):
                    c += self.prior_corr_region
                if LANGUAGE_FAMILIES.get(li) == LANGUAGE_FAMILIES.get(lj):
                    c += self.prior_corr_family
                prior_corr[i, j] = np.clip(c, 0.10, 0.92)

        w_mat = co_counts / (co_counts + self.shrinkage_kappa)
        shrunk_corr = w_mat * emp_corr + (1.0 - w_mat) * prior_corr
        np.fill_diagonal(shrunk_corr, 1.0)

        # Optional low-rank factor smoothing of correlation off-diagonals
        if self.low_rank is not None and 1 <= self.low_rank < L:
            eigvals, eigvecs = np.linalg.eigh(shrunk_corr)
            order = np.argsort(eigvals)[::-1]
            top_v = eigvecs[:, order[: self.low_rank]]
            top_l = np.maximum(eigvals[order[: self.low_rank]], 0.0)
            lr_corr = (top_v * top_l[None, :]) @ top_v.T
            # Blend 50/50 low-rank + full shrunk correlation and restore unit diagonal
            shrunk_corr = 0.5 * shrunk_corr + 0.5 * lr_corr
            d_inv = 1.0 / np.sqrt(np.maximum(np.diag(shrunk_corr), 1e-6))
            shrunk_corr = shrunk_corr * np.outer(d_inv, d_inv)
            np.fill_diagonal(shrunk_corr, 1.0)

        sigma = (shrunk_corr * denom_std) * self.cov_scale
        # Project onto symmetric positive-definite cone
        sigma = 0.5 * (sigma + sigma.T)
        eigvals, eigvecs = np.linalg.eigh(sigma)
        eigvals = np.maximum(eigvals, self.min_eig)
        sigma_init = (eigvecs * eigvals[None, :]) @ eigvecs.T

        if self.use_laplace_em and self.em_iters > 0:
            # Exact Laplace EM refinement in Binomial log-odds space (handles k=0 and k=n with zero Taylor bias!)
            k_mat = np.where(obs_mask, np.round(p_obs * n_mat), 0.0)
            mu_mat = np.where(obs_mask, logit(p0_mat, eps=0.015), 0.0)
            obs_lists = [np.flatnonzero(obs_mask[p_i]) for p_i in range(P)]
            sigma_cur = sigma_init.copy()
            prior_cov_target = sigma_init.copy()

            for _it in range(self.em_iters):
                acc_cov = np.zeros((L, L), dtype=np.float64)
                n_used = 0
                for p_i in range(P):
                    o_idx = obs_lists[p_i]
                    if len(o_idx) == 0:
                        continue
                    n_used += 1
                    k_o = k_mat[p_i, o_idx]
                    n_o = n_mat[p_i, o_idx]
                    mu_o = mu_mat[p_i, o_idx]

                    sig_oo = sigma_cur[np.ix_(o_idx, o_idx)]
                    inv_oo = np.linalg.inv(sig_oo + 1e-5 * np.eye(len(o_idx)))

                    # 5 Newton-Raphson steps for exact MAP latent residual on observed languages
                    eps_o = np.zeros(len(o_idx), dtype=np.float64)
                    for _nr in range(5):
                        pr_o = sigmoid(mu_o + eps_o)
                        grad = (k_o - n_o * pr_o) - (inv_oo @ eps_o)
                        w_o = np.maximum(n_o * pr_o * (1.0 - pr_o), 1e-6)
                        step = np.linalg.solve(inv_oo + np.diag(w_o), grad)
                        eps_o = eps_o + step
                        if np.max(np.abs(step)) < 1e-6:
                            break

                    pr_f = sigmoid(mu_o + eps_o)
                    w_f = np.maximum(n_o * pr_f * (1.0 - pr_f), 1e-6)
                    V_oo = np.linalg.inv(inv_oo + np.diag(w_f))

                    # Closed-form conditional imputation of full 28-language posterior mean & covariance!
                    # E[eps | y_o] = Sigma_{:, O} Sigma_{O, O}^{-1} eps_o
                    # Cov[eps | y_o] = Sigma - Sigma_{:, O} (inv_oo - inv_oo V_oo inv_oo) Sigma_{O, :}
                    B = sigma_cur[:, o_idx] @ inv_oo  # (L, |O|)
                    eps_full = B @ eps_o
                    info_diff = inv_oo - (inv_oo @ V_oo @ inv_oo)
                    cov_full = sigma_cur - (sigma_cur[:, o_idx] @ info_diff @ sigma_cur[o_idx, :])
                    acc_cov += np.outer(eps_full, eps_full) + cov_full

                em_cov = acc_cov / max(n_used, 1)
                # Empirical Bayes blend toward structured cultural prior covariance + SPD projection
                sigma_next = (1.0 - self.em_prior_weight) * em_cov + self.em_prior_weight * prior_cov_target
                sigma_next = 0.5 * (sigma_next + sigma_next.T)
                ev, evec = np.linalg.eigh(sigma_next)
                ev = np.maximum(ev, self.min_eig)
                sigma_cur = (evec * ev[None, :]) @ evec.T

            # Optional low-rank smoothing on final EM covariance
            if self.low_rank is not None and 1 <= self.low_rank < L:
                d_sd = np.sqrt(np.maximum(np.diag(sigma_cur), 1e-6))
                c_em = sigma_cur / np.outer(d_sd, d_sd)
                ev, evec = np.linalg.eigh(c_em)
                ord_i = np.argsort(ev)[::-1]
                lr_c = (evec[:, ord_i[: self.low_rank]] * np.maximum(ev[ord_i[: self.low_rank]], 0.0)[None, :]) @ evec[:, ord_i[: self.low_rank]].T
                c_blend = 0.55 * c_em + 0.45 * lr_c
                di = 1.0 / np.sqrt(np.maximum(np.diag(c_blend), 1e-6))
                c_blend = c_blend * np.outer(di, di)
                np.fill_diagonal(c_blend, 1.0)
                sigma_cur = (c_blend * np.outer(d_sd, d_sd))
                ev2, evec2 = np.linalg.eigh(0.5 * (sigma_cur + sigma_cur.T))
                sigma_cur = (evec2 * np.maximum(ev2, self.min_eig)[None, :]) @ evec2.T

            self.sigma_ = sigma_cur * self.cov_scale
        else:
            self.sigma_ = sigma_init
        return self

    def predict_triples(
        self,
        triples_df: pd.DataFrame,
        prior_probs_df: pd.DataFrame | None = None,
        return_details: bool = False,
    ) -> np.ndarray | pd.DataFrame:
        """Predict target `p_positive` for every row in `triples_df`.

        Groups by `scenario_id` if present in `triples_df`, else by `painting`,
        so all revealed sources for an artwork are conditioned on jointly.
        """
        group_col = "scenario_id" if "scenario_id" in triples_df.columns else "painting"

        # Fast lookup map for custom prior probabilities (painting, language) -> logit(p_prior)
        prior_logit_map: dict[tuple[str, str], float] = {}
        if prior_probs_df is not None:
            p_clipped = np.clip(prior_probs_df["p_prior"].to_numpy(dtype=np.float64), 0.015, 0.985)
            l_vals = self.global_logit_ + self.prior_temp * (logit(p_clipped) - self.global_logit_)
            for p_name, lang_name, lv in zip(prior_probs_df["painting"], prior_probs_df["language"], l_vals):
                prior_logit_map[(p_name, lang_name)] = float(lv)

        def get_prior_logit(painting: str, lang: str) -> float:
            if (painting, lang) in prior_logit_map:
                return prior_logit_map[(painting, lang)]
            idx = self.lang_to_idx_.get(lang)
            if idx is not None:
                return float(self.alpha_logit_[idx])
            return self.global_logit_

        n_rows = len(triples_df)
        q_pred = np.zeros(n_rows, dtype=np.float64)
        post_mean_logit = np.zeros(n_rows, dtype=np.float64)
        post_var_logit = np.zeros(n_rows, dtype=np.float64)

        # Group indices once
        grouped_indices = triples_df.groupby(group_col, sort=False).indices

        paintings_col = triples_df["painting"].to_numpy()
        src_col = triples_df["source_language"].to_numpy()
        tgt_col = triples_df["target_language"].to_numpy()
        src_p_col = triples_df["source_p_positive"].to_numpy(dtype=np.float64)

        for _gid, row_idxs in grouped_indices.items():
            painting = paintings_col[row_idxs[0]]

            # Extract unique revealed sources for this scenario/painting
            src_dict: dict[str, float] = {}
            tgt_set: set[str] = set()
            for r in row_idxs:
                src_dict[src_col[r]] = src_p_col[r]
                tgt_set.add(tgt_col[r])

            # Filter to known languages in vocabulary (all 28 are known)
            src_langs = [l for l in src_dict.keys() if l in self.lang_to_idx_]
            tgt_langs = sorted(tgt_set)

            if len(src_langs) == 0:
                for r in row_idxs:
                    tl = tgt_col[r]
                    mu_t = get_prior_logit(painting, tl)
                    t_idx = self.lang_to_idx_.get(tl)
                    v_t = float(self.sigma_[t_idx, t_idx]) if t_idx is not None else 1.0
                    q_val = float(gauss_hermite_sigmoid_mean(np.array([mu_t]), np.array([v_t]))[0])
                    q_pred[r] = q_val
                    post_mean_logit[r] = mu_t
                    post_var_logit[r] = v_t
                continue

            s_indices = np.array([self.lang_to_idx_[l] for l in src_langs], dtype=int)
            p_s_vals = np.array([src_dict[l] for l in src_langs], dtype=np.float64)
            k_s, n_s = infer_source_counts_bayes(p_s_vals, languages=src_langs, lang_n_priors=self.lang_n_priors_)
            mu_s = np.array([get_prior_logit(painting, l) for l in src_langs], dtype=np.float64)

            sigma_ss = self.sigma_[np.ix_(s_indices, s_indices)]
            # Invert sigma_ss once via Cholesky/solve
            inv_sigma_ss = np.linalg.inv(sigma_ss + 1e-6 * np.eye(len(s_indices)))

            # Newton-Raphson for exact MAP latent residual eps_s on Binomial + Gaussian log-posterior
            eps_s = np.zeros(len(s_indices), dtype=np.float64)
            for _ in range(7):
                prob_s = sigmoid(mu_s + eps_s)
                grad = (k_s - n_s * prob_s) - (inv_sigma_ss @ eps_s)
                w_diag = np.maximum(n_s * prob_s * (1.0 - prob_s), 1e-6)
                hess = inv_sigma_ss + np.diag(w_diag)
                step = np.linalg.solve(hess, grad)
                eps_s = eps_s + step
                if np.max(np.abs(step)) < 1e-8:
                    break

            prob_s_final = sigmoid(mu_s + eps_s)
            w_diag_final = np.maximum(n_s * prob_s_final * (1.0 - prob_s_final), 1e-6)
            post_cov_ss = np.linalg.inv(inv_sigma_ss + np.diag(w_diag_final))

            # Precompute alpha_vec = Sigma_{SS}^{-1} eps_s and variance reduction matrix
            alpha_vec = inv_sigma_ss @ eps_s
            # Var(eps_t | data) = Sigma_{tt} - Sigma_{tS} (Sigma_{SS}^{-1} - Sigma_{SS}^{-1} post_cov_ss Sigma_{SS}^{-1}) Sigma_{St}
            info_gain_mat = inv_sigma_ss - (inv_sigma_ss @ post_cov_ss @ inv_sigma_ss)

            tgt_q_map: dict[str, tuple[float, float, float]] = {}
            for tl in tgt_langs:
                mu_t = get_prior_logit(painting, tl)
                t_idx = self.lang_to_idx_.get(tl)
                if t_idx is None:
                    v_t = 1.0
                    eta_t = mu_t
                else:
                    sigma_ts = self.sigma_[t_idx, s_indices]
                    eta_t = float(mu_t + sigma_ts @ alpha_vec)
                    v_t = float(max(self.sigma_[t_idx, t_idx] - (sigma_ts @ info_gain_mat @ sigma_ts), 1e-4))
                q_t = float(gauss_hermite_sigmoid_mean(np.array([eta_t]), np.array([v_t]))[0])
                tgt_q_map[tl] = (q_t, eta_t, v_t)

            for r in row_idxs:
                q_t, eta_t, v_t = tgt_q_map[tgt_col[r]]
                q_pred[r] = q_t
                post_mean_logit[r] = eta_t
                post_var_logit[r] = v_t

        if return_details:
            return pd.DataFrame(
                {
                    "q_glmm": q_pred,
                    "eta_glmm": post_mean_logit,
                    "var_glmm": post_var_logit,
                }
            )
        return q_pred
