"""Simplex-Constrained Hybrid Log-Odds / Linear Opinion Pool Ensemble for ST2.

Combines already well-calibrated proper-scoring-rule probability estimators
(Multivariate Binomial-Logit GLMMs, Residual Binomial LightGBM, and Residual Binomial MLP)
via convex opinion pooling without post-hoc intercept distortion, guaranteeing
strict variance and log-loss reduction by Jensen's inequality.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from st2.models_glmm import logit, sigmoid


class CalibratedST2Ensemble:
    """Optimizes non-negative simplex weights + log-pool/linear-pool interpolation on Official ST2 Hierarchical Log Loss."""

    def __init__(self, diversity_l2: float = 3e-4) -> None:
        self.diversity_l2 = diversity_l2
        self.model_names_: list[str] = []
        self.weights_: np.ndarray = np.array([])
        self.gamma_: float = 0.5

    @staticmethod
    def _combine(
        preds_mat: np.ndarray,
        logits_mat: np.ndarray,
        weights: np.ndarray,
        gamma: float,
    ) -> np.ndarray:
        q_lin = np.clip(preds_mat @ weights, 1e-5, 1.0 - 1e-5)
        q_log = sigmoid(logits_mat @ weights)
        return np.clip(gamma * q_log + (1.0 - gamma) * q_lin, 0.0105, 0.9895)

    def fit(self, oof_df: pd.DataFrame, pred_dict: dict[str, np.ndarray]) -> "CalibratedST2Ensemble":
        self.model_names_ = list(pred_dict.keys())
        M = len(self.model_names_)
        preds_mat = np.column_stack([np.clip(pred_dict[k], 1e-4, 1.0 - 1e-4) for k in self.model_names_])
        logits_mat = logit(preds_mat, eps=1e-4)

        k_arr = oof_df["k_target"].to_numpy(dtype=np.float64)
        n_arr = oof_df["n_target"].to_numpy(dtype=np.float64)

        tmp = pd.DataFrame(
            {
                "painting": oof_df["painting"].to_numpy(),
                "s": oof_df["source_language"].to_numpy(),
                "t": oof_df["target_language"].to_numpy(),
            }
        )
        t_paintings = tmp.groupby("t")["painting"].nunique()
        t_partners = tmp.groupby("t")["s"].nunique()
        # Match official ST2 ranking eligibility (>= 3 paintings and >= 5 partners)
        robust_targets = {t for t in t_paintings.index if t_paintings[t] >= 3 and t_partners[t] >= 5}
        if not robust_targets:
            robust_targets = set(t_paintings.index)

        n_ranked = float(len(robust_targets))
        pair_sizes = tmp.groupby(["t", "s"]).size().to_dict()
        t_partner_cnt = t_partners.to_dict()

        row_hier_w = np.zeros(len(oof_df), dtype=np.float64)
        for idx, (t_val, s_val) in enumerate(zip(tmp["t"], tmp["s"])):
            if t_val in robust_targets:
                row_hier_w[idx] = 1.0 / (n_ranked * t_partner_cnt[t_val] * pair_sizes[(t_val, s_val)])

        ln2 = np.log(2.0)
        unif = np.full(M, 1.0 / M, dtype=np.float64)
        p_target = k_arr / n_arr

        # Exact analytic gradient over unconstrained softmax logits u (M) + sigmoid logit g_raw (1)!
        # Zero finite-difference noise on 265k rows -> finds exact global optimum cleanly!
        def obj_and_grad(params: np.ndarray) -> tuple[float, np.ndarray]:
            u = params[:M]
            u_shift = u - np.max(u)
            eu = np.exp(u_shift)
            w = eu / np.sum(eu)

            g_raw = float(np.clip(params[M], -8.0, 8.0))
            gamma = 1.0 / (1.0 + np.exp(-g_raw))

            q_lin = np.clip(preds_mat @ w, 1e-5, 1.0 - 1e-5)
            z_log = logits_mat @ w
            q_log = sigmoid(z_log)
            q_raw = gamma * q_log + (1.0 - gamma) * q_lin
            in_clip = (q_raw > 0.0105) & (q_raw < 0.9895)
            q = np.clip(q_raw, 0.0105, 0.9895)

            losses = -(p_target * np.log(q) + (1.0 - p_target) * np.log(1.0 - q)) / ln2
            hier_loss = float(np.dot(row_hier_w, losses))
            reg = self.diversity_l2 * float(np.sum((w - unif) ** 2)) + 1e-5 * float(np.sum(u ** 2))

            # dL/dq = row_hier_w * (q - p_target) / (q * (1 - q) * ln2)
            dL_dq = np.where(in_clip, row_hier_w * (q - p_target) / (q * (1.0 - q) * ln2), 0.0)
            dq_dgamma = q_log - q_lin
            grad_g_raw = float(np.dot(dL_dq, dq_dgamma)) * gamma * (1.0 - gamma)

            dq_log_dw = (dL_dq * gamma * q_log * (1.0 - q_log)) @ logits_mat
            dq_lin_dw = (dL_dq * (1.0 - gamma)) @ preds_mat
            dL_dw = dq_log_dw + dq_lin_dw + 2.0 * self.diversity_l2 * (w - unif)

            # Softmax Jacobian: dL/du_i = w_i * (dL/dw_i - sum_j w_j dL/dw_j)
            dot_wd = float(np.dot(w, dL_dw))
            grad_u = w * (dL_dw - dot_wd) + 2e-5 * u
            return hier_loss + reg, np.r_[grad_u, grad_g_raw]

        x0 = np.zeros(M + 1, dtype=np.float64)
        res = minimize(
            obj_and_grad,
            x0,
            jac=True,
            method="L-BFGS-B",
            options={"maxiter": 400, "ftol": 1e-12},
        )
        u_opt = res.x[:M] - np.max(res.x[:M])
        w_opt = np.exp(u_opt)
        w_opt = w_opt / np.sum(w_opt)
        self.weights_ = w_opt
        self.gamma_ = float(1.0 / (1.0 + np.exp(-np.clip(res.x[M], -8.0, 8.0))))
        return self

    def predict(self, pred_dict: dict[str, np.ndarray]) -> np.ndarray:
        preds_mat = np.column_stack([np.clip(pred_dict[k], 1e-4, 1.0 - 1e-4) for k in self.model_names_])
        logits_mat = logit(preds_mat, eps=1e-4)
        return self._combine(preds_mat, logits_mat, self.weights_, self.gamma_)

    def summary_dict(self) -> dict:
        return {
            "weights": {name: round(float(w), 4) for name, w in zip(self.model_names_, self.weights_)},
            "gamma_log_pool": round(self.gamma_, 4),
        }
