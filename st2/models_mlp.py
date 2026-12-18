"""Residual Gated Neural Network trained directly on exact Binomial Log-Loss (Model Family 5).

Complements tree-based LightGBM and Bayesian GLMMs with smooth differentiable
non-linear feature interactions:
    eta = temp * base_logit + bias + ResidualMLP(Standardize(X))
    q   = sigmoid(eta)
Optimized with AdamW, Dropout, Weight Decay, and Cosine Annealing on painting-level
cross-validation folds using exact hierarchical target-balanced Binomial Log-Loss.
"""
from __future__ import annotations

import copy
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler


class _ResidualNet(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int = 80, dropout: float = 0.35) -> None:
        super().__init__()
        self.temp = nn.Parameter(torch.tensor(1.02, dtype=torch.float32))
        self.bias = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))
        self.lang_emb = nn.Embedding(32, 10)
        self.reg_emb = nn.Embedding(16, 4)
        self.fam_emb = nn.Embedding(24, 4)
        tot_dim = in_dim + 18
        self.net = nn.Sequential(
            nn.Linear(tot_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
        )
        # Initialize output head near zero so network starts at calibrated GLMM anchor
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x: torch.Tensor, cats: torch.Tensor, base_logit: torch.Tensor) -> torch.Tensor:
        h = torch.cat(
            [
                x,
                self.lang_emb(cats[:, 0].clamp(0, 31)),
                self.reg_emb(cats[:, 1].clamp(0, 15)),
                self.fam_emb(cats[:, 2].clamp(0, 23)),
            ],
            dim=-1,
        )
        delta = self.net(h).squeeze(-1)
        return self.temp * base_logit + self.bias + delta


class ResidualCulturalMLP:
    """5-fold out-of-fold Residual Neural MLP optimizing exact Binomial Log-Loss."""

    def __init__(
        self,
        hidden_dim: int = 64,
        dropout: float = 0.35,
        lr: float = 2e-3,
        weight_decay: float = 2e-2,
        epochs: int = 45,
        batch_size: int = 512,
        seed: int = 42,
    ) -> None:
        self.hidden_dim = hidden_dim
        self.dropout = dropout
        self.lr = lr
        self.weight_decay = weight_decay
        self.epochs = epochs
        self.batch_size = batch_size
        self.seed = seed

        self.imputers_: list[SimpleImputer] = []
        self.scalers_: list[StandardScaler] = []
        self.models_: list[_ResidualNet] = []

    @staticmethod
    def _binom_logloss_bits(logits: torch.Tensor, k: torch.Tensor, n: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        # Stable binary cross-entropy for fractional target p = k/n:
        # -(p * log_sigmoid(eta) + (1 - p) * log_sigmoid(-eta)) / ln(2)
        p = k / n
        loss_nats = -(p * torch.nn.functional.logsigmoid(logits) + (1.0 - p) * torch.nn.functional.logsigmoid(-logits))
        loss_bits = loss_nats / np.log(2.0)
        return torch.sum(weights * loss_bits) / torch.clamp(torch.sum(weights), min=1e-8)

    def fit_cv_models(
        self,
        meta_df: pd.DataFrame,
        X: np.ndarray,
        base_logits: np.ndarray,
        painting_fold_map: dict[str, int],
        n_splits: int = 5,
    ) -> np.ndarray:
        torch.set_num_threads(4)
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)

        folds = meta_df["painting"].map(painting_fold_map).to_numpy()
        k_arr = meta_df["k_target"].to_numpy(dtype=np.float32)
        n_arr = meta_df["n_target"].to_numpy(dtype=np.float32)

        lang_counts = meta_df["target_language"].value_counts().to_dict()
        mean_cnt = float(np.mean(list(lang_counts.values())))
        lang_w = np.array(
            [np.clip(np.sqrt(mean_cnt / max(lang_counts[l], 10)), 0.5, 2.5) for l in meta_df["target_language"]],
            dtype=np.float32,
        )

        oof_q = np.zeros(len(meta_df), dtype=np.float64)
        self.imputers_ = []
        self.scalers_ = []
        self.models_ = []

        for f in range(n_splits):
            tr_idx = np.flatnonzero(folds != f)
            va_idx = np.flatnonzero(folds == f)

            X_num = X[:, :-3]
            X_cat = np.nan_to_num(X[:, -3:], nan=0.0).astype(np.int64)

            imp = SimpleImputer(strategy="constant", fill_value=0.0)
            scl = StandardScaler()
            X_tr = np.clip(scl.fit_transform(imp.fit_transform(X_num[tr_idx])), -5.0, 5.0).astype(np.float32)
            X_va = np.clip(scl.transform(imp.transform(X_num[va_idx])), -5.0, 5.0).astype(np.float32)
            c_tr = X_cat[tr_idx]
            c_va = X_cat[va_idx]

            b_tr = base_logits[tr_idx].astype(np.float32)
            b_va = base_logits[va_idx].astype(np.float32)
            k_tr, n_tr, w_tr = k_arr[tr_idx], n_arr[tr_idx], lang_w[tr_idx]
            k_va, n_va, w_va = k_arr[va_idx], n_arr[va_idx], lang_w[va_idx]

            net = _ResidualNet(X_tr.shape[1], hidden_dim=self.hidden_dim, dropout=self.dropout)
            opt = torch.optim.AdamW(net.parameters(), lr=self.lr, weight_decay=self.weight_decay)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=self.epochs)

            t_X_va = torch.from_numpy(X_va)
            t_c_va = torch.from_numpy(c_va)
            t_b_va = torch.from_numpy(b_va)
            t_k_va = torch.from_numpy(k_va)
            t_n_va = torch.from_numpy(n_va)
            t_w_va = torch.from_numpy(w_va)

            best_loss = float("inf")
            best_state = copy.deepcopy(net.state_dict())
            rng = np.random.default_rng(self.seed + f)

            for _ep in range(self.epochs):
                net.train()
                perm = rng.permutation(len(tr_idx))
                for start in range(0, len(tr_idx), self.batch_size):
                    bi = perm[start : start + self.batch_size]
                    opt.zero_grad()
                    out_logits = net(torch.from_numpy(X_tr[bi]), torch.from_numpy(c_tr[bi]), torch.from_numpy(b_tr[bi]))
                    loss = self._binom_logloss_bits(
                        out_logits,
                        torch.from_numpy(k_tr[bi]),
                        torch.from_numpy(n_tr[bi]),
                        torch.from_numpy(w_tr[bi]),
                    )
                    loss.backward()
                    opt.step()
                sched.step()

                net.eval()
                with torch.no_grad():
                    va_logits = net(t_X_va, t_c_va, t_b_va)
                    va_loss = float(self._binom_logloss_bits(va_logits, t_k_va, t_n_va, t_w_va).item())
                    if va_loss < best_loss:
                        best_loss = va_loss
                        best_state = copy.deepcopy(net.state_dict())

            net.load_state_dict(best_state)
            net.eval()
            with torch.no_grad():
                va_probs = torch.sigmoid(net(t_X_va, t_c_va, t_b_va)).numpy()
            oof_q[va_idx] = va_probs

            self.imputers_.append(imp)
            self.scalers_.append(scl)
            self.models_.append(net)

        return oof_q

    def predict(self, X: np.ndarray, base_logits: np.ndarray) -> np.ndarray:
        assert len(self.models_) > 0, "ResidualCulturalMLP not fitted."
        X_num = X[:, :-3]
        c_t = torch.from_numpy(np.nan_to_num(X[:, -3:], nan=0.0).astype(np.int64))
        b_t = torch.from_numpy(base_logits.astype(np.float32))
        logits_list = []
        for imp, scl, net in zip(self.imputers_, self.scalers_, self.models_):
            X_n = np.clip(scl.transform(imp.transform(X_num)), -5.0, 5.0).astype(np.float32)
            net.eval()
            with torch.no_grad():
                logits_list.append(net(torch.from_numpy(X_n), c_t, b_t).numpy())
        mean_logits = np.mean(logits_list, axis=0)
        return 1.0 / (1.0 + np.exp(-np.clip(mean_logits, -30.0, 30.0)))
