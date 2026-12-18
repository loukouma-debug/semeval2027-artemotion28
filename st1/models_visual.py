"""Pure-pixel 8-class cross-cultural visual emotion models for ST1 Pro v3.

Strictly painting-disjoint and 100% pure-pixel across ALL cached vision backbones
(CLIP ViT-B/32 + SigLIP ViT-B/16 + SigLIP-2 Base + DINOv2-Base CLS+Patch + optional
CLIP ViT-L/14 + emotion/cultural probes + 28 color/HSV/texture stats). Zero filename/title leakage.

4 Diverse Pure-Pixel Visual Components:
  - V1: Multi-backbone cosine k-NN with 3-level empirical-Bayes hierarchical shrinkage
  - V2: Batched PyTorch 3-level hierarchical soft-target multinomial logistic regression
        (Global -> Cultural Region residual -> Language residual) on ALL vision backbones
  - V3: Painting-level pure-pixel LightGBM visual emotion likelihood model
  - V4: Non-linear Degree-3 Multi-Backbone Poly-Cosine RKHS Kernel 3-level hierarchical model
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import pandas as pd
import lightgbm as lgb
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.special import softmax
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import StandardScaler

from st1.data import LANGUAGE_REGIONS, NUM_CLASSES

VISION_BACKBONE_SPECS: list[tuple[str, float, int]] = [
    ("clip_image", 0.52, 72),
    ("siglip_image", 0.62, 88),
    ("siglip2_image", 0.72, 96),
    ("dinov2_cls", 0.48, 72),
    ("dinov2_patch", 0.44, 64),
    ("clip_large_image", 0.74, 96),
]


def _safe_log(p: np.ndarray) -> np.ndarray:
    return np.log(np.clip(p, 1e-6, 1.0)).astype(np.float32)


def _summarize_emotion_probes(emotion_probes_32: np.ndarray) -> np.ndarray:
    """Aggregate 32 CLIP emotion prompts (4 per emotion) into 16 mean/max features."""
    reshaped = emotion_probes_32.reshape(-1, NUM_CLASSES, 4)
    return np.hstack([reshaped.mean(axis=2), reshaped.max(axis=2)]).astype(np.float32)


def _l2_norm(x: np.ndarray) -> np.ndarray:
    return (x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-8)).astype(np.float32)


@dataclass
class PurePixelVisualModel:
    """Fits V1 (Multi-Backbone k-NN), V2 (3-level Hier Linear), V3 (GBDT), and V4 (Poly-Cosine RKHS Kernel)."""

    n_svd: int = 80
    use_siglip: bool = True
    seed: int = 42

    def _active_backbones(self, vis_bank: dict) -> list[tuple[str, float, int]]:
        if not self.use_siglip:
            return [("clip_image", 1.0, self.n_svd)]
        return [(k, w, d) for k, w, d in VISION_BACKBONE_SPECS if k in vis_bank]

    def _get_aux_matrix(self, vis_bank: dict, idxs: np.ndarray) -> np.ndarray:
        parts = [
            vis_bank["emotion_probes"][idxs],
            vis_bank["cultural_probes"][idxs],
            vis_bank["color_texture"][idxs],
        ]
        if "clip_large_emo_probes" in vis_bank:
            parts.append(vis_bank["clip_large_emo_probes"][idxs])
        if "clip_large_cul_probes" in vis_bank:
            parts.append(vis_bank["clip_large_cul_probes"][idxs])
        return np.hstack(parts).astype(np.float32)

    def _compute_poly_kernel(self, vis_bank: dict, q_idxs: np.ndarray) -> np.ndarray:
        K = np.zeros((len(q_idxs), self.n_tr_paintings), dtype=np.float32)
        w_sum = 0.0
        for (bb_key, w_bb, _), tr_norm in zip(self.active_bb, self.tr_bb_norms):
            qn = _l2_norm(vis_bank[bb_key][q_idxs])
            sim = np.clip(qn @ tr_norm.T, -1.0, 1.0)
            K += float(w_bb) * ((0.5 + 0.5 * sim) ** 3.0)
            w_sum += float(w_bb)
        return K / max(w_sum, 1e-6)

    def _fit_3level_softmax_lbfgs(
        self,
        Z_t: torch.Tensor,
        Y_g: torch.Tensor,
        Y_r: torch.Tensor,
        M_r: torch.Tensor,
        Y_l: torch.Tensor,
        M_l: torch.Tensor,
        reg_g: float,
        reg_r: float,
        reg_l: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        d_feat = Z_t.shape[1]
        n_r, n_l = len(self.regs), len(self.langs)

        W_g = nn.Parameter(torch.zeros(d_feat, NUM_CLASSES))
        b_g = nn.Parameter(torch.tensor(np.log(self.glob_prior + 1e-6), dtype=torch.float32))
        opt_g = torch.optim.LBFGS([W_g, b_g], lr=0.8, max_iter=75, line_search_fn="strong_wolfe")

        def cl_g():
            opt_g.zero_grad()
            logp = F.log_softmax(Z_t @ W_g + b_g, dim=-1)
            loss = -(Y_g * logp).sum(dim=-1).mean() + reg_g * (W_g ** 2).sum()
            loss.backward()
            return loss

        opt_g.step(cl_g)
        with torch.no_grad():
            base_g = (Z_t @ W_g + b_g).detach()

        W_r = nn.Parameter(torch.zeros(n_r, d_feat, NUM_CLASSES))
        b_r = nn.Parameter(torch.zeros(n_r, NUM_CLASSES))
        opt_r = torch.optim.LBFGS([W_r, b_r], lr=0.8, max_iter=60, line_search_fn="strong_wolfe")

        def cl_r():
            opt_r.zero_grad()
            logits = base_g.unsqueeze(0) + torch.einsum("pd,rdc->rpc", Z_t, W_r) + b_r.unsqueeze(1)
            ce = -(Y_r * F.log_softmax(logits, dim=-1)).sum(dim=-1)
            loss = (ce * M_r).sum() / (M_r.sum() + 1e-6) + reg_r * (W_r ** 2).sum() + 5e-4 * (b_r ** 2).sum()
            loss.backward()
            return loss

        opt_r.step(cl_r)
        with torch.no_grad():
            base_r = (base_g.unsqueeze(0) + torch.einsum("pd,rdc->rpc", Z_t, W_r) + b_r.unsqueeze(1)).detach()

        W_l = nn.Parameter(torch.zeros(n_l, d_feat, NUM_CLASSES))
        b_l = nn.Parameter(torch.zeros(n_l, NUM_CLASSES))
        opt_l = torch.optim.LBFGS([W_l, b_l], lr=0.8, max_iter=60, line_search_fn="strong_wolfe")
        base_parent = base_r[torch.tensor(self.l_to_r, dtype=torch.long)]

        def cl_l():
            opt_l.zero_grad()
            logits = base_parent + torch.einsum("pd,ldc->lpc", Z_t, W_l) + b_l.unsqueeze(1)
            ce = -(Y_l * F.log_softmax(logits, dim=-1)).sum(dim=-1)
            loss = (ce * M_l).sum() / (M_l.sum() + 1e-6) + reg_l * (W_l ** 2).sum() + 3e-4 * (b_l ** 2).sum()
            loss.backward()
            return loss

        opt_l.step(cl_l)
        return (
            W_g.detach().numpy().copy(),
            b_g.detach().numpy().copy(),
            W_r.detach().numpy().copy(),
            b_r.detach().numpy().copy(),
            W_l.detach().numpy().copy(),
            b_l.detach().numpy().copy(),
        )

    def _predict_3level(
        self, Z_q: np.ndarray, params: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]
    ) -> np.ndarray:
        W_g, b_g, W_r, b_r, W_l, b_l = params
        base_g = Z_q @ W_g + b_g
        base_r = base_g[None, :, :] + np.einsum("pd,rdc->rpc", Z_q, W_r) + b_r[:, None, :]
        logits = base_r[self.l_to_r] + np.einsum("pd,ldc->lpc", Z_q, W_l) + b_l[:, None, :]
        return softmax(logits, axis=-1).astype(np.float32)

    def fit(
        self,
        train_df: pd.DataFrame,
        vis_bank: dict,
        langs: list[str],
        regs: list[str],
    ) -> "PurePixelVisualModel":
        torch.set_num_threads(min(6, torch.get_num_threads()))
        torch.manual_seed(self.seed)

        self.langs = list(langs)
        self.regs = list(regs)
        self.l2i = {l: i for i, l in enumerate(self.langs)}
        self.r2i = {r: i for i, r in enumerate(self.regs)}
        self.l_to_r = np.array([self.r2i[LANGUAGE_REGIONS[l]] for l in self.langs], dtype=np.int64)
        self.active_bb = self._active_backbones(vis_bank)

        img2idx = vis_bank["img2idx"]
        row_iidx = train_df["image"].map(img2idx).to_numpy(dtype=np.int64)
        tr_uniq = np.unique(row_iidx)
        tr_map = {idx: loc for loc, idx in enumerate(tr_uniq)}
        n_p = len(tr_uniq)
        self.n_tr_paintings = n_p

        loc_tr = np.array([tr_map[idx] for idx in row_iidx], dtype=np.int64)
        y_tr = train_df["y"].to_numpy(dtype=np.int64)
        l_tr = train_df["language"].map(self.l2i).to_numpy(dtype=np.int64)
        r_tr = train_df["region"].map(self.r2i).to_numpy(dtype=np.int64)

        cnt_glob = np.zeros((n_p, NUM_CLASSES), dtype=np.float32)
        cnt_reg = np.zeros((len(self.regs), n_p, NUM_CLASSES), dtype=np.float32)
        cnt_lang = np.zeros((len(self.langs), n_p, NUM_CLASSES), dtype=np.float32)
        np.add.at(cnt_glob, (loc_tr, y_tr), 1.0)
        np.add.at(cnt_reg, (r_tr, loc_tr, y_tr), 1.0)
        np.add.at(cnt_lang, (l_tr, loc_tr, y_tr), 1.0)

        self.p_glob_tr = cnt_glob / np.maximum(cnt_glob.sum(axis=1, keepdims=True), 1.0)
        self.glob_prior = (cnt_glob.sum(axis=0) + 1.0)
        self.glob_prior /= self.glob_prior.sum()

        self.reg_prior = (cnt_reg.sum(axis=1) + 1.0)
        self.reg_prior /= self.reg_prior.sum(axis=1, keepdims=True)

        self.lang_prior = (cnt_lang.sum(axis=1) + 1.0)
        self.lang_prior /= self.lang_prior.sum(axis=1, keepdims=True)

        # --- V1: Store L2-normalized multi-backbone pure-pixel embeddings for k-NN & RKHS ---
        self.tr_bb_norms = [_l2_norm(vis_bank[k][tr_uniq]) for k, _, _ in self.active_bb]
        self.cnt_reg_tr = cnt_reg
        self.cnt_lang_tr = cnt_lang

        # --- Shared multi-backbone SVD + aux feature matrix Z ---
        self.bb_scalers: list[StandardScaler] = []
        self.bb_svds: list[TruncatedSVD] = []
        for bb_key, _w, n_comp in self.active_bb:
            sc = StandardScaler().fit(vis_bank[bb_key][tr_uniq])
            svd = TruncatedSVD(n_components=min(n_comp, n_p - 2), random_state=self.seed).fit(
                sc.transform(vis_bank[bb_key][tr_uniq])
            )
            self.bb_scalers.append(sc)
            self.bb_svds.append(svd)

        aux_tr = self._get_aux_matrix(vis_bank, tr_uniq)
        self.sc_aux = StandardScaler().fit(aux_tr)
        Z_tr = self._transform_to_Z(vis_bank, tr_uniq, fit_sc2=True)

        # Shared hierarchical targets
        Y_g = torch.tensor(self.p_glob_tr, dtype=torch.float32)
        n_reg_p = cnt_reg.sum(axis=2)
        Y_r = torch.tensor(cnt_reg / np.maximum(n_reg_p[:, :, None], 1.0), dtype=torch.float32)
        M_r = torch.tensor(np.sqrt(np.minimum(n_reg_p, 15.0)), dtype=torch.float32)
        n_lang_p = cnt_lang.sum(axis=2)
        Y_l = torch.tensor(cnt_lang / np.maximum(n_lang_p[:, :, None], 1.0), dtype=torch.float32)
        M_l = torch.tensor(np.sqrt(np.minimum(n_lang_p, 10.0)), dtype=torch.float32)

        # --- V2: 3-Level Hierarchical Linear Softmax over ALL Vision Backbones ---
        reg_scale = max(1.0, len(self.active_bb) * 0.65)
        self.v2_params = self._fit_3level_softmax_lbfgs(
            torch.tensor(Z_tr, dtype=torch.float32),
            Y_g, Y_r, M_r, Y_l, M_l,
            reg_g=0.040 * reg_scale,
            reg_r=0.010 * reg_scale,
            reg_l=0.008 * reg_scale,
        )

        # --- V4: Non-linear Degree-3 Multi-Backbone Poly-Cosine RKHS Kernel ---
        K_tr = self._compute_poly_kernel(vis_bank, tr_uniq)
        self.rkhs_svd = TruncatedSVD(n_components=min(280, n_p - 2), random_state=self.seed).fit(K_tr)
        Z_rkhs = self.rkhs_svd.transform(K_tr).astype(np.float32)
        self.rkhs_sc = StandardScaler().fit(Z_rkhs)
        Z_rkhs_s = self.rkhs_sc.transform(Z_rkhs).astype(np.float32)
        self.v4_params = self._fit_3level_softmax_lbfgs(
            torch.tensor(Z_rkhs_s, dtype=torch.float32),
            Y_g, Y_r, M_r, Y_l, M_l,
            reg_g=0.055,
            reg_r=0.014,
            reg_l=0.011,
        )

        # --- V3: Pure-Pixel Painting-Level LightGBM ---
        X_gbdt_p = self._build_gbdt_features(vis_bank, tr_uniq, Z_tr)
        X_exp = np.repeat(X_gbdt_p, NUM_CLASSES, axis=0)
        y_exp = np.tile(np.arange(NUM_CLASSES), n_p)
        w_exp = self.p_glob_tr.ravel()
        keep = w_exp > 1e-5
        self.gbdt_glob = lgb.LGBMClassifier(
            objective="multiclass",
            num_class=NUM_CLASSES,
            n_estimators=180,
            learning_rate=0.04,
            num_leaves=15,
            min_child_samples=40,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.45,
            reg_alpha=1.8,
            reg_lambda=10.0,
            n_jobs=6,
            random_state=self.seed,
            verbose=-1,
        )
        self.gbdt_glob.fit(X_exp[keep], y_exp[keep], sample_weight=w_exp[keep])
        return self

    def _transform_to_Z(self, vis_bank: dict, idxs: np.ndarray, fit_sc2: bool = False) -> np.ndarray:
        parts = []
        for (bb_key, w_bb, _), sc, svd in zip(self.active_bb, self.bb_scalers, self.bb_svds):
            z_b = svd.transform(sc.transform(vis_bank[bb_key][idxs])) * float(w_bb)
            parts.append(z_b)
        parts.append(self.sc_aux.transform(self._get_aux_matrix(vis_bank, idxs)) * 0.70)
        Z = np.hstack(parts).astype(np.float32)
        if fit_sc2:
            self.sc_Z = StandardScaler().fit(Z)
        return self.sc_Z.transform(Z).astype(np.float32)

    def _build_gbdt_features(self, vis_bank: dict, idxs: np.ndarray, Z_all: np.ndarray) -> np.ndarray:
        blocks = []
        offset = 0
        for svd in self.bb_svds:
            k = min(20, svd.n_components)
            blocks.append(Z_all[:, offset : offset + k])
            offset += svd.n_components
        blocks.extend([
            _summarize_emotion_probes(vis_bank["emotion_probes"][idxs]),
            vis_bank["cultural_probes"][idxs],
            vis_bank["color_texture"][idxs],
        ])
        if "clip_large_emo_probes" in vis_bank:
            blocks.append(_summarize_emotion_probes(vis_bank["clip_large_emo_probes"][idxs]))
        return np.hstack(blocks).astype(np.float32)

    def predict_unique_images(
        self, image_names: list[str], vis_bank: dict
    ) -> dict[str, np.ndarray]:
        """Predict 8-class visual posteriors (L, N_unique_img, 8) across V1..V4."""
        img2idx = vis_bank["img2idx"]
        idx_arr = np.array([img2idx[im] for im in image_names], dtype=np.int64)
        n_img = len(idx_arr)
        n_l, n_r = len(self.langs), len(self.regs)

        # --- V1: Multi-Backbone Weighted Cosine k-NN ---
        sim = np.zeros((n_img, self.n_tr_paintings), dtype=np.float32)
        w_sum = 0.0
        for (bb_key, w_bb, _), tr_norm in zip(self.active_bb, self.tr_bb_norms):
            qn = _l2_norm(vis_bank[bb_key][idx_arr])
            sim += float(w_bb) * (qn @ tr_norm.T)
            w_sum += float(w_bb)
        sim /= max(w_sum, 1e-6)

        top_k = min(45, sim.shape[1])
        part = np.argpartition(-sim, top_k - 1, axis=1)[:, :top_k]
        rows_a = np.arange(n_img)[:, None]
        top_sims = sim[rows_a, part]
        w_knn = np.zeros_like(sim, dtype=np.float32)
        w1 = softmax((top_sims - top_sims.max(axis=1, keepdims=True)) * 15.0, axis=1)
        w2 = softmax((top_sims - top_sims.max(axis=1, keepdims=True)) * 24.0, axis=1)
        w_knn[rows_a, part] = 0.5 * (w1 + w2)

        p_v1 = np.zeros((n_l, n_img, NUM_CLASSES), dtype=np.float32)
        for r_idx in range(n_r):
            n_r_cnt = self.cnt_reg_tr[r_idx].sum(axis=1, keepdims=True)
            pr_reg = (self.cnt_reg_tr[r_idx] + 2.5 * self.p_glob_tr) / (n_r_cnt + 2.5)
            knn_reg_r = w_knn @ pr_reg
            for l_idx in range(n_l):
                if self.l_to_r[l_idx] != r_idx:
                    continue
                w_l_cnt = w_knn @ self.cnt_lang_tr[l_idx]
                w_l_tot = w_l_cnt.sum(axis=1, keepdims=True)
                adj_reg = knn_reg_r * (self.lang_prior[l_idx] / (self.reg_prior[r_idx] + 1e-8))[None, :]
                adj_reg /= np.maximum(adj_reg.sum(axis=1, keepdims=True), 1e-8)
                p_v1[l_idx] = (w_l_cnt + 1.8 * adj_reg) / (w_l_tot + 1.8)

        # --- V2: 3-Level Hierarchical Linear Multi-Backbone ---
        Z_q = self._transform_to_Z(vis_bank, idx_arr, fit_sc2=False)
        p_v2 = self._predict_3level(Z_q, self.v2_params)

        # --- V4: Non-linear Poly-Cosine RKHS Kernel ---
        Z_rkhs_q = self.rkhs_sc.transform(self.rkhs_svd.transform(self._compute_poly_kernel(vis_bank, idx_arr))).astype(np.float32)
        p_v4 = self._predict_3level(Z_rkhs_q, self.v4_params)

        # --- V3: Global Pure-Pixel Visual GBDT adjusted by Language Prior ---
        X_gbdt_q = self._build_gbdt_features(vis_bank, idx_arr, Z_q)
        p_g_v3 = np.clip(self.gbdt_glob.predict_proba(X_gbdt_q), 1e-6, 1.0).astype(np.float32)
        log_lr_v3 = np.log(p_g_v3) - np.log(self.glob_prior + 1e-8)[None, :]
        p_v3 = softmax(np.log(self.lang_prior + 1e-8)[:, None, :] + log_lr_v3[None, :, :], axis=-1).astype(np.float32)

        p_blend = (0.20 * p_v1 + 0.36 * p_v2 + 0.16 * p_v3 + 0.28 * p_v4).astype(np.float32)
        p_blend /= np.maximum(p_blend.sum(axis=-1, keepdims=True), 1e-8)

        log_prior = _safe_log(self.lang_prior)[:, None, :]
        return {
            "p_v1": p_v1,
            "p_v2": p_v2,
            "p_v3": p_v3,
            "p_v4": p_v4,
            "p_blend": p_blend,
            "llr_v1": _safe_log(p_v1) - log_prior,
            "llr_v2": _safe_log(p_v2) - log_prior,
            "llr_v3": _safe_log(p_v3) - log_prior,
            "llr_v4": _safe_log(p_v4) - log_prior,
            "llr_blend": _safe_log(p_blend) - log_prior,
            "lang_prior": self.lang_prior.copy(),
            "emo_probe_summary": _summarize_emotion_probes(vis_bank["emotion_probes"][idx_arr]),
            "cul_probes": vis_bank["cultural_probes"][idx_arr],
            "col_texture": vis_bank["color_texture"][idx_arr],
        }

    def predict_rows(self, df: pd.DataFrame, vis_bank: dict) -> dict[str, np.ndarray]:
        """Row-independent pure-pixel visual predictions for any DataFrame with ['language', 'image']."""
        uniq_imgs = sorted(df["image"].unique().tolist())
        u2loc = {im: i for i, im in enumerate(uniq_imgs)}
        pack = self.predict_unique_images(uniq_imgs, vis_bank)

        img_loc = df["image"].map(u2loc).to_numpy(dtype=np.int64)
        l_idx = df["language"].map(self.l2i).to_numpy(dtype=np.int64)

        return {
            "p_v1": pack["p_v1"][l_idx, img_loc],
            "p_v2": pack["p_v2"][l_idx, img_loc],
            "p_v3": pack["p_v3"][l_idx, img_loc],
            "p_v4": pack["p_v4"][l_idx, img_loc],
            "p_blend": pack["p_blend"][l_idx, img_loc],
            "llr_v1": pack["llr_v1"][l_idx, img_loc],
            "llr_v2": pack["llr_v2"][l_idx, img_loc],
            "llr_v3": pack["llr_v3"][l_idx, img_loc],
            "llr_v4": pack["llr_v4"][l_idx, img_loc],
            "llr_blend": pack["llr_blend"][l_idx, img_loc],
            "lang_prior": pack["lang_prior"][l_idx],
            "emo_probe_summary": pack["emo_probe_summary"][img_loc],
            "cul_probes": pack["cul_probes"][img_loc],
            "col_texture": pack["col_texture"][img_loc],
        }
