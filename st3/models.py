"""ST3 Pro-Grade Image-Only Cross-Cultural Sentiment Models (100% Pure Pixels, 4-5 Vision Backbones).

Six genuinely diverse, strongly regularized model families trained strictly on painting-disjoint folds
using ALL training annotations (152,447 votes across n >= 1) + 8-emotion & auxiliary painting supervision:

  - S1: 3-Level Hierarchical Multi-Backbone Binomial LR (Full 3,672-d+ pure pixels, asymmetric reg)
        + Empirical-Bayes Cross-Cultural Covariance (Sigma) Wiener Smoothing (S1_wiener)
  - S2: 8-Emotion Multi-Task 3-Level Hierarchical Model (28 languages x 8 emotions = 224 heads,
        summed over the 4 positive emotions -> preserves awe-vs-fear & contentment-vs-disgust contrast!)
  - S3: Full-Dimension Multi-Task Contrast + 8-Emotion + Aux Art-Genre Low-Rank Factor Neural Net (PyTorch)
        Directly optimizes Binomial NLL + Differentiable Within-Painting Pearson Contrast Loss!
  - S4: Non-Linear Degree-3 Multi-Backbone Polynomial-Cosine RKHS Kernel Hierarchical Model (360 basis)
  - S5: Leak-Free OOF Residual CatBoost (Symmetric Oblivious Trees, anchored at S1+S2+S3+S4)
  - S6: Leak-Free OOF Residual LightGBM (anchored at S1+S2+S3+S4)
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostRegressor, Pool
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import minimize
from scipy.special import expit, logit, softmax
from sklearn.decomposition import TruncatedSVD
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from st3.data import EIGHT_EMOTIONS, LANGUAGE_REGIONS, MIN_EVAL_ANNOTATORS, POS_EMO_INDICES


def _safe_logit(p: np.ndarray) -> np.ndarray:
    return logit(np.clip(p, 1e-5, 1.0 - 1e-5)).astype(np.float32)


def load_multi_pure_pixel_bank(required_images: list[str] | None = None) -> dict[str, np.ndarray | dict]:
    """Load unified 100% pure-pixel multi-backbone visual bank (auto-attaches every cached backbone!)."""
    from st1.features_visual import load_or_build_st1_visual_features
    from st3.extract_siglip import load_or_build_siglip_cache
    from st3.extract_vision_pro import (
        CLIPL14_CACHE,
        DINOV2_CACHE,
        SIGLIP2_CACHE,
        load_or_build_clipl14_cache,
        load_or_build_dinov2_cache,
        load_or_build_siglip2_cache,
    )

    clip_bank = load_or_build_st1_visual_features(required_images=required_images, include_siglip=False)
    sig_bank = load_or_build_siglip_cache(required_images=required_images)

    img_names = clip_bank["image_names"].tolist()

    def _align(src_bank: dict, key: str) -> np.ndarray:
        m = src_bank["img2idx"]
        arr = np.vstack([src_bank[key][m[im]] for im in img_names]).astype(np.float32)
        return arr

    bank: dict[str, np.ndarray | dict] = {
        "image_names": np.array(img_names),
        "img2idx": clip_bank["img2idx"],
        "clip_image": clip_bank["clip_image"].astype(np.float32),          # (N, 512)
        "siglip_image": _align(sig_bank, "siglip_image"),                  # (N, 768)
        "emotion_probes": clip_bank["emotion_probes"].astype(np.float32),  # (N, 32)
        "cultural_probes": clip_bank["cultural_probes"].astype(np.float32),# (N, 28)
        "color_texture": clip_bank["color_texture"].astype(np.float32),    # (N, 28)
    }

    if DINOV2_CACHE.exists():
        d_bank = load_or_build_dinov2_cache(required_images=required_images)
        bank["dinov2_cls"] = _align(d_bank, "dinov2_cls")                  # (N, 768)
        bank["dinov2_patch"] = _align(d_bank, "dinov2_patch")              # (N, 768)

    if SIGLIP2_CACHE.exists():
        s2_bank = load_or_build_siglip2_cache(required_images=required_images)
        bank["siglip2_image"] = _align(s2_bank, "siglip2_image")           # (N, 768)

    if CLIPL14_CACHE.exists():
        cl_bank = load_or_build_clipl14_cache(required_images=required_images)
        bank["clip_large_image"] = _align(cl_bank, "clip_large_image")     # (N, 768)
        bank["clip_large_emo_probes"] = _align(cl_bank, "clip_large_emo_probes")  # (N, 32)
        bank["clip_large_cul_probes"] = _align(cl_bank, "clip_large_cul_probes")  # (N, 28)

    return bank


# Backward-compatible alias
load_dual_pure_pixel_bank = load_multi_pure_pixel_bank


def _build_painting_matrices(
    train_df: pd.DataFrame,
    langs: list[str],
    regs: list[str],
    img2idx: dict[str, int],
    emo_counts_df: pd.DataFrame | None = None,
    paint_meta_df: pd.DataFrame | None = None,
):
    """Build painting-level (n_p, L) count matrices + optional 8-emotion (n_p, L, 8) & aux style/genre labels."""
    l2i = {l: i for i, l in enumerate(langs)}
    r2i = {r: i for i, r in enumerate(regs)}
    l_to_r = np.array([r2i[LANGUAGE_REGIONS[l]] for l in langs], dtype=np.int64)

    uniq_imgs = sorted(train_df["image"].unique().tolist())
    u2loc = {im: i for i, im in enumerate(uniq_imgs)}
    n_p = len(uniq_imgs)
    n_l = len(langs)

    k_mat = np.zeros((n_p, n_l), dtype=np.float32)
    n_mat = np.zeros((n_p, n_l), dtype=np.float32)
    for im, l, k, n in zip(train_df["image"], train_df["language"], train_df["k"], train_df["n"]):
        p_loc = u2loc[im]
        l_loc = l2i[l]
        k_mat[p_loc, l_loc] += float(k)
        n_mat[p_loc, l_loc] += float(n)

    emo8_mat = np.zeros((n_p, n_l, 8), dtype=np.float32)
    if emo_counts_df is not None:
        sub_e = emo_counts_df[emo_counts_df["image"].isin(u2loc)]
        e_vals = sub_e[EIGHT_EMOTIONS].to_numpy(dtype=np.float32)
        for im, l, vec in zip(sub_e["image"], sub_e["language"], e_vals):
            if l in l2i:
                emo8_mat[u2loc[im], l2i[l]] += vec

    style_ids = np.zeros(n_p, dtype=np.int64)
    genre_ids = np.zeros(n_p, dtype=np.int64)
    n_styles, n_genres = 1, 1
    if paint_meta_df is not None:
        s_map = dict(zip(paint_meta_df["image"], paint_meta_df["art_style"]))
        g_map = dict(zip(paint_meta_df["image"], paint_meta_df["genre"]))
        uniq_s = sorted({s_map.get(im, "unknown") for im in uniq_imgs})
        uniq_g = sorted({g_map.get(im, "unknown") for im in uniq_imgs})
        s2i = {s: i for i, s in enumerate(uniq_s)}
        g2i = {g: i for i, g in enumerate(uniq_g)}
        style_ids = np.array([s2i[s_map.get(im, "unknown")] for im in uniq_imgs], dtype=np.int64)
        genre_ids = np.array([g2i[g_map.get(im, "unknown")] for im in uniq_imgs], dtype=np.int64)
        n_styles, n_genres = len(uniq_s), len(uniq_g)

    bank_idx = np.array([img2idx[im] for im in uniq_imgs], dtype=np.int64)
    return {
        "uniq_imgs": uniq_imgs,
        "bank_idx": bank_idx,
        "k_mat": k_mat,
        "n_mat": n_mat,
        "emo8_mat": emo8_mat,
        "style_ids": style_ids,
        "genre_ids": genre_ids,
        "n_styles": n_styles,
        "n_genres": n_genres,
        "l2i": l2i,
        "r2i": r2i,
        "l_to_r": l_to_r,
    }


def _l2_unit(x: np.ndarray) -> np.ndarray:
    return (x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-8)).astype(np.float32)


class MultiBackboneFullNormTransform:
    """Leakage-free fold-wise block-balanced transform preserving 100% of ALL pure-pixel vision backbones."""

    def fit_transform(self, bank: dict, idx: np.ndarray) -> np.ndarray:
        prb_list = [bank["emotion_probes"][idx], bank["cultural_probes"][idx]]
        if "clip_large_emo_probes" in bank:
            prb_list.extend([bank["clip_large_emo_probes"][idx], bank["clip_large_cul_probes"][idx]])
        prb = np.hstack(prb_list)
        col = bank["color_texture"][idx]
        self.sc_prb = StandardScaler().fit(prb)
        self.sc_col = StandardScaler().fit(col)
        self.prb_dim = prb.shape[1]
        return self.transform(bank, idx)

    def transform(self, bank: dict, idx: np.ndarray) -> np.ndarray:
        blocks = [
            _l2_unit(bank["clip_image"][idx]) * 0.85,
            _l2_unit(bank["siglip_image"][idx]) * 1.05,
        ]
        if "siglip2_image" in bank:
            blocks.append(_l2_unit(bank["siglip2_image"][idx]) * 1.15)
        if "dinov2_cls" in bank:
            blocks.append(_l2_unit(bank["dinov2_cls"][idx]) * 0.85)
            blocks.append(_l2_unit(bank["dinov2_patch"][idx]) * 0.75)
        if "clip_large_image" in bank:
            blocks.append(_l2_unit(bank["clip_large_image"][idx]) * 1.15)

        prb_list = [bank["emotion_probes"][idx], bank["cultural_probes"][idx]]
        if "clip_large_emo_probes" in bank:
            prb_list.extend([bank["clip_large_emo_probes"][idx], bank["clip_large_cul_probes"][idx]])
        prb = np.clip(self.sc_prb.transform(np.hstack(prb_list)), -4.0, 4.0) / np.sqrt(float(self.prb_dim))
        col = np.clip(self.sc_col.transform(bank["color_texture"][idx]), -4.0, 4.0) / np.sqrt(28.0)

        blocks.append(prb.astype(np.float32) * 0.50)
        blocks.append(col.astype(np.float32) * 0.35)
        return np.hstack(blocks).astype(np.float32)


class MultiBackboneCompactSVD:
    """Compact fold-wise SVD across all available pure-pixel backbones for GBDT/CatBoost."""

    def __init__(self, n_per_backbone: int = 20, seed: int = 42):
        self.n_per = n_per_backbone
        self.seed = seed

    def fit(self, bank: dict, idx: np.ndarray) -> "MultiBackboneCompactSVD":
        self.keys = [k for k in ("clip_image", "siglip_image", "siglip2_image", "dinov2_cls", "clip_large_image") if k in bank]
        self.scalers = {}
        self.svds = {}
        n_max = len(idx) - 2
        for k in self.keys:
            sc = StandardScaler().fit(bank[k][idx])
            sv = TruncatedSVD(n_components=min(self.n_per, n_max), random_state=self.seed).fit(sc.transform(bank[k][idx]))
            self.scalers[k] = sc
            self.svds[k] = sv
        return self

    def transform(self, bank: dict, idx: np.ndarray) -> np.ndarray:
        return np.hstack([self.svds[k].transform(self.scalers[k].transform(bank[k][idx])) for k in self.keys]).astype(np.float32)


# ======================================================================================
# Official Baseline Exact Replica (CLIP-only, n>=5, C=0.3 Language-Interaction LR)
# ======================================================================================
def fit_predict_official_st3_baseline(
    train_df: pd.DataFrame,
    query_df: pd.DataFrame,
    bank: dict,
    langs: list[str],
    C: float = 0.3,
) -> np.ndarray:
    tr5 = train_df[train_df["n"] >= MIN_EVAL_ANNOTATORS].copy()
    l2i = {l: i for i, l in enumerate(langs)}
    img2idx = bank["img2idx"]
    clip_all = bank["clip_image"]

    def _featurize(df_sub: pd.DataFrame) -> np.ndarray:
        img = clip_all[df_sub["image"].map(img2idx).to_numpy()]
        oh = np.zeros((len(df_sub), len(langs)), dtype=np.float32)
        for row_i, lang in enumerate(df_sub["language"]):
            if lang in l2i:
                oh[row_i, l2i[lang]] = 1.0
        inter = (oh[:, :, None] * img[:, None, :]).reshape(len(df_sub), -1)
        return np.hstack([img, oh, inter]).astype(np.float32)

    X_tr = _featurize(tr5)
    k = tr5["k"].to_numpy(dtype=np.float32)
    n = tr5["n"].to_numpy(dtype=np.float32)
    clf = LogisticRegression(C=C, max_iter=1000)
    clf.fit(
        np.vstack([X_tr, X_tr]),
        np.r_[np.ones(len(X_tr)), np.zeros(len(X_tr))],
        sample_weight=np.r_[k, n - k],
    )
    return clf.predict_proba(_featurize(query_df))[:, 1].astype(np.float32)


# ======================================================================================
# Empirical-Bayes Cross-Cultural Covariance (Sigma) Wiener Smoother
# ======================================================================================
class CulturalCovarianceWienerSmoother:
    """Borrows visual cultural contrast signal across correlated languages using train-only Sigma."""

    def __init__(self, gamma: float = 0.22):
        self.gamma = gamma

    def fit(self, k_mat: np.ndarray, n_mat: np.ndarray, l_to_r: np.ndarray) -> "CulturalCovarianceWienerSmoother":
        n_p, L = k_mat.shape
        mask = n_mat >= 2.0
        p_lang = (k_mat.sum(axis=0) + 2.0) / (n_mat.sum(axis=0) + 4.0)
        self.b_lang = np.log(p_lang / (1.0 - p_lang)).astype(np.float64)

        p_obs = np.where(mask, k_mat / np.maximum(n_mat, 1.0), 0.0)
        slope = np.maximum(p_lang * (1.0 - p_lang) + 0.02, 0.05)[None, :]
        z = np.where(mask, (p_obs - p_lang[None, :]) / slope, 0.0)
        b_var = np.where(mask, p_obs * (1.0 - p_obs) / np.maximum(n_mat - 1.0, 1.0) / (slope ** 2), 0.0)

        w = np.where(mask, n_mat / (n_mat + 3.0), 0.0)
        ws = np.sqrt(w)
        cnt_d = np.maximum(w.sum(axis=0), 1.0)
        diag_v = np.maximum((w * z * z).sum(axis=0) / cnt_d - (w * b_var).sum(axis=0) / cnt_d, 0.12)
        std_v = np.sqrt(diag_v)

        co = ws.T @ ws
        cov = (ws * z).T @ (ws * z) / np.maximum(co, 1.0)
        corr = np.clip(cov / np.maximum(np.outer(std_v, std_v), 1e-6), -0.8, 0.96)

        prior_c = np.full((L, L), 0.42, dtype=np.float64)
        for i in range(L):
            for j in range(L):
                if i == j:
                    prior_c[i, j] = 1.0
                elif l_to_r[i] == l_to_r[j]:
                    prior_c[i, j] = 0.56
        wm = co / (co + 25.0)
        shrunk_c = wm * corr + (1.0 - wm) * prior_c
        np.fill_diagonal(shrunk_c, 1.0)
        sig = shrunk_c * np.outer(std_v, std_v)
        sig = 0.5 * (sig + sig.T)
        ev, ec = np.linalg.eigh(sig)
        sig = (ec * np.maximum(ev, 0.05)[None, :]) @ ec.T

        # Reliability diagonal inversely proportional to effective painting count per language
        rel_n = cnt_d / np.median(cnt_d)
        noise_d = np.diag(self.gamma / np.clip(rel_n, 0.25, 3.0))
        self.W_wiener = (sig @ np.linalg.inv(sig + noise_d)).astype(np.float32)
        return self

    def smooth_probs(self, prob_mat: np.ndarray) -> np.ndarray:
        lg = _safe_logit(prob_mat)
        delta = lg - self.b_lang[None, :].astype(np.float32)
        sm_delta = delta @ self.W_wiener.T
        return np.clip(expit(self.b_lang[None, :].astype(np.float32) + sm_delta), 0.01, 0.99).astype(np.float32)


# ======================================================================================
# S1: 3-Level Hierarchical Multi-Backbone Binomial LR (Full 3,672-d+, Asymmetric Reg)
# ======================================================================================
class HierarchicalDualBackboneLR:
    """Fits Global + Regional + Language visual weights simultaneously on ALL n>=1 votes via L-BFGS.

    Includes a per-language `sub5` nuisance intercept offset `g_s5 * 1[n < 5]` that absorbs the
    systematic sampling-batch positivity shift between n < 5 and eligible n >= 5 pairs while
    retaining 100% of n >= 1 visual slope information!
    """

    def __init__(
        self,
        reg_g: float = 0.18,
        reg_r: float = 0.09,
        reg_l: float = 0.05,
        sub5_weight: float = 0.80,
        use_sub5_offset: bool = True,
        seed: int = 42,
    ):
        self.reg_g = reg_g
        self.reg_r = reg_r
        self.reg_l = reg_l
        self.sub5_weight = sub5_weight
        self.use_sub5_offset = use_sub5_offset
        self.seed = seed

    def fit(self, Z_tr: np.ndarray, k_mat: np.ndarray, n_mat: np.ndarray, l_to_r: np.ndarray, n_regs: int) -> "HierarchicalDualBackboneLR":
        torch.manual_seed(self.seed)
        self.l_to_r = l_to_r.copy()
        n_p, d = Z_tr.shape
        n_l = k_mat.shape[1]

        Z_t = torch.tensor(Z_tr, dtype=torch.float32)
        P_t = torch.tensor(k_mat / np.maximum(n_mat, 1.0), dtype=torch.float32)
        is_sub5 = (n_mat > 0) & (n_mat < 5.0)
        W_np = np.minimum(n_mat, 8.0) * np.where(is_sub5, self.sub5_weight, 1.0)
        W_t = torch.tensor(W_np, dtype=torch.float32)
        S5_t = torch.tensor(is_sub5.astype(np.float32))
        tot_w = W_t.sum() + 1e-6

        m5 = n_mat >= 5.0
        k5 = (k_mat * m5).sum(axis=0)
        n5 = (n_mat * m5).sum(axis=0)
        p_all = (k_mat.sum(axis=0) + 2.0) / (n_mat.sum(axis=0) + 4.0)
        p_lang = np.where(n5 >= 20, (k5 + 2.0 * p_all) / (n5 + 2.0), p_all)
        b_init = np.log(p_lang / (1.0 - p_lang)).astype(np.float32)

        w_g = nn.Parameter(torch.zeros(d))
        w_r = nn.Parameter(torch.zeros(n_regs, d))
        w_l = nn.Parameter(torch.zeros(n_l, d))
        b_l = nn.Parameter(torch.tensor(b_init, dtype=torch.float32))
        g_s5 = nn.Parameter(torch.zeros(n_l))
        r_idx_t = torch.tensor(l_to_r, dtype=torch.long)

        params = [w_g, w_r, w_l, b_l, g_s5] if self.use_sub5_offset else [w_g, w_r, w_l, b_l]
        opt = torch.optim.LBFGS(params, lr=0.8, max_iter=120, line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad()
            W_eff = w_g.unsqueeze(0) + w_r[r_idx_t] + w_l
            logits = Z_t @ W_eff.T + b_l.unsqueeze(0)
            if self.use_sub5_offset:
                logits = logits + S5_t * g_s5.unsqueeze(0)
            bce = F.binary_cross_entropy_with_logits(logits, P_t, reduction="none")
            nll = (bce * W_t).sum() / tot_w
            pen = (
                (self.reg_g / n_p) * (w_g ** 2).sum()
                + (self.reg_r / n_p) * (w_r ** 2).sum()
                + (self.reg_l / n_p) * (w_l ** 2).sum()
            )
            if self.use_sub5_offset:
                pen = pen + (0.01 / n_p) * (g_s5 ** 2).sum()
            loss = nll + pen
            loss.backward()
            return loss

        opt.step(closure)
        with torch.no_grad():
            self.W_eff = (w_g.unsqueeze(0) + w_r[r_idx_t] + w_l).detach().numpy().astype(np.float32)
            self.b_l = b_l.detach().numpy().astype(np.float32)
        return self

    def predict_matrix(self, Z_q: np.ndarray) -> np.ndarray:
        return expit(Z_q @ self.W_eff.T + self.b_l[None, :]).astype(np.float32)


# ======================================================================================
# S2: 8-Emotion Multi-Task 3-Level Hierarchical Model (28 langs x 8 emotions = 224 heads!)
# ======================================================================================
class EightEmotionHierarchicalModel:
    """Predicts full 8-emotion distributions per (painting, language), then sums positive emotions!

    Preserves awe-vs-fear and contentment-vs-disgust distinctions lost by binary valence collapse.
    """

    def __init__(self, reg_g: float = 0.06, reg_r: float = 0.04, reg_l: float = 0.075, seed: int = 42):
        self.reg_g = reg_g
        self.reg_r = reg_r
        self.reg_l = reg_l
        self.seed = seed

    def fit(self, Z_tr: np.ndarray, emo8_mat: np.ndarray, l_to_r: np.ndarray, n_regs: int) -> "EightEmotionHierarchicalModel":
        torch.manual_seed(self.seed)
        self.l_to_r = l_to_r.copy()
        n_p, d = Z_tr.shape
        n_l = emo8_mat.shape[1]

        Z_t = torch.tensor(Z_tr, dtype=torch.float32)  # (n_p, d)
        # Global painting 8-emotion soft target
        cnt_g = emo8_mat.sum(axis=1)  # (n_p, 8)
        Y_g = torch.tensor(cnt_g / np.maximum(cnt_g.sum(axis=1, keepdims=True), 1.0), dtype=torch.float32)
        gp = (cnt_g.sum(axis=0) + 1.0)
        gp /= gp.sum()

        # Regional counts (R, n_p, 8)
        cnt_r = np.zeros((n_regs, n_p, 8), dtype=np.float32)
        for li in range(n_l):
            cnt_r[l_to_r[li]] += emo8_mat[:, li, :]
        nr = cnt_r.sum(axis=2)  # (R, n_p)
        Y_r = torch.tensor(cnt_r / np.maximum(nr[:, :, None], 1.0), dtype=torch.float32)
        W_r_m = torch.tensor(np.minimum(nr, 12.0), dtype=torch.float32)

        # Language counts (L, n_p, 8)
        cnt_l = np.transpose(emo8_mat, (1, 0, 2))  # (L, n_p, 8)
        nl = cnt_l.sum(axis=2)  # (L, n_p)
        Y_l = torch.tensor(cnt_l / np.maximum(nl[:, :, None], 1.0), dtype=torch.float32)
        W_l_m = torch.tensor(np.minimum(nl, 8.0), dtype=torch.float32)

        # Stage 1: Global 8-emotion linear model
        Wg = nn.Parameter(torch.zeros(d, 8))
        bg = nn.Parameter(torch.tensor(np.log(gp + 1e-6), dtype=torch.float32))
        opt_g = torch.optim.LBFGS([Wg, bg], lr=0.8, max_iter=80, line_search_fn="strong_wolfe")

        def cl_g():
            opt_g.zero_grad()
            lp = F.log_softmax(Z_t @ Wg + bg, dim=-1)
            loss = -(Y_g * lp).sum(dim=-1).mean() + (self.reg_g / n_p) * (Wg ** 2).sum() * 20.0
            loss.backward()
            return loss

        opt_g.step(cl_g)
        with torch.no_grad():
            self.Wg = Wg.detach().numpy().copy()
            self.bg = bg.detach().numpy().copy()
            base_g = Z_t @ Wg.detach() + bg.detach()  # (n_p, 8)

        # Stage 2: Regional 8-emotion residuals
        Wr = nn.Parameter(torch.zeros(n_regs, d, 8))
        br = nn.Parameter(torch.zeros(n_regs, 8))
        opt_r = torch.optim.LBFGS([Wr, br], lr=0.8, max_iter=65, line_search_fn="strong_wolfe")

        def cl_r():
            opt_r.zero_grad()
            lg = base_g.unsqueeze(0) + torch.einsum("pd,rdc->rpc", Z_t, Wr) + br.unsqueeze(1)
            ce = -(Y_r * F.log_softmax(lg, dim=-1)).sum(dim=-1)
            loss = (ce * W_r_m).sum() / (W_r_m.sum() + 1e-6) + (self.reg_r / n_p) * (Wr ** 2).sum() * 2.5 + 1e-4 * (br ** 2).sum()
            loss.backward()
            return loss

        opt_r.step(cl_r)
        with torch.no_grad():
            self.Wr = Wr.detach().numpy().copy()
            self.br = br.detach().numpy().copy()
            base_r = base_g.unsqueeze(0) + torch.einsum("pd,rdc->rpc", Z_t, Wr.detach()) + br.detach().unsqueeze(1)

        # Stage 3: Language 8-emotion residuals
        Wl = nn.Parameter(torch.zeros(n_l, d, 8))
        bl = nn.Parameter(torch.zeros(n_l, 8))
        opt_l = torch.optim.LBFGS([Wl, bl], lr=0.8, max_iter=65, line_search_fn="strong_wolfe")
        r_idx_t = torch.tensor(l_to_r, dtype=torch.long)
        parent_l = base_r[r_idx_t]

        def cl_l():
            opt_l.zero_grad()
            lg = parent_l + torch.einsum("pd,ldc->lpc", Z_t, Wl) + bl.unsqueeze(1)
            ce = -(Y_l * F.log_softmax(lg, dim=-1)).sum(dim=-1)
            loss = (ce * W_l_m).sum() / (W_l_m.sum() + 1e-6) + (self.reg_l / n_p) * (Wl ** 2).sum() * 1.6 + 8e-5 * (bl ** 2).sum()
            loss.backward()
            return loss

        opt_l.step(cl_l)
        with torch.no_grad():
            self.Wl = Wl.detach().numpy().copy()
            self.bl = bl.detach().numpy().copy()
        return self

    def predict_emo8_and_pos(self, Z_q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Returns (emo8_probs (n_q, L, 8), p_positive (n_q, L))."""
        base_g = Z_q @ self.Wg + self.bg  # (n_q, 8)
        base_r = base_g[None, :, :] + np.einsum("pd,rdc->rpc", Z_q, self.Wr) + self.br[:, None, :]
        lg = base_r[self.l_to_r] + np.einsum("pd,ldc->lpc", Z_q, self.Wl) + self.bl[:, None, :]  # (L, n_q, 8)
        emo8 = np.transpose(softmax(lg, axis=-1), (1, 0, 2)).astype(np.float32)  # (n_q, L, 8)
        p_pos = np.clip(emo8[:, :, POS_EMO_INDICES].sum(axis=-1), 0.01, 0.99).astype(np.float32)
        return emo8, p_pos


# ======================================================================================
# S3: Multi-Task Contrast + 8-Emotion + Aux Art-Style/Genre Low-Rank Factor Neural Net
# ======================================================================================
class CulturalContrastMultiTaskNet(nn.Module):
    """Multi-backbone neural network jointly supervised by Binary NLL + Painting Contrast + 8-Emo + Aux Style/Genre."""

    def __init__(self, in_dim: int, n_langs: int, b_init: np.ndarray, n_styles: int, n_genres: int, hidden: int = 256, rank: int = 10):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Dropout(0.32),
            nn.Linear(in_dim, hidden),
            nn.SiLU(),
            nn.Dropout(0.38),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Dropout(0.32),
        )
        self.global_head = nn.Linear(hidden, 1)
        self.factor_head = nn.Linear(hidden, rank)
        self.lang_loadings = nn.Parameter(torch.randn(n_langs, rank) * 0.14)
        self.lang_res_head = nn.Linear(hidden, n_langs)
        self.lang_bias = nn.Parameter(torch.tensor(b_init, dtype=torch.float32))
        self.sub5_bias = nn.Parameter(torch.zeros(n_langs))
        self.linear_skip = nn.Linear(in_dim, n_langs, bias=False)
        # Auxiliary training-only semantic heads (NEVER take metadata as input!)
        self.aux_emo8_head = nn.Linear(hidden, 8)
        self.aux_style_head = nn.Linear(hidden, max(n_styles, 2))
        self.aux_genre_head = nn.Linear(hidden, max(n_genres, 2))

        nn.init.zeros_(self.linear_skip.weight)
        nn.init.zeros_(self.lang_res_head.weight)
        nn.init.zeros_(self.lang_res_head.bias)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        h = self.encoder(x)
        g_val = self.global_head(h)
        low_rank = self.factor_head(h) @ self.lang_loadings.T
        res = 0.45 * self.lang_res_head(h) + self.linear_skip(x)
        logits_bin = self.lang_bias.unsqueeze(0) + g_val + low_rank + res
        return logits_bin, self.aux_emo8_head(h), self.aux_style_head(h), self.aux_genre_head(h)


def _differentiable_painting_contrast_loss(
    probs: torch.Tensor, target_p: torch.Tensor, weights: torch.Tensor
) -> torch.Tensor:
    mask = (weights > 0).float()
    valid_p = mask.sum(dim=1) >= 4.0
    if not valid_p.any():
        return probs.new_tensor(0.0)
    pr, tg, w = probs[valid_p], target_p[valid_p], weights[valid_p]
    w_sum = w.sum(dim=1, keepdim=True) + 1e-8
    dp = pr - (w * pr).sum(dim=1, keepdim=True) / w_sum
    dt = tg - (w * tg).sum(dim=1, keepdim=True) / w_sum
    cov = (w * dp * dt).sum(dim=1)
    var_p = (w * dp * dp).sum(dim=1) + 1e-6
    var_t = (w * dt * dt).sum(dim=1) + 1e-6
    has_var = var_t > 1e-4
    if not has_var.any():
        return probs.new_tensor(0.0)
    return (1.0 - cov[has_var] / torch.sqrt(var_p[has_var] * var_t[has_var])).mean()


def fit_predict_contrast_multitask_net(
    Z_tr: np.ndarray,
    k_mat: np.ndarray,
    n_mat: np.ndarray,
    emo8_mat: np.ndarray,
    style_ids: np.ndarray,
    genre_ids: np.ndarray,
    n_styles: int,
    n_genres: int,
    Z_queries: list[np.ndarray],
    lambda_contrast: float = 0.38,
    seeds: tuple[int, ...] = (42, 102, 202),
) -> list[np.ndarray]:
    """Multi-seed PyTorch Multi-Task Contrast Net with internal painting-level early stopping."""
    torch.set_num_threads(6)
    n_p, d = Z_tr.shape
    n_l = k_mat.shape[1]

    m5 = n_mat >= 5.0
    k5 = (k_mat * m5).sum(axis=0)
    n5 = (n_mat * m5).sum(axis=0)
    p_all = (k_mat.sum(axis=0) + 2.0) / (n_mat.sum(axis=0) + 4.0)
    p_lang = np.where(n5 >= 20, (k5 + 2.0 * p_all) / (n5 + 2.0), p_all)
    b_init = np.log(p_lang / (1.0 - p_lang)).astype(np.float32)

    P_all = k_mat / np.maximum(n_mat, 1.0)
    is_sub5_all = ((n_mat > 0) & (n_mat < 5.0)).astype(np.float32)
    W_all = (np.minimum(n_mat, 8.0) * np.where(is_sub5_all > 0.5, 0.80, 1.0)).astype(np.float32)
    W_es_elig = (np.minimum(n_mat, 8.0) * (n_mat >= 5.0)).astype(np.float32)
    cnt_g = emo8_mat.sum(axis=1)
    E_all = (cnt_g / np.maximum(cnt_g.sum(axis=1, keepdims=True), 1.0)).astype(np.float32)

    out_sum = [np.zeros((len(Zq), n_l), dtype=np.float32) for Zq in Z_queries]

    for seed in seeds:
        rng = np.random.default_rng(seed)
        perm_p = rng.permutation(n_p)
        n_es = max(70, int(0.15 * n_p))
        es_idx, in_idx = perm_p[:n_es], perm_p[n_es:]

        Z_in = torch.tensor(Z_tr[in_idx], dtype=torch.float32)
        P_in = torch.tensor(P_all[in_idx], dtype=torch.float32)
        W_in = torch.tensor(W_all[in_idx], dtype=torch.float32)
        S5_in = torch.tensor(is_sub5_all[in_idx], dtype=torch.float32)
        E_in = torch.tensor(E_all[in_idx], dtype=torch.float32)
        S_in = torch.tensor(style_ids[in_idx], dtype=torch.long)
        G_in = torch.tensor(genre_ids[in_idx], dtype=torch.long)

        Z_es = torch.tensor(Z_tr[es_idx], dtype=torch.float32)
        P_es = torch.tensor(P_all[es_idx], dtype=torch.float32)
        W_es = torch.tensor(W_es_elig[es_idx], dtype=torch.float32)

        torch.manual_seed(seed)
        model = CulturalContrastMultiTaskNet(d, n_l, b_init, n_styles, n_genres, hidden=256, rank=10)
        opt = torch.optim.AdamW(model.parameters(), lr=2.2e-3, weight_decay=3.5e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=70)

        best_es = 1e9
        best_state = None
        patience = 0

        for _ep in range(70):
            model.train()
            p_ord = rng.permutation(len(in_idx))
            for st in range(0, len(in_idx), 128):
                b = p_ord[st : st + 128]
                opt.zero_grad()
                lg_bin, lg_e8, lg_st, lg_gn = model(Z_in[b])
                lg_train = lg_bin + S5_in[b] * model.sub5_bias.unsqueeze(0)
                bce = (F.binary_cross_entropy_with_logits(lg_train, P_in[b], reduction="none") * W_in[b]).sum() / (W_in[b].sum() + 1e-6)
                c_loss = _differentiable_painting_contrast_loss(torch.sigmoid(lg_train), P_in[b], W_in[b])
                e8_loss = -(E_in[b] * F.log_softmax(lg_e8, dim=-1)).sum(dim=-1).mean()
                st_loss = F.cross_entropy(lg_st, S_in[b]) if n_styles > 1 else 0.0
                gn_loss = F.cross_entropy(lg_gn, G_in[b]) if n_genres > 1 else 0.0
                skip_reg = 0.025 * (model.linear_skip.weight ** 2).mean()
                loss = bce + lambda_contrast * c_loss + 0.30 * e8_loss + 0.06 * st_loss + 0.06 * gn_loss + skip_reg
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
            sched.step()

            model.eval()
            with torch.no_grad():
                lg_es, _, _, _ = model(Z_es)
                es_bce = float(((F.binary_cross_entropy_with_logits(lg_es, P_es, reduction="none") * W_es).sum() / (W_es.sum() + 1e-6)).item())
                es_c = float(_differentiable_painting_contrast_loss(torch.sigmoid(lg_es), P_es, W_es).item())
                es_score = es_bce + 0.48 * es_c
            if es_score < best_es - 1e-4:
                best_es = es_score
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
                patience = 0
            else:
                patience += 1
                if patience >= 13:
                    break

        model.load_state_dict(best_state)
        model.eval()
        with torch.no_grad():
            for q_i, Zq in enumerate(Z_queries):
                lg_q, _, _, _ = model(torch.tensor(Zq, dtype=torch.float32))
                out_sum[q_i] += torch.sigmoid(lg_q).numpy().astype(np.float32) / len(seeds)

    return out_sum


# ======================================================================================
# S4: Non-Linear Degree-3 Multi-Backbone Polynomial-Cosine RKHS Kernel Model
# ======================================================================================
class PolyCosineKernelHierarchicalModel:
    """Exact Nystrom RKHS degree-3 polynomial cosine kernel over ALL available pure-pixel backbones."""

    def __init__(self, degree: float = 3.0, n_basis: int = 360, seed: int = 42):
        self.degree = degree
        self.n_basis = n_basis
        self.seed = seed

    def _sim_matrix(self, bank: dict, idx_a: np.ndarray, idx_b: np.ndarray) -> np.ndarray:
        weights_map = [
            ("clip_image", 0.16),
            ("siglip_image", 0.28),
            ("siglip2_image", 0.30),
            ("dinov2_cls", 0.16),
            ("dinov2_patch", 0.10),
            ("clip_large_image", 0.28),
        ]
        sim_acc = np.zeros((len(idx_a), len(idx_b)), dtype=np.float64)
        w_tot = 0.0
        for key, wt in weights_map:
            if key not in bank:
                continue
            va = bank[key][idx_a].astype(np.float64)
            vb = bank[key][idx_b].astype(np.float64)
            va /= np.linalg.norm(va, axis=1, keepdims=True) + 1e-8
            vb /= np.linalg.norm(vb, axis=1, keepdims=True) + 1e-8
            sim_acc += wt * (va @ vb.T)
            w_tot += wt
        return np.clip(sim_acc / max(w_tot, 1e-8), -1.0, 1.0)

    def fit(
        self,
        bank: dict,
        tr_idx: np.ndarray,
        k_mat: np.ndarray,
        n_mat: np.ndarray,
        l_to_r: np.ndarray,
        n_regs: int,
    ) -> "PolyCosineKernelHierarchicalModel":
        self.tr_idx = tr_idx.copy()
        K_tr = (0.5 * (1.0 + self._sim_matrix(bank, tr_idx, tr_idx))) ** self.degree
        eigvals, eigvecs = np.linalg.eigh(K_tr)
        nb = min(self.n_basis, len(tr_idx) - 2)
        top = np.argsort(eigvals)[::-1][:nb]
        lam_pos = np.maximum(eigvals[top], 1e-6)
        self.proj_k = (eigvecs[:, top] / np.sqrt(lam_pos)[None, :]).astype(np.float64)

        F_tr = (K_tr @ self.proj_k).astype(np.float32)
        F_tr /= (np.linalg.norm(F_tr, axis=1, keepdims=True) + 1e-8) / 1.5
        self.lr_head = HierarchicalDualBackboneLR(
            reg_g=0.14, reg_r=0.09, reg_l=0.06, sub5_weight=0.80, use_sub5_offset=True, seed=self.seed
        ).fit(F_tr, k_mat, n_mat, l_to_r, n_regs)
        return self

    def predict_matrix(self, bank: dict, q_idx: np.ndarray) -> np.ndarray:
        K_q = (0.5 * (1.0 + self._sim_matrix(bank, q_idx, self.tr_idx))) ** self.degree
        F_q = (K_q @ self.proj_k).astype(np.float32)
        F_q /= (np.linalg.norm(F_q, axis=1, keepdims=True) + 1e-8) / 1.5
        return self.lr_head.predict_matrix(F_q)


# ======================================================================================
# S5 & S6: Leak-Free OOF Residual CatBoost + Residual LightGBM Stackers
# ======================================================================================
def build_st3_meta_features(
    df_rows: pd.DataFrame,
    bank: dict,
    svd_proj: MultiBackboneCompactSVD,
    row_preds: dict[str, np.ndarray],
    paint_means: dict[str, np.ndarray],
    row_emo8: np.ndarray,
    langs: list[str],
    regs: list[str],
) -> np.ndarray:
    l2i = {l: i for i, l in enumerate(langs)}
    r2i = {r: i for i, r in enumerate(regs)}
    idx = df_rows["image"].map(bank["img2idx"]).to_numpy(dtype=np.int64)

    svd_feats = svd_proj.transform(bank, idx)
    emo_raw = bank["emotion_probes"][idx].reshape(-1, 8, 4)
    emo16 = np.hstack([emo_raw.mean(axis=2), emo_raw.max(axis=2)])
    cul28 = bank["cultural_probes"][idx]
    col28 = bank["color_texture"][idx]

    meta_cols = []
    p_stack = []
    for k in ("s1", "s1w", "s2", "s3", "s4"):
        p_k = row_preds[k]
        pm_k = paint_means[k]
        p_stack.append(p_k)
        meta_cols.extend([_safe_logit(p_k), p_k - pm_k, pm_k])
    disagree = np.std(np.column_stack(p_stack), axis=1)
    meta_cols.append(disagree)

    l_id = df_rows["language"].map(l2i).to_numpy(dtype=np.float32)
    r_id = df_rows["region"].map(r2i).to_numpy(dtype=np.float32)

    return np.hstack([
        np.column_stack(meta_cols),  # 16
        row_emo8.astype(np.float32), # 8 predicted language-conditioned emotion probs!
        svd_feats,
        emo16,
        cul28,
        col28,
        np.column_stack([l_id, r_id]),
    ]).astype(np.float32)


def fit_predict_residual_st3_gbdt(
    X_tr: np.ndarray,
    p_anchor_tr: np.ndarray,
    k_tr: np.ndarray,
    n_tr: np.ndarray,
    paintings_tr: np.ndarray,
    X_queries: list[np.ndarray],
    p_anchor_queries: list[np.ndarray],
    seed: int = 42,
) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    uniq_p = np.unique(paintings_tr)
    es_set = set(rng.permutation(uniq_p)[: max(90, int(0.15 * len(uniq_p)))].tolist())
    m_es = np.array([p in es_set for p in paintings_tr])
    m_in = ~m_es

    cat_cols = [X_tr.shape[1] - 2, X_tr.shape[1] - 1]
    init_tr = _safe_logit(p_anchor_tr)

    def _expand(X_sub, init_sub, k_sub, n_sub):
        X2 = np.vstack([X_sub, X_sub])
        y2 = np.r_[np.ones(len(X_sub), dtype=np.float32), np.zeros(len(X_sub), dtype=np.float32)]
        w2 = np.r_[k_sub, n_sub - k_sub].astype(np.float32)
        in2 = np.r_[init_sub, init_sub].astype(np.float32)
        keep = w2 > 0
        return lgb.Dataset(X2[keep], label=y2[keep], weight=w2[keep], init_score=in2[keep], categorical_feature=cat_cols)

    d_in = _expand(X_tr[m_in], init_tr[m_in], k_tr[m_in], n_tr[m_in])
    d_es = _expand(X_tr[m_es], init_tr[m_es], k_tr[m_es], n_tr[m_es])

    params = {
        "objective": "binary",
        "metric": "binary_logloss",
        "learning_rate": 0.022,
        "num_leaves": 15,
        "max_depth": 4,
        "min_child_samples": 180,
        "subsample": 0.75,
        "subsample_freq": 1,
        "colsample_bytree": 0.40,
        "reg_alpha": 4.0,
        "reg_lambda": 28.0,
        "n_jobs": 6,
        "verbose": -1,
        "seed": seed,
    }
    booster = lgb.train(params, d_in, num_boost_round=350, valid_sets=[d_es], callbacks=[lgb.early_stopping(25, verbose=False)])
    return [expit(_safe_logit(p_anc_q) + booster.predict(X_q, raw_score=True)).astype(np.float32)
            for X_q, p_anc_q in zip(X_queries, p_anchor_queries)]


def fit_predict_residual_st3_catboost(
    X_tr: np.ndarray,
    p_anchor_tr: np.ndarray,
    k_tr: np.ndarray,
    n_tr: np.ndarray,
    paintings_tr: np.ndarray,
    X_queries: list[np.ndarray],
    p_anchor_queries: list[np.ndarray],
    seed: int = 42,
) -> list[np.ndarray]:
    """Symmetric oblivious-tree CatBoost with Binomial CrossEntropy baseline offset and categorical lang/region."""
    from catboost import CatBoostClassifier

    rng = np.random.default_rng(seed)
    uniq_p = np.unique(paintings_tr)
    es_set = set(rng.permutation(uniq_p)[: max(90, int(0.15 * len(uniq_p)))].tolist())
    m_es = np.array([p in es_set for p in paintings_tr])
    m_in = ~m_es

    init_tr = _safe_logit(p_anchor_tr).astype(np.float64)
    n_c = X_tr.shape[1]
    cat_cols = [n_c - 2, n_c - 1]

    def _to_df(arr: np.ndarray) -> pd.DataFrame:
        df = pd.DataFrame(arr)
        for c in cat_cols:
            df[c] = df[c].astype(int)
        return df

    def _to_pool(X_sub, init_sub, k_sub, n_sub):
        X2 = np.vstack([X_sub, X_sub])
        y2 = np.r_[np.ones(len(X_sub), dtype=np.int32), np.zeros(len(X_sub), dtype=np.int32)]
        w2 = np.r_[k_sub, n_sub - k_sub].astype(np.float32)
        in2 = np.r_[init_sub, init_sub].astype(np.float64)
        keep = w2 > 0
        return Pool(_to_df(X2[keep]), label=y2[keep], weight=w2[keep], baseline=in2[keep], cat_features=cat_cols)

    p_in = _to_pool(X_tr[m_in], init_tr[m_in], k_tr[m_in], n_tr[m_in])
    p_es = _to_pool(X_tr[m_es], init_tr[m_es], k_tr[m_es], n_tr[m_es])

    cb = CatBoostClassifier(
        loss_function="Logloss",
        eval_metric="Logloss",
        iterations=450,
        learning_rate=0.03,
        depth=5,
        l2_leaf_reg=18.0,
        random_strength=1.5,
        subsample=0.80,
        rsm=0.55,
        thread_count=6,
        random_seed=seed,
        verbose=False,
    )
    cb.fit(p_in, eval_set=p_es, early_stopping_rounds=30, verbose=False)

    preds = []
    for X_q, p_anc_q in zip(X_queries, p_anchor_queries):
        pq = Pool(_to_df(X_q), baseline=_safe_logit(p_anc_q).astype(np.float64), cat_features=cat_cols)
        preds.append(cb.predict_proba(pq)[:, 1].astype(np.float32))
    return preds


# ======================================================================================
# S7: Leak-Free OOF Residual XGBoost Stacker (Exact Binomial Logloss + Base Margin)
# ======================================================================================
def fit_predict_residual_st3_xgb(
    X_tr: np.ndarray,
    p_anchor_tr: np.ndarray,
    k_tr: np.ndarray,
    n_tr: np.ndarray,
    paintings_tr: np.ndarray,
    X_queries: list[np.ndarray],
    p_anchor_queries: list[np.ndarray],
    seed: int = 42,
) -> list[np.ndarray]:
    """Depth-regularized Residual XGBoost with exact Binomial expansion and n>=5 early stopping."""
    rng = np.random.default_rng(seed)
    uniq_p = np.unique(paintings_tr)
    es_set = set(rng.permutation(uniq_p)[: max(90, int(0.15 * len(uniq_p)))].tolist())
    m_es = np.array([p in es_set for p in paintings_tr])
    m_in = ~m_es

    init_tr = _safe_logit(p_anchor_tr).astype(np.float64)

    def _to_dmat(X_sub, init_sub, k_sub, n_sub, elig_only=False):
        if elig_only:
            m5 = n_sub >= 5.0
            if m5.sum() >= 50:
                X_sub, init_sub, k_sub, n_sub = X_sub[m5], init_sub[m5], k_sub[m5], n_sub[m5]
        X2 = np.vstack([X_sub, X_sub])
        y2 = np.r_[np.ones(len(X_sub), dtype=np.float32), np.zeros(len(X_sub), dtype=np.float32)]
        w2 = np.r_[k_sub, n_sub - k_sub].astype(np.float32)
        in2 = np.r_[init_sub, init_sub].astype(np.float64)
        keep = w2 > 0
        return xgb.DMatrix(X2[keep], label=y2[keep], weight=w2[keep], base_margin=in2[keep])

    d_in = _to_dmat(X_tr[m_in], init_tr[m_in], k_tr[m_in], n_tr[m_in], elig_only=False)
    d_es = _to_dmat(X_tr[m_es], init_tr[m_es], k_tr[m_es], n_tr[m_es], elig_only=True)

    params = {
        "objective": "binary:logistic",
        "eval_metric": "logloss",
        "tree_method": "hist",
        "learning_rate": 0.022,
        "max_depth": 4,
        "min_child_weight": 90.0,
        "subsample": 0.78,
        "colsample_bytree": 0.40,
        "reg_alpha": 4.0,
        "reg_lambda": 28.0,
        "nthread": 6,
        "seed": seed,
    }
    bst = xgb.train(params, d_in, num_boost_round=350, evals=[(d_es, "val")], early_stopping_rounds=25, verbose_eval=False)
    preds = []
    for X_q, p_anc_q in zip(X_queries, p_anchor_queries):
        dq = xgb.DMatrix(X_q, base_margin=_safe_logit(p_anc_q).astype(np.float64))
        preds.append(np.clip(bst.predict(dq), 0.01, 0.99).astype(np.float32))
    return preds


# ======================================================================================
# Vectorized Exact ST3 Ranking-Aligned Convex Ensemble Optimizer (Strict OOF CV!)
# ======================================================================================
def fit_st3_convex_ensemble(
    oof_preds: list[np.ndarray],
    gold_df: pd.DataFrame,
    alpha_logloss: float = 0.14,
    diversity_reg: float = 0.012,
) -> tuple[np.ndarray, float]:
    """Optimize simplex weights + logit temperature strictly on 5F-CV optimizing Contrast - alpha*LogLoss."""
    M = len(oof_preds)
    L_mat = np.stack([_safe_logit(p).astype(np.float64) for p in oof_preds], axis=0)

    y_all = gold_df["p_positive"].to_numpy(dtype=np.float64)
    k_all = gold_df["k"].to_numpy(dtype=np.float64)
    n_all = gold_df["n"].to_numpy(dtype=np.float64)

    p_groups: list[tuple[np.ndarray, np.ndarray]] = []
    for _, idxs in gold_df.groupby("painting", sort=False).indices.items():
        if len(idxs) < 3:
            continue
        yi = y_all[idxs]
        dy = yi - yi.mean()
        yn = float(np.sqrt(np.dot(dy, dy)))
        if yn < 1e-12:
            continue
        p_groups.append((np.asarray(idxs, dtype=np.int64), dy / yn))

    lang_groups = [np.asarray(idxs, dtype=np.int64) for _, idxs in gold_df.groupby("language", sort=False).indices.items() if len(idxs) >= 20]
    if not lang_groups:
        lang_groups = [np.asarray(idxs, dtype=np.int64) for _, idxs in gold_df.groupby("language", sort=False).indices.items()]
    ll_row_w = np.zeros(len(gold_df), dtype=np.float64)
    for idxs in lang_groups:
        ll_row_w[idxs] = 1.0 / (float(len(lang_groups)) * float(len(idxs)))
    inv_ln2 = 1.0 / np.log(2.0)

    def _eval_params(params: np.ndarray) -> float:
        w = softmax(params[:M])
        temp = float(np.exp(np.clip(params[M], -0.45, 0.45)))
        z = np.tensordot(w, L_mat, axes=([0], [0])) * temp
        p = np.clip(expit(z), 0.01, 0.99)

        ll_vec = -(k_all * np.log(p) + (n_all - k_all) * np.log(1.0 - p)) / n_all * inv_ln2
        off_ll = float(np.dot(ll_row_w, ll_vec))

        r_sum = 0.0
        for idxs, dy_unit in p_groups:
            pi = p[idxs]
            dp = pi - pi.mean()
            pn = float(np.sqrt(np.dot(dp, dp)))
            if pn > 1e-12:
                r_sum += float(np.dot(dp, dy_unit)) / pn
        contrast = r_sum / max(len(p_groups), 1)

        reg = diversity_reg * float(((w - 1.0 / M) ** 2).sum()) + 0.015 * float(params[M] ** 2)
        return -(contrast - alpha_logloss * off_ll) + reg

    best_x = np.zeros(M + 1, dtype=np.float64)
    best_v = _eval_params(best_x)
    rng = np.random.default_rng(42)
    cands = [np.zeros(M + 1)]
    for k in range(M):
        c = np.full(M + 1, -2.5)
        c[k] = 2.5
        c[M] = 0.0
        cands.append(c)
    for _ in range(110):
        c = rng.normal(0.0, 1.2, size=M + 1)
        c[M] = rng.uniform(-0.15, 0.15)
        cands.append(c)
    for c in cands:
        v = _eval_params(c)
        if v < best_v:
            best_v = v
            best_x = c.copy()

    res = minimize(_eval_params, best_x, method="Nelder-Mead", options={"maxiter": 220})
    return softmax(res.x[:M]).astype(np.float32), float(np.exp(np.clip(res.x[M], -0.45, 0.45)))


def apply_st3_convex_ensemble(preds: list[np.ndarray], weights: np.ndarray, temp: float) -> np.ndarray:
    z = np.zeros_like(preds[0], dtype=np.float64)
    for w, p in zip(weights, preds):
        z += float(w) * _safe_logit(p)
    return np.clip(expit(z * float(temp)), 0.01, 0.99).astype(np.float32)
