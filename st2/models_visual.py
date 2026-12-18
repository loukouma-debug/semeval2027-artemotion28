"""Hierarchical Multimodal Visual + Metadata Sentiment Models for ArtEmotion-28 ST2.

Supports four vision backbone modes (`backbone_mode` in {"multi", "dual", "clip", "siglip"}):
  - "clip"  : OpenAI CLIP ViT-B/32 (512-d image + 512-d title + 28 probes + 16 color)
  - "siglip": Google SigLIP ViT-B/16 WebLI multilingual (768-d image + 28 probes + 16 color)
  - "dual"  : Fused CLIP ViT-B/32 + SigLIP ViT-B/16 + Title + Probes + Color + Style/Artist
  - "multi" : ALL available backbones (CLIP-B/32 + SigLIP-B/16 + SigLIP-2 + DINOv2 CLS+Patch
              + optional CLIP-L/14 + Title + Probes + Color + Style/Artist)

Also provides:
  - VisualKNNPriorModel: Multi-backbone cosine-kernel nearest-neighbor cross-cultural prior
  - EightEmotionVisualPrior: 3-level hierarchical 8-emotion multi-task visual model (224 heads!)
    outputting BOTH positive share P(pos | a, l) AND full 8-emotion distributions E_hat(a, l)
  - PolyCosineKernelVisualPrior: Non-linear degree-3 multi-backbone RKHS kernel visual model
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import sparse
from scipy.special import softmax
from sklearn.decomposition import TruncatedSVD
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from st2.data import EIGHT_EMOTIONS, LANGUAGE_FAMILIES, LANGUAGE_REGIONS, POSITIVE_EMOTIONS

POS_EMO_INDICES = [i for i, e in enumerate(EIGHT_EMOTIONS) if e in POSITIVE_EMOTIONS]
ALL_28_LANGUAGES = sorted(LANGUAGE_REGIONS.keys())


def _build_multi_backbone_blocks(
    visual_bundle: dict[str, np.ndarray],
    b_rows: np.ndarray,
    include_title: bool = True,
) -> list[tuple[str, np.ndarray, float]]:
    """Collect all available L2-normalized vision (+ optional title) blocks with calibrated scales."""
    blocks: list[tuple[str, np.ndarray, float]] = [
        ("clip_image", visual_bundle["clip_image"][b_rows].astype(np.float64), 0.56),
    ]
    if "siglip_image" in visual_bundle:
        blocks.append(("siglip_image", visual_bundle["siglip_image"][b_rows].astype(np.float64), 0.64))
    if "siglip2_image" in visual_bundle:
        blocks.append(("siglip2_image", visual_bundle["siglip2_image"][b_rows].astype(np.float64), 0.72))
    if "dinov2_cls" in visual_bundle:
        blocks.append(("dinov2_cls", visual_bundle["dinov2_cls"][b_rows].astype(np.float64), 0.50))
    if "dinov2_patch" in visual_bundle:
        blocks.append(("dinov2_patch", visual_bundle["dinov2_patch"][b_rows].astype(np.float64), 0.45))
    if "clip_large_image" in visual_bundle:
        blocks.append(("clip_large_image", visual_bundle["clip_large_image"][b_rows].astype(np.float64), 0.72))
    if include_title and "clip_title" in visual_bundle:
        blocks.append(("clip_title", visual_bundle["clip_title"][b_rows].astype(np.float64), 0.34))
    return blocks


class HierarchicalVisualModel:
    """3-level (Global / Region / Language) Multimodal Binomial Logistic Regression."""

    def __init__(
        self,
        backbone_mode: str = "multi",
        C: float = 0.85,
        scale_clip_global: float = 0.62,
        scale_siglip_global: float = 0.70,
        scale_title_global: float = 0.38,
        scale_probes_global: float = 0.30,
        scale_color_global: float = 0.20,
        scale_vis_region: float = 0.42,
        scale_probes_region: float = 0.20,
        scale_color_region: float = 0.13,
        scale_vis_lang: float = 0.40,
        scale_probes_lang: float = 0.18,
        scale_color_lang: float = 0.11,
        scale_lang_bias: float = 2.0,
        scale_style: float = 0.26,
        scale_artist: float = 0.24,
        min_artist_paintings: int = 3,
        sub5_weight: float = 0.65,
        n_svd_region: int = 72,
        n_svd_lang: int = 52,
    ) -> None:
        assert backbone_mode in {"multi", "dual", "clip", "siglip"}
        self.backbone_mode = backbone_mode
        self.C = C
        self.scale_clip_global = scale_clip_global
        self.scale_siglip_global = scale_siglip_global
        self.scale_title_global = scale_title_global
        self.scale_probes_global = scale_probes_global
        self.scale_color_global = scale_color_global
        self.scale_vis_region = scale_vis_region
        self.scale_probes_region = scale_probes_region
        self.scale_color_region = scale_color_region
        self.scale_vis_lang = scale_vis_lang
        self.scale_probes_lang = scale_probes_lang
        self.scale_color_lang = scale_color_lang
        self.scale_lang_bias = scale_lang_bias
        self.scale_style = scale_style
        self.scale_artist = scale_artist
        self.min_artist_paintings = min_artist_paintings
        self.sub5_weight = sub5_weight
        self.n_svd_region = n_svd_region
        self.n_svd_lang = n_svd_lang

        self.img_svd_ = TruncatedSVD(n_components=max(n_svd_region, n_svd_lang), random_state=42)
        self.probe_scaler_ = StandardScaler()
        self.color_scaler_ = StandardScaler()
        self.lang_enc_ = OneHotEncoder(handle_unknown="ignore", sparse_output=True)
        self.region_enc_ = OneHotEncoder(handle_unknown="ignore", sparse_output=True)
        self.family_enc_ = OneHotEncoder(handle_unknown="ignore", sparse_output=True)
        self.style_enc_ = OneHotEncoder(handle_unknown="ignore", sparse_output=True)
        self.artist_enc_ = OneHotEncoder(handle_unknown="ignore", sparse_output=True)
        self.frequent_artists_: set[str] = set()
        self.clf_: LogisticRegression | None = None

    def _select_raw_image_blocks(
        self, visual_bundle: dict[str, np.ndarray], b_rows: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return (scaled_global_img_block, normalized_combined_img_for_svd)."""
        has_siglip = "siglip_image" in visual_bundle
        mode = self.backbone_mode
        if mode == "multi":
            blocks = _build_multi_backbone_blocks(visual_bundle, b_rows, include_title=False)
            # Normalize overall block L2 variance so C remains well-scaled whether 2, 4, or 5 backbones exist
            norm_fac = np.sqrt(2.0 / max(len(blocks), 1))
            global_blk = np.hstack([mat * (sc * norm_fac * 1.15) for _, mat, sc in blocks])
            comb = np.hstack([mat * sc for _, mat, sc in blocks])
            return global_blk, comb

        mode = mode if (has_siglip or mode == "clip") else "clip"
        if mode == "clip":
            c_img = visual_bundle["clip_image"][b_rows].astype(np.float64)
            return c_img * self.scale_clip_global, c_img
        if mode == "siglip":
            s_img = visual_bundle["siglip_image"][b_rows].astype(np.float64)
            return s_img * self.scale_siglip_global, s_img

        # Dual fused backbone
        c_img = visual_bundle["clip_image"][b_rows].astype(np.float64)
        s_img = visual_bundle["siglip_image"][b_rows].astype(np.float64)
        global_blk = np.hstack([c_img * self.scale_clip_global, s_img * self.scale_siglip_global])
        comb = np.hstack([c_img * 0.68, s_img * 0.74])
        return global_blk, comb

    def _prepare_painting_table(
        self,
        paintings: np.ndarray,
        visual_bundle: dict[str, np.ndarray],
        catalog_df: pd.DataFrame,
        fit_scalers: bool = False,
    ) -> tuple[dict[str, int], np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, pd.DataFrame]:
        unique_p = sorted(set(paintings))
        p_idx_in_bundle = {str(p): i for i, p in enumerate(visual_bundle["paintings"])}
        b_rows = np.array([p_idx_in_bundle[p] for p in unique_p], dtype=int)

        global_img_blk, svd_source = self._select_raw_image_blocks(visual_bundle, b_rows)
        clip_txt = visual_bundle["clip_title"][b_rows].astype(np.float64)
        probes_raw = visual_bundle["clip_probes"][b_rows].astype(np.float64)
        color_raw = visual_bundle["color_features"][b_rows].astype(np.float64)

        if fit_scalers:
            vis_svd = self.img_svd_.fit_transform(svd_source)
            probes = self.probe_scaler_.fit_transform(probes_raw)
            color = self.color_scaler_.fit_transform(color_raw)
        else:
            vis_svd = self.img_svd_.transform(svd_source)
            probes = self.probe_scaler_.transform(probes_raw)
            color = self.color_scaler_.transform(color_raw)

        probes = np.clip(probes, -4.0, 4.0) / np.sqrt(max(probes.shape[1], 1))
        color = np.clip(color, -4.0, 4.0) / np.sqrt(max(color.shape[1], 1))

        meta = pd.DataFrame({"painting": unique_p}).merge(
            catalog_df[["painting", "art_style", "artist"]], on="painting", how="left"
        )
        meta["art_style"] = meta["art_style"].fillna("Unknown")
        meta["artist"] = meta["artist"].fillna("unknown")
        if fit_scalers:
            artist_counts = meta["artist"].value_counts()
            self.frequent_artists_ = set(artist_counts[artist_counts >= self.min_artist_paintings].index)
            self.style_enc_.fit(meta[["art_style"]])
            meta_artist_clean = meta["artist"].where(meta["artist"].isin(self.frequent_artists_), "__RARE__")
            self.artist_enc_.fit(meta_artist_clean.to_frame("artist"))

        p_to_local = {p: i for i, p in enumerate(unique_p)}
        return p_to_local, global_img_blk, vis_svd, clip_txt, probes, color, meta

    def _build_design_matrix(
        self,
        df_pairs: pd.DataFrame,
        visual_bundle: dict[str, np.ndarray],
        catalog_df: pd.DataFrame,
        fit: bool = False,
    ) -> sparse.csr_matrix:
        p_to_local, global_img_blk, vis_svd, clip_txt, probes, color, meta = self._prepare_painting_table(
            df_pairs["painting"].to_numpy(), visual_bundle, catalog_df, fit_scalers=fit
        )
        row_p = np.array([p_to_local[p] for p in df_pairs["painting"]], dtype=int)

        langs = df_pairs["language"].astype(str).to_numpy()
        regions = np.array([LANGUAGE_REGIONS.get(l, "Other") for l in langs])
        families = np.array([LANGUAGE_FAMILIES.get(l, "Other") for l in langs])

        if fit:
            self.lang_enc_.fit(langs.reshape(-1, 1))
            self.region_enc_.fit(regions.reshape(-1, 1))
            self.family_enc_.fit(families.reshape(-1, 1))

        oh_lang = self.lang_enc_.transform(langs.reshape(-1, 1))
        oh_reg = self.region_enc_.transform(regions.reshape(-1, 1))
        oh_fam = self.family_enc_.transform(families.reshape(-1, 1))

        p_style_oh = self.style_enc_.transform(meta[["art_style"]])
        meta_artist_clean = meta["artist"].where(meta["artist"].isin(self.frequent_artists_), "__RARE__")
        p_artist_oh = self.artist_enc_.transform(meta_artist_clean.to_frame("artist"))

        row_style_oh = p_style_oh[row_p]
        row_artist_oh = p_artist_oh[row_p]

        X_g_img = global_img_blk[row_p]
        X_svd = vis_svd[row_p]
        X_txt = clip_txt[row_p]
        X_prb = probes[row_p]
        X_col = color[row_p]

        def sparse_interaction(oh_mat: sparse.spmatrix, dense_mat: np.ndarray, scale: float) -> sparse.csr_matrix:
            if scale <= 0.0:
                return sparse.csr_matrix((len(df_pairs), 0))
            oh_coo = oh_mat.tocoo()
            N, K = oh_coo.shape
            D = dense_mat.shape[1]
            if oh_coo.nnz == 0:
                return sparse.csr_matrix((N, K * D))
            r_idx = np.repeat(oh_coo.row, D)
            c_idx = (np.repeat(oh_coo.col, D) * D) + np.tile(np.arange(D), oh_coo.nnz)
            vals = (dense_mat[oh_coo.row] * (oh_coo.data[:, None] * scale)).ravel()
            return sparse.csr_matrix((vals, (r_idx, c_idx)), shape=(N, K * D))

        global_dense = sparse.csr_matrix(
            np.hstack(
                [
                    X_g_img,
                    X_txt * self.scale_title_global,
                    X_prb * self.scale_probes_global,
                    X_col * self.scale_color_global,
                ]
            )
        )

        reg_base = np.hstack(
            [
                X_svd[:, : self.n_svd_region] * self.scale_vis_region,
                X_prb * self.scale_probes_region,
                X_col * self.scale_color_region,
            ]
        )
        lang_base = np.hstack(
            [
                X_svd[:, : self.n_svd_lang] * self.scale_vis_lang,
                X_prb * self.scale_probes_lang,
                X_col * self.scale_color_lang,
            ]
        )

        blocks = [
            oh_lang * self.scale_lang_bias,
            oh_reg * (0.5 * self.scale_lang_bias),
            oh_fam * (0.35 * self.scale_lang_bias),
            row_style_oh * self.scale_style,
            row_artist_oh * self.scale_artist,
            global_dense,
            sparse_interaction(oh_reg, reg_base, 1.0),
            sparse_interaction(oh_lang, lang_base, 1.0),
        ]
        return sparse.hstack(blocks, format="csr")

    def fit(
        self,
        annotations_or_shares: pd.DataFrame,
        visual_bundle: dict[str, np.ndarray],
        catalog_df: pd.DataFrame,
    ) -> "HierarchicalVisualModel":
        if {"k", "n"}.issubset(annotations_or_shares.columns):
            agg = annotations_or_shares[["painting", "language", "k", "n"]].copy()
        else:
            agg = (
                annotations_or_shares.groupby(["painting", "language"], as_index=False)["positive"]
                .agg(k="sum", n="size")
            )

        if self.sub5_weight <= 0.0:
            agg = agg[agg["n"] >= 5].reset_index(drop=True)
            mult = np.ones(len(agg), dtype=np.float64)
        else:
            mult = np.where(agg["n"].to_numpy() >= 5, 1.0, self.sub5_weight)

        X = self._build_design_matrix(agg, visual_bundle, catalog_df, fit=True)
        w_pos = agg["k"].to_numpy(dtype=np.float64) * mult
        w_neg = (agg["n"].to_numpy(dtype=np.float64) - agg["k"].to_numpy(dtype=np.float64)) * mult

        pos_mask = w_pos > 0
        neg_mask = w_neg > 0
        X_fit = sparse.vstack([X[pos_mask], X[neg_mask]], format="csr")
        y_fit = np.r_[np.ones(pos_mask.sum(), dtype=np.int32), np.zeros(neg_mask.sum(), dtype=np.int32)]
        sw_fit = np.r_[w_pos[pos_mask], w_neg[neg_mask]]

        self.clf_ = LogisticRegression(C=self.C, max_iter=200, tol=1.5e-3, solver="lbfgs")
        self.clf_.fit(X_fit, y_fit, sample_weight=sw_fit)
        return self

    def predict_pairs(
        self,
        pairs_df: pd.DataFrame,
        visual_bundle: dict[str, np.ndarray],
        catalog_df: pd.DataFrame,
    ) -> np.ndarray:
        assert self.clf_ is not None, "Model must be fitted first."
        dedup = pairs_df[["painting", "language"]].drop_duplicates().reset_index(drop=True)
        X = self._build_design_matrix(dedup, visual_bundle, catalog_df, fit=False)
        probs = self.clf_.predict_proba(X)[:, 1]
        dedup["__p"] = probs
        merged = pairs_df[["painting", "language"]].merge(dedup, on=["painting", "language"], how="left")
        return merged["__p"].to_numpy(dtype=np.float64)


class VisualKNNPriorModel:
    """Non-parametric Cosine-Kernel Nearest-Neighbor cross-cultural sentiment model."""

    def __init__(
        self,
        backbone_mode: str = "dual",
        tau: float = 15.0,
        top_k: int = 45,
        title_weight: float = 0.22,
        prior_strength: float = 18.0,
        sub5_weight: float = 0.70,
    ) -> None:
        self.backbone_mode = backbone_mode
        self.tau = tau
        self.top_k = top_k
        self.title_weight = title_weight
        self.prior_strength = prior_strength
        self.sub5_weight = sub5_weight

        self.tr_paintings_: list[str] = []
        self.tr_emb_: np.ndarray = np.array([])
        self.languages_: list[str] = []
        self.lang_to_idx_: dict[str, int] = {}
        self.k_mat_: np.ndarray = np.array([])
        self.n_mat_: np.ndarray = np.array([])
        self.lang_prior_: np.ndarray = np.array([])
        self.global_prior_: float = 0.70

    def _embed(self, paintings: list[str], visual_bundle: dict[str, np.ndarray]) -> np.ndarray:
        idx_map = {str(p): i for i, p in enumerate(visual_bundle["paintings"])}
        rows = np.array([idx_map[p] for p in paintings], dtype=int)
        if self.backbone_mode == "multi":
            blocks = _build_multi_backbone_blocks(visual_bundle, rows, include_title=True)
            comb = np.hstack([mat * sc for _, mat, sc in blocks])
            norms = np.linalg.norm(comb, axis=1, keepdims=True)
            return comb / np.maximum(norms, 1e-8)

        has_siglip = "siglip_image" in visual_bundle
        mode = self.backbone_mode if (has_siglip or self.backbone_mode == "clip") else "clip"

        txt = visual_bundle["clip_title"][rows].astype(np.float64)
        if mode == "clip":
            comb = visual_bundle["clip_image"][rows].astype(np.float64) + self.title_weight * txt
        elif mode == "siglip":
            comb = visual_bundle["siglip_image"][rows].astype(np.float64)
        else:
            c_img = visual_bundle["clip_image"][rows].astype(np.float64) + self.title_weight * txt
            s_img = visual_bundle["siglip_image"][rows].astype(np.float64)
            comb = np.hstack([c_img, s_img])
        norms = np.linalg.norm(comb, axis=1, keepdims=True)
        return comb / np.maximum(norms, 1e-8)

    def fit(
        self,
        annotations_or_shares: pd.DataFrame,
        visual_bundle: dict[str, np.ndarray],
    ) -> "VisualKNNPriorModel":
        if {"k", "n"}.issubset(annotations_or_shares.columns):
            agg = annotations_or_shares[["painting", "language", "k", "n"]].copy()
        else:
            agg = (
                annotations_or_shares.groupby(["painting", "language"], as_index=False)["positive"]
                .agg(k="sum", n="size")
            )

        mult = np.where(agg["n"].to_numpy() >= 5, 1.0, self.sub5_weight)
        agg["kw"] = agg["k"].to_numpy(dtype=np.float64) * mult
        agg["nw"] = agg["n"].to_numpy(dtype=np.float64) * mult

        self.tr_paintings_ = sorted(agg["painting"].unique())
        p_map = {p: i for i, p in enumerate(self.tr_paintings_)}
        self.languages_ = sorted(set(LANGUAGE_REGIONS.keys()) | set(agg["language"].unique()))
        self.lang_to_idx_ = {l: i for i, l in enumerate(self.languages_)}

        P, L = len(self.tr_paintings_), len(self.languages_)
        self.k_mat_ = np.zeros((P, L), dtype=np.float64)
        self.n_mat_ = np.zeros((P, L), dtype=np.float64)

        r_idx = agg["painting"].map(p_map).to_numpy()
        c_idx = agg["language"].map(self.lang_to_idx_).to_numpy()
        self.k_mat_[r_idx, c_idx] = agg["kw"].to_numpy()
        self.n_mat_[r_idx, c_idx] = agg["nw"].to_numpy()

        self.global_prior_ = float(self.k_mat_.sum() / max(self.n_mat_.sum(), 1.0))
        k_lang = self.k_mat_.sum(axis=0)
        n_lang = self.n_mat_.sum(axis=0)
        self.lang_prior_ = (k_lang + 15.0 * self.global_prior_) / (n_lang + 15.0)
        self.tr_emb_ = self._embed(self.tr_paintings_, visual_bundle)
        return self

    def predict_pairs(
        self,
        pairs_df: pd.DataFrame,
        visual_bundle: dict[str, np.ndarray],
    ) -> np.ndarray:
        unique_p = sorted(pairs_df["painting"].unique())
        q_emb = self._embed(unique_p, visual_bundle)
        sims = q_emb @ self.tr_emb_.T

        if self.top_k < sims.shape[1]:
            part_idx = np.argpartition(-sims, self.top_k, axis=1)[:, : self.top_k]
            mask = np.zeros_like(sims, dtype=bool)
            np.put_along_axis(mask, part_idx, True, axis=1)
            sims_masked = np.where(mask, sims, -1e9)
        else:
            sims_masked = sims

        max_sim = np.max(sims_masked, axis=1, keepdims=True)
        weights = np.exp(self.tau * (sims_masked - max_sim))
        weights = np.where(sims_masked > -1e8, weights, 0.0)
        w_norm = weights / np.maximum(weights.sum(axis=1, keepdims=True), 1e-8) * min(self.top_k, sims.shape[1])

        eff_k = w_norm @ self.k_mat_
        eff_n = w_norm @ self.n_mat_
        probs_mat = (eff_k + self.prior_strength * self.lang_prior_[None, :]) / (eff_n + self.prior_strength)

        p_to_q = {p: i for i, p in enumerate(unique_p)}
        out = np.zeros(len(pairs_df), dtype=np.float64)
        for idx, (p_name, l_name) in enumerate(zip(pairs_df["painting"], pairs_df["language"])):
            li = self.lang_to_idx_.get(l_name)
            out[idx] = self.global_prior_ if li is None else probs_mat[p_to_q[p_name], li]
        return out


# ======================================================================================
# 3. EightEmotionVisualPrior: 3-Level Hierarchical 8-Emotion Multi-Task Model (224 Heads)
# ======================================================================================
class EightEmotionVisualPrior:
    """Predicts full 8-emotion cultural distributions P(e | painting, lang) via 3-level hierarchy.

    Supervises on all 8 fine-grained emotions (4x richer information per annotation than binary
    pos/neg alone!), outputting BOTH:
      - `p_positive (P, 28)` = sum of the 4 positive emotion probabilities
      - `emo8_probs (P, 28, 8)` = full predicted 8-emotion probability vectors for cultural shift!
    """

    def __init__(
        self,
        reg_g: float = 0.055,
        reg_r: float = 0.040,
        reg_l: float = 0.075,
        sub5_weight: float = 0.65,
        seed: int = 42,
    ) -> None:
        self.reg_g = reg_g
        self.reg_r = reg_r
        self.reg_l = reg_l
        self.sub5_weight = sub5_weight
        self.seed = seed

        self.languages_: list[str] = ALL_28_LANGUAGES
        self.lang_to_idx_: dict[str, int] = {l: i for i, l in enumerate(self.languages_)}
        self.regions_: list[str] = sorted(set(LANGUAGE_REGIONS.values()))
        self.reg_to_idx_: dict[str, int] = {r: i for i, r in enumerate(self.regions_)}
        self.l_to_r_: np.ndarray = np.array([self.reg_to_idx_[LANGUAGE_REGIONS[l]] for l in self.languages_], dtype=np.int64)

        self.probe_sc_ = StandardScaler()
        self.color_sc_ = StandardScaler()
        self.emb_svd_ = TruncatedSVD(n_components=220, random_state=seed)
        self.W_g_: np.ndarray = np.array([])
        self.b_g_: np.ndarray = np.array([])
        self.W_r_: np.ndarray = np.array([])
        self.b_r_: np.ndarray = np.array([])
        self.W_l_: np.ndarray = np.array([])
        self.b_l_: np.ndarray = np.array([])

    def _build_X(
        self,
        paintings: list[str],
        visual_bundle: dict[str, np.ndarray],
        fit: bool = False,
    ) -> np.ndarray:
        idx_map = {str(p): i for i, p in enumerate(visual_bundle["paintings"])}
        b_rows = np.array([idx_map[p] for p in paintings], dtype=int)
        blocks = _build_multi_backbone_blocks(visual_bundle, b_rows, include_title=True)
        norm_fac = np.sqrt(2.5 / max(len(blocks), 1))
        raw_emb = np.hstack([mat * (sc * norm_fac) for _, mat, sc in blocks])
        if fit:
            n_c = min(220, raw_emb.shape[0] - 2, raw_emb.shape[1] - 1)
            self.emb_svd_ = TruncatedSVD(n_components=n_c, random_state=self.seed).fit(raw_emb)
        z_emb = self.emb_svd_.transform(raw_emb)

        prb_raw = visual_bundle["clip_probes"][b_rows].astype(np.float64)
        if "clip_large_emo_probes" in visual_bundle:
            prb_raw = np.hstack([
                prb_raw,
                visual_bundle["clip_large_emo_probes"][b_rows].astype(np.float64),
                visual_bundle["clip_large_cul_probes"][b_rows].astype(np.float64),
            ])
        col_raw = visual_bundle["color_features"][b_rows].astype(np.float64)
        if fit:
            prb = self.probe_sc_.fit_transform(prb_raw)
            col = self.color_sc_.fit_transform(col_raw)
        else:
            prb = self.probe_sc_.transform(prb_raw)
            col = self.color_sc_.transform(col_raw)

        prb = np.clip(prb, -4.0, 4.0) * (0.45 / np.sqrt(max(prb.shape[1], 1)))
        col = np.clip(col, -4.0, 4.0) * (0.28 / np.sqrt(max(col.shape[1], 1)))
        return np.hstack([z_emb, prb, col]).astype(np.float32)

    def fit(
        self,
        annotations_df: pd.DataFrame,
        visual_bundle: dict[str, np.ndarray],
    ) -> "EightEmotionVisualPrior":
        """Fit 3-level hierarchical 8-emotion soft-target model strictly on training annotations."""
        torch.set_num_threads(min(6, torch.get_num_threads()))
        torch.manual_seed(self.seed)

        emo_to_idx = {e: i for i, e in enumerate(EIGHT_EMOTIONS)}
        paintings = sorted(annotations_df["painting"].unique().tolist())
        p2i = {p: i for i, p in enumerate(paintings)}
        P, L, R = len(paintings), len(self.languages_), len(self.regions_)

        emo_mat = np.zeros((P, L, 8), dtype=np.float32)
        p_idx = annotations_df["painting"].map(p2i).to_numpy(dtype=np.int64)
        l_idx = annotations_df["language"].map(self.lang_to_idx_).to_numpy(dtype=np.int64)
        e_idx = annotations_df["emotion"].map(emo_to_idx).to_numpy(dtype=np.int64)
        valid = (l_idx >= 0) & (e_idx >= 0)
        np.add.at(emo_mat, (p_idx[valid], l_idx[valid], e_idx[valid]), 1.0)

        # Downweight n < 5 pairs gently while retaining full n >= 5 signal
        n_pl = emo_mat.sum(axis=2)  # (P, L)
        mult_pl = np.where(n_pl >= 5.0, 1.0, self.sub5_weight).astype(np.float32)
        emo_w = emo_mat * mult_pl[:, :, None]

        X = self._build_X(paintings, visual_bundle, fit=True)
        d = X.shape[1]
        X_t = torch.tensor(X, dtype=torch.float32)

        # 1. Global level
        eg = emo_w.sum(axis=1)  # (P, 8)
        ng = eg.sum(axis=1)  # (P,)
        Yg = torch.tensor(eg / np.maximum(ng[:, None], 1.0), dtype=torch.float32)
        Wg_obs = torch.tensor(np.sqrt(np.minimum(ng, 40.0)), dtype=torch.float32)
        g_prior = (eg.sum(axis=0) + 1.0) / (eg.sum() + 8.0)

        W_g = nn.Parameter(torch.zeros(d, 8))
        b_g = nn.Parameter(torch.tensor(np.log(g_prior), dtype=torch.float32))
        opt_g = torch.optim.LBFGS([W_g, b_g], lr=0.8, max_iter=65, line_search_fn="strong_wolfe")

        def cl_g():
            opt_g.zero_grad()
            logp = F.log_softmax(X_t @ W_g + b_g, dim=-1)
            ce = -(Yg * logp).sum(dim=-1)
            loss = (ce * Wg_obs).sum() / (Wg_obs.sum() + 1e-6) + (self.reg_g / P) * (W_g ** 2).sum() * 18.0
            loss.backward()
            return loss

        opt_g.step(cl_g)
        with torch.no_grad():
            base_g = (X_t @ W_g + b_g).detach()  # (P, 8)

        # 2. Regional level
        er = np.zeros((P, R, 8), dtype=np.float32)
        for li in range(L):
            er[:, self.l_to_r_[li], :] += emo_w[:, li, :]
        nr = er.sum(axis=2)  # (P, R)
        Yr = torch.tensor(er / np.maximum(nr[:, :, None], 1.0), dtype=torch.float32)
        Wr_obs = torch.tensor(np.sqrt(np.minimum(nr, 18.0)), dtype=torch.float32)

        W_r = nn.Parameter(torch.zeros(R, d, 8))
        b_r = nn.Parameter(torch.zeros(R, 8))
        opt_r = torch.optim.LBFGS([W_r, b_r], lr=0.8, max_iter=55, line_search_fn="strong_wolfe")

        def cl_r():
            opt_r.zero_grad()
            logits = base_g.unsqueeze(1) + torch.einsum("pd,rdc->prc", X_t, W_r) + b_r.unsqueeze(0)
            logp = F.log_softmax(logits, dim=-1)
            ce = -(Yr * logp).sum(dim=-1)
            loss = (ce * Wr_obs).sum() / (Wr_obs.sum() + 1e-6) + (self.reg_r / P) * (W_r ** 2).sum() * 2.5 + 1e-4 * (b_r ** 2).sum()
            loss.backward()
            return loss

        opt_r.step(cl_r)
        with torch.no_grad():
            base_r = (base_g.unsqueeze(1) + torch.einsum("pd,rdc->prc", X_t, W_r) + b_r.unsqueeze(0)).detach()

        # 3. Language level
        nl = emo_w.sum(axis=2)  # (P, L)
        Yl = torch.tensor(emo_w / np.maximum(nl[:, :, None], 1.0), dtype=torch.float32)
        Wl_obs = torch.tensor(np.sqrt(np.minimum(nl, 12.0)), dtype=torch.float32)
        r_idx_t = torch.tensor(self.l_to_r_, dtype=torch.long)
        base_parent = base_r[:, r_idx_t, :]  # (P, L, 8)

        W_l = nn.Parameter(torch.zeros(L, d, 8))
        b_l = nn.Parameter(torch.zeros(L, 8))
        opt_l = torch.optim.LBFGS([W_l, b_l], lr=0.8, max_iter=55, line_search_fn="strong_wolfe")

        def cl_l():
            opt_l.zero_grad()
            logits = base_parent + torch.einsum("pd,ldc->plc", X_t, W_l) + b_l.unsqueeze(0)
            logp = F.log_softmax(logits, dim=-1)
            ce = -(Yl * logp).sum(dim=-1)
            loss = (ce * Wl_obs).sum() / (Wl_obs.sum() + 1e-6) + (self.reg_l / P) * (W_l ** 2).sum() * 1.6 + 8e-5 * (b_l ** 2).sum()
            loss.backward()
            return loss

        opt_l.step(cl_l)
        self.W_g_, self.b_g_ = W_g.detach().numpy().copy(), b_g.detach().numpy().copy()
        self.W_r_, self.b_r_ = W_r.detach().numpy().copy(), b_r.detach().numpy().copy()
        self.W_l_, self.b_l_ = W_l.detach().numpy().copy(), b_l.detach().numpy().copy()
        return self

    def predict_matrices(
        self, paintings: list[str], visual_bundle: dict[str, np.ndarray]
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return (p_pos (P, 28), emo8_probs (P, 28, 8)) aligned to `paintings` and `ALL_28_LANGUAGES`."""
        X = self._build_X(paintings, visual_bundle, fit=False)
        base_g = X @ self.W_g_ + self.b_g_  # (P, 8)
        base_r = base_g[:, None, :] + np.einsum("pd,rdc->prc", X, self.W_r_) + self.b_r_[None, :, :]
        logits = base_r[:, self.l_to_r_, :] + np.einsum("pd,ldc->plc", X, self.W_l_) + self.b_l_[None, :, :]
        emo8 = softmax(logits, axis=-1).astype(np.float32)
        p_pos = np.clip(emo8[:, :, POS_EMO_INDICES].sum(axis=-1), 1e-4, 1.0 - 1e-4).astype(np.float64)
        return p_pos, emo8


# ======================================================================================
# 4. PolyCosineKernelVisualPrior: Non-Linear Degree-3 Multi-Backbone RKHS Kernel Model
# ======================================================================================
class PolyCosineKernelVisualPrior:
    """Non-linear Degree-3 Multi-Backbone Poly-Cosine RKHS Kernel 3-Level Hierarchical Model."""

    def __init__(
        self,
        degree: float = 3.0,
        n_basis: int = 360,
        sub5_weight: float = 0.65,
        seed: int = 42,
    ) -> None:
        self.degree = degree
        self.n_basis = n_basis
        self.sub5_weight = sub5_weight
        self.seed = seed

        self.languages_: list[str] = ALL_28_LANGUAGES
        self.lang_to_idx_: dict[str, int] = {l: i for i, l in enumerate(self.languages_)}
        self.regions_: list[str] = sorted(set(LANGUAGE_REGIONS.values()))
        self.reg_to_idx_: dict[str, int] = {r: i for i, r in enumerate(self.regions_)}
        self.l_to_r_: np.ndarray = np.array([self.reg_to_idx_[LANGUAGE_REGIONS[l]] for l in self.languages_], dtype=np.int64)

        self.tr_blocks_: list[tuple[str, np.ndarray, float]] = []
        self.svd_: TruncatedSVD | None = None
        self.W_g_: np.ndarray = np.array([])
        self.b_g_: float = 0.0
        self.W_r_: np.ndarray = np.array([])
        self.b_r_: np.ndarray = np.array([])
        self.W_l_: np.ndarray = np.array([])
        self.b_l_: np.ndarray = np.array([])

    def _compute_kernel(
        self, q_blocks: list[tuple[str, np.ndarray, float]]
    ) -> np.ndarray:
        K = np.zeros((len(q_blocks[0][1]), len(self.tr_blocks_[0][1])), dtype=np.float32)
        w_sum = 0.0
        for (_n1, qm, sc), (_n2, tm, _) in zip(q_blocks, self.tr_blocks_):
            sim = np.clip(qm @ tm.T, -1.0, 1.0).astype(np.float32)
            K += float(sc) * ((0.5 + 0.5 * sim) ** self.degree)
            w_sum += float(sc)
        return K / max(w_sum, 1e-6)

    def fit(
        self,
        annotations_or_shares: pd.DataFrame,
        visual_bundle: dict[str, np.ndarray],
    ) -> "PolyCosineKernelVisualPrior":
        torch.set_num_threads(min(6, torch.get_num_threads()))
        torch.manual_seed(self.seed)

        if {"k", "n"}.issubset(annotations_or_shares.columns):
            agg = annotations_or_shares[["painting", "language", "k", "n"]].copy()
        else:
            agg = annotations_or_shares.groupby(["painting", "language"], as_index=False)["positive"].agg(k="sum", n="size")

        paintings = sorted(agg["painting"].unique().tolist())
        p2i = {p: i for i, p in enumerate(paintings)}
        P, L, R = len(paintings), len(self.languages_), len(self.regions_)

        k_mat = np.zeros((P, L), dtype=np.float32)
        n_mat = np.zeros((P, L), dtype=np.float32)
        r_idx = agg["painting"].map(p2i).to_numpy(dtype=np.int64)
        c_idx = agg["language"].map(self.lang_to_idx_).to_numpy(dtype=np.int64)
        valid = c_idx >= 0
        mult = np.where(agg["n"].to_numpy() >= 5, 1.0, self.sub5_weight)
        k_mat[r_idx[valid], c_idx[valid]] = (agg["k"].to_numpy() * mult)[valid]
        n_mat[r_idx[valid], c_idx[valid]] = (agg["n"].to_numpy() * mult)[valid]

        idx_map = {str(p): i for i, p in enumerate(visual_bundle["paintings"])}
        b_rows = np.array([idx_map[p] for p in paintings], dtype=int)
        self.tr_blocks_ = _build_multi_backbone_blocks(visual_bundle, b_rows, include_title=True)
        # Exact Nystrom RKHS projection (matches ST3's proven PolyCosineKernelHierarchicalModel!)
        K_tr = self._compute_kernel(self.tr_blocks_).astype(np.float64)
        eigvals, eigvecs = np.linalg.eigh(K_tr)
        nb = min(self.n_basis, P - 2)
        top = np.argsort(eigvals)[::-1][:nb]
        lam_pos = np.maximum(eigvals[top], 1e-6)
        self.proj_k_ = (eigvecs[:, top] / np.sqrt(lam_pos)[None, :]).astype(np.float64)
        Z = (K_tr @ self.proj_k_).astype(np.float32)
        Z /= (np.linalg.norm(Z, axis=1, keepdims=True) + 1e-8) / 1.5
        Z_t = torch.tensor(Z, dtype=torch.float32)
        d = Z.shape[1]

        # Joint 3-level hierarchical Binomial LR with sub5 nuisance intercept offset!
        is_sub5 = (n_mat > 0) & (n_mat < 5.0)
        W_np = np.minimum(n_mat, 8.0) * np.where(is_sub5, self.sub5_weight, 1.0)
        W_t = torch.tensor(W_np, dtype=torch.float32)
        S5_t = torch.tensor(is_sub5.astype(np.float32))
        P_t = torch.tensor(k_mat / np.maximum(n_mat, 1.0), dtype=torch.float32)
        tot_w = W_t.sum() + 1e-6

        m5 = n_mat >= 5.0
        k5, n5 = (k_mat * m5).sum(axis=0), (n_mat * m5).sum(axis=0)
        p_all = (k_mat.sum(axis=0) + 2.0) / (n_mat.sum(axis=0) + 4.0)
        p_lang = np.where(n5 >= 20, (k5 + 2.0 * p_all) / (n5 + 2.0), p_all)
        b_init = np.log(p_lang / (1.0 - p_lang)).astype(np.float32)

        w_g = nn.Parameter(torch.zeros(d))
        w_r = nn.Parameter(torch.zeros(R, d))
        w_l = nn.Parameter(torch.zeros(L, d))
        b_l = nn.Parameter(torch.tensor(b_init, dtype=torch.float32))
        g_s5 = nn.Parameter(torch.zeros(L))
        r_idx_t = torch.tensor(self.l_to_r_, dtype=torch.long)

        opt = torch.optim.LBFGS([w_g, w_r, w_l, b_l, g_s5], lr=0.8, max_iter=100, line_search_fn="strong_wolfe")

        def cl():
            opt.zero_grad()
            W_eff = w_g.unsqueeze(0) + w_r[r_idx_t] + w_l
            logits = Z_t @ W_eff.T + b_l.unsqueeze(0) + S5_t * g_s5.unsqueeze(0)
            bce = F.binary_cross_entropy_with_logits(logits, P_t, reduction="none")
            nll = (bce * W_t).sum() / tot_w
            pen = (
                (0.14 / P) * (w_g ** 2).sum()
                + (0.09 / P) * (w_r ** 2).sum()
                + (0.06 / P) * (w_l ** 2).sum()
                + (0.01 / P) * (g_s5 ** 2).sum()
            )
            loss = nll + pen
            loss.backward()
            return loss

        opt.step(cl)
        with torch.no_grad():
            self.W_eff_ = (w_g.unsqueeze(0) + w_r[r_idx_t] + w_l).detach().numpy().astype(np.float32)
            self.b_l_ = b_l.detach().numpy().astype(np.float32)
        return self

    def predict_matrices(
        self, paintings: list[str], visual_bundle: dict[str, np.ndarray]
    ) -> np.ndarray:
        """Return (P, 28) positive probability matrix aligned to `paintings` and `ALL_28_LANGUAGES`."""
        idx_map = {str(p): i for i, p in enumerate(visual_bundle["paintings"])}
        b_rows = np.array([idx_map[p] for p in paintings], dtype=int)
        q_blocks = _build_multi_backbone_blocks(visual_bundle, b_rows, include_title=True)
        K_q = self._compute_kernel(q_blocks).astype(np.float64)
        Z = (K_q @ self.proj_k_).astype(np.float32)
        Z /= (np.linalg.norm(Z, axis=1, keepdims=True) + 1e-8) / 1.5
        logits = Z @ self.W_eff_.T + self.b_l_[None, :]
        return 1.0 / (1.0 + np.exp(-np.clip(logits.astype(np.float64), -25.0, 25.0)))


# ======================================================================================
# 5. HierarchicalMultiBackboneVisualPrior: Fast Full-Dim 3-Level L-BFGS + sub5 Offset
# ======================================================================================
class HierarchicalMultiBackboneVisualPrior:
    """Full-dimension multi-backbone 3-level hierarchical Binomial LR with sub5 nuisance offset.

    Combines ALL available L2-normalized vision backbones (CLIP-B/32 + SigLIP-B/16 + SigLIP-2
    + DINOv2 CLS+Patch [+ CLIP-L/14]) + clip_title + probes + color aesthetics with asymmetric
    3-level regularization (Global -> Region -> Language) and an unbiased `sub5` intercept offset
    so `n < 5` training pairs improve visual slopes without shifting `n >= 5` language baselines.
    """

    def __init__(
        self,
        reg_g: float = 0.18,
        reg_r: float = 0.09,
        reg_l: float = 0.05,
        sub5_weight: float = 0.80,
        seed: int = 42,
    ) -> None:
        self.reg_g = reg_g
        self.reg_r = reg_r
        self.reg_l = reg_l
        self.sub5_weight = sub5_weight
        self.seed = seed

        self.languages_: list[str] = ALL_28_LANGUAGES
        self.lang_to_idx_: dict[str, int] = {l: i for i, l in enumerate(self.languages_)}
        self.regions_: list[str] = sorted(set(LANGUAGE_REGIONS.values()))
        self.reg_to_idx_: dict[str, int] = {r: i for i, r in enumerate(self.regions_)}
        self.l_to_r_: np.ndarray = np.array([self.reg_to_idx_[LANGUAGE_REGIONS[l]] for l in self.languages_], dtype=np.int64)
        self.probe_sc_ = StandardScaler()
        self.color_sc_ = StandardScaler()
        self.W_eff_: np.ndarray = np.array([])
        self.b_l_: np.ndarray = np.array([])

    def _build_X(
        self, paintings: list[str], visual_bundle: dict[str, np.ndarray], fit: bool = False
    ) -> np.ndarray:
        idx_map = {str(p): i for i, p in enumerate(visual_bundle["paintings"])}
        b_rows = np.array([idx_map[p] for p in paintings], dtype=int)
        blocks = _build_multi_backbone_blocks(visual_bundle, b_rows, include_title=True)
        mats = []
        for name, mat, sc in blocks:
            v = mat / (np.linalg.norm(mat, axis=1, keepdims=True) + 1e-8)
            # Match ST3's proven per-backbone unit-norm block balance + clip_title
            mult = 1.55 * sc if name != "clip_title" else 0.55
            mats.append(v * mult)

        prb_raw = visual_bundle["clip_probes"][b_rows].astype(np.float64)
        if "clip_large_emo_probes" in visual_bundle:
            prb_raw = np.hstack([
                prb_raw,
                visual_bundle["clip_large_emo_probes"][b_rows].astype(np.float64),
                visual_bundle["clip_large_cul_probes"][b_rows].astype(np.float64),
            ])
        col_raw = visual_bundle["color_features"][b_rows].astype(np.float64)
        if fit:
            prb = self.probe_sc_.fit_transform(prb_raw)
            col = self.color_sc_.fit_transform(col_raw)
        else:
            prb = self.probe_sc_.transform(prb_raw)
            col = self.color_sc_.transform(col_raw)

        prb = np.clip(prb, -4.0, 4.0) * (0.48 / np.sqrt(max(prb.shape[1], 1)))
        col = np.clip(col, -4.0, 4.0) * (0.32 / np.sqrt(max(col.shape[1], 1)))
        mats.extend([prb, col])
        return np.hstack(mats).astype(np.float32)

    def fit(
        self, annotations_or_shares: pd.DataFrame, visual_bundle: dict[str, np.ndarray]
    ) -> "HierarchicalMultiBackboneVisualPrior":
        torch.set_num_threads(min(8, torch.get_num_threads()))
        torch.manual_seed(self.seed)

        if {"k", "n"}.issubset(annotations_or_shares.columns):
            agg = annotations_or_shares[["painting", "language", "k", "n"]].copy()
        else:
            agg = annotations_or_shares.groupby(["painting", "language"], as_index=False)["positive"].agg(k="sum", n="size")

        paintings = sorted(agg["painting"].unique().tolist())
        p2i = {p: i for i, p in enumerate(paintings)}
        P, L, R = len(paintings), len(self.languages_), len(self.regions_)

        k_mat = np.zeros((P, L), dtype=np.float32)
        n_mat = np.zeros((P, L), dtype=np.float32)
        r_idx = agg["painting"].map(p2i).to_numpy(dtype=np.int64)
        c_idx = agg["language"].map(self.lang_to_idx_).to_numpy(dtype=np.int64)
        valid = c_idx >= 0
        k_mat[r_idx[valid], c_idx[valid]] = agg["k"].to_numpy(dtype=np.float32)[valid]
        n_mat[r_idx[valid], c_idx[valid]] = agg["n"].to_numpy(dtype=np.float32)[valid]

        X = self._build_X(paintings, visual_bundle, fit=True)
        Z_t = torch.tensor(X, dtype=torch.float32)
        d = X.shape[1]

        is_sub5 = (n_mat > 0) & (n_mat < 5.0)
        W_np = np.minimum(n_mat, 8.0) * np.where(is_sub5, self.sub5_weight, 1.0)
        W_t = torch.tensor(W_np, dtype=torch.float32)
        S5_t = torch.tensor(is_sub5.astype(np.float32))
        P_t = torch.tensor(k_mat / np.maximum(n_mat, 1.0), dtype=torch.float32)
        tot_w = W_t.sum() + 1e-6

        m5 = n_mat >= 5.0
        k5, n5 = (k_mat * m5).sum(axis=0), (n_mat * m5).sum(axis=0)
        p_all = (k_mat.sum(axis=0) + 2.0) / (n_mat.sum(axis=0) + 4.0)
        p_lang = np.where(n5 >= 20, (k5 + 2.0 * p_all) / (n5 + 2.0), p_all)
        b_init = np.log(p_lang / (1.0 - p_lang)).astype(np.float32)

        w_g = nn.Parameter(torch.zeros(d))
        w_r = nn.Parameter(torch.zeros(R, d))
        w_l = nn.Parameter(torch.zeros(L, d))
        b_l = nn.Parameter(torch.tensor(b_init, dtype=torch.float32))
        g_s5 = nn.Parameter(torch.zeros(L))
        r_idx_t = torch.tensor(self.l_to_r_, dtype=torch.long)

        opt = torch.optim.LBFGS([w_g, w_r, w_l, b_l, g_s5], lr=0.8, max_iter=110, line_search_fn="strong_wolfe")

        def cl():
            opt.zero_grad()
            W_eff = w_g.unsqueeze(0) + w_r[r_idx_t] + w_l
            logits = Z_t @ W_eff.T + b_l.unsqueeze(0) + S5_t * g_s5.unsqueeze(0)
            bce = F.binary_cross_entropy_with_logits(logits, P_t, reduction="none")
            nll = (bce * W_t).sum() / tot_w
            pen = (
                (self.reg_g / P) * (w_g ** 2).sum()
                + (self.reg_r / P) * (w_r ** 2).sum()
                + (self.reg_l / P) * (w_l ** 2).sum()
                + (0.01 / P) * (g_s5 ** 2).sum()
            )
            loss = nll + pen
            loss.backward()
            return loss

        opt.step(cl)
        with torch.no_grad():
            self.W_eff_ = (w_g.unsqueeze(0) + w_r[r_idx_t] + w_l).detach().numpy().astype(np.float32)
            self.b_l_ = b_l.detach().numpy().astype(np.float32)
        return self

    def predict_matrices(
        self, paintings: list[str], visual_bundle: dict[str, np.ndarray]
    ) -> np.ndarray:
        X = self._build_X(paintings, visual_bundle, fit=False)
        logits = X @ self.W_eff_.T + self.b_l_[None, :]
        return 1.0 / (1.0 + np.exp(-np.clip(logits.astype(np.float64), -25.0, 25.0)))
