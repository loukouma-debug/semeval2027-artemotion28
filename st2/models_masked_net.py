"""Set-Conditioned Artwork-Aware Cross-Cultural Neural Transfer Network (ST2 Pro v3).

Unlike a fixed painting-independent covariance matrix Sigma, this architecture learns
artwork-dependent cross-cultural transfer via Multi-Head Cross-Attention over the set
of revealed source languages S on each painting:
  - Target language queries carry [lang_emb, region_emb, family_emb, mu_vis, p_vis, emo8_hat, vis_ctx]
  - Revealed source keys/values carry [lang_emb, region_emb, family_emb, p_s, logit(p_s),
    p_s - p_vis_s, log(n_s), mu_vis_s, emo8_hat_s, vis_ctx]
  - Attention logits combine artwork-conditioned dot-product similarity + learned pairwise
    cultural affinity bias A[t, s, head]!
  - Trained directly on all training paintings with fresh random (S, T) language masking
    every epoch under exact target-balanced Binomial Log-Loss (strictly painting-disjoint CV!).
"""
from __future__ import annotations

import copy
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import StandardScaler

from st2.data import (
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
LANG_TO_REG_IDX = np.array([R2I[LANGUAGE_REGIONS[l]] for l in ALL_28_LANGUAGES], dtype=np.int64)
LANG_TO_FAM_IDX = np.array([F2I[LANGUAGE_FAMILIES[l]] for l in ALL_28_LANGUAGES], dtype=np.int64)


class _CrossCulturalAttentionModule(nn.Module):
    def __init__(
        self,
        vis_dim: int,
        n_langs: int = 28,
        n_regs: int = len(ALL_REGIONS),
        n_fams: int = len(ALL_FAMILIES),
        d_model: int = 64,
        n_heads: int = 4,
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        self.n_langs = n_langs
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads

        self.lang_emb = nn.Embedding(n_langs, 16)
        self.reg_emb = nn.Embedding(n_regs, 8)
        self.fam_emb = nn.Embedding(n_fams, 8)
        self.register_buffer("l2r", torch.tensor(LANG_TO_REG_IDX, dtype=torch.long))
        self.register_buffer("l2f", torch.tensor(LANG_TO_FAM_IDX, dtype=torch.long))

        # Visual context bottleneck
        self.vis_proj = nn.Sequential(
            nn.Linear(vis_dim, 24),
            nn.LayerNorm(24),
            nn.SiLU(),
            nn.Dropout(dropout),
        )

        # Target query encoder: lang(16)+reg(8)+fam(8)+vis_ctx(24)+mu_vis(1)+p_vis(1)+emo8(8)+vis_spread(2) = 68
        tgt_in = 16 + 8 + 8 + 24 + 1 + 1 + 8 + 2
        # Source encoder: lang(16)+reg(8)+fam(8)+vis_ctx(24)+p_s(1)+logit_p_s(1)+res_vis(1)+res_logit(1)+log_n(1)+mu_vis(1)+emo8(8) = 70
        src_in = 16 + 8 + 8 + 24 + 6 + 8

        self.tgt_enc = nn.Sequential(
            nn.Linear(tgt_in, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
            nn.Dropout(dropout),
        )
        self.src_enc = nn.Sequential(
            nn.Linear(src_in, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
            nn.Dropout(dropout),
        )

        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.o_proj = nn.Linear(d_model, d_model)

        # Learned per-head pairwise cultural affinity prior A[target, source, head]
        self.pair_bias = nn.Parameter(torch.zeros(n_heads, n_langs, n_langs))
        # Direct scalar transfer weight over source residual (logit_s - mu_s) for stable linear shortcut!
        self.direct_shift_scale = nn.Parameter(torch.tensor(0.55, dtype=torch.float32))
        self.prior_temp = nn.Parameter(torch.tensor(1.0, dtype=torch.float32))
        self.lang_bias = nn.Parameter(torch.zeros(n_langs))

        # Gated fusion head: [tgt_h(d), attn_out(d), direct_shift(1), direct_p_shift(1), src_stats(4)]
        head_in = 2 * d_model + 6
        self.head = nn.Sequential(
            nn.LayerNorm(head_in),
            nn.Linear(head_in, d_model),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, 1),
        )
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(
        self,
        vis_ctx: torch.Tensor,      # (B, vis_dim)
        mu_vis: torch.Tensor,       # (B, 28)
        p_vis: torch.Tensor,        # (B, 28)
        emo8: torch.Tensor,         # (B, 28, 8)
        p_obs: torch.Tensor,        # (B, 28)
        n_obs: torch.Tensor,        # (B, 28)
        src_mask: torch.Tensor,     # (B, 28) bool: True for revealed sources S
    ) -> torch.Tensor:
        B, L = mu_vis.shape
        device = mu_vis.device
        lang_ids = torch.arange(L, device=device)

        le = self.lang_emb(lang_ids).unsqueeze(0).expand(B, -1, -1)  # (B, 28, 16)
        re = self.reg_emb(self.l2r).unsqueeze(0).expand(B, -1, -1)   # (B, 28, 8)
        fe = self.fam_emb(self.l2f).unsqueeze(0).expand(B, -1, -1)   # (B, 28, 8)
        vc = self.vis_proj(vis_ctx).unsqueeze(1).expand(B, L, -1)    # (B, 28, 24)

        # Visual spread across all 28 languages on this painting
        vis_mean = p_vis.mean(dim=1, keepdim=True)
        vis_std = p_vis.std(dim=1, keepdim=True)
        vis_spread = torch.stack([p_vis - vis_mean, vis_std.expand(B, L)], dim=-1)  # (B, 28, 2)

        # Target features (for ALL 28 languages)
        tgt_feat = torch.cat([le, re, fe, vc, mu_vis.unsqueeze(-1), p_vis.unsqueeze(-1), emo8, vis_spread], dim=-1)
        tgt_h = self.tgt_enc(tgt_feat)  # (B, 28, d)

        # Source features (strictly masked to src_mask before attention!)
        p_clip = torch.clamp(p_obs, 0.04, 0.96)
        logit_obs = torch.log(p_clip / (1.0 - p_clip))
        res_p = p_obs - p_vis
        res_logit = logit_obs - mu_vis
        log_n = torch.log(torch.clamp(n_obs, min=1.0))

        src_feat = torch.cat(
            [
                le,
                re,
                fe,
                vc,
                torch.stack([p_obs, logit_obs, res_p, res_logit, log_n, mu_vis], dim=-1),
                emo8,
            ],
            dim=-1,
        )
        src_h = self.src_enc(src_feat)  # (B, 28, d)

        # Multi-head cross-attention: queries=(B, H, L, dh), keys/vals=(B, H, L, dh)
        Q = self.q_proj(tgt_h).view(B, L, self.n_heads, self.d_head).transpose(1, 2)
        K = self.k_proj(src_h).view(B, L, self.n_heads, self.d_head).transpose(1, 2)
        V = self.v_proj(src_h).view(B, L, self.n_heads, self.d_head).transpose(1, 2)

        scores = torch.matmul(Q, K.transpose(-2, -1)) / (self.d_head ** 0.5)  # (B, H, L, L)
        scores = scores + self.pair_bias.unsqueeze(0)

        # Mask out non-source keys (and self-attention on source diagonals so target cannot copy itself!)
        key_mask = src_mask.unsqueeze(1).unsqueeze(2)  # (B, 1, 1, L)
        eye = torch.eye(L, dtype=torch.bool, device=device).unsqueeze(0).unsqueeze(0)
        valid_attn = key_mask & (~eye)
        # Safety fallback if a row has no valid sources
        has_any = valid_attn.any(dim=-1, keepdim=True)
        scores_masked = scores.masked_fill(~valid_attn, -1e4)
        attn_w = torch.where(has_any, F.softmax(scores_masked, dim=-1), torch.zeros_like(scores_masked))

        attn_out = torch.matmul(attn_w, V).transpose(1, 2).contiguous().view(B, L, self.d_model)
        attn_out = self.o_proj(attn_out)

        # Attention-averaged residual shift shortcut (mean across heads)
        w_avg = attn_w.mean(dim=1)  # (B, L, L)
        direct_logit_shift = torch.bmm(w_avg, res_logit.unsqueeze(-1)).squeeze(-1)  # (B, L)
        direct_p_shift = torch.bmm(w_avg, res_p.unsqueeze(-1)).squeeze(-1)          # (B, L)

        # Global revealed-source summary stats per painting (broadcast to all 28 targets)
        sm_f = src_mask.float()
        n_src = sm_f.sum(dim=1, keepdim=True).clamp(min=1.0)
        mean_res_p = (res_p * sm_f).sum(dim=1, keepdim=True) / n_src
        mean_res_l = (res_logit * sm_f).sum(dim=1, keepdim=True) / n_src
        var_res_p = (((res_p - mean_res_p) ** 2) * sm_f).sum(dim=1, keepdim=True) / n_src
        std_res_p = torch.sqrt(var_res_p + 1e-5)
        log_nsrc = torch.log1p(n_src)
        src_stats = torch.cat([mean_res_p, mean_res_l, std_res_p, log_nsrc], dim=-1).unsqueeze(1).expand(B, L, -1)

        head_in = torch.cat(
            [
                tgt_h,
                attn_out,
                direct_logit_shift.unsqueeze(-1),
                direct_p_shift.unsqueeze(-1),
                src_stats,
            ],
            dim=-1,
        )
        delta = self.head(head_in).squeeze(-1)  # (B, 28)

        logits = (
            self.prior_temp * mu_vis
            + self.lang_bias.unsqueeze(0)
            + self.direct_shift_scale * direct_logit_shift
            + delta
        )
        return logits


class MaskedCulturalTransferNet:
    """Painting-level Set-Conditioned Cross-Attention Transfer Network with exact 5-fold CV."""

    def __init__(
        self,
        d_model: int = 64,
        n_heads: int = 4,
        dropout: float = 0.25,
        lr: float = 2.5e-3,
        weight_decay: float = 2.5e-2,
        epochs: int = 90,
        batch_size: int = 96,
        n_seeds: int = 3,
        seed: int = 42,
    ) -> None:
        self.d_model = d_model
        self.n_heads = n_heads
        self.dropout = dropout
        self.lr = lr
        self.weight_decay = weight_decay
        self.epochs = epochs
        self.batch_size = batch_size
        self.n_seeds = n_seeds
        self.seed = seed

        self.svd_: TruncatedSVD | None = None
        self.vis_sc_: StandardScaler | None = None
        self.lang_n_priors_: dict[str, dict[int, float]] | None = None
        self.models_: list[_CrossCulturalAttentionModule] = []

    def _extract_vis_ctx(
        self, paintings: list[str], visual_bundle: dict[str, np.ndarray], fit: bool = False
    ) -> np.ndarray:
        idx_map = {str(p): i for i, p in enumerate(visual_bundle["paintings"])}
        rows = np.array([idx_map[p] for p in paintings], dtype=int)

        emb_parts = [visual_bundle["clip_image"][rows].astype(np.float32)]
        for key in ("siglip_image", "siglip2_image", "dinov2_cls", "clip_large_image"):
            if key in visual_bundle:
                emb_parts.append(visual_bundle[key][rows].astype(np.float32))
        comb = np.hstack(emb_parts)

        if fit:
            self.svd_ = TruncatedSVD(n_components=min(32, comb.shape[0] - 2), random_state=self.seed).fit(comb)
        z_svd = self.svd_.transform(comb).astype(np.float32)

        prb = visual_bundle["clip_probes"][rows].astype(np.float32)
        col = visual_bundle["color_features"][rows].astype(np.float32)
        raw = np.hstack([z_svd, prb, col])
        if fit:
            self.vis_sc_ = StandardScaler().fit(raw)
        return np.clip(self.vis_sc_.transform(raw), -5.0, 5.0).astype(np.float32)

    @staticmethod
    def _build_painting_tensors(
        paintings: list[str],
        shares_df: pd.DataFrame,
        vis_prior_mat: np.ndarray,   # (P, 28)
        emo8_mat: np.ndarray,        # (P, 28, 8)
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        P = len(paintings)
        p2i = {p: i for i, p in enumerate(paintings)}
        k_mat = np.zeros((P, 28), dtype=np.float32)
        n_mat = np.zeros((P, 28), dtype=np.float32)
        obs_mask = np.zeros((P, 28), dtype=bool)

        sub = shares_df[shares_df["painting"].isin(p2i)]
        for row in sub.itertuples(index=False):
            li = L2I.get(row.language)
            if li is None:
                continue
            pi = p2i[row.painting]
            k_mat[pi, li] = float(row.k)
            n_mat[pi, li] = float(row.n)
            obs_mask[pi, li] = True

        p_vis = np.clip(vis_prior_mat, 0.015, 0.985).astype(np.float32)
        mu_vis = np.log(p_vis / (1.0 - p_vis)).astype(np.float32)
        p_obs = np.where(obs_mask, k_mat / np.maximum(n_mat, 1.0), 0.5).astype(np.float32)
        return k_mat, n_mat, obs_mask, p_obs, mu_vis

    @staticmethod
    def _sample_random_masks(obs_mask: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
        """Sample fresh random (source_mask, target_mask) per painting matching ST2's split distribution."""
        P, L = obs_mask.shape
        src_mask = np.zeros((P, L), dtype=bool)
        tgt_mask = np.zeros((P, L), dtype=bool)
        for i in range(P):
            obs_idx = np.flatnonzero(obs_mask[i])
            m = len(obs_idx)
            if m < 2:
                continue
            perm = rng.permutation(obs_idx)
            # Match ST2's ~50% revealed/hidden split, plus light jitter in [0.30, 0.70] for robustness
            frac = float(rng.uniform(0.30, 0.70))
            n_src = int(np.clip(round(m * frac), 1, m - 1))
            src_mask[i, perm[:n_src]] = True
            tgt_mask[i, perm[n_src:]] = True
        return src_mask, tgt_mask

    def fit_one_fold(
        self,
        tr_paintings: list[str],
        tr_shares: pd.DataFrame,
        tr_vis_mat: np.ndarray,
        tr_emo8_mat: np.ndarray,
        va_paintings: list[str],
        va_shares: pd.DataFrame,
        va_vis_mat: np.ndarray,
        va_emo8_mat: np.ndarray,
        visual_bundle: dict[str, np.ndarray],
        fold_seed: int = 42,
    ) -> list[_CrossCulturalAttentionModule]:
        """Train an ensemble of `n_seeds` MaskedCulturalTransferNet models on one painting-disjoint fold."""
        torch.set_num_threads(min(6, torch.get_num_threads()))
        self.lang_n_priors_ = fit_lang_n_priors(tr_shares)

        vis_tr = self._extract_vis_ctx(tr_paintings, visual_bundle, fit=True)
        vis_va = self._extract_vis_ctx(va_paintings, visual_bundle, fit=False)

        k_tr, n_tr, obs_tr, p_obs_tr, mu_tr = self._build_painting_tensors(tr_paintings, tr_shares, tr_vis_mat, tr_emo8_mat)
        k_va, n_va, obs_va, p_obs_va, mu_va = self._build_painting_tensors(va_paintings, va_shares, va_vis_mat, va_emo8_mat)

        # Target-language inverse-sqrt weights to align closely with macro-hierarchical target metric
        lang_obs_cnt = obs_tr.sum(axis=0).astype(np.float32)
        mean_cnt = float(np.mean(lang_obs_cnt[lang_obs_cnt > 0]))
        lang_w = np.clip(np.sqrt(mean_cnt / np.maximum(lang_obs_cnt, 10.0)), 0.5, 2.5).astype(np.float32)
        lang_w_t = torch.tensor(lang_w, dtype=torch.float32)

        # Build 4 fixed deterministic validation masks (2 complementary pairs) for low-variance early stopping
        va_rng = np.random.default_rng(fold_seed + 999)
        va_eval_packs = []
        for _ in range(2):
            sm_a, tm_a = self._sample_random_masks(obs_va, va_rng)
            va_eval_packs.append((torch.tensor(sm_a), torch.tensor(tm_a)))
            va_eval_packs.append((torch.tensor(tm_a), torch.tensor(sm_a)))

        t_vis_va = torch.tensor(vis_va, dtype=torch.float32)
        t_mu_va = torch.tensor(mu_va, dtype=torch.float32)
        t_pv_va = torch.tensor(np.clip(va_vis_mat, 0.015, 0.985).astype(np.float32))
        t_e8_va = torch.tensor(va_emo8_mat.astype(np.float32))
        t_po_va = torch.tensor(p_obs_va, dtype=torch.float32)
        t_no_va = torch.tensor(n_va, dtype=torch.float32)
        t_y_va = torch.tensor(np.where(obs_va, k_va / np.maximum(n_va, 1.0), 0.5).astype(np.float32))

        t_vis_tr = torch.tensor(vis_tr, dtype=torch.float32)
        t_mu_tr = torch.tensor(mu_tr, dtype=torch.float32)
        t_pv_tr = torch.tensor(np.clip(tr_vis_mat, 0.015, 0.985).astype(np.float32))
        t_e8_tr = torch.tensor(tr_emo8_mat.astype(np.float32))
        t_po_tr = torch.tensor(p_obs_tr, dtype=torch.float32)
        t_no_tr = torch.tensor(n_tr, dtype=torch.float32)
        t_y_tr = torch.tensor(np.where(obs_tr, k_tr / np.maximum(n_tr, 1.0), 0.5).astype(np.float32))

        valid_tr_p = np.flatnonzero(obs_tr.sum(axis=1) >= 2)
        ln2 = float(np.log(2.0))
        seed_models: list[_CrossCulturalAttentionModule] = []

        for s_i in range(self.n_seeds):
            s_cur = fold_seed + 37 * s_i
            torch.manual_seed(s_cur)
            rng = np.random.default_rng(s_cur)

            net = _CrossCulturalAttentionModule(
                vis_dim=vis_tr.shape[1],
                d_model=self.d_model,
                n_heads=self.n_heads,
                dropout=self.dropout,
            )
            opt = torch.optim.AdamW(net.parameters(), lr=self.lr, weight_decay=self.weight_decay)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=self.epochs)

            best_val = float("inf")
            best_state = copy.deepcopy(net.state_dict())

            for ep in range(self.epochs):
                net.train()
                # Fresh random source/target partition for EVERY painting every epoch!
                sm_ep, tm_ep = self._sample_random_masks(obs_tr, rng)
                t_sm_ep = torch.tensor(sm_ep)
                t_tm_ep = torch.tensor(tm_ep)

                perm = rng.permutation(valid_tr_p)
                for start in range(0, len(perm), self.batch_size):
                    bi = perm[start : start + self.batch_size]
                    opt.zero_grad()
                    logits = net(
                        t_vis_tr[bi], t_mu_tr[bi], t_pv_tr[bi], t_e8_tr[bi],
                        t_po_tr[bi], t_no_tr[bi], t_sm_ep[bi],
                    )
                    y_b = t_y_tr[bi]
                    tm_b = t_tm_ep[bi]
                    w_b = tm_b.float() * lang_w_t.unsqueeze(0)
                    loss_bits = -(y_b * F.logsigmoid(logits) + (1.0 - y_b) * F.logsigmoid(-logits)) / ln2
                    loss = (loss_bits * w_b).sum() / w_b.sum().clamp(min=1e-6)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
                    opt.step()
                sched.step()

                if ep >= 10 and (ep % 3 == 0 or ep == self.epochs - 1):
                    net.eval()
                    with torch.no_grad():
                        va_loss_acc = 0.0
                        for sm_v, tm_v in va_eval_packs:
                            v_logits = net(t_vis_va, t_mu_va, t_pv_va, t_e8_va, t_po_va, t_no_va, sm_v)
                            w_v = tm_v.float() * lang_w_t.unsqueeze(0)
                            lb = -(t_y_va * F.logsigmoid(v_logits) + (1.0 - t_y_va) * F.logsigmoid(-v_logits)) / ln2
                            va_loss_acc += float(((lb * w_v).sum() / w_v.sum().clamp(min=1e-6)).item())
                        va_loss = va_loss_acc / len(va_eval_packs)
                        if va_loss < best_val:
                            best_val = va_loss
                            best_state = copy.deepcopy(net.state_dict())

            net.load_state_dict(best_state)
            net.eval()
            seed_models.append(net)

        self.models_ = seed_models
        return seed_models

    def predict_triples(
        self,
        triples_df: pd.DataFrame,
        vis_prior_df: pd.DataFrame,
        emo8_map: dict[str, np.ndarray],
        visual_bundle: dict[str, np.ndarray],
    ) -> np.ndarray:
        """Predict target `p_positive` for every row in `triples_df` conditioning on ALL revealed sources per scenario."""
        assert len(self.models_) > 0, "MaskedCulturalTransferNet not fitted."
        group_col = "scenario_id" if "scenario_id" in triples_df.columns else "painting"
        grouped = triples_df.groupby(group_col, sort=False).indices

        uniq_p = sorted(triples_df["painting"].unique().tolist())
        p2u = {p: i for i, p in enumerate(uniq_p)}
        vis_ctx_all = self._extract_vis_ctx(uniq_p, visual_bundle, fit=False)

        # Build (U, 28) visual prior lookup
        p_vis_u = np.full((len(uniq_p), 28), 0.70, dtype=np.float32)
        for row in vis_prior_df.itertuples(index=False):
            pi = p2u.get(row.painting)
            li = L2I.get(row.language)
            if pi is not None and li is not None:
                p_vis_u[pi, li] = float(np.clip(row.p_prior, 0.015, 0.985))
        mu_vis_u = np.log(p_vis_u / (1.0 - p_vis_u)).astype(np.float32)

        emo8_u = np.full((len(uniq_p), 28, 8), 1.0 / 8.0, dtype=np.float32)
        for p, pi in p2u.items():
            if p in emo8_map:
                emo8_u[pi] = emo8_map[p]

        paintings_col = triples_df["painting"].to_numpy()
        src_col = triples_df["source_language"].to_numpy()
        tgt_col = triples_df["target_language"].to_numpy()
        src_p_col = triples_df["source_p_positive"].to_numpy(dtype=np.float64)

        n_scen = len(grouped)
        scen_p_idx = np.zeros(n_scen, dtype=np.int64)
        scen_p_obs = np.full((n_scen, 28), 0.5, dtype=np.float32)
        scen_n_obs = np.full((n_scen, 28), 5.0, dtype=np.float32)
        scen_smask = np.zeros((n_scen, 28), dtype=bool)
        scen_row_lists: list[np.ndarray] = []

        for s_i, (_gid, r_idxs) in enumerate(grouped.items()):
            scen_row_lists.append(r_idxs)
            scen_p_idx[s_i] = p2u[paintings_col[r_idxs[0]]]
            s_dict: dict[str, float] = {}
            for r in r_idxs:
                s_dict[src_col[r]] = src_p_col[r]
            s_langs = [l for l in s_dict.keys() if l in L2I]
            if s_langs:
                p_vals = np.array([s_dict[l] for l in s_langs], dtype=np.float64)
                _, n_vals = infer_source_counts_bayes(p_vals, languages=s_langs, lang_n_priors=self.lang_n_priors_)
                for l, pv, nv in zip(s_langs, p_vals, n_vals):
                    li = L2I[l]
                    scen_p_obs[s_i, li] = float(pv)
                    scen_n_obs[s_i, li] = float(nv)
                    scen_smask[s_i, li] = True

        t_vis = torch.tensor(vis_ctx_all[scen_p_idx], dtype=torch.float32)
        t_mu = torch.tensor(mu_vis_u[scen_p_idx], dtype=torch.float32)
        t_pv = torch.tensor(p_vis_u[scen_p_idx], dtype=torch.float32)
        t_e8 = torch.tensor(emo8_u[scen_p_idx], dtype=torch.float32)
        t_po = torch.tensor(scen_p_obs, dtype=torch.float32)
        t_no = torch.tensor(scen_n_obs, dtype=torch.float32)
        t_sm = torch.tensor(scen_smask, dtype=torch.bool)

        logits_sum = np.zeros((n_scen, 28), dtype=np.float64)
        with torch.no_grad():
            for net in self.models_:
                net.eval()
                out = net(t_vis, t_mu, t_pv, t_e8, t_po, t_no, t_sm).numpy().astype(np.float64)
                logits_sum += out / len(self.models_)

        probs_scen = sigmoid(logits_sum)
        q_out = np.zeros(len(triples_df), dtype=np.float64)
        for s_i, r_idxs in enumerate(scen_row_lists):
            for r in r_idxs:
                li = L2I.get(tgt_col[r])
                q_out[r] = probs_scen[s_i, li] if li is not None else 0.70
        return np.clip(q_out, 0.01, 0.99)
