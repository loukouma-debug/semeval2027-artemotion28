"""Genuine, row-independent Multimodal Fusion models for ST1.

Solves ST1's open challenge ("make the image help") by combining our calibrated
text-only posteriors with pure-pixel visual log-likelihood ratios via three
complementary uncertainty-gated fusion architectures:

  - M1: Uncertainty-Gated Bayesian Product-of-Experts Fusion
        logit(y | c, I, l) = log P_text(y | c, l) + g(H_text, margin_text, l) * LLR_vis(y | I, l)
  - M2: Residual Multi-Class LightGBM Cross-Modal Meta-Fusion
        Initialized at log(P_text), learning non-linear cross-modal corrections from
        visual LLRs (k-NN + Hierarchical Linear + Visual GBDT), text-image alignment/KL,
        8-emotion CLIP pixel probes, cultural probes, color/luminance stats, and text uncertainty.
  - M3: Gated Residual Cross-Modal Neural MLP (PyTorch)
        Smooth per-emotion cross-modal gate modulated by text uncertainty & visual cues.

Every prediction is strictly row-independent: f(language, caption, image) ONLY.
Zero cross-row aggregation, zero peeking at sibling/decoy rows!
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import lightgbm as lgb
import torch
import torch.nn as nn
import torch.nn.functional as F
from catboost import CatBoostClassifier, Pool
from scipy.optimize import minimize
from scipy.special import softmax
from sklearn.preprocessing import StandardScaler

from st1.data import LANGUAGE_REGIONS, NUM_CLASSES
from st1.models_text import extract_text_surface_stats


def _safe_log(p: np.ndarray) -> np.ndarray:
    return np.log(np.clip(p, 1e-6, 1.0)).astype(np.float32)


def _text_uncertainty_features(p_text: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute normalized entropy [0, 1], max prob, and top1-top2 margin from text posterior."""
    p = np.clip(p_text, 1e-6, 1.0)
    ent = -(p * np.log(p)).sum(axis=1) / np.log(NUM_CLASSES)  # in [0, 1]
    sp = np.sort(p_text, axis=1)
    max_p = sp[:, -1]
    margin = sp[:, -1] - sp[:, -2]
    return ent.astype(np.float32), max_p.astype(np.float32), margin.astype(np.float32)


# ======================================================================================
# M1: Uncertainty-Gated Bayesian Product-of-Experts Fusion
# ======================================================================================
class UncertaintyGatedBayesianFusion:
    """Learns uncertainty-dependent & per-language gating over pure-pixel visual LLRs (exact analytic gradient)."""

    def fit(
        self,
        p_text: np.ndarray,
        vis_pack: dict[str, np.ndarray],
        languages: np.ndarray,
        y_true: np.ndarray,
        langs: list[str],
    ) -> "UncertaintyGatedBayesianFusion":
        self.langs = list(langs)
        self.l2i = {l: i for i, l in enumerate(self.langs)}
        n_l = len(self.langs)
        N = len(y_true)
        l_idx = np.array([self.l2i[l] for l in languages], dtype=np.int64)

        log_pt = np.log(np.clip(p_text, 1e-6, 1.0)).astype(np.float64)
        llr_v1 = vis_pack["llr_v1"].astype(np.float64)
        llr_v2 = vis_pack["llr_v2"].astype(np.float64)
        llr_v3 = vis_pack["llr_v3"].astype(np.float64)
        llr_v4 = vis_pack.get("llr_v4", vis_pack["llr_blend"]).astype(np.float64)
        ent_f, _, mar_f = _text_uncertainty_features(p_text)
        ent = ent_f.astype(np.float64)
        inv_mar = (1.0 - mar_f).astype(np.float64)

        row_i = np.arange(N)
        Y_oh = np.zeros((N, NUM_CLASSES), dtype=np.float64)
        Y_oh[row_i, y_true] = 1.0

        def obj_and_grad(params: np.ndarray) -> tuple[float, np.ndarray]:
            log_t = float(np.clip(params[0], -1.0, 1.0))
            t_txt = float(np.exp(log_t))
            w1, w2, w3, w4 = float(params[1]), float(params[2]), float(params[3]), float(params[4])
            p5 = float(np.clip(params[5], -10.0, 10.0))
            p6 = float(np.clip(params[6], -10.0, 10.0))
            b_ent = float(np.log1p(np.exp(p5)))
            b_mar = float(np.log1p(np.exp(p6)))
            sig_p5 = 1.0 / (1.0 + np.exp(-p5))
            sig_p6 = 1.0 / (1.0 + np.exp(-p6))
            delta_l = params[7 : 7 + n_l]

            llr_comb = w1 * llr_v1 + w2 * llr_v2 + w3 * llr_v3 + w4 * llr_v4
            raw_gate = 1.0 + b_ent * ent + b_mar * inv_mar + delta_l[l_idx]
            active = raw_gate > 0.05
            gate = np.where(active, raw_gate, 0.05)

            z = t_txt * log_pt + gate[:, None] * llr_comb
            z -= z.max(axis=1, keepdims=True)
            ez = np.exp(z)
            P = ez / ez.sum(axis=1, keepdims=True)

            nll = -float(np.log(np.clip(P[row_i, y_true], 1e-12, 1.0)).mean())
            reg = 8e-3 * float((delta_l ** 2).sum()) + 2e-3 * float((params[:7] ** 2).sum())

            dZ = (P - Y_oh) / N  # (N, C)
            grad = np.zeros_like(params)
            grad[0] = float((dZ * (t_txt * log_pt)).sum()) + 4e-3 * params[0]
            gdZ = dZ * gate[:, None]
            grad[1] = float((gdZ * llr_v1).sum()) + 4e-3 * params[1]
            grad[2] = float((gdZ * llr_v2).sum()) + 4e-3 * params[2]
            grad[3] = float((gdZ * llr_v3).sum()) + 4e-3 * params[3]
            grad[4] = float((gdZ * llr_v4).sum()) + 4e-3 * params[4]

            d_gate = np.where(active, (dZ * llr_comb).sum(axis=1), 0.0)
            grad[5] = float((d_gate * ent).sum()) * sig_p5 + 4e-3 * params[5]
            grad[6] = float((d_gate * inv_mar).sum()) * sig_p6 + 4e-3 * params[6]

            d_delta = np.zeros(n_l, dtype=np.float64)
            np.add.at(d_delta, l_idx, d_gate)
            grad[7 : 7 + n_l] = d_delta + 1.6e-2 * delta_l
            return nll + reg, grad

        x0 = np.zeros(7 + n_l, dtype=np.float64)
        x0[1] = 0.18
        x0[2] = 0.35
        x0[3] = 0.12
        x0[4] = 0.25
        x0[5] = -0.5
        x0[6] = -0.5
        res = minimize(obj_and_grad, x0, jac=True, method="L-BFGS-B", options={"maxiter": 150})
        self.params = res.x.copy()
        return self

    def predict_proba(
        self,
        p_text: np.ndarray,
        vis_pack: dict[str, np.ndarray],
        languages: np.ndarray,
    ) -> np.ndarray:
        n_l = len(self.langs)
        l_idx = np.array([self.l2i[l] for l in languages], dtype=np.int64)
        log_pt = _safe_log(p_text)
        ent, _, margin = _text_uncertainty_features(p_text)

        t_txt = float(np.exp(np.clip(self.params[0], -1.0, 1.0)))
        w1, w2, w3, w4 = float(self.params[1]), float(self.params[2]), float(self.params[3]), float(self.params[4])
        b_ent = float(np.log1p(np.exp(np.clip(self.params[5], -10, 10))))
        b_mar = float(np.log1p(np.exp(np.clip(self.params[6], -10, 10))))
        delta_l = self.params[7 : 7 + n_l]

        llr_v4 = vis_pack.get("llr_v4", vis_pack["llr_blend"])
        llr_comb = w1 * vis_pack["llr_v1"] + w2 * vis_pack["llr_v2"] + w3 * vis_pack["llr_v3"] + w4 * llr_v4
        gate = np.maximum(0.05, 1.0 + b_ent * ent + b_mar * (1.0 - margin) + delta_l[l_idx])
        z = t_txt * log_pt + gate[:, None] * llr_comb
        return softmax(z, axis=1).astype(np.float32)


def run_bayesian_fusion_cv(
    p_text_tr: np.ndarray,
    vis_tr: dict[str, np.ndarray],
    train_df: pd.DataFrame,
    folds: np.ndarray,
    eval_inputs: dict[str, tuple[np.ndarray, dict[str, np.ndarray], pd.DataFrame]],
    langs: list[str],
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Run M1 (Uncertainty-Gated Bayesian Fusion) strictly out-of-fold + full train."""
    y_tr = train_df["y"].to_numpy()
    langs_tr = train_df["language"].to_numpy()
    oof = np.zeros_like(p_text_tr)

    for f in range(5):
        m_tr, m_va = folds != f, folds == f
        sub_vis_tr = {k: v[m_tr] for k, v in vis_tr.items()}
        sub_vis_va = {k: v[m_va] for k, v in vis_tr.items()}
        m1 = UncertaintyGatedBayesianFusion().fit(p_text_tr[m_tr], sub_vis_tr, langs_tr[m_tr], y_tr[m_tr], langs)
        oof[m_va] = m1.predict_proba(p_text_tr[m_va], sub_vis_va, langs_tr[m_va])

    m1_full = UncertaintyGatedBayesianFusion().fit(p_text_tr, vis_tr, langs_tr, y_tr, langs)
    eval_preds = {
        ename: m1_full.predict_proba(pt_e, vis_e, df_e["language"].to_numpy())
        for ename, (pt_e, vis_e, df_e) in eval_inputs.items()
    }
    return oof, eval_preds


# ======================================================================================
# Shared Cross-Modal Feature Builder (strictly row-independent!)
# ======================================================================================
def build_multimodal_features(
    p_text: np.ndarray,
    p_bayes: np.ndarray,
    vis_pack: dict[str, np.ndarray],
    captions: list[str],
    languages: pd.Series,
    langs: list[str],
    regs: list[str],
    dense_feats: dict[str, np.ndarray] | None = None,
) -> np.ndarray:
    """Build genuine per-row cross-modal features combining text & pure-pixel vision."""
    l2i = {l: i for i, l in enumerate(langs)}
    r2i = {r: i for i, r in enumerate(regs)}

    ent_t, max_t, mar_t = _text_uncertainty_features(p_text)
    ent_v, max_v, mar_v = _text_uncertainty_features(vis_pack["p_blend"])

    # Text vs Image agreement & divergence metrics
    pt = np.clip(p_text, 1e-6, 1.0)
    pv = np.clip(vis_pack["p_blend"], 1e-6, 1.0)
    pm = 0.5 * (pt + pv)
    jsd_tv = 0.5 * (pt * np.log(pt / pm)).sum(axis=1) + 0.5 * (pv * np.log(pv / pm)).sum(axis=1)
    cos_tv = (pt * pv).sum(axis=1) / (np.linalg.norm(pt, axis=1) * np.linalg.norm(pv, axis=1) + 1e-8)
    kl_tv = (pt * np.log(pt / pv)).sum(axis=1)

    # Explicit uncertainty-weighted visual LLR interaction (lets trees & MLPs gate smoothly!)
    ent_x_llr = ent_t[:, None] * vis_pack["llr_blend"]
    mar_x_llr = (1.0 - mar_t[:, None]) * vis_pack["llr_blend"]

    # Positive vs negative valence alignment (4 positive vs 4 negative emotions)
    pos_idx = [0, 2, 3, 5]  # amusement, awe, contentment, excitement
    pos_t = p_text[:, pos_idx].sum(axis=1, keepdims=True)
    pos_v = vis_pack["p_blend"][:, pos_idx].sum(axis=1, keepdims=True)
    pos_diff = pos_v - pos_t

    surf = extract_text_surface_stats(captions)
    l_id = languages.map(l2i).to_numpy(dtype=np.float32)[:, None]
    r_id = languages.map(LANGUAGE_REGIONS).map(r2i).to_numpy(dtype=np.float32)[:, None]

    # Compact color/texture highlights (luminance, contrast, saturation, warmth, colorfulness, edge, crimson)
    col_sub = vis_pack["col_texture"][:, [6, 7, 8, 10, 11, 12, 14, 16, 23, 25, 27]]
    llr_v4 = vis_pack.get("llr_v4", vis_pack["llr_blend"])

    parts = [
        _safe_log(p_text),                    # 8
        _safe_log(p_bayes),                   # 8
        vis_pack["llr_v1"],                   # 8
        vis_pack["llr_v2"],                   # 8
        vis_pack["llr_v3"],                   # 8
        llr_v4,                               # 8
        vis_pack["llr_blend"],                # 8
        ent_x_llr,                            # 8
        mar_x_llr,                            # 8
        vis_pack["emo_probe_summary"],        # 16
        vis_pack["cul_probes"][:, :12],       # 12
        col_sub,                              # 11
        np.column_stack([ent_t, max_t, mar_t, ent_v, max_v, mar_v, jsd_tv, cos_tv, kl_tv]),  # 9
        pos_t, pos_v, pos_diff,               # 3
    ]
    if dense_feats is not None:
        if "e5_proto_summary" in dense_feats:
            parts.append(dense_feats["e5_proto_summary"])
        if "sent_feats" in dense_feats:
            sf = dense_feats["sent_feats"]
            parts.append(sf)
            # Direct cross-modal valence divergence between DistilBERT text sentiment & visual positivity!
            parts.append(pos_v - sf[:, 3:4])
    parts.extend([surf, l_id, r_id])
    return np.hstack(parts).astype(np.float32)


# ======================================================================================
# M2: Residual Multi-Class LightGBM Cross-Modal Meta-Fusion
# ======================================================================================
def fit_residual_multimodal_gbdt_cv(
    X_tr: np.ndarray,
    p_anchor_tr: np.ndarray,
    y_tr: np.ndarray,
    folds: np.ndarray,
    eval_inputs: dict[str, tuple[np.ndarray, np.ndarray]],
    seed: int = 42,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Train residual multi-class LightGBM anchored at log(p_bayes_fusion)."""
    cat_cols = [X_tr.shape[1] - 2, X_tr.shape[1] - 1]
    n_tr = len(y_tr)
    oof_p = np.zeros((n_tr, NUM_CLASSES), dtype=np.float32)
    eval_preds = {k: np.zeros((len(v[0]), NUM_CLASSES), dtype=np.float32) for k, v in eval_inputs.items()}
    init_tr = _safe_log(p_anchor_tr)

    params = {
        "objective": "multiclass",
        "num_class": NUM_CLASSES,
        "metric": "multi_logloss",
        "learning_rate": 0.03,
        "num_leaves": 23,
        "max_depth": 5,
        "min_child_samples": 140,
        "subsample": 0.80,
        "subsample_freq": 1,
        "colsample_bytree": 0.55,
        "reg_alpha": 3.0,
        "reg_lambda": 16.0,
        "n_jobs": 6,
        "verbose": -1,
        "seed": seed,
    }

    for f in range(5):
        m_tr, m_va = folds != f, folds == f
        d_tr = lgb.Dataset(X_tr[m_tr], label=y_tr[m_tr], init_score=init_tr[m_tr].ravel(order="F"), categorical_feature=cat_cols)
        d_va = lgb.Dataset(X_tr[m_va], label=y_tr[m_va], init_score=init_tr[m_va].ravel(order="F"), reference=d_tr, categorical_feature=cat_cols)
        booster = lgb.train(
            params,
            d_tr,
            num_boost_round=350,
            valid_sets=[d_va],
            callbacks=[lgb.early_stopping(25, verbose=False)],
        )
        raw_va = init_tr[m_va] + booster.predict(X_tr[m_va], raw_score=True)
        oof_p[m_va] = softmax(raw_va, axis=1).astype(np.float32)

        for ename, (X_e, p_anc_e) in eval_inputs.items():
            raw_e = _safe_log(p_anc_e) + booster.predict(X_e, raw_score=True)
            eval_preds[ename] += softmax(raw_e, axis=1).astype(np.float32) / 5.0

    return oof_p, eval_preds


# ======================================================================================
# M3: Gated Residual Cross-Modal Neural MLP (PyTorch)
# ======================================================================================
class GatedMultimodalResidualMLP(nn.Module):
    """Smooth residual neural fusion initialized cleanly at the Bayesian multimodal anchor."""

    def __init__(self, in_dim: int, num_langs: int, hidden: int = 128):
        super().__init__()
        self.lang_emb = nn.Embedding(num_langs, 16)
        self.net = nn.Sequential(
            nn.LayerNorm(in_dim + 16),
            nn.Linear(in_dim + 16, hidden),
            nn.SiLU(),
            nn.Dropout(0.32),
            nn.Linear(hidden, hidden // 2),
            nn.SiLU(),
            nn.Dropout(0.25),
            nn.Linear(hidden // 2, NUM_CLASSES),
        )
        # Zero-init final residual projection so epoch-0 reproduces the calibrated anchor exactly!
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x_num: torch.Tensor, lang_id: torch.Tensor, anchor_logits: torch.Tensor) -> torch.Tensor:
        h = torch.cat([x_num, self.lang_emb(lang_id)], dim=-1)
        return anchor_logits + 0.65 * self.net(h)


def fit_residual_multimodal_mlp_cv(
    X_tr: np.ndarray,
    p_anchor_tr: np.ndarray,
    y_tr: np.ndarray,
    folds: np.ndarray,
    eval_inputs: dict[str, tuple[np.ndarray, np.ndarray]],
    num_langs: int,
    seed: int = 42,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Train M3 (Gated Residual Neural Fusion MLP) strictly on 5-fold painting-disjoint CV."""
    torch.set_num_threads(min(6, torch.get_num_threads()))
    n_tr = len(y_tr)
    oof_p = np.zeros((n_tr, NUM_CLASSES), dtype=np.float32)
    eval_preds = {k: np.zeros((len(v[0]), NUM_CLASSES), dtype=np.float32) for k, v in eval_inputs.items()}

    X_num_all = X_tr[:, :-2]
    lang_all = X_tr[:, -2].astype(np.int64)
    anc_all = _safe_log(p_anchor_tr)

    for f in range(5):
        m_tr, m_va = folds != f, folds == f
        sc = StandardScaler().fit(X_num_all[m_tr])
        X_f_tr = np.clip(sc.transform(X_num_all[m_tr]), -6.0, 6.0).astype(np.float32)
        X_f_va = np.clip(sc.transform(X_num_all[m_va]), -6.0, 6.0).astype(np.float32)

        torch.manual_seed(seed + f)
        model = GatedMultimodalResidualMLP(in_dim=X_f_tr.shape[1], num_langs=num_langs, hidden=128)
        opt = torch.optim.AdamW(model.parameters(), lr=2.0e-3, weight_decay=2e-3)

        rng = np.random.default_rng(seed + f)
        best_val = 1e9
        best_state = None

        x_va_t = torch.tensor(X_f_va, dtype=torch.float32)
        l_va_t = torch.tensor(lang_all[m_va], dtype=torch.long)
        a_va_t = torch.tensor(anc_all[m_va], dtype=torch.float32)
        y_va_t = torch.tensor(y_tr[m_va], dtype=torch.long)

        tr_idx_loc = np.where(m_tr)[0]
        n_sub = len(tr_idx_loc)
        for ep in range(10):
            model.train()
            perm = rng.permutation(n_sub)
            for s in range(0, n_sub, 1024):
                b = perm[s : s + 1024]
                xb = torch.tensor(X_f_tr[b], dtype=torch.float32)
                lb = torch.tensor(lang_all[tr_idx_loc[b]], dtype=torch.long)
                ab = torch.tensor(anc_all[tr_idx_loc[b]], dtype=torch.float32)
                yb = torch.tensor(y_tr[tr_idx_loc[b]], dtype=torch.long)
                opt.zero_grad()
                loss = F.cross_entropy(model(xb, lb, ab), yb, label_smoothing=0.015)
                loss.backward()
                opt.step()

            model.eval()
            with torch.no_grad():
                v_loss = float(F.cross_entropy(model(x_va_t, l_va_t, a_va_t), y_va_t).item())
            if v_loss < best_val:
                best_val = v_loss
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

        model.load_state_dict(best_state)
        model.eval()
        with torch.no_grad():
            oof_p[m_va] = F.softmax(model(x_va_t, l_va_t, a_va_t), dim=-1).numpy()
            for ename, (X_e, p_anc_e) in eval_inputs.items():
                xe_s = np.clip(sc.transform(X_e[:, :-2]), -6.0, 6.0).astype(np.float32)
                le = torch.tensor(X_e[:, -2].astype(np.int64), dtype=torch.long)
                ae = torch.tensor(_safe_log(p_anc_e), dtype=torch.float32)
                pe = F.softmax(model(torch.tensor(xe_s, dtype=torch.float32), le, ae), dim=-1).numpy()
                eval_preds[ename] += pe / 5.0

    return oof_p, eval_preds


# ======================================================================================
# M4: Oblivious-Tree Residual Multi-Class CatBoost Cross-Modal Fusion
# ======================================================================================
def fit_residual_multimodal_catboost_cv(
    X_tr: np.ndarray,
    p_anchor_tr: np.ndarray,
    y_tr: np.ndarray,
    folds: np.ndarray,
    eval_inputs: dict[str, tuple[np.ndarray, np.ndarray]],
    seed: int = 42,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Train M4 (Residual Multi-Class CatBoost) anchored at log(p_bayes_fusion)."""
    n_c = X_tr.shape[1]
    cat_cols = [n_c - 2, n_c - 1]
    init_tr = _safe_log(p_anchor_tr).astype(np.float64)

    def _to_df(arr: np.ndarray) -> pd.DataFrame:
        df = pd.DataFrame(arr)
        for c in cat_cols:
            df[c] = df[c].astype(int)
        return df

    df_tr_all = _to_df(X_tr)
    eval_dfs_p = {en: _to_df(X_e) for en, (X_e, _) in eval_inputs.items()}
    eval_inits = {en: _safe_log(p_e).astype(np.float64) for en, (_, p_e) in eval_inputs.items()}

    oof_p = np.zeros((len(y_tr), NUM_CLASSES), dtype=np.float32)
    eval_preds = {en: np.zeros((len(X_e), NUM_CLASSES), dtype=np.float32) for en, (X_e, _) in eval_inputs.items()}

    for f in range(5):
        m_tr, m_va = folds != f, folds == f
        p_tr = Pool(df_tr_all.iloc[np.where(m_tr)[0]], label=y_tr[m_tr], baseline=init_tr[m_tr], cat_features=cat_cols)
        p_va = Pool(df_tr_all.iloc[np.where(m_va)[0]], label=y_tr[m_va], baseline=init_tr[m_va], cat_features=cat_cols)

        cb = CatBoostClassifier(
            loss_function="MultiClass",
            eval_metric="MultiClass",
            iterations=450,
            learning_rate=0.055,
            depth=5,
            l2_leaf_reg=18.0,
            random_strength=1.2,
            rsm=0.55,
            thread_count=6,
            random_seed=seed + f,
            verbose=False,
        )
        cb.fit(p_tr, eval_set=p_va, early_stopping_rounds=30, verbose=False)
        oof_p[m_va] = cb.predict_proba(p_va).astype(np.float32)

        for en in eval_inputs:
            p_e = Pool(eval_dfs_p[en], baseline=eval_inits[en], cat_features=cat_cols)
            eval_preds[en] += cb.predict_proba(p_e).astype(np.float32) / 5.0

    return oof_p, eval_preds
