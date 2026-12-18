"""Strictly Text-Only Pretrained Multilingual Transformer Classifiers for ST1 Pro v3.

100% deterministic and strictly text-only (`f(language, caption)` ONLY — zero image inputs),
mathematically guaranteeing 100.00% identical predictions across real vs. decoy image pairs!

Models trained strictly on painting-disjoint 5-fold CV:
  - TD1 (dense_film_std, dense_film_bal):
      Multi-seed PyTorch FiLM Language-Conditioned Residual Semantic MLP over INT8 ONNX
      Multilingual-E5-Small (384-d) + 64 Cross-Lingual Emotion Prototypes + DistilBERT
      Multilingual Sentiment (6-d) + optional MiniLM-L12 (384-d) + Surface Stats.
  - TD2 (dense_hier_lr):
      3-Level Hierarchical Dense Semantic Softmax LR (Global -> Cultural Region -> Language)
      sharing all 144k cross-lingual captions to boost low-resource African/Asian languages!
  - TD3 (hybrid_svc_std, hybrid_svc_bal, hybrid_lr_std, hybrid_lr_bal):
      Per-language Joint Sparse+Dense Convex Classifiers concatenating word+char TF-IDF
      with dense Multilingual Transformer embeddings + emotion prototypes + sentiment logits!
  - TD4 (fit_residual_text_catboost_cv):
      Oblivious-tree Residual Multi-Class CatBoost anchored at the calibrated text pool.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from catboost import CatBoostClassifier, Pool
from joblib import Parallel, delayed
from scipy.sparse import csr_matrix, hstack
from scipy.special import softmax
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from st1.data import LANGUAGE_REGIONS, NUM_CLASSES
from st1.extract_text_onnx import (
    E5_CACHE,
    MINILM_CACHE,
    SENT_CACHE,
    load_or_build_distilbert_sent_cache,
    load_or_build_e5_small_cache,
    load_or_build_minilm_cache,
)
from st1.models_text import (
    _build_lang_vectorizer,
    _fit_transform_vecs,
    _safe_log,
    _transform_vecs,
    extract_text_surface_stats,
)


def load_dense_text_bank(extra_captions: list[str] | None = None) -> dict:
    """Load all cached INT8 ONNX multilingual text feature banks (strictly caption-keyed)."""
    bank: dict = {"has_e5": False, "has_sent": False, "has_minilm": False}
    if E5_CACHE.exists():
        bank["e5"] = load_or_build_e5_small_cache(extra_captions=extra_captions)
        bank["has_e5"] = True
    if SENT_CACHE.exists():
        bank["sent"] = load_or_build_distilbert_sent_cache(extra_captions=extra_captions)
        bank["has_sent"] = True
    if MINILM_CACHE.exists():
        bank["minilm"] = load_or_build_minilm_cache(extra_captions=extra_captions)
        bank["has_minilm"] = True
    return bank


def extract_dense_caption_features(
    captions: list[str],
    text_bank: dict,
) -> dict[str, np.ndarray]:
    """Deterministically gather dense multilingual Transformer matrices for any caption list."""
    clean_caps = [str(c).strip() for c in captions]
    n = len(clean_caps)
    out: dict[str, np.ndarray] = {}

    if text_bank.get("has_e5"):
        e5 = text_bank["e5"]
        c2i = e5["cap2idx"]
        idx = np.array([c2i[c] for c in clean_caps], dtype=np.int64)
        embs = e5["embs"][idx].astype(np.float32)
        protos = e5["proto_scores"][idx].astype(np.float32)  # (N, 64)
        # Compact 16-d emotion summary (mean & max of 8 E5 prompts per canonical emotion)
        p_resh = protos.reshape(n, NUM_CLASSES, 8)
        proto_sum = np.hstack([p_resh.mean(axis=2), p_resh.max(axis=2)]).astype(np.float32)
        out["e5_embs"] = embs
        out["e5_protos"] = protos
        out["e5_proto_summary"] = proto_sum

    if text_bank.get("has_sent"):
        s_bank = text_bank["sent"]
        c2i = s_bank["cap2idx"]
        idx = np.array([c2i[c] for c in clean_caps], dtype=np.int64)
        s_log = s_bank["sent_logits"][idx].astype(np.float32)
        s_prb = softmax(s_log, axis=1).astype(np.float32)
        out["sent_feats"] = np.hstack([s_log, s_prb]).astype(np.float32)  # (N, 6)

    if text_bank.get("has_minilm"):
        m_bank = text_bank["minilm"]
        c2i = m_bank["cap2idx"]
        idx = np.array([c2i[c] for c in clean_caps], dtype=np.int64)
        out["minilm_embs"] = m_bank["embs"][idx].astype(np.float32)

    return out


def _assemble_dense_matrix(
    df: pd.DataFrame,
    dense_feats: dict[str, np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    """Split into (unit_norm_emb_block, raw_scalar_aux_block) for clean scaling."""
    emb_parts = []
    if "e5_embs" in dense_feats:
        emb_parts.append(dense_feats["e5_embs"])
    if "minilm_embs" in dense_feats:
        emb_parts.append(dense_feats["minilm_embs"])
    X_emb = np.hstack(emb_parts).astype(np.float32) if emb_parts else np.zeros((len(df), 1), dtype=np.float32)

    aux_parts = [extract_text_surface_stats(df["caption"].tolist())]
    if "e5_protos" in dense_feats:
        aux_parts.append(dense_feats["e5_protos"])
    if "sent_feats" in dense_feats:
        aux_parts.append(dense_feats["sent_feats"])
    X_aux = np.hstack(aux_parts).astype(np.float32)
    return X_emb, X_aux


# ======================================================================================
# TD1: FiLM Language-Conditioned Residual Semantic Neural Network (std + balanced)
# ======================================================================================
class _FiLMSemanticTextMLP(nn.Module):
    def __init__(self, in_dim: int, num_langs: int, num_regs: int, hidden: int = 320, dropout: float = 0.30):
        super().__init__()
        self.lang_emb = nn.Embedding(num_langs, 24)
        self.reg_emb = nn.Embedding(num_regs, 12)
        ctx_dim = 36

        self.in_norm = nn.LayerNorm(in_dim)
        self.fc1 = nn.Linear(in_dim + ctx_dim, hidden)
        self.ln1 = nn.LayerNorm(hidden)
        self.film1 = nn.Linear(ctx_dim, 2 * hidden)
        self.drop1 = nn.Dropout(dropout)

        self.fc2 = nn.Linear(hidden, hidden)
        self.ln2 = nn.LayerNorm(hidden)
        self.film2 = nn.Linear(ctx_dim, 2 * hidden)
        self.drop2 = nn.Dropout(dropout)

        self.head = nn.Linear(hidden, NUM_CLASSES)
        self.lang_bias = nn.Embedding(num_langs, NUM_CLASSES)
        nn.init.zeros_(self.lang_bias.weight)

    def forward(self, x: torch.Tensor, l_id: torch.Tensor, r_id: torch.Tensor) -> torch.Tensor:
        ctx = torch.cat([self.lang_emb(l_id), self.reg_emb(r_id)], dim=-1)
        xn = self.in_norm(x)
        h1 = self.ln1(self.fc1(torch.cat([xn, ctx], dim=-1)))
        g1, b1 = self.film1(ctx).chunk(2, dim=-1)
        h1 = F.silu(h1 * (1.0 + 0.25 * torch.tanh(g1)) + 0.25 * b1)
        h1 = self.drop1(h1)

        h2 = self.ln2(self.fc2(h1))
        g2, b2 = self.film2(ctx).chunk(2, dim=-1)
        h2 = F.silu(h2 * (1.0 + 0.25 * torch.tanh(g2)) + 0.25 * b2)
        h2 = self.drop2(h2)
        h = h1 + 0.5 * h2
        return self.head(h) + self.lang_bias(l_id)


def run_dense_film_mlp_cv_and_predict(
    train_df: pd.DataFrame,
    tr_dense: dict[str, np.ndarray],
    folds: np.ndarray,
    eval_dfs: dict[str, pd.DataFrame],
    eval_dense: dict[str, dict[str, np.ndarray]],
    langs: list[str],
    regs: list[str],
    seed: int = 42,
) -> tuple[dict[str, np.ndarray], dict[str, dict[str, np.ndarray]]]:
    """Train TD1 (dense_film_std & dense_film_bal) strictly on painting-disjoint 5-fold CV."""
    torch.set_num_threads(min(6, torch.get_num_threads()))
    l2i = {l: i for i, l in enumerate(langs)}
    r2i = {r: i for i, r in enumerate(regs)}

    X_emb_tr, X_aux_tr = _assemble_dense_matrix(train_df, tr_dense)
    l_tr = train_df["language"].map(l2i).to_numpy(dtype=np.int64)
    r_tr = train_df["region"].map(r2i).to_numpy(dtype=np.int64)
    y_tr = train_df["y"].to_numpy(dtype=np.int64)

    eval_raw = {}
    for en, edf in eval_dfs.items():
        xe, xa = _assemble_dense_matrix(edf, eval_dense[en])
        eval_raw[en] = (
            xe,
            xa,
            edf["language"].map(l2i).to_numpy(dtype=np.int64),
            edf["region"].map(r2i).to_numpy(dtype=np.int64),
        )

    keys = ["dense_film_std", "dense_film_bal"]
    oof = {k: np.zeros((len(train_df), NUM_CLASSES), dtype=np.float32) for k in keys}
    eval_preds = {
        en: {k: np.zeros((len(edf), NUM_CLASSES), dtype=np.float32) for k in keys}
        for en, edf in eval_dfs.items()
    }

    # Inverse-sqrt class weights for rare emotion recall (anger, disgust, fear, amusement)
    cls_cnt = np.bincount(y_tr, minlength=NUM_CLASSES).astype(np.float32)
    cls_w_bal = (cls_cnt.mean() / np.maximum(cls_cnt, 1.0)) ** 0.32
    cls_w_bal = (cls_w_bal / cls_w_bal.mean()).astype(np.float32)

    configs = [
        ("dense_film_std", None, 2),
        ("dense_film_bal", torch.tensor(cls_w_bal, dtype=torch.float32), 2),
    ]

    for f in range(5):
        m_tr, m_va = folds != f, folds == f
        tr_idx = np.where(m_tr)[0]
        va_idx = np.where(m_va)[0]

        sc_aux = StandardScaler().fit(X_aux_tr[tr_idx])
        X_f_tr = np.hstack([X_emb_tr[tr_idx], np.clip(sc_aux.transform(X_aux_tr[tr_idx]), -5.0, 5.0) * 0.14]).astype(np.float32)
        X_f_va = np.hstack([X_emb_tr[va_idx], np.clip(sc_aux.transform(X_aux_tr[va_idx]), -5.0, 5.0) * 0.14]).astype(np.float32)

        eval_X_f = {
            en: np.hstack([xe, np.clip(sc_aux.transform(xa), -5.0, 5.0) * 0.14]).astype(np.float32)
            for en, (xe, xa, _, _) in eval_raw.items()
        }

        x_va_t = torch.from_numpy(X_f_va)
        l_va_t = torch.from_numpy(l_tr[va_idx])
        r_va_t = torch.from_numpy(r_tr[va_idx])
        y_va_t = torch.from_numpy(y_tr[va_idx])

        for cname, cw_t, n_seeds in configs:
            va_prob_acc = np.zeros((len(va_idx), NUM_CLASSES), dtype=np.float32)
            ev_prob_acc = {en: np.zeros((len(eval_dfs[en]), NUM_CLASSES), dtype=np.float32) for en in eval_dfs}

            for s_i in range(n_seeds):
                cur_s = seed + 31 * f + 101 * s_i + (0 if cw_t is None else 777)
                torch.manual_seed(cur_s)
                rng = np.random.default_rng(cur_s)

                net = _FiLMSemanticTextMLP(X_f_tr.shape[1], len(langs), len(regs), hidden=320, dropout=0.30)
                opt = torch.optim.AdamW(net.parameters(), lr=2.2e-3, weight_decay=2.0e-2)
                epochs = 12
                sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

                best_val = float("inf")
                best_state = None
                n_sub = len(tr_idx)

                for _ep in range(epochs):
                    net.train()
                    perm = rng.permutation(n_sub)
                    for st in range(0, n_sub, 1024):
                        b = perm[st : st + 1024]
                        opt.zero_grad()
                        logits = net(
                            torch.from_numpy(X_f_tr[b]),
                            torch.from_numpy(l_tr[tr_idx[b]]),
                            torch.from_numpy(r_tr[tr_idx[b]]),
                        )
                        loss = F.cross_entropy(
                            logits,
                            torch.from_numpy(y_tr[tr_idx[b]]),
                            weight=cw_t,
                            label_smoothing=0.02,
                        )
                        loss.backward()
                        opt.step()
                    sched.step()

                    net.eval()
                    with torch.no_grad():
                        v_logits = net(x_va_t, l_va_t, r_va_t)
                        v_loss = float(F.cross_entropy(v_logits, y_va_t, weight=cw_t).item())
                    if v_loss < best_val:
                        best_val = v_loss
                        best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}

                net.load_state_dict(best_state)
                net.eval()
                with torch.no_grad():
                    va_prob_acc += F.softmax(net(x_va_t, l_va_t, r_va_t), dim=-1).numpy() / n_seeds
                    for en, (_, _, le, re_) in eval_raw.items():
                        # Batched inference to keep peak RAM tiny
                        Xe_arr = eval_X_f[en]
                        p_chunks = []
                        for st in range(0, len(Xe_arr), 4096):
                            pe = F.softmax(
                                net(
                                    torch.from_numpy(Xe_arr[st : st + 4096]),
                                    torch.from_numpy(le[st : st + 4096]),
                                    torch.from_numpy(re_[st : st + 4096]),
                                ),
                                dim=-1,
                            ).numpy()
                            p_chunks.append(pe)
                        ev_prob_acc[en] += np.vstack(p_chunks) / n_seeds

            oof[cname][va_idx] = va_prob_acc
            for en in eval_dfs:
                eval_preds[en][cname] += ev_prob_acc[en] / 5.0

    return oof, eval_preds


# ======================================================================================
# TD2: 3-Level Hierarchical Dense Semantic Softmax LR (Global -> Region -> Language)
# ======================================================================================
class _HierarchicalDenseLinear(nn.Module):
    def __init__(self, d_in: int, n_regs: int, n_langs: int):
        super().__init__()
        self.W_g = nn.Linear(d_in, NUM_CLASSES)
        self.W_r = nn.Parameter(torch.zeros(n_regs, d_in, NUM_CLASSES))
        self.b_r = nn.Parameter(torch.zeros(n_regs, NUM_CLASSES))
        self.W_l = nn.Parameter(torch.zeros(n_langs, d_in, NUM_CLASSES))
        self.b_l = nn.Parameter(torch.zeros(n_langs, NUM_CLASSES))

    def forward(self, x: torch.Tensor, l_id: torch.Tensor, r_id: torch.Tensor) -> torch.Tensor:
        g_log = self.W_g(x)
        r_log = torch.einsum("bd,bdc->bc", x, self.W_r[r_id]) + self.b_r[r_id]
        l_log = torch.einsum("bd,bdc->bc", x, self.W_l[l_id]) + self.b_l[l_id]
        return g_log + r_log + l_log

    def l2_penalty(self) -> torch.Tensor:
        return (
            1.5e-4 * (self.W_g.weight ** 2).sum()
            + 6.0e-4 * (self.W_r ** 2).sum()
            + 1.2e-3 * (self.W_l ** 2).sum()
        )


def run_dense_hierarchical_lr_cv_and_predict(
    train_df: pd.DataFrame,
    tr_dense: dict[str, np.ndarray],
    folds: np.ndarray,
    eval_dfs: dict[str, pd.DataFrame],
    eval_dense: dict[str, dict[str, np.ndarray]],
    langs: list[str],
    regs: list[str],
    seed: int = 42,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Train TD2 (3-level Global -> Region -> Language dense semantic softmax LR) on 5F painting-disjoint CV."""
    torch.set_num_threads(min(6, torch.get_num_threads()))
    l2i = {l: i for i, l in enumerate(langs)}
    r2i = {r: i for i, r in enumerate(regs)}

    X_emb_tr, X_aux_tr = _assemble_dense_matrix(train_df, tr_dense)
    l_tr = train_df["language"].map(l2i).to_numpy(dtype=np.int64)
    r_tr = train_df["region"].map(r2i).to_numpy(dtype=np.int64)
    y_tr = train_df["y"].to_numpy(dtype=np.int64)

    eval_raw = {}
    for en, edf in eval_dfs.items():
        xe, xa = _assemble_dense_matrix(edf, eval_dense[en])
        eval_raw[en] = (
            xe,
            xa,
            edf["language"].map(l2i).to_numpy(dtype=np.int64),
            edf["region"].map(r2i).to_numpy(dtype=np.int64),
        )

    oof = np.zeros((len(train_df), NUM_CLASSES), dtype=np.float32)
    eval_preds = {en: np.zeros((len(edf), NUM_CLASSES), dtype=np.float32) for en, edf in eval_dfs.items()}

    for f in range(5):
        m_tr, m_va = folds != f, folds == f
        tr_idx, va_idx = np.where(m_tr)[0], np.where(m_va)[0]

        sc_aux = StandardScaler().fit(X_aux_tr[tr_idx])
        X_f_tr = np.hstack([X_emb_tr[tr_idx], np.clip(sc_aux.transform(X_aux_tr[tr_idx]), -5.0, 5.0) * 0.14]).astype(np.float32)
        X_f_va = np.hstack([X_emb_tr[va_idx], np.clip(sc_aux.transform(X_aux_tr[va_idx]), -5.0, 5.0) * 0.14]).astype(np.float32)

        torch.manual_seed(seed + 55 + f)
        rng = np.random.default_rng(seed + 55 + f)
        model = _HierarchicalDenseLinear(X_f_tr.shape[1], len(regs), len(langs))
        opt = torch.optim.AdamW(model.parameters(), lr=6.0e-3, weight_decay=0.0)
        epochs = 10
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

        x_va_t = torch.from_numpy(X_f_va)
        l_va_t = torch.from_numpy(l_tr[va_idx])
        r_va_t = torch.from_numpy(r_tr[va_idx])
        y_va_t = torch.from_numpy(y_tr[va_idx])

        best_val = float("inf")
        best_state = None
        n_sub = len(tr_idx)

        for _ep in range(epochs):
            model.train()
            perm = rng.permutation(n_sub)
            for st in range(0, n_sub, 1024):
                b = perm[st : st + 1024]
                opt.zero_grad()
                logits = model(
                    torch.from_numpy(X_f_tr[b]),
                    torch.from_numpy(l_tr[tr_idx[b]]),
                    torch.from_numpy(r_tr[tr_idx[b]]),
                )
                loss = F.cross_entropy(logits, torch.from_numpy(y_tr[tr_idx[b]])) + model.l2_penalty()
                loss.backward()
                opt.step()
            sched.step()

            model.eval()
            with torch.no_grad():
                vl = float(F.cross_entropy(model(x_va_t, l_va_t, r_va_t), y_va_t).item())
            if vl < best_val:
                best_val = vl
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

        model.load_state_dict(best_state)
        model.eval()
        with torch.no_grad():
            oof[va_idx] = F.softmax(model(x_va_t, l_va_t, r_va_t), dim=-1).numpy()
            for en, (xe, xa, le, re_) in eval_raw.items():
                Xe_f = np.hstack([xe, np.clip(sc_aux.transform(xa), -5.0, 5.0) * 0.14]).astype(np.float32)
                p_chunks = []
                for st in range(0, len(Xe_f), 4096):
                    pe = F.softmax(
                        model(
                            torch.from_numpy(Xe_f[st : st + 4096]),
                            torch.from_numpy(le[st : st + 4096]),
                            torch.from_numpy(re_[st : st + 4096]),
                        ),
                        dim=-1,
                    ).numpy()
                    p_chunks.append(pe)
                eval_preds[en] += np.vstack(p_chunks) / 5.0

    return oof, eval_preds


# ======================================================================================
# TD3: Per-Language Joint Sparse TF-IDF + Dense Multilingual Transformer Hyperplanes!
# ======================================================================================
def _fit_predict_hybrid_lang(
    lang: str,
    caps_tr: list[str],
    D_tr: np.ndarray,
    y_tr: np.ndarray,
    caps_va: list[str],
    D_va: np.ndarray,
    seed: int = 42,
) -> dict[str, np.ndarray]:
    """Jointly optimize convex L2 LinearSVC & Liblinear LR on [TF-IDF word+char, scaled Dense Transformer]."""
    vecs = _build_lang_vectorizer(lang)
    S_tr = _fit_transform_vecs(vecs, caps_tr)
    S_va = _transform_vecs(vecs, caps_va)

    X_tr = hstack([S_tr, csr_matrix(D_tr)], format="csr")
    X_va = hstack([S_va, csr_matrix(D_va)], format="csr")
    n_va = len(caps_va)

    def _expand(proba_sub: np.ndarray, classes: np.ndarray) -> np.ndarray:
        out = np.full((n_va, NUM_CLASSES), 1e-6, dtype=np.float32)
        out[:, classes] = proba_sub.astype(np.float32)
        out /= out.sum(axis=1, keepdims=True)
        return out

    svc_std = LinearSVC(C=0.45, dual=True, max_iter=2500, random_state=seed).fit(X_tr, y_tr)
    sc_s = svc_std.decision_function(X_va)
    if sc_s.ndim == 1:
        sc_s = np.column_stack([-sc_s, sc_s])
    p_svc_std = _expand(softmax(sc_s * 2.1, axis=1), svc_std.classes_)

    svc_bal = LinearSVC(C=0.30, class_weight="balanced", dual=True, max_iter=2500, random_state=seed).fit(X_tr, y_tr)
    sc_b = svc_bal.decision_function(X_va)
    if sc_b.ndim == 1:
        sc_b = np.column_stack([-sc_b, sc_b])
    p_svc_bal = _expand(softmax(sc_b * 1.75, axis=1), svc_bal.classes_)

    lr_std = OneVsRestClassifier(LogisticRegression(C=3.0, solver="liblinear", max_iter=300, random_state=seed)).fit(X_tr, y_tr)
    p_lr_std = _expand(lr_std.predict_proba(X_va), lr_std.classes_)

    lr_bal = OneVsRestClassifier(
        LogisticRegression(C=1.8, solver="liblinear", class_weight="balanced", max_iter=300, random_state=seed)
    ).fit(X_tr, y_tr)
    p_lr_bal = _expand(lr_bal.predict_proba(X_va), lr_bal.classes_)

    return {
        "hybrid_svc_std": p_svc_std,
        "hybrid_svc_bal": p_svc_bal,
        "hybrid_lr_std": p_lr_std,
        "hybrid_lr_bal": p_lr_bal,
    }


def run_per_language_hybrid_sparse_dense_cv_and_predict(
    train_df: pd.DataFrame,
    tr_dense: dict[str, np.ndarray],
    folds: np.ndarray,
    eval_dfs: dict[str, pd.DataFrame],
    eval_dense: dict[str, dict[str, np.ndarray]],
    n_jobs: int = 6,
    seed: int = 42,
) -> tuple[dict[str, np.ndarray], dict[str, dict[str, np.ndarray]]]:
    """Run TD3 per-language joint Sparse TF-IDF + Dense Transformer classifiers across 5 painting-disjoint folds."""
    keys = ["hybrid_svc_std", "hybrid_svc_bal", "hybrid_lr_std", "hybrid_lr_bal"]
    X_emb_tr, X_aux_tr = _assemble_dense_matrix(train_df, tr_dense)
    eval_emb_aux = {en: _assemble_dense_matrix(edf, eval_dense[en]) for en, edf in eval_dfs.items()}

    oof = {k: np.zeros((len(train_df), NUM_CLASSES), dtype=np.float32) for k in keys}
    preds_eval = {
        en: {k: np.zeros((len(edf), NUM_CLASSES), dtype=np.float32) for k in keys}
        for en, edf in eval_dfs.items()
    }

    def _process_lang(lang: str):
        g_tr = train_df[train_df["language"] == lang]
        tr_idx = g_tr.index.to_numpy()
        tr_caps = g_tr["caption"].tolist()
        tr_y = g_tr["y"].to_numpy()
        tr_f = folds[tr_idx]

        emb_l = X_emb_tr[tr_idx]
        aux_l = X_aux_tr[tr_idx]

        lang_oof = {k: np.zeros((len(tr_idx), NUM_CLASSES), dtype=np.float32) for k in keys}
        for f in range(5):
            m_tr, m_va = tr_f != f, tr_f == f
            if m_va.sum() == 0:
                continue
            sc = StandardScaler().fit(aux_l[m_tr])
            D_ftr = np.hstack([emb_l[m_tr] * 0.90, np.clip(sc.transform(aux_l[m_tr]), -4.0, 4.0) * 0.10]).astype(np.float32)
            D_fva = np.hstack([emb_l[m_va] * 0.90, np.clip(sc.transform(aux_l[m_va]), -4.0, 4.0) * 0.10]).astype(np.float32)
            out_f = _fit_predict_hybrid_lang(
                lang,
                [tr_caps[i] for i in np.where(m_tr)[0]],
                D_ftr,
                tr_y[m_tr],
                [tr_caps[i] for i in np.where(m_va)[0]],
                D_fva,
                seed=seed + f,
            )
            for k in keys:
                lang_oof[k][m_va] = out_f[k]

        # Full fit once on 100% of train for this language -> predict all eval DataFrames deterministically
        sc_all = StandardScaler().fit(aux_l)
        D_all_tr = np.hstack([emb_l * 0.90, np.clip(sc_all.transform(aux_l), -4.0, 4.0) * 0.10]).astype(np.float32)

        concat_caps: list[str] = []
        concat_D: list[np.ndarray] = []
        offsets: list[tuple[str, np.ndarray, int, int]] = []
        cur = 0
        for en, edf in eval_dfs.items():
            e_idx = edf.index[edf["language"] == lang].to_numpy()
            if len(e_idx) > 0:
                concat_caps.extend(edf.loc[e_idx, "caption"].tolist())
                ee, ea = eval_emb_aux[en]
                De = np.hstack([ee[e_idx] * 0.90, np.clip(sc_all.transform(ea[e_idx]), -4.0, 4.0) * 0.10]).astype(np.float32)
                concat_D.append(De)
                offsets.append((en, e_idx, cur, cur + len(e_idx)))
                cur += len(e_idx)

        eval_out_map: dict[str, tuple[np.ndarray, dict[str, np.ndarray]]] = {}
        if concat_caps:
            out_all = _fit_predict_hybrid_lang(
                lang, tr_caps, D_all_tr, tr_y, concat_caps, np.vstack(concat_D), seed=seed
            )
            for en, e_idx, s0, s1 in offsets:
                eval_out_map[en] = (e_idx, {k: out_all[k][s0:s1] for k in keys})

        return tr_idx, lang_oof, eval_out_map

    langs = sorted(train_df["language"].unique().tolist())
    results = Parallel(n_jobs=n_jobs)(delayed(_process_lang)(lang) for lang in langs)
    for tr_idx, lang_oof, eval_out_map in results:
        for k in keys:
            oof[k][tr_idx] = lang_oof[k]
        for en, (e_idx, sub_d) in eval_out_map.items():
            for k in keys:
                preds_eval[en][k][e_idx] = sub_d[k]

    return oof, preds_eval


# ======================================================================================
# TD4: Residual Multi-Class CatBoost Text Meta-Stacker (Strictly Text-Only!)
# ======================================================================================
def fit_residual_text_catboost_cv(
    X_tr: np.ndarray,
    p_anchor_tr: np.ndarray,
    y_tr: np.ndarray,
    folds: np.ndarray,
    eval_inputs: dict[str, tuple[np.ndarray, np.ndarray]],
    seed: int = 42,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Train oblivious-tree Residual Multi-Class CatBoost anchored at log(p_anchor_text)."""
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
            l2_leaf_reg=16.0,
            random_strength=1.2,
            rsm=0.65,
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
