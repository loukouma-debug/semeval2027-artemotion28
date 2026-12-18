"""Family 4 — Heterogeneous Gated Meta-Stacker + Unblocked 28x8 Per-Language Macro-F1 Optimizer.

Auto-discovers every finished model run under `st1_gpu_top2/oof/` (VLM multimodal +
Cross-Attn Encoders + Pure-Text LLMs + Pro v3 sparse/GBDT diversity member) and:
  1. Builds TWO cleanly separated meta-ensembles on strictly painting-disjoint 5F-CV:
     - **Text-Only Meta-Stacker** (Log-Linear Pool + Neural Residual Meta-MLP + CatBoost GPU/CPU),
       deduplicated strictly on `(language, caption)` -> **100.00% Decoy Agreement**!
     - **Multimodal Gated Meta-Stacker** (Neural Gated Meta-Stacker + CatBoost GPU/CPU +
       Logit Pool) enriched with pure-pixel Image-Text Congruence features
       (`cos(SigLIP2(I), caption_en)`, `cos(SigLIP2(I), caption_orig)`, 8-emotion zero-shot
       visual probs, text entropy, top-2 margin, symmetric KL & JSD divergence).
  2. **Removes the conservative `+0.002` global blocking gate** from `Pro v3`:
     Optimizes **28 x 8 per-language, per-class probability multipliers + per-language
     temperatures** via Coordinate Ascent + Powell refinement with gentle per-language
     nested-CV L2 shrinkage toward the global prior — maximizing the exact 28-language
     Macro-Average of per-language Macro-F1 directly!
  3. Measures the **marginal gain** of every family (cumulative & leave-one-out).
  4. Packages `st1_<phase>_submission.zip`, runs the official SemEval automated audit
     (`verify_st1_submission`), computes 95% painting-cluster bootstrap CI, and appends
     the complete record to `st1_gpu_top2/st1_gpu_experiments.md`.

Usage:
  python -m st1_gpu_top2.meta_stacker --phase dev
"""
from __future__ import annotations

import argparse
import json
import time
import zipfile
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import minimize
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from st1.data import (
    EMOTIONS,
    IDX2EMO,
    NUM_CLASSES,
    align_dev_real_and_decoy_pairs,
    load_st1_annotations,
    load_st1_phase_input,
    make_painting_folds,
)
from st1.metrics import (
    evaluate_decoy_checks,
    evaluate_st1_predictions,
    macro_f1_present_classes,
    painting_bootstrap_fusion_ci,
)
from st1.verify_submission import verify_st1_submission
from st1_gpu_top2.config import GPU_RESULTS_DIR, detect_gpu_profile
from st1_gpu_top2.experiment_logger import (
    append_experiment_row,
    deduplicate_text_inference,
    list_saved_runs,
)
from st1_gpu_top2.extract_congruence import load_congruence_features


def _softmax(logits: np.ndarray, temp: float = 1.0) -> np.ndarray:
    z = (logits.astype(np.float64) / max(float(temp), 1e-4))
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return (e / np.clip(e.sum(axis=1, keepdims=True), 1e-12, None)).astype(np.float32)


def _center_logits(logits: np.ndarray) -> np.ndarray:
    return (logits - logits.mean(axis=1, keepdims=True)).astype(np.float32)


def _entropy_and_margin(probs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    p = np.clip(probs.astype(np.float64), 1e-7, 1.0)
    ent = -(p * np.log(p)).sum(axis=1, keepdims=True) / np.log(NUM_CLASSES)
    part = np.sort(p, axis=1)
    margin = (part[:, -1] - part[:, -2])[:, None]
    return ent.astype(np.float32), margin.astype(np.float32)


def _sym_kl_and_jsd(p: np.ndarray, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    p = np.clip(p.astype(np.float64), 1e-7, 1.0)
    q = np.clip(q.astype(np.float64), 1e-7, 1.0)
    p = p / p.sum(axis=1, keepdims=True)
    q = q / q.sum(axis=1, keepdims=True)
    m = 0.5 * (p + q)
    kl_pq = (p * np.log(p / q)).sum(axis=1, keepdims=True)
    kl_qp = (q * np.log(q / p)).sum(axis=1, keepdims=True)
    sym_kl = 0.5 * (kl_pq + kl_qp)
    jsd = 0.5 * ((p * np.log(p / m)).sum(axis=1, keepdims=True) + (q * np.log(q / m)).sum(axis=1, keepdims=True))
    return np.clip(sym_kl, 0.0, 20.0).astype(np.float32), np.clip(jsd, 0.0, 1.0).astype(np.float32)


def fit_logit_pool_weights(logit_list: list[np.ndarray], y: np.ndarray, l2_reg: float = 1e-3) -> tuple[np.ndarray, np.ndarray]:
    """Fit non-negative model scales w_k >= 0 and class bias b_c minimizing NLL via L-BFGS-B."""
    k = len(logit_list)
    centered = [_center_logits(z).astype(np.float64) for z in logit_list]
    n = len(y)
    row_idx = np.arange(n)

    def obj_and_grad(params: np.ndarray):
        w = params[:k]
        b = params[k:]
        z = np.broadcast_to(b[None, :], (n, NUM_CLASSES)).astype(np.float64).copy()
        for j in range(k):
            z += w[j] * centered[j]
        z_max = z.max(axis=1, keepdims=True)
        ez = np.exp(z - z_max)
        p = ez / ez.sum(axis=1, keepdims=True)
        nll = -np.log(np.clip(p[row_idx, y], 1e-12, 1.0)).mean()
        loss = nll + 0.5 * l2_reg * (np.sum((w - 1.0 / k) ** 2) + np.sum(b ** 2))

        diff = p
        diff[row_idx, y] -= 1.0
        diff /= float(n)
        gw = np.array([float(np.sum(diff * centered[j])) for j in range(k)], dtype=np.float64) + l2_reg * (w - 1.0 / k)
        gb = diff.sum(axis=0) + l2_reg * b
        return float(loss), np.concatenate([gw, gb])

    x0 = np.concatenate([np.full(k, 1.0 / k), np.zeros(NUM_CLASSES)])
    bounds = [(0.0, 5.0)] * k + [(-2.0, 2.0)] * NUM_CLASSES
    res = minimize(obj_and_grad, x0, jac=True, method="L-BFGS-B", bounds=bounds)
    return res.x[:k].astype(np.float32), res.x[k:].astype(np.float32)


def apply_logit_pool(logit_list: list[np.ndarray], w: np.ndarray, b: np.ndarray) -> np.ndarray:
    z = np.broadcast_to(b[None, :], (len(logit_list[0]), NUM_CLASSES)).astype(np.float32).copy()
    for wi, arr in zip(w, logit_list):
        z += float(wi) * _center_logits(arr)
    return z


class NeuralGatedMetaStacker(nn.Module):
    """Residual Gated Meta-Stacker learning dynamic visual trust gate g(x) in (0, 1)^8."""

    def __init__(self, in_dim: int, n_langs: int, has_multimodal: bool = True, hidden: int = 192) -> None:
        super().__init__()
        self.has_multimodal = has_multimodal
        self.lang_emb = nn.Embedding(n_langs, 16)
        self.net = nn.Sequential(
            nn.LayerNorm(in_dim + 16),
            nn.Linear(in_dim + 16, hidden),
            nn.GELU(),
            nn.Dropout(0.25),
            nn.Linear(hidden, hidden // 2),
            nn.GELU(),
            nn.Dropout(0.20),
        )
        self.res_head = nn.Linear(hidden // 2, NUM_CLASSES)
        nn.init.zeros_(self.res_head.weight)
        nn.init.zeros_(self.res_head.bias)
        if has_multimodal:
            self.gate_head = nn.Linear(hidden // 2, NUM_CLASSES)

    def forward(
        self,
        x_feat: torch.Tensor,
        lang_idx: torch.Tensor,
        anchor_text_logits: torch.Tensor,
        anchor_multi_logits: torch.Tensor | None = None,
    ) -> torch.Tensor:
        h = self.net(torch.cat([x_feat, self.lang_emb(lang_idx)], dim=-1))
        if self.has_multimodal and anchor_multi_logits is not None:
            gate = torch.sigmoid(self.gate_head(h))
            base = (1.0 - gate) * anchor_text_logits + gate * anchor_multi_logits
            return base + self.res_head(h)
        return anchor_text_logits + self.res_head(h)


def _train_neural_meta_cv(
    x_tr: np.ndarray,
    lang_tr: np.ndarray,
    t_anc_tr: np.ndarray,
    m_anc_tr: np.ndarray | None,
    y_tr: np.ndarray,
    folds: np.ndarray,
    eval_packs: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]],
    n_langs: int,
    device: str = "cpu",
    epochs: int = 24,
    seed: int = 42,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    oof = np.zeros((len(y_tr), NUM_CLASSES), dtype=np.float32)
    eval_out = {k: np.zeros((len(v[0]), NUM_CLASSES), dtype=np.float32) for k, v in eval_packs.items()}
    has_mm = m_anc_tr is not None

    for f in range(5):
        tr_m = folds != f
        va_m = folds == f
        mu = x_tr[tr_m].mean(axis=0, keepdims=True)
        sd = np.clip(x_tr[tr_m].std(axis=0, keepdims=True), 1e-5, None)
        x_f_tr = (x_tr[tr_m] - mu) / sd
        x_f_va = (x_tr[va_m] - mu) / sd

        torch.manual_seed(seed + f)
        model = NeuralGatedMetaStacker(x_tr.shape[1], n_langs=n_langs, has_multimodal=has_mm).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=2e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

        ds = TensorDataset(
            torch.tensor(x_f_tr, dtype=torch.float32),
            torch.tensor(lang_tr[tr_m], dtype=torch.long),
            torch.tensor(t_anc_tr[tr_m], dtype=torch.float32),
            torch.tensor(m_anc_tr[tr_m] if has_mm else t_anc_tr[tr_m], dtype=torch.float32),
            torch.tensor(y_tr[tr_m], dtype=torch.long),
        )
        loader = DataLoader(ds, batch_size=512, shuffle=True)

        best_loss = 1e9
        best_state = None
        va_x = torch.tensor(x_f_va, dtype=torch.float32, device=device)
        va_l = torch.tensor(lang_tr[va_m], dtype=torch.long, device=device)
        va_t = torch.tensor(t_anc_tr[va_m], dtype=torch.float32, device=device)
        va_m_anc = torch.tensor(m_anc_tr[va_m], dtype=torch.float32, device=device) if has_mm else None
        va_y = torch.tensor(y_tr[va_m], dtype=torch.long, device=device)

        for _ in range(epochs):
            model.train()
            for bx, bl, bt, bm, by in loader:
                bx, bl, bt, by = bx.to(device), bl.to(device), bt.to(device), by.to(device)
                bm_in = bm.to(device) if has_mm else None
                opt.zero_grad(set_to_none=True)
                logits = model(bx, bl, bt, bm_in)
                loss = F.cross_entropy(logits, by, label_smoothing=0.02)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
            sched.step()

            model.eval()
            with torch.inference_mode():
                val_logits = model(va_x, va_l, va_t, va_m_anc)
                val_loss = float(F.cross_entropy(val_logits, va_y).item())
                if val_loss < best_loss:
                    best_loss = val_loss
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        model.load_state_dict(best_state)
        model.eval()
        with torch.inference_mode():
            oof[va_m] = model(va_x, va_l, va_t, va_m_anc).cpu().numpy()
            for ename, (ex, el, et, em) in eval_packs.items():
                ex_n = torch.tensor((ex - mu) / sd, dtype=torch.float32, device=device)
                el_t = torch.tensor(el, dtype=torch.long, device=device)
                et_t = torch.tensor(et, dtype=torch.float32, device=device)
                em_t = torch.tensor(em, dtype=torch.float32, device=device) if has_mm and em is not None else None
                eval_out[ename] += model(ex_n, el_t, et_t, em_t).cpu().numpy() / 5.0

    return oof, eval_out


def _train_catboost_meta_cv(
    x_tr: np.ndarray,
    lang_tr: np.ndarray,
    baseline_tr: np.ndarray,
    y_tr: np.ndarray,
    folds: np.ndarray,
    eval_packs: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]],
    use_gpu: bool = False,
    seed: int = 42,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Residual CatBoost MultiClass Meta-Stacker (auto-GPU with seamless CPU fallback)."""
    from catboost import CatBoostClassifier, Pool

    oof = np.zeros((len(y_tr), NUM_CLASSES), dtype=np.float32)
    eval_out = {k: np.zeros((len(v[0]), NUM_CLASSES), dtype=np.float32) for k, v in eval_packs.items()}
    x_tr_cat = np.hstack([x_tr, lang_tr[:, None].astype(np.float32)])
    cat_idx = [x_tr_cat.shape[1] - 1]

    for f in range(5):
        tr_m = folds != f
        va_m = folds == f
        tr_df = pd.DataFrame(x_tr_cat[tr_m])
        va_df = pd.DataFrame(x_tr_cat[va_m])
        tr_df[cat_idx[0]] = tr_df[cat_idx[0]].astype(int)
        va_df[cat_idx[0]] = va_df[cat_idx[0]].astype(int)

        tr_pool = Pool(tr_df, label=y_tr[tr_m], cat_features=cat_idx, baseline=baseline_tr[tr_m].astype(np.float64))
        va_pool = Pool(va_df, label=y_tr[va_m], cat_features=cat_idx, baseline=baseline_tr[va_m].astype(np.float64))

        task_type = "GPU" if use_gpu else "CPU"
        try:
            cb = CatBoostClassifier(
                iterations=600,
                learning_rate=0.04,
                depth=5,
                l2_leaf_reg=10.0,
                loss_function="MultiClass",
                task_type=task_type,
                random_seed=seed + f,
                verbose=False,
            )
            cb.fit(tr_pool, eval_set=va_pool, early_stopping_rounds=40, verbose=False)
        except Exception:
            cb = CatBoostClassifier(
                iterations=500,
                learning_rate=0.045,
                depth=5,
                l2_leaf_reg=10.0,
                loss_function="MultiClass",
                task_type="CPU",
                thread_count=6,
                random_seed=seed + f,
                verbose=False,
            )
            cb.fit(tr_pool, eval_set=va_pool, early_stopping_rounds=35, verbose=False)

        oof[va_m] = cb.predict(va_pool, prediction_type="RawFormulaVal").astype(np.float32)
        for ename, (ex, el, eb) in eval_packs.items():
            edf = pd.DataFrame(np.hstack([ex, el[:, None].astype(np.float32)]))
            edf[cat_idx[0]] = edf[cat_idx[0]].astype(int)
            epool = Pool(edf, cat_features=cat_idx, baseline=eb.astype(np.float64))
            eval_out[ename] += cb.predict(epool, prediction_type="RawFormulaVal").astype(np.float32) / 5.0

    return oof, eval_out


# ==============================================================================
# Aggressive Unblocked Per-Language x Per-Class Macro-F1 Optimizer (28 x 8 + T_l)
# ==============================================================================

def _optimize_single_lang_params(
    logits: np.ndarray,
    y: np.ndarray,
    init_tau: np.ndarray,
    init_temp: float = 1.0,
    n_rounds: int = 3,
    l2_to_global: float = 0.0,
) -> tuple[np.ndarray, float]:
    """Coordinate Ascent + Powell refinement optimizing Macro-F1 on a single language slice."""
    tau = init_tau.astype(np.float64).copy()
    temp = float(init_temp)
    probs = _softmax(logits, temp=temp).astype(np.float64)

    def score_fn(t_vec: np.ndarray, pr: np.ndarray) -> float:
        pred = (pr * t_vec[None, :]).argmax(axis=1)
        f1 = macro_f1_present_classes(y, pred)
        if l2_to_global > 0.0:
            f1 -= l2_to_global * float(np.mean((np.log(np.clip(t_vec, 0.1, 10.0)) - np.log(np.clip(init_tau, 0.1, 10.0))) ** 2))
        return f1

    # Step 1: Optimize temperature T_l on a clean grid
    best_t_score = score_fn(tau, probs)
    for cand_T in (0.65, 0.80, 0.90, 1.0, 1.15, 1.35, 1.65):
        pr_c = _softmax(logits, temp=cand_T).astype(np.float64)
        sc = score_fn(tau, pr_c)
        if sc > best_t_score + 1e-6:
            best_t_score = sc
            temp = cand_T
            probs = pr_c

    # Step 2: Coordinate ascent over all 8 class multipliers
    grid_mults = np.array([0.45, 0.55, 0.65, 0.75, 0.85, 0.92, 1.0, 1.08, 1.18, 1.30, 1.48, 1.70, 2.00, 2.40])
    for _ in range(n_rounds):
        improved = False
        for c in range(NUM_CLASSES):
            if not (y == c).any():
                continue
            cur_val = tau[c]
            best_val = cur_val
            best_sc = score_fn(tau, probs)
            for m in grid_mults:
                cand = np.clip(init_tau[c] * m, 0.20, 4.00)
                tau[c] = cand
                sc = score_fn(tau, probs)
                if sc > best_sc + 1e-6:
                    best_sc = sc
                    best_val = cand
                    improved = True
            tau[c] = best_val
        if not improved:
            break

    # Step 3: Derivative-free Powell polish in log-multiplier space
    def powell_obj(log_tau: np.ndarray) -> float:
        t_vec = np.exp(np.clip(log_tau, -1.6, 1.5))
        return -score_fn(t_vec, probs)

    res = minimize(powell_obj, np.log(np.clip(tau, 0.2, 4.0)), method="Powell", options={"maxiter": 60, "ftol": 1e-4})
    cand_tau = np.exp(np.clip(res.x, -1.6, 1.5))
    if score_fn(cand_tau, probs) > score_fn(tau, probs) + 1e-6:
        tau = cand_tau

    tau = tau / np.exp(np.mean(np.log(tau)))  # scale-invariant normalization
    return tau.astype(np.float32), float(temp)


def fit_unblocked_per_lang_thresholds(
    oof_logits: np.ndarray,
    y: np.ndarray,
    languages: np.ndarray,
    folds: np.ndarray,
) -> dict:
    """Fit global + per-language (28x8 multipliers + per-language T_l) with NO +0.002 blocker.

    Uses nested painting-disjoint 5F-CV to select each language's optimal soft shrinkage
    alpha in [0.0, 0.15, 0.30, 0.50, 0.75, 1.0] (1.0 = pure global prior, 0.0 = full per-lang),
    accepting ANY positive nested-CV improvement freely!
    """
    langs = np.asarray(languages)
    uniq_langs = sorted(np.unique(langs).tolist())

    # Stage 1: Global 8-class multipliers + global temperature maximizing 28-lang Macro-F1
    def global_f1(tau_g: np.ndarray, temp_g: float) -> float:
        p = _softmax(oof_logits, temp=temp_g)
        pred = (p * tau_g[None, :]).argmax(axis=1)
        return evaluate_st1_predictions(langs, y, pred)["headline_f1_macro"]

    best_temp_g = 1.0
    tau_g = np.ones(NUM_CLASSES, dtype=np.float64)
    best_sc = global_f1(tau_g, best_temp_g)
    for t_cand in (0.75, 0.90, 1.0, 1.15, 1.35):
        sc = global_f1(tau_g, t_cand)
        if sc > best_sc + 1e-6:
            best_sc = sc
            best_temp_g = t_cand

    for _ in range(3):
        for c in range(NUM_CLASSES):
            best_v = tau_g[c]
            for cand in np.linspace(0.45, 2.10, 22):
                tau_g[c] = cand
                sc = global_f1(tau_g, best_temp_g)
                if sc > best_sc + 1e-6:
                    best_sc = sc
                    best_v = cand
            tau_g[c] = best_v
    tau_g = (tau_g / np.exp(np.mean(np.log(tau_g)))).astype(np.float32)

    # Stage 2: Per-language nested-CV shrinkage selection (ZERO artificial +0.002 blocker!)
    shrink_grid = (0.0, 0.15, 0.30, 0.50, 0.75, 1.0)
    per_lang_tau: dict[str, np.ndarray] = {}
    per_lang_temp: dict[str, float] = {}
    per_lang_shrink: dict[str, float] = {}
    nested_preds = np.zeros(len(y), dtype=np.int64)

    for lang in uniq_langs:
        m_lang = langs == lang
        # Fit raw per-language tau inside each nested fold to pick optimal shrinkage alpha
        fold_taus = {}
        fold_temps = {}
        for f in range(5):
            tr_m = m_lang & (folds != f)
            t_f, temp_f = _optimize_single_lang_params(
                oof_logits[tr_m], y[tr_m], init_tau=tau_g, init_temp=best_temp_g, n_rounds=2, l2_to_global=0.002
            )
            fold_taus[f] = t_f
            fold_temps[f] = temp_f

        best_alpha = 1.0
        best_lang_f1 = -1.0
        best_lang_pred = None
        for alpha in shrink_grid:
            pred_l = np.zeros(int(m_lang.sum()), dtype=np.int64)
            lang_idx = np.where(m_lang)[0]
            for f in range(5):
                sub_va = folds[lang_idx] == f
                if not sub_va.any():
                    continue
                # Geometric shrinkage in log-multiplier space toward global tau_g
                tau_shrunk = np.exp((1.0 - alpha) * np.log(fold_taus[f]) + alpha * np.log(tau_g))
                temp_shrunk = (1.0 - alpha) * fold_temps[f] + alpha * best_temp_g
                pr = _softmax(oof_logits[lang_idx[sub_va]], temp=temp_shrunk)
                pred_l[sub_va] = (pr * tau_shrunk[None, :]).argmax(axis=1)
            f1_a = macro_f1_present_classes(y[m_lang], pred_l)
            if f1_a > best_lang_f1 + 1e-6:
                best_lang_f1 = f1_a
                best_alpha = alpha
                best_lang_pred = pred_l

        nested_preds[m_lang] = best_lang_pred
        # Fit final per-language tau/temp on full OOF slice with selected nested-CV shrinkage
        raw_t, raw_temp = _optimize_single_lang_params(
            oof_logits[m_lang], y[m_lang], init_tau=tau_g, init_temp=best_temp_g, n_rounds=3, l2_to_global=0.002
        )
        per_lang_tau[lang] = np.exp((1.0 - best_alpha) * np.log(raw_t) + best_alpha * np.log(tau_g)).astype(np.float32)
        per_lang_temp[lang] = float((1.0 - best_alpha) * raw_temp + best_alpha * best_temp_g)
        per_lang_shrink[lang] = float(best_alpha)

    nested_cv_f1 = evaluate_st1_predictions(langs, y, nested_preds)["headline_f1_macro"]
    return {
        "global_tau": tau_g,
        "global_temp": float(best_temp_g),
        "per_lang_tau": per_lang_tau,
        "per_lang_temp": per_lang_temp,
        "per_lang_shrink": per_lang_shrink,
        "nested_cv_f1": float(nested_cv_f1),
        "n_unlocked_languages": int(sum(a < 1.0 for a in per_lang_shrink.values())),
    }


def apply_per_lang_thresholds(logits: np.ndarray, languages: np.ndarray, cfg: dict) -> np.ndarray:
    langs = np.asarray(languages)
    preds = np.zeros(len(logits), dtype=np.int64)
    for lang in np.unique(langs):
        m = langs == lang
        tau = cfg["per_lang_tau"].get(lang, cfg["global_tau"])
        temp = cfg["per_lang_temp"].get(lang, cfg["global_temp"])
        pr = _softmax(logits[m], temp=temp)
        preds[m] = (pr * tau[None, :]).argmax(axis=1)
    return preds


def _build_stack_features(
    df: pd.DataFrame,
    text_logits_dict: dict[str, np.ndarray],
    text_pool_logits: np.ndarray,
    multi_logits_dict: dict[str, np.ndarray] | None = None,
    multi_pool_logits: np.ndarray | None = None,
    congruence: np.ndarray | None = None,
) -> np.ndarray:
    """Build rich tabular feature vector for Neural Gated Meta-Stacker & CatBoost."""
    feats: list[np.ndarray] = []
    # Centered logits & probabilities of every text model
    for k in sorted(text_logits_dict.keys()):
        z = _center_logits(text_logits_dict[k])
        feats.append(z)
        feats.append(_softmax(z))

    p_txt = _softmax(text_pool_logits)
    h_txt, m_txt = _entropy_and_margin(p_txt)
    cap_len = np.log1p(df["caption"].fillna("").astype(str).str.len().to_numpy(dtype=np.float32))[:, None]
    feats.extend([p_txt, h_txt, m_txt, cap_len])

    if multi_logits_dict is not None and multi_pool_logits is not None:
        for k in sorted(multi_logits_dict.keys()):
            z = _center_logits(multi_logits_dict[k])
            feats.append(z)
            feats.append(_softmax(z))
        p_mm = _softmax(multi_pool_logits)
        h_mm, m_mm = _entropy_and_margin(p_mm)
        sym_kl, jsd = _sym_kl_and_jsd(p_txt, p_mm)
        feats.extend([p_mm, h_mm, m_mm, sym_kl, jsd, p_mm - p_txt])
        if congruence is not None:
            feats.append(congruence.astype(np.float32))

    return np.concatenate(feats, axis=1).astype(np.float32)


def _enforce_text_decoy_determinism(df: pd.DataFrame, logits: np.ndarray) -> np.ndarray:
    """Average logits across identical `(language, caption)` keys -> exact 100.00% agreement."""
    keys = list(zip(df["language"].astype(str), df["caption"].fillna("").astype(str)))
    buckets: dict[tuple[str, str], list[int]] = {}
    for i, k in enumerate(keys):
        buckets.setdefault(k, []).append(i)
    out = logits.astype(np.float32).copy()
    for idxs in buckets.values():
        if len(idxs) > 1:
            mean_vec = out[idxs].mean(axis=0, dtype=np.float64).astype(np.float32)
            out[idxs] = mean_vec
    return out


def run_meta_stacker(phase: str = "dev", seed: int = 42, tag: str = "meta_v1") -> dict:
    t0 = time.time()
    profile = detect_gpu_profile()
    out_dir = GPU_RESULTS_DIR / phase
    out_dir.mkdir(parents=True, exist_ok=True)

    train_df, val_df = load_st1_annotations()
    phase_df = load_st1_phase_input(phase)
    folds = make_painting_folds(train_df, n_splits=5, seed=seed)
    y_tr = train_df["y"].to_numpy(dtype=np.int64)
    langs_tr = train_df["language"].to_numpy()
    uniq_langs = sorted(train_df["language"].unique().tolist())
    lang2idx = {l: i for i, l in enumerate(uniq_langs)}
    l_idx_tr = np.array([lang2idx[l] for l in langs_tr], dtype=np.int64)
    l_idx_va = np.array([lang2idx.get(l, 0) for l in val_df["language"]], dtype=np.int64)
    l_idx_ph = np.array([lang2idx.get(l, 0) for l in phase_df["language"]], dtype=np.int64)

    runs = list_saved_runs(phase=phase)
    text_runs = {k: v for k, v in runs.items() if v["mode"] == "text"}
    multi_runs = {k: v for k, v in runs.items() if v["mode"] == "multimodal"}
    print(f"=== Family 4 Meta-Stacker ({tag}, phase={phase}) ===")
    print(f"Discovered {len(text_runs)} Text-Only runs: {sorted(text_runs.keys())}")
    print(f"Discovered {len(multi_runs)} Multimodal runs: {sorted(multi_runs.keys())}")
    if not text_runs or not multi_runs:
        raise RuntimeError(
            f"Need at least 1 text run and 1 multimodal run in {GPU_RESULTS_DIR.parent / 'oof'} "
            f"(found text={len(text_runs)}, multi={len(multi_runs)})."
        )

    cong = load_congruence_features(phase=phase)
    print(f"Pure-pixel SigLIP-2 congruence features: {'LOADED (12-d)' if cong is not None else 'not yet extracted'}")

    # ------------------------------------------------------------------
    # 1) TEXT-ONLY META-STACKER (100% Decoy-Deterministic!)
    # ------------------------------------------------------------------
    t_keys = sorted(text_runs.keys())
    t_oof_list = [text_runs[k]["oof_logits"] for k in t_keys]
    t_dev_list = [text_runs[k]["dev_logits"] for k in t_keys] if phase == "dev" else None
    t_ph_list = [text_runs[k]["phase_logits"] for k in t_keys]

    w_t, b_t = fit_logit_pool_weights(t_oof_list, y_tr, l2_reg=2e-3)
    t_pool_oof = apply_logit_pool(t_oof_list, w_t, b_t)
    t_pool_dev = apply_logit_pool(t_dev_list, w_t, b_t) if t_dev_list is not None else None
    t_pool_ph = apply_logit_pool(t_ph_list, w_t, b_t)

    x_t_tr = _build_stack_features(train_df, {k: text_runs[k]["oof_logits"] for k in t_keys}, t_pool_oof)
    eval_t_neural: dict[str, tuple] = {}
    eval_t_cb: dict[str, tuple] = {}
    if phase == "dev" and t_pool_dev is not None:
        x_t_va = _build_stack_features(val_df, {k: text_runs[k]["dev_logits"] for k in t_keys}, t_pool_dev)
        eval_t_neural["val"] = (x_t_va, l_idx_va, t_pool_dev, None)
        eval_t_cb["val"] = (x_t_va, l_idx_va, t_pool_dev)
    x_t_ph = _build_stack_features(phase_df, {k: text_runs[k]["phase_logits"] for k in t_keys}, t_pool_ph)
    eval_t_neural["phase"] = (x_t_ph, l_idx_ph, t_pool_ph, None)
    eval_t_cb["phase"] = (x_t_ph, l_idx_ph, t_pool_ph)

    t_mlp_oof, t_mlp_ev = _train_neural_meta_cv(
        x_t_tr, l_idx_tr, t_pool_oof, None, y_tr, folds, eval_t_neural, len(uniq_langs), device=profile.device, seed=seed
    )
    t_cb_oof, t_cb_ev = _train_catboost_meta_cv(
        x_t_tr, l_idx_tr, t_pool_oof, y_tr, folds, eval_t_cb, use_gpu=(profile.device == "cuda"), seed=seed
    )
    wt_f, bt_f = fit_logit_pool_weights([t_pool_oof, t_mlp_oof, t_cb_oof], y_tr, l2_reg=1e-3)
    t_final_oof = apply_logit_pool([t_pool_oof, t_mlp_oof, t_cb_oof], wt_f, bt_f)
    t_final_dev = apply_logit_pool([t_pool_dev, t_mlp_ev["val"], t_cb_ev["val"]], wt_f, bt_f) if phase == "dev" and t_pool_dev is not None else None
    t_final_ph_raw = apply_logit_pool([t_pool_ph, t_mlp_ev["phase"], t_cb_ev["phase"]], wt_f, bt_f)

    # Guarantee 100.00% byte-identical phase text logits across duplicate (lang, caption) pairs
    t_final_ph = _enforce_text_decoy_determinism(phase_df, t_final_ph_raw)

    tau_cfg_text = fit_unblocked_per_lang_thresholds(t_final_oof, y_tr, langs_tr, folds)
    pred_t_dev = apply_per_lang_thresholds(t_final_dev, val_df["language"].to_numpy(), tau_cfg_text) if t_final_dev is not None else None
    pred_t_ph = apply_per_lang_thresholds(t_final_ph, phase_df["language"].to_numpy(), tau_cfg_text)

    # ------------------------------------------------------------------
    # 2) MULTIMODAL GATED META-STACKER (Congruence + Uncertainty Gated!)
    # ------------------------------------------------------------------
    m_keys = sorted(multi_runs.keys())
    m_oof_list = [multi_runs[k]["oof_logits"] for k in m_keys]
    m_dev_list = [multi_runs[k]["dev_logits"] for k in m_keys] if phase == "dev" else None
    m_ph_list = [multi_runs[k]["phase_logits"] for k in m_keys]

    w_m, b_m = fit_logit_pool_weights(m_oof_list, y_tr, l2_reg=2e-3)
    m_pool_oof = apply_logit_pool(m_oof_list, w_m, b_m)
    m_pool_dev = apply_logit_pool(m_dev_list, w_m, b_m) if m_dev_list is not None else None
    m_pool_ph = apply_logit_pool(m_ph_list, w_m, b_m)

    x_m_tr = _build_stack_features(
        train_df,
        {k: text_runs[k]["oof_logits"] for k in t_keys},
        t_final_oof,
        {k: multi_runs[k]["oof_logits"] for k in m_keys},
        m_pool_oof,
        congruence=cong["train"] if cong is not None else None,
    )
    eval_m_neural: dict[str, tuple] = {}
    eval_m_cb: dict[str, tuple] = {}
    if phase == "dev" and m_pool_dev is not None and t_final_dev is not None:
        x_m_va = _build_stack_features(
            val_df,
            {k: text_runs[k]["dev_logits"] for k in t_keys},
            t_final_dev,
            {k: multi_runs[k]["dev_logits"] for k in m_keys},
            m_pool_dev,
            congruence=cong["val"] if cong is not None else None,
        )
        eval_m_neural["val"] = (x_m_va, l_idx_va, t_final_dev, m_pool_dev)
        eval_m_cb["val"] = (x_m_va, l_idx_va, m_pool_dev)

    x_m_ph = _build_stack_features(
        phase_df,
        {k: text_runs[k]["phase_logits"] for k in t_keys},
        t_final_ph,
        {k: multi_runs[k]["phase_logits"] for k in m_keys},
        m_pool_ph,
        congruence=cong["phase"] if cong is not None else None,
    )
    eval_m_neural["phase"] = (x_m_ph, l_idx_ph, t_final_ph, m_pool_ph)
    eval_m_cb["phase"] = (x_m_ph, l_idx_ph, m_pool_ph)

    m_gate_oof, m_gate_ev = _train_neural_meta_cv(
        x_m_tr, l_idx_tr, t_final_oof, m_pool_oof, y_tr, folds, eval_m_neural, len(uniq_langs), device=profile.device, seed=seed
    )
    m_cb_oof, m_cb_ev = _train_catboost_meta_cv(
        x_m_tr, l_idx_tr, m_pool_oof, y_tr, folds, eval_m_cb, use_gpu=(profile.device == "cuda"), seed=seed
    )
    wm_f, bm_f = fit_logit_pool_weights([m_pool_oof, m_gate_oof, m_cb_oof], y_tr, l2_reg=1e-3)
    m_final_oof = apply_logit_pool([m_pool_oof, m_gate_oof, m_cb_oof], wm_f, bm_f)
    m_final_dev = apply_logit_pool([m_pool_dev, m_gate_ev["val"], m_cb_ev["val"]], wm_f, bm_f) if phase == "dev" and m_pool_dev is not None else None
    m_final_ph = apply_logit_pool([m_pool_ph, m_gate_ev["phase"], m_cb_ev["phase"]], wm_f, bm_f)

    tau_cfg_multi = fit_unblocked_per_lang_thresholds(m_final_oof, y_tr, langs_tr, folds)
    pred_m_dev = apply_per_lang_thresholds(m_final_dev, val_df["language"].to_numpy(), tau_cfg_multi) if m_final_dev is not None else None
    pred_m_ph = apply_per_lang_thresholds(m_final_ph, phase_df["language"].to_numpy(), tau_cfg_multi)

    # ------------------------------------------------------------------
    # 3) MARGINAL GAIN ANALYSIS (Leave-One-Out over Multimodal Pool)
    # ------------------------------------------------------------------
    marginal_gains: dict[str, float] = {}
    full_pool_cv = evaluate_st1_predictions(langs_tr, y_tr, m_pool_oof.argmax(1))["headline_f1_macro"]
    if len(m_keys) > 1:
        for drop_k in m_keys:
            rem = [multi_runs[k]["oof_logits"] for k in m_keys if k != drop_k]
            wr, br = fit_logit_pool_weights(rem, y_tr, l2_reg=2e-3)
            pr_rem = apply_logit_pool(rem, wr, br)
            rem_f1 = evaluate_st1_predictions(langs_tr, y_tr, pr_rem.argmax(1))["headline_f1_macro"]
            marginal_gains[drop_k] = round(full_pool_cv - rem_f1, 5)

    # ------------------------------------------------------------------
    # 4) PACKAGE OFFICIAL CODABENCH ARCHIVE & RUN AUTOMATED AUDITS
    # ------------------------------------------------------------------
    sub_text = pd.DataFrame({"id": phase_df["id"], "label": [IDX2EMO[int(c)] for c in pred_t_ph]})
    sub_multi = pd.DataFrame({"id": phase_df["id"], "label": [IDX2EMO[int(c)] for c in pred_m_ph]})
    p_txt_csv = out_dir / "predictions_text.csv"
    p_mm_csv = out_dir / "predictions_multimodal.csv"
    sub_text.to_csv(p_txt_csv, index=False)
    sub_multi.to_csv(p_mm_csv, index=False)

    zip_path = GPU_RESULTS_DIR / f"st1_{phase}_gpu_top2_submission.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(p_txt_csv, arcname="predictions_text.csv")
        zf.write(p_mm_csv, arcname="predictions_multimodal.csv")

    summary: dict = {
        "tag": tag,
        "phase": phase,
        "text_runs": t_keys,
        "multi_runs": m_keys,
        "text_pool_weights": {k: round(float(v), 4) for k, v in zip(t_keys, w_t)},
        "multi_pool_weights": {k: round(float(v), 4) for k, v in zip(m_keys, w_m)},
        "text_stack_weights": {"pool": round(float(wt_f[0]), 4), "neural_mlp": round(float(wt_f[1]), 4), "catboost": round(float(wt_f[2]), 4)},
        "multi_stack_weights": {"pool": round(float(wm_f[0]), 4), "neural_gated": round(float(wm_f[1]), 4), "catboost": round(float(wm_f[2]), 4)},
        "cv_text_f1_nested_tau": round(tau_cfg_text["nested_cv_f1"], 5),
        "cv_multi_f1_nested_tau": round(tau_cfg_multi["nested_cv_f1"], 5),
        "unlocked_per_lang_text": tau_cfg_text["n_unlocked_languages"],
        "unlocked_per_lang_multi": tau_cfg_multi["n_unlocked_languages"],
        "marginal_loo_gains_cv": marginal_gains,
        "zip_path": str(zip_path),
    }

    dev_t_f1 = dev_m_f1 = delta_fus = af11_f1 = decoy_agree = mcnemar_p = None
    if phase == "dev" and pred_t_dev is not None and pred_m_dev is not None:
        ev_t = evaluate_st1_predictions(val_df["language"], val_df["y"].to_numpy(), pred_t_dev)
        ev_m = evaluate_st1_predictions(val_df["language"], val_df["y"].to_numpy(), pred_m_dev)
        pairs = align_dev_real_and_decoy_pairs(phase_df, val_df)
        audit = evaluate_decoy_checks(pairs, pred_t_ph, pred_m_ph)
        boot = painting_bootstrap_fusion_ci(val_df, pred_t_dev, pred_m_dev, n_boot=1000, seed=seed)

        dev_t_f1 = ev_t["headline_f1_macro"]
        dev_m_f1 = ev_m["headline_f1_macro"]
        delta_fus = dev_m_f1 - dev_t_f1
        af11_f1 = ev_m["african_11_f1_macro"]
        decoy_agree = audit["text_decoy_agreement"]
        mcnemar_p = audit["mcnemar_p_value"]

        summary["dev_metrics"] = {
            "text_only_f1_macro": round(dev_t_f1, 5),
            "multimodal_f1_macro": round(dev_m_f1, 5),
            "fusion_gain": round(delta_fus, 5),
            "african_11_text_f1": round(ev_t["african_11_f1_macro"], 5),
            "african_11_multi_f1": round(af11_f1, 5),
            "per_emotion_multi": {k: round(float(v), 4) for k, v in ev_m["per_emotion_f1"].items()},
            "decoy_audit": audit,
            "bootstrap_95ci": boot,
        }
        ev_m["per_language"].to_csv(out_dir / "dev_per_language_multi.csv", index=False)
        ev_t["per_language"].to_csv(out_dir / "dev_per_language_text.csv", index=False)

    (out_dir / f"{tag}_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Official SemEval audit
    audit_ok = verify_st1_submission(phase=phase, zip_path=zip_path)
    summary["official_audit_pass"] = bool(audit_ok)

    append_experiment_row(
        run=f"fam4_{tag}",
        family="Family 4 Meta-Stacker",
        cv_text=tau_cfg_text["nested_cv_f1"],
        cv_multi=tau_cfg_multi["nested_cv_f1"],
        dev_text=dev_t_f1,
        dev_multi=dev_m_f1,
        delta_fus=delta_fus,
        african_11=af11_f1,
        decoy_agree=decoy_agree,
        mcnemar_p=mcnemar_p,
        notes=f"{len(t_keys)}T+{len(m_keys)}M models, unlocked {tau_cfg_multi['n_unlocked_languages']}/28 langs, audit={'PASS' if audit_ok else 'FAIL'}",
    )

    print(
        f"\n=== Meta-Stacker ({tag}) Finished in {time.time()-t0:.1f}s ===\n"
        f"  5F-CV Text={tau_cfg_text['nested_cv_f1']:.4f} | Multi={tau_cfg_multi['nested_cv_f1']:.4f}\n"
        f"  Dev   Text={dev_t_f1} | Multi={dev_m_f1} | Δ_fus={delta_fus} | Afr-11={af11_f1}\n"
        f"  Marginal LOO CV gains: {marginal_gains}\n"
        f"  Archive: {zip_path} (Official Audit: {'PASS' if audit_ok else 'FAIL'})"
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Family 4: Gated Meta-Stacker & Unblocked 28x8 Macro-F1 Optimizer")
    parser.add_argument("--phase", default="dev", choices=["dev", "test"])
    parser.add_argument("--tag", default="meta_v1")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    run_meta_stacker(phase=args.phase, seed=args.seed, tag=args.tag)


if __name__ == "__main__":
    main()
