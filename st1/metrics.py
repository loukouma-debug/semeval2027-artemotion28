"""Official ST1 evaluation metrics, decoy McNemar test, and painting-cluster bootstrap CI."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import accuracy_score, f1_score

from st1.data import AFRICAN_11_SET, EMOTIONS, NUM_CLASSES


def macro_f1_present_classes(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Exact replica of Codabench ST1 scorer: average F1 over classes present in gold."""
    scores: list[float] = []
    for c in range(NUM_CLASSES):
        if not (y_true == c).any():
            continue
        tp = int(((y_true == c) & (y_pred == c)).sum())
        fp = int(((y_true != c) & (y_pred == c)).sum())
        fn = int(((y_true == c) & (y_pred != c)).sum())
        scores.append(0.0 if tp == 0 else (2.0 * tp) / (2.0 * tp + fp + fn))
    return float(sum(scores) / len(scores)) if scores else 0.0


def evaluate_st1_predictions(
    languages: np.ndarray | pd.Series,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    min_captions_ranked: int = 50,
) -> dict:
    """Compute official per-language F1-Macro, headline macro-average, F1-Weighted, Accuracy."""
    langs = np.asarray(languages)
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)

    rows = []
    for lang in sorted(np.unique(langs)):
        m = langs == lang
        yt = y_true[m]
        yp = y_pred[m]
        f1_m = macro_f1_present_classes(yt, yp)
        f1_w = float(f1_score(yt, yp, average="weighted", zero_division=0))
        acc = float(accuracy_score(yt, yp))
        rows.append(
            {
                "language": lang,
                "n_val": int(m.sum()),
                "ranked": bool(m.sum() >= min_captions_ranked),
                "is_african": bool(lang in AFRICAN_11_SET),
                "f1_macro": f1_m,
                "f1_weighted": f1_w,
                "accuracy": acc,
            }
        )

    per_lang_df = pd.DataFrame(rows)
    ranked_df = per_lang_df[per_lang_df["ranked"]]
    af_df = ranked_df[ranked_df["is_african"]]

    # Per-emotion global F1 across all rows
    per_emo = {}
    for c, name in enumerate(EMOTIONS):
        tp = int(((y_true == c) & (y_pred == c)).sum())
        fp = int(((y_true != c) & (y_pred == c)).sum())
        fn = int(((y_true == c) & (y_pred != c)).sum())
        per_emo[name] = 0.0 if tp == 0 else (2.0 * tp) / (2.0 * tp + fp + fn)

    return {
        "headline_f1_macro": float(ranked_df["f1_macro"].mean()),
        "african_11_f1_macro": float(af_df["f1_macro"].mean()) if len(af_df) else 0.0,
        "headline_f1_weighted": float(ranked_df["f1_weighted"].mean()),
        "headline_accuracy": float(ranked_df["accuracy"].mean()),
        "global_micro_acc": float(accuracy_score(y_true, y_pred)),
        "global_macro_f1_pooled": float(macro_f1_present_classes(y_true, y_pred)),
        "n_ranked_languages": int(len(ranked_df)),
        "per_language": per_lang_df,
        "per_emotion_f1": per_emo,
    }


def evaluate_decoy_checks(
    pairs_df: pd.DataFrame,
    text_preds_all: np.ndarray,
    multi_preds_all: np.ndarray,
) -> dict:
    """Run BOTH official ST1 decoy integrity tests on phase_inputs/dev/st1_test.csv.

    1) Text-only run: real vs decoy agreement must be >= 99.0% (deterministic = 100.0%).
    2) Multimodal run: one-sided McNemar test on discordant (real vs decoy) pairs must have p < 0.05.
    """
    valid = pairs_df[pairs_df["decoy_pos"] >= 0].copy()
    r_pos = valid["real_pos"].to_numpy()
    d_pos = valid["decoy_pos"].to_numpy()
    y_gold = valid["y_gold"].to_numpy()
    langs = valid["language"].to_numpy()

    # 1. Text-only decoy check
    t_real = text_preds_all[r_pos]
    t_decoy = text_preds_all[d_pos]
    text_agreement = float((t_real == t_decoy).mean())

    # 2. Multimodal decoy check (McNemar exact one-sided binomial test)
    m_real = multi_preds_all[r_pos]
    m_decoy = multi_preds_all[d_pos]
    real_ok = m_real == y_gold
    decoy_ok = m_decoy == y_gold

    n10 = int((real_ok & ~decoy_ok).sum())  # real right, decoy wrong
    n01 = int((~real_ok & decoy_ok).sum())  # real wrong, decoy right
    n_discordant = n10 + n01
    if n_discordant > 0:
        p_val = float(binomtest(n10, n_discordant, p=0.5, alternative="greater").pvalue)
    else:
        p_val = 1.0

    multi_real_f1 = evaluate_st1_predictions(langs, y_gold, m_real)["headline_f1_macro"]
    multi_decoy_f1 = evaluate_st1_predictions(langs, y_gold, m_decoy)["headline_f1_macro"]
    text_real_f1 = evaluate_st1_predictions(langs, y_gold, t_real)["headline_f1_macro"]

    return {
        "n_paired_instances": int(len(valid)),
        "text_decoy_agreement": text_agreement,
        "text_decoy_pass": bool(text_agreement >= 0.99),
        "mcnemar_real_wins_n10": n10,
        "mcnemar_decoy_wins_n01": n01,
        "mcnemar_discordant_total": n_discordant,
        "mcnemar_win_rate": float(n10 / n_discordant) if n_discordant > 0 else 0.0,
        "mcnemar_p_value": p_val,
        "mcnemar_pass": bool(p_val < 0.05),
        "text_real_f1_macro": text_real_f1,
        "multi_real_f1_macro": multi_real_f1,
        "multi_decoy_f1_macro": multi_decoy_f1,
        "decoy_f1_drop": float(multi_real_f1 - multi_decoy_f1),
        "fusion_gain_over_text": float(multi_real_f1 - text_real_f1),
    }


def painting_bootstrap_fusion_ci(
    val_df: pd.DataFrame,
    text_preds: np.ndarray,
    multi_preds: np.ndarray,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict:
    """Painting-cluster bootstrap 95% CI for (Multimodal F1-Macro - Text-Only F1-Macro)."""
    rng = np.random.default_rng(seed)
    paintings = val_df["painting"].unique()
    p_to_idx = {p: val_df.index[val_df["painting"] == p].to_numpy() for p in paintings}
    langs_all = val_df["language"].to_numpy()
    y_all = val_df["y"].to_numpy()

    diffs = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        sampled_p = rng.choice(paintings, size=len(paintings), replace=True)
        idx = np.concatenate([p_to_idx[p] for p in sampled_p])
        f1_t = evaluate_st1_predictions(langs_all[idx], y_all[idx], text_preds[idx], min_captions_ranked=1)["headline_f1_macro"]
        f1_m = evaluate_st1_predictions(langs_all[idx], y_all[idx], multi_preds[idx], min_captions_ranked=1)["headline_f1_macro"]
        diffs[b] = f1_m - f1_t

    return {
        "mean_gain": float(diffs.mean()),
        "ci_low_95": float(np.percentile(diffs, 2.5)),
        "ci_high_95": float(np.percentile(diffs, 97.5)),
        "prob_positive": float((diffs > 0).mean()),
    }
