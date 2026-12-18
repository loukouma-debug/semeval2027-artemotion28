"""Official ST3 evaluation metrics: Within-Painting Cultural Contrast (Pearson r) & Log-Loss."""
from __future__ import annotations

import numpy as np
import pandas as pd

from st3.data import AFRICAN_11_SET


def binomial_log_loss_bits(k: np.ndarray, n: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Exact official Codabench Binomial log-loss in bits per annotator, q clipped to [0.01, 0.99]."""
    q_c = np.clip(np.asarray(q, dtype=np.float64), 0.01, 0.99)
    k_f = np.asarray(k, dtype=np.float64)
    n_f = np.asarray(n, dtype=np.float64)
    return -(k_f * np.log2(q_c) + (n_f - k_f) * np.log2(1.0 - q_c)) / n_f


def evaluate_st3_predictions(
    gold_df: pd.DataFrame,
    pred_p: np.ndarray,
    min_langs_per_painting: int = 3,
    min_pairs_per_lang_logloss: int = 20,
) -> dict:
    """Exact replica of the official Codabench ST3 scorer.

    1) Primary ranked metric: Within-Painting Cultural Contrast
       For each painting with >= 3 scored languages (skipping paintings where all gold
       proportions are equal), compute Pearson r between predicted and observed p_positive
       across its languages; average over all qualifying paintings.
    2) Secondary official metric: Hierarchical Log-Loss (bits/annotator)
       Mean log-loss per language, averaged across languages with >= 20 evaluation pairs.
    """
    df = gold_df[["painting", "language", "k", "n", "p_positive"]].copy()
    df["pred"] = np.clip(np.asarray(pred_p, dtype=np.float64), 0.01, 0.99)
    df["ll"] = binomial_log_loss_bits(df["k"].to_numpy(), df["n"].to_numpy(), df["pred"].to_numpy())

    # 1) Within-painting cultural contrast (Pearson r across each painting's languages)
    painting_rows = []
    for painting, g in df.groupby("painting"):
        if len(g) < min_langs_per_painting:
            continue
        y = g["p_positive"].to_numpy(dtype=np.float64)
        p = g["pred"].to_numpy(dtype=np.float64)
        if np.std(y) < 1e-12:
            continue  # official rule: paintings whose observed proportions are all equal are skipped
        if np.std(p) < 1e-12:
            r = 0.0  # predicting constant across languages scores 0
        else:
            r = float(np.corrcoef(p, y)[0, 1])
        painting_rows.append({"painting": painting, "n_langs": int(len(g)), "contrast_r": r})
    painting_df = pd.DataFrame(painting_rows)
    cultural_contrast = float(painting_df["contrast_r"].mean()) if len(painting_df) else 0.0

    # Also compute African-only within-painting contrast (paintings with >= 3 African languages)
    af_sub = df[df["language"].isin(AFRICAN_11_SET)]
    af_rs = []
    for _, g in af_sub.groupby("painting"):
        if len(g) < 3:
            continue
        y = g["p_positive"].to_numpy(dtype=np.float64)
        p = g["pred"].to_numpy(dtype=np.float64)
        if np.std(y) < 1e-12:
            continue
        af_rs.append(0.0 if np.std(p) < 1e-12 else float(np.corrcoef(p, y)[0, 1]))
    african_contrast = float(np.mean(af_rs)) if af_rs else 0.0

    # 2) Per-language log-loss & across-painting Pearson r per language
    lang_rows = []
    for lang, g in df.groupby("language"):
        y = g["p_positive"].to_numpy(dtype=np.float64)
        p = g["pred"].to_numpy(dtype=np.float64)
        r_l = 0.0 if (len(g) < 3 or np.std(y) < 1e-12 or np.std(p) < 1e-12) else float(np.corrcoef(p, y)[0, 1])
        lang_rows.append(
            {
                "language": lang,
                "n_pairs": int(len(g)),
                "ranked_logloss": bool(len(g) >= min_pairs_per_lang_logloss),
                "is_african": bool(lang in AFRICAN_11_SET),
                "log_loss": float(g["ll"].mean()),
                "across_painting_r": r_l,
                "mean_gold": float(y.mean()),
                "mean_pred": float(p.mean()),
            }
        )
    lang_df = pd.DataFrame(lang_rows)
    ranked_ll_df = lang_df[lang_df["ranked_logloss"]]
    af_ll_df = lang_df[lang_df["is_african"]]

    official_ll = float(ranked_ll_df["log_loss"].mean()) if len(ranked_ll_df) else float(lang_df["log_loss"].mean())
    all_lang_ll = float(lang_df["log_loss"].mean())
    flat_ll = float(df["ll"].mean())
    af_ll = float(af_ll_df["log_loss"].mean()) if len(af_ll_df) else 0.0

    return {
        "cultural_contrast": cultural_contrast,
        "african_contrast": african_contrast,
        "official_log_loss": official_ll,
        "all_lang_log_loss": all_lang_ll,
        "flat_log_loss": flat_ll,
        "african_log_loss": af_ll,
        "n_scored_paintings": int(len(painting_df)),
        "n_logloss_ranked_langs": int(len(ranked_ll_df)),
        "per_painting": painting_df,
        "per_language": lang_df,
    }


def painting_bootstrap_st3_ci(
    gold_df: pd.DataFrame,
    base_pred: np.ndarray,
    our_pred: np.ndarray,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict:
    """Painting-cluster bootstrap 95% CI for Cultural Contrast gain and Log-Loss gain."""
    ev_b = evaluate_st3_predictions(gold_df, base_pred)
    ev_o = evaluate_st3_predictions(gold_df, our_pred)

    merged_p = ev_b["per_painting"].merge(ev_o["per_painting"], on="painting", suffixes=("_base", "_ours"))
    r_diff = (merged_p["contrast_r_ours"] - merged_p["contrast_r_base"]).to_numpy(dtype=np.float64)

    ll_b = binomial_log_loss_bits(gold_df["k"].to_numpy(), gold_df["n"].to_numpy(), base_pred)
    ll_o = binomial_log_loss_bits(gold_df["k"].to_numpy(), gold_df["n"].to_numpy(), our_pred)
    p_ll = pd.DataFrame({"painting": gold_df["painting"], "ll_gain": ll_b - ll_o}).groupby("painting")["ll_gain"].mean().to_numpy()

    rng = np.random.default_rng(seed)
    n_p = len(r_diff)
    idx = rng.integers(0, n_p, size=(n_boot, n_p))
    boot_r = r_diff[idx].mean(axis=1)

    n_ll = len(p_ll)
    idx2 = rng.integers(0, n_ll, size=(n_boot, n_ll))
    boot_ll = p_ll[idx2].mean(axis=1)

    return {
        "contrast_mean_gain": float(boot_r.mean()),
        "contrast_ci_low_95": float(np.percentile(boot_r, 2.5)),
        "contrast_ci_high_95": float(np.percentile(boot_r, 97.5)),
        "contrast_prob_positive": float((boot_r > 0).mean()),
        "logloss_mean_gain": float(boot_ll.mean()),
        "logloss_ci_low_95": float(np.percentile(boot_ll, 2.5)),
        "logloss_ci_high_95": float(np.percentile(boot_ll, 97.5)),
    }
