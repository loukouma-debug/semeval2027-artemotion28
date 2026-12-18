"""Official and secondary evaluation metrics for ArtEmotion-28 Subtask 2 (ST2).

Implements:
  1. Official Hierarchical Log Loss (bits per annotator, q clipped to [0.01, 0.99]):
     mean per (source, target) pair -> mean across each target's source partners ->
     macro-average across target languages with >= 5 source partners on >= 3 paintings.
  2. Flat Log Loss across all evaluated triples.
  3. Jensen-Shannon Divergence (JSD, base-2 bits) against observed proportions.
  4. Pearson correlation of cross-lingual sentiment shift:
     corr(q - source_p, target_p - source_p).
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import pandas as pd

CLIP_MIN = 0.01
CLIP_MAX = 0.99


def elementwise_log_loss(
    q: np.ndarray,
    k_target: np.ndarray,
    n_target: np.ndarray,
    clip_min: float = CLIP_MIN,
    clip_max: float = CLIP_MAX,
) -> np.ndarray:
    """Log loss in bits per annotator for each row."""
    q_c = np.clip(np.asarray(q, dtype=np.float64), clip_min, clip_max)
    k = np.asarray(k_target, dtype=np.float64)
    n = np.asarray(n_target, dtype=np.float64)
    return -(k * np.log2(q_c) + (n - k) * np.log2(1.0 - q_c)) / n


def elementwise_jsd(q: np.ndarray, p_target: np.ndarray) -> np.ndarray:
    """Jensen-Shannon Divergence (in bits, [0, 1]) between Bernoulli(q) and Bernoulli(p_target)."""
    q_c = np.clip(np.asarray(q, dtype=np.float64), 1e-12, 1.0 - 1e-12)
    p_c = np.clip(np.asarray(p_target, dtype=np.float64), 1e-12, 1.0 - 1e-12)
    m = 0.5 * (p_c + q_c)

    def kl_bern(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        # Handle boundary p=0 or p=1 cleanly
        p_raw = np.asarray(p_target, dtype=np.float64) if a is p_c else q_c
        term1 = np.where(p_raw > 0, p_raw * np.log2(np.maximum(p_raw, 1e-12) / b), 0.0)
        term0 = np.where(p_raw < 1, (1.0 - p_raw) * np.log2(np.maximum(1.0 - p_raw, 1e-12) / (1.0 - b)), 0.0)
        return term1 + term0

    return 0.5 * (kl_bern(p_c, m) + kl_bern(q_c, m))


@dataclass
class ST2EvalResult:
    hierarchical_log_loss: float
    all_targets_log_loss: float
    flat_log_loss: float
    hierarchical_jsd: float
    shift_pearson_r: float
    n_ranked_targets: int
    n_total_targets: int
    per_target: pd.DataFrame


def evaluate_st2(
    df: pd.DataFrame,
    q: np.ndarray,
    min_partners: int = 5,
    min_paintings: int = 3,
) -> ST2EvalResult:
    """Compute official hierarchical ST2 metrics on a DataFrame with gold target counts.

    Required columns in `df`:
      - painting
      - source_language
      - target_language
      - source_p_positive
      - k_target (positive annotator count in target language)
      - n_target (total binary annotator count in target language)
    """
    q_arr = np.asarray(q, dtype=np.float64)
    p_target = df["k_target"].to_numpy(dtype=np.float64) / df["n_target"].to_numpy(dtype=np.float64)
    p_source = df["source_p_positive"].to_numpy(dtype=np.float64)

    losses = elementwise_log_loss(q_arr, df["k_target"].to_numpy(), df["n_target"].to_numpy())
    jsds = elementwise_jsd(q_arr, p_target)

    work = pd.DataFrame(
        {
            "painting": df["painting"].to_numpy(),
            "source_language": df["source_language"].to_numpy(),
            "target_language": df["target_language"].to_numpy(),
            "loss": losses,
            "jsd": jsds,
        }
    )

    pair_df = (
        work.groupby(["target_language", "source_language"], as_index=False)
        .agg(mean_loss=("loss", "mean"), mean_jsd=("jsd", "mean"))
    )

    target_paintings = work.groupby("target_language")["painting"].nunique()
    target_rows = work.groupby("target_language").size()

    per_target = (
        pair_df.groupby("target_language", as_index=False)
        .agg(
            log_loss=("mean_loss", "mean"),
            jsd=("mean_jsd", "mean"),
            n_partners=("source_language", "nunique"),
        )
    )
    per_target["n_paintings"] = per_target["target_language"].map(target_paintings)
    per_target["n_rows"] = per_target["target_language"].map(target_rows)
    per_target["ranked"] = (per_target["n_partners"] >= min_partners) & (
        per_target["n_paintings"] >= min_paintings
    )
    per_target = per_target.sort_values("target_language").reset_index(drop=True)

    ranked_df = per_target[per_target["ranked"]]
    hier_loss = float(ranked_df["log_loss"].mean()) if len(ranked_df) > 0 else float(per_target["log_loss"].mean())
    hier_jsd = float(ranked_df["jsd"].mean()) if len(ranked_df) > 0 else float(per_target["jsd"].mean())
    all_targets_loss = float(per_target["log_loss"].mean())
    flat_loss = float(np.mean(losses))

    pred_shift = q_arr - p_source
    gold_shift = p_target - p_source
    if np.std(pred_shift) < 1e-12 or np.std(gold_shift) < 1e-12:
        shift_r = 0.0
    else:
        shift_r = float(np.corrcoef(pred_shift, gold_shift)[0, 1])

    return ST2EvalResult(
        hierarchical_log_loss=hier_loss,
        all_targets_log_loss=all_targets_loss,
        flat_log_loss=flat_loss,
        hierarchical_jsd=hier_jsd,
        shift_pearson_r=shift_r,
        n_ranked_targets=int(len(ranked_df)),
        n_total_targets=int(len(per_target)),
        per_target=per_target,
    )
