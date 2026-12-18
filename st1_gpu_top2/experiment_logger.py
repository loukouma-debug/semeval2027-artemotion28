"""Standardized OOF/Dev/Phase logit storage, auditing, and Markdown experiment tracking.

Every model family writes:
  st1_gpu_top2/oof/<run_name>/
    - oof_logits.npy    (N_train, 8) float32
    - dev_logits.npy    (N_val, 8)   float32
    - phase_logits.npy  (N_phase, 8) float32
    - meta.json
and automatically logs a clean row to `st1_gpu_top2/st1_gpu_experiments.md`.
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import numpy as np
import pandas as pd

from st1.data import (
    EMOTIONS,
    NUM_CLASSES,
    align_dev_real_and_decoy_pairs,
    load_st1_annotations,
    load_st1_phase_input,
)
from st1.metrics import evaluate_decoy_checks, evaluate_st1_predictions
from st1_gpu_top2.config import EXPERIMENTS_MD, GPU_OOF_DIR


def save_run_predictions(
    run_name: str,
    family: str,
    mode: str,
    oof_logits: np.ndarray,
    dev_logits: np.ndarray | None,
    phase_logits: np.ndarray,
    phase: str = "dev",
    extra_meta: dict | None = None,
    reference_text_phase_logits: np.ndarray | None = None,
) -> dict:
    """Persist OOF/Dev/Phase logits, compute all official ST1 metrics, and log to Markdown."""
    assert mode in ("text", "multimodal"), f"Invalid mode: {mode}"
    run_dir = GPU_OOF_DIR / run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    oof_logits = np.asarray(oof_logits, dtype=np.float32)
    phase_logits = np.asarray(phase_logits, dtype=np.float32)
    np.save(run_dir / "oof_logits.npy", oof_logits)
    np.save(run_dir / f"phase_{phase}_logits.npy", phase_logits)
    if dev_logits is not None:
        dev_logits = np.asarray(dev_logits, dtype=np.float32)
        np.save(run_dir / "dev_logits.npy", dev_logits)

    train_df, val_df = load_st1_annotations()
    cv_pred = oof_logits.argmax(axis=1)
    cv_eval = evaluate_st1_predictions(train_df["language"], train_df["y"].to_numpy(), cv_pred)

    metrics: dict = {
        "run_name": run_name,
        "family": family,
        "mode": mode,
        "phase": phase,
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "cv_f1_macro": round(cv_eval["headline_f1_macro"], 5),
        "cv_african_11_f1": round(cv_eval["african_11_f1_macro"], 5),
        "dev_f1_macro": None,
        "dev_african_11_f1": None,
        "decoy_agreement": None,
        "mcnemar_p": None,
        "delta_fus": None,
    }

    if dev_logits is not None and phase == "dev":
        dev_pred = dev_logits.argmax(axis=1)
        dev_eval = evaluate_st1_predictions(val_df["language"], val_df["y"].to_numpy(), dev_pred)
        metrics["dev_f1_macro"] = round(dev_eval["headline_f1_macro"], 5)
        metrics["dev_african_11_f1"] = round(dev_eval["african_11_f1_macro"], 5)

        phase_in = load_st1_phase_input("dev")
        pairs = align_dev_real_and_decoy_pairs(phase_in, val_df)
        phase_pred = phase_logits.argmax(axis=1)
        ref_text_pred = (
            reference_text_phase_logits.argmax(axis=1)
            if reference_text_phase_logits is not None
            else phase_pred
        )
        audit = evaluate_decoy_checks(
            pairs,
            text_preds_all=phase_pred if mode == "text" else ref_text_pred,
            multi_preds_all=phase_pred,
        )
        if mode == "text":
            metrics["decoy_agreement"] = round(audit["text_decoy_agreement"], 6)
        else:
            metrics["mcnemar_p"] = float(audit["mcnemar_p_value"])
            metrics["mcnemar_n10"] = int(audit["mcnemar_real_wins_n10"])
            metrics["mcnemar_n01"] = int(audit["mcnemar_decoy_wins_n01"])
            metrics["decoy_f1_drop"] = round(audit["decoy_f1_drop"], 5)
            if reference_text_phase_logits is not None:
                metrics["delta_fus"] = round(audit["fusion_gain_over_text"], 5)

    if extra_meta:
        metrics["extra"] = extra_meta

    (run_dir / "meta.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    # Log to st1_gpu_experiments.md
    append_experiment_row(
        run=run_name,
        family=family,
        cv_text=metrics["cv_f1_macro"] if mode == "text" else None,
        cv_multi=metrics["cv_f1_macro"] if mode == "multimodal" else None,
        dev_text=metrics["dev_f1_macro"] if mode == "text" else None,
        dev_multi=metrics["dev_f1_macro"] if mode == "multimodal" else None,
        delta_fus=metrics["delta_fus"],
        african_11=metrics["dev_african_11_f1"] or metrics["cv_african_11_f1"],
        decoy_agree=metrics["decoy_agreement"],
        mcnemar_p=metrics["mcnemar_p"],
        notes=(extra_meta or {}).get("notes", ""),
    )
    return metrics


def ensure_experiments_log() -> None:
    """Create st1_gpu_experiments.md with the verified CPU baseline row if missing."""
    if EXPERIMENTS_MD.exists():
        return
    header = (
        "# SemEval-2027 Task 12 ST1 — GPU Top-2 Experiment Log\n\n"
        "Target leaderboard benchmarks (ST1 Dev):\n"
        "- **#3 (`ykelet`)**: `0.6611` Multimodal F1-Macro (`0.6421` Text, `Δ_fus = +0.0190`)\n"
        "- **#2 (`Cathy Nguyen`)**: `0.8073` Multimodal F1-Macro (`0.8166` Text, `Δ_fus = -0.0093`)\n"
        "- **#1 (`hobbychen`)**: `0.8520` Multimodal F1-Macro (`0.6957` Text, `Δ_fus = +0.1563`)\n\n"
        "| Timestamp (UTC) | Run | Family | 5F-CV Text F1 | 5F-CV Multi F1 | Dev Text F1 | Dev Multi F1 | Δ_fus | African-11 F1 | Decoy Agreement | McNemar p | Notes |\n"
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|\n"
        "| baseline | `loukouma_cpu_prov3` | CPU Baseline (`st1/`) | 0.5797 | 0.5897 | 0.5886 | 0.5990 | +0.0103 | 0.5640 | 100.00% | 8.59e-05 | Verified CPU baseline (0 GPUs, 19/28 langs win) |\n"
    )
    EXPERIMENTS_MD.write_text(header, encoding="utf-8")


def _fmt_f(val: float | None, signed: bool = False) -> str:
    if val is None:
        return "—"
    return f"{val:+.4f}" if signed else f"{val:.4f}"


def _fmt_pct(val: float | None) -> str:
    return "—" if val is None else f"{val * 100:.2f}%"


def _fmt_p(val: float | None) -> str:
    return "—" if val is None else f"{val:.2e}"


def append_experiment_row(
    run: str,
    family: str,
    cv_text: float | None = None,
    cv_multi: float | None = None,
    dev_text: float | None = None,
    dev_multi: float | None = None,
    delta_fus: float | None = None,
    african_11: float | None = None,
    decoy_agree: float | None = None,
    mcnemar_p: float | None = None,
    notes: str = "",
) -> None:
    ensure_experiments_log()
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M")
    row = (
        f"| {ts} | `{run}` | {family} | {_fmt_f(cv_text)} | {_fmt_f(cv_multi)} | "
        f"{_fmt_f(dev_text)} | {_fmt_f(dev_multi)} | {_fmt_f(delta_fus, signed=True)} | "
        f"{_fmt_f(african_11)} | {_fmt_pct(decoy_agree)} | {_fmt_p(mcnemar_p)} | {notes} |\n"
    )
    with EXPERIMENTS_MD.open("a", encoding="utf-8") as fh:
        fh.write(row)


def list_saved_runs(phase: str = "dev") -> dict[str, dict]:
    """Discover all completed runs under `st1_gpu_top2/oof/` with aligned logits."""
    runs: dict[str, dict] = {}
    if not GPU_OOF_DIR.exists():
        return runs
    for sub in sorted(GPU_OOF_DIR.iterdir()):
        if not sub.is_dir():
            continue
        oof_p = sub / "oof_logits.npy"
        phase_p = sub / f"phase_{phase}_logits.npy"
        meta_p = sub / "meta.json"
        if not (oof_p.exists() and phase_p.exists() and meta_p.exists()):
            continue
        meta = json.loads(meta_p.read_text(encoding="utf-8"))
        dev_p = sub / "dev_logits.npy"
        runs[sub.name] = {
            "meta": meta,
            "mode": meta["mode"],
            "family": meta["family"],
            "oof_logits": np.load(oof_p).astype(np.float32),
            "dev_logits": np.load(dev_p).astype(np.float32) if dev_p.exists() else None,
            "phase_logits": np.load(phase_p).astype(np.float32),
        }
    return runs


def deduplicate_text_inference(
    df: pd.DataFrame,
    predict_unique_fn,
) -> np.ndarray:
    """Guarantee mathematically exact 100.00% Text-Only decoy agreement.

    Deduplicates rows by `(language, caption)`, runs `predict_unique_fn(unique_df)`
    once per unique key, and broadcasts byte-identical float32 logits back to every row.
    """
    keys = list(zip(df["language"].astype(str), df["caption"].fillna("").astype(str)))
    uniq_map: dict[tuple[str, str], int] = {}
    uniq_rows: list[int] = []
    inv_idx = np.empty(len(df), dtype=np.int64)
    for i, k in enumerate(keys):
        idx = uniq_map.get(k)
        if idx is None:
            idx = len(uniq_rows)
            uniq_map[k] = idx
            uniq_rows.append(i)
        inv_idx[i] = idx

    uniq_df = df.iloc[uniq_rows].reset_index(drop=True)
    uniq_logits = np.asarray(predict_unique_fn(uniq_df), dtype=np.float32)
    assert uniq_logits.shape == (len(uniq_df), NUM_CLASSES), (
        f"Expected {(len(uniq_df), NUM_CLASSES)}, got {uniq_logits.shape}"
    )
    return uniq_logits[inv_idx]
