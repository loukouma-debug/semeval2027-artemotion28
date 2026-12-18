"""Automated Codabench & Official Rule Verification for ST3 Submission Archives."""
from __future__ import annotations

import argparse
import sys
import zipfile
from pathlib import Path
import numpy as np
import pandas as pd

from st3.data import RESULTS_DIR, load_st3_phase_input, load_st3_tables
from st3.extract_siglip import SIGLIP_CACHE
from st3.metrics import evaluate_st3_predictions


def verify_st3_submission(phase: str = "dev", zip_path: Path | None = None) -> bool:
    if zip_path is None:
        zip_path = RESULTS_DIR / f"st3_{phase}_submission.zip"

    checks: list[tuple[str, bool, str]] = []

    train_all, val_gold = load_st3_tables()
    overlap = set(train_all["painting"]) & set(val_gold["painting"])
    checks.append(("1. Train/Val Painting Disjointness", len(overlap) == 0,
                   f"train={train_all['painting'].nunique()} works, val={val_gold['painting'].nunique()} works, overlap={len(overlap)}"))

    sig_ok = SIGLIP_CACHE.exists()
    if sig_ok:
        npz = np.load(SIGLIP_CACHE, allow_pickle=True)
        n_nan = int(np.isnan(npz["siglip_image"]).sum())
        checks.append(("2. Pure-Pixel SigLIP Cache", n_nan == 0, f"images={len(npz['image_names']):,}, dim={npz['siglip_image'].shape[1]}, NaNs={n_nan}"))
    else:
        checks.append(("2. Pure-Pixel SigLIP Cache", False, f"Missing {SIGLIP_CACHE}"))

    if not zip_path.exists():
        checks.append(("3. Zip Exists", False, f"Missing {zip_path}"))
        _print(checks, False)
        return False

    with zipfile.ZipFile(zip_path) as zf:
        names = set(zf.namelist())
        has_csv = "predictions.csv" in names
        checks.append(("3. Top-Level predictions.csv", has_csv, f"entries={sorted(names)}"))
        if not has_csv:
            _print(checks, False)
            return False
        sub = pd.read_csv(zf.open("predictions.csv"))

    phase_in = load_st3_phase_input(phase)
    cols_ok = list(sub.columns) == ["painting", "language", "p_positive"]
    len_ok = len(sub) == len(phase_in)
    keys_ok = (
        len_ok
        and (sub["painting"].to_numpy() == phase_in["painting"].to_numpy()).all()
        and (sub["language"].to_numpy() == phase_in["language"].to_numpy()).all()
    )
    vals = sub["p_positive"].to_numpy(dtype=np.float64)
    range_ok = (not np.isnan(vals).any()) and (vals.min() >= 0.0) and (vals.max() <= 1.0)
    checks.append(("4. Format, Exact Keys & [0,1] Range", cols_ok and keys_ok and range_ok,
                   f"rows={len(sub):,}/{len(phase_in):,}, min={vals.min():.4f}, mean={vals.mean():.4f}, max={vals.max():.4f}"))

    if phase == "dev":
        val_aligned = phase_in[["painting", "language"]].merge(val_gold, on=["painting", "language"], how="left")
        ev = evaluate_st3_predictions(val_aligned, vals)
        checks.append(("5. Beats Official Contrast Baseline (0.448)", ev["cultural_contrast"] > 0.448,
                       f"Cultural Contrast={ev['cultural_contrast']:.4f} (vs 0.448 ref)"))
        checks.append(("6. Beats Official Log-Loss Baseline (0.750)", ev["official_log_loss"] < 0.750,
                       f"Official Log-Loss={ev['official_log_loss']:.4f} bits (vs 0.750 ref)"))

    ok_all = all(ok for _, ok, _ in checks)
    _print(checks, ok_all)
    return ok_all


def _print(checks, ok_all):
    print("\n================ ST3 AUTOMATED VERIFICATION AUDIT ================")
    for name, ok, detail in checks:
        print(f"  [{'PASS' if ok else 'FAIL'}] {name:42s} | {detail}")
    print("==================================================================")
    print(f"OVERALL VERDICT: {'PASS (ALL CHECKS PASSED)' if ok_all else 'FAIL'}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", default="dev", choices=["dev", "test"])
    parser.add_argument("--zip", type=Path, default=None)
    args = parser.parse_args()
    sys.exit(0 if verify_st3_submission(args.phase, args.zip) else 1)


if __name__ == "__main__":
    main()
