"""Automated Codabench & Official Rule Verification for ST1 Submission Archives.

Verifies EVERY official SemEval-2027 Task 12 ST1 requirement:
  1. Split disjointness (zero painting overlap between train and val)
  2. Pure-pixel visual cache (zero NaNs, zero filename/title leakage)
  3. Codabench zip format (top-level predictions_text.csv + predictions_multimodal.csv)
  4. Exact row count, exact ID alignment, lowercase valid 8 emotion labels, 0 NaNs
  5. Text-only decoy consistency >= 99% (100% expected)
  6. Multimodal one-sided McNemar genuine-image-use test p < 0.05
  7. Open challenge check: Multimodal F1-Macro > Text-Only F1-Macro

Usage:
  python -m st1.verify_submission --phase dev --zip st1/results/st1_dev_submission.zip
"""
from __future__ import annotations

import argparse
import sys
import zipfile
from pathlib import Path
import numpy as np
import pandas as pd

from st1.data import (
    EMO2IDX,
    EMOTIONS,
    RESULTS_DIR,
    align_dev_real_and_decoy_pairs,
    load_st1_annotations,
    load_st1_phase_input,
)
from st1.features_visual import ST1_VISUAL_CACHE
from st1.metrics import evaluate_decoy_checks


def verify_st1_submission(phase: str = "dev", zip_path: Path | None = None) -> bool:
    if zip_path is None:
        zip_path = RESULTS_DIR / f"st1_{phase}_submission.zip"

    checks: list[tuple[str, bool, str]] = []

    # Check 1: Painting split disjointness
    train_df, val_df = load_st1_annotations()
    overlap = set(train_df["painting"]) & set(val_df["painting"])
    checks.append(("1. Train/Val Painting Disjointness", len(overlap) == 0,
                   f"train={train_df['painting'].nunique()} works, val={val_df['painting'].nunique()} works, overlap={len(overlap)}"))

    # Check 2: Pure-pixel visual cache integrity
    if ST1_VISUAL_CACHE.exists():
        npz = np.load(ST1_VISUAL_CACHE, allow_pickle=True)
        has_title = any("title" in k for k in npz.files)
        n_nans = sum(int(np.isnan(npz[k]).sum()) for k in ("clip_image", "emotion_probes", "cultural_probes", "color_texture"))
        checks.append(("2. Pure-Pixel Visual Cache", (not has_title) and (n_nans == 0),
                       f"images={len(npz['image_names']):,}, title_features={has_title}, NaNs={n_nans}"))
    else:
        checks.append(("2. Pure-Pixel Visual Cache", False, f"Missing {ST1_VISUAL_CACHE}"))

    # Check 3: Archive existence & top-level files
    if not zip_path.exists():
        checks.append(("3. Zip Exists", False, f"File not found: {zip_path}"))
        _print_report(checks)
        return False

    with zipfile.ZipFile(zip_path, "r") as zf:
        names = set(zf.namelist())
        req = {"predictions_text.csv", "predictions_multimodal.csv"}
        has_both = req.issubset(names)
        checks.append(("3. Top-Level Required CSVs", has_both, f"entries={sorted(names)}"))
        if not has_both:
            _print_report(checks)
            return False

        df_text = pd.read_csv(zf.open("predictions_text.csv"))
        df_multi = pd.read_csv(zf.open("predictions_multimodal.csv"))

    # Check 4: Exact ID alignment, headers, lowercase valid 8 labels
    phase_in = load_st1_phase_input(phase)
    valid_set = set(EMOTIONS)
    for idx_num, (tag, df_sub) in enumerate([("Text-Only", df_text), ("Multimodal", df_multi)], start=4):
        cols_ok = list(df_sub.columns) == ["id", "label"]
        len_ok = len(df_sub) == len(phase_in)
        ids_ok = len_ok and (df_sub["id"].to_numpy() == phase_in["id"].to_numpy()).all()
        nan_ok = not df_sub["label"].isna().any()
        lbl_ok = nan_ok and set(df_sub["label"].astype(str).unique()).issubset(valid_set)
        ok = cols_ok and len_ok and ids_ok and nan_ok and lbl_ok
        checks.append((f"{idx_num}. {tag} Format & Labels", ok,
                       f"rows={len(df_sub):,}/{len(phase_in):,}, cols={list(df_sub.columns)}, valid_labels={lbl_ok}"))

    # Check 6 & 7: Official Decoy Integrity Checks (on dev where gold is available)
    if phase == "dev":
        pairs = align_dev_real_and_decoy_pairs(phase_in, val_df)
        t_arr = df_text["label"].map(EMO2IDX).to_numpy(dtype=np.int64)
        m_arr = df_multi["label"].map(EMO2IDX).to_numpy(dtype=np.int64)
        audit = evaluate_decoy_checks(pairs, t_arr, m_arr)

        checks.append((
            "6. Text-Only Decoy Agreement (>=99%)",
            audit["text_decoy_pass"],
            f"{audit['text_decoy_agreement']*100:.2f}% identical across {audit['n_paired_instances']:,} real/decoy pairs",
        ))
        checks.append((
            "7. Multimodal McNemar Image Check (p<0.05)",
            audit["mcnemar_pass"],
            f"real_wins={audit['mcnemar_real_wins_n10']} vs decoy_wins={audit['mcnemar_decoy_wins_n01']} "
            f"(p={audit['mcnemar_p_value']:.3e}; real F1={audit['multi_real_f1_macro']:.4f} vs decoy F1={audit['multi_decoy_f1_macro']:.4f})",
        ))
        checks.append((
            "8. Open Challenge (Multimodal > Text-Only)",
            audit["fusion_gain_over_text"] > 0,
            f"Multi F1={audit['multi_real_f1_macro']:.4f} vs Text F1={audit['text_real_f1_macro']:.4f} "
            f"(delta={audit['fusion_gain_over_text']:+.4f})",
        ))
    else:
        # On test phase without gold, verify text-only decoy determinism directly via duplicate (lang, caption) pairs!
        grp_nuniq = pd.DataFrame({
            "language": phase_in["language"],
            "caption": phase_in["caption"],
            "pred": df_text["label"],
        }).groupby(["language", "caption"])["pred"].nunique()
        agree = float((grp_nuniq == 1).mean())
        diff_rate = float((df_text["label"] != df_multi["label"]).mean())
        checks.append(("6. Text-Only Decoy Determinism (>=99%)", agree >= 0.99, f"{agree*100:.2f}% identical across duplicate captions"))
        checks.append(("7. Multimodal Image Sensitivity", diff_rate > 0.01, f"differs from text-only on {diff_rate*100:.2f}% of rows"))

    all_pass = all(ok for _, ok, _ in checks)
    _print_report(checks, all_pass)
    return all_pass


def _print_report(checks: list[tuple[str, bool, str]], all_pass: bool = False) -> None:
    print("\n================ ST1 AUTOMATED VERIFICATION AUDIT ================")
    for name, ok, detail in checks:
        status = "PASS" if ok else "FAIL"
        print(f"  [{status}] {name:42s} | {detail}")
    print("==================================================================")
    print(f"OVERALL VERDICT: {'PASS (ALL CHECKS PASSED)' if all_pass else 'FAIL'}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify Codabench ST1 submission archive")
    parser.add_argument("--phase", default="dev", choices=["dev", "test"])
    parser.add_argument("--zip", type=Path, default=None)
    args = parser.parse_args()
    ok = verify_st1_submission(phase=args.phase, zip_path=args.zip)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
