"""Standalone verification utility for ST2 Codabench submissions."""
from __future__ import annotations

import argparse
from pathlib import Path
import pandas as pd

from st2.data import PHASE_INPUTS_DIR, REPO_ROOT
from st2.pipeline import verify_submission_zip


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify an ST2 Codabench submission zip")
    parser.add_argument("--phase", default="dev", choices=["dev", "test"])
    parser.add_argument("--zip", default=None, help="Path to zip file (defaults to st2/results/st2_<phase>_submission.zip)")
    args = parser.parse_args()

    zip_path = Path(args.zip) if args.zip else (REPO_ROOT / "st2" / "results" / f"st2_{args.phase}_submission.zip")
    input_csv = PHASE_INPUTS_DIR / args.phase / "st2_test.csv"
    test_df = pd.read_csv(input_csv)
    verify_submission_zip(zip_path, test_df)

    import zipfile
    with zipfile.ZipFile(zip_path, "r") as zf:
        with zf.open("predictions.csv") as fh:
            sub = pd.read_csv(fh)

    print(f"PASS: {zip_path} is valid for Codabench ST2 ({args.phase} phase)")
    print(f"  Rows            : {len(sub):,}")
    print(f"  Unique artworks : {sub['painting'].nunique():,}")
    print(f"  Source languages: {sub['source_language'].nunique()}")
    print(f"  Target languages: {sub['target_language'].nunique()}")
    print(f"  p_positive stats: min={sub['p_positive'].min():.4f}, mean={sub['p_positive'].mean():.4f}, median={sub['p_positive'].median():.4f}, max={sub['p_positive'].max():.4f}")


if __name__ == "__main__":
    main()
