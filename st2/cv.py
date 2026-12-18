"""Painting-level Stratified Group K-Fold and Revealed/Hidden Split Simulator for ST2.

Mirrors the exact data generation process of `phase_inputs/dev/st2_test.csv`:
  - Splits are strictly disjoint at the painting level.
  - Within each held-out painting with L >= 2 eligible (n >= 5) languages,
    languages are partitioned into floor(L/2) revealed sources S and ceil(L/2)
    hidden targets T, forming the Cartesian product S x T.
  - Using complementary partitions (S, T) and (T, S) across R repeats ensures
    every eligible (painting, language) pair is evaluated out-of-fold as a
    hidden target with low Monte Carlo variance.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold


def make_painting_folds(
    shares_df: pd.DataFrame,
    catalog_df: pd.DataFrame,
    n_splits: int = 5,
    seed: int = 42,
) -> dict[str, int]:
    """Assign each painting in `shares_df` to one of `n_splits` folds, stratified by art_style."""
    paintings = pd.DataFrame({"painting": sorted(shares_df["painting"].unique())})
    paintings = paintings.merge(catalog_df[["painting", "art_style"]], on="painting", how="left")
    paintings["art_style"] = paintings["art_style"].fillna("Unknown")

    # Merge rare styles (< n_splits) into 'Other' solely for stratification bucket
    style_counts = paintings["art_style"].value_counts()
    rare_styles = set(style_counts[style_counts < n_splits].index)
    strat_label = paintings["art_style"].where(~paintings["art_style"].isin(rare_styles), "Other_Style")
    # If 'Other_Style' itself still has < n_splits members, fall back to KFold-safe dummy label
    if (strat_label == "Other_Style").sum() < n_splits and (strat_label == "Other_Style").sum() > 0:
        most_common = style_counts.index[0]
        strat_label = strat_label.replace({"Other_Style": most_common})

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    fold_map: dict[str, int] = {}
    for fold_idx, (_, val_idx) in enumerate(skf.split(paintings, strat_label)):
        for p in paintings.iloc[val_idx]["painting"]:
            fold_map[p] = int(fold_idx)
    return fold_map


def simulate_st2_triples(
    shares_df: pd.DataFrame,
    n_repeats: int = 2,
    seed: int = 42,
    public_only_as_source: bool = False,
) -> pd.DataFrame:
    """Simulate realistic ST2 revealed/hidden evaluation instances from `shares_df`.

    For each repeat r in 0..n_repeats-1:
      - If public_only_as_source is False (matches `dev` phase):
        Generates BOTH partition (S, T) with |S| = floor(L/2) AND its complement
        (T_sub, S) so every language is scored as target.
      - If public_only_as_source is True (matches final `test` phase where
        English, Arabic, Chinese may be sources but never targets):
        Places any present {English, Arabic, Chinese} in S first, and splits remaining
        languages into additional revealed sources and hidden targets.

    Each simulated scenario gets a unique `scenario_id` (e.g. `<painting>__r0a`)
    so multi-source aggregation operates strictly within one revealed/hidden draw
    without leaking across draws!
    """
    rng = np.random.default_rng(seed)
    public_langs = {"Arabic", "Chinese", "English"}
    rows: list[dict] = []

    for painting, grp in shares_df.groupby("painting", sort=True):
        if len(grp) < 2:
            continue
        langs = grp["language"].to_numpy()
        ks = grp["k"].to_numpy(dtype=np.float64)
        ns = grp["n"].to_numpy(dtype=np.float64)
        ps = np.round(ks / ns, 6)
        L = len(langs)

        for r in range(n_repeats):
            perm = rng.permutation(L)
            if not public_only_as_source:
                m = max(1, L // 2)
                splits = [
                    (f"{painting}__r{r}a", perm[:m], perm[m:]),
                ]
                if L - m >= 1 and m >= 1:
                    # Complementary partition so the first m languages are also tested as targets
                    splits.append((f"{painting}__r{r}b", perm[m:], perm[:m]))
            else:
                pub_idx = [i for i in perm if langs[i] in public_langs]
                non_pub_idx = [i for i in perm if langs[i] not in public_langs]
                if len(non_pub_idx) == 0:
                    continue
                target_m = max(1, L // 2)
                need_extra_src = max(0, target_m - len(pub_idx))
                # Ensure at least 1 hidden target remains
                need_extra_src = min(need_extra_src, max(0, len(non_pub_idx) - 1))
                src_idx = np.array(pub_idx + non_pub_idx[:need_extra_src], dtype=int)
                tgt_idx = np.array(non_pub_idx[need_extra_src:], dtype=int)
                if len(src_idx) == 0 or len(tgt_idx) == 0:
                    continue
                splits = [(f"{painting}__t{r}", src_idx, tgt_idx)]

            for scenario_id, s_idx, t_idx in splits:
                for si in s_idx:
                    for ti in t_idx:
                        rows.append(
                            {
                                "scenario_id": scenario_id,
                                "painting": painting,
                                "source_language": langs[si],
                                "target_language": langs[ti],
                                "source_p_positive": float(ps[si]),
                                "k_target": float(ks[ti]),
                                "n_target": float(ns[ti]),
                            }
                        )

    return pd.DataFrame(rows)
