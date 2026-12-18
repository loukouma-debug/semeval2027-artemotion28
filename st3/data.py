"""Data loading, painting-disjoint CV splits, and official ST3 dev/test preparation."""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

REPO_ROOT = Path(__file__).resolve().parent.parent
ANNOTATIONS_CSV = REPO_ROOT / "annotations" / "artelingo28_train_val.csv"
IMAGES_DIR = REPO_ROOT / "images"
PHASE_INPUTS_DIR = REPO_ROOT / "phase_inputs"
ST3_DIR = REPO_ROOT / "st3"
CACHE_DIR = ST3_DIR / "cache"
RESULTS_DIR = ST3_DIR / "results"

POSITIVE_EMOTIONS = {"amusement", "awe", "contentment", "excitement"}
NEGATIVE_EMOTIONS = {"anger", "disgust", "fear", "sadness"}
BINARY_EMOTIONS = POSITIVE_EMOTIONS | NEGATIVE_EMOTIONS
EIGHT_EMOTIONS = sorted(BINARY_EMOTIONS)
POS_EMO_INDICES = [EIGHT_EMOTIONS.index(e) for e in sorted(POSITIVE_EMOTIONS)]
MIN_EVAL_ANNOTATORS = 5

AFRICAN_11_SUBREGIONS: dict[str, str] = {
    "Hausa": "West_Africa",
    "Igbo": "West_Africa",
    "Yoruba": "West_Africa",
    "Swahili": "East_Africa",
    "Kinyarwanda": "East_Africa",
    "Emakhuwa": "East_Africa",
    "IsiZulu": "South_Africa",
    "IsiXhosa": "South_Africa",
    "Setswana": "South_Africa",
    "IsiNdebele": "South_Africa",
    "Darija": "North_Africa",
}
AFRICAN_11_SET: set[str] = set(AFRICAN_11_SUBREGIONS.keys())

LANGUAGE_REGIONS: dict[str, str] = {
    **AFRICAN_11_SUBREGIONS,
    "Arabic": "Middle_East",
    "Turkish": "Middle_East",
    "Hindi": "South_Asia",
    "Tamil": "South_Asia",
    "Urdu": "South_Asia",
    "Kazakh": "Central_Asia",
    "Kyrgyz": "Central_Asia",
    "Uzbek": "Central_Asia",
    "Burmese": "Southeast_Asia",
    "Indonesian": "Southeast_Asia",
    "Malay": "Southeast_Asia",
    "Tagalog": "Southeast_Asia",
    "Thai": "Southeast_Asia",
    "Vietnamese": "Southeast_Asia",
    "Chinese": "East_Asia",
    "Korean": "East_Asia",
    "English": "Western",
}


def load_st3_tables() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load aggregated (painting, language) binary sentiment counts for train (ALL n>=1) and val (n>=5 gold)."""
    raw = pd.read_csv(ANNOTATIONS_CSV)
    raw["language"] = raw["language"].replace({"arabic": "Arabic", "chinese": "Chinese", "english": "English"})
    df = raw[raw["emotion"].isin(BINARY_EMOTIONS)].copy()
    df["positive"] = df["emotion"].isin(POSITIVE_EMOTIONS).astype(np.int64)
    df["image"] = df["image_name"].astype(str).str.strip()

    agg = (
        df.groupby(["split", "painting", "image", "art_style", "language"], as_index=False)["positive"]
        .agg(k="sum", n="size")
    )
    agg["p_positive"] = agg["k"] / agg["n"]
    agg["region"] = agg["language"].map(LANGUAGE_REGIONS).fillna("Other")
    agg["is_african"] = agg["language"].isin(AFRICAN_11_SET)
    agg["eligible_eval"] = agg["n"] >= MIN_EVAL_ANNOTATORS

    train_all = agg[agg["split"] == "train"].reset_index(drop=True)
    val_all = agg[(agg["split"] == "val") & agg["eligible_eval"]].reset_index(drop=True)

    overlap = set(train_all["painting"]) & set(val_all["painting"])
    if overlap:
        raise RuntimeError(f"Data leakage detected: {len(overlap)} overlapping paintings!")

    return train_all, val_all


def load_st3_auxiliary_train_targets() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load strictly-TRAIN 8-emotion counts per (painting, language) + painting-level style/genre.

    Used ONLY as richer multi-task supervision targets during training (never as test inputs!).
    """
    raw = pd.read_csv(ANNOTATIONS_CSV)
    raw["language"] = raw["language"].replace({"arabic": "Arabic", "chinese": "Chinese", "english": "English"})
    df = raw[(raw["split"] == "train") & raw["emotion"].isin(BINARY_EMOTIONS)].copy()
    df["image"] = df["image_name"].astype(str).str.strip()

    emo_counts = (
        df.groupby(["image", "language", "emotion"])
        .size()
        .unstack(fill_value=0)
        .reindex(columns=EIGHT_EMOTIONS, fill_value=0)
        .reset_index()
    )
    meta_cols = ["image", "art_style"]
    if "genre" in df.columns:
        meta_cols.append("genre")
    paint_meta = df[meta_cols].drop_duplicates("image").reset_index(drop=True)
    if "genre" not in paint_meta.columns:
        paint_meta["genre"] = "unknown"
    paint_meta["art_style"] = paint_meta["art_style"].fillna("unknown").astype(str)
    paint_meta["genre"] = paint_meta["genre"].fillna("unknown").astype(str)
    return emo_counts, paint_meta


def load_st3_phase_input(phase: str = "dev") -> pd.DataFrame:
    """Load official phase_inputs/<phase>/st3_test.csv."""
    path = PHASE_INPUTS_DIR / phase / "st3_test.csv"
    df = pd.read_csv(path)
    df["image"] = df["image"].astype(str).str.strip()
    df["region"] = df["language"].map(LANGUAGE_REGIONS).fillna("Other")
    df["is_african"] = df["language"].isin(AFRICAN_11_SET)
    return df


def make_painting_folds(paintings: np.ndarray | list[str], n_splits: int = 5, seed: int = 42) -> dict[str, int]:
    """Strictly painting-disjoint 5-fold split mapping each unique painting -> fold index."""
    uniq = np.array(sorted(set(paintings)))
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    p2f: dict[str, int] = {}
    for f, (_, va_idx) in enumerate(kf.split(uniq)):
        for p in uniq[va_idx]:
            p2f[str(p)] = f
    return p2f
