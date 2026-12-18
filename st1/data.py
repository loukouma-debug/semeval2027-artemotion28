"""Data loading, painting-disjoint CV splits, and official ST1 dev/test input alignment."""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

REPO_ROOT = Path(__file__).resolve().parent.parent
ANNOTATIONS_CSV = REPO_ROOT / "annotations" / "artelingo28_train_val.csv"
IMAGES_DIR = REPO_ROOT / "images"
PHASE_INPUTS_DIR = REPO_ROOT / "phase_inputs"
ST1_DIR = REPO_ROOT / "st1"
CACHE_DIR = ST1_DIR / "cache"
RESULTS_DIR = ST1_DIR / "results"

EMOTIONS: list[str] = [
    "amusement",
    "anger",
    "awe",
    "contentment",
    "disgust",
    "excitement",
    "fear",
    "sadness",
]
EMO2IDX: dict[str, int] = {e: i for i, e in enumerate(EMOTIONS)}
IDX2EMO: dict[int, str] = {i: e for i, e in enumerate(EMOTIONS)}
NUM_CLASSES = len(EMOTIONS)

NO_SPACE_LANGUAGES: set[str] = {"Chinese", "Thai", "Burmese"}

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


def load_st1_annotations() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load official ST1 train and val splits (8 emotions only; excluding something else / other)."""
    raw = pd.read_csv(ANNOTATIONS_CSV)
    st1 = raw[raw["emotion"].isin(EMOTIONS)].copy()
    st1["caption"] = st1["caption"].fillna("").astype(str)
    st1["y"] = st1["emotion"].map(EMO2IDX).astype(np.int64)
    st1["region"] = st1["language"].map(LANGUAGE_REGIONS).fillna("Other")
    st1["image"] = st1["image_name"].astype(str)

    train_df = st1[st1["split"] == "train"].reset_index(drop=True)
    val_df = st1[st1["split"] == "val"].reset_index(drop=True)

    # Strict anti-leakage assertion: painting sets must be 100% disjoint
    overlap = set(train_df["painting"]) & set(val_df["painting"])
    if overlap:
        raise RuntimeError(f"Data leakage detected: {len(overlap)} overlapping paintings!")

    return train_df, val_df


def load_st1_phase_input(phase: str = "dev") -> pd.DataFrame:
    """Load official phase input file (phase_inputs/<phase>/st1_test.csv)."""
    path = PHASE_INPUTS_DIR / phase / "st1_test.csv"
    df = pd.read_csv(path)
    df["caption"] = df["caption"].fillna("").astype(str)
    df["region"] = df["language"].map(LANGUAGE_REGIONS).fillna("Other")
    return df


def make_painting_folds(train_df: pd.DataFrame, n_splits: int = 5, seed: int = 42) -> np.ndarray:
    """Assign each train row to a strictly painting-disjoint stratified fold."""
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    folds = np.zeros(len(train_df), dtype=np.int64)
    # Stratify jointly by emotion so rare classes (anger, disgust) are balanced across folds
    for fold_idx, (_, va_idx) in enumerate(sgkf.split(train_df, train_df["y"], groups=train_df["painting"])):
        folds[va_idx] = fold_idx
    return folds


def align_dev_real_and_decoy_pairs(
    dev_input: pd.DataFrame, val_df: pd.DataFrame
) -> pd.DataFrame:
    """Match official dev st1_test.csv rows with val gold labels for OFFLINE evaluation ONLY.

    Every real row in dev st1_test.csv has a unique paired decoy row sharing the exact
    (language, caption) with a different painting's image.
    Returns a DataFrame with columns:
      real_pos, decoy_pos, real_id, decoy_id, language, y_gold, real_image, decoy_image
    """
    # Build multiset count of (language, caption, image) -> list of gold y labels in val
    val_lookup: dict[tuple[str, str, str], list[int]] = {}
    for lang, cap, img, y in zip(val_df["language"], val_df["caption"], val_df["image"], val_df["y"]):
        val_lookup.setdefault((lang, cap, img), []).append(int(y))

    # Group dev_input row indices by (language, caption)
    by_lc: dict[tuple[str, str], list[int]] = {}
    for pos, (lang, cap) in enumerate(zip(dev_input["language"], dev_input["caption"])):
        by_lc.setdefault((lang, cap), []).append(pos)

    pairs: list[dict] = []
    for (lang, cap), positions in by_lc.items():
        # Match real occurrences against val_lookup
        real_candidates: list[tuple[int, int]] = []  # (pos, y_gold)
        decoy_candidates: list[int] = []
        local_counts: dict[str, int] = {}

        for pos in positions:
            img = dev_input.at[pos, "image"]
            key = (lang, cap, img)
            used = local_counts.get(img, 0)
            if key in val_lookup and used < len(val_lookup[key]):
                real_candidates.append((pos, val_lookup[key][used]))
                local_counts[img] = used + 1
            else:
                decoy_candidates.append(pos)

        # Pair each real row with its decoy row (in order)
        for k, (r_pos, y_gold) in enumerate(real_candidates):
            d_pos = decoy_candidates[k] if k < len(decoy_candidates) else -1
            pairs.append(
                {
                    "real_pos": r_pos,
                    "decoy_pos": d_pos,
                    "real_id": dev_input.at[r_pos, "id"],
                    "decoy_id": dev_input.at[d_pos, "id"] if d_pos >= 0 else "",
                    "language": lang,
                    "y_gold": y_gold,
                    "real_image": dev_input.at[r_pos, "image"],
                    "decoy_image": dev_input.at[d_pos, "image"] if d_pos >= 0 else "",
                }
            )

    return pd.DataFrame(pairs)
