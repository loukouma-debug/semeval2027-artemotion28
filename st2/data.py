"""Data loading, painting-to-image resolution, and source count recovery for ST2."""
from __future__ import annotations

import os
import re
from pathlib import Path
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
ANNOTATIONS_CSV = REPO_ROOT / "annotations" / "artelingo28_train_val.csv"
IMAGES_DIR = REPO_ROOT / "images"
PHASE_INPUTS_DIR = REPO_ROOT / "phase_inputs"

POSITIVE_EMOTIONS = {"amusement", "awe", "contentment", "excitement"}
NEGATIVE_EMOTIONS = {"anger", "disgust", "fear", "sadness"}
EIGHT_EMOTIONS = sorted(POSITIVE_EMOTIONS | NEGATIVE_EMOTIONS)
MIN_ANNOTATORS = 5

LANGUAGE_REGIONS: dict[str, str] = {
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

LANGUAGE_FAMILIES: dict[str, str] = {
    "Hausa": "Afroasiatic",
    "Arabic": "Afroasiatic",
    "Darija": "Afroasiatic",
    "Igbo": "Niger_Congo_Volta",
    "Yoruba": "Niger_Congo_Volta",
    "Swahili": "Bantu",
    "Kinyarwanda": "Bantu",
    "Emakhuwa": "Bantu",
    "IsiZulu": "Bantu_Southern",
    "IsiXhosa": "Bantu_Southern",
    "Setswana": "Bantu_Southern",
    "IsiNdebele": "Bantu_Southern",
    "Turkish": "Turkic",
    "Kazakh": "Turkic",
    "Kyrgyz": "Turkic",
    "Uzbek": "Turkic",
    "Hindi": "Indo_Aryan",
    "Urdu": "Indo_Aryan",
    "Tamil": "Dravidian",
    "Indonesian": "Austronesian",
    "Malay": "Austronesian",
    "Tagalog": "Austronesian",
    "Burmese": "Sino_Tibetan",
    "Chinese": "Sino_Tibetan",
    "Thai": "Kra_Dai",
    "Vietnamese": "Austroasiatic",
    "Korean": "Koreanic",
    "English": "Germanic",
}


def load_annotations(csv_path: Path = ANNOTATIONS_CSV) -> pd.DataFrame:
    """Load raw annotations, normalize language casing, and filter to binary-mappable emotions."""
    df = pd.read_csv(csv_path)
    df["language"] = (
        df["language"]
        .astype(str)
        .str.strip()
        .replace({"arabic": "Arabic", "chinese": "Chinese", "english": "English"})
    )
    df["painting"] = df["painting"].astype(str).str.strip()
    df["image_name"] = df["image_name"].astype(str).str.strip()
    df["emotion"] = df["emotion"].astype(str).str.strip().str.lower()
    df = df[df["emotion"].isin(POSITIVE_EMOTIONS | NEGATIVE_EMOTIONS)].copy()
    df["positive"] = df["emotion"].isin(POSITIVE_EMOTIONS).astype(np.int32)
    return df


def aggregate_shares(df: pd.DataFrame, min_annotators: int = MIN_ANNOTATORS) -> pd.DataFrame:
    """Aggregate positive counts k and annotator counts n per (painting, language)."""
    shares = (
        df.groupby(["painting", "language"], as_index=False)["positive"]
        .agg(k="sum", n="size")
    )
    if min_annotators > 1:
        shares = shares[shares["n"] >= min_annotators].copy()
    shares["p"] = shares["k"] / shares["n"]
    return shares.reset_index(drop=True)


def build_painting_catalog(images_dir: Path = IMAGES_DIR, annotations_df: pd.DataFrame | None = None) -> pd.DataFrame:
    """Build a leak-free catalog mapping `painting` -> image_relpath, art_style, artist, clean_title.

    Everything here is derived solely from the image filename/folder structure on disk
    (plus optional st3_test.csv image paths if present), so it works identically for
    train, val, and unseen evaluation paintings.
    """
    records: dict[str, dict[str, str]] = {}
    for root, _dirs, files in os.walk(images_dir):
        for fname in files:
            if fname.startswith(".") or not fname.lower().endswith((".jpg", ".jpeg", ".png", ".webp")):
                continue
            stem = os.path.splitext(fname)[0]
            full_path = os.path.join(root, fname)
            rel_path = os.path.relpath(full_path, images_dir)
            parts = Path(rel_path).parts
            art_style = parts[0] if len(parts) > 1 else "Unknown"
            records[stem] = {
                "painting": stem,
                "image_name": rel_path,
                "art_style": art_style,
            }

    if annotations_df is not None:
        for row in annotations_df[["painting", "image_name", "art_style"]].drop_duplicates().itertuples(index=False):
            if row.painting not in records:
                records[row.painting] = {
                    "painting": row.painting,
                    "image_name": row.image_name,
                    "art_style": row.art_style,
                }

    cat = pd.DataFrame(list(records.values()))
    cat["artist"] = cat["painting"].str.split("_").str[0]

    def parse_title(painting_id: str, style: str) -> str:
        parts = painting_id.split("_", 1)
        artist_txt = parts[0].replace("-", " ")
        raw_title = parts[1] if len(parts) > 1 else parts[0]
        raw_title = re.sub(r"\(\d+\)$", "", raw_title)
        raw_title = re.sub(r"-\d{3,4}(-\d+)?$", "", raw_title)
        title_txt = raw_title.replace("-", " ").strip()
        style_txt = style.replace("_", " ")
        return f"a {style_txt} artwork titled '{title_txt}' by {artist_txt}"

    cat["prompt_description"] = [
        parse_title(p, s) for p, s in zip(cat["painting"], cat["art_style"])
    ]
    return cat.sort_values("painting").reset_index(drop=True)


def infer_source_counts(p_values: np.ndarray, max_n: int = 15, tol: float = 2e-5) -> tuple[np.ndarray, np.ndarray]:
    """Infer minimal integer counts (k, n) with n >= 5 matching rounded `source_p_positive`.

    In ArtEmotion-28 ST2, >90% of eligible pairs have n=5 and ~8% have n=6.
    Recovering the smallest n in [5, max_n] such that |k/n - p| <= tol recovers
    the true denominator on >98.5% of pairs (e.g. 0.666667 -> 4/6, 0.714286 -> 5/7).
    """
    p_arr = np.asarray(p_values, dtype=np.float64)
    n_out = np.full(len(p_arr), 5, dtype=np.float64)
    k_out = np.round(5.0 * p_arr)
    matched = np.zeros(len(p_arr), dtype=bool)

    for n_cand in range(MIN_ANNOTATORS, max_n + 1):
        rem = ~matched
        if not np.any(rem):
            break
        k_cand = np.round(p_arr[rem] * n_cand)
        err = np.abs(k_cand / n_cand - p_arr[rem])
        ok = err <= tol
        idx = np.flatnonzero(rem)[ok]
        n_out[idx] = float(n_cand)
        k_out[idx] = k_cand[ok]
        matched[idx] = True

    # Fallback if a larger denominator occurred
    if not np.all(matched):
        rem = ~matched
        n_out[rem] = 5.0
        k_out[rem] = 5.0 * p_arr[rem]

    return k_out, n_out


def fit_lang_n_priors(shares_df: pd.DataFrame, max_n: int = 15) -> dict[str, dict[int, float]]:
    """Estimate empirical per-language denominator distribution P(n | language) strictly from train shares."""
    priors: dict[str, dict[int, float]] = {}
    global_vc = shares_df["n"].astype(int).value_counts()
    global_tot = float(global_vc.sum())
    global_dist = {int(n): float(c) / global_tot for n, c in global_vc.items() if MIN_ANNOTATORS <= int(n) <= max_n}
    priors["__GLOBAL__"] = global_dist

    for lang, grp in shares_df.groupby("language"):
        vc = grp["n"].astype(int).value_counts()
        tot = float(vc.sum())
        dist: dict[int, float] = {}
        # Gentle shrinkage (kappa=5) toward global distribution only for very rare languages
        kappa = 5.0 if tot < 30 else 0.5
        all_ns = set(global_dist.keys()) | {int(n) for n in vc.index if MIN_ANNOTATORS <= int(n) <= max_n}
        for n_val in sorted(all_ns):
            c_l = float(vc.get(n_val, 0))
            p_g = global_dist.get(n_val, 0.0)
            p_n = (c_l + kappa * p_g) / (tot + kappa)
            if p_n > 1e-6:
                dist[n_val] = p_n
        s = sum(dist.values())
        priors[str(lang)] = {k: v / s for k, v in dist.items()}
    return priors


def infer_source_counts_bayes(
    p_values: np.ndarray,
    languages: list[str] | np.ndarray | None = None,
    lang_n_priors: dict[str, dict[int, float]] | None = None,
    max_n: int = 15,
    tol: float = 2e-5,
) -> tuple[np.ndarray, np.ndarray]:
    """Infer Bayesian expected annotator counts (E[k], E[n]) given (language, source_p_positive).

    For languages with strictly n=5 in train (e.g., Yoruba, Igbo, Hausa, Swahili, Korean),
    returns exact n=5; for languages with n in [5..11] (e.g., Hindi, Chinese, English),
    computes E[n | lang, p] over all integer denominators compatible with p!
    """
    if languages is None or lang_n_priors is None:
        return infer_source_counts(p_values, max_n=max_n, tol=tol)

    p_arr = np.asarray(p_values, dtype=np.float64)
    n_out = np.zeros(len(p_arr), dtype=np.float64)
    k_out = np.zeros(len(p_arr), dtype=np.float64)
    g_dist = lang_n_priors.get("__GLOBAL__", {5: 0.90, 6: 0.08, 7: 0.02})

    for i, (p_val, lang) in enumerate(zip(p_arr, languages)):
        dist = lang_n_priors.get(str(lang), g_dist)
        w_sum = 0.0
        n_acc = 0.0
        for n_cand, prob_n in dist.items():
            k_cand = round(p_val * n_cand)
            if abs(k_cand / n_cand - p_val) <= tol:
                w_sum += prob_n
                n_acc += prob_n * n_cand
        if w_sum > 0.0:
            n_exp = n_acc / w_sum
            n_out[i] = n_exp
            k_out[i] = p_val * n_exp
        else:
            kf, nf = infer_source_counts(np.array([p_val]), max_n=max_n, tol=tol)
            k_out[i] = kf[0]
            n_out[i] = nf[0]
    return k_out, n_out
