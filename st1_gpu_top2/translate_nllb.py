"""GPU Pivot Translator (`facebook/nllb-200-distilled-1.3B` / `3.3B`) for Family 2 & 3.

Translates every unique non-English `(language, caption)` across train, val, and
phase inputs into English once, caching to `st1_gpu_top2/cache/nllb_en_translations.parquet`.
Deduplication by `(language, caption)` ensures 100% deterministic decoy consistency.

Usage:
  python -m st1_gpu_top2.translate_nllb --phase dev
  python -m st1_gpu_top2.translate_nllb --phase test --model facebook/nllb-200-3.3B
"""
from __future__ import annotations

import argparse
import re
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from tqdm.auto import tqdm
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from st1.data import load_st1_annotations, load_st1_phase_input
from st1_gpu_top2.config import GPU_CACHE_DIR, NLLB_LANG_CODES, detect_gpu_profile

TRANSLATION_CACHE = GPU_CACHE_DIR / "nllb_en_translations.parquet"

# ArtELingo-28 contains trailing "## ##" padding artifacts in Thai and trailing counts
# after closing quotes in Burmese/Turkish; clean ONLY the copy sent to NLLB.
_HASH_PAD_RE = re.compile(r"(?:\s*##)+\s*$")


def _clean_for_nllb(text: str) -> str:
    s = _HASH_PAD_RE.sub("", str(text)).strip()
    return s if s else str(text).strip()


def load_translation_map(cache_path: Path = TRANSLATION_CACHE) -> dict[tuple[str, str], str]:
    """Load cached `(language, caption) -> caption_en` mapping if present."""
    if not cache_path.exists():
        return {}
    df = pd.read_parquet(cache_path)
    return dict(
        zip(
            zip(df["language"].astype(str), df["caption"].astype(str)),
            df["caption_en"].astype(str),
        )
    )


def attach_english_pivots(
    df: pd.DataFrame,
    trans_map: dict[tuple[str, str], str] | None = None,
) -> list[str]:
    """Return aligned list of English pivot captions (empty string if missing)."""
    if trans_map is None:
        trans_map = load_translation_map()
    out: list[str] = []
    for lang, cap in zip(df["language"].astype(str), df["caption"].fillna("").astype(str)):
        if lang == "English":
            out.append(cap)
        else:
            out.append(trans_map.get((lang, cap), ""))
    return out


def run_nllb_translation(
    phase: str = "dev",
    model_id: str | None = None,
    batch_size: int = 64,
    max_new_tokens: int = 96,
    checkpoint_every: int = 4000,
) -> Path:
    profile = detect_gpu_profile()
    model_id = model_id or profile.nllb_model_id
    print(f"=== NLLB-200 English Pivot Translation ({model_id} | {profile.gpu_name} {profile.vram_gb:.1f}GB) ===")

    train_df, val_df = load_st1_annotations()
    phase_df = load_st1_phase_input(phase)

    all_pairs: set[tuple[str, str]] = set()
    for d in (train_df, val_df, phase_df):
        for lang, cap in zip(d["language"].astype(str), d["caption"].fillna("").astype(str)):
            all_pairs.add((lang, cap))

    existing = load_translation_map()
    # English copies directly without running NLLB
    for lang, cap in all_pairs:
        if lang == "English" and (lang, cap) not in existing:
            existing[(lang, cap)] = cap

    missing = sorted(p for p in all_pairs if p not in existing)
    print(f"Total unique (lang, caption) pairs: {len(all_pairs):,} | Cached: {len(existing):,} | Missing: {len(missing):,}")
    if not missing:
        _save_map(existing, TRANSLATION_CACHE)
        return TRANSLATION_CACHE

    t0 = time.time()
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    vocab = tokenizer.get_vocab()
    model = AutoModelForSeq2SeqLM.from_pretrained(
        model_id,
        torch_dtype=profile.dtype if profile.device == "cuda" else torch.float32,
    ).to(profile.device)
    model.eval()

    eng_token_id = tokenizer.convert_tokens_to_ids("eng_Latn")
    by_lang: dict[str, list[str]] = {}
    for lang, cap in missing:
        by_lang.setdefault(lang, []).append(cap)

    done_since_save = 0
    for lang in sorted(by_lang.keys()):
        caps = by_lang[lang]
        src_code = NLLB_LANG_CODES.get(lang, "eng_Latn")
        if src_code not in vocab:
            # Safe fallback to Swahili (Bantu) or Arabic/English if ever missing
            src_code = "swh_Latn" if "swh_Latn" in vocab else "eng_Latn"
        tokenizer.src_lang = src_code

        # Sort by length to minimize padding waste (2x+ GPU throughput boost)
        order = sorted(range(len(caps)), key=lambda i: len(caps[i]))
        pbar = tqdm(range(0, len(order), batch_size), desc=f"NLLB {lang:12s} ({src_code})", leave=False)
        for start in pbar:
            idxs = order[start : start + batch_size]
            raw_batch = [caps[i] for i in idxs]
            clean_batch = [_clean_for_nllb(c) for c in raw_batch]
            enc = tokenizer(
                clean_batch,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=160,
            ).to(profile.device)
            with torch.inference_mode():
                gen = model.generate(
                    **enc,
                    forced_bos_token_id=eng_token_id,
                    max_new_tokens=max_new_tokens,
                    num_beams=2,
                    do_sample=False,
                )
            decoded = tokenizer.batch_decode(gen, skip_special_tokens=True)
            for raw_c, en_c in zip(raw_batch, decoded):
                existing[(lang, raw_c)] = en_c.strip()
            done_since_save += len(raw_batch)
            if done_since_save >= checkpoint_every:
                _save_map(existing, TRANSLATION_CACHE)
                done_since_save = 0

    _save_map(existing, TRANSLATION_CACHE)
    print(f"Finished translating {len(missing):,} captions in {time.time() - t0:.1f}s -> {TRANSLATION_CACHE}")
    return TRANSLATION_CACHE


def _save_map(trans_map: dict[tuple[str, str], str], path: Path) -> None:
    rows = [
        {"language": lang, "caption": cap, "caption_en": en}
        for (lang, cap), en in trans_map.items()
    ]
    pd.DataFrame(rows).to_parquet(path, index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="Translate non-English ST1 captions to English via NLLB-200")
    parser.add_argument("--phase", default="dev", choices=["dev", "test"])
    parser.add_argument("--model", default=None, help="Override NLLB model ID")
    parser.add_argument("--batch_size", type=int, default=64)
    args = parser.parse_args()
    run_nllb_translation(phase=args.phase, model_id=args.model, batch_size=args.batch_size)


if __name__ == "__main__":
    main()
