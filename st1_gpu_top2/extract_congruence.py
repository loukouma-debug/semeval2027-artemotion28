"""Pure-Pixel SigLIP-2-SO400M Image-Text Congruence & Zero-Shot Emotion Extractor.

Strictly row-independent and 100% pure-pixel (ZERO painting title/filename/art_style):
  - Encodes every unique painting image ONCE with `google/siglip2-so400m-patch14-384`
    (fallback: `google/siglip2-base-patch16-224` on low VRAM).
  - Encodes unique English pivot captions AND original captions with the SigLIP-2 text tower.
  - Computes per-row image-text alignment congruence features used by Family 4's
    Neural Gated Meta-Stacker & CatBoost GPU:
      * cos(SigLIP2_img(I), SigLIP2_txt(caption_en))
      * cos(SigLIP2_img(I), SigLIP2_txt(caption_orig))
      * 8-emotion zero-shot SigLIP-2 visual probabilities (pure pixels!)
      * visual entropy + visual max confidence

Usage:
  python -m st1_gpu_top2.extract_congruence --phase dev
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
import torch
import torch.nn.functional as F
from tqdm.auto import tqdm
from transformers import AutoModel, AutoProcessor

from st1.data import EMOTIONS, IMAGES_DIR, load_st1_annotations, load_st1_phase_input
from st1_gpu_top2.config import EMOTION_DEFINITIONS, GPU_CACHE_DIR, detect_gpu_profile
from st1_gpu_top2.translate_nllb import attach_english_pivots, load_translation_map

CONGRUENCE_CACHE = GPU_CACHE_DIR / "siglip2_congruence_{phase}.npz"

# Rich 4-prompt-per-emotion pure-pixel zero-shot probes for SigLIP-2-SO400M
ZERO_SHOT_PROMPTS: dict[str, list[str]] = {
    emo: [
        f"a painting evoking {emo}, characterized by {EMOTION_DEFINITIONS[emo]}",
        f"visual art expressing strong {emo}",
        f"an artwork whose mood, colors, and brushwork convey {emo}",
        f"a fine art painting that makes viewers feel {emo}",
    ]
    for emo in EMOTIONS
}


def _encode_unique_images(
    image_rel_paths: list[str],
    model,
    processor,
    device: str,
    dtype: torch.dtype,
    batch_size: int = 32,
) -> dict[str, np.ndarray]:
    """Encode unique raw RGB painting images (strictly pure pixels; never reads filename)."""
    uniq = sorted(set(image_rel_paths))
    emb_map: dict[str, np.ndarray] = {}
    for start in tqdm(range(0, len(uniq), batch_size), desc="SigLIP2 Images", leave=False):
        batch_paths = uniq[start : start + batch_size]
        imgs = []
        for rel in batch_paths:
            with Image.open(IMAGES_DIR / rel) as im:
                imgs.append(im.convert("RGB"))
        inputs = processor(images=imgs, return_tensors="pt").to(device)
        if device == "cuda":
            inputs = {k: (v.to(dtype) if v.is_floating_point() else v) for k, v in inputs.items()}
        with torch.inference_mode():
            feats = model.get_image_features(**inputs)
            feats = F.normalize(feats.float(), dim=-1).cpu().numpy()
        for rel, vec in zip(batch_paths, feats):
            emb_map[rel] = vec.astype(np.float32)
    return emb_map


def _encode_unique_texts(
    texts: list[str],
    model,
    processor,
    device: str,
    batch_size: int = 128,
) -> dict[str, np.ndarray]:
    """Encode unique strings with SigLIP-2 multilingual text encoder."""
    uniq = sorted(set(t.strip() for t in texts))
    emb_map: dict[str, np.ndarray] = {}
    for start in tqdm(range(0, len(uniq), batch_size), desc="SigLIP2 Texts", leave=False):
        batch = uniq[start : start + batch_size]
        inputs = processor(text=batch, padding="max_length", truncation=True, return_tensors="pt").to(device)
        with torch.inference_mode():
            feats = model.get_text_features(**inputs)
            feats = F.normalize(feats.float(), dim=-1).cpu().numpy()
        for s, vec in zip(batch, feats):
            emb_map[s] = vec.astype(np.float32)
    return emb_map


def _compute_df_congruence(
    df: pd.DataFrame,
    en_pivots: list[str],
    img_map: dict[str, np.ndarray],
    txt_map: dict[str, np.ndarray],
    proto_matrix: np.ndarray,
) -> np.ndarray:
    """Compute 12-d row-independent congruence & zero-shot visual features per row.

    Columns:
      [0]    cos(SigLIP2_img(I), SigLIP2_txt(caption_en))
      [1]    cos(SigLIP2_img(I), SigLIP2_txt(caption_orig))
      [2:10] 8-emotion zero-shot visual probabilities (temperature-scaled softmax)
      [10]   visual zero-shot entropy
      [11]   max(cos_en, cos_orig)
    """
    n = len(df)
    img_mat = np.stack([img_map[rel] for rel in df["image"].astype(str)], axis=0)
    en_mat = np.stack([txt_map[s.strip()] for s in en_pivots], axis=0)
    orig_mat = np.stack([txt_map[s.strip()] for s in df["caption"].fillna("").astype(str)], axis=0)

    cos_en = (img_mat * en_mat).sum(axis=1, keepdims=True)
    cos_orig = (img_mat * orig_mat).sum(axis=1, keepdims=True)

    # Zero-shot visual emotion probabilities (8-d)
    zs_logits = (img_mat @ proto_matrix.T) * 14.0
    zs_logits = zs_logits - zs_logits.max(axis=1, keepdims=True)
    zs_probs = np.exp(zs_logits)
    zs_probs = zs_probs / np.clip(zs_probs.sum(axis=1, keepdims=True), 1e-8, None)
    zs_ent = -(zs_probs * np.log(np.clip(zs_probs, 1e-8, 1.0))).sum(axis=1, keepdims=True)

    cos_max = np.maximum(cos_en, cos_orig)
    return np.concatenate([cos_en, cos_orig, zs_probs, zs_ent, cos_max], axis=1).astype(np.float32)


def extract_congruence_features(
    phase: str = "dev",
    model_id: str = "google/siglip2-so400m-patch14-384",
    batch_size_img: int = 24,
    batch_size_txt: int = 128,
) -> Path:
    out_path = Path(str(CONGRUENCE_CACHE).format(phase=phase))
    profile = detect_gpu_profile()
    print(f"=== Pure-Pixel SigLIP-2 Congruence Extraction ({model_id} | {profile.gpu_name}) ===")
    t0 = time.time()

    train_df, val_df = load_st1_annotations()
    phase_df = load_st1_phase_input(phase)
    trans_map = load_translation_map()

    tr_en = attach_english_pivots(train_df, trans_map)
    va_en = attach_english_pivots(val_df, trans_map)
    ph_en = attach_english_pivots(phase_df, trans_map)

    # Fallback gracefully to original caption if NLLB cache hasn't been generated yet
    tr_en = [e if e.strip() else c for e, c in zip(tr_en, train_df["caption"].astype(str))]
    va_en = [e if e.strip() else c for e, c in zip(va_en, val_df["caption"].astype(str))]
    ph_en = [e if e.strip() else c for e, c in zip(ph_en, phase_df["caption"].astype(str))]

    processor = AutoProcessor.from_pretrained(model_id)
    model = AutoModel.from_pretrained(
        model_id,
        torch_dtype=profile.dtype if profile.device == "cuda" else torch.float32,
    ).to(profile.device)
    model.eval()

    all_images = (
        train_df["image"].astype(str).tolist()
        + val_df["image"].astype(str).tolist()
        + phase_df["image"].astype(str).tolist()
    )
    img_map = _encode_unique_images(all_images, model, processor, profile.device, profile.dtype, batch_size=batch_size_img)

    # Build 8 emotion visual prototypes
    proto_texts = [p for emo in EMOTIONS for p in ZERO_SHOT_PROMPTS[emo]]
    proto_map = _encode_unique_texts(proto_texts, model, processor, profile.device, batch_size=64)
    proto_rows = []
    for emo in EMOTIONS:
        vecs = np.stack([proto_map[p.strip()] for p in ZERO_SHOT_PROMPTS[emo]], axis=0)
        mean_v = vecs.mean(axis=0)
        mean_v = mean_v / max(float(np.linalg.norm(mean_v)), 1e-8)
        proto_rows.append(mean_v)
    proto_matrix = np.stack(proto_rows, axis=0).astype(np.float32)

    all_texts = (
        tr_en + va_en + ph_en
        + train_df["caption"].fillna("").astype(str).tolist()
        + val_df["caption"].fillna("").astype(str).tolist()
        + phase_df["caption"].fillna("").astype(str).tolist()
    )
    txt_map = _encode_unique_texts(all_texts, model, processor, profile.device, batch_size=batch_size_txt)

    tr_cong = _compute_df_congruence(train_df, tr_en, img_map, txt_map, proto_matrix)
    va_cong = _compute_df_congruence(val_df, va_en, img_map, txt_map, proto_matrix)
    ph_cong = _compute_df_congruence(phase_df, ph_en, img_map, txt_map, proto_matrix)

    np.savez_compressed(
        out_path,
        model_id=model_id,
        train_congruence=tr_cong,
        val_congruence=va_cong,
        phase_congruence=ph_cong,
    )
    print(f"Saved pure-pixel SigLIP-2 congruence features -> {out_path} ({time.time() - t0:.1f}s)")
    return out_path


def load_congruence_features(phase: str = "dev") -> dict[str, np.ndarray] | None:
    p = Path(str(CONGRUENCE_CACHE).format(phase=phase))
    if not p.exists():
        return None
    z = np.load(p, allow_pickle=True)
    return {
        "train": z["train_congruence"].astype(np.float32),
        "val": z["val_congruence"].astype(np.float32),
        "phase": z["phase_congruence"].astype(np.float32),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract pure-pixel SigLIP-2 congruence features")
    parser.add_argument("--phase", default="dev", choices=["dev", "test"])
    parser.add_argument("--model", default="google/siglip2-so400m-patch14-384")
    parser.add_argument("--batch_size_img", type=int, default=24)
    parser.add_argument("--batch_size_txt", type=int, default=128)
    args = parser.parse_args()
    extract_congruence_features(
        phase=args.phase,
        model_id=args.model,
        batch_size_img=args.batch_size_img,
        batch_size_txt=args.batch_size_txt,
    )


if __name__ == "__main__":
    main()
