"""Memory-safe 100% Pure-Pixel Multi-Backbone Vision Extractors (Reusable across ST1, ST2, ST3).

Extracts and caches incrementally by image_name (strictly from raw RGB pixels, zero title/filename usage):
  1. facebook/dinov2-base              -> dinov2_cls (768) + dinov2_patch (768) = 1,536-d pure self-supervised pixels
  2. google/siglip2-base-patch16-224   -> siglip2_image (768-d, 2025 captioning+self-distilled vision tower)
  3. openai/clip-vit-large-patch14     -> clip_large_image (768-d, 256 patches) + 60 high-res CLIP-L/14 zero-shot probes!
"""
from __future__ import annotations

import argparse
import gc
import os
import time
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image

os.environ["OMP_NUM_THREADS"] = "6"
os.environ["MKL_NUM_THREADS"] = "6"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

REPO_ROOT = Path(__file__).resolve().parent.parent
ANNOTATIONS_CSV = REPO_ROOT / "annotations" / "artelingo28_train_val.csv"
IMAGES_DIR = REPO_ROOT / "images"
CACHE_DIR = REPO_ROOT / "st3" / "cache"

DINOV2_CACHE = CACHE_DIR / "dinov2_base_pure_pixels.npz"
SIGLIP2_CACHE = CACHE_DIR / "siglip2_base_pure_pixels.npz"
CLIPL14_CACHE = CACHE_DIR / "clip_large14_pure_pixels.npz"


def _all_required_images(required_images: list[str] | None = None) -> set[str]:
    ann = pd.read_csv(ANNOTATIONS_CSV, usecols=["image_name"]).drop_duplicates("image_name")
    all_imgs = set(ann["image_name"].astype(str).tolist())
    if required_images is not None:
        all_imgs.update(str(x) for x in required_images)
    return all_imgs


def _l2_norm(x: np.ndarray) -> np.ndarray:
    return (x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-8)).astype(np.float32)


# ======================================================================================
# 1. DINOv2-Base (CLS 768 + Mean-Patch 768 = 1,536-d pure self-supervised pixel geometry)
# ======================================================================================
def load_or_build_dinov2_cache(required_images: list[str] | None = None) -> dict:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    all_imgs = _all_required_images(required_images)

    if DINOV2_CACHE.exists():
        data = np.load(DINOV2_CACHE, allow_pickle=True)
        cached = data["image_names"].tolist()
        missing = sorted(all_imgs - set(cached))
        if not missing:
            return {
                "image_names": np.array(cached),
                "img2idx": {im: i for i, im in enumerate(cached)},
                "dinov2_cls": data["dinov2_cls"].astype(np.float32),
                "dinov2_patch": data["dinov2_patch"].astype(np.float32),
            }
    else:
        cached = []
        missing = sorted(all_imgs)

    import torch
    from transformers import AutoImageProcessor, AutoModel

    torch.set_num_threads(6)
    mid = "facebook/dinov2-base"
    print(f"[DINOv2-Base] Extracting CLS + Mean-Patch (1,536-d) for {len(missing):,} images...", flush=True)
    proc = AutoImageProcessor.from_pretrained(mid)
    model = AutoModel.from_pretrained(mid, dtype=torch.float32).eval()

    cls_chunks, pat_chunks = [], []
    t0 = time.time()
    bs = 12
    with torch.no_grad():
        for i in range(0, len(missing), bs):
            batch_p = [IMAGES_DIR / im for im in missing[i : i + bs]]
            ims = []
            for p in batch_p:
                with Image.open(p) as raw:
                    ims.append(raw.convert("RGB"))
            inp = proc(images=ims, return_tensors="pt")
            out = model(**inp).last_hidden_state  # (B, 1 + 256, 768)
            cls_v = out[:, 0, :].cpu().numpy().astype(np.float32)
            pat_v = out[:, 1:, :].mean(dim=1).cpu().numpy().astype(np.float32)
            cls_chunks.append(_l2_norm(cls_v))
            pat_chunks.append(_l2_norm(pat_v))
            del ims, inp, out
            if (i // bs) % 20 == 0:
                gc.collect()
                print(f"  [DINOv2-Base] {min(i + bs, len(missing)):4d}/{len(missing)} ({time.time()-t0:.1f}s)", flush=True)

    del model, proc
    gc.collect()
    new_cls = np.vstack(cls_chunks)
    new_pat = np.vstack(pat_chunks)

    if cached:
        old = np.load(DINOV2_CACHE, allow_pickle=True)
        image_names = cached + missing
        dinov2_cls = np.vstack([old["dinov2_cls"], new_cls]).astype(np.float32)
        dinov2_patch = np.vstack([old["dinov2_patch"], new_pat]).astype(np.float32)
    else:
        image_names = missing
        dinov2_cls = new_cls
        dinov2_patch = new_pat

    np.savez_compressed(DINOV2_CACHE, image_names=np.array(image_names), dinov2_cls=dinov2_cls, dinov2_patch=dinov2_patch)
    print(f"[DINOv2-Base] Saved {DINOV2_CACHE} ({DINOV2_CACHE.stat().st_size / 1e6:.2f} MB)", flush=True)
    return {
        "image_names": np.array(image_names),
        "img2idx": {im: i for i, im in enumerate(image_names)},
        "dinov2_cls": dinov2_cls,
        "dinov2_patch": dinov2_patch,
    }


# ======================================================================================
# 2. SigLIP-2 Base Patch16-224 (768-d, 2025 Captioning + Self-Distilled Vision Tower)
# ======================================================================================
def load_or_build_siglip2_cache(required_images: list[str] | None = None) -> dict:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    all_imgs = _all_required_images(required_images)

    if SIGLIP2_CACHE.exists():
        data = np.load(SIGLIP2_CACHE, allow_pickle=True)
        cached = data["image_names"].tolist()
        missing = sorted(all_imgs - set(cached))
        if not missing:
            return {
                "image_names": np.array(cached),
                "img2idx": {im: i for i, im in enumerate(cached)},
                "siglip2_image": data["siglip2_image"].astype(np.float32),
            }
    else:
        cached = []
        missing = sorted(all_imgs)

    import torch
    from transformers import AutoImageProcessor, SiglipVisionModel

    torch.set_num_threads(6)
    mid = "google/siglip2-base-patch16-224"
    print(f"[SigLIP-2 Base] Extracting vision tower (768-d) for {len(missing):,} images...", flush=True)
    proc = AutoImageProcessor.from_pretrained(mid)
    model = SiglipVisionModel.from_pretrained(mid, dtype=torch.float32).eval()

    chunks = []
    t0 = time.time()
    bs = 12
    with torch.no_grad():
        for i in range(0, len(missing), bs):
            batch_p = [IMAGES_DIR / im for im in missing[i : i + bs]]
            ims = []
            for p in batch_p:
                with Image.open(p) as raw:
                    ims.append(raw.convert("RGB"))
            inp = proc(images=ims, return_tensors="pt")
            emb = model(**inp).pooler_output.cpu().numpy().astype(np.float32)
            chunks.append(_l2_norm(emb))
            del ims, inp, emb
            if (i // bs) % 20 == 0:
                gc.collect()
                print(f"  [SigLIP-2 Base] {min(i + bs, len(missing)):4d}/{len(missing)} ({time.time()-t0:.1f}s)", flush=True)

    del model, proc
    gc.collect()
    new_v = np.vstack(chunks)
    if cached:
        old = np.load(SIGLIP2_CACHE, allow_pickle=True)
        image_names = cached + missing
        siglip2_image = np.vstack([old["siglip2_image"], new_v]).astype(np.float32)
    else:
        image_names = missing
        siglip2_image = new_v

    np.savez_compressed(SIGLIP2_CACHE, image_names=np.array(image_names), siglip2_image=siglip2_image)
    print(f"[SigLIP-2 Base] Saved {SIGLIP2_CACHE} ({SIGLIP2_CACHE.stat().st_size / 1e6:.2f} MB)", flush=True)
    return {
        "image_names": np.array(image_names),
        "img2idx": {im: i for i, im in enumerate(image_names)},
        "siglip2_image": siglip2_image,
    }


# ======================================================================================
# 3. CLIP ViT-Large-Patch14 (768-d, 256 patches + 60 High-Res Zero-Shot Affect Probes!)
# ======================================================================================
def load_or_build_clipl14_cache(required_images: list[str] | None = None) -> dict:
    from st1.features_visual import CULTURAL_VISUAL_PROMPTS, EMOTION_VISUAL_PROMPTS

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    all_imgs = _all_required_images(required_images)

    if CLIPL14_CACHE.exists():
        data = np.load(CLIPL14_CACHE, allow_pickle=True)
        cached = data["image_names"].tolist()
        missing = sorted(all_imgs - set(cached))
        if not missing:
            return {
                "image_names": np.array(cached),
                "img2idx": {im: i for i, im in enumerate(cached)},
                "clip_large_image": data["clip_large_image"].astype(np.float32),
                "clip_large_emo_probes": data["clip_large_emo_probes"].astype(np.float32),
                "clip_large_cul_probes": data["clip_large_cul_probes"].astype(np.float32),
            }
    else:
        cached = []
        missing = sorted(all_imgs)

    import torch
    from transformers import CLIPModel, CLIPProcessor

    torch.set_num_threads(6)
    mid = "openai/clip-vit-large-patch14"
    print(f"[CLIP ViT-L/14] Extracting 768-d pure pixels + 60 high-res probes for {len(missing):,} images...", flush=True)
    proc = CLIPProcessor.from_pretrained(mid)
    model = CLIPModel.from_pretrained(mid, dtype=torch.float32).eval()

    with torch.no_grad():
        e_in = proc(text=EMOTION_VISUAL_PROMPTS, return_tensors="pt", padding=True, truncation=True)
        e_out = model.get_text_features(**e_in)
        emo_txt = _l2_norm((e_out if isinstance(e_out, torch.Tensor) else e_out.pooler_output).cpu().numpy())

        c_in = proc(text=CULTURAL_VISUAL_PROMPTS, return_tensors="pt", padding=True, truncation=True)
        c_out = model.get_text_features(**c_in)
        cul_txt = _l2_norm((c_out if isinstance(c_out, torch.Tensor) else c_out.pooler_output).cpu().numpy())

    chunks = []
    t0 = time.time()
    bs = 8
    with torch.no_grad():
        for i in range(0, len(missing), bs):
            batch_p = [IMAGES_DIR / im for im in missing[i : i + bs]]
            ims = []
            for p in batch_p:
                with Image.open(p) as raw:
                    ims.append(raw.convert("RGB"))
            inp = proc(images=ims, return_tensors="pt")
            out = model.get_image_features(**inp)
            emb = (out if isinstance(out, torch.Tensor) else out.pooler_output).cpu().numpy().astype(np.float32)
            chunks.append(_l2_norm(emb))
            del ims, inp, out, emb
            if (i // bs) % 25 == 0:
                gc.collect()
                print(f"  [CLIP ViT-L/14] {min(i + bs, len(missing)):4d}/{len(missing)} ({time.time()-t0:.1f}s)", flush=True)

    del model, proc
    gc.collect()
    new_v = np.vstack(chunks)
    new_e = (new_v @ emo_txt.T).astype(np.float32)
    new_c = (new_v @ cul_txt.T).astype(np.float32)

    if cached:
        old = np.load(CLIPL14_CACHE, allow_pickle=True)
        image_names = cached + missing
        clip_large_image = np.vstack([old["clip_large_image"], new_v]).astype(np.float32)
        clip_large_emo_probes = np.vstack([old["clip_large_emo_probes"], new_e]).astype(np.float32)
        clip_large_cul_probes = np.vstack([old["clip_large_cul_probes"], new_c]).astype(np.float32)
    else:
        image_names = missing
        clip_large_image = new_v
        clip_large_emo_probes = new_e
        clip_large_cul_probes = new_c

    np.savez_compressed(
        CLIPL14_CACHE,
        image_names=np.array(image_names),
        clip_large_image=clip_large_image,
        clip_large_emo_probes=clip_large_emo_probes,
        clip_large_cul_probes=clip_large_cul_probes,
    )
    print(f"[CLIP ViT-L/14] Saved {CLIPL14_CACHE} ({CLIPL14_CACHE.stat().st_size / 1e6:.2f} MB)", flush=True)
    return {
        "image_names": np.array(image_names),
        "img2idx": {im: i for i, im in enumerate(image_names)},
        "clip_large_image": clip_large_image,
        "clip_large_emo_probes": clip_large_emo_probes,
        "clip_large_cul_probes": clip_large_cul_probes,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=["dinov2", "siglip2"], choices=["dinov2", "siglip2", "clipl14"])
    args = parser.parse_args()
    if "dinov2" in args.models:
        load_or_build_dinov2_cache()
    if "siglip2" in args.models:
        load_or_build_siglip2_cache()
    if "clipl14" in args.models:
        load_or_build_clipl14_cache()


if __name__ == "__main__":
    main()
