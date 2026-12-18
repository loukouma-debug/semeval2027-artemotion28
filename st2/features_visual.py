"""Visual and multimodal artwork feature extraction & caching for ST2.

Extracts and caches per painting (incrementally extensible when test images arrive):
  1. `clip_image` (512-d L2-normalized OpenAI CLIP ViT-B/32 image embedding)
  2. `clip_title` (512-d L2-normalized OpenAI CLIP ViT-B/32 text embedding of style + parsed title/artist)
  3. `clip_probes` (28-d zero-shot CLIP cosine scores across the 8 emotions + 20 cross-cultural visual triggers)
  4. `color_features` (16-d computational aesthetics: luminance quantiles, contrast, saturation,
     warm/cool/red/dark ratios, Hasler-Susstrunk colorfulness, spatial gradient energy, aspect ratio)
"""
from __future__ import annotations

import os
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image

from st2.data import IMAGES_DIR, REPO_ROOT

CLIP_MODEL_NAME = "openai/clip-vit-base-patch32"
DEFAULT_CACHE_PATH = REPO_ROOT / "st2" / "cache" / "visual_features.npz"

CULTURAL_AFFECT_PROBES: list[str] = [
    # 8 core ArtELingo emotion concepts
    "a funny amusing playful humorous painting that makes people laugh",
    "a majestic awe-inspiring breathtaking sublime masterpiece",
    "a peaceful calm serene comforting painting full of contentment",
    "an exciting vibrant energetic thrilling dynamic scene",
    "an angry aggressive furious hostile conflict scene",
    "a disgusting repulsive unpleasant grotesque disturbing image",
    "a scary frightening terrifying dangerous fearful scene",
    "a sad sorrowful grieving tragic heartbreaking painting",
    # 20 cross-cultural interpretation & divergence triggers
    "a joyful festive celebration dance music happy crowd",
    "a sunny pastoral nature landscape with blooming flowers and trees",
    "warm loving family tenderness mother and safe resting child",
    "poverty hardship destitute people sleeping on a cold floor in danger of illness",
    "sickness injury suffering deathbed mourning funeral grief",
    "war battle violence blood weapons cruelty execution",
    "dark ominous night storm shadow monster nightmare horror",
    "nude naked human body sensual erotic intimate romance",
    "christian biblical religious iconography crucifixion saint angel",
    "sacred spiritual prayer temple ritual devotion",
    "wealthy aristocratic royal luxury formal portrait palace",
    "humble rural peasant laborers farming village daily work",
    "lonely solitary figure quiet melancholy isolation",
    "abstract geometric color field minimal shapes modern art",
    "chaotic surreal bizarre distorted dreamlike unsettling figures",
    "gentle animals birds horses peaceful countryside",
    "calm sea harbor boats water reflection golden sunset",
    "bleak freezing winter snow ice barren cold landscape",
    "skull skeleton decay ruins mortality macabre darkness",
    "colorful harmonious still life bouquet fruit bowl on a table",
]


def _unwrap_tensor(output):
    import torch
    if isinstance(output, torch.Tensor):
        return output
    if hasattr(output, "pooler_output") and output.pooler_output is not None:
        return output.pooler_output
    if hasattr(output, "image_embeds") and output.image_embeds is not None:
        return output.image_embeds
    if hasattr(output, "text_embeds") and output.text_embeds is not None:
        return output.text_embeds
    raise TypeError(f"Unsupported CLIP output type: {type(output)}")


def compute_color_aesthetics(pil_img: Image.Image) -> np.ndarray:
    """Compute 16 interpretable color, luminance, contrast, and complexity statistics."""
    w, h = pil_img.size
    aspect_log = float(np.log(max(w, 1) / max(h, 1)))

    small = pil_img.resize((128, 128), Image.Resampling.BILINEAR)
    rgb = np.asarray(small, dtype=np.float32) / 255.0
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]

    lum = 0.2126 * r + 0.7152 * g + 0.0722 * b
    lum_mean = float(np.mean(lum))
    lum_std = float(np.std(lum))
    lum_p10, lum_p90 = [float(x) for x in np.percentile(lum, [10, 90])]
    lum_dyn = lum_p90 - lum_p10
    dark_frac = float(np.mean(lum < 0.20))
    bright_frac = float(np.mean(lum > 0.80))

    c_max = np.maximum(np.maximum(r, g), b)
    c_min = np.minimum(np.minimum(r, g), b)
    delta = c_max - c_min
    sat = np.where(c_max > 1e-5, delta / np.maximum(c_max, 1e-5), 0.0)
    sat_mean = float(np.mean(sat))
    sat_std = float(np.std(sat))

    red_dom = float(np.mean(r - 0.5 * (g + b)))
    blue_dom = float(np.mean(b - 0.5 * (r + g)))
    warm_frac = float(np.mean((r > b + 0.10) & (sat > 0.20)))
    cool_frac = float(np.mean((b > r + 0.08) & (sat > 0.15)))

    rg = r - g
    yb = 0.5 * (r + g) - b
    colorfulness = float(
        np.sqrt(np.var(rg) + np.var(yb)) + 0.3 * np.sqrt(np.mean(rg) ** 2 + np.mean(yb) ** 2)
    )

    gx = np.abs(np.diff(lum, axis=1)).mean()
    gy = np.abs(np.diff(lum, axis=0)).mean()
    grad_energy = float(0.5 * (gx + gy))

    return np.array(
        [
            lum_mean,
            lum_std,
            lum_p10,
            lum_p90,
            lum_dyn,
            dark_frac,
            bright_frac,
            sat_mean,
            sat_std,
            red_dom,
            blue_dom,
            warm_frac,
            cool_frac,
            colorfulness,
            grad_energy,
            aspect_log,
        ],
        dtype=np.float32,
    )


def _attach_siglip_if_available(
    bundle: dict[str, np.ndarray], catalog_df: pd.DataFrame
) -> dict[str, np.ndarray]:
    """Attach ALL available cached pure-pixel vision backbones (SigLIP, SigLIP-2, DINOv2, CLIP-L/14)."""
    out = dict(bundle)
    p2img = dict(zip(catalog_df["painting"].astype(str), catalog_df["image_name"].astype(str)))
    paintings = [str(p) for p in bundle["paintings"].tolist()]
    req_imgs = [p2img[p] for p in paintings if p in p2img]

    def _align_block(img2idx: dict[str, int], mat: np.ndarray, l2: bool = True) -> np.ndarray | None:
        dim = mat.shape[1]
        aligned = np.zeros((len(paintings), dim), dtype=np.float32)
        matched = 0
        for i, p in enumerate(paintings):
            im = p2img.get(p)
            if im is not None and im in img2idx:
                v = mat[img2idx[im]].astype(np.float32)
                if l2:
                    v = v / (np.linalg.norm(v) + 1e-8)
                aligned[i] = v
                matched += 1
        return aligned if matched == len(paintings) else None

    # 1. SigLIP ViT-B/16 (768-d)
    sig_cache = REPO_ROOT / "st3" / "cache" / "siglip_pure_pixels.npz"
    if sig_cache.exists():
        from st3.extract_siglip import load_or_build_siglip_cache

        sig_bank = load_or_build_siglip_cache(required_images=req_imgs)
        a = _align_block(sig_bank["img2idx"], sig_bank["siglip_image"], l2=True)
        if a is not None:
            out["siglip_image"] = a

    # 2. SigLIP-2 Base Patch16-224 (768-d)
    sig2_cache = REPO_ROOT / "st3" / "cache" / "siglip2_base_pure_pixels.npz"
    if sig2_cache.exists():
        from st3.extract_vision_pro import load_or_build_siglip2_cache

        s2_bank = load_or_build_siglip2_cache(required_images=req_imgs)
        a = _align_block(s2_bank["img2idx"], s2_bank["siglip2_image"], l2=True)
        if a is not None:
            out["siglip2_image"] = a

    # 3. DINOv2-Base CLS (768-d) + Mean-Patch (768-d)
    dino_cache = REPO_ROOT / "st3" / "cache" / "dinov2_base_pure_pixels.npz"
    if dino_cache.exists():
        from st3.extract_vision_pro import load_or_build_dinov2_cache

        d_bank = load_or_build_dinov2_cache(required_images=req_imgs)
        ac = _align_block(d_bank["img2idx"], d_bank["dinov2_cls"], l2=True)
        ap = _align_block(d_bank["img2idx"], d_bank["dinov2_patch"], l2=True)
        if ac is not None and ap is not None:
            out["dinov2_cls"] = ac
            out["dinov2_patch"] = ap

    # 4. Optional CLIP ViT-L/14 (768-d + 60 high-res affect probes)
    cl14_cache = REPO_ROOT / "st3" / "cache" / "clip_large14_pure_pixels.npz"
    if cl14_cache.exists():
        from st3.extract_vision_pro import load_or_build_clipl14_cache

        l14_bank = load_or_build_clipl14_cache(required_images=req_imgs)
        ai = _align_block(l14_bank["img2idx"], l14_bank["clip_large_image"], l2=True)
        ae = _align_block(l14_bank["img2idx"], l14_bank["clip_large_emo_probes"], l2=False)
        ac = _align_block(l14_bank["img2idx"], l14_bank["clip_large_cul_probes"], l2=False)
        if ai is not None and ae is not None and ac is not None:
            out["clip_large_image"] = ai
            out["clip_large_emo_probes"] = ae
            out["clip_large_cul_probes"] = ac

    return out


def load_or_extract_visual_features(
    catalog_df: pd.DataFrame,
    images_dir: Path = IMAGES_DIR,
    cache_path: Path = DEFAULT_CACHE_PATH,
    batch_size: int = 16,
) -> dict[str, np.ndarray]:
    """Load cached visual features or extract any missing paintings incrementally."""
    needed_paintings = catalog_df["painting"].tolist()
    cached_map: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}

    if cache_path.exists():
        data = np.load(cache_path, allow_pickle=False)
        req_keys = {"paintings", "clip_image", "clip_title", "clip_probes", "color_features"}
        if (
            req_keys.issubset(data.files)
            and data["clip_probes"].shape[1] == len(CULTURAL_AFFECT_PROBES)
            and data["color_features"].shape[1] == 16
        ):
            c_paintings = [str(p) for p in data["paintings"].tolist()]
            if set(needed_paintings) <= set(c_paintings):
                return _attach_siglip_if_available(
                    {
                        "paintings": data["paintings"],
                        "clip_image": data["clip_image"],
                        "clip_title": data["clip_title"],
                        "clip_probes": data["clip_probes"],
                        "color_features": data["color_features"],
                    },
                    catalog_df,
                )
            for idx, p_name in enumerate(c_paintings):
                cached_map[p_name] = (
                    data["clip_image"][idx],
                    data["clip_title"][idx],
                    data["clip_probes"][idx],
                    data["color_features"][idx],
                )

    missing_df = catalog_df[~catalog_df["painting"].isin(cached_map.keys())].reset_index(drop=True)
    if len(missing_df) > 0:
        import torch
        from transformers import CLIPModel, CLIPProcessor

        num_threads = min(os.cpu_count() or 4, 6)
        torch.set_num_threads(num_threads)
        device = "cuda" if torch.cuda.is_available() else "cpu"

        print(f"[visual] Extracting CLIP + aesthetic features for {len(missing_df)} artworks on {device}...", flush=True)
        model = CLIPModel.from_pretrained(CLIP_MODEL_NAME).to(device).eval()
        processor = CLIPProcessor.from_pretrained(CLIP_MODEL_NAME)

        with torch.no_grad():
            probe_inputs = processor(text=CULTURAL_AFFECT_PROBES, return_tensors="pt", padding=True, truncation=True).to(device)
            probe_emb = _unwrap_tensor(model.get_text_features(**probe_inputs))
            probe_emb = torch.nn.functional.normalize(probe_emb, dim=-1).cpu().numpy().astype(np.float32)

        for start in range(0, len(missing_df), batch_size):
            chunk = missing_df.iloc[start : start + batch_size]
            pil_images = []
            color_batch = []
            for rel_path in chunk["image_name"]:
                with Image.open(images_dir / rel_path) as raw_im:
                    img = raw_im.convert("RGB")
                    color_batch.append(compute_color_aesthetics(img))
                    pil_images.append(img.resize((224, 224), Image.Resampling.BICUBIC))

            titles = chunk["prompt_description"].tolist()
            with torch.no_grad():
                img_inputs = processor(images=pil_images, return_tensors="pt").to(device)
                img_emb = _unwrap_tensor(model.get_image_features(**img_inputs))
                img_emb = torch.nn.functional.normalize(img_emb, dim=-1).cpu().numpy().astype(np.float32)

                txt_inputs = processor(text=titles, return_tensors="pt", padding=True, truncation=True).to(device)
                txt_emb = _unwrap_tensor(model.get_text_features(**txt_inputs))
                txt_emb = torch.nn.functional.normalize(txt_emb, dim=-1).cpu().numpy().astype(np.float32)

            probe_scores = (img_emb @ probe_emb.T).astype(np.float32)
            for idx, p_name in enumerate(chunk["painting"]):
                cached_map[str(p_name)] = (
                    img_emb[idx],
                    txt_emb[idx],
                    probe_scores[idx],
                    color_batch[idx],
                )
            if (start // batch_size) % 20 == 0 or start + batch_size >= len(missing_df):
                print(f"[visual] Processed {min(start + batch_size, len(missing_df))}/{len(missing_df)} artworks", flush=True)

    all_paintings = sorted(cached_map.keys())
    out_bundle = {
        "paintings": np.array(all_paintings),
        "clip_image": np.stack([cached_map[p][0] for p in all_paintings]),
        "clip_title": np.stack([cached_map[p][1] for p in all_paintings]),
        "clip_probes": np.stack([cached_map[p][2] for p in all_paintings]),
        "color_features": np.stack([cached_map[p][3] for p in all_paintings]),
    }
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache_path, **out_bundle)
    print(f"[visual] Saved feature cache ({len(all_paintings)} artworks) -> {cache_path}", flush=True)
    return _attach_siglip_if_available(out_bundle, catalog_df)


if __name__ == "__main__":
    from st2.data import build_painting_catalog, load_annotations

    ann = load_annotations()
    cat = build_painting_catalog(annotations_df=ann)
    b = load_or_extract_visual_features(cat)
    print("Loaded cached visual bundle:", {k: v.shape for k, v in b.items()})
