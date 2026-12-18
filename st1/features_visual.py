"""100% Pure-Pixel visual feature extraction & caching for ST1.

Strictly extracts features ONLY from image pixels (images/<image_path>) — NEVER from
image filenames, painting titles, or art_style directory names — ensuring complete
compliance with SemEval-2027 ST1 genuine-image-use verification and decoy reruns.

Features per unique image (600 dimensions total, float32):
  - clip_image      (512): L2-normalized CLIP ViT-B/32 pure pixel embedding
  - emotion_probes  (32):  32 zero-shot CLIP pixel-vs-emotion prompts (4 per each of 8 emotions)
  - cultural_probes (28):  28 zero-shot CLIP pixel-vs-cultural divergence prompts
  - color_texture   (28):  16 RGB/luminance/warmth/contrast stats + 12 HSV/colorfulness/edge/composition stats
"""
from __future__ import annotations

import os
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image

from st1.data import ANNOTATIONS_CSV, CACHE_DIR, IMAGES_DIR, REPO_ROOT

ST1_VISUAL_CACHE = CACHE_DIR / "visual_features_st1_pure_pixels.npz"
ST2_VISUAL_CACHE = REPO_ROOT / "st2" / "cache" / "visual_features.npz"
CLIP_MODEL_ID = "openai/clip-vit-base-patch32"

# 32 curated pure-visual prompts (4 per each of the 8 canonical ST1 emotions)
EMOTION_VISUAL_PROMPTS: list[str] = [
    # amusement (4)
    "a funny whimsical humorous painting that makes people smile and laugh",
    "a playful comedic caricature or lighthearted cheerful scene with animals or people",
    "a witty colorful joyful painting full of humor and fun",
    "people laughing dancing celebrating playfully in a humorous painting",
    # anger (4)
    "a violent aggressive painting of battle war rage fury and conflict",
    "an angry tense painting of fighting soldiers weapons shouting or destruction",
    "fierce chaotic aggressive dark red brushwork expressing anger and wrath",
    "a harsh confrontational painting of injustice cruelty or fiery fury",
    # awe (4)
    "a breathtaking majestic grand landscape cathedral or cosmic sublime masterpiece",
    "an awe-inspiring monumental painting with dramatic heavenly light and majesty",
    "an astonishingly detailed intricate ornate classical masterpiece of grand scale",
    "towering mountains stormy sublime sky or divine sacred splendor evoking awe",
    # contentment (4)
    "a peaceful calm serene pastoral countryside landscape with soft harmonious light",
    "a warm cozy quiet domestic home garden or tranquil still life of flowers and fruit",
    "gentle soothing balanced colors depicting rest comfort harmony and serenity",
    "a pleasant sunlit meadow calm lake or relaxing peaceful portrait",
    # disgust (4)
    "a grotesque ugly repulsive decaying disturbing monstrous or unpleasant image",
    "a grim repulsive painting with distorted faces rot filth nudity or unsettling forms",
    "muddy sickly harsh clashing colors depicting something repulsive or grotesque",
    "a gruesome macabre visceral scene evoking revulsion and disgust",
    # excitement (4)
    "a vibrant dynamic energetic colorful festival parade dance or bustling celebration",
    "bright vivid saturated joyful colors with dynamic motion energy and excitement",
    "an exhilarating lively carnival music fireworks or vivid sunny adventure scene",
    "energetic bold vivid abstract or lively bustling city street full of excitement",
    # fear (4)
    "a terrifying dark eerie haunted nightmare scene with shadows ghosts or danger",
    "a frightening stormy sea shipwreck night boat darkness or looming threat",
    "ominous dark blood-red sky threatening monsters skull or perilous abyss",
    "an anxious sinister claustrophobic painting evoking dread terror and fear",
    # sadness (4)
    "a melancholic lonely gloomy weeping grief funeral or desolate winter painting",
    "a sorrowful solitary person suffering poverty cold hardship or quiet mourning",
    "bleak muted grey blue tones depicting loneliness heartbreak despair and sadness",
    "a tragic somber abandoned landscape or mournful crying figure in dim light",
]

# 28 cross-cultural visual trigger probes (identical semantics to ST2, computed strictly from pixels)
CULTURAL_VISUAL_PROMPTS: list[str] = [
    "a dark gloomy somber painting with heavy shadows",
    "a bright sunny cheerful colorful painting",
    "a violent bloody battle war or death scene",
    "a peaceful calm nature landscape with trees and water",
    "a religious sacred church saint cross or divine scene",
    "nude or semi-nude human body figure",
    "a warm joyful portrait of smiling people or family",
    "a sad lonely weeping suffering or poor person",
    "a scary monstrous eerie horror or nightmare scene",
    "a festive celebration dance music or banquet feast",
    "abstract geometric shapes with bold modern colors",
    "a calm still life with flowers fruit or objects",
    "a stormy dangerous sea rough waves or dark night sky",
    "a majestic grand palace castle or historical monument",
    "decaying ruins skeletons skulls or macabre imagery",
    "animals birds horses or wildlife in nature",
    "fertile green farmland fields meadow or harvest",
    "a bustling lively city street market or harbor",
    "minimalist simple clean color field composition",
    "chaotic aggressive distorted grotesque faces or figures",
    "romantic twilight sunset moonlit lake or boat at dusk",
    "winter snow barren wasteland or cold desolate ground",
    "children playing sleeping or innocent family warmth",
    "royal rich attire gold jewelry or ornate decoration",
    "hard manual labor farming or working class hardship",
    "dramatic fiery red orange sunset or burning flames",
    "serene pastel soft impressionist brushwork",
    "solemn serious formal aristocratic portrait",
]


def compute_pure_pixel_color_texture(img_path: Path) -> np.ndarray:
    """Compute 28 pure-pixel aesthetic, color, HSV, colorfulness, and edge-texture stats."""
    with Image.open(img_path) as im:
        rgb_im = im.convert("RGB")
        w, h = rgb_im.size
        aspect = float(w) / max(float(h), 1.0)
        small = rgb_im.resize((128, 128), Image.Resampling.BILINEAR)
        arr = np.asarray(small, dtype=np.float32) / 255.0  # (128, 128, 3)

        # --- First 16 features: RGB, luminance, saturation, warmth, contrast ---
        r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
        lum = 0.299 * r + 0.587 * g + 0.114 * b
        cmax = np.maximum(np.maximum(r, g), b)
        cmin = np.minimum(np.minimum(r, g), b)
        sat = np.where(cmax > 1e-6, (cmax - cmin) / (cmax + 1e-6), 0.0)

        rgb_mean = arr.mean(axis=(0, 1))
        rgb_std = arr.std(axis=(0, 1))
        lum_mean = float(lum.mean())
        lum_std = float(lum.std())
        sat_mean = float(sat.mean())
        sat_std = float(sat.std())
        dark_frac = float((lum < 0.20).mean())
        bright_frac = float((lum > 0.80).mean())
        warm_ratio = float((r - b).mean())
        green_excess = float((g - 0.5 * (r + b)).mean())
        contrast_p90_p10 = float(np.percentile(lum, 90) - np.percentile(lum, 10))
        log_aspect = float(np.log(np.clip(aspect, 0.2, 5.0)))

        base16 = np.array(
            [
                rgb_mean[0], rgb_mean[1], rgb_mean[2],
                rgb_std[0], rgb_std[1], rgb_std[2],
                lum_mean, lum_std, sat_mean, sat_std,
                dark_frac, bright_frac, warm_ratio, green_excess,
                contrast_p90_p10, log_aspect,
            ],
            dtype=np.float32,
        )

        # --- Next 12 features: Hasler-Susstrunk colorfulness, HSV hue bins, edges, center-border ---
        rg = r - g
        yb = 0.5 * (r + g) - b
        colorfulness = float(
            np.sqrt(rg.std() ** 2 + yb.std() ** 2)
            + 0.3 * np.sqrt(rg.mean() ** 2 + yb.mean() ** 2)
        )

        hsv = np.asarray(small.convert("HSV"), dtype=np.float32) / 255.0
        hue = hsv[:, :, 0]
        sat_mask = hsv[:, :, 1] > 0.15
        # 6 chromatic hue sector fractions (red, yellow, green, cyan, blue, magenta)
        hue_bins = np.zeros(6, dtype=np.float32)
        if sat_mask.any():
            h_sat = hue[sat_mask]
            # shift red wrap-around cleanly
            h_shift = (h_sat + 1.0 / 12.0) % 1.0
            hist, _ = np.histogram(h_shift, bins=6, range=(0.0, 1.0))
            hue_bins = (hist / max(hist.sum(), 1)).astype(np.float32)

        # Sobel-like horizontal & vertical gradient energy (visual busyness vs calm)
        gx = np.abs(lum[:, 1:] - lum[:, :-1])
        gy = np.abs(lum[1:, :] - lum[:-1, :])
        edge_mean = float(0.5 * (gx.mean() + gy.mean()))
        edge_std = float(0.5 * (gx.std() + gy.std()))

        # Center vs border luminance & saturation contrast (focal subject vs vignette)
        center_lum = float(lum[32:96, 32:96].mean())
        border_mask = np.ones((128, 128), dtype=bool)
        border_mask[32:96, 32:96] = False
        center_minus_border_lum = center_lum - float(lum[border_mask].mean())
        center_minus_border_sat = float(sat[32:96, 32:96].mean()) - float(sat[border_mask].mean())

        # Red-blood darkness proxy (deep crimson/red fraction)
        crimson_frac = float(((r > 0.45) & (r > 1.5 * g) & (r > 1.5 * b)).mean())

        extra12 = np.array(
            [
                colorfulness,
                hue_bins[0], hue_bins[1], hue_bins[2], hue_bins[3], hue_bins[4], hue_bins[5],
                edge_mean, edge_std,
                center_minus_border_lum, center_minus_border_sat, crimson_frac,
            ],
            dtype=np.float32,
        )

    return np.concatenate([base16, extra12]).astype(np.float32)


def _encode_clip_texts(prompts: list[str]) -> np.ndarray:
    """Encode short English concept prompts with frozen CLIP text tower."""
    import torch
    from transformers import CLIPModel, CLIPProcessor

    processor = CLIPProcessor.from_pretrained(CLIP_MODEL_ID)
    model = CLIPModel.from_pretrained(CLIP_MODEL_ID)
    model.eval()
    with torch.no_grad():
        inputs = processor(text=prompts, return_tensors="pt", padding=True, truncation=True)
        out = model.get_text_features(**inputs)
        emb = out if isinstance(out, torch.Tensor) else out.pooler_output
        emb = emb / emb.norm(dim=-1, keepdim=True)
        arr = emb.cpu().numpy().astype(np.float32)
    del model, processor
    return arr


def _encode_clip_images(image_paths: list[Path], batch_size: int = 32) -> np.ndarray:
    """Encode image pixels with frozen CLIP ViT-B/32 vision tower."""
    import torch
    from transformers import CLIPModel, CLIPProcessor

    processor = CLIPProcessor.from_pretrained(CLIP_MODEL_ID)
    model = CLIPModel.from_pretrained(CLIP_MODEL_ID)
    model.eval()
    chunks = []
    with torch.no_grad():
        for i in range(0, len(image_paths), batch_size):
            batch_ims = [Image.open(p).convert("RGB") for p in image_paths[i : i + batch_size]]
            inputs = processor(images=batch_ims, return_tensors="pt")
            out = model.get_image_features(**inputs)
            emb = out if isinstance(out, torch.Tensor) else out.pooler_output
            emb = emb / emb.norm(dim=-1, keepdim=True)
            chunks.append(emb.cpu().numpy().astype(np.float32))
            for im in batch_ims:
                im.close()
    del model, processor
    return np.vstack(chunks)


def _attach_pure_pixel_siglip(
    bank: dict[str, np.ndarray | dict],
    required_images: list[str] | None = None,
) -> dict[str, np.ndarray | dict]:
    """Attach ALL available 100% pure-pixel extra vision backbones (SigLIP, SigLIP-2, DINOv2, CLIP-L/14)."""
    out = dict(bank)
    img_names = bank["image_names"].tolist()
    req = sorted(set(img_names) | (set(required_images) if required_images else set()))

    def _align(src_map: dict[str, int], mat: np.ndarray, l2: bool = True) -> np.ndarray:
        arr = np.vstack([mat[src_map[im]] for im in img_names]).astype(np.float32)
        if l2:
            arr /= np.linalg.norm(arr, axis=1, keepdims=True) + 1e-8
        return arr

    # 1. SigLIP ViT-B/16 (768-d)
    sig_cache = REPO_ROOT / "st3" / "cache" / "siglip_pure_pixels.npz"
    if sig_cache.exists():
        from st3.extract_siglip import load_or_build_siglip_cache

        sig_bank = load_or_build_siglip_cache(required_images=req)
        out["siglip_image"] = _align(sig_bank["img2idx"], sig_bank["siglip_image"], l2=True)

    # 2. SigLIP-2 Base Patch16-224 (768-d)
    sig2_cache = REPO_ROOT / "st3" / "cache" / "siglip2_base_pure_pixels.npz"
    if sig2_cache.exists():
        from st3.extract_vision_pro import load_or_build_siglip2_cache

        s2_bank = load_or_build_siglip2_cache(required_images=req)
        out["siglip2_image"] = _align(s2_bank["img2idx"], s2_bank["siglip2_image"], l2=True)

    # 3. DINOv2-Base CLS (768-d) + Mean-Patch (768-d)
    dino_cache = REPO_ROOT / "st3" / "cache" / "dinov2_base_pure_pixels.npz"
    if dino_cache.exists():
        from st3.extract_vision_pro import load_or_build_dinov2_cache

        d_bank = load_or_build_dinov2_cache(required_images=req)
        out["dinov2_cls"] = _align(d_bank["img2idx"], d_bank["dinov2_cls"], l2=True)
        out["dinov2_patch"] = _align(d_bank["img2idx"], d_bank["dinov2_patch"], l2=True)

    # 4. Optional CLIP ViT-L/14 (768-d + 60 high-res pure-pixel probes)
    cl14_cache = REPO_ROOT / "st3" / "cache" / "clip_large14_pure_pixels.npz"
    if cl14_cache.exists():
        from st3.extract_vision_pro import load_or_build_clipl14_cache

        l14_bank = load_or_build_clipl14_cache(required_images=req)
        out["clip_large_image"] = _align(l14_bank["img2idx"], l14_bank["clip_large_image"], l2=True)
        out["clip_large_emo_probes"] = _align(l14_bank["img2idx"], l14_bank["clip_large_emo_probes"], l2=False)
        out["clip_large_cul_probes"] = _align(l14_bank["img2idx"], l14_bank["clip_large_cul_probes"], l2=False)

    return out


def load_or_build_st1_visual_features(
    required_images: list[str] | None = None,
    include_siglip: bool = True,
) -> dict[str, np.ndarray | dict]:
    """Load or build pure-pixel ST1 visual feature bank keyed by relative image path (image_name).

    Automatically extends the cache if unseen test-phase images are requested.
    """
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    # Collect known image_name list from annotations + any required_images
    ann = pd.read_csv(ANNOTATIONS_CSV, usecols=["painting", "image_name"]).drop_duplicates("image_name")
    painting_to_img = dict(zip(ann["painting"], ann["image_name"]))
    all_images = set(ann["image_name"].astype(str).tolist())
    if required_images is not None:
        all_images.update(str(x) for x in required_images)

    if ST1_VISUAL_CACHE.exists():
        data = np.load(ST1_VISUAL_CACHE, allow_pickle=True)
        cached_imgs = data["image_names"].tolist()
        cached_set = set(cached_imgs)
        missing = sorted(all_images - cached_set)
        if not missing:
            img2idx = {im: i for i, im in enumerate(cached_imgs)}
            bank = {
                "image_names": np.array(cached_imgs),
                "img2idx": img2idx,
                "clip_image": data["clip_image"].astype(np.float32),
                "emotion_probes": data["emotion_probes"].astype(np.float32),
                "cultural_probes": data["cultural_probes"].astype(np.float32),
                "color_texture": data["color_texture"].astype(np.float32),
            }
            return _attach_pure_pixel_siglip(bank, required_images) if include_siglip else bank
        # Extend cache incrementally for brand-new test-phase images!
        print(f"[ST1 Visual] Extending pure-pixel cache for {len(missing)} new images...")
        new_clip = _encode_clip_images([IMAGES_DIR / im for im in missing])
        emo_txt = data["emotion_prompt_embs"].astype(np.float32)
        cul_txt = data["cultural_prompt_embs"].astype(np.float32)
        new_emo = (new_clip @ emo_txt.T).astype(np.float32)
        new_cul = (new_clip @ cul_txt.T).astype(np.float32)
        new_col = np.vstack([compute_pure_pixel_color_texture(IMAGES_DIR / im) for im in missing])

        image_names = cached_imgs + missing
        clip_image = np.vstack([data["clip_image"], new_clip]).astype(np.float32)
        emotion_probes = np.vstack([data["emotion_probes"], new_emo]).astype(np.float32)
        cultural_probes = np.vstack([data["cultural_probes"], new_cul]).astype(np.float32)
        color_texture = np.vstack([data["color_texture"], new_col]).astype(np.float32)
    else:
        print("[ST1 Visual] Building 100% pure-pixel visual cache (CLIP + 32 emotion probes + 28 cultural probes + 28 color/HSV/texture)...")
        image_names = sorted(all_images)

        # Reuse pure-pixel clip_image from ST2 cache where available (strictly excluding clip_title!)
        st2_clip_map: dict[str, np.ndarray] = {}
        if ST2_VISUAL_CACHE.exists():
            st2_npz = np.load(ST2_VISUAL_CACHE, allow_pickle=True)
            for p_name, vec in zip(st2_npz["paintings"].tolist(), st2_npz["clip_image"]):
                im_name = painting_to_img.get(p_name)
                if im_name is not None:
                    v = vec.astype(np.float32)
                    v = v / (np.linalg.norm(v) + 1e-8)
                    st2_clip_map[im_name] = v

        missing_clip = [im for im in image_names if im not in st2_clip_map]
        if missing_clip:
            enc_missing = _encode_clip_images([IMAGES_DIR / im for im in missing_clip])
            for im, vec in zip(missing_clip, enc_missing):
                st2_clip_map[im] = vec

        clip_image = np.vstack([st2_clip_map[im] for im in image_names]).astype(np.float32)
        emo_txt = _encode_clip_texts(EMOTION_VISUAL_PROMPTS)
        cul_txt = _encode_clip_texts(CULTURAL_VISUAL_PROMPTS)
        emotion_probes = (clip_image @ emo_txt.T).astype(np.float32)
        cultural_probes = (clip_image @ cul_txt.T).astype(np.float32)
        color_texture = np.vstack([compute_pure_pixel_color_texture(IMAGES_DIR / im) for im in image_names]).astype(np.float32)

    np.savez_compressed(
        ST1_VISUAL_CACHE,
        image_names=np.array(image_names),
        clip_image=clip_image,
        emotion_probes=emotion_probes,
        cultural_probes=cultural_probes,
        color_texture=color_texture,
        emotion_prompt_embs=emo_txt,
        cultural_prompt_embs=cul_txt,
    )
    img2idx = {im: i for i, im in enumerate(image_names)}
    bank = {
        "image_names": np.array(image_names),
        "img2idx": img2idx,
        "clip_image": clip_image,
        "emotion_probes": emotion_probes,
        "cultural_probes": cultural_probes,
        "color_texture": color_texture,
    }
    return _attach_pure_pixel_siglip(bank, required_images) if include_siglip else bank
