"""Memory-safe pure-pixel SigLIP ViT-B/16-224 feature extractor (100% pixels, reusable across ST1/ST2/ST3)."""
from __future__ import annotations

import gc
import os
import time
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image

os.environ["OMP_NUM_THREADS"] = "4"
os.environ["MKL_NUM_THREADS"] = "4"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

REPO_ROOT = Path(__file__).resolve().parent.parent
ANNOTATIONS_CSV = REPO_ROOT / "annotations" / "artelingo28_train_val.csv"
IMAGES_DIR = REPO_ROOT / "images"
SIGLIP_CACHE = REPO_ROOT / "st3" / "cache" / "siglip_pure_pixels.npz"
SIGLIP_MODEL_ID = "google/siglip-base-patch16-224"

# Same 28 cultural prompts + 8 emotion summary prompts for SigLIP zero-shot pixel probes
SIGLIP_PROMPTS: list[str] = [
    # 28 cultural divergence triggers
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
    # 8 fine-grained emotions
    "a funny playful humorous joyful painting expressing amusement",
    "a furious violent aggressive painting expressing anger",
    "a breathtaking majestic grand masterpiece expressing awe",
    "a calm serene harmonious peaceful painting expressing contentment",
    "a grotesque ugly repulsive disturbing painting expressing disgust",
    "a vibrant energetic festive colorful painting expressing excitement",
    "a terrifying eerie dark ominous painting expressing fear",
    "a melancholic lonely sorrowful gloomy painting expressing sadness",
]


def _extract_siglip_embeddings(image_paths: list[Path], batch_size: int = 8) -> np.ndarray:
    import torch
    from transformers import AutoImageProcessor, SiglipVisionModel

    torch.set_num_threads(4)
    processor = AutoImageProcessor.from_pretrained(SIGLIP_MODEL_ID, local_files_only=True)
    model = SiglipVisionModel.from_pretrained(SIGLIP_MODEL_ID, local_files_only=True, dtype=torch.float32)
    model.eval()

    chunks = []
    t0 = time.time()
    n_tot = len(image_paths)
    with torch.no_grad():
        for i in range(0, n_tot, batch_size):
            batch_p = image_paths[i : i + batch_size]
            ims = []
            for p in batch_p:
                with Image.open(p) as raw:
                    ims.append(raw.convert("RGB"))
            inputs = processor(images=ims, return_tensors="pt")
            out = model(**inputs)
            emb = out.pooler_output
            emb = emb / emb.norm(dim=-1, keepdim=True)
            chunks.append(emb.cpu().numpy().astype(np.float32))
            del ims, inputs, out, emb
            if (i // batch_size) % 25 == 0:
                gc.collect()
                print(f"  [SigLIP Vision] {min(i + batch_size, n_tot):4d}/{n_tot} images ({time.time()-t0:.1f}s)", flush=True)

    img_embs = np.vstack(chunks).astype(np.float32)
    del model, processor
    gc.collect()
    return img_embs


def load_or_build_siglip_cache(required_images: list[str] | None = None) -> dict[str, np.ndarray | dict]:
    SIGLIP_CACHE.parent.mkdir(parents=True, exist_ok=True)
    ann = pd.read_csv(ANNOTATIONS_CSV, usecols=["image_name"]).drop_duplicates("image_name")
    all_images = set(ann["image_name"].astype(str).tolist())
    if required_images is not None:
        all_images.update(str(x) for x in required_images)

    if SIGLIP_CACHE.exists():
        data = np.load(SIGLIP_CACHE, allow_pickle=True)
        cached = data["image_names"].tolist()
        missing = sorted(all_images - set(cached))
        if not missing:
            return {
                "image_names": np.array(cached),
                "img2idx": {im: i for i, im in enumerate(cached)},
                "siglip_image": data["siglip_image"].astype(np.float32),
            }
        print(f"[SigLIP Vision] Extending cache for {len(missing)} new images...")
        new_embs = _extract_siglip_embeddings([IMAGES_DIR / im for im in missing], batch_size=8)
        image_names = cached + missing
        siglip_image = np.vstack([data["siglip_image"], new_embs]).astype(np.float32)
    else:
        image_names = sorted(all_images)
        print(f"[SigLIP Vision] Extracting pure-pixel SigLIP ViT-B/16 (768-d, 196 patches) for {len(image_names):,} images...")
        siglip_image = _extract_siglip_embeddings([IMAGES_DIR / im for im in image_names], batch_size=8)

    np.savez_compressed(
        SIGLIP_CACHE,
        image_names=np.array(image_names),
        siglip_image=siglip_image,
    )
    print(f"[SigLIP Vision] Saved {SIGLIP_CACHE} ({SIGLIP_CACHE.stat().st_size / 1e6:.2f} MB)")
    return {
        "image_names": np.array(image_names),
        "img2idx": {im: i for i, im in enumerate(image_names)},
        "siglip_image": siglip_image,
    }


if __name__ == "__main__":
    load_or_build_siglip_cache()
