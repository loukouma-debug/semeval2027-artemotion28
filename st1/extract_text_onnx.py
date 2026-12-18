"""Memory-safe, ultra-fast INT8 ONNX Pretrained Multilingual Text Extractors for ST1.

Strictly text-only (operates ONLY on unique caption strings -> mathematically guarantees 100.00%
identical embeddings and labels across real vs. decoy image pairs!).

Backbones extracted & cached in float16 (~120 MB each, reusable across train, val, and test phases):
  1. Xenova/multilingual-e5-small (onnx/model_int8.onnx, 384-d, 100+ languages including African/Asian)
     + 64 zero-shot cross-lingual emotion prototype cosine scores!
  2. Xenova/distilbert-base-multilingual-cased-sentiments-student (onnx/model_int8.onnx, 6 layers,
     104 languages -> exact [positive, neutral, negative] sentiment logits & probabilities!)
  3. Qdrant/paraphrase-multilingual-MiniLM-L12-v2-onnx-Q (model_optimized.onnx, 384-d semantic space)
"""
from __future__ import annotations

import argparse
import gc
import time
from pathlib import Path
import numpy as np
import onnxruntime as ort
import pandas as pd
from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parent.parent
ANNOTATIONS_CSV = REPO_ROOT / "annotations" / "artelingo28_train_val.csv"
PHASE_INPUTS_DIR = REPO_ROOT / "phase_inputs"
CACHE_DIR = REPO_ROOT / "st1" / "cache"

E5_CACHE = CACHE_DIR / "text_e5_small_int8.npz"
SENT_CACHE = CACHE_DIR / "text_distilbert_sent_int8.npz"
MINILM_CACHE = CACHE_DIR / "text_minilm_l12_int8.npz"

# 64 rich cross-lingual emotion prototype descriptions (8 per canonical ST1 emotion)
E5_EMOTION_PROTOTYPES: list[str] = [
    # amusement (8)
    "passage: This painting is funny, humorous, playful, and makes me laugh with amusement.",
    "passage: A silly, comical, lighthearted scene that brings a smile and laughter.",
    "passage: The whimsical characters and funny expressions look hilarious and entertaining.",
    "passage: It feels playful, witty, amusing, and full of cheerful humor.",
    "passage: Children or animals acting goofy and amusing in a funny artwork.",
    "passage: I find this artwork amusing because it looks comical and laughable.",
    "passage: A humorous caricature or joyful joke that triggers laughter and fun.",
    "passage: Entertaining, funny, lighthearted amusement and playful charm.",
    # anger (8)
    "passage: This painting makes me feel angry, furious, outraged, and frustrated.",
    "passage: Violent conflict, fighting, cruelty, injustice, and aggressive rage.",
    "passage: Hostile, furious war, destruction, oppression, and bitter resentment.",
    "passage: The harsh aggression, violence, and brutality provoke strong anger and wrath.",
    "passage: Angry faces, shouting, argument, hatred, and fierce hostility.",
    "passage: I feel mad, irritated, annoyed, and angry looking at this unjust scene.",
    "passage: Aggressive chaos, cruelty, blood, and enraged conflict.",
    "passage: Provocative fury, rage, hostility, and deep indignation.",
    # awe (8)
    "passage: This masterpiece fills me with awe, wonder, amazement, and admiration.",
    "passage: Breathtaking beauty, magnificent grandeur, and astonishing artistic skill.",
    "passage: Majestic mountains, vast sublime skies, sacred temples, and divine splendor.",
    "passage: I am amazed and impressed by the extraordinary detail and grandeur of this painting.",
    "passage: Monumental, inspiring, sublime, awe-inspiring wonder and reverence.",
    "passage: Incredible realism, radiant heavenly light, and breathtaking majesty.",
    "passage: A grand historical or cosmic scene evoking deep admiration and awe.",
    "passage: Stunning, impressive, miraculous beauty that leaves me speechless in awe.",
    # contentment (8)
    "passage: This painting makes me feel calm, peaceful, relaxed, comfortable, and content.",
    "passage: Serene countryside nature, warm sunlight, quiet home, and gentle harmony.",
    "passage: A soothing, pleasant, tranquil scene bringing inner peace and satisfaction.",
    "passage: Cozy comfort, loving family warmth, rest, safety, and quiet happiness.",
    "passage: Soft harmonious colors and peaceful atmosphere evoke calm contentment.",
    "passage: A lovely still life of flowers or peaceful landscape that feels comforting.",
    "passage: Relaxed, serene, pleasant, peaceful comfort and gentle well-being.",
    "passage: Warm tranquil harmony, simplicity, balance, and quiet contentment.",
    # disgust (8)
    "passage: This painting makes me feel disgusted, repulsed, nauseated, and grossed out.",
    "passage: Ugly, grotesque, deformed, monstrous, dirty, and unpleasant imagery.",
    "passage: Disturbing nudity, rotting decay, filth, blood, or repulsive gruesome forms.",
    "passage: Unpleasant, hideous, revolting, sickening, and distasteful artwork.",
    "passage: Clashing muddy colors and distorted ugly faces evoke revulsion and disgust.",
    "passage: I dislike this repulsive, nasty, grotesque, and offensive image.",
    "passage: Horrible, disgusting deformity, gore, filth, or nauseating ugliness.",
    "passage: Repugnant, unsettling, repulsive, and deeply distasteful appearance.",
    # excitement (8)
    "passage: This painting makes me feel excited, energetic, thrilled, joyful, and lively.",
    "passage: Vibrant bright colors, festive celebration, dancing, music, and dynamic energy.",
    "passage: Exciting movement, bustling carnival, adventure, fireworks, and enthusiasm.",
    "passage: Energetic, lively, bold, vivid, exhilarating, and full of joyful excitement.",
    "passage: A happy party, colorful festival, spirited crowd, and thrilling action.",
    "passage: Bright dazzling colors and dynamic energy spark excitement and enthusiasm.",
    "passage: Thrilling adventure, vibrant vitality, joy, celebration, and high energy.",
    "passage: Lively, stimulating, upbeat, vivid, and full of exciting motion.",
    # fear (8)
    "passage: This painting makes me feel scared, frightened, terrified, anxious, and afraid.",
    "passage: Dark eerie shadows, haunted night, monsters, ghosts, skulls, and horror.",
    "passage: Dangerous storm, sinking ship, fire, weapons, or looming deadly threat.",
    "passage: Ominous, creepy, sinister, claustrophobic nightmare evoking dread and terror.",
    "passage: People or children in grave danger, peril, violence, or frightening darkness.",
    "passage: Spooky, unsettling, terrifying atmosphere that creates anxiety and fear.",
    "passage: Scary demonic figures, dark abyss, danger, panic, and chilling dread.",
    "passage: Fearful, tense, alarming, threatening, and terrifying horror scene.",
    # sadness (8)
    "passage: This painting makes me feel sad, sorrowful, melancholic, lonely, and heartbroken.",
    "passage: Weeping, grief, mourning, funeral, death, loss, and deep sorrow.",
    "passage: Poverty, cold hardship, suffering, hunger, illness, and destitute despair.",
    "passage: A lonely solitary figure in bleak grey winter evoking sadness and pity.",
    "passage: Tragic, gloomy, depressed, tearful, and emotionally painful scene.",
    "passage: I feel sorry and sympathetic for the suffering, tired, lonely people depicted.",
    "passage: Mournful despair, isolation, misery, crying, and heavy melancholy.",
    "passage: Somber, dim, sorrowful sadness, abandonment, and quiet grief.",
]


def _collect_all_unique_captions(extra_captions: list[str] | None = None) -> list[str]:
    valid_emos = {"amusement", "anger", "awe", "contentment", "disgust", "excitement", "fear", "sadness"}
    df = pd.read_csv(ANNOTATIONS_CSV, usecols=["caption", "emotion"])
    df = df[df["emotion"].astype(str).str.strip().str.lower().isin(valid_emos)]
    caps = set(df["caption"].fillna("").astype(str).str.strip().tolist())
    for ph in ("dev", "test"):
        p = PHASE_INPUTS_DIR / ph / "st1_test.csv"
        if p.exists():
            d = pd.read_csv(p, usecols=["caption"])
            caps.update(d["caption"].fillna("").astype(str).str.strip().tolist())
    if extra_captions:
        caps.update(str(c).strip() for c in extra_captions)
    return sorted(caps)


def _make_ort_session(onnx_path: str, n_threads: int = 8) -> ort.InferenceSession:
    so = ort.SessionOptions()
    so.intra_op_num_threads = n_threads
    so.inter_op_num_threads = 1
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(onnx_path, sess_options=so, providers=["CPUExecutionProvider"])


def _mean_pool_l2(hidden: np.ndarray, mask: np.ndarray) -> np.ndarray:
    m = mask[:, :, None].astype(np.float32)
    pooled = (hidden * m).sum(axis=1) / np.maximum(m.sum(axis=1), 1e-8)
    norms = np.linalg.norm(pooled, axis=1, keepdims=True)
    return (pooled / np.maximum(norms, 1e-8)).astype(np.float32)


def _encode_onnx_embeddings(
    repo: str,
    onnx_filename: str,
    texts: list[str],
    prefix: str = "",
    max_len: int = 64,
    batch_size: int = 128,
    n_threads: int = 8,
    label: str = "ONNX",
) -> np.ndarray:
    onnx_path = hf_hub_download(repo, onnx_filename)
    tok = AutoTokenizer.from_pretrained(repo)
    sess = _make_ort_session(onnx_path, n_threads=n_threads)
    in_names = [i.name for i in sess.get_inputs()]

    # Sort by character length for minimal padding waste -> ~2x CPU speedup!
    n = len(texts)
    order = np.argsort([len(t) for t in texts])
    dim = None
    out_arr = None
    t0 = time.time()

    for step, start in enumerate(range(0, n, batch_size)):
        b_idx = order[start : start + batch_size]
        b_txt = [prefix + texts[i] for i in b_idx]
        enc = tok(b_txt, padding=True, truncation=True, max_length=max_len, return_tensors="np")
        feed = {
            k: enc[k].astype(np.int64) if k in enc else np.zeros_like(enc["input_ids"], dtype=np.int64)
            for k in in_names
        }
        hidden = sess.run(None, feed)[0]  # (B, L, H)
        emb = _mean_pool_l2(hidden, enc["attention_mask"])
        if out_arr is None:
            dim = emb.shape[1]
            out_arr = np.zeros((n, dim), dtype=np.float16)
        out_arr[b_idx] = emb.astype(np.float16)
        if step % 80 == 0 or start + batch_size >= n:
            done = min(start + batch_size, n)
            rate = done / max(time.time() - t0, 1e-6)
            rem_m = (n - done) / max(rate, 1e-6) / 60.0
            print(f"  [{label}] {done:6d}/{n:,} ({100*done/n:5.1f}%) | {rate:5.1f} cap/s | ETA {rem_m:4.1f}m", flush=True)

    del sess, tok
    gc.collect()
    return out_arr


def load_or_build_e5_small_cache(extra_captions: list[str] | None = None, n_threads: int = 8) -> dict:
    """Load or build INT8 ONNX Xenova/multilingual-e5-small embeddings (384-d) + 64 emotion prototypes.

    Checkpoints incrementally every 25,000 captions so extraction is 100% restart-proof!
    """
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    all_caps = _collect_all_unique_captions(extra_captions)
    repo = "Xenova/multilingual-e5-small"
    onnx_file = "onnx/model_int8.onnx"

    if E5_CACHE.exists():
        data = np.load(E5_CACHE, allow_pickle=True)
        cached = data["captions"].tolist()
        embs = data["embs"].astype(np.float16)
        proto_scores = data["proto_scores"].astype(np.float16)
        proto_e = data["proto_embs"].astype(np.float32)
        missing = sorted(set(all_caps) - set(cached))
        if not missing:
            return {
                "captions": data["captions"],
                "cap2idx": {c: i for i, c in enumerate(cached)},
                "embs": embs,
                "proto_scores": proto_scores,
            }
        print(f"[E5-Small ONNX] Resuming cache ({len(cached):,} done, {len(missing):,} remaining)...", flush=True)
    else:
        cached = []
        embs = None
        proto_scores = None
        missing = all_caps
        print(f"[E5-Small ONNX] Extracting 384-d multilingual embeddings for {len(missing):,} unique captions...", flush=True)
        proto_e = _encode_onnx_embeddings(
            repo, onnx_file, E5_EMOTION_PROTOTYPES, prefix="", batch_size=32, n_threads=n_threads, label="E5-protos"
        ).astype(np.float32)

    chunk_sz = 25000
    for off in range(0, len(missing), chunk_sz):
        sub_caps = missing[off : off + chunk_sz]
        lbl = f"E5[{len(cached)+len(sub_caps)}/{len(cached)+len(missing)-off}]"
        new_e = _encode_onnx_embeddings(repo, onnx_file, sub_caps, prefix="query: ", n_threads=n_threads, label=lbl)
        new_ps = (new_e.astype(np.float32) @ proto_e.T).astype(np.float16)
        cached = cached + sub_caps
        embs = new_e if embs is None else np.vstack([embs, new_e]).astype(np.float16)
        proto_scores = new_ps if proto_scores is None else np.vstack([proto_scores, new_ps]).astype(np.float16)
        np.savez(
            E5_CACHE,
            captions=np.array(cached),
            embs=embs,
            proto_scores=proto_scores,
            proto_embs=proto_e.astype(np.float16),
        )
        print(f"[E5-Small ONNX] Checkpointed {len(cached):,}/{len(all_caps):,} -> {E5_CACHE} ({E5_CACHE.stat().st_size / 1e6:.1f} MB)", flush=True)

    return {
        "captions": np.array(cached),
        "cap2idx": {c: i for i, c in enumerate(cached)},
        "embs": embs,
        "proto_scores": proto_scores,
    }


def load_or_build_distilbert_sent_cache(extra_captions: list[str] | None = None, n_threads: int = 8) -> dict:
    """Load or build INT8 ONNX Xenova/distilbert-base-multilingual-cased-sentiments-student logits (3-d).

    Checkpoints incrementally every 30,000 captions so extraction is 100% restart-proof!
    """
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    all_caps = _collect_all_unique_captions(extra_captions)
    repo = "Xenova/distilbert-base-multilingual-cased-sentiments-student"
    onnx_file = "onnx/model_int8.onnx"

    if SENT_CACHE.exists():
        data = np.load(SENT_CACHE, allow_pickle=True)
        cached = data["captions"].tolist()
        sent_logits = data["sent_logits"].astype(np.float32)
        missing = sorted(set(all_caps) - set(cached))
        if not missing:
            return {
                "captions": data["captions"],
                "cap2idx": {c: i for i, c in enumerate(cached)},
                "sent_logits": sent_logits,
            }
        print(f"[DistilBERT-Sent ONNX] Resuming ({len(cached):,} done, {len(missing):,} remaining)...", flush=True)
    else:
        cached = []
        sent_logits = None
        missing = all_caps
        print(f"[DistilBERT-Sent ONNX] Scoring multilingual sentiment for {len(missing):,} captions...", flush=True)

    onnx_path = hf_hub_download(repo, onnx_file)
    tok = AutoTokenizer.from_pretrained(repo)
    sess = _make_ort_session(onnx_path, n_threads=n_threads)
    in_names = [i.name for i in sess.get_inputs()]

    chunk_sz = 30000
    bs = 128
    for off in range(0, len(missing), chunk_sz):
        sub_caps = missing[off : off + chunk_sz]
        n = len(sub_caps)
        order = np.argsort([len(t) for t in sub_caps])
        logits_new = np.zeros((n, 3), dtype=np.float32)
        t0 = time.time()
        for step, start in enumerate(range(0, n, bs)):
            b_idx = order[start : start + bs]
            b_txt = [sub_caps[i] for i in b_idx]
            enc = tok(b_txt, padding=True, truncation=True, max_length=64, return_tensors="np")
            feed = {
                k: enc[k].astype(np.int64) if k in enc else np.zeros_like(enc["input_ids"], dtype=np.int64)
                for k in in_names
            }
            out = sess.run(None, feed)[0]
            logits_new[b_idx] = out.astype(np.float32)
            if step % 80 == 0 or start + bs >= n:
                done = min(start + bs, n)
                rate = done / max(time.time() - t0, 1e-6)
                print(f"  [DistilBERT-Sent] chunk {done:6d}/{n:,} ({rate:5.1f} cap/s)", flush=True)

        cached = cached + sub_caps
        sent_logits = logits_new if sent_logits is None else np.vstack([sent_logits, logits_new]).astype(np.float32)
        np.savez(SENT_CACHE, captions=np.array(cached), sent_logits=sent_logits)
        print(f"[DistilBERT-Sent ONNX] Checkpointed {len(cached):,}/{len(all_caps):,} -> {SENT_CACHE}", flush=True)

    del sess, tok
    gc.collect()
    return {
        "captions": np.array(cached),
        "cap2idx": {c: i for i, c in enumerate(cached)},
        "sent_logits": sent_logits,
    }


def load_or_build_minilm_cache(extra_captions: list[str] | None = None, n_threads: int = 8) -> dict:
    """Load or build Qdrant/paraphrase-multilingual-MiniLM-L12-v2-onnx-Q (384-d semantic embeddings)."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    all_caps = _collect_all_unique_captions(extra_captions)
    repo = "Qdrant/paraphrase-multilingual-MiniLM-L12-v2-onnx-Q"
    onnx_file = "model_optimized.onnx"

    if MINILM_CACHE.exists():
        data = np.load(MINILM_CACHE, allow_pickle=True)
        cached = data["captions"].tolist()
        missing = sorted(set(all_caps) - set(cached))
        if not missing:
            return {
                "captions": data["captions"],
                "cap2idx": {c: i for i, c in enumerate(cached)},
                "embs": data["embs"],
            }
        print(f"[MiniLM-L12 ONNX] Extending cache for {len(missing):,} new captions...", flush=True)
        new_e = _encode_onnx_embeddings(repo, onnx_file, missing, prefix="", n_threads=n_threads, label="MiniLM-L12")
        captions = cached + missing
        embs = np.vstack([data["embs"], new_e]).astype(np.float16)
    else:
        print(f"[MiniLM-L12 ONNX] Extracting 384-d semantic embeddings for {len(all_caps):,} unique captions...", flush=True)
        embs = _encode_onnx_embeddings(repo, onnx_file, all_caps, prefix="", n_threads=n_threads, label="MiniLM-L12")
        captions = all_caps

    np.savez_compressed(MINILM_CACHE, captions=np.array(captions), embs=embs)
    print(f"[MiniLM-L12 ONNX] Saved {MINILM_CACHE} ({MINILM_CACHE.stat().st_size / 1e6:.1f} MB)", flush=True)
    return {
        "captions": np.array(captions),
        "cap2idx": {c: i for i, c in enumerate(captions)},
        "embs": embs,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=["e5", "sent"], choices=["e5", "sent", "minilm"])
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()
    if "e5" in args.models:
        load_or_build_e5_small_cache(n_threads=args.threads)
    if "sent" in args.models:
        load_or_build_distilbert_sent_cache(n_threads=args.threads)
    if "minilm" in args.models:
        load_or_build_minilm_cache(n_threads=args.threads)


if __name__ == "__main__":
    main()
