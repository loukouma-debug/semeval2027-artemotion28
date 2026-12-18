"""Hardware-adaptive GPU configuration, prompts, and shared constants for ST1 GPU Top-2.

Reuses the exact official splits, emotion ordering, and language metadata from
`st1.data` so every GPU family aligns 1-to-1 with `Pro v3` (`loukouma` CPU) OOF folds.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import torch

from st1.data import (
    AFRICAN_11_SET,
    AFRICAN_11_SUBREGIONS,
    EMO2IDX,
    EMOTIONS,
    IDX2EMO,
    IMAGES_DIR,
    LANGUAGE_REGIONS,
    NUM_CLASSES,
    REPO_ROOT,
)

GPU_ROOT = REPO_ROOT / "st1_gpu_top2"
GPU_CACHE_DIR = GPU_ROOT / "cache"
GPU_OOF_DIR = GPU_ROOT / "oof"
GPU_CKPT_DIR = GPU_ROOT / "checkpoints"
GPU_RESULTS_DIR = GPU_ROOT / "results"
EXPERIMENTS_MD = GPU_ROOT / "st1_gpu_experiments.md"

for _d in (GPU_CACHE_DIR, GPU_OOF_DIR, GPU_CKPT_DIR, GPU_RESULTS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# Unambiguous single-token class labels for single-forward-pass LLM/VLM classification
CLASS_LETTERS: list[str] = ["A", "B", "C", "D", "E", "F", "G", "H"]
LETTER2IDX: dict[str, int] = {ch: i for i, ch in enumerate(CLASS_LETTERS)}

EMOTION_DEFINITIONS: dict[str, str] = {
    "amusement": "playfulness, humor, lighthearted wit, joy, or comedic charm",
    "anger": "rage, hostility, indignation, violence, aggression, or harsh frustration",
    "awe": "grandeur, sublime majesty, spiritual reverence, wonder, or breathtaking scale",
    "contentment": "calm peace, serene harmony, warmth, comfort, tranquility, or gentle satisfaction",
    "disgust": "repulsion, revulsion, grotesqueness, distaste, ugliness, or messy unpleasantness",
    "excitement": "vivid energy, thrill, dynamism, vibrancy, enthusiasm, or intense vitality",
    "fear": "dread, terror, anxiety, ominous danger, eerie suspense, or dark menace",
    "sadness": "grief, sorrow, melancholy, loneliness, tragedy, despair, or somber gloom",
}

EMOTION_CHOICE_BLOCK: str = "\n".join(
    f"  {CLASS_LETTERS[i]}) {emo}: {EMOTION_DEFINITIONS[emo]}"
    for i, emo in enumerate(EMOTIONS)
)

# Verified FLORES-200 / NLLB-200 language codes for all 28 ArtEmotion-28 languages.
# Note: IsiNdebele maps to closely related Nguni `zul_Latn` and Emakhuwa maps to
# closely related Mozambican/Malawian Bantu `nya_Latn` (verified dynamically against
# tokenizer vocab in translate_nllb.py).
NLLB_LANG_CODES: dict[str, str] = {
    "Arabic": "arb_Arab",
    "Burmese": "mya_Mymr",
    "Chinese": "zho_Hans",
    "Darija": "ary_Arab",
    "Emakhuwa": "nya_Latn",
    "English": "eng_Latn",
    "Hausa": "hau_Latn",
    "Hindi": "hin_Deva",
    "Igbo": "ibo_Latn",
    "Indonesian": "ind_Latn",
    "IsiNdebele": "zul_Latn",
    "IsiXhosa": "xho_Latn",
    "IsiZulu": "zul_Latn",
    "Kazakh": "kaz_Cyrl",
    "Kinyarwanda": "kin_Latn",
    "Korean": "kor_Hang",
    "Kyrgyz": "kir_Cyrl",
    "Malay": "zsm_Latn",
    "Setswana": "tsn_Latn",
    "Swahili": "swh_Latn",
    "Tagalog": "tgl_Latn",
    "Tamil": "tam_Taml",
    "Thai": "tha_Thai",
    "Turkish": "tur_Latn",
    "Urdu": "urd_Arab",
    "Uzbek": "uzn_Latn",
    "Vietnamese": "vie_Latn",
    "Yoruba": "yor_Latn",
}


@dataclass(frozen=True)
class GPUProfile:
    device: str
    gpu_name: str
    vram_gb: float
    tier: str  # "cpu", "16gb", "24gb", "40gb+", "80gb+"
    dtype: torch.dtype
    use_bf16: bool
    use_flash_attn: bool
    use_qlora_vlm: bool
    use_qlora_llm: bool
    vlm_qwen_id: str
    vlm_gemma_id: str
    llm_text_id: str
    nllb_model_id: str
    vlm_batch_size: int
    vlm_grad_accum: int
    llm_batch_size: int
    llm_grad_accum: int
    enc_batch_size: int
    enc_grad_accum: int
    vlm_max_pixels: int


def _has_flash_attn() -> bool:
    try:
        import flash_attn  # noqa: F401
        return True
    except Exception:
        return False


def detect_gpu_profile() -> GPUProfile:
    """Inspect attached CUDA GPU and select optimal precision, models, and batch sizes."""
    if not torch.cuda.is_available():
        return GPUProfile(
            device="cpu",
            gpu_name="CPU (no CUDA GPU)",
            vram_gb=0.0,
            tier="cpu",
            dtype=torch.float32,
            use_bf16=False,
            use_flash_attn=False,
            use_qlora_vlm=False,
            use_qlora_llm=False,
            vlm_qwen_id="Qwen/Qwen2.5-VL-7B-Instruct",
            vlm_gemma_id="google/gemma-3-12b-it",
            llm_text_id="Qwen/Qwen2.5-14B-Instruct",
            nllb_model_id="facebook/nllb-200-distilled-1.3B",
            vlm_batch_size=1,
            vlm_grad_accum=16,
            llm_batch_size=2,
            llm_grad_accum=8,
            enc_batch_size=4,
            enc_grad_accum=8,
            vlm_max_pixels=336 * 336,
        )

    props = torch.cuda.get_device_properties(0)
    vram_gb = float(props.total_memory) / (1024.0**3)
    major, _ = torch.cuda.get_device_capability(0)
    bf16_ok = major >= 8 and torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if bf16_ok else torch.float16
    fa2_ok = bf16_ok and _has_flash_attn()

    if vram_gb >= 70.0:
        return GPUProfile(
            device="cuda",
            gpu_name=props.name,
            vram_gb=vram_gb,
            tier="80gb+",
            dtype=dtype,
            use_bf16=bf16_ok,
            use_flash_attn=fa2_ok,
            use_qlora_vlm=False,
            use_qlora_llm=False,
            vlm_qwen_id="Qwen/Qwen2.5-VL-32B-Instruct",
            vlm_gemma_id="google/gemma-3-27b-it",
            llm_text_id="Qwen/Qwen2.5-14B-Instruct",
            nllb_model_id="facebook/nllb-200-3.3B",
            vlm_batch_size=4,
            vlm_grad_accum=8,
            llm_batch_size=8,
            llm_grad_accum=4,
            enc_batch_size=32,
            enc_grad_accum=1,
            vlm_max_pixels=512 * 512,
        )
    if vram_gb >= 38.0:
        return GPUProfile(
            device="cuda",
            gpu_name=props.name,
            vram_gb=vram_gb,
            tier="40gb+",
            dtype=dtype,
            use_bf16=bf16_ok,
            use_flash_attn=fa2_ok,
            use_qlora_vlm=False,
            use_qlora_llm=False,
            vlm_qwen_id="Qwen/Qwen2.5-VL-7B-Instruct",
            vlm_gemma_id="google/gemma-3-12b-it",
            llm_text_id="Qwen/Qwen2.5-14B-Instruct",
            nllb_model_id="facebook/nllb-200-3.3B",
            vlm_batch_size=4,
            vlm_grad_accum=8,
            llm_batch_size=4,
            llm_grad_accum=8,
            enc_batch_size=24,
            enc_grad_accum=2,
            vlm_max_pixels=448 * 448,
        )
    if vram_gb >= 20.0:
        # Target 24 GB GPU tier (L4 / RTX 3090 / RTX 4090 / A10G)
        return GPUProfile(
            device="cuda",
            gpu_name=props.name,
            vram_gb=vram_gb,
            tier="24gb",
            dtype=dtype,
            use_bf16=bf16_ok,
            use_flash_attn=fa2_ok,
            use_qlora_vlm=True,
            use_qlora_llm=True,
            vlm_qwen_id="Qwen/Qwen2.5-VL-7B-Instruct",
            vlm_gemma_id="google/gemma-3-12b-it",
            llm_text_id="Qwen/Qwen2.5-14B-Instruct",
            nllb_model_id="facebook/nllb-200-distilled-1.3B",
            vlm_batch_size=2,
            vlm_grad_accum=16,
            llm_batch_size=4,
            llm_grad_accum=8,
            enc_batch_size=16,
            enc_grad_accum=2,
            vlm_max_pixels=448 * 448,
        )

    # 16 GB tier (T4 / P100)
    return GPUProfile(
        device="cuda",
        gpu_name=props.name,
        vram_gb=vram_gb,
        tier="16gb",
        dtype=dtype,
        use_bf16=bf16_ok,
        use_flash_attn=fa2_ok,
        use_qlora_vlm=True,
        use_qlora_llm=True,
        vlm_qwen_id="Qwen/Qwen2.5-VL-7B-Instruct",
        vlm_gemma_id="google/gemma-3-4b-it",
        llm_text_id="Qwen/Qwen2.5-7B-Instruct",
        nllb_model_id="facebook/nllb-200-distilled-1.3B",
        vlm_batch_size=1,
        vlm_grad_accum=32,
        llm_batch_size=2,
        llm_grad_accum=16,
        enc_batch_size=8,
        enc_grad_accum=4,
        vlm_max_pixels=336 * 336,
    )


def build_classification_prompt(
    language: str,
    caption: str,
    caption_en: str | None = None,
    include_image: bool = True,
) -> str:
    """Build rich leakage-free prompt (ZERO painting title/filename/art_style).

    Ends cleanly with `Answer:` so single-forward-pass logits at position -1
    score the exact 8 single-token letters A-H.
    """
    region = LANGUAGE_REGIONS.get(language, "Other").replace("_", " ")
    modality_note = (
        "You are given an artwork image and a native-speaker reaction caption. "
        "Respect explicit negation, contrast, or irony in the caption first, and use "
        "the artwork's visual mood, lighting, brushwork, and subjects to resolve ambiguity."
        if include_image
        else "You are given ONLY a native-speaker reaction caption to a painting (no image). "
        "Pay close attention to cultural idioms, negation, irony, and subtle emotional cues."
    )
    en_line = ""
    if caption_en and language != "English" and caption_en.strip():
        en_line = f"\nEnglish pivot translation: {caption_en.strip()}"

    return (
        f"Task: Classify the exact emotion expressed by this native-speaker art caption.\n"
        f"{modality_note}\n"
        f"Language: {language} (Cultural subregion: {region})\n"
        f"Caption: {caption.strip()}{en_line}\n"
        f"Emotion choices:\n{EMOTION_CHOICE_BLOCK}\n"
        f"Respond with the single capital letter (A-H) of the exact emotion.\n"
        f"Answer:"
    )


def build_encoder_text(language: str, caption: str, caption_en: str | None, sep_token: str = "</s>") -> str:
    """Format bilingual pivot input for Family 2 encoders (`[LANG: l] orig <sep> [EN] en`)."""
    region = LANGUAGE_REGIONS.get(language, "Other")
    prefix = f"[LANG: {language} | REG: {region}] {caption.strip()}"
    if caption_en and language != "English" and caption_en.strip():
        return f"{prefix} {sep_token} [EN] {caption_en.strip()}"
    return prefix
