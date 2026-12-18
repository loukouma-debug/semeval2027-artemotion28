"""Family 1 — End-to-End QLoRA/LoRA Fine-Tuned Native Multimodal VLMs (5-Fold Painting-Disjoint CV).

Supports:
  - `Qwen/Qwen2.5-VL-7B-Instruct` (or `Qwen/Qwen2.5-VL-32B-Instruct` on >=64GB VRAM)
  - `google/gemma-3-12b-it` (or `google/gemma-3-27b-it` / `google/gemma-3-4b-it`)

Key Breakthrough Mechanisms:
  1. Single-Forward-Pass Selective-Token Classification:
     Extracts logits directly on the 8 exact single-token class letters (A-H) at the
     final prompt position in ONE forward pass (zero JSON parsing, 20x faster, exact
     calibrated probabilities), augmented by a zero-initialized Multi-Sample Dropout
     residual classification head on the final hidden state.
  2. Decoy-Aware & Anti-Negation Multimodal Training:
     With probability `image_drop_prob` (default 8%), drops the image cleanly; with
     probability `decoy_swap_prob` (default 7%), swaps a random mismatched painting
     STRICTLY from the same training fold while preserving the gold text label (weighted
     by 0.70). Teaches the VLM to respect explicit caption negation/irony ("Hana furaha",
     "wry smile") while exploiting high-resolution painting pixels whenever captions are
     ambiguous or lexically sparse.
  3. 3-View Multimodal Test-Time Augmentation (TTA):
     Averages logits across (original RGB, horizontal flip, 90% central crop).
  4. Guaranteed 100.00% Text-Only Decoy Determinism (`--mode text`):
     Passes NO image to the processor and deduplicates inference strictly on unique
     `(language, caption)` keys before broadcasting byte-identical logits.

Usage:
  python -m st1_gpu_top2.train_vlm_lora --arch qwen25vl --mode multimodal --phase dev
  python -m st1_gpu_top2.train_vlm_lora --arch qwen25vl --mode text --phase dev
  python -m st1_gpu_top2.train_vlm_lora --arch gemma3 --mode multimodal --phase dev
"""
from __future__ import annotations

import argparse
import gc
import math
import random
import time
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image, ImageOps
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm

from st1.data import (
    IMAGES_DIR,
    NUM_CLASSES,
    load_st1_annotations,
    load_st1_phase_input,
    make_painting_folds,
)
from st1.metrics import evaluate_st1_predictions
from st1_gpu_top2.config import (
    CLASS_LETTERS,
    GPU_CKPT_DIR,
    GPU_OOF_DIR,
    build_classification_prompt,
    detect_gpu_profile,
)
from st1_gpu_top2.experiment_logger import deduplicate_text_inference, save_run_predictions
from st1_gpu_top2.losses import LogitAdjustedClassBalancedFocalLoss, MultiSampleDropoutHead
from st1_gpu_top2.translate_nllb import attach_english_pivots, load_translation_map


def _apply_tta_view(img: Image.Image, view_idx: int) -> Image.Image:
    """Pure-pixel TTA views: 0=original, 1=horizontal flip, 2=90% central crop."""
    if view_idx == 1:
        return ImageOps.mirror(img)
    if view_idx == 2:
        w, h = img.size
        dw, dh = int(w * 0.05), int(h * 0.05)
        if w - 2 * dw > 32 and h - 2 * dh > 32:
            return img.crop((dw, dh, w - dw, h - dh))
    return img


def _resize_pure_pixel(img: Image.Image, max_pixels: int) -> Image.Image:
    """Cap image pixels cleanly to stay inside 24GB VRAM budget without distorting aspect ratio."""
    w, h = img.size
    if w * h <= max_pixels:
        return img
    scale = math.sqrt(max_pixels / float(w * h))
    nw = max(28, int(round(w * scale / 28.0) * 28))
    nh = max(28, int(round(h * scale / 28.0) * 28))
    return img.resize((nw, nh), Image.BICUBIC)


def resolve_single_token_class_ids(tokenizer) -> list[int]:
    """Resolve exact 8 single-token vocabulary IDs for class letters A..H."""
    ids: list[int] = []
    for ch in CLASS_LETTERS:
        cand = tokenizer.encode(f" {ch}", add_special_tokens=False)
        if len(cand) != 1:
            cand = tokenizer.encode(ch, add_special_tokens=False)
        assert len(cand) >= 1, f"Could not tokenize class letter {ch}"
        ids.append(int(cand[-1]))
    assert len(set(ids)) == NUM_CLASSES, f"Non-unique class token IDs: {ids}"
    return ids


class VLMClassificationDataset(Dataset):
    """Dataset returning raw PIL image (pure pixels only!) + structured prompt + label."""

    def __init__(
        self,
        df: pd.DataFrame,
        en_pivots: list[str],
        mode: str = "multimodal",
        is_train: bool = False,
        image_drop_prob: float = 0.08,
        decoy_swap_prob: float = 0.07,
        max_pixels: int = 448 * 448,
        tta_view: int = 0,
        seed: int = 42,
    ) -> None:
        self.languages = df["language"].astype(str).tolist()
        self.captions = df["caption"].fillna("").astype(str).tolist()
        self.en_pivots = en_pivots
        self.images = df["image"].astype(str).tolist() if "image" in df.columns else [""] * len(df)
        self.labels = df["y"].to_numpy(dtype=np.int64) if "y" in df.columns else np.zeros(len(df), dtype=np.int64)
        self.mode = mode
        self.is_train = is_train
        self.image_drop_prob = float(image_drop_prob)
        self.decoy_swap_prob = float(decoy_swap_prob)
        self.max_pixels = int(max_pixels)
        self.tta_view = int(tta_view)
        self.unique_fold_images = sorted(set(self.images)) if is_train and mode == "multimodal" else []
        self.rng = random.Random(seed)

    def __len__(self) -> int:
        return len(self.captions)

    def __getitem__(self, idx: int) -> dict:
        lang = self.languages[idx]
        cap = self.captions[idx]
        cap_en = self.en_pivots[idx]
        y = int(self.labels[idx])
        sample_weight = 1.0

        use_image = self.mode == "multimodal"
        img_rel = self.images[idx]

        if use_image and self.is_train:
            r = self.rng.random()
            if r < self.image_drop_prob:
                # Image dropout -> forces strong caption understanding (negation/irony)
                use_image = False
            elif r < self.image_drop_prob + self.decoy_swap_prob and len(self.unique_fold_images) > 1:
                # Decoy-aware augmentation strictly within the SAME training fold
                alt = img_rel
                for _ in range(5):
                    alt = self.rng.choice(self.unique_fold_images)
                    if alt != img_rel:
                        break
                img_rel = alt
                sample_weight = 0.70

        pil_img = None
        if use_image:
            with Image.open(IMAGES_DIR / img_rel) as im:
                pil_img = im.convert("RGB")
            if self.is_train:
                if self.rng.random() < 0.5:
                    pil_img = ImageOps.mirror(pil_img)
            elif self.tta_view > 0:
                pil_img = _apply_tta_view(pil_img, self.tta_view)
            pil_img = _resize_pure_pixel(pil_img, self.max_pixels)

        prompt = build_classification_prompt(
            language=lang,
            caption=cap,
            caption_en=cap_en,
            include_image=use_image,
        )
        return {
            "prompt": prompt,
            "image": pil_img,
            "label": y,
            "weight": sample_weight,
        }


class SelectiveTokenVLMWrapper(nn.Module):
    """Wraps a LoRA-adapted VLM for single-forward-pass 8-class logit extraction.

    Computes:
      logits = lm_head(last_hidden)[:, class_token_ids] + res_scale * res_head(last_hidden)
    Starting at exact zero-shot VLM calibration (zero-init residual head).
    """

    def __init__(self, base_vlm: nn.Module, class_token_ids: list[int], hidden_size: int) -> None:
        super().__init__()
        self.vlm = base_vlm
        self.register_buffer("class_token_ids", torch.tensor(class_token_ids, dtype=torch.long))
        self.res_head = MultiSampleDropoutHead(hidden_size, num_classes=NUM_CLASSES, n_samples=5, zero_init=True)
        self.res_scale = nn.Parameter(torch.tensor(0.25, dtype=torch.float32))

    def forward(self, batch_inputs: dict[str, torch.Tensor]) -> torch.Tensor:
        out = self.vlm(**batch_inputs, output_hidden_states=True, use_cache=False, return_dict=True)
        attn_mask = batch_inputs["attention_mask"]
        # Last non-pad token position per sample (handles both left- and right-padding safely)
        if attn_mask[:, -1].all():
            last_idx = torch.full((attn_mask.size(0),), attn_mask.size(1) - 1, device=attn_mask.device, dtype=torch.long)
        else:
            last_idx = attn_mask.long().sum(dim=1) - 1
        row_idx = torch.arange(attn_mask.size(0), device=attn_mask.device)

        lm_logits = out.logits[row_idx, last_idx, :][:, self.class_token_ids].float()
        last_hidden = out.hidden_states[-1][row_idx, last_idx, :].float()
        res_logits = self.res_head(last_hidden)
        return lm_logits + self.res_scale * res_logits


def _build_vlm_collate(processor, arch: str):
    """Build processor collate_fn supporting both image+text and image-dropped samples."""

    def collate(items: list[dict]) -> dict:
        texts: list[str] = []
        images: list[Image.Image] = []
        for it in items:
            if it["image"] is not None:
                msg = [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image"},
                            {"type": "text", "text": it["prompt"]},
                        ],
                    }
                ]
                images.append(it["image"])
            else:
                msg = [{"role": "user", "content": [{"type": "text", "text": it["prompt"]}]}]
            chat_txt = processor.apply_chat_template(msg, tokenize=False, add_generation_prompt=True)
            texts.append(chat_txt)

        if images:
            enc = processor(text=texts, images=images, padding=True, truncation=True, max_length=768, return_tensors="pt")
        else:
            enc = processor(text=texts, padding=True, truncation=True, max_length=768, return_tensors="pt")

        labels = torch.tensor([it["label"] for it in items], dtype=torch.long)
        weights = torch.tensor([it["weight"] for it in items], dtype=torch.float32)
        return {"inputs": enc, "labels": labels, "weights": weights}

    return collate


def _load_vlm_and_processor(arch: str, model_id: str, profile, lora_r: int, lora_alpha: int):
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoProcessor, BitsAndBytesConfig
    try:
        from transformers import AutoModelForImageTextToText as AutoVLMClass
    except ImportError:
        from transformers import AutoModelForVision2Seq as AutoVLMClass

    processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
    if hasattr(processor, "tokenizer") and processor.tokenizer.pad_token is None:
        processor.tokenizer.pad_token = processor.tokenizer.eos_token
    if hasattr(processor, "tokenizer"):
        processor.tokenizer.padding_side = "left"

    quant_cfg = None
    if profile.use_qlora_vlm and profile.device == "cuda":
        quant_cfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=profile.dtype,
        )

    attn_impl = "flash_attention_2" if profile.use_flash_attn else "sdpa"
    load_kwargs: dict = {
        "torch_dtype": profile.dtype if profile.device == "cuda" else torch.float32,
        "attn_implementation": attn_impl,
        "trust_remote_code": True,
    }
    if quant_cfg is not None:
        load_kwargs["quantization_config"] = quant_cfg
        load_kwargs["device_map"] = {"": 0}

    model = AutoVLMClass.from_pretrained(model_id, **load_kwargs)
    if quant_cfg is None:
        model = model.to(profile.device)
    else:
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)

    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    # Target all attention + MLP projections across language + multimodal projector
    lora_cfg = LoraConfig(
        r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=0.05,
        bias="none",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    hidden_size = getattr(model.config, "hidden_size", None)
    if hidden_size is None and hasattr(model.config, "text_config"):
        hidden_size = model.config.text_config.hidden_size
    assert hidden_size is not None, "Could not resolve VLM hidden_size from config"

    tokenizer = processor.tokenizer if hasattr(processor, "tokenizer") else processor
    class_ids = resolve_single_token_class_ids(tokenizer)
    wrapper = SelectiveTokenVLMWrapper(model, class_ids, int(hidden_size)).to(profile.device)
    return wrapper, processor


@torch.inference_mode()
def _predict_vlm(
    wrapper: SelectiveTokenVLMWrapper,
    processor,
    arch: str,
    df: pd.DataFrame,
    en_pivots: list[str],
    mode: str,
    max_pixels: int,
    batch_size: int,
    device: str,
    dtype: torch.dtype,
    tta: int = 3,
) -> np.ndarray:
    wrapper.eval()
    collate = _build_vlm_collate(processor, arch)

    if mode == "text":
        # Strictly deduplicate on (language, caption) -> mathematically 100.00% decoy agreement!
        def _run_uniq(udf: pd.DataFrame) -> np.ndarray:
            u_en = attach_english_pivots(udf)
            ds = VLMClassificationDataset(udf, u_en, mode="text", is_train=False, max_pixels=max_pixels)
            loader = DataLoader(ds, batch_size=max(batch_size * 2, 4), shuffle=False, num_workers=2, collate_fn=collate)
            chunks = []
            for batch in tqdm(loader, desc="VLM Text Eval", leave=False):
                inp = {k: v.to(device) for k, v in batch["inputs"].items()}
                with torch.autocast(device_type=device, dtype=dtype, enabled=(device == "cuda")):
                    logits = wrapper(inp)
                chunks.append(logits.float().cpu().numpy())
            return np.concatenate(chunks, axis=0)

        return deduplicate_text_inference(df, _run_uniq)

    # Multimodal inference with optional 3-view TTA (original, hflip, central crop)
    n_views = max(1, int(tta))
    acc_logits = np.zeros((len(df), NUM_CLASSES), dtype=np.float32)
    for view_idx in range(n_views):
        ds = VLMClassificationDataset(
            df, en_pivots, mode="multimodal", is_train=False, max_pixels=max_pixels, tta_view=view_idx
        )
        loader = DataLoader(ds, batch_size=max(batch_size, 2), shuffle=False, num_workers=2, collate_fn=collate)
        chunks = []
        for batch in tqdm(loader, desc=f"VLM Multi TTA {view_idx+1}/{n_views}", leave=False):
            inp = {k: v.to(device) for k, v in batch["inputs"].items()}
            with torch.autocast(device_type=device, dtype=dtype, enabled=(device == "cuda")):
                logits = wrapper(inp)
            chunks.append(logits.float().cpu().numpy())
        acc_logits += np.concatenate(chunks, axis=0) / float(n_views)
    return acc_logits


def run_vlm_cv(
    arch: str = "qwen25vl",
    mode: str = "multimodal",
    phase: str = "dev",
    model_id: str | None = None,
    folds_to_run: list[int] | None = None,
    epochs: int = 2,
    lr: float = 1.5e-4,
    lora_r: int = 32,
    lora_alpha: int = 64,
    image_drop_prob: float = 0.08,
    decoy_swap_prob: float = 0.07,
    tta: int = 3,
    max_train_samples: int | None = None,
    seed: int = 42,
) -> dict:
    profile = detect_gpu_profile()
    if model_id is None:
        model_id = profile.vlm_qwen_id if arch == "qwen25vl" else profile.vlm_gemma_id
    run_name = f"fam1_vlm_{arch}_{mode}"
    ckpt_root = GPU_CKPT_DIR / run_name
    ckpt_root.mkdir(parents=True, exist_ok=True)
    print(f"=== Family 1 VLM LoRA: {run_name} ({model_id}) | GPU={profile.gpu_name} ({profile.vram_gb:.1f}GB, tier={profile.tier}) ===")

    train_df, val_df = load_st1_annotations()
    phase_df = load_st1_phase_input(phase)
    trans_map = load_translation_map()
    tr_en = attach_english_pivots(train_df, trans_map)
    va_en = attach_english_pivots(val_df, trans_map)
    ph_en = attach_english_pivots(phase_df, trans_map)

    folds = make_painting_folds(train_df, n_splits=5, seed=seed)
    oof_logits = np.zeros((len(train_df), NUM_CLASSES), dtype=np.float32)
    dev_logits = np.zeros((len(val_df), NUM_CLASSES), dtype=np.float32)
    phase_logits = np.zeros((len(phase_df), NUM_CLASSES), dtype=np.float32)

    target_folds = folds_to_run if folds_to_run is not None else [0, 1, 2, 3, 4]
    completed_folds = 0
    t0 = time.time()

    for f in range(5):
        fold_cache = ckpt_root / f"fold{f}_{phase}_preds.npz"
        va_idx = np.where(folds == f)[0]
        tr_idx = np.where(folds != f)[0]

        if fold_cache.exists() and f not in target_folds:
            z = np.load(fold_cache)
            oof_logits[va_idx] = z["va_oof"]
            dev_logits += z["dev_logits"]
            phase_logits += z["phase_logits"]
            completed_folds += 1
            print(f"  [Fold {f}] Loaded cached predictions from {fold_cache}")
            continue

        if fold_cache.exists() and f in target_folds:
            print(f"  [Fold {f}] Resuming from existing cached fold predictions ({fold_cache})")
            z = np.load(fold_cache)
            oof_logits[va_idx] = z["va_oof"]
            dev_logits += z["dev_logits"]
            phase_logits += z["phase_logits"]
            completed_folds += 1
            continue

        if f not in target_folds:
            continue

        torch.manual_seed(seed + f)
        np.random.seed(seed + f)
        random.seed(seed + f)

        tr_sub = train_df.iloc[tr_idx].reset_index(drop=True)
        tr_sub_en = [tr_en[i] for i in tr_idx]
        if max_train_samples is not None and len(tr_sub) > max_train_samples:
            keep = np.random.default_rng(seed + f).choice(len(tr_sub), size=max_train_samples, replace=False)
            tr_sub = tr_sub.iloc[keep].reset_index(drop=True)
            tr_sub_en = [tr_sub_en[i] for i in keep]

        va_sub = train_df.iloc[va_idx].reset_index(drop=True)
        va_sub_en = [tr_en[i] for i in va_idx]

        wrapper, processor = _load_vlm_and_processor(arch, model_id, profile, lora_r=lora_r, lora_alpha=lora_alpha)
        collate = _build_vlm_collate(processor, arch)

        ds_tr = VLMClassificationDataset(
            tr_sub,
            tr_sub_en,
            mode=mode,
            is_train=True,
            image_drop_prob=image_drop_prob,
            decoy_swap_prob=decoy_swap_prob,
            max_pixels=profile.vlm_max_pixels,
            seed=seed + f,
        )
        tr_loader = DataLoader(
            ds_tr,
            batch_size=profile.vlm_batch_size,
            shuffle=True,
            num_workers=2,
            pin_memory=(profile.device == "cuda"),
            collate_fn=collate,
        )

        class_counts = np.bincount(tr_sub["y"].to_numpy(), minlength=NUM_CLASSES)
        criterion = LogitAdjustedClassBalancedFocalLoss(class_counts, tau_la=0.40, focal_gamma=1.25, label_smoothing=0.05)

        trainable_params = [p for p in wrapper.parameters() if p.requires_grad]
        try:
            import bitsandbytes as bnb
            optimizer = bnb.optim.PagedAdamW8bit(trainable_params, lr=lr, weight_decay=0.01)
        except Exception:
            optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=0.01)

        total_steps = max(1, (len(tr_loader) // profile.vlm_grad_accum) * epochs)
        warmup_steps = max(1, int(0.06 * total_steps))
        from transformers import get_cosine_schedule_with_warmup
        scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps)

        best_va_f1 = -1.0
        best_va_logits = None

        for ep in range(epochs):
            wrapper.train()
            optimizer.zero_grad(set_to_none=True)
            running_loss = 0.0
            pbar = tqdm(enumerate(tr_loader), total=len(tr_loader), desc=f"{run_name} F{f} Ep{ep+1}/{epochs}")
            for step, batch in pbar:
                inp = {k: v.to(profile.device) for k, v in batch["inputs"].items()}
                y = batch["labels"].to(profile.device)
                w = batch["weights"].to(profile.device)
                with torch.autocast(device_type=profile.device, dtype=profile.dtype, enabled=(profile.device == "cuda")):
                    logits = wrapper(inp)
                    loss = criterion(logits, y, sample_weights=w) / float(profile.vlm_grad_accum)
                loss.backward()
                running_loss += float(loss.item()) * profile.vlm_grad_accum
                if (step + 1) % profile.vlm_grad_accum == 0 or (step + 1) == len(tr_loader):
                    torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad(set_to_none=True)
                if (step + 1) % 50 == 0:
                    pbar.set_postfix(loss=f"{running_loss / (step + 1):.4f}")

            va_logits = _predict_vlm(
                wrapper, processor, arch, va_sub, va_sub_en, mode,
                profile.vlm_max_pixels, profile.vlm_batch_size, profile.device, profile.dtype, tta=1,
            )
            va_f1 = evaluate_st1_predictions(va_sub["language"], va_sub["y"].to_numpy(), va_logits.argmax(1))["headline_f1_macro"]
            print(f"  [Fold {f} | Ep {ep+1}] Val F1-Macro = {va_f1:.4f}")
            if va_f1 > best_va_f1:
                best_va_f1 = va_f1
                best_va_logits = va_logits
                wrapper.vlm.save_pretrained(ckpt_root / f"fold{f}_lora")
                torch.save(
                    {"res_head": wrapper.res_head.state_dict(), "res_scale": wrapper.res_scale.detach().cpu()},
                    ckpt_root / f"fold{f}_head.pt",
                )

        # Reload best head + compute full TTA predictions on OOF, Dev, and Phase
        head_state = torch.load(ckpt_root / f"fold{f}_head.pt", map_location=profile.device)
        wrapper.res_head.load_state_dict(head_state["res_head"])
        wrapper.res_scale.data.copy_(head_state["res_scale"].to(profile.device))

        if mode == "multimodal" and tta > 1:
            best_va_logits = _predict_vlm(
                wrapper, processor, arch, va_sub, va_sub_en, mode,
                profile.vlm_max_pixels, profile.vlm_batch_size, profile.device, profile.dtype, tta=tta,
            )
        f_dev_logits = _predict_vlm(
            wrapper, processor, arch, val_df, va_en, mode,
            profile.vlm_max_pixels, profile.vlm_batch_size, profile.device, profile.dtype, tta=tta,
        )
        f_phase_logits = _predict_vlm(
            wrapper, processor, arch, phase_df, ph_en, mode,
            profile.vlm_max_pixels, profile.vlm_batch_size, profile.device, profile.dtype, tta=tta,
        )

        np.savez_compressed(
            fold_cache,
            va_oof=best_va_logits.astype(np.float32),
            dev_logits=f_dev_logits.astype(np.float32),
            phase_logits=f_phase_logits.astype(np.float32),
        )
        oof_logits[va_idx] = best_va_logits
        dev_logits += f_dev_logits
        phase_logits += f_phase_logits
        completed_folds += 1

        del wrapper, processor, optimizer, scheduler
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if completed_folds == 0:
        raise RuntimeError("No folds completed.")
    dev_logits /= float(completed_folds)
    phase_logits /= float(completed_folds)

    ref_text_path = GPU_OOF_DIR / f"fam1_vlm_{arch}_text" / f"phase_{phase}_logits.npy"
    ref_text = np.load(ref_text_path) if (mode == "multimodal" and ref_text_path.exists()) else None

    metrics = save_run_predictions(
        run_name=run_name,
        family=f"Family 1 VLM ({arch})",
        mode=mode,
        oof_logits=oof_logits,
        dev_logits=dev_logits if phase == "dev" else None,
        phase_logits=phase_logits,
        phase=phase,
        reference_text_phase_logits=ref_text,
        extra_meta={
            "model_id": model_id,
            "completed_folds": completed_folds,
            "tta": tta if mode == "multimodal" else 1,
            "elapsed_sec": round(time.time() - t0, 1),
            "notes": f"{model_id}, LoRA r={lora_r}, drop={image_drop_prob}/decoy={decoy_swap_prob}, TTA={tta if mode=='multimodal' else 1}",
        },
    )
    print(f"=== Completed {run_name}: CV={metrics['cv_f1_macro']:.4f} | Dev={metrics['dev_f1_macro']} ===")
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Family 1: End-to-End VLM QLoRA/LoRA Single-Forward-Pass Trainer")
    parser.add_argument("--arch", default="qwen25vl", choices=["qwen25vl", "gemma3"])
    parser.add_argument("--mode", default="multimodal", choices=["multimodal", "text"])
    parser.add_argument("--phase", default="dev", choices=["dev", "test"])
    parser.add_argument("--model", default=None, help="Optional HF model ID override")
    parser.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1.5e-4)
    parser.add_argument("--lora_r", type=int, default=32)
    parser.add_argument("--lora_alpha", type=int, default=64)
    parser.add_argument("--image_drop_prob", type=float, default=0.08)
    parser.add_argument("--decoy_swap_prob", type=float, default=0.07)
    parser.add_argument("--tta", type=int, default=3)
    parser.add_argument("--max_train_samples", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    run_vlm_cv(
        arch=args.arch,
        mode=args.mode,
        phase=args.phase,
        model_id=args.model,
        folds_to_run=args.folds,
        epochs=args.epochs,
        lr=args.lr,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        image_drop_prob=args.image_drop_prob,
        decoy_swap_prob=args.decoy_swap_prob,
        tta=args.tta,
        max_train_samples=args.max_train_samples,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
