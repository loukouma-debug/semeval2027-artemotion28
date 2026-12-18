"""Family 3 — Pure-Text LLM Fine-Tuned with QLoRA/LoRA Single-Forward-Pass (5-Fold CV).

Supports `Qwen/Qwen2.5-14B-Instruct` (default on >=24GB via 4-bit QLoRA; BF16 on >=40GB),
`Qwen/Qwen3-8B`, `Qwen/Qwen3-14B`, and `Qwen/Qwen2.5-7B-Instruct` (16GB fallback).

Input: `(language, subregion, caption_orig, caption_en)` — ZERO image / title / art_style.
Inference deduplicates strictly on unique `(language, caption)` keys -> mathematically
guaranteed 100.00% Text-Only decoy agreement!

Usage:
  python -m st1_gpu_top2.train_llm_text --phase dev
  python -m st1_gpu_top2.train_llm_text --model Qwen/Qwen3-8B --tag qwen3_8b --phase dev
"""
from __future__ import annotations

import argparse
import gc
import random
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm

from st1.data import NUM_CLASSES, load_st1_annotations, load_st1_phase_input, make_painting_folds
from st1.metrics import evaluate_st1_predictions
from st1_gpu_top2.config import (
    GPU_CKPT_DIR,
    build_classification_prompt,
    detect_gpu_profile,
)
from st1_gpu_top2.experiment_logger import deduplicate_text_inference, save_run_predictions
from st1_gpu_top2.losses import LogitAdjustedClassBalancedFocalLoss, MultiSampleDropoutHead
from st1_gpu_top2.train_vlm_lora import resolve_single_token_class_ids
from st1_gpu_top2.translate_nllb import attach_english_pivots, load_translation_map


class PureTextLLMDataset(Dataset):
    def __init__(self, df: pd.DataFrame, en_pivots: list[str], tokenizer, max_length: int = 512) -> None:
        self.prompts = [
            build_classification_prompt(lang, cap, en, include_image=False)
            for lang, cap, en in zip(df["language"].astype(str), df["caption"].fillna("").astype(str), en_pivots)
        ]
        self.labels = df["y"].to_numpy(dtype=np.int64) if "y" in df.columns else np.zeros(len(df), dtype=np.int64)
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.prompts)

    def __getitem__(self, idx: int) -> dict:
        msg = [{"role": "user", "content": self.prompts[idx]}]
        if hasattr(self.tokenizer, "apply_chat_template") and self.tokenizer.chat_template:
            text = self.tokenizer.apply_chat_template(msg, tokenize=False, add_generation_prompt=True)
        else:
            text = self.prompts[idx]
        return {"text": text, "label": int(self.labels[idx])}


class SelectiveTokenLLMWrapper(nn.Module):
    """Single-forward-pass 8-class selective-token + zero-init residual head wrapper."""

    def __init__(self, base_llm: nn.Module, class_token_ids: list[int], hidden_size: int) -> None:
        super().__init__()
        self.llm = base_llm
        self.register_buffer("class_token_ids", torch.tensor(class_token_ids, dtype=torch.long))
        self.res_head = MultiSampleDropoutHead(hidden_size, num_classes=NUM_CLASSES, n_samples=5, zero_init=True)
        self.res_scale = nn.Parameter(torch.tensor(0.25, dtype=torch.float32))

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        out = self.llm(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True,
            use_cache=False,
            return_dict=True,
        )
        if attention_mask[:, -1].all():
            last_idx = torch.full((attention_mask.size(0),), attention_mask.size(1) - 1, device=attention_mask.device, dtype=torch.long)
        else:
            last_idx = attention_mask.long().sum(dim=1) - 1
        row_idx = torch.arange(attention_mask.size(0), device=attention_mask.device)

        lm_logits = out.logits[row_idx, last_idx, :][:, self.class_token_ids].float()
        last_hidden = out.hidden_states[-1][row_idx, last_idx, :].float()
        return lm_logits + self.res_scale * self.res_head(last_hidden)


def _load_llm(model_id: str, profile, lora_r: int, lora_alpha: int):
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    quant_cfg = None
    if profile.use_qlora_llm and profile.device == "cuda":
        quant_cfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=profile.dtype,
        )

    attn_impl = "flash_attention_2" if profile.use_flash_attn else "sdpa"
    kwargs: dict = {
        "torch_dtype": profile.dtype if profile.device == "cuda" else torch.float32,
        "attn_implementation": attn_impl,
        "trust_remote_code": True,
    }
    if quant_cfg is not None:
        kwargs["quantization_config"] = quant_cfg
        kwargs["device_map"] = {"": 0}

    model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs)
    if quant_cfg is None:
        model = model.to(profile.device)
    else:
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    lora_cfg = LoraConfig(
        r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=0.05,
        bias="none",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    class_ids = resolve_single_token_class_ids(tokenizer)
    wrapper = SelectiveTokenLLMWrapper(model, class_ids, int(model.config.hidden_size)).to(profile.device)
    return wrapper, tokenizer


@torch.inference_mode()
def _predict_llm_text(
    wrapper: SelectiveTokenLLMWrapper,
    tokenizer,
    df: pd.DataFrame,
    trans_map: dict,
    batch_size: int,
    device: str,
    dtype: torch.dtype,
) -> np.ndarray:
    wrapper.eval()

    def collate(items: list[dict]) -> dict:
        enc = tokenizer([it["text"] for it in items], padding=True, truncation=True, max_length=512, return_tensors="pt")
        return {"input_ids": enc["input_ids"], "attention_mask": enc["attention_mask"]}

    def _run_uniq(udf: pd.DataFrame) -> np.ndarray:
        u_en = attach_english_pivots(udf, trans_map)
        ds = PureTextLLMDataset(udf, u_en, tokenizer)
        loader = DataLoader(ds, batch_size=max(batch_size * 2, 8), shuffle=False, num_workers=2, collate_fn=collate)
        chunks = []
        for batch in tqdm(loader, desc="LLM Text Eval", leave=False):
            with torch.autocast(device_type=device, dtype=dtype, enabled=(device == "cuda")):
                logits = wrapper(batch["input_ids"].to(device), batch["attention_mask"].to(device))
            chunks.append(logits.float().cpu().numpy())
        return np.concatenate(chunks, axis=0)

    return deduplicate_text_inference(df, _run_uniq)


def run_llm_text_cv(
    model_id: str | None = None,
    tag: str = "qwen25_14b",
    phase: str = "dev",
    folds_to_run: list[int] | None = None,
    epochs: int = 2,
    lr: float = 1.5e-4,
    lora_r: int = 32,
    lora_alpha: int = 64,
    seed: int = 42,
) -> dict:
    profile = detect_gpu_profile()
    model_id = model_id or profile.llm_text_id
    run_name = f"fam3_llm_{tag}_text"
    ckpt_root = GPU_CKPT_DIR / run_name
    ckpt_root.mkdir(parents=True, exist_ok=True)
    print(f"=== Family 3 Pure-Text LLM LoRA: {run_name} ({model_id}) | GPU={profile.gpu_name} ({profile.vram_gb:.1f}GB) ===")

    train_df, val_df = load_st1_annotations()
    phase_df = load_st1_phase_input(phase)
    trans_map = load_translation_map()
    tr_en = attach_english_pivots(train_df, trans_map)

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

        if fold_cache.exists():
            z = np.load(fold_cache)
            oof_logits[va_idx] = z["va_oof"]
            dev_logits += z["dev_logits"]
            phase_logits += z["phase_logits"]
            completed_folds += 1
            print(f"  [Fold {f}] Loaded cached predictions ({fold_cache})")
            continue
        if f not in target_folds:
            continue

        torch.manual_seed(seed + f)
        np.random.seed(seed + f)
        random.seed(seed + f)

        tr_sub = train_df.iloc[tr_idx].reset_index(drop=True)
        tr_sub_en = [tr_en[i] for i in tr_idx]
        va_sub = train_df.iloc[va_idx].reset_index(drop=True)

        wrapper, tokenizer = _load_llm(model_id, profile, lora_r=lora_r, lora_alpha=lora_alpha)

        def collate(items: list[dict]) -> dict:
            enc = tokenizer([it["text"] for it in items], padding=True, truncation=True, max_length=512, return_tensors="pt")
            return {
                "input_ids": enc["input_ids"],
                "attention_mask": enc["attention_mask"],
                "labels": torch.tensor([it["label"] for it in items], dtype=torch.long),
            }

        ds_tr = PureTextLLMDataset(tr_sub, tr_sub_en, tokenizer)
        tr_loader = DataLoader(ds_tr, batch_size=profile.llm_batch_size, shuffle=True, num_workers=2, collate_fn=collate)

        class_counts = np.bincount(tr_sub["y"].to_numpy(), minlength=NUM_CLASSES)
        criterion = LogitAdjustedClassBalancedFocalLoss(class_counts, tau_la=0.45, focal_gamma=1.25, label_smoothing=0.05)

        trainable_params = [p for p in wrapper.parameters() if p.requires_grad]
        try:
            import bitsandbytes as bnb
            optimizer = bnb.optim.PagedAdamW8bit(trainable_params, lr=lr, weight_decay=0.01)
        except Exception:
            optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=0.01)

        total_steps = max(1, (len(tr_loader) // profile.llm_grad_accum) * epochs)
        from transformers import get_cosine_schedule_with_warmup
        scheduler = get_cosine_schedule_with_warmup(optimizer, max(1, int(0.06 * total_steps)), total_steps)

        best_va_f1 = -1.0
        best_va_logits = None
        for ep in range(epochs):
            wrapper.train()
            optimizer.zero_grad(set_to_none=True)
            for step, batch in enumerate(tqdm(tr_loader, desc=f"{run_name} F{f} Ep{ep+1}/{epochs}")):
                with torch.autocast(device_type=profile.device, dtype=profile.dtype, enabled=(profile.device == "cuda")):
                    logits = wrapper(batch["input_ids"].to(profile.device), batch["attention_mask"].to(profile.device))
                    loss = criterion(logits, batch["labels"].to(profile.device)) / float(profile.llm_grad_accum)
                loss.backward()
                if (step + 1) % profile.llm_grad_accum == 0 or (step + 1) == len(tr_loader):
                    torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad(set_to_none=True)

            va_logits = _predict_llm_text(wrapper, tokenizer, va_sub, trans_map, profile.llm_batch_size, profile.device, profile.dtype)
            va_f1 = evaluate_st1_predictions(va_sub["language"], va_sub["y"].to_numpy(), va_logits.argmax(1))["headline_f1_macro"]
            print(f"  [Fold {f} | Ep {ep+1}] Val F1-Macro = {va_f1:.4f}")
            if va_f1 > best_va_f1:
                best_va_f1 = va_f1
                best_va_logits = va_logits
                wrapper.llm.save_pretrained(ckpt_root / f"fold{f}_lora")
                torch.save(
                    {"res_head": wrapper.res_head.state_dict(), "res_scale": wrapper.res_scale.detach().cpu()},
                    ckpt_root / f"fold{f}_head.pt",
                )

        head_state = torch.load(ckpt_root / f"fold{f}_head.pt", map_location=profile.device)
        wrapper.res_head.load_state_dict(head_state["res_head"])
        wrapper.res_scale.data.copy_(head_state["res_scale"].to(profile.device))

        f_dev = _predict_llm_text(wrapper, tokenizer, val_df, trans_map, profile.llm_batch_size, profile.device, profile.dtype)
        f_phase = _predict_llm_text(wrapper, tokenizer, phase_df, trans_map, profile.llm_batch_size, profile.device, profile.dtype)

        np.savez_compressed(
            fold_cache,
            va_oof=best_va_logits.astype(np.float32),
            dev_logits=f_dev.astype(np.float32),
            phase_logits=f_phase.astype(np.float32),
        )
        oof_logits[va_idx] = best_va_logits
        dev_logits += f_dev
        phase_logits += f_phase
        completed_folds += 1

        del wrapper, tokenizer, optimizer, scheduler
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    dev_logits /= float(completed_folds)
    phase_logits /= float(completed_folds)

    metrics = save_run_predictions(
        run_name=run_name,
        family=f"Family 3 LLM ({tag})",
        mode="text",
        oof_logits=oof_logits,
        dev_logits=dev_logits if phase == "dev" else None,
        phase_logits=phase_logits,
        phase=phase,
        extra_meta={
            "model_id": model_id,
            "completed_folds": completed_folds,
            "elapsed_sec": round(time.time() - t0, 1),
            "notes": f"{model_id}, QLoRA r={lora_r}, bilingual pivot, 100% decoy-dedup",
        },
    )
    print(f"=== Completed {run_name}: CV={metrics['cv_f1_macro']:.4f} | Dev={metrics['dev_f1_macro']} ===")
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Family 3: Pure-Text LLM Single-Forward-Pass QLoRA Trainer")
    parser.add_argument("--model", default=None)
    parser.add_argument("--tag", default="qwen25_14b")
    parser.add_argument("--phase", default="dev", choices=["dev", "test"])
    parser.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1.5e-4)
    parser.add_argument("--lora_r", type=int, default=32)
    parser.add_argument("--lora_alpha", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    run_llm_text_cv(
        model_id=args.model,
        tag=args.tag,
        phase=args.phase,
        folds_to_run=args.folds,
        epochs=args.epochs,
        lr=args.lr,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
