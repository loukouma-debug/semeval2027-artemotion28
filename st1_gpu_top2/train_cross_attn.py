"""Family 2 — Multilingual & African Encoders + End-to-End Patch Cross-Attention Vision (5F-CV).

Supports all 4 encoder backbones on bilingual NLLB pivot input (`[LANG: l] orig <sep> [EN] en`):
  - `mdeberta`  : `microsoft/mdeberta-v3-base`
  - `xlmr_large`: `xlm-roberta-large`
  - `afro_xlmr` : `Davlan/afro-xlmr-large` (African-language powerhouse!)
  - `bge_m3`    : `BAAI/bge-m3`

Two modes:
  1. `--mode text`:
     End-to-end fine-tuned encoder + Attention Pooling + Multi-Sample Dropout (5 heads) +
     Logit-Adjusted Class-Balanced Focal Loss + Label Smoothing (0.05).
     Strictly deduplicated on `(language, caption)` at inference -> 100.00% decoy agreement!
  2. `--mode multimodal`:
     End-to-end 2-Layer Bidirectional Patch Cross-Attention fusing token-level caption
     representations with FULL SPATIAL PATCH TOKENS (not just CLS!) from:
       - `google/siglip2-so400m-patch14-384` (unfrozen last 4 vision blocks)
       - `facebook/dinov2-large` (unfrozen last 4 vision blocks)
     Trained with Differential Learning Rates (`1e-5` vision / `2e-5` text / `2e-4` fusion),
     Decoy-Aware augmentation (`image_drop_prob=0.10`, `decoy_swap_prob=0.05` inside fold),
     and 3-View Multimodal TTA at inference! Strictly 100% pure RGB pixels (zero filename/title).

Usage:
  python -m st1_gpu_top2.train_cross_attn --backbone afro_xlmr --mode text --phase dev
  python -m st1_gpu_top2.train_cross_attn --backbone afro_xlmr --mode multimodal --phase dev
  python -m st1_gpu_top2.train_cross_attn --backbone mdeberta --mode multimodal --phase dev
  python -m st1_gpu_top2.train_cross_attn --backbone bge_m3 --mode multimodal --phase dev
"""
from __future__ import annotations

import argparse
import gc
import random
import time
import numpy as np
import pandas as pd
from PIL import Image, ImageOps
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm
from transformers import AutoConfig, AutoImageProcessor, AutoModel, AutoTokenizer, get_cosine_schedule_with_warmup

from st1.data import (
    IMAGES_DIR,
    NUM_CLASSES,
    load_st1_annotations,
    load_st1_phase_input,
    make_painting_folds,
)
from st1.metrics import evaluate_st1_predictions
from st1_gpu_top2.config import (
    GPU_CKPT_DIR,
    GPU_OOF_DIR,
    build_encoder_text,
    detect_gpu_profile,
)
from st1_gpu_top2.experiment_logger import deduplicate_text_inference, save_run_predictions
from st1_gpu_top2.losses import LogitAdjustedClassBalancedFocalLoss, MultiSampleDropoutHead
from st1_gpu_top2.train_vlm_lora import _apply_tta_view
from st1_gpu_top2.translate_nllb import attach_english_pivots, load_translation_map

BACKBONE_REGISTRY: dict[str, str] = {
    "mdeberta": "microsoft/mdeberta-v3-base",
    "xlmr_large": "xlm-roberta-large",
    "afro_xlmr": "Davlan/afro-xlmr-large",
    "bge_m3": "BAAI/bge-m3",
}


class AttentionPool(nn.Module):
    """Learnable masked attention pooling over token sequence (B, L, D) -> (B, D)."""

    def __init__(self, hidden_dim: int) -> None:
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.Tanh(),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        scores = self.proj(x).squeeze(-1)
        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e4)
        w = torch.softmax(scores.float(), dim=-1).to(x.dtype)
        return torch.bmm(w.unsqueeze(1), x).squeeze(1)


class AdaptivePatchResampler(nn.Module):
    """Compresses hundreds of spatial visual patches into `n_queries` rich patch tokens.

    Preserves fine-grained spatial localization (stormy sky, dark shadows, facial expressions)
    without collapsing to a single CLS vector, while keeping bidirectional cross-attention
    fast and memory-safe on 24GB GPUs.
    """

    def __init__(self, in_dim: int, out_dim: int, n_queries: int = 32, n_heads: int = 8) -> None:
        super().__init__()
        self.in_proj = nn.Sequential(nn.LayerNorm(in_dim), nn.Linear(in_dim, out_dim))
        self.queries = nn.Parameter(torch.randn(1, n_queries, out_dim) * 0.02)
        self.cross_attn = nn.MultiheadAttention(out_dim, n_heads, dropout=0.1, batch_first=True)
        self.norm1 = nn.LayerNorm(out_dim)
        self.ffn = nn.Sequential(
            nn.LayerNorm(out_dim),
            nn.Linear(out_dim, out_dim * 2),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(out_dim * 2, out_dim),
        )

    def forward(self, patch_tokens: torch.Tensor) -> torch.Tensor:
        kv = self.in_proj(patch_tokens)
        q = self.queries.expand(kv.size(0), -1, -1)
        attn_out, _ = self.cross_attn(q, kv, kv, need_weights=False)
        h = self.norm1(q + attn_out)
        return h + self.ffn(h)


class BidirectionalCrossAttentionLayer(nn.Module):
    """One layer of gated bidirectional cross-attention (Text <-> Visual Patch Tokens)."""

    def __init__(self, dim: int, n_heads: int = 8, dropout: float = 0.1) -> None:
        super().__init__()
        self.t2v_norm_q = nn.LayerNorm(dim)
        self.t2v_norm_kv = nn.LayerNorm(dim)
        self.t2v_attn = nn.MultiheadAttention(dim, n_heads, dropout=dropout, batch_first=True)
        self.t_gate = nn.Parameter(torch.tensor(0.15))
        self.t_ffn = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 2, dim),
        )

        self.v2t_norm_q = nn.LayerNorm(dim)
        self.v2t_norm_kv = nn.LayerNorm(dim)
        self.v2t_attn = nn.MultiheadAttention(dim, n_heads, dropout=dropout, batch_first=True)
        self.v_gate = nn.Parameter(torch.tensor(0.15))
        self.v_ffn = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 2, dim),
        )

    def forward(
        self,
        t_seq: torch.Tensor,
        v_seq: torch.Tensor,
        t_key_padding_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # Text tokens attend to visual spatial patch tokens
        t_cross, _ = self.t2v_attn(
            self.t2v_norm_q(t_seq),
            self.t2v_norm_kv(v_seq),
            self.t2v_norm_kv(v_seq),
            need_weights=False,
        )
        t_out = t_seq + torch.tanh(self.t_gate) * t_cross
        t_out = t_out + self.t_ffn(t_out)

        # Visual patch tokens attend to caption tokens
        v_cross, _ = self.v2t_attn(
            self.v2t_norm_q(v_seq),
            self.v2t_norm_kv(t_out),
            self.v2t_norm_kv(t_out),
            key_padding_mask=t_key_padding_mask,
            need_weights=False,
        )
        v_out = v_seq + torch.tanh(self.v_gate) * v_cross
        v_out = v_out + self.v_ffn(v_out)
        return t_out, v_out


def _freeze_except_last_n_blocks(vision_module: nn.Module, unfreeze_last_n: int = 4) -> None:
    """Freeze all parameters in a vision backbone, then unfreeze the final N transformer blocks + post-norm."""
    for p in vision_module.parameters():
        p.requires_grad = False

    if unfreeze_last_n <= 0:
        return

    # Locate transformer block list across SigLIP2 (`encoder.layers`) and DINOv2 (`encoder.layer`)
    blocks = None
    for attr_path in (
        ("vision_model", "encoder", "layers"),
        ("encoder", "layers"),
        ("encoder", "layer"),
    ):
        cur = vision_module
        ok = True
        for a in attr_path:
            if hasattr(cur, a):
                cur = getattr(cur, a)
            else:
                ok = False
                break
        if ok and hasattr(cur, "__len__"):
            blocks = cur
            break

    if blocks is not None:
        for blk in blocks[-unfreeze_last_n:]:
            for p in blk.parameters():
                p.requires_grad = True

    # Unfreeze final layer norm / head norm if present
    for name, param in vision_module.named_parameters():
        if any(tok in name for tok in ("post_layernorm", "layernorm", "norm")) and ("encoder" not in name or f".{len(blocks) - 1}." in name if blocks is not None else True):
            param.requires_grad = True


class TextOnlyEncoderClassifier(nn.Module):
    """Family 2 Text-Only Backbone: Encoder + AttentionPool + CLS concat + Multi-Sample Dropout."""

    def __init__(self, text_model_id: str, gradient_checkpointing: bool = True) -> None:
        super().__init__()
        self.encoder = AutoModel.from_pretrained(text_model_id)
        if gradient_checkpointing and hasattr(self.encoder, "gradient_checkpointing_enable"):
            self.encoder.gradient_checkpointing_enable()
        d = int(self.encoder.config.hidden_size)
        self.attn_pool = AttentionPool(d)
        self.head = MultiSampleDropoutHead(d * 2, num_classes=NUM_CLASSES, n_samples=5)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask, return_dict=True)
        h = out.last_hidden_state
        cls_h = h[:, 0, :]
        att_h = self.attn_pool(h, attention_mask)
        return self.head(torch.cat([cls_h, att_h], dim=-1))


class PatchCrossAttentionMultimodalClassifier(nn.Module):
    """Family 2 Multimodal Backbone:
      Text Encoder (token sequence)
        <-> 2-Layer Bidirectional Cross-Attention <->
      Full Spatial Patch Tokens from SigLIP-2-SO400M-384 + DINOv2-Large
      (last 4 vision blocks unfrozen with differential LR!)
    """

    def __init__(
        self,
        text_model_id: str,
        siglip_id: str = "google/siglip2-so400m-patch14-384",
        dinov2_id: str = "facebook/dinov2-large",
        unfreeze_vision_blocks: int = 4,
        n_patch_queries: int = 32,
        n_cross_layers: int = 2,
        gradient_checkpointing: bool = True,
    ) -> None:
        super().__init__()
        self.text_encoder = AutoModel.from_pretrained(text_model_id)
        if gradient_checkpointing and hasattr(self.text_encoder, "gradient_checkpointing_enable"):
            self.text_encoder.gradient_checkpointing_enable()
        d_txt = int(self.text_encoder.config.hidden_size)

        # Load pure vision towers (SigLIP-2 vision sub-model + DINOv2)
        siglip_full = AutoModel.from_pretrained(siglip_id)
        self.siglip_vision = siglip_full.vision_model if hasattr(siglip_full, "vision_model") else siglip_full
        self.dinov2_vision = AutoModel.from_pretrained(dinov2_id)

        if gradient_checkpointing:
            if hasattr(self.siglip_vision, "gradient_checkpointing_enable"):
                self.siglip_vision.gradient_checkpointing_enable()
            if hasattr(self.dinov2_vision, "gradient_checkpointing_enable"):
                self.dinov2_vision.gradient_checkpointing_enable()

        _freeze_except_last_n_blocks(self.siglip_vision, unfreeze_last_n=unfreeze_vision_blocks)
        _freeze_except_last_n_blocks(self.dinov2_vision, unfreeze_last_n=unfreeze_vision_blocks)

        d_sig = int(self.siglip_vision.config.hidden_size)
        d_dino = int(self.dinov2_vision.config.hidden_size)

        self.siglip_resampler = AdaptivePatchResampler(d_sig, d_txt, n_queries=n_patch_queries, n_heads=8)
        self.dinov2_resampler = AdaptivePatchResampler(d_dino, d_txt, n_queries=n_patch_queries, n_heads=8)
        self.no_img_tokens = nn.Parameter(torch.randn(1, n_patch_queries * 2, d_txt) * 0.02)

        self.cross_layers = nn.ModuleList(
            [BidirectionalCrossAttentionLayer(d_txt, n_heads=8, dropout=0.1) for _ in range(n_cross_layers)]
        )
        self.text_pool = AttentionPool(d_txt)
        self.vis_pool = AttentionPool(d_txt)

        # Adaptive gated multimodal fusion head
        self.fusion_gate = nn.Sequential(
            nn.LayerNorm(d_txt * 3),
            nn.Linear(d_txt * 3, d_txt),
            nn.Sigmoid(),
        )
        self.head = MultiSampleDropoutHead(d_txt * 3, num_classes=NUM_CLASSES, n_samples=5)

    def parameter_groups(self, lr_vision: float = 1e-5, lr_text: float = 2e-5, lr_fusion: float = 2e-4, wd: float = 0.01):
        """Differential learning rates: vision 1e-5 / text 2e-5 / cross-attn & head 2e-4."""
        vis_params = [p for p in list(self.siglip_vision.parameters()) + list(self.dinov2_vision.parameters()) if p.requires_grad]
        txt_params = [p for p in self.text_encoder.parameters() if p.requires_grad]
        vis_ids = {id(p) for p in vis_params}
        txt_ids = {id(p) for p in txt_params}
        fus_params = [p for p in self.parameters() if p.requires_grad and id(p) not in vis_ids and id(p) not in txt_ids]
        return [
            {"params": vis_params, "lr": lr_vision, "weight_decay": wd},
            {"params": txt_params, "lr": lr_text, "weight_decay": wd},
            {"params": fus_params, "lr": lr_fusion, "weight_decay": wd},
        ]

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        siglip_pixels: torch.Tensor,
        dinov2_pixels: torch.Tensor,
        has_image_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        t_seq = self.text_encoder(input_ids=input_ids, attention_mask=attention_mask, return_dict=True).last_hidden_state

        # Full spatial patch sequences (not just CLS!)
        sig_patches = self.siglip_vision(pixel_values=siglip_pixels, return_dict=True).last_hidden_state
        dino_patches = self.dinov2_vision(pixel_values=dinov2_pixels, return_dict=True).last_hidden_state

        v_sig = self.siglip_resampler(sig_patches)
        v_dino = self.dinov2_resampler(dino_patches)
        v_seq = torch.cat([v_sig, v_dino], dim=1)  # (B, 2*n_patch_queries, D_txt)

        if has_image_mask is not None:
            # Replace dropped-image samples cleanly with learned [NO_IMG] tokens
            m = has_image_mask.view(-1, 1, 1).to(v_seq.dtype)
            no_img = self.no_img_tokens.expand(v_seq.size(0), -1, -1).to(v_seq.dtype)
            v_seq = m * v_seq + (1.0 - m) * no_img

        t_pad_mask = attention_mask == 0
        for layer in self.cross_layers:
            t_seq, v_seq = layer(t_seq, v_seq, t_key_padding_mask=t_pad_mask)

        t_vec = self.text_pool(t_seq, attention_mask)
        v_vec = self.vis_pool(v_seq, None)
        inter = t_vec * v_vec
        gate = self.fusion_gate(torch.cat([t_vec, v_vec, inter], dim=-1))
        fused = torch.cat([t_vec, gate * v_vec, gate * inter], dim=-1)
        return self.head(fused)


class EncoderDataset(Dataset):
    def __init__(
        self,
        df: pd.DataFrame,
        en_pivots: list[str],
        sep_token: str,
        mode: str = "multimodal",
        is_train: bool = False,
        image_drop_prob: float = 0.10,
        decoy_swap_prob: float = 0.05,
        tta_view: int = 0,
        seed: int = 42,
    ) -> None:
        self.texts = [
            build_encoder_text(lang, cap, en, sep_token=sep_token)
            for lang, cap, en in zip(df["language"].astype(str), df["caption"].fillna("").astype(str), en_pivots)
        ]
        self.images = df["image"].astype(str).tolist() if "image" in df.columns else [""] * len(df)
        self.labels = df["y"].to_numpy(dtype=np.int64) if "y" in df.columns else np.zeros(len(df), dtype=np.int64)
        self.mode = mode
        self.is_train = is_train
        self.image_drop_prob = float(image_drop_prob)
        self.decoy_swap_prob = float(decoy_swap_prob)
        self.tta_view = int(tta_view)
        self.unique_fold_images = sorted(set(self.images)) if is_train and mode == "multimodal" else []
        self.rng = random.Random(seed)

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int) -> dict:
        item = {"text": self.texts[idx], "label": int(self.labels[idx]), "weight": 1.0, "has_image": 1.0, "image": None}
        if self.mode == "text":
            return item

        img_rel = self.images[idx]
        if self.is_train:
            r = self.rng.random()
            if r < self.image_drop_prob:
                item["has_image"] = 0.0
            elif r < self.image_drop_prob + self.decoy_swap_prob and len(self.unique_fold_images) > 1:
                alt = img_rel
                for _ in range(5):
                    alt = self.rng.choice(self.unique_fold_images)
                    if alt != img_rel:
                        break
                img_rel = alt
                item["weight"] = 0.70

        with Image.open(IMAGES_DIR / img_rel) as im:
            pil = im.convert("RGB")
        if self.is_train:
            if self.rng.random() < 0.5:
                pil = ImageOps.mirror(pil)
        elif self.tta_view > 0:
            pil = _apply_tta_view(pil, self.tta_view)
        item["image"] = pil
        return item


def _make_collate(tokenizer, mode: str, siglip_proc=None, dino_proc=None, max_length: int = 256):
    def collate(items: list[dict]) -> dict:
        enc = tokenizer(
            [it["text"] for it in items],
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        out = {
            "input_ids": enc["input_ids"],
            "attention_mask": enc["attention_mask"],
            "labels": torch.tensor([it["label"] for it in items], dtype=torch.long),
            "weights": torch.tensor([it["weight"] for it in items], dtype=torch.float32),
        }
        if mode == "multimodal":
            imgs = [it["image"] for it in items]
            out["siglip_pixels"] = siglip_proc(images=imgs, return_tensors="pt")["pixel_values"]
            out["dinov2_pixels"] = dino_proc(images=imgs, return_tensors="pt")["pixel_values"]
            out["has_image_mask"] = torch.tensor([it["has_image"] for it in items], dtype=torch.float32)
        return out

    return collate


@torch.inference_mode()
def _predict_encoder(
    model: nn.Module,
    tokenizer,
    siglip_proc,
    dino_proc,
    df: pd.DataFrame,
    trans_map: dict,
    mode: str,
    batch_size: int,
    device: str,
    dtype: torch.dtype,
    tta: int = 3,
) -> np.ndarray:
    model.eval()
    sep = tokenizer.sep_token or "</s>"
    collate = _make_collate(tokenizer, mode, siglip_proc, dino_proc)

    if mode == "text":
        def _run_uniq(udf: pd.DataFrame) -> np.ndarray:
            u_en = attach_english_pivots(udf, trans_map)
            ds = EncoderDataset(udf, u_en, sep, mode="text", is_train=False)
            loader = DataLoader(ds, batch_size=max(batch_size * 2, 16), shuffle=False, num_workers=2, collate_fn=collate)
            chunks = []
            for batch in tqdm(loader, desc="Encoder Text Eval", leave=False):
                with torch.autocast(device_type=device, dtype=dtype, enabled=(device == "cuda")):
                    logits = model(batch["input_ids"].to(device), batch["attention_mask"].to(device))
                chunks.append(logits.float().cpu().numpy())
            return np.concatenate(chunks, axis=0)

        return deduplicate_text_inference(df, _run_uniq)

    en_pivots = attach_english_pivots(df, trans_map)
    n_views = max(1, int(tta))
    acc = np.zeros((len(df), NUM_CLASSES), dtype=np.float32)
    for v in range(n_views):
        ds = EncoderDataset(df, en_pivots, sep, mode="multimodal", is_train=False, tta_view=v)
        loader = DataLoader(ds, batch_size=max(batch_size, 8), shuffle=False, num_workers=2, collate_fn=collate)
        chunks = []
        for batch in tqdm(loader, desc=f"CrossAttn Multi TTA {v+1}/{n_views}", leave=False):
            with torch.autocast(device_type=device, dtype=dtype, enabled=(device == "cuda")):
                logits = model(
                    batch["input_ids"].to(device),
                    batch["attention_mask"].to(device),
                    batch["siglip_pixels"].to(device),
                    batch["dinov2_pixels"].to(device),
                    batch["has_image_mask"].to(device),
                )
            chunks.append(logits.float().cpu().numpy())
        acc += np.concatenate(chunks, axis=0) / float(n_views)
    return acc


def run_cross_attn_cv(
    backbone: str = "afro_xlmr",
    mode: str = "multimodal",
    phase: str = "dev",
    siglip_id: str = "google/siglip2-so400m-patch14-384",
    dinov2_id: str = "facebook/dinov2-large",
    unfreeze_vision_blocks: int = 4,
    folds_to_run: list[int] | None = None,
    epochs: int = 4,
    lr_vision: float = 1e-5,
    lr_text: float = 2e-5,
    lr_fusion: float = 2e-4,
    tta: int = 3,
    seed: int = 42,
) -> dict:
    profile = detect_gpu_profile()
    model_id = BACKBONE_REGISTRY.get(backbone, backbone)
    safe_tag = backbone.replace("/", "_")
    run_name = f"fam2_{safe_tag}_{mode}"
    ckpt_root = GPU_CKPT_DIR / run_name
    ckpt_root.mkdir(parents=True, exist_ok=True)
    print(f"=== Family 2: {run_name} ({model_id}) | GPU={profile.gpu_name} ({profile.vram_gb:.1f}GB) ===")

    train_df, val_df = load_st1_annotations()
    phase_df = load_st1_phase_input(phase)
    trans_map = load_translation_map()
    tr_en = attach_english_pivots(train_df, trans_map)

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    sep = tokenizer.sep_token or "</s>"
    siglip_proc = AutoImageProcessor.from_pretrained(siglip_id) if mode == "multimodal" else None
    dino_proc = AutoImageProcessor.from_pretrained(dinov2_id) if mode == "multimodal" else None

    folds = make_painting_folds(train_df, n_splits=5, seed=seed)
    oof_logits = np.zeros((len(train_df), NUM_CLASSES), dtype=np.float32)
    dev_logits = np.zeros((len(val_df), NUM_CLASSES), dtype=np.float32)
    phase_logits = np.zeros((len(phase_df), NUM_CLASSES), dtype=np.float32)

    target_folds = folds_to_run if folds_to_run is not None else [0, 1, 2, 3, 4]
    completed = 0
    t0 = time.time()

    # Slightly tighter micro-batch for multimodal dual-vision-tower forward pass on 24GB
    bs = max(4, profile.enc_batch_size // 2) if mode == "multimodal" else profile.enc_batch_size
    grad_accum = max(1, 32 // bs)

    for f in range(5):
        fold_cache = ckpt_root / f"fold{f}_{phase}_preds.npz"
        va_idx = np.where(folds == f)[0]
        tr_idx = np.where(folds != f)[0]

        if fold_cache.exists():
            z = np.load(fold_cache)
            oof_logits[va_idx] = z["va_oof"]
            dev_logits += z["dev_logits"]
            phase_logits += z["phase_logits"]
            completed += 1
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

        if mode == "text":
            model = TextOnlyEncoderClassifier(model_id).to(profile.device)
            opt_groups = [
                {"params": [p for p in model.encoder.parameters() if p.requires_grad], "lr": lr_text, "weight_decay": 0.01},
                {"params": [p for p in list(model.attn_pool.parameters()) + list(model.head.parameters()) if p.requires_grad], "lr": lr_fusion, "weight_decay": 0.01},
            ]
        else:
            model = PatchCrossAttentionMultimodalClassifier(
                text_model_id=model_id,
                siglip_id=siglip_id,
                dinov2_id=dinov2_id,
                unfreeze_vision_blocks=unfreeze_vision_blocks,
            ).to(profile.device)
            opt_groups = model.parameter_groups(lr_vision=lr_vision, lr_text=lr_text, lr_fusion=lr_fusion, wd=0.01)

        collate = _make_collate(tokenizer, mode, siglip_proc, dino_proc)
        ds_tr = EncoderDataset(tr_sub, tr_sub_en, sep, mode=mode, is_train=True, seed=seed + f)
        tr_loader = DataLoader(ds_tr, batch_size=bs, shuffle=True, num_workers=2, pin_memory=(profile.device == "cuda"), collate_fn=collate)

        class_counts = np.bincount(tr_sub["y"].to_numpy(), minlength=NUM_CLASSES)
        criterion = LogitAdjustedClassBalancedFocalLoss(class_counts, tau_la=0.45, focal_gamma=1.25, label_smoothing=0.05)

        optimizer = torch.optim.AdamW(opt_groups)
        total_steps = max(1, (len(tr_loader) // grad_accum) * epochs)
        scheduler = get_cosine_schedule_with_warmup(optimizer, max(1, int(0.08 * total_steps)), total_steps)
        scaler = torch.amp.GradScaler("cuda", enabled=(profile.device == "cuda" and not profile.use_bf16))

        best_f1 = -1.0
        best_va_logits = None
        best_ckpt = ckpt_root / f"fold{f}_best.pt"

        for ep in range(epochs):
            model.train()
            optimizer.zero_grad(set_to_none=True)
            for step, batch in enumerate(tqdm(tr_loader, desc=f"{run_name} F{f} Ep{ep+1}/{epochs}")):
                with torch.autocast(device_type=profile.device, dtype=profile.dtype, enabled=(profile.device == "cuda")):
                    if mode == "text":
                        logits = model(batch["input_ids"].to(profile.device), batch["attention_mask"].to(profile.device))
                    else:
                        logits = model(
                            batch["input_ids"].to(profile.device),
                            batch["attention_mask"].to(profile.device),
                            batch["siglip_pixels"].to(profile.device),
                            batch["dinov2_pixels"].to(profile.device),
                            batch["has_image_mask"].to(profile.device),
                        )
                    loss = criterion(logits, batch["labels"].to(profile.device), batch["weights"].to(profile.device)) / float(grad_accum)
                scaler.scale(loss).backward()
                if (step + 1) % grad_accum == 0 or (step + 1) == len(tr_loader):
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scaler.step(optimizer)
                    scaler.update()
                    scheduler.step()
                    optimizer.zero_grad(set_to_none=True)

            va_logits = _predict_encoder(model, tokenizer, siglip_proc, dino_proc, va_sub, trans_map, mode, bs, profile.device, profile.dtype, tta=1)
            va_f1 = evaluate_st1_predictions(va_sub["language"], va_sub["y"].to_numpy(), va_logits.argmax(1))["headline_f1_macro"]
            print(f"  [Fold {f} | Ep {ep+1}] Val F1-Macro = {va_f1:.4f}")
            if va_f1 > best_f1:
                best_f1 = va_f1
                best_va_logits = va_logits
                torch.save(model.state_dict(), best_ckpt)

        model.load_state_dict(torch.load(best_ckpt, map_location=profile.device))
        if mode == "multimodal" and tta > 1:
            best_va_logits = _predict_encoder(model, tokenizer, siglip_proc, dino_proc, va_sub, trans_map, mode, bs, profile.device, profile.dtype, tta=tta)
        f_dev = _predict_encoder(model, tokenizer, siglip_proc, dino_proc, val_df, trans_map, mode, bs, profile.device, profile.dtype, tta=tta)
        f_phase = _predict_encoder(model, tokenizer, siglip_proc, dino_proc, phase_df, trans_map, mode, bs, profile.device, profile.dtype, tta=tta)

        np.savez_compressed(fold_cache, va_oof=best_va_logits.astype(np.float32), dev_logits=f_dev.astype(np.float32), phase_logits=f_phase.astype(np.float32))
        oof_logits[va_idx] = best_va_logits
        dev_logits += f_dev
        phase_logits += f_phase
        completed += 1

        # Remove bulky full weights after saving exact fold logits to conserve disk
        if best_ckpt.exists():
            best_ckpt.unlink()
        del model, optimizer, scheduler
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    dev_logits /= float(completed)
    phase_logits /= float(completed)

    ref_text_p = GPU_OOF_DIR / f"fam2_{safe_tag}_text" / f"phase_{phase}_logits.npy"
    ref_text = np.load(ref_text_p) if (mode == "multimodal" and ref_text_p.exists()) else None

    metrics = save_run_predictions(
        run_name=run_name,
        family=f"Family 2 ({backbone})",
        mode=mode,
        oof_logits=oof_logits,
        dev_logits=dev_logits if phase == "dev" else None,
        phase_logits=phase_logits,
        phase=phase,
        reference_text_phase_logits=ref_text,
        extra_meta={
            "model_id": model_id,
            "siglip_id": siglip_id if mode == "multimodal" else None,
            "dinov2_id": dinov2_id if mode == "multimodal" else None,
            "unfreeze_vision_blocks": unfreeze_vision_blocks if mode == "multimodal" else 0,
            "elapsed_sec": round(time.time() - t0, 1),
            "notes": f"{model_id}, bilingual pivot" + (f" + 2L BiCrossAttn (SigLIP2+DINOv2, last {unfreeze_vision_blocks} blks, TTA={tta})" if mode == "multimodal" else ", 100% decoy-dedup"),
        },
    )
    print(f"=== Completed {run_name}: CV={metrics['cv_f1_macro']:.4f} | Dev={metrics['dev_f1_macro']} ===")
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Family 2: Multilingual/African Encoders + Bidirectional Patch Cross-Attention")
    parser.add_argument("--backbone", default="afro_xlmr", help="mdeberta | xlmr_large | afro_xlmr | bge_m3 | HF model id")
    parser.add_argument("--mode", default="multimodal", choices=["text", "multimodal"])
    parser.add_argument("--phase", default="dev", choices=["dev", "test"])
    parser.add_argument("--siglip_id", default="google/siglip2-so400m-patch14-384")
    parser.add_argument("--dinov2_id", default="facebook/dinov2-large")
    parser.add_argument("--unfreeze_vision_blocks", type=int, default=4)
    parser.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--lr_vision", type=float, default=1e-5)
    parser.add_argument("--lr_text", type=float, default=2e-5)
    parser.add_argument("--lr_fusion", type=float, default=2e-4)
    parser.add_argument("--tta", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    run_cross_attn_cv(
        backbone=args.backbone,
        mode=args.mode,
        phase=args.phase,
        siglip_id=args.siglip_id,
        dinov2_id=args.dinov2_id,
        unfreeze_vision_blocks=args.unfreeze_vision_blocks,
        folds_to_run=args.folds,
        epochs=args.epochs,
        lr_vision=args.lr_vision,
        lr_text=args.lr_text,
        lr_fusion=args.lr_fusion,
        tta=args.tta,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
