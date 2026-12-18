#!/usr/bin/env bash
# ==============================================================================
# SemEval-2027 Task 12 ST1 — Full GPU Top-2 Breakthrough Execution Loop
# Executes fastest -> strongest families in strictly painting-disjoint 5-fold CV,
# running Family 4 Meta-Stacker after EACH family to measure exact marginal gains
# in st1_gpu_top2/st1_gpu_experiments.md. Fully resumable per fold!
#
# Usage:
#   bash st1_gpu_top2/run_all_gpu.sh dev
#   bash st1_gpu_top2/run_all_gpu.sh test
# ==============================================================================
set -euo pipefail

PHASE="${1:-dev}"
export HF_HUB_ENABLE_HF_TRANSFER=1
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

echo "============================================================"
echo "  SemEval-2027 Task 12 ST1 — GPU Top-2 Pipeline (phase=$PHASE)"
echo "============================================================"
nvidia-smi || { echo "ERROR: No CUDA GPU detected!"; exit 1; }

# 0) Export Pro v3 CPU sparse/GBDT OOF logits as diversity member (optional; skip if slow)
if [ ! -f "st1_gpu_top2/oof/prov3_sparse_gbdt_multi/oof_logits.npy" ]; then
  echo "[Stage 0] Exporting Pro v3 (Sparse+GBDT) diversity logits..."
  python -m st1_gpu_top2.export_prov3_member --phase "$PHASE"
fi

# 1) NLLB-200 English Pivot Translation (cached once for all families!)
echo "[Stage 1] Running NLLB-200 English Pivot Translation..."
python -m st1_gpu_top2.translate_nllb --phase "$PHASE"

# 2) Pure-Pixel SigLIP-2-SO400M Image-Text Congruence Features (100% pure pixels)
echo "[Stage 2] Extracting pure-pixel SigLIP-2-SO400M congruence features..."
python -m st1_gpu_top2.extract_congruence --phase "$PHASE"

# 3) Family 2 — Fast & Powerful Multilingual + African Encoders (Text + 2L Patch Cross-Attn)
echo "[Stage 3a] Family 2: AfroXLM-R-Large (Text-Only + Patch Cross-Attn Multimodal)..."
python -m st1_gpu_top2.train_cross_attn --backbone afro_xlmr --mode text --phase "$PHASE" --epochs 4
python -m st1_gpu_top2.train_cross_attn --backbone afro_xlmr --mode multimodal --phase "$PHASE" --epochs 4 --tta 3
python -m st1_gpu_top2.meta_stacker --phase "$PHASE" --tag "iter1_after_afroxlmr"

echo "[Stage 3b] Family 2: mDeBERTa-v3-Base (Text-Only + Patch Cross-Attn Multimodal)..."
python -m st1_gpu_top2.train_cross_attn --backbone mdeberta --mode text --phase "$PHASE" --epochs 4
python -m st1_gpu_top2.train_cross_attn --backbone mdeberta --mode multimodal --phase "$PHASE" --epochs 4 --tta 3

echo "[Stage 3c] Family 2: BGE-M3 (Text-Only + Patch Cross-Attn Multimodal)..."
python -m st1_gpu_top2.train_cross_attn --backbone bge_m3 --mode text --phase "$PHASE" --epochs 4
python -m st1_gpu_top2.train_cross_attn --backbone bge_m3 --mode multimodal --phase "$PHASE" --epochs 4 --tta 3
python -m st1_gpu_top2.meta_stacker --phase "$PHASE" --tag "iter2_after_family2_all"

# 4) Family 3 — Pure-Text LLM Fine-Tuned in Single-Forward-Pass QLoRA (Qwen2.5-14B-Instruct)
echo "[Stage 4] Family 3: Qwen2.5-14B-Instruct Pure-Text QLoRA..."
python -m st1_gpu_top2.train_llm_text --tag qwen25_14b --phase "$PHASE" --epochs 2
python -m st1_gpu_top2.meta_stacker --phase "$PHASE" --tag "iter3_after_qwen25_14b"

# 5) Family 1 — Native Multimodal VLMs Fine-Tuned End-to-End (Biggest Multimodal & Δ_fus Lever!)
echo "[Stage 5a] Family 1: Qwen2.5-VL-7B-Instruct (Text-Only + Decoy-Aware Multimodal + TTA)..."
python -m st1_gpu_top2.train_vlm_lora --arch qwen25vl --mode text --phase "$PHASE" --epochs 2
python -m st1_gpu_top2.train_vlm_lora --arch qwen25vl --mode multimodal --phase "$PHASE" --epochs 2 --tta 3
python -m st1_gpu_top2.meta_stacker --phase "$PHASE" --tag "iter4_after_qwen25vl"

echo "[Stage 5b] Family 1: Gemma-3-12B-IT (requires HF_TOKEN accepted on huggingface.co/google/gemma-3-12b-it)..."
if [ -n "${HF_TOKEN:-}" ]; then
  python -m st1_gpu_top2.train_vlm_lora --arch gemma3 --mode multimodal --phase "$PHASE" --epochs 2 --tta 3
  python -m st1_gpu_top2.meta_stacker --phase "$PHASE" --tag "iter5_final_all_4_families"
else
  echo "  [SKIP] HF_TOKEN not set for gated google/gemma-3-12b-it. Set export HF_TOKEN=hf_xxx and rerun."
fi

echo "============================================================"
echo "  DONE! Inspect st1_gpu_top2/st1_gpu_experiments.md and"
echo "  st1_gpu_top2/results/st1_${PHASE}_gpu_top2_submission.zip"
echo "============================================================"
