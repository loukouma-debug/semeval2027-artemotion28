# Cloud GPU Access & Launch Guide (24 GB L4 / RTX 3090 / RTX 4090 / A10G / A100)

`st1_gpu_top2/` automatically detects your GPU VRAM (`detect_gpu_profile()`) and configures:
- **24 GB VRAM (L4 / RTX 3090 / RTX 4090 / A10G):** `BF16` + 4-bit `NF4 QLoRA` (`Qwen2.5-VL-7B-Instruct`, `Gemma-3-12B-IT`, `Qwen2.5-14B-Instruct`), native `BF16` end-to-end fine-tuning for Family 2 (`AfroXLM-R-Large`, `mDeBERTa-v3`, `BGE-M3` + `SigLIP-2-SO400M-384` + `DINOv2-Large`), and `NLLB-200-distilled-1.3B`.
- **40–80 GB VRAM (A100 / H100):** Native `BF16` without 4-bit quantization (and `Qwen2.5-VL-32B` / `Gemma-3-27B` on 80 GB + `NLLB-200-3.3B`).
- **16 GB VRAM (T4 / P100):** `FP16/BF16` + 4-bit `QLoRA` + smaller micro-batches with gradient accumulation.

---

## Option A — Google Colab Pro (Easiest, Zero SSH: NVIDIA L4 24 GB or A100)

1. Open Google Colab: https://colab.research.google.com/
2. Click **File → Open notebook → GitHub**, paste:
   `https://github.com/loukouma-debug/semeval2027-artemotion28`
   and open **`st1_gpu_top2/ST1_GPU_Top2_Launcher.ipynb`**.
3. Click **Runtime → Change runtime type → L4 GPU (24 GB)** (or **A100 GPU**) → **Save**.
4. Run the cells top-to-bottom. Every fold saves its predictions to Drive (`st1_gpu_top2/checkpoints/` and `st1_gpu_top2/oof/`), so even if Colab disconnects, re-running resumes cleanly from the exact unfinished fold.

---

## Option B — Google Cloud VM (`gcloud` is already installed on your PC)

If your cloud GPU is on **Google Cloud Platform (GCP)** (e.g., an L4 `g2-standard-8` VM):

```bash
# 1. Authenticate & set your GCP project
gcloud auth login
gcloud config set project YOUR_GCP_PROJECT_ID

# 2. List your existing GPU VMs (copy NAME and ZONE)
gcloud compute instances list

# 3. Connect via SSH directly into your GPU VM
gcloud compute ssh YOUR_VM_NAME --zone=YOUR_ZONE
```

Once inside the GPU VM terminal, run the universal setup commands below.

---

## Option C — RunPod / Vast.ai / Lambda Labs / Lightning AI / SSH Cluster

1. Open your cloud dashboard → **Connect** → copy either:
   - **Web Terminal / JupyterLab** button (instant browser terminal, no SSH keys needed), OR
   - The **SSH command** (e.g. `ssh root@<IP> -p <PORT> -i ~/.ssh/id_ed25519`).
2. Inside the GPU terminal, verify the GPU:
   ```bash
   nvidia-smi
   ```

---

## Universal Cloud GPU Setup & Launch Commands (All Linux GPU Machines)

Run these commands once on your cloud GPU (use `tmux` so training keeps running even if you close your laptop!):

```bash
# 1. Start a persistent tmux session (detach: Ctrl+B then D; reattach: tmux attach -t st1)
tmux new -s st1

# 2. Clone the official ArtEmotion-28 dataset (images + annotations + phase_inputs)
git clone https://github.com/artemotion-28/artemotion-28.git
cd artemotion-28

# 3. Overlay your code repository (st1/ + st1_gpu_top2/)
git clone https://github.com/loukouma-debug/semeval2027-artemotion28.git /tmp/my_repo
cp -r /tmp/my_repo/st1 /tmp/my_repo/st1_gpu_top2 .
rm -rf /tmp/my_repo

# 4. Install GPU dependencies (PyTorch CUDA + Transformers + PEFT + BitsAndBytes + CatBoost)
pip install -U pip
pip install -r st1_gpu_top2/requirements_gpu.txt
# Optional 2x speedup on Ampere/Ada/Hopper GPUs (L4, 3090, 4090, A100, H100):
pip install flash-attn --no-build-isolation || true

# 5. (Required ONLY for Gemma-3-12B-IT) Accept Google's license at:
#    https://huggingface.co/google/gemma-3-12b-it
#    Then export your HuggingFace read token:
export HF_TOKEN="hf_YOUR_TOKEN_HERE"

# 6. Launch the full 4-family 5-fold CV Top-2 pipeline (auto-logs to st1_gpu_experiments.md)
bash st1_gpu_top2/run_all_gpu.sh dev
```

### Checking Progress & Retrieving Your Verified CodaBench Submission
```bash
# Watch live experiment table across all 4 families
cat st1_gpu_top2/st1_gpu_experiments.md

# Download your audited CodaBench archive back to your laptop (from local PC):
# GCP:    gcloud compute scp YOUR_VM:~/artemotion-28/st1_gpu_top2/results/st1_dev_gpu_top2_submission.zip . --zone=YOUR_ZONE
# SSH:    scp -P PORT user@HOST:~/artemotion-28/st1_gpu_top2/results/st1_dev_gpu_top2_submission.zip .
```

### Quick Single-Fold Sanity Check Before Full 5-Fold Run (~15 min on L4/4090)
```bash
python -m st1_gpu_top2.translate_nllb --phase dev
python -m st1_gpu_top2.extract_congruence --phase dev
python -m st1_gpu_top2.train_cross_attn --backbone afro_xlmr --mode text --phase dev --folds 0 --epochs 3
python -m st1_gpu_top2.train_cross_attn --backbone afro_xlmr --mode multimodal --phase dev --folds 0 --epochs 3 --tta 1
python -m st1_gpu_top2.train_vlm_lora --arch qwen25vl --mode multimodal --phase dev --folds 0 --epochs 2 --tta 1
```
