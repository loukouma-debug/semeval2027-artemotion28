# SemEval-2027 Task 12 (ArtEmotion-28) — Subtask 1 (ST1): Cross-Cultural Emotion Prediction

A strictly rule-compliant, CPU-reproducible **Text-Only + Genuine Pure-Pixel Multimodal** system for **SemEval-2027 Task 12 Subtask 1** across all **28 languages** (including all **11 African languages**).

## 1. Official ST1 Rule Compliance Checklist (`8 / 8 PASS`)
- **8 Canonical Emotions Only:** `amusement, anger, awe, contentment, disgust, excitement, fear, sadness` (`something else` / `other` strictly excluded; `152,447` train captions across `1,572` works, `8,057` val captions across `86` unseen works, `0` painting overlap).
- **Mandatory Two Runs in Single Zip:** `st1/results/st1_dev_submission.zip` contains top-level `predictions_text.csv` AND `predictions_multimodal.csv` (`id,label`, `16,114` rows including decoys).
- **100% Deterministic Text-Only Run:** Takes strictly `(language, caption)` — **100.00% agreement** across all `8,057` real/decoy pairs (`>= 99%` required).
- **100% Pure-Pixel Row-Independent Multimodal Run:** Visual features (`600-d`) come **strictly from image pixels** (CLIP ViT-B/32 pixel embeddings + 32 emotion probes + 28 cultural probes + 28 color/HSV/edge stats — **zero filename/title parsing**), and inference is strictly per-row independent (`f(language, caption, image)`).
- **Genuine Image-Use Decoy Check (McNemar):** **`386` real-image wins vs `254` decoy-image wins**, one-sided exact McNemar **`p = 1.02e-7`** (`<< 0.05` required; real F1 `0.5848` vs decoy F1 `0.5628`, drop **`+0.0221`**).
- **Open Challenge Solved (`Multimodal > Text-Only`):** Multimodal beats Text-Only by **`+0.0126` F1-Macro** on held-out Dev (**`0.5848` vs `0.5722`**, 95% painting-bootstrap CI **`[+0.0047, +0.0203]`**, `P(>0) = 1.000`, **`19/28` languages improved**, **`9/11` African languages improved** with **`+0.0199`** African gain!).

## 2. Benchmark Summary (Held-Out Dev: 86 Unseen Artworks, 28 Languages)

| System | Dev F1-Macro ↑ | 5F-CV F1-Macro ↑ | African 11 F1-Macro ↑ | Accuracy ↑ | Notes |
|---|---:|---:|---:|---:|---|
| Official GPU Baseline — Image-Only (`ViT`, 1h GPU) | 0.1610 | — | — | — | Overfits 1,572 unique training paintings |
| **Our Pure-Pixel Visual Branch (`V1+V2+V3`)** | **0.2550** | **0.2662** | **0.2526** | 0.3658 | `+0.0940` over GPU ViT (100% pure pixels) |
| Official GPU Baseline — Multimodal (`XLM-R + ViT`) | 0.5350 | — | — | — | Underperforms its own text-only (`-0.0150`, `9/28` langs) |
| Official GPU Baseline — Text-Only (`XLM-R`) | 0.5500 | — | — | — | Reference GPU baseline |
| **Our Text-Only Final Run (`predictions_text.csv`)** | **0.5722** | **0.5631** | **0.5340** | 0.6488 | 7 per-lang sparse + global shared + residual GBDT + OOF Macro-F1 tau (`100%` decoy match) |
| **Our Multimodal Final Run (`predictions_multimodal.csv`)** | **0.5848** | **0.5745** | **0.5539** | **0.6579** | Uncertainty-gated Bayesian PoE (`M1`) + Residual GBDT (`M2`) + Gated MLP (`M3`); **`19/28`** langs win (`9/11` Africa); McNemar `p = 1.02e-7` |

## 3. Reproduce & Submit to Codabench

```bash
# Development Phase (train strictly on train, evaluate on val + dev decoys)
python -m st1.pipeline --phase dev --n-jobs 6
python -m st1.verify_submission --phase dev

# Evaluation Phase (Jan 17, 2027 — trains on train+val, predicts phase_inputs/test/st1_test.csv)
python -m st1.pipeline --phase test --n-jobs 6
python -m st1.verify_submission --phase test
```

Codabench submission file (Development phase): **`st1/results/st1_dev_submission.zip`**
