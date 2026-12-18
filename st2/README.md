# ST2 Solution: Multimodal Cross-Cultural Empirical-Bayes & Residual Ensemble

Complete competitive pipeline for **SemEval-2027 Task 12 (ArtEmotion-28) — Subtask 2: Cross-Cultural Sentiment Divergence Prediction**.

## Interactive Jupyter Notebooks (Recommended)

Two pre-executed Jupyter notebooks are ready to open directly in VS Code / Antigravity IDE or Jupyter (using the `.venv` kernel):

1. **`st2/st2_verification_and_pipeline.ipynb`** — One-click verification of dataset integrity, visual CLIP cache, Codabench `.zip` archive compliance, all generated CSV/JSON result tables (`PASS` checks), and optional retraining (`dev` or `test`).
2. **`st2/st2_results_and_presentation.ipynb`** — Slide-by-slide tables, English presentation talking points, and 5 publication-quality figures (also saved at 300 DPI in `st2/results/dev/figures/`).

## Method Overview

Rather than treating each `(painting, source_language, target_language)` triple independently, our system models the joint cross-cultural emotional response to an unseen artwork by combining **multimodal artwork priors** with **joint Bayesian conditioning across all revealed source languages** on that artwork:

1. **Multimodal Artwork Features (`st2/features_visual.py`)**
   - **CLIP ViT-B/32** L2-normalized image embeddings (`512-d`) and parsed artwork style/title/artist prompt embeddings (`512-d`).
   - **28 Zero-Shot Cultural-Affect Probes**: cosine similarities with curated CLIP prompts covering the 8 ArtELingo emotions plus 20 cross-cultural divergence triggers (poverty/cold floor hardship, illness/mourning, war/violence, nudity/romance, religious iconography, pastoral nature, winter bleakness, abstract/surreal imagery).
   - **16 Computational Aesthetics Descriptors**: perceived luminance quantiles, dynamic range, dark-shadow/bright-highlight fractions, HSV saturation, redness/coolness dominance, Hasler–Süsstrunk colorfulness, spatial gradient energy, and log aspect ratio.

2. **Hierarchical Multimodal Visual Prior (`st2/models_visual.py`)**
   - **3-Level Sparse L2 Binomial Logistic Regression (`HierarchicalVisualModel`)**: decomposes visual-affective weights hierarchically across *Global* $\rightarrow$ *Cultural Region* $\rightarrow$ *Target Language* levels, alongside smoothed `art_style` and `artist` effects.
   - **Cosine-Kernel Visual Nearest-Neighbor Prior (`VisualKNNPriorModel`)**: non-parametric Empirical-Bayes Beta-Binomial smoothing over the top-$K$ visually and thematically closest training artworks.

3. **Multivariate Binomial-Logit Normal GLMM (`st2/models_glmm.py`)**
   - Models latent log-odds across all 28 languages on artwork $a$ as $\eta_a = \mu_a + \epsilon_a$, $\epsilon_a \sim \mathcal{N}(0, \Sigma)$, where $\mu_{a,l} = \text{logit}(\hat{p}^{\text{vis}}_{a,l})$ and $\Sigma$ is the unbiased latent residual covariance matrix (after exact Binomial sampling variance subtraction $\frac{\hat{p}(1-\hat{p})}{n-1}$), hierarchically shrunk toward regional, linguistic-family, and 8-emotion cultural profile similarities (in both full-rank and low-rank factor variants).
   - At inference time, recovers source annotator counts $(\hat{k}_s, \hat{n}_s)$ for **all** revealed source languages $S_a$ of artwork $a$, computes the exact joint MAP residual via Newton–Raphson on the strictly concave Binomial-Gaussian log-posterior, propagates Laplace posterior uncertainty $\hat{v}_{a,t}$ to each hidden target language $t$, and integrates $\mathbb{E}[\sigma(\eta_{a,t}) \mid \text{data}]$ via **11-point Gauss–Hermite quadrature**.

4. **Complementary Non-Linear & Probability-Space Models**
   - **Probability-Space Multi-Source Affinity (`st2/models_affinity.py`)**: precision-weighted linear transfer of source residuals in probability space.
   - **Residual Cultural LightGBM (`st2/models_gbdt.py`)**: gradient boosted trees initialized at the GLMM posterior log-odds (`init_score`), capturing non-linear inter-source cultural polarization/disagreement, regional/family partner shifts, 8-emotion target profiles, and visual triggers.
   - **Residual Gated Neural Network (`st2/models_mlp.py`)**: smooth PyTorch residual MLP with LayerNorm, SiLU, and Dropout trained directly on target-balanced Binomial Log-Loss.

5. **Simplex-Constrained Calibrated Opinion Pool (`st2/ensemble.py`)**
   - Optimizes non-negative simplex weights ($w_m \ge 0, \sum_m w_m = 1$), log-odds vs. linear pooling mix $\gamma$, and Platt temperature scaling directly on the **official hierarchical ST2 log-loss** over painting-disjoint out-of-fold validation.

## Benchmark Results

### 1. Held-Out Development Split (`phase_inputs/dev/st2_test.csv` — 83 unseen `val` paintings, 2,320 triples)

Trained strictly on `split == 'train'` (`1,572` paintings), evaluated with the official hierarchical scorer:

| System | Hierarchical Log-Loss (bits, $\downarrow$) | Flat Log-Loss ($\downarrow$) | Hierarchical JSD ($\downarrow$) | Cross-Lingual Shift $r$ ($\uparrow$) |
|---|---:|---:|---:|---:|
| Copy source share (`w = 1.0`) | 1.0535 | 1.0333 | 0.1033 | 0.0000 |
| Predict `0.5` everywhere | 1.0000 | 1.0000 | 0.1437 | 0.5249 |
| Target-language prior only | 0.8814 | 0.8757 | 0.1062 | 0.5556 |
| **Official ST2 Baseline (`blend.py`, `w = 0.55`)** | **0.7954** | **0.7893** | **0.0791** | **0.5556** |
| Multimodal Visual Prior only (0 revealed sources) | 0.7597 | 0.7525 | 0.0662 | 0.6828 |
| Low-Rank Cross-Cultural GLMM (no image) | 0.7367 | 0.7230 | 0.0633 | 0.7153 |
| Visual-Conditioned Multi-Source Affinity | 0.7320 | 0.7273 | 0.0598 | 0.7091 |
| Visual-Conditioned Cross-Cultural GLMM | 0.7144 | 0.7044 | 0.0550 | 0.7470 |
| Residual Gated Neural MLP | 0.7079 | 0.6992 | 0.0515 | 0.7512 |
| Residual Cultural LightGBM | 0.7067 | 0.6982 | 0.0515 | 0.7530 |
| **Final Opinion-Pool Ensemble (`st2_dev_submission.zip`)** | **0.7073** | **0.6986** | **0.0516** | **0.7524** |

- **20 / 21 target languages improved** over the official baseline (largest gains: Burmese `-0.196`, Thai `-0.155`, Swahili `-0.149`, Vietnamese `-0.147`, Tamil `-0.136`, Kyrgyz `-0.135`, Yoruba `-0.126`, Malay `-0.113` bits).

### 2. 5-Fold Painting-Level Out-of-Fold CV (`train` — 1,553 multi-language paintings, 176,920 simulated triples)

| Model | Hierarchical Log-Loss ($\downarrow$) | Flat Log-Loss ($\downarrow$) | Hierarchical JSD ($\downarrow$) | Shift Pearson $r$ ($\uparrow$) |
|---|---:|---:|---:|---:|
| Copy source share | 0.9691 | 1.0189 | 0.1015 | 0.0000 |
| Official ST2 Baseline (`blend w = 0.55`) | 0.7612 | 0.7765 | 0.0895 | 0.5027 |
| Hierarchical Visual Prior only | 0.7118 | 0.7367 | 0.0736 | 0.6621 |
| Low-Rank Cross-Cultural GLMM | 0.6837 | 0.6955 | 0.0675 | 0.7062 |
| Visual-Conditioned GLMM (Low-Rank) | 0.6528 | 0.6729 | 0.0574 | 0.7476 |
| Residual Gated Neural MLP | 0.6463 | 0.6689 | 0.0537 | 0.7519 |
| Residual Cultural LightGBM | 0.6474 | 0.6684 | 0.0542 | 0.7523 |
| **Calibrated Opinion-Pool Ensemble (Nested OOF)** | **0.6470** | **0.6684** | **0.0542** | **0.7527** |

## Usage

Run from the repository root (`/home/loukouma/artemotion-28`):

```bash
# Development phase (trains strictly on `train` split, predicts `phase_inputs/dev/st2_test.csv`)
.venv/bin/python -m st2.pipeline --phase dev

# Verify a generated submission archive
.venv/bin/python -m st2.verify_submission --phase dev

# Evaluation phase (trains on `train + val` combined once `phase_inputs/test/st2_test.csv` is released)
.venv/bin/python -m st2.pipeline --phase test
```

## Outputs

- `st2/results/<phase>/predictions.csv` — formatted predictions (`painting,source_language,target_language,p_positive`)
- `st2/results/st2_<phase>_submission.zip` — verified upload-ready Codabench archive containing top-level `predictions.csv`
- `st2/results/<phase>/cv_summary.csv` — 5-fold painting-level out-of-fold CV metrics
- `st2/results/dev/heldout_dev_benchmark.csv` & `heldout_dev_per_language.csv` — held-out `val` split evaluation breakdown
