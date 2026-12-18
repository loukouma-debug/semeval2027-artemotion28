# SemEval-2027 Task 12 (`ArtEmotion-28`) — Subtask 3 (ST3)

**Task:** *Image-Only Cross-Cultural Sentiment Prediction* — given only a painting image and a target language (zero captions, zero revealed source-language shares), predict the expected proportion of annotators in that culture who experience a positive emotion (`p_positive` in `[0, 1]`).

## Key Architecture Highlights (100% Pure Pixels, Dual-Backbone)
1. **100% Pure-Pixel Dual-Backbone Representation (`1,368-d`):**
   - `CLIP ViT-B/32` (`512-d`, L2-normalized pure pixels)
   - `SigLIP ViT-B/16` (`768-d`, WebLI multilingual, 196 patches = 4x finer spatial resolution than ViT-B/32, vision tower only)
   - `60` zero-shot emotion & cross-cultural visual probes + `28` computational color/HSV/edge/crimson statistics
   - Zero filename, artist, or title text parsing — strictly pure image pixels.
2. **All-Annotator Data Utilization (`n >= 1`):**
   - Trains on all `39,000+` training `(painting, language)` pairs (`152,447` votes) weighted by exact annotator counts `(k, n-k)`, while evaluating strictly on official `n >= 5` eligible pairs.
3. **Four Genuinely Diverse Model Families (Painting-Disjoint 5-Fold CV):**
   - **S1 (`HierarchicalDualBackboneLR`):** Full-resolution `1,368-d` 3-Level Hierarchical Binomial Logistic Regression (`Global -> Cultural Region -> Language`).
   - **S2 (`CulturalContrastMultiTaskNet`):** Multi-Task Low-Rank Cultural Factor Neural Network (`rank=8`) directly optimizing composite `Binomial NLL + lambda * (1 - Differentiable Within-Painting Pearson Contrast)`.
   - **S3 (`DualBackboneHierarchicalKNN`):** Multi-scale cosine k-NN in combined CLIP + SigLIP space with 3-level Empirical-Bayes shrinkage.
   - **S4 (`ResidualCulturalLightGBM`):** Leak-free OOF residual Binomial LightGBM anchored at `S1 + S2` over compact dual-backbone SVD + visual probes + color/texture cues.
4. **Anti-Overfitting Nested-CV Convex Ensemble:**
   - Simplex weights and temperature optimized strictly on painting-disjoint 5-fold OOF CV (`train` only), verified by nested 5-fold CV before touching held-out `val`.

## Usage
```bash
# 1. Extract pure-pixel SigLIP ViT-B/16 cache once (1,658 images)
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 .venv/bin/python -m st3.extract_siglip

# 2. Run full 5-fold CV, held-out Dev evaluation, and build Codabench zip
.venv/bin/python -m st3.pipeline --phase dev

# 3. Run automated verification audit
.venv/bin/python -m st3.verify_submission --phase dev

# 4. Evaluation phase (Jan 10–16, 2027, trains on train + val)
.venv/bin/python -m st3.pipeline --phase test
.venv/bin/python -m st3.verify_submission --phase test
```

## Main Notebooks
- `st3/st3_verification_and_pipeline.ipynb`: End-to-end verification audit, 5-fold CV vs held-out Dev benchmark, pure-pixel cache checks, and Codabench zip inspection.
- `st3/st3_results_and_presentation.ipynb`: Full diagnostic analysis, publication-ready 300-DPI figures (`st3/results/dev/figures/`), Pan-African language & subregion breakdown, and visual artwork contrast case studies.
