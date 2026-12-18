# SemEval-2027 Task 12 (`ArtEmotion-28`) — `loukouma` System & ACL Paper

**Author:** Loukouma Paul-Marie Wensan'na — *African Institute for Mathematical Sciences (AIMS)* (`loukouma@aims.ac.za`)

Unified, strictly leakage-free, **100% CPU-reproducible** framework addressing all three subtasks of **SemEval-2027 Task 12: ArtEmotion-28** across 28 languages (including 11 underrepresented African languages), accompanied by our ACL/SemEval System Description Paper (`paper/`), full assessment report (`report/`), and six executable verification/analysis notebooks.

---

## Headline Results (Held-Out Development Split)

All architectural choices, regularization constants, decision multipliers, and ensemble weights were selected strictly on painting-disjoint 5-fold cross-validation (`train` only, 0 painting overlap with `val`).

| Subtask | Primary Metric(s) | Official Baseline | **Ours (`loukouma`, CPU)** | Best Single Head | Audit |
| :--- | :--- | :---: | :---: | :--- | :---: |
| **ST1** | Multimodal F1-Macro ($\uparrow$) / Text-Only ($\uparrow$) / $\Delta_{\text{fus}}$ | `0.5350` / `0.5500` / `-0.0150` *(GPU)* | **`0.5990`** / **`0.5886`** / **`+0.0103`** *(Afr-11: `0.5640`, `+0.0149`)* | `M4 CatBoost` (`0.5999`) | **8/8 PASS** *(100% text decoy; McNemar $p=8.59\times10^{-5}$)* |
| **ST2** | Hier. Log-Loss ($\downarrow$) / JSD ($\downarrow$) / Shift $r$ ($\uparrow$) | `0.7954` / `0.0791` / `0.5556` | **`0.7014`** / **`0.0499`** / **`0.7588`** *(Afr-6: `0.6858`, `-0.0959` bits)* | `Residual XGBoost` (`0.7004`) / `MaskedNet` (`0.7012`) | **PASS** *(21/21 languages improved)* |
| **ST3** | Cultural Contrast $r$ ($\uparrow$) / Hier. Log-Loss ($\downarrow$) | `0.4484` / `0.7507` | **`0.4821`** / **`0.7405`** *(Afr-Cont: `0.5307`, `+0.0347`)* | `S1 Hier-LR + sub5` (`0.4924`) | **6/6 PASS** *(51/82 paintings improved)* |

---

## Methodological Highlights

1. **Shared 100% Pure-Pixel Four-Backbone Visual Bank (`2,904-d` active):** Combines frozen `CLIP ViT-B/32`, `SigLIP ViT-B/16`, `SigLIP-2 ViT-B/16`, and self-supervised `DINOv2-Base` (CLS) with 60 zero-shot affect/cultural probes and 28 RGB/HSV/edge/crimson features (`0` title or filename leakage in ST1 and ST3).
2. **3-Level Empirical Bayes Hierarchy & `sub5` Sampling-Bias Correction:** Shares strength across *Global $\rightarrow$ Cultural Subregion (10 regions) $\rightarrow$ Language (28 languages)* and introduces a training-only nuisance intercept $g_{\text{s5},\ell}\,\mathbf{1}[n_{a,\ell}<5]$ (zeroed at inference) that retains full $n \ge 1$ visual slopes while eliminating low-count baseline bias.
3. **Subtask-Specialized Multi-Paradigm Ensembles:**
   - **ST1:** 10 sparse TF-IDF models (including calibrated `OvR NB-LR`) + CPU INT8 ONNX multilingual Transformers (`Multilingual-E5-Small`, `DistilBERT-Sentiments`) + hybrid sparse-dense heads (`TD1–TD4`) fused with 4-branch visual Log-Likelihood Ratios (`V1–V4`) via entropy-gated Bayesian PoE (`M1`), `LightGBM` (`M2`), `Gated MLP` (`M3`), and `CatBoost` (`M4`).
   - **ST2:** 4-model visual prior pack + unbiased $n\ge2$ Multivariate Binomial-Logit GLMM (Empirical Bayes source counts + 11-point Gauss-Hermite quadrature) feeding Stage-2 `MaskedCulturalTransferNet` (4-head set-conditioned cross-attention), `Residual MLP`, `XGBoost`, `CatBoost`, and `LightGBM` pooled via exact analytic-gradient L-BFGS-B.
   - **ST3:** Asymmetric-regularized `S1` Hier-LR + `sub5`, `S1w` $\Sigma$-Wiener smoothing, `S2` 224-head 8-emotion multi-task softmax, `S3` multi-task Contrast + Aux neural network, `S4` degree-3 poly-cosine RKHS kernel, and leak-free OOF residual `CatBoost` / `LightGBM` / `XGBoost` (`S5–S7`).

---

## Repository Structure

```text
semeval2027-artemotion28/
├── paper/                              # Official ACL / SemEval System Description Paper (5-page main body + Appendices)
│   ├── main.tex                        # Non-anonymous [final]{acl} LaTeX source
│   ├── main.pdf                        # Compiled vector PDF (11 pages total; 5 pages main body)
│   ├── custom.bib                      # Verified BibTeX bibliography
│   ├── acl.sty, acl_natbib.bst         # Official ACL style files
│   ├── figures/*.pdf                   # Colorblind-safe vector PDF figures
│   └── scripts/generate_figures.py     # Reproducible figure & error-analysis generator
├── report/                             # Extended 20-page system assessment report (LaTeX + PDF + 300-DPI figures)
├── st1/                                # Subtask 1 pipeline, verifier, dev results, and 2 Jupyter notebooks
├── st2/                                # Subtask 2 pipeline, verifier, dev results, and 2 Jupyter notebooks
├── st3/                                # Subtask 3 pipeline, verifier, dev results, and 2 Jupyter notebooks
├── requirements.txt                    # Python package requirements
└── README.md
```

---

## Reproducibility & Data Setup

Per the official SemEval-2027 Task 12 data-use guidelines, raw WikiArt images and ArtELingo-28 annotations are **not redistributed** here. To reproduce all experiments from scratch:

```bash
# 1. Clone the official ArtEmotion-28 dataset repository
git clone https://github.com/artemotion-28/artemotion-28.git
cd artemotion-28

# 2. Copy our system directories into the dataset root (or symlink annotations/, images/, phase_inputs/)
git clone https://github.com/loukouma-debug/semeval2027-artemotion28.git ../loukouma_sys
cp -r ../loukouma_sys/st1 ../loukouma_sys/st2 ../loukouma_sys/st3 ../loukouma_sys/paper ../loukouma_sys/report .

# 3. Install dependencies
python3 -m venv .venv && source .venv/bin/activate
pip install -r ../loukouma_sys/requirements.txt

# 4. Run full training, 5-fold CV, and Codabench submission verification (switch --phase dev -> test for Evaluation)
python -m st1.pipeline --phase dev && python -m st1.verify_submission --phase dev
python -m st2.pipeline --phase dev && python -m st2.verify_submission --phase dev
python -m st3.pipeline --phase dev && python -m st3.verify_submission --phase dev

# 5. Regenerate all vector PDF paper figures directly from workspace outputs
python paper/scripts/generate_figures.py
```

---

## Citation

If you use this codebase or dataset, please cite the underlying ArtELingo-28 benchmark:

```bibtex
@inproceedings{mohamed-etal-2024-artelingo28,
  title     = {No Culture Left Behind: {ArtELingo-28}, a Benchmark of {WikiArt} with Captions in 28 Languages},
  author    = {Mohamed, Youssef and Li, Runjia and Ahmad, Ibrahim Said and Haydarov, Kilichbek and Torr, Philip and Church, Kenneth and Elhoseiny, Mohamed},
  booktitle = {Proceedings of the 2024 Conference on Empirical Methods in Natural Language Processing},
  year      = {2024},
  pages     = {20939--20962},
  address   = {Miami, Florida, USA},
  publisher = {Association for Computational Linguistics}
}
```
