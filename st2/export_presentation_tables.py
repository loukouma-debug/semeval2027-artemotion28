"""Export enriched qualitative case studies and cross-cultural correlation matrix for presentation & analysis."""
from __future__ import annotations

import numpy as np
import pandas as pd

from st2.data import REPO_ROOT, aggregate_shares, build_painting_catalog, load_annotations
from st2.metrics import elementwise_log_loss
from st2.models_glmm import CrossCulturalGLMM


def main() -> None:
    out_dir = REPO_ROOT / "st2" / "results" / "dev"
    out_dir.mkdir(parents=True, exist_ok=True)

    ann = load_annotations()
    cat = build_painting_catalog(annotations_df=ann)
    train_ann = ann[ann["split"] == "train"].reset_index(drop=True)
    val_ann = ann[ann["split"] == "val"].reset_index(drop=True)

    train_shares = aggregate_shares(train_ann, min_annotators=5)
    val_shares = aggregate_shares(val_ann, min_annotators=5)

    # 1. Export learned 25x25 cross-cultural latent correlation matrix (for languages with >=15 train paintings)
    glmm = CrossCulturalGLMM(cov_scale=0.94, prior_temp=1.0).fit(train_shares, all_annotations_df=train_ann)
    diag_std = np.sqrt(np.diag(glmm.sigma_))
    corr_mat = glmm.sigma_ / np.outer(diag_std, diag_std)
    active_langs = sorted(train_shares["language"].value_counts()[lambda s: s >= 15].index.tolist())
    idxs = [glmm.lang_to_idx_[l] for l in active_langs]
    corr_df = pd.DataFrame(
        np.round(corr_mat[np.ix_(idxs, idxs)], 4),
        index=active_langs,
        columns=active_langs,
    )
    corr_path = out_dir / "cultural_correlation_matrix.csv"
    corr_df.to_csv(corr_path)

    # 2. Export enriched qualitative case-studies table on held-out `dev` (`val` split)
    dev_in = pd.read_csv(REPO_ROOT / "phase_inputs" / "dev" / "st2_test.csv")
    preds = pd.read_csv(out_dir / "predictions.csv")

    prior_tr = train_shares.groupby("language")["k"].sum() / train_shares.groupby("language")["n"].sum()
    overall_tr = train_shares["k"].sum() / train_shares["n"].sum()

    merged = (
        dev_in.merge(preds, on=["painting", "source_language", "target_language"])
        .merge(
            val_shares[["painting", "language", "k", "n", "p"]].rename(
                columns={"k": "k_target", "n": "n_target", "p": "gold_target_p"}
            ),
            left_on=["painting", "target_language"],
            right_on=["painting", "language"],
        )
        .drop(columns=["language"])
        .merge(cat[["painting", "image_name", "art_style", "artist"]], on="painting", how="left")
    )

    merged["baseline_p"] = np.round(
        0.55 * merged["source_p_positive"] + 0.45 * merged["target_language"].map(prior_tr).fillna(overall_tr),
        6,
    )
    merged["our_log_loss"] = np.round(
        elementwise_log_loss(merged["p_positive"].to_numpy(), merged["k_target"].to_numpy(), merged["n_target"].to_numpy()),
        4,
    )
    merged["baseline_log_loss"] = np.round(
        elementwise_log_loss(merged["baseline_p"].to_numpy(), merged["k_target"].to_numpy(), merged["n_target"].to_numpy()),
        4,
    )
    merged["gain_bits"] = np.round(merged["baseline_log_loss"] - merged["our_log_loss"], 4)
    merged["true_cultural_shift"] = np.round(merged["gold_target_p"] - merged["source_p_positive"], 4)
    merged["pred_cultural_shift"] = np.round(merged["p_positive"] - merged["source_p_positive"], 4)

    cols = [
        "painting",
        "image_name",
        "art_style",
        "source_language",
        "target_language",
        "source_p_positive",
        "gold_target_p",
        "k_target",
        "n_target",
        "true_cultural_shift",
        "baseline_p",
        "p_positive",
        "pred_cultural_shift",
        "baseline_log_loss",
        "our_log_loss",
        "gain_bits",
    ]
    cases_df = merged[cols].sort_values("gain_bits", ascending=False).reset_index(drop=True)
    cases_path = out_dir / "presentation_case_studies.csv"
    cases_df.to_csv(cases_path, index=False)
    print(f"Wrote {corr_path} ({corr_df.shape}) and {cases_path} ({len(cases_df)} rows)")
    print("\nTop 5 cross-cultural divergence wins for slides:")
    print(cases_df.head(5)[["painting", "source_language", "target_language", "source_p_positive", "gold_target_p", "baseline_p", "p_positive", "gain_bits"]].to_string(index=False))


if __name__ == "__main__":
    main()
