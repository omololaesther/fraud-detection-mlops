"""Exploratory Data Analysis.

Generates the figures used in the oral presentation and a text summary.
All figures land in reports/figures/.
"""
from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # headless
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from fraud_detection.config import FIGURES_DIR, REPORTS_DIR  # noqa: E402
from fraud_detection.data_loader import load_dataset  # noqa: E402
from fraud_detection.preprocessing import NUMERIC_FEATURES, validate_input_frame  # noqa: E402

logger = logging.getLogger(__name__)


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    df = load_dataset()
    logger.info("Dataset shape: %s", df.shape)

    # ---- Schema validation ----
    val = validate_input_frame(df, require_target=True)
    assert val.ok, val.message

    summary = {
        "n_rows": int(len(df)),
        "n_cols": int(df.shape[1]),
        "n_fraud": int(df["Class"].sum()),
        "fraud_rate": float(df["Class"].mean()),
        "n_duplicates": int(df.duplicated().sum()),
        "missing_per_col": df.isna().sum().to_dict(),
        "feature_describe": df[NUMERIC_FEATURES].describe().to_dict(),
    }

    with open(REPORTS_DIR / "eda_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, default=float)

    # ---- Class imbalance ----
    sns.set_theme(style="whitegrid")
    fig, ax = plt.subplots(figsize=(6, 4))
    counts = df["Class"].value_counts().sort_index()
    sns.barplot(x=["Legitimate (0)", "Fraud (1)"], y=counts.values, ax=ax, hue=["Legitimate (0)", "Fraud (1)"], legend=False)
    ax.set_yscale("log")
    ax.set_ylim(top=counts.max() * 4)  # extra headroom so bar labels don't overlap the title
    for i, v in enumerate(counts.values):
        ax.text(i, v, f"{v:,}\n({v/len(df):.3%})", ha="center", va="bottom")
    ax.set_title(f"Class imbalance — {len(df):,} applications", pad=12)
    ax.set_ylabel("Count (log scale)")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "class_imbalance.png", dpi=130)
    plt.close(fig)

    # ---- Amount distribution by class ----
    fig, ax = plt.subplots(figsize=(7, 4))
    bins = np.linspace(0, np.percentile(df["Amount"], 99), 60)
    sns.histplot(df.loc[df["Class"] == 0, "Amount"], bins=bins, ax=ax,
                 color="#4c78a8", label="Legit", stat="density", alpha=0.6)
    sns.histplot(df.loc[df["Class"] == 1, "Amount"], bins=bins, ax=ax,
                 color="#e45756", label="Fraud", stat="density", alpha=0.6)
    ax.set_title("Transaction Amount distribution")
    ax.set_xlabel("Amount (€)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "amount_distribution.png", dpi=130)
    plt.close(fig)

    # ---- Correlation heatmap (sample of features) ----
    sample_features = ["Time", "Amount"] + [f"V{i}" for i in (1, 2, 3, 4, 10, 11, 14, 17)]
    corr = df[sample_features + ["Class"]].corr()
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdBu_r", center=0, ax=ax)
    ax.set_title("Correlation heatmap (selected features vs Class)")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "correlation_heatmap.png", dpi=130)
    plt.close(fig)

    # ---- Feature distribution comparison (top signal features) ----
    top_features = ["V14", "V10", "V4", "V17", "V12", "V3"]
    fig, axes = plt.subplots(2, 3, figsize=(12, 7))
    for feat, ax in zip(top_features, axes.flatten()):
        sns.kdeplot(data=df, x=feat, hue="Class", common_norm=False, ax=ax,
                    palette={0: "#4c78a8", 1: "#e45756"})
        ax.set_title(f"Density of {feat} by class")
    fig.suptitle("Top signal features — fraud vs legitimate", y=1.02)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "signal_features_by_class.png", dpi=130, bbox_inches="tight")
    plt.close(fig)

    logger.info("EDA complete. Figures in %s", FIGURES_DIR)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
