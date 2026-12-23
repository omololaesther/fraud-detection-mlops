"""Generate the system-architecture diagram (PNG) used in the presentation.

Pure matplotlib so the project has no Graphviz dependency.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fraud_detection.config import FIGURES_DIR  # noqa: E402


COLOURS = {
    "data":    "#4c78a8",
    "service": "#54a24b",
    "model":   "#f58518",
    "mlops":   "#b279a2",
    "monitor": "#e45756",
}


def _box(ax, x, y, w, h, text, colour, text_colour="white", fontsize=9):
    box = mpatches.FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0.02",
        linewidth=1, edgecolor="#333", facecolor=colour,
    )
    ax.add_patch(box)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
            color=text_colour, fontsize=fontsize, weight="bold")


def _arrow(ax, x1, y1, x2, y2, text=None, text_above=True, color="#555"):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle="->", lw=1.3, color=color))
    if text:
        mx, my = (x1 + x2) / 2, (y1 + y2) / 2
        offset = 0.25 if text_above else -0.4
        ax.text(mx, my + offset, text, ha="center", va="center",
                fontsize=8, color="#333", bbox=dict(boxstyle="round", fc="white", ec="#ccc"))


def main() -> int:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(14, 8))
    ax.set_xlim(0, 20)
    ax.set_ylim(0, 12)
    ax.axis("off")

    # Title
    ax.text(10, 11.4, "Fraud Detection MLOps Architecture",
            ha="center", va="center", fontsize=16, weight="bold")
    ax.text(10, 10.9, "DLBDSMTP01 — Task 3: Government Agency Fraud Detection",
            ha="center", va="center", fontsize=10, color="#555")

    # --- Row 1: Users / data ingestion --------------------------------
    _box(ax, 0.5, 8.5, 3, 1.5, "Applicants\n(online form)", COLOURS["data"])
    _box(ax, 5, 8.5, 3, 1.5, "Agency Backend\n(submit application)", COLOURS["data"])
    _arrow(ax, 3.5, 9.25, 5, 9.25)

    # --- Flask API ---------------------------------------------------
    _box(ax, 9.5, 8.5, 4.5, 1.5, "Flask REST API\n/predict  /health  /feedback",
         COLOURS["service"])
    _arrow(ax, 8, 9.25, 9.5, 9.25, "JSON\napplication")
    _box(ax, 15.5, 8.5, 4, 1.5, "Caseworker UI\n(review flagged apps)", COLOURS["data"])
    _arrow(ax, 14, 9.25, 15.5, 9.25, "probability")

    # --- Model + preprocessing in the API ----------------------------
    _box(ax, 10, 6, 4, 1.5, "Champion Pipeline\n(preprocessing + sklearn\nclassifier, joblib)",
         COLOURS["model"])
    _arrow(ax, 11.75, 8.5, 11.75, 7.5)
    _arrow(ax, 11.75, 7.5, 11.75, 8.5)

    # --- Prediction log ----------------------------------------------
    _box(ax, 15.5, 6, 4, 1.5, "Prediction Log\n(SQLite)", COLOURS["monitor"])
    _arrow(ax, 14, 7, 15.5, 7, "log row")

    # --- Row 3: offline / MLOps side ---------------------------------
    _box(ax, 0.5, 4, 3.5, 1.5, "Dataset\nKaggle ULB\nCreditcardFraud", COLOURS["data"])
    _box(ax, 5, 4, 3.5, 1.5, "Preprocessing\n(RobustScaler, imputer)", COLOURS["mlops"])
    _box(ax, 9.5, 4, 3.5, 1.5, "Training + Evaluation\n(sklearn + MLflow)", COLOURS["mlops"])
    _box(ax, 14, 4, 3.5, 1.5, "Promotion Gate\n(PR-AUC + recall rules)", COLOURS["mlops"])
    _box(ax, 18, 4, 1.8, 1.5, "Deploy\n(champion)", COLOURS["service"])

    _arrow(ax, 4, 4.75, 5, 4.75)
    _arrow(ax, 8.5, 4.75, 9.5, 4.75)
    _arrow(ax, 13, 4.75, 14, 4.75)
    _arrow(ax, 17.5, 4.75, 18, 4.75)

    # link training -> champion pipeline (api)
    _arrow(ax, 11.25, 5.5, 11.25, 6, "joblib + meta")

    # --- Monitoring row ----------------------------------------------
    _box(ax, 0.5, 1.5, 4, 1.5, "Data Drift Detector\n(PSI + Evidently)",
         COLOURS["monitor"])
    _box(ax, 6, 1.5, 4, 1.5, "MLflow Tracking\n+ Model Registry",
         COLOURS["mlops"])
    _box(ax, 11.5, 1.5, 4, 1.5, "GitHub Actions\nretrain.yml  drift-monitor.yml",
         COLOURS["mlops"])
    _box(ax, 16.5, 1.5, 3, 1.5, "Smoke Test\n(/predict)",
         COLOURS["service"])

    _arrow(ax, 15.5, 2.25, 16.5, 2.25)
    _arrow(ax, 13.5, 3, 13.5, 4, "trigger retrain", text_above=True)
    _arrow(ax, 8, 3, 8, 4, "metrics + runs", text_above=True)
    _arrow(ax, 2.5, 3, 2.5, 4, "monthly batches", text_above=True)
    _arrow(ax, 17.5, 6, 17.5, 3, "log preds", text_above=False)

    # Legend
    legend = [
        mpatches.Patch(color=COLOURS["data"], label="Data / users"),
        mpatches.Patch(color=COLOURS["service"], label="Serving"),
        mpatches.Patch(color=COLOURS["model"], label="Model"),
        mpatches.Patch(color=COLOURS["mlops"], label="MLOps automation"),
        mpatches.Patch(color=COLOURS["monitor"], label="Monitoring"),
    ]
    ax.legend(handles=legend, loc="lower center", ncol=5, frameon=False,
              bbox_to_anchor=(0.5, -0.02))

    out = FIGURES_DIR / "architecture.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
