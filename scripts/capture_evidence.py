"""Capture presentation evidence from the live pipeline.

- hits the API via the test client, writes JSON request/response pairs
  into reports/figures/api_* as PNG-rendered text panels
- generates a drift HTML report (baseline vs month-12) and a PSI JSON
- builds a champion-metrics figure (precision/recall/F1 bars)
- builds a 12-month simulation summary figure
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fraud_detection.api import create_app  # noqa: E402
from fraud_detection.config import (  # noqa: E402
    API_KEY,
    CHAMPION_META_FILE,
    DRIFT_DIR,
    FIGURES_DIR,
    SIMULATION_DATA_DIR,
    SIMULATION_REPORT_DIR,
)
from fraud_detection.monitoring import generate_evidently_report  # noqa: E402
from fraud_detection.preprocessing import NUMERIC_FEATURES  # noqa: E402


def _save_text_panel(title: str, text: str, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(10, 7))
    ax.axis("off")
    ax.set_title(title, loc="left", fontsize=12, weight="bold", pad=12)
    ax.text(0.01, 0.98, text, family="monospace", fontsize=8.5, va="top")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def capture_api_evidence() -> None:
    app = create_app()
    client = app.test_client()

    # health
    r = client.get("/health")
    _save_text_panel(
        "GET /health",
        f"HTTP {r.status_code}\n\n{json.dumps(r.get_json(), indent=2)}",
        FIGURES_DIR / "api_health.png",
    )

    # predict - legit-looking
    sample_legit = {f: 0.0 for f in NUMERIC_FEATURES}
    sample_legit["Amount"] = 42.0
    req = {"applications": [sample_legit]}
    r = client.post("/predict", json=req, headers={"X-API-Key": API_KEY})
    _save_text_panel(
        "POST /predict  (headers: X-API-Key: ***)\n→ legitimate-looking application",
        f"Request:\n{json.dumps(req, indent=2)[:600]}\n\nHTTP {r.status_code}\n\nResponse:\n{json.dumps(r.get_json(), indent=2)}",
        FIGURES_DIR / "api_predict_legit.png",
    )

    # predict - fraud-looking (shift a known signal feature strongly)
    sample_fraud = {f: 0.0 for f in NUMERIC_FEATURES}
    sample_fraud["V14"] = -8.0
    sample_fraud["V10"] = -6.0
    sample_fraud["V4"] = 4.0
    sample_fraud["Amount"] = 2500.0
    req = {"applications": [sample_fraud]}
    r = client.post("/predict", json=req, headers={"X-API-Key": API_KEY})
    _save_text_panel(
        "POST /predict  → fraud-looking application",
        f"Request:\n{json.dumps(req, indent=2)[:600]}\n\nHTTP {r.status_code}\n\nResponse:\n{json.dumps(r.get_json(), indent=2)}",
        FIGURES_DIR / "api_predict_fraud.png",
    )

    # 401
    r = client.post("/predict", json={"applications": [sample_legit]})
    _save_text_panel(
        "POST /predict without API key",
        f"HTTP {r.status_code}\n\n{json.dumps(r.get_json(), indent=2)}",
        FIGURES_DIR / "api_predict_unauthorized.png",
    )

    # 400
    r = client.post("/predict", json={"applications": [{"foo": 1}]},
                    headers={"X-API-Key": API_KEY})
    _save_text_panel(
        "POST /predict with invalid payload",
        f"HTTP {r.status_code}\n\n{json.dumps(r.get_json(), indent=2)}",
        FIGURES_DIR / "api_predict_badrequest.png",
    )

    # model info
    r = client.get("/model/info", headers={"X-API-Key": API_KEY})
    body = r.get_json()
    text = json.dumps(body, indent=2)
    _save_text_panel(
        "GET /model/info",
        f"HTTP {r.status_code}\n\n{text[:2200]}",
        FIGURES_DIR / "api_model_info.png",
    )


def capture_champion_metrics() -> None:
    if not CHAMPION_META_FILE.exists():
        return
    with open(CHAMPION_META_FILE, encoding="utf-8") as f:
        meta = json.load(f)
    metrics_order = [("ROC-AUC", meta["roc_auc"]),
                     ("PR-AUC", meta["pr_auc"]),
                     ("Precision", meta["precision"]),
                     ("Recall", meta["recall"]),
                     ("F1", meta["f1"])]
    names = [m[0] for m in metrics_order]
    vals = [m[1] for m in metrics_order]
    colours = ["#54a24b" if v >= 0.7 else "#f58518" if v >= 0.3 else "#e45756"
               for v in vals]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    bars = ax.bar(names, vals, color=colours)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.015,
                f"{v:.3f}", ha="center", va="bottom", fontsize=10)
    ax.set_ylim(0, 1.05)
    ax.set_title(f"Champion model metrics (version {meta['version']})")
    ax.set_ylabel("Score")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "champion_metrics.png", dpi=150)
    plt.close(fig)


def capture_simulation_overview() -> None:
    csv = SIMULATION_REPORT_DIR / "simulation_report.csv"
    if not csv.exists():
        return
    df = pd.read_csv(csv)

    # Figure: PSI per month + promotion markers
    fig, ax1 = plt.subplots(figsize=(10, 4.5))
    ax1.plot(df["month"], df["drift_max_psi"], marker="o", color="#e45756", label="Max PSI")
    ax1.axhline(0.25, color="#e45756", linestyle="--", alpha=0.6, label="PSI alert threshold")
    ax1.set_xlabel("Simulated month")
    ax1.set_ylabel("Max PSI across features", color="#e45756")
    ax1.tick_params(axis="y", labelcolor="#e45756")
    for _, row in df.iterrows():
        if bool(row["promoted"]):
            ax1.scatter(row["month"], row["drift_max_psi"], s=160, zorder=5,
                        edgecolor="#54a24b", facecolor="none", linewidth=2)

    ax2 = ax1.twinx()
    ax2.plot(df["month"], df["candidate_pr_auc"], marker="s", color="#4c78a8",
             label="Candidate PR-AUC")
    ax2.set_ylabel("Candidate PR-AUC", color="#4c78a8")
    ax2.tick_params(axis="y", labelcolor="#4c78a8")

    ax1.set_title("12-month simulation — drift + model performance\n(green circle = model promoted)")
    ax1.set_xticks(df["month"])
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "simulation_overview.png", dpi=150)
    plt.close(fig)


def capture_drift_evidence() -> None:
    base_path = SIMULATION_DATA_DIR / "month_00_baseline.csv"
    m12_path = SIMULATION_DATA_DIR / "month_12.csv"
    if not (base_path.exists() and m12_path.exists()):
        return
    ref = pd.read_csv(base_path)
    cur = pd.read_csv(m12_path)
    out = DRIFT_DIR / "baseline_vs_month12.html"
    generate_evidently_report(ref, cur, out)


def main() -> int:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    DRIFT_DIR.mkdir(parents=True, exist_ok=True)
    capture_api_evidence()
    capture_champion_metrics()
    capture_simulation_overview()
    capture_drift_evidence()
    print("Evidence captured.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
