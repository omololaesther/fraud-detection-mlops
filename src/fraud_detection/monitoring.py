"""Monitoring glue code.

Produces two complementary outputs:
  1. Evidently HTML report showing feature distribution shift
     (reference vs current). Used in the slides as the drift dashboard.
  2. A Markdown performance monitoring report, built from the prediction log
     and the labelled subset (when ground truth is available).

Model-version tracking happens in MLflow (see train.py). This module only
handles the data/prediction side of monitoring.
"""
from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from .config import DRIFT_DIR, REPORTS_DIR
from .drift import detect_drift
from .prediction_log import summary_stats

logger = logging.getLogger(__name__)


def generate_evidently_report(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    output_html: Path,
) -> Path:
    """Write an Evidently Report HTML for the given reference/current pair.

    Falls back to a plain-HTML PSI summary when Evidently's API doesn't match
    the installed version (Evidently has changed its API between versions;
    the fallback keeps the pipeline reliable).
    """
    output_html.parent.mkdir(parents=True, exist_ok=True)
    try:
        from evidently import Report
        from evidently.presets import DataDriftPreset

        report = Report(metrics=[DataDriftPreset()])
        snapshot = report.run(reference_data=reference, current_data=current)
        # Evidently >= 0.5 API
        if hasattr(snapshot, "save_html"):
            snapshot.save_html(str(output_html))
        else:
            report.save_html(str(output_html))
        logger.info("Evidently report saved: %s", output_html)
        return output_html
    except Exception as exc:  # noqa: BLE001
        logger.warning("Evidently report failed (%s) — using PSI HTML fallback", exc)

    psi = detect_drift(reference, current)
    html = _render_psi_html(psi, reference_size=len(reference), current_size=len(current))
    output_html.write_text(html, encoding="utf-8")
    logger.info("PSI fallback report saved: %s", output_html)
    return output_html


def _render_psi_html(psi, reference_size: int, current_size: int) -> str:
    rows = "".join(
        f"<tr><td>{f}</td><td>{v:.4f}</td><td>{_psi_bucket(v)}</td></tr>"
        for f, v in sorted(psi.per_feature_psi.items(), key=lambda x: -x[1])
    )
    alert_colour = "#e45756" if psi.alert else "#54a24b"
    return (
        "<html><head><meta charset='utf-8'>"
        "<title>Drift report</title>"
        "<style>body{font-family:sans-serif;margin:24px}table{border-collapse:collapse}"
        "td,th{padding:6px 12px;border:1px solid #ddd}"
        "h2{margin-top:0}"
        "</style></head><body>"
        f"<h2>Data-drift report (PSI)</h2>"
        f"<p>Reference n={reference_size:,}, current n={current_size:,}</p>"
        f"<p><b style='color:{alert_colour}'>Alert: {psi.alert}</b> — {psi.reason}</p>"
        f"<p>Max PSI: {psi.max_psi:.4f} · Warn-level features: {psi.n_warn_features} "
        f"· Alert-level features: {psi.n_alert_features}</p>"
        "<table><tr><th>Feature</th><th>PSI</th><th>Bucket</th></tr>"
        f"{rows}</table></body></html>"
    )


def _psi_bucket(v: float) -> str:
    from .config import DRIFT_PSI_ALERT, DRIFT_PSI_WARN

    if v >= DRIFT_PSI_ALERT:
        return "alert"
    if v >= DRIFT_PSI_WARN:
        return "warn"
    return "stable"


def generate_performance_summary(output_path: Path | None = None) -> dict:
    """Aggregate the prediction log into a performance snapshot.

    Important distinction (documented in MONITORING.md): accuracy / F1 from
    the labelled-subset are a *lagging* indicator — they can only be
    computed once ground truth arrives via the /feedback endpoint. The
    unlabelled portion is monitored only via (a) distribution drift and
    (b) prediction-rate shift, both of which are *leading* indicators.
    """
    stats = summary_stats()
    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "total_predictions": stats["total_predictions"],
        "avg_fraud_probability": stats["avg_probability"],
        "fraud_flag_rate": stats["fraud_flag_rate"],
        "n_labelled": stats["n_labelled"],
        "labelled_accuracy": stats["accuracy_on_labelled"],
        "notes": [
            "Accuracy-on-labelled is computed only on predictions for which the "
            "agency later confirmed/denied fraud via /feedback.",
            "Fraud_flag_rate is a leading indicator — a sudden shift usually "
            "signals either drift or an adversarial change.",
        ],
    }
    if output_path is None:
        output_path = REPORTS_DIR / "performance_monitor.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    return report
