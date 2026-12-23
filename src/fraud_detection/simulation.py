"""Reproducible 12-month incoming-data simulation.

Why a simulation at all?
    The assignment requires us to prove that the MLOps pipeline reacts to
    changing data. We cannot actually wait a year, so we synthesise a year
    of monthly batches from the base dataset with injected, increasing
    drift. Each month we run the same pipeline the CI/CD system runs.

Drift pattern for the 12 months:
    Months 1-3  : stable (no drift)
    Months 4-6  : mild drift on `Amount` + `V14` (small shift + scale)
    Months 7-9  : moderate drift on multiple features + slightly higher
                  fraud rate (gang changes tactics)
    Months 10-12: severe drift + concept shift (model starts underperforming)

Reproducibility: we fix all RNGs with (RANDOM_SEED + month_index).
"""
from __future__ import annotations

import argparse
import csv
import json
import logging
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from .config import (
    CANDIDATE_META_FILE,
    CANDIDATE_MODEL_FILE,
    CHAMPION_META_FILE,
    CHAMPION_MODEL_FILE,
    DRIFT_PSI_ALERT,
    PROCESSED_DATA_DIR,
    RANDOM_SEED,
    SIMULATION_DATA_DIR,
    SIMULATION_MONTHS,
    SIMULATION_REPORT_DIR,
)
from .data_loader import load_dataset
from .drift import detect_drift, save_drift_report
from .preprocessing import NUMERIC_FEATURES, split_X_y
from .promotion import promote
from .train import train_and_evaluate

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Drift injection
# ---------------------------------------------------------------------------

def _drift_regime(month: int) -> dict:
    """Return a drift recipe (which features to shift, by how much)."""
    if month <= 3:
        return {"level": "none", "features": {}, "fraud_boost": 0.0}
    if month <= 6:
        return {"level": "mild",
                "features": {"Amount": ("shift_pct", 0.10), "V14": ("shift_sigma", 0.3)},
                "fraud_boost": 0.0001}
    if month <= 9:
        return {"level": "moderate",
                "features": {
                    "Amount": ("shift_pct", 0.25),
                    "V14": ("shift_sigma", 0.8),
                    "V4": ("shift_sigma", 0.6),
                    "V10": ("shift_sigma", 0.5),
                    "Time": ("shift_pct", 0.05),
                },
                "fraud_boost": 0.0005}
    return {"level": "severe",
            "features": {
                "Amount": ("shift_pct", 0.45),
                "V14": ("shift_sigma", 1.4),
                "V4": ("shift_sigma", 1.2),
                "V10": ("shift_sigma", 1.0),
                "V17": ("shift_sigma", 0.9),
                "V3": ("shift_sigma", 0.7),
            },
            "fraud_boost": 0.001}


def _inject_drift(df: pd.DataFrame, month: int) -> pd.DataFrame:
    """Return a drifted copy of the input batch for the given month."""
    regime = _drift_regime(month)
    rng = np.random.default_rng(RANDOM_SEED + month)
    out = df.copy()

    for feat, (kind, mag) in regime["features"].items():
        if feat not in out.columns:
            continue
        if kind == "shift_pct":
            mean_abs = float(np.abs(out[feat]).mean()) or 1.0
            out[feat] = out[feat] + mean_abs * mag
        elif kind == "shift_sigma":
            sigma = float(out[feat].std()) or 1.0
            out[feat] = out[feat] + sigma * mag

    # Optionally flip a few more negatives to positive to model emerging patterns
    boost = regime["fraud_boost"]
    if boost > 0:
        negatives_idx = out.index[out["Class"] == 0]
        n_flip = min(int(len(negatives_idx) * boost), len(negatives_idx))
        if n_flip > 0:
            flip = rng.choice(negatives_idx, size=n_flip, replace=False)
            out.loc[flip, "Class"] = 1
    out.attrs["drift_level"] = regime["level"]
    return out


def build_monthly_batches(
    df: pd.DataFrame,
    n_months: int = SIMULATION_MONTHS,
    batch_size: int | None = None,
) -> list[pd.DataFrame]:
    """Partition the dataset into `n_months` monthly batches with injected drift.

    We keep ~50% of the data as the initial training (month 0) baseline, and
    distribute the remaining 50% across the 12 months.
    """
    rng = np.random.default_rng(RANDOM_SEED)
    shuffled = df.sample(frac=1.0, random_state=RANDOM_SEED).reset_index(drop=True)
    half = len(shuffled) // 2
    base = shuffled.iloc[:half].copy()
    stream = shuffled.iloc[half:].copy()

    SIMULATION_DATA_DIR.mkdir(parents=True, exist_ok=True)
    base_path = SIMULATION_DATA_DIR / "month_00_baseline.csv"
    base.to_csv(base_path, index=False)

    if batch_size is None:
        batch_size = max(1, len(stream) // n_months)

    monthly: list[pd.DataFrame] = []
    for m in range(1, n_months + 1):
        start = (m - 1) * batch_size
        end = m * batch_size if m < n_months else len(stream)
        batch = stream.iloc[start:end].copy()
        drifted = _inject_drift(batch, m)
        drifted.to_csv(SIMULATION_DATA_DIR / f"month_{m:02d}.csv", index=False)
        monthly.append(drifted)
    return monthly


# ---------------------------------------------------------------------------
# Per-month pipeline step
# ---------------------------------------------------------------------------

@dataclass
class MonthResult:
    month: int
    drift_level: str
    drift_alert: bool
    drift_max_psi: float
    drift_reason: str
    retrain_triggered: bool
    candidate_roc_auc: float | None
    candidate_pr_auc: float | None
    candidate_recall: float | None
    champion_pr_auc_before: float | None
    promoted: bool
    promotion_reason: str
    champion_version_after: str | None
    api_smoke_ok: bool | None

    def to_dict(self) -> dict:
        return asdict(self)


def _api_smoke_check() -> bool:
    """Spin the Flask app in-process with the current champion and score a row."""
    try:
        from .api import create_app

        app = create_app()
        client = app.test_client()
        from .config import API_KEY

        # One-row payload using zeroes — just a health-of-serving check
        sample = {f: 0.0 for f in NUMERIC_FEATURES}
        rsp = client.post(
            "/predict",
            json={"applications": [sample]},
            headers={"X-API-Key": API_KEY},
        )
        return rsp.status_code == 200
    except Exception as exc:  # noqa: BLE001
        logger.warning("API smoke check failed: %s", exc)
        return False


def run_month(month: int,
              reference_df: pd.DataFrame,
              month_batch: pd.DataFrame,
              force_retrain: bool = False) -> MonthResult:
    drift_result = detect_drift(reference_df, month_batch, features=NUMERIC_FEATURES)
    save_drift_report(
        drift_result,
        SIMULATION_REPORT_DIR / f"drift_month_{month:02d}.json",
    )

    retrain = bool(force_retrain or drift_result.alert)
    candidate_metrics = None
    promotion_decision = None
    api_ok = None
    champion_pr_before = None

    if CHAMPION_META_FILE.exists():
        with open(CHAMPION_META_FILE, encoding="utf-8") as f:
            champion_pr_before = float(json.load(f).get("pr_auc", 0.0))

    if retrain:
        # Train on reference + this month's data (simulates the agency keeping
        # past applications and retraining when drift fires or monthly cron hits)
        training_df = pd.concat([reference_df, month_batch], ignore_index=True)
        candidate_metrics = train_and_evaluate(
            training_df,
            model_type="logreg",
            mlflow_run_name=f"retrain-month-{month:02d}",
        )
        promotion_decision = promote()
        if promotion_decision.promoted:
            api_ok = _api_smoke_check()

    champion_version_after = None
    if CHAMPION_META_FILE.exists():
        with open(CHAMPION_META_FILE, encoding="utf-8") as f:
            champion_version_after = json.load(f).get("version")

    return MonthResult(
        month=month,
        drift_level=month_batch.attrs.get("drift_level", "none"),
        drift_alert=drift_result.alert,
        drift_max_psi=drift_result.max_psi,
        drift_reason=drift_result.reason,
        retrain_triggered=retrain,
        candidate_roc_auc=candidate_metrics.roc_auc if candidate_metrics else None,
        candidate_pr_auc=candidate_metrics.pr_auc if candidate_metrics else None,
        candidate_recall=candidate_metrics.recall if candidate_metrics else None,
        champion_pr_auc_before=champion_pr_before,
        promoted=bool(promotion_decision and promotion_decision.promoted),
        promotion_reason=(promotion_decision.reason if promotion_decision else "no retrain"),
        champion_version_after=champion_version_after,
        api_smoke_ok=api_ok,
    )


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------

def _write_reports(results: list[MonthResult]) -> None:
    SIMULATION_REPORT_DIR.mkdir(parents=True, exist_ok=True)
    # CSV
    csv_path = SIMULATION_REPORT_DIR / "simulation_report.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0].to_dict().keys()))
        writer.writeheader()
        for r in results:
            writer.writerow(r.to_dict())

    # Markdown
    md_path = SIMULATION_REPORT_DIR / "simulation_report.md"
    lines = [
        "# 12-Month Simulation Report",
        "",
        f"Generated: {datetime.now(timezone.utc).isoformat()}",
        "",
        "| Month | Drift | Max PSI | Alert | Retrain | Cand ROC-AUC | Cand PR-AUC | Promoted | API OK |",
        "|-------|-------|---------|-------|---------|--------------|-------------|----------|--------|",
    ]
    for r in results:
        lines.append(
            f"| {r.month:02d} | {r.drift_level} | {r.drift_max_psi:.3f} | "
            f"{'yes' if r.drift_alert else 'no'} | "
            f"{'yes' if r.retrain_triggered else 'no'} | "
            f"{(f'{r.candidate_roc_auc:.4f}' if r.candidate_roc_auc is not None else '-')} | "
            f"{(f'{r.candidate_pr_auc:.4f}' if r.candidate_pr_auc is not None else '-')} | "
            f"{'yes' if r.promoted else 'no'} | "
            f"{('yes' if r.api_smoke_ok else ('no' if r.api_smoke_ok is False else '-'))} |"
        )
    lines.append("")
    lines.append(f"Drift alert threshold (PSI): {DRIFT_PSI_ALERT}")
    md_path.write_text("\n".join(lines), encoding="utf-8")
    logger.info("Wrote %s and %s", csv_path, md_path)


def run_simulation(
    months: int = SIMULATION_MONTHS,
    bootstrap_champion: bool = True,
    monthly_cron: bool = True,
) -> list[MonthResult]:
    """End-to-end simulation. Returns per-month results."""
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)

    logger.info("Loading base dataset...")
    df = load_dataset()

    logger.info("Building %d monthly batches with drift injection...", months)
    monthly = build_monthly_batches(df, n_months=months)
    base = pd.read_csv(SIMULATION_DATA_DIR / "month_00_baseline.csv")

    if bootstrap_champion and not CHAMPION_MODEL_FILE.exists():
        logger.info("No champion yet — training initial model on baseline...")
        train_and_evaluate(base, model_type="logreg",
                           mlflow_run_name="initial-training")
        promote()  # Promotes because no champion existed before.

    results: list[MonthResult] = []
    for i, batch in enumerate(monthly, start=1):
        logger.info("=== Simulated month %02d (drift=%s) ===",
                    i, batch.attrs.get('drift_level'))
        # Monthly cron triggers retraining regardless of drift signal
        result = run_month(i, base, batch, force_retrain=monthly_cron)
        results.append(result)

    _write_reports(results)
    return results


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--months", type=int, default=SIMULATION_MONTHS)
    parser.add_argument("--no-cron", action="store_true",
                        help="Only retrain when drift alert fires (disable monthly schedule).")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    run_simulation(months=args.months, monthly_cron=not args.no_cron)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
