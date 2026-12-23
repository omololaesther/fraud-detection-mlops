"""Prepare one month of applications and check it for drift (used by GitHub Actions).

There is no live application feed in this project, so each pipeline run uses one
of the 12 simulated monthly batches. The batches are rebuilt from the public
dataset with a fixed random seed, so every run gets identical data.

Writes:
  drift_decision.json            - PSI per feature and the alert decision
  data/processed/training.csv    - baseline + this month's batch, for retraining

Usage:
    python scripts/check_month.py --month 8
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fraud_detection.config import (  # noqa: E402
    PROCESSED_DATA_DIR,
    PROJECT_ROOT,
    SIMULATION_DATA_DIR,
)
from fraud_detection.data_loader import load_dataset  # noqa: E402
from fraud_detection.drift import detect_drift  # noqa: E402
from fraud_detection.preprocessing import validate_input_frame  # noqa: E402
from fraud_detection.simulation import build_monthly_batches  # noqa: E402

REAL_DATASET_ROWS = 284_807


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--month", default="", help="1-12. Empty = current calendar month.")
    args = parser.parse_args()
    month = int(args.month) if args.month.strip() else datetime.now(timezone.utc).month
    if not 1 <= month <= 12:
        parser.error("month must be between 1 and 12")

    df = load_dataset()
    check = validate_input_frame(df, require_target=True)
    if not check.ok:
        raise SystemExit(f"Dataset check failed: {check.message}")
    if len(df) != REAL_DATASET_ROWS:
        # The loader falls back to made-up data if every download fails.
        raise SystemExit(f"Expected {REAL_DATASET_ROWS} rows, got {len(df)}: download failed?")

    batch = build_monthly_batches(df)[month - 1]
    baseline = pd.read_csv(SIMULATION_DATA_DIR / "month_00_baseline.csv")
    result = detect_drift(baseline, batch)

    decision = {"month": month, **result.to_dict()}
    (PROJECT_ROOT / "drift_decision.json").write_text(json.dumps(decision, indent=2), encoding="utf-8")

    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    pd.concat([baseline, batch], ignore_index=True).to_csv(
        PROCESSED_DATA_DIR / "training.csv", index=False)

    print(f"Month {month}: max PSI = {result.max_psi:.3f}, alert = {result.alert} ({result.reason})")

    if "GITHUB_OUTPUT" in os.environ:
        with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as f:
            f.write(f"month={month}\nalert={'true' if result.alert else 'false'}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
