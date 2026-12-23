"""CLI: produce a drift report between two CSVs.

Usage:
    python scripts/run_drift_report.py \
        --reference data/simulation/month_00_baseline.csv \
        --current   data/simulation/month_12.csv \
        --out       reports/drift/month_12.html
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fraud_detection.drift import detect_drift, save_drift_report  # noqa: E402
from fraud_detection.monitoring import generate_evidently_report  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference", required=True)
    parser.add_argument("--current", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--json-out", default=None)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ref = pd.read_csv(args.reference)
    cur = pd.read_csv(args.current)

    html_path = Path(args.out)
    generate_evidently_report(ref, cur, html_path)

    psi = detect_drift(ref, cur)
    json_path = Path(args.json_out) if args.json_out else html_path.with_suffix(".json")
    save_drift_report(psi, json_path)

    print(f"HTML -> {html_path}")
    print(f"JSON -> {json_path}  (alert={psi.alert}, max_psi={psi.max_psi:.4f})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
