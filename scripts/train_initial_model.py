"""Train the first champion model.

After this script finishes, the champion artefact is at
`models/champion.joblib` and the API will serve it.
"""
from __future__ import annotations

import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fraud_detection.data_loader import load_dataset  # noqa: E402
from fraud_detection.promotion import promote  # noqa: E402
from fraud_detection.train import train_and_evaluate  # noqa: E402


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    df = load_dataset()
    train_and_evaluate(df, model_type="logreg", mlflow_run_name="initial-champion")
    decision = promote()
    print(f"Promotion decision: {decision.promoted} ({decision.reason})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
