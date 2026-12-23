"""Train the fraud-detection model and log everything to MLflow.

The output is a single joblib artefact (preprocessing + classifier in one
pipeline) that the API loads at startup. A sidecar JSON file records the
training timestamp and evaluation metrics so the promotion gate can compare
champion vs candidate without re-running the test set.
"""
from __future__ import annotations

import argparse
import json
import logging
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from .config import (
    CANDIDATE_META_FILE,
    CANDIDATE_MODEL_FILE,
    MLFLOW_ARTIFACT_LOCATION,
    MLFLOW_EXPERIMENT,
    MLFLOW_TRACKING_URI,
    MODEL_REGISTRY_NAME,
    MODELS_DIR,
    RANDOM_SEED,
    REPORTS_DIR,
)
from .data_loader import load_dataset
from .preprocessing import build_preprocessing_pipeline, split_X_y

logger = logging.getLogger(__name__)


@dataclass
class TrainingMetrics:
    roc_auc: float
    pr_auc: float
    precision: float
    recall: float
    f1: float
    n_train: int
    n_test: int
    n_fraud_train: int
    n_fraud_test: int
    model_type: str
    training_timestamp: str
    version: str

    def to_dict(self) -> dict:
        return asdict(self)


def _build_classifier(model_type: str, class_weight: str | None = "balanced"):
    if model_type == "logreg":
        return LogisticRegression(
            max_iter=1000,
            class_weight=class_weight,
            random_state=RANDOM_SEED,
            solver="lbfgs",
        )
    if model_type == "rf":
        return RandomForestClassifier(
            n_estimators=200,
            max_depth=12,
            n_jobs=-1,
            class_weight=class_weight,
            random_state=RANDOM_SEED,
        )
    raise ValueError(f"Unknown model_type={model_type!r}")


def _version_string() -> str:
    """Timestamp-based version. CI can override with git SHA via env var."""
    import os

    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    sha = os.environ.get("GITHUB_SHA", "local")[:7]
    return f"{ts}-{sha}"


def train_and_evaluate(
    df: pd.DataFrame,
    model_type: str = "logreg",
    test_size: float = 0.25,
    output_model_path: Path = CANDIDATE_MODEL_FILE,
    output_meta_path: Path = CANDIDATE_META_FILE,
    mlflow_run_name: str | None = None,
) -> TrainingMetrics:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    X, y = split_X_y(df)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=RANDOM_SEED, stratify=y
    )

    pipeline: Pipeline = build_preprocessing_pipeline()
    pipeline.steps.append(("classifier", _build_classifier(model_type)))

    logger.info("Fitting %s (train=%d, test=%d, fraud_rate=%.4f)",
                model_type, len(y_train), len(y_test), y_train.mean())

    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    # Create experiment with explicit artifact location if it doesn't exist
    if mlflow.get_experiment_by_name(MLFLOW_EXPERIMENT) is None:
        mlflow.create_experiment(MLFLOW_EXPERIMENT, artifact_location=MLFLOW_ARTIFACT_LOCATION)
    mlflow.set_experiment(MLFLOW_EXPERIMENT)

    version = _version_string()
    run_name = mlflow_run_name or f"train-{version}"

    with mlflow.start_run(run_name=run_name) as run:
        mlflow.log_params({
            "model_type": model_type,
            "test_size": test_size,
            "random_seed": RANDOM_SEED,
            "n_train": len(y_train),
            "n_test": len(y_test),
            "class_weight": "balanced",
            "version": version,
        })

        pipeline.fit(X_train, y_train)
        y_proba = pipeline.predict_proba(X_test)[:, 1]
        y_pred = (y_proba >= 0.5).astype(int)

        metrics = TrainingMetrics(
            roc_auc=float(roc_auc_score(y_test, y_proba)),
            pr_auc=float(average_precision_score(y_test, y_proba)),
            precision=float(precision_score(y_test, y_pred, zero_division=0)),
            recall=float(recall_score(y_test, y_pred, zero_division=0)),
            f1=float(f1_score(y_test, y_pred, zero_division=0)),
            n_train=int(len(y_train)),
            n_test=int(len(y_test)),
            n_fraud_train=int(y_train.sum()),
            n_fraud_test=int(y_test.sum()),
            model_type=model_type,
            training_timestamp=datetime.now(timezone.utc).isoformat(),
            version=version,
        )
        mlflow.log_metrics({
            "roc_auc": metrics.roc_auc,
            "pr_auc": metrics.pr_auc,
            "precision": metrics.precision,
            "recall": metrics.recall,
            "f1": metrics.f1,
        })

        cm = confusion_matrix(y_test, y_pred)
        cm_path = REPORTS_DIR / f"confusion_matrix_{version}.json"
        with open(cm_path, "w", encoding="utf-8") as f:
            json.dump({"matrix": cm.tolist(),
                       "labels": ["legit", "fraud"]}, f, indent=2)
        mlflow.log_artifact(str(cm_path))

        cr_path = REPORTS_DIR / f"classification_report_{version}.json"
        cr = classification_report(y_test, y_pred, output_dict=True, zero_division=0)
        with open(cr_path, "w", encoding="utf-8") as f:
            json.dump(cr, f, indent=2)
        mlflow.log_artifact(str(cr_path))

        # Log to MLflow. Use pickle serialization so MLflow 3.x doesn't
        # require explicit skops trusted-type declarations for numpy.dtype.
        try:
            mlflow.sklearn.log_model(
                sk_model=pipeline,
                name="model",
                serialization_format="pickle",
                registered_model_name=MODEL_REGISTRY_NAME,
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("Model registry logging failed (ok for local run): %s", exc)
            mlflow.sklearn.log_model(
                sk_model=pipeline,
                name="model",
                serialization_format="pickle",
            )

        logger.info("MLflow run id=%s", run.info.run_id)

    # Persist local joblib + sidecar meta (what the API and the promotion gate use)
    joblib.dump(pipeline, output_model_path)
    with open(output_meta_path, "w", encoding="utf-8") as f:
        json.dump(metrics.to_dict(), f, indent=2)

    logger.info("Saved model: %s", output_model_path)
    logger.info("Metrics: ROC-AUC=%.4f, PR-AUC=%.4f, F1=%.4f",
                metrics.roc_auc, metrics.pr_auc, metrics.f1)
    return metrics


def main() -> int:
    parser = argparse.ArgumentParser(description="Train fraud detection model.")
    parser.add_argument("--model", default="logreg", choices=["logreg", "rf"])
    parser.add_argument("--data-csv", default=None,
                        help="Optional path to a CSV (otherwise auto-load the base dataset).")
    parser.add_argument("--run-name", default=None)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    if args.data_csv:
        df = pd.read_csv(args.data_csv)
    else:
        df = load_dataset()

    train_and_evaluate(df, model_type=args.model, mlflow_run_name=args.run_name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
