"""Central project configuration.

Paths are resolved from the project root so that scripts, API, tests and
CI/CD workflows all read/write to the same locations.
"""
from __future__ import annotations

import os
from pathlib import Path

# Project root (two levels up from this file: src/fraud_detection/config.py -> project)
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Data locations
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
SIMULATION_DATA_DIR = DATA_DIR / "simulation"

# Model / reports
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
DRIFT_DIR = REPORTS_DIR / "drift"
SIMULATION_REPORT_DIR = REPORTS_DIR / "simulation"

# Model file names (champion = production, candidate = latest trained)
CHAMPION_MODEL_FILE = MODELS_DIR / "champion.joblib"
CANDIDATE_MODEL_FILE = MODELS_DIR / "candidate.joblib"
CHAMPION_META_FILE = MODELS_DIR / "champion_meta.json"
CANDIDATE_META_FILE = MODELS_DIR / "candidate_meta.json"

# MLflow tracking — SQLite backend (MLflow 3.x deprecated file store).
# Override via env var in CI/CD for a remote tracking server.
MLFLOW_DB = PROJECT_ROOT / "mlflow.db"
MLFLOW_ARTIFACTS_DIR = PROJECT_ROOT / "mlartifacts"
MLFLOW_TRACKING_URI = os.environ.get(
    "MLFLOW_TRACKING_URI", f"sqlite:///{MLFLOW_DB.as_posix()}"
)
MLFLOW_ARTIFACT_LOCATION = os.environ.get(
    "MLFLOW_ARTIFACT_LOCATION", MLFLOW_ARTIFACTS_DIR.as_posix()
)
MLFLOW_EXPERIMENT = os.environ.get("MLFLOW_EXPERIMENT", "fraud_detection")
MODEL_REGISTRY_NAME = "fraud_detector"

# API
API_KEY = os.environ.get("FRAUD_API_KEY", "dev-local-key")
PREDICTION_LOG_DB = PROJECT_ROOT / "predictions.db"

# Random seed for reproducibility
RANDOM_SEED = 42

# Dataset constants
TARGET_COLUMN = "Class"  # 1 = fraud, 0 = legitimate (ULB credit-card convention)

# Promotion criteria — a candidate replaces the champion only if ALL hold.
# These thresholds are deliberately conservative: a tiny metric jump is not
# enough to justify a production swap.
PROMOTION_MIN_ROC_AUC = 0.90
PROMOTION_MIN_PR_AUC = 0.60
PROMOTION_METRIC_DELTA = 0.005  # Candidate must beat champion by >= this on PR-AUC

# Drift detection
DRIFT_PSI_WARN = 0.10   # PSI >= 0.10 -> some drift
DRIFT_PSI_ALERT = 0.25  # PSI >= 0.25 -> significant drift, trigger retrain
DRIFT_FEATURE_FRACTION_ALERT = 0.30  # >=30% of features drifting -> alert

# Simulation
SIMULATION_MONTHS = 12
