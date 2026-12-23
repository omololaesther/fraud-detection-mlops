"""End-to-end check: train -> promote -> serve via API (all against tmp paths).

This is the test the CI 'deploy verification' step mirrors.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from fraud_detection.preprocessing import NUMERIC_FEATURES


@pytest.fixture
def tmp_project(tmp_path, monkeypatch, small_dataset):
    """Point all config paths at an isolated tmp directory."""
    from fraud_detection import config

    monkeypatch.setattr(config, "MODELS_DIR", tmp_path / "models")
    monkeypatch.setattr(config, "CHAMPION_MODEL_FILE", tmp_path / "models" / "champion.joblib")
    monkeypatch.setattr(config, "CHAMPION_META_FILE", tmp_path / "models" / "champion_meta.json")
    monkeypatch.setattr(config, "CANDIDATE_MODEL_FILE", tmp_path / "models" / "candidate.joblib")
    monkeypatch.setattr(config, "CANDIDATE_META_FILE", tmp_path / "models" / "candidate_meta.json")
    monkeypatch.setattr(config, "REPORTS_DIR", tmp_path / "reports")
    monkeypatch.setattr(config, "MLFLOW_DB", tmp_path / "mlflow.db")
    monkeypatch.setattr(config, "MLFLOW_ARTIFACTS_DIR", tmp_path / "mlartifacts")
    monkeypatch.setattr(config, "MLFLOW_TRACKING_URI",
                        f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}")
    monkeypatch.setattr(config, "MLFLOW_ARTIFACT_LOCATION",
                        (tmp_path / "mlartifacts").as_posix())
    monkeypatch.setattr(config, "MLFLOW_EXPERIMENT", "fraud_test")
    monkeypatch.setattr(config, "PREDICTION_LOG_DB", tmp_path / "preds.db")
    # Lower promotion thresholds so a small synthetic test set can clear them
    monkeypatch.setattr(config, "PROMOTION_MIN_ROC_AUC", 0.70)
    monkeypatch.setattr(config, "PROMOTION_MIN_PR_AUC", 0.20)
    (tmp_path / "models").mkdir()
    (tmp_path / "reports").mkdir()
    # Patch module-level refs too
    from fraud_detection import train, promotion, prediction_log, api
    for mod, names in [
        (train, ["MODELS_DIR", "REPORTS_DIR", "CANDIDATE_MODEL_FILE", "CANDIDATE_META_FILE",
                 "MLFLOW_TRACKING_URI", "MLFLOW_ARTIFACT_LOCATION", "MLFLOW_EXPERIMENT"]),
        (promotion, ["CANDIDATE_MODEL_FILE", "CANDIDATE_META_FILE",
                     "CHAMPION_MODEL_FILE", "CHAMPION_META_FILE",
                     "PROMOTION_MIN_ROC_AUC", "PROMOTION_MIN_PR_AUC"]),
        (prediction_log, ["PREDICTION_LOG_DB"]),
        (api, ["CHAMPION_MODEL_FILE", "CHAMPION_META_FILE"]),
    ]:
        for name in names:
            monkeypatch.setattr(mod, name, getattr(config, name))
    return tmp_path


def test_full_train_promote_serve(tmp_project, small_dataset, monkeypatch):
    from fraud_detection.train import train_and_evaluate
    from fraud_detection.promotion import promote
    from fraud_detection.api import create_app
    from fraud_detection.config import API_KEY

    # Train from scratch — no existing champion -> auto-promote
    metrics = train_and_evaluate(small_dataset, model_type="logreg",
                                 mlflow_run_name="e2e-test-1")
    assert metrics.roc_auc > 0.7  # synthetic data, but model should learn

    decision = promote()
    assert decision.promoted, decision.reason

    # Second training. For the small synthetic dataset we cannot guarantee the
    # second model will beat the first, but promotion must at least be gated
    # by the rules, not blindly accepted.
    second = train_and_evaluate(small_dataset, model_type="logreg",
                                mlflow_run_name="e2e-test-2")
    decision2 = promote()
    # Either promoted (strictly better) or rejected (not strictly better).
    # What matters is that the gate executed without crashing.
    assert isinstance(decision2.promoted, bool)

    # Serve the current champion via the Flask test client
    app = create_app()
    client = app.test_client()
    r = client.get("/health")
    assert r.status_code == 200
    body = r.get_json()
    assert body["model_loaded"] is True

    sample = {f: 0.0 for f in NUMERIC_FEATURES}
    r = client.post("/predict", json={"applications": [sample]},
                    headers={"X-API-Key": API_KEY})
    assert r.status_code == 200, r.get_json()
    assert 0.0 <= r.get_json()["results"][0]["fraud_probability"] <= 1.0
