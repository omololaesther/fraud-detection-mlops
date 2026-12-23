"""API tests — uses a temporary trained model fixture."""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import pytest

from fraud_detection.config import API_KEY
from fraud_detection.preprocessing import NUMERIC_FEATURES


@pytest.fixture
def api_client(tmp_path, monkeypatch, trained_pipeline):
    """Build a Flask test client backed by a disposable trained model."""
    model_file = tmp_path / "champion.joblib"
    meta_file = tmp_path / "champion_meta.json"
    joblib.dump(trained_pipeline, model_file)
    meta_file.write_text(json.dumps({"version": "test-v0", "roc_auc": 0.9}))

    # Patch config paths before importing api
    from fraud_detection import api as api_mod
    from fraud_detection import config

    monkeypatch.setattr(config, "CHAMPION_MODEL_FILE", model_file)
    monkeypatch.setattr(config, "CHAMPION_META_FILE", meta_file)
    monkeypatch.setattr(config, "PREDICTION_LOG_DB", tmp_path / "preds.db")
    monkeypatch.setattr(api_mod, "CHAMPION_MODEL_FILE", model_file)
    monkeypatch.setattr(api_mod, "CHAMPION_META_FILE", meta_file)
    # prediction_log reads PREDICTION_LOG_DB via module import, patch its ref
    from fraud_detection import prediction_log
    monkeypatch.setattr(prediction_log, "PREDICTION_LOG_DB", tmp_path / "preds.db")

    app = api_mod.create_app()
    return app.test_client()


def _sample():
    return {f: 0.0 for f in NUMERIC_FEATURES}


def test_health_no_auth(api_client):
    r = api_client.get("/health")
    assert r.status_code == 200
    body = r.get_json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True


def test_predict_requires_auth(api_client):
    r = api_client.post("/predict", json={"applications": [_sample()]})
    assert r.status_code == 401


def test_predict_returns_probability(api_client):
    r = api_client.post(
        "/predict",
        json={"applications": [_sample()]},
        headers={"X-API-Key": API_KEY},
    )
    assert r.status_code == 200
    body = r.get_json()
    assert body["n"] == 1
    assert 0.0 <= body["results"][0]["fraud_probability"] <= 1.0
    assert "prediction_id" in body["results"][0]


def test_predict_handles_batch(api_client):
    r = api_client.post(
        "/predict",
        json={"applications": [_sample(), _sample(), _sample()]},
        headers={"X-API-Key": API_KEY},
    )
    assert r.status_code == 200
    assert r.get_json()["n"] == 3


def test_invalid_body_returns_400(api_client):
    r = api_client.post("/predict", data="not json",
                        headers={"X-API-Key": API_KEY, "Content-Type": "text/plain"})
    assert r.status_code == 400


def test_missing_features_returns_400(api_client):
    r = api_client.post("/predict",
                        json={"applications": [{"foo": 1}]},
                        headers={"X-API-Key": API_KEY})
    assert r.status_code == 400


def test_feedback_updates_label(api_client):
    pred = api_client.post(
        "/predict", json={"applications": [_sample()]},
        headers={"X-API-Key": API_KEY},
    ).get_json()
    pid = pred["results"][0]["prediction_id"]
    r = api_client.post(
        "/feedback", json={"prediction_id": pid, "true_label": 1},
        headers={"X-API-Key": API_KEY},
    )
    assert r.status_code == 200


def test_model_info(api_client):
    r = api_client.get("/model/info", headers={"X-API-Key": API_KEY})
    assert r.status_code == 200
    body = r.get_json()
    assert body["loaded"] is True
    assert body["meta"]["version"] == "test-v0"
    assert len(body["features"]) == len(NUMERIC_FEATURES)
