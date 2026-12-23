"""Flask REST API that serves the champion fraud model.

Endpoints:
  GET  /health         — liveness probe (no auth)
  GET  /model/info     — metadata of currently loaded champion (auth)
  POST /predict        — score one or many applications (auth)
  POST /feedback       — attach a true label to a past prediction (auth)
  GET  /metrics/summary — aggregated prediction-log stats (auth)

Auth: requests must include an `X-API-Key` header matching `FRAUD_API_KEY`
(env var; defaults to `dev-local-key`). Keeping the key out of code and in an
env var is the standard production practice for a simple-secret model.
"""
from __future__ import annotations

import json
import logging
from functools import wraps
from pathlib import Path

import joblib
import numpy as np
from flask import Flask, Response, abort, g, jsonify, request

from .config import (
    API_KEY,
    CHAMPION_META_FILE,
    CHAMPION_MODEL_FILE,
)
from .prediction_log import log_prediction, summary_stats, update_true_label
from .preprocessing import NUMERIC_FEATURES, ensure_feature_order, validate_input_frame

logger = logging.getLogger(__name__)


def _load_model():
    if not CHAMPION_MODEL_FILE.exists():
        raise FileNotFoundError(
            f"No champion model at {CHAMPION_MODEL_FILE}. Run training first."
        )
    pipeline = joblib.load(CHAMPION_MODEL_FILE)
    meta = {}
    if CHAMPION_META_FILE.exists():
        with open(CHAMPION_META_FILE, encoding="utf-8") as f:
            meta = json.load(f)
    return pipeline, meta


def _auth_required(fn):
    @wraps(fn)
    def wrapper(*a, **kw):
        key = request.headers.get("X-API-Key")
        if not key or key != API_KEY:
            abort(401, description="Missing or invalid X-API-Key header.")
        return fn(*a, **kw)
    return wrapper


def create_app(model_path: Path | None = None) -> Flask:
    app = Flask(__name__)
    app.config["JSON_SORT_KEYS"] = False

    try:
        pipeline, meta = _load_model()
        app.config["MODEL"] = pipeline
        app.config["MODEL_META"] = meta
        logger.info("Loaded champion model version=%s", meta.get("version", "unknown"))
    except FileNotFoundError as exc:
        logger.warning("Starting API without a model: %s", exc)
        app.config["MODEL"] = None
        app.config["MODEL_META"] = {}

    @app.errorhandler(400)
    def bad_request(e):
        return jsonify({"error": "bad_request", "message": str(e.description)}), 400

    @app.errorhandler(401)
    def unauthorized(e):
        return jsonify({"error": "unauthorized", "message": str(e.description)}), 401

    @app.errorhandler(404)
    def not_found(e):
        return jsonify({"error": "not_found", "message": str(e.description)}), 404

    @app.errorhandler(500)
    def server_error(e):
        logger.exception("Server error")
        return jsonify({"error": "server_error", "message": "internal error"}), 500

    @app.get("/health")
    def health():
        model = app.config.get("MODEL")
        return jsonify({
            "status": "ok" if model is not None else "degraded",
            "model_loaded": model is not None,
            "model_version": app.config.get("MODEL_META", {}).get("version"),
        })

    @app.get("/model/info")
    @_auth_required
    def model_info():
        if app.config.get("MODEL") is None:
            return jsonify({"loaded": False}), 503
        return jsonify({
            "loaded": True,
            "meta": app.config.get("MODEL_META", {}),
            "features": NUMERIC_FEATURES,
        })

    @app.post("/predict")
    @_auth_required
    def predict():
        model = app.config.get("MODEL")
        if model is None:
            return jsonify({"error": "model_not_loaded"}), 503

        payload = request.get_json(silent=True)
        if payload is None:
            abort(400, description="Request body must be JSON.")

        # Accept either {"applications": [...]} or a single {...}
        if isinstance(payload, dict) and "applications" in payload:
            records = payload["applications"]
        elif isinstance(payload, dict):
            records = [payload]
        elif isinstance(payload, list):
            records = payload
        else:
            abort(400, description="Expected JSON object or list.")

        if not records:
            abort(400, description="No applications to score.")

        try:
            df = ensure_feature_order(records)
        except Exception as exc:  # noqa: BLE001
            abort(400, description=f"Could not parse features: {exc}")

        validation = validate_input_frame(df, require_target=False)
        if not validation.ok:
            abort(400, description=validation.message)

        probas = model.predict_proba(df)[:, 1]
        preds = (probas >= 0.5).astype(int)

        version = app.config.get("MODEL_META", {}).get("version", "unknown")
        results = []
        for feat, p, pred in zip(records, probas, preds):
            pred_id = log_prediction(feat, float(p), int(pred), version)
            results.append({
                "prediction_id": pred_id,
                "fraud_probability": float(p),
                "fraud_predicted": bool(pred),
                "model_version": version,
            })
        return jsonify({"n": len(results), "results": results})

    @app.post("/feedback")
    @_auth_required
    def feedback():
        payload = request.get_json(silent=True) or {}
        pid = payload.get("prediction_id")
        label = payload.get("true_label")
        if pid is None or label is None:
            abort(400, description="JSON body must include prediction_id and true_label.")
        update_true_label(int(pid), int(label))
        return jsonify({"status": "ok"})

    @app.get("/metrics/summary")
    @_auth_required
    def metrics_summary():
        return jsonify(summary_stats())

    @app.get("/")
    def root():
        return Response(
            "Fraud Detection API — see /health, /model/info (auth), /predict (auth).\n",
            mimetype="text/plain",
        )

    return app


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Run the Fraud Detection API.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    app = create_app()
    app.run(host=args.host, port=args.port, debug=args.debug)


if __name__ == "__main__":
    main()
