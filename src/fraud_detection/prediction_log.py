"""Thread-safe SQLite logger for predictions served by the API.

The log supports the monitoring dashboard and the drift checker — it stores
the input features, predicted probability, model version, and (later, when
ground truth becomes available) the true label.
"""
from __future__ import annotations

import json
import sqlite3
import threading
import time
from pathlib import Path

from .config import PREDICTION_LOG_DB

_LOCK = threading.Lock()

_SCHEMA = """
CREATE TABLE IF NOT EXISTS predictions (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    ts            REAL NOT NULL,
    model_version TEXT NOT NULL,
    features_json TEXT NOT NULL,
    probability   REAL NOT NULL,
    prediction    INTEGER NOT NULL,
    true_label    INTEGER DEFAULT NULL
);
CREATE INDEX IF NOT EXISTS idx_predictions_ts
    ON predictions(ts);
"""


def _connect(path: Path = PREDICTION_LOG_DB) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path, timeout=5.0, isolation_level=None)
    conn.executescript(_SCHEMA)
    return conn


def log_prediction(
    features: dict,
    probability: float,
    prediction: int,
    model_version: str,
    path: Path = PREDICTION_LOG_DB,
) -> int:
    with _LOCK:
        conn = _connect(path)
        try:
            cur = conn.execute(
                "INSERT INTO predictions "
                "(ts, model_version, features_json, probability, prediction) "
                "VALUES (?, ?, ?, ?, ?)",
                (time.time(), model_version, json.dumps(features), float(probability),
                 int(prediction)),
            )
            return cur.lastrowid
        finally:
            conn.close()


def update_true_label(pred_id: int, true_label: int, path: Path = PREDICTION_LOG_DB) -> None:
    with _LOCK:
        conn = _connect(path)
        try:
            conn.execute(
                "UPDATE predictions SET true_label = ? WHERE id = ?",
                (int(true_label), int(pred_id)),
            )
        finally:
            conn.close()


def recent_predictions(limit: int = 100, path: Path = PREDICTION_LOG_DB):
    with _LOCK:
        conn = _connect(path)
        try:
            return list(conn.execute(
                "SELECT id, ts, model_version, probability, prediction, true_label "
                "FROM predictions ORDER BY id DESC LIMIT ?",
                (int(limit),),
            ))
        finally:
            conn.close()


def summary_stats(path: Path = PREDICTION_LOG_DB) -> dict:
    with _LOCK:
        conn = _connect(path)
        try:
            row = conn.execute(
                "SELECT COUNT(*), AVG(probability), AVG(prediction) FROM predictions"
            ).fetchone()
            total, avg_prob, fraud_rate = row
            labelled = conn.execute(
                "SELECT COUNT(*), AVG(CASE WHEN prediction=true_label THEN 1.0 ELSE 0.0 END) "
                "FROM predictions WHERE true_label IS NOT NULL"
            ).fetchone()
            n_labelled, acc = labelled
            return {
                "total_predictions": int(total or 0),
                "avg_probability": float(avg_prob) if avg_prob is not None else None,
                "fraud_flag_rate": float(fraud_rate) if fraud_rate is not None else None,
                "n_labelled": int(n_labelled or 0),
                "accuracy_on_labelled": float(acc) if acc is not None else None,
            }
        finally:
            conn.close()
