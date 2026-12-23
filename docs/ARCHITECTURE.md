# System Architecture

![Architecture](../reports/figures/architecture.png)

## Flow summary

1. **Applicants** submit financial-assistance applications through the
   agency's online form.
2. The **agency backend** forwards each submission as JSON to the
   **Flask REST API** (`POST /predict`, authenticated with `X-API-Key`).
3. The API loads the **champion pipeline** (preprocessing + classifier,
   serialised as a single joblib artefact) and returns a fraud probability.
4. Every prediction is persisted to a **SQLite prediction log** so
   downstream dashboards can monitor fraud-flag rate, probability
   distribution and (eventually) labelled accuracy.
5. A **caseworker UI** (out of scope for this project) reads flagged
   applications and optionally reports the true label back via
   `POST /feedback`.

## MLOps automation (offline)

- **Dataset acquisition** happens on demand in the training workflow —
  preferring the public TensorFlow mirror of the ULB credit-card fraud
  dataset, falling back to the Kaggle CLI or a synthetic generator.
- **Preprocessing** is a sklearn `Pipeline` so that training and serving
  apply identical transformations (no training/serving skew).
- **Training + evaluation** is logged to **MLflow** (SQLite tracking
  backend, local artefact store). Metrics: ROC-AUC, PR-AUC, precision,
  recall, F1, confusion matrix, classification report.
- The **promotion gate** compares candidate vs champion using absolute
  thresholds *and* a PR-AUC improvement margin, with a recall-regression
  guard. Only a candidate that passes **all** rules replaces the champion.
- **Deployment** is just swapping `models/champion.joblib`. The retrain
  workflow then spins up the API and runs a `/predict` smoke test to
  verify the new model is servable.

## Monitoring components

| Concern | Tool | Output |
|---------|------|--------|
| Model version tracking | MLflow Model Registry | Versions `v1 … vN` |
| Training/eval metrics | MLflow runs | MLflow UI |
| Data drift | PSI + Evidently | `reports/drift/*.html` / `.json` |
| Prediction monitoring | SQLite prediction log | `/metrics/summary` endpoint |
| Performance monitoring | Labelled subset of the log | `reports/performance_monitor.json` |
| Access control | `X-API-Key` header | 401 on missing/bad key |

## Trigger model

```
+-------------------+         +-----------------------+
|  Monthly cron     |         |  Weekly drift monitor |
|  (1st, 02:00 UTC) |         |  (Mondays 03:00 UTC)  |
+---------+---------+         +-----+-----------------+
          |                         |
          v                         |  PSI >= 0.25?
+--------------------+               |
|  retrain.yml       |<--------------+  repository_dispatch(drift_alert)
+---------+----------+
          |
          v
   Train -> Evaluate -> Promotion gate -> Deploy -> Smoke test
```

## Requirements fit

| Non-functional | Design choice |
|----------------|---------------|
| Monitorability | MLflow UI + Evidently HTML + SQLite log |
| Maintainability | Thin modules, pytest covers 24 unit/integration cases |
| Scalability | Stateless Flask API — horizontally scalable behind a load balancer |
| Adaptability | Promotion gate + retrain triggers; champion is just a file |
| Security | API-key auth, env-var secret, no PII features |
