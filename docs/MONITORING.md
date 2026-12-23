# Monitoring strategy

A production ML system fails *silently* if you only watch the API's HTTP
metrics. This project implements three complementary monitoring layers,
each answering a different question.

## 1. Data drift — "Is the input distribution changing?"

**Tool:** PSI (Population Stability Index) per feature, plus an Evidently
HTML report for presentation.

**How it works:** we bucket the training-baseline distribution into 10
percentile bins, then compute PSI for the current month's incoming
applications against those bins.

| PSI | Industry convention | Action |
|-----|---------------------|--------|
| < 0.10 | stable | none |
| 0.10 – 0.25 | some drift | warn |
| ≥ 0.25 | significant drift | alert → retrain |

A single feature crossing 0.25, **or** 30 %+ of features in the warn
band, fires the alert.

**Important:** drift is a **leading indicator**. It fires *before* actual
performance degrades, which is why it's useful even when ground truth
labels are not yet available.

## 2. Prediction monitoring — "Is the model behaving as expected?"

Every served prediction is written to `predictions.db` (SQLite). The
`/metrics/summary` endpoint exposes:

- `total_predictions` — traffic volume
- `avg_probability` — average fraud score across served applications
- `fraud_flag_rate` — share of predictions flagged as fraud

Sudden jumps or dives in these three signals are an early warning even
without labels. For example, a sudden drop in `fraud_flag_rate` while
drift fires on `Amount` is a classic adversarial-adaptation pattern.

## 3. True performance — "Was the model actually right?"

This is the **lagging indicator**. In the real agency, caseworkers
eventually confirm whether a flagged application was truly fraudulent and
POST the result to `/feedback`. Only the labelled subset of the log can
be used for accuracy / F1.

> ⚠ The assignment occasionally invites students to "monitor accuracy on
> new applications". For an online fraud flow this is *impossible* until
> ground truth arrives. We therefore separate the three monitoring layers
> explicitly and never claim supervised metrics on unlabelled traffic.

## 4. Model version tracking

MLflow is the source of truth for training runs and model versions. Each
training creates:

- a new run under experiment `fraud_detection`
- a new version in the model registry `fraud_detector` (v1, v2, …)
- artefacts: the joblib pipeline, confusion matrix JSON, classification
  report JSON

The UI is available via `mlflow ui --backend-store-uri sqlite:///mlflow.db`.

## 5. Access control

- All non-health endpoints require `X-API-Key`. The key is loaded from
  the `FRAUD_API_KEY` env var at startup (never hard-coded).
- The prediction log stores *input features* only — the dataset's V1..V28
  columns are already anonymised PCA components. Even so, in a real agency
  deployment the log database should be access-restricted and
  pseudonymised.
- CI stores the API key in GitHub Actions secrets (not in the YAML).

## 6. What would scale this to real production?

1. Swap the SQLite prediction log for Postgres / BigQuery.
2. Use MLflow on a shared tracking server instead of SQLite.
3. Emit metrics to Prometheus (see `prometheus_client` — trivial Flask
   middleware) and visualise in Grafana.
4. Replace the manual Evidently HTML with scheduled report hosting.
5. Add row-level encryption at rest for the prediction log.
