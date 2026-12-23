# REST API documentation

Base URL (local): `http://127.0.0.1:8000`
Auth: `X-API-Key: <value of FRAUD_API_KEY env var>`
Content-type: `application/json`

## Endpoints

### `GET /health`

No auth. Liveness/readiness probe.

```json
{
  "status": "ok",
  "model_loaded": true,
  "model_version": "20261128T183622Z-local"
}
```

Returns 200 even if no model is loaded (`status: degraded`,
`model_loaded: false`). CI uses this as a smoke step.

### `GET /model/info`  (auth)

Metadata of the currently deployed champion.

```json
{
  "loaded": true,
  "meta": {
    "roc_auc": 0.9726,
    "pr_auc": 0.7039,
    "precision": 0.0614,
    "recall": 0.89,
    "f1": 0.117,
    "n_train": 213605,
    "n_test": 71202,
    "n_fraud_train": 369,
    "n_fraud_test": 123,
    "model_type": "logreg",
    "training_timestamp": "2026-11-28T18:36:22+00:00",
    "version": "20261128T183622Z-local"
  },
  "features": ["Time","V1","V2","...","V28","Amount"]
}
```

### `POST /predict`  (auth)

Score one or more applications. Accepts three request shapes:

- `{"applications": [ {...}, {...} ]}`  – batch (recommended)
- `[ {...}, {...} ]`                     – bare list
- `{ ...one application... }`           – single application

All 30 numeric features from the training schema are required
(`Time`, `V1`..`V28`, `Amount`). Missing features are imputed with the
median learnt during training, but the field *name* must be present.

**Request:**

```json
{
  "applications": [
    {"Time": 10234, "V1": -1.3, "V2": 0.7, "...": 0, "V28": 0.0, "Amount": 142.50}
  ]
}
```

**Response (200):**

```json
{
  "n": 1,
  "results": [
    {
      "prediction_id": 487,
      "fraud_probability": 0.8723,
      "fraud_predicted": true,
      "model_version": "20261128T183622Z-local"
    }
  ]
}
```

**Error responses:**

| Status | Body | Cause |
|--------|------|-------|
| 400 | `{"error":"bad_request", "message":"Missing required columns: ..."}` | malformed JSON or missing feature |
| 401 | `{"error":"unauthorized"}` | missing/invalid `X-API-Key` |
| 503 | `{"error":"model_not_loaded"}` | API started before the first training |

### `POST /feedback`  (auth)

Attach a ground-truth label to a past prediction so monitoring can
compute true accuracy over time.

```json
{"prediction_id": 487, "true_label": 1}
```

Returns `{"status": "ok"}`.

### `GET /metrics/summary`  (auth)

Aggregate statistics from the prediction log — supports the monitoring
dashboard.

```json
{
  "total_predictions": 5120,
  "avg_probability": 0.021,
  "fraud_flag_rate": 0.018,
  "n_labelled": 124,
  "accuracy_on_labelled": 0.942
}
```

## Running the API

```bash
# dev
FRAUD_API_KEY=secret python -m fraud_detection.api --host 0.0.0.0 --port 8000

# prod-style (threaded WSGI)
FRAUD_API_KEY=secret waitress-serve \
    --host=0.0.0.0 --port=8000 --call 'fraud_detection.api:create_app'
```

The retrain workflow deploys the latest champion by copying
`models/champion.joblib`; the API loads whichever file is present at
startup.
