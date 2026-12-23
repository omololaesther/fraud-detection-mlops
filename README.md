# Fraud Detection in a Government Agency (MLOps)

Course project for **DLBDSMTP01 – Project: From Model to Production**, Task 3.

This repository implements an end-to-end fraud-detection system for a
government agency that processes financial-assistance applications. The
emphasis is on **MLOps**: automated retraining, drift detection, model
promotion gates, and a RESTful API that stays available across model
updates.

## 1. What this project delivers

| Requirement (Task 3) | Where it lives |
|----------------------|----------------|
| 1. Conceptual architecture + diagram | `reports/figures/architecture.png`, `docs/ARCHITECTURE.md` |
| 2. Open dataset | `src/fraud_detection/data_loader.py`, `docs/DATASET.md` |
| 3. Fraud model in Python | `src/fraud_detection/train.py`, `models/champion.joblib` |
| 4. RESTful API with probability | `src/fraud_detection/api.py`, `docs/API_DOC.md` |
| 5. Monitoring + access control | `src/fraud_detection/monitoring.py`, MLflow, `X-API-Key` header, `docs/MONITORING.md` |
| 6. MLOps automation, 12-month simulation | `.github/workflows/`, `src/fraud_detection/simulation.py`, `reports/simulation/` |
| 7. (Optional) Cloud deployment | out of scope — the README documents how to port the compose setup to any cloud VM |

A full compliance matrix is in [`docs/REQUIREMENTS_COMPLIANCE.md`](docs/REQUIREMENTS_COMPLIANCE.md).

## 2. Repository layout

```
.
├── src/fraud_detection/        # Python package (all project code)
│   ├── api.py                  # Flask REST API
│   ├── config.py               # Paths, thresholds, env vars
│   ├── data_loader.py          # Downloads dataset (TF mirror → Kaggle → synthetic)
│   ├── drift.py                # PSI-based drift detector
│   ├── monitoring.py           # Evidently + performance monitor
│   ├── prediction_log.py       # SQLite log for served predictions
│   ├── preprocessing.py        # Shared train/serve preprocessing pipeline
│   ├── promotion.py            # Promotion gate (champion/challenger)
│   ├── simulation.py           # 12-month incoming-data simulation
│   └── train.py                # Training + MLflow tracking
├── scripts/                    # Thin CLI wrappers
├── tests/                      # pytest suite
├── .github/workflows/          # CI + Retrain + Drift-monitor pipelines
├── reports/                    # Figures, EDA summary, simulation report
├── models/                     # champion.joblib, candidate.joblib
├── docs/                       # Architecture, dataset, API, monitoring, learning guide
├── slides/                     # Oral presentation (PDF)
├── requirements.txt
└── README.md
```

## 3. Quick start

```bash
# 1. Create & activate venv
python -m venv .venv
.\.venv\Scripts\activate         # Windows PowerShell
# source .venv/bin/activate      # Linux / macOS

# 2. Install dependencies
pip install -r requirements.txt

# 3. Download the dataset (auto-detects best source)
python -c "from fraud_detection.data_loader import load_dataset; load_dataset()"

# 4. Run EDA
python scripts/run_eda.py

# 5. Train the initial champion
python scripts/train_initial_model.py

# 6. Start the REST API
export FRAUD_API_KEY=your-secret                  # Linux/macOS
# $env:FRAUD_API_KEY="your-secret"               # Windows PowerShell
python -m fraud_detection.api --host 127.0.0.1 --port 8000

# 7. Call it
curl -X POST http://127.0.0.1:8000/predict \
     -H "Content-Type: application/json" \
     -H "X-API-Key: your-secret" \
     -d '{"applications":[{"Time":0,"V1":0,"V2":0,"V3":0,"V4":0,"V5":0,"V6":0,"V7":0,"V8":0,"V9":0,"V10":0,"V11":0,"V12":0,"V13":0,"V14":0,"V15":0,"V16":0,"V17":0,"V18":0,"V19":0,"V20":0,"V21":0,"V22":0,"V23":0,"V24":0,"V25":0,"V26":0,"V27":0,"V28":0,"Amount":10}]}'
```

### Run the 12-month simulation

```bash
export PYTHONPATH=src            # Linux/macOS
# $env:PYTHONPATH="src"          # Windows PowerShell
python -m fraud_detection.simulation
```

Outputs:
- `reports/simulation/simulation_report.md` — per-month table
- `reports/simulation/simulation_report.csv` — machine-readable results
- `reports/simulation/drift_month_XX.json` — per-month drift report
- `data/simulation/month_XX.csv` — the batches used

### Run the tests

```bash
pytest
```

### View MLflow UI

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db --default-artifact-root ./mlartifacts
# open http://127.0.0.1:5000
```

## 4. How the MLOps pipeline reacts

The system has **three retraining triggers**:

1. **Monthly cron** (`.github/workflows/retrain.yml`, cron `0 2 1 * *`)
2. **Weekly drift check** (`.github/workflows/drift-monitor.yml`) – if PSI ≥
   0.25 on any feature, it fires `repository_dispatch: drift_alert` which
   triggers `retrain.yml`.
3. **Manual** (`workflow_dispatch`).

Every retrain goes through the promotion gate (`src/fraud_detection/promotion.py`):
a candidate model is deployed **only** if it clears minimum PR-AUC and ROC-AUC
thresholds **and** beats the champion by a safety margin on PR-AUC without
regressing recall. This prevents noisy monthly retrains from flapping the
production model.

After a successful promotion, the workflow runs a smoke test against the
REST API before marking the deployment as verified.

## 5. Dataset note

The open **Kaggle "Credit Card Fraud Detection" (ULB)** dataset is used as
a benchmark for severely-imbalanced binary fraud classification. Real
government-benefit application records are not publicly available because
of privacy regulations, so this dataset is used as the closest open
analogue. The limitations are documented in [`docs/DATASET.md`](docs/DATASET.md).

## 6. Oral project report

The slides for the 15-minute oral project report are submitted separately through IU.

## 7. License & attribution

Code in this repository is submitted as coursework; the Kaggle dataset
retains its original ODC-By license (Dal Pozzolo et al., 2015 – see
`docs/DATASET.md`).
