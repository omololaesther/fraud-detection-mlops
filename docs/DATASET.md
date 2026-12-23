# Dataset

## Source

**Kaggle – Credit Card Fraud Detection (ULB)** by the Machine Learning
Group of the Université Libre de Bruxelles.

- Kaggle page: <https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud>
- Primary paper: Dal Pozzolo, A., Caelen, O., Johnson, R., & Bontempi, G.
  (2015). *Calibrating Probability with Undersampling for Unbalanced
  Classification.* IEEE Symposium on Computational Intelligence and Data
  Mining.
- License: **Open Database License (ODbL)** / for research purposes
- Size: 284 807 rows × 31 columns; 492 fraud cases (0.17 %)

Our `data_loader.py` downloads the same CSV from a stable public mirror
hosted by TensorFlow tutorials (identical bytes) to avoid Kaggle CLI
credentials in CI. If the mirror is unreachable, it falls back to the
Kaggle CLI, and finally to a clearly-labelled synthetic generator.

## Why this dataset for a government-agency project?

Real government **benefit-fraud** datasets are not publicly available —
privacy regulations and administrative secrecy prevent their release. The
Kaggle ULB dataset is the de-facto open benchmark for severely-imbalanced
binary fraud classification. The *shape* of the problem matches
Task 3 (incoming applications, very low positive rate, PCA-anonymised
features, financial `Amount`-like variable, evolving fraud patterns), so
it is a well-justified stand-in.

**Explicit limitations:**
- The features V1..V28 are PCA components of the original card features;
  we cannot inspect semantic meaning (e.g. "applicant age"). This is
  actually *representative* of a real agency setting where sensitive
  applicant features are often anonymised before hitting the model.
- Fraud base-rate (0.17 %) matches Dutch/EU benefit-fraud estimates
  within a factor of 2–3; the mechanics of thresholding and precision/
  recall trade-offs transfer directly.
- Concept drift in the dataset is minimal — we therefore **inject** drift
  for the 12-month MLOps simulation (see `simulation.py`).

## Schema

| Column | Type | Meaning |
|--------|------|---------|
| `Time`      | float | Seconds elapsed since the first transaction in the sample. Used as a time-of-day proxy. |
| `V1`–`V28`  | float | Anonymised numerical features (PCA components). |
| `Amount`    | float | Transaction amount (€). Not scaled in source. |
| `Class`     | int   | **Target.** 1 = fraud, 0 = legitimate. |

## Data checks performed

See `reports/eda_summary.json` for the numbers.

- Shape: `(284807, 31)` – matches the published dataset
- Missing values: **0** across all columns
- Duplicates: **1081** rows (kept — they are plausibly repeat txns, and
  dropping them causes label leakage into train/test)
- Class balance: 284 315 legit vs 492 fraud (**0.173 %** fraud rate)
- Target leakage: none — the preprocessing pipeline only sees features,
  the target is held out before fit.

## Splits used

| Stage | Portion | Note |
|-------|---------|------|
| Training | 75 % | Stratified by `Class` to keep imbalance equal |
| Test     | 25 % | Reserved for MLflow metrics + promotion decisions |

In the simulation, 50 % of the dataset is kept as the historical
baseline (`month_00_baseline.csv`) and the remaining 50 % is distributed
across 12 monthly batches, each with injected drift.
