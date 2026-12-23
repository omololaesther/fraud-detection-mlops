"""Dataset acquisition.

Strategy (in order):
  1. If `data/raw/creditcard.csv` already present -> use it.
  2. Try downloading from the public mirror hosted for TensorFlow tutorials
     (same file as Kaggle `mlg-ulb/creditcardfraud`).
  3. Try the Kaggle CLI if credentials are configured.
  4. Fall back to a clearly-labelled synthetic dataset built with
     `sklearn.datasets.make_classification` so the pipeline can still run
     offline. The DATASET.md file explains this fallback.
"""
from __future__ import annotations

import io
import logging
import shutil
import subprocess
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from .config import RAW_DATA_DIR, RANDOM_SEED

logger = logging.getLogger(__name__)

CREDITCARD_CSV = RAW_DATA_DIR / "creditcard.csv"
# Stable TensorFlow mirror of the ULB credit-card fraud dataset.
TF_MIRROR_URL = "https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv"


def _download_from_tf_mirror(timeout: int = 120) -> bool:
    """Download the credit-card fraud CSV from the public TF mirror."""
    logger.info("Downloading credit-card fraud dataset from TensorFlow mirror...")
    try:
        r = requests.get(TF_MIRROR_URL, timeout=timeout, stream=True)
        r.raise_for_status()
        CREDITCARD_CSV.parent.mkdir(parents=True, exist_ok=True)
        with open(CREDITCARD_CSV, "wb") as f:
            shutil.copyfileobj(r.raw, f)
        logger.info("Saved %s (%.1f MB)", CREDITCARD_CSV, CREDITCARD_CSV.stat().st_size / 1e6)
        return True
    except Exception as exc:  # noqa: BLE001
        logger.warning("TF mirror download failed: %s", exc)
        return False


def _download_from_kaggle() -> bool:
    """Try Kaggle CLI (requires ~/.kaggle/kaggle.json)."""
    try:
        logger.info("Trying Kaggle CLI...")
        RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            [
                "kaggle",
                "datasets",
                "download",
                "-d",
                "mlg-ulb/creditcardfraud",
                "-p",
                str(RAW_DATA_DIR),
                "--force",
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        zip_path = RAW_DATA_DIR / "creditcardfraud.zip"
        if zip_path.exists():
            with zipfile.ZipFile(zip_path) as zf:
                zf.extractall(RAW_DATA_DIR)
            zip_path.unlink()
        return CREDITCARD_CSV.exists()
    except Exception as exc:  # noqa: BLE001
        logger.warning("Kaggle CLI failed: %s", exc)
        return False


def _generate_synthetic(n_samples: int = 50_000, seed: int = RANDOM_SEED) -> pd.DataFrame:
    """Create a synthetic fallback dataset mimicking the ULB schema."""
    from sklearn.datasets import make_classification  # local import for speed

    logger.warning("Falling back to SYNTHETIC dataset — see DATASET.md.")
    X, y = make_classification(
        n_samples=n_samples,
        n_features=30,
        n_informative=15,
        n_redundant=5,
        n_classes=2,
        weights=[0.995, 0.005],  # ~0.5% fraud, like real datasets
        flip_y=0.001,
        class_sep=1.2,
        random_state=seed,
    )
    rng = np.random.default_rng(seed)
    # First column "Time" (seconds since first transaction)
    time_col = np.sort(rng.integers(0, 172_800, size=n_samples))
    # Last informative column rescaled as "Amount" (like ULB's Amount feature)
    amount_col = np.abs(X[:, -1] * 50 + 80)  # positive, realistic order of magnitude
    v_cols = X[:, :-1]
    columns = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount", "Class"]
    df = pd.DataFrame(
        np.column_stack([time_col, v_cols, amount_col, y]),
        columns=columns,
    )
    df["Class"] = df["Class"].astype(int)
    return df


def load_dataset(force_download: bool = False) -> pd.DataFrame:
    """Return the base fraud dataset as a pandas DataFrame.

    The returned schema always has:
        Time, V1..V28, Amount, Class
    (This matches the ULB credit-card fraud dataset.)
    """
    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)

    if force_download and CREDITCARD_CSV.exists():
        CREDITCARD_CSV.unlink()

    if not CREDITCARD_CSV.exists():
        if not _download_from_tf_mirror():
            if not _download_from_kaggle():
                df = _generate_synthetic()
                df.to_csv(CREDITCARD_CSV, index=False)

    if CREDITCARD_CSV.exists():
        return pd.read_csv(CREDITCARD_CSV)

    raise RuntimeError("Could not acquire a fraud dataset through any method.")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    df = load_dataset()
    print(f"Loaded dataset: shape={df.shape}, fraud rate={df['Class'].mean():.5f}")
