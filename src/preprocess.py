"""Pandas and NumPy cleaning for the Kaggle fraud CSV.

Merchant fraud rates are fit on the training split only. Call
``add_merchant_fraud_rate`` after ``train_test_split``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_PATH = ROOT / "data" / "raw" / "transactions.csv"

TARGET = "is_fraud"
TIMESTAMP = "Timestamp"
MERCHANT = "MerchantID"

# Order must match lambda/lambda_function.py.
FEATURE_COLUMNS = [
    "Amount",
    "HourOfDay",
    "DayOfWeek",
    "IsFestiveDate",
    "MerchantFraudRateSmoothed",
]


def load_raw(path: Path = RAW_PATH) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(
            "Save the Kaggle download as data/raw/transactions.csv "
            "(that folder is gitignored)."
        )
    return pd.read_csv(path)


def clean(frame: pd.DataFrame) -> pd.DataFrame:
    df = frame.copy()
    df.columns = [str(column).strip() for column in df.columns]
    if TIMESTAMP in df.columns:
        df[TIMESTAMP] = pd.to_datetime(df[TIMESTAMP], errors="coerce")
    if "Amount" in df.columns:
        df["Amount"] = pd.to_numeric(df["Amount"], errors="coerce")
    if TARGET in df.columns:
        df[TARGET] = pd.to_numeric(df[TARGET], errors="coerce").fillna(0).astype(int)
    return df


def add_time_features(frame: pd.DataFrame) -> pd.DataFrame:
    df = frame.copy()
    if TIMESTAMP in df.columns:
        stamps = df[TIMESTAMP]
        df["HourOfDay"] = stamps.dt.hour.fillna(0).astype(int)
        df["DayOfWeek"] = stamps.dt.dayofweek.fillna(0).astype(int)
    if "IsFestiveDate" not in df.columns:
        df["IsFestiveDate"] = 0
    return df


def add_merchant_fraud_rate(
    train: pd.DataFrame, frames: list[pd.DataFrame], strength: float = 20.0
) -> list[pd.DataFrame]:
    """Map a smoothed merchant fraud rate learned from ``train`` onto each frame."""
    prior = float(train[TARGET].mean()) if len(train) else 0.0
    grouped = train.groupby(MERCHANT)[TARGET].agg(fraud_sum="sum", n="count")
    smoothed = (grouped["fraud_sum"] + strength * prior) / (grouped["n"] + strength)

    scored = []
    for frame in frames:
        out = frame.copy()
        out["MerchantFraudRateSmoothed"] = (
            out[MERCHANT].map(smoothed).fillna(prior).astype(float)
        )
        scored.append(out)
    return scored


def to_matrix(frame: pd.DataFrame) -> np.ndarray:
    missing = [column for column in FEATURE_COLUMNS if column not in frame.columns]
    if missing:
        raise ValueError(f"Missing feature columns: {missing}")
    values = frame.loc[:, FEATURE_COLUMNS].apply(pd.to_numeric, errors="coerce")
    return np.nan_to_num(values.to_numpy(dtype=np.float32), nan=0.0)
