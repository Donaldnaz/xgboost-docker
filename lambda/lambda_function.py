"""AWS Lambda handler for real-time fraud scores."""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import xgboost as xgb

# Keep in sync with src/preprocess.py FEATURE_COLUMNS.
FEATURES = [
    "Amount",
    "HourOfDay",
    "DayOfWeek",
    "IsFestiveDate",
    "MerchantFraudRateSmoothed",
]
MODEL_PATH = Path(os.environ.get("MODEL_PATH", "/var/task/model.ubj"))
THRESHOLD = float(os.environ.get("FRAUD_THRESHOLD", "0.5"))

_booster: xgb.Booster | None = None


def _model() -> xgb.Booster:
    global _booster
    if _booster is None:
        if not MODEL_PATH.is_file():
            raise FileNotFoundError(
                f"Model not found at {MODEL_PATH}. Train first, then bake artifacts/model.ubj into the image."
            )
        booster = xgb.Booster()
        booster.load_model(str(MODEL_PATH))
        _booster = booster
    return _booster


def _response(status: int, payload: dict) -> dict:
    return {
        "statusCode": status,
        "headers": {"Content-Type": "application/json"},
        "body": json.dumps(payload),
    }


def handler(event, context):
    transactions = event.get("transactions") if isinstance(event, dict) else None
    if not isinstance(transactions, list) or not transactions:
        return _response(400, {"error": "Provide a non-empty 'transactions' list."})

    rows = []
    for txn in transactions:
        if not isinstance(txn, dict):
            return _response(400, {"error": "Each transaction must be an object."})
        missing = [name for name in FEATURES if name not in txn]
        if missing:
            return _response(400, {"error": f"Missing features: {missing}"})
        rows.append([float(txn[name]) for name in FEATURES])

    matrix = xgb.DMatrix(np.asarray(rows, dtype=np.float32), feature_names=FEATURES)
    scores = _model().predict(matrix)

    results = []
    for txn, score in zip(transactions, scores):
        value = float(score)
        results.append(
            {
                "TransactionID": txn.get("TransactionID"),
                "MerchantID": txn.get("MerchantID"),
                "fraud_score": round(value, 4),
                "is_fraud_flag": value >= THRESHOLD,
            }
        )
    return _response(200, {"results": results})
