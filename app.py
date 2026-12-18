from pathlib import Path

import numpy as np
import skops.io as sio
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

ARTIFACTS = Path(__file__).resolve().parent / "artifacts"
MODEL_PATH = ARTIFACTS / "model.skops"
# Declared in artifacts/MLmodel under flavors.sklearn.skops_trusted_types.
TRUSTED = ["sklearn.neural_network._stochastic_optimizers.AdamOptimizer"]

app = FastAPI(title="sklearn inference")


def load_model():
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"Missing model file: {MODEL_PATH}")
    return sio.load(MODEL_PATH, trusted=TRUSTED)


model = load_model()
n_features = int(model.n_features_in_)


class PredictRequest(BaseModel):
    instances: list[list[float]]


@app.get("/health")
def health():
    return {
        "status": "ok",
        "model_type": type(model).__name__,
        "n_features": n_features,
        "classes": np.asarray(model.classes_).tolist(),
    }


@app.post("/predict")
def predict(body: PredictRequest):
    if not body.instances:
        raise HTTPException(status_code=400, detail="Provide 'instances'.")

    rows = np.asarray(body.instances, dtype=float)
    if rows.ndim != 2 or rows.shape[1] != n_features:
        raise HTTPException(
            status_code=400,
            detail=f"Each instance must be a list of {n_features} numbers.",
        )

    labels = model.predict(rows)
    probabilities = model.predict_proba(rows)
    return {
        "predictions": np.asarray(labels).tolist(),
        "probabilities": np.asarray(probabilities).tolist(),
    }
