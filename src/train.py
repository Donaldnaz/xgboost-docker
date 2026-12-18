"""Train an XGBoost fraud classifier with a scikit-learn split and metrics."""

from __future__ import annotations

import sys
from pathlib import Path

import xgboost as xgb
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split

SRC = Path(__file__).resolve().parent
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from preprocess import (  # noqa: E402
    FEATURE_COLUMNS,
    TARGET,
    add_merchant_fraud_rate,
    add_time_features,
    clean,
    load_raw,
    to_matrix,
)

ROOT = SRC.parent
MODEL_PATH = ROOT / "artifacts" / "model.ubj"


def main() -> None:
    prepared = add_time_features(clean(load_raw()))
    train_df, test_df = train_test_split(
        prepared,
        test_size=0.2,
        random_state=42,
        stratify=prepared[TARGET],
    )
    train_df, test_df = add_merchant_fraud_rate(train_df, [train_df, test_df])

    y_train = train_df[TARGET].to_numpy()
    positives = max(int((y_train == 1).sum()), 1)
    model = xgb.XGBClassifier(
        n_estimators=200,
        max_depth=4,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        objective="binary:logistic",
        eval_metric="aucpr",
        scale_pos_weight=float((y_train == 0).sum() / positives),
        random_state=42,
        n_jobs=4,
    )
    model.fit(to_matrix(train_df), y_train)

    scores = model.predict_proba(to_matrix(test_df))[:, 1]
    y_test = test_df[TARGET].to_numpy()
    print(f"ROC-AUC {roc_auc_score(y_test, scores):.4f}")
    print(f"PR-AUC  {average_precision_score(y_test, scores):.4f}")

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    model.save_model(MODEL_PATH)
    print(f"Saved {MODEL_PATH}")
    print("Features:", ", ".join(FEATURE_COLUMNS))


if __name__ == "__main__":
    main()
