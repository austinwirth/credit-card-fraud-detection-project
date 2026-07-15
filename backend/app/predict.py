"""Inference: turn a validated request into a single-row DataFrame with the
exact training column order and run it through the serialized pipeline."""

import pandas as pd

from .config import DEFAULT_THRESHOLD
from .schemas import PredictionResponse, TransactionInput


def predict_transaction(bundle: dict, txn: TransactionInput) -> PredictionResponse:
    row = txn.model_dump()
    row["card_present"] = int(row["card_present"])
    row["is_new_merchant"] = int(row["is_new_merchant"])
    X = pd.DataFrame([row])[bundle["feature_columns"]]

    # Use the threshold tuned during training (falls back to 0.5). The medium
    # band flags transactions that are elevated but below the fraud cutoff.
    threshold = bundle.get("threshold", DEFAULT_THRESHOLD)
    probability = float(bundle["pipeline"].predict_proba(X)[0, 1])
    if probability >= threshold:
        risk = "high"
    elif probability >= threshold / 2:
        risk = "medium"
    else:
        risk = "low"

    return PredictionResponse(
        is_fraud=probability >= threshold,
        fraud_probability=round(probability, 4),
        risk_level=risk,
        model_name=bundle["model_name"],
    )
