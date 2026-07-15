"""Request/response schemas. Field names mirror ml/pipeline/features.py
exactly — the backend builds its inference row from these same names."""

from typing import Literal

from pydantic import BaseModel, Field

MerchantCategory = Literal[
    "grocery", "gas", "restaurant", "online_retail", "electronics",
    "travel", "entertainment", "utilities", "atm_withdrawal", "other",
]

Channel = Literal["in_store", "online", "atm"]


class TransactionInput(BaseModel):
    amount: float = Field(gt=0, description="Transaction amount in USD")
    merchant_category: MerchantCategory
    channel: Channel
    card_present: bool
    is_new_merchant: bool = Field(description="First time this customer uses this merchant")
    distance_from_home_km: float = Field(ge=0)
    hour_of_day: int = Field(ge=0, le=23)
    day_of_week: int = Field(ge=0, le=6, description="0 = Monday")
    time_since_last_transaction_sec: float = Field(ge=-1, description="-1 if first transaction")
    transaction_velocity_1h: int = Field(ge=0, description="Customer's transactions in the last hour")
    transaction_velocity_24h: int = Field(ge=0, description="Customer's transactions in the last 24 hours")


class PredictionResponse(BaseModel):
    is_fraud: bool
    fraud_probability: float
    risk_level: Literal["low", "medium", "high"]
    model_name: str


class ModelInfo(BaseModel):
    model_name: str
    trained_at: str
    feature_columns: list[str]


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
