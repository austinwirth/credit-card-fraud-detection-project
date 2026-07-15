"""Single source of truth for feature columns.

Imported by the training pipeline AND the FastAPI backend so the feature
set and column order can never drift between training and inference.
"""

MERCHANT_CATEGORIES = [
    "grocery",
    "gas",
    "restaurant",
    "online_retail",
    "electronics",
    "travel",
    "entertainment",
    "utilities",
    "atm_withdrawal",
    "other",
]

CHANNELS = ["in_store", "online", "atm"]

NUMERIC_FEATURES = [
    "amount",
    "distance_from_home_km",
    "hour_of_day",
    "day_of_week",
    "time_since_last_transaction_sec",
    "transaction_velocity_1h",
    "transaction_velocity_24h",
]

CATEGORICAL_FEATURES = ["merchant_category", "channel"]

BOOLEAN_FEATURES = ["card_present", "is_new_merchant"]

FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES + BOOLEAN_FEATURES

TARGET = "is_fraud"

# Identifier / raw columns present in the generated CSV but not used as model
# features. Timestamp is decomposed into hour_of_day / day_of_week / velocity
# features instead of being fed to the model raw.
ID_COLUMNS = ["transaction_id", "customer_id", "merchant_id", "timestamp"]
