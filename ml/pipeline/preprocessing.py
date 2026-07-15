"""Preprocessing: a single ColumnTransformer shared by every model.

Fitting the scaler/encoder together with the model (inside one artifact)
guarantees inference always applies the exact transformation seen in
training — the classic failure mode of a hand-rolled separate scaler.
"""

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .features import BOOLEAN_FEATURES, CATEGORICAL_FEATURES, NUMERIC_FEATURES


def build_preprocessor():
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
            ("bool", "passthrough", BOOLEAN_FEATURES),
        ]
    )
