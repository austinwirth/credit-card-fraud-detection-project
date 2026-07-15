"""FastAPI app: loads the trained model once at startup and serves
predictions plus the precomputed training metrics for the dashboard."""

import json
from contextlib import asynccontextmanager

import joblib
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from .config import CORS_ORIGINS, METRICS_PATH, MODEL_PATH
from .predict import predict_transaction
from .schemas import HealthResponse, ModelInfo, PredictionResponse, TransactionInput


@asynccontextmanager
async def lifespan(app: FastAPI):
    if not MODEL_PATH.exists():
        raise RuntimeError(
            f"Model artifact not found at {MODEL_PATH}. "
            "Run `python ml/train.py` first to train and save the model."
        )
    app.state.bundle = joblib.load(MODEL_PATH)
    app.state.metrics = json.loads(METRICS_PATH.read_text()) if METRICS_PATH.exists() else None
    yield


app = FastAPI(
    title="Credit Card Fraud Detection API",
    description="Serves fraud predictions from a model trained on synthetic transaction data.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health", response_model=HealthResponse)
def health():
    return HealthResponse(status="ok", model_loaded=hasattr(app.state, "bundle"))


@app.post("/predict", response_model=PredictionResponse)
def predict(txn: TransactionInput):
    return predict_transaction(app.state.bundle, txn)


@app.get("/metrics")
def metrics():
    if app.state.metrics is None:
        raise HTTPException(status_code=404, detail="metrics.json not found — run ml/train.py")
    return app.state.metrics


@app.get("/model-info", response_model=ModelInfo)
def model_info():
    bundle = app.state.bundle
    return ModelInfo(
        model_name=bundle["model_name"],
        trained_at=bundle["trained_at"],
        feature_columns=bundle["feature_columns"],
    )
