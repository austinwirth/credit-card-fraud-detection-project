"""Paths and settings, resolved relative to the repo root so the server
works no matter which directory uvicorn is launched from."""

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = REPO_ROOT / "ml" / "models" / "fraud_model.joblib"
METRICS_PATH = REPO_ROOT / "ml" / "models" / "metrics.json"

# Fallback if the trained artifact has no tuned threshold stored
DEFAULT_THRESHOLD = 0.5

CORS_ORIGINS = ["http://localhost:5173", "http://127.0.0.1:5173"]
