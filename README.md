# Credit Card Fraud Detection

An end-to-end fraud detection system: a **self-built synthetic transaction generator**, a scikit-learn training pipeline with proper class-imbalance handling, a **FastAPI** inference service, and a **React + TypeScript** dashboard for scoring transactions and inspecting model performance.

Unlike the ubiquitous Kaggle "creditcard.csv" tutorial (whose features are anonymized `V1–V28` PCA components you can't reason about), this project **generates its own labeled data from a behavioral simulation** — so every feature is interpretable and the fraud signal was designed, tuned, and defended from scratch.

---

## Why synthetic data?

The generator (`ml/generate_data.py`) builds a population before it builds transactions:

- **~3,000 customers**, each with a home location, a personal spending profile (lognormal mean/variance), habitual merchants, and an individual transaction rate.
- **~150,000 transactions** simulated per customer over a 180-day window, so features like *velocity* (transactions in the trailing hour/day), *distance from home*, and *time since last transaction* emerge from an actual sequence rather than being sprinkled in as noise.
- **~0.4% fraud rate** (600 fraud transactions) — the same order of magnitude as real card fraud, which is what makes the imbalance handling below necessary rather than decorative.

Fraud isn't a single rule (that would be trivially separable and fake). It's injected from **four distinct archetypes**, and their feature distributions deliberately **overlap** the tails of legitimate behavior (legitimate late-night travel purchases exist too), so a good model lands in a realistic performance band instead of a suspicious 100%:

| Archetype | Share | Behavior |
|---|---|---|
| Card-testing burst | 30% | 3–8 tiny online charges within minutes at new merchants — a velocity spike |
| Large-amount anomaly | 25% | A charge 6–20× *that customer's own* baseline, weighted to early-morning hours |
| Geographic anomaly | 25% | Card-not-present, far from home, in a category the customer never uses |
| Account-takeover slow burn | 20% | A handful of medium charges at unfamiliar merchants — intentionally the weakest signal |

## Features the model sees

`amount`, `merchant_category`, `channel` (in-store/online/atm), `card_present`, `is_new_merchant`, `distance_from_home_km`, `hour_of_day`, `day_of_week`, `time_since_last_transaction_sec`, `transaction_velocity_1h`, `transaction_velocity_24h`.

Raw identifiers and the timestamp are dropped — the timestamp is decomposed into the hour/day/velocity features instead.

---

## ML approach

- **Preprocessing** — a single scikit-learn `ColumnTransformer` (StandardScaler on numerics, one-hot on categoricals) is fitted *inside* the same pipeline as the model and serialized together, so inference can never apply a different transformation than training.
- **Honest splitting** — a stratified **train / validation / test** split is made *before* any resampling. The test set keeps the true 0.4% fraud rate, so reported metrics reflect real-world conditions. The validation set is used only to tune the decision threshold, keeping the test set untouched by any selection.
- **Imbalance handling** — the shipped model uses **SMOTE on the training split only**. A random-undersampling run and a no-resampling baseline are trained too, purely for comparison. Undersampling throws away >99% of the legitimate data (and, as the table shows, drowns in false positives); SMOTE synthesizes minority examples instead, keeping all majority-class information.
- **Threshold tuning** — the default 0.5 cutoff is poorly calibrated at a 0.4% base rate. The threshold that maximizes F1 on the validation set is chosen and stored with the model, then applied at inference.

### Results (test set, true imbalance)

Best model: **Gradient Boosting + SMOTE**, selected by ROC-AUC.

| Metric | At default 0.5 | At tuned threshold (0.88) |
|---|---|---|
| Precision | 0.534 | **0.865** |
| Recall | 0.783 | 0.642 |
| F1 | 0.635 | **0.737** |
| ROC-AUC | 0.971 | 0.971 |

Why not report accuracy? At a 0.4% fraud rate, a model that predicts "never fraud" already scores 99.6% accuracy — so accuracy is meaningless here and precision/recall/F1/ROC-AUC are what matter.

The three-way imbalance comparison makes the tradeoff concrete (all at threshold 0.5):

| Strategy | Best model | Precision | Recall | F1 |
|---|---|---|---|---|
| No resampling | Random Forest | **0.985** | 0.542 | 0.699 |
| Undersampling | Gradient Boosting | 0.054 | **0.917** | 0.102 |
| SMOTE | Gradient Boosting | 0.534 | 0.783 | 0.635 |

Undersampling catches almost all fraud but flags ~1,900 legitimate transactions as fraud (unusable in practice); no-resampling is precise but misses nearly half of fraud; SMOTE plus threshold tuning strikes the balance.

---

## Architecture

```
ml/generate_data.py ──▶ data/raw/transactions.csv
                                  │
                          ml/train.py  (split → SMOTE → 4 models → tune threshold)
                                  │
                 ┌────────────────┴───────────────────┐
                 ▼                                     ▼
      ml/models/fraud_model.joblib          ml/models/metrics.json
                 │                                     │
                 ▼                                     ▼
        FastAPI  /predict                     FastAPI  /metrics
                 └──────────────┬──────────────────────┘
                                ▼
                    React dashboard (Vite + TS)
```

`ml/pipeline/features.py` defines the feature columns once and is imported by **both** the training pipeline and the backend, so the two can never drift out of sync.

---

## API

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/health` | Liveness + whether the model is loaded |
| POST | `/predict` | Score one transaction → `{is_fraud, fraud_probability, risk_level, model_name}` |
| GET | `/metrics` | Full model-comparison data for the dashboard |
| GET | `/model-info` | Active model name, training time, feature list |

Interactive docs at `http://localhost:8000/docs` when the server is running.

Example:

```bash
curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" -d '{
  "amount": 2400, "merchant_category": "electronics", "channel": "online",
  "card_present": false, "is_new_merchant": true, "distance_from_home_km": 4200,
  "hour_of_day": 3, "day_of_week": 6, "time_since_last_transaction_sec": 120,
  "transaction_velocity_1h": 5, "transaction_velocity_24h": 9
}'
# → {"is_fraud":true,"fraud_probability":0.9993,"risk_level":"high","model_name":"gradient_boosting"}
```

---

## Screenshots

_Add screenshots of the Predict page and the Model Dashboard here._

<!-- ![Predict page](docs/predict.png) -->
<!-- ![Dashboard](docs/dashboard.png) -->

---

## Run it locally

**Prerequisites:** Python 3.11+ and Node.js 18+.

### 1. Generate data and train (Python)

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r ml/requirements.txt -r backend/requirements.txt

python ml/generate_data.py --seed 42 --out data/raw/transactions.csv
python ml/train.py
```

This writes `ml/models/fraud_model.joblib` and `ml/models/metrics.json`.

### 2. Start the API

```bash
cd backend
uvicorn app.main:app --reload --port 8000
```

### 3. Start the frontend

```bash
cd frontend
cp .env.example .env      # points at http://localhost:8000
npm install
npm run dev               # http://localhost:5173
```

Open the app, submit a transaction (or hit **Randomize**), and switch to the **Model Dashboard** tab for the comparison table, confusion matrix, and class-balance chart.

---

## Tech stack

**ML / data:** Python, pandas, NumPy, scikit-learn, imbalanced-learn (SMOTE), joblib
**Backend:** FastAPI, Uvicorn, Pydantic
**Frontend:** React, TypeScript, Vite, Recharts

## Project layout

```
data/raw/            generated CSV (gitignored; sample_100.csv committed)
ml/                  generator, training pipeline, EDA notebook
  pipeline/          shared feature defs, preprocessing, evaluation
  models/            trained artifacts (gitignored)
backend/app/         FastAPI service
frontend/src/        React app (pages + components)
```

## Possible extensions

Docker + docker-compose, cloud deployment (Render/Railway + Vercel), model versioning, additional fraud archetypes, a streaming/online-scoring path, and automated tests + CI.
