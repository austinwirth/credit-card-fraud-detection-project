# Credit Card Fraud Detection

A project I built to practice a full machine learning workflow end to end: making the data, training and comparing models, and putting the result behind a real API and web app instead of leaving it in a notebook.

It predicts whether a credit card transaction looks fraudulent based on things like the amount, how far it was from the cardholder's home, the time of day, and how many transactions happened recently.

## Why I made my own data

Instead of downloading a dataset, I wrote a script that generates its own. It simulates a few thousand fake customers, each with their own spending habits and usual locations, and creates about 150,000 transactions over six months. Then it injects fraud using a few different patterns (small rapid test charges, unusually large purchases, charges far from home, and slower account-takeover behavior). I let the fraud overlap with normal behavior on purpose so the model couldn't just memorize an obvious rule.

Fraud is only about 0.4% of the transactions, which is the main challenge. A model that guesses "not fraud" every time would already be 99.6% accurate and completely useless, so the real work is getting decent precision and recall on that tiny slice.

## What's in here

- `ml/` is the data generator, the training script, and a notebook I used to poke at the data
- `backend/` is a FastAPI service that loads the trained model and scores a transaction
- `frontend/` is a React app to submit a transaction and see the prediction, plus a page comparing how the models did

## How it works

- Generate data, then train four models: logistic regression, decision tree, random forest, gradient boosting
- Handle the imbalance with SMOTE, and compare it against under-sampling and no resampling at all
- Tune the decision threshold instead of just using 0.5
- Gradient boosting worked best, around 0.97 ROC-AUC

## Running it

Needs Python and Node.

```
python -m venv .venv
pip install -r ml/requirements.txt -r backend/requirements.txt
python ml/generate_data.py
python ml/train.py
```

Then the API:

```
cd backend
uvicorn app.main:app --port 8000
```

And the frontend:

```
cd frontend
npm install
npm run dev
```

Open http://localhost:5173.

## Notes

The full data file and the trained model aren't committed since they're quick to regenerate with the scripts above. There's a small sample CSV in `data/raw` so you can see the shape of it.

Stack: Python, scikit-learn, imbalanced-learn, FastAPI, React, TypeScript.
