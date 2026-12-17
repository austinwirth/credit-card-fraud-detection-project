"""Train and compare fraud detection models.

Compares three imbalance-handling strategies (none / random under-sampling /
SMOTE) across four classifiers, evaluated on an untouched stratified test
split that keeps the true fraud rate. The best SMOTE model (by ROC-AUC),
with its decision threshold tuned for F1 on a validation split, is
serialized as the production artifact for the FastAPI backend, along with a
metrics.json powering the frontend dashboard.

Usage:
    python ml/train.py --data data/raw/transactions.csv --out-dir ml/models
"""

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import joblib
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pipeline.evaluate import (  # noqa: E402
    best_f1_threshold,
    evaluate_model,
    print_comparison_table,
)
from pipeline.features import BOOLEAN_FEATURES, FEATURE_COLUMNS, TARGET  # noqa: E402
from pipeline.preprocessing import build_preprocessor  # noqa: E402

RANDOM_STATE = 42

MODELS = {
    "logistic_regression": lambda: LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
    "decision_tree": lambda: DecisionTreeClassifier(random_state=RANDOM_STATE),
    "random_forest": lambda: RandomForestClassifier(
        n_estimators=100, n_jobs=-1, random_state=RANDOM_STATE
    ),
    "gradient_boosting": lambda: HistGradientBoostingClassifier(random_state=RANDOM_STATE),
}

RESAMPLERS = {
    "none": None,
    "undersampling": RandomUnderSampler(random_state=RANDOM_STATE),
    "smote": SMOTE(random_state=RANDOM_STATE),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, default=Path("data/raw/transactions.csv"))
    parser.add_argument("--out-dir", type=Path, default=Path("ml/models"))
    args = parser.parse_args()

    df = pd.read_csv(args.data)
    df = df.drop_duplicates(subset="transaction_id")
    df[BOOLEAN_FEATURES] = df[BOOLEAN_FEATURES].astype(int)

    X = df[FEATURE_COLUMNS]
    y = df[TARGET]
    print(f"Loaded {len(df):,} rows, fraud rate {y.mean():.3%}")

    # Split BEFORE any resampling so the test set keeps the true imbalance
    # and every metric below reflects real-world conditions. A separate
    # validation split is used only to tune the decision threshold, so the
    # test set stays untouched by any model or threshold selection.
    X_trainval, X_test, y_trainval, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_trainval, y_trainval, test_size=0.25, stratify=y_trainval, random_state=RANDOM_STATE
    )

    preprocessor = build_preprocessor()
    Xt_train = preprocessor.fit_transform(X_train)
    Xt_val = preprocessor.transform(X_val)
    Xt_test = preprocessor.transform(X_test)

    results = []
    trained = {}
    class_balance = {
        "raw": {"legit": int((y == 0).sum()), "fraud": int((y == 1).sum())},
        "train_before_resampling": {
            "legit": int((y_train == 0).sum()),
            "fraud": int((y_train == 1).sum()),
        },
    }

    for strategy, resampler in RESAMPLERS.items():
        if resampler is None:
            X_res, y_res = Xt_train, y_train
        else:
            # Resample the TRAINING data only, val/test are never touched.
            X_res, y_res = resampler.fit_resample(Xt_train, y_train)
        if strategy == "smote":
            class_balance["train_after_smote"] = {
                "legit": int((y_res == 0).sum()),
                "fraud": int((y_res == 1).sum()),
            }
        for model_name, make_model in MODELS.items():
            print(f"Training {model_name} [{strategy}]...")
            model = make_model()
            model.fit(X_res, y_res)
            # Comparison table uses the default 0.5 threshold for a fair,
            # apples-to-apples view across every strategy/model combination.
            metrics = evaluate_model(model, Xt_test, y_test)
            results.append({"model": model_name, "strategy": strategy, **metrics})
            trained[(strategy, model_name)] = model

    print_comparison_table(results)

    # Select the best SMOTE model by ROC-AUC (threshold-independent, so it
    # reflects true ranking quality rather than an arbitrary 0.5 cutoff),
    # then tune its threshold on the validation set to maximize F1.
    smote_results = [r for r in results if r["strategy"] == "smote"]
    best = max(smote_results, key=lambda r: r["roc_auc"])
    best_model = trained[("smote", best["model"])]
    tuned_threshold = best_f1_threshold(best_model, Xt_val, y_val)
    tuned = evaluate_model(best_model, Xt_test, y_test, threshold=tuned_threshold)
    print(
        f"\nBest model: {best['model']} (SMOTE), ROC-AUC {best['roc_auc']:.4f}\n"
        f"Tuned threshold {tuned_threshold:.3f} -> "
        f"precision {tuned['precision']:.3f}, recall {tuned['recall']:.3f}, F1 {tuned['f1']:.3f} "
        f"(vs F1 {best['f1']:.3f} at 0.5)"
    )

    pipeline = Pipeline([("preprocessor", preprocessor), ("model", best_model)])
    trained_at = datetime.now(timezone.utc).isoformat()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "pipeline": pipeline,
            "feature_columns": FEATURE_COLUMNS,
            "model_name": best["model"],
            "threshold": tuned_threshold,
            "trained_at": trained_at,
        },
        args.out_dir / "fraud_model.joblib",
    )

    metrics_json = {
        "generated_at": trained_at,
        "dataset": {
            "n_rows": len(df),
            "n_fraud": int(y.sum()),
            "fraud_rate": round(float(y.mean()), 5),
            "train_size": len(X_train),
            "test_size": len(X_test),
        },
        "class_balance": class_balance,
        "best_model": {
            "name": best["model"],
            "strategy": "smote",
            # The deployed model runs at the tuned threshold; expose both the
            # default-0.5 and tuned metrics so the dashboard can tell the story.
            "roc_auc": best["roc_auc"],
            "f1_at_0.5": best["f1"],
            "tuned_threshold": round(tuned_threshold, 4),
            "precision": tuned["precision"],
            "recall": tuned["recall"],
            "f1": tuned["f1"],
            "confusion_matrix": tuned["confusion_matrix"],
        },
        "results": results,
    }
    with open(args.out_dir / "metrics.json", "w") as f:
        json.dump(metrics_json, f, indent=2)

    print(f"Saved {args.out_dir / 'fraud_model.joblib'} and metrics.json")


if __name__ == "__main__":
    main()
