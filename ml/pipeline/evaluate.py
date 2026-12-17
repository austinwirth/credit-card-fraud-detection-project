"""Evaluation helpers: per-model metrics and the comparison table.

Accuracy alone is meaningless at a 0.4% fraud rate (predicting "never
fraud" scores 99.6%), so precision / recall / F1 / ROC-AUC on the
untouched, still-imbalanced test set are what actually matter here.
"""

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)


def evaluate_model(model, X_test, y_test, threshold=0.5):
    y_prob = model.predict_proba(X_test)[:, 1]
    y_pred = (y_prob >= threshold).astype(int)
    cm = confusion_matrix(y_test, y_pred)
    return {
        "threshold": round(float(threshold), 4),
        "accuracy": round(accuracy_score(y_test, y_pred), 4),
        "precision": round(precision_score(y_test, y_pred, zero_division=0), 4),
        "recall": round(recall_score(y_test, y_pred, zero_division=0), 4),
        "f1": round(f1_score(y_test, y_pred, zero_division=0), 4),
        "roc_auc": round(roc_auc_score(y_test, y_prob), 4),
        "confusion_matrix": cm.tolist(),  # [[tn, fp], [fn, tp]]
    }


def best_f1_threshold(model, X_val, y_val):
    """Pick the probability threshold that maximizes F1 on a validation set.

    After SMOTE the model's probabilities no longer match the real <1% base
    rate, so 0.5 is an arbitrary cutoff. Tuning it on held-out data finds the
    best precision/recall balance. Which way it moves depends on the model:
    for the gradient boosting model here it rises well above 0.5, cutting
    false alarms sharply at the cost of some recall."""
    y_prob = model.predict_proba(X_val)[:, 1]
    precision, recall, thresholds = precision_recall_curve(y_val, y_prob)
    # precision/recall have one more element than thresholds
    f1 = 2 * precision[:-1] * recall[:-1] / (precision[:-1] + recall[:-1] + 1e-12)
    return float(thresholds[int(np.argmax(f1))])


def print_comparison_table(results):
    header = f"{'strategy':<14} {'model':<22} {'precision':>9} {'recall':>7} {'f1':>7} {'roc_auc':>8}"
    print("\n" + header)
    print("-" * len(header))
    for r in results:
        print(
            f"{r['strategy']:<14} {r['model']:<22} "
            f"{r['precision']:>9.4f} {r['recall']:>7.4f} "
            f"{r['f1']:>7.4f} {r['roc_auc']:>8.4f}"
        )
