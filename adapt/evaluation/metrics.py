
from __future__ import annotations

from typing import Any

import numpy as np
from sklearn import metrics as sk


def classification_metrics(prob: np.ndarray, label: np.ndarray, threshold: float = 0.5) -> dict[str, float]:
    if not np.isfinite(prob).all():
        raise ValueError("Predictions contain NaN or infinite values")
    if set(np.unique(label)) != {0, 1}:
        raise ValueError("AUC needs both classes in the evaluated split")
    pred = (prob >= threshold).astype(int)
    return {
        "accuracy": float(sk.accuracy_score(label, pred)),
        "auc": float(sk.roc_auc_score(label, prob)),
        "f1": float(sk.f1_score(label, pred, zero_division=0)),
        "precision": float(sk.precision_score(label, pred, zero_division=0)),
        "recall": float(sk.recall_score(label, pred, zero_division=0)),
    }


def detailed_report(prob: np.ndarray, label: np.ndarray, threshold: float = 0.5) -> dict[str, Any]:
    pred = (prob >= threshold).astype(int)
    fpr, tpr, _ = sk.roc_curve(label, prob)
    precision, recall, _ = sk.precision_recall_curve(label, prob)
    return {
        "metrics": classification_metrics(prob, label, threshold),
        "threshold": threshold,
        "samples": int(len(label)),
        "positive_rate": float(np.mean(label)),
        "confusion_matrix": {
            "layout": "rows = true, columns = predicted",
            "values": sk.confusion_matrix(label, pred).tolist(),
        },
        "per_class": sk.classification_report(
            label, pred, labels=[0, 1], target_names=["not_crossing", "crossing"], output_dict=True, zero_division=0
        ),
        "average_precision": float(sk.average_precision_score(label, prob)),
        "roc_curve": {"fpr": fpr.tolist(), "tpr": tpr.tolist()},
        "pr_curve": {"recall": recall.tolist(), "precision": precision.tolist()},
    }
