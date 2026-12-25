import numpy as np
import pytest

from adapt.evaluation.metrics import classification_metrics, detailed_report


def test_against_hand_computed_values():
    prob, label = np.array([0.9, 0.5, 0.4, 0.6, 0.1]), np.array([1, 1, 1, 0, 0])
    # TP=2 (0.5 counts as crossing), FN=1, FP=1, TN=1.
    # Correctly ranked pairs: 0.9>0.6, 0.9>0.1, 0.5>0.1, 0.4>0.1 = 4 of 6.
    m = classification_metrics(prob, label)
    assert m == pytest.approx({"accuracy": 3 / 5, "auc": 4 / 6, "f1": 2 / 3, "precision": 2 / 3, "recall": 2 / 3})
    assert detailed_report(prob, label)["confusion_matrix"]["values"] == [[1, 1], [1, 2]]


def test_invalid_inputs():
    with pytest.raises(ValueError, match="NaN"):
        classification_metrics(np.array([np.nan, 1.0]), np.array([0, 1]))
    with pytest.raises(ValueError, match="both classes"):
        classification_metrics(np.array([0.1, 0.2]), np.array([1, 1]))
