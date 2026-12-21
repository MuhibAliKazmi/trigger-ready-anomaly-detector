import numpy as np
import pytest

from src.evaluate import anomaly_scores, compute_metrics, tpr_at_fpr


def test_anomaly_score_is_mean_squared_error_per_jet():
    original = np.array([[1.0, 2.0], [0.0, 0.0]], dtype=np.float32)
    reconstructed = np.array([[3.0, 2.0], [1.0, 1.0]], dtype=np.float32)

    scores = anomaly_scores(original, reconstructed)

    assert scores == pytest.approx([2.0, 1.0])


def test_anomaly_score_rejects_different_shapes():
    with pytest.raises(ValueError, match="same shape"):
        anomaly_scores(np.zeros((2, 2)), np.zeros((2, 3)))


def test_tpr_at_fpr_for_perfect_scores():
    labels = np.array([0, 0, 0, 0, 1, 1])
    scores = np.array([0.1, 0.2, 0.3, 0.4, 0.8, 0.9])

    assert tpr_at_fpr(labels, scores, 0.01) == 1.0


def test_tpr_at_fpr_uses_highest_tpr_within_budget():
    labels = np.array([0, 0, 1, 1])
    scores = np.array([0.1, 0.4, 0.35, 0.8])

    assert tpr_at_fpr(labels, scores, 0.01) == 0.5
    assert tpr_at_fpr(labels, scores, 0.5) == 1.0


def test_compute_metrics_returns_auc_and_tpr_at_one_percent():
    labels = np.array([0, 0, 1, 1])
    scores = np.array([0.1, 0.2, 0.8, 0.9])

    metrics = compute_metrics(labels, scores)

    assert metrics == {"roc_auc": 1.0, "tpr_at_1pct_fpr": 1.0}
