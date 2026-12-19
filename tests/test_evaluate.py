import numpy as np
import pytest

from src.evaluate import (
    anomaly_scores,
    compute_metrics,
    constituent_count_scores,
    plot_roc_curve,
    plot_score_histogram,
    tpr_at_fpr,
)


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


def test_constituent_count_scores_counts_nonzero_slots():
    momenta = np.zeros((2, 200, 4), dtype=np.float32)
    momenta[0, 0] = [1.0, 0.0, 0.0, 0.0]
    momenta[0, 1] = [0.0, 0.0, 0.0, 2.0]
    momenta[1, 5] = [3.0, 4.0, 0.0, 0.0]

    scores = constituent_count_scores(momenta)

    assert scores.tolist() == [2.0, 1.0]


def test_constituent_count_scores_rejects_wrong_shape():
    with pytest.raises(ValueError, match="momenta must have shape"):
        constituent_count_scores(np.zeros((2, 199, 4), dtype=np.float32))


def test_plot_helpers_write_png_files(tmp_path):
    labels = np.array([0] * 20 + [1] * 20)
    scores = np.concatenate(
        (np.linspace(0.1, 0.8, 20), np.linspace(0.4, 1.2, 20))
    )
    roc_path = tmp_path / "roc.png"
    histogram_path = tmp_path / "histogram.png"

    plot_roc_curve(labels, scores, roc_path)
    plot_score_histogram(labels, scores, histogram_path)

    for path in (roc_path, histogram_path):
        assert path.is_file()
        assert path.stat().st_size > 1000
        assert path.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
