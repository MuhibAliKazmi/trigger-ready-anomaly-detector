import numpy as np
import pytest

from src.evaluate import (
    anomaly_scores,
    compute_metrics,
    constituent_count_scores,
    pca_reconstruction_scores,
    zero_output_scores,
    plot_roc_curve,
    plot_score_histogram,
    summarize_seed_metrics,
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


def test_pca_reconstruction_scores_are_zero_in_fitted_subspace():
    rng = np.random.default_rng(0)
    basis = np.linalg.qr(rng.normal(size=(12, 8)))[0]
    train = (rng.normal(size=(20, 8)) @ basis.T).astype(np.float32)
    inside = (rng.normal(size=(4, 8)) @ basis.T).astype(np.float32)
    outside = inside.copy()
    outside[:, 0:4] += 10.0 * np.array([1.0, 0.0, 0.0, 0.0])

    scores = pca_reconstruction_scores(train, inside, 8)
    assert scores == pytest.approx(np.zeros(4), abs=1e-5)

    outside_scores = pca_reconstruction_scores(train, outside, 8)
    assert (outside_scores > 1.0).sum() >= 1


def test_pca_reconstruction_scores_fit_on_train_only():
    rng = np.random.default_rng(1)
    basis = np.linalg.qr(rng.normal(size=(12, 8)))[0]
    train = (rng.normal(size=(30, 8)) @ basis.T).astype(np.float32)
    eval_in = (rng.normal(size=(5, 8)) @ basis.T).astype(np.float32)
    eval_out = eval_in.copy()
    eval_out[:, 0:4] += 5.0 * np.array([0.0, 1.0, 0.0, 0.0])

    in_scores = pca_reconstruction_scores(train, eval_in, 8)
    out_scores = pca_reconstruction_scores(train, eval_out, 8)

    assert in_scores == pytest.approx(np.zeros(5), abs=1e-5)
    assert np.all(out_scores > 0.0)


def test_pca_reconstruction_scores_rejects_wrong_inputs():
    train = np.zeros((4, 12), dtype=np.float32)
    eval_data = np.zeros((2, 12), dtype=np.float32)

    with pytest.raises(ValueError, match="two-dimensional"):
        pca_reconstruction_scores(train.ravel(), eval_data, 8)
    with pytest.raises(ValueError, match="same width"):
        pca_reconstruction_scores(train, np.zeros((2, 11), dtype=np.float32), 8)
    with pytest.raises(ValueError, match="non-empty"):
        pca_reconstruction_scores(np.zeros((0, 12), dtype=np.float32), eval_data, 8)
    with pytest.raises(ValueError, match="n_components"):
        pca_reconstruction_scores(train, eval_data, 13)


def test_summarize_seed_metrics_returns_mean_and_population_std():
    per_seed = [
        {"seed": 0, "roc_auc": 0.80, "tpr_at_1pct_fpr": 0.02},
        {"seed": 1, "roc_auc": 0.82, "tpr_at_1pct_fpr": 0.04},
        {"seed": 2, "roc_auc": 0.84, "tpr_at_1pct_fpr": 0.03},
    ]

    summary = summarize_seed_metrics(per_seed)

    assert summary["roc_auc_mean"] == pytest.approx(0.82)
    assert summary["roc_auc_std"] == pytest.approx(np.std([0.80, 0.82, 0.84]))
    assert summary["tpr_at_1pct_fpr_mean"] == pytest.approx(0.03)
    assert summary["tpr_at_1pct_fpr_std"] == pytest.approx(
        np.std([0.02, 0.04, 0.03])
    )


def test_zero_output_scores_are_mean_squared_input():
    features = np.array([[3.0, 4.0], [-1.0, 2.0]], dtype=np.float32)
    scores = zero_output_scores(features)
    assert scores == pytest.approx(np.array([12.5, 2.5]))

    with pytest.raises(ValueError, match="two-dimensional"):
        zero_output_scores(features.ravel())
    with pytest.raises(ValueError, match="non-empty"):
        zero_output_scores(np.zeros((0, 2), dtype=np.float32))


def test_summarize_seed_metrics_supports_ddof_one():
    per_seed = [
        {"seed": 0, "roc_auc": 0.80, "tpr_at_1pct_fpr": 0.02},
        {"seed": 1, "roc_auc": 0.82, "tpr_at_1pct_fpr": 0.04},
        {"seed": 2, "roc_auc": 0.84, "tpr_at_1pct_fpr": 0.03},
    ]
    summary = summarize_seed_metrics(per_seed, ddof=1)
    assert summary["roc_auc_std"] == pytest.approx(np.std([0.80, 0.82, 0.84], ddof=1))
    assert summary["tpr_at_1pct_fpr_std"] == pytest.approx(
        np.std([0.02, 0.04, 0.03], ddof=1)
    )


def test_summarize_seed_metrics_rejects_empty_results():
    with pytest.raises(ValueError, match="at least one result"):
        summarize_seed_metrics([])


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
