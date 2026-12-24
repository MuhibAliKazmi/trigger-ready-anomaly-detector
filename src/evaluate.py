"""Score jets and compute ROC AUC and TPR at 1% FPR for Stage 1."""

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import argparse
import json
import platform
import time
from pathlib import Path

import keras
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score, roc_curve

from src.data import load_raw_jets, split_qcd_train_validation
from src.features import N_CONSTITUENTS, Scaler, extract_features

PCA_COMPONENTS = 8


def anomaly_scores(original: np.ndarray, reconstructed: np.ndarray) -> np.ndarray:
    """Return per-jet mean squared reconstruction error."""
    original = np.asarray(original, dtype=np.float32)
    reconstructed = np.asarray(reconstructed, dtype=np.float32)
    if original.shape != reconstructed.shape:
        raise ValueError("original and reconstructed arrays must have the same shape")
    if original.ndim != 2:
        raise ValueError("original and reconstructed arrays must be two-dimensional")
    return np.mean(np.square(reconstructed - original), axis=1, dtype=np.float64)


def zero_output_scores(features: np.ndarray) -> np.ndarray:
    """Return per-jet mean squared input as the zero-output baseline score."""
    features = np.asarray(features, dtype=np.float32)
    if features.ndim != 2:
        raise ValueError("features must be two-dimensional")
    if features.shape[0] == 0:
        raise ValueError("features must be non-empty")
    return anomaly_scores(features, np.zeros_like(features))


def constituent_count_scores(momenta: np.ndarray) -> np.ndarray:
    """Return the number of non-zero constituent slots for each jet."""
    momenta = np.asarray(momenta)
    if momenta.ndim != 3 or momenta.shape[1:] != (N_CONSTITUENTS, 4):
        raise ValueError(
            f"momenta must have shape (n_jets, {N_CONSTITUENTS}, 4), "
            f"got {momenta.shape}"
        )
    return np.any(momenta != 0, axis=2).sum(axis=1).astype(np.float64)


def pca_reconstruction_scores(
    train_features: np.ndarray,
    eval_features: np.ndarray,
    n_components: int = PCA_COMPONENTS,
) -> np.ndarray:
    """Fit PCA on training features and return reconstruction MSE per eval jet."""
    train_features = np.asarray(train_features, dtype=np.float32)
    eval_features = np.asarray(eval_features, dtype=np.float32)
    if train_features.ndim != 2 or eval_features.ndim != 2:
        raise ValueError("feature arrays must be two-dimensional")
    if train_features.shape[1] != eval_features.shape[1]:
        raise ValueError("train and eval features must have the same width")
    if train_features.shape[0] == 0 or eval_features.shape[0] == 0:
        raise ValueError("train and eval features must be non-empty")
    if not 0 < n_components <= train_features.shape[1]:
        raise ValueError("n_components must be between 1 and the feature count")

    pca = PCA(n_components=n_components)
    pca.fit(train_features)
    reconstructed = pca.inverse_transform(pca.transform(eval_features))
    return anomaly_scores(eval_features, reconstructed)


def reconstruction_scores(
    model: keras.Model, features: np.ndarray, batch_size: int = 1024
) -> np.ndarray:
    """Reconstruct features in batches and return one anomaly score per jet."""
    features = np.asarray(features, dtype=np.float32)
    scores = np.empty(features.shape[0], dtype=np.float64)
    for start in range(0, features.shape[0], batch_size):
        batch = features[start : start + batch_size]
        reconstructed = np.asarray(model(batch, training=False))
        scores[start : start + batch.shape[0]] = anomaly_scores(batch, reconstructed)
    return scores


def tpr_at_fpr(
    labels: np.ndarray, scores: np.ndarray, target_fpr: float = 0.01
) -> float:
    """Return the highest TPR whose false positive rate is at most target_fpr."""
    labels = np.asarray(labels)
    scores = np.asarray(scores)
    if labels.shape != scores.shape or labels.ndim != 1:
        raise ValueError("labels and scores must be one-dimensional and the same size")
    if not 0.0 < target_fpr <= 1.0:
        raise ValueError("target_fpr must be in (0, 1]")
    if np.unique(labels).size != 2:
        raise ValueError("labels must contain both QCD (0) and top (1) jets")

    fpr, tpr, _ = roc_curve(labels, scores)
    index = int(np.searchsorted(fpr, target_fpr, side="right")) - 1
    return float(tpr[index])


def summarize_seed_metrics(
    per_seed: list[dict[str, float | int]],
    metric_names: tuple[str, ...] = ("roc_auc", "tpr_at_1pct_fpr"),
    ddof: int = 0,
) -> dict[str, float]:
    """Return mean and standard deviation of each metric across seeds."""
    if not per_seed:
        raise ValueError("per_seed must contain at least one result")
    summary: dict[str, float] = {}
    for name in metric_names:
        values = np.asarray([float(entry[name]) for entry in per_seed], dtype=np.float64)
        summary[f"{name}_mean"] = float(values.mean())
        summary[f"{name}_std"] = float(values.std(ddof=ddof))
    return summary


def compute_metrics(labels: np.ndarray, scores: np.ndarray) -> dict[str, float]:
    """Compute ROC AUC and TPR at 1% false positive rate."""
    labels = np.asarray(labels)
    scores = np.asarray(scores)
    if labels.shape != scores.shape or labels.ndim != 1:
        raise ValueError("labels and scores must be one-dimensional and the same size")
    if np.unique(labels).size != 2:
        raise ValueError("labels must contain both QCD (0) and top (1) jets")
    return {
        "roc_auc": float(roc_auc_score(labels, scores)),
        "tpr_at_1pct_fpr": tpr_at_fpr(labels, scores, 0.01),
    }


def plot_roc_curve(
    labels: np.ndarray, scores: np.ndarray, output_path: Path
) -> None:
    """Save the ROC curve with AUC and the 1% FPR marker."""
    fpr, tpr, _ = roc_curve(labels, scores)
    auc = roc_auc_score(labels, scores)
    tpr_at_one_percent = tpr_at_fpr(labels, scores, 0.01)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(6.4, 5.2))
    ax.plot(fpr, tpr, color="tab:blue", linewidth=2.0, label=f"Autoencoder (AUC = {auc:.3f})")
    ax.axvline(0.01, color="tab:red", linestyle=":", linewidth=1.5, label="1% FPR")
    ax.scatter(
        [0.01],
        [tpr_at_one_percent],
        color="tab:red",
        zorder=3,
        label=f"TPR at 1% FPR = {tpr_at_one_percent:.4f}",
    )
    ax.plot([0, 1], [0, 1], color="gray", linestyle="--", linewidth=1.0, label="Random")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.01)
    ax.set_xlabel("False positive rate (QCD)")
    ax.set_ylabel("True positive rate (top)")
    ax.set_title("Stage 1 ROC curve on held-out QCD and top jets")
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_score_histogram(
    labels: np.ndarray, scores: np.ndarray, output_path: Path
) -> None:
    """Save a QCD vs top histogram of per-jet anomaly scores."""
    labels = np.asarray(labels)
    scores = np.asarray(scores)
    qcd_scores = scores[labels == 0]
    top_scores = scores[labels == 1]
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    lower = float(np.quantile(scores, 0.001))
    upper = float(np.quantile(scores, 0.999))
    if upper <= lower:
        upper = lower + 1.0
    bins = np.linspace(lower, upper, 81)

    fig, ax = plt.subplots(figsize=(6.4, 5.2))
    ax.hist(
        qcd_scores,
        bins=bins,
        density=True,
        histtype="stepfilled",
        alpha=0.35,
        color="tab:blue",
        label=f"QCD (n={qcd_scores.size:,})",
    )
    ax.hist(
        top_scores,
        bins=bins,
        density=True,
        histtype="step",
        linewidth=1.8,
        color="tab:orange",
        label=f"Top (n={top_scores.size:,})",
    )
    ax.set_yscale("log")
    ax.set_xlim(lower, upper)
    ax.set_xlabel("Anomaly score (per-jet reconstruction MSE)")
    ax.set_ylabel("Density (log scale)")
    ax.set_title("Score distribution: QCD vs top jets")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def load_scaler(path: Path) -> Scaler:
    """Load the saved feature mean and standard deviation."""
    with np.load(path) as data:
        return Scaler(
            mean=data["mean"].astype(np.float32),
            std=data["std"].astype(np.float32),
        )


def measure_inference_time(
    model: keras.Model,
    features: np.ndarray,
    batch_size: int,
    max_batches: int,
    repeats: int,
) -> dict[str, float | int]:
    """Measure CPU inference time per batch after warm-up."""
    n_available = int(np.ceil(features.shape[0] / batch_size))
    n_batches = min(max_batches, n_available)
    if n_batches <= 0 or repeats <= 0:
        raise ValueError("Need at least one batch and one repeat.")

    batches = [
        np.asarray(features[index * batch_size : (index + 1) * batch_size], dtype=np.float32)
        for index in range(n_batches)
    ]
    for _ in range(2):
        np.asarray(model(batches[0], training=False))

    durations_ms: list[float] = []
    for _ in range(repeats):
        for batch in batches:
            start = time.perf_counter()
            np.asarray(model(batch, training=False))
            durations_ms.append((time.perf_counter() - start) * 1000.0)

    values = np.asarray(durations_ms, dtype=np.float64)
    return {
        "ms_per_batch_mean": float(values.mean()),
        "ms_per_batch_median": float(np.median(values)),
        "timed_batches": n_batches,
        "repeats": repeats,
    }


def cpu_description() -> str:
    """Describe the CPU and logical core count used for timing."""
    name = platform.processor() or "unknown CPU"
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.is_file():
        for line in cpuinfo.read_text(encoding="utf-8").splitlines():
            if line.startswith("model name"):
                name = line.split(":", 1)[1].strip()
                break
    return f"{name}; {os.cpu_count()} logical CPUs; CPU only"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, default=Path("configs/stage1.yaml")
    )
    args = parser.parse_args(argv)

    with args.config.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)

    split_seed = int(config["seed"])
    train_raw = load_raw_jets(config["data"]["train_path"])
    train_labels = train_raw.labels
    train_features = extract_features(train_raw.momenta)
    del train_raw

    train_indices, validation_indices = split_qcd_train_validation(
        train_labels,
        validation_fraction=float(config["data"]["validation_fraction"]),
        seed=split_seed,
    )

    eval_raw = load_raw_jets(config["data"]["eval_path"])
    labels = eval_raw.labels
    features = extract_features(eval_raw.momenta)
    baseline_scores = constituent_count_scores(eval_raw.momenta)
    del eval_raw

    eval_qcd_indices = np.flatnonzero(labels == 0)
    top_indices = np.flatnonzero(labels == 1)
    eval_indices = np.concatenate((eval_qcd_indices, top_indices))

    artifacts = config["artifacts"]
    model_dir = Path(artifacts["model_dir"])
    model_file_pattern = str(artifacts["model_file_pattern"])
    if "{seed}" not in model_file_pattern:
        raise ValueError("model_file_pattern must contain {seed}")
    scaler_path = model_dir / artifacts["scaler_file"]
    metrics_path = Path(artifacts["metrics_file"])
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    roc_curve_path = Path(artifacts["roc_curve_file"])
    score_histogram_path = Path(artifacts["score_histogram_file"])

    model_seeds = [int(value) for value in config["training"]["seeds"]]
    if not model_seeds:
        raise ValueError("training.seeds must contain at least one seed")

    scaler = load_scaler(scaler_path)
    train_scaled = scaler.transform(train_features[train_indices])
    del train_features
    evaluation_features = scaler.transform(features[eval_indices])
    evaluation_labels = labels[eval_indices]
    del features
    baseline_metrics = compute_metrics(
        evaluation_labels, baseline_scores[eval_indices]
    )
    pca_scores = pca_reconstruction_scores(
        train_scaled, evaluation_features, PCA_COMPONENTS
    )
    del train_scaled
    pca_metrics = compute_metrics(evaluation_labels, pca_scores)

    evaluation = config["evaluation"]
    batch_size = int(evaluation["batch_size"])
    per_seed: list[dict[str, float | int | str]] = []
    first_model = None
    first_scores = None
    for model_seed in model_seeds:
        model_path = model_dir / model_file_pattern.format(seed=model_seed)
        model = keras.models.load_model(model_path, compile=False)
        scores = reconstruction_scores(model, evaluation_features, batch_size)
        metrics = compute_metrics(evaluation_labels, scores)
        per_seed.append(
            {
                "seed": model_seed,
                "model_file": str(model_path),
                "model_size_bytes": int(model_path.stat().st_size),
                **metrics,
            }
        )
        if first_model is None:
            first_model = model
            first_scores = scores
        print(
            f"Seed {model_seed}: ROC AUC {metrics['roc_auc']:.6f}, "
            f"TPR at 1% FPR {metrics['tpr_at_1pct_fpr']:.6f}"
        )

    seed_summary = summarize_seed_metrics(per_seed)
    seed_summary_text = {
        "seeds": model_seeds,
        "aggregation": "mean and population standard deviation (ddof=0) across model seeds",
        "score": "per-jet mean squared reconstruction error over 48 standardised features",
        "per_seed": per_seed,
        **seed_summary,
    }
    plot_roc_curve(evaluation_labels, first_scores, roc_curve_path)
    plot_score_histogram(evaluation_labels, first_scores, score_histogram_path)
    timing = measure_inference_time(
        first_model,
        evaluation_features,
        batch_size,
        max_batches=int(evaluation["timing_batches"]),
        repeats=int(evaluation["timing_repeats"]),
    )

    report = {
        "autoencoder": seed_summary_text,
        "train_data": str(config["data"]["train_path"]),
        "eval_data": str(config["data"]["eval_path"]),
        "baseline_constituent_count": {
            "score": "number of non-zero constituent slots; higher means more anomalous",
            **baseline_metrics,
        },
        "baseline_pca": {
            "n_components": PCA_COMPONENTS,
            "score": "per-jet mean squared reconstruction error over 48 standardised features; PCA fitted on QCD training features only",
            **pca_metrics,
        },
        "n_train_qcd": int(train_indices.size),
        "n_validation_qcd": int(validation_indices.size),
        "n_eval_qcd": int(eval_qcd_indices.size),
        "n_eval_top": int(top_indices.size),
        "n_eval_total": int(eval_indices.size),
        "parameters": int(first_model.count_params()),
        "plots": {
            "roc_curve": str(roc_curve_path),
            "score_histogram": str(score_histogram_path),
            "seed": model_seeds[0],
        },
        "inference": {
            "batch_size": batch_size,
            "hardware": cpu_description(),
            "seed": model_seeds[0],
            **timing,
        },
        "split_seed": split_seed,
    }
    with metrics_path.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)

    print(
        f"Autoencoder ROC AUC: {seed_summary['roc_auc_mean']:.6f} "
        f"+/- {seed_summary['roc_auc_std']:.6f}"
    )
    print(
        f"Autoencoder TPR at 1% FPR: "
        f"{seed_summary['tpr_at_1pct_fpr_mean']:.6f} "
        f"+/- {seed_summary['tpr_at_1pct_fpr_std']:.6f}"
    )
    print(f"Baseline count ROC AUC: {baseline_metrics['roc_auc']:.6f}")
    print(
        "Baseline count TPR at 1% FPR: "
        f"{baseline_metrics['tpr_at_1pct_fpr']:.6f}"
    )
    print(f"Baseline PCA ROC AUC: {pca_metrics['roc_auc']:.6f}")
    print(
        "Baseline PCA TPR at 1% FPR: "
        f"{pca_metrics['tpr_at_1pct_fpr']:.6f}"
    )
    print(f"Evaluation QCD jets: {eval_qcd_indices.size}")
    print(f"Evaluation top jets: {top_indices.size}")
    print(f"Model parameters: {report['parameters']}")
    print(f"Model file size (seed {model_seeds[0]}): {per_seed[0]['model_size_bytes']} bytes")
    print(
        f"CPU inference: {timing['ms_per_batch_mean']:.3f} ms per batch "
        f"(mean, batch size {batch_size}, {timing['timed_batches']} batches, "
        f"{timing['repeats']} repeats)"
    )
    print(f"Hardware: {report['inference']['hardware']}")
    print(f"Saved ROC curve: {roc_curve_path}")
    print(f"Saved score histogram: {score_histogram_path}")
    print(f"Saved metrics: {metrics_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
