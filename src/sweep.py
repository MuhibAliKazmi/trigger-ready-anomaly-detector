"""Sweep bottleneck sizes for the autoencoder and PCA baseline."""

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import argparse
import json
from pathlib import Path

import keras
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml

from src.data import load_raw_jets, split_qcd_train_validation
from src.evaluate import (
    compute_metrics,
    pca_reconstruction_scores,
    reconstruction_scores,
)
from src.features import extract_features, fit_scaler
from src.model import build_autoencoder


def build_sweep_layers(
    bottleneck: int, hidden_sizes: tuple[int, int] = (32, 16)
) -> list[int]:
    """Return symmetric autoencoder layer sizes for one bottleneck width."""
    bottleneck = int(bottleneck)
    if bottleneck <= 0:
        raise ValueError("bottleneck must be positive")
    encoder = [int(size) for size in hidden_sizes] + [bottleneck]
    return [48, *encoder, *reversed(encoder[:-1]), 48]


def plot_bottleneck_auc(
    bottleneck_sizes: list[int],
    ae_auc: list[float],
    pca_auc: list[float],
    output_path: Path,
) -> None:
    """Save ROC AUC against bottleneck size for the autoencoder and PCA."""
    if not (len(bottleneck_sizes) == len(ae_auc) == len(pca_auc)):
        raise ValueError("bottleneck sizes and AUC lists must have the same length")
    if not bottleneck_sizes:
        raise ValueError("Need at least one bottleneck size")
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(6.4, 5.2))
    ax.plot(
        bottleneck_sizes,
        ae_auc,
        marker="o",
        linewidth=2.0,
        color="tab:blue",
        label="Autoencoder (seed 0)",
    )
    ax.plot(
        bottleneck_sizes,
        pca_auc,
        marker="s",
        linewidth=2.0,
        color="tab:orange",
        label="PCA baseline",
    )
    ax.set_xticks(list(bottleneck_sizes))
    ax.set_xlabel("Bottleneck size (latent dimensions)")
    ax.set_ylabel("ROC AUC")
    ax.set_title("ROC AUC against bottleneck size on held-out QCD and top jets")
    low = min(min(ae_auc), min(pca_auc))
    high = max(max(ae_auc), max(pca_auc))
    margin = max(0.005, 0.1 * (high - low))
    ax.set_ylim(low - margin, high + margin)
    ax.grid(alpha=0.3)
    ax.legend(loc="best", fontsize=8)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, default=Path("configs/stage1.yaml")
    )
    args = parser.parse_args(argv)

    with args.config.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)

    sweep_config = config["sweep"]
    bottleneck_sizes = [int(value) for value in sweep_config["bottleneck_sizes"]]
    if not bottleneck_sizes:
        raise ValueError("sweep.bottleneck_sizes must contain at least one size")
    if len(set(bottleneck_sizes)) != len(bottleneck_sizes):
        raise ValueError("sweep.bottleneck_sizes must not repeat sizes")
    model_seed = int(sweep_config["model_seed"])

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
    scaler = fit_scaler(train_features[train_indices], train_labels[train_indices])
    x_train = scaler.transform(train_features[train_indices])
    x_validation = scaler.transform(train_features[validation_indices])
    del train_features

    eval_raw = load_raw_jets(config["data"]["eval_path"])
    labels = eval_raw.labels
    features = extract_features(eval_raw.momenta)
    del eval_raw
    eval_qcd_indices = np.flatnonzero(labels == 0)
    top_indices = np.flatnonzero(labels == 1)
    eval_indices = np.concatenate((eval_qcd_indices, top_indices))
    evaluation_features = scaler.transform(features[eval_indices])
    evaluation_labels = labels[eval_indices]
    del features

    training = config["training"]
    epochs_configured = int(training["epochs"])
    rows = []
    for bottleneck in bottleneck_sizes:
        pca_scores = pca_reconstruction_scores(
            x_train, evaluation_features, bottleneck
        )
        pca_metrics = compute_metrics(evaluation_labels, pca_scores)

        keras.utils.set_random_seed(model_seed)
        keras.backend.clear_session()
        layers = build_sweep_layers(
            bottleneck, tuple(sweep_config.get("hidden_sizes", (32, 16)))
        )
        model = build_autoencoder(layers)
        model.compile(
            optimizer=keras.optimizers.Adam(
                learning_rate=float(training["learning_rate"])
            ),
            loss="mse",
        )
        early_stopping = keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=int(training["patience"]),
            restore_best_weights=True,
            verbose=1,
        )
        history = model.fit(
            x_train,
            x_train,
            validation_data=(x_validation, x_validation),
            epochs=epochs_configured,
            batch_size=int(training["batch_size"]),
            shuffle=True,
            verbose=2,
            callbacks=[early_stopping],
        )
        validation_losses = [float(value) for value in history.history["val_loss"]]
        best_epoch = int(np.argmin(validation_losses)) + 1
        ae_scores = reconstruction_scores(
            model,
            evaluation_features,
            int(config["evaluation"]["batch_size"]),
        )
        ae_metrics = compute_metrics(evaluation_labels, ae_scores)
        row = {
            "bottleneck": bottleneck,
            "layer_sizes": layers,
            "parameters": int(model.count_params()),
            "epochs_run": len(validation_losses),
            "best_epoch": best_epoch,
            "best_validation_loss": validation_losses[best_epoch - 1],
            "autoencoder": {
                "roc_auc": ae_metrics["roc_auc"],
                "tpr_at_1pct_fpr": ae_metrics["tpr_at_1pct_fpr"],
            },
            "pca": {
                "n_components": bottleneck,
                "roc_auc": pca_metrics["roc_auc"],
                "tpr_at_1pct_fpr": pca_metrics["tpr_at_1pct_fpr"],
            },
        }
        rows.append(row)
        print(
            f"Bottleneck {bottleneck}: AE AUC {ae_metrics['roc_auc']:.6f}, "
            f"TPR {ae_metrics['tpr_at_1pct_fpr']:.6f}; "
            f"PCA AUC {pca_metrics['roc_auc']:.6f}, "
            f"TPR {pca_metrics['tpr_at_1pct_fpr']:.6f}"
        )

    results_path = Path(sweep_config["results_file"])
    results_path.parent.mkdir(parents=True, exist_ok=True)
    plot_path = Path(sweep_config["plot_file"])
    plot_bottleneck_auc(
        [row["bottleneck"] for row in rows],
        [row["autoencoder"]["roc_auc"] for row in rows],
        [row["pca"]["roc_auc"] for row in rows],
        plot_path,
    )
    report = {
        "train_data": str(config["data"]["train_path"]),
        "eval_data": str(config["data"]["eval_path"]),
        "split_seed": split_seed,
        "model_seed": model_seed,
        "bottleneck_sizes": bottleneck_sizes,
        "aggregation": "one autoencoder per bottleneck size with model seed 0; PCA fitted once per size on QCD training features",
        "n_train_qcd": int(train_indices.size),
        "n_validation_qcd": int(validation_indices.size),
        "n_eval_qcd": int(eval_qcd_indices.size),
        "n_eval_top": int(top_indices.size),
        "rows": rows,
        "plot": str(plot_path),
    }
    with results_path.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)

    print(f"Saved bottleneck sweep results: {results_path}")
    print(f"Saved bottleneck sweep plot: {plot_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
