"""Train the Stage 1 dense autoencoder on QCD jets only."""

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import argparse
import json
from pathlib import Path

import keras
import numpy as np
import yaml

from src.data import load_raw_jets, split_qcd_train_validation
from src.features import extract_features, fit_scaler
from src.model import build_autoencoder


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, default=Path("configs/stage1.yaml")
    )
    args = parser.parse_args(argv)

    with args.config.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)

    seed = int(config["seed"])
    keras.utils.set_random_seed(seed)

    raw = load_raw_jets(config["data"]["train_path"])
    labels = raw.labels
    features = extract_features(raw.momenta)
    del raw

    train_indices, validation_indices = split_qcd_train_validation(
        labels,
        validation_fraction=float(config["data"]["validation_fraction"]),
        seed=seed,
    )
    scaler = fit_scaler(features[train_indices], labels[train_indices])
    x_train = scaler.transform(features[train_indices])
    x_validation = scaler.transform(features[validation_indices])
    del features

    training = config["training"]
    model = build_autoencoder(config["model"]["layer_sizes"])
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=float(training["learning_rate"])),
        loss="mse",
    )

    artifacts = config["artifacts"]
    model_dir = Path(artifacts["model_dir"])
    model_dir.mkdir(parents=True, exist_ok=True)
    model_path = model_dir / artifacts["model_file"]
    scaler_path = model_dir / artifacts["scaler_file"]
    training_path = Path(artifacts["training_file"])
    training_path.parent.mkdir(parents=True, exist_ok=True)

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
        epochs=int(training["epochs"]),
        batch_size=int(training["batch_size"]),
        shuffle=True,
        verbose=2,
        callbacks=[early_stopping],
    )

    model.save(model_path)
    np.savez(scaler_path, mean=scaler.mean, std=scaler.std)

    history_values = {
        key: [float(value) for value in values]
        for key, values in history.history.items()
    }
    epochs_run = len(history_values["loss"])
    best_epoch = int(np.argmin(history_values["val_loss"])) + 1
    summary = {
        "seed": seed,
        "train_data": str(config["data"]["train_path"]),
        "n_train_qcd": int(train_indices.size),
        "n_validation_qcd": int(validation_indices.size),
        "parameters": int(model.count_params()),
        "epochs_configured": int(training["epochs"]),
        "epochs_run": epochs_run,
        "best_epoch": best_epoch,
        "best_train_loss": history_values["loss"][best_epoch - 1],
        "best_validation_loss": history_values["val_loss"][best_epoch - 1],
        "model_size_bytes": model_path.stat().st_size,
        "history": history_values,
    }
    with training_path.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)

    print(f"Train QCD jets: {train_indices.size}")
    print(f"Validation QCD jets: {validation_indices.size}")
    print(f"Best epoch: {best_epoch} of {epochs_run}")
    print(f"Best validation loss: {summary['best_validation_loss']:.6f}")
    print(f"Saved model: {model_path} ({model_path.stat().st_size} bytes)")
    print(f"Saved scaler: {scaler_path}")
    print(f"Saved training summary: {training_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
