"""Train float32 and quantized (QKeras) autoencoders on QCD jets.

One run writes one JSON shard in results/qat_runs/. Run one process per
(bits, seed) pair to use several CPU cores, then merge with
scripts/collect_qat.py.
"""

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import argparse
import json
import time
import warnings
from pathlib import Path

import keras
import numpy as np
import yaml

warnings.filterwarnings("ignore", category=UserWarning)

from src.data import load_raw_jets, split_qcd_train_validation
from src.features import extract_features, fit_scaler
from src.model import build_autoencoder
from src.quantize import (
    build_quantized_autoencoder,
    cap_activation_integer_bits,
)


def _bit_widths(config: dict) -> list[int]:
    qat_config = config.get("qat", {}) or {}
    raw = qat_config.get("bit_widths") or config.get("bit_widths")
    if raw is None:
        raise ValueError("qat.bit_widths must contain at least one bit width")
    values = [int(value) for value in raw]
    if not values:
        raise ValueError("qat.bit_widths must contain at least one bit width")
    if any(value <= 0 for value in values):
        raise ValueError("bit widths must be positive")
    return values


def _parse_precision(text: str) -> int | None:
    if text.lower() in {"float32", "float", "none"}:
        return None
    bits = int(text)
    if bits <= 0:
        raise ValueError("bits must be positive")
    return bits


def _label(bits: int | None) -> str:
    return "float32" if bits is None else f"{bits}bit"


def _load_training_data(config: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load standardised train/validation arrays, using the cache if present."""
    data_config = config["data"]
    cache_file = data_config.get("cache_file")
    if cache_file:
        cache_path = Path(cache_file)
        if cache_path.is_file():
            with np.load(cache_path) as cache:
                print(f"Loaded feature cache: {cache_path}")
                return (
                    cache["x_train"],
                    cache["x_validation"],
                    cache["mean"],
                    cache["std"],
                )

    raw = load_raw_jets(data_config["train_path"])
    labels = raw.labels
    features = extract_features(raw.momenta)
    del raw

    train_indices, validation_indices = split_qcd_train_validation(
        labels,
        validation_fraction=float(data_config["validation_fraction"]),
        seed=int(config["seed"]),
    )
    scaler = fit_scaler(features[train_indices], labels[train_indices])
    x_train = scaler.transform(features[train_indices])
    x_validation = scaler.transform(features[validation_indices])
    del features

    if cache_file:
        cache_path = Path(cache_file)
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            cache_path,
            x_train=x_train,
            x_validation=x_validation,
            mean=scaler.mean,
            std=scaler.std,
        )
        print(f"Saved feature cache: {cache_path}")
    return x_train, x_validation, scaler.mean, scaler.std


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/qat.yaml"))
    parser.add_argument(
        "--precision",
        action="append",
        help="Bit width or float32. Repeat for several values. Default: all.",
    )
    parser.add_argument("--seed", type=int, action="append", help="Model seed.")
    args = parser.parse_args(argv)

    with args.config.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)

    split_seed = int(config["seed"])
    training = config["training"]
    model_seeds = [int(value) for value in training["seeds"]]
    if args.seed:
        model_seeds = [seed for seed in model_seeds if seed in set(args.seed)]
    if not model_seeds:
        raise ValueError("no model seeds selected")

    precisions: list[int | None] = _bit_widths(config)
    if config.get("qat", {}).get("include_float32", False):
        precisions = [None, *precisions]
    if args.precision:
        requested = {_parse_precision(value) for value in args.precision}
        precisions = [bits for bits in precisions if bits in requested]
    if not precisions:
        raise ValueError("no precisions selected")

    ranges_file = Path(config["qat"]["ranges_file"])
    weight_integer_bits = None
    activation_integer_bits = None
    if ranges_file.is_file():
        with ranges_file.open("r", encoding="utf-8") as handle:
            ranges = json.load(handle)
        weight_integer_bits = {
            name: int(value) for name, value in ranges["weight_integer_bits"].items()
        }
        activation_integer_bits = {
            name: int(value)
            for name, value in ranges["activation_integer_bits"].items()
        }
    min_fractional_bits = config.get("qat", {}).get("activation_min_fractional_bits")

    x_train, x_validation, scaler_mean, scaler_std = _load_training_data(config)

    artifacts = config["artifacts"]
    model_dir = Path(artifacts["model_dir"])
    model_dir.mkdir(parents=True, exist_ok=True)
    scaler_path = model_dir / artifacts["scaler_file"]
    if not scaler_path.is_file():
        np.savez(scaler_path, mean=scaler_mean, std=scaler_std)

    runs_dir = Path(artifacts["runs_dir"])
    runs_dir.mkdir(parents=True, exist_ok=True)
    epochs_configured = int(training["epochs"])

    for bits in precisions:
        for model_seed in model_seeds:
            keras.utils.set_random_seed(model_seed)
            keras.backend.clear_session()
            if bits is None:
                model = build_autoencoder(config["model"]["layer_sizes"])
                model_path = model_dir / artifacts["float32_model_file_pattern"].format(
                    seed=model_seed
                )
            else:
                run_activation_integer_bits = activation_integer_bits
                if (
                    run_activation_integer_bits is not None
                    and min_fractional_bits is not None
                ):
                    run_activation_integer_bits = cap_activation_integer_bits(
                        run_activation_integer_bits,
                        bits,
                        int(min_fractional_bits),
                    )
                model = build_quantized_autoencoder(
                    config["model"]["layer_sizes"],
                    bit_width=bits,
                    weight_integer_bits=weight_integer_bits,
                    activation_integer_bits=run_activation_integer_bits,
                )
                model_path = model_dir / artifacts["model_file_pattern"].format(
                    bits=bits, seed=model_seed
                )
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
            started = time.perf_counter()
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
            wall_seconds = time.perf_counter() - started

            model.save(model_path)
            history_values = {
                key: [float(value) for value in values]
                for key, values in history.history.items()
            }
            epochs_run = len(history_values["loss"])
            best_epoch = int(np.argmin(history_values["val_loss"])) + 1
            run = {
                "precision": _label(bits),
                "bits": bits,
                "seed": model_seed,
                "split_seed": split_seed,
                "n_train_qcd": int(x_train.shape[0]),
                "n_validation_qcd": int(x_validation.shape[0]),
                "model_file": str(model_path),
                "parameters": int(model.count_params()),
                "epochs_configured": epochs_configured,
                "epochs_run": epochs_run,
                "best_epoch": best_epoch,
                "best_train_loss": history_values["loss"][best_epoch - 1],
                "best_validation_loss": history_values["val_loss"][best_epoch - 1],
                "model_size_bytes": model_path.stat().st_size,
                "train_wall_seconds": wall_seconds,
                "seconds_per_epoch": wall_seconds / max(epochs_run, 1),
                "weight_integer_bits": weight_integer_bits,
                "activation_integer_bits": (
                    run_activation_integer_bits if bits is not None else None
                ),
                "activation_integer_bits_measured": (
                    activation_integer_bits if bits is not None else None
                ),
                "activation_min_fractional_bits": (
                    None if bits is None else min_fractional_bits
                ),
                "activation_integer_bits_rule": (
                    None
                    if bits is None or min_fractional_bits is None
                    else "min(measured_integer_bits, max(0, bits - "
                    f"{int(min_fractional_bits)}))"
                ),
                "quantizer": (
                    None
                    if bits is None
                    else f"quantized_bits({bits}, integer, 1, alpha=1); "
                    f"quantized_relu({bits}, integer)"
                ),
                "history": history_values,
            }
            shard = runs_dir / f"{_label(bits)}_seed{model_seed}.json"
            with shard.open("w", encoding="utf-8") as handle:
                json.dump(run, handle, indent=2)

            print(
                f"{_label(bits)} seed {model_seed}: best epoch {best_epoch} of "
                f"{epochs_run}, val loss {run['best_validation_loss']:.6f}, "
                f"{run['seconds_per_epoch']:.1f} s/epoch"
            )
            print(f"Saved {model_path} ({run['model_size_bytes']} bytes) and {shard}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
