"""Measure per-layer weight and activation ranges of the float32 models.

Writes results/qat_ranges.json. integer_bits = ceil(log2(max_abs)), so the
signed fixed-point range [-2**integer, 2**integer) covers the measured range.

Run after training the float32 reference models:
    PYTHONPATH=. .venv/bin/python scripts/quantize_ranges.py
"""

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import argparse
import json
import math
from pathlib import Path

import keras
import numpy as np
import yaml

from src.data import load_raw_jets, split_qcd_train_validation
from src.features import extract_features, fit_scaler


def _integer_bits(value: float) -> int:
    if value <= 0:
        return 0
    return max(0, int(math.ceil(math.log2(value))))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/qat.yaml"))
    args = parser.parse_args(argv)

    with args.config.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)

    artifacts = config["artifacts"]
    model_dir = Path(artifacts["model_dir"])
    pattern = str(artifacts["float32_model_file_pattern"])
    seeds = [int(value) for value in config["training"]["seeds"]]

    cache_file = config["data"].get("cache_file")
    if cache_file and Path(cache_file).is_file():
        with np.load(cache_file) as cache:
            x_validation = np.asarray(cache["x_validation"], dtype="float32")
        n_validation_qcd = int(x_validation.shape[0])
    else:
        raw = load_raw_jets(config["data"]["train_path"])
        labels = raw.labels
        features = extract_features(raw.momenta)
        del raw
        train_indices, validation_indices = split_qcd_train_validation(
            labels,
            validation_fraction=float(config["data"]["validation_fraction"]),
            seed=int(config["seed"]),
        )
        scaler = fit_scaler(features[train_indices], labels[train_indices])
        x_validation = scaler.transform(features[validation_indices]).astype("float32")
        n_validation_qcd = int(validation_indices.size)
        del features

    weight_max: dict[str, float] = {}
    activation_max: dict[str, float] = {}
    model_files = []
    for seed in seeds:
        model_path = model_dir / pattern.format(seed=seed)
        model = keras.models.load_model(model_path, compile=False)
        model_files.append(str(model_path))
        for layer in model.layers:
            weights = layer.get_weights()
            if not weights:
                continue
            kernel = np.asarray(weights[0])
            weight_max[layer.name] = max(
                weight_max.get(layer.name, 0.0), float(np.abs(kernel).max())
            )
        current = x_validation
        for layer in model.layers:
            if isinstance(layer, keras.layers.InputLayer):
                continue
            current = np.asarray(layer(current, training=False))
            activation_max[layer.name] = max(
                activation_max.get(layer.name, 0.0), float(current.max())
            )
        del model, current

    hidden_names = [name for name in activation_max if name != "reconstruction"]
    weight_integer_bits = {
        name: _integer_bits(value) for name, value in weight_max.items()
    }
    activation_integer_bits = {
        name: _integer_bits(activation_max[name]) for name in hidden_names
    }

    report = {
        "source": "float32 reference models, weights and activations",
        "integer_bits_rule": "ceil(log2(max_abs)) over all seeds",
        "model_files": model_files,
        "n_validation_qcd": n_validation_qcd,
        "weights": {
            name: {
                "max_abs": weight_max[name],
                "integer_bits": weight_integer_bits[name],
                "range": [-2 ** weight_integer_bits[name], 2 ** weight_integer_bits[name]],
            }
            for name in weight_max
        },
        "activations": {
            name: {
                "max": activation_max[name],
                "integer_bits": activation_integer_bits[name],
                "range": [0, 2 ** activation_integer_bits[name]],
            }
            for name in hidden_names
        },
        "weight_integer_bits": weight_integer_bits,
        "activation_integer_bits": activation_integer_bits,
    }
    output_path = Path(config["qat"]["ranges_file"])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)

    print("Layer weight ranges:")
    for name in weight_max:
        print(
            f"  {name:16s} max|w|={weight_max[name]:8.3f} -> "
            f"{weight_integer_bits[name]} integer bits "
            f"[-{2 ** weight_integer_bits[name]}, {2 ** weight_integer_bits[name]})"
        )
    print("Layer activation ranges (validation QCD):")
    for name in hidden_names:
        print(
            f"  {name:16s} max={activation_max[name]:8.3f} -> "
            f"{activation_integer_bits[name]} integer bits "
            f"[0, {2 ** activation_integer_bits[name]})"
        )
    print(f"Saved {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
