"""Verify quantized weight values and hidden activation clipping per bit width.

Prints distinct quantized weight counts per layer and the fraction of hidden
activations clipped by quantized_relu. Writes results/qat_quantization_check.json.
"""

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import argparse
import json
from pathlib import Path

import keras
import numpy as np
import yaml

from src.qat_report import relu_clip_fraction
from src.quantize import load_quantized_model


def _load_validation_features(config: dict) -> np.ndarray:
    cache_file = config["data"].get("cache_file")
    if cache_file and Path(cache_file).is_file():
        with np.load(cache_file) as cache:
            return np.asarray(cache["x_validation"], dtype=np.float32)
    raise FileNotFoundError(
        f"Feature cache not found: {cache_file}. Run training first."
    )


def _quantizer(layer, name: str):
    internal = getattr(layer, f"{name}_quantizer_internal", None)
    if internal is not None:
        return internal
    return getattr(layer, f"{name}_quantizer", None)


def _hidden_clip_fraction(layer, pre_activation: np.ndarray) -> float:
    quantizer = layer.activation
    return relu_clip_fraction(
        pre_activation, bits=int(quantizer.bits), integer=int(quantizer.integer)
    )


def inspect_model(model, x_validation: np.ndarray) -> dict:
    current = np.asarray(x_validation, dtype=np.float32)
    layers_report = {}
    for layer in model.layers:
        if isinstance(layer, keras.layers.InputLayer):
            continue
        kernel_quantizer = _quantizer(layer, "kernel")
        if not hasattr(layer, "kernel") or not callable(kernel_quantizer):
            current = np.asarray(layer(current, training=False), dtype=np.float32)
            continue
        kernel = np.asarray(
            keras.ops.convert_to_numpy(
                kernel_quantizer(keras.ops.convert_to_tensor(layer.kernel))
            ),
            dtype=np.float32,
        )
        bias = np.zeros(kernel.shape[1], dtype=np.float32)
        bias_quantizer = _quantizer(layer, "bias")
        if (
            getattr(layer, "use_bias", False)
            and getattr(layer, "bias", None) is not None
            and callable(bias_quantizer)
        ):
            bias = np.asarray(
                keras.ops.convert_to_numpy(
                    bias_quantizer(keras.ops.convert_to_tensor(layer.bias))
                ),
                dtype=np.float32,
            )
        pre_activation = current @ kernel + bias
        entry = {
            "weight_distinct_values": int(np.unique(kernel).size),
            "weight_numel": int(kernel.size),
        }
        if hasattr(layer, "activation") and hasattr(layer.activation, "integer"):
            quantizer = layer.activation
            bits = int(quantizer.bits)
            integer = int(quantizer.integer)
            upper = float(2 ** integer - 2 ** (integer - bits))
            entry.update(
                {
                    "activation_bits": bits,
                    "activation_integer_bits": integer,
                    "activation_step": float(2 ** (integer - bits)),
                    "activation_upper_bound": upper,
                    "activation_clipped_fraction": _hidden_clip_fraction(
                        layer, pre_activation
                    ),
                }
            )
        layers_report[layer.name] = entry
        current = np.asarray(layer(current, training=False), dtype=np.float32)
    return layers_report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/qat.yaml"))
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args(argv)

    with args.config.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)

    artifacts = config["artifacts"]
    model_dir = Path(artifacts["model_dir"])
    bit_widths = [int(value) for value in config["qat"]["bit_widths"]]
    seeds = (
        [args.seed]
        if args.seed is not None
        else [int(value) for value in config["training"]["seeds"]]
    )
    x_validation = _load_validation_features(config)

    report = {
        "seed_filter": args.seed,
        "n_validation_qcd": int(x_validation.shape[0]),
        "models": [],
    }
    for bits in bit_widths:
        for seed in seeds:
            model_path = model_dir / artifacts["model_file_pattern"].format(
                bits=bits, seed=seed
            )
            model = load_quantized_model(model_path, compile=False)
            layers_report = inspect_model(model, x_validation)
            report["models"].append(
                {
                    "bits": bits,
                    "seed": seed,
                    "model_file": str(model_path),
                    "layers": layers_report,
                }
            )
            print(f"{bits}-bit seed {seed}:")
            for name, entry in layers_report.items():
                line = (
                    f"  {name:16s} weight distinct={entry['weight_distinct_values']}"
                )
                if "activation_clipped_fraction" in entry:
                    line += (
                        f" | hidden clipped fraction="
                        f"{entry['activation_clipped_fraction']:.8f}"
                        f" (bits={entry['activation_bits']}, "
                        f"integer={entry['activation_integer_bits']}, "
                        f"step={entry['activation_step']:g}, "
                        f"upper={entry['activation_upper_bound']:g})"
                    )
                print(line)
            del model

    output_path = Path(
        artifacts.get(
            "quantization_check_file", "results/qat_quantization_check.json"
        )
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)
    print(f"Saved {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
