"""Smoke test: convert the exact Stage 2 QKeras model with hls4ml.

Uses the quantizer settings from configs/qat.yaml and results/qat_ranges.json:
weights/biases use quantized_bits(bits, integer, 1, alpha=1) and hidden
activations use quantized_relu(bits, integer).

Run with:
    .venv-stage3/bin/python scripts/smoke_test_hls4ml.py --bits 8
"""

import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import argparse
import json
import sys
import tempfile
import warnings
from importlib.metadata import version
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

warnings.filterwarnings("ignore", message="QKerasV3 is running on the TensorFlow backend.*")

try:
    import hls4ml
    from hls4ml.model.types import FixedPrecisionType
    import yaml

    from src.quantize import build_quantized_autoencoder
except ModuleNotFoundError as exc:
    raise SystemExit(
        f"Missing package '{exc.name}'. Run with "
        ".venv-stage3/bin/python scripts/smoke_test_hls4ml.py --bits 8."
    ) from exc


def _precision_shape(precision):
    if isinstance(precision, FixedPrecisionType):
        return (precision.width, precision.integer, bool(precision.signed))
    return (
        precision.width,
        precision.integer,
        bool(precision.signed),
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/qat.yaml"))
    parser.add_argument("--bits", type=int, default=8)
    args = parser.parse_args(argv)

    print(f"Python: {sys.executable}")
    for package in ("qkeras-v3", "hls4ml", "keras", "tensorflow"):
        print(f"{package}=={version(package)}")

    with args.config.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    ranges_path = Path(config["qat"]["ranges_file"])
    if not ranges_path.is_file():
        raise SystemExit(
            f"Missing {ranges_path}. Train the float32 reference and run "
            "scripts/quantize_ranges.py first."
        )
    with ranges_path.open("r", encoding="utf-8") as handle:
        ranges = json.load(handle)

    bits = int(args.bits)
    weight_integer_bits = {
        name: int(value) for name, value in ranges["weight_integer_bits"].items()
    }
    activation_integer_bits = {
        name: int(value) for name, value in ranges["activation_integer_bits"].items()
    }
    model = build_quantized_autoencoder(
        config["model"]["layer_sizes"],
        bit_width=bits,
        weight_integer_bits=weight_integer_bits,
        activation_integer_bits=activation_integer_bits,
    )
    print(
        f"Bit width: {bits}; weight integer bits: {weight_integer_bits}; "
        f"activation integer bits: {activation_integer_bits}"
    )
    print(f"Model parameters: {model.count_params()}")

    hls_config = hls4ml.utils.config_from_keras_model(
        model, granularity="name", backend="Vitis"
    )

    with tempfile.TemporaryDirectory(prefix="hls4ml_smoke_") as output_dir:
        try:
            hls_model = hls4ml.converters.convert_from_keras_model(
                model,
                hls_config=hls_config,
                output_dir=output_dir,
                backend="Vitis",
            )
        except Exception as exc:
            print(f"Conversion failed: {type(exc).__name__}: {exc}")
            print("QUANTIZATION PRESERVED: NO")
            return 1

        hls_layers = {layer.name: layer for layer in hls_model.get_layers()}
        preserved = True
        for layer in model.layers:
            if not hasattr(layer, "kernel_quantizer"):
                continue
            layer_name = layer.name
            hls_layer = hls_layers.get(layer_name)
            if hls_layer is None:
                print(f"Missing Dense layer: {layer_name}")
                preserved = False
                continue

            expected_weight = (
                bits,
                weight_integer_bits[layer_name] + 1,
                True,
            )
            for value_name in ("weight", "bias"):
                variable = hls_layer.get_attr(value_name)
                precision = getattr(variable, "type", None)
                precision = getattr(precision, "precision", None)
                quantizer = getattr(variable, "quantizer", None)
                if precision is None:
                    print(f"{layer_name}.{value_name}: {precision!r}")
                    preserved = False
                    continue
                shape = _precision_shape(precision)
                print(
                    f"{layer_name}.{value_name}: {precision} "
                    f"(QKeras quantizer attached: {quantizer is not None}, "
                    f"alpha={getattr(quantizer, 'alpha', None)})"
                )
                if shape != expected_weight or quantizer is None:
                    preserved = False
                if getattr(quantizer, "alpha", None) != 1:
                    preserved = False

            if layer_name in activation_integer_bits:
                activation_layer = hls_layers.get(f"{layer_name}_activation")
                if activation_layer is None:
                    print(f"Missing activation layer for: {layer_name}")
                    preserved = False
                    continue
                activation_config = activation_layer.get_attr(
                    "activation_quantizer"
                )
                print(
                    f"{layer_name}.activation: {activation_config['class_name']} "
                    f"bits={activation_config['config']['bits']} "
                    f"integer={activation_config['config']['integer']}"
                )
                if (
                    activation_config["class_name"] != "quantized_relu"
                    or int(activation_config["config"]["bits"]) != bits
                    or int(activation_config["config"]["integer"])
                    != activation_integer_bits[layer_name]
                ):
                    preserved = False

        if preserved:
            print("QUANTIZATION PRESERVED: YES")
            print(
                f"All Dense layers use {bits}-bit fixed-point weights/biases "
                "with alpha=1 and exact quantized_relu hidden activations."
            )
            return 0

        print("QUANTIZATION PRESERVED: NO")
        print("At least one Dense weight, bias or activation quantizer changed.")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
