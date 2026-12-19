"""Smoke test: convert a QKeras-v3 model with hls4ml.

Run with:
    .venv-stage3/bin/python scripts/smoke_test_hls4ml.py
"""

import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import sys
import tempfile
import warnings
from importlib.metadata import version

warnings.filterwarnings("ignore", message="QKerasV3 is running on the TensorFlow backend.*")

try:
    import qkeras  # noqa: F401
    import hls4ml
    from keras.layers import Input, ReLU
    from keras.models import Sequential
    from qkeras.qlayers import QDense
    from qkeras.quantizers import quantized_bits
except ModuleNotFoundError as exc:
    raise SystemExit(
        f"Missing package '{exc.name}'. Run with "
        ".venv-stage3/bin/python scripts/smoke_test_hls4ml.py."
    ) from exc

EXPECTED_PRECISION = (8, 1, True)  # bits, integer bits, signed


def build_model():
    """Build the tiny 48-16-48 model used only for this smoke test."""
    return Sequential(
        [
            Input(shape=(48,), name="jet_input"),
            QDense(
                16,
                name="enc",
                kernel_quantizer=quantized_bits(8, 0, 1),
                bias_quantizer=quantized_bits(8, 0, 1),
                use_bias=True,
            ),
            ReLU(name="relu"),
            QDense(
                48,
                name="dec",
                kernel_quantizer=quantized_bits(8, 0, 1),
                bias_quantizer=quantized_bits(8, 0, 1),
                use_bias=True,
            ),
        ]
    )


def main() -> int:
    print(f"Python: {sys.executable}")
    for package in ("qkeras-v3", "hls4ml", "keras", "tensorflow"):
        print(f"{package}=={version(package)}")

    model = build_model()
    print(f"Model parameters: {model.count_params()}")

    config = hls4ml.utils.config_from_keras_model(
        model, granularity="name", backend="Vitis"
    )

    with tempfile.TemporaryDirectory(prefix="hls4ml_smoke_") as output_dir:
        try:
            hls_model = hls4ml.converters.convert_from_keras_model(
                model,
                hls_config=config,
                output_dir=output_dir,
                backend="Vitis",
            )
        except Exception as exc:
            print(f"Conversion failed: {type(exc).__name__}: {exc}")
            print("QUANTIZATION PRESERVED: NO")
            return 1

        layers = {layer.name: layer for layer in hls_model.get_layers()}
        preserved = True

        for layer_name in ("enc", "dec"):
            layer = layers.get(layer_name)
            if layer is None:
                print(f"Missing Dense layer: {layer_name}")
                preserved = False
                continue

            for value_name in ("weight", "bias"):
                variable = layer.get_attr(value_name)
                precision = getattr(variable, "type", None)
                precision = getattr(precision, "precision", None)
                quantizer = getattr(variable, "quantizer", None)

                try:
                    shape = (
                        precision.width,
                        precision.integer,
                        bool(precision.signed),
                    )
                except AttributeError:
                    print(f"{layer_name}.{value_name}: {precision!r}")
                    preserved = False
                    continue

                print(
                    f"{layer_name}.{value_name}: {precision} "
                    f"(QKeras quantizer attached: {quantizer is not None})"
                )
                if shape != EXPECTED_PRECISION or quantizer is None:
                    preserved = False

        if preserved:
            print("QUANTIZATION PRESERVED: YES")
            print("Both Dense layers use 8-bit weights and biases in the HLS model.")
            return 0

        print("QUANTIZATION PRESERVED: NO")
        print("At least one Dense weight or bias lost its 8-bit quantization.")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
