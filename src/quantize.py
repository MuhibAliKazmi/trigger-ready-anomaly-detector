"""Build the quantized (QKeras) autoencoder used for Stage 2 QAT."""

from collections.abc import Sequence, Mapping

from keras import Input
from keras.models import Sequential

from qkeras.qlayers import QDense
from qkeras.quantizers import quantized_bits, quantized_relu

from src.features import N_FEATURES

DEFAULT_LAYER_SIZES = (48, 32, 16, 8, 16, 32, 48)
DEFAULT_BIT_WIDTH = 8

# Integer bits per layer, derived from the measured float32 reference weight
# and activation ranges with integer_bits = ceil(log2(max_abs)). Values are
# the maximum over the Stage 2 float32 model seeds 0, 1 and 2 (see
# results/qat_ranges.json). "reconstruction" is the last layer; it has a linear
# activation, so it needs weight bits only.
DEFAULT_WEIGHT_INTEGER_BITS = {
    "dense_1_32": 2,      # max |w| 2.369 -> range [-4, 4)
    "dense_2_16": 6,      # max |w| 41.537 -> range [-64, 64)
    "dense_3_8": 2,       # max |w| 2.983 -> range [-4, 4)
    "dense_4_16": 1,      # max |w| 1.166 -> range [-2, 2)
    "dense_5_32": 2,      # max |w| 2.850 -> range [-4, 4)
    "reconstruction": 3,  # max |w| 7.531 -> range [-8, 8)
}
DEFAULT_ACTIVATION_INTEGER_BITS = {
    "dense_1_32": 5,  # max activation 26.79 -> range [0, 32)
    "dense_2_16": 6,  # max activation 41.41 -> range [0, 64)
    "dense_3_8": 5,   # max activation 29.75 -> range [0, 32)
    "dense_4_16": 5,  # max activation 24.39 -> range [0, 32)
    "dense_5_32": 5,  # max activation 17.51 -> range [0, 32)
}


def _validate_bit_width(bit_width: int) -> int:
    bit_width = int(bit_width)
    if bit_width <= 0:
        raise ValueError("bit_width must be positive")
    return bit_width


def _lookup(values: Mapping[str, int], layer_name: str, kind: str) -> int:
    try:
        integer_bits = int(values[layer_name])
    except KeyError as exc:
        raise ValueError(
            f"No {kind} integer bits given for layer {layer_name}"
        ) from exc
    if integer_bits < 0:
        raise ValueError(f"{kind} integer bits must not be negative")
    return integer_bits


def cap_activation_integer_bits(
    activation_integer_bits: Mapping[str, int],
    bit_width: int,
    min_fractional_bits: int = 2,
) -> dict[str, int]:
    """Cap activation integer bits so at least min_fractional_bits remain.

    Formula: capped_integer = min(measured_integer, max(0, bits - min_fractional_bits)).
    This keeps bits - integer >= min_fractional_bits for every hidden layer.
    """
    bits = _validate_bit_width(bit_width)
    min_fractional_bits = int(min_fractional_bits)
    if min_fractional_bits < 0:
        raise ValueError("min_fractional_bits must not be negative")
    max_integer = max(0, bits - min_fractional_bits)
    return {
        name: min(int(integer), max_integer)
        for name, integer in activation_integer_bits.items()
    }


def build_quantized_autoencoder(
    layer_sizes: Sequence[int] | int = DEFAULT_LAYER_SIZES,
    bit_width: int | None = None,
    bits: int | None = None,
    weight_integer_bits: Mapping[str, int] | None = None,
    activation_integer_bits: Mapping[str, int] | None = None,
    **kwargs,
) -> Sequential:
    """Build a symmetric QKeras autoencoder with quantized weights and ReLU.

    ``layer_sizes`` defaults to the Stage 1 architecture (48-32-16-8-16-32-48).
    ``bit_width`` (or alias ``bits``) sets the quantization width for every
    weight, bias and hidden activation.

    Weights and biases use ``quantized_bits(bits, integer, 1)`` with
    ``alpha=1``, so each layer is a plain fixed-point format with no separate
    hardware scale. ``weight_integer_bits`` and ``activation_integer_bits``
    map a layer name to its integer bits. Their defaults come from the
    measured float32 ranges. Hidden layers use ``quantized_relu``; the output
    layer is linear.
    """
    if isinstance(layer_sizes, int) and bit_width is None and bits is None:
        bit_width = layer_sizes
        layer_sizes = DEFAULT_LAYER_SIZES

    if bit_width is None:
        bit_width = bits if bits is not None else kwargs.pop("bit_widths", None)
    if isinstance(bit_width, (list, tuple)):
        bit_width = bit_width[0] if bit_width else DEFAULT_BIT_WIDTH
    if bit_width is None:
        bit_width = DEFAULT_BIT_WIDTH
    bit_width = _validate_bit_width(bit_width)

    sizes = [int(size) for size in layer_sizes]
    if len(sizes) < 3:
        raise ValueError("layer_sizes needs input, hidden and output sizes.")
    if sizes[0] != N_FEATURES or sizes[-1] != N_FEATURES:
        raise ValueError(f"Input and output sizes must both be {N_FEATURES}.")
    if any(size <= 0 for size in sizes):
        raise ValueError("All layer sizes must be positive.")
    if sizes != sizes[::-1]:
        raise ValueError("layer_sizes must be symmetric.")

    weight_map = (
        DEFAULT_WEIGHT_INTEGER_BITS
        if weight_integer_bits is None
        else weight_integer_bits
    )
    activation_map = (
        DEFAULT_ACTIVATION_INTEGER_BITS
        if activation_integer_bits is None
        else activation_integer_bits
    )

    model = Sequential(name=f"qat_autoencoder_{bit_width}bit")
    model.add(Input(shape=(sizes[0],), name="jet_input"))
    for index, size in enumerate(sizes[1:-1], start=1):
        layer_name = f"dense_{index}_{size}"
        weight_quantizer = quantized_bits(
            bit_width, _lookup(weight_map, layer_name, "weight"), 1, alpha=1
        )
        activation_quantizer = quantized_relu(
            bit_width, _lookup(activation_map, layer_name, "activation")
        )
        model.add(
            QDense(
                size,
                kernel_quantizer=weight_quantizer,
                bias_quantizer=weight_quantizer,
                activation=activation_quantizer,
                name=layer_name,
            )
        )
    weight_quantizer = quantized_bits(
        bit_width, _lookup(weight_map, "reconstruction", "weight"), 1, alpha=1
    )
    model.add(
        QDense(
            sizes[-1],
            kernel_quantizer=weight_quantizer,
            bias_quantizer=weight_quantizer,
            activation="linear",
            name="reconstruction",
        )
    )
    return model


# Aliases for callers that use different names.
build_qat_autoencoder = build_quantized_autoencoder
build_quantized_model = build_quantized_autoencoder
build_qae = build_quantized_autoencoder


def load_quantized_model(path, compile: bool = False):
    """Load a saved QKeras model from disk."""
    from qkeras.utils import load_qmodel

    return load_qmodel(str(path), compile=compile)
