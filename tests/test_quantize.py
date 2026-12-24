import numpy as np
import pytest

from src.features import N_FEATURES
from src.quantize import (
    DEFAULT_ACTIVATION_INTEGER_BITS,
    DEFAULT_WEIGHT_INTEGER_BITS,
    build_quantized_autoencoder,
    cap_activation_integer_bits,
)
from qkeras.qlayers import QDense


def test_quantized_autoencoder_architecture_and_bit_width():
    model = build_quantized_autoencoder(bit_width=8)

    dense = [layer for layer in model.layers if isinstance(layer, QDense)]
    assert [layer.units for layer in dense] == [32, 16, 8, 16, 32, 48]
    assert model.input_shape == (None, N_FEATURES)
    assert model.output_shape == (None, N_FEATURES)
    assert model.name == "qat_autoencoder_8bit"
    for layer in dense:
        assert layer.kernel_quantizer.bits == 8
        assert layer.kernel_quantizer.alpha == 1
        assert layer.kernel_quantizer.integer == DEFAULT_WEIGHT_INTEGER_BITS[layer.name]
        assert layer.bias_quantizer.alpha == 1
    for layer in dense[:-1]:
        assert layer.activation.bits == 8
        assert (
            layer.activation.integer == DEFAULT_ACTIVATION_INTEGER_BITS[layer.name]
        )


def test_quantized_autoencoder_accepts_per_layer_integer_bits():
    weight_bits = {name: 3 for name in DEFAULT_WEIGHT_INTEGER_BITS}
    activation_bits = {name: 2 for name in DEFAULT_ACTIVATION_INTEGER_BITS}
    model = build_quantized_autoencoder(
        bit_width=4,
        weight_integer_bits=weight_bits,
        activation_integer_bits=activation_bits,
    )

    dense = [layer for layer in model.layers if isinstance(layer, QDense)]
    for layer in dense:
        assert layer.kernel_quantizer.integer == 3
        assert layer.kernel_quantizer.bits == 4
    for layer in dense[:-1]:
        assert layer.activation.integer == 2


def test_quantized_autoencoder_rejects_missing_layer_integer_bits():
    with pytest.raises(ValueError, match="integer bits"):
        build_quantized_autoencoder(
            bit_width=8,
            weight_integer_bits={"dense_1_32": 2},
        )


def test_quantized_autoencoder_output_shape_and_finite_values():
    model = build_quantized_autoencoder(bit_width=4)
    inputs = np.random.default_rng(0).normal(size=(4, N_FEATURES)).astype(np.float32)

    outputs = model(inputs, training=False).numpy()

    assert outputs.shape == (4, N_FEATURES)
    assert np.isfinite(outputs).all()


def test_cap_activation_integer_bits_keeps_two_fractional_bits():
    measured = {"dense_1_32": 5, "dense_2_16": 6}
    assert cap_activation_integer_bits(measured, 8, 2) == {
        "dense_1_32": 5,
        "dense_2_16": 6,
    }
    assert cap_activation_integer_bits(measured, 6, 2) == {
        "dense_1_32": 4,
        "dense_2_16": 4,
    }
    assert cap_activation_integer_bits(measured, 4, 2) == {
        "dense_1_32": 2,
        "dense_2_16": 2,
    }
    assert cap_activation_integer_bits(measured, 3, 2) == {
        "dense_1_32": 1,
        "dense_2_16": 1,
    }
    with pytest.raises(ValueError, match="must not be negative"):
        cap_activation_integer_bits(measured, 4, -1)


def test_quantized_autoencoder_rejects_non_positive_bit_width():
    with pytest.raises(ValueError, match="positive"):
        build_quantized_autoencoder(bit_width=0)


def test_quantized_autoencoder_rejects_non_symmetric_layers():
    with pytest.raises(ValueError, match="symmetric"):
        build_quantized_autoencoder([48, 32, 16, 8, 32, 48], bit_width=8)


def test_quantized_autoencoder_rejects_wrong_feature_count():
    with pytest.raises(ValueError, match="Input and output sizes"):
        build_quantized_autoencoder([47, 16, 47], bit_width=8)


def test_quantized_autoencoder_accepts_bits_alias_and_positional():
    model = build_quantized_autoencoder(6)
    assert model.name == "qat_autoencoder_6bit"

    model2 = build_quantized_autoencoder(bits=16)
    assert model2.name == "qat_autoencoder_16bit"
