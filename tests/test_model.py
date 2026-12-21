import numpy as np
import pytest
from keras.layers import Dense

from src.features import N_FEATURES
from src.model import build_autoencoder


def test_autoencoder_architecture_and_parameter_count():
    model = build_autoencoder()

    dense_units = [layer.units for layer in model.layers if isinstance(layer, Dense)]
    assert dense_units == [32, 16, 8, 16, 32, 48]
    assert model.input_shape == (None, N_FEATURES)
    assert model.output_shape == (None, N_FEATURES)
    assert model.count_params() == 4504


def test_autoencoder_output_shape_and_finite_values():
    model = build_autoencoder()
    inputs = np.random.default_rng(0).normal(size=(4, N_FEATURES)).astype(np.float32)

    outputs = model(inputs, training=False).numpy()

    assert outputs.shape == (4, N_FEATURES)
    assert np.isfinite(outputs).all()


def test_autoencoder_rejects_non_symmetric_layers():
    with pytest.raises(ValueError, match="symmetric"):
        build_autoencoder([48, 32, 16, 8, 32, 48])


def test_autoencoder_rejects_wrong_feature_count():
    with pytest.raises(ValueError, match="Input and output sizes"):
        build_autoencoder([47, 16, 47])
