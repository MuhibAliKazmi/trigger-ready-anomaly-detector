"""Build the Stage 1 dense autoencoder."""

from collections.abc import Sequence

from keras import Input
from keras.layers import Dense
from keras.models import Model, Sequential

from src.features import N_FEATURES

DEFAULT_LAYER_SIZES = (48, 32, 16, 8, 16, 32, 48)


def build_autoencoder(layer_sizes: Sequence[int] = DEFAULT_LAYER_SIZES) -> Model:
    """Build a symmetric dense autoencoder with ReLU hidden layers.

    The first and last sizes must equal the feature count (48). Hidden layers
    use ReLU. The output layer is linear and reconstructs the input.
    """
    sizes = [int(size) for size in layer_sizes]
    if len(sizes) < 3:
        raise ValueError("layer_sizes needs input, hidden and output sizes.")
    if sizes[0] != N_FEATURES or sizes[-1] != N_FEATURES:
        raise ValueError(f"Input and output sizes must both be {N_FEATURES}.")
    if any(size <= 0 for size in sizes):
        raise ValueError("All layer sizes must be positive.")
    if sizes != sizes[::-1]:
        raise ValueError("layer_sizes must be symmetric.")

    model = Sequential(name="stage1_autoencoder")
    model.add(Input(shape=(sizes[0],), name="jet_input"))
    for index, size in enumerate(sizes[1:-1], start=1):
        model.add(Dense(size, activation="relu", name=f"dense_{index}_{size}"))
    model.add(Dense(sizes[-1], activation="linear", name="reconstruction"))
    return model
