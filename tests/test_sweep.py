import numpy as np
import pytest

from src.model import build_autoencoder
from src.sweep import build_sweep_layers, plot_bottleneck_auc


def test_build_sweep_layers_is_symmetric_and_matches_model():
    for bottleneck in (4, 8, 16):
        layers = build_sweep_layers(bottleneck)
        assert layers == [
            48,
            32,
            16,
            bottleneck,
            16,
            32,
            48,
        ]
        model = build_autoencoder(layers)
        assert model.input_shape == (None, 48)
        assert model.output_shape == (None, 48)


def test_build_sweep_layers_rejects_non_positive_size():
    with pytest.raises(ValueError, match="positive"):
        build_sweep_layers(0)


def test_plot_bottleneck_auc_writes_png(tmp_path):
    output_path = tmp_path / "sweep.png"

    plot_bottleneck_auc(
        [4, 8, 16],
        [0.82, 0.84, 0.85],
        [0.84, 0.86, 0.87],
        output_path,
    )

    assert output_path.is_file()
    assert output_path.stat().st_size > 1000
    assert output_path.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")


def test_plot_bottleneck_auc_rejects_mismatched_lengths(tmp_path):
    with pytest.raises(ValueError, match="same length"):
        plot_bottleneck_auc([4, 8], [0.82], [0.84, 0.86], tmp_path / "sweep.png")
    with pytest.raises(ValueError, match="at least one"):
        plot_bottleneck_auc([], [], [], tmp_path / "sweep.png")
