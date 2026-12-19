from pathlib import Path

import numpy as np
import pytest

from src.data import RawJets, load_raw_jets

ROOT = Path(__file__).resolve().parents[1]
VAL_PATH = ROOT / "data" / "val.h5"
N_JETS = 403_000


@pytest.fixture(scope="module")
def val_data():
    return load_raw_jets(VAL_PATH)


def test_shapes_and_dtypes(val_data):
    assert isinstance(val_data, RawJets)
    assert val_data.momenta.shape == (N_JETS, 200, 4)
    assert val_data.momenta.dtype == np.float32
    assert val_data.labels.shape == (N_JETS,)
    assert val_data.labels.dtype == np.int64


def test_label_counts(val_data):
    labels, counts = np.unique(val_data.labels, return_counts=True)
    assert labels.tolist() == [0, 1]
    assert counts.tolist() == [201_503, 201_497]


def test_no_nans(val_data):
    assert np.isfinite(val_data.momenta).all()


def test_first_constituent_values(val_data):
    assert val_data.momenta[0, 0] == pytest.approx(
        [266.67688, 85.2275, -227.71448, 109.5397]
    )


def test_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError, match="Jet data file not found"):
        load_raw_jets(tmp_path / "missing.h5")
