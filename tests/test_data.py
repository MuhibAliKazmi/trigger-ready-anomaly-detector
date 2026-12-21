from pathlib import Path

import numpy as np
import pytest

from src.data import (
    RawJets,
    load_raw_jets,
    split_qcd_indices,
    split_qcd_train_validation,
)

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


def test_split_qcd_indices_uses_qcd_only_and_is_disjoint():
    labels = np.array([0] * 10 + [1] * 5)

    train, validation, evaluation = split_qcd_indices(
        labels, eval_fraction=0.2, validation_fraction=0.1, seed=7
    )

    subsets = [train, validation, evaluation]
    combined = np.concatenate(subsets)
    assert np.all(labels[combined] == 0)
    assert np.unique(combined).size == combined.size
    assert set(combined.tolist()) == set(np.flatnonzero(labels == 0).tolist())
    assert (train.size, validation.size, evaluation.size) == (7, 1, 2)


def test_split_qcd_indices_is_deterministic():
    labels = np.array([0] * 20 + [1] * 3)

    first = split_qcd_indices(labels, seed=11)
    second = split_qcd_indices(labels, seed=11)

    for first_part, second_part in zip(first, second):
        assert np.array_equal(first_part, second_part)


def test_split_qcd_train_validation_uses_qcd_only_and_is_disjoint():
    labels = np.array([0] * 10 + [1] * 5)

    train, validation = split_qcd_train_validation(
        labels, validation_fraction=0.2, seed=7
    )

    combined = np.concatenate((train, validation))
    assert np.all(labels[combined] == 0)
    assert np.unique(combined).size == combined.size
    assert set(combined.tolist()) == set(np.flatnonzero(labels == 0).tolist())
    assert (train.size, validation.size) == (8, 2)


def test_split_qcd_train_validation_is_deterministic():
    labels = np.array([0] * 20 + [1] * 3)

    first = split_qcd_train_validation(labels, seed=11)
    second = split_qcd_train_validation(labels, seed=11)

    for first_part, second_part in zip(first, second):
        assert np.array_equal(first_part, second_part)


def test_split_qcd_train_validation_rejects_empty_subset():
    with pytest.raises(ValueError, match="empty subset"):
        split_qcd_train_validation(np.array([0, 0]), validation_fraction=0.1, seed=1)
