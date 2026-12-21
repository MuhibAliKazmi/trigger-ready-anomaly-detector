"""Load raw jet data from the Top Quark Tagging HDF5 files."""

from pathlib import Path
from typing import NamedTuple

import numpy as np
import tables

N_CONSTITUENTS = 200
N_MOMENTA = 4
_COMPONENTS = ("E", "PX", "PY", "PZ")
_CONSTITUENT_COLUMNS = tuple(
    f"{component}_{index}"
    for index in range(N_CONSTITUENTS)
    for component in _COMPONENTS
)
_LABEL_COLUMN = "is_signal_new"


class RawJets(NamedTuple):
    """Raw four-momenta and labels for one dataset file.

    momenta: float32 array with shape (n_jets, 200, 4). The four values per
        constituent are E, PX, PY, PZ.
    labels: int64 array with shape (n_jets,). 0 = QCD, 1 = top.
    """

    momenta: np.ndarray
    labels: np.ndarray


def load_raw_jets(path: str | Path) -> RawJets:
    """Load four-momenta and labels; truth columns are ignored."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Jet data file not found: {path}")

    with tables.open_file(str(path), mode="r") as handle:
        table = handle.get_node("/table/table")
        block0_columns = list(table._v_attrs.values_block_0_kind)
        block1_columns = list(table._v_attrs.values_block_1_kind)

        if tuple(block0_columns[: len(_CONSTITUENT_COLUMNS)]) != _CONSTITUENT_COLUMNS:
            raise ValueError("Unexpected constituent column order in HDF5 file.")
        if _LABEL_COLUMN not in block1_columns:
            raise ValueError(f"Missing label column: {_LABEL_COLUMN}")

        block0 = table.col("values_block_0")
        block1 = table.col("values_block_1")

    momenta = block0[:, : len(_CONSTITUENT_COLUMNS)].reshape(
        -1, N_CONSTITUENTS, N_MOMENTA
    )
    del block0
    labels = block1[:, block1_columns.index(_LABEL_COLUMN)]
    del block1
    return RawJets(momenta=momenta, labels=labels)


def split_qcd_train_validation(
    labels: np.ndarray,
    validation_fraction: float = 0.1,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Split QCD jet indices into training and held-out validation slices.

    Top-jet indices are never returned. The split is deterministic for a seed.
    """
    labels = np.asarray(labels)
    if labels.ndim != 1:
        raise ValueError("labels must be a one-dimensional array")
    if not 0.0 <= validation_fraction < 1.0:
        raise ValueError("validation_fraction must be in [0, 1)")

    qcd_indices = np.flatnonzero(labels == 0)
    if qcd_indices.size < 2:
        raise ValueError("Need at least two QCD jets to split.")

    rng = np.random.default_rng(seed)
    rng.shuffle(qcd_indices)
    n_validation = int(round(qcd_indices.size * validation_fraction))
    if n_validation == 0 or qcd_indices.size - n_validation == 0:
        raise ValueError("Split leaves an empty subset.")

    validation_indices = qcd_indices[:n_validation]
    train_indices = qcd_indices[n_validation:]
    return train_indices, validation_indices


def split_qcd_indices(
    labels: np.ndarray,
    eval_fraction: float = 0.2,
    validation_fraction: float = 0.1,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Split QCD jet indices into train, validation and held-out evaluation.

    Top-jet indices are never returned. The split is deterministic for a seed.
    """
    labels = np.asarray(labels)
    if labels.ndim != 1:
        raise ValueError("labels must be a one-dimensional array")
    if not 0.0 < eval_fraction < 1.0:
        raise ValueError("eval_fraction must be between 0 and 1")
    if not 0.0 <= validation_fraction < 1.0:
        raise ValueError("validation_fraction must be in [0, 1)")

    qcd_indices = np.flatnonzero(labels == 0)
    if qcd_indices.size < 3:
        raise ValueError("Need at least three QCD jets to split.")

    rng = np.random.default_rng(seed)
    rng.shuffle(qcd_indices)
    n_eval = int(round(qcd_indices.size * eval_fraction))
    n_pool = qcd_indices.size - n_eval
    n_validation = int(round(n_pool * validation_fraction))
    if n_eval == 0 or n_pool - n_validation == 0:
        raise ValueError("Split leaves an empty subset.")

    eval_indices = qcd_indices[:n_eval]
    pool_indices = qcd_indices[n_eval:]
    validation_indices = pool_indices[:n_validation]
    train_indices = pool_indices[n_validation:]
    return train_indices, validation_indices, eval_indices
