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
