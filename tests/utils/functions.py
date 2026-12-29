import numpy as np
import pandas as pd
import pytest
from numpy.testing import assert_equal

from skfp.utils import functions, get_data_from_indices


def test_get_data_from_indices_numpy():
    data = np.array([1, 2, 3, 4])
    idxs = [0, 2]
    selected_data = get_data_from_indices(data, idxs)
    assert_equal(selected_data, [1, 3])


def test_get_data_from_indices_pandas():
    data = pd.Series([1, 2, 3, 4])
    idxs = [0, 2]
    selected_data = get_data_from_indices(data, idxs)
    assert_equal(selected_data, [1, 3])


def test_get_data_from_indices_pandas_str_index():
    data = pd.Series([1, 2, 3, 4], index=["a", "b", "c", "d"])
    idxs = [0, 2]
    selected_data = get_data_from_indices(data, idxs)
    assert_equal(selected_data, [1, 3])


@pytest.mark.parametrize(
    ("version", "expected"),
    [
        ("2025.09.3", (2025, 9, 3)),
        ("2025.03.1pre", (2025, 3, 1)),
        ("2025.09.1b1", (2025, 9, 1)),
    ],
)
def test_get_rdkit_version(monkeypatch, version, expected):
    monkeypatch.setattr(functions.rdBase, "rdkitVersion", version)
    assert_equal(functions._get_rdkit_version(), expected)


def test_get_rdkit_version_invalid(monkeypatch):
    monkeypatch.setattr(functions.rdBase, "rdkitVersion", "unknown")
    with pytest.raises(RuntimeError, match="Cannot parse RDKit version"):
        functions._get_rdkit_version()
