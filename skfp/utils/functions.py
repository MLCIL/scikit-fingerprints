import re
from collections.abc import Sequence
from importlib.metadata import version

import numpy as np
import pandas as pd
from rdkit import rdBase
from rdkit.DataStructs import ConvertToNumpyArray, ExplicitBitVect, SparseBitVect
from scipy.sparse import csr_array


def get_data_from_indices(data: Sequence, indices: Sequence[int]) -> list:
    """
    Retrieve elements from ``data`` at specified ``indices``. Works not only
    for Python lists but also for e.g. NumPy arrays and Pandas DataFrames and
    Series.

    Parameters
    ----------
    data : sequence
        Data to select elements from.

    indices : sequence of int
        Positional indices of elements to retrieve.

    Returns
    -------
    elements : list
        Elements of ``data`` at given ``indices``, in the same order.
    """
    if isinstance(data, (pd.Series, pd.DataFrame)):
        return [data.iloc[idx] for idx in indices]
    else:
        return [data[idx] for idx in indices]


def bit_vectors_to_array(
    X: Sequence[ExplicitBitVect | SparseBitVect], sparse: bool = False
) -> np.ndarray | csr_array:
    """
    Convert RDKit bit vectors to ``uint8`` array.

    Creates NumPy dense array or SciPy sparse array. Passing bit vectors directly
    to ``np.array()`` or ``csr_array()`` results in a segmentation fault for some
    combinations of RDKit and NumPy versions.

    Parameters
    ----------
    X : sequence of ExplicitBitVect or SparseBitVect
        Non-empty sequence of RDKit bit vectors, all of the same type and length.

    sparse : bool, default=False
        Whether to return SciPy sparse CSR array instead of dense NumPy array.

    Returns
    -------
    X : {ndarray, sparse array} of shape (n_samples, n_bits)
        Array with ``uint8`` dtype, with one row per bit vector.
    """
    arr = np.zeros((len(X), X[0].GetNumBits()), dtype=np.uint8)
    if isinstance(X[0], SparseBitVect):
        # not supported by ConvertToNumpyArray
        for idx, x in enumerate(X):
            arr[idx, list(x.GetOnBits())] = 1
    else:
        for idx, x in enumerate(X):
            ConvertToNumpyArray(x, arr[idx])

    return csr_array(arr) if sparse else arr


def _get_sklearn_version() -> tuple[int, int]:
    sklearn_ver = version("scikit-learn")  # e.g. "1.6.0"
    major, minor = sklearn_ver.split(".")[:2]
    return int(major), int(minor)


def _get_rdkit_version() -> tuple[int, int, int]:
    rdkit_ver = rdBase.rdkitVersion  # e.g. "2025.09.3"
    # keep only numbers and dots, ignoring suffixes like "2025.03.1pre"
    match = re.match(r"(\d+)\.(\d+)\.(\d+)", rdkit_ver)
    if match is None:
        raise RuntimeError(f"Cannot parse RDKit version: {rdkit_ver}")
    major, minor, patch = match.groups()
    return int(major), int(minor), int(patch)
