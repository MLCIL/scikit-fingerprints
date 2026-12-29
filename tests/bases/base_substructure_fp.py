import numpy as np
import pytest
from numpy.testing import assert_equal
from scipy.sparse import csr_array
from sklearn.base import clone
from sklearn.utils._param_validation import InvalidParameterError

from skfp.bases.base_substructure_fp import BaseSubstructureFingerprint


@pytest.fixture
def substructure_smiles_list() -> list[str]:
    return [
        "CCOC",
        "CCOCCO",
        "CC(=O)O",
        "CC(=O)OC=O",
        "CCCCCC",
    ]


@pytest.fixture
def patterns_smarts_list() -> list[str]:
    return [
        "[#6]-[#6]-[#8]",
        "[#6]-[#6]-[#8]",
        "[#6]=[#8]",
        "[#6]=[#8]",
        "[#6]-[#6]-[#6]",
        "[#6]1:[#6]:[#6]:[#6]:[#6]:[#6]:1",
    ]


def test_substructure_count_fingerprint(
    patterns_smarts_list: list[str], substructure_smiles_list: list[str]
):
    fp = BaseSubstructureFingerprint(patterns_smarts_list, count=True)
    X_count = fp.transform(substructure_smiles_list)

    assert isinstance(X_count, np.ndarray)
    assert X_count.dtype == np.uint32
    expected_count = np.array(
        [
            [1, 1, 0, 0, 0, 0],
            [3, 3, 0, 0, 0, 0],
            [1, 1, 1, 1, 0, 0],
            [1, 1, 2, 2, 0, 0],
            [0, 0, 0, 0, 4, 0],
        ]
    )
    assert_equal(X_count, expected_count)


def test_substructure_bit_fingerprint(
    patterns_smarts_list: list[str], substructure_smiles_list: list[str]
):
    fp = BaseSubstructureFingerprint(patterns_smarts_list, count=False)
    X_bit = fp.transform(substructure_smiles_list)

    assert isinstance(X_bit, np.ndarray)
    assert X_bit.dtype == np.uint8
    expected_bit = np.array(
        [
            [1, 1, 0, 0, 0, 0],
            [1, 1, 0, 0, 0, 0],
            [1, 1, 1, 1, 0, 0],
            [1, 1, 1, 1, 0, 0],
            [0, 0, 0, 0, 1, 0],
        ]
    )
    assert_equal(X_bit, expected_bit)


def test_substructure_sparse_count_fingerprint(
    patterns_smarts_list: list[str], substructure_smiles_list: list[str]
):
    fp = BaseSubstructureFingerprint(patterns_smarts_list, count=True, sparse=True)
    X_count = fp.transform(substructure_smiles_list)

    assert isinstance(X_count, csr_array)
    assert X_count.dtype == np.uint32
    expected_count = csr_array(
        [
            [1, 1, 0, 0, 0, 0],
            [3, 3, 0, 0, 0, 0],
            [1, 1, 1, 1, 0, 0],
            [1, 1, 2, 2, 0, 0],
            [0, 0, 0, 0, 4, 0],
        ]
    )
    assert_equal(X_count.data, expected_count.data)


def test_substructure_sparse_bit_fingerprint(
    patterns_smarts_list: list[str], substructure_smiles_list: list[str]
):
    fp = BaseSubstructureFingerprint(patterns_smarts_list, count=False, sparse=True)
    X_bit = fp.transform(substructure_smiles_list)
    assert isinstance(X_bit, csr_array)
    assert X_bit.dtype == np.uint8
    expected_bit = csr_array(
        [
            [1, 1, 0, 0, 0, 0],
            [1, 1, 0, 0, 0, 0],
            [1, 1, 1, 1, 0, 0],
            [1, 1, 1, 1, 0, 0],
            [0, 0, 0, 0, 1, 0],
        ]
    )
    assert_equal(X_bit.data, expected_bit.data)


def test_parameter_constraints_enabled(
    patterns_smarts_list: list[str], substructure_smiles_list: list[str]
):
    fp = BaseSubstructureFingerprint(patterns_smarts_list, count=42)  # type: ignore

    with pytest.raises(InvalidParameterError) as error:
        fp.transform(substructure_smiles_list)

    assert str(error.value).startswith(
        "The 'count' parameter of BaseSubstructureFingerprint must be an instance of 'bool'"
    )


def test_non_smarts_pattern(substructure_smiles_list: list[str]):
    invalid_patterns = [1, True, "abc"]
    with pytest.raises(InvalidParameterError) as error:
        fp = BaseSubstructureFingerprint(invalid_patterns)  # type: ignore
        fp.transform(substructure_smiles_list)

    assert str(error.value).startswith(
        "The 'patterns' parameter must be a sequence of SMARTS patterns."
    )


def test_invalid_mol_pattern(substructure_smiles_list: list[str]):
    invalid_patterns = ["X"]
    with pytest.raises(InvalidParameterError) as error:
        fp = BaseSubstructureFingerprint(invalid_patterns)  # type: ignore
        fp.transform(substructure_smiles_list)

    assert str(error.value).startswith("Got invalid SMARTS pattern")


def test_empty_patterns_list(substructure_smiles_list: list[str]):
    empty_patterns = []  # type: ignore
    with pytest.raises(InvalidParameterError) as error:
        fp = BaseSubstructureFingerprint(empty_patterns)  # type: ignore
        fp.transform(substructure_smiles_list)

    assert str(error.value).startswith(
        "The 'patterns' parameter must be a non-empty list."
    )


def test_substructure_clone_and_set_params(
    patterns_smarts_list: list[str], substructure_smiles_list: list[str]
):
    fp = BaseSubstructureFingerprint(patterns_smarts_list)
    X = fp.transform(substructure_smiles_list)

    # constructor must keep parameters unchanged, otherwise cloning does not work
    assert fp.patterns is patterns_smarts_list
    assert_equal(clone(fp).transform(substructure_smiles_list), X)

    fp.set_params(patterns=patterns_smarts_list[:2])
    assert_equal(fp.n_features_out, 2)
    assert_equal(fp.transform(substructure_smiles_list), X[:, :2])


def test_substructure_patterns_setter(
    patterns_smarts_list: list[str], substructure_smiles_list: list[str]
):
    fp = BaseSubstructureFingerprint(patterns_smarts_list)
    X = fp.transform(substructure_smiles_list)

    # direct assignment must behave the same as set_params()
    fp.patterns = patterns_smarts_list[:2]
    assert_equal(fp.n_features_out, 2)
    assert_equal(fp.transform(substructure_smiles_list), X[:, :2])

    # invalid patterns are rejected and leave the fingerprint unchanged
    with pytest.raises(InvalidParameterError, match="Got invalid SMARTS pattern"):
        fp.patterns = ["X"]

    assert fp.patterns == patterns_smarts_list[:2]
    assert_equal(fp.transform(substructure_smiles_list), X[:, :2])
