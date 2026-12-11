import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.sparse import csr_array

from skfp.distances import (
    bulk_tanimoto_binary_distance,
    bulk_tanimoto_binary_similarity,
    bulk_tanimoto_count_distance,
    bulk_tanimoto_count_similarity,
    isim_tanimoto_median,
    isim_tanimoto_std,
    tanimoto_binary_distance,
    tanimoto_binary_similarity,
    tanimoto_count_distance,
    tanimoto_count_similarity,
)
from tests.distances.utils import (
    run_test_bulk_similarity_and_distance,
    run_test_bulk_similarity_and_distance_two_arrays,
    run_test_similarity_and_distance,
)


def _get_binary_values() -> list[tuple[list[int], list[int], float, float]]:
    # vec_a, vec_b, similarity, distance
    return [
        ([1, 0, 0], [0, 1, 1], 0.0, 1.0),
        ([1, 0, 0], [0, 0, 0], 0.0, 1.0),
        ([0, 0, 0], [0, 0, 0], 1.0, 0.0),
        ([1, 0, 0], [1, 0, 0], 1.0, 0.0),
        ([1, 1, 1], [1, 1, 1], 1.0, 0.0),
        ([1, 0, 0, 0], [1, 1, 1, 1], 0.25, 0.75),
        ([1, 1, 1, 0], [1, 1, 1, 1], 0.75, 0.25),
    ]


def _get_count_values() -> list[tuple[list[int], list[int], float, float]]:
    # vec_a, vec_b, similarity, distance
    return [
        ([1, 0, 0], [0, 2, 3], 0.0, 1.0),
        ([1, 0, 0], [0, 0, 0], 0.0, 1.0),
        ([0, 0, 0], [0, 0, 0], 1.0, 0.0),
        ([1, 0, 0], [1, 0, 0], 1.0, 0.0),
        ([4, 0, 0], [4, 0, 0], 1.0, 0.0),
        ([1, 1, 1], [1, 1, 1], 1.0, 0.0),
        ([3, 2, 1], [3, 2, 1], 1.0, 0.0),
        ([3, 0, 0, 0], [1, 1, 1, 1], 0.3, 0.7),
        ([1, 3, 4, 0], [2, 3, 4, 2], 0.84375, 0.15625),
    ]


@pytest.mark.parametrize("vec_a, vec_b, similarity, distance", _get_binary_values())
def test_tanimoto_binary(vec_a, vec_b, similarity, distance):
    run_test_similarity_and_distance(
        tanimoto_binary_similarity,
        tanimoto_binary_distance,
        vec_a,
        vec_b,
        similarity,
        distance,
    )


@pytest.mark.parametrize("vec_a, vec_b, similarity, distance", _get_count_values())
def test_tanimoto_count(vec_a, vec_b, similarity, distance):
    run_test_similarity_and_distance(
        tanimoto_count_similarity,
        tanimoto_count_distance,
        vec_a,
        vec_b,
        similarity,
        distance,
    )


def test_bulk_tanimoto_binary(mols_list):
    run_test_bulk_similarity_and_distance(
        mols_list,
        tanimoto_binary_similarity,
        tanimoto_binary_distance,
        bulk_tanimoto_binary_similarity,
        bulk_tanimoto_binary_distance,
    )


def test_bulk_tanimoto_count(mols_list):
    run_test_bulk_similarity_and_distance(
        mols_list,
        tanimoto_count_similarity,
        tanimoto_count_distance,
        bulk_tanimoto_count_similarity,
        bulk_tanimoto_count_distance,
        count=True,
    )


def test_bulk_tanimoto_second_array_binary(mols_list):
    run_test_bulk_similarity_and_distance_two_arrays(
        mols_list,
        tanimoto_binary_similarity,
        tanimoto_binary_distance,
        bulk_tanimoto_binary_similarity,
        bulk_tanimoto_binary_distance,
    )


def test_bulk_tanimoto_second_array_count(mols_list):
    run_test_bulk_similarity_and_distance_two_arrays(
        mols_list,
        tanimoto_count_similarity,
        tanimoto_count_distance,
        bulk_tanimoto_count_similarity,
        bulk_tanimoto_count_distance,
        count=True,
    )


@pytest.mark.parametrize(
    "X, expected",
    [
        ([[1, 0], [1, 0]], 1.0),
        ([[0, 0], [0, 0]], 1.0),
        ([[1, 0], [0, 1]], 0.0),
        ([[1, 0], [1, 1], [0, 1]], 1 / 3),
    ],
)
def test_isim_tanimoto_median(X, expected):
    assert_allclose(isim_tanimoto_median(X), expected)
    assert_allclose(isim_tanimoto_median(np.array(X)), expected)
    assert_allclose(isim_tanimoto_median(csr_array(X)), expected)


@pytest.mark.parametrize(
    "X",
    [
        [[1, 0], [1, 0]],
        [[0, 0], [0, 0]],
        [[1, 0], [0, 1]],
        [[1, 0], [1, 1], [0, 1]],
    ],
)
def test_isim_tanimoto_std(X):
    sims = bulk_tanimoto_binary_similarity(X)
    expected = np.std(sims[np.triu_indices(len(sims), k=1)])

    assert_allclose(isim_tanimoto_std(X), expected)
    assert_allclose(isim_tanimoto_std(np.array(X)), expected)
    assert_allclose(isim_tanimoto_std(csr_array(X)), expected)


def test_isim_tanimoto_std_sampling():
    X = np.array(
        [
            [1, 0],
            [1, 1],
            [0, 1],
            [0, 0],
            [1, 0],
            [1, 1],
        ]
    )

    expected = np.std([0.5, 0.5, 0.0])

    assert_allclose(isim_tanimoto_std(X, sample_size=3), expected)
    assert_allclose(isim_tanimoto_std(csr_array(X), sample_size=3), expected)


def test_isim_tanimoto_median_uint8():
    X = np.ones((300, 256), dtype=np.uint8)

    assert_allclose(isim_tanimoto_median(X), 1.0)
    assert_allclose(isim_tanimoto_median(csr_array(X)), 1.0)


@pytest.mark.parametrize(
    "X",
    [
        [[1, 0]],
        [[1, 2], [0, 1]],
        [[1, -1], [0, 1]],
        [1, 0, 1],
    ],
)
def test_isim_tanimoto_invalid_input(X):
    with pytest.raises(ValueError):
        isim_tanimoto_median(X)

    with pytest.raises(ValueError):
        isim_tanimoto_std(X)


def test_isim_tanimoto_std_full_dataset():
    X = np.array([[1, 0]] * 25 + [[0, 1]] * 26)

    sims = bulk_tanimoto_binary_similarity(X)
    expected = np.std(sims[np.triu_indices(len(sims), k=1)])

    assert_allclose(isim_tanimoto_std(X), expected)
    assert_allclose(isim_tanimoto_std(X, sample_size=None), expected)
