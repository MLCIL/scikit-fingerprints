import json
from pathlib import Path

import pytest
from numpy.testing import assert_allclose
from rdkit.Chem import GetMolFrags

from skfp.fingerprints._optimized_mordred.descriptors.distance_matrix import (
    FEATURE_NAMES,
    calc,
)
from skfp.fingerprints._optimized_mordred.utils.atomic_properties import (
    AtomicProperties,
)
from skfp.fingerprints._optimized_mordred.utils.graph_matrix import DistanceMatrix
from skfp.fingerprints._optimized_mordred.utils.mol_preprocess import preprocess_mol

"""
This code has been adapted from the BSD-licensed mordred-community library.
https://github.com/JacksonBurns/mordred-community

Reference values generated from PaDEL-Descriptor and stored at
./references/distance_matrix.json as expected[molecule][descriptor].

See skfp/fingerprints/data/mordred-community_bsd_license.txt for the license text.
"""

with open(Path(__file__).parent / "references" / "distance_matrix.json") as f:
    _REFERENCE = json.load(f)

_PARAMS = [
    (molecule, feature_name)
    for molecule, features in _REFERENCE.items()
    for feature_name in features
]


def _param(molecule, feature_name):
    # LogEE intentionally diverges from the PaDEL reference, whose LogEE (like
    # mordred-community's) adds a spurious exp(-a) term and computes
    # log(1 + sum(exp(lambda_i))) instead of the documented
    # log(sum(exp(lambda_i))). The divergence is log(1 + 1/EE), so large-EE
    # molecules still match within tolerance and xpass; hence strict=False.
    # See https://github.com/JacksonBurns/mordred-community/issues/24.
    if feature_name == "distance matrix LogEE":
        return pytest.param(
            molecule,
            feature_name,
            marks=pytest.mark.xfail(
                reason="LogEE fixed in skfp, PaDEL reference is buggy "
                "(https://github.com/JacksonBurns/mordred-community/issues/24)",
                strict=False,
            ),
        )
    return pytest.param(molecule, feature_name)


@pytest.fixture(scope="module")
def computed_values(mordred_test_mols):
    computed = {}
    for name in _REFERENCE:
        mol = mordred_test_mols[name]
        n_frags = len(GetMolFrags(mol))
        mol_regular = preprocess_mol(mol)
        distance_matrix_regular = DistanceMatrix.from_mol(mol_regular)
        values = calc(AtomicProperties(mol_regular), n_frags, distance_matrix_regular)
        computed[name] = dict(zip(FEATURE_NAMES, values, strict=True))
    return computed


@pytest.mark.parametrize(
    "molecule, feature_name",
    [_param(molecule, feature_name) for molecule, feature_name in _PARAMS],
)
def test_distance_matrix_reference_values(feature_name, molecule, computed_values):
    expected = _REFERENCE[molecule][feature_name]
    actual = computed_values[molecule][feature_name]
    assert_allclose(actual, expected, atol=1e-3, equal_nan=True)
