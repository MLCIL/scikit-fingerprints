import json
from pathlib import Path

import pytest
from numpy.testing import assert_allclose
from rdkit.Chem import GetMolFrags, MolFromSmiles

from skfp.fingerprints._optimized_mordred.descriptors.detour_matrix import (
    FEATURE_NAMES,
    _are_ring_systems_complete,
    _get_ring_systems,
    _walk_every_path,
    calc,
)
from skfp.fingerprints._optimized_mordred.descriptors.ring_count import RingSets
from skfp.fingerprints._optimized_mordred.utils.atomic_properties import (
    AtomicProperties,
)
from skfp.fingerprints._optimized_mordred.utils.graph_matrix import DistanceMatrix
from skfp.fingerprints._optimized_mordred.utils.mol_preprocess import preprocess_mol

"""
This code has been adapted from the BSD-licensed mordred-community library.
https://github.com/JacksonBurns/mordred-community

Reference values generated from PaDEL-Descriptor and stored at
./references/detour_matrix.json as expected[molecule][descriptor].

See skfp/fingerprints/data/mordred-community_bsd_license.txt for the license text.
"""

with open(Path(__file__).parent / "references" / "detour_matrix.json") as f:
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
    if feature_name == "detour matrix LogEE":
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
        props = AtomicProperties(mol_regular)
        values = calc(
            props,
            DistanceMatrix.from_mol(mol_regular),
            RingSets(mol_regular, props),
            n_frags,
        )
        computed[name] = dict(zip(FEATURE_NAMES, values, strict=True))
    return computed


@pytest.mark.parametrize(
    "molecule, feature_name",
    [_param(molecule, feature_name) for molecule, feature_name in _PARAMS],
)
def test_detour_matrix_reference_values(feature_name, molecule, computed_values):
    expected = _REFERENCE[molecule][feature_name]
    actual = computed_values[molecule][feature_name]
    assert_allclose(actual, expected, atol=1e-5, equal_nan=True)


def test_detour_index_cage_with_incomplete_ring_systems():
    # a cage whose rings, listed as RDKit 2026.03 perceives them, miss some of its
    # cycles, so the detour matrix has to fall back to the bridgeless components;
    # expected value from a brute force over all simple paths (the rings alone would
    # give 185)
    mol = preprocess_mol(MolFromSmiles("C1C2C34C1C21CC12C3C42"))
    props = AtomicProperties(mol)
    rings = RingSets(mol, props)
    rings.simple_ring_atom_sets = [
        {4, 5, 6},
        {2, 7, 8},
        {6, 7, 8},
        {0, 1, 2, 3},
        {0, 1, 3, 4},
        {1, 2, 3, 4},
    ]
    ring_systems = _get_ring_systems(rings.simple_ring_atom_sets)
    assert not _are_ring_systems_complete(props, ring_systems)

    values = calc(props, DistanceMatrix.from_mol(mol), rings, n_frags=1)
    detour_index = values[FEATURE_NAMES.index("DetourIndex")]
    assert_allclose(detour_index, 270)


def test_longest_paths_of_a_ring_longer_than_the_recursion_limit():
    # paths through a low-rank ring system can run deeper than the recursion limit;
    # around a ring, the longer way to atom k is max(k, n - k)
    n = 3000
    neighbors = [[(atom - 1) % n, (atom + 1) % n] for atom in range(n)]

    longest = _walk_every_path(0, neighbors, deadline=float("inf"))

    assert longest == [0] + [max(k, n - k) for k in range(1, n)]
