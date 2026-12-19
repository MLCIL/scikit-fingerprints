"""
Combinations of atom invariant components from different families, and
``hash_combine``.
"""

import itertools
from collections import Counter

import pytest
from rdkit.Chem import GetPeriodicTable, MolToSmiles

from skfp.fingerprints._atom_invariants import (
    create_atom_invariants_function,
    hash_combine,
)
from tests.fingerprints.atom_invariants.utils import (
    ALL_16_ATOM_INVARIANT_COMPONENTS,
    ALL_TEST_SMILES,
    ATOM_PAIR_PRESET_COMPONENTS,
    ECFP_COMPONENTS,
    PHARMACOPHORIC_COMPONENTS,
    UINT32_MAX,
    compute_atom_invariants,
    parse_smiles,
    rdkit_morgan_atom_invariants,
)

# all single components and pairs, each family, and everything together
COMPONENT_COMBINATIONS = [
    *([c] for c in ALL_16_ATOM_INVARIANT_COMPONENTS),
    *(
        list(pair)
        for pair in itertools.combinations(ALL_16_ATOM_INVARIANT_COMPONENTS, 2)
    ),
    [*ATOM_PAIR_PRESET_COMPONENTS, "chirality"],
    PHARMACOPHORIC_COMPONENTS,
    ECFP_COMPONENTS,
    ALL_16_ATOM_INVARIANT_COMPONENTS,
    [
        *ALL_16_ATOM_INVARIANT_COMPONENTS,
        "topological_torsion_correction",
    ],
]


def test_invariants_are_valid_uint32(all_test_mols):
    # RDKit rejects negative invariants and cannot represent values above 2**32 - 1
    for components in COMPONENT_COMBINATIONS:
        invariants_func = create_atom_invariants_function(components)
        for mol in all_test_mols:
            for value in invariants_func(mol):
                assert isinstance(value, int)
                assert 0 <= value <= UINT32_MAX, (components, MolToSmiles(mol))


def test_component_sets_give_distinct_invariants(all_test_mols):
    # identical invariants for different component sets would mean that bit fields
    # of different families overwrite each other
    sets_by_invariants: dict[tuple, list[str]] = {}
    for components in COMPONENT_COMBINATIONS[:-1]:
        invariants_func = create_atom_invariants_function(components)
        key = tuple(tuple(invariants_func(mol)) for mol in all_test_mols)
        assert key not in sets_by_invariants, (sets_by_invariants[key], components)
        sets_by_invariants[key] = components


def test_bit_packed_families_do_not_collide(all_test_mols):
    # atom pair and pharmacophoric families use separate bit fields, so atoms with
    # different features must get different invariants
    components = [*ATOM_PAIR_PRESET_COMPONENTS, "chirality", *PHARMACOPHORIC_COMPONENTS]
    invariants_func = create_atom_invariants_function(components)
    separate_funcs = [
        create_atom_invariants_function([*ATOM_PAIR_PRESET_COMPONENTS, "chirality"]),
        create_atom_invariants_function(PHARMACOPHORIC_COMPONENTS),
    ]

    features_by_invariant: dict[int, tuple] = {}
    for mol in all_test_mols:
        features = list(zip(*(func(mol) for func in separate_funcs), strict=True))
        for value, atom_features in zip(invariants_func(mol), features, strict=True):
            previous = features_by_invariant.setdefault(value, atom_features)
            assert previous == atom_features


def test_component_order_does_not_matter():
    smiles = "CC(=O)Oc1ccccc1C(=O)O"
    components = ["donor", "atomic_number", "atom_type", "ring_membership"]
    expected = compute_atom_invariants(components, smiles)
    for permutation in itertools.permutations(components):
        assert compute_atom_invariants(permutation, smiles) == expected


@pytest.mark.parametrize("smiles", ALL_TEST_SMILES)
def test_hash_combine_matches_rdkit(smiles):
    # RDKit Morgan atom invariant is a chain of hash_combine calls over atom
    # properties, in this order
    mol = parse_smiles(smiles)
    invariants = []
    for atom in mol.GetAtoms():
        mass_difference = int(
            atom.GetMass() - GetPeriodicTable().GetAtomicWeight(atom.GetAtomicNum())
        )
        values = [
            atom.GetAtomicNum(),
            atom.GetTotalDegree(),
            atom.GetTotalNumHs(includeNeighbors=True),
            atom.GetFormalCharge(),
            mass_difference,
        ]
        if atom.IsInRing():
            values.append(1)
        seed = 0
        for value in values:
            seed = hash_combine(seed, value)
        invariants.append(seed)

    expected = rdkit_morgan_atom_invariants(mol, include_ring_membership=True)
    assert Counter(invariants) == expected


def test_hash_combine_edge_cases():
    for value in [-1, -3, -128, UINT32_MAX]:
        assert 0 <= hash_combine(0, value) <= UINT32_MAX
