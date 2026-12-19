"""
Per-atom values of atom invariant components, compared with RDKit.
"""

from collections import Counter

import pytest
from rdkit.Chem import GetPeriodicTable, MolToSmiles
from rdkit.Chem.AtomPairs import Utils as AtomPairUtils
from rdkit.Chem.rdMolDescriptors import GetFeatureInvariants

from skfp.fingerprints._atom_invariants import (
    create_atom_invariants_function,
)
from tests.fingerprints.atom_invariants.utils import (
    ALL_TEST_SMILES,
    ATOM_PAIR_PRESET_COMPONENTS,
    ECFP_COMPONENTS,
    PHARMACOPHORIC_COMPONENTS,
    compute_atom_invariants,
    parse_smiles,
    rdkit_morgan_atom_invariants,
)


@pytest.mark.parametrize("smiles", ALL_TEST_SMILES)
def test_atom_pair_code_matches_rdkit(smiles):
    mol = parse_smiles(smiles)
    expected = [AtomPairUtils.GetAtomCode(atom) for atom in mol.GetAtoms()]
    assert compute_atom_invariants(ATOM_PAIR_PRESET_COMPONENTS, smiles) == expected


@pytest.mark.parametrize("smiles", ALL_TEST_SMILES)
def test_atom_pair_code_with_chirality_matches_rdkit(smiles):
    mol = parse_smiles(smiles)
    expected = [
        AtomPairUtils.GetAtomCode(atom, includeChirality=True)
        for atom in mol.GetAtoms()
    ]
    assert (
        compute_atom_invariants([*ATOM_PAIR_PRESET_COMPONENTS, "chirality"], smiles)
        == expected
    )


@pytest.mark.parametrize("smiles", ALL_TEST_SMILES)
def test_atom_pair_fields_are_masked_full_code(smiles):
    # each field alone is equal to the bits of that field in the full code
    fields = {
        "neighbor_count": (0, 0b111),
        "pi_electrons": (3, 0b11),
        "atom_type": (5, 0b1111),
    }
    mol = parse_smiles(smiles)
    full = [AtomPairUtils.GetAtomCode(atom) for atom in mol.GetAtoms()]
    for name, (shift, mask) in fields.items():
        expected = [code & (mask << shift) for code in full]
        assert compute_atom_invariants([name], smiles) == expected, name


def test_neighbor_count_wraps_like_rdkit():
    # RDKit takes degree modulo 7, not 8, so degree 7 gives 0 and degree 8 gives 1
    for degree, expected in [(6, 6), (7, 0), (8, 1)]:
        smiles = "C[Zr]" + "(C)" * (degree - 2) + "C"
        zirconium_inv = compute_atom_invariants(["neighbor_count"], smiles)[1]
        assert zirconium_inv == expected


@pytest.mark.parametrize(
    "smiles", ["[*]", "[Li+]", "[Ne]", "[Fe+2]", "[Bi]", "[U]", "[Xe]"]
)
def test_elements_outside_atom_type_table_share_last_index(smiles):
    code = AtomPairUtils.GetAtomCode(parse_smiles(smiles).GetAtomWithIdx(0))
    assert code >> 5 == 15
    assert compute_atom_invariants(["atom_type"], smiles) == [15 << 5]


def test_atom_type_table_matches_rdkit():
    table = (5, 6, 7, 8, 9, 14, 15, 16, 17, 33, 34, 35, 51, 52, 53)
    for expected_idx, atomic_num in enumerate(table):
        symbol = GetPeriodicTable().GetElementSymbol(atomic_num)
        atom = parse_smiles(f"[{symbol}]").GetAtomWithIdx(0)
        assert AtomPairUtils.GetAtomCode(atom) >> 5 == expected_idx
        assert compute_atom_invariants(["atom_type"], f"[{symbol}]") == [
            expected_idx << 5
        ]


def test_chirality_does_not_depend_on_atom_order():
    # chiral tags depend on atom order in SMILES, but CIP labels do not
    smiles_1 = "C[C@H](N)C(=O)O"
    smiles_2 = "N[C@@H](C)C(=O)O"
    assert MolToSmiles(parse_smiles(smiles_1)) == MolToSmiles(parse_smiles(smiles_2))
    assert parse_smiles(smiles_1).GetAtomWithIdx(1).GetChiralTag() != (
        parse_smiles(smiles_2).GetAtomWithIdx(1).GetChiralTag()
    )

    inv_1 = compute_atom_invariants(["chirality"], smiles_1)[1]
    inv_2 = compute_atom_invariants(["chirality"], smiles_2)[1]
    assert inv_1 == inv_2 != 0

    enantiomer = compute_atom_invariants(["chirality"], "C[C@@H](N)C(=O)O")[1]
    assert enantiomer not in {0, inv_1}


@pytest.mark.parametrize("smiles", ALL_TEST_SMILES)
def test_pharmacophoric_matches_rdkit(smiles):
    mol = parse_smiles(smiles)
    assert compute_atom_invariants(PHARMACOPHORIC_COMPONENTS, smiles) == list(
        GetFeatureInvariants(mol)
    )


@pytest.mark.parametrize("bit, name", list(enumerate(PHARMACOPHORIC_COMPONENTS)))
def test_single_pharmacophoric_feature_is_one_bit(bit, name):
    for smiles in ALL_TEST_SMILES:
        expected = [
            inv & (1 << bit) for inv in GetFeatureInvariants(parse_smiles(smiles))
        ]
        assert compute_atom_invariants([name], smiles) == expected


@pytest.mark.parametrize("smiles", ALL_TEST_SMILES)
@pytest.mark.parametrize("include_ring_membership", [False, True])
def test_ecfp_matches_rdkit(smiles, include_ring_membership):
    components = [
        c for c in ECFP_COMPONENTS if include_ring_membership or c != "ring_membership"
    ]
    invariants = compute_atom_invariants(components, smiles)
    expected = rdkit_morgan_atom_invariants(
        parse_smiles(smiles), include_ring_membership
    )
    assert Counter(invariants) == expected


def test_mass_difference_truncates_toward_zero():
    # deuterium changes the invariant, but carbon-13 does not, since
    # int(13.003 - 12.011) == 0, same as for carbon-12
    hydrogen = compute_atom_invariants(["mass_difference"], "[H][H]")
    deuterium = compute_atom_invariants(["mass_difference"], "[2H][2H]")
    assert hydrogen != deuterium

    carbon_12 = compute_atom_invariants(["mass_difference"], "C")
    carbon_13 = compute_atom_invariants(["mass_difference"], "[13CH4]")
    assert carbon_12 == carbon_13


def test_empty_components_give_zero_invariants():
    assert compute_atom_invariants([], "CC(=O)Oc1ccccc1C(=O)O") == [0] * 13


def test_unknown_component_raises_error():
    with pytest.raises(ValueError, match="Unknown atom invariant components"):
        create_atom_invariants_function(["atomic_number", "unknown"])
