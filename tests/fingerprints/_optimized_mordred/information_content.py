import json
from pathlib import Path

import numpy as np
import pytest
from numpy.testing import assert_allclose
from rdkit.Chem import (
    Mol,
    MolFromSmiles,
    MolToRandomSmilesVect,
    RenumberAtoms,
    SmilesParserParams,
)
from rdkit.Chem.rdchem import Bond

from skfp.fingerprints._optimized_mordred.descriptors.information_content import (
    FEATURE_NAMES,
    calc,
)
from skfp.fingerprints._optimized_mordred.utils.atomic_properties import (
    AtomicProperties,
)
from skfp.fingerprints._optimized_mordred.utils.mol_preprocess import (
    bonds_apply_func,
    preprocess_mol,
)

"""
This code has been adapted from the BSD-licensed mordred-community library.
https://github.com/JacksonBurns/mordred-community

Reference values are stored at ./references/information_content.json as
expected[molecule][descriptor], and cover only the orders and molecules Mordred's own
test suite does not skip. They are rounded to three decimals.

See skfp/fingerprints/data/mordred-community_bsd_license.txt for the license text.
"""

with open(Path(__file__).parent / "references" / "information_content.json") as f:
    _REFERENCE = json.load(f)

_MOLECULES = list(_REFERENCE["expected"])
_FEATURE_NAMES = _REFERENCE["feature_names"]


@pytest.fixture(scope="module")
def computed_values(mordred_test_mols):
    computed = {}
    for name in _MOLECULES:
        mol_hydrogens = preprocess_mol(mordred_test_mols[name], explicit_hydrogens=True)
        mol_kekulized_hydrogens = preprocess_mol(
            mol_hydrogens, kekulize=True, sanitize=False
        )
        kekulized_bond_types_hydrogens = bonds_apply_func(
            Bond.GetBondType, mol_kekulized_hydrogens, np.intp
        )

        values = calc(AtomicProperties(mol_hydrogens), kekulized_bond_types_hydrogens)
        computed[name] = dict(zip(FEATURE_NAMES, values, strict=True))
    return computed


@pytest.mark.parametrize("molecule", _MOLECULES)
@pytest.mark.parametrize("feature_name", _FEATURE_NAMES)
def test_information_content_reference_values(feature_name, molecule, computed_values):
    if feature_name not in _REFERENCE["expected"][molecule]:
        pytest.skip("mordred skips this order for this molecule")

    expected = _REFERENCE["expected"][molecule][feature_name]
    actual = computed_values[molecule][feature_name]
    atol = 0.05 if feature_name.startswith("modified information content") else 1e-3
    assert_allclose(actual, expected, rtol=0, atol=atol, equal_nan=True)


def test_feature_names():
    assert set(_FEATURE_NAMES).issubset(set(FEATURE_NAMES))


def _calc(mol: Mol) -> dict[str, float]:
    mol_hydrogens = preprocess_mol(mol, explicit_hydrogens=True)
    kekulized_bond_types_hydrogens = bonds_apply_func(
        Bond.GetBondType,
        preprocess_mol(mol_hydrogens, kekulize=True, sanitize=False),
        np.intp,
    )
    values = calc(AtomicProperties(mol_hydrogens), kekulized_bond_types_hydrogens)
    return dict(zip(FEATURE_NAMES, values, strict=True))


def _modified_information_content(mol: Mol) -> list[float]:
    values = _calc(mol)
    return [values[f"modified information content order {o}"] for o in range(6)]


def _parse_keeping_hydrogens(smiles: str) -> Mol:
    params = SmilesParserParams()
    params.removeHs = False
    return MolFromSmiles(smiles, params)


# isotope labels, including classes that mix isotopes of one element and classes of
# a single isotope
_ISOTOPE_SMILES = [
    "[2H]c1ccccc1C",
    "[2H]C([2H])([2H])O",
    "[2H]C([2H])CCO",
    "[2H]c1c([2H])c([2H])c([2H])c([2H])c1[2H]",
    "[2H]Oc1ccccc1",
    "[13CH3]c1ccccc1",
]

# MIC0-MIC5 of these molecules, computed by mordredcommunity 2.1.0
_ISOTOPE_MIC = [
    [6.650588, 13.603065, 19.091894, 23.621979, 23.941507, 23.941507],
    [12.460561, 13.508791, 13.508791, 13.508791, 13.508791, 13.508791],
    [11.178246, 16.302768, 17.218082, 17.218082, 17.218082, 17.218082],
    [7.012551, 7.012551, 7.012551, 7.012551, 7.012551, 7.012551],
    [11.256748, 15.448969, 21.782233, 26.706890, 27.075577, 27.075577],
    [6.650588, 13.861533, 19.350362, 23.618398, 23.937927, 23.937927],
]


@pytest.mark.parametrize(
    ("smiles", "expected"), list(zip(_ISOTOPE_SMILES, _ISOTOPE_MIC, strict=True))
)
def test_modified_information_content_of_isotopes_matches_mordred(smiles, expected):
    # Mordred weighs a class by the mass of its last atom, which for these inputs
    # agrees with the atomic mass of the class's atoms, or, for a class mixing
    # isotopes, with the atomic weight of their element
    actual = _modified_information_content(MolFromSmiles(smiles))
    assert_allclose(actual, expected, rtol=1e-6)


@pytest.mark.parametrize(
    "mol",
    [
        *(MolFromSmiles(smiles) for smiles in _ISOTOPE_SMILES),
        # Mordred's values for this one change with the order of its atoms
        _parse_keeping_hydrogens("[H]C([H])([H])C([2H])=O"),
    ],
)
def test_modified_information_content_does_not_depend_on_atom_order(mol):
    reversed_mol = RenumberAtoms(mol, list(range(mol.GetNumAtoms()))[::-1])

    assert_allclose(
        _modified_information_content(reversed_mol),
        _modified_information_content(mol),
        rtol=1e-6,
    )


@pytest.mark.parametrize("smiles", ["BrC1CCCC1", "CC1CC1", "C1CC2CCC1C2"])
def test_information_content_does_not_depend_on_bond_order(smiles):
    # in an odd ring two bonded atoms can lie equally far from the root, see
    # https://github.com/JacksonBurns/mordred-community/issues/28
    mol = MolFromSmiles(smiles)
    expected = list(_calc(mol).values())

    for random_smiles in MolToRandomSmilesVect(mol, 25, randomSeed=0):
        actual = list(_calc(MolFromSmiles(random_smiles)).values())
        assert_allclose(actual, expected, rtol=1e-6, err_msg=random_smiles)
