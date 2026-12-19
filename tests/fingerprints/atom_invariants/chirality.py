"""
Chirality on enantiomers of ibuprofen: the same vectors without chirality,
different vectors with it.
"""

import numpy as np
import pytest
from numpy.testing import assert_equal
from rdkit.Chem import FindMolChiralCenters, MolToSmiles

from skfp.fingerprints import (
    AtomPairFingerprint,
    ECFPFingerprint,
    RDKitFingerprint,
    TopologicalTorsionFingerprint,
)
from tests.fingerprints.atom_invariants.utils import ECFP_COMPONENTS, parse_smiles

# Enantiomers of ibuprofen: mirror images, identical apart from the configuration of
# their only stereocenter. Dexibuprofen is (S)-ibuprofen, SMILES from PubChem
# (CID 39912). (R)-ibuprofen is the same SMILES with inverted stereocenter (PubChem
# CID 6926382 is its carboxylate anion, so it is not used directly).
S_IBUPROFEN = "C[C@@H](C1=CC=C(C=C1)CC(C)C)C(=O)O"


R_IBUPROFEN = "C[C@H](C1=CC=C(C=C1)CC(C)C)C(=O)O"


# (fingerprint class, parameters without chirality, parameters with chirality)
CHIRALITY_CASES = [
    # fingerprint-level chirality of Morgan algorithm
    (ECFPFingerprint, {}, {"include_chirality": True}),
    # chirality as an atom invariant component
    (
        ECFPFingerprint,
        {"atom_invariants": "ecfp_invariants"},
        {"atom_invariants": [*ECFP_COMPONENTS, "chirality"]},
    ),
    (AtomPairFingerprint, {}, {"include_chirality": True}),
    (TopologicalTorsionFingerprint, {}, {"include_chirality": True}),
    (
        RDKitFingerprint,
        {"atom_invariants": ["atomic_number", "aromatic"]},
        {"atom_invariants": ["atomic_number", "aromatic", "chirality"]},
    ),
]


def test_enantiomers_test_molecules():
    # make sure that test molecules are enantiomers of each other
    s_mol = parse_smiles(S_IBUPROFEN)
    r_mol = parse_smiles(R_IBUPROFEN)
    assert FindMolChiralCenters(s_mol, useLegacyImplementation=False) == [(1, "S")]
    assert FindMolChiralCenters(r_mol, useLegacyImplementation=False) == [(1, "R")]
    assert MolToSmiles(s_mol, isomericSmiles=False) == MolToSmiles(
        r_mol, isomericSmiles=False
    )
    assert MolToSmiles(s_mol) != MolToSmiles(r_mol)


@pytest.mark.parametrize(
    "fp_cls, params_off, params_on",
    CHIRALITY_CASES,
    ids=lambda x: x.__name__ if isinstance(x, type) else str(x),
)
def test_enantiomers_same_without_chirality(fp_cls, params_off, params_on):
    X = fp_cls(count=True, **params_off).transform([S_IBUPROFEN, R_IBUPROFEN])
    assert_equal(X[0], X[1])


@pytest.mark.parametrize(
    "fp_cls, params_off, params_on",
    CHIRALITY_CASES,
    ids=lambda x: x.__name__ if isinstance(x, type) else str(x),
)
def test_enantiomers_differ_with_chirality(fp_cls, params_off, params_on):
    X = fp_cls(count=True, **params_on).transform([S_IBUPROFEN, R_IBUPROFEN])
    assert not np.array_equal(X[0], X[1])
