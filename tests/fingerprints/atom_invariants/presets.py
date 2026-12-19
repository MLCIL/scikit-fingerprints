"""
Every preset in every fingerprint, compared with RDKit fingerprint generators with
corresponding atom invariants configured manually.
"""

from collections.abc import Callable
from typing import Any

import numpy as np
import pytest
from numpy.testing import assert_equal
from rdkit.Chem import Mol
from rdkit.Chem.rdFingerprintGenerator import (
    GetAtomPairAtomInvGen,
    GetAtomPairGenerator,
    GetMorganAtomInvGen,
    GetMorganFeatureAtomInvGen,
    GetMorganGenerator,
    GetRDKitAtomInvGen,
    GetRDKitFPGenerator,
    GetTopologicalTorsionGenerator,
)
from rdkit.Chem.rdMolDescriptors import GetAtomPairAtomCode

from skfp.fingerprints import (
    AtomPairFingerprint,
    ECFPFingerprint,
    TopologicalTorsionFingerprint,
)
from tests.fingerprints.atom_invariants.utils import (
    ALL_TEST_SMILES,
    ATOM_PAIR_PRESET_COMPONENTS,
    ECFP_COMPONENTS,
    FINGERPRINT_CLASSES,
    UINT32_MAX,
    compute_count_fingerprints,
    parse_smiles,
)


def make_rdkit_generator(fp_cls, include_chirality: bool, **kwargs):
    # RDKit generator with default parameters of given fingerprint class;
    # includeChirality matters only for atom pairs and topological torsions
    fp_size = 2048
    if fp_cls is ECFPFingerprint:
        return GetMorganGenerator(fpSize=fp_size, radius=2, **kwargs)
    if fp_cls is AtomPairFingerprint:
        return GetAtomPairGenerator(
            fpSize=fp_size,
            countSimulation=True,
            includeChirality=include_chirality,
            **kwargs,
        )
    if fp_cls is TopologicalTorsionFingerprint:
        return GetTopologicalTorsionGenerator(
            fpSize=fp_size,
            countSimulation=True,
            includeChirality=include_chirality,
            **kwargs,
        )
    return GetRDKitFPGenerator(fpSize=fp_size, **kwargs)


def topological_torsion_invariants(mol: Mol, include_chirality: bool) -> list[int]:
    # RDKit topological torsion atom invariants: atom pair code minus 2, in uint32;
    # RDKit has no separate invariants generator for them
    return [
        (GetAtomPairAtomCode(atom, includeChirality=include_chirality) - 2) & UINT32_MAX
        for atom in mol.GetAtoms()
    ]


ECFP_COMPONENTS_WITHOUT_RING_MEMBERSHIP = [
    c for c in ECFP_COMPONENTS if c != "ring_membership"
]


# (skfp parameters, RDKit atomInvariantsGenerator factory or None, whether
# topological torsion invariants are set manually, whether chirality is used)
PRESET_CASES: dict[str, tuple[dict, Callable[[], Any] | None, bool, bool]] = {
    "ecfp": (
        {"atom_invariants": "ecfp_invariants"},
        lambda: GetMorganAtomInvGen(includeRingMembership=True),
        False,
        False,
    ),
    "ecfp_without_rings": (
        {"atom_invariants": [*ECFP_COMPONENTS_WITHOUT_RING_MEMBERSHIP]},
        lambda: GetMorganAtomInvGen(includeRingMembership=False),
        False,
        False,
    ),
    "pharmacophoric": (
        {"atom_invariants": "pharmacophoric_invariants"},
        GetMorganFeatureAtomInvGen,
        False,
        False,
    ),
    "atom_pair": (
        {"atom_invariants": "atom_pair_invariants"},
        lambda: GetAtomPairAtomInvGen(includeChirality=False),
        False,
        False,
    ),
    "atom_pair_chiral": (
        {"atom_invariants": [*ATOM_PAIR_PRESET_COMPONENTS, "chirality"]},
        lambda: GetAtomPairAtomInvGen(includeChirality=True),
        False,
        True,
    ),
    "rdkit": (
        {"atom_invariants": "rdkit_invariants"},
        GetRDKitAtomInvGen,
        False,
        False,
    ),
    "topological_torsion": (
        {"atom_invariants": "topological_torsion_invariants"},
        None,
        True,
        False,
    ),
    "topological_torsion_chiral": (
        {
            "atom_invariants": [
                *ATOM_PAIR_PRESET_COMPONENTS,
                "chirality",
                "topological_torsion_correction",
            ]
        },
        None,
        True,
        True,
    ),
    "topological_torsion_from_names": (
        {
            "atom_invariants": [
                *ATOM_PAIR_PRESET_COMPONENTS,
                "topological_torsion_correction",
            ]
        },
        None,
        True,
        False,
    ),
}


@pytest.mark.parametrize("fp_cls", FINGERPRINT_CLASSES)
@pytest.mark.parametrize("case", list(PRESET_CASES))
@pytest.mark.parametrize("count", [False, True])
def test_presets_match_rdkit_in_every_fingerprint(fp_cls, case, count, smiles_list):
    # every preset gives the same results in every fingerprint as RDKit generator
    # with corresponding invariants set manually
    params, inv_gen_factory, manual_tt, include_chirality = PRESET_CASES[case]
    smiles_list = smiles_list + ALL_TEST_SMILES
    mols = [parse_smiles(smi) for smi in smiles_list]

    X_skfp = fp_cls(count=count, **params).transform(smiles_list)

    gen_kwargs = {}
    if inv_gen_factory is not None:
        gen_kwargs["atomInvariantsGenerator"] = inv_gen_factory()
    gen = make_rdkit_generator(fp_cls, include_chirality, **gen_kwargs)
    fp_func = gen.GetCountFingerprintAsNumPy if count else gen.GetFingerprintAsNumPy
    if manual_tt:
        X_rdkit = np.array(
            [
                fp_func(
                    mol,
                    customAtomInvariants=topological_torsion_invariants(
                        mol, include_chirality
                    ),
                )
                for mol in mols
            ]
        )
    else:
        X_rdkit = np.array([fp_func(mol) for mol in mols])

    assert_equal(X_skfp, X_rdkit)


@pytest.mark.parametrize("include_chirality", [False, True])
def test_manual_topological_torsion_invariants_match_rdkit(
    include_chirality, smiles_list
):
    # manually computed invariants above must themselves match RDKit topological
    # torsion defaults
    gen = GetTopologicalTorsionGenerator(includeChirality=include_chirality)
    for mol in [parse_smiles(smi) for smi in smiles_list + ALL_TEST_SMILES]:
        assert_equal(
            gen.GetCountFingerprintAsNumPy(mol),
            gen.GetCountFingerprintAsNumPy(
                mol,
                customAtomInvariants=topological_torsion_invariants(
                    mol, include_chirality
                ),
            ),
        )


@pytest.mark.parametrize("fp_cls", FINGERPRINT_CLASSES)
def test_rdkit_preset_ignores_flags(fp_cls, smiles_list):
    all_flags = {f"include_{c}": True for c in fp_cls._atom_invariant_flags}
    X = compute_count_fingerprints(
        fp_cls, smiles_list, atom_invariants="rdkit_invariants"
    )
    X_flags = compute_count_fingerprints(
        fp_cls, smiles_list, atom_invariants="rdkit_invariants", **all_flags
    )
    assert_equal(X, X_flags)


@pytest.mark.parametrize("fp_cls", FINGERPRINT_CLASSES)
def test_rdkit_preset_differs_from_its_components(fp_cls, smiles_list):
    # RDKit invariants cannot be combined with others, so atomic number and
    # aromaticity components are computed separately, giving different invariants
    rdkit = fp_cls(atom_invariants="rdkit_invariants", count=True)
    components = fp_cls(atom_invariants=["atomic_number", "aromatic"], count=True)
    assert rdkit._get_atom_invariants().generator is not None
    assert components._get_atom_invariants().generator is None
    assert callable(components._get_atom_invariants().function)
    assert not np.array_equal(
        rdkit.transform(smiles_list), components.transform(smiles_list)
    )
