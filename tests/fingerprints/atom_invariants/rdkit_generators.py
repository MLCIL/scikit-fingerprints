"""
Python atom invariants used in RDKit fingerprint generators, compared with RDKit
atom invariants generators.
"""

import numpy as np
import pytest
from numpy.testing import assert_equal
from rdkit.Chem.rdFingerprintGenerator import (
    GetAtomPairGenerator,
    GetMorganGenerator,
    GetRDKitFPGenerator,
    GetTopologicalTorsionGenerator,
)

from skfp.fingerprints._atom_invariants import (
    create_atom_invariants_function,
    get_rdkit_atom_invariants_generator,
)
from tests.fingerprints.atom_invariants.utils import (
    ALL_16_ATOM_INVARIANT_COMPONENTS,
    ATOM_PAIR_PRESET_COMPONENTS,
    ECFP_COMPONENTS,
    PHARMACOPHORIC_COMPONENTS,
    compute_atom_invariants,
    parse_smiles,
)


def get_rdkit_generators() -> dict:
    fp_size = 4096
    return {
        "morgan": lambda **kwargs: GetMorganGenerator(
            radius=2, fpSize=fp_size, **kwargs
        ),
        "atom_pair": lambda **kwargs: GetAtomPairGenerator(fpSize=fp_size, **kwargs),
        "topological_torsion": lambda **kwargs: GetTopologicalTorsionGenerator(
            fpSize=fp_size, **kwargs
        ),
        "rdkit": lambda **kwargs: GetRDKitFPGenerator(fpSize=fp_size, **kwargs),
    }


COMPONENT_SETS_WITH_RDKIT_GENERATOR = [
    ECFP_COMPONENTS,
    [c for c in ECFP_COMPONENTS if c != "ring_membership"],
    PHARMACOPHORIC_COMPONENTS,
    ATOM_PAIR_PRESET_COMPONENTS,
    [*ATOM_PAIR_PRESET_COMPONENTS, "chirality"],
]


@pytest.mark.parametrize("generator_name", list(get_rdkit_generators()))
@pytest.mark.parametrize("components", COMPONENT_SETS_WITH_RDKIT_GENERATOR, ids=str)
def test_python_invariants_match_rdkit_generators(
    generator_name, components, all_test_mols
):
    # Python invariants and RDKit invariant generators must give the same results,
    # since either one is used depending on selected components
    make_generator = get_rdkit_generators()[generator_name]
    rdkit_inv_gen = get_rdkit_atom_invariants_generator(frozenset(components))
    assert rdkit_inv_gen is not None

    native_gen = make_generator(atomInvariantsGenerator=rdkit_inv_gen)
    custom_gen = make_generator()
    invariants_func = create_atom_invariants_function(components)

    for mol in all_test_mols:
        assert_equal(
            native_gen.GetCountFingerprintAsNumPy(mol),
            custom_gen.GetCountFingerprintAsNumPy(
                mol, customAtomInvariants=invariants_func(mol)
            ),
        )


@pytest.mark.parametrize("include_chirality", [False, True])
def test_python_invariants_match_topological_torsion_defaults(
    include_chirality, all_test_mols
):
    components = [*ATOM_PAIR_PRESET_COMPONENTS, "topological_torsion_correction"]
    if include_chirality:
        components.append("chirality")

    default_gen = GetTopologicalTorsionGenerator(includeChirality=include_chirality)
    custom_gen = GetTopologicalTorsionGenerator(includeChirality=include_chirality)
    invariants_func = create_atom_invariants_function(components)

    for mol in all_test_mols:
        assert_equal(
            default_gen.GetCountFingerprintAsNumPy(mol),
            custom_gen.GetCountFingerprintAsNumPy(
                mol, customAtomInvariants=invariants_func(mol)
            ),
        )


def test_rdkit_generators_do_not_ignore_custom_invariants():
    # if RDKit ignored customAtomInvariants, parity tests would pass vacuously
    mol = parse_smiles("CC(=O)Oc1ccccc1C(=O)O")
    num_atoms = mol.GetNumAtoms()
    for make_generator in get_rdkit_generators().values():
        gen = make_generator()
        default = gen.GetCountFingerprintAsNumPy(mol)
        constant = gen.GetCountFingerprintAsNumPy(
            mol, customAtomInvariants=[1] * num_atoms
        )
        distinct = gen.GetCountFingerprintAsNumPy(
            mol, customAtomInvariants=list(range(1, num_atoms + 1))
        )
        assert not np.array_equal(default, constant)
        assert not np.array_equal(default, distinct)


@pytest.mark.parametrize("component", ALL_16_ATOM_INVARIANT_COMPONENTS)
def test_every_component_changes_invariants(component):
    probes = [
        "CC(=O)Oc1ccccc1C(=O)O",
        "C[C@H](N)C(=O)O",
        "FCCN",
        "[NH3+]CC([O-])=O",
        "[13CH3]O",
        "C1CC1",
        "c1ccncc1",
        "ClCCBr",
        "OCC(N)C(=O)O",
    ]
    assert any(
        compute_atom_invariants([component], smi) != compute_atom_invariants([], smi)
        for smi in probes
    )


@pytest.mark.parametrize(
    "get_generator, include_chirality, modulus",
    [
        (GetAtomPairGenerator, False, 511),
        (GetAtomPairGenerator, True, 2047),
        (GetTopologicalTorsionGenerator, False, 511),
        (GetTopologicalTorsionGenerator, True, 511),
    ],
    ids=["atom_pair", "atom_pair_chiral", "topological_torsion", "torsion_chiral"],
)
def test_rdkit_generators_fold_custom_invariants(
    get_generator, include_chirality, modulus
):
    # documented in Notes of AtomPairFingerprint and TopologicalTorsionFingerprint:
    # invariants differing by the modulus give the same fingerprint
    mol = parse_smiles("CC(=O)Oc1ccccc1C(=O)O")
    gen = get_generator(includeChirality=include_chirality)
    invariants = [7 * i + 3 for i in range(mol.GetNumAtoms())]
    shifted = [value + modulus for value in invariants]
    assert_equal(
        gen.GetCountFingerprintAsNumPy(mol, customAtomInvariants=invariants),
        gen.GetCountFingerprintAsNumPy(mol, customAtomInvariants=shifted),
    )
