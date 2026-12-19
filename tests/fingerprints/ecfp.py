import numpy as np
from numpy.testing import assert_equal
from rdkit.Chem import MolFromSmiles
from rdkit.Chem.rdFingerprintGenerator import (
    GetMorganAtomInvGen,
    GetMorganFeatureAtomInvGen,
    GetMorganGenerator,
)
from scipy.sparse import csr_array

from skfp.fingerprints import ECFPFingerprint
from skfp.fingerprints._atom_invariants import create_atom_invariants_function


def test_ecfp_bit_fingerprint(smiles_list, mols_list):
    ecfp_fp = ECFPFingerprint(n_jobs=-1)
    X_skfp = ecfp_fp.transform(smiles_list)

    fp_gen = GetMorganGenerator(radius=2)
    X_rdkit = np.array([fp_gen.GetFingerprintAsNumPy(mol) for mol in mols_list])

    assert_equal(X_skfp, X_rdkit)
    assert_equal(X_skfp.shape, (len(smiles_list), ecfp_fp.fp_size))
    assert X_skfp.dtype == np.uint8
    assert np.all(np.isin(X_skfp, [0, 1]))


def test_ecfp_count_fingerprint(smiles_list, mols_list):
    ecfp_fp = ECFPFingerprint(count=True, n_jobs=-1)
    X_skfp = ecfp_fp.transform(smiles_list)

    fp_gen = GetMorganGenerator(radius=2)
    X_rdkit = np.array([fp_gen.GetCountFingerprintAsNumPy(mol) for mol in mols_list])

    assert_equal(X_skfp, X_rdkit)
    assert_equal(X_skfp.shape, (len(smiles_list), ecfp_fp.fp_size))
    assert X_skfp.dtype == np.uint32
    assert np.all(X_skfp >= 0)


def test_ecfp_sparse_bit_fingerprint(smiles_list, mols_list):
    ecfp_fp = ECFPFingerprint(sparse=True, n_jobs=-1)
    X_skfp = ecfp_fp.transform(smiles_list)

    fp_gen = GetMorganGenerator(radius=2)
    X_rdkit = csr_array([fp_gen.GetFingerprintAsNumPy(mol) for mol in mols_list])

    assert_equal(X_skfp.data, X_rdkit.data)
    assert_equal(X_skfp.shape, (len(smiles_list), ecfp_fp.fp_size))
    assert X_skfp.dtype == np.uint8
    assert np.all(X_skfp.data == 1)


def test_ecfp_sparse_count_fingerprint(smiles_list, mols_list):
    ecfp_fp = ECFPFingerprint(sparse=True, count=True, n_jobs=-1)
    X_skfp = ecfp_fp.transform(smiles_list)

    fp_gen = GetMorganGenerator(radius=2)
    X_rdkit = csr_array([fp_gen.GetCountFingerprintAsNumPy(mol) for mol in mols_list])

    assert_equal(X_skfp.data, X_rdkit.data)
    assert_equal(X_skfp.shape, (len(smiles_list), ecfp_fp.fp_size))
    assert X_skfp.dtype == np.uint32
    assert np.all(X_skfp.data > 0)


def test_pharmacophoric_invariants(smiles_list, mols_list):
    fcfp_fp = ECFPFingerprint(atom_invariants="pharmacophoric_invariants", n_jobs=-1)
    X_skfp = fcfp_fp.transform(smiles_list)

    fp_gen = GetMorganGenerator(
        radius=2, atomInvariantsGenerator=GetMorganFeatureAtomInvGen()
    )
    X_rdkit = np.array([fp_gen.GetFingerprintAsNumPy(mol) for mol in mols_list])

    assert_equal(X_skfp, X_rdkit)
    assert_equal(X_skfp.shape, (len(smiles_list), fcfp_fp.fp_size))
    assert X_skfp.dtype == np.uint8
    assert np.all(np.isin(X_skfp, [0, 1]))


def test_ecfp_without_ring_membership(smiles_list, mols_list):
    ecfp_fp = ECFPFingerprint(include_ring_membership=False, count=True, n_jobs=-1)
    X_skfp = ecfp_fp.transform(smiles_list)

    fp_gen = GetMorganGenerator(
        radius=2,
        atomInvariantsGenerator=GetMorganAtomInvGen(includeRingMembership=False),
    )
    X_rdkit = np.array([fp_gen.GetCountFingerprintAsNumPy(mol) for mol in mols_list])

    assert_equal(X_skfp, X_rdkit)

    # newer RDKit versions ignore includeRingMembership of GetMorganGenerator, so
    # make sure that the parameter actually changes results
    X_default = ECFPFingerprint(count=True, n_jobs=-1).transform(smiles_list)
    assert not np.array_equal(X_skfp, X_default)


def test_ecfp_chirality(smiles_list, mols_list):
    ecfp_fp = ECFPFingerprint(include_chirality=True, count=True, n_jobs=-1)
    X_skfp = ecfp_fp.transform(smiles_list)

    fp_gen = GetMorganGenerator(radius=2, includeChirality=True)
    X_rdkit = np.array([fp_gen.GetCountFingerprintAsNumPy(mol) for mol in mols_list])

    assert_equal(X_skfp, X_rdkit)


def test_ecfp_chirality_with_custom_invariants():
    # include_chirality in ECFP is a fingerprint-level setting, applied on top of
    # any atom invariants
    smiles_list = ["C[C@H](N)C(=O)O", "C[C@@H](N)C(=O)O", "F[C@H](Cl)Br"]
    components = ["atomic_number", "donor"]
    ecfp_fp = ECFPFingerprint(
        atom_invariants=components, include_chirality=True, count=True
    )
    X_skfp = ecfp_fp.transform(smiles_list)

    fp_gen = GetMorganGenerator(radius=2, includeChirality=True)
    invariants_func = create_atom_invariants_function(components)
    X_rdkit = np.array(
        [
            fp_gen.GetCountFingerprintAsNumPy(
                mol, customAtomInvariants=invariants_func(mol)
            )
            for mol in [MolFromSmiles(smi) for smi in smiles_list]
        ]
    )

    assert_equal(X_skfp, X_rdkit)
    assert not np.array_equal(X_skfp[0], X_skfp[1])
