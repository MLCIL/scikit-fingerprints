import numpy as np
import pytest
from numpy.testing import assert_equal
from rdkit.Chem.rdFingerprintGenerator import (
    GetMorganFeatureAtomInvGen,
    GetTopologicalTorsionGenerator,
)
from scipy.sparse import csr_array

from skfp.fingerprints import TopologicalTorsionFingerprint


def test_topological_torsion_bit_fingerprint(smiles_list, mols_list):
    tt_fp = TopologicalTorsionFingerprint(n_jobs=-1)
    X_skfp = tt_fp.transform(smiles_list)

    fp_gen = GetTopologicalTorsionGenerator()
    X_rdkit = np.array([fp_gen.GetFingerprintAsNumPy(mol) for mol in mols_list])

    assert_equal(X_skfp, X_rdkit)
    assert_equal(X_skfp.shape, (len(smiles_list), tt_fp.fp_size))
    assert_equal(X_skfp.dtype, np.uint8)
    assert np.all(np.isin(X_skfp, [0, 1]))


def test_topological_torsion_count_fingerprint(smiles_list, mols_list):
    tt_fp = TopologicalTorsionFingerprint(count=True, n_jobs=-1)
    X_skfp = tt_fp.transform(smiles_list)

    fp_gen = GetTopologicalTorsionGenerator()
    X_rdkit = np.array([fp_gen.GetCountFingerprintAsNumPy(mol) for mol in mols_list])

    assert_equal(X_skfp, X_rdkit)
    assert_equal(X_skfp.shape, (len(smiles_list), tt_fp.fp_size))
    assert_equal(X_skfp.dtype, np.uint32)
    assert np.all(X_skfp >= 0)


def test_topological_torsion_sparse_bit_fingerprint(smiles_list, mols_list):
    tt_fp = TopologicalTorsionFingerprint(sparse=True, n_jobs=-1)
    X_skfp = tt_fp.transform(smiles_list)

    fp_gen = GetTopologicalTorsionGenerator()
    X_rdkit = csr_array([fp_gen.GetFingerprintAsNumPy(mol) for mol in mols_list])

    assert_equal(X_skfp.data, X_rdkit.data)
    assert_equal(X_skfp.shape, (len(smiles_list), tt_fp.fp_size))
    assert_equal(X_skfp.dtype, np.uint8)
    assert np.all(X_skfp.data == 1)


def test_topological_torsion_sparse_count_fingerprint(smiles_list, mols_list):
    tt_fp = TopologicalTorsionFingerprint(sparse=True, count=True, n_jobs=-1)
    X_skfp = tt_fp.transform(smiles_list)

    fp_gen = GetTopologicalTorsionGenerator()
    X_rdkit = csr_array([fp_gen.GetCountFingerprintAsNumPy(mol) for mol in mols_list])

    assert_equal(X_skfp.data, X_rdkit.data)
    assert_equal(X_skfp.shape, (len(smiles_list), tt_fp.fp_size))
    assert_equal(X_skfp.dtype, np.uint32)
    assert np.all(X_skfp.data > 0)


def test_pharmacophoric_invariants(smiles_list, mols_list):
    pharma_tt_fp = TopologicalTorsionFingerprint(
        atom_invariants="pharmacophoric_invariants", n_jobs=-1
    )
    X_skfp = pharma_tt_fp.transform(smiles_list)

    fp_gen = GetTopologicalTorsionGenerator(
        atomInvariantsGenerator=GetMorganFeatureAtomInvGen()
    )
    X_rdkit = np.array([fp_gen.GetFingerprintAsNumPy(mol) for mol in mols_list])

    assert_equal(X_skfp, X_rdkit)
    assert_equal(X_skfp.shape, (len(smiles_list), pharma_tt_fp.fp_size))
    assert_equal(X_skfp.dtype, np.uint8)
    assert np.all(np.isin(X_skfp, [0, 1]))


@pytest.mark.parametrize("count", [False, True])
def test_topological_torsion_chirality(smiles_list, mols_list, count):
    tt_fp = TopologicalTorsionFingerprint(
        include_chirality=True, count=count, n_jobs=-1
    )
    X_skfp = tt_fp.transform(smiles_list)

    fp_gen = GetTopologicalTorsionGenerator(includeChirality=True)
    fp_func = (
        fp_gen.GetCountFingerprintAsNumPy if count else fp_gen.GetFingerprintAsNumPy
    )
    X_rdkit = np.array([fp_func(mol) for mol in mols_list])

    assert_equal(X_skfp, X_rdkit)


def test_topological_torsion_explicit_default_preset(smiles_list):
    X_named = TopologicalTorsionFingerprint(
        atom_invariants="topological_torsion_invariants", n_jobs=-1
    ).transform(smiles_list)
    X_default = TopologicalTorsionFingerprint(n_jobs=-1).transform(smiles_list)

    assert_equal(X_named, X_default)
