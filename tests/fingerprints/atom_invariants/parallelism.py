"""
Atom invariants in parallel computation, pickling and cloning.
"""

import pickle

import pytest
from numpy.testing import assert_equal
from sklearn import clone

from tests.fingerprints.atom_invariants.utils import (
    ATOM_INVARIANT_PRESET_COMPONENTS,
    FINGERPRINT_CLASSES,
)

# every way of configuring atom invariants, each must work in Joblib workers
PARALLEL_CONFIGS = [
    {},
    *({"atom_invariants": preset} for preset in ATOM_INVARIANT_PRESET_COMPONENTS),
    {"atom_invariants": ["atomic_number", "donor", "chirality"]},
    {"atom_invariants": ("atom_type", "acceptor")},
    {"atom_invariants": {"atom_type", "halogen", "ring_membership"}},
    {"atom_invariants": frozenset({"total_degree", "basic"})},
    {"include_donor": True, "include_ring_membership": False},
    {"include_atom_type": False, "include_acidic": True},
    {"include_topological_torsion_correction": True},
    {"atom_invariants": ["atom_type"], "include_acidic": True},
    {"use_pharmacophoric_invariants": True},
]


@pytest.mark.parametrize("fp_cls", FINGERPRINT_CLASSES)
@pytest.mark.parametrize("params", PARALLEL_CONFIGS, ids=str)
def test_parallel_computation(fp_cls, params, smiles_list):
    X_seq = fp_cls(count=True, n_jobs=1, **params).transform(smiles_list)
    X_parallel = fp_cls(count=True, n_jobs=2, batch_size=7, **params).transform(
        smiles_list
    )
    X_sparse = fp_cls(count=True, sparse=True, n_jobs=2, **params).transform(
        smiles_list
    )
    assert_equal(X_seq, X_parallel)
    assert_equal(X_seq, X_sparse.toarray())


@pytest.mark.parametrize("fp_cls", FINGERPRINT_CLASSES)
@pytest.mark.parametrize("params", PARALLEL_CONFIGS, ids=str)
def test_pickle_and_clone(fp_cls, params, smiles_list):
    fp = fp_cls(count=True, **params)
    expected = fp.transform(smiles_list)

    fp_pickled = pickle.loads(pickle.dumps(fp))
    fp_cloned = clone(fp)
    for fp_copy in [fp_pickled, fp_cloned]:
        assert fp_copy.get_params() == fp.get_params()
        assert_equal(fp_copy.transform(smiles_list), expected)
