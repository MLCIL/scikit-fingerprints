"""
Forcing Python computation of atom invariants with ``explicit_default_invariants``,
even if RDKit generators compute selected components.
"""

import pytest
from numpy.testing import assert_equal

from skfp.fingerprints import RDKitFingerprint, TopologicalTorsionFingerprint
from tests.fingerprints.atom_invariants.utils import (
    ALL_TEST_SMILES,
    ATOM_PAIR_PRESET_COMPONENTS,
    ECFP_COMPONENTS,
    FINGERPRINT_CLASSES,
    compute_count_fingerprints,
)

# configurations computed by RDKit generators by default
DEFAULT_INVARIANT_CONFIGS = [
    {},
    {"atom_invariants": "ecfp_invariants"},
    {"atom_invariants": "atom_pair_invariants"},
    {"atom_invariants": "topological_torsion_invariants"},
    {"atom_invariants": "pharmacophoric_invariants"},
    {"atom_invariants": [*ATOM_PAIR_PRESET_COMPONENTS, "chirality"]},
    # built-in topological torsion invariants, with chirality
    {
        "atom_invariants": [
            *ATOM_PAIR_PRESET_COMPONENTS,
            "chirality",
            "topological_torsion_correction",
        ]
    },
    {"atom_invariants": [c for c in ECFP_COMPONENTS if c != "ring_membership"]},
]


@pytest.mark.parametrize("fp_cls", FINGERPRINT_CLASSES)
@pytest.mark.parametrize("params", DEFAULT_INVARIANT_CONFIGS, ids=str)
def test_explicit_default_invariants_use_python_function(fp_cls, params):
    if fp_cls is RDKitFingerprint and not params:
        pytest.skip('RDKit fingerprint uses "rdkit_invariants" preset by default')

    # topological torsion invariants are computed by RDKit only in their own
    # fingerprint, which has them built in
    atom_invariants = params.get("atom_invariants", ())
    uses_tt_correction = atom_invariants == "topological_torsion_invariants" or (
        "topological_torsion_correction" in atom_invariants
    )
    if not uses_tt_correction or fp_cls is TopologicalTorsionFingerprint:
        assert fp_cls(**params)._get_atom_invariants().function is None

    invariants = fp_cls(
        explicit_default_invariants=True, **params
    )._get_atom_invariants()
    assert invariants.generator is None
    assert callable(invariants.function)


@pytest.mark.parametrize("fp_cls", FINGERPRINT_CLASSES)
@pytest.mark.parametrize("params", DEFAULT_INVARIANT_CONFIGS, ids=str)
@pytest.mark.parametrize("count", [False, True])
def test_explicit_default_invariants_give_same_results(
    fp_cls, params, count, smiles_list
):
    # binary fingerprints are checked too, since RDKit computes them separately,
    # e.g. with count simulation
    smiles_list = smiles_list + ALL_TEST_SMILES
    X = fp_cls(count=count, **params).transform(smiles_list)
    X_explicit = fp_cls(
        count=count, explicit_default_invariants=True, **params
    ).transform(smiles_list)
    assert_equal(X, X_explicit)


@pytest.mark.parametrize("fp_cls", FINGERPRINT_CLASSES)
def test_explicit_default_invariants_ignored_for_rdkit_preset(fp_cls, smiles_list):
    params = {"atom_invariants": "rdkit_invariants"}
    invariants = fp_cls(
        explicit_default_invariants=True, **params
    )._get_atom_invariants()
    assert invariants.generator is not None
    assert invariants.function is None

    X = compute_count_fingerprints(fp_cls, smiles_list, **params)
    X_explicit = compute_count_fingerprints(
        fp_cls, smiles_list, explicit_default_invariants=True, **params
    )
    assert_equal(X, X_explicit)


@pytest.mark.parametrize("fp_cls", FINGERPRINT_CLASSES)
def test_explicit_default_invariants_in_parallel(fp_cls, smiles_list):
    params = {"atom_invariants": "pharmacophoric_invariants"}
    X_seq = compute_count_fingerprints(
        fp_cls, smiles_list, explicit_default_invariants=True, **params
    )
    X_par = compute_count_fingerprints(
        fp_cls, smiles_list, explicit_default_invariants=True, n_jobs=2, **params
    )
    assert_equal(X_seq, X_par)
