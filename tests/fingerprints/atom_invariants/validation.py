"""
Validation of atom invariant parameters, and deprecated
``use_pharmacophoric_invariants``.
"""

import pytest
from numpy.testing import assert_equal
from sklearn.utils._param_validation import InvalidParameterError

from tests.fingerprints.atom_invariants.utils import (
    FINGERPRINT_CLASSES,
    compute_count_fingerprints,
    include_flags_selecting,
)


@pytest.mark.parametrize("fp_cls", FINGERPRINT_CLASSES)
@pytest.mark.parametrize(
    "params",
    [
        {"atom_invariants": "unknown_invariants"},
        {"atom_invariants": "donor"},  # component name, not a preset
        {"atom_invariants": ["donor", "unknown"]},
        {"atom_invariants": ["donor", 1]},
        {"atom_invariants": 1},
        {"atom_invariants": {"donor": True}},
        {"include_donor": "yes"},
        {"include_atomic_number": 1.5},
        {"include_topological_torsion_correction": "yes"},
        {"include_donor": None},
        {"atom_invariants": []},
        {"atom_invariants": set()},
        # preset only, not a component
        {"atom_invariants": ["rdkit_invariant"]},
        {"atom_invariants": ["rdkit_invariants"]},
    ],
    ids=str,
)
def test_invalid_atom_invariants(fp_cls, params, smiles_list):
    fp = fp_cls(**params)
    with pytest.raises(InvalidParameterError):
        fp.transform(smiles_list)


@pytest.mark.parametrize("fp_cls", FINGERPRINT_CLASSES)
def test_deprecated_pharmacophoric_invariants(fp_cls, smiles_list):
    with pytest.warns(FutureWarning, match="use_pharmacophoric_invariants"):
        X_deprecated = compute_count_fingerprints(
            fp_cls, smiles_list, use_pharmacophoric_invariants=True
        )
    X = compute_count_fingerprints(
        fp_cls, smiles_list, atom_invariants="pharmacophoric_invariants"
    )
    assert_equal(X_deprecated, X)

    # like atom_invariants, it takes precedence over flags
    flags = {f"include_{c}": True for c in fp_cls._atom_invariant_flags}
    with pytest.warns(FutureWarning):
        X_deprecated = compute_count_fingerprints(
            fp_cls, smiles_list, use_pharmacophoric_invariants=True, **flags
        )
    assert_equal(X_deprecated, X)


@pytest.mark.parametrize("fp_cls", FINGERPRINT_CLASSES)
def test_no_selected_components_raise_error(fp_cls, smiles_list):
    flags = include_flags_selecting(fp_cls, [])
    with pytest.raises(InvalidParameterError, match="No atom invariant components"):
        fp_cls(**flags).transform(smiles_list)
    with pytest.raises(InvalidParameterError, match="No atom invariant components"):
        fp_cls(atom_invariants=[]).transform(smiles_list)


@pytest.mark.parametrize("fp_cls", FINGERPRINT_CLASSES)
def test_deprecated_pharmacophoric_invariants_conflict(fp_cls, smiles_list):
    fp = fp_cls(use_pharmacophoric_invariants=True, atom_invariants=["donor"])
    with pytest.raises(InvalidParameterError, match="cannot be used together"):
        fp.transform(smiles_list)
