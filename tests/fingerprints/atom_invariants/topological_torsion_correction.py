"""
Topological torsion correction: its defaults, and handling it together with
pharmacophoric components.
"""

import warnings

import numpy as np
import pytest
from numpy.testing import assert_equal
from sklearn.utils._param_validation import InvalidParameterError

from skfp.fingerprints import (
    ECFPFingerprint,
    RDKitFingerprint,
    TopologicalTorsionFingerprint,
)
from tests.fingerprints.atom_invariants.utils import (
    ATOM_PAIR_PRESET_COMPONENTS,
    ECFP_COMPONENTS,
    FINGERPRINT_CLASSES,
    PHARMACOPHORIC_COMPONENTS,
    compute_count_fingerprints,
    include_flags_selecting,
)


@pytest.mark.parametrize("fp_cls", FINGERPRINT_CLASSES)
def test_topological_torsion_correction_defaults(fp_cls, smiles_list):
    # used by default only in topological torsion fingerprint
    uses_correction = "topological_torsion_correction" in (
        fp_cls()._get_atom_invariants().components
    )
    assert uses_correction == (fp_cls is TopologicalTorsionFingerprint)

    X = compute_count_fingerprints(fp_cls, smiles_list)
    flag = not uses_correction
    X_flag = compute_count_fingerprints(
        fp_cls, smiles_list, include_topological_torsion_correction=flag
    )
    if fp_cls in {ECFPFingerprint, RDKitFingerprint}:
        # without atom pair components, the correction has no effect
        assert_equal(X, X_flag)
    else:
        assert not np.array_equal(X, X_flag)


@pytest.mark.parametrize("fp_cls", FINGERPRINT_CLASSES)
def test_topological_torsion_correction_ignored_without_atom_pair(fp_cls, smiles_list):
    # no effect, so no warning, and RDKit generators are still used when possible
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        X = compute_count_fingerprints(
            fp_cls,
            smiles_list,
            atom_invariants=["topological_torsion_correction", "donor"],
        )
    X_expected = compute_count_fingerprints(
        fp_cls, smiles_list, atom_invariants=["donor"]
    )
    assert_equal(X, X_expected)

    fp = fp_cls(atom_invariants=["topological_torsion_correction", *ECFP_COMPONENTS])
    invariants = fp._get_atom_invariants()
    assert invariants.components == set(ECFP_COMPONENTS)
    assert invariants.generator is not None


@pytest.mark.parametrize("fp_cls", FINGERPRINT_CLASSES)
def test_topological_torsion_correction_alone_raises_error(fp_cls, smiles_list):
    with pytest.raises(InvalidParameterError, match="No atom invariant components"):
        fp_cls(atom_invariants=["topological_torsion_correction"]).transform(
            smiles_list
        )

    flags = include_flags_selecting(fp_cls, ["topological_torsion_correction"])
    with pytest.raises(InvalidParameterError, match="No atom invariant components"):
        fp_cls(**flags).transform(smiles_list)


# boron and CH3 have atom pair codes below 2, which wrap around with the correction
LOW_ATOM_PAIR_CODE_SMILES = ["CB(C)C", "OB(O)O", "[BH4-]", "CB", "CCO", "CCCC"]


@pytest.mark.parametrize("fp_cls", FINGERPRINT_CLASSES)
@pytest.mark.parametrize("pharmacophoric", PHARMACOPHORIC_COMPONENTS)
def test_topological_torsion_correction_ignored_with_pharmacophoric(
    fp_cls, pharmacophoric
):
    components = [
        *ATOM_PAIR_PRESET_COMPONENTS,
        "chirality",
        "topological_torsion_correction",
    ]
    with pytest.warns(UserWarning, match="Topological torsion correction"):
        X = compute_count_fingerprints(
            fp_cls,
            LOW_ATOM_PAIR_CODE_SMILES,
            atom_invariants=[*components, pharmacophoric],
        )
    X_expected = compute_count_fingerprints(
        fp_cls,
        LOW_ATOM_PAIR_CODE_SMILES,
        atom_invariants=[*ATOM_PAIR_PRESET_COMPONENTS, "chirality", pharmacophoric],
    )
    assert_equal(X, X_expected)


def test_topological_torsion_fingerprint_with_pharmacophoric_flag():
    with pytest.warns(
        UserWarning, match="include_topological_torsion_correction=False"
    ):
        X = compute_count_fingerprints(
            TopologicalTorsionFingerprint, LOW_ATOM_PAIR_CODE_SMILES, include_donor=True
        )
    X_expected = compute_count_fingerprints(
        TopologicalTorsionFingerprint,
        LOW_ATOM_PAIR_CODE_SMILES,
        atom_invariants=[*ATOM_PAIR_PRESET_COMPONENTS, "donor"],
    )
    assert_equal(X, X_expected)


@pytest.mark.parametrize("fp_cls", FINGERPRINT_CLASSES)
def test_topological_torsion_correction_without_pharmacophoric_does_not_warn(fp_cls):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        compute_count_fingerprints(fp_cls, LOW_ATOM_PAIR_CODE_SMILES)
        compute_count_fingerprints(
            fp_cls,
            LOW_ATOM_PAIR_CODE_SMILES,
            atom_invariants=[
                *ATOM_PAIR_PRESET_COMPONENTS,
                "topological_torsion_correction",
                "atomic_number",
            ],
        )


@pytest.mark.parametrize("fp_cls", FINGERPRINT_CLASSES)
def test_topological_torsion_correction_kept_with_ecfp_components(fp_cls):
    # ECFP components are hashed after the correction, which keeps values in uint32
    components = [*ATOM_PAIR_PRESET_COMPONENTS, "donor", "atomic_number"]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        X = compute_count_fingerprints(
            fp_cls,
            LOW_ATOM_PAIR_CODE_SMILES,
            atom_invariants=[*components, "topological_torsion_correction"],
        )
    X_without = compute_count_fingerprints(
        fp_cls, LOW_ATOM_PAIR_CODE_SMILES, atom_invariants=components
    )
    assert not np.array_equal(X, X_without)
