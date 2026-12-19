"""
Selecting atom invariants with fingerprint parameters: presets, collections of
component names and ``include_*`` flags, and their precedence.
"""

import inspect

import numpy as np
import pytest
from numpy.testing import assert_equal

from skfp.fingerprints import RDKitFingerprint, TopologicalTorsionFingerprint
from tests.fingerprints.atom_invariants.utils import (
    ALL_16_ATOM_INVARIANT_COMPONENTS,
    ALL_TEST_SMILES,
    ATOM_INVARIANT_PRESET_COMPONENTS,
    DEFAULT_ATOM_INVARIANT_PRESETS,
    FINGERPRINT_CLASSES,
    compute_count_fingerprints,
    include_flags_selecting,
    parse_smiles,
)

# RDKit fingerprint uses "rdkit_invariants" preset by default, so its flags are
# ignored unless atom_invariants=None
FINGERPRINT_CLASSES_USING_FLAGS = [
    fp_cls for fp_cls in FINGERPRINT_CLASSES if fp_cls is not RDKitFingerprint
]


@pytest.mark.parametrize("fp_cls", FINGERPRINT_CLASSES_USING_FLAGS)
def test_default_preset_is_the_same_as_none(fp_cls, smiles_list):
    X = compute_count_fingerprints(fp_cls, smiles_list)
    X_preset = compute_count_fingerprints(
        fp_cls, smiles_list, atom_invariants=DEFAULT_ATOM_INVARIANT_PRESETS[fp_cls]
    )
    X_names = compute_count_fingerprints(
        fp_cls,
        smiles_list,
        atom_invariants=list(
            ATOM_INVARIANT_PRESET_COMPONENTS[DEFAULT_ATOM_INVARIANT_PRESETS[fp_cls]]
        ),
    )
    assert_equal(X, X_preset)
    assert_equal(X, X_names)


def test_rdkit_fingerprint_default_is_rdkit_preset(smiles_list):
    # RDKit fingerprint uses "rdkit_invariants" preset by default, and its flags
    # are all False, so they select nothing unless set explicitly
    assert RDKitFingerprint().atom_invariants == "rdkit_invariants"
    assert not any(
        getattr(RDKitFingerprint(), f"include_{c}")
        for c in RDKitFingerprint._atom_invariant_flags
    )
    X = compute_count_fingerprints(RDKitFingerprint, smiles_list)
    X_preset = compute_count_fingerprints(
        RDKitFingerprint, smiles_list, atom_invariants="rdkit_invariants"
    )
    assert_equal(X, X_preset)


@pytest.mark.parametrize("fp_cls", FINGERPRINT_CLASSES)
@pytest.mark.parametrize("preset", list(ATOM_INVARIANT_PRESET_COMPONENTS))
def test_presets_match_component_names(fp_cls, preset, smiles_list):
    components = sorted(ATOM_INVARIANT_PRESET_COMPONENTS[preset])
    X_preset = compute_count_fingerprints(fp_cls, smiles_list, atom_invariants=preset)
    X_names = compute_count_fingerprints(
        fp_cls, smiles_list, atom_invariants=components
    )
    assert_equal(X_preset, X_names)


@pytest.mark.parametrize("fp_cls", FINGERPRINT_CLASSES)
def test_collection_types_give_same_results(fp_cls, smiles_list):
    components = ["atom_type", "donor", "acceptor", "ring_membership"]
    expected = compute_count_fingerprints(
        fp_cls, smiles_list, atom_invariants=components
    )
    for atom_invariants in [
        tuple(components),
        set(components),
        frozenset(components),
        list(reversed(components)),
        [*components, "donor"],
    ]:
        X = compute_count_fingerprints(
            fp_cls, smiles_list, atom_invariants=atom_invariants
        )
        assert_equal(X, expected)


@pytest.mark.parametrize("fp_cls", FINGERPRINT_CLASSES)
def test_include_flags_are_parameters(fp_cls):
    # every component flag is a constructor parameter, stored under its own name
    signature = inspect.signature(fp_cls.__init__)
    fp = fp_cls()
    params = fp.get_params()
    for component in fp_cls._atom_invariant_flags:
        name = f"include_{component}"
        assert name in signature.parameters
        assert params[name] == signature.parameters[name].default


@pytest.mark.parametrize("fp_cls", FINGERPRINT_CLASSES_USING_FLAGS)
def test_include_flag_defaults_select_default_preset(fp_cls):
    signature = inspect.signature(fp_cls.__init__)
    selected = {
        c
        for c in fp_cls._atom_invariant_flags
        if signature.parameters[f"include_{c}"].default
    }
    assert (
        selected
        == ATOM_INVARIANT_PRESET_COMPONENTS[DEFAULT_ATOM_INVARIANT_PRESETS[fp_cls]]
    )
    assert fp_cls()._get_atom_invariants().components == selected


@pytest.mark.parametrize("fp_cls", FINGERPRINT_CLASSES)
@pytest.mark.parametrize("preset", list(ATOM_INVARIANT_PRESET_COMPONENTS))
def test_include_flags_select_presets(fp_cls, preset, smiles_list):
    X_flags = compute_count_fingerprints(
        fp_cls,
        smiles_list,
        **include_flags_selecting(fp_cls, ATOM_INVARIANT_PRESET_COMPONENTS[preset]),
    )
    X_preset = compute_count_fingerprints(fp_cls, smiles_list, atom_invariants=preset)
    assert_equal(X_flags, X_preset)


@pytest.mark.parametrize("fp_cls", FINGERPRINT_CLASSES)
def test_include_flags_select_exactly_enabled_components(fp_cls, smiles_list):
    components = ["atom_type", "donor", "total_hydrogens", "ring_membership"]
    X_flags = compute_count_fingerprints(
        fp_cls, smiles_list, **include_flags_selecting(fp_cls, components)
    )
    X_names = compute_count_fingerprints(
        fp_cls, smiles_list, atom_invariants=components
    )
    assert_equal(X_flags, X_names)


@pytest.mark.parametrize("fp_cls", FINGERPRINT_CLASSES_USING_FLAGS)
def test_include_flags_change_default_invariants(fp_cls, smiles_list):
    # flags not set keep their defaults, i.e. default invariants
    default = ATOM_INVARIANT_PRESET_COMPONENTS[DEFAULT_ATOM_INVARIANT_PRESETS[fp_cls]]
    X_flags = compute_count_fingerprints(fp_cls, smiles_list, include_halogen=True)
    X_names = compute_count_fingerprints(
        fp_cls, smiles_list, atom_invariants=[*default, "halogen"]
    )
    assert_equal(X_flags, X_names)

    removed = min(default)
    X_flags = compute_count_fingerprints(
        fp_cls, smiles_list, **{f"include_{removed}": False}
    )
    X_names = compute_count_fingerprints(
        fp_cls, smiles_list, atom_invariants=default - {removed}
    )
    assert_equal(X_flags, X_names)


@pytest.mark.parametrize("fp_cls", FINGERPRINT_CLASSES)
@pytest.mark.parametrize(
    "atom_invariants",
    ["pharmacophoric_invariants", "rdkit_invariants", ["atom_type", "donor"]],
    ids=str,
)
def test_atom_invariants_take_precedence_over_flags(
    fp_cls, atom_invariants, smiles_list
):
    all_flags = {f"include_{c}": True for c in fp_cls._atom_invariant_flags}
    no_flags = {f"include_{c}": False for c in fp_cls._atom_invariant_flags}
    expected = compute_count_fingerprints(
        fp_cls, smiles_list, atom_invariants=atom_invariants
    )
    for flags in [all_flags, no_flags, {"include_ring_membership": True}]:
        X = compute_count_fingerprints(
            fp_cls, smiles_list, atom_invariants=atom_invariants, **flags
        )
        assert_equal(X, expected)


@pytest.mark.parametrize("fp_cls", FINGERPRINT_CLASSES)
def test_numpy_boolean_flags(fp_cls, smiles_list):
    flags = include_flags_selecting(fp_cls, ["atom_type", "donor"])
    np_flags = {
        name: np.bool_(value) if name.startswith("include_") else value
        for name, value in flags.items()
    }
    assert_equal(
        compute_count_fingerprints(fp_cls, smiles_list, **np_flags),
        compute_count_fingerprints(fp_cls, smiles_list, **flags),
    )


@pytest.mark.parametrize("fp_cls", FINGERPRINT_CLASSES)
def test_custom_invariants_change_results(fp_cls, smiles_list):
    X_default = compute_count_fingerprints(fp_cls, smiles_list)
    X_custom = compute_count_fingerprints(
        fp_cls, smiles_list, atom_invariants=["atomic_number"]
    )
    X_other = compute_count_fingerprints(
        fp_cls, smiles_list, atom_invariants=["atom_type"]
    )
    assert not np.array_equal(X_default, X_custom)
    assert not np.array_equal(X_custom, X_other)


@pytest.mark.parametrize("fp_cls", FINGERPRINT_CLASSES)
@pytest.mark.parametrize(
    "atom_invariants",
    [
        None,
        ["atom_type"],
        ["donor", "acceptor"],
        ["chirality", "atomic_number", "total_degree"],
        ALL_16_ATOM_INVARIANT_COMPONENTS,
        *ATOM_INVARIANT_PRESET_COMPONENTS,
        "rdkit_invariants",
    ],
    ids=str,
)
def test_edge_case_molecules(fp_cls, atom_invariants):
    if fp_cls is RDKitFingerprint and atom_invariants is None:
        # no flags are set by default
        atom_invariants = ["atomic_number"]
    fp = fp_cls(fp_size=1024, atom_invariants=atom_invariants, count=True)
    X = fp.transform(ALL_TEST_SMILES)
    assert X.shape == (len(ALL_TEST_SMILES), 1024)


@pytest.mark.parametrize("fp_cls", FINGERPRINT_CLASSES)
def test_get_atom_invariants_selects_fastest_option(fp_cls):
    # topological torsion defaults have no RDKit atom invariants generator, so they
    # are computed by RDKit fingerprint generator itself
    invariants = fp_cls()._get_atom_invariants()
    if fp_cls is TopologicalTorsionFingerprint:
        assert invariants.generator is None
    else:
        assert invariants.generator is not None
    assert invariants.function is None
    assert invariants.fingerprint_kwargs(parse_smiles("CCO")) == {}

    invariants = fp_cls(
        atom_invariants="pharmacophoric_invariants"
    )._get_atom_invariants()
    assert invariants.generator is not None
    assert invariants.function is None

    invariants = fp_cls(
        atom_invariants=["donor", "atomic_number"]
    )._get_atom_invariants()
    assert invariants.generator is None
    assert callable(invariants.function)
    mol = parse_smiles("CCO")
    assert invariants.fingerprint_kwargs(mol) == {
        "customAtomInvariants": invariants.function(mol)
    }
