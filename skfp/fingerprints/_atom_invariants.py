"""
Configurable atom invariants for RDKit-based hashed fingerprints.

Atom invariants are integers assigned to each atom before a fingerprint hashes
substructures built from them. RDKit offers a few fixed invariant generators. Here,
they are decomposed into independent components (e.g. atomic number, donor feature,
ring membership), which can be freely combined.

Two ways of computing invariants are used:

- RDKit invariant generators, if the selected components are exactly the ones
  computed by one of them. This is the fastest option.
- a pure Python function composed from per-component steps, otherwise. Its output
  is passed to RDKit as ``customAtomInvariants``. Components are selected once, when
  the function is created, by chaining lambdas, so there is no per-atom branching on
  which components are enabled.

Note that RDKit objects, including invariant generators, cannot be pickled, so they
must not be stored in estimators. Estimators keep only strings and booleans, and
all RDKit objects are created inside ``_calculate_fingerprint()``, which runs in
Joblib workers.
"""

import os
import sys
import warnings
from collections.abc import Callable, Collection
from types import FrameType
from typing import Any, NamedTuple

from rdkit.Chem import Atom, GetPeriodicTable, Mol
from rdkit.Chem.rdchem import ChiralType
from rdkit.Chem.rdMolDescriptors import GetAtomPairAtomCode, GetFeatureInvariants
from sklearn.utils._param_validation import InvalidParameterError, StrOptions

# Components, grouped by the invariant family they come from
ATOM_PAIR_COMPONENTS = ("neighbor_count", "pi_electrons", "atom_type", "chirality")
PHARMACOPHORIC_COMPONENTS = (
    "donor",
    "acceptor",
    "aromatic",
    "halogen",
    "basic",
    "acidic",
)
ECFP_COMPONENTS = (
    "atomic_number",
    "total_degree",
    "total_hydrogens",
    "formal_charge",
    "mass_difference",
    "ring_membership",
)
# All components. Each one has an ``include_<name>`` fingerprint parameter.
# Topological torsion correction is not an invariant component, but an additional
# option for compatibility with RDKit: it subtracts 2 from atom pair codes, as RDKit
# topological torsion fingerprint does. It is kept here, since it is applied when
# computing invariants.
ATOM_INVARIANT_COMPONENTS = (
    *ATOM_PAIR_COMPONENTS,
    *PHARMACOPHORIC_COMPONENTS,
    *ECFP_COMPONENTS,
    "topological_torsion_correction",
)

_ATOM_PAIR_PRESET = frozenset({"neighbor_count", "pi_electrons", "atom_type"})

# Named configurations of components, reproducing the default invariants of RDKit
# fingerprints
ATOM_INVARIANT_PRESETS: dict[str, frozenset[str]] = {
    "ecfp_invariants": frozenset(ECFP_COMPONENTS),
    "atom_pair_invariants": _ATOM_PAIR_PRESET,
    "topological_torsion_invariants": _ATOM_PAIR_PRESET
    | {"topological_torsion_correction"},
    "pharmacophoric_invariants": frozenset(PHARMACOPHORIC_COMPONENTS),
}

# RDKit fingerprint atom invariants, i.e. atomic number and aromaticity packed
# together. RDKit invariant generators cannot be combined, so this preset is not
# built from components, and is computed only by RDKit generator.
RDKIT_INVARIANTS_PRESET = "rdkit_invariants"

ATOM_INVARIANTS_PARAMETER_CONSTRAINTS: dict = {
    "atom_invariants": [
        None,
        StrOptions({*ATOM_INVARIANT_PRESETS, RDKIT_INVARIANTS_PRESET}),
        list,
        tuple,
        set,
        frozenset,
    ],
    **{f"include_{component}": ["boolean"] for component in ATOM_INVARIANT_COMPONENTS},
    "explicit_default_invariants": ["boolean"],
}

# Bit widths of the atom pair code fields, as in RDKit FingerprintUtil.h
_NUM_BRANCH_BITS = 3
_NUM_PI_BITS = 2
_NUM_TYPE_BITS = 4

# Bits of each component in the code returned by RDKit GetAtomPairAtomCode()
_ATOM_PAIR_FIELD_MASKS = {
    "neighbor_count": (1 << _NUM_BRANCH_BITS) - 1,
    "pi_electrons": ((1 << _NUM_PI_BITS) - 1) << _NUM_BRANCH_BITS,
    "atom_type": ((1 << _NUM_TYPE_BITS) - 1) << (_NUM_BRANCH_BITS + _NUM_PI_BITS),
}

# Width of the pharmacophoric bit field. Before it is added, the value from atom
# pair components is multiplied by 2**width, so fields do not overlap.
_PHARMACOPHORIC_FIELD_SIZE = 1 << len(PHARMACOPHORIC_COMPONENTS)

# Atom pair chirality codes, as in RDKit getAtomCode(includeChirality=True). They
# use CIP labels, which, unlike chiral tags, do not depend on atom order. Atoms
# without a CIP label are encoded as 0.
_CIP_CODES = {"R": 1, "S": 2}

_UINT32_MASK = 0xFFFFFFFF

# Standard atomic weights indexed by atomic number, as plain floats. This avoids
# calling RDKit periodic table for every atom.
_STANDARD_ATOMIC_WEIGHTS = tuple(
    GetPeriodicTable().GetAtomicWeight(atomic_num) for atomic_num in range(119)
)

# Type of a molecule-level step: (mol, atoms, carriers) -> new carriers
_Step = Callable[[Mol, list[Atom], list[int]], list[int]]
# Type of an atom-level step: (atom, carrier) -> new carrier
_Extractor = Callable[[Atom, int], int]


class AtomInvariants(NamedTuple):
    """
    Atom invariants selected for a fingerprint, with objects computing them. Holds
    RDKit objects, so it must be created in ``_calculate_fingerprint()``.

    Attributes
    ----------
    components : frozenset of str
        Components actually used.

    generator : RDKit atom invariants generator or None
        Generator to pass to RDKit as ``atomInvariantsGenerator``. None means
        the default invariants of RDKit fingerprint generator, or custom invariants.

    function : Callable[[Mol], list[int]] or None
        Function computing custom invariants in Python, if no RDKit generator
        computes selected components.
    """

    components: frozenset[str]
    generator: Any
    function: Callable[[Mol], list[int]] | None

    @property
    def uses_chirality(self) -> bool:
        """
        Whether chirality is used. RDKit atom pair and topological torsion generators
        need it as ``includeChirality``, so that it matches the invariants.
        """
        return "chirality" in self.components

    def fingerprint_kwargs(self, mol: Mol) -> dict[str, Any]:
        """
        Keyword arguments for RDKit fingerprint functions, computed for a molecule.
        """
        if self.function is None:
            return {}
        return {"customAtomInvariants": self.function(mol)}


class AtomInvariantsMixin:
    """
    Mixin adding configurable atom invariants to RDKit-based fingerprints. It must
    precede ``BaseFingerprintTransformer`` in base classes, since it extends
    parameter validation.

    Inheriting classes need ``atom_invariants``, ``use_pharmacophoric_invariants``
    and ``include_<component>`` parameters. Components are selected, in order of
    precedence, by:

    1. deprecated ``use_pharmacophoric_invariants=True``, selecting pharmacophoric
       invariants. It cannot be used together with non-default ``atom_invariants``.
    2. ``atom_invariants``, if not ``None``: a preset name or a collection of
       component names. ``"rdkit_invariants"`` preset is not built from components,
       it always uses RDKit fingerprint atom invariants generator.
    3. ``include_<component>`` parameters, otherwise. Their defaults reproduce
       the default invariants of a given fingerprint.

    Lower-priority ``include_<component>`` parameters are ignored.

    If ``explicit_default_invariants`` is True, invariants are always computed in
    Python, even if RDKit generators compute selected components. It has no effect
    for ``"rdkit_invariants"`` preset.

    Topological torsion correction is dropped if it would have no effect (without
    atom pair components), or would overflow invariant values (with pharmacophoric
    components and without ECFP components, in which case a warning is raised).

    Attributes
    ----------
    _builtin_atom_invariants : tuple of frozenset
        Component sets that the RDKit fingerprint generator computes by default,
        and that no RDKit atom invariants generator computes.

    _atom_invariant_flags : tuple of str
        Components with an ``include_<component>`` parameter in this class.

    _default_atom_invariants : str or None
        Default value of ``atom_invariants`` parameter in this class.
    """

    atom_invariants: str | Collection[str] | None
    use_pharmacophoric_invariants: bool
    explicit_default_invariants: bool

    _builtin_atom_invariants: tuple[frozenset[str], ...] = ()
    _atom_invariant_flags: tuple[str, ...] = ATOM_INVARIANT_COMPONENTS
    _default_atom_invariants: str | None = None

    def _validate_params(self) -> None:
        super()._validate_params()  # type: ignore[misc]

        if self.use_pharmacophoric_invariants:
            if self.atom_invariants != self._default_atom_invariants:
                raise InvalidParameterError(
                    f"The use_pharmacophoric_invariants parameter of "
                    f"{self.__class__.__name__} cannot be used together with "
                    f"atom_invariants, got: atom_invariants={self.atom_invariants!r}. "
                    f'Use atom_invariants="pharmacophoric_invariants" instead.'
                )
            warnings.warn(
                "The use_pharmacophoric_invariants parameter is deprecated and will "
                'be removed in a future version. Use atom_invariants="'
                'pharmacophoric_invariants" instead.',
                FutureWarning,
                stacklevel=_find_user_stack_level(),
            )

        if self.atom_invariants is not None and not isinstance(
            self.atom_invariants, str
        ):
            invalid = [
                name
                for name in self.atom_invariants
                if name not in ATOM_INVARIANT_COMPONENTS
            ]
            if invalid:
                raise InvalidParameterError(
                    f"The atom_invariants parameter of {self.__class__.__name__} "
                    f"got unknown invariant names: {invalid}. Valid names are: "
                    f"{sorted(ATOM_INVARIANT_COMPONENTS)}"
                )

        if self._uses_rdkit_invariants():
            return

        selected = self._select_atom_invariants()
        if not _drop_unusable_torsion_correction(selected):
            raise InvalidParameterError(
                f"No atom invariant components are selected for "
                f"{self.__class__.__name__}, got: {sorted(selected)}. Topological "
                f"torsion correction alone is not enough, since it only modifies atom "
                f"pair components. Pass a non-empty atom_invariants, or set at least "
                f"one include_* invariant parameter to True."
            )
        if _has_overflowing_torsion_correction(selected):
            warnings.warn(
                f"Topological torsion correction cannot be used together with both "
                f"atom pair and pharmacophoric atom invariant components, without "
                f"ECFP components, in {self.__class__.__name__}, since it would "
                f"overflow invariant values. It will be ignored. To silence this "
                f"warning, set include_topological_torsion_correction=False, or "
                f'remove "topological_torsion_correction" from atom_invariants.',
                UserWarning,
                stacklevel=_find_user_stack_level(),
            )

    def _uses_rdkit_invariants(self) -> bool:
        return (
            not self.use_pharmacophoric_invariants
            and self.atom_invariants == RDKIT_INVARIANTS_PRESET
        )

    def _select_atom_invariants(self) -> frozenset[str]:
        """
        Return components selected by parameters, following their precedence. Not
        used for ``"rdkit_invariants"`` preset, which has no components.
        """
        if self.use_pharmacophoric_invariants:
            return ATOM_INVARIANT_PRESETS["pharmacophoric_invariants"]
        if isinstance(self.atom_invariants, str):
            return ATOM_INVARIANT_PRESETS[self.atom_invariants]
        if self.atom_invariants is not None:
            return frozenset(self.atom_invariants)

        # truthiness, not identity, so that e.g. NumPy booleans also work
        return frozenset(
            component
            for component in self._atom_invariant_flags
            if getattr(self, f"include_{component}")
        )

    def _get_atom_invariants(self) -> AtomInvariants:
        """
        Resolve atom invariant components, and select the fastest way of computing
        them: RDKit fingerprint generator defaults, RDKit atom invariants generator,
        or a Python function. With ``explicit_default_invariants``, the Python
        function is always used, except for ``"rdkit_invariants"`` preset. Must be
        called inside ``_calculate_fingerprint()``, since RDKit objects cannot be
        pickled.
        """
        if self._uses_rdkit_invariants():
            from rdkit.Chem.rdFingerprintGenerator import GetRDKitAtomInvGen

            return AtomInvariants(frozenset(), GetRDKitAtomInvGen(), None)

        components = _drop_unusable_torsion_correction(self._select_atom_invariants())

        if not self.explicit_default_invariants:
            if components in self._builtin_atom_invariants:
                return AtomInvariants(components, None, None)

            generator = get_rdkit_atom_invariants_generator(components)
            if generator is not None:
                return AtomInvariants(components, generator, None)

        return AtomInvariants(
            components, None, create_atom_invariants_function(components)
        )


def _has_overflowing_torsion_correction(components: frozenset[str]) -> bool:
    """
    Check if topological torsion correction is selected together with atom pair and
    pharmacophoric components, but without ECFP components. The correction makes
    atom pair codes below 2 wrap around to almost ``2**32``, and the pharmacophoric
    field is then packed above them, which gives values not fitting in uint32 that
    RDKit rejects. ECFP components are hashed afterwards, which brings values back
    to uint32, so they prevent the overflow.
    """
    return (
        "topological_torsion_correction" in components
        and not components.isdisjoint(ATOM_PAIR_COMPONENTS)
        and not components.isdisjoint(PHARMACOPHORIC_COMPONENTS)
        and components.isdisjoint(ECFP_COMPONENTS)
    )


def _find_user_stack_level() -> int:
    """
    Return ``stacklevel`` for ``warnings.warn()`` pointing at the first frame
    outside of scikit-fingerprints and scikit-learn, i.e. at user code. The call
    depth differs between ``fit()`` and ``transform()``, and between fingerprints,
    so a constant would not work.
    """
    import sklearn

    import skfp

    library_dirs = tuple(
        os.path.dirname(module.__file__)
        for module in (skfp, sklearn)
        if module.__file__
    )
    frame: FrameType | None = sys._getframe(1)
    level = 1
    while frame is not None and frame.f_code.co_filename.startswith(library_dirs):
        frame = frame.f_back
        level += 1
    return level


def _drop_unusable_torsion_correction(components: frozenset[str]) -> frozenset[str]:
    """
    Remove topological torsion correction if it would overflow invariant values, or
    would have no effect, since it modifies only atom pair components. The latter
    also lets RDKit generators be used, e.g. for ECFP invariants with the correction.
    """
    if _has_overflowing_torsion_correction(components) or components.isdisjoint(
        ATOM_PAIR_COMPONENTS
    ):
        return components - {"topological_torsion_correction"}
    return components


def get_rdkit_atom_invariants_generator(components: frozenset[str]) -> Any:
    """
    Return RDKit atom invariants generator computing exactly given components, or
    None if there is no such generator.
    """
    from rdkit.Chem.rdFingerprintGenerator import (
        GetAtomPairAtomInvGen,
        GetMorganAtomInvGen,
        GetMorganFeatureAtomInvGen,
    )

    ecfp = ATOM_INVARIANT_PRESETS["ecfp_invariants"]

    # includeRingMembership is passed explicitly, since it has no default value
    # in newer RDKit versions
    generator_factories: dict[frozenset[str], Callable[[], Any]] = {
        ecfp: lambda: GetMorganAtomInvGen(includeRingMembership=True),
        ecfp - {"ring_membership"}: lambda: GetMorganAtomInvGen(
            includeRingMembership=False
        ),
        ATOM_INVARIANT_PRESETS["pharmacophoric_invariants"]: GetMorganFeatureAtomInvGen,
        _ATOM_PAIR_PRESET: lambda: GetAtomPairAtomInvGen(includeChirality=False),
        _ATOM_PAIR_PRESET | {"chirality"}: lambda: GetAtomPairAtomInvGen(
            includeChirality=True
        ),
    }

    factory = generator_factories.get(components)
    return factory() if factory is not None else None


def hash_combine(seed: int, value: int) -> int:
    """
    Combine ``value`` into ``seed`` like ``boost::hash_combine`` on uint32, as
    in RDKit ``MorganAtomInvGenerator``.

    Parameters
    ----------
    seed : int
        Current hash value. Only its lowest 32 bits are used.

    value : int
        Value to mix in. Negative values are taken as their 32-bit two's
        complement.

    Returns
    -------
    seed : int
        New hash value in range ``[0, 2**32)``.
    """
    seed = seed & _UINT32_MASK
    value = value & _UINT32_MASK
    seed ^= (
        value + 0x9E3779B9 + ((seed << 6) & _UINT32_MASK) + (seed >> 2)
    ) & _UINT32_MASK
    return seed & _UINT32_MASK


def create_atom_invariants_function(
    components: Collection[str],
) -> Callable[[Mol], list[int]]:
    """
    Create a function computing atom invariants from selected components.

    The returned function takes a whole molecule, since pharmacophoric features
    are computed for the entire molecule by RDKit ``GetFeatureInvariants``. Its
    output is meant for the ``customAtomInvariants`` argument of RDKit fingerprint
    generators.

    Each atom has an integer carrier, starting at 0. Enabled families are applied
    in a fixed order: atom pair, pharmacophoric, ECFP. A family is skipped if none
    of its components is enabled.

    **Atom pair** components select bit fields of the atom code computed by RDKit
    ``GetAtomPairAtomCode``, as used by RDKit ``AtomPairAtomInvGenerator``.

    ==========  ====================  =========================================
    Bits        Component             Value
    ==========  ====================  =========================================
    [0, 3)      ``neighbor_count``    ``atom.GetDegree() % 7``
    [3, 5)      ``pi_electrons``      number of pi electrons ``% 3``
    [5, 9)      ``atom_type``         index in RDKit ``atomNumberTypes`` table
    [9, 11)     ``chirality``         CIP label: 0 none, 1 R, 2 S
    ==========  ====================  =========================================

    The modulo values (7 and 3, not 8 and 4) follow RDKit exactly.

    ``topological_torsion_correction`` then subtracts 2 from the carrier modulo
    ``2**32``, as RDKit topological torsion invariant generator does. It has an
    effect only if at least one of the atom pair components is enabled. Combined with
    pharmacophoric components and without ECFP components, it gives values above
    ``2**32`` that RDKit rejects. This function does not guard against it,
    fingerprint classes drop the correction in that case.

    **Pharmacophoric** components select bits of RDKit ``GetFeatureInvariants``
    output, one bit per feature family of RDKit default feature definitions:
    donor, acceptor, aromatic, halogen, basic, acidic (bits 0 to 5). If an earlier
    family is enabled, the carrier is first multiplied by 64 (6 bits).

    **ECFP** components are mixed into the carrier with :func:`hash_combine`, as
    in RDKit ``MorganAtomInvGenerator``, using the carrier from earlier families
    as the hash seed.

    ===================  ======================================================
    Component            Value hashed
    ===================  ======================================================
    ``atomic_number``    ``atom.GetAtomicNum()``
    ``total_degree``     ``atom.GetTotalDegree()``
    ``total_hydrogens``  ``atom.GetTotalNumHs(includeNeighbors=True)``
    ``formal_charge``    ``atom.GetFormalCharge()``
    ``mass_difference``  ``int(atom.GetMass() - standard atomic weight)``
    ``ring_membership``  1 if the atom is in a ring, otherwise nothing is hashed
    ===================  ======================================================

    Parameters
    ----------
    components : collection of str
        Names of enabled components.

    Returns
    -------
    function : Callable[[Mol], list[int]]
        Function returning one invariant per atom, in atom index order. With
        no component enabled, every invariant is 0.
    """
    components = frozenset(components)
    unknown = components - set(ATOM_INVARIANT_COMPONENTS)
    if unknown:
        raise ValueError(f"Unknown atom invariant components: {sorted(unknown)}")

    # Steps applied in order to carriers of all atoms in a molecule. Components are
    # selected here, once, so computing invariants does not check them for each atom.
    steps: list[_Step] = []

    if not components.isdisjoint(ATOM_PAIR_COMPONENTS):
        steps.extend(_create_atom_pair_steps(components))

    if not components.isdisjoint(PHARMACOPHORIC_COMPONENTS):
        if steps:
            steps.append(_shift_carriers(_PHARMACOPHORIC_FIELD_SIZE))
        steps.append(_create_pharmacophoric_step(components))

    if not components.isdisjoint(ECFP_COMPONENTS):
        # ECFP components are hashed, using earlier carrier as a seed, so no shift
        steps.append(_apply_per_atom(_select_extractors(_ECFP_EXTRACTORS, components)))

    def atom_invariants_function(mol: Mol) -> list[int]:
        atoms = list(mol.GetAtoms())
        carriers = [0] * len(atoms)
        for step in steps:
            carriers = step(mol, atoms, carriers)
        return carriers

    return atom_invariants_function


def _create_atom_pair_steps(components: frozenset[str]) -> list[_Step]:
    """
    Create molecule-level steps computing atom pair invariant components.

    Neighbor count, pi electrons and atom type are taken from a single RDKit
    ``GetAtomPairAtomCode`` call per atom, keeping only bits of selected components.
    Chirality is added separately, since RDKit would assign CIP labels for each atom,
    while here they are assigned once per molecule.
    """
    code_mask = 0
    for name, mask in _ATOM_PAIR_FIELD_MASKS.items():
        if name in components:
            code_mask |= mask

    extractors: list[_Extractor] = []
    if code_mask:
        extractors.append(
            lambda atom, carrier: carrier | (GetAtomPairAtomCode(atom) & code_mask)
        )
    if "chirality" in components:
        extractors.append(_CHIRALITY_EXTRACTOR)
    if "topological_torsion_correction" in components:
        # must be the last one, applied to the whole atom code
        extractors.append(_TOPOLOGICAL_TORSION_CORRECTION_EXTRACTOR)

    extractors_step = _apply_per_atom(extractors)
    if "chirality" in components:
        # CIP labels must be assigned once per molecule, before atoms are read
        return [_assign_cip_labels, extractors_step]
    return [extractors_step]


def _select_extractors(
    extractors: dict[str, _Extractor], components: frozenset[str]
) -> list[_Extractor]:
    """
    Select extractors of enabled components, keeping the order of ``extractors``.
    """
    return [extractor for name, extractor in extractors.items() if name in components]


def _create_pharmacophoric_step(components: frozenset[str]) -> _Step:
    """
    Create a molecule-level step adding selected bits of RDKit
    ``GetFeatureInvariants`` output to carriers.
    """
    feature_mask = 0
    for bit, name in enumerate(PHARMACOPHORIC_COMPONENTS):
        if name in components:
            feature_mask |= 1 << bit

    # with all bits selected, raw GetFeatureInvariants output is used
    if feature_mask == _PHARMACOPHORIC_FIELD_SIZE - 1:
        get_features = lambda mol: list(GetFeatureInvariants(mol))
    else:
        get_features = lambda mol: [
            feature & feature_mask for feature in GetFeatureInvariants(mol)
        ]

    return lambda mol, _atoms, carriers: [
        feature + carrier
        for feature, carrier in zip(get_features(mol), carriers, strict=True)
    ]


def _apply_per_atom(extractors: list[_Extractor]) -> _Step:
    """
    Create a molecule-level step applying ``extractors`` to each atom in order.
    """

    def apply(_mol: Mol, atoms: list[Atom], carriers: list[int]) -> list[int]:
        result = []
        for atom, carrier in zip(atoms, carriers, strict=True):
            for extractor in extractors:
                carrier = extractor(atom, carrier)
            result.append(carrier)
        return result

    return apply


def _shift_carriers(factor: int) -> _Step:
    """
    Create a molecule-level step multiplying every carrier by ``factor``.
    """
    return lambda _mol, _atoms, carriers: [carrier * factor for carrier in carriers]


def _assign_cip_labels(mol: Mol, atoms: list[Atom], carriers: list[int]) -> list[int]:
    """
    Molecule-level step assigning CIP labels if needed, as RDKit ``getAtomCode()``
    does. Carriers are returned unchanged.
    """
    from rdkit.Chem import GetUseLegacyStereoPerception
    from rdkit.Chem.rdCIPLabeler import AssignCIPLabels

    # with legacy stereo perception, labels are assigned when parsing molecules
    if (
        not GetUseLegacyStereoPerception()
        and not mol.HasProp("_CIPComputed")
        and any(atom.GetChiralTag() != ChiralType.CHI_UNSPECIFIED for atom in atoms)
    ):
        AssignCIPLabels(mol)

    return carriers


def _get_cip_code(atom: Atom) -> str:
    return atom.GetProp("_CIPCode") if atom.HasProp("_CIPCode") else ""


# Extractors of invariant components, as (atom, carrier) -> new carrier functions.
# Dictionary order is the order of application.

_CHIRALITY_EXTRACTOR: _Extractor = lambda atom, carrier: (
    carrier
    | (
        _CIP_CODES.get(_get_cip_code(atom), 0)
        << (_NUM_BRANCH_BITS + _NUM_PI_BITS + _NUM_TYPE_BITS)
    )
)

# RDKit subtracts in uint32, so codes below 2 (e.g. lone boron, code 0) wrap around.
# The mask reproduces this and keeps the value non-negative, which RDKit requires for
# custom invariants.
_TOPOLOGICAL_TORSION_CORRECTION_EXTRACTOR: _Extractor = lambda _atom, carrier: (
    (carrier - 2) & _UINT32_MASK
)

_ECFP_EXTRACTORS: dict[str, _Extractor] = {
    "atomic_number": lambda atom, carrier: hash_combine(carrier, atom.GetAtomicNum()),
    "total_degree": lambda atom, carrier: hash_combine(carrier, atom.GetTotalDegree()),
    # includeNeighbors=True also counts hydrogens stored as explicit atoms
    "total_hydrogens": lambda atom, carrier: hash_combine(
        carrier, atom.GetTotalNumHs(includeNeighbors=True)
    ),
    "formal_charge": lambda atom, carrier: hash_combine(
        carrier, atom.GetFormalCharge()
    ),
    # int() truncates toward zero, as in RDKit
    "mass_difference": lambda atom, carrier: hash_combine(
        carrier,
        int(atom.GetMass() - _STANDARD_ATOMIC_WEIGHTS[atom.GetAtomicNum()]),
    ),
    # only ring atoms get a value hashed in, other atoms keep their carrier
    "ring_membership": lambda atom, carrier: (
        hash_combine(carrier, 1) if atom.IsInRing() else carrier
    ),
}
