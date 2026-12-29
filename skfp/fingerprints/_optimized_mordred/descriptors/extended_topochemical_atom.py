from functools import cache

import numpy as np
from rdkit.Chem import Atom, BondType, RWMol

from skfp.fingerprints._optimized_mordred.descriptors.ring_count import RingSets
from skfp.fingerprints._optimized_mordred.utils.atomic_properties import (
    _N_OUTER_ELECS,
    BOND_ORDERS,
    AtomicProperties,
)
from skfp.fingerprints._optimized_mordred.utils.graph_matrix import DistanceMatrix
from skfp.fingerprints._optimized_mordred.utils.periodic_table import (
    ELEMENT_PERIOD,
    NUM_ELEMENTS,
)

"""
This code has been adapted from the BSD-licensed mordred-community library.
https://github.com/JacksonBurns/mordred-community

See skfp/fingerprints/data/mordred-community_bsd_license.txt for the license text.
"""


FEATURE_NAMES = [
    "ETA alpha",
    "mean ETA alpha",
    "ETA shape p",
    "ETA shape y",
    "ETA shape x",
    "ETA beta",
    "mean ETA beta",
    "ETA beta s",
    "mean ETA beta s",
    "ETA beta ns",
    "mean ETA beta ns",
    "ETA beta ns d",
    "mean ETA beta ns d",
    "ETA eta",
    "mean ETA eta",
    "ETA eta L",
    "mean ETA eta L",
    "ETA eta R",
    "mean ETA eta R",
    "ETA eta RL",
    "mean ETA eta RL",
    "ETA eta F",
    "mean ETA eta F",
    "ETA eta FL",
    "mean ETA eta FL",
    "ETA eta B",
    "mean ETA eta B",
    "ETA eta BR",
    "mean ETA eta BR",
    "ETA dAlpha A",
    "ETA dAlpha B",
    "ETA epsilon 1",
    "ETA epsilon 2",
    "ETA epsilon 3",
    "ETA epsilon 4",
    "ETA epsilon 5",
    "ETA dEpsilon A",
    "ETA dEpsilon B",
    "ETA dEpsilon C",
    "ETA dEpsilon D",
    "ETA dBeta",
    "mean ETA dBeta",
    "ETA psi 1",
    "ETA dPsi A",
    "ETA dPsi B",
]


def calc(
    kekulized_bond_types: np.ndarray,
    kekulized_bond_types_hydrogens: np.ndarray,
    props: AtomicProperties,
    props_hydrogens: AtomicProperties,
    distance_matrix: DistanceMatrix,
    rings: RingSets,
    n_frags: int,
) -> np.ndarray:
    """
    Compute extended topochemical atom (ETA) descriptors.

    Kekulization changes neither the atoms nor the skeleton, so the properties and
    the distances of the hydrogen-suppressed molecule apply to the kekulized one as
    well; only the bond types, which the beta indices read, are different.
    """
    # ETA descriptors require a connected molecule
    if n_frags != 1:
        return np.full(len(FEATURE_NAMES), np.nan, dtype=np.float32)

    num_atoms = props.num_atoms
    ring_count = rings.num_rings

    # atomic properties
    atomic_nums = props.atomic_nums
    core_counts, epsilons = _CORE_COUNTS[atomic_nums], _EPSILONS[atomic_nums]
    degrees = props.degrees
    # the alkane reference drops hydrogen atoms and their bonds, so it holds only the
    # heavy atoms; one surviving RemoveHs (isotope, hydride) would count as a carbon
    is_heavy = ~props.is_hydrogen
    alkane_degrees = props.vertex_degree[is_heavy]

    gamma, beta_sigma, beta_non_sigma, beta_delta = _beta_and_gamma(
        props, kekulized_bond_types, rings.is_in_ring, core_counts, epsilons
    )

    core_count = core_counts.sum()
    core_count_mean = core_count / num_atoms

    # ETA shape p/y/x: fraction of total core count from atoms of degree 1/3/4
    shape = np.array(
        [core_counts[degrees == d].sum() / (core_count or np.nan) for d in (1, 3, 4)]
    )

    # ETA VEM counts (sums and averages of beta / beta_s / beta_ns / beta_ns_d)
    vem_beta_s = beta_sigma.sum() / 2.0
    vem_beta_ns = beta_non_sigma.sum() / 2.0 + beta_delta.sum()
    vem_beta_ns_d = beta_delta.sum()
    vem_beta = vem_beta_s + vem_beta_ns
    eta_vem_counts = np.array(
        [
            vem_beta,
            vem_beta / num_atoms,
            vem_beta_s,
            vem_beta_s / num_atoms,
            vem_beta_ns,
            vem_beta_ns / num_atoms,
            vem_beta_ns_d,
            vem_beta_ns_d / num_atoms,
        ],
    )

    # composite + functionality indices, which compare the molecule with its alkane
    # reference: the same skeleton with every atom a carbon and every bond single
    gamma_alkane = _alkane_gamma(alkane_degrees, degrees)
    atom_pairs = _AtomPairs(distance_matrix.matrix)
    if gamma_alkane is None:
        atom_pairs_alkane = None
    elif is_heavy.all():
        # the reference has the same atoms, so the same pairs
        atom_pairs_alkane = atom_pairs
    else:
        # hydrogens are terminal, so no heavy-atom distance runs through one
        atom_pairs_alkane = _AtomPairs(
            distance_matrix.matrix[np.ix_(is_heavy, is_heavy)]
        )
    eta_composite = _composite_and_functionality(
        gamma, atom_pairs, gamma_alkane, atom_pairs_alkane, num_atoms
    )

    eta_branching = _branching_indices(eta_composite[6], ring_count, num_atoms)

    # ETA delta alpha
    if gamma_alkane is None:
        eta_delta_alpha = np.array([np.nan, np.nan])
    else:
        core_count_alkane = len(alkane_degrees) * _CARBON_CORE_COUNT
        d_a = max((core_count - core_count_alkane) / num_atoms, 0.0)
        d_b = max((core_count_alkane - core_count) / num_atoms, 0.0)
        eta_delta_alpha = np.array([d_a, d_b])

    # Mordred builds the alkane reference of epsilon 3 from the hydrogen-explicit
    # molecule, so it gives up when some atom has more than four neighbors there,
    # hydrogens included, e.g. a phosphine [PH] bonded to four carbons
    has_alkane_hydrogens_reference = (
        gamma_alkane is not None
        and props_hydrogens.degrees.max(initial=0) <= _MAX_CARBON_DEGREE
    )
    eta_epsilon_values = _epsilon_values(
        epsilons,
        props_hydrogens,
        _alkane_hydrogens_mean_epsilon(alkane_degrees)
        if has_alkane_hydrogens_reference
        else np.nan,
        _saturated_mean_epsilon(props_hydrogens, kekulized_bond_types_hydrogens),
    )

    # ETA delta beta
    delta_beta = vem_beta_ns - vem_beta_s
    eta_delta_beta = np.array([delta_beta, delta_beta / num_atoms])

    # ETA psi
    psi = core_count / (num_atoms * eta_epsilon_values[1])
    eta_psi = np.array([psi, max(0.714 - psi, 0.0), max(psi - 0.714, 0.0)])

    values = np.concatenate(
        [
            [core_count, core_count_mean],
            shape,
            eta_vem_counts,
            eta_composite,
            eta_branching,
            eta_delta_alpha,
            eta_epsilon_values,
            eta_delta_beta,
            eta_psi,
        ],
        dtype=np.float32,
    )
    return values


def _core_counts_and_epsilons(atomic_nums: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Core count alpha and epsilon of every atom, both of which follow from the
    atomic number alone.
    """
    outer_elecs = _N_OUTER_ELECS[atomic_nums]

    # hydrogens have no core electrons, so their alpha is 0 by definition (and the
    # general formula would divide by zero, since their period is 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        alphas = (atomic_nums - outer_elecs) / (
            outer_elecs * (ELEMENT_PERIOD.lookup(atomic_nums) - 1)
        )
    core_counts = np.where(atomic_nums == 1, 0.0, alphas)
    epsilons = 0.3 * outer_elecs - core_counts

    # kept in double precision: the sigma beta rule compares the gap between two
    # epsilons against 0.3, and a bond can sit exactly on it, as an N-Cr one does
    return core_counts, epsilons


# core count and epsilon of every element, so that a molecule looks its atoms up
# rather than recomputing the formula for each of them
_CORE_COUNTS, _EPSILONS = _core_counts_and_epsilons(np.arange(NUM_ELEMENTS))


def _beta_and_gamma(
    props: AtomicProperties,
    bond_types: np.ndarray,
    is_in_ring: np.ndarray,
    core_counts: np.ndarray,
    epsilons: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute per-atom sigma, non-sigma, and delta beta contributions and gamma.

    The bond types are those of the kekulized molecule, where the aromatic bonds
    have become single and double ones while keeping their aromatic flag.
    """
    begins, ends = props.bond_begin_idxs, props.bond_end_idxs
    is_hydrogen = props.is_hydrogen
    epsilon_gaps = np.abs(epsilons[begins] - epsilons[ends])

    # sigma contribution, which an atom takes from a bond leading to a heavy atom;
    # a hydrogen surviving RemoveHs still takes it from its own heavy neighbor
    sigma_weights = np.where(epsilon_gaps <= 0.3, 0.5, 0.75)
    beta_sigma = props.sum_over_bonds(
        sigma_weights * ~is_hydrogen[ends], sigma_weights * ~is_hydrogen[begins]
    )

    # non-sigma (pi / aromatic) bond contribution, which an atom only takes from a
    # bond leading to a heavy atom

    # a triple bond holds two pi bonds, any other multiple bond one
    pi_bonds = np.where(bond_types == int(BondType.TRIPLE), 2.0, 1.0)
    # an aromatic bond counts double, and one between unlike atoms counts one and a half
    weights = np.where(
        props.bond_is_aromatic, 2.0, np.where(epsilon_gaps > 0.3, 1.5, 1.0)
    )
    non_sigma = np.where(bond_types == int(BondType.SINGLE), 0.0, weights * pi_bonds)

    beta_non_sigma = props.sum_over_bonds(
        non_sigma * ~is_hydrogen[ends], non_sigma * ~is_hydrogen[begins]
    )

    beta_delta = _beta_delta(props, bond_types, is_in_ring)

    beta = beta_sigma + beta_non_sigma + beta_delta
    with np.errstate(divide="ignore", invalid="ignore"):
        gamma = np.where(beta == 0.0, np.nan, core_counts / beta)

    return gamma, beta_sigma, beta_non_sigma, beta_delta


def _beta_delta(
    props: AtomicProperties, bond_types: np.ndarray, is_in_ring: np.ndarray
) -> np.ndarray:
    """
    Lone-pair (delta) contribution: 0.5 for an acyclic atom with lone pairs that is
    adjacent to an aromatic neighbor, otherwise 0.
    """
    # RDKit's total valence: the bonds an atom has, plus its hydrogens; a dative
    # bond counts toward the atom it points to only
    bond_orders = BOND_ORDERS[bond_types]
    is_dative = bond_types == int(BondType.DATIVE)
    valences = props.total_num_hs + props.sum_over_bonds(
        np.where(is_dative, 0.0, bond_orders), bond_orders
    )
    has_lone_pairs = props.outer_electrons - valences > 0

    aromatic_neighbors = props.count_neighbors(props.is_aromatic)
    eligible = (
        ~props.is_aromatic & ~is_in_ring & has_lone_pairs & (aromatic_neighbors > 0)
    )
    return np.where(eligible, 0.5, 0.0)


class _AtomPairs:
    """
    Every unordered pair of atoms, with its squared distance and whether it is
    bonded, shared by the composite indices of the molecule and its alkane
    reference when the two have the same atoms.
    """

    def __init__(self, dists: np.ndarray):
        self.upper_i, self.upper_j = np.triu_indices(dists.shape[0], k=1)
        distances = dists[self.upper_i, self.upper_j]
        self.squared_distances = distances**2
        self.is_bonded = distances == 1.0


def _composite_index_pair(gamma: np.ndarray, pairs: _AtomPairs) -> tuple[float, float]:
    """
    ETA composite index, returning (non_local, local) together.

    ``non_local = sum_{i<j} sqrt(gamma_i gamma_j / r_ij^2)`` and ``local`` is the
    same sum restricted to bonded pairs (``r_ij == 1``).
    """
    terms = np.sqrt(
        gamma[pairs.upper_i] * gamma[pairs.upper_j] / pairs.squared_distances
    )
    non_local = terms.sum()
    local = terms[pairs.is_bonded].sum()
    return float(non_local), float(local)


def _composite_and_functionality(
    gamma: np.ndarray,
    atom_pairs: _AtomPairs,
    gamma_alkane: np.ndarray | None,
    atom_pairs_alkane: _AtomPairs | None,
    num_atoms: int,
) -> np.ndarray:
    """
    ETA composite and functionality index descriptors.

    Reference-alkane values (and the functionality indices derived from them)
    are NaN when the reference alkane could not be built.
    """
    regular_non_local, regular_local = _composite_index_pair(gamma, atom_pairs)
    regular_non_local_avg = regular_non_local / num_atoms
    regular_local_avg = regular_local / num_atoms

    # the pairs of the reference exist exactly when the reference does
    if gamma_alkane is None or atom_pairs_alkane is None:
        alkane_non_local = alkane_non_local_avg = np.nan
        alkane_local = alkane_local_avg = np.nan
    else:
        alkane_non_local, alkane_local = _composite_index_pair(
            gamma_alkane, atom_pairs_alkane
        )
        # an empty reference, as for a hydrogen molecule, has no atoms to average
        # over, which leaves Mordred's averages undefined too
        num_atoms_alkane = gamma_alkane.shape[0] or np.nan
        alkane_non_local_avg = alkane_non_local / num_atoms_alkane
        alkane_local_avg = alkane_local / num_atoms_alkane

    functionality_non_local = alkane_non_local - regular_non_local
    functionality_local = alkane_local - regular_local

    return np.array(
        [
            regular_non_local,
            regular_non_local_avg,
            regular_local,
            regular_local_avg,
            alkane_non_local,
            alkane_non_local_avg,
            alkane_local,
            alkane_local_avg,
            functionality_non_local,
            functionality_non_local / num_atoms,
            functionality_local,
            functionality_local / num_atoms,
        ],
    )


def _branching_indices(
    composite_index_alkane_local: float, ring_count: int, num_atoms: int
) -> np.ndarray:
    """
    ETA branching index descriptors.
    """
    if num_atoms <= 1:
        return np.full(4, np.nan)

    if num_atoms == 2:
        reference_alkane_branching = 1.0
    else:
        reference_alkane_branching = np.sqrt(2) + 0.5 * (num_atoms - 3)

    non_ring = reference_alkane_branching - composite_index_alkane_local
    ring = non_ring + 0.086 * ring_count

    return np.array([non_ring, non_ring / num_atoms, ring, ring / num_atoms])


def _epsilon_values(
    epsilons: np.ndarray,
    props_hydrogens: AtomicProperties,
    alkane_hydrogens_mean_epsilon: float,
    saturated_mean_epsilon: float,
) -> np.ndarray:
    """
    ETA epsilon and epsilon delta descriptors.

    Types 3 and 4 (and the epsilon deltas derived from them) are NaN when the
    respective reference variant does not exist.
    """
    eps_hydrogens = _EPSILONS[props_hydrogens.atomic_nums]

    eps_1 = eps_hydrogens.mean()
    eps_2 = epsilons.mean()
    eps_3 = alkane_hydrogens_mean_epsilon
    eps_4 = saturated_mean_epsilon

    # heavy atoms and hydrogens bonded to heteroatoms, on the H-explicit molecule.
    # Deliberate deviation: Mordred tests only ``GetNeighbors()[0]``, which for a
    # hydrogen with several bonds comes down to bond ordering. They differ only
    # there, e.g. ETA epsilon 5 of [Fe][H-]C is 1.175 here against Mordred's 0.883.
    is_hydrogen = props_hydrogens.is_hydrogen
    is_carbon = props_hydrogens.is_carbon
    bonded_to_carbon = props_hydrogens.count_neighbors(is_carbon) > 0
    eps_5 = eps_hydrogens[~is_hydrogen | ~bonded_to_carbon].mean()

    return np.array(
        [
            eps_1,
            eps_2,
            eps_3,
            eps_4,
            eps_5,
            eps_1 - eps_3,
            eps_1 - eps_4,
            eps_3 - eps_4,
            eps_2 - eps_5,
        ],
    )


# the alkane reference replaces every heavy atom with a carbon, which caps the
# degree it can have, and every bond with a single one
_MAX_CARBON_DEGREE = 4

_CARBON_CORE_COUNT = _CORE_COUNTS[6].item()
_CARBON_EPSILON = _EPSILONS[6].item()
_HYDROGEN_EPSILON = _EPSILONS[1].item()


def _alkane_gamma(alkane_degrees: np.ndarray, degrees: np.ndarray) -> np.ndarray | None:
    """
    Gamma of every atom of the alkane reference: the same skeleton with every atom
    a carbon and every bond single.

    All of its atoms have the same core count and the same epsilon, so every bond
    contributes half a beta unit to both of its atoms and gamma comes out as the
    reciprocal of the degree. ``None`` when the reference does not exist, as some
    atom has more bonds than a carbon can have; as in Mordred, that counts the
    hydrogens the molecule still holds, which the reference itself drops. Without
    any heavy atom, as in a hydrogen molecule, the reference exists, but is empty,
    as in Mordred.
    """
    if degrees.max(initial=0) > _MAX_CARBON_DEGREE:
        return None

    with np.errstate(divide="ignore"):
        # a lone atom has no bonds and therefore no beta to divide by
        return np.where(
            alkane_degrees == 0, np.nan, _CARBON_CORE_COUNT / (0.5 * alkane_degrees)
        )


def _saturated_mean_epsilon(props: AtomicProperties, bond_types: np.ndarray) -> float:
    """
    Mean epsilon over the hydrogen-explicit saturated reference variant.

    That variant keeps every heavy atom and its formal charge, turns carbon-carbon
    bonds into single ones and leaves the rest as they are, then fills the free
    valences with hydrogens. Epsilon depends only on the element, so only how many
    hydrogens end up being added matters, not where they go.
    """
    is_carbon = props.is_carbon
    begins, ends = props.bond_begin_idxs, props.bond_end_idxs
    orders = np.where(is_carbon[begins] & is_carbon[ends], 1.0, BOND_ORDERS[bond_types])

    # hydrogens the molecule still holds, such as a bridging hydride, are dropped
    # together with their bonds, and only re-added where the valences leave room
    is_heavy = ~props.is_hydrogen
    between_heavy = is_heavy[begins] & is_heavy[ends]
    orders = np.where(between_heavy, orders, 0.0)
    # a dative bond counts once, toward the valence of the atom it points to only
    is_dative = bond_types == int(BondType.DATIVE)
    valences = props.sum_over_bonds(
        np.where(is_dative, 0.0, orders), np.where(is_dative, between_heavy, orders)
    )

    atomic_nums = props.atomic_nums[is_heavy]
    num_hydrogens = _implicit_hydrogen_count(
        atomic_nums, props.formal_charges[is_heavy], valences[is_heavy]
    )
    if num_hydrogens is None:
        return np.nan

    epsilons = _EPSILONS[atomic_nums]
    total = epsilons.sum() + num_hydrogens * _HYDROGEN_EPSILON
    return float(total / ((len(atomic_nums) + num_hydrogens) or np.nan))


def _implicit_hydrogen_count(
    atomic_nums: np.ndarray, formal_charges: np.ndarray, valences: np.ndarray
) -> int | None:
    """
    How many hydrogens RDKit would add to fill the free valences, or None if some
    atom has more bonds than RDKit allows it, where sanitization would fail.
    """
    # a bond type without a whole-number order leaves the valences undefined
    if not np.isfinite(valences).all() or (valences != np.round(valences)).any():
        return None

    counts = [
        _implicit_hydrogens(atomic_num, charge, valence)
        for atomic_num, charge, valence in zip(
            atomic_nums.tolist(),
            formal_charges.tolist(),
            valences.astype(np.intp).tolist(),
            strict=True,
        )
    ]
    if min(counts, default=0) < 0:
        return None
    return sum(counts)


@cache
def _implicit_hydrogens(atomic_num: int, charge: int, valence: int) -> int:
    """
    Implicit hydrogens RDKit gives an atom of this element and charge that already
    has the given valence, or -1 where RDKit does not allow that valence.

    RDKit's rules for charged atoms follow the isoelectronic element, with special
    cases such as carbon, so they are read from RDKit itself rather than restated:
    the atom is bonded to dummy atoms, which accept any valence, and its property
    cache is updated as sanitization would.
    """
    mol = RWMol()
    atom = Atom(atomic_num)
    atom.SetFormalCharge(charge)
    atom_idx = mol.AddAtom(atom)
    for _ in range(valence):
        mol.AddBond(atom_idx, mol.AddAtom(Atom(0)), BondType.SINGLE)

    atom = mol.GetAtomWithIdx(atom_idx)
    try:
        atom.UpdatePropertyCache(strict=True)
    except ValueError:
        return -1
    return atom.GetNumImplicitHs()


def _alkane_hydrogens_mean_epsilon(degrees: np.ndarray) -> float:
    """
    Mean epsilon over the hydrogen-explicit alkane reference.

    Its carbons fill their remaining bonds with hydrogens, so only how many atoms of
    either element there are matters, not how they are arranged. An empty reference,
    as for a hydrogen molecule, has no atoms to average over.
    """
    num_carbons = len(degrees)
    if num_carbons == 0:
        return np.nan
    num_hydrogens = num_carbons * _MAX_CARBON_DEGREE - degrees.sum()
    total = num_carbons * _CARBON_EPSILON + num_hydrogens * _HYDROGEN_EPSILON
    return float(total / (num_carbons + num_hydrogens))
