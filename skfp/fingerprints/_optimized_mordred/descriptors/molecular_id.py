import time
from math import sqrt

import numpy as np

from skfp.fingerprints._optimized_mordred.utils.atomic_properties import (
    AtomicProperties,
)
from skfp.fingerprints._optimized_mordred.utils.descriptor_evaluation import (
    DEFAULT_TIMEOUT,
    SearchTimeoutError,
    warn_search_given_up,
)
from skfp.fingerprints._optimized_mordred.utils.periodic_table import (
    HALOGEN_ATOMIC_NUMS,
    NUM_ELEMENTS,
)

"""
Molecular ID descriptors.

This code has been adapted from the BSD-licensed mordred-community library.
https://github.com/JacksonBurns/mordred-community

See skfp/fingerprints/data/mordred-community_bsd_license.txt for the license text.
"""

FEATURE_NAMES = [
    "MID",
    "AMID",
    "MID heteroatoms",
    "AMID heteroatoms",
    "MID carbons",
    "AMID carbons",
    "MID nitrogens",
    "AMID nitrogens",
    "MID oxygens",
    "AMID oxygens",
    "MID halogens",
    "AMID halogens",
]

# the path sum is skipped above this many independent cycles, a fast stand-in for the
# timeout, as simple paths can grow exponentially with them; the limit passes every
# MoleculeNet benchmark molecule (at most 21) and stops only large polycyclic ones
DEFAULT_MAX_NUM_CYCLES = 23

# a path stops being extended once the product of its edge weights reaches this
# limit, as anything longer would contribute less than Mordred's 1e-10 epsilon;
# Mordred spells the same number as int(1 / eps ** 2)
_WEIGHT_PRODUCT_LIMIT = 10**20

# halogen flag per atomic number, for a fast vectorized NumPy lookup
_IS_HALOGEN = np.zeros(NUM_ELEMENTS, dtype=bool)
_IS_HALOGEN[sorted(HALOGEN_ATOMIC_NUMS)] = True


def calc(
    props_regular: AtomicProperties,
    n_frags: int,
    timeout: float = DEFAULT_TIMEOUT,
    max_num_cycles: int = DEFAULT_MAX_NUM_CYCLES,
) -> np.ndarray:
    """
    Molecular ID descriptors, sums of atomic IDs over a selected set of atoms.

    The features come in pairs: a sum over the selected atoms and that same sum
    averaged over the molecule. Selections are all atoms (``MID``), heteroatoms,
    carbons, nitrogens, oxygens and halogens.

    Atomic IDs are undefined for disconnected molecules, so NaN is returned for
    those. They are summed over every simple path of the molecule, which takes
    exponential time, so the sum gets ``timeout`` seconds for the whole molecule
    and NaN is returned when it runs out, or at once for a molecule holding more
    than ``max_num_cycles`` independent cycles.
    """
    if n_frags != 1:
        return np.full(len(FEATURE_NAMES), np.nan, dtype=np.float32)

    try:
        atom_ids = _atom_ids(props_regular, time.monotonic() + timeout, max_num_cycles)
    except SearchTimeoutError as error:
        warn_search_given_up("molecular ID", props_regular.mol, error)
        return np.full(len(FEATURE_NAMES), np.nan, dtype=np.float32)

    atomic_nums = props_regular.atomic_nums
    # a heteroatom here is anything but carbon and hydrogen, unlike the
    # carbon-only definition AtomicProperties.is_hetero uses
    is_hetero = props_regular.is_hetero & ~props_regular.is_hydrogen
    molecular_ids = np.array(
        [
            atom_ids.sum(),  # every atom, so no selection to build
            atom_ids[is_hetero].sum(),
            atom_ids[props_regular.is_carbon].sum(),
            atom_ids[atomic_nums == 7].sum(),  # nitrogen
            atom_ids[atomic_nums == 8].sum(),  # oxygen
            atom_ids[_IS_HALOGEN[atomic_nums]].sum(),
        ]
    )

    # every sum followed by its average over every atom of the molecule, not over
    # the selected ones
    averages = molecular_ids / props_regular.num_atoms
    return np.column_stack([molecular_ids, averages]).ravel().astype(np.float32)


def _atom_ids(
    props: AtomicProperties, deadline: float, max_num_cycles: int
) -> np.ndarray:
    """
    Atomic ID of every atom: one plus half the sum, over all simple paths
    starting at that atom, of the inverse square root of the product of the
    path's edge weights.
    """
    # cyclomatic number of a connected molecule: a spanning tree takes atoms - 1
    # bonds, each remaining bond closes one cycle with it, and every cycle combines
    # these, so this is exactly the number of independent cycles
    num_cycles = props.num_bonds - props.num_atoms + 1
    if num_cycles > max_num_cycles:
        raise SearchTimeoutError(
            f"it holds {num_cycles} independent cycles, past the max_num_cycles "
            f"of {max_num_cycles}"
        )

    # every neighbor paired with the bond weight, the product of the degrees of the
    # two bonded atoms
    degrees = props.degrees
    adjacency = props.neighbor_lists(
        degrees[props.bond_begin_idxs] * degrees[props.bond_end_idxs]
    )
    num_atoms = props.num_atoms
    visited = bytearray(num_atoms)

    return np.fromiter(
        (
            1.0 + _sum_over_paths(adjacency, visited, start, 1, deadline) / 2.0
            for start in range(num_atoms)
        ),
        dtype=np.float64,
        count=num_atoms,
    )


def _sum_over_paths(
    adjacency: list[list[tuple[int, int]]],
    visited: bytearray,
    atom: int,
    weight_product: int,
    deadline: float,
) -> float:
    """
    Sum of the inverse square root of the edge weight product over every simple
    path extending the one that ends at ``atom``.

    Backtracking search: ``visited`` marks the atoms on the current path and is
    cleared on the way out, so each simple path is walked once. The cost is
    exponential in the number of rings, so the search gives up with a
    ``SearchTimeoutError`` once ``deadline`` has passed. Clearing the marks also lets
    a single buffer serve every starting atom.
    """
    if time.monotonic() > deadline:
        raise SearchTimeoutError("the simple path sum ran past its timeout")

    visited[atom] = 1
    total = 0.0

    for neighbor, weight in adjacency[atom]:
        if visited[neighbor]:
            continue

        product = weight_product * weight
        total += 1.0 / sqrt(product)
        # a longer path would only add terms below the epsilon, so stop here
        if product < _WEIGHT_PRODUCT_LIMIT:
            total += _sum_over_paths(adjacency, visited, neighbor, product, deadline)

    visited[atom] = 0
    return total
