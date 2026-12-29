import numpy as np

from skfp.fingerprints._optimized_mordred.utils.atomic_properties import (
    AtomicProperties,
)
from skfp.fingerprints._optimized_mordred.utils.subgraphs import (
    Subgraphs,
    SubgraphsTopology,
)

"""
This code has been adapted from the BSD-licensed mordred-community library.
https://github.com/JacksonBurns/mordred-community

See skfp/fingerprints/data/mordred-community_bsd_license.txt for the license text.
"""

# subgraph classes
CHAIN = "chain"  # closes a cycle, branched or not
PATH = "path"  # acyclic, and no atom joins more than two of its bonds
PATH_CLUSTER = "path_cluster"  # acyclic and branched, some atom joining exactly two
CLUSTER = "cluster"  # acyclic and branched, no atom joining exactly two
SUBGRAPH_TYPES = (CHAIN, PATH, PATH_CLUSTER, CLUSTER)

# The chi families: each covers one subgraph class over a range of orders, and
# whether it is exposed as a plain sum, a mean over the subgraphs, or both.
# The mean variant reads the same sums as the plain one.
_FAMILIES = (
    (CHAIN, range(3, 8), (False,)),
    (CLUSTER, range(3, 7), (False,)),
    (PATH_CLUSTER, range(4, 7), (False,)),
    (PATH, range(8), (False, True)),
)

# Kier-Hall names of the subgraph types
_TYPE_LABELS = {
    CHAIN: "chain",
    CLUSTER: "cluster",
    PATH_CLUSTER: "path-cluster",
    PATH: "path",
}

# the atom weightings the chi indices use, in the order calc() stacks them:
# "simple" weights an atom by its vertex degree, "valence" by its valence vertex degree
_PROPS = ("simple", "valence")

# e.g. "simple chi chain order 3" (Mordred's Xch-3d), "valence chi path-cluster
# order 4" (Xpc-4dv), "mean simple chi path order 2" (AXp-2d)
FEATURE_NAMES = [
    f"{'mean ' if averaged else ''}{prop} chi {_TYPE_LABELS[subgraph_type]} "
    f"order {order}"
    for subgraph_type, orders, averaged_flags in _FAMILIES
    for order in orders
    for averaged in averaged_flags
    for prop in _PROPS
]


def calc(props: AtomicProperties, subgraphs: Subgraphs) -> np.ndarray:
    """
    Chi descriptors, shape ``(n_features,)``.

    Each descriptor sums ``prod(property over the subgraph atoms) ** -0.5`` over the
    subgraphs of one order and class. Both properties are summed in the same pass
    over each set of subgraphs, since the two differ only in what they weigh the
    same atoms by, and the averaged families reuse the sums of their plain ones.
    """
    # one row per weighting, in _PROPS order, so that a row of the sums below lines
    # up with the feature name that reads it
    prop_vals = np.stack(
        [props.vertex_degree.astype(float), props.valence_vertex_degree]
    )

    # products over the atoms of every subgraph of an order, filled on first use and
    # shared by the classes of that order, which only pick different subgraphs
    order_products: dict[int, np.ndarray] = {}

    values = []
    # properties with negative values end up as NaNs
    with np.errstate(divide="ignore", invalid="ignore"):
        for subgraph_type, orders, averaged_flags in _FAMILIES:
            for order in orders:
                products = _subgraph_prop_products(
                    subgraphs, order, subgraph_type, prop_vals, order_products
                )
                totals, num_subgraphs = _chi_sums(products)

                for averaged in averaged_flags:
                    for total in totals:
                        if averaged:
                            total = total / num_subgraphs if num_subgraphs else np.nan
                        values.append(total)

    return np.asarray(values, dtype=np.float32)


def _subgraph_prop_products(
    subgraphs: Subgraphs,
    order: int,
    subgraph_type: str,
    prop_vals: np.ndarray,
    order_products: dict[int, np.ndarray],
) -> np.ndarray:
    """
    Product of every property over the atoms of each subgraph of one order and chi
    class, shape ``(n_props, n_subgraphs)``.

    Order 0 and the paths are read off directly. Other classes need this
    order's subgraphs classified, the products over all of them are computed once
    per order and kept in ``order_products``.
    """
    if order == 0:
        # order 0 subgraphs are the individual atoms, which belong to every class,
        # so each product is over a single atom
        return prop_vals

    if subgraph_type == PATH:
        # the paths are already held as atoms, for the path count descriptors
        return prop_vals[:, subgraphs.paths(order).atom_idxs].prod(axis=2)

    topology = subgraphs.topology(order)
    class_mask = _class_mask(topology, subgraph_type)

    if order not in order_products:
        order_products[order] = topology.atom_products(prop_vals)

    return order_products[order][:, class_mask]


def _class_mask(topology: SubgraphsTopology, subgraph_type: str) -> np.ndarray:
    """
    Which of one order's subgraphs belong to a chi class, shape ``(n_subgraphs,)``.

    The four classes partition the subgraphs, so exactly one of these masks holds
    for any given subgraph.
    """
    if subgraph_type == CHAIN:
        return topology.is_cyclic
    if subgraph_type == PATH:
        return topology.is_path

    is_branched = ~topology.is_cyclic & (topology.max_degree > 2)
    if subgraph_type == PATH_CLUSTER:
        return is_branched & topology.has_degree_2
    if subgraph_type == CLUSTER:
        return is_branched & ~topology.has_degree_2
    raise ValueError(f"Unknown chi subgraph class {subgraph_type!r}")


def _chi_sums(products: np.ndarray) -> tuple[np.ndarray, int]:
    """
    Sum of ``product over the subgraph atoms ** -0.5`` over subgraphs, for every
    property at once, given the products of shape ``(n_props, n_subgraphs)``.

    A property whose subgraph product is non-positive anywhere sums to NaN.
    Assumes this function is wrapped in np.errstate().
    """
    totals = (1 / np.sqrt(products)).sum(axis=1)
    totals = np.where(np.isfinite(totals), totals, np.nan)
    return totals, products.shape[1]
