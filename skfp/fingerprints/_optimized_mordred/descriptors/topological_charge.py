import numpy as np

from skfp.fingerprints._optimized_mordred.utils.graph_matrix import (
    AdjacencyMatrix,
    DistanceMatrix,
)

"""
This code has been adapted from the BSD-licensed mordred-community library.
https://github.com/JacksonBurns/mordred-community

See skfp/fingerprints/data/mordred-community_bsd_license.txt for the license text.
"""

# highest topological distance (order) for which charges are accumulated
_MAX_ORDER = 10

FEATURE_NAMES = [
    *[f"topological charge index order {order}" for order in range(1, _MAX_ORDER + 1)],
    *[
        f"mean topological charge index order {order}"
        for order in range(1, _MAX_ORDER + 1)
    ],
    "global topological charge index",
]


def calc(
    adjacency_matrix_regular: AdjacencyMatrix,
    distance_matrix_regular: DistanceMatrix,
) -> np.ndarray:
    """
    Topological charge descriptors (Galvez charge indices).

    Charge transfers between atom pairs are read off the charge term matrix,
    the antisymmetric product of the adjacency matrix, and the inverse-square
    topological distance matrix. For each topological distance (order) ``k``
    the absolute charge terms of atom pairs exactly ``k`` bonds apart are
    accumulated:

        * topological charge index (GGI{k}): sum of the absolute charge terms
        * mean topological charge index (JGI{k}): the raw sum divided by the number
          of such pairs
        * global topological charge index (JGT10): sum of the mean charges over
          orders 1 to 10
    """
    charge_terms = _charge_term_matrix(
        adjacency_matrix_regular.matrix, distance_matrix_regular.matrix
    )

    # only lower-triangle atom pairs (strictly below the diagonal), so each unordered
    # pair is counted once, in the same row-major order as the whole matrix; pairs
    # further apart than the largest order are mapped to order 0, dropped below
    rows, cols = np.tril_indices(len(charge_terms), k=-1)
    dist = distance_matrix_regular.matrix[rows, cols]
    orders = np.where(dist <= _MAX_ORDER, dist, 0).astype(np.intp)

    # accumulate all orders
    counts = np.bincount(orders, minlength=_MAX_ORDER + 1)[1:]
    # bincount returns integers when given no pairs at all, as for a single atom
    raw = np.bincount(
        orders, weights=np.abs(charge_terms[rows, cols]), minlength=_MAX_ORDER + 1
    ).astype(np.float64, copy=False)

    # drop the unused order 0 bucket
    raw = raw[1:]

    mean = np.divide(raw, counts, out=np.zeros_like(raw), where=counts != 0)
    mean = mean.astype(np.float32)
    global_charge = mean.sum()

    values = np.concatenate([raw, mean, [global_charge]], dtype=np.float32)
    return values


def _charge_term_matrix(adj_matrix: np.ndarray, dist_matrix: np.ndarray) -> np.ndarray:
    """
    Charge term matrix ``M - M.T``, with ``M = A . D``, where ``A`` is the
    adjacency matrix and ``D`` the inverse-square topological distance matrix
    (zero on the diagonal).
    """
    inv_sq_dist = dist_matrix.astype(np.float64, copy=True)
    nonzero = inv_sq_dist != 0
    # the diagonal holds zero distances, which the mask skips, so it stays zero,
    # as A . D needs
    inv_sq_dist[nonzero] = inv_sq_dist[nonzero] ** -2

    galvez = adj_matrix.dot(inv_sq_dist)
    return galvez - galvez.T
