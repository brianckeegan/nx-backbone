"""Shortest paths from every node, searched by SciPy.

NetworkX runs one search per node in pure Python.  These helpers give the same
distances and numbers of paths from compiled code, many nodes at a time, and say
when SciPy could give something else, so that the caller can fall back to
NetworkX.
"""

from fractions import Fraction

import networkx as nx
import numpy as np
from scipy.sparse import csc_array, csr_array
from scipy.sparse.csgraph import dijkstra
from scipy.sparse.linalg import spsolve_triangular

from nx_backbone._weights import edge_length

#: The most cells of a table that is in memory at once (2 MB, which fits the cache
#: of most processors), if a row is shorter.
_BLOCK = 2**18


class NotComputable(Exception):
    """SciPy, or double precision, could give another result than NetworkX."""


def length_arrays(G, edges):
    """``edges``, as arrays ``(tails, heads, lengths)``.

    Nodes are numbered in the order of *G*.  An undirected *G* gives each edge in
    both directions: first all edges as listed, then all of them reversed.
    Self-loops, which are never on a shortest path, must be left out.  Raises
    :class:`NotComputable` for lengths that SciPy, which computes in double
    precision and takes an infinite distance for no path, treats differently.
    """
    index = {v: i for i, v in enumerate(G)}
    edges = list(edges)
    if not all(isinstance(length, float) for *_, length in edges):  # float32
        raise NotComputable
    tails = np.array([index[u] for u, _, _ in edges], dtype=int)
    heads = np.array([index[v] for _, v, _ in edges], dtype=int)
    lengths = np.array([length for *_, length in edges], dtype=float)
    with np.errstate(over="ignore"):
        if not np.isfinite(lengths.sum()):
            raise NotComputable
    if G.is_directed():
        return tails, heads, lengths
    return (
        np.concatenate([tails, heads]),
        np.concatenate([heads, tails]),
        np.concatenate([lengths, lengths]),
    )


def _blocks(roots, width):
    size = max(1, _BLOCK // max(width, 1))
    for start in range(0, len(roots), size):
        yield roots[start : start + size]


def distances_from_each(n, tails, heads, lengths):
    """Yield the distances from each node to all nodes, as an array.

    The searches run in blocks, so that memory does not grow with ``n ** 2``.
    """
    graph = csr_array((lengths, (tails, heads)), shape=(n, n))
    for roots in _blocks(range(n), n):
        yield from dijkstra(graph, indices=roots)


def _solve(row, column, values, lower):
    """Solve ``(I - P) x = values``, where *P* is 1 at each (row, column)."""
    size = len(values)
    diagonal = np.arange(size)
    cells = np.concatenate([np.full(len(row), -1.0), np.ones(size)])
    where = [np.concatenate([x, diagonal]).astype(np.intc) for x in (row, column)]
    return spsolve_triangular(
        csc_array((cells, tuple(where)), shape=(size, size)),  # SciPy 1.15: intc
        values,
        lower=lower,
        unit_diagonal=True,
        overwrite_A=True,
        overwrite_b=True,
    )


def path_dependencies(n, tails, heads, lengths, roots, rel_tol=0.0):
    r"""Yield how much the shortest paths from *roots* use each edge.

    For a block of roots at a time, yields three arrays ``(root, edge, share)``.
    Let :math:`\sigma_v` be the number of shortest paths from the root to *v*,
    and :math:`\sigma_v(e)` the number of them through *e*.  The share of *e* is
    :math:`\sum_v \sigma_v(e) / \sigma_v`, the dependency in Brandes' algorithm.
    Edges with a share of 0 are left out.  With *rel_tol*, a path is also a
    shortest one if each of its steps is, up to that relative difference.

    The last steps of the shortest paths form a graph without cycles.  Sorted by
    distance, its adjacency matrix *P* (row *w*, column *v* for a step from *v*
    to *w*) is triangular, and both passes of the algorithm are triangular
    systems: :math:`(I - P) \sigma = e_{root}` counts the paths and
    :math:`(I - P)^T y = 1 / \sigma` gives :math:`y_w`, for which the share of a
    step from *v* to *w* is :math:`\sigma_v y_w`.  The systems of all roots in a
    block are solved as one.

    Raises :class:`NotComputable` if an edge is too short to change a distance,
    because the steps can then form a cycle, or if there are too many paths.
    """
    graph = csr_array((lengths, (tails, heads)), shape=(n, n))
    for block in _blocks(roots, n + len(tails)):
        k = len(block)
        dist = dijkstra(graph, indices=block)
        start, end = dist[:, tails], dist[:, heads]
        with np.errstate(invalid="ignore", over="ignore"):  # inf - inf
            steps = np.abs(start + lengths - end) <= rel_tol * end
        steps &= np.isfinite(end)
        if (steps & (start == end)).any():
            raise NotComputable
        root, edge = np.nonzero(steps & (start < end))

        # The nodes of all roots in one row: root by root, nearest first.
        order = np.argsort(dist, axis=1, kind="stable")
        place = np.empty_like(order)
        np.put_along_axis(place, order, np.arange(k * n).reshape(k, n), axis=1)
        v, w = place[root, tails[edge]], place[root, heads[edge]]
        size = k * n
        first = np.zeros(size)
        first[::n] = 1.0  # a root is nearest to itself
        paths = _solve(w, v, first, lower=True)
        if not np.isfinite(paths).all():
            raise NotComputable
        inverse = np.divide(1.0, paths, out=np.zeros(size), where=paths > 0)
        y = _solve(v, w, inverse, lower=False)
        yield np.asarray(block)[root], edge, paths[v] * y[w]


def exact_edge_betweenness(G, edges):
    """:func:`edge_betweenness` for weights that raise :class:`NotComputable`.

    The algorithm of Brandes with integers, which Python adds without rounding.  A
    length is a multiple of 1/10^25 of the shortest edge, so only the length of an
    edge is rounded, and paths of equal length differ by at most one unit per edge.
    A weight stands for the decimal number that Python prints: 0.1 is a tenth.
    """
    paths = nx.DiGraph() if G.is_directed() else nx.Graph()
    paths.add_nodes_from(G)
    values = {(u, v): Fraction(repr(float(w))) for u, v, w in edges}
    unit = 10**25 * max(values.values())
    paths.add_weighted_edges_from(
        ((u, v, round(unit / w)) for (u, v), w in values.items()), weight="length"
    )
    links = paths.pred if G.is_directed() else paths.adj
    total = {(u, v): 0.0 for u, v, _ in edges}
    for root in paths:
        dist = nx.single_source_dijkstra_path_length(paths, root, weight="length")
        order = sorted(dist, key=dist.__getitem__)
        before = {
            v: [
                p
                for p, data in links[v].items()
                if p in dist and abs(dist[p] + data["length"] - dist[v]) <= len(G)
            ]
            for v in order
        }
        count = {root: 1}
        for v in order[1:]:
            count[v] = sum(count[p] for p in before[v])
        used = dict.fromkeys(order, 0.0)
        for v in reversed(order[1:]):
            for p in before[v]:
                share = count[p] / count[v] * (1.0 + used[v])
                used[p] += share
                total[(p, v) if (p, v) in total else (v, p)] += share
    return total


def edge_betweenness(G, edges):
    """``{(u, v): betweenness}``, added up over all ordered pairs.

    *edges* lists ``(u, v, weight)``.  An undirected edge gets the paths in both
    directions.  Paths of equal length can differ in the last digits, because their
    lengths are rounded sums.  They tie if they differ by at most one part in
    10^14; a larger tolerance would tie paths that differ by a very short edge.
    """
    edges = list(edges)
    total = np.zeros(len(edges))
    try:
        arrays = length_arrays(G, ((u, v, edge_length(w)) for u, v, w in edges))
        for _, edge, share in path_dependencies(
            len(G), *arrays, range(len(G)), rel_tol=1e-14
        ):
            total += np.bincount(edge % len(edges), share, len(edges))
    except NotComputable:
        return exact_edge_betweenness(G, edges)
    return {(u, v): x for (u, v, _), x in zip(edges, total.tolist(), strict=True)}
