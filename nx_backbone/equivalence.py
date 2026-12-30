"""
Equivalence: groups of nodes with the same position in a network.

Two people can have the same position without knowing each other: two assistants of one
manager, or the managers of two stores.  The functions here find such groups.  They return a
class number for every node, which :func:`~nx_backbone.coarsen_graph` takes as groups.  The
coarse network is then a network of positions, called a *block model*.

:func:`~nx_backbone.structural_equivalence` puts nodes together if they have the same edges to
the *same* nodes.
"""

from __future__ import annotations

from collections.abc import Hashable
from numbers import Integral
from typing import TYPE_CHECKING

import networkx as nx

from nx_backbone._docstrings import append_complexity_docstrings
from nx_backbone._typing import as_generator, not_implemented_for
from nx_backbone._weights import python_number

if TYPE_CHECKING:
    from nx_backbone._typing import Seed
    from nx_backbone.coarsening import Groups

__all__ = ["structural_equivalence"]

_COMPLEXITY = {
    "structural_equivalence": {
        "time": "O(n + m log m)",
        "space": "O(n + m)",
        "notes": (
            "With n_groups = k: O((n + m) k) for each round of k-means and O(n k) space; the "
            "other two methods take O(n^2 + n m) time and O(n^2) space."
        ),
    },
}

#: Runs of k-means, and the most rounds of one run.
_STARTS, _ROUNDS = 20, 100


# ---------------------------------------------------------------------------
# Helpers for all kinds of equivalence
# ---------------------------------------------------------------------------


def _check_n_groups(n_groups, start):
    """Reject an *n_groups* that no classes within the groups *start* can have."""
    if n_groups is None:
        return
    if not isinstance(n_groups, Integral) or n_groups < 1:
        raise ValueError(f"n_groups must be an integer of at least 1, got {n_groups!r}")
    given = int(start.max()) + 1 if len(start) else 0
    if n_groups < given:
        raise ValueError(
            f"n_groups is {n_groups}, but there are {given} groups in within, which "
            "the classes never mix"
        )


def _start_classes(G, within):
    """The number of the group of every node in *within*, as an array."""
    import numpy as np

    from nx_backbone.coarsening import _group_labels

    if within is None:
        return np.zeros(len(G), dtype=np.int64)
    label = _group_labels(G, within)
    numbers: dict[Hashable, int] = {}
    codes = (numbers.setdefault(label[v], len(numbers)) for v in G)
    return np.fromiter(codes, dtype=np.int64, count=len(G))


def _neighbors(G, weight, name):
    """Every pair of neighbors, twice: ``(source, target, out, back)``, in order.

    *out* and *back* number the weights of the edges from *source* to *target* and from
    *target* to *source*: equal weights have the same number, and 0 is no edge.
    """
    import numpy as np

    from nx_backbone.structural import _check_weights, _number

    if weight is not None:
        _check_weights(G, weight, name)
    n, index = len(G), {v: i for i, v in enumerate(G)}
    numbers: dict[float, int] = {}
    arcs = []
    for u, v, d in G.edges(data=True):
        if u != v:
            w = 1 if weight is None else _number(python_number(d[weight]))
            arcs.append((index[u], index[v], numbers.setdefault(w, len(numbers) + 1)))
    s, t, c = np.array(arcs, dtype=np.int64).reshape(-1, 3).T
    if not G.is_directed():
        s, t, c = np.r_[s, t], np.r_[t, s], np.r_[c, c]
        order = np.argsort(s * n + t)
        return s[order], t[order], c[order], c[order]
    ahead, there = s * n + t, t * n + s
    key = np.unique(np.r_[ahead, there])
    out, back = np.zeros(len(key), dtype=np.int64), np.zeros(len(key), dtype=np.int64)
    out[np.searchsorted(key, ahead)] = c
    back[np.searchsorted(key, there)] = c
    return key // max(n, 1), key % max(n, 1), out, back


def _mix(x):
    """Scramble 64-bit integers, so that sums of them hardly ever agree by chance."""
    import numpy as np

    x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return x ^ (x >> np.uint64(31))


def _sum_by_source(values, source, n):
    """The sum of *values* for every node; *source* is in order."""
    import numpy as np

    total = np.zeros(n, dtype=values.dtype)
    if len(source):
        first = np.flatnonzero(np.r_[True, source[1:] != source[:-1]])
        total[source[first]] = np.add.reduceat(values, first)
    return total


def _in_order(labels):
    """Number classes 0, 1, ... in the order of their first nodes."""
    import numpy as np

    _, first, label = np.unique(labels, return_index=True, return_inverse=True)
    rank = np.empty(len(first), dtype=np.int64)
    rank[np.argsort(first)] = np.arange(len(first))
    return rank[label]


# ---------------------------------------------------------------------------
# Structural equivalence
# ---------------------------------------------------------------------------


def _can_swap(rep, start, source, target, code):
    """Whether every node can trade places with its *rep* without changing an edge."""
    import numpy as np

    n = len(rep)
    degree = np.bincount(source, minlength=n)
    if (degree != degree[rep]).any() or (start != start[rep]).any():
        return False
    moved = rep[source] != source
    u, v, c = source[moved], target[moved], code[moved]
    key = source * n + target
    wanted = rep[u] * n + np.where(v == rep[u], u, v)
    at = np.minimum(np.searchsorted(key, wanted), len(key) - 1)
    return bool((key[at] == wanted).all() and (code[at] == c).all())


def _exact_structural(start, source, target, out, back):
    """The first node of the structural class of every node."""
    import numpy as np
    from scipy import sparse
    from scipy.sparse.csgraph import connected_components

    n = len(start)
    if not n:
        return start
    pair = out * (max(out.max(initial=0), back.max(initial=0)) + 1) + back
    code = np.unique(pair, return_inverse=True)[1].ravel()
    rng = np.random.default_rng(0)
    while True:
        # Equal sums mean equal neighborhoods, except by a chance of about n^2 / 2^64.  The
        # check at the end finds that case, and other random numbers settle it.
        node, kind, group = (
            rng.integers(2**64, size=k, dtype=np.uint64)
            for k in (n, code.max(initial=0) + 1, start.max() + 1)
        )
        seen = _mix(node[target] + kind[code])
        total = _sum_by_source(seen, source, n) + group[start]
        # Nodes without an edge between them need equal sums.  Two neighbors see each other
        # and not themselves, so the edge that each one lacks is added first.
        _, first, same = np.unique(total, return_index=True, return_inverse=True)
        twins = out == back
        twins &= total[source] + _mix(node[source] + kind[code]) == total[target] + seen
        rows = np.r_[np.arange(n), source[twins]]
        cols = np.r_[first[same.ravel()], target[twins]]
        joined = sparse.coo_array((np.ones(len(rows)), (rows, cols)), shape=(n, n))
        label = connected_components(joined, directed=False)[1]
        _, first, label = np.unique(label, return_index=True, return_inverse=True)
        rep = first[label.ravel()]
        if _can_swap(rep, start, source, target, code):
            return rep


def _block_loss(A, group, k):
    """Squared error of rebuilding the matrix *A* from its blocks, up to a constant."""
    import numpy as np

    sizes = np.bincount(group, minlength=k).astype(float)
    block = group[A.row] * k + group[A.col]
    sums = np.bincount(block, weights=A.data, minlength=k * k).reshape(k, k)
    pairs = np.outer(sizes, sizes) - np.diag(sizes)
    return -float((sums * sums / np.where(pairs > 0, pairs, 1)).sum())


class _Rows:
    """The rows (and columns) of the classes of a network, for k-means.

    The distance between a row and a center leaves out the row's own entry, which is the
    missing edge of a node to itself.  A class of several nodes counts as many times.
    """

    def __init__(self, A, rep, directed, start):
        import numpy as np
        from scipy import sparse

        first, self.of, size = np.unique(rep, return_inverse=True, return_counts=True)
        self.of = self.of.ravel()
        q = len(first)
        self.size, self.start = size.astype(float), start[first]
        # The edges of a class: those of its first node.  The weight inside a class is the
        # one between its first two nodes.
        inside = np.zeros(q)
        second = np.full(q, -1)
        others = np.flatnonzero(rep != np.arange(len(rep)))[::-1]
        second[self.of[others]] = others
        B = A[first][:, first].tocsr()
        many = second >= 0
        inside[many] = np.asarray(A[first[many], second[many]]).ravel()
        B = (B + sparse.diags_array(inside)).tocsr()
        self.parts = 2 if directed else 1
        self.X = sparse.hstack([B, B.T], format="csr") if directed else B
        self.own = inside
        self.column = np.tile(self.size, self.parts)
        self.norm = self.X.power(2) @ self.column

    def centers(self, label, k):
        """The mean row of every group."""
        import numpy as np
        from scipy import sparse

        q = len(self.size)
        member = sparse.csr_array((self.size, (label, np.arange(q))), shape=(k, q))
        total = (member @ self.X).toarray()
        count = np.repeat(np.bincount(label, self.size, k)[:, None], len(total.T), 1)
        for part in range(self.parts):
            at = np.arange(q) + part * q
            total[label, at] -= self.own
            count[label, at] -= 1
        return total / np.maximum(count, 1)

    def distances(self, C):
        """The squared distance of every row to every center in *C*."""
        import numpy as np

        weighted = C * self.column
        D = self.norm[:, None] - 2 * (self.X @ weighted.T) + (weighted * C).sum(1)
        for own in np.split(C, self.parts, axis=1):
            D -= (self.own[:, None] - own.T) ** 2
        return np.maximum(D, 0)


def _k_means(rows, k, rng):
    """One run of k-means++ and Lloyd's algorithm: the group of every row."""
    import numpy as np

    q = len(rows.size)
    # The first centers: one row in each group of *start*, then rows far from all of them.
    nearest, seeds = np.full(q, np.inf), []
    for number in range(k):
        if number <= rows.start.max():
            chance = rows.size * (rows.start == number)
        else:
            chance = rows.size * nearest
            chance[seeds] = 0
            if not chance.any():
                chance = rows.size.copy()
                chance[seeds] = 0
        seeds.append(int(rng.choice(q, p=chance / chance.sum())))
        distance = rows.distances(rows.X[seeds[-1:]].toarray())[:, 0]
        distance[rows.start != rows.start[seeds[-1]]] = np.inf
        nearest = np.minimum(nearest, distance)
        if number <= rows.start.max():
            nearest[seeds[-1]] = 0
    C, kind = rows.X[seeds].toarray(), rows.start[seeds]
    label = None
    for _ in range(_ROUNDS):
        D = np.where(rows.start[:, None] == kind, rows.distances(C), np.inf)
        new = D.argmin(1)
        far = rows.size * D[np.arange(q), new]
        count = np.bincount(new, minlength=k)
        for empty in np.flatnonzero(count == 0):
            i = int(np.where(count[new] > 1, far, -1).argmax())
            count[new[i]] -= 1
            new[i], far[i], count[empty], kind[empty] = empty, 0, 1, rows.start[i]
        if label is not None and (new == label).all():
            break
        label = new
        C = rows.centers(label, k)
    return label


def _cluster_pairs(A, k, start, directed, method):
    """Average linkage of the distances or correlations between all rows."""
    import numpy as np
    from scipy import sparse
    from scipy.cluster.hierarchy import linkage
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial.distance import squareform

    n = A.shape[0]
    A = A.toarray()
    parts = [A, A.T] if directed else [A]
    # Compare row i with row j after i and j have traded places, so that the edge from i to j
    # is compared with the edge from j to i.
    product = sum(P @ P.T for P in parts) + len(parts) * (A * A.T)
    squares = sum((P * P).sum(1) for P in parts)
    if method == "distance":
        D = np.sqrt(np.maximum(squares[:, None] + squares - 2 * product, 0))
    else:
        mean = sum(P.sum(1) for P in parts) / (n * len(parts))
        varies = squares - n * len(parts) * mean**2
        varies = np.where(varies > 1e-12 * squares, varies, 0)
        scale = np.sqrt(np.outer(varies, varies))
        covers = product - n * len(parts) * np.outer(mean, mean)
        r = np.divide(covers, scale, out=np.zeros((n, n)), where=scale > 0)
        r[np.ix_(varies == 0, varies == 0)] = 1
        D = np.maximum(1 - r, 0)
    # Rounding must not separate equal rows.
    D[D <= 1e-7 * max(D.max(), 1)] = 0
    D[start[:, None] != start] = 4 * D.max() + 1
    np.fill_diagonal(D, 0)
    tree = linkage(squareform(D, checks=False), "average")
    # The first n - k steps leave k groups, also if some distances are equal.  Step i makes
    # the cluster n + i.
    step = np.arange(n - k)
    rows, cols = np.r_[step, step] + n, tree[step, :2].T.ravel().astype(np.int64)
    joined = sparse.coo_array((np.ones(len(rows)), (rows, cols)), shape=(2 * n, 2 * n))
    return connected_components(joined, directed=False)[1][:n]


@not_implemented_for("multigraph")
def structural_equivalence(
    G: nx.Graph,
    n_groups: int | None = None,
    weight: str | None = "weight",
    method: str = "kmeans",
    within: Groups | None = None,
    seed: Seed = None,
) -> dict[Hashable, int]:
    """Find nodes that have the same edges to the same other nodes.

    Two nodes are structurally equivalent if the network stays the same when they trade
    places [1]_.  Merging them loses nothing.  With *n_groups*, nodes with *similar* edges
    are put together too, until that many groups are left.

    Parameters
    ----------
    G : graph
        A NetworkX graph, directed or undirected.
    n_groups : int, optional
        Number of groups.  ``None`` gives the exact classes, as many as there are.  If there
        are no more than *n_groups* exact classes, you get the exact ones.
    weight : string or None, optional (default="weight")
        Edge attribute key used as the weight.  Equivalent nodes need equal weights.
        ``None`` compares only which edges there are.
    method : {"kmeans", "correlation", "distance"}, optional (default="kmeans")
        How similar nodes are found.  Only used with *n_groups*.

        - ``"kmeans"``: k-means on the rows of the adjacency matrix, and also on its columns
          if *G* is directed.  Of 20 runs, the one with the highest ``"r_squared"`` in
          :func:`~nx_backbone.coarsening_quality` is kept.
        - ``"correlation"``: average linkage of 1 minus the correlation of two rows.
          Correlations are also the start of CONCOR [3]_.
        - ``"distance"``: average linkage of the Euclidean distance between two rows [2]_.
    within : string, mapping or iterable of collections, optional
        Groups that the result never mixes, in any form that
        :func:`~nx_backbone.coarsen_graph` takes.  For a network with two kinds of nodes, pass
        ``"bipartite"``, the attribute that tells them apart.
    seed : int, random generator or None, optional (default=None)
        Seed for the random starts of k-means.  The exact classes and the other two methods
        use no random numbers.

    Returns
    -------
    classes : dict
        The number of the class of every node.  Classes are numbered 0, 1, ... in the order of
        their first nodes in *G*.

    Raises
    ------
    NetworkXError
        If an edge has no *weight* attribute, or one that is not a finite number, or if a node
        lacks the attribute *within*.
    ValueError
        If *n_groups* is below 1 or below the number of groups in *within*, or if *method* is
        unknown.

    See Also
    --------
    coarsen_graph : Merge every class into one node.
    coarsening_quality : Measure how well the groups fit, with ``"r_squared"``.
    jaccard_backbone : Score edges by the neighbors that their nodes share.

    Notes
    -----
    Nodes *u* and *v* are in one exact class if, for every other node *x*, the edges between
    *u* and *x* are the same as those between *v* and *x*, in both directions.  The rows of *u*
    and *v* in the adjacency matrix also have the edge between the two, in different columns.
    It is compared with itself, the "reciprocal" option in chapter 13 of [5]_: two friends
    with the same other friends are equivalent.  In a directed network, the edges from *u* to
    *v* and from *v* to *u* must then be the same.  Self-loops are ignored, as in
    :func:`~nx_backbone.coarsening_quality`.  All nodes without edges form one class.

    The exact classes come from random numbers that are added up over the neighbors of each
    node.  Every class is then checked edge by edge, so the result is exact and is the same
    every time.  Weights must be equal to the last digit; round them first if they come from a
    calculation.

    **When not to use it.**  Most networks in which any two nodes can be connected have few
    equivalent nodes: the karate club has 29 classes for 34 nodes without weights, and 34 with
    weights.  Networks with two kinds of nodes often have more of them, because many nodes have
    a single edge: ``sp500_boards`` has 1,764 classes for 5,036 nodes.  Structural equivalence
    also compares edges to the *same* nodes.  The managers of two stores with different workers
    are not equivalent.

    With *n_groups*, heavy edges count most, because k-means compares squares of weights.  Pass
    ``weight=None``, or transform the weights with :func:`~nx_backbone.transform_weights`, if a
    few edges decide the result.  Expect one large group of nodes with few edges: their rows
    are all close to zero.

    To find the groups with the lowest error is hard, and none of the three methods promises
    that.  The best k-means groups of the rows have an error within a constant factor of the
    lowest one [4]_, but k-means can miss them.  Another *seed* can give other groups.  Compare
    ``"r_squared"`` for several numbers of groups to choose one.

    Exact classes take 2 seconds for a network with 100,000 nodes and a million edges, and
    k-means with 10 groups about 10 seconds.  The two methods with linkage compare all pairs of
    nodes, so use them for up to a few thousand nodes.

    References
    ----------
    .. [1] Lorrain, F., & White, H. C. (1971). Structural equivalence of individuals in social
       networks. *The Journal of Mathematical Sociology*, 1(1), 49-80.
       https://doi.org/10.1080/0022250X.1971.9989788
    .. [2] Burt, R. S. (1976). Positions in networks. *Social Forces*, 55(1), 93-122.
       https://doi.org/10.2307/2577097
    .. [3] Breiger, R. L., Boorman, S. A., & Arabie, P. (1975). An algorithm for clustering
       relational data with applications to social network analysis and comparison with
       multidimensional scaling. *Journal of Mathematical Psychology*, 12(3), 328-383.
       https://doi.org/10.1016/0022-2496(75)90028-0
    .. [4] Riondato, M., García-Soriano, D., & Bonchi, F. (2017). Graph summarization with
       quality guarantees. *Data Mining and Knowledge Discovery*, 31(2), 314-349.
       https://doi.org/10.1007/s10618-016-0468-8
    .. [5] Hanneman, R. A., & Riddle, M. (2005). *Introduction to social network methods*.
       University of California, Riverside. https://faculty.ucr.edu/~hanneman/nettext/

    Examples
    --------
    The example of chapter 12 in Hanneman and Riddle's textbook [5]_: three managers (B, C and
    D) of one owner (A), and their workers.  Workers of the same manager are equivalent:

    >>> import networkx as nx
    >>> import nx_backbone as nb
    >>> G = nx.Graph(["AB", "AC", "AD", "BE", "BF", "CG", "DH", "DI"])
    >>> classes = nb.structural_equivalence(G, weight=None)
    >>> [v for v in G if classes[v] == classes["E"]], [v for v in G if classes[v] == classes["H"]]
    (['E', 'F'], ['H', 'I'])
    >>> len(set(classes.values()))
    7

    Merging them loses nothing:

    >>> H = nb.coarsen_graph(G, classes, weight=None)
    >>> nb.coarsening_quality(G, H, weight=None)["r_squared"]
    1.0

    Eight groups of similar members of the karate club explain more than half of the
    variation in who has an edge with whom:

    >>> G = nx.karate_club_graph()
    >>> groups = nb.structural_equivalence(G, n_groups=8, weight=None, seed=1)
    >>> H = nb.coarsen_graph(G, groups, weight=None)
    >>> round(nb.coarsening_quality(G, H, weight=None)["r_squared"], 1)
    0.6
    """
    import numpy as np

    if method not in ("kmeans", "correlation", "distance"):
        raise ValueError(
            f"method must be 'kmeans', 'correlation' or 'distance', got {method!r}"
        )
    start = _start_classes(G, within)
    _check_n_groups(n_groups, start)
    source, target, out, back = _neighbors(G, weight, "structural_equivalence")
    rep = _exact_structural(start, source, target, out, back)
    n_classes = len(np.unique(rep))
    if n_groups is not None and n_groups < n_classes:
        n_groups = int(n_groups)
        A = nx.to_scipy_sparse_array(
            G, weight=weight, dtype=np.dtype(float), format="csr"
        )
        A.setdiag(0)
        A.eliminate_zeros()
        if method == "kmeans":
            rows, entries = _Rows(A, rep, G.is_directed(), start), A.tocoo()
            rng = as_generator(seed)
            tried = [_k_means(rows, n_groups, rng)[rows.of] for _ in range(_STARTS)]
            losses = [_block_loss(entries, group, n_groups) for group in tried]
            rep = tried[int(np.argmin(losses))]
        else:
            rep = _cluster_pairs(A, n_groups, start, G.is_directed(), method)
    return dict(zip(G, _in_order(rep).tolist(), strict=True))


append_complexity_docstrings(globals(), _COMPLEXITY)
