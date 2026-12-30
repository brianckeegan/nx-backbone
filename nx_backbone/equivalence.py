"""
Equivalence: groups of nodes with the same position in a network.

Two people can have the same position without knowing each other: two assistants of one
manager, or the managers of two stores.  The functions here find such groups.  They return a
class number for every node, which :func:`~nx_backbone.coarsen_graph` takes as groups.  The
coarse network is then a network of positions, called a *block model*.

:func:`~nx_backbone.structural_equivalence` puts nodes together if they have the same edges to
the *same* nodes: two workers of one manager.  :func:`~nx_backbone.automorphic_equivalence`
asks for the same place in the pattern: two managers who have as many workers each.
:func:`~nx_backbone.regular_equivalence` asks for the same role: two managers, whatever the number
of their workers.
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

__all__ = [
    "automorphic_equivalence",
    "regular_equivalence",
    "structural_equivalence",
]

_COMPLEXITY = {
    "automorphic_equivalence": {
        "time": "O((n + m) r)",
        "space": "O(n + m)",
        "notes": (
            "For r rounds of color refinement and small symmetries; other networks need a "
            "search, which stops after a limit. With n_groups = k: O((n + m) k + n k^2) time "
            "and O(n k) space."
        ),
    },
    "regular_equivalence": {
        "time": "O(r m log m)",
        "space": "O(n + m)",
        "notes": (
            "For r rounds. With n_groups = k: O(n m) time without weights, O(m^2) with "
            "weights, and O(n^2) space; method='shares' takes O((n + m) k + n k^2) time and "
            "O(n k) space."
        ),
    },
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

#: Nodes and edges that the search for automorphisms may look at, and how many of them take
#: the time of a step that looks at none.
_LIMIT, _STEP = 10**9, 10**4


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


def _pair_codes(out, back):
    """One number for the weights in both directions of every edge."""
    import numpy as np

    pair = out * (max(out.max(initial=0), back.max(initial=0)) + 1) + back
    return np.unique(pair, return_inverse=True)[1].ravel()


def _mix(x):
    """Scramble 64-bit integers, so that sums of them hardly ever agree by chance."""
    import numpy as np

    x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return x ^ (x >> np.uint64(31))


def _sum_by_source(values, source, n):
    """The sum of the rows of *values* for every node; *source* is in order."""
    import numpy as np

    total = np.zeros((n, *values.shape[1:]), dtype=values.dtype)
    if len(source):
        first = np.flatnonzero(np.r_[True, source[1:] != source[:-1]])
        total[source[first]] = np.add.reduceat(values, first)
    return total


def _linkage_groups(D, k, start):
    """*k* groups by average linkage of the distances *D*, which never mix *start*."""
    import numpy as np
    from scipy import sparse
    from scipy.cluster.hierarchy import linkage
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial.distance import squareform

    n = len(D)
    # Rounding must not separate equal nodes.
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
    code = _pair_codes(out, back)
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
    return _linkage_groups(D, k, start)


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
    automorphic_equivalence : Nodes with the same position, but other neighbors.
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


# ---------------------------------------------------------------------------
# Automorphic equivalence
# ---------------------------------------------------------------------------


def _refine(start, source, target, code):
    """Color refinement: split classes until equal nodes have equal neighborhoods.

    Equal means the same number of neighbors in every class, for every weight.  A round looks
    only at the neighbors of nodes that got a new class in the round before.
    """
    import numpy as np

    n = len(start)
    if not n:
        return start
    rng = np.random.default_rng(1)
    value = rng.integers(2**64, size=n, dtype=np.uint64)
    kind = rng.integers(2**64, size=code.max(initial=0) + 1, dtype=np.uint64)
    # The same edges in the order of their targets, to find the neighbors of a node.
    by_target = np.argsort(target * n + source)
    first = np.searchsorted(target[by_target], np.arange(n + 1))
    degree = np.diff(first)
    label = np.unique(start, return_inverse=True)[1].ravel()
    size, count = np.bincount(label, minlength=n), int(label.max()) + 1
    total = _sum_by_source(_mix(value[label[target]] + kind[code]), source, n)
    seen = np.arange(n)
    while len(seen):
        order = seen[np.lexsort((total[seen], label[seen]))]
        old, sums = label[order], total[order]
        begins = np.r_[True, (old[1:] != old[:-1]) | (sums[1:] != sums[:-1])]
        begin = np.flatnonzero(begins)
        length, part = np.diff(np.r_[begin, len(order)]), old[begin]
        # One part of every class keeps its number: the nodes that are not in *seen*, if
        # there are any, or else the largest part.
        ranked = np.lexsort((-length, part))
        lead = np.r_[True, part[ranked][1:] != part[ranked][:-1]]
        covered = np.add.reduceat(length[ranked], np.flatnonzero(lead))
        whole = covered == size[part[ranked][lead]]
        keeps = np.zeros(len(part), dtype=bool)
        keeps[ranked[np.flatnonzero(lead)[whole]]] = True
        number = np.where(keeps, part, 0)
        number[~keeps] = count + np.arange((~keeps).sum())
        count += int((~keeps).sum())
        np.subtract.at(size, part[~keeps], length[~keeps])
        size[number[~keeps]] = length[~keeps]
        which = np.cumsum(begins) - 1
        moved = order[~keeps[which]]
        before, label[moved] = label[moved], number[which[~keeps[which]]]
        # The edges to nodes with a new number.
        many = degree[moved]
        at = np.repeat(first[moved] - np.r_[0, np.cumsum(many)[:-1]], many)
        edges = by_target[at + np.arange(len(at))] if len(at) else at
        change = _mix(value[np.repeat(label[moved], many)] + kind[code[edges]])
        change -= _mix(value[np.repeat(before, many)] + kind[code[edges]])
        np.add.at(total, source[edges], change)
        seen = np.unique(source[edges])
    return label


class _GivenUp(Exception):
    """The search for automorphisms has used up its limit."""


class _Symmetry:
    """The automorphisms of a network whose nodes have colors.

    Two nodes are only joined by a permutation of the nodes that was checked edge by edge.
    """

    def __init__(self, color, source, target, code, limit):
        import numpy as np

        self.n, self.color, self.limit = len(color), color, limit
        self.shade = color.tolist()  # looked up often, which is faster in a list
        self.source, self.target, self.code = source, target, code
        self.key = source * self.n + target
        rng = np.random.default_rng(2)
        self.kind = rng.integers(2**64, size=code.max(initial=0) + 1, dtype=np.uint64)
        self.kind = self.kind[code][:, None]
        self.value = rng.integers(2**64, size=self.n + 1, dtype=np.uint64)
        self.start = self.value[color]
        self.parent = list(range(self.n))
        self.around: list[dict[int, int]] = [{} for _ in range(self.n)]
        entries = (source.tolist(), target.tolist(), code.tolist())
        for u, v, c in zip(*entries, strict=True):
            self.around[u][v] = c

    def find(self, u):
        """The first node of the class of *u*, as far as it is known."""
        parent = self.parent
        while parent[u] != u:
            parent[u] = parent[parent[u]]
            u = parent[u]
        return u

    def join(self, pairs):
        """Put the nodes of every pair into one class."""
        for u, v in pairs:
            u, v = sorted((self.find(u), self.find(v)))
            self.parent[v] = u

    def swap(self, u, v, rng=None):
        """Try to trade places of *u* and *v*, and of others only where it is needed.

        Returns the nodes that move, as a dict, or None.  Pairs of neighbors with the same
        color are matched in order, or at random with *rng*, so None proves nothing.
        """
        around, color = self.around, self.shade
        moves, todo = {u: v, v: u}, [(u, v)]
        while todo:
            a, b = todo.pop()
            need, have = {}, {}
            for x, c in around[a].items():
                if x in moves:
                    if around[b].get(moves[x]) != c:
                        return None
                elif around[b].get(x) != c:
                    need.setdefault((color[x], c), []).append(x)
            for x, c in around[b].items():
                if x not in moves and around[a].get(x) != c:
                    have.setdefault((color[x], c), []).append(x)
            if {k: len(x) for k, x in need.items()} != {
                k: len(x) for k, x in have.items()
            }:
                return None
            for k, xs in need.items():
                ys = have[k]
                if rng is not None:
                    ys = [ys[i] for i in rng.permutation(len(ys))]
                for x, y in zip(xs, ys, strict=True):
                    if x in moves or y in moves:
                        return None
                    moves[x], moves[y] = y, x
                    todo.append((x, y))
        for a, b in moves.items():
            if {moves.get(x, x): c for x, c in around[a].items()} != around[b]:
                return None
        return moves

    def colorings(self, C):
        """Refine every column of colors in *C* on its own, without numbering the classes.

        Two columns that some permutation of the nodes maps to each other, without changing
        an edge, still do so afterwards.  Different columns therefore prove something.
        """
        import numpy as np

        def count(X):
            X = np.sort(X, axis=0)
            return (X[1:] != X[:-1]).sum(0)

        classes, active = count(C), np.arange(C.shape[1])
        while len(active):
            self.limit -= _STEP + len(active) * (self.n + len(self.source))
            if self.limit < 0:
                raise _GivenUp
            D = C[:, active]
            seen = _sum_by_source(_mix(D[self.target] + self.kind), self.source, self.n)
            D = _mix(D + seen)
            now = count(D)
            better = now > classes[active]
            active = active[better]
            classes[active], C[:, active] = now[better], D[:, better]
        return C

    def alone(self, nodes):
        """A coloring for each of *nodes*, in which this node starts with its own color."""
        import numpy as np

        C = np.repeat(self.start[:, None], len(nodes), axis=1)
        C[nodes, np.arange(len(nodes))] = _mix(self.start[nodes] + self.value[-1])
        return self.colorings(C)

    def choice(self, color):
        """Where the smallest class with several nodes is in the sorted array *color*."""
        import numpy as np

        begin = np.flatnonzero(np.r_[True, color[1:] != color[:-1]])
        length = np.diff(np.r_[begin, self.n])
        i = int(np.where(length > 1, length, self.n + 1).argmin())
        return begin[i], (begin[i] + length[i] if length[i] > 1 else begin[i])

    def signature(self, u, deep):
        """A number that all nodes in the automorphic class of *u* have in common.

        With *deep*, a second node gets its own color too, each one of a class in turn.
        """
        import numpy as np

        C = self.alone(np.array([u]))
        if deep:
            order = np.argsort(C[:, 0], kind="stable")
            begin, end = self.choice(C[order, 0])
            if end > begin:
                C = np.repeat(C, end - begin, axis=1)
                C[order[begin:end], np.arange(end - begin)] = _mix(
                    C[order[begin], :1] + self.value[-1]
                )
                C = self.colorings(C)
        return int(_mix(_mix(C).sum(0)).sum())

    def search(self, C):
        """A permutation that maps the first column of *C* to the second one, or None.

        None is a proof that there is none: the search goes through all cases.
        """
        import numpy as np

        here, there = (
            np.argsort(C[:, 0], kind="stable"),
            np.argsort(C[:, 1], kind="stable"),
        )
        color = C[here, 0]
        if (color != C[there, 1]).any():
            return None
        begin, end = self.choice(color)
        if begin == end:  # every node has its own color, so there is one candidate
            image = np.empty(self.n, dtype=np.int64)
            image[here] = there
            wanted = image[self.source] * self.n + image[self.target]
            order = np.argsort(wanted)
            same = (wanted[order] == self.key).all()
            same = same and (self.code[order] == self.code).all()
            same = same and (self.color[image] == self.color).all()
            return image if same else None
        # Fix one node of the smallest class with a choice, and try all partners.
        x, partners = here[begin], there[begin:end].tolist()
        for y in sorted(partners, key=lambda y: y != x):
            D = C.copy()
            D[x, 0] = D[y, 1] = _mix(C[x, :1] + self.value[-1])[0]
            image = self.search(self.colorings(D))
            if image is not None:
                return image
        return None

    def map(self, u, v):
        """A permutation that maps *u* to *v*, or None if there is none."""
        import numpy as np

        C = self.alone(np.array([u, v]))
        if (np.sort(C[:, 0]) != np.sort(C[:, 1])).any():
            return None
        # Often most nodes can stay where they are.  Try that first, but not for long.
        D, stay, limit = C.copy(), C[:, 0] == C[:, 1], self.limit
        D[stay] = _mix(D[stay] + self.value[:-1][stay, None])
        self.limit = short = min(limit, 100 * (_STEP + self.n + len(self.source)))
        try:
            image = self.search(self.colorings(D))
        except (_GivenUp, RecursionError):
            image = None
        self.limit += limit - short
        return self.search(C) if image is None else image


def _exact_automorphic(start, color, source, target, out, back):
    """The first node of every node's class, and the number of classes in doubt.

    *color* is the result of color refinement.
    """
    import numpy as np

    n = len(start)
    if not n:
        return start, 0
    code = _pair_codes(out, back)
    # Structurally equivalent nodes can trade places, so one of each class is enough.
    rep = _exact_structural(start, source, target, out, back)
    kept, of, size = np.unique(rep, return_inverse=True, return_counts=True)
    of = of.ravel()
    inside = np.zeros(len(kept), dtype=np.int64)
    within = of[source] == of[target]
    inside[of[source[within]]] = code[within] + 1
    look = np.c_[color[kept], size, inside]
    color = np.unique(look, axis=0, return_inverse=True)[1].ravel()
    is_kept = np.zeros(n, dtype=bool)
    is_kept[kept] = True
    edge = is_kept[source] & is_kept[target]
    network = _Symmetry(color, of[source[edge]], of[target[edge]], code[edge], _LIMIT)
    find, join = network.find, network.join

    cells: dict[int, list[int]] = {}
    for u, c in enumerate(color.tolist()):
        cells.setdefault(c, []).append(u)
    rng = np.random.default_rng(3)
    for cell in cells.values():
        known = cell[:1]  # some nodes that no permutation maps to each other so far
        for v in cell[1:]:
            known = list(dict.fromkeys(map(find, known)))
            for u in known:
                for attempt in range(4):
                    if find(u) == find(v):
                        break
                    moves = network.swap(u, v, rng if attempt else None)
                    if moves:
                        join(moves.items())
            if len(known) < 3:
                known.append(v)
    # What is left needs a proof: a permutation, or that there is none.
    doubt = 0
    for cell in cells.values():
        left = list(dict.fromkeys(map(find, cell)))
        if len(left) < 2:
            continue
        try:
            groups = [left]
            for deep in (False, True):
                split = []
                for nodes in groups:
                    alike: dict[int, list[int]] = {}
                    for u in nodes:
                        # Two nodes are compared directly.
                        number = network.signature(u, deep) if len(nodes) > 2 else 0
                        alike.setdefault(number, []).append(u)
                    split += alike.values()
                groups = split
            for nodes in groups:
                for i, v in enumerate(nodes):
                    for u in dict.fromkeys(map(find, nodes[:i])):
                        if find(u) == find(v):
                            break
                        image = network.map(u, v)
                        if image is not None:
                            join(enumerate(image.tolist()))
        except (_GivenUp, RecursionError):
            doubt += 1
    first = np.array([find(u) for u in range(network.n)])
    return kept[first[of]], doubt


def _quasi_stable(sides, start, color, k):
    """Split the groups *start* until there are *k*, or until they are stable (Rothko).

    Nodes with the same *color* stay together.  Each matrix in *sides* has the weights from
    the nodes of every color to all nodes.
    """
    import numpy as np

    _, first, of, size = np.unique(
        color, return_index=True, return_inverse=True, return_counts=True
    )
    of, group = of.ravel(), start[first]
    count = int(group.max()) + 1
    smallest = 1e-9 * max(float(abs(side).sum(axis=1).max()) for side in sides)
    # into[c, s, j]: the weight from a node of color c to group j; spread[i, s, j]: the
    # largest minus the smallest one in group i.
    into = np.zeros((len(first), len(sides), k))
    spread = np.zeros((k, len(sides), k))

    def measure(changed):
        for j in changed:
            for s, side in enumerate(sides):
                into[:, s, j] = side @ (group[of] == j).astype(float)
        high = np.full((count, len(sides), len(changed)), -np.inf)
        low = -high
        np.maximum.at(high, group, into[:, :, changed])
        np.minimum.at(low, group, into[:, :, changed])
        spread[:count, :, changed] = high - low
        for i in changed:
            values = into[group == i][:, :, :count]
            spread[i, :, :count] = values.max(0) - values.min(0)

    measure(list(range(count)))
    while count < k:
        i, s, j = np.unravel_index(
            spread[:count, :, :count].argmax(), (count, len(sides), count)
        )
        if spread[i, s, j] <= smallest:
            break
        inside, values = group == i, into[:, s, j]
        mean = np.average(values[inside], weights=size[inside])
        group[inside & (values > mean)] = count
        count += 1
        measure([int(i), count - 1])
    return group[of]


@not_implemented_for("multigraph")
def automorphic_equivalence(
    G: nx.Graph,
    n_groups: int | None = None,
    weight: str | None = "weight",
    within: Groups | None = None,
) -> dict[Hashable, int]:
    """Find nodes with the same position in the pattern of a network.

    Two nodes are automorphically equivalent if some rearrangement of all nodes maps one to
    the other and leaves the network as it was [1]_ [2]_.  They need not share a neighbor: the
    managers of two stores are equivalent if both have two workers.  With *n_groups*, nodes
    with *similar* positions are put together too, until that many groups are left.

    Parameters
    ----------
    G : graph
        A NetworkX graph, directed or undirected.
    n_groups : int, optional
        Number of groups.  ``None`` gives the exact classes, as many as there are.  You get
        fewer groups if fewer are enough to give the nodes of each group equal edges.
    weight : string or None, optional (default="weight")
        Edge attribute key used as the weight.  Equivalent nodes need equal weights.
        ``None`` compares only which edges there are.
    within : string, mapping or iterable of collections, optional
        Groups that the result never mixes, in any form that
        :func:`~nx_backbone.coarsen_graph` takes.  For a network with two kinds of nodes, pass
        ``"bipartite"``, the attribute that tells them apart.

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
        If *n_groups* is below 1 or below the number of groups in *within*.

    Warns
    -----
    UserWarning
        If the search for the exact classes takes too long.  The nodes of every class are
        still certainly equivalent, but some classes may belong together.

    See Also
    --------
    structural_equivalence : Nodes with the same edges to the same nodes.
    regular_equivalence : Nodes with the same role, whatever the number of neighbors.
    coarsen_graph : Merge every class into one node.
    networkx.algorithms.isomorphism.GraphMatcher : Find the rearrangements themselves.

    Notes
    -----
    **Exact classes** are found in three steps:

    1. *Color refinement* [3]_ starts with one class and splits it until all nodes of a class
       have the same number of neighbors in every class.  Nodes in different classes are
       certainly not equivalent.
    2. Nodes of one class are tested in pairs.  The function trades the places of the two
       and, where that is necessary, of their neighbors, and checks that every edge is still
       there.  Darga et al. [4]_ also use that symmetries often move few nodes.
    3. Pairs that fail go to a complete search, which gives single nodes their own color and
       refines again, as programs for graph isomorphism do [5]_.  It finds a rearrangement or
       proves that there is none.

    Step 3 matters for regular networks, in which every node has the same number of neighbors.
    In the Frucht graph, step 1 leaves one class, but no two of its 12 nodes are equivalent.
    The search can take very long in networks made for that purpose.  It then stops after 5 to
    15 seconds with a warning.  In all example networks of the package, with and without
    weights, steps 1 and 2 were enough.  Sparrow [6]_ has an earlier fast algorithm.

    **Groups of similar nodes** come from *quasi-stable coloring* [7]_, the algorithm called
    Rothko.  It starts with one group.  In every step it takes the group whose members differ
    most in their total weight to some other group, and splits it at the mean.  The result has
    no random part, and more groups only split the ones that you had.  Because it adds up
    weights, it measures *how many* edges a node has to each group.  Pass ``weight=None`` if a
    few heavy edges decide the result.

    Self-loops are ignored, and all nodes without edges form one class.  Weights must be equal
    to the last digit for the exact classes.

    **When not to use it.**  Most networks have few exact symmetries: ``us_airports`` has 379
    classes for 500 nodes without weights, and 497 with weights.  Merged classes do not keep
    *who* is connected with whom, so ``"r_squared"`` in
    :func:`~nx_backbone.coarsening_quality` can be low.  A manager with one worker and a
    manager with ten are not equivalent, because the numbers count; see
    :func:`~nx_backbone.regular_equivalence`.

    Exact classes take 0.2 seconds or less for the example networks, with up to 7,017 nodes,
    and 4 seconds for a random network with 100,000 nodes and a million edges.  Ten groups of
    similar nodes take 6 seconds there.

    References
    ----------
    .. [1] Everett, M. G., & Borgatti, S. P. (1988). Calculating role similarities: An
       algorithm that helps determine the orbits of a graph. *Social Networks*, 10(1), 77-91.
       https://doi.org/10.1016/0378-8733(88)90011-1
    .. [2] Hanneman, R. A., & Riddle, M. (2005). *Introduction to social network methods*.
       University of California, Riverside. https://faculty.ucr.edu/~hanneman/nettext/
    .. [3] Berkholz, C., Bonsma, P., & Grohe, M. (2017). Tight lower and upper bounds for the
       complexity of canonical colour refinement. *Theory of Computing Systems*, 60(4),
       581-614. https://doi.org/10.1007/s00224-016-9686-0
    .. [4] Darga, P. T., Sakallah, K. A., & Markov, I. L. (2008). Faster symmetry discovery
       using sparsity of symmetries. *Proceedings of the 45th Annual Design Automation
       Conference*, 149-154. https://doi.org/10.1145/1391469.1391509
    .. [5] McKay, B. D., & Piperno, A. (2014). Practical graph isomorphism, II. *Journal of
       Symbolic Computation*, 60, 94-112. https://doi.org/10.1016/j.jsc.2013.09.003
    .. [6] Sparrow, M. K. (1993). A linear algorithm for computing automorphic equivalence
       classes: The numerical signatures approach. *Social Networks*, 15(2), 151-170.
       https://doi.org/10.1016/0378-8733(93)90003-4
    .. [7] Kayali, M., & Suciu, D. (2022). Quasi-stable coloring for graph compression:
       Approximating max-flow, linear programs, and centrality. *Proceedings of the VLDB
       Endowment*, 16(4), 803-815. https://doi.org/10.14778/3574245.3574264

    Examples
    --------
    The example of chapter 12 in Hanneman and Riddle's textbook [2]_: three managers (B, C and
    D) of one owner (A), and their workers.  B and D have two workers each, so they are
    equivalent, and so are their four workers:

    >>> import networkx as nx
    >>> import nx_backbone as nb
    >>> G = nx.Graph(["AB", "AC", "AD", "BE", "BF", "CG", "DH", "DI"])
    >>> H = nb.coarsen_graph(G, nb.automorphic_equivalence(G, weight=None), weight=None)
    >>> list(H.nodes(data="members"))
    [(0, ['A']), (1, ['B', 'D']), (2, ['C']), (3, ['E', 'F', 'H', 'I']), (4, ['G'])]

    Four positions in the karate club.  The first group has the leaders of the two sides, who
    have 16 and 17 friends and share 4 of them:

    >>> G = nx.karate_club_graph()
    >>> groups = nb.automorphic_equivalence(G, n_groups=4, weight=None)
    >>> [[v for v in G if groups[v] == g] for g in range(3)]
    [[0, 33], [1, 32], [2, 3, 8, 13, 23, 31]]
    """
    import warnings

    import numpy as np

    from nx_backbone.statistical import _external_stacklevel

    start = _start_classes(G, within)
    _check_n_groups(n_groups, start)
    source, target, out, back = _neighbors(G, weight, "automorphic_equivalence")
    color = _refine(start, source, target, _pair_codes(out, back))
    if n_groups is not None and n_groups < len(np.unique(color)):
        A = nx.to_scipy_sparse_array(
            G, weight=weight, dtype=np.dtype(float), format="csr"
        )
        A.setdiag(0)
        # Nodes of one color have the same sums, so one node of each is enough.
        first = np.unique(color, return_index=True)[1]
        sides = [A[first], A.T.tocsr()[first]] if G.is_directed() else [A[first]]
        label = _quasi_stable(sides, start, color, int(n_groups))
    else:
        label, doubt = _exact_automorphic(start, color, source, target, out, back)
        if n_groups is not None and n_groups < len(np.unique(label)):
            label = color
        elif doubt:
            warnings.warn(
                f"automorphic_equivalence stopped its search in {doubt} group(s) of nodes "
                "that look alike, because it took too long. The nodes of a class are "
                "certainly equivalent, but some classes of these groups may belong together.",
                UserWarning,
                stacklevel=_external_stacklevel(),
            )
    return dict(zip(G, _in_order(label).tolist(), strict=True))


# ---------------------------------------------------------------------------
# Regular equivalence
# ---------------------------------------------------------------------------


def _exact_regular(start, source, target, code):
    """Split classes until equal nodes have edges to the same classes."""
    import numpy as np

    n = len(start)
    if not n:
        return start
    kinds = int(code.max(initial=0)) + 1
    rng = np.random.default_rng(4)
    while True:
        value = rng.integers(2**64, size=n, dtype=np.uint64)
        kind = rng.integers(2**64, size=kinds, dtype=np.uint64)
        label = np.unique(start, return_inverse=True)[1].ravel()
        count = 0
        while label.max() + 1 > count:
            count = int(label.max()) + 1
            # Every pair of a node and a (class, kind of edge) once, whatever the number.
            wide = count * kinds
            pair = np.unique(source * wide + label[target] * kinds + code)
            who, what = pair // wide, pair % wide
            seen = _mix(value[what // kinds] + kind[what % kinds])
            total = _sum_by_source(seen, who, n)
            order = np.lexsort((total, label))
            old, sums = label[order], total[order]
            step = (old[1:] != old[:-1]) | (sums[1:] != sums[:-1])
            before, label = label, np.empty(n, dtype=np.int64)
            label[order] = np.r_[0, np.cumsum(step)]
        # As for structural equivalence: check every class against its first node.
        _, first, label = np.unique(before, return_index=True, return_inverse=True)
        label = label.ravel()
        rep = first[label]
        number = np.bincount(who, minlength=n)
        wanted = rep[who] * wide + what
        at = np.minimum(np.searchsorted(pair, wanted), len(pair) - 1)
        if (number == number[rep]).all() and (pair[at] == wanted).all():
            return label


def _max_by_group(values, group, n):
    """The largest value of every group of columns; *group* is in order, and gaps give -1."""
    import numpy as np

    result = np.full((len(values), n), -1.0)
    if len(group):
        first = np.flatnonzero(np.r_[True, group[1:] != group[:-1]])
        result[:, group[first]] = np.maximum.reduceat(values, first, axis=1)
    return result


def _best_partners(M, source, target, out, back, few):
    """The best partner of every neighbor *k* of a node among the neighbors of every node *j*.

    Yields blocks ``(owner, best, union)``.  Their rows are the neighbors *k*, once for every
    kind of edge, and *owner* says which nodes have such an edge.  *best* is the similarity
    of *k* and its partner in *j*'s neighborhood, times the weight that both edges share.
    *union* has the larger of the two weights.
    """
    import numpy as np
    from scipy import sparse

    def owners(column, width):
        ones = np.ones(len(source))
        return sparse.csc_array((ones, (source, column)), shape=(n, width))

    n, wide = len(M), max(1, 4_000_000 // (len(source) + len(M)))
    if few is not None:
        # Few different weights: the partner only depends on *k* and the kind of edge.
        kinds, kind = few
        part = [(source[kind == t], target[kind == t]) for t in range(len(kinds))]
        owner = owners(kind * n + target, len(kinds) * n)
        for i in range(0, n, wide):
            nodes = np.arange(i, min(i + wide, n))
            nearest = [_max_by_group(M[nodes][:, v], u, n) for u, v in part]
            for t, (a, b) in enumerate(kinds.tolist()):
                best, union = np.full((len(nodes), n), -1.0), np.zeros((len(nodes), n))
                for near, (c, d) in zip(nearest, kinds.tolist(), strict=True):
                    value = np.where(near < 0, -1, near * (min(a, c) + min(b, d)))
                    size = max(a, c) + max(b, d)
                    same = np.abs(value - best) <= 1e-12
                    np.minimum(union, size, out=union, where=same)
                    np.copyto(union, size, where=value > best + 1e-12)
                    np.maximum(best, value, out=best)
                yield owner[:, t * n + nodes], np.maximum(best, 0), union
        return
    look, column = np.unique(np.c_[target, out, back], axis=0, return_inverse=True)
    owner = owners(column.ravel(), len(look))
    first = np.flatnonzero(np.r_[True, source[1:] != source[:-1]])
    length = np.diff(np.r_[first, len(source)])
    for i in range(0, len(look), wide):
        nodes = look[i : i + wide, 0].astype(np.int64)
        a, b = look[i : i + wide, 1, None], look[i : i + wide, 2, None]
        value = (np.minimum(a, out) + np.minimum(b, back)) * M[nodes][:, target]
        best = np.maximum.reduceat(value, first, axis=1)
        size = np.maximum(a, out) + np.maximum(b, back)
        size[value < np.repeat(best, length, axis=1) - 1e-12] = np.inf
        full, union = np.zeros((len(nodes), n)), np.zeros((len(nodes), n))
        full[:, source[first]] = best
        union[:, source[first]] = np.minimum.reduceat(size, first, axis=1)
        yield owner[:, i : i + wide], full, union


def _rege(start, source, target, out, back, rounds=3):
    """REGE: how well the neighbors of two nodes can be matched, for all pairs of nodes.

    *out* and *back* are the weights of the edges in both directions.
    """
    import numpy as np

    n = len(start)
    alike = start[:, None] == start
    alone = np.ones(n, dtype=bool)
    alone[source] = False
    kinds, kind = np.unique(np.c_[out, back], axis=0, return_inverse=True)
    few = (kinds, kind.ravel()) if len(kinds) <= 8 else None
    M = alike.astype(float)
    for _ in range(rounds):
        total, most = np.zeros((n, n)), np.zeros((n, n))
        blocks = _best_partners(M, source, target, out, back, few)
        for owner, best, union in blocks:
            total += owner @ best
            most += owner @ union
        total, most = total + total.T, most + most.T
        M = np.divide(total, most, out=np.zeros((n, n)), where=most > 0)
        M[np.ix_(alone, alone)] = 1
        M[~alike] = 0
        np.fill_diagonal(M, 1)
    return M


@not_implemented_for("multigraph")
def regular_equivalence(
    G: nx.Graph,
    n_groups: int | None = None,
    weight: str | None = "weight",
    method: str = "rege",
    within: Groups | None = None,
) -> dict[Hashable, int]:
    """Find nodes with the same role: edges to the same kinds of nodes, however many.

    Two nodes are regularly equivalent if each has the same edges to the same *classes* of
    nodes [1]_ [2]_.  A manager with one worker and a manager with ten are equivalent, if their
    workers are.  With *n_groups*, nodes with *similar* roles are put together too, until that
    many groups are left.  Made for directed networks, such as orders, trade or food webs.

    Parameters
    ----------
    G : graph
        A NetworkX graph.  An undirected one needs *within* or edges with different weights;
        see *Notes*.
    n_groups : int, optional
        Number of groups.  ``None`` gives the exact classes, as many as there are.  If there
        are no more than *n_groups* exact classes, you get the exact ones.
    weight : string or None, optional (default="weight")
        Edge attribute key used as the weight.  The exact classes treat every weight as a kind
        of edge of its own, as for "friend" and "kin".  ``None`` compares only which edges
        there are.
    method : {"rege", "shares"}, optional (default="rege")
        How similar roles are found.  Only used with *n_groups*, and not for negative weights.

        - ``"rege"``: average linkage of the similarities from REGE [1]_ [3]_, after three
          rounds.
        - ``"shares"``: split the nodes step by step by the share of their weight that goes to
          each group.  Much faster, for networks with more than a few thousand nodes.
    within : string, mapping or iterable of collections, optional
        Groups to start from, in any form that :func:`~nx_backbone.coarsen_graph` takes.  The
        result never mixes them.

    Returns
    -------
    classes : dict
        The number of the class of every node.  Classes are numbered 0, 1, ... in the order of
        their first nodes in *G*.

    Raises
    ------
    NetworkXError
        If an edge has no *weight* attribute, or one that is not a finite number, or a negative
        one with *n_groups*, or if a node lacks the attribute *within*.
    ValueError
        If *G* is undirected and has one kind of edges, and *within* is not given.  Also if
        *n_groups* is below 1 or below the number of groups in *within*, or if *method* is
        unknown.

    See Also
    --------
    automorphic_equivalence : The numbers of neighbors count too.  Works for undirected graphs.
    structural_equivalence : Nodes with the same edges to the same nodes.
    coarsening_quality : ``"regular_blocks"`` measures how well the groups follow the rule.
    coarsen_graph : Merge every class into one node.

    Notes
    -----
    **Undirected networks.**  The function looks for the fewest classes that follow the rule.
    In an undirected network, a single class of all nodes with an edge does: each has an edge to
    a node of this class.  That says nothing, so the function asks for *within*, such as an
    attribute that marks some of the nodes.  Or use
    :func:`~nx_backbone.automorphic_equivalence`.  In a directed network, nodes that only send
    or only receive edges give a start.  If there are none, you can also get a single class.

    **Exact classes** start with one class and split it until all nodes of a class have edges to
    the same classes, like CATREGE in the textbook of Hanneman and Riddle [2]_.  The
    random numbers that speed this up are checked at the end, so the result is exact and the
    same every time.  An edge in both directions counts as a kind of its own.  Therefore the
    classes can be smaller than those of a definition that looks at each direction alone.  They
    follow that definition as well.  Everett and Borgatti [4]_ give the theory; Paige and
    Tarjan [5]_ have a faster way to split, which this function does not use.

    **REGE** starts with a similarity of 1 for all pairs.  In every round, it finds for each
    neighbor of one node the best match among the neighbors of the other: the same weights in
    both directions, and a high similarity from the round before.  The new similarity is the
    matched weight as a share of the largest that is possible.  Different programs differ in
    details [6]_; this one matches both directions of an edge together.

    ``method="shares"`` is an adaptation made for this package, not a published method.  It is
    the *quasi-stable coloring* of :func:`~nx_backbone.automorphic_equivalence` [7]_ for shares
    of the weight in place of sums, because roles do not depend on numbers.  Scholkemper and
    Schaub [8]_ approximate roles in which the numbers count.

    **How well it works.**  In simulated organizations with six heads, 18 managers and 60
    workers, both methods found the three ranks without an error.  With 10% random edges, the
    agreement with the ranks (normalized mutual information) fell to 0.73 for ``"rege"`` and
    0.66 for ``"shares"``.  A single extra edge can give a node another role.

    **When not to use it.**  Most real networks have few nodes with exactly the same role:
    ``c_elegans`` has 426 classes for 446 nodes.  Groups with a similar role can have few edges
    to the same nodes, so ``"r_squared"`` in :func:`~nx_backbone.coarsening_quality` is often
    low.

    Exact classes take 7 seconds for a random network with 100,000 nodes and a million edges.
    REGE takes 0.2 seconds for ``c_elegans`` without weights and 3 seconds with them, because
    it then has to compare all pairs of edges.  A network with 4,000 nodes and 20,000 edges takes
    40 seconds without weights, and 0.1 seconds with ``method="shares"``.

    Self-loops are ignored, and all nodes without edges form one class.

    References
    ----------
    .. [1] White, D. R., & Reitz, K. P. (1983). Graph and semigroup homomorphisms on networks
       of relations. *Social Networks*, 5(2), 193-234.
       https://doi.org/10.1016/0378-8733(83)90025-4
    .. [2] Hanneman, R. A., & Riddle, M. (2005). *Introduction to social network methods*.
       University of California, Riverside. https://faculty.ucr.edu/~hanneman/nettext/
    .. [3] Borgatti, S. P., & Everett, M. G. (1993). Two algorithms for computing regular
       equivalence. *Social Networks*, 15(4), 361-376.
       https://doi.org/10.1016/0378-8733(93)90012-A
    .. [4] Everett, M. G., & Borgatti, S. P. (1994). Regular equivalence: General theory. *The
       Journal of Mathematical Sociology*, 19(1), 29-52.
       https://doi.org/10.1080/0022250X.1994.9990134
    .. [5] Paige, R., & Tarjan, R. E. (1987). Three partition refinement algorithms. *SIAM
       Journal on Computing*, 16(6), 973-989. https://doi.org/10.1137/0216062
    .. [6] Žiberna, A. (2008). Direct and indirect approaches to blockmodeling of valued
       networks in terms of regular equivalence. *The Journal of Mathematical Sociology*,
       32(1), 57-84. https://doi.org/10.1080/00222500701790207
    .. [7] Kayali, M., & Suciu, D. (2022). Quasi-stable coloring for graph compression:
       Approximating max-flow, linear programs, and centrality. *Proceedings of the VLDB
       Endowment*, 16(4), 803-815. https://doi.org/10.14778/3574245.3574264
    .. [8] Scholkemper, M., & Schaub, M. T. (2023). An optimization-based approach to node role
       discovery in networks: Approximating equitable partitions. *Advances in Neural
       Information Processing Systems*, 36, 71358-71374. https://doi.org/10.52202/075280-3125

    Examples
    --------
    The example of chapter 15 in Hanneman and Riddle's textbook [2]_, in which an owner (A)
    gives orders to three managers (B, C and D), and they to their workers.  All managers have
    the same role, although C has one worker and the others have two:

    >>> import networkx as nx
    >>> import nx_backbone as nb
    >>> G = nx.DiGraph(["AB", "AC", "AD", "BE", "BF", "CG", "DH", "DI"])
    >>> H = nb.coarsen_graph(G, nb.regular_equivalence(G, weight=None), weight=None)
    >>> list(H.nodes(data="members"))
    [(0, ['A']), (1, ['B', 'C', 'D']), (2, ['E', 'F', 'G', 'H', 'I'])]
    >>> list(H.edges)
    [(0, 1), (1, 2)]

    Without directions, start from what you know, here who is a manager.  The owner is then
    like a worker, who also has edges to managers only:

    >>> managers = {v: v in "BCD" for v in G}
    >>> classes = nb.regular_equivalence(G.to_undirected(), weight=None, within=managers)
    >>> classes["A"] == classes["E"]
    True
    """
    import numpy as np
    from scipy import sparse

    from nx_backbone.structural import _check_weights

    if method not in ("rege", "shares"):
        raise ValueError(f"method must be 'rege' or 'shares', got {method!r}")
    start = _start_classes(G, within)
    _check_n_groups(n_groups, start)
    source, target, out, back = _neighbors(G, weight, "regular_equivalence")
    code = _pair_codes(out, back)
    if not G.is_directed() and within is None and len(code) and not code.any():
        raise ValueError(
            "In an undirected graph with one kind of edges, all nodes that have an edge are "
            "regularly equivalent. Pass groups to start from as within=, such as a node "
            "attribute, or use automorphic_equivalence, which counts the neighbors."
        )
    label = _exact_regular(start, source, target, code)
    n_classes = int(label.max(initial=-1)) + 1
    if n_groups is not None and n_groups < n_classes:
        if weight is not None:
            _check_weights(G, weight, "regular_equivalence", sign="nonnegative")
        n, n_groups = len(G), int(n_groups)
        A = nx.to_scipy_sparse_array(
            G, weight=weight, dtype=np.dtype(float), format="csr"
        )
        A.setdiag(0)
        if method == "rege":
            a, b = A[source, target], A[target, source]
            used = a + b > 0
            M = _rege(start, source[used], target[used], a[used], b[used])
            D = 1 - M
            D[label[:, None] == label] = 0
            label = _linkage_groups(D, n_groups, start)
        else:
            # The mean share of each class: exactly equivalent nodes stay together.
            member = sparse.csr_array((np.ones(n), (label, np.arange(n))))
            sides = []
            for side in [A, A.T.tocsr()] if G.is_directed() else [A]:
                strength = side.sum(axis=1)
                share = np.divide(1, strength, out=np.zeros(n), where=strength > 0)
                scale = sparse.diags_array(1 / np.bincount(label))
                sides.append(
                    (scale @ member @ sparse.diags_array(share) @ side).tocsr()
                )
            label = _quasi_stable(sides, start, label, n_groups)
    return dict(zip(G, _in_order(label).tolist(), strict=True))


append_complexity_docstrings(globals(), _COMPLEXITY)
