"""
Graph coarsening: a smaller network whose nodes are groups of nodes.

A backbone keeps the nodes and drops edges.  Coarsening keeps the weight and merges nodes:
every group of nodes becomes one node, and the weight between two groups is the sum of the
weights between their nodes.  The result answers questions about groups, such as which
departments work together, and is small enough to draw or to analyze with a slow method.

:func:`~nx_backbone.coarsen_graph` merges groups that you already have: a node attribute, or
communities from another function.  :func:`~nx_backbone.uncoarsen` goes back, and gives every
original node the value that its group has in the small network.  :func:`~nx_backbone.coarsening_quality`
measures what got lost.

:func:`~nx_backbone.matching_coarsening` finds the groups itself: it merges neighbors, pair by pair,
until the network has the number of nodes that you ask for.

:func:`~nx_backbone.kron_reduction` makes a network smaller in another way.  It merges nothing:
it keeps the nodes that you choose, and replaces the paths through all others with edges.
"""

from __future__ import annotations

import math
import warnings
from collections import Counter
from collections.abc import Hashable, Iterable, Mapping
from itertools import pairwise
from numbers import Integral, Real
from typing import TYPE_CHECKING, Any, Literal

import networkx as nx

from nx_backbone._docstrings import append_complexity_docstrings
from nx_backbone._typing import not_implemented_for
from nx_backbone._weights import python_number

if TYPE_CHECKING:
    from collections.abc import Collection

    from nx_backbone._typing import Seed

    type Groups = str | Mapping[Hashable, Hashable] | Iterable[Collection[Hashable]]

__all__ = [
    "coarsen_graph",
    "coarsening_quality",
    "kron_reduction",
    "matching_coarsening",
    "uncoarsen",
]

#: Attributes that :func:`coarsen_graph` writes on the nodes of its result.
_WRITTEN = ("members", "n_members", "internal_weight", "internal_density")

_COMPLEXITY = {
    "coarsen_graph": {"time": "O(n + m)", "space": "O(n + m)"},
    "coarsening_quality": {
        "time": "O(n^3)",
        "space": "O(n^2)",
        "notes": (
            "For the eigenvalues of up to 1,000 nodes; larger networks use a sparse solver. "
            "Everything else takes O(n + m)."
        ),
    },
    "kron_reduction": {
        "time": "O(r^3 + r^2 k + r k^2)",
        "space": "O(r^2 + k^2)",
        "notes": (
            "For r connected removed nodes with k kept neighbors. A sparse factorization is "
            "much faster for sparse networks. k^2 is the size of a complete result."
        ),
    },
    "matching_coarsening": {
        "time": "O(L m log m)",
        "space": "O(n + m)",
        "notes": "L is the number of passes, about log2(n / n_nodes), and more with large hubs.",
    },
    "uncoarsen": {"time": "O(n)", "space": "O(n)"},
}


def _group_labels(G, groups):
    """``{node: label}`` for every node of *G* (see :func:`coarsen_graph`)."""
    if isinstance(groups, str):
        labels = dict(G.nodes(data=groups))
        for v, d in G.nodes(data=True):
            if groups not in d:
                raise nx.NetworkXError(f"Node {v!r} has no {groups!r} attribute.")
    elif isinstance(groups, Mapping):
        for v in G:
            if v not in groups:
                raise ValueError(f"groups has no entry for node {v!r}.")
        labels = {v: groups[v] for v in G}
    elif isinstance(groups, Iterable):
        found = {}
        for i, group in enumerate(groups):
            if isinstance(group, str) or not isinstance(group, Iterable):
                raise TypeError(
                    "groups must be a node attribute, a mapping from node to group, "
                    f"or collections of nodes, got {group!r} in place of a collection."
                )
            for v in group:
                if v not in G:
                    raise ValueError(f"groups has {v!r}, which is not a node of G.")
                if v in found:
                    raise ValueError(f"Node {v!r} is in more than one group.")
                found[v] = i
        for v in G:
            if v not in found:
                raise ValueError(f"Node {v!r} is in no group.")
        labels = {v: found[v] for v in G}
    else:
        raise TypeError(
            "groups must be a node attribute, a mapping from node to group, or "
            f"collections of nodes, got {type(groups).__name__}."
        )
    for v, label in labels.items():
        if label is None:
            raise ValueError(f"The group of node {v!r} is None.")
        if not isinstance(label, Hashable):
            raise TypeError(f"The group of node {v!r} is not hashable: {label!r}.")
    return labels


def _merge_values(values):
    """The value of a group: equal values as they are, numbers averaged, else the mode."""
    values = [python_number(x) for x in values]
    first = values[0]
    if all(type(x) is type(first) and x == first for x in values):
        return first
    if all(isinstance(x, Real) and not isinstance(x, bool) for x in values):
        return sum(values) / len(values)
    return Counter(values).most_common(1)[0][0]  # the first of equally common ones


@not_implemented_for("multigraph")
def coarsen_graph(
    G: nx.Graph, groups: Groups, weight: str | None = "weight"
) -> nx.Graph:
    """Merge every group of nodes into one node.

    The weight between two groups is the sum of the weights between their nodes [1]_ [2]_.
    No weight gets lost: what lies inside a group is stored on its node.

    Parameters
    ----------
    G : graph
        A NetworkX graph, directed or undirected.
    groups : string, mapping or iterable of collections
        The group of every node: the name of a node attribute, a mapping such as
        ``{node: group}``, or collections of nodes, as the community functions of NetworkX
        return them.  Groups in collections are numbered 0, 1, ...
    weight : string or None, optional (default="weight")
        Edge attribute key used as the weight.  ``None`` counts every edge as 1, and the
        result has the counts in ``"weight"``.

    Returns
    -------
    H : graph
        A new graph with one node per group, of the same type as *G*.  Its nodes are the
        labels of the groups.

        - Nodes have ``"members"`` (a list of nodes of *G*), ``"n_members"``,
          ``"internal_weight"`` (the total weight of the edges inside the group) and
          ``"internal_density"`` (the share of pairs of members with an edge).
        - Edges have the summed *weight*, ``"n_edges"`` (the number of edges between the two
          groups) and ``"density"`` (their share of all possible ones).
        - Other node attributes of *G* are summarized: values that are all equal stay as
          they are, numbers are averaged, and other values become the most common one.

    Raises
    ------
    NetworkXError
        If a node lacks the attribute *groups*, or if an edge has no *weight* attribute or
        one that is not a finite number.
    ValueError
        If a node has no group, is in two groups, or has the group ``None``.
    TypeError
        If *groups* has another type, or if a label is not hashable.

    Warns
    -----
    UserWarning
        If a node attribute of *G* has one of the four names above, and gets replaced.

    See Also
    --------
    uncoarsen : Give every original node the value of its group.
    hypergeometric_filter : Test edges, given the weight within and between groups.
    networkx.algorithms.minors.quotient_graph : Merge nodes with your own rules.

    Notes
    -----
    The sum keeps the size of every cut that does not split a group.  In matrices, with
    ``Q[v, g] = 1`` if node *v* is in group *g*, the weights of *H* are ``Q.T @ A @ Q``, and the
    Laplacian of *H* is ``Q.T @ L @ Q``.

    *H* has no self-loops, because most methods in this package ignore them.  Add
    ``"internal_weight"`` as a self-loop for a method that needs one.  Self-loops of *G* count
    in ``"internal_weight"``, but not in ``"internal_density"``, which is 0 for a group of one
    node.

    Large groups have more pairs of nodes, so they get more weight between them.  To compare
    groups of different sizes, look at ``"density"``, or test the weights with a backbone
    method.  For undirected graphs, the density between groups of sizes *a* and *b* is
    ``n_edges / (a * b)``.

    Values that cannot be counted, such as lists, are left out of the summary, and so is the
    attribute ``"bipartite"`` of a group with both kinds of nodes.

    References
    ----------
    .. [1] Loukas, A. (2019). Graph reduction with spectral and cut guarantees.
       *Journal of Machine Learning Research*, 20(116), 1-42.
       https://jmlr.org/papers/v20/18-680.html
    .. [2] Joly, A., Keriven, N., & Roumy, A. (2025). Taxonomy of reduction matrices for
       graph coarsening. *Advances in Neural Information Processing Systems*, 38,
       106463-106488. https://doi.org/10.52202/085713-3211

    Examples
    --------
    The karate club split into two clubs.  Of its 78 edges, 11 join members who later went to
    different clubs:

    >>> import networkx as nx
    >>> import nx_backbone as nb
    >>> G = nx.karate_club_graph()
    >>> H = nb.coarsen_graph(G, "club")
    >>> list(H.nodes(data="n_members"))
    [('Mr. Hi', 17), ('Officer', 17)]
    >>> H.edges["Mr. Hi", "Officer"]["n_edges"]
    11
    >>> list(H.nodes(data="internal_weight"))
    [('Mr. Hi', 106), ('Officer', 100)]

    Communities from another function work directly:

    >>> communities = nx.community.greedy_modularity_communities(G, weight="weight")
    >>> nb.coarsen_graph(G, communities).number_of_nodes() == len(communities)
    True
    """
    from nx_backbone.statistical import _external_stacklevel
    from nx_backbone.structural import _check_weights, _number

    if weight is not None:
        _check_weights(G, weight, "coarsen_graph")
    label = _group_labels(G, groups)
    replaced = {name for _, d in G.nodes(data=True) for name in _WRITTEN if name in d}
    if replaced:
        warnings.warn(
            f"coarsen_graph replaces the node attributes {sorted(replaced)} of G in its "
            "result. If G is a coarse graph itself, the members are now its nodes.",
            UserWarning,
            stacklevel=_external_stacklevel(),
        )
    members: dict[Hashable, list] = {}
    for v, g in label.items():
        members.setdefault(g, []).append(v)
    H = G.__class__()
    H.graph.update(G.graph)
    H.add_nodes_from(members)

    inside_weight, inside_edges = dict.fromkeys(members, 0), dict.fromkeys(members, 0)
    key = "weight" if weight is None else weight
    for u, v, d in G.edges(data=True):
        w = 1 if weight is None else _number(python_number(d[weight]))
        g, h = label[u], label[v]
        if g == h:
            inside_weight[g] += w
            inside_edges[g] += u != v
        elif H.has_edge(g, h):
            edge = H.edges[g, h]
            edge[key] += w
            edge["n_edges"] += 1
        else:
            H.add_edge(g, h, **{key: w, "n_edges": 1})
    for g, h, edge in H.edges(data=True):
        edge["density"] = edge["n_edges"] / (len(members[g]) * len(members[h]))

    for g, nodes in members.items():
        n = len(nodes)
        attributes = {}
        for name in dict.fromkeys(name for v in nodes for name in G.nodes[v]):
            values = [G.nodes[v][name] for v in nodes if name in G.nodes[v]]
            if not all(isinstance(x, Hashable) for x in values):
                continue
            if name == "bipartite" and len(set(values)) > 1:
                continue
            attributes[name] = _merge_values(values)
        pairs = n * (n - 1) if G.is_directed() else n * (n - 1) // 2
        attributes |= {
            "members": nodes,
            "n_members": n,
            "internal_weight": inside_weight[g],
            "internal_density": inside_edges[g] / pairs if pairs else 0.0,
        }
        H.nodes[g].update(attributes)
    return H


def _members(g, data):
    """The original nodes that node *g* of a coarse graph stands for."""
    if not isinstance(data.get("members"), list):
        raise nx.NetworkXError(
            f"Node {g!r} has no list of members; H must come from coarsen_graph."
        )
    return data["members"]


def uncoarsen(H: nx.Graph, values: str | Mapping[Hashable, Any]) -> dict[Hashable, Any]:
    """Give every original node the value of its group.

    For results that were calculated on the small network, such as communities, positions or
    centralities.

    Parameters
    ----------
    H : graph
        A graph from :func:`~nx_backbone.coarsen_graph`.
    values : string or mapping
        The value of every node of *H*: the name of a node attribute, or a mapping such as
        ``{group: value}``.

    Returns
    -------
    values : dict
        The value of every node of the original graph.

    Raises
    ------
    NetworkXError
        If *H* does not come from :func:`~nx_backbone.coarsen_graph`, or if a node lacks the
        attribute *values*.
    ValueError
        If *values* has no entry for a node of *H*.

    See Also
    --------
    coarsen_graph : Merge every group of nodes into one node.

    Examples
    --------
    Find communities among the groups, then look them up for the members of the karate club:

    >>> import networkx as nx
    >>> import nx_backbone as nb
    >>> G = nx.karate_club_graph()
    >>> pairs = nx.max_weight_matching(G)
    >>> groups = [*pairs, *({v} for v in G if not any(v in pair for pair in pairs))]
    >>> H = nb.coarsen_graph(G, groups)
    >>> strength = nb.uncoarsen(H, dict(H.degree(weight="weight")))
    >>> len(strength)
    34
    """
    for g, d in H.nodes(data=True):
        _members(g, d)
        if isinstance(values, str):
            if values not in d:
                raise nx.NetworkXError(f"Node {g!r} has no {values!r} attribute.")
        elif g not in values:
            raise ValueError(f"values has no entry for node {g!r}.")
    if isinstance(values, str):
        values = dict(H.nodes(data=values))
    return {v: values[g] for g, nodes in H.nodes(data="members") for v in nodes}


def _smallest_eigenpairs(L, k):
    """The *k* smallest eigenvalues of a Laplacian, in order, and their eigenvectors."""
    import numpy as np
    from scipy.linalg import eigh
    from scipy.sparse.linalg import eigsh

    n = L.shape[0]
    if n <= 1000 or k >= n // 4:
        return eigh(L.toarray(), subset_by_index=(0, k - 1))
    # Inverse iteration just below zero, where L minus the shift is positive definite.
    shift = -1e-3 * L.diagonal().mean()
    start = np.random.default_rng(0).standard_normal(n)
    values, vectors = eigsh(L.tocsc(), k=k, sigma=shift, which="LM", v0=start)
    order = np.argsort(values)
    return values[order], vectors[:, order]


def _spectral_loss(A, group, sizes, k):
    """``(eigenvalue_error, spectral_error)`` of a symmetric matrix *A* without diagonal."""
    import numpy as np
    from scipy import sparse
    from scipy.sparse.csgraph import connected_components, laplacian

    n, n_groups = A.shape[0], len(sizes)
    zeros, _ = connected_components(A, directed=False)
    k = min(k, n - zeros)
    if k < 1:
        return 0.0, 0.0
    L = laplacian(A).tocsr()
    values, X = _smallest_eigenpairs(L, zeros + k)
    # The projection onto vectors that are constant in every group.
    Q = sparse.csr_array((np.ones(n), (np.arange(n), group)), shape=(n, n_groups))
    lost = X - ((Q.T @ X) / sizes[:, None])[group]
    # Vectors with eigenvalue 0 are constant in every component; a group that joins
    # components breaks one of them, and the error has no bound.
    if (lost[:, :zeros] * (L @ lost[:, :zeros])).sum() > 1e-9 * values[-1]:
        spectral = math.inf
    else:
        scaled = lost[:, zeros:] / np.sqrt(values[zeros:])
        gram = scaled.T @ (L @ scaled)
        spectral = math.sqrt(max(np.linalg.eigvalsh((gram + gram.T) / 2)[-1], 0.0))
    if n_groups <= zeros:
        return math.nan, spectral
    half = sparse.diags_array(1 / np.sqrt(sizes))
    coarse = (half @ (Q.T @ L @ Q) @ half).tocsr()
    last = min(zeros + k, n_groups)
    coarse_values, _ = _smallest_eigenpairs(coarse, last)
    exact = values[zeros:last]
    return float(np.mean(np.abs(coarse_values[zeros:] - exact) / exact)), spectral


@not_implemented_for("multigraph")
def coarsening_quality(
    G: nx.Graph, H: nx.Graph, weight: str | None = "weight", k: int = 10
) -> dict[str, float]:
    """Measure what a coarse network has lost.

    Compares *G* with the network that *H* stands for, in which the weight between two groups
    is spread evenly over their pairs of nodes.

    Parameters
    ----------
    G : graph
        The original NetworkX graph.
    H : graph
        A coarse version of *G*, from :func:`~nx_backbone.coarsen_graph` or another function
        that stores the members of every group.
    weight : string or None, optional (default="weight")
        Edge attribute key used as the weight in *G*.  ``None`` counts every edge as 1.
    k : int, optional (default=10)
        Number of eigenvalues, from the smallest one above 0, that the two spectral measures
        compare.

    Returns
    -------
    quality : dict
        - ``"node_fraction"`` and ``"edge_fraction"``: size of *H* as a share of the size of
          *G*.
        - ``"internal_weight"``: share of the weight that lies inside groups, where *H* does
          not show it.
        - ``"r_squared"``: share of the variation of the weights over all pairs of nodes that
          the groups explain.  It is 1 if nodes of a group have the same neighbors, with the
          same weights, and near 0 for random groups.
        - ``"reconstruction_error"``: sum of the squared differences between the weights in
          *G* and those rebuilt from *H*, as a share of the sum of the squared weights.  0 is
          perfect.
        - ``"regular_blocks"``: share of the connected pairs of groups in which every node of
          each group has an edge to the other group.  It is 1 for a regular equivalence.
        - ``"eigenvalue_error"``: mean relative difference of the *k* smallest eigenvalues
          above 0 of the Laplacian [2]_.  0 is perfect.
        - ``"spectral_error"``: the smallest *epsilon* for which *H* is a restricted spectral
          approximation of *G* [1]_, for the eigenvectors of these eigenvalues.  0 is perfect.

    Raises
    ------
    NetworkXError
        If the groups of *H* do not contain every node of *G* exactly once, or if an edge has
        no *weight* attribute, or one that is negative or not a finite number.
    ValueError
        If *k* is below 1.

    See Also
    --------
    coarsen_graph : Merge every group of nodes into one node.
    compare_backbones : Measure what a backbone has kept.

    Notes
    -----
    The measures answer different questions, and good groups for one can be poor for another.
    The spectral ones are for groups of neighbors: they say whether slow processes, such as
    diffusion between communities, work the same way in *H*.  ``"r_squared"``,
    ``"reconstruction_error"`` and ``"regular_blocks"`` are for groups with the same role,
    which need not have edges inside.  Compare groupings with the same number of groups,
    because all measures improve with more groups.

    A larger group has more edges, and so a larger Laplacian eigenvalue, also when nothing is
    lost.  The eigenvalues are therefore those of ``S @ Q.T @ L @ Q @ S``, where the diagonal
    matrix *S* has one over the square root of each group's size.  They are never below the
    eigenvalues of *G* [1]_.  Without this correction the error of the karate club, merged into
    10 groups, looks several times as large.

    Self-loops are ignored.  The spectral measures ignore the direction of edges: the weights of
    both directions are added up.  ``"spectral_error"`` is infinite if a group joins nodes
    from different components.  ``"eigenvalue_error"`` compares fewer than *k* eigenvalues if
    *H* is small, and is NaN if *H* has no more nodes than *G* has components.

    References
    ----------
    .. [1] Loukas, A. (2019). Graph reduction with spectral and cut guarantees.
       *Journal of Machine Learning Research*, 20(116), 1-42.
       https://jmlr.org/papers/v20/18-680.html
    .. [2] Joly, A., Keriven, N., & Roumy, A. (2025). Taxonomy of reduction matrices for
       graph coarsening. *Advances in Neural Information Processing Systems*, 38,
       106463-106488. https://doi.org/10.52202/085713-3211

    Examples
    --------
    Compare communities with groups of the same sizes, but random members:

    >>> import random
    >>> import networkx as nx
    >>> import nx_backbone as nb
    >>> G = nx.karate_club_graph()
    >>> communities = nx.community.greedy_modularity_communities(G, weight="weight")
    >>> nodes = random.Random(1).sample(list(G), len(G))
    >>> mixed = [[nodes.pop() for _ in group] for group in communities]
    >>> for groups in (communities, mixed):
    ...     quality = nb.coarsening_quality(G, nb.coarsen_graph(G, groups))
    ...     print({name: round(quality[name], 2) for name in ("internal_weight", "r_squared")})
    {'internal_weight': 0.86, 'r_squared': 0.16}
    {'internal_weight': 0.39, 'r_squared': 0.01}
    """
    import numpy as np
    from scipy import sparse

    from nx_backbone.structural import _check_weights, _number

    if k < 1:
        raise ValueError(f"k must be at least 1, got {k!r}.")
    if weight is not None:
        _check_weights(G, weight, "coarsening_quality", sign="nonnegative")
    members = [_members(g, d) for g, d in H.nodes(data=True)]
    group_of = {v: i for i, nodes in enumerate(members) for v in nodes}
    if sum(map(len, members)) != len(G) or any(v not in group_of for v in G):
        raise nx.NetworkXError(
            "The groups of H must contain every node of G exactly once."
        )
    n, n_groups = len(G), len(members)
    index = {v: i for i, v in enumerate(G)}
    group = np.fromiter((group_of[v] for v in G), dtype=np.int64, count=n)
    sizes = np.bincount(group, minlength=n_groups).astype(float)
    edges = [(index[u], index[v], d) for u, v, d in G.edges(data=True) if u != v]
    rows = np.fromiter((u for u, _, _ in edges), dtype=np.int64, count=len(edges))
    cols = np.fromiter((v for _, v, _ in edges), dtype=np.int64, count=len(edges))
    w = np.array(
        [1.0 if weight is None else float(_number(d[weight])) for _, _, d in edges]
    )
    if not G.is_directed():  # both directions, so that every block is counted alike
        rows, cols, w = np.r_[rows, cols], np.r_[cols, rows], np.r_[w, w]

    total, squares, inside = w.sum(), (w * w).sum(), w[group[rows] == group[cols]].sum()
    blocks, block = np.unique(group[rows] * n_groups + group[cols], return_inverse=True)
    a, b = blocks // max(n_groups, 1), blocks % max(n_groups, 1)
    pairs = sizes[a] * (sizes[b] - (a == b))
    sums = np.bincount(block, weights=w, minlength=len(blocks))
    explained = (sums * sums / pairs).sum()
    everywhere = total * total / (n * (n - 1)) if n > 1 else 0.0
    # Nodes of each group with an edge into, or out of, the other group.
    senders = np.bincount(
        np.unique(block * n + rows) // max(n, 1), minlength=len(blocks)
    )
    receivers = np.bincount(
        np.unique(block * n + cols) // max(n, 1), minlength=len(blocks)
    )
    regular = (senders == sizes[a]) & (receivers == sizes[b])
    if not G.is_directed():
        regular = regular[a <= b]

    A = sparse.csr_array((w, (rows, cols)), shape=(n, n))
    if G.is_directed():
        A = A + A.T
    A.eliminate_zeros()
    eigenvalue_error, spectral_error = _spectral_loss(A, group, sizes, k)
    lost, variation = max(squares - explained, 0.0), squares - everywhere
    n_edges = G.number_of_edges() - nx.number_of_selfloops(G)
    return {
        "node_fraction": n_groups / n if n else 0.0,
        "edge_fraction": H.number_of_edges() / n_edges if n_edges else 0.0,
        "internal_weight": float(inside / total) if total else 0.0,
        "r_squared": float(1 - lost / variation)
        if variation > 1e-12 * squares
        else 1.0,
        "reconstruction_error": float(lost / squares) if squares else 0.0,
        "regular_blocks": float(regular.mean()) if len(regular) else 1.0,
        "eigenvalue_error": eigenvalue_error,
        "spectral_error": spectral_error,
    }


def _path_weights(A, kept, removed):
    """Weights that the paths through *removed* nodes add between the *kept* ones.

    Returns ``(i, j, w)``, arrays with positions in *kept*.  Removed nodes that are connected
    to each other are eliminated together, one such group after the other.  Every weight is
    a sum of positive products, so none of them cancels to 0.
    """
    import numpy as np
    from scipy import sparse
    from scipy.sparse.csgraph import connected_components
    from scipy.sparse.linalg import splu

    _, label = connected_components(A[removed][:, removed], directed=False)
    removed = removed[np.argsort(label, kind="stable")]
    M = A[removed][:, np.r_[removed, kept]].tocsr()
    starts = np.r_[0, np.cumsum(np.bincount(label))].tolist()
    found = [(np.zeros(0, np.int64), np.zeros(0, np.int64), np.zeros(0))]
    for a, b in pairwise(starts):
        size, part = b - a, slice(M.indptr[a], M.indptr[b])
        cols, w = M.indices[part], M.data[part]
        rows = np.repeat(np.arange(size), np.diff(M.indptr[a : b + 1]))
        out = cols >= len(removed)
        ends, end = np.unique(cols[out] - len(removed), return_inverse=True)
        if len(ends) < 2:  # no paths between two kept nodes
            continue
        strength = np.bincount(rows, weights=w, minlength=size)
        L = sparse.csc_array(
            (
                np.r_[strength, -w[~out]],
                (
                    np.r_[np.arange(size), rows[~out]],
                    np.r_[np.arange(size), cols[~out] - a],
                ),
            ),
            shape=(size, size),
        )
        F = sparse.csr_array((w[out], (rows[out], end)), shape=(size, len(ends)))
        leaving = F.sum(axis=1)
        # With the Laplacian L of the group, the rows of inv(L) @ F add up to 1.  Dividing by
        # what they add up to removes the largest error of a group with weak edges to the rest.
        try:
            if size <= 500 or L.nnz > 0.02 * size * size:
                X = np.linalg.solve(L.toarray(), np.c_[F.toarray(), leaving])
                total, X = X[:, -1], X[:, :-1]
                C = F.T @ (X / total[:, None])
            else:
                factor = splu(
                    L,
                    permc_spec="MMD_AT_PLUS_A",
                    diag_pivot_thresh=0.0,
                    options={"SymmetricMode": True},
                )
                total = factor.solve(leaving)
                C = np.empty((len(ends), len(ends)))
                step = 1 + 2**24 // size  # columns at a time, at most 128 MB
                for i in range(0, len(ends), step):
                    X = factor.solve(F[:, i : i + step].toarray())
                    C[:, i : i + step] = F.T @ (X / total[:, None])
        except (np.linalg.LinAlgError, RuntimeError):  # exactly singular
            total = np.zeros(1)
        if not np.abs(total - 1).max() <= 1e-6:
            raise nx.NetworkXError(
                "kron_reduction: the weights span too many orders of magnitude for "
                "double precision; raise the smallest or lower the largest weights"
            )
        i, j = np.triu_indices(len(ends), 1)
        found.append((ends[i], ends[j], C[i, j]))
    i, j, w = (np.concatenate(x) for x in zip(*found, strict=True))
    return i, j, w


@not_implemented_for("directed")
@not_implemented_for("multigraph")
def kron_reduction(
    G: nx.Graph, nodes: Iterable[Hashable], weight: str | None = "weight"
) -> nx.Graph:
    """Keep the nodes you choose, and turn the paths through all others into edges.

    Answers how the chosen nodes are connected, directly and through the rest of the network.
    Kron reduction [1]_ reads the network as an electrical one, with the weights as
    conductances, and removes the other nodes such that the effective resistance between the
    chosen nodes stays exactly the same.

    Parameters
    ----------
    G : graph
        An undirected NetworkX graph.
    nodes : collection of nodes
        The nodes to keep.
    weight : string or None, optional (default="weight")
        Edge attribute key used as the weight: larger means closer.  Weights must not be
        negative, and an edge of weight 0 counts as no edge.  ``None`` counts every edge as
        1, and the result has its weights in ``"weight"``.

    Returns
    -------
    H : graph
        A new graph with the chosen nodes and their attributes, in the order of *G*.  Two nodes
        have an edge if they have one in *G*, or if a path through removed nodes joins them.
        Edges have two attributes, and those of *G* are left out:

        - *weight*: the weight of the direct edge plus that of the paths through removed nodes;
        - ``"direct_weight"``: the weight of the edge in *G*, 0 if there is none.

    Raises
    ------
    ValueError
        If *nodes* is empty or has a node that is not in *G*.
    TypeError
        If *nodes* is not a collection of nodes.
    NetworkXError
        If an edge has no *weight* attribute, or one that is negative or not a finite number,
        or if the weights span too many orders of magnitude for double precision.
    NetworkXNotImplemented
        If *G* is directed or a multigraph.

    See Also
    --------
    coarsen_graph : Merge groups of nodes, which keeps all weight.
    disparity_filter : A backbone of the result, which often has an edge for every pair.
    effective_resistance_sparsifier : Drop edges and keep the resistances approximately.

    Notes
    -----
    **When not to use it.**  Nodes are removed, not merged, so *H* says nothing about groups,
    and :func:`~nx_backbone.uncoarsen` and :func:`~nx_backbone.coarsening_quality` do not
    apply.  The new weights are not counts, so tests for counts, such as
    :func:`~nx_backbone.noise_corrected_filter`, do not fit them.

    **The rule.**  With the Laplacian *L* of *G* split into kept nodes *a* and removed nodes
    *b*, the Laplacian of *H* is the Schur complement
    ``L[a, a] - L[a, b] @ inv(L[b, b]) @ L[b, a]``.  The same result comes from removing one
    node after the other: every two neighbors *i* and *j* of the removed node *v* get
    ``w[i, v] * w[v, j] / strength[v]`` added to the weight between them.  Two edges in a row
    with weights 1 and 1 therefore become one edge with weight 1/2.

    **The result is dense.**  Removed nodes that are connected to each other join all kept
    nodes next to them, so in most networks nearly every pair gets an edge.  Many of these edges
    are weak.  Use a backbone method afterwards, as in the second example.

    A component of *G* without a chosen node vanishes, and two chosen nodes without a path
    between them have no edge in *H*.  Self-loops are ignored, because they do not change the
    resistance between two nodes.  In [1]_, they stand for connections to the ground.

    **Precision.**  No cutoff decides which edges exist: all terms are positive, so an edge
    has weight 0 only if there is no path.  Compared with exact fractions, on 40 random networks
    with 14 nodes, the largest relative error of a weight was 4e-15 if the weights spanned 4
    orders of magnitude, and 2e-12 if they spanned 8 to 12.

    **Cost.**  Removed nodes are eliminated with a sparse factorization if there are many and
    they have few edges, and with a dense one otherwise.  Keeping 1,000 of 10,000 nodes in a
    network with 50,000 edges took 5 seconds and gave all 499,500 edges.  Keeping 701 of the
    7,017 nodes of the ``power_grid`` dataset took 0.2 seconds and gave 8,549 edges.  The
    result needs the most memory, about 0.5 GB for 1 million edges.

    References
    ----------
    .. [1] Dörfler, F., & Bullo, F. (2013). Kron reduction of graphs with applications to
       electrical networks. *IEEE Transactions on Circuits and Systems I: Regular Papers*,
       60(1), 150-163. https://doi.org/10.1109/TCSI.2012.2215780

    Examples
    --------
    The center of a star is removed.  Its three neighbors get edges, and the resistance between
    two of them is 2, as before:

    >>> import networkx as nx
    >>> import nx_backbone as nb
    >>> H = nb.kron_reduction(nx.star_graph(3), [1, 2, 3], weight=None)
    >>> [(u, v, round(w, 3)) for u, v, w in H.edges(data="weight")]
    [(1, 2, 0.333), (1, 3, 0.333), (2, 3, 0.333)]
    >>> round(nx.resistance_distance(H, 1, 2, weight="weight", invert_weight=False), 3)
    2.0

    The 50 airports with the most edges, of 500.  All pairs get an edge, and the backbone keeps
    those that stand out:

    >>> G = nb.load_dataset("us_airports")
    >>> hubs = sorted(G, key=G.degree, reverse=True)[:50]
    >>> H = nb.kron_reduction(G, hubs)
    >>> H.number_of_edges() == 50 * 49 / 2
    True
    >>> scored = nb.disparity_filter(H)
    >>> nb.threshold_filter(scored, "disparity_pvalue", 0.05).number_of_edges()
    134
    """
    import numpy as np
    from scipy import sparse

    from nx_backbone.structural import _check_weights, _exponent

    if isinstance(nodes, str | bytes) or not isinstance(nodes, Iterable):
        raise TypeError(f"nodes must be a collection of nodes, got {nodes!r}.")
    keep = set(nodes)
    for v in keep:
        if v not in G:
            raise ValueError(f"nodes has {v!r}, which is not a node of G.")
    if not keep and len(G):
        raise ValueError("nodes is empty; choose the nodes to keep.")
    if weight is not None:
        _check_weights(G, weight, "kron_reduction", sign="nonnegative")

    index = {v: i for i, v in enumerate(G)}
    edges = [
        (index[u], index[v], 1.0 if weight is None else float(d[weight]))
        for u, v, d in G.edges(data=True)
        if u != v
    ]
    # A power of two as the unit, so that sums stay within the range of a float.
    unit = _exponent([w for *_, w in edges])
    i = np.fromiter((i for i, _, _ in edges), dtype=np.int64, count=len(edges))
    j = np.fromiter((j for _, j, _ in edges), dtype=np.int64, count=len(edges))
    w = np.ldexp(np.array([w for *_, w in edges], dtype=float), -unit)
    A = sparse.csr_array((np.r_[w, w], (np.r_[i, j], np.r_[j, i])), shape=(len(G),) * 2)
    A.eliminate_zeros()

    kept = np.fromiter((i for v, i in index.items() if v in keep), dtype=np.int64)
    removed = np.fromiter(
        (i for v, i in index.items() if v not in keep), dtype=np.int64
    )
    direct = sparse.triu(A[kept][:, kept]).tocoo()
    i, j, w = _path_weights(A, kept, removed)
    k = len(kept)
    pairs, pair = np.unique(
        np.r_[direct.row.astype(np.int64) * k + direct.col, i * k + j],
        return_inverse=True,
    )
    total = np.bincount(pair, np.r_[direct.data, w], len(pairs))
    direct = np.bincount(pair, np.r_[direct.data, np.zeros(len(w))], len(pairs))

    H = G.__class__()
    H.graph.update(G.graph)
    H.add_nodes_from((v, dict(d)) for v, d in G.nodes(data=True) if v in keep)
    names, key = list(H), "weight" if weight is None else weight
    for p, w_total, w_direct in zip(
        pairs.tolist(),
        np.ldexp(total, unit).tolist(),
        np.ldexp(direct, unit).tolist(),
        strict=True,
    ):
        if w_total > 0:
            u, v = names[p // k], names[p % k]
            H.add_edge(u, v, **{key: w_total, "direct_weight": w_direct})
    return H


def _merge_edges(i, j, w, n):
    """Undirected edges ``(i, j, w)`` with ``i < j``: parallel ones added up, no self-loops."""
    import numpy as np

    keep = i != j
    i, j, w = i[keep], j[keep], w[keep]
    pairs, position = np.unique(
        np.minimum(i, j) * n + np.maximum(i, j), return_inverse=True
    )
    return pairs // n, pairs % n, np.bincount(position, w, len(pairs))


def _pair_scores(i, j, w, strength, score, rng):
    """The base-2 logarithm of the score of every pair; larger is better."""
    import numpy as np
    from scipy import sparse

    if score == "weight":
        scores = np.log2(w)
    elif score == "strength":
        scores = np.log2(w) - np.log2(strength[i]) - np.log2(strength[j])
    else:
        n = len(strength)
        A = sparse.csr_array((np.r_[w, w], (np.r_[i, j], np.r_[j, i])), shape=(n, n))
        total = np.maximum(A.sum(axis=1), np.finfo(float).tiny)
        x = rng.uniform(-0.5, 0.5, (n, 20))
        for _ in range(10):
            x = (x + (A @ x) / total[:, None]) / 2
        distance = ((x[i] - x[j]) ** 2).sum(axis=1)
        scores = -np.log2(np.maximum(distance, np.finfo(float).tiny))
    # Without the last digits, equal scores stay equal however they were calculated.
    return np.round(scores, 9)


def _match(i, j, size, limit, target):
    """One pass: ``(group of every node, number of groups)``.

    The edges ``(i, j)`` come in order, the best first.  Each edge between two free nodes makes
    them a pair.  If that leaves most nodes alone, they then join a neighboring pair.  No
    group gets more than *limit* original nodes, and the pass ends at *target* groups.
    """
    import numpy as np

    n = len(size)
    group, free, left = list(range(n)), [True] * n, n
    edges = list(zip(i.tolist(), j.tolist(), strict=True))
    for u, v in edges:
        if free[u] and free[v]:
            group[v] = u
            free[u] = free[v] = False
            left -= 1
            if left == target:
                break
    if left > max(target, 0.7 * n):
        total = size.tolist()
        for u, g in enumerate(group):
            if g != u:
                total[g] += total[u]
        for u, v in edges:
            if free[u] == free[v]:
                continue
            alone, g = (u, group[v]) if free[u] else (v, group[u])
            if total[g] + total[alone] <= limit:
                group[alone] = g
                free[alone] = False
                total[g] += total[alone]
                left -= 1
                if left == target:
                    break
    _, group = np.unique(group, return_inverse=True)
    return group, left


@not_implemented_for("multigraph")
def matching_coarsening(
    G: nx.Graph,
    n_nodes: int,
    weight: str | None = "weight",
    score: Literal["weight", "strength", "algebraic_distance"] = "weight",
    max_members: int | None = None,
    seed: Seed = None,
) -> nx.Graph:
    """Merge neighbors, pair by pair, until *n_nodes* nodes are left.

    Every pass sorts the edges by a score and joins the ends of each edge, the best first, if
    neither has a partner yet.  The pairs become the nodes of a smaller network, and the next
    pass starts from that [1]_ [2]_.

    Parameters
    ----------
    G : graph
        A NetworkX graph, directed or undirected.
    n_nodes : int
        The number of nodes of the result.
    weight : string or None, optional (default="weight")
        Edge attribute key used as the weight.  ``None`` counts every edge as 1.
    score : {"weight", "strength", "algebraic_distance"}, optional (default="weight")
        Which neighbors to merge first:

        - ``"weight"``: the largest weight, known as *heavy edge matching* [1]_.
        - ``"strength"``: the largest weight, divided by the strengths of both nodes [3]_.  The
          strength of a group is the sum of the strengths of its members.
        - ``"algebraic_distance"``: the nodes that get the most similar values if every node
          starts with a random value, and then moves halfway to the weighted mean of its
          neighbors, ten times [4]_.
    max_members : int or None, optional (default=None)
        The largest number of nodes of *G* in a group.  With ``None``, the limit is four times
        the average that *n_nodes* implies, and rises only if no other merger is left.
    seed : int, random.Random, numpy Generator or None, optional
        Seed for ``score="algebraic_distance"``.  The other scores use no random numbers.

    Returns
    -------
    H : graph
        The coarse graph from :func:`~nx_backbone.coarsen_graph`, with its attributes.  The
        nodes are numbered 0, 1, ... in the order of their first members in *G*.

    Raises
    ------
    NetworkXError
        If an edge has no *weight* attribute, or one that is negative or not a finite number.
    ValueError
        If *n_nodes* is below 1 or above the number of nodes, *max_members* is below 1, or
        *score* is unknown.
    TypeError
        If *n_nodes* or *max_members* is not an integer.

    Warns
    -----
    UserWarning
        If the result has more than *n_nodes* nodes, because *G* has more components than that,
        or because of *max_members*.  Mergers are never undone, so *max_members* should be
        well above the average that *n_nodes* implies.

    See Also
    --------
    coarsen_graph : Merge groups that you already have.
    coarsening_quality : Measure what the coarse network has lost.

    Notes
    -----
    Use this to make a network small enough to draw, or for a slow method, while neighbors stay
    together.  It does not look for the best communities: groups have a limited size, and a pair
    is never split again.  If the groups are your question, find communities first and pass
    them to :func:`~nx_backbone.coarsen_graph`.  It also does not find roles, because nodes with
    the same neighbors, but no edge between them, are no pair.  In a network with two kinds of
    nodes, it merges nodes of different kinds.

    Every group is connected.  In a directed graph, the weights of both directions are added up to
    choose the groups; the result is directed.  Edges of weight 0 join no groups.

    The scores lead to different groups.  Nine networks of the package, made undirected, were
    reduced to 30% and to 10% of the nodes of their largest component, which gives 18 comparisons
    by :func:`~nx_backbone.coarsening_quality`:

    - The default had a lower ``"eigenvalue_error"`` than ``"strength"`` in 13, and so did
      ``"algebraic_distance"``.  Slow processes, such as diffusion, change less if it is low.
    - ``"strength"`` had a higher ``"r_squared"`` than the default in 14, so the groups say more about
      single weights.  Its largest group was never larger, and in 11 cases smaller.

    In random networks with planted communities, the default found these better than ``"strength"``
    if all weights were equal, but not if weights were larger inside the communities, or if a
    few nodes had most of the weight.  Try ``"strength"`` in such networks.  No score is best for
    every network or measure, so compare them.

    Equal scores are common in networks without weights.  Then the pair with fewer members comes
    first, and after that the order of the nodes in *G* decides.

    A hub can only merge with one of its neighbors in a pass.  Many neighbors of hubs then stay
    alone, while the groups of the hubs grow with every pass.  So if the pairs of a pass
    remove less than 30% of the nodes, nodes without a partner join the group of a neighbor
    [2]_, again the best score first.

    Reducing a network of 10,000 nodes and 50,000 edges to a tenth took 0.5 seconds, and one of
    100,000 nodes and 500,000 edges 7 seconds; ``"algebraic_distance"`` took up to 1.7 times as
    long.

    References
    ----------
    .. [1] Karypis, G., & Kumar, V. (1998). A fast and high quality multilevel scheme for
       partitioning irregular graphs. *SIAM Journal on Scientific Computing*, 20(1), 359-392.
       https://doi.org/10.1137/S1064827595287997
    .. [2] Chen, J., Saad, Y., & Zhang, Z. (2022). Graph coarsening: From scientific computing
       to machine learning. *SeMA Journal*, 79(1), 187-223.
       https://doi.org/10.1007/s40324-021-00282-x
    .. [3] Holtgrewe, M., Sanders, P., & Schulz, C. (2010). Engineering a scalable high quality
       graph partitioner. *2010 IEEE International Symposium on Parallel & Distributed
       Processing (IPDPS)*, 1-12. https://doi.org/10.1109/IPDPS.2010.5470485
    .. [4] Ron, D., Safro, I., & Brandt, A. (2011). Relaxation-based coarsening and multiscale
       graph organization. *Multiscale Modeling & Simulation*, 9(1), 407-423.
       https://doi.org/10.1137/100791142

    Examples
    --------
    Reduce the 77 characters of *Les Misérables* to 20 groups.  One of them has the people of
    a trial, who all have edges to each other:

    >>> import networkx as nx
    >>> import nx_backbone as nb
    >>> G = nx.les_miserables_graph()
    >>> H = nb.matching_coarsening(G, 20)
    >>> H.number_of_nodes(), H.number_of_edges()
    (20, 40)
    >>> group = nb.uncoarsen(H, {g: g for g in H})
    >>> H.nodes[group["Judge"]]["members"]
    ['Bamatabois', 'Judge', 'Champmathieu', 'Brevet', 'Chenildieu', 'Cochepaille']
    >>> H.nodes[group["Judge"]]["internal_density"]
    1.0

    Compare two scores by the share of the weight that is hidden inside groups:

    >>> for score in ("weight", "strength"):
    ...     H = nb.matching_coarsening(nx.karate_club_graph(), 10, score=score)
    ...     quality = nb.coarsening_quality(nx.karate_club_graph(), H)
    ...     print(score, round(quality["internal_weight"], 2))
    weight 0.42
    strength 0.36
    """
    import numpy as np

    from nx_backbone._typing import as_generator
    from nx_backbone.statistical import _external_stacklevel
    from nx_backbone.structural import _check_weights, _number

    n = len(G)
    for name, value in {"n_nodes": n_nodes, "max_members": max_members}.items():
        if value is None and name == "max_members":
            continue
        if not isinstance(value, Integral) or isinstance(value, bool):
            raise TypeError(f"{name} must be an integer, got {value!r}.")
        if value < 1:
            raise ValueError(f"{name} must be at least 1, got {value!r}.")
    if n_nodes > n:
        raise ValueError(f"n_nodes is {n_nodes}, but G has only {n} nodes.")
    if score not in ("weight", "strength", "algebraic_distance"):
        raise ValueError(
            "score must be 'weight', 'strength' or 'algebraic_distance', "
            f"got {score!r}."
        )
    if weight is not None:
        _check_weights(G, weight, "matching_coarsening", sign="nonnegative")

    index = {v: k for k, v in enumerate(G)}
    m = G.number_of_edges()
    i = np.fromiter((index[u] for u, _ in G.edges()), dtype=np.int64, count=m)
    j = np.fromiter((index[v] for _, v in G.edges()), dtype=np.int64, count=m)
    if weight is None:
        w = np.ones(m)
    else:
        w = np.array([float(_number(d[weight])) for *_, d in G.edges(data=True)])
    positive = w > 0
    i, j, w = _merge_edges(i[positive], j[positive], w[positive], n)
    size = np.ones(n, dtype=np.int64)
    strength = np.bincount(i, w, n) + np.bincount(j, w, n)
    group = np.arange(n)
    limit = max_members or max(2, math.ceil(4 * n / n_nodes))
    rng = as_generator(seed) if score == "algebraic_distance" else None
    while len(size) > n_nodes:
        together = size[i] + size[j]
        if len(together) and max_members is None and together.min() > limit:
            limit = max(int(together.min()), math.ceil(1.25 * limit))
        fits = np.flatnonzero(together <= limit)
        if not len(fits):
            reason = (
                f"any two neighboring groups together exceed max_members={max_members}."
                if len(together)
                else "no edges are left between the groups, which are the components of G."
            )
            warnings.warn(
                f"matching_coarsening stopped at {len(size)} instead of {n_nodes} nodes: "
                + reason,
                UserWarning,
                stacklevel=_external_stacklevel(),
            )
            break
        scores = _pair_scores(i, j, w, strength, score, rng)[fits]
        a, b = i[fits], j[fits]
        order = np.lexsort((b, a, together[fits], -scores))
        merged, count = _match(a[order], b[order], size, limit, n_nodes)
        group = merged[group]
        size = np.bincount(group, minlength=count)
        strength = np.bincount(merged, strength, count)
        i, j, w = _merge_edges(merged[i], merged[j], w, count)
    return coarsen_graph(G, dict(zip(G, group.tolist(), strict=True)), weight=weight)


append_complexity_docstrings(globals(), _COMPLEXITY)
