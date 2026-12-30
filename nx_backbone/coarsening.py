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

:func:`~nx_backbone.kron_reduction` makes a network smaller in another way.  It merges nothing:
it keeps the nodes that you choose, and replaces the paths through all others with edges.

:func:`~nx_backbone.reconstruction_coarsening` finds the groups itself: nodes with similar edges.

:func:`~nx_backbone.matching_coarsening` finds the groups itself: it merges neighbors, pair by pair,
until the network has the number of nodes that you ask for.

:func:`~nx_backbone.reconstruction_coarsening` finds the groups itself: nodes with similar edges.
In networks with two kinds of nodes, :func:`~nx_backbone.bipartite_coarsening` does so for each
kind on its own.

:func:`~nx_backbone.matching_coarsening` finds the groups itself: it merges neighbors, pair by pair,
until the network has the number of nodes that you ask for.
:func:`~nx_backbone.spectral_coarsening` does the same, but chooses the pairs such that the slowest
processes on the network, such as diffusion between its parts, change least.
"""

from __future__ import annotations

import math
import warnings
from collections import Counter
from collections.abc import Hashable, Iterable, Mapping
from itertools import count, pairwise
from numbers import Integral, Real
from typing import TYPE_CHECKING, Any, Literal

import networkx as nx

from nx_backbone._docstrings import append_complexity_docstrings
from nx_backbone._typing import as_generator, not_implemented_for
from nx_backbone._weights import python_number

if TYPE_CHECKING:
    from collections.abc import Collection

    from nx_backbone._typing import Seed

    type Groups = str | Mapping[Hashable, Hashable] | Iterable[Collection[Hashable]]

__all__ = [
    "bipartite_coarsening",
    "coarsen_graph",
    "coarsening_quality",
    "kron_reduction",
    "matching_coarsening",
    "reconstruction_coarsening",
    "spectral_coarsening",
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
    "reconstruction_coarsening": {
        "time": "O(n^3)",
        "space": "O(n^2)",
        "notes": "Faster if groups have edges to few others.",
    },
    "matching_coarsening": {
        "time": "O(L m log m)",
        "space": "O(n + m)",
        "notes": "L is the number of passes, about log2(n / n_nodes), and more with large hubs.",
    },
    "bipartite_coarsening": {
        "time": "O(sum(d^2))",
        "space": "O(sum(d^2))",
        "notes": (
            "For each round, over the degrees *d* of the other kind of node, whose neighbors are "
            "compared in pairs."
        ),
    },
    "spectral_coarsening": {
        "time": "O(L (k^2 n + k m + m log m)), and k eigenvectors",
        "space": "O(k n + k m)",
        "notes": "L is the number of levels, about 20 ln(n / n_nodes). k is the argument.",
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
    Four people in two teams.  The edges between the teams become one edge with their total weight:

    >>> import networkx as nx
    >>> import nx_backbone as nb
    >>> G = nx.Graph()
    >>> G.add_weighted_edges_from([("Ann", "Bob", 3), ("Ann", "Cem", 1), ("Bob", "Dia", 2)])
    >>> nx.set_node_attributes(G, dict(Ann="sales", Bob="sales", Cem="help", Dia="help"), "team")
    >>> H = nb.coarsen_graph(G, "team")
    >>> list(H.nodes(data="members"))
    [('sales', ['Ann', 'Bob']), ('help', ['Cem', 'Dia'])]
    >>> H.edges["sales", "help"]["weight"], H.edges["sales", "help"]["n_edges"]
    (3, 2)
    >>> H.nodes["sales"]["internal_weight"]
    3

    Communities from another function work directly.  Here, 20 of them replace the 34 members of the
    karate club:

    >>> G = nx.karate_club_graph()
    >>> groups = nx.community.greedy_modularity_communities(G, "weight", cutoff=20, best_n=20)
    >>> H = nb.coarsen_graph(G, groups)
    >>> H.number_of_nodes(), H.number_of_edges()
    (20, 28)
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
    if L.nnz > 5 * n:  # more than two edges per node: the factors below can be dense
        pairs = _eigenpairs_without_factors(L, k)
        if pairs is not None:
            return pairs
        if n <= 5000:  # weights over ten and more orders of magnitude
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
    >>> find = nx.community.greedy_modularity_communities
    >>> communities = find(G, "weight", cutoff=20, best_n=20)
    >>> nodes = random.Random(1).sample(list(G), len(G))
    >>> mixed = [[nodes.pop() for _ in group] for group in communities]
    >>> for groups in (communities, mixed):
    ...     quality = nb.coarsening_quality(G, nb.coarsen_graph(G, groups))
    ...     print({name: round(quality[name], 2) for name in ("internal_weight", "r_squared")})
    {'internal_weight': 0.5, 'r_squared': 0.48}
    {'internal_weight': 0.09, 'r_squared': 0.26}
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

    The 39 characters of *Les Misérables* with the largest strength, of 77.  The judge and the accused are
    connected more closely, because other people of the trial were removed:

    >>> G = nx.les_miserables_graph()
    >>> strength = dict(G.degree(weight="weight"))
    >>> H = nb.kron_reduction(G, sorted(G, key=strength.get, reverse=True)[:39])
    >>> edge = H.edges["Judge", "Champmathieu"]
    >>> edge["direct_weight"], round(edge["weight"], 1)
    (3.0, 5.5)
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


def _reconstruction_groups(A, n_groups):
    """Greedy groups for :func:`reconstruction_coarsening`.

    *A* is a dense array of weights with a zero diagonal.  Returns the group of every node
    and the squared error, added up over the mergers.

    With ``M`` the weights between groups and ``s`` their sizes, merging *a* and *b* adds the
    loss of explained variation, ``M[a, c]**2 / (s[a] * s[c])`` summed over all *c*.  Its only
    part that depends on both groups is ``G[a, b]``, the sum of ``M[a, c] * M[b, c] / s[c]``.
    *G* is updated after a merger, so that one pair takes constant time.

    A merger of *a* and *b* can only lower the increase of a pair of other groups, because
    fewer groups are left to differ on.  Pairs without edges to *a* or *b* do not change.  So
    a stored best partner stays right unless it was *a* or *b*, or a group with an edge to
    them has become better.
    """
    import numpy as np

    # The second matrix has the edges in the other direction.  An undirected network
    # needs one matrix, counted twice.
    symmetric = np.array_equal(A, A.T)
    M = [A] if symmetric else [A, A.T.copy()]
    times = 2.0 if symmetric else 1.0
    n = len(A)
    s, group, gone = np.ones(n), np.arange(n), np.zeros(n, dtype=bool)
    best, cost = np.zeros(n, dtype=np.int64), np.full(n, np.inf)
    error = 0.0

    def products():
        G = times * ((M[0] / s) @ M[0].T)
        if not symmetric:
            G += (M[1] / s) @ M[1].T
        return (G + G.T) / 2

    def increases(rows):
        """The increase of the error for merging each of *rows* with every group."""
        inside = M[0].diagonal()
        outside = G.diagonal() - 2 * inside**2 / s
        explained = outside / s + inside**2 / np.maximum(s * (s - 1), 1)
        between = times * M[0][rows] if symmetric else M[0][rows] + M[1][rows]
        size = s[rows, None] + s
        # Explained variation of the merged group: to the others, then inside.
        after = 2 * G[rows]
        after += outside[rows, None] + outside
        after -= between * (2 * (inside[rows] / s[rows])[:, None] + 2 * inside / s)
        after /= size
        after += (inside[rows, None] + inside + between) ** 2 / (size * (size - 1))
        before = explained[rows, None] + explained
        # Rounding errors must not decide between equal increases.
        unit = np.maximum(before, np.finfo(float).tiny) * 1e-10
        out = np.rint((before - after) / unit) * unit
        out[:, gone] = np.inf
        out[np.arange(len(rows)), rows] = np.inf
        return out

    def update(rows):
        for i in range(0, len(rows), 64):
            r = rows[i : i + 64]
            out = increases(r)
            best[r] = out.argmin(axis=1)
            cost[r] = out[np.arange(len(r)), best[r]]
            better = np.flatnonzero(out.min(axis=0) < cost)
            best[better] = r[out[:, better].argmin(axis=0)]
            cost[better] = out[:, better].min(axis=0)

    G = products()
    if n > n_groups:
        update(np.arange(n))
    for left in range(n - 1, n_groups - 1, -1):
        first = int(cost.argmin())
        error += cost[first]
        a, b = sorted((first, int(best[first])))
        near = np.zeros(len(s), dtype=bool)
        near[[a, b]] = True
        for B in M:
            near |= (B[a] != 0) | (B[b] != 0)
        r = np.flatnonzero(near)
        change = np.zeros((len(r), len(r)))
        for B in M:
            x, y = B[a, r], B[b, r]  # M[1] has the columns of M[0] as rows
            change += np.outer(x + y, (x + y) * (times / (s[a] + s[b])))
            change -= np.outer(x, x * (times / s[a])) + np.outer(y, y * (times / s[b]))
        G[np.ix_(r, r)] += change
        for B in (G, *M):
            B[a] += B[b]
            B[:, a] += B[:, b]
            B[b] = B[:, b] = 0
        s[a] += s[b]
        gone[b] = True
        group[group == b] = a
        if left == n_groups:
            break
        stale = (near | (best == a) | (best == b)) & ~gone
        cost[stale | gone] = np.inf
        update(np.flatnonzero(stale))
        if left < 0.75 * len(s):  # drop the rows of merged groups
            keep, new = np.flatnonzero(~gone), np.cumsum(~gone) - 1
            M = [B[np.ix_(keep, keep)] for B in M]
            s, cost, best, group = s[keep], cost[keep], new[best[keep]], new[group]
            gone = np.zeros(left, dtype=bool)
            G = products()
    return group, float(error)


@not_implemented_for("multigraph")
def reconstruction_coarsening(
    G: nx.Graph, n_nodes: int, weight: str | None = "weight"
) -> nx.Graph:
    """Merge nodes with similar edges to the rest of the network.

    Starts with every node as its own group.  Each step merges the two groups that raise the
    reconstruction error the least [1]_, until *n_nodes* groups are left.  This error says how
    well the weights of *G* can be rebuilt if the weight between two groups is spread evenly
    over their pairs of nodes.  The two groups need not have an edge between them.

    Use it to find *roles* that show in who is connected to whom, such as suppliers and their
    customers, a core and its periphery, or species with the same prey.  It also finds
    communities, if nodes in the same community have similar edges.

    Parameters
    ----------
    G : graph
        A NetworkX graph, directed or undirected.  In a directed graph, nodes are similar if
        they have similar edges in both directions.
    n_nodes : int
        Number of nodes of the result, from 1 to the number of nodes of *G*.
    weight : string or None, optional (default="weight")
        Edge attribute key used as the weight.  ``None`` counts every edge as 1.

    Returns
    -------
    H : graph
        The coarse graph from :func:`~nx_backbone.coarsen_graph`, with the nodes 0, 1, ...
        Its node attribute ``"members"`` has the nodes of each group.

    Raises
    ------
    NetworkXError
        If an edge has no *weight* attribute, or one that is not a finite number.
    TypeError
        If *n_nodes* is not a whole number.
    ValueError
        If *n_nodes* is below 1 or above the number of nodes.

    See Also
    --------
    coarsen_graph : Merge groups that you already have.
    coarsening_quality : Measure what got lost, including this error.

    Notes
    -----
    The error is the sum of the squared differences over all pairs of different nodes.  Its
    share of the sum of the squared weights is ``"reconstruction_error"`` in
    :func:`~nx_backbone.coarsening_quality`, and ``"r_squared"`` is highest where it is
    lowest.  Nodes with the same edges to all others merge first, because that adds no error.

    **Differences from the paper.**  LeFevre and Terzi [1]_ treat undirected networks without
    weights, and minimize the sum of the absolute differences.  For such networks, that sum is
    exactly twice the squared error, so this function is their greedy algorithm, which looks
    at all pairs.  With weights, the two errors differ, and the absolute error is not
    available here.  The paper then speeds up the algorithm: in each step, it looks only at some
    pairs drawn at random, or at the pairs of one random group.  This function still compares
    all pairs.  It saves time by storing the best partner of every group, and by updating only
    what a merger changed.  So it needs no seed, and runs do not differ.  The paper's
    versions that choose the number of groups, or give each a minimum size, are not included.

    **Limits.**

    - Squares give large weights much influence.  If a few weights are far larger than the
      others, their nodes stay alone and most other nodes end up in one group.  Then try
      ``weight=None``, or logarithms with :func:`~nx_backbone.transform_weights`.
    - Nodes count as similar only if they have edges to the *same* groups.  Two managers with
      separate teams are not similar at first, and rarely end up together.
    - A merger is never undone, so a grouping with a smaller error can exist.  If several
      mergers are equally good, the order of the nodes decides.
    - It needs tables of all pairs of nodes.  Random networks of 2,000 nodes took 7 seconds
      with 10,000 edges, 16 seconds with 100,000 and 85 seconds with a million, on one core.
      The ``power_grid`` network in this package (7,017 nodes, 9,011 edges) took 92 seconds
      and 1.5 GB of memory.  The memory grows with the square of the number of nodes, and
      directed graphs need about one and a half times as much.

    A network with two kinds of nodes, such as people and events, can get groups that mix
    both kinds.  :func:`~nx_backbone.bipartite_coarsening` keeps them apart.

    References
    ----------
    .. [1] LeFevre, K., & Terzi, E. (2010). GraSS: Graph structure summarization.
       *Proceedings of the 2010 SIAM International Conference on Data Mining (SDM)*, 454-465.
       https://doi.org/10.1137/1.9781611972801.40

    Examples
    --------
    Two farms sell to two mills, and the mills sell to two shops.  One farm also sells to a shop
    directly.  No two farms, mills or shops trade with each other, but their edges are similar:

    >>> import networkx as nx
    >>> import nx_backbone as nb
    >>> G = nx.DiGraph()
    >>> G.add_edges_from((f"farm{i}", f"mill{j}") for i in range(2) for j in range(2))
    >>> G.add_edges_from((f"mill{i}", f"shop{j}") for i in range(2) for j in range(2))
    >>> G.add_edge("farm1", "shop0")
    >>> H = nb.reconstruction_coarsening(G, 3, weight=None)
    >>> for _, members in H.nodes(data="members"):
    ...     print(members)
    ['farm0', 'farm1']
    ['mill0', 'mill1']
    ['shop0', 'shop1']
    >>> round(nb.coarsening_quality(G, H, weight=None)["r_squared"], 2)
    0.88
    """
    import numpy as np

    from nx_backbone.structural import _check_weights, _number

    if isinstance(n_nodes, bool) or not isinstance(n_nodes, Integral):
        raise TypeError(f"n_nodes must be a whole number, got {n_nodes!r}.")
    if not 1 <= n_nodes <= len(G):
        raise ValueError(
            f"n_nodes must be between 1 and the number of nodes ({len(G)}), got {n_nodes}."
        )
    if weight is not None:
        _check_weights(G, weight, "reconstruction_coarsening")
    index = {v: i for i, v in enumerate(G)}
    A = np.zeros((len(G), len(G)))
    for u, v, d in G.edges(data=True):
        if u != v:
            w = 1.0 if weight is None else float(_number(d[weight]))
            A[index[u], index[v]] = w
            if not G.is_directed():
                A[index[v], index[u]] = w
    group, _ = _reconstruction_groups(A, int(n_nodes))
    numbers: dict[int, int] = {}
    return coarsen_graph(
        G,
        {v: numbers.setdefault(int(group[i]), len(numbers)) for v, i in index.items()},
        weight=weight,
    )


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
    Reduce the 77 characters of *Les Misérables* to 39 groups.  One of them has four people of a
    trial, who all have edges to each other:

    >>> import networkx as nx
    >>> import nx_backbone as nb
    >>> G = nx.les_miserables_graph()
    >>> H = nb.matching_coarsening(G, 39)
    >>> H.number_of_nodes(), H.number_of_edges()
    (39, 68)
    >>> group = nb.uncoarsen(H, {g: g for g in H})
    >>> H.nodes[group["Judge"]]["members"]
    ['Bamatabois', 'Judge', 'Champmathieu', 'Cochepaille']
    >>> H.nodes[group["Judge"]]["internal_density"]
    1.0

    Compare two scores by the share of the weight that is hidden inside groups:

    >>> for score in ("weight", "strength"):
    ...     H = nb.matching_coarsening(nx.karate_club_graph(), 17, score=score)
    ...     quality = nb.coarsening_quality(nx.karate_club_graph(), H)
    ...     print(score, round(quality["internal_weight"], 2))
    weight 0.35
    strength 0.24
    """
    import numpy as np

    from nx_backbone._typing import as_generator
    from nx_backbone.statistical import _external_stacklevel
    from nx_backbone.structural import _check_weights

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

    i, j, w = _undirected_edges(G, weight)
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


def _similar_pairs(X, similarity):
    """``(i, j, score)`` for all pairs of rows ``i < j`` of *X* that share a column."""
    import numpy as np
    from scipy import sparse

    if similarity == "cosine":
        lengths = np.sqrt(np.asarray((X * X).sum(axis=1)).ravel())
        X = sparse.diags_array(1 / np.where(lengths > 0, lengths, 1)) @ X
    else:
        X = (X != 0).astype(float)
    S = sparse.triu(X @ X.T, k=1).tocoo()
    i, j, score = S.row.astype(np.int64), S.col.astype(np.int64), S.data
    if similarity == "jaccard":
        degree = np.asarray(X.sum(axis=1)).ravel()
        score = score / (degree[i] + degree[j] - score)
    # Rounding errors must not decide between equal scores.
    score = np.round(score, 12)
    order = np.lexsort((j, i))
    order = order[score[order] > 0]
    return i[order], j[order], score[order]


def _match_similar(i, j, score, size, target, limit):
    """One round of pairs, most similar first; the new group of every old one.

    A round merges at most a fifth of the groups, because the scores are out of date once
    many groups have merged.
    """
    import numpy as np

    n = left = len(size)
    stop = max(target, int(0.8 * n))
    group, free = np.arange(n), np.ones(n, dtype=bool)
    order = np.argsort(-score, kind="stable")
    order = order[size[i[order]] + size[j[order]] <= limit]
    for start in range(0, len(order), 100_000):
        pairs = order[start : start + 100_000]
        pairs = pairs[free[i[pairs]] & free[j[pairs]]]
        for a, b in zip(i[pairs].tolist(), j[pairs].tolist(), strict=True):
            if free[a] and free[b]:
                free[a] = free[b] = False
                group[b] = a
                left -= 1
                if left == stop:
                    return group
    return group


def _spread_labels(i, j, score, size, target, limit, rng):
    """Label propagation until nothing changes; the label of every group.

    Each group in turn takes the label with the largest sum of scores around it.  Ends early
    if *target* labels are left.
    """
    import numpy as np
    from scipy import sparse

    n = left = len(size)
    S = sparse.csr_array(
        (np.r_[score, score], (np.r_[i, j], np.r_[j, i])), shape=(n, n)
    )
    label, weight, members = np.arange(n), size.copy(), np.ones(n, dtype=np.int64)
    for _ in range(100):
        changed = False
        for v in rng.permutation(n).tolist():
            near = slice(S.indptr[v], S.indptr[v + 1])
            if near.start == near.stop:
                continue
            labels, where = np.unique(label[S.indices[near]], return_inverse=True)
            total = np.bincount(where, weights=S.data[near])
            old = label[v]
            fits = (weight[labels] + size[v] <= limit) | (labels == old)
            if not fits.any():
                continue
            total[~fits] = -1
            best = labels[total >= total.max() * (1 - 1e-12)]
            if old in best:
                continue
            new = best[0] if len(best) == 1 else rng.choice(best)
            label[v], changed = new, True
            weight[old] -= size[v]
            weight[new] += size[v]
            members[old] -= 1
            members[new] += 1
            if members[old] == 0:
                left -= 1
                if left == target:
                    return label
        if not changed:
            break
    return label


def _coarsen_rows(X, target, limit, method, similarity, rng):
    """The group of every row of *X*, numbered 0, 1, ...; rows are alike by their columns."""
    import numpy as np
    from scipy import sparse

    group = np.arange(X.shape[0])
    while target is None or X.shape[0] > target:
        size = np.bincount(group, minlength=X.shape[0])
        pairs = _similar_pairs(X, similarity)
        if method == "matching":
            merged = _match_similar(*pairs, size, target, limit)
        else:
            merged = _spread_labels(*pairs, size, target, limit, rng)
        labels, merged = np.unique(merged, return_inverse=True)
        if len(labels) == X.shape[0]:
            break
        Q = sparse.csr_array(
            (np.ones(len(merged)), (merged, np.arange(len(merged)))),
            shape=(len(labels), len(merged)),
        )
        X, group = (Q @ X).tocsr(), merged[group]
        if target is None:
            break
    return group


@not_implemented_for("directed")
@not_implemented_for("multigraph")
def bipartite_coarsening(
    G: nx.Graph,
    n_nodes: Mapping[Hashable, int | None],
    method: str = "matching",
    similarity: str = "cosine",
    balance: float | None = 3.0,
    weight: str | None = "weight",
    sides: str = "bipartite",
    seed: Seed = None,
) -> nx.Graph:
    """Merge nodes of the same kind in a network with two kinds of nodes.

    For networks such as people and events, or editors and articles, with edges only between the
    two kinds.  People who went to the same events become one node, and events with the same
    people can become one node too.  The result is again a network with two kinds of nodes.  It
    needs no projection, in which every event would become edges among all its visitors.

    Parameters
    ----------
    G : graph
        An undirected NetworkX graph whose edges only join nodes of different kinds.
    n_nodes : dict
        The number of nodes to keep for each kind that should get smaller, such as
        ``{0: 10}`` or ``{0: 10, 1: 5}``.  The keys are values of the node attribute *sides*.
        A kind that is not in *n_nodes* stays as it is.  With label propagation, the number can
        be ``None``: then the method finds the number itself.
    method : {"matching", "label_propagation"}, optional (default="matching")
        - ``"matching"``: merge the most similar pairs, then compare again, until the
          number is reached [1]_.
        - ``"label_propagation"``: every node starts with its own label and takes over the
          label that is most common among similar nodes; nodes with the same label merge [2]_.
          It works well only if groups are clear; see Notes.
    similarity : {"cosine", "jaccard", "shared"}, optional (default="cosine")
        How to compare two nodes of the same kind.

        - ``"cosine"``: the cosine of the angle between their weights.
        - ``"jaccard"``: the number of shared neighbors, divided by the number of neighbors
          that at least one of them has.
        - ``"shared"``: the number of shared neighbors.

        The last two ignore weights.
    balance : float or None, optional (default=3.0)
        Largest size of a group, as a multiple of the average size that *n_nodes* asks for;
        at least 2.  ``None`` sets no limit, and there is none if the method finds the number.
    weight : string or None, optional (default="weight")
        Edge attribute key used as the weight.  Weights must not be negative.  ``None`` counts
        every edge as 1.
    sides : string, optional (default="bipartite")
        Node attribute that tells the two kinds of nodes apart.
    seed : int, random state or None, optional (default=None)
        Seed for the random order of nodes in label propagation.  Matching has no random part.

    Returns
    -------
    H : graph
        The coarse graph from :func:`~nx_backbone.coarsen_graph`.  Its nodes have the attribute
        *sides* of their members, so methods with ``sides="bipartite"`` work on *H*.  Merged
        kinds are numbered 0, 1, ..., without numbers that are nodes of the other kind.  A
        kind that stays as it is keeps its names.

    Raises
    ------
    NetworkXError
        If a node has no attribute *sides*, if an edge joins two nodes of the same kind, or if
        an edge has no *weight* attribute, or one that is negative or not a finite number.
    NetworkXNotImplemented
        If *G* is directed or a multigraph.
    TypeError
        If *n_nodes* is not a mapping with whole numbers, or *sides* is not a string.
    ValueError
        If *n_nodes* has a kind that no node has, or a number below 1 or above the number of
        nodes; if a number is ``None`` with matching; or if another argument is unknown.

    Warns
    -----
    UserWarning
        If more nodes are left than *n_nodes* asks for.  Nodes merge only if they share a
        neighbor, so nodes in different components never do, and *balance* can also stop a
        merger.

    See Also
    --------
    coarsen_graph : Merge groups that you already have.
    reconstruction_coarsening : Merge nodes with similar edges, in networks of one kind of node.
    structural_equivalence : With ``within="bipartite"``, find nodes with the same neighbors.
    sdsm : Backbone of a projection onto one kind of node.

    Notes
    -----
    Both kinds are compared in the original network, so the result for one kind does not
    depend on what happens to the other.

    **The score matters more than the method.**  We planted 10 equal groups in networks of
    200 x 200 nodes and moved a share of the edges to random places.  The table has the
    agreement with the planted groups for 10 nodes, the mean of 20 networks (normalized mutual
    information; 1 is perfect):

    ============  =================  ================  ===============  ==============
    Random edges  Matching, cosine   Matching, shared  Labels, cosine   Labels, shared
    ============  =================  ================  ===============  ==============
    10%           0.98               0.51              0.99             0.99
    30%           0.90               0.26              0.89             0.76
    50%           0.53               0.15              0.33             0.17
    ============  =================  ================  ===============  ==============

    Counting shared neighbors favors nodes with many edges, which share neighbors with almost
    everyone.  That is why the cosine is the default, although most examples in [3]_ use shared
    neighbors.

    **When each fails.**  Matching returns as many groups as you ask for, also if the network
    has none.  If label propagation finds the number itself, one label can take
    over.  It found exactly 10 groups in all of the 20 networks with 10% random edges and in
    half of those with 30%, but with 50% it put all nodes into one group every time.  With a
    number in *n_nodes* it stops before that, but with so much noise it does no better than
    matching.  Use it to learn how many groups there are, if groups are clear.

    Without *balance*, matching can also end in one large group: for 24 groups of the 236
    articles in ``wikipedia_editors``, the largest had 158 articles, and 30 with the default.
    If you expect groups of very different size, try a larger *balance*.

    **P-values on the result are too small.**  The groups were chosen because their edges go to
    the same nodes, so a test on the same edges finds more than chance would explain.

    **Relation to the papers.**  Both methods follow the short description of the algorithms GMb
    [1]_ and MLPb [2]_ in [3]_, an open paper by some of the same authors.  We did not have
    access to the original papers, so details can differ.  Here, a round of matching merges at
    most a fifth of the nodes before it compares again, and *balance* limits the size of groups.
    A review of such methods is [4]_.

    The time depends on the number of pairs with a shared neighbor.  Both kinds of
    ``wikipedia_editors`` (6,627 nodes) took 1 second at a tenth of the nodes, and one kind of
    a random network with 40,000 nodes and 200,000 edges took 5 seconds, on one core.  Many
    edges at one node make it slow: 5,000 nodes with a common neighbor are 12 million pairs,
    which took 7 seconds and 1 GB of memory.

    References
    ----------
    .. [1] Valejo, A., Ferreira de Oliveira, M. C., Filho, G. P. R., & Lopes, A. A. (2018).
       Multilevel approach for combinatorial optimization in bipartite network.
       *Knowledge-Based Systems*, 151, 45-61. https://doi.org/10.1016/j.knosys.2018.03.021
    .. [2] Valejo, A., Faleiros, T., Oliveira, M. C. F., & Lopes, A. A. (2020). A coarsening
       method for bipartite networks via weight-constrained label propagation.
       *Knowledge-Based Systems*, 195, 105678. https://doi.org/10.1016/j.knosys.2020.105678
    .. [3] Cintra, D. S., Valejo, A., Lopes, A. A., & Oliveira, M. C. F. (2020). Visualization
       to assist interpretation of the multilevel paradigm in bipartite graphs. *Proceedings of
       the 15th International Joint Conference on Computer Vision, Imaging and Computer
       Graphics Theory and Applications (VISIGRAPP)*, 3, 133-140.
       https://doi.org/10.5220/0008903501330140
    .. [4] Valejo, A. D. B., de Oliveira dos Santos, W., Naldi, M. C., & Zhao, L. (2021). A
       review and comparative analysis of coarsening algorithms on bipartite networks.
       *European Physical Journal Special Topics*, 230, 2801-2811.
       https://doi.org/10.1140/epjs/s11734-021-00159-0

    Examples
    --------
    Nine groups of the 18 women who went to 14 events in the 1930s.  The events stay as they are:

    >>> import nx_backbone as nb
    >>> G = nb.load_dataset("southern_women")
    >>> H = nb.bipartite_coarsening(G, {0: 9})
    >>> [d["n_members"] for _, d in H.nodes(data=True) if d["bipartite"] == 0]
    [5, 1, 2, 2, 1, 3, 1, 1, 2]
    >>> H.edges[0, "E8"]["weight"]  # visits of the first group to event 8
    5

    Methods with ``sides=`` work on the result.  These are the events with the most visits from
    the first group:

    >>> scored = nb.strongest_n_ties(H, only=0)
    >>> kept = nb.boolean_filter(scored, "strongest_n_ties_keep")
    >>> sorted(kept[0])
    ['E3', 'E5', 'E6', 'E8']
    """
    from scipy import sparse

    from nx_backbone.statistical import _external_stacklevel, _first_side
    from nx_backbone.structural import _check_weights, _number

    name = "bipartite_coarsening"
    if method not in ("matching", "label_propagation"):
        raise ValueError(
            f"method must be 'matching' or 'label_propagation', got {method!r}."
        )
    if similarity not in ("cosine", "jaccard", "shared"):
        raise ValueError(
            f"similarity must be 'cosine', 'jaccard' or 'shared', got {similarity!r}."
        )
    if balance is not None and not balance >= 2:
        raise ValueError(f"balance must be at least 2, or None, got {balance!r}.")
    if not isinstance(sides, str):
        raise TypeError("sides must be the name of a node attribute.")
    if not isinstance(n_nodes, Mapping):
        raise TypeError(
            "n_nodes must be a mapping from a kind of node to a number, such as "
            f"{{0: 10}}, got {n_nodes!r}."
        )
    if weight is not None:
        _check_weights(G, weight, name, sign="nonnegative")
    _first_side(G, sides, name)
    kind_of: dict[Hashable, Any] = dict(G.nodes(data=sides))
    kinds: dict[Hashable, list] = {}
    for v in G:
        kinds.setdefault(kind_of[v], []).append(v)
    for kind, target in n_nodes.items():
        if kind not in kinds:
            known = " and ".join(map(repr, kinds)) or "missing"
            raise ValueError(
                f"No node has {sides!r} = {kind!r}; the values are {known}."
            )
        if target is None:
            if method == "matching":
                raise ValueError(
                    "Only method='label_propagation' can choose the number of nodes itself."
                )
        elif isinstance(target, bool) or not isinstance(target, Integral):
            raise TypeError(f"n_nodes must have whole numbers, got {target!r}.")
        elif not 1 <= target <= len(kinds[kind]):
            raise ValueError(
                f"The number for {kind!r} must be between 1 and its number of nodes "
                f"({len(kinds[kind])}), got {target}."
            )

    rng = as_generator(seed)
    index = {v: i for nodes in kinds.values() for i, v in enumerate(nodes)}
    label = {v: v for v in G}
    taken = {v for kind, nodes in kinds.items() if kind not in n_nodes for v in nodes}
    numbers = (i for i in count() if i not in taken)
    for kind, nodes in kinds.items():
        if kind not in n_nodes:
            continue
        ends = [
            (index[u], index[v], d) if kind_of[u] == kind else (index[v], index[u], d)
            for u, v, d in G.edges(data=True)
        ]
        w = [1.0 if weight is None else float(_number(d[weight])) for _, _, d in ends]
        X = sparse.csr_array(
            (w, ([u for u, _, _ in ends], [v for _, v, _ in ends])),
            shape=(len(nodes), max(len(G) - len(nodes), 1)),
        )
        X.eliminate_zeros()
        target = n_nodes[kind]
        limit = (
            math.inf
            if balance is None or target is None
            else math.ceil(balance * len(nodes) / target)
        )
        group = _coarsen_rows(X, target, limit, method, similarity, rng)
        names = {g: next(numbers) for g in dict.fromkeys(group.tolist())}
        label |= {v: names[g] for v, g in zip(nodes, group.tolist(), strict=True)}
        if target is not None and len(names) > target:
            warnings.warn(
                f"{name}: {len(names)} nodes with {sides!r} = {kind!r} are left, not {target}, "
                "because the rest share no neighbors, or are in groups that balance= "
                "keeps from merging.",
                UserWarning,
                stacklevel=_external_stacklevel(),
            )
    return coarsen_graph(G, label, weight=weight)


def _eigenpairs_without_factors(L, k):
    """:func:`_smallest_eigenpairs` by conjugate gradients, or None if they do not converge.

    The eigenvectors for 0 are known: they are constant in every component.  Without them, *L*
    has an inverse.
    """
    import numpy as np
    from scipy.sparse.csgraph import connected_components
    from scipy.sparse.linalg import LinearOperator, cg, eigsh

    n = L.shape[0]
    zeros, label = connected_components(L, directed=False)
    members, first = np.bincount(label), min(zeros, k)
    constant = np.zeros((n, first))
    inside = np.flatnonzero(label < first)
    constant[inside, label[inside]] = 1 / np.sqrt(members[label[inside]])
    if k == first:
        return np.zeros(k), constant
    diagonal = L.diagonal()
    scale = 1 / np.where(diagonal > 0, diagonal, 1)

    def center(x):
        return x - (np.bincount(label, x) / members)[label]

    failed = []

    def solve(b):
        if failed:
            return b
        x, info = cg(L, center(b), rtol=1e-12, maxiter=n, M=precondition)
        if info:
            failed.append(info)
        return center(x)

    precondition = LinearOperator(
        L.shape, lambda x: center(scale * x.ravel()), dtype=float
    )
    inverse = LinearOperator(L.shape, lambda x: solve(x.ravel()), dtype=float)
    start = center(np.random.default_rng(0).standard_normal(n))
    values, vectors = eigsh(inverse, k=k - first, which="LA", v0=start)
    if failed or values.min() <= 0:
        return None
    order = np.argsort(-values)
    return (
        np.r_[np.zeros(first), 1 / values[order]],
        np.c_[constant, vectors[:, order]],
    )


def _undirected_edges(G, weight):
    """:func:`_merge_edges` of the edges of *G* with a weight above 0."""
    import numpy as np

    from nx_backbone.structural import _number

    index = {v: k for k, v in enumerate(G)}
    m = G.number_of_edges()
    i = np.fromiter((index[u] for u, _ in G.edges()), dtype=np.int64, count=m)
    j = np.fromiter((index[v] for _, v in G.edges()), dtype=np.int64, count=m)
    if weight is None:
        w = np.ones(m)
    else:
        w = np.array([float(_number(d[weight])) for *_, d in G.edges(data=True)])
    positive = w > 0
    return _merge_edges(i[positive], j[positive], w[positive], len(G))


def _slowest_vectors(i, j, w, n, k):
    """The eigenvectors of the *k* smallest eigenvalues above 0 of the Laplacian.

    Each is divided by the square root of its eigenvalue *x*, so that ``x @ L @ x`` is 1.  They
    come from one component at a time, because every component adds an eigenvalue of 0.
    """
    import numpy as np
    from scipy import sparse
    from scipy.sparse.csgraph import connected_components, laplacian

    A = sparse.csr_array((np.r_[w, w], (np.r_[i, j], np.r_[j, i])), shape=(n, n))
    _, label = connected_components(A, directed=False)
    parts = np.split(np.argsort(label, kind="stable"), np.cumsum(np.bincount(label)))
    found = []
    for part in parts[:-1]:
        if len(part) > 1:
            L = laplacian(A[part][:, part]).tocsr()
            values, vectors = _smallest_eigenpairs(L, min(k + 1, len(part)))
            found += [(values[c], part, vectors[:, c]) for c in range(1, len(values))]
    found.sort(key=lambda x: x[0])
    X = np.zeros((n, min(k, len(found))))
    for c, (value, part, vector) in enumerate(found[:k]):
        X[part, c] = vector / math.sqrt(max(value, np.finfo(float).tiny))
    return X


def _group_means(x, group, size, count):
    """Means of the columns of *x* over groups of nodes that stand for *size* nodes each."""
    import numpy as np

    sums = [np.bincount(group, size * column, count) for column in x.T]
    return (
        np.array(sums).reshape(-1, count).T / np.bincount(group, size, count)[:, None]
    )


def _local_variation_groups(i, j, w, n, n_nodes, X):
    """Loukas's Algorithm 1 for the span of *X*: ``(group, variation cost of every level)``."""
    import numpy as np

    def energy(x):  # x.T @ L @ x
        difference = x[i] - x[j]
        return difference.T @ (w[:, None] * difference)

    size, group, costs = np.ones(n, dtype=np.int64), np.arange(n), []
    while len(size) > n_nodes and len(i):
        n = len(size)
        # A basis of the same space in which energy() is the identity matrix.
        values, vectors = np.linalg.eigh(energy(X))
        keep = values > 1e-12 * max(values.max(initial=0), 1e-200)
        A = X @ (vectors[:, keep] / np.sqrt(values[keep]))
        # The cost of merging i and j: edges to other nodes count twice, see equation (5).
        strength = np.bincount(i, w, n) + np.bincount(j, w, n)
        together = size[i] + size[j]
        cost = ((A[i] - A[j]) ** 2).sum(axis=1) * (
            w
            + 2 * (strength[i] - w) * (size[j] / together) ** 2
            + 2 * (strength[j] - w) * (size[i] / together) ** 2
        )
        # Without rounding errors, equal costs are equal.
        cost = np.round(np.log2(np.maximum(cost, 1e-18)), 6)
        order = np.lexsort((j, i, together, cost))
        target = max(n_nodes, min(n - 1, math.ceil(0.95 * n)))
        merged, count = _match(i[order], j[order], size, len(group), target)
        lost = energy(A - _group_means(A, merged, size, count)[merged])
        costs.append(math.sqrt(max(np.linalg.eigvalsh(lost).max(initial=0), 0.0)))
        X = _group_means(X, merged, size, count)
        group = merged[group]
        size = np.bincount(group, minlength=count)
        i, j, w = _merge_edges(merged[i], merged[j], w, count)
    return group, costs


@not_implemented_for("multigraph")
def spectral_coarsening(
    G: nx.Graph, n_nodes: int, weight: str | None = "weight", k: int = 10
) -> nx.Graph:
    """Merge neighbors so that the slowest processes on the network change least.

    Imagine a value on every node that spreads along the edges, such as heat or an opinion.
    Most differences vanish fast; the slowest ones lie between parts of the network with few
    edges between them.  They are the eigenvectors of the smallest eigenvalues of the
    Laplacian.  This function computes *k* of them, and then merges the neighbors whose merger
    changes them least: *local variation* by Loukas [1]_.

    Parameters
    ----------
    G : graph
        A NetworkX graph, directed or undirected.
    n_nodes : int
        The number of nodes of the result.
    weight : string or None, optional (default="weight")
        Edge attribute key used as the weight.  ``None`` counts every edge as 1.
    k : int, optional (default=10)
        Number of eigenvectors to preserve, from the smallest eigenvalue above 0.  It means the
        same as *k* in :func:`~nx_backbone.coarsening_quality`.  *n_nodes* groups can only
        represent ``n_nodes - 1`` of them in a connected network, so choose a smaller *k* for a
        very small result.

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
        If *n_nodes* or *k* is below 1, or *n_nodes* above the number of nodes.
    TypeError
        If *n_nodes* or *k* is not an integer.

    Warns
    -----
    UserWarning
        If the result has more than *n_nodes* nodes, because *G* has more components than that.

    See Also
    --------
    matching_coarsening : Merge neighbors by their weights: faster, and with more even groups.
    reconstruction_coarsening : Merge nodes with similar edges, which finds roles.
    coarsening_quality : Measure what the coarse network has lost.

    Notes
    -----
    **When to use which.**  Nine networks of the package, made undirected, were reduced to
    50%, 30%, and 10% of the nodes of their largest component, which gives 27 comparisons by
    :func:`~nx_backbone.coarsening_quality`:

    - *This function* had a lower ``"eigenvalue_error"`` than
      :func:`~nx_backbone.matching_coarsening` in 26 and a lower ``"spectral_error"`` in all
      27.  Use it if the small network should behave like the large one in diffusion or
      spectral clustering, or for the few parts with many edges inside.
    - :func:`~nx_backbone.matching_coarsening` is the better choice for a drawing or a table of
      groups, because its groups are more even.  Its largest group had about 3 times the
      average number of members (median), and here 17 times.  Here, 76% of the groups were single
      nodes (median), compared with 28%.
    - :func:`~nx_backbone.reconstruction_coarsening` had a higher ``"r_squared"`` in all 21
      comparisons on the seven networks with fewer than 1,000 nodes.  Use it if single weights
      or roles matter.

    The groups are uneven for a reason.  Slow differences lie at the edge of the network: a small
    part that hangs on by a weak edge takes long to adjust.  Such parts stay separate, and
    the well-connected center, which adjusts at once, may become a single group.  In
    networks where a few nodes have most of the weight, this can hide all communities.

    **The guarantee.**  Every level *l* of the method has a variation cost ``s[l]``, and
    ``"spectral_error"`` (for the same *k*) is at most the product of all ``1 + s[l]``, minus 1
    [1]_.  This bound is often far too high after many levels, so measure the error itself with
    :func:`~nx_backbone.coarsening_quality`.  If it is *e*, then for every mixture *x* of the *k*
    eigenvectors, the root of the sum of ``w * (x[u] - x[v]) ** 2`` over all edges differs by
    at most the share *e* between *G* and *H*.

    **Differences from the paper.**  This is the variant that merges pairs of neighbors
    (Algorithms 1 and 2 with edges as candidates).

    - A level removes at most 5% of the nodes.  The paper lets a level go on, up to half of the
      nodes, and then has to use expensive pairs too.
    - Later levels average over the original nodes, not over the nodes of the level before.  So
      the guarantee holds for the groups of the result, whatever the order of the mergers.
    - If the pairs of a level run out, as around a hub, nodes without a partner join the
      group of a neighbor, as in :func:`~nx_backbone.matching_coarsening`.
    - The result has exactly *n_nodes* nodes if *G* has no more components than that.

    Every group is connected.  In a directed graph, the weights of both directions are added up to
    choose the groups; the result is directed.  Edges of weight 0 join no groups.  Mergers that
    cost the same are ordered by the number of members, and then by the order of the nodes in *G*.
    If eigenvalues *k* and *k* + 1 are equal, as in a ring, the choice between their
    eigenvectors is arbitrary, and results can differ between computers.  Another *k* helps.

    Reducing a random network to a tenth took 6 seconds with 10,000 nodes and 50,000 edges, and
    34 seconds with 50,000 nodes and 250,000 edges, mostly for the eigenvectors.

    References
    ----------
    .. [1] Loukas, A. (2019). Graph reduction with spectral and cut guarantees.
       *Journal of Machine Learning Research*, 20(116), 1-42.
       https://jmlr.org/papers/v20/18-680.html

    Examples
    --------
    The karate club with half of its nodes.  These groups have more than one member:

    >>> import networkx as nx
    >>> import nx_backbone as nb
    >>> G = nx.karate_club_graph()
    >>> H = nb.spectral_coarsening(G, 17)
    >>> for _, members in H.nodes(data="members"):
    ...     if len(members) > 1:
    ...         print(members)
    [1, 2, 3, 7, 13, 19]
    [4, 5, 6, 10, 16]
    [8, 15, 30, 32, 33]
    [23, 25, 27, 28, 31]

    The error of the smallest eigenvalues is lower than after a matching:

    >>> for method in (nb.spectral_coarsening, nb.matching_coarsening):
    ...     quality = nb.coarsening_quality(G, method(G, 17))
    ...     print(method.__name__, round(quality["eigenvalue_error"], 2))
    spectral_coarsening 0.06
    matching_coarsening 0.22
    """
    from nx_backbone.statistical import _external_stacklevel
    from nx_backbone.structural import _check_weights

    n = len(G)
    for name, value in {"n_nodes": n_nodes, "k": k}.items():
        if not isinstance(value, Integral) or isinstance(value, bool):
            raise TypeError(f"{name} must be an integer, got {value!r}.")
        if value < 1:
            raise ValueError(f"{name} must be at least 1, got {value!r}.")
    if n_nodes > n:
        raise ValueError(f"n_nodes is {n_nodes}, but G has only {n} nodes.")
    if weight is not None:
        _check_weights(G, weight, "spectral_coarsening", sign="nonnegative")
    i, j, w = _undirected_edges(G, weight)
    X = _slowest_vectors(i, j, w, n, int(k))
    group, _ = _local_variation_groups(i, j, w, n, int(n_nodes), X)
    H = coarsen_graph(G, dict(zip(G, group.tolist(), strict=True)), weight=weight)
    if len(H) > n_nodes:
        warnings.warn(
            f"spectral_coarsening stopped at {len(H)} instead of {n_nodes} nodes: no edges "
            "are left between the groups, which are the components of G.",
            UserWarning,
            stacklevel=_external_stacklevel(),
        )
    return H


append_complexity_docstrings(globals(), _COMPLEXITY)
