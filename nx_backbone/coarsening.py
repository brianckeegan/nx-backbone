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
"""

from __future__ import annotations

import math
import warnings
from collections import Counter
from collections.abc import Hashable, Iterable, Mapping
from numbers import Real
from typing import TYPE_CHECKING, Any

import networkx as nx

from nx_backbone._docstrings import append_complexity_docstrings
from nx_backbone._typing import not_implemented_for
from nx_backbone._weights import python_number

if TYPE_CHECKING:
    from collections.abc import Collection

    type Groups = str | Mapping[Hashable, Hashable] | Iterable[Collection[Hashable]]

__all__ = ["coarsen_graph", "coarsening_quality", "uncoarsen"]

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


append_complexity_docstrings(globals(), _COMPLEXITY)
