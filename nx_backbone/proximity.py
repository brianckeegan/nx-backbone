"""
Proximity-based edge scoring methods.

These methods score each existing edge by the topological proximity
(similarity) of its endpoints.  They are useful for identifying
structurally embedded edges (high proximity) versus bridge edges
(low proximity) and can feed into any of the filtering utilities
in :mod:`nx_backbone.filters`.

All local methods use the same conventions: the neighborhood
:math:`N(u)` of a node excludes the node itself (self-loops are ignored,
so an endpoint is never counted as a common neighbor of an edge), and
:math:`k_u = |N(u)|`.  A self-loop scores 0.  For directed graphs
neighborhoods are successor sets and :math:`k_u` is the out-degree.
Multigraphs are not supported; collapse them first with
:func:`~nx_backbone.multigraph_to_weighted`.

In a network with two kinds of nodes, such as people and events, the ends of an
edge never share a neighbor.  With ``sides=`` the scores from shared neighbors
compare each end with the other neighbors of the other end; see the Notes of
:func:`~nx_backbone.jaccard_backbone`.

Local methods
-------------
neighborhood_overlap
    Raw common-neighbor count.
jaccard_backbone
    Jaccard coefficient of endpoint neighborhoods.
dice_backbone
    Dice / Sorensen coefficient of endpoint neighborhoods.
cosine_backbone
    Cosine / Salton index of endpoint neighborhoods.
hub_promoted_index
    Common neighbors normalized by the smaller degree.
hub_depressed_index
    Common neighbors normalized by the larger degree.
lhn_local_index
    Leicht-Holme-Newman local similarity index.
preferential_attachment_score
    Product of endpoint degrees.
adamic_adar_index
    Adamic-Adar index (inverse-log-degree-weighted common neighbors).
resource_allocation_index
    Resource-allocation index (inverse-degree-weighted common neighbors).

Quasi-local methods
-------------------
graph_distance_proximity
    Reciprocal shortest-path distance.
local_path_index
    Local path index (second- and third-order path counts).

Model-based methods
-------------------
ricci_curvature_backbone
    Ollivier-Ricci curvature (how far apart the two neighborhoods are).
link_reliability
    Probability of the link under stochastic block models averaged over all
    ways to group the nodes.  Undirected graphs only.

References
----------
Guimera, R. & Sales-Pardo, M. (2009). "Missing and spurious interactions
and the reconstruction of complex networks." *PNAS*, 106(52), 22073-22078.

Lu, L. & Zhou, T. (2011). "Link prediction in complex networks:
A survey." *Physica A*, 390(6), 1150-1170.

Liben-Nowell, D. & Kleinberg, J. (2007). "The link-prediction problem
for social networks." *JASIST*, 58(7), 1019-1031.
"""

from __future__ import annotations

import math
import operator
from collections.abc import Collection, Hashable
from fractions import Fraction

import networkx as nx

from nx_backbone._dispatch import _dispatchable
from nx_backbone._docstrings import append_complexity_docstrings
from nx_backbone._typing import Seed, not_implemented_for, py_random_state
from nx_backbone._weights import python_number
from nx_backbone.statistical import _first_side, _warn_no_shared_neighbors
from nx_backbone.structural import _check_weights, _exponent

__all__ = [
    "neighborhood_overlap",
    "jaccard_backbone",
    "dice_backbone",
    "cosine_backbone",
    "hub_promoted_index",
    "hub_depressed_index",
    "lhn_local_index",
    "preferential_attachment_score",
    "adamic_adar_index",
    "resource_allocation_index",
    "graph_distance_proximity",
    "local_path_index",
    "ricci_curvature_backbone",
    "link_reliability",
]


# =====================================================================
# Helper
# =====================================================================


def _neighbor_sets(G):
    """Return ``{node: neighbors}``, excluding the node itself.

    For directed graphs the neighbors are the successors.  Excluding the
    node itself means self-loops never create a common neighbor.
    """
    return {v: set(G[v]) - {v} for v in G}


def _common(nbrs, u, v):
    """Neighbors that *u* and *v* share; none for a self-loop."""
    return nbrs[u] & nbrs[v] if u != v else set()


def _degrees(nbrs):
    """Degree (out-degree for directed graphs) consistent with *nbrs*."""
    return {v: len(s) for v, s in nbrs.items()}


def _neighbor_weights(G, weight, each=False):
    """Return ``{node: {neighbor: weight}}`` like ``_neighbor_sets``.

    The weights are divided by a power of two, so that sums and squares stay in
    the range of floats: one power for all nodes, or with *each* one per node.
    """
    near = {u: {v: float(d[weight]) for v, d in G[u].items() if v != u} for u in G}

    e = _exponent(w for ws in near.values() for w in ws.values())
    for u, ws in near.items():
        shift = -_exponent(ws.values()) if each else -e
        near[u] = {v: math.ldexp(w, shift) for v, w in ws.items()}
    return near


def _per_smaller_degree(common, k_u, k_v):
    import numpy as np

    return common / np.minimum(k_u, k_v)


def _per_larger_degree(common, k_u, k_v):
    import numpy as np

    return common / np.maximum(k_u, k_v)


def _similar_neighbors(R, score, rare):
    """For each cell of *R*, the summed similarity of its row to the column's rows.

    *R* is a sparse binary matrix.  The result has one number per stored cell
    ``(i, x)``, in the order of ``R.indices``: the sum of ``score`` over ``i`` and
    every other row that has column ``x``.
    """
    import numpy as np
    import scipy.sparse as sp

    k_row, k_col = np.diff(R.indptr), np.bincount(R.indices, minlength=R.shape[1])
    Rt = sp.csr_array(R.T)
    weighted = R
    if rare is not None:  # a column that two rows share has at least two rows
        values = np.array([rare(k) if k > 1 else 0.0 for k in k_col.tolist()])
        weighted = sp.csr_array((values[R.indices], R.indices, R.indptr), R.shape)
    total = np.zeros(R.nnz)
    step = 1024  # rows at a time, so that the products stay small
    for start in range(0, R.shape[0], step):
        rows = slice(start, start + step)
        S = sp.coo_array(weighted[rows] @ Rt)
        i, j = S.coords
        S.data = np.where(
            i + start == j, 0.0, score(S.data, k_row[i + start], k_row[j])
        )
        near = sp.csr_array(sp.csr_array(S) @ R)
        first, last = R.indptr[start], R.indptr[min(start + step, R.shape[0])]
        row = np.repeat(np.arange(R.shape[0]), k_row)[first:last] - start
        total[first:last] = near[row, R.indices[first:last]]
    return total


def _score_two_kinds(G, sides, func_name, attribute, score, rare=None):
    """Score the edges of a two-mode graph by how similar the other neighbors are.

    An edge ``(i, x)`` gets the mean of ``score`` over the pairs of ``i`` and
    another neighbor of ``x``, and of ``x`` and another neighbor of ``i``.
    ``score`` takes the number of common neighbors, or with *rare* the sum of
    ``rare(degree)`` over them, and the degrees of both nodes.
    """
    import numpy as np
    import scipy.sparse as sp

    if G.is_directed():
        raise nx.NetworkXError(f"{func_name}: sides= is for undirected graphs.")
    first = _first_side(G, sides, func_name)
    H = G.copy()
    if not H.number_of_edges():
        return H
    row = {v: i for i, v in enumerate(v for v in G if v in first)}
    col = {v: i for i, v in enumerate(v for v in G if v not in first)}
    ends = [(u, v) if u in row else (v, u) for u, v in H.edges()]
    i = np.array([row[u] for u, _ in ends])
    x = np.array([col[v] for _, v in ends])
    shape = (len(row), len(col))
    R = sp.csr_array((np.ones(len(i)), (i, x)), shape=shape)
    R.sort_indices()
    Rt = sp.csr_array(R.T)
    Rt.sort_indices()

    of_rows = sp.csr_array(
        (_similar_neighbors(R, score, rare), R.indices, R.indptr), shape
    )
    of_cols = sp.csr_array(
        (_similar_neighbors(Rt, score, rare), Rt.indices, Rt.indptr), shape[::-1]
    )
    pairs = np.diff(R.indptr)[i] + np.diff(Rt.indptr)[x] - 2
    mean = (of_rows[i, x] + of_cols[x, i]) / np.maximum(pairs, 1)
    for (*_, data), value in zip(H.edges(data=True), mean.tolist(), strict=True):
        # The order of the nodes changes the last digits of a sum: drop them, so
        # that equal scores stay equal.
        data[attribute] = float(f"{value:.13g}")
    return H


# =====================================================================
# Local methods
# =====================================================================


@not_implemented_for("multigraph")
@_dispatchable
def neighborhood_overlap(
    G: nx.Graph, sides: str | Collection[Hashable] | None = None
) -> nx.Graph:
    """Score each edge by the raw neighborhood overlap of its endpoints.

    For each edge (u, v), the overlap is the number of common neighbors:
    ``|N(u) & N(v)|``.  The score is stored as the ``"overlap"`` edge
    attribute.

    Parameters
    ----------
    G : networkx.Graph or networkx.DiGraph
        Input graph. For directed graphs, neighborhoods are defined by
        successors (out-neighbors); see the module notes.
    sides : string, collection of nodes, or None, optional (default=None)
        For an undirected graph of two kinds of nodes with edges only between
        the kinds, such as people and events: the node attribute that tells
        them apart (``"bipartite"`` by NetworkX's convention), or the nodes of
        one kind.  The score then compares nodes of the same kind; see the
        Notes of :func:`jaccard_backbone`.

    Returns
    -------
    H : graph
        Copy of *G* with the ``"overlap"`` edge attribute added.

    Raises
    ------
    NetworkXError
        If *sides* is given and *G* is directed, a node has no attribute of
        that name, or an edge joins two nodes of the same kind.
    NetworkXNotImplemented
        If *G* is a multigraph.
    ValueError
        If *sides* names an attribute with more than two values, or has a node
        that is not in *G*.

    Warns
    -----
    UserWarning
        If the nodes of *G* are marked as two kinds (``"bipartite"``), with edges
        only between the kinds, and *sides* is ``None``: every edge then gets
        the same score.

    See Also
    --------
    jaccard_backbone : Overlap as a share of all neighbors.
    adamic_adar_index : Count rare neighbors more.

    Examples
    --------
    >>> import networkx as nx
    >>> from nx_backbone import fraction_filter, neighborhood_overlap
    >>> G = nx.les_miserables_graph()
    >>> H = neighborhood_overlap(G)
    >>> backbone = fraction_filter(H, "overlap", 0.3, ascending=False)
    >>> backbone.number_of_edges() <= H.number_of_edges()
    True
    """
    if sides is not None:
        return _score_two_kinds(
            G, sides, "neighborhood_overlap", "overlap", lambda common, k_u, k_v: common
        )
    _warn_no_shared_neighbors(G, "neighborhood_overlap")
    H = G.copy()
    nbrs = _neighbor_sets(G)
    for u, v in H.edges():
        H[u][v]["overlap"] = len(_common(nbrs, u, v))
    return H


@not_implemented_for("multigraph")
@_dispatchable
def jaccard_backbone(
    G: nx.Graph, sides: str | Collection[Hashable] | None = None
) -> nx.Graph:
    r"""Score each edge by the Jaccard similarity of its endpoint neighborhoods.

    For each edge (u, v):

    .. math::

        J_{uv} = \frac{|N(u) \cap N(v)|}{|N(u) \cup N(v)|}

    The score is stored as the ``"jaccard"`` edge attribute.

    Parameters
    ----------
    G : networkx.Graph or networkx.DiGraph
        Input graph.
    sides : string, collection of nodes, or None, optional (default=None)
        For an undirected graph of two kinds of nodes with edges only between
        the kinds, such as people and events: the node attribute that tells
        them apart (``"bipartite"`` by NetworkX's convention), or the nodes of
        one kind.  The score then compares nodes of the same kind; see Notes.

    Returns
    -------
    H : graph
        Copy of *G* with the ``"jaccard"`` edge attribute added.

    Raises
    ------
    NetworkXError
        If *sides* is given and *G* is directed, a node has no attribute of
        that name, or an edge joins two nodes of the same kind.
    NetworkXNotImplemented
        If *G* is a multigraph.
    ValueError
        If *sides* names an attribute with more than two values, or has a node
        that is not in *G*.

    Warns
    -----
    UserWarning
        If the nodes of *G* are marked as two kinds (``"bipartite"``), with edges
        only between the kinds, and *sides* is ``None``: every edge then gets
        the same score.

    See Also
    --------
    neighborhood_overlap : The count of shared neighbors.
    lspar : Rank Jaccard scores within each node.
    hub_promoted_index : Divide by the smaller degree instead.

    Notes
    -----
    **Two kinds of nodes** (``sides=``).  A person and an event never share a
    neighbor, so the score above is 0 for every edge between them.  With *sides*
    the edge between person :math:`u` and event :math:`v` is scored by the nodes
    around it instead [2]_: how similar is the person to the other guests of the
    event, and the event to the other events of the person?  The score is the
    mean over all of these pairs,

    .. math::

        \frac{\sum_{w \in N(v) \setminus u} J_{uw}
              + \sum_{x \in N(u) \setminus v} J_{vx}}{k_u + k_v - 2}.

    It is high inside a group and low for an edge between groups, and 0 for an
    edge that has no other edge next to it.  The other scores from shared
    neighbors take a mean in the same way, with their own formula in place of
    :math:`J`.  Latapy et al. [3]_ compare nodes of a two-mode network with
    :math:`J` and with the formulas of :func:`hub_promoted_index` and
    :func:`hub_depressed_index`.

    In five two-mode networks of this package, with one random edge added for
    every five, a true edge scored above a random one with a probability of 0.63
    to 0.87 (0.5 is guessing).  That is close to
    :func:`ricci_curvature_backbone`, which is slower.

    References
    ----------
    .. [1] Jaccard, P. (1901). Distribution de la flore alpine dans le
       bassin des Dranses et dans quelques regions voisines. *Bulletin
       de la Societe Vaudoise des Sciences Naturelles*, 37, 241-272.
    .. [2] Zhang, P., Wang, J., Li, X., Li, M., Di, Z., & Fan, Y. (2008).
       Clustering coefficient and community structure of bipartite networks.
       *Physica A*, 387(27), 6869-6875.
    .. [3] Latapy, M., Magnien, C., & Del Vecchio, N. (2008). Basic notions for
       the analysis of large two-mode networks. *Social Networks*, 30(1),
       31-48.

    Examples
    --------
    >>> import networkx as nx
    >>> from nx_backbone import fraction_filter, jaccard_backbone
    >>> G = nx.les_miserables_graph()
    >>> H = jaccard_backbone(G)
    >>> backbone = fraction_filter(H, "jaccard", 0.3, ascending=False)
    >>> backbone.number_of_edges() <= H.number_of_edges()
    True

    Two groups that meet at their own events, and one person who also went to an
    event of the other group.  That edge gets the lowest score:

    >>> events = {"Ada": "123", "Bob": "123", "Cem": "1234", "Dee": "456", "Eva": "456"}
    >>> B = nx.Graph((person, event) for person in events for event in events[person])
    >>> H = jaccard_backbone(B, sides=events)
    >>> min(H.edges(data="jaccard"), key=lambda edge: edge[2])
    ('Cem', '4', 0.1866666666667)
    """
    if sides is not None:
        return _score_two_kinds(
            G,
            sides,
            "jaccard_backbone",
            "jaccard",
            lambda common, k_u, k_v: common / (k_u + k_v - common),
        )
    _warn_no_shared_neighbors(G, "jaccard_backbone")
    H = G.copy()
    nbrs = _neighbor_sets(G)
    for u, v in H.edges():
        intersection = len(_common(nbrs, u, v))
        union = len(nbrs[u] | nbrs[v])
        H[u][v]["jaccard"] = intersection / union if union > 0 else 0.0
    return H


@not_implemented_for("multigraph")
@_dispatchable(edge_attrs="weight")
def dice_backbone(
    G: nx.Graph,
    sides: str | Collection[Hashable] | None = None,
    weight: str | None = None,
) -> nx.Graph:
    r"""Score each edge by the Dice similarity of its endpoint neighborhoods.

    For each edge (u, v):

    .. math::

        D_{uv} = \frac{2 \, |N(u) \cap N(v)|}{k_u + k_v}

    The score is stored as the ``"dice"`` edge attribute.

    Parameters
    ----------
    G : networkx.Graph or networkx.DiGraph
        Input graph.
    sides : string, collection of nodes, or None, optional (default=None)
        For an undirected graph of two kinds of nodes with edges only between
        the kinds, such as people and events: the node attribute that tells
        them apart (``"bipartite"`` by NetworkX's convention), or the nodes of
        one kind.  The score then compares nodes of the same kind; see the
        Notes of :func:`jaccard_backbone`.
    weight : string or None, optional (default=None)
        Edge attribute with the weights, finite numbers that are not negative;
        larger means a stronger connection.  ``None`` ignores weights.  See
        Notes for when they help.  Not together with *sides*.

    Returns
    -------
    H : graph
        Copy of *G* with the ``"dice"`` edge attribute added.

    Raises
    ------
    NetworkXError
        If *sides* is given and *G* is directed, a node has no attribute of
        that name, or an edge joins two nodes of the same kind; or if *weight*
        is given and an edge has none, or one that is negative or not finite.
    NetworkXNotImplemented
        If *G* is a multigraph.
    ValueError
        If *sides* names an attribute with more than two values, or has a node
        that is not in *G*; or *sides* and *weight* are both given.

    Warns
    -----
    UserWarning
        If the nodes of *G* are marked as two kinds (``"bipartite"``), with edges
        only between the kinds, and *sides* is ``None``: every edge then gets
        the same score.

    See Also
    --------
    jaccard_backbone : The same ranking of the edges, on another scale.
    cosine_backbone : Divide by the geometric mean of the degrees.

    Notes
    -----
    **Weights** (``weight=``).  With :math:`w_{uz}` for the weight between
    :math:`u` and its neighbor :math:`z` and 0 for other nodes, the score is

    .. math::

        D^w_{uv} = \frac{\sum_{z \in N(u) \cap N(v)} (w_{uz} + w_{vz})}
                        {\sum_z (w_{uz} + w_{vz})},

    the share of the two nodes' weight that goes to common neighbors, the edge
    between them included in the denominator.  Opsahl and Panzarasa [2]_ give
    the pairs of edges at a node a value in a similar way, for the clustering
    of a whole network.  With equal weights the score is :math:`D_{uv}`.

    Weights help if they are larger inside groups, and hurt if they are not.
    In a simulation of dense groups, an edge inside a group scored above one
    between groups with a probability of 0.93, against 0.85 without weights (0.5
    is guessing).  When the weights carried no information, it fell from 0.87
    to 0.84.  :func:`cosine_backbone` gains and loses more.

    References
    ----------
    .. [1] Dice, L. R. (1945). Measures of the amount of ecologic
       association between species. *Ecology*, 26(3), 297-302.
    .. [2] Opsahl, T., & Panzarasa, P. (2009). Clustering in weighted networks.
       *Social Networks*, 31(2), 155-163.

    Examples
    --------
    >>> import networkx as nx
    >>> from nx_backbone import dice_backbone, fraction_filter
    >>> G = nx.les_miserables_graph()
    >>> H = dice_backbone(G)
    >>> backbone = fraction_filter(H, "dice", 0.3, ascending=False)
    >>> backbone.number_of_edges() <= H.number_of_edges()
    True
    """
    if weight is not None:
        if sides is not None:
            raise ValueError("dice_backbone: sides= and weight= do not work together")
        _check_weights(G, weight, "dice_backbone", sign="nonnegative")
    if sides is not None:
        return _score_two_kinds(
            G,
            sides,
            "dice_backbone",
            "dice",
            lambda common, k_u, k_v: 2 * common / (k_u + k_v),
        )
    _warn_no_shared_neighbors(G, "dice_backbone")
    H = G.copy()
    if weight is not None:
        near = _neighbor_weights(G, weight)
        strength = {v: math.fsum(ws.values()) for v, ws in near.items()}
        for u, v, data in H.edges(data=True):
            common = near[u].keys() & near[v].keys() if u != v else ()
            both = math.fsum(w for z in common for w in (near[u][z], near[v][z]))
            total = strength[u] + strength[v]
            data["dice"] = min(both / total, 1.0) if total > 0 else 0.0
        return H
    nbrs = _neighbor_sets(G)
    deg = _degrees(nbrs)
    for u, v in H.edges():
        intersection = len(_common(nbrs, u, v))
        denom = deg[u] + deg[v]
        H[u][v]["dice"] = (2.0 * intersection) / denom if denom > 0 else 0.0
    return H


@not_implemented_for("multigraph")
@_dispatchable(edge_attrs="weight")
def cosine_backbone(
    G: nx.Graph,
    sides: str | Collection[Hashable] | None = None,
    weight: str | None = None,
) -> nx.Graph:
    r"""Score each edge by the cosine similarity of its endpoint neighborhoods.

    For each edge (u, v):

    .. math::

        C_{uv} = \frac{|N(u) \cap N(v)|}{\sqrt{k_u \, k_v}}

    The score is stored as the ``"cosine"`` edge attribute.

    Parameters
    ----------
    G : networkx.Graph or networkx.DiGraph
        Input graph.
    sides : string, collection of nodes, or None, optional (default=None)
        For an undirected graph of two kinds of nodes with edges only between
        the kinds, such as people and events: the node attribute that tells
        them apart (``"bipartite"`` by NetworkX's convention), or the nodes of
        one kind.  The score then compares nodes of the same kind; see the
        Notes of :func:`jaccard_backbone`.
    weight : string or None, optional (default=None)
        Edge attribute with the weights, finite numbers that are not negative;
        larger means a stronger connection.  ``None`` ignores weights.  See
        Notes for when they help.  Not together with *sides*.

    Returns
    -------
    H : graph
        Copy of *G* with the ``"cosine"`` edge attribute added.

    Raises
    ------
    NetworkXError
        If *sides* is given and *G* is directed, a node has no attribute of
        that name, or an edge joins two nodes of the same kind; or if *weight*
        is given and an edge has none, or one that is negative or not finite.
    NetworkXNotImplemented
        If *G* is a multigraph.
    ValueError
        If *sides* names an attribute with more than two values, or has a node
        that is not in *G*; or *sides* and *weight* are both given.

    Warns
    -----
    UserWarning
        If the nodes of *G* are marked as two kinds (``"bipartite"``), with edges
        only between the kinds, and *sides* is ``None``: every edge then gets
        the same score.

    See Also
    --------
    dice_backbone : Divide by the arithmetic mean of the degrees.
    lhn_local_index : Divide by the product of the degrees.

    Notes
    -----
    **Weights** (``weight=``).  With :math:`w_{uz}` for the weight between
    :math:`u` and its neighbor :math:`z` and 0 for other nodes, the score is

    .. math::

        C^w_{uv} = \frac{\sum_z w_{uz}\, w_{vz}}
                        {\sqrt{\sum_z w_{uz}^2}\, \sqrt{\sum_z w_{vz}^2}},

    the cosine of the angle between the two nodes' lists of weights.  It is
    high if they have the same strong neighbors.  Opsahl and Panzarasa [2]_ use
    weights in a similar way for the clustering of a whole network.  With equal
    weights the score is :math:`C_{uv}`.

    Weights help if they are larger inside groups, and hurt if they are not.
    In a simulation of dense groups, an edge inside a group scored above one
    between groups with a probability of 0.96, against 0.85 without weights (0.5
    is guessing).  When the weights carried no information, it fell from 0.87
    to 0.79.  Networks with random edges added gave the same picture: 0.75
    against 0.71 for ``us_airports``, but 0.81 against 0.85 for ``c_elegans``.

    References
    ----------
    .. [1] Salton, G. & McGill, M. J. (1983). *Introduction to Modern
       Information Retrieval*. McGraw-Hill.
    .. [2] Opsahl, T., & Panzarasa, P. (2009). Clustering in weighted networks.
       *Social Networks*, 31(2), 155-163.

    Examples
    --------
    >>> import networkx as nx
    >>> from nx_backbone import cosine_backbone, fraction_filter
    >>> G = nx.les_miserables_graph()
    >>> H = cosine_backbone(G)
    >>> backbone = fraction_filter(H, "cosine", 0.3, ascending=False)
    >>> backbone.number_of_edges() <= H.number_of_edges()
    True
    """
    if weight is not None:
        if sides is not None:
            raise ValueError("cosine_backbone: sides= and weight= do not work together")
        _check_weights(G, weight, "cosine_backbone", sign="nonnegative")
    if sides is not None:
        return _score_two_kinds(
            G,
            sides,
            "cosine_backbone",
            "cosine",
            lambda common, k_u, k_v: common / (k_u * k_v) ** 0.5,
        )
    _warn_no_shared_neighbors(G, "cosine_backbone")
    H = G.copy()
    if weight is not None:
        near = _neighbor_weights(G, weight, each=True)
        length = {
            v: math.sqrt(math.fsum(w * w for w in ws.values()))
            for v, ws in near.items()
        }
        for u, v, data in H.edges(data=True):
            common = near[u].keys() & near[v].keys() if u != v else ()
            product = math.fsum(near[u][z] * near[v][z] for z in common)
            both = length[u] * length[v]
            data["cosine"] = min(product / both, 1.0) if both > 0 else 0.0
        return H
    nbrs = _neighbor_sets(G)
    deg = _degrees(nbrs)
    for u, v in H.edges():
        intersection = len(_common(nbrs, u, v))
        denom = math.sqrt(deg[u] * deg[v])
        H[u][v]["cosine"] = intersection / denom if denom > 0 else 0.0
    return H


@not_implemented_for("multigraph")
@_dispatchable
def hub_promoted_index(
    G: nx.Graph, sides: str | Collection[Hashable] | None = None
) -> nx.Graph:
    r"""Score each edge by the Hub Promoted Index of its endpoint neighborhoods.

    For each edge (u, v):

    .. math::

        \mathrm{HPI}_{uv} = \frac{|N(u) \cap N(v)|}{\min(k_u,\, k_v)}

    The score is stored as the ``"hpi"`` edge attribute.

    Parameters
    ----------
    G : networkx.Graph or networkx.DiGraph
        Input graph.
    sides : string, collection of nodes, or None, optional (default=None)
        For an undirected graph of two kinds of nodes with edges only between
        the kinds, such as people and events: the node attribute that tells
        them apart (``"bipartite"`` by NetworkX's convention), or the nodes of
        one kind.  The score then compares nodes of the same kind; see the
        Notes of :func:`jaccard_backbone`.

    Returns
    -------
    H : graph
        Copy of *G* with the ``"hpi"`` edge attribute added.

    Raises
    ------
    NetworkXError
        If *sides* is given and *G* is directed, a node has no attribute of
        that name, or an edge joins two nodes of the same kind.
    NetworkXNotImplemented
        If *G* is a multigraph.
    ValueError
        If *sides* names an attribute with more than two values, or has a node
        that is not in *G*.

    Warns
    -----
    UserWarning
        If the nodes of *G* are marked as two kinds (``"bipartite"``), with edges
        only between the kinds, and *sides* is ``None``: every edge then gets
        the same score.

    See Also
    --------
    hub_depressed_index : Divide by the larger degree instead.
    jaccard_backbone : Divide by the number of all neighbors.

    References
    ----------
    .. [1] Ravasz, E., Somera, A. L., Mongru, D. A., Oltvai, Z. N. &
       Barabasi, A.-L. (2002). Hierarchical organization of modularity
       in metabolic networks. *Science*, 297(5586), 1551-1555.

    Examples
    --------
    >>> import networkx as nx
    >>> from nx_backbone import fraction_filter, hub_promoted_index
    >>> G = nx.les_miserables_graph()
    >>> H = hub_promoted_index(G)
    >>> backbone = fraction_filter(H, "hpi", 0.3, ascending=False)
    >>> backbone.number_of_edges() <= H.number_of_edges()
    True
    """
    if sides is not None:
        return _score_two_kinds(
            G, sides, "hub_promoted_index", "hpi", _per_smaller_degree
        )
    _warn_no_shared_neighbors(G, "hub_promoted_index")
    H = G.copy()
    nbrs = _neighbor_sets(G)
    deg = _degrees(nbrs)
    for u, v in H.edges():
        intersection = len(_common(nbrs, u, v))
        denom = min(deg[u], deg[v])
        H[u][v]["hpi"] = intersection / denom if denom > 0 else 0.0
    return H


@not_implemented_for("multigraph")
@_dispatchable
def hub_depressed_index(
    G: nx.Graph, sides: str | Collection[Hashable] | None = None
) -> nx.Graph:
    r"""Score each edge by the Hub Depressed Index of its endpoint neighborhoods.

    For each edge (u, v):

    .. math::

        \mathrm{HDI}_{uv} = \frac{|N(u) \cap N(v)|}{\max(k_u,\, k_v)}

    The score is stored as the ``"hdi"`` edge attribute.

    Parameters
    ----------
    G : networkx.Graph or networkx.DiGraph
        Input graph.
    sides : string, collection of nodes, or None, optional (default=None)
        For an undirected graph of two kinds of nodes with edges only between
        the kinds, such as people and events: the node attribute that tells
        them apart (``"bipartite"`` by NetworkX's convention), or the nodes of
        one kind.  The score then compares nodes of the same kind; see the
        Notes of :func:`jaccard_backbone`.

    Returns
    -------
    H : graph
        Copy of *G* with the ``"hdi"`` edge attribute added.

    Raises
    ------
    NetworkXError
        If *sides* is given and *G* is directed, a node has no attribute of
        that name, or an edge joins two nodes of the same kind.
    NetworkXNotImplemented
        If *G* is a multigraph.
    ValueError
        If *sides* names an attribute with more than two values, or has a node
        that is not in *G*.

    Warns
    -----
    UserWarning
        If the nodes of *G* are marked as two kinds (``"bipartite"``), with edges
        only between the kinds, and *sides* is ``None``: every edge then gets
        the same score.

    See Also
    --------
    hub_promoted_index : Divide by the smaller degree instead.
    jaccard_backbone : Divide by the number of all neighbors.

    References
    ----------
    .. [1] Ravasz, E., Somera, A. L., Mongru, D. A., Oltvai, Z. N. &
       Barabasi, A.-L. (2002). Hierarchical organization of modularity
       in metabolic networks. *Science*, 297(5586), 1551-1555.

    Examples
    --------
    >>> import networkx as nx
    >>> from nx_backbone import fraction_filter, hub_depressed_index
    >>> G = nx.les_miserables_graph()
    >>> H = hub_depressed_index(G)
    >>> backbone = fraction_filter(H, "hdi", 0.3, ascending=False)
    >>> backbone.number_of_edges() <= H.number_of_edges()
    True
    """
    if sides is not None:
        return _score_two_kinds(
            G, sides, "hub_depressed_index", "hdi", _per_larger_degree
        )
    _warn_no_shared_neighbors(G, "hub_depressed_index")
    H = G.copy()
    nbrs = _neighbor_sets(G)
    deg = _degrees(nbrs)
    for u, v in H.edges():
        intersection = len(_common(nbrs, u, v))
        denom = max(deg[u], deg[v])
        H[u][v]["hdi"] = intersection / denom if denom > 0 else 0.0
    return H


@not_implemented_for("multigraph")
@_dispatchable
def lhn_local_index(
    G: nx.Graph, sides: str | Collection[Hashable] | None = None
) -> nx.Graph:
    r"""Score each edge by the Leicht-Holme-Newman local similarity index.

    For each edge (u, v):

    .. math::

        \mathrm{LHN}_{uv} = \frac{|N(u) \cap N(v)|}{k_u \cdot k_v}

    The score is stored as the ``"lhn_local"`` edge attribute.

    Parameters
    ----------
    G : networkx.Graph or networkx.DiGraph
        Input graph.
    sides : string, collection of nodes, or None, optional (default=None)
        For an undirected graph of two kinds of nodes with edges only between
        the kinds, such as people and events: the node attribute that tells
        them apart (``"bipartite"`` by NetworkX's convention), or the nodes of
        one kind.  The score then compares nodes of the same kind; see the
        Notes of :func:`jaccard_backbone`.

    Returns
    -------
    H : graph
        Copy of *G* with the ``"lhn_local"`` edge attribute added.

    Raises
    ------
    NetworkXError
        If *sides* is given and *G* is directed, a node has no attribute of
        that name, or an edge joins two nodes of the same kind.
    NetworkXNotImplemented
        If *G* is a multigraph.
    ValueError
        If *sides* names an attribute with more than two values, or has a node
        that is not in *G*.

    Warns
    -----
    UserWarning
        If the nodes of *G* are marked as two kinds (``"bipartite"``), with edges
        only between the kinds, and *sides* is ``None``: every edge then gets
        the same score.

    See Also
    --------
    cosine_backbone : Divide by the square root of the same product.

    References
    ----------
    .. [1] Leicht, E. A., Holme, P. & Newman, M. E. J. (2006). Vertex
       similarity in networks. *Physical Review E*, 73(2), 026120.

    Examples
    --------
    >>> import networkx as nx
    >>> from nx_backbone import fraction_filter, lhn_local_index
    >>> G = nx.les_miserables_graph()
    >>> H = lhn_local_index(G)
    >>> backbone = fraction_filter(H, "lhn_local", 0.3, ascending=False)
    >>> backbone.number_of_edges() <= H.number_of_edges()
    True
    """
    if sides is not None:
        return _score_two_kinds(
            G,
            sides,
            "lhn_local_index",
            "lhn_local",
            lambda common, k_u, k_v: common / (k_u * k_v),
        )
    _warn_no_shared_neighbors(G, "lhn_local_index")
    H = G.copy()
    nbrs = _neighbor_sets(G)
    deg = _degrees(nbrs)
    for u, v in H.edges():
        intersection = len(_common(nbrs, u, v))
        denom = deg[u] * deg[v]
        H[u][v]["lhn_local"] = intersection / denom if denom > 0 else 0.0
    return H


@not_implemented_for("multigraph")
@_dispatchable
def preferential_attachment_score(G: nx.Graph) -> nx.Graph:
    r"""Score each edge by the preferential attachment index.

    For each edge (u, v):

    .. math::

        \mathrm{PA}_{uv} = k_u \cdot k_v

    The score is stored as the ``"pa"`` edge attribute.

    Parameters
    ----------
    G : networkx.Graph or networkx.DiGraph
        Input graph.

    Returns
    -------
    H : graph
        Copy of *G* with the ``"pa"`` edge attribute added.

    Raises
    ------
    NetworkXNotImplemented
        If *G* is a multigraph.

    See Also
    --------
    lhn_local_index : Shared neighbors relative to this product.

    References
    ----------
    .. [1] Barabasi, A.-L. & Albert, R. (1999). Emergence of scaling in
       random networks. *Science*, 286(5439), 509-512.

    Examples
    --------
    >>> import networkx as nx
    >>> from nx_backbone import fraction_filter, preferential_attachment_score
    >>> G = nx.les_miserables_graph()
    >>> H = preferential_attachment_score(G)
    >>> backbone = fraction_filter(H, "pa", 0.3, ascending=False)
    >>> backbone.number_of_edges() <= H.number_of_edges()
    True
    """
    H = G.copy()
    deg = _degrees(_neighbor_sets(G))
    for u, v in H.edges():
        H[u][v]["pa"] = deg[u] * deg[v] if u != v else 0
    return H


@not_implemented_for("multigraph")
@_dispatchable
def adamic_adar_index(
    G: nx.Graph, sides: str | Collection[Hashable] | None = None
) -> nx.Graph:
    r"""Score each edge by the Adamic-Adar index.

    For each edge (u, v):

    .. math::

        \mathrm{AA}_{uv} = \sum_{z \,\in\, N(u) \cap N(v)}
                           \frac{1}{\log k_z}

    The score is stored as the ``"adamic_adar"`` edge attribute.

    Parameters
    ----------
    G : networkx.Graph or networkx.DiGraph
        Input graph.
    sides : string, collection of nodes, or None, optional (default=None)
        For an undirected graph of two kinds of nodes with edges only between
        the kinds, such as people and events: the node attribute that tells
        them apart (``"bipartite"`` by NetworkX's convention), or the nodes of
        one kind.  The score then compares nodes of the same kind; see the
        Notes of :func:`jaccard_backbone`.

    Returns
    -------
    H : graph
        Copy of *G* with the ``"adamic_adar"`` edge attribute added.

    Raises
    ------
    NetworkXError
        If *sides* is given and *G* is directed, a node has no attribute of
        that name, or an edge joins two nodes of the same kind.
    NetworkXNotImplemented
        If *G* is a multigraph.
    ValueError
        If *sides* names an attribute with more than two values, or has a node
        that is not in *G*.

    Warns
    -----
    UserWarning
        If the nodes of *G* are marked as two kinds (``"bipartite"``), with edges
        only between the kinds, and *sides* is ``None``: every edge then gets
        the same score.

    See Also
    --------
    resource_allocation_index : Discount common hubs more strongly.
    neighborhood_overlap : Count every shared neighbor equally.

    References
    ----------
    .. [1] Adamic, L. A. & Adar, E. (2003). Friends and neighbors on the
       Web. *Social Networks*, 25(3), 211-230.

    Examples
    --------
    >>> import networkx as nx
    >>> from nx_backbone import adamic_adar_index, fraction_filter
    >>> G = nx.les_miserables_graph()
    >>> H = adamic_adar_index(G)
    >>> backbone = fraction_filter(H, "adamic_adar", 0.3, ascending=False)
    >>> backbone.number_of_edges() <= H.number_of_edges()
    True
    """
    if sides is not None:
        return _score_two_kinds(
            G,
            sides,
            "adamic_adar_index",
            "adamic_adar",
            lambda common, k_u, k_v: common,
            rare=lambda k: 1 / math.log(k),
        )
    _warn_no_shared_neighbors(G, "adamic_adar_index")
    H = G.copy()
    nbrs = _neighbor_sets(G)
    deg = _degrees(nbrs)
    for u, v in H.edges():
        common = _common(nbrs, u, v)
        score = sum(1.0 / math.log(deg[z]) for z in common if deg[z] > 1)
        H[u][v]["adamic_adar"] = score
    return H


@not_implemented_for("multigraph")
@_dispatchable
def resource_allocation_index(
    G: nx.Graph, sides: str | Collection[Hashable] | None = None
) -> nx.Graph:
    r"""Score each edge by the resource-allocation index.

    For each edge (u, v):

    .. math::

        \mathrm{RA}_{uv} = \sum_{z \,\in\, N(u) \cap N(v)}
                           \frac{1}{k_z}

    The score is stored as the ``"resource_allocation"`` edge attribute.

    Parameters
    ----------
    G : networkx.Graph or networkx.DiGraph
        Input graph.
    sides : string, collection of nodes, or None, optional (default=None)
        For an undirected graph of two kinds of nodes with edges only between
        the kinds, such as people and events: the node attribute that tells
        them apart (``"bipartite"`` by NetworkX's convention), or the nodes of
        one kind.  The score then compares nodes of the same kind; see the
        Notes of :func:`jaccard_backbone`.

    Returns
    -------
    H : graph
        Copy of *G* with the ``"resource_allocation"`` edge attribute
        added.

    Raises
    ------
    NetworkXError
        If *sides* is given and *G* is directed, a node has no attribute of
        that name, or an edge joins two nodes of the same kind.
    NetworkXNotImplemented
        If *G* is a multigraph.
    ValueError
        If *sides* names an attribute with more than two values, or has a node
        that is not in *G*.

    Warns
    -----
    UserWarning
        If the nodes of *G* are marked as two kinds (``"bipartite"``), with edges
        only between the kinds, and *sides* is ``None``: every edge then gets
        the same score.

    See Also
    --------
    adamic_adar_index : Discount common hubs less strongly.
    neighborhood_overlap : Count every shared neighbor equally.

    References
    ----------
    .. [1] Zhou, T., Lu, L. & Zhang, Y.-C. (2009). Predicting missing links
       via local information. *European Physical Journal B*, 71(4),
       623-630.

    Examples
    --------
    >>> import networkx as nx
    >>> from nx_backbone import fraction_filter, resource_allocation_index
    >>> G = nx.les_miserables_graph()
    >>> H = resource_allocation_index(G)
    >>> backbone = fraction_filter(H, "resource_allocation", 0.3, ascending=False)
    >>> backbone.number_of_edges() <= H.number_of_edges()
    True
    """
    if sides is not None:
        return _score_two_kinds(
            G,
            sides,
            "resource_allocation_index",
            "resource_allocation",
            lambda common, k_u, k_v: common,
            rare=lambda k: 1 / k,
        )
    _warn_no_shared_neighbors(G, "resource_allocation_index")
    H = G.copy()
    nbrs = _neighbor_sets(G)
    deg = _degrees(nbrs)
    for u, v in H.edges():
        common = _common(nbrs, u, v)
        score = sum(1.0 / deg[z] for z in common if deg[z] > 0)
        H[u][v]["resource_allocation"] = score
    return H


# =====================================================================
# Quasi-local methods
# =====================================================================


@not_implemented_for("multigraph")
@_dispatchable
def graph_distance_proximity(G: nx.Graph, all_pairs: bool = False) -> nx.Graph:
    r"""Score node pairs by reciprocal shortest-path distance.

    The ``"dist"`` attribute holds the *proximity* :math:`1 / d(u, v)`,
    where :math:`d(u, v)` is the unweighted (hop-count) shortest-path
    distance from *u* to *v*, and 0 when *v* is unreachable from *u*.
    Despite its name it is not the distance itself.

    By default, scores are computed for existing edges only.  With
    ``all_pairs=True``, scores are computed for every node pair
    (all unordered pairs in undirected graphs; all ordered pairs in directed
    graphs, excluding self-pairs).

    Parameters
    ----------
    G : networkx.Graph or networkx.DiGraph
        Input graph.  Edge weights are ignored.
    all_pairs : bool, optional (default=False)
        If ``False``, annotate only existing edges in a copy of *G*.
        If ``True``, return a graph containing all node pairs as edges and
        annotate each with ``"dist"``.

    Returns
    -------
    H : graph
        Graph with the ``"dist"`` edge attribute (reciprocal distance)
        added.

    Raises
    ------
    NetworkXNotImplemented
        If *G* is a multigraph.

    See Also
    --------
    local_path_index : Count short paths instead of measuring the shortest.

    Notes
    -----
    Graph distance is a link-prediction score for *unconnected* pairs [1]_.
    Every existing edge has distance 1, so with ``all_pairs=False`` every
    edge (other than a self-loop, which gets 0) receives ``"dist" == 1.0``,
    without a search,
    and the score cannot discriminate between edges; filtering on it then
    keeps an arbitrary subset.  The method is only informative with
    ``all_pairs=True``.  Distances are not recomputed with the edge
    removed, because that is not the score defined in [1]_.

    References
    ----------
    .. [1] Liben-Nowell, D. & Kleinberg, J. (2007). The link-prediction
       problem for social networks. *JASIST*, 58(7), 1019-1031.

    Examples
    --------
    >>> import networkx as nx
    >>> from nx_backbone import graph_distance_proximity
    >>> G = nx.path_graph(4)
    >>> H = graph_distance_proximity(G)
    >>> {e: H.edges[e]["dist"] for e in H.edges()}
    {(0, 1): 1.0, (1, 2): 1.0, (2, 3): 1.0}
    >>> H_all = graph_distance_proximity(G, all_pairs=True)
    >>> H_all[0][3]["dist"]  # 1 / 3
    0.3333333333333333
    """
    if not all_pairs:
        H = G.copy()
        for u, v, data in H.edges(data=True):
            data["dist"] = 0.0 if u == v else 1.0
        return H

    H = G.__class__()
    H.graph.update(G.graph)
    H.add_nodes_from(G.nodes(data=True))
    nodes = list(G.nodes())

    for i, u in enumerate(nodes):
        dist = nx.single_source_shortest_path_length(G, u)
        for v in nodes if G.is_directed() else nodes[i + 1 :]:
            if u != v:
                H.add_edge(u, v)
                if G.has_edge(u, v):
                    H[u][v].update(G[u][v])
                H[u][v]["dist"] = 1.0 / dist[v] if v in dist else 0.0

    return H


@not_implemented_for("multigraph")
@_dispatchable(edge_attrs="weight")
def local_path_index(
    G: nx.Graph, epsilon: float = 0.01, weight: str | None = None
) -> nx.Graph:
    r"""Score each edge by the local path index.

    For each edge (u, v):

    .. math::

        \mathrm{LP}_{uv} = (A^2)_{uv} + \varepsilon \, (A^3)_{uv}

    where *A* is the adjacency matrix (without self-loops).  The score is
    stored as the ``"lp"`` edge attribute.

    Parameters
    ----------
    G : networkx.Graph or networkx.DiGraph
        Input graph.  For directed graphs, :math:`(A^k)_{uv}` counts the
        directed walks of length *k* from *u* to *v*.
    epsilon : float, optional (default=0.01)
        Weight for third-order paths.
    weight : string or None, optional (default=None)
        Edge attribute used as the entries of *A*.  ``None`` (the default)
        uses the unweighted 0/1 adjacency matrix, like the other proximity
        indices; pass e.g. ``"weight"`` for a weighted variant.

    Returns
    -------
    H : graph
        Copy of *G* with the ``"lp"`` edge attribute added.

    Raises
    ------
    NetworkXNotImplemented
        If *G* is a multigraph.

    See Also
    --------
    neighborhood_overlap : Paths of length two only.
    link_reliability : A score that uses the whole network.

    References
    ----------
    .. [1] Lu, L., Jin, C.-H. & Zhou, T. (2009). Similarity index based on
       local paths for link prediction of complex networks. *Physical
       Review E*, 80(4), 046122.

    Examples
    --------
    >>> import networkx as nx
    >>> from nx_backbone import fraction_filter, local_path_index
    >>> G = nx.les_miserables_graph()
    >>> H = local_path_index(G)
    >>> backbone = fraction_filter(H, "lp", 0.3, ascending=False)
    >>> backbone.number_of_edges() <= H.number_of_edges()
    True
    """
    import numpy as np

    H = G.copy()
    if not H.number_of_edges():
        return H
    nodelist = list(G.nodes())
    G_noloops = G
    if nx.number_of_selfloops(G):
        G_noloops = G.copy()
        G_noloops.remove_edges_from(list(nx.selfloop_edges(G)))
    # float: products of integer weights can overflow int64.
    A = nx.to_scipy_sparse_array(
        G_noloops, nodelist=nodelist, weight=weight, dtype=np.dtype(float), format="csr"
    )
    A2 = A @ A
    S = (A2 + epsilon * (A2 @ A)).tocsr()
    node_idx = {node: i for i, node in enumerate(nodelist)}
    edges = list(H.edges())
    rows = np.fromiter((node_idx[u] for u, _ in edges), dtype=np.intp, count=len(edges))
    cols = np.fromiter((node_idx[v] for _, v in edges), dtype=np.intp, count=len(edges))
    values = np.asarray(S[rows, cols]).ravel()
    for (u, v), val in zip(edges, values):
        H[u][v]["lp"] = float(val) if u != v else 0.0
    return H


@not_implemented_for("directed")
@not_implemented_for("multigraph")
@_dispatchable(edge_attrs="weight")
def ricci_curvature_backbone(
    G: nx.Graph, weight: str | None = None, idleness: float = 0.0
) -> nx.Graph:
    r"""Score each edge by its Ollivier-Ricci curvature.

    Spread one unit of mass over the neighbors of *u*, and one over the
    neighbors of *v*.  The curvature of the edge compares the cost of moving the
    first distribution onto the second with the distance between *u* and *v*
    [1]_, [2]_:

    .. math::

        \kappa_{uv} = 1 - \frac{W(m_u, m_v)}{d(u, v)},

    where *W* is the optimal transport (Wasserstein) distance and *d* counts
    hops, so that :math:`d(u, v) = 1`.  Inside a densely linked group the
    neighbors are shared or adjacent, little has to be moved, and the curvature
    is high.  On a bridge between groups all the mass has to cross the bridge,
    and the curvature is negative.  The score is stored as the
    ``"ricci_curvature"`` edge attribute.

    Parameters
    ----------
    G : networkx.Graph
        An undirected graph.
    weight : string or None, optional (default=None)
        Edge attribute that sets the **mass**: a neighbor's share of the mass is
        its share of the node's total weight.  ``None`` gives every neighbor the
        same share.  Distances are hops in both cases (see Notes).  Weights must
        be positive.
    idleness : float, optional (default=0.0)
        Share of the mass that stays at the node itself, at least 0 and less
        than 1.  It is written :math:`\alpha` in [2]_ and has nothing to do with
        a significance level.

    Returns
    -------
    H : graph
        Copy of *G* with the ``"ricci_curvature"`` edge attribute added, a
        number between -2 and 1.  Keep the highest scores for the edges inside
        groups, or the lowest for the bridges.  Self-loops score 1.

    Raises
    ------
    ValueError
        If *idleness* is not in [0, 1).
    NetworkXError
        If *weight* is given and an edge has no such attribute or a weight that
        is not positive and finite.
    NetworkXNotImplemented
        If *G* is directed or a multigraph.

    See Also
    --------
    jaccard_backbone : Counts shared neighbors only, much faster.
    edge_betweenness_filter : Scores bridges by the shortest paths they carry.

    Notes
    -----
    **Compared with the other scores.**  The other neighborhood scores count
    only *shared* neighbors.  Curvature also uses neighbors that are adjacent to
    each other, which helps most in sparse networks, where few edges are in
    triangles.  The
    table gives the chance that an edge inside a group outscores an edge between
    groups (AUC; 0.5 is guessing), without weights.  "Best" is the best of this
    module's other scores *for that network*; which one it is differs.
    "Betweenness" ranks low edge betweenness first:

    ===================================  =====  =======  =====  ===========
    Network                              Ricci  Jaccard  Best   Betweenness
    ===================================  =====  =======  =====  ===========
    4 groups of 20, mean degree 9        0.91   0.83     0.83   0.90
    4 groups of 20, mean degree 6        0.80   0.66     0.66   0.77
    4 groups of 20, mean degree 21       0.93   0.92     0.94   0.94
    10 groups of 20, mean degree 9       0.96   0.86     0.86   0.92
    3 groups of 50, mean degree 11       0.83   0.70     0.70   0.85
    2 groups of 100, mean degree 12      0.88   0.69     0.71   0.93
    Groups of 5, 15 and 60               0.98   0.93     0.95   0.99
    Hubs, 4 groups, mean degree 8        0.85   0.71     0.76   0.72
    Hubs, 8 groups, mean degree 5        0.84   0.70     0.72   0.72
    LFR benchmark, mixing 0.3            0.91   0.86     0.86   0.78
    LFR benchmark, mixing 0.5            0.64   0.68     0.69   0.52
    Karate club                          0.78   0.79     0.83   0.72
    American college football            0.96   0.95     0.96   0.93
    Books about US politics              0.63   0.58     0.68   0.74
    Political blogs (1,500 edges)        0.86   0.74     0.80   0.76
    Cora citations                       0.67   0.63     0.63   0.64
    High-school Facebook friends         0.56   0.57     0.64   0.57
    ===================================  =====  =======  =====  ===========

    The rows above the karate club are means over 20 simulated networks, with
    standard errors up to 0.013.  For the blogs, a random sample of edges is
    scored; for them and Cora, the betweenness is estimated.  Curvature is not always the best score.  It
    gains most on sparse networks and on networks with hubs.  It gains little
    where triangles are plentiful, and it lost to Jaccard on all 20 LFR networks
    in which half of each node's edges leave its group.  Try
    :func:`jaccard_backbone` first on a large network, and the betweenness if
    the groups are few and large.

    **Weights set the mass, not the distance.**  Ni et al. [2]_ also let the
    weights set the edge lengths.  Taking a strong tie as a short edge
    (:math:`1/w`) made the score worse than ignoring the weights, or even
    inverted it, because the curvature divides by the length of the edge itself.
    With 4 groups of 20 nodes, mean degree 9 and weights twice as large inside the
    groups, the AUC was 0.31 for lengths :math:`1/w` and equal mass, 0.91 without
    weights, and 0.98 with the weights as mass (0.87 for the weight alone).  On the
    karate club, the weights as mass raised it from 0.78 to 0.83.  Weights that
    say nothing about the groups cost a little (0.91 to 0.87).  If only the
    weights tell the groups apart and the links do not, the weight itself is the
    better score (0.88 against 0.65).

    **Idleness.**  0 is the setting of the theorem in [2]_, whose experiments
    mostly use 1/2.  The mean AUC over the simulated networks of the table was
    0.86 with the first and 0.87 with the second.

    **Ricci flow is not included.**  It repeats the calculation with edge lengths
    updated by the curvature [2]_.  Three rounds changed the AUC by -0.01 to 0.03
    on four of the networks above.  The lengths are then no longer whole numbers,
    which the solver here depends on.

    **Cost.**  One optimal transport problem per edge.  Nodes at both ends of an
    edge are at most 3 hops apart, so the costs are 0, 1, 2 or 3, and each
    problem is solved exactly with a few maximum-flow calculations (primal-dual
    method, :func:`scipy.sparse.csgraph.maximum_flow`).  It took up to 4 ms
    per edge on the networks tried, 40 seconds for 10,000 edges.  Hubs cost
    little: 18,000 edges with three hubs, each linked to half of 4,000 nodes, took
    73 seconds.  Scores are exact up to round-off if there are no weights or
    the weights are whole numbers; other weights, and very large ones, are first
    rounded, which changed scores by less than 1e-8 in the tests.  SciPy is
    required.

    References
    ----------
    .. [1] Ollivier, Y. (2009). Ricci curvature of Markov chains on metric
       spaces. *Journal of Functional Analysis*, 256(3), 810-864.
       https://doi.org/10.1016/j.jfa.2008.11.001
    .. [2] Ni, C.-C., Lin, Y.-Y., Luo, F., & Gao, J. (2019). Community detection
       on networks with Ricci flow. *Scientific Reports*, 9, 9984.
       https://doi.org/10.1038/s41598-019-46380-9

    Examples
    --------
    Two groups of four nodes joined by one edge:

    >>> import networkx as nx
    >>> from nx_backbone import ricci_curvature_backbone, threshold_filter
    >>> G = nx.barbell_graph(4, 0)
    >>> H = ricci_curvature_backbone(G)
    >>> round(H[0][1]["ricci_curvature"], 3), round(H[3][4]["ricci_curvature"], 3)
    (0.667, -1.0)

    The edges inside the groups, and the bridges:

    >>> threshold_filter(H, "ricci_curvature", 0, mode="above").number_of_edges()
    12
    >>> list(threshold_filter(H, "ricci_curvature", 0, mode="below").edges())
    [(3, 4)]
    """
    if not 0 <= idleness < 1:
        raise ValueError(f"idleness must be at least 0 and less than 1, got {idleness}")
    if weight is not None:
        _check_weights(G, weight, "ricci_curvature_backbone")
        for u, v, data in G.edges(data=True):
            if (w := data[weight]) <= 0:
                raise nx.NetworkXError(
                    f"ricci_curvature_backbone: edge ({u!r}, {v!r}) has weight {w!r}; "
                    "weights must be strictly positive (they are shares of the mass)"
                )
    H = G.copy()
    scores = _ollivier_ricci(G, weight, idleness)
    for u, v, data in H.edges(data=True):
        # Nothing has to move between a node and itself.
        data["ricci_curvature"] = scores[frozenset((u, v))] if u != v else 1.0
    return H


#: Total mass of a transport problem that is rounded; it must fit in an int32.
_MASS = 2**30


def _ollivier_ricci(G, weight, idleness):
    """``{frozenset((u, v)): curvature}`` without self-loops."""
    index = {v: i for i, v in enumerate(G)}
    edges = [(u, v) for u, v in G.edges() if u != v]
    if not edges:
        return {}

    import numpy as np
    from scipy import sparse

    n = len(index)
    neighbors, weights, strength = [], [], []
    for u, nbrs in G.adj.items():
        items = [
            (index[v], 1 if weight is None else python_number(d[weight]))
            for v, d in nbrs.items()
            if v != u
        ]
        neighbors.append(np.array([j for j, _ in items], dtype=np.intp))
        weights.append([w for _, w in items])
        strength.append(sum(weights[-1]))
    # A plain fraction such as 0.5 or 0.1 leaves whole numbers whole.
    idle = Fraction(idleness).limit_denominator(1000)
    whole = float(idle) == idleness and all(
        float(w).is_integer() for ws in weights for w in ws
    )
    if whole:
        weights = [[int(w) for w in ws] for ws in weights]
        strength = [int(s) for s in strength]

    degree = [len(p) for p in neighbors]
    A = sparse.csr_array(
        (
            np.ones(sum(degree), dtype=np.int32),
            (np.repeat(np.arange(n), degree), np.concatenate(neighbors)),
        ),
        shape=(n, n),
    )
    # Group the edges by the endpoint with the smaller degree, which has at most
    # about sqrt(2 m) neighbors, so that the rows of distances stay few.
    ends: dict = {}
    for u, v in edges:
        i, j = index[u], index[v]
        if (degree[j], j) < (degree[i], i):
            i, j = j, i
        ends.setdefault(i, []).append((j, frozenset((u, v))))

    def masses(i, j):
        """Mass at the neighbors of i, then at i, as integers with a fixed sum."""
        if whole:
            common = math.lcm(strength[i], strength[j])
            total = common * idle.denominator
            if total < 2**31:
                unit = common // strength[i]
                move = (idle.denominator - idle.numerator) * unit
                return [w * move for w in weights[i]] + [idle.numerator * common]
        share = _MASS * (1 - idleness) / strength[i]
        mass = [round(w * share) for w in weights[i]] + [round(_MASS * idleness)]
        mass[mass.index(max(mass))] += _MASS - sum(mass)
        return mass

    scores = {}
    for i, others in ends.items():
        rows = np.append(neighbors[i], i)
        near = A[rows]
        distance = np.where(near.toarray() > 0, 1, 3).astype(np.int8)
        distance[((near @ A).toarray() > 0) & (distance == 3)] = 2
        distance[np.arange(len(rows)), rows] = 0
        for j, edge in others:
            columns = np.append(neighbors[j], j)
            a = np.array(masses(i, j))
            b = np.array(masses(j, i))
            total = int(a.sum())
            # The distance obeys the triangle inequality, so mass that both
            # distributions have at a node can stay there.
            _, x, y = np.intersect1d(
                rows, columns, assume_unique=True, return_indices=True
            )
            shared = np.minimum(a[x], b[y])
            a[x] -= shared
            b[y] -= shared
            p, q = np.flatnonzero(a), np.flatnonzero(b)
            cost = 0
            if len(p):
                cost = _transport_cost(
                    a[p], b[q], distance[p][:, columns[q]].astype(np.int64)
                )
            scores[edge] = (total - cost) / total
    return scores


def _transport_cost(supply, demand, cost):
    """Smallest cost of moving integer *supply* to integer *demand*.

    Primal-dual method: *price* is the reduced cost of each cell for the current
    dual solution.  A maximum flow over the cells with price 0 either moves
    everything, and is then optimal, or leaves a cheapest detour, whose length
    updates the dual.  Each round raises the length of that detour by at least
    one, so with costs of 0 to 3 a few rounds are enough.
    """
    import numpy as np
    from scipy.sparse import csr_array
    from scipy.sparse.csgraph import maximum_flow

    m, n = cost.shape
    if m == 1:
        return int(cost[0] @ demand)
    if n == 1:
        return int(supply @ cost[:, 0])
    total = int(supply.sum())
    u = cost.min(axis=1)
    price = cost - u[:, None]
    v = price.min(axis=0)
    price -= v
    source, sink = m + n, m + n + 1
    far = 1 << 20
    while True:
        i, j = np.nonzero(price == 0)
        network = csr_array(
            (
                np.concatenate(
                    [supply, np.minimum(supply[i], demand[j]), demand]
                ).astype(np.int32),
                (
                    np.concatenate([np.full(m, source), i, m + np.arange(n)]),
                    np.concatenate([np.arange(m), m + j, np.full(n, sink)]),
                ),
            ),
            shape=(m + n + 2, m + n + 2),
        )
        result = maximum_flow(network, source, sink)
        if result.flow_value == total:
            return int(u @ supply + v @ demand)
        flow = result.flow[:m, m : m + n].toarray()
        # Distances, in prices, from the rows with supply left; a cell with flow
        # can also be crossed backward, at price 0.
        to_row = np.where(supply > flow.sum(axis=1), 0, far)
        to_column = np.full(n, far)
        while True:
            column = np.minimum(to_column, (to_row[:, None] + price).min(axis=0))
            row = np.minimum(to_row, np.where(flow > 0, column, far).min(axis=1))
            if (column == to_column).all() and (row == to_row).all():
                break
            to_row, to_column = row, column
        detour = to_column[demand > flow.sum(axis=0)].min()
        raise_row = detour - np.minimum(to_row, detour)
        lower_column = detour - np.minimum(to_column, detour)
        u = u + raise_row
        v = v - lower_column
        price = price - raise_row[:, None] + lower_column


# =====================================================================
# Model-based methods
# =====================================================================


@not_implemented_for("directed")
@not_implemented_for("multigraph")
@py_random_state("seed")
@_dispatchable
def link_reliability(
    G: nx.Graph,
    samples: int = 50,
    burn_in: int = 50,
    chains: int = 4,
    seed: Seed = None,
) -> nx.Graph:
    r"""Score each edge by its reliability under stochastic block models.

    A stochastic block model puts the nodes into groups and links two nodes
    with a probability that depends only on their groups.  The *reliability*
    of a link is the probability that such a model gives it, averaged over
    every partition *P* of the nodes into groups, each weighted by how well it
    explains the whole network (Guimera & Sales-Pardo, 2009 [1]_, eqs. 3
    and 4):

    .. math::

        R_{uv} = \frac{1}{Z} \sum_P
        \frac{l_{\sigma_u \sigma_v} + 1}{r_{\sigma_u \sigma_v} + 2}\, e^{-H(P)},
        \qquad
        H(P) = \sum_{\alpha \le \beta} \left[ \ln (r_{\alpha\beta} + 1)
        + \ln \binom{r_{\alpha\beta}}{l_{\alpha\beta}} \right]

    where :math:`\sigma_u` is the group of *u*, :math:`l_{\alpha\beta}` the
    number of links between groups :math:`\alpha` and :math:`\beta`,
    :math:`r_{\alpha\beta}` the number of node pairs between them, and *Z*
    normalizes the weights.  Edges with a low reliability join nodes that are
    otherwise rarely linked to each other's groups: they are candidates for
    false or accidental links.

    The sum over partitions is estimated by sampling, so scores vary with
    *seed* (see Notes).

    Parameters
    ----------
    G : graph
        An undirected NetworkX graph.  Edge weights are ignored.
    samples : int, optional (default=50)
        Number of partitions drawn by each chain, at least 1.  Between two of
        them every node is moved once.
    burn_in : int, optional (default=50)
        Number of sweeps over the nodes that each chain makes, and discards,
        before its first sample.
    chains : int, optional (default=4)
        Number of independent chains, each from a random partition, whose
        samples are averaged; at least 1.
    seed : integer, random_state, or None (default)
        Random state for the random partitions: an integer, a
        :class:`random.Random`, or a NumPy ``RandomState`` or ``Generator``.
        See :ref:`Randomness<networkx:randomness>`.

    Returns
    -------
    H : graph
        A copy of *G* with the float ``"link_reliability"`` on every edge, in
        [0, 1]; higher means better explained.  To drop the least reliable
        tenth of the edges, use
        ``fraction_filter(H, "link_reliability", 0.9, ascending=False)``.

    Raises
    ------
    ValueError
        If *samples* or *chains* is less than 1, or *burn_in* is negative.
    NetworkXNotImplemented
        If *G* is directed or a multigraph.  Collapse parallel edges first
        with :func:`~nx_backbone.multigraph_to_weighted`.

    See Also
    --------
    jaccard_backbone : Similarity of the endpoints' neighborhoods; faster,
        and better when the structure is local (see Notes).

    Notes
    -----
    **What it removes.**  Low scores go to the links that the rest of the
    network does not lead one to expect.  Some of those are errors; others are
    the most interesting links, such as the only bridge between two groups.
    Do not use the score to find a backbone that must keep them.

    **Read the scores as a ranking.**  A link inside a group where one pair in
    five is linked has a reliability near 0.2, however real it is.  The
    numbers depend on the density of the network, and no fixed cutoff
    separates true links from false ones.

    **When it works.**  As in [1]_, links were added to a network at random,
    and each method was judged by the probability that a true link outranks an
    added one (AUC; 0.5 is guessing).  Mean AUC, with 10 repetitions per
    network (5 for the three with more than 120 nodes):

    ================================  ===========  =======  =====  ==========
    Networks                          reliability  Jaccard  RA     local path
    ================================  ===========  =======  =====  ==========
    15 simulated structures           0.92         0.83     0.82   0.83
    14 real, links added uniformly    0.88         0.81     0.82   0.82
    14 real, added in proportion to   0.82         0.76     0.75   0.71
    the endpoints' degrees
    ================================  ===========  =======  =====  ==========

    (RA is :func:`resource_allocation_index`.)  The gain is largest where
    linked nodes share few neighbors: two-mode networks (Davis Southern Women
    0.90 against 0.29 for Jaccard), roles, a core and a periphery, sparse
    groups.  Scores based on common neighbors do better when links are local,
    as in a grid that also links diagonal neighbors (0.88 against 0.97) or the
    map of the contiguous United States (0.86 against 0.94), because a block
    model describes such structure poorly.  They need triangles to work with: in
    a plain grid, which has none, they fail and the reliability does not (0.76
    against 0.43 for Jaccard).  Jaccard was better by more than 0.01 in 11 of the 43 cases, and
    worse in 27.

    **The edge being scored is part of the fit.**  This raises its score, by
    about a quarter on average in the 43 cases, but hardly changes the
    ranking: scoring every edge by models fitted without it changed no AUC by
    more than 0.02.  The number of groups is not a parameter, because it is
    averaged over as well.

    **Sampling.**  Each step takes one node out of its group and puts it into
    a group, possibly a new one, with the probability that :math:`e^{-H}`
    gives to each choice.  This has the same stationary distribution as
    accepting or rejecting random moves, the scheme of [1]_, and wastes no
    move.  Moving one node at a time rarely splits a group in two, so a chain
    can stay with two groups merged: for nine separate cliques of six nodes,
    the scores average about 0.7 with the default settings, whereas the
    partition into the nine cliques gives each edge 16/17.  Independent
    chains average over such accidents.  In the 43 cases, chains 40 times as
    long did not rank better: the mean AUC of each row of the table changed by
    less than 0.01, and that of a single network by at most 0.03.

    The scores of single edges are less certain.  Two seeds agreed on 86% of
    the lowest tenth of the edges on average (68% to 95%), and on 91% with
    four times the *samples* and *burn_in*.  Compare two seeds before acting
    on a single edge.  Structurally equivalent edges get slightly different
    scores for the same reason.

    **Conventions.**  Isolated nodes count: they belong to groups too.
    Self-loops are ignored and get 0.  Nodes are visited in an order that
    starts from the sorted string forms of their labels, so for a given *seed*
    the result does not depend on the order of nodes and edges, provided the
    labels have distinct string forms.

    **Cost.**  The time of a step grows with the square of the number of
    groups.  With the default settings, Les Misérables (77 nodes) took 2
    seconds, a network of 297 nodes and 2,148 edges 10 seconds, and simulated
    networks with groups of 50 took 40 seconds for 1,000 nodes and 100 seconds
    for 2,000.  A table of logarithms takes :math:`4 n^2` bytes: 100 MB for
    5,000 nodes.

    References
    ----------
    .. [1] Guimera, R., & Sales-Pardo, M. (2009). Missing and spurious
       interactions and the reconstruction of complex networks. *Proceedings
       of the National Academy of Sciences*, 106(52), 22073-22078.
       https://doi.org/10.1073/pnas.0908366106

    Examples
    --------
    Women and the events they attended.  A link between two women does not
    belong in this network, and is among the five least reliable of its 90
    links.  The two attended many of the same events, so Jaccard similarity
    ranks their link first:

    >>> import networkx as nx
    >>> from nx_backbone import jaccard_backbone, link_reliability
    >>> G = nx.davis_southern_women_graph()
    >>> false_link = ("Evelyn Jefferson", "Theresa Anderson")
    >>> G.add_edge(*false_link)
    >>> H = link_reliability(G, seed=1)
    >>> score = nx.get_edge_attributes(H, "link_reliability")
    >>> false_link in sorted(score, key=score.get)[:5]
    True
    >>> jaccard = nx.get_edge_attributes(jaccard_backbone(G), "jaccard")
    >>> max(jaccard, key=jaccard.get)
    ('Evelyn Jefferson', 'Theresa Anderson')
    """
    samples, burn_in, chains = map(operator.index, (samples, burn_in, chains))
    if samples < 1:
        raise ValueError(f"samples must be at least 1, got {samples}")
    if burn_in < 0:
        raise ValueError(f"burn_in must not be negative, got {burn_in}")
    if chains < 1:
        raise ValueError(f"chains must be at least 1, got {chains}")

    H = G.copy()
    # A fixed order, so that a seed does not depend on the input order.
    index = {v: i for i, v in enumerate(sorted(G, key=str))}
    edges = [(u, v) for u, v in G.edges() if u != v]
    for _, _, data in H.edges(data=True):
        data["link_reliability"] = 0.0
    if not edges:
        return H

    import numpy as np

    rows = np.array([index[u] for u, _ in edges])
    cols = np.array([index[v] for _, v in edges])
    scores = _block_model_chains(rows, cols, len(index), samples, burn_in, chains, seed)
    for (u, v), x in zip(edges, scores.tolist(), strict=True):
        H[u][v]["link_reliability"] = x
    return H


def _block_model_chains(rows, cols, n, samples, burn_in, chains, rng):
    """Mean over sampled partitions of ``(l + 1) / (r + 2)`` for each edge.

    Gibbs sampling over the partitions of *n* nodes with probability
    proportional to ``exp(-H)``.  The chains run side by side, as the first
    axis of every array, and share only the order in which they visit the
    nodes.  ``size[c, a]`` and ``links[c, a, b]`` count the nodes of a group
    and the links between two groups (within one on the diagonal).  Some of
    the group numbers are unused: their size is 0.
    """
    import numpy as np

    ends = np.concatenate([rows, cols])
    order = np.argsort(ends, kind="stable")
    neighbors = np.split(
        np.concatenate([cols, rows])[order],
        np.cumsum(np.bincount(ends, minlength=n))[:-1],
    )
    # ln x!, for x up to the number of node pairs plus one
    log_factorial = np.zeros(n * (n - 1) // 2 + 2)
    np.log(np.arange(1, len(log_factorial)), out=log_factorial[1:])
    np.cumsum(log_factorial, out=log_factorial)

    def cost(links, pairs):  # ln(r + 1) + ln C(r, l), one term of H
        return (
            log_factorial.take(pairs + 1)
            - log_factorial.take(links)
            - log_factorial.take(pairs - links)
        )

    # Too many groups at the start rather than too few: moving one node at a
    # time merges groups more easily than it splits them.
    start = min(n, 2 * math.isqrt(n))
    k = start + 1  # group numbers, at least one of them unused
    chain = np.arange(chains)
    group = np.array(
        [[int(start * rng.random()) for _ in range(n)] for _ in range(chains)]
    )
    size = np.zeros((chains, k), dtype=np.int64)
    np.add.at(size, (chain[:, None], group), 1)
    links = np.zeros((chains, k, k), dtype=np.int64)
    np.add.at(links, (chain[:, None], group[:, rows], group[:, cols]), 1)
    links += links.transpose(0, 2, 1)
    links[:, range(k), range(k)] //= 2

    def move(a, to, sign):
        """Add a node with *to* links to each group to group *a*, or remove it."""
        links[chain, a] += sign * to
        links[chain, :, a] += sign * to
        links[chain, a, a] -= sign * to[chain, a]  # counted twice
        size[chain, a] += sign

    nodes = list(range(n))
    total = np.zeros(len(rows))
    for sweep in range(burn_in + samples):
        rng.shuffle(nodes)
        for i in nodes:
            to = np.bincount(
                (group[:, neighbors[i]] + k * chain[:, None]).ravel(),
                minlength=chains * k,
            ).reshape(chains, k)
            move(group[:, i], to, -1)

            # Change of H if node i joins each group.  A new group is any of
            # the empty ones, which share its probability.
            pairs = size[:, :, None] * size[:, None, :]
            pairs[:, range(k), range(k)] = size * (size - 1) // 2
            change = cost(links + to[:, None, :], pairs + size[:, None, :])
            change -= cost(links, pairs)
            change = change.sum(axis=2)
            empty = size == 0
            change += empty * np.log(empty.sum(axis=1, keepdims=True))
            p = np.exp(change.min(axis=1, keepdims=True) - change).cumsum(axis=1)
            u = np.array([[rng.random()] for _ in range(chains)])
            b = np.minimum((p <= u * p[:, -1:]).sum(axis=1), k - 1)
            group[:, i] = b
            move(b, to, 1)
            if size.all(axis=1).any():
                k += 1
                size = np.pad(size, ((0, 0), (0, 1)))
                links = np.pad(links, ((0, 0), (0, 1), (0, 1)))

        if sweep >= burn_in:
            c = chain[:, None]
            a, b = group[:, rows], group[:, cols]
            pairs = np.where(
                a == b, size[c, a] * (size[c, a] - 1) // 2, size[c, a] * size[c, b]
            )
            total += ((links[c, a, b] + 1) / (pairs + 2)).sum(axis=0)

        # Renumber the groups to drop most of the empty ones.
        if (size == 0).all(axis=0).sum() > 1 or (size == 0).sum(axis=1).min() > 1:
            new = np.argsort(size == 0, axis=1, kind="stable")
            k = int((size > 0).sum(axis=1).max()) + 1
            new, old = new[:, :k], np.argsort(new, axis=1)
            group = np.take_along_axis(old, group, axis=1)
            size = np.take_along_axis(size, new, axis=1)
            links = links[chain[:, None, None], new[:, :, None], new[:, None, :]]
    return total / (chains * samples)


_COMPLEXITY = {
    "neighborhood_overlap": {
        "time": "O(mn)",
        "space": "O(n + m)",
        "notes": "Worst-case over per-edge neighbor-set intersections.",
    },
    "jaccard_backbone": {
        "time": "O(mn)",
        "space": "O(n + m)",
    },
    "dice_backbone": {
        "time": "O(mn)",
        "space": "O(n + m)",
    },
    "cosine_backbone": {
        "time": "O(mn)",
        "space": "O(n + m)",
    },
    "hub_promoted_index": {
        "time": "O(mn)",
        "space": "O(n + m)",
    },
    "hub_depressed_index": {
        "time": "O(mn)",
        "space": "O(n + m)",
    },
    "lhn_local_index": {
        "time": "O(mn)",
        "space": "O(n + m)",
    },
    "preferential_attachment_score": {
        "time": "O(n + m)",
        "space": "O(n + m)",
    },
    "adamic_adar_index": {
        "time": "O(mn)",
        "space": "O(n + m)",
    },
    "resource_allocation_index": {
        "time": "O(mn)",
        "space": "O(n + m)",
    },
    "graph_distance_proximity": {
        "time": "O(n(n + m))",
        "space": "O(n^2 + m)",
        "notes": "With all_pairs=True.  Otherwise nothing is searched: O(n + m) "
        "time and space.",
    },
    "local_path_index": {
        "time": "O(n^3)",
        "space": "O(n^2)",
        "notes": "Worst case; sparse matrix products are much cheaper on sparse graphs.",
    },
    "ricci_curvature_backbone": {
        "time": "O(m n + m F)",
        "space": "O(n sqrt(m) + m)",
        "notes": "F=maximum flow on deg(u) + deg(v) nodes and up to "
        "deg(u) deg(v) arcs, in up to 3 rounds in our tests.",
    },
    "link_reliability": {
        "time": "O(t(n k^2 + m))",
        "space": "O(n^2 + m)",
        "notes": "t sweeps in all, chains * (burn_in + samples); k groups.",
    },
}

append_complexity_docstrings(globals(), _COMPLEXITY)
