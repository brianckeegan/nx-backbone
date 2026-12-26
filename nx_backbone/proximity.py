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
:math:`k_u = |N(u)|`.  For directed graphs neighborhoods are successor
sets and :math:`k_u` is the out-degree.  Multigraphs are not supported;
collapse them first with :func:`~nx_backbone.multigraph_to_weighted`.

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
ricci_curvature_backbone
    Ollivier-Ricci curvature (how far apart the two neighborhoods are).

References
----------
Lu, L. & Zhou, T. (2011). "Link prediction in complex networks:
A survey." *Physica A*, 390(6), 1150-1170.

Liben-Nowell, D. & Kleinberg, J. (2007). "The link-prediction problem
for social networks." *JASIST*, 58(7), 1019-1031.
"""

from __future__ import annotations

import math
from fractions import Fraction

import networkx as nx

from nx_backbone._dispatch import _dispatchable
from nx_backbone._docstrings import append_complexity_docstrings
from nx_backbone._typing import not_implemented_for
from nx_backbone._weights import python_number
from nx_backbone.structural import _check_weights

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


def _degrees(nbrs):
    """Degree (out-degree for directed graphs) consistent with *nbrs*."""
    return {v: len(s) for v, s in nbrs.items()}


# =====================================================================
# Local methods
# =====================================================================


@not_implemented_for("multigraph")
@_dispatchable
def neighborhood_overlap(G: nx.Graph) -> nx.Graph:
    """Score each edge by the raw neighborhood overlap of its endpoints.

    For each edge (u, v), the overlap is the number of common neighbors:
    ``|N(u) & N(v)|``.  The score is stored as the ``"overlap"`` edge
    attribute.

    Parameters
    ----------
    G : networkx.Graph or networkx.DiGraph
        Input graph. For directed graphs, neighborhoods are defined by
        successors (out-neighbors); see the module notes.

    Returns
    -------
    H : graph
        Copy of *G* with the ``"overlap"`` edge attribute added.

    Raises
    ------
    NetworkXNotImplemented
        If *G* is a multigraph.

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
    H = G.copy()
    nbrs = _neighbor_sets(G)
    for u, v in H.edges():
        H[u][v]["overlap"] = len(nbrs[u] & nbrs[v])
    return H


@not_implemented_for("multigraph")
@_dispatchable
def jaccard_backbone(G: nx.Graph) -> nx.Graph:
    r"""Score each edge by the Jaccard similarity of its endpoint neighborhoods.

    For each edge (u, v):

    .. math::

        J_{uv} = \frac{|N(u) \cap N(v)|}{|N(u) \cup N(v)|}

    The score is stored as the ``"jaccard"`` edge attribute.

    Parameters
    ----------
    G : networkx.Graph or networkx.DiGraph
        Input graph.

    Returns
    -------
    H : graph
        Copy of *G* with the ``"jaccard"`` edge attribute added.

    Raises
    ------
    NetworkXNotImplemented
        If *G* is a multigraph.

    References
    ----------
    .. [1] Jaccard, P. (1901). Distribution de la flore alpine dans le
       bassin des Dranses et dans quelques regions voisines. *Bulletin
       de la Societe Vaudoise des Sciences Naturelles*, 37, 241-272.

    Examples
    --------
    >>> import networkx as nx
    >>> from nx_backbone import fraction_filter, jaccard_backbone
    >>> G = nx.les_miserables_graph()
    >>> H = jaccard_backbone(G)
    >>> backbone = fraction_filter(H, "jaccard", 0.3, ascending=False)
    >>> backbone.number_of_edges() <= H.number_of_edges()
    True
    """
    H = G.copy()
    nbrs = _neighbor_sets(G)
    for u, v in H.edges():
        nu = nbrs[u]
        nv = nbrs[v]
        intersection = len(nu & nv)
        union = len(nu | nv)
        H[u][v]["jaccard"] = intersection / union if union > 0 else 0.0
    return H


@not_implemented_for("multigraph")
@_dispatchable
def dice_backbone(G: nx.Graph) -> nx.Graph:
    r"""Score each edge by the Dice similarity of its endpoint neighborhoods.

    For each edge (u, v):

    .. math::

        D_{uv} = \frac{2 \, |N(u) \cap N(v)|}{k_u + k_v}

    The score is stored as the ``"dice"`` edge attribute.

    Parameters
    ----------
    G : networkx.Graph or networkx.DiGraph
        Input graph.

    Returns
    -------
    H : graph
        Copy of *G* with the ``"dice"`` edge attribute added.

    Raises
    ------
    NetworkXNotImplemented
        If *G* is a multigraph.

    References
    ----------
    .. [1] Dice, L. R. (1945). Measures of the amount of ecologic
       association between species. *Ecology*, 26(3), 297-302.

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
    H = G.copy()
    nbrs = _neighbor_sets(G)
    deg = _degrees(nbrs)
    for u, v in H.edges():
        intersection = len(nbrs[u] & nbrs[v])
        denom = deg[u] + deg[v]
        H[u][v]["dice"] = (2.0 * intersection) / denom if denom > 0 else 0.0
    return H


@not_implemented_for("multigraph")
@_dispatchable
def cosine_backbone(G: nx.Graph) -> nx.Graph:
    r"""Score each edge by the cosine similarity of its endpoint neighborhoods.

    For each edge (u, v):

    .. math::

        C_{uv} = \frac{|N(u) \cap N(v)|}{\sqrt{k_u \, k_v}}

    The score is stored as the ``"cosine"`` edge attribute.

    Parameters
    ----------
    G : networkx.Graph or networkx.DiGraph
        Input graph.

    Returns
    -------
    H : graph
        Copy of *G* with the ``"cosine"`` edge attribute added.

    Raises
    ------
    NetworkXNotImplemented
        If *G* is a multigraph.

    References
    ----------
    .. [1] Salton, G. & McGill, M. J. (1983). *Introduction to Modern
       Information Retrieval*. McGraw-Hill.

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
    H = G.copy()
    nbrs = _neighbor_sets(G)
    deg = _degrees(nbrs)
    for u, v in H.edges():
        intersection = len(nbrs[u] & nbrs[v])
        denom = math.sqrt(deg[u] * deg[v])
        H[u][v]["cosine"] = intersection / denom if denom > 0 else 0.0
    return H


@not_implemented_for("multigraph")
@_dispatchable
def hub_promoted_index(G: nx.Graph) -> nx.Graph:
    r"""Score each edge by the Hub Promoted Index of its endpoint neighborhoods.

    For each edge (u, v):

    .. math::

        \mathrm{HPI}_{uv} = \frac{|N(u) \cap N(v)|}{\min(k_u,\, k_v)}

    The score is stored as the ``"hpi"`` edge attribute.

    Parameters
    ----------
    G : networkx.Graph or networkx.DiGraph
        Input graph.

    Returns
    -------
    H : graph
        Copy of *G* with the ``"hpi"`` edge attribute added.

    Raises
    ------
    NetworkXNotImplemented
        If *G* is a multigraph.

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
    H = G.copy()
    nbrs = _neighbor_sets(G)
    deg = _degrees(nbrs)
    for u, v in H.edges():
        intersection = len(nbrs[u] & nbrs[v])
        denom = min(deg[u], deg[v])
        H[u][v]["hpi"] = intersection / denom if denom > 0 else 0.0
    return H


@not_implemented_for("multigraph")
@_dispatchable
def hub_depressed_index(G: nx.Graph) -> nx.Graph:
    r"""Score each edge by the Hub Depressed Index of its endpoint neighborhoods.

    For each edge (u, v):

    .. math::

        \mathrm{HDI}_{uv} = \frac{|N(u) \cap N(v)|}{\max(k_u,\, k_v)}

    The score is stored as the ``"hdi"`` edge attribute.

    Parameters
    ----------
    G : networkx.Graph or networkx.DiGraph
        Input graph.

    Returns
    -------
    H : graph
        Copy of *G* with the ``"hdi"`` edge attribute added.

    Raises
    ------
    NetworkXNotImplemented
        If *G* is a multigraph.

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
    H = G.copy()
    nbrs = _neighbor_sets(G)
    deg = _degrees(nbrs)
    for u, v in H.edges():
        intersection = len(nbrs[u] & nbrs[v])
        denom = max(deg[u], deg[v])
        H[u][v]["hdi"] = intersection / denom if denom > 0 else 0.0
    return H


@not_implemented_for("multigraph")
@_dispatchable
def lhn_local_index(G: nx.Graph) -> nx.Graph:
    r"""Score each edge by the Leicht-Holme-Newman local similarity index.

    For each edge (u, v):

    .. math::

        \mathrm{LHN}_{uv} = \frac{|N(u) \cap N(v)|}{k_u \cdot k_v}

    The score is stored as the ``"lhn_local"`` edge attribute.

    Parameters
    ----------
    G : networkx.Graph or networkx.DiGraph
        Input graph.

    Returns
    -------
    H : graph
        Copy of *G* with the ``"lhn_local"`` edge attribute added.

    Raises
    ------
    NetworkXNotImplemented
        If *G* is a multigraph.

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
    H = G.copy()
    nbrs = _neighbor_sets(G)
    deg = _degrees(nbrs)
    for u, v in H.edges():
        intersection = len(nbrs[u] & nbrs[v])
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
        H[u][v]["pa"] = deg[u] * deg[v]
    return H


@not_implemented_for("multigraph")
@_dispatchable
def adamic_adar_index(G: nx.Graph) -> nx.Graph:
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

    Returns
    -------
    H : graph
        Copy of *G* with the ``"adamic_adar"`` edge attribute added.

    Raises
    ------
    NetworkXNotImplemented
        If *G* is a multigraph.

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
    H = G.copy()
    nbrs = _neighbor_sets(G)
    deg = _degrees(nbrs)
    for u, v in H.edges():
        common = nbrs[u] & nbrs[v]
        score = sum(1.0 / math.log(deg[z]) for z in common if deg[z] > 1)
        H[u][v]["adamic_adar"] = score
    return H


@not_implemented_for("multigraph")
@_dispatchable
def resource_allocation_index(G: nx.Graph) -> nx.Graph:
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

    Returns
    -------
    H : graph
        Copy of *G* with the ``"resource_allocation"`` edge attribute
        added.

    Raises
    ------
    NetworkXNotImplemented
        If *G* is a multigraph.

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
    H = G.copy()
    nbrs = _neighbor_sets(G)
    deg = _degrees(nbrs)
    for u, v in H.edges():
        common = nbrs[u] & nbrs[v]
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

    Notes
    -----
    Graph distance is a link-prediction score for *unconnected* pairs [1]_.
    Every existing edge has distance 1, so with ``all_pairs=False`` every
    edge (other than a self-loop, which gets 0) receives ``"dist" == 1.0``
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
    sp = dict(nx.all_pairs_shortest_path_length(G))

    if not all_pairs:
        H = G.copy()
        for u, v in H.edges():
            d = sp.get(u, {}).get(v)
            H[u][v]["dist"] = 1.0 / d if d and d > 0 else 0.0
        return H

    H = G.__class__()
    H.graph.update(G.graph)
    H.add_nodes_from(G.nodes(data=True))
    nodes = list(G.nodes())

    if G.is_directed():
        pairs = ((u, v) for u in nodes for v in nodes if u != v)
    else:
        pairs = ((u, v) for i, u in enumerate(nodes) for v in nodes[i + 1 :])

    for u, v in pairs:
        d = sp.get(u, {}).get(v)
        dist_score = 1.0 / d if d and d > 0 else 0.0

        H.add_edge(u, v)
        if G.has_edge(u, v):
            H[u][v].update(G[u][v])
        H[u][v]["dist"] = dist_score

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
        H[u][v]["lp"] = float(val)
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
    **What it adds.**  The other neighborhood scores see only *shared*
    neighbors.  Curvature also sees neighbors that are adjacent to each other,
    which matters most in sparse networks, where few edges are in triangles.  The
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
    per edge on the networks we tried, 40 seconds for 10,000 edges.  Hubs cost
    little: 18,000 edges with three hubs, each linked to half of 4,000 nodes, took
    73 seconds.  Scores are exact up to round-off if there are no weights or
    the weights are whole numbers; other weights, and very large ones, are first
    rounded, which changed scores by less than 1e-8 in our tests.  SciPy is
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
    if m == 1 or n == 1:
        return int(supply @ cost @ demand) // int(supply.sum())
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
        "notes": "Computes all-pairs shortest paths before edge annotation.",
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
}

append_complexity_docstrings(globals(), _COMPLEXITY)
