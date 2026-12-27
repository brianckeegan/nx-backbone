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

Model-based methods
-------------------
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

import networkx as nx

from nx_backbone._dispatch import _dispatchable
from nx_backbone._docstrings import append_complexity_docstrings
from nx_backbone._typing import PySeed, not_implemented_for, py_random_state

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
    seed: PySeed = None,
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
        Indicator of random number generation state.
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
        "notes": "Computes all-pairs shortest paths before edge annotation.",
    },
    "local_path_index": {
        "time": "O(n^3)",
        "space": "O(n^2)",
        "notes": "Worst case; sparse matrix products are much cheaper on sparse graphs.",
    },
    "link_reliability": {
        "time": "O(t(n k^2 + m))",
        "space": "O(n^2 + m)",
        "notes": "t sweeps in all, chains * (burn_in + samples); k groups.",
    },
}

append_complexity_docstrings(globals(), _COMPLEXITY)
