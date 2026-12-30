"""
Structural backbone extraction methods.

These methods use the network's topology (edge weights, shortest paths,
spanning trees, degree, neighborhood overlap) to identify the most
important substructure.

Methods
-------
global_threshold_filter
    Simple weight cutoff.
strongest_n_ties
    Per-node strongest edges.
global_sparsification
    Keep top-weight edges globally by fraction.
primary_linkage_analysis
    Nystuen & Dacey (1961) -- strongest outgoing edge per node.
edge_betweenness_filter
    Girvan & Newman (2002) -- keep top edge-betweenness edges.
node_degree_filter
    Keep nodes above a minimum degree threshold.
s_core_backbone
    Eidsaa & Almaas (2013) -- k-core decomposition with node strengths.
high_salience_skeleton
    Grady et al. (2012) -- shortest-path tree participation.
metric_backbone
    Simas et al. (2021) -- edges on shortest paths (sum distances).
ultrametric_backbone
    Shortest paths using max distance.
spanner_backbone
    Althöfer et al. (1993) -- no path becomes more than a chosen factor longer.
doubly_stochastic_filter
    Slater (2009) -- Sinkhorn-Knopp normalization plus connectivity stage.
local_scaling_backbone
    Berry & Sauer (2019) -- weights relative to both endpoints' k-th largest.
effective_resistance_sparsifier
    Spielman & Srivastava (2011) -- sampled, reweighted edges that preserve
    the Laplacian.
adaptive_flow_backbone
    Katifori et al. (2010) -- edges that carry flow between all nodes at the
    least cost.
edge_collapse_backbone
    Boissonnat & Pritam (2020) -- fewer edges, same components and holes.
hodge_decomposition
    Jiang et al. (2011) -- hierarchy and circulation of a directed flow.
h_backbone
    Zhang et al. (2018) -- h-index inspired.
modularity_backbone
    Rajeh et al. (2022) -- nodes with the largest modularity vitality.
planar_maximally_filtered_graph
    Tumminello et al. (2005) -- planar constraint.
triangulated_maximally_filtered_graph
    Massara et al. (2016) -- planar and chordal, built without planarity tests.
maximum_spanning_tree_backbone
    Maximum spanning tree.
orthogonal_mst_backbone
    Dimitriadis et al. (2017) -- edge-disjoint maximum spanning trees.
"""

from __future__ import annotations

import heapq
import itertools
import math
import operator
import warnings
from bisect import bisect_right
from collections import Counter
from decimal import Decimal
from fractions import Fraction
from itertools import accumulate, chain
from typing import TYPE_CHECKING, cast

import networkx as nx
from networkx.utils import UnionFind

from nx_backbone._dispatch import _dispatchable
from nx_backbone._docstrings import append_complexity_docstrings
from nx_backbone._params import check_solver
from nx_backbone._self_loops import ignore_self_loops
from nx_backbone._typing import not_implemented_for, py_random_state
from nx_backbone._weights import (
    check_finite,
    edge_length,
    python_weights,
    weight_range,
)

if TYPE_CHECKING:
    from collections.abc import Collection, Hashable

    from nx_backbone._typing import Seed

__all__ = [
    "global_threshold_filter",
    "strongest_n_ties",
    "global_sparsification",
    "primary_linkage_analysis",
    "edge_betweenness_filter",
    "node_degree_filter",
    "s_core_backbone",
    "high_salience_skeleton",
    "metric_backbone",
    "ultrametric_backbone",
    "spanner_backbone",
    "doubly_stochastic_filter",
    "local_scaling_backbone",
    "effective_resistance_sparsifier",
    "spectral_sparsifier",
    "adaptive_flow_backbone",
    "edge_collapse_backbone",
    "hodge_decomposition",
    "h_backbone",
    "modularity_backbone",
    "planar_maximally_filtered_graph",
    "triangulated_maximally_filtered_graph",
    "maximum_spanning_tree_backbone",
    "orthogonal_mst_backbone",
]


def _edge_key(G, u, v):
    """Return a hashable edge key that is direction-aware.

    Undirected keys compare the endpoints by equality only, as NetworkX does:
    the same edge can be read as ``(1, np.int64(2))`` from one end and
    ``(2, 1)`` from the other, so a key built from types or ``repr`` differs.
    """
    return (u, v) if G.is_directed() else frozenset((u, v))


def _str_tie_key(G, u, v):
    """Return the string form of an edge's endpoints for breaking ties.

    For undirected graphs the pair is sorted, so the key does not depend on
    the orientation in which the edge happens to be stored (which follows
    node insertion order).
    """
    su, sv = str(u), str(v)
    if G.is_directed() or su >= sv:
        return (su, sv)
    return (sv, su)


def _check_weights(G, weight, func_name, sign=None):
    """Validate that every edge carries a finite numeric *weight*.

    Parameters
    ----------
    sign : {None, "nonnegative", "positive"}
        Additional constraint on the weight values.

    Raises
    ------
    NetworkXError
        If an edge has no *weight* attribute, a
        non-numeric, NaN or infinite weight, or a weight violating *sign*.
    """
    for u, v, data in G.edges(data=True):
        if weight not in data:
            raise nx.NetworkXError(
                f"{func_name}: edge ({u!r}, {v!r}) has no {weight!r} attribute; "
                f"every edge needs a numeric weight (pass the name of the "
                f"weight attribute via `weight=`, or for an unweighted graph set "
                f"one: nx.set_edge_attributes(G, 1, {weight!r}))"
            )
        w = data[weight]
        try:
            w = float(w)
        except (TypeError, ValueError):
            raise nx.NetworkXError(
                f"{func_name}: edge ({u!r}, {v!r}) has non-numeric weight {w!r}"
            ) from None
        except OverflowError:
            raise nx.NetworkXError(
                f"{func_name}: the weight of edge ({u!r}, {v!r}) is too large "
                "for a float"
            ) from None
        if math.isnan(w):
            raise nx.NetworkXError(f"{func_name}: edge ({u!r}, {v!r}) has NaN weight")
        if math.isinf(w):
            raise nx.NetworkXError(
                f"{func_name}: edge ({u!r}, {v!r}) has infinite weight {w!r}"
            )
        if sign == "positive" and w <= 0:
            raise nx.NetworkXError(
                f"{func_name}: edge ({u!r}, {v!r}) has weight {w!r}; weights must "
                "be strictly positive"
            )
        if sign == "nonnegative" and w < 0:
            raise nx.NetworkXError(
                f"{func_name}: edge ({u!r}, {v!r}) has negative weight {w!r}"
            )


def _number(w):
    """*w*, or the float for a Decimal or a number stored as text."""
    return float(w) if isinstance(w, str | bytes | Decimal) else w


def _h_index(values):
    """Largest integer h such that at least h of *values* are >= h."""
    h = 0
    for i, val in enumerate(sorted(values, reverse=True), start=1):
        if _at_least(val, i):
            h = i
        else:
            break
    return h


def _ceil_share(s, m):
    """``ceil(s * m)``, at least 1 if ``m > 0``, safe from rounding.

    ``0.07 * 100`` is 7.000000000000001, which stands for 7.
    """
    exact = s * m
    nearest = round(exact)
    if not math.isclose(exact, nearest, rel_tol=1e-12):
        nearest = math.ceil(exact)
    return max(1, nearest) if m > 0 else 0


def _at_least(x, h):
    """``x >= h`` with a relative tolerance for floating-point sums."""
    return x >= h or math.isclose(x, h, rel_tol=1e-9)


def _mark_kept_edges(H, keep_edges, attr):
    """Annotate every edge in H with a boolean keep flag."""
    for u, v, data in H.edges(data=True):
        data[attr] = _edge_key(H, u, v) in keep_edges


# =====================================================================
# 1. Global threshold filter
# =====================================================================


@not_implemented_for("multigraph")
@_dispatchable(edge_attrs="weight")
@ignore_self_loops(global_threshold_keep=False)
def global_threshold_filter(
    G: nx.Graph, threshold: float, weight: str | None = "weight"
) -> nx.Graph:
    """Score edges against a global weight threshold.

    For each edge, mark whether its *weight* attribute is greater than
    or equal to *threshold*.

    Self-loops join no two nodes: they are left out of the calculation and
    are never kept.

    Parameters
    ----------
    G : graph
        A NetworkX graph.
    threshold : float
        Minimum edge weight required.  Edges with
        ``data[weight] >= threshold`` are kept.
    weight : string or None, optional (default="weight")
        Edge attribute key used as the weight.  Every edge must have it; for an
        unweighted graph, set it with
        ``nx.set_edge_attributes(G, 1, "weight")``.  ``None`` counts every edge
        as 0.

    Returns
    -------
    H : graph
        A copy of *G* with a boolean ``"global_threshold_keep"`` edge
        attribute.

    Raises
    ------
    ValueError
        If *threshold* is NaN.
    NetworkXError
        If an edge has no *weight* attribute or a weight that is not a
        finite number.
    NetworkXNotImplemented
        If *G* is a multigraph.  Collapse parallel edges first with
        :func:`~nx_backbone.multigraph_to_weighted`.

    See Also
    --------
    global_sparsification : Keep a share of the edges instead.
    strongest_n_ties : Compare weights within each node.
    threshold_filter : Cut on any other score.

    Notes
    -----
    R ``backbone_from_weighted(model = "global", parameter = t)`` keeps edges
    with weight strictly greater than *t*; this function keeps
    ``weight >= threshold``.  Pass ``threshold=math.nextafter(t, math.inf)``
    to reproduce R's backbone.

    Examples
    --------
    >>> import networkx as nx
    >>> from nx_backbone import boolean_filter, global_threshold_filter
    >>> G = nx.les_miserables_graph()
    >>> H = global_threshold_filter(G, threshold=3.0)
    >>> backbone = boolean_filter(H, "global_threshold_keep")
    >>> backbone.number_of_edges() <= H.number_of_edges()
    True
    """
    if threshold != threshold:  # NaN
        raise ValueError("threshold must be a number, got nan")
    if weight is not None:
        _check_weights(G, weight, "global_threshold_filter")
    H = G.copy()
    for _, _, data in H.edges(data=True):
        data["global_threshold_keep"] = _number(data.get(weight, 0)) >= threshold  # type: ignore[arg-type]
    return H


# =====================================================================
# 2. Per-node strongest-N ties
# =====================================================================


@not_implemented_for("multigraph")
@_dispatchable(edge_attrs="weight")
def strongest_n_ties(
    G: nx.Graph,
    n: int = 1,
    weight: str | None = "weight",
    rule: str = "either",
    sides: str = "bipartite",
    only: Hashable | None = None,
) -> nx.Graph:
    """Score edges by strongest-*n* membership per node.

    For each node, select the *n* incident edges with the largest
    *weight* value, together with every edge tied with the *n*-th
    largest.  By default an edge is kept if *either* endpoint selects it
    (OR semantics); with ``rule="both"`` it is kept only if both do.  See
    *rule* for directed graphs.

    Parameters
    ----------
    G : graph
        A NetworkX graph.
    n : int, optional (default=1)
        Number of strongest edges each node selects.  Must be at least 1.
    weight : string or None, optional (default="weight")
        Edge attribute key used as the weight.  Every edge must have it; for an
        unweighted graph, set it with
        ``nx.set_edge_attributes(G, 1, "weight")``.  ``None`` ignores the
        weights: every edge ties.
    rule : {"either", "both"}, optional (default="either")
        Which selected edges are kept.

        - ``"either"``: those selected by at least one endpoint.  For
          directed graphs only out-edges are ranked: an edge is kept if it is
          among its source's top *n* out-edges, whatever its rank among its
          target's in-edges.
        - ``"both"``: those selected by both endpoints.  For directed graphs
          the source ranks its out-edges and the target its in-edges, so an
          edge is kept if it is among the source's top *n* out-edges and the
          target's top *n* in-edges.
    sides : string, optional (default="bipartite")
        Node attribute that tells the two kinds of nodes apart.  Only used
        with *only*.
    only : optional (default=None)
        For an undirected graph of two kinds of nodes with edges only between
        the kinds: the value of the attribute *sides* of the nodes that
        select edges, as in "the three main editors of each article".  The
        other nodes select none.
        ``None`` means both kinds, and any other graph.

    Returns
    -------
    H : graph
        A copy of *G* with a boolean ``"strongest_n_ties_keep"`` edge
        attribute.

    Raises
    ------
    ValueError
        If *n* < 1 or *rule* is unknown; if ``rule="both"`` is used with
        *only*; or if no node has the value *only*, or the attribute has more
        than two values.
    NetworkXError
        If an edge has no *weight* attribute or a weight that is not a
        finite number.
        If *G* is directed, a node has no attribute *sides*, or an edge joins
        two nodes of the same kind, with ``only=``.
    NetworkXNotImplemented
        If *G* is a multigraph.  Collapse parallel edges first with
        :func:`~nx_backbone.multigraph_to_weighted`.

    See Also
    --------
    primary_linkage_analysis : Keep one strongest out-edge per node.
    backbone_from_weighted : Score and filter in one call.

    Notes
    -----
    ``rule="both"`` on an undirected graph is the mutual
    *n*-nearest-neighbor graph of cluster analysis (Brito et al., 1997,
    https://doi.org/10.1016/S0167-7152(96)00213-1), with larger weights read
    as smaller distances.

    With ``rule="either"`` a node can keep far more than *n* edges, because
    its neighbors may select it, and every node that has an edge to another
    node (an out-edge, if directed) keeps at least one.  With
    ``rule="both"`` no node keeps more than *n* edges (*n* out-edges and *n*
    in-edges if directed) unless weights tie at its cutoff, but a node that
    is among the strongest of none of its neighbors is left isolated.  The ``"both"``
    backbone is always a subset of the ``"either"`` one.

    Ties are kept together: a node selects every edge whose weight is at
    least its *n*-th largest weight, so it can select more than *n* edges
    when several are tied at that cutoff (and selects all of its edges if
    it has *n* or fewer).  No tie is broken, so the result depends only on
    the weights and not on the order in which nodes or edges were added
    (``G`` and ``G.copy()`` give the same backbone).  This is the rule
    :func:`~nx_backbone.lspar` and
    :func:`~nx_backbone.local_degree` use for ties at their per-node
    cutoff.  On an unweighted graph every edge ties, so every edge is kept.

    Self-loops tie a node to no other node, so they are not ranked and are
    never kept.

    Examples
    --------
    >>> import networkx as nx
    >>> from nx_backbone import boolean_filter, strongest_n_ties
    >>> G = nx.Graph()
    >>> G.add_weighted_edges_from([("a", "b", 3), ("a", "c", 2), ("a", "d", 2), ("c", "d", 1)])
    >>> H = strongest_n_ties(G, n=1)
    >>> sorted(boolean_filter(H, "strongest_n_ties_keep").edges())
    [('a', 'b'), ('a', 'c'), ('a', 'd')]

    Node ``"a"`` keeps only ``("a", "b")``; ``"c"`` and ``"d"`` each keep
    their edge to ``"a"``, the heavier of their two.  With ``n=2``, ``"a"``
    keeps both of its weight-2 edges, which tie for second place.

    Only ``("a", "b")`` is the strongest edge of both of its endpoints:

    >>> H = strongest_n_ties(G, n=1, rule="both")
    >>> sorted(boolean_filter(H, "strongest_n_ties_keep").edges())
    [('a', 'b')]

    The two women who came most often to each of two events:

    >>> B = nx.Graph()
    >>> B.add_nodes_from(["Eva", "Ida", "Ruth"], bipartite=0)
    >>> B.add_nodes_from(["club", "party"], bipartite=1)
    >>> B.add_weighted_edges_from([
    ...     ("Eva", "club", 9), ("Ida", "club", 7), ("Ruth", "club", 2),
    ...     ("Ruth", "party", 1),
    ... ])
    >>> H = strongest_n_ties(B, n=2, only=1)
    >>> sorted(boolean_filter(H, "strongest_n_ties_keep").edges())
    [('Eva', 'club'), ('Ida', 'club'), ('Ruth', 'party')]
    """
    if not n >= 1:  # also refuses NaN
        raise ValueError("n must be >= 1")
    if rule not in ("either", "both"):
        raise ValueError(f"rule must be 'either' or 'both', got {rule!r}")
    if only is not None and rule == "both":
        raise ValueError("rule='both' needs both kinds of nodes to select; omit only=")
    if weight is not None:
        _check_weights(G, weight, "strongest_n_ties")
    from nx_backbone.statistical import _only_side

    chosen, _ = _only_side(G, sides, only, "strongest_n_ties")

    def _selected(adj):
        """Pairs ``(u, v)`` where ``v`` is among the top *n* of ``adj[u]``."""
        pairs = set()
        # Only weights are compared, so mixed-type node labels are never
        # compared and adjacency order cannot affect the result.
        for u in G if chosen is None else chosen:
            nbrs = [
                (_number(data.get(weight, 0)), v)
                for v, data in adj[u].items()
                if v != u
            ]
            if len(nbrs) > n:
                cutoff = heapq.nlargest(n, (w for w, _ in nbrs))[-1]
                nbrs = [(w, v) for w, v in nbrs if w >= cutoff]
            pairs.update((u, v) for _, v in nbrs)
        return pairs

    # G.adj holds the successors for directed graphs and the neighbors
    # otherwise.
    selected = _selected(G.adj)
    if rule == "both":
        if G.is_directed():
            by_target = _selected(cast("nx.DiGraph", G).pred)
        else:
            by_target = selected
        selected = {(u, v) for u, v in selected if (v, u) in by_target}
    kept_edges = {_edge_key(G, u, v) for u, v in selected}

    H = G.copy()
    _mark_kept_edges(H, kept_edges, "strongest_n_ties_keep")
    return H


# =====================================================================
# 2b. Global sparsification
# =====================================================================


@not_implemented_for("multigraph")
@_dispatchable(edge_attrs="weight")
@ignore_self_loops(global_sparsification_keep=False)
def global_sparsification(
    G: nx.Graph, s: float = 0.5, weight: str | None = "weight"
) -> nx.Graph:
    """Score edges by global top-fraction membership.

    This method ranks all edges by *weight* and keeps the top ``s``
    fraction (``ceil(s * m)`` edges, at least one).  It is a global
    rank-based weight threshold.

    Self-loops join no two nodes: they are left out of the calculation and
    are never kept.

    Parameters
    ----------
    G : graph
        A NetworkX graph.
    s : float, optional (default=0.5)
        Fraction of edges to retain, in (0, 1].  (In :func:`~nx_backbone.lspar`
        and :func:`~nx_backbone.local_degree`, *s* is an exponent instead.)
    weight : string or None, optional (default="weight")
        Edge attribute key used as the weight.  Every edge must have it; for an
        unweighted graph, set it with
        ``nx.set_edge_attributes(G, 1, "weight")``.  ``None`` ignores the
        weights: every edge ties.

    Returns
    -------
    H : graph
        A copy of *G* with a boolean ``"global_sparsification_keep"``
        edge attribute.

    Raises
    ------
    ValueError
        If ``s`` is outside (0, 1].
    NetworkXError
        If an edge has no *weight* attribute or a weight that is not a
        finite number.
    NetworkXNotImplemented
        If *G* is a multigraph.  Collapse parallel edges first with
        :func:`~nx_backbone.multigraph_to_weighted`.

    See Also
    --------
    global_threshold_filter : Cut at a weight instead of a share.
    strongest_n_ties : Keep the strongest edges of every node.
    fraction_filter : Keep a share of the edges by any other score.

    Notes
    -----
    Satuluri et al. (2011) [1]_ use the same global top-fraction rule as a
    baseline ("global sparsification"), but rank edges by the Jaccard
    similarity of their endpoints rather than by weight.  To reproduce
    that baseline, score the edges with
    :func:`~nx_backbone.jaccard_backbone` and pass
    ``weight="jaccard"``.  Ties are broken by the string form of the
    endpoints, taken in sorted order for undirected graphs so the result
    does not depend on how each edge is stored (which follows node
    insertion order).

    References
    ----------
    .. [1] Satuluri, V., Parthasarathy, S., & Ruan, Y. (2011). Local graph
       sparsification for scalable clustering. *SIGMOD*, 721-732.

    Examples
    --------
    >>> import networkx as nx
    >>> from nx_backbone import boolean_filter, global_sparsification
    >>> G = nx.Graph()
    >>> G.add_weighted_edges_from([(0, 1, 5.0), (1, 2, 1.0), (2, 3, 4.0), (3, 0, 2.0)])
    >>> H = global_sparsification(G, s=0.5)
    >>> sorted(boolean_filter(H, "global_sparsification_keep").edges())
    [(0, 1), (2, 3)]
    """
    if not 0.0 < s <= 1.0:
        raise ValueError("s must be in (0, 1]")
    if weight is not None:
        _check_weights(G, weight, "global_sparsification")

    H = G.copy()
    m = G.number_of_edges()
    if m == 0:
        return H

    keep = _ceil_share(s, m)
    ranked_edges = sorted(
        G.edges(data=True),
        key=lambda x: (
            _number(x[2].get(weight, 0.0)),  # type: ignore[arg-type]
            *_str_tie_key(G, x[0], x[1]),
        ),
        reverse=True,
    )
    keep_edges = {_edge_key(G, u, v) for u, v, _ in ranked_edges[:keep]}
    _mark_kept_edges(H, keep_edges, "global_sparsification_keep")
    return H


# =====================================================================
# 2c. Primary linkage analysis
# =====================================================================


@not_implemented_for("multigraph")
@_dispatchable(edge_attrs="weight")
def primary_linkage_analysis(G: nx.Graph, weight: str | None = "weight") -> nx.Graph:
    """Score edges by primary-linkage membership.

    Each node keeps only its strongest outgoing connection (its strongest
    incident edge for undirected graphs).  An edge is kept if it is the
    primary link of at least one endpoint.

    Parameters
    ----------
    G : networkx.Graph or networkx.DiGraph
        Input weighted graph.
    weight : string or None, optional (default="weight")
        Edge attribute key used as the weight.  Every edge must have it; for an
        unweighted graph, set it with
        ``nx.set_edge_attributes(G, 1, "weight")``.  ``None`` ignores the
        weights: every edge ties.

    Returns
    -------
    H : graph
        A copy of *G* with a boolean ``"primary_linkage_keep"`` edge
        attribute.

    Raises
    ------
    NetworkXError
        If an edge has no *weight* attribute or a weight that is not a
        finite number.
    NetworkXNotImplemented
        If *G* is a multigraph.  Collapse parallel edges first with
        :func:`~nx_backbone.multigraph_to_weighted`.

    See Also
    --------
    strongest_n_ties : Keep several edges per node, and all tied ones.
    multiple_linkage_analysis : Let the weights decide how many edges each node
        keeps.

    Notes
    -----
    Ties are broken by the string form of the neighbor (largest wins).
    Self-loops (such as flows within a region) link a node to no other node,
    so they are not ranked and are never kept.

    References
    ----------
    .. [1] Nystuen, J. D., & Dacey, M. F. (1961). A graph theory
       interpretation of nodal regions. *Papers in Regional Science*,
       7(1), 29-42.

    Examples
    --------
    >>> import networkx as nx
    >>> from nx_backbone import boolean_filter, primary_linkage_analysis
    >>> G = nx.DiGraph()
    >>> G.add_weighted_edges_from([("a", "b", 3), ("a", "c", 1), ("b", "c", 2), ("c", "a", 5)])
    >>> H = primary_linkage_analysis(G)
    >>> sorted(boolean_filter(H, "primary_linkage_keep").edges())
    [('a', 'b'), ('b', 'c'), ('c', 'a')]
    """
    if weight is not None:
        _check_weights(G, weight, "primary_linkage_analysis")
    H = G.copy()
    kept_edges = set()

    # G[u] holds the successors for directed graphs.
    for u in G.nodes():
        neighbors = [(v, data) for v, data in G[u].items() if v != u]
        if not neighbors:
            continue
        v, _ = max(
            neighbors,
            key=lambda x: (_number(x[1].get(weight, 0.0)), str(x[0])),  # type: ignore[arg-type]
        )
        kept_edges.add(_edge_key(G, u, v))

    _mark_kept_edges(H, kept_edges, "primary_linkage_keep")
    return H


# =====================================================================
# 2d. Edge betweenness filter
# =====================================================================


def _edge_betweenness(G, weights):
    """``{edge key: betweenness}`` over ordered pairs of nodes.

    *weights* lists ``(u, v, weight)`` for the edges that a path may use, which
    have the length ``1 / weight``.  A NetworkX backend that the user has set up
    computes it, because it may be faster.
    """
    from nx_backbone import _paths

    weights = [(u, v, w) for u, v, w in weights if u != v]
    same = len({w for *_, w in weights}) < 2
    if same:  # count steps, whose sums are exact
        weights = [(u, v, 1.0) for u, v, _ in weights]
    if set(nx.config.backend_priority.algos) <= {"networkx"}:
        found = _paths.edge_betweenness(G, weights)
    else:
        paths = nx.DiGraph() if G.is_directed() else nx.Graph()
        paths.add_nodes_from(G)
        for u, v, w in weights:
            paths.add_edge(u, v, length=edge_length(w))
        found = nx.edge_betweenness_centrality(
            paths, weight=None if same else "length", normalized=False
        )
        if not G.is_directed():  # NetworkX counts each pair once
            found = {edge: 2.0 * x for edge, x in found.items()}
    return {_edge_key(G, u, v): float(x) for (u, v), x in found.items()}


@not_implemented_for("multigraph")
@_dispatchable(edge_attrs="weight")
@ignore_self_loops(edge_betweenness=0.0, edge_betweenness_keep=False)
def edge_betweenness_filter(
    G: nx.Graph, s: float = 0.5, weight: str | None = "weight"
) -> nx.Graph:
    """Score edges by edge betweenness and top-fraction membership.

    Self-loops join no two nodes: they are left out of the calculation and
    are never kept.

    Parameters
    ----------
    G : graph
        A NetworkX graph.
    s : float, optional (default=0.5)
        Fraction of edges to retain. Must be in (0, 1].
    weight : string or None, optional (default="weight")
        Edge attribute key used as the weight; the length of an edge is
        ``1/weight``.  Every edge must have it; for an unweighted graph, set it
        with ``nx.set_edge_attributes(G, 1, "weight")``.  ``None`` ignores the
        weights: every edge counts as 1.

    Returns
    -------
    H : graph
        A copy of *G* with ``"edge_betweenness"`` scores and a boolean
        ``"edge_betweenness_keep"`` edge attribute.

    Raises
    ------
    ValueError
        If ``s`` is outside (0, 1].
    NetworkXError
        If an edge has no *weight* attribute or a weight that is not a
        finite number.
    NetworkXNotImplemented
        If *G* is a multigraph.  Collapse parallel edges first with
        :func:`~nx_backbone.multigraph_to_weighted`.

    See Also
    --------
    high_salience_skeleton : Shortest paths counted per root, not per pair.
    glab_filter : A test of shortest-path involvement.
    h_backbone : Combine edge betweenness with weights.

    Notes
    -----
    With ``weight=None``, shortest paths count hops.  Paths tie if their
    lengths differ by at most one part in :math:`10^{14}`, which is what rounding
    can add to a sum.  If the weights span so many orders of magnitude that a
    short edge no longer changes the length of a path in double precision (about
    16), the lengths are added as exact integers, which is much slower.  A
    NetworkX backend, if you have set one up, computes the betweenness itself
    and does neither.  Edges with
    non-positive weight are infinitely long, so no shortest path uses them:
    betweenness is computed without them, and they score 0.  The top
    ``ceil(s * m)`` edges are kept; ties in betweenness are broken by the
    string form of the endpoints, taken in sorted order for undirected
    graphs so the result does not depend on how each edge is stored.

    References
    ----------
    .. [1] Girvan, M., & Newman, M. E. J. (2002). Community structure in
       social and biological networks. *PNAS*, 99(12), 7821-7826.

    Examples
    --------
    >>> import networkx as nx
    >>> from nx_backbone import boolean_filter, edge_betweenness_filter
    >>> G = nx.barbell_graph(3, 0)  # two triangles joined by the bridge (2, 3)
    >>> H = edge_betweenness_filter(G, s=0.1, weight=None)
    >>> sorted(boolean_filter(H, "edge_betweenness_keep").edges())
    [(2, 3)]
    """
    if not 0.0 < s <= 1.0:
        raise ValueError("s must be in (0, 1]")

    if weight is not None:
        _check_weights(G, weight, "edge_betweenness_filter")
    scored = G.copy()

    weights = []
    for u, v, data in G.edges(data=True):
        w = 1.0 if weight is None else float(data[weight])
        # Infinitely long edges must be left out rather than given distance
        # inf: Brandes' algorithm would count all paths of length inf as tied.
        if w > 0 and math.isfinite(edge_length(w)):
            weights.append((u, v, w))
    eb = _edge_betweenness(G, weights)

    n = len(G)
    for u, v, data in scored.edges(data=True):
        score = eb.get(_edge_key(G, u, v), 0.0)
        data["edge_betweenness"] = score / (n * (n - 1)) if n > 1 else 0.0

    m = scored.number_of_edges()
    keep = _ceil_share(s, m)
    ranked_edges = sorted(
        scored.edges(data=True),
        # Rounded, so that rounding errors in the sums do not break ties.
        key=lambda x: (
            float(f"{x[2]['edge_betweenness']:.12g}"),
            *_str_tie_key(scored, x[0], x[1]),
        ),
        reverse=True,
    )
    keep_edges = {_edge_key(scored, u, v) for u, v, _ in ranked_edges[:keep]}
    _mark_kept_edges(scored, keep_edges, "edge_betweenness_keep")
    return scored


# =====================================================================
# 2e. Node-degree filter
# =====================================================================


@not_implemented_for("multigraph")
@_dispatchable
@ignore_self_loops(node_degree_keep=False)
def node_degree_filter(
    G: nx.Graph,
    min_degree: int = 1,
    sides: str = "bipartite",
    only: Hashable | None = None,
) -> nx.Graph:
    """Score nodes and edges by a minimum node-degree criterion.

    Self-loops join no two nodes: they are left out of the calculation and
    are never kept.

    Parameters
    ----------
    G : graph
        A NetworkX graph.
    min_degree : int, optional (default=1)
        Minimum degree required for a node to be retained.
    sides : string, optional (default="bipartite")
        Node attribute that tells the two kinds of nodes apart.  Only used
        with *only*.
    only : optional (default=None)
        For an undirected graph of two kinds of nodes with edges only between
        the kinds: the value of the attribute *sides* of the nodes that
        need the minimum degree, such as editors of at least three articles.
        The other nodes are all retained.
        ``None`` means both kinds, and any other graph.

    Returns
    -------
    H : graph
        A copy of *G* with boolean ``"node_degree_keep"`` on nodes and
        edges.

    Raises
    ------
    ValueError
        If ``min_degree`` is negative; or if no node has the value *only*, or
        the attribute has more than two values.
    NetworkXError
        If *G* is directed, a node has no attribute *sides*, or an edge joins
        two nodes of the same kind, with ``only=``.
    NetworkXNotImplemented
        If *G* is a multigraph.  Collapse parallel edges first with
        :func:`~nx_backbone.multigraph_to_weighted`.

    See Also
    --------
    s_core_backbone : Remove weak nodes repeatedly, by strength.

    References
    ----------
    .. [1] Freeman, L. C. (1978). Centrality in social networks:
       conceptual clarification. *Social Networks*, 1(3), 215-239.

    Examples
    --------
    >>> import networkx as nx
    >>> from nx_backbone import boolean_filter, node_degree_filter
    >>> G = nx.path_graph(4)
    >>> H = node_degree_filter(G, min_degree=2)
    >>> [n for n, keep in H.nodes(data="node_degree_keep") if keep]
    [1, 2]
    >>> sorted(boolean_filter(H, "node_degree_keep").edges())
    [(1, 2)]
    """
    if not min_degree >= 0:  # also refuses NaN
        raise ValueError("min_degree must be >= 0")
    H = G.copy()
    from nx_backbone.statistical import _only_side

    chosen, _ = _only_side(G, sides, only, "node_degree_filter")
    keep_nodes = {
        n
        for n, deg in G.degree()
        if deg >= min_degree or (chosen is not None and n not in chosen)
    }
    for n in H.nodes():
        H.nodes[n]["node_degree_keep"] = n in keep_nodes
    for u, v, data in H.edges(data=True):
        data["node_degree_keep"] = (u in keep_nodes) and (v in keep_nodes)
    return H


# =====================================================================
# s-core -- Eidsaa & Almaas (2013)
# =====================================================================


@not_implemented_for("multigraph")
@_dispatchable(edge_attrs="weight")
def s_core_backbone(
    G: nx.Graph,
    s: float | None = None,
    weight: str = "weight",
    weight_exponent: float = 1.0,
) -> nx.Graph:
    r"""Score nodes and edges by the s-core decomposition.

    The *s-core* of a weighted network is what remains after repeatedly
    removing every node whose strength (sum of link weights) among the nodes
    still present is **not above** a threshold *s* [1]_.  It is the largest set
    of nodes that each have strength :math:`> s` within the set.  The cores are
    nested: a higher threshold gives a subset.

    Each node *i* is scored by the threshold at which it drops out,

    .. math::

        c_i = \max_{S \ni i}\, \min_{j \in S}\, \sum_{k \in S} w_{jk},

    so *i* is in the *s*-core exactly when :math:`c_i > s`.  One pass finds the
    scores for every threshold.  With unit weights they are the core numbers
    of the k-core decomposition.

    Parameters
    ----------
    G : graph
        A NetworkX graph.  The strength of a node in a directed graph is its
        total strength, in plus out (see Notes).
    s : float, optional (default=None)
        Threshold of the core to keep, at least 0.  ``None`` only computes the
        scores.
    weight : string, optional (default="weight")
        Edge attribute key used as the weight.  Weights must be non-negative.
        They are read as 64-bit floats, so whole numbers above ``2**53``
        (about 9e15) are rounded.
    weight_exponent : float, optional (default=1.0)
        Between 0 and 1: how much the weights count compared with the number of
        edges.  With 1 a node needs a high strength, with 0 many edges (the
        k-core), and with a value in between both; see Notes.

    Returns
    -------
    H : graph
        A copy of *G* with the float ``"s_core"`` on nodes, :math:`c_i`, and
        on edges, the smaller score of the two endpoints (the threshold at
        which the edge drops out).  If *s* is given, also a boolean
        ``"s_core_keep"`` on nodes and edges, ``True`` in the *s*-core.

    Raises
    ------
    ValueError
        If *s* is negative or not finite, or *weight_exponent* is
        outside [0, 1].
    NetworkXError
        If an edge has no *weight* attribute or a weight that is negative or
        not finite.
    NetworkXNotImplemented
        If *G* is a multigraph.  Collapse parallel edges first with
        :func:`~nx_backbone.multigraph_to_weighted`.

    See Also
    --------
    node_degree_filter : One pass over the degrees, without repeating.
    networkx.algorithms.core.core_number : The unweighted decomposition.

    Notes
    -----
    **The threshold is strict.**  A node whose remaining strength equals *s*
    is removed, whereas a node is in the *k*-core if its remaining degree is
    *at least k*.  With unit weights and an integer *s*, the *s*-core is
    therefore the *(s + 1)*-core of :func:`networkx.algorithms.core.k_core`.
    ``threshold_filter(H, "s_core", t, mode="above")`` keeps
    :math:`c \ge t`, the convention of the *k*-core: at a value of *t* that is
    itself a score, it keeps the nodes that ``s=t`` removes.

    **Rounding.**  Strengths are added and subtracted in exact integer
    arithmetic and rounded once, at the end, so no error builds up and the
    scores do not depend on the order of nodes or edges.  A weight such as 0.1
    still is not exactly one tenth: a score within a relative ``1e-9`` of *s*
    counts as equal to it, and the node is removed.

    **Conventions.**  Self-loops do not count towards the strength: a node is
    not held in a core by a link to itself.  An isolated node has score 0 and
    is in no *s*-core.  In a directed graph both the links a node sends and
    those it receives count, as in
    :func:`networkx.algorithms.core.core_number` and
    :func:`node_degree_filter`; the scores are those of the undirected graph
    with the weights of both directions summed.

    A score is a strength *within a core*, so it is at most the node's
    strength: a hub whose links all go to weak nodes has a low score.  Two
    nodes joined by a very heavy link have a score of at least its weight and
    can form the innermost core on their own.  Use
    ``weight_exponent=0.5`` to prevent it.

    **Edges and weights together** (``weight_exponent=``).  Opsahl et al. [2]_
    combine the number of edges :math:`k_i` of a node with its strength
    :math:`s_i`.  With :math:`\alpha` for *weight_exponent*, the value

    .. math::

        k_i^{1 - \alpha}\, s_i^{\alpha}
        = k_i \left(\frac{s_i}{k_i}\right)^{\alpha}

    takes the place of the strength: the number of edges times a power of their
    mean weight.  Only edges to nodes still present count.  Garas et al. [3]_
    use a similar combination for a core decomposition.  A threshold *s* means
    something else for each exponent.  In [2]_ the exponent can also be above
    1, but the value can then rise when a node loses a weak edge, and cores are
    no longer defined.

    In simulations, a core of 20 nodes was hidden among 150 (8 networks per
    row, the best :math:`F_1` over all cuts):

    ====================================== ========= ============= =========
    Exponent                                    0         0.5           1
    ====================================== ========= ============= =========
    dense core with heavier edges             0.98       1.00         1.00
    and a few very heavy edges elsewhere      0.98       1.00         0.81
    and weak hubs elsewhere                   0.54       1.00         1.00
    core visible in the weights only          0.24       0.28         0.39
    ====================================== ========= ============= =========

    References
    ----------
    .. [1] Eidsaa, M., & Almaas, E. (2013). s-core network decomposition: A
       generalization of k-core analysis to weighted networks. *Physical
       Review E*, 88(6), 062819.
    .. [2] Opsahl, T., Agneessens, F., & Skvoretz, J. (2010). Node centrality
       in weighted networks: Generalizing degree and shortest paths. *Social
       Networks*, 32(3), 245-251.
    .. [3] Garas, A., Schweitzer, F., & Havlin, S. (2012). A k-shell
       decomposition method for weighted networks. *New Journal of Physics*,
       14, 083030.

    Examples
    --------
    A triangle of strong links with a chain hanging off it.  Node 3 has
    strength 5, but 1 of it comes from node 4, which drops out first:

    >>> import networkx as nx
    >>> from nx_backbone import boolean_filter, s_core_backbone
    >>> G = nx.Graph()
    >>> G.add_weighted_edges_from(
    ...     [(0, 1, 3), (0, 2, 3), (1, 2, 3), (2, 3, 4), (3, 4, 1)]
    ... )
    >>> H = s_core_backbone(G, s=4)
    >>> dict(H.nodes(data="s_core"))
    {0: 6.0, 1: 6.0, 2: 6.0, 3: 4.0, 4: 1.0}
    >>> [v for v, keep in H.nodes(data="s_core_keep") if keep]
    [0, 1, 2]
    >>> sorted(boolean_filter(H, "s_core_keep").edges())
    [(0, 1), (0, 2), (1, 2)]

    A pair with one very heavy edge is the innermost core, unless the number
    of edges counts too:

    >>> G.add_edge(8, 9, weight=7)
    >>> [max(d, key=d.get) for x in (1, 0.5)
    ...  for d in [dict(s_core_backbone(G, weight_exponent=x).nodes(data="s_core"))]]
    [8, 0]
    """
    _check_weights(G, weight, "s_core_backbone", sign="nonnegative")
    if s is not None and not 0 <= s < math.inf:
        raise ValueError(f"s must be a finite, non-negative number, got {s!r}")
    if not 0 <= weight_exponent <= 1:
        raise ValueError(
            f"weight_exponent must be between 0 and 1, got {weight_exponent!r}"
        )
    H = G.copy()
    core = _s_core_numbers(G, weight, weight_exponent)
    nx.set_node_attributes(H, core, "s_core")
    for u, v, data in H.edges(data=True):
        data["s_core"] = min(core[u], core[v])
    if s is not None:
        for data in chain(H.nodes.values(), H.edges.values()):
            c = data["s_core"]
            data["s_core_keep"] = c > s and not math.isclose(c, s, rel_tol=1e-9)
    return H


def _s_core_numbers(G, weight, exponent=1.0):
    """``{node: threshold at which it drops out}`` by peeling with a heap.

    Always removes a node of smallest remaining strength; its score is the
    largest strength removed so far (Batagelj and Zaversnik's algorithm for
    core numbers, with a heap in place of degree buckets).  With an *exponent*
    below 1, the degree of Opsahl et al. (2010) takes the place of the strength.
    """
    # A float is an integer over a power of two.  Over the common denominator
    # the weights are integers, and adding and subtracting them is exact.
    ratios = {
        (u, v): float(w).as_integer_ratio()
        for u, v, w in G.edges(data=weight)
        if u != v
    }
    scale = max((den for _, den in ratios.values()), default=1)

    index = {v: i for i, v in enumerate(G)}
    neighbors = [{} for _ in index]
    n_edges = [{} for _ in index]  # 2 for reciprocal directed edges
    for (u, v), (num, den) in ratios.items():
        i, j, w = index[u], index[v], num * (scale // den)
        # Reciprocal directed edges add up.
        neighbors[i][j] = neighbors[i].get(j, 0) + w
        neighbors[j][i] = neighbors[j].get(i, 0) + w
        n_edges[i][j] = n_edges[j][i] = n_edges[i].get(j, 0) + 1

    strength = [sum(nbrs.values()) for nbrs in neighbors]
    degree = [sum(counts.values()) for counts in n_edges]

    def value(i):
        """What node *i* is ranked by; exact for ``exponent=1``."""
        if exponent == 1:
            return strength[i]
        return degree[i] ** (1 - exponent) * (strength[i] / scale) ** exponent

    values = [value(i) for i in range(len(strength))]
    heap = [(x, i) for i, x in enumerate(values)]
    heapq.heapify(heap)
    level = 0
    core = [None] * len(strength)
    while heap:
        x, i = heapq.heappop(heap)
        if core[i] is not None or x != values[i]:
            continue  # an outdated entry
        level = max(level, x)
        core[i] = level / scale if exponent == 1 else float(level)
        for j, w in neighbors[i].items():
            if core[j] is None:
                strength[j] -= w
                degree[j] -= n_edges[i][j]
                values[j] = value(j)
                heapq.heappush(heap, (values[j], j))
    return dict(zip(G, core, strict=True))


# =====================================================================
# 3. High salience skeleton -- Grady et al. (2012)
# =====================================================================


def _inverse_lengths(G, weight):
    """``(tails, heads, lengths)`` with length ``1 / weight``, or None (see _paths)."""
    from nx_backbone import _paths

    edges = ((u, v, edge_length(w)) for u, v, w in G.edges(data=weight) if u != v)
    try:
        return _paths.length_arrays(G, edges)
    except _paths.NotComputable:
        return None


def _tree_shares(G, root, weight):
    """Yield ``(node, predecessor, share)`` for the shortest-path tree of *root*.

    Equally good predecessors get equal shares, which add up to 1.
    """

    def distance(u, v, data):
        return edge_length(data[weight])

    pred, dist = nx.dijkstra_predecessor_and_distance(G, root, weight=distance)
    reached = set()
    for node, d in dist.items():  # in the order the search finalized them
        preds = [p for p in pred[node] if dist[p] < d] or [
            p for p in pred[node] if p in reached
        ]
        reached.add(node)
        for p in preds:  # none for the root
            yield node, p, 1.0 / len(preds)


def _tree_credit(G, weight):
    """For every edge, the sum of its shares over the trees of all roots."""
    import numpy as np

    from nx_backbone._paths import distances_from_each

    keys = [_edge_key(G, u, v) for u, v in G.edges() if u != v]
    position = {key: e for e, key in enumerate(keys)}
    credit = np.zeros(len(keys))

    def add(root):
        for node, p, share in _tree_shares(G, root, weight):
            credit[position[_edge_key(G, node, p)]] += share

    arrays = _inverse_lengths(G, weight)
    if arrays is None:
        for root in G:
            add(root)
    else:
        tails, heads, lengths = arrays
        n = len(G)
        for root, dist in zip(G, distances_from_each(n, *arrays), strict=True):
            # Is the edge the last step of a shortest path from the root?
            with np.errstate(over="ignore"):  # too long for a double: infinite
                last = dist[tails] + lengths == dist[heads]
            last &= dist[tails] < dist[heads]
            n_preds = np.bincount(heads[last], minlength=n)
            if np.count_nonzero(n_preds) < np.count_nonzero(np.isfinite(dist)) - 1:
                add(root)  # an edge is too short to change a distance
                continue
            (steps,) = np.nonzero(last)
            credit[steps % len(keys)] += 1.0 / n_preds[heads[steps]]
    return dict(zip(keys, credit.tolist(), strict=True))


@not_implemented_for("directed")
@not_implemented_for("multigraph")
@_dispatchable(edge_attrs="weight")
def high_salience_skeleton(G: nx.Graph, weight: str = "weight") -> nx.Graph:
    """Compute edge salience from shortest-path tree participation.

    For every node *r*, a shortest-path tree rooted at *r* is computed
    (using inverse weights as distances).  The salience of an edge is the
    fraction of these trees that contain it [1]_.  The salience is stored
    as the ``"salience"`` edge attribute on the returned graph.

    Parameters
    ----------
    G : graph
        An undirected NetworkX graph.  All weights must be positive.
    weight : string, optional (default="weight")
        Edge attribute key used as the weight.  All weights must be positive.

    Returns
    -------
    H : graph
        A copy of *G* with an additional ``"salience"`` edge attribute
        whose value lies in [0, 1].

    Raises
    ------
    NetworkXError
        If an edge has no *weight* attribute or a weight that is not positive
        and finite.
    NetworkXNotImplemented
        If *G* is directed or a multigraph.  Collapse parallel edges first
        with :func:`~nx_backbone.multigraph_to_weighted`.

    See Also
    --------
    metric_backbone : Every edge that is itself a shortest path.
    edge_betweenness_filter : Rank edges by the shortest paths through them.
    glab_filter : A test of shortest-path involvement.

    Notes
    -----
    Grady et al. use one shortest-path tree per root.  When a node *x* is
    reached from the root by several equally short paths through *k*
    different predecessors, the tree is not unique; here each of those
    *k* tree edges receives credit ``1/k`` for that root.  This equals
    the expected salience when every node picks one of its shortest-path
    predecessors uniformly at random, and it does not depend on node
    order.  Consequently every root contributes exactly one unit of
    credit per node it reaches, and for a connected graph on *n* nodes the
    saliences sum to ``n - 1``.  Exact ties are detected with
    floating-point equality of path lengths.  When an edge is so short that
    adding it does not change a path length in floating point (weights that
    differ by a factor of about 1e16), both of its ends are equally far from
    the root; a predecessor then counts only if it is strictly closer to the
    root, or, if none is, if the search reached it first.

    netbone's ``high_salience_skeleton`` credits the one path Dijkstra returns
    instead of splitting the credit, so the two agree exactly on edges never
    involved in a tie and otherwise differ by at most the tied share (up to
    0.43 on the karate club, whose integer weights produce many ties).

    References
    ----------
    .. [1] Grady, D., Thiemann, C., & Brockmann, D. (2012). Robust
       classification of salient links in complex networks. *Nature
       Communications*, 3, 864.

    Examples
    --------
    >>> import networkx as nx
    >>> from nx_backbone import high_salience_skeleton, threshold_filter
    >>> G = nx.les_miserables_graph()
    >>> H = high_salience_skeleton(G)
    >>> backbone = threshold_filter(H, "salience", 0.5, mode="above")
    >>> backbone.number_of_edges() <= H.number_of_edges()
    True
    """
    _check_weights(G, weight, "high_salience_skeleton", sign="positive")
    H = G.copy()
    n = G.number_of_nodes()
    credit = _tree_credit(G, weight)
    for u, v, data in H.edges(data=True):
        # A self-loop is in no tree.
        data["salience"] = credit.get(_edge_key(G, u, v), 0.0) / n

    return H


# =====================================================================
# 4/5. Metric & ultrametric backbones -- Simas et al. (2021)
# =====================================================================


@not_implemented_for("directed")
@not_implemented_for("multigraph")
@_dispatchable(edge_attrs="weight")
def metric_backbone(G: nx.Graph, weight: str = "weight") -> nx.Graph:
    """Extract the metric backbone using sum-of-distances shortest paths.

    An edge *(u, v)* is in the metric backbone if and only if its direct
    distance (the inverse of its weight) equals the shortest-path
    distance between *u* and *v* computed over the full graph.

    Parameters
    ----------
    G : graph
        An undirected NetworkX graph.
    weight : string, optional (default="weight")
        Edge attribute key used as the weight.  All weights must be
        positive.

    Returns
    -------
    H : graph
        A copy of *G* with boolean ``"metric_keep"`` on each edge.

    Raises
    ------
    NetworkXError
        If an edge has no *weight* attribute or a weight that is not positive
        and finite.
    NetworkXNotImplemented
        If *G* is directed or a multigraph.  Collapse parallel edges first
        with :func:`~nx_backbone.multigraph_to_weighted`.

    See Also
    --------
    ultrametric_backbone : A smaller backbone, from the weakest link of a path.
    spanner_backbone : Allow distances to grow by a set factor.
    high_salience_skeleton : Score edges by their part in shortest-path trees.

    Notes
    -----
    Distances are compared with a relative tolerance of ``1e-9`` so that
    an edge tied with an alternative path is kept regardless of rounding.
    Self-loops are never on a shortest path and are never kept.

    References
    ----------
    .. [1] Simas, T., Correia, R. B., & Rocha, L. M. (2021). The distance
       backbone of complex networks. *J. Complex Netw.*, 9, cnab021.

    Examples
    --------
    >>> import networkx as nx
    >>> from nx_backbone import boolean_filter, metric_backbone
    >>> G = nx.les_miserables_graph()
    >>> H = metric_backbone(G)
    >>> backbone = boolean_filter(H, "metric_keep")
    >>> backbone.number_of_edges() <= H.number_of_edges()
    True
    """
    return _distance_backbone(G, weight=weight, ultrametric=False)


@not_implemented_for("directed")
@not_implemented_for("multigraph")
@_dispatchable(edge_attrs="weight")
def ultrametric_backbone(G: nx.Graph, weight: str = "weight") -> nx.Graph:
    """Extract the ultrametric backbone using max-distance (minimax) paths.

    An edge *(u, v)* is in the ultrametric backbone if its direct
    distance is no greater than the minimax path distance between *u*
    and *v* (the path that minimizes the maximum edge distance along
    the path).

    Parameters
    ----------
    G : graph
        An undirected NetworkX graph.
    weight : string, optional (default="weight")
        Edge attribute key used as the weight.  All weights must be
        positive.

    Returns
    -------
    H : graph
        A copy of *G* with boolean ``"ultrametric_keep"`` on each edge.

    Raises
    ------
    NetworkXError
        If an edge has no *weight* attribute or a weight that is not positive
        and finite.
    NetworkXNotImplemented
        If *G* is directed or a multigraph.  Collapse parallel edges first
        with :func:`~nx_backbone.multigraph_to_weighted`.

    See Also
    --------
    metric_backbone : A larger backbone, from sums of distances.
    maximum_spanning_tree_backbone : One of the trees that this backbone unites.

    Notes
    -----
    Distances are compared with a relative tolerance of ``1e-9``.
    Self-loops are never kept.

    References
    ----------
    .. [1] Simas, T., Correia, R. B., & Rocha, L. M. (2021). The distance
       backbone of complex networks. *J. Complex Netw.*, 9, cnab021.

    Examples
    --------
    >>> import networkx as nx
    >>> from nx_backbone import boolean_filter, ultrametric_backbone
    >>> G = nx.les_miserables_graph()
    >>> H = ultrametric_backbone(G)
    >>> backbone = boolean_filter(H, "ultrametric_keep")
    >>> backbone.number_of_edges() <= H.number_of_edges()
    True
    """
    return _distance_backbone(G, weight=weight, ultrametric=True)


def _shortest_edges(G, weight):
    """The edges that are as short as the shortest path between their ends."""
    import numpy as np

    from nx_backbone._paths import distances_from_each

    arrays = _inverse_lengths(G, weight)
    if arrays is None:

        def distance(u, v, data):
            return edge_length(data[weight])

        dist = {
            u: nx.single_source_dijkstra_path_length(G, u, weight=distance) for u in G
        }
        return {
            _edge_key(G, u, v)
            for u, v, w in G.edges(data=weight)
            if u != v and math.isclose(edge_length(w), dist[u][v], rel_tol=1e-9)
        }

    nodes, m = list(G), len(arrays[0]) // 2
    tails, heads, lengths = (x[:m] for x in arrays)  # each edge once
    order = np.argsort(tails, kind="stable")
    starts = np.searchsorted(tails[order], np.arange(len(G) + 1))
    keep = set()
    for i, dist in enumerate(distances_from_each(len(G), *arrays)):
        for e in order[starts[i] : starts[i + 1]]:
            if math.isclose(lengths[e], dist[heads[e]], rel_tol=1e-9):
                keep.add(_edge_key(G, nodes[i], nodes[heads[e]]))
    return keep


def _umst_edges(G, length, rel_tol=0.0):
    """The edges that are in some minimum spanning forest of *G*.

    ``length`` maps every edge ``frozenset((u, v))`` to its length, without
    self-loops.  An edge is in some minimum spanning forest if and only if shorter
    edges do not connect its ends.  With *rel_tol*, an edge counts as shorter only if
    the difference is larger than that share.  The result does not depend on the
    order of the nodes and edges.
    """
    ordered = sorted(length.items(), key=operator.itemgetter(1))
    joined = UnionFind(G)
    kept, i = set(), 0
    for e, x in ordered:
        while ordered[i][1] < x and not math.isclose(ordered[i][1], x, rel_tol=rel_tol):
            joined.union(*ordered[i][0])
            i += 1
        u, v = e
        if joined[u] != joined[v]:
            kept.add(e)
    return kept


def _distance_backbone(G, weight="weight", ultrametric=False):
    """Shared helper for metric and ultrametric backbones."""
    func_name = "ultrametric_backbone" if ultrametric else "metric_backbone"
    _check_weights(G, weight, func_name, sign="positive")
    H = G.copy()

    if ultrametric:
        lengths = {
            frozenset((u, v)): edge_length(w)
            for u, v, w in G.edges(data=weight)
            if u != v
        }
        keep_edges = _umst_edges(G, lengths, rel_tol=1e-9)
    else:
        keep_edges = _shortest_edges(G, weight)

    keep_attr = "ultrametric_keep" if ultrametric else "metric_keep"
    _mark_kept_edges(H, keep_edges, keep_attr)
    return H


# =====================================================================
# 5b. Greedy spanner -- Althöfer et al. (1993)
# =====================================================================


@not_implemented_for("multigraph")
@_dispatchable(edge_attrs="weight")
def spanner_backbone(
    G: nx.Graph, stretch: float = 2.0, weight: str = "weight"
) -> nx.Graph:
    """Extract a greedy spanner, in which no path is more than *stretch* times longer.

    The length of an edge is the inverse of its weight, as in
    :func:`~nx_backbone.metric_backbone`.  The edges are visited from the
    shortest (strongest) to the longest, and an edge is kept unless the edges
    kept so far already connect its endpoints by a path of at most *stretch*
    times its own length [1]_ [2]_.  Where the metric backbone preserves every
    shortest-path distance exactly, this trades accuracy for size, with a
    guarantee.

    Parameters
    ----------
    G : graph
        A NetworkX graph, directed or undirected.
    stretch : float, optional (default=2.0)
        The largest factor by which a distance may grow, at least 1.
        ``math.inf`` only preserves which nodes are connected.
    weight : string, optional (default="weight")
        Edge attribute key used as the weight.  All weights must be
        positive.

    Returns
    -------
    H : graph
        A copy of *G* with boolean ``"spanner_keep"`` on each edge.

    Raises
    ------
    ValueError
        If *stretch* is not a number of at least 1.
    NetworkXError
        If an edge has no *weight* attribute or a weight that is not positive
        and finite.
    NetworkXNotImplemented
        If *G* is a multigraph.  Collapse parallel edges first with
        :func:`~nx_backbone.multigraph_to_weighted`.

    See Also
    --------
    metric_backbone : Keep every edge that is a shortest path.
    maximum_spanning_tree_backbone : The smallest connected backbone.
    networkx.algorithms.sparsifiers.spanner : A faster randomized algorithm
        that keeps more edges.

    Notes
    -----
    **Guarantee.**  Every distance in the backbone is at most *stretch* times
    the distance in *G*, and pairs that are connected stay connected.  It is
    enough to check the edges: on a shortest path of *G*, each edge that was
    dropped has a replacement at most *stretch* times as long.

    **Between the metric backbone and a spanning tree.**  At ``stretch=1`` all
    distances are preserved exactly.  The kept edges are then those of
    :func:`~nx_backbone.metric_backbone` without the edges that tie with
    another path.  With ``stretch=math.inf`` an undirected graph is reduced to
    a maximum spanning forest.  For any *stretch*, the backbone of an
    undirected graph contains such a forest ([1]_, Lemma 4).  The backbones
    for increasing values of *stretch* are not always nested.

    **The guarantee in practice.**  It limits the worst case, not the average.
    The comparison is a maximum spanning tree plus the strongest other edges, with the same number of edges as the backbone at
    ``stretch=2``.  On Les Misérables and on a random graph (100 nodes, 1,486
    edges, lognormal weights) the mean stretch over all pairs of nodes was no
    better (1.14 against 1.12, and 1.08 for both), but the largest was 2.0
    instead of 3.0.  On 300 points in the plane joined to their near
    neighbors, with weight 1 / distance, the mean was 1.19 against 2.02 and
    the largest 2.0 against 25: there the strongest edges are redundant local
    ones.

    **Size.**  For an undirected graph with *n* nodes and an odd *stretch* of
    :math:`2k - 1`, the backbone has no cycle of :math:`2k` or fewer edges and
    therefore :math:`O(n^{1 + 1/k})` edges [2]_.  A connected planar graph, such
    as many road networks, keeps fewer than :math:`(n - 1)(1 + 1/t)` edges at a
    *stretch* of :math:`2t + 1` ([1]_, Theorem 2): fewer than two per node
    at 3.  The greedy result is not always the smallest spanner of a given
    graph [2]_.

    **Directed graphs.**  Distances follow the direction of the edges and the
    guarantee is the same, but the size bound does not hold: if every edge
    goes from one half of the nodes to the other, no edge can replace another
    and all are kept at any *stretch*.

    **Ties.**  Edges of equal weight are visited in the order of the string
    form of their endpoints, so the result does not depend on the order of
    nodes and edges, provided the nodes have distinct string forms.  Which of
    several tied edges is kept is still arbitrary and can change if the nodes
    are renamed.  With small integer weights there are many ties: over 50 random
    relabelings of Les Misérables, where 97 of the 254 weights are 1, the
    backbone at ``stretch=2`` had 83 to 92 edges and shared 79% of them on
    average with the original one.  The guarantee holds for all of them.
    Lengths are compared with a relative tolerance of
    ``1e-9``, as in :func:`~nx_backbone.metric_backbone`: a path that equals
    the limit up to rounding replaces the edge.  Self-loops are never on a
    shortest path and are never kept.

    **Cost.**  One bidirectional Dijkstra search per edge, which stops at the
    length limit.  The searches usually end after a few nodes: a
    scale-free graph with 20,000 nodes and 100,000 edges took about 20
    seconds.

    References
    ----------
    .. [1] Althöfer, I., Das, G., Dobkin, D., Joseph, D., & Soares, J. (1993).
       On sparse spanners of weighted graphs. *Discrete & Computational
       Geometry*, 9, 81-100.
    .. [2] Ahmed, R., Bodwin, G., Sahneh, F. D., Hamm, K., Latifi Jebelli,
       M. J., Kobourov, S., & Spence, R. (2020). Graph spanners: A tutorial
       review. *Computer Science Review*, 37, 100253.

    Examples
    --------
    The edge between 0 and 2 has length 1.  The path through 1 has length
    1/4 + 1/2, which replaces it even at ``stretch=1``.  The edge between 0
    and 3 has length 1/2, and the path through 2 has length 7/4, 3.5 times as
    long:

    >>> import networkx as nx
    >>> from nx_backbone import boolean_filter, spanner_backbone
    >>> G = nx.Graph()
    >>> G.add_weighted_edges_from([(0, 1, 4), (1, 2, 2), (0, 2, 1), (2, 3, 1)])
    >>> G.add_edge(0, 3, weight=2)
    >>> sorted(boolean_filter(spanner_backbone(G, stretch=1), "spanner_keep").edges())
    [(0, 1), (0, 3), (1, 2), (2, 3)]

    The backbone of Les Misérables shrinks as the limit grows:

    >>> G = nx.les_miserables_graph()
    >>> for stretch in (1, 1.5, 2, 3):
    ...     H = spanner_backbone(G, stretch=stretch)
    ...     print(stretch, boolean_filter(H, "spanner_keep").number_of_edges())
    1 157
    1.5 118
    2 86
    3 76
    """
    try:
        valid = not isinstance(stretch, bool) and stretch >= 1
    except TypeError:
        valid = False
    if not valid:  # also NaN, which fails every comparison
        raise ValueError(f"stretch must be a number of at least 1, got {stretch!r}")
    _check_weights(G, weight, "spanner_backbone", sign="positive")

    lengths = [
        (edge_length(data[weight]), _str_tie_key(G, u, v), u, v)
        for u, v, data in G.edges(data=True)
        if u != v
    ]
    lengths.sort(key=lambda e: e[:2])
    succ: dict = {node: {} for node in G}
    pred: dict = {node: {} for node in G} if G.is_directed() else succ
    keep_edges = set()
    for length, _, u, v in lengths:
        if not _path_within(succ, pred, u, v, stretch * length * (1 + 1e-9)):
            succ[u][v] = pred[v][u] = length
            keep_edges.add(_edge_key(G, u, v))

    H = G.copy()
    _mark_kept_edges(H, keep_edges, "spanner_keep")
    return H


def _path_within(succ, pred, source, target, limit):
    """Whether a path of length at most *limit* leads from *source* to *target*.

    *succ* and *pred* map each node to ``{neighbor: length}`` along and against
    the direction of the edges (the same object for an undirected graph).
    Bidirectional Dijkstra search that gives up once the two searches together
    have covered *limit*.
    """
    dist = ({source: 0.0}, {target: 0.0})
    # Heaps of (distance, counter, node): the counter avoids comparing nodes.
    heaps = ([(0.0, 0, source)], [(0.0, 0, target)])
    counter = itertools.count(1)
    while heaps[0] and heaps[1] and heaps[0][0][0] + heaps[1][0][0] <= limit:
        side = 0 if len(heaps[0]) <= len(heaps[1]) else 1
        near, far, heap = dist[side], dist[1 - side], heaps[side]
        d, _, node = heapq.heappop(heap)
        if d > near[node]:
            continue  # reached by a shorter path since it was pushed
        for nbr, length in (pred if side else succ)[node].items():
            total = d + length
            if total <= limit and total < near.get(nbr, math.inf):
                if nbr in far and total + far[nbr] <= limit:
                    return True
                near[nbr] = total
                heapq.heappush(heap, (total, next(counter), nbr))
    return False


# =====================================================================
# 6. Doubly stochastic filter -- Slater (2009)
# =====================================================================


@not_implemented_for("directed")
@not_implemented_for("multigraph")
@_dispatchable(edge_attrs="weight")
@ignore_self_loops(ds_weight=0.0, ds_keep=False)
def doubly_stochastic_filter(
    G: nx.Graph,
    weight: str = "weight",
    max_iter: int = 1000,
    tol: float = 1e-8,
    smoothing: float = 0.0,
) -> nx.Graph:
    r"""Compute the doubly-stochastic backbone via Sinkhorn-Knopp normalization.

    Implements both stages of Slater's two-stage algorithm [1]_ [2]_.  The
    first stage transforms the adjacency matrix into a doubly stochastic
    matrix via iterative Sinkhorn-Knopp normalization and stores the
    normalized weight as the ``"ds_weight"`` edge attribute.  The second
    stage adds edges in descending ``ds_weight`` order to an initially
    edgeless graph until it is connected, and flags the edges it added with
    the boolean ``"ds_keep"`` edge attribute.

    Parameters
    ----------
    G : graph
        An undirected NetworkX graph.
    weight : string, optional (default="weight")
        Edge attribute key used as the weight.  Weights must be
        non-negative.
    max_iter : int, optional (default=1000)
        Maximum number of Sinkhorn-Knopp iterations.
    tol : float, optional (default=1e-8)
        Convergence tolerance on the row and column sums.  The second stage
        also treats ``ds_weight`` values that differ by at most *tol* as
        tied.
    smoothing : float, optional (default=0.0)
        Pseudocount added to every off-diagonal cell of the weighted
        adjacency matrix, including node pairs without an edge, before
        Sinkhorn-Knopp.  A positive value makes every matrix with at least
        two nodes scalable, so the iteration converges on trees and sparse
        networks where it otherwise does not.  It also changes the scores:
        part of each node's unit row sum goes to non-edges.  Choose it small
        relative to the weights; ``netbone`` uses ``1e-4``.  ``0`` (the
        default) leaves the matrix unchanged.

    Returns
    -------
    H : graph
        A copy of *G* with two additional edge attributes:
        ``"ds_weight"`` (doubly-stochastic normalized weight) and
        ``"ds_keep"`` (``True`` for the edges of the backbone found by the
        second stage).  Use ``boolean_filter(H, "ds_keep")`` to extract
        that backbone, or ``threshold_filter`` / ``fraction_filter`` on
        ``"ds_weight"`` for a different cut.

    Raises
    ------
    NetworkXError
        If an edge has no *weight* attribute or a weight that is negative or
        not finite.
    ValueError
        If *smoothing* is negative or not finite, *max_iter* is below 1, or
        *tol* is negative.
    NetworkXNotImplemented
        If *G* is directed or a multigraph.  Collapse parallel edges first
        with :func:`~nx_backbone.multigraph_to_weighted`.

    Warns
    -----
    RuntimeWarning
        If the iteration does not converge within *max_iter* steps.  This
        happens when the weighted adjacency matrix cannot be scaled to a
        doubly stochastic matrix (it lacks *total support*), for example
        for trees such as a path on three nodes or any graph in which two
        leaves hang off the same node, or when convergence is too slow
        (common for sparse real networks with low-degree nodes).  ``"ds_weight"`` then
        holds the last iterate, which is not doubly stochastic, and
        ``"ds_keep"`` is computed from it (see Notes).  Unlike
        :func:`~nx_backbone.ecm_filter`, this function does not raise,
        because many sparse networks have no exact solution.

    See Also
    --------
    boolean_filter : Keep the edges flagged ``ds_keep``.
    threshold_filter : Cut ``ds_weight`` at a chosen value instead.

    Notes
    -----
    Isolated nodes (all-zero rows) are ignored when checking convergence.

    **Symmetry.**  Sinkhorn-Knopp alternates row and column scaling, so its
    iterate is :math:`D = \operatorname{diag}(r) A \operatorname{diag}(c)`
    with :math:`r \neq c` in general.  ``ds_weight`` is the geometric mean
    :math:`\sqrt{D_{uv} D_{vu}}`, which is the symmetric scaling
    :math:`\operatorname{diag}(x) A \operatorname{diag}(x)` with
    :math:`x = \sqrt{r c}`.  When the iteration converges this equals the
    (symmetric, unique) doubly stochastic limit, so converged results are
    unchanged; when it does not, it makes ``ds_weight`` independent of the
    orientation in which an edge happens to be stored, and therefore of node
    insertion order.

    **Smoothing.**  A matrix can be scaled to a doubly stochastic one only if
    it has *total support*.  Adding a pseudocount :math:`\epsilon` to every
    off-diagonal cell gives every matrix with at least two nodes that
    property, so Sinkhorn-Knopp converges.  The scores then describe
    :math:`A + \epsilon (J - I)`, where :math:`J` is the all-ones matrix:
    each node's row sums to one over all other nodes, not only its
    neighbors, so ``ds_weight`` summed over a node's edges is below one.
    Smoothing therefore trades exactness for convergence; keep
    :math:`\epsilon` small compared with the weights.  Self-loops are left out
    of the matrix: they get a ``ds_weight`` of 0 and are never kept.

    **Second stage.**  Slater [2]_ (Sec. III.B) thresholds the doubly
    stochastic matrix at progressively lower values; as the threshold falls,
    larger and larger strong components of the resulting (0,1) graphs
    appear, a variant of single-linkage clustering.  The backbone is the
    graph at the threshold where all nodes first form a single strong
    component ([1]_; [2]_, Sec. V).  For the symmetric matrix of an
    undirected graph a strong component is a connected component, so
    ``ds_keep`` marks the edges with ``ds_weight`` at or above the largest
    threshold at which the graph is connected.  Details:

    * **Ties.**  Neither paper discusses ties.  Because the rule is a
      threshold, edges with equal ``ds_weight`` are added together, so
      ``ds_keep`` does not depend on node or edge insertion order and may
      include more edges than a spanning tree needs.  ``ds_weight`` is only
      accurate to about *tol*, so each step adds every remaining edge whose
      ``ds_weight`` is within *tol* of the largest remaining value.  For
      example, the doubly stochastic constraint forces disjoint edges of a
      4-clique to have equal values, which Sinkhorn-Knopp reproduces only
      to within *tol*.
    * **Disconnected input.**  Slater recommends analyzing the components
      of a network that is not strongly connected independently ([2]_,
      Sec. III.C), so the stopping rule is applied to each connected
      component separately: each gets its own threshold and its own
      spanning connection.  Edges with ``ds_weight`` exactly 0 are not
      links: they never get ``ds_keep=True`` and do not join components.
      Isolated nodes and single-node components have no ``ds_keep`` edges.
    * **Non-convergence.**  When the matrix cannot be scaled, unsupported
      entries of the last iterate shrink toward 0, possibly underflowing to
      exactly 0, which can split a component.  Joining a component then
      often needs these near-zero entries, so ``ds_keep`` may contain most
      of the edges.  On Les Misérables (no convergence) it keeps 220 of 254
      edges.
    * **Directed graphs** are not supported.  Slater's rule for them is
      strong, not weak, connectivity.

    **Differences from netbone.**  The ``doubly_stochastic`` function of
    the ``netbone`` package (v0.2.3), which Yassin et al. (2025) use,
    stops when the whole graph is one connected component.  It differs from
    this function as follows:

    * It adds ``1e-4`` to every cell of the matrix, including non-edges,
      before Sinkhorn-Knopp, so it converges where this function warns, and
      its scores differ.  ``smoothing=1e-4`` reproduces that step, though
      not netbone's matrix construction (next item).
    * It builds the matrix from the edge list in one direction (rows are
      sources, columns are targets) rather than from the symmetric
      adjacency matrix, and then drops edges whose listed source sorts
      after their target.  On Les Misérables this drops 153 of 254 edges.
    * It adds one edge at a time, breaking ties by the order of a pandas
      sort, rather than whole tie levels.
    * It has no per-component stopping rule.  If the graph never becomes
      connected (a disconnected input, or edges it dropped), it marks every
      edge as part of the backbone.

    Given netbone's own scores on Zachary's karate club, this second stage
    selects the same 55 edges as netbone.

    References
    ----------
    .. [1] Slater, P. B. (2009). A two-stage algorithm for extracting
       the multiscale backbone of complex weighted networks. *PNAS*,
       106(26), E66.
    .. [2] Slater, P. B. (2010). Multiscale network reduction methodologies:
       Bistochastic and disparity filtering of human migration flows
       between 3,000+ U. S. counties. arXiv:0907.2393v6.

    Examples
    --------
    >>> import networkx as nx
    >>> from nx_backbone import (
    ...     boolean_filter,
    ...     doubly_stochastic_filter,
    ...     threshold_filter,
    ... )
    >>> G = nx.complete_graph(4)
    >>> weights = dict(zip(G.edges(), [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]))
    >>> nx.set_edge_attributes(G, weights, "weight")
    >>> H = doubly_stochastic_filter(G)
    >>> row_sum = sum(d["ds_weight"] for _, _, d in H.edges(0, data=True))
    >>> round(row_sum, 6)
    1.0
    >>> backbone = threshold_filter(H, "ds_weight", 0.36, mode="above")
    >>> sorted(backbone.edges())
    [(0, 3), (1, 2)]

    The second stage adds edges until the backbone is connected.  Here every
    node already has strength 100, so ``ds_weight`` is ``weight / 100``.
    A cut at 0.3 misses the bridge ``("c", "d")``, while ``ds_keep``
    includes it and leaves out the weaker link ``("a", "e")``:

    >>> G = nx.Graph()
    >>> G.add_weighted_edges_from(
    ...     [("a", "b", 60), ("e", "f", 60), ("b", "c", 40), ("d", "f", 40),
    ...      ("a", "c", 35), ("d", "e", 35), ("c", "d", 25), ("a", "e", 5)]
    ... )
    >>> H = doubly_stochastic_filter(G)
    >>> nx.is_connected(threshold_filter(H, "ds_weight", 0.3, mode="above"))
    False
    >>> backbone = boolean_filter(H, "ds_keep")
    >>> backbone.number_of_edges(), nx.is_connected(backbone)
    (7, True)
    >>> backbone.has_edge("a", "e")
    False
    """
    import numpy as np

    check_solver(max_iter, tol)
    _check_weights(G, weight, "doubly_stochastic_filter", sign="nonnegative")
    if not (0 <= smoothing < math.inf):
        raise ValueError(
            f"doubly_stochastic_filter: smoothing must be a finite, non-negative "
            f"number, got {smoothing!r}."
        )
    nodes = list(G)
    n = len(nodes)
    if n == 0:
        return G.copy()

    H = G.copy()
    m = H.number_of_edges()
    idx = {v: i for i, v in enumerate(nodes)}

    # The cells of the adjacency matrix that hold an edge: (u, v) for each
    # edge, then (v, u).  A self-loop has a single cell.
    ends = np.array([(idx[u], idx[v]) for u, v in H.edges()], dtype=int).reshape(m, 2)
    (twice,) = np.nonzero(ends[:, 0] != ends[:, 1])
    rows = np.concatenate([ends[:, 0], ends[twice, 1]])
    cols = np.concatenate([ends[:, 1], ends[twice, 0]])
    back = np.arange(m)  # where the cell (v, u) of each edge is
    back[twice] = np.arange(m, m + len(twice))
    # One weight per cell; a full matrix after smoothing.
    A: np.ndarray = np.array(
        [float(d[weight]) for *_, d in H.edges(data=True)], dtype=float
    )
    A = np.concatenate([A, A[twice]])
    # The result does not depend on the unit of the weights.
    e = _exponent([*A.tolist(), float(smoothing)])
    A, smoothing = np.ldexp(A, -e), math.ldexp(float(smoothing), -e)

    if smoothing > 0:  # fills all other cells too, except the diagonal
        cells = np.full((n, n), smoothing)
        np.fill_diagonal(cells, 0.0)
        cells[rows, cols] += A
        A = cells

    def totals(D):
        """Sums of the rows and of the columns."""
        if smoothing > 0:
            return D.sum(axis=1), D.sum(axis=0)
        return np.bincount(rows, D, n), np.bincount(cols, D, n)

    def divide(D, sums, axis):
        sums = np.where(sums == 0, 1.0, sums)
        if smoothing > 0:
            return D / np.expand_dims(sums, 1 - axis)
        return D / sums[cols if axis else rows]

    active = totals(A)[0] > 0  # symmetric: same for rows and columns

    # Sinkhorn-Knopp iteration
    D = A.copy()
    converged = False
    for _ in range(max_iter):
        D = divide(D, totals(D)[0], axis=0)  # rows
        D = divide(D, totals(D)[1], axis=1)  # columns
        # Check convergence on the non-empty rows/columns
        rs, cs = (sums[active] for sums in totals(D))
        if np.allclose(rs, 1, rtol=0, atol=tol) and np.allclose(
            cs, 1, rtol=0, atol=tol
        ):
            converged = True
            break

    if not converged:
        from nx_backbone.statistical import _external_stacklevel

        warnings.warn(
            "doubly_stochastic_filter: Sinkhorn-Knopp normalization did not "
            f"converge within max_iter={max_iter} iterations; the weighted "
            "adjacency matrix probably cannot be scaled to a doubly stochastic "
            "matrix (e.g. trees, or several leaves attached to one node). "
            "'ds_weight' holds the last, non-doubly-stochastic iterate, and "
            "'ds_keep' is computed from it.",
            RuntimeWarning,
            stacklevel=_external_stacklevel(),
        )

    # Geometric mean of D and its transpose: the symmetric scaling
    # diag(sqrt(r c)) A diag(sqrt(r c)).  It equals the doubly stochastic
    # limit when the iteration converged and makes a non-converged iterate
    # independent of edge orientation (see Notes).
    # Take the roots first: the product underflows for entries below 1e-162.
    root = np.sqrt(D[rows, cols] if smoothing > 0 else D)
    scores = (root[:m] * root[back]).tolist()
    for (*_, data), score in zip(H.edges(data=True), scores, strict=True):
        data["ds_weight"] = score

    _mark_ds_connectivity_stage(H, tol)
    return H


def _mark_ds_connectivity_stage(H, tol):
    """Set ``ds_keep`` by Slater's second stage, one component at a time.

    Within each connected component of the positive-``ds_weight`` edges,
    edges are added in descending ``ds_weight`` order until the component is
    connected.  Each step adds a whole level: every remaining edge whose
    ``ds_weight`` is within *tol* of the largest remaining value.  All other
    edges, and every edge whose ``ds_weight`` is not positive, get
    ``ds_keep=False``.
    """
    links = [(u, v, d) for u, v, d in H.edges(data=True) if d["ds_weight"] > 0]

    # Components of the nonzero pattern; each one is analyzed on its own.
    components = nx.utils.UnionFind()
    for u, v, _ in links:
        components.union(u, v)
    comp_of = {v: components[v] for v in H}
    merges_left = {}  # joins still needed: component size - 1
    for root in comp_of.values():
        merges_left[root] = merges_left.get(root, -1) + 1
    unfinished = {root for root, k in merges_left.items() if k > 0}

    for _, _, d in H.edges(data=True):
        d["ds_keep"] = False

    backbone = nx.utils.UnionFind()
    links.sort(key=lambda e: e[2]["ds_weight"], reverse=True)
    start = 0
    while unfinished and start < len(links):
        # A level is added as a block, so the result does not depend on the
        # order of (near-)tied edges.
        floor = links[start][2]["ds_weight"] - tol
        stop = start
        while stop < len(links) and links[stop][2]["ds_weight"] >= floor:
            stop += 1
        for u, v, d in links[start:stop]:
            root = comp_of[u]
            if root not in unfinished:
                continue
            d["ds_keep"] = True
            if backbone[u] != backbone[v]:
                backbone.union(u, v)
                merges_left[root] -= 1
        unfinished = {root for root in unfinished if merges_left[root] > 0}
        start = stop


# =====================================================================
# Locally scaled neighbors -- Berry & Sauer (2019)
# =====================================================================


@not_implemented_for("multigraph")
@_dispatchable(edge_attrs="weight")
def local_scaling_backbone(G: nx.Graph, k: int = 5, weight: str = "weight") -> nx.Graph:
    r"""Compare each weight with the *k*-th largest weight of both endpoints.

    Divides the weight of an edge by the geometric mean of the *k*-th largest
    weights of its two endpoints.  A score of 1 or more means that the edge is
    strong on the scale of its endpoints taken together.  This is the
    continuous *k*-nearest-neighbors graph of Berry and Sauer [1]_, applied to
    weights instead of distances.

    Parameters
    ----------
    G : graph
        A NetworkX graph.  All weights must be positive.
    k : int, optional (default=5)
        Rank of the weight that sets a node's scale.  Must be at least 1.  A
        node with fewer than *k* edges uses its smallest weight.
    weight : string, optional (default="weight")
        Edge attribute key used as the weight.  All weights must be positive.

    Returns
    -------
    H : graph
        A copy of *G* with the score ``"local_scale"`` and the boolean
        ``"local_scale_keep"`` (score of at least 1) on edges.  Use
        ``threshold_filter(H, "local_scale", x, mode="above")`` for another
        cutoff; a larger one keeps fewer edges.

    Raises
    ------
    NetworkXError
        If an edge has no *weight* attribute or a weight that is not positive
        and finite.
    NetworkXNotImplemented
        If *G* is a multigraph.  Collapse parallel edges first with
        :func:`~nx_backbone.multigraph_to_weighted`.
    ValueError
        If *k* < 1.

    See Also
    --------
    strongest_n_ties : Compare ranks instead of weights.
    doubly_stochastic_filter : Rescale by all weights of both endpoints.
    threshold_filter : Cut ``local_scale`` at another value.

    Notes
    -----
    With :math:`w_{(k)}(u)` the *k*-th largest weight of node *u*, the score is

    .. math::

        s_{uv} = \frac{w_{uv}}{\sqrt{w_{(k)}(u)\, w_{(k)}(v)}}.

    Berry and Sauer connect two points *x* and *y* if
    :math:`d(x, y) < \delta \sqrt{d(x, x_k)\, d(y, y_k)}`, where
    :math:`x_k` is the *k*-th nearest neighbor of *x*.  With the distance
    :math:`d = 1 / w` this is :math:`s_{uv} > 1 / \delta`.  Two things differ
    here: only the edges of *G* are candidates and count as neighbors, and an
    edge exactly at the cutoff is kept, as
    :func:`~nx_backbone.strongest_n_ties` does.  Their consistency results are
    about points sampled from a manifold and do not carry over to networks in
    general.

    **Between the two rules of** ``strongest_n_ties``.  At ``n=k``, every edge
    that ``rule="both"`` keeps has a score of at least 1, and on an undirected
    graph every edge with a score of at least 1 is kept by ``rule="either"``.
    An edge that is very strong for one endpoint and slightly too weak for the
    other is where they differ.  If no node has more than *k* edges, every edge
    is kept.  A node can keep more than *k* edges or none.

    **Units.**  Multiplying all weights by a constant changes no score, and
    raising them to a power *p* > 0 raises every score to that power.  Neither
    changes the ranking of the edges or ``"local_scale_keep"``.  So it does not
    matter whether similarities were computed as :math:`1/d` or
    :math:`1/d^2`.  Other increasing transforms, such as the logarithm, can
    change both.

    **When to use it.**  On seven kinds of simulated networks (known edges plus
    random ones) and on real networks with known groups (contacts in two
    schools, an office and a hospital; the karate club), no method ranked the
    edges best everywhere, and this one was never the worst.
    :func:`~nx_backbone.doubly_stochastic_filter` was clearly better where
    nodes had very different weight scales but similar numbers of true edges
    (AUC 0.87 against 0.76 for groups, 0.91 against 0.79 for a ring), and
    clearly worse with hubs (0.55 against 0.76), with groups of unequal size
    and strength (0.72 against 0.88) and on the hospital contacts (0.46 against
    0.64).  Mutual top-*n* ties, cut at the same number of edges, were true
    about as often (within 0.04), except with hubs (0.66 against 0.75) and on
    the karate club (0.88 against 0.95).  The gain over them is mostly a score
    that can be cut anywhere.

    In a second simulation of hubs, in which nodes also had very different
    weight scales, this method and
    :func:`~nx_backbone.doubly_stochastic_filter` did equally well (AUC 0.75).
    Dividing each weight by the square root of the product of its endpoints'
    strengths did as well on average as this method, but raising the weights to
    a power can change the ranking of that score.

    For a directed graph the source's scale is the *k*-th largest weight of its
    out-edges, and the target's that of its in-edges.

    Ties need no rule, so the result does not depend on the order of nodes or
    edges.  With equal weights every score is 1 and every edge is kept.  A
    score that differs from 1 only by rounding error is set to 1.  Self-loops
    are not ranked, score 0 and are never kept.

    References
    ----------
    .. [1] Berry, T., & Sauer, T. (2019). Consistent manifold representation
       for topological data analysis. *Foundations of Data Science*, 1(1),
       1-38. https://doi.org/10.3934/fods.2019001

    Examples
    --------
    Nodes ``"a"``, ``"b"`` and ``"c"`` have strong ties and ``"x"``, ``"y"``
    and ``"z"`` weak ones.  The tie between the two groups outweighs every weak
    tie, but it is weak on the scale of ``"a"``:

    >>> import networkx as nx
    >>> from nx_backbone import boolean_filter, local_scaling_backbone
    >>> G = nx.Graph()
    >>> G.add_weighted_edges_from(
    ...     [("a", "b", 90), ("a", "c", 80), ("b", "c", 70),
    ...      ("x", "y", 4), ("x", "z", 3), ("y", "z", 2), ("a", "x", 5)]
    ... )
    >>> H = local_scaling_backbone(G, k=2)
    >>> round(H["a"]["x"]["local_scale"], 2)
    0.28
    >>> sorted(boolean_filter(H, "local_scale_keep").edges())
    [('a', 'b'), ('a', 'c'), ('b', 'c'), ('x', 'y'), ('x', 'z'), ('y', 'z')]
    """
    if k < 1:
        raise ValueError("k must be >= 1")
    _check_weights(G, weight, "local_scaling_backbone", sign="positive")

    def _root_scales(adj):
        """Square root of the *k*-th largest weight in each ``adj[u]``."""
        roots = {}
        for u in G:
            nbrs = (float(data[weight]) for v, data in adj[u].items() if v != u)
            strongest = heapq.nlargest(k, nbrs)
            if strongest:
                roots[u] = math.sqrt(strongest[-1])
        return roots

    # G.adj holds the successors for directed graphs and the neighbors otherwise.
    source = target = _root_scales(G.adj)
    if G.is_directed():
        target = _root_scales(cast("nx.DiGraph", G).pred)

    H = G.copy()
    for u, v, data in H.edges(data=True):
        score = 0.0
        if u != v:
            # Roots first: the product of two scales can over- or underflow.
            root = math.sqrt(float(data[weight]))
            score = (root / source[u]) * (root / target[v])
            if math.isclose(score, 1.0, rel_tol=1e-12):
                score = 1.0
        data["local_scale"] = score
        data["local_scale_keep"] = score >= 1.0
    return H


# =====================================================================
# Effective-resistance sparsifier -- Spielman & Srivastava (2011)
# =====================================================================


@not_implemented_for("directed")
@not_implemented_for("multigraph")
@py_random_state("seed")
@_dispatchable(edge_attrs="weight")
def effective_resistance_sparsifier(
    G: nx.Graph,
    samples: int | None = None,
    weight: str = "weight",
    seed: Seed = None,
) -> nx.Graph:
    r"""Sample and reweight edges so that the graph Laplacian is preserved.

    Read each edge as a resistor of conductance :math:`w_e` (resistance
    :math:`1/w_e`).  Its *effective resistance* :math:`R_e` is the potential
    difference between its endpoints when a unit current enters at one and
    leaves at the other, and its *leverage* is
    :math:`\ell_e = w_e R_e`.  Following Spielman and Srivastava [1]_, *q*
    edges are drawn independently **with replacement**, edge *e* with
    probability :math:`p_e = \ell_e / \sum_f \ell_f`, and an edge drawn
    :math:`k_e` times gets the **new weight**

    .. math::

        \tilde w_e = \frac{k_e\, w_e}{q\, p_e}.

    The expected new weight is :math:`w_e`, so the Laplacian
    :math:`\tilde L` of the sparsifier has expectation *L*, and with it every
    cut and every quadratic form :math:`x^T L x`.

    Parameters
    ----------
    G : graph
        An undirected NetworkX graph.
    samples : int, optional (default=None)
        Number of draws *q*, at least 1.  The sparsifier has at most this
        many edges, fewer when an edge is drawn more than once.  ``None``
        draws ``ceil(n * ln(n))``, where *n* is the number of nodes with a
        neighbor: a starting point, not a guaranteed accuracy (see Notes).
    weight : string, optional (default="weight")
        Edge attribute key used as the conductance: larger means closer.  All
        weights must be positive.
    seed : integer, random_state, or None (default)
        Random state for the draws: an integer, a :class:`random.Random`, or a
        NumPy ``RandomState`` or ``Generator``.  See
        :ref:`Randomness<networkx:randomness>`.

    Returns
    -------
    H : graph
        A copy of *G*, with *weight* unchanged and four more attributes on
        every edge:

        - ``"effective_resistance"``: :math:`R_e`, in units of 1 / weight;
        - ``"resistance_leverage"``: :math:`\ell_e = w_e R_e`, in [0, 1];
        - ``"resistance_keep"``: ``True`` if the edge was drawn;
        - ``"resistance_weight"``: the new weight :math:`\tilde w_e`, 0 if
          the edge was not drawn.

        The first two do not depend on *samples* or *seed*.
        ``boolean_filter(H, "resistance_keep")`` extracts the sparsifier;
        pass ``weight="resistance_weight"`` to whatever is computed on it.

    Raises
    ------
    ValueError
        If *samples* is less than 1.
    NetworkXError
        If an edge has no *weight* attribute or a weight that is not positive
        and finite, or if the weights span so many orders of magnitude that
        the leverages cannot be computed in double precision (see Notes).
    NetworkXNotImplemented
        If *G* is directed or a multigraph.  Collapse parallel edges first
        with :func:`~nx_backbone.multigraph_to_weighted`.

    See Also
    --------
    networkx.algorithms.distance_measures.resistance_distance :
        Effective resistance between any two nodes.

    Notes
    -----
    **Use the new weights.**  The kept edges with their *original* weights
    are not a sparsifier: they lose weight wherever edges were dropped.

    **Leverage.**  :math:`\ell_e` is the probability that *e* is in a random
    spanning tree (drawn with probability proportional to the product of its
    weights) [1]_.  It is 1 for a bridge and small for an edge with many
    parallel paths, and the leverages sum to *n* minus the number of
    connected components.  Self-loops do not enter the Laplacian: they have
    resistance and leverage 0 and are never kept.  A disconnected graph is
    sampled as a whole; each component gets draws in proportion to its number
    of nodes minus one.

    **How many samples.**  Theorem 1 of [1]_ states that a number of draws of
    order :math:`n \ln n / \epsilon^2` gives

    .. math::

        (1 - \epsilon)\, x^T L x \le x^T \tilde L x
        \le (1 + \epsilon)\, x^T L x \quad \text{for all } x

    with probability at least 1/2 for large *n*, but leaves the constant
    unspecified, so there is no ``epsilon=`` argument here.  An explicit,
    conservative number follows from the matrix Chernoff bound of Tropp [2]_
    (Theorem 1.1): with *r* the sum of the leverages, the inequality holds
    with probability at least :math:`1 - \delta` for
    :math:`q \ge 3 r \ln(2r/\delta) / \epsilon^2` and
    :math:`\epsilon \le 1`.  The number is large: for Les Misérables
    (*r* = 76, 254 edges), :math:`\epsilon = 0.5` and
    :math:`\delta = 0.05` it is 7,314.  Sparsification with a guarantee pays
    off on graphs with many more than :math:`n \ln n` edges.

    The default number of draws carries no such guarantee.  It misses any
    given bridge with probability at most :math:`1/n`, so the sparsifier of a
    connected graph can be disconnected.  As a measure of what to expect, on a
    random graph with 100 nodes and 2,466 edges (weights uniform on [1, 10],
    20 seeds) 1,000 draws kept 791 edges on average and the smallest
    :math:`\epsilon` for which the inequality held averaged 0.77; with 10,000
    draws it was 2,289 edges and 0.23.  The error falls as
    :math:`1/\sqrt{q}`.

    **Order and seed.**  Edges are drawn from a list sorted by the string
    form of their endpoints, so for a given *seed* the result does not
    depend on the order of nodes and edges, provided the nodes have distinct
    string forms.

    **Cost and precision.**  The resistances are exact, not the approximation
    of Section 4 of [1]_.  They are computed separately in each biconnected
    component (a bridge has :math:`R_e = 1/w_e`), with a dense Cholesky
    factorization that takes time cubic in the component's number of nodes *b*
    and :math:`8 b^2` bytes: 200 MB for 5,000 nodes and 800 MB for 10,000.
    Digits are lost to cancellation when the weights of a component span many
    orders of magnitude: against exact rational arithmetic on 60 random
    14-node graphs, the largest relative error of a resistance was 6e-14 for
    weights spanning 4 orders and 1e-8 for 12.  The leverages of a component
    must sum to :math:`b - 1`, and an error is raised if they miss it by more
    than one part in a million.

    References
    ----------
    .. [1] Spielman, D. A., & Srivastava, N. (2011). Graph sparsification by
       effective resistances. *SIAM Journal on Computing*, 40(6), 1913-1926.
    .. [2] Tropp, J. A. (2012). User-friendly tail bounds for sums of random
       matrices. *Foundations of Computational Mathematics*, 12(4), 389-434.

    Examples
    --------
    Two triangles joined by an edge.  The bridge is the only path between
    them, so its leverage is 1:

    >>> import networkx as nx
    >>> from nx_backbone import boolean_filter, effective_resistance_sparsifier
    >>> G = nx.barbell_graph(3, 0)
    >>> nx.set_edge_attributes(G, 2.0, "weight")
    >>> H = effective_resistance_sparsifier(G, samples=20, seed=1)
    >>> for u, v, d in H.edges(data=True):
    ...     r, leverage = d["effective_resistance"], d["resistance_leverage"]
    ...     print(u, v, round(r, 3), round(leverage, 3))
    0 1 0.333 0.667
    0 2 0.333 0.667
    1 2 0.333 0.667
    2 3 0.5 1.0
    3 4 0.333 0.667
    3 5 0.333 0.667
    4 5 0.333 0.667

    The complete graph on 60 nodes has 1,770 edges.  The sparsifier keeps
    about a third of them.  Every edge has the same leverage, so the new
    weights add up to exactly the original total:

    >>> G = nx.complete_graph(60)
    >>> nx.set_edge_attributes(G, 1.0, "weight")
    >>> H = effective_resistance_sparsifier(G, samples=700, seed=1)
    >>> sparsifier = boolean_filter(H, "resistance_keep")
    >>> 500 < sparsifier.number_of_edges() < 650
    True
    >>> round(sparsifier.size(weight="resistance_weight"))
    1770
    """
    _check_weights(G, weight, "effective_resistance_sparsifier", sign="positive")
    if samples is not None:
        samples = operator.index(samples)
        if samples < 1:
            raise ValueError(f"samples must be at least 1, got {samples}")
    H = G.copy()
    scores = _effective_resistances(G, weight, "effective_resistance_sparsifier")
    drawn: Counter = Counter()
    if scores:
        # A fixed order, so that a seed does not depend on the input order.
        edges = sorted(
            ((u, v) for u, v in G.edges() if u != v),
            key=lambda e: _str_tie_key(G, *e),
        )
        keys = [_edge_key(G, u, v) for u, v in edges]
        leverages = [scores[key][1] for key in keys]
        total = math.fsum(leverages)
        if samples is None:
            n = sum(any(v != u for v in G[u]) for u in G)
            samples = math.ceil(n * math.log(n))
        for i, k in _draws(leverages, samples, seed).items():
            drawn[keys[i]] = k

    for u, v, data in H.edges(data=True):
        key = _edge_key(G, u, v)
        resistance, leverage = scores.get(key, (0.0, 0.0))
        k = drawn[key]
        data["effective_resistance"] = resistance
        data["resistance_leverage"] = leverage
        data["resistance_keep"] = k > 0
        # w k / (q p) with p = leverage / total
        data["resistance_weight"] = (
            float(data[weight]) * (k * total / (samples * leverage)) if k else 0.0
        )
    return H


def _exponent(weights):
    """The *e* for which the largest ``|w| / 2**e`` is in [0.5, 1); 0 if all are 0.

    Dividing by ``2**e`` with ``ldexp`` is exact, and keeps sums of weights near
    the largest or smallest float within its range.
    """
    return math.frexp(max((abs(w) for w in weights), default=0.0))[1]


def _draws(scores, samples, seed):
    """How often each position is drawn, with probability in proportion to *scores*.

    Makes *samples* draws with replacement.
    """
    cumulative = list(accumulate(scores))
    last = len(scores) - 1
    return Counter(
        min(bisect_right(cumulative, seed.random() * cumulative[-1]), last)
        for _ in range(samples)
    )


def _effective_resistances(G, weight, func_name):
    """``{edge key: (effective resistance, leverage)}`` without self-loops.

    The current between the ends of an edge stays in the edge's biconnected
    component, so each component is solved on its own.  With *L* its Laplacian,
    *J* the all-ones matrix and any ``c > 0``, ``L + c J`` is positive definite
    and its inverse *X* gives ``R_uv = X_uu + X_vv - 2 X_uv``.
    """
    scores = {}
    for component in nx.biconnected_component_edges(G):
        block = [(u, v) for u, v in component if u != v]
        if not block:
            continue
        if len(block) == 1:  # a bridge
            [(u, v)] = block
            scores[_edge_key(G, u, v)] = (1.0 / float(G[u][v][weight]), 1.0)
            continue

        import numpy as np
        from scipy.linalg import lapack

        index = {}
        for edge in block:
            for node in edge:
                index.setdefault(node, len(index))
        n = len(index)
        i = np.array([index[u] for u, _ in block])
        j = np.array([index[v] for _, v in block])
        w = np.array([float(G[u][v][weight]) for u, v in block])
        unit = _exponent(w.tolist())
        w = np.ldexp(w, -unit)
        strength = np.bincount(i, w, n) + np.bincount(j, w, n)
        # c n, the eigenvalue of c J, is the mean strength.
        X = np.full((n, n), strength.mean() / n, order="F")
        X[i, j] -= w
        X[j, i] -= w
        X[np.arange(n), np.arange(n)] += strength
        # Overwrite X with its factor, then with (the lower half of) its inverse.
        X, failed = lapack.dpotrf(X, lower=1, clean=0, overwrite_a=1)
        if not failed:
            X, failed = lapack.dpotri(X, lower=1, overwrite_c=1)
        resistance = X[i, i] + X[j, j] - 2 * X[np.maximum(i, j), np.minimum(i, j)]
        leverage = w * resistance
        if (
            failed
            or leverage.min() <= 0
            or leverage.max() > 1 + 1e-6
            or abs(leverage.sum() - (n - 1)) > 1e-6 * (n - 1)
        ):
            raise nx.NetworkXError(
                f"{func_name}: the weights of a component "
                f"span too wide a range ({np.ldexp(w.min(), unit):g} to "
                f"{np.ldexp(w.max(), unit):g}) to compute effective resistances "
                "in double precision"
            )
        leverage = np.minimum(leverage, 1.0)
        with np.errstate(over="ignore"):  # infinite below 1e-308
            resistance = np.ldexp(resistance, -unit)
        for (u, v), r, x in zip(
            block, resistance.tolist(), leverage.tolist(), strict=True
        ):
            scores[_edge_key(G, u, v)] = (r, x)
    return scores


# =====================================================================
# Spectral sparsifier -- Batson, Spielman & Srivastava (2009)
# =====================================================================


@not_implemented_for("directed")
@not_implemented_for("multigraph")
@_dispatchable(edge_attrs="weight")
def spectral_sparsifier(
    G: nx.Graph, edges_per_node: float = 2.0, weight: str = "weight"
) -> nx.Graph:
    r"""Choose and reweight few edges so that the graph Laplacian is preserved.

    Batson, Spielman and Srivastava [1]_ add edges one at a time, without chance.  Each step
    takes an edge that brings the new network closer to *G* in all directions at once, and
    decides how much weight it gets.  For the same accuracy, this needs far fewer edges than the
    random draws of :func:`~nx_backbone.effective_resistance_sparsifier`, but it is slow:
    use it for networks of up to about 500 nodes.

    Parameters
    ----------
    G : graph
        An undirected NetworkX graph.
    edges_per_node : float, optional (default=2)
        The number *d* of [1]_, above 1.  The result has at most about *d* edges for each node,
        and often far fewer (see Notes).  A larger number keeps more edges, gets closer to *G*,
        and takes longer.
    weight : string, optional (default="weight")
        Edge attribute key used as the conductance: larger means closer.  All weights must be
        positive.

    Returns
    -------
    H : graph
        A copy of *G*, with *weight* unchanged and two more attributes on every edge:

        - ``"spectral_keep"``: ``True`` if the edge was chosen;
        - ``"spectral_weight"``: its new weight, 0 if it was not chosen.

        The graph attribute ``"spectral_error"`` is the :math:`\epsilon` that was reached (see
        Notes).  ``boolean_filter(H, "spectral_keep")`` extracts the sparsifier; pass
        ``weight="spectral_weight"`` to whatever is computed on it.

    Raises
    ------
    ValueError
        If *edges_per_node* is not a finite number above 1.
    NetworkXError
        If an edge has no *weight* attribute or a weight that is not positive and finite, or if
        the weights span too many orders of magnitude for double precision.
    NetworkXNotImplemented
        If *G* is directed or a multigraph.  Collapse parallel edges first with
        :func:`~nx_backbone.multigraph_to_weighted`.

    See Also
    --------
    effective_resistance_sparsifier : Draw edges at random; also for larger networks.

    Notes
    -----
    **Use the new weights.**  The kept edges with their *original* weights are not a
    sparsifier: they lose weight wherever edges were dropped.

    **Guarantee.**  With the Laplacians *L* of *G* and :math:`\tilde L` of the new weights,

    .. math::

        (1 - \epsilon)\, x^T L x \le x^T \tilde L x \le (1 + \epsilon)\, x^T L x
        \quad \text{for all } x, \qquad \epsilon \le \frac{2 \sqrt d}{d + 1}.

    This is Theorem 1.1 of [1]_: the upper factor is at most
    :math:`(d + 1 + 2 \sqrt d) / (d + 1 - 2 \sqrt d)` times the lower one.  The paper sets the
    lower one to 1; here the weights are divided so that the two are equally far from 1.  Every
    :term:`cut`, and with it every node strength, changes by at most these factors.  No component
    falls apart, because :math:`\epsilon` is below 1.

    The bound is weak for few edges: 0.94 for *d* = 2, 0.8 for 4 and 0.47 for 16.  The error
    reached is usually lower, so look at ``"spectral_error"``.  For Les Misérables (77 nodes,
    254 edges) it is 0.61 for *d* = 2, with 117 edges, and 0.39 for *d* = 4, with 161 edges.
    With 200 random draws, which keep 121 edges on average, the average error over 100 seeds was
    1.74, and the network stayed connected for 6 of them.  On a random graph with 100 nodes and
    2,466 edges, 786 edges gave an error of 0.31 here and 791 random ones 0.78.

    **Parts of a network.**  The quadratic form is a sum over biconnected components, so each
    is treated on its own, with the guarantee and the limit
    :math:`\lceil d (b - 1) \rceil` for its *b* nodes.  An edge that is the only connection
    between two parts always stays, with its original weight.  Self-loops do not enter the
    Laplacian and are never kept.

    **Which edge.**  The proof allows several edges in each step.  This function takes the one
    with the largest difference between the two sides of Lemma 3.5 of [1]_, and the largest
    weight that the lemma allows.  Ties are broken by the string form of the nodes, so the
    result does not depend on the order of nodes and edges, provided the nodes have distinct
    string forms.

    **Cost.**  Each of the :math:`\lceil d (b - 1) \rceil` steps needs all eigenvalues and
    eigenvectors of a matrix with *b* - 1 rows.  With *d* = 2, on one core, 100 nodes took
    0.2 seconds, 200 nodes 2, 300 nodes 7 and 500 nodes 42 seconds, for random graphs in which
    half of the pairs have an edge.  The number of edges hardly matters.  Twice the nodes take
    about 16 times as long.  An error is raised if weights that span many orders of magnitude
    would make the result inaccurate.

    References
    ----------
    .. [1] Batson, J. D., Spielman, D. A., & Srivastava, N. (2009). Twice-Ramanujan
       sparsifiers. *Proceedings of the 41st Annual ACM Symposium on Theory of Computing*,
       255-262. https://doi.org/10.1145/1536414.1536451

    Examples
    --------
    Of the 1,770 edges of the complete graph on 60 nodes, 118 are enough for an error below the
    bound of 0.94:

    >>> import networkx as nx
    >>> from nx_backbone import boolean_filter, spectral_sparsifier
    >>> G = nx.complete_graph(60)
    >>> nx.set_edge_attributes(G, 1.0, "weight")
    >>> H = spectral_sparsifier(G)
    >>> sparsifier = boolean_filter(H, "spectral_keep")
    >>> sparsifier.number_of_edges(), round(H.graph["spectral_error"], 2)
    (118, 0.75)

    The strength of every node was 59, and is now at most that much smaller or larger:

    >>> strengths = [s for _, s in sparsifier.degree(weight="spectral_weight")]
    >>> max(abs(s / 59 - 1) for s in strengths) <= H.graph["spectral_error"]
    True
    """
    d = float(edges_per_node)
    if not 1 < d < math.inf:
        raise ValueError(f"edges_per_node must be above 1, got {edges_per_node!r}")
    _check_weights(G, weight, "spectral_sparsifier", sign="positive")
    factors, error = {}, 0.0
    for component in nx.biconnected_component_edges(G):
        # A fixed order, so that rounding does not depend on the input order.
        block = [tuple(sorted(e, key=str)) for e in component if e[0] != e[1]]
        block.sort(key=lambda e: (str(e[0]), str(e[1])))
        values, reached = [1.0] * len(block), 0.0
        if len(block) > 1:  # not a bridge
            values, reached = _barrier_steps(G, block, weight, d)
        error = max(error, reached)
        for (u, v), x in zip(block, values, strict=True):
            factors[_edge_key(G, u, v)] = x
    H = G.copy()
    H.graph["spectral_error"] = error
    for u, v, data in H.edges(data=True):
        factor = factors.get(_edge_key(G, u, v), 0.0)
        data["spectral_keep"] = factor > 0
        data["spectral_weight"] = float(data[weight]) * factor
    return H


def _barrier_steps(G, block, weight, d):
    """``(factors, error)``: by how much to multiply the weight of every edge in *block*.

    Edge *e* is the vector ``v = sqrt(w_e) (T[i] - T[j])``, and ``T.T @ L @ T = I``, so that
    the outer products of all vectors add up to *I*.  Each of the ``ceil(d N)`` steps adds a
    multiple *t* of one of them to *M*, and moves an upper and a lower barrier up, by an amount
    that keeps the eigenvalues of *M* between them (Lemmas 3.3 to 3.5 of the paper).
    """
    import numpy as np

    index: dict = {}
    for edge in block:
        for node in edge:
            index.setdefault(node, len(index))
    n, dim = len(index), len(index) - 1
    i = np.array([index[u] for u, _ in block])
    j = np.array([index[v] for _, v in block])
    w = np.array([float(G[u][v][weight]) for u, v in block])
    unit = _exponent(w.tolist())
    w = np.ldexp(w, -unit)
    # The normalized Laplacian loses fewer digits if some nodes are much stronger than others.
    half = 1 / np.sqrt(np.bincount(i, w, n) + np.bincount(j, w, n))
    L = np.eye(n)
    L[i, j] = L[j, i] = -w * half[i] * half[j]
    values, vectors = np.linalg.eigh(L)
    T = half[:, None] * vectors[:, 1:] / np.sqrt(np.maximum(values[1:], 1e-300))
    leverage = w * ((T[i] - T[j]) ** 2).sum(axis=1)
    if not (leverage.max() <= 1 + 1e-6 and abs(leverage.sum() - dim) <= 1e-6 * dim):
        raise nx.NetworkXError(
            "spectral_sparsifier: the weights of a component span too wide a range "
            f"({np.ldexp(w.min(), unit):g} to {np.ldexp(w.max(), unit):g}) for double precision"
        )

    root = math.sqrt(d)
    up_step, low_step = (root + 1) / (root - 1), 1.0
    up, low = dim * (d + root) / (root - 1), -dim * root
    M, total = np.zeros((dim, dim)), np.zeros(len(w))
    for _ in range(_ceil_share(d, dim)):
        values, vectors = np.linalg.eigh(M)
        above = 1 / (up + up_step - values)
        below = 1 / (values - low - low_step)
        # An edge may be added t times if upper @ x**2 <= 1 / t <= lower @ x**2, where x is
        # its vector in the basis of the eigenvectors.
        upper = above**2 / ((1 / (up - values)).sum() - above.sum()) + above
        lower = below**2 / (below.sum() - (1 / (values - low)).sum()) - below
        Z = T @ vectors
        S = (Z * (lower - upper)) @ Z.T
        room = w * (S[i, i] + S[j, j] - 2 * S[i, j])
        # The first of several edges that tie, not the one that rounding happens to favor.
        k = int(np.argmax(room >= room.max() - 1e-9 * (lower + upper).max()))
        t = 1 / (w[k] * (Z[i[k]] - Z[j[k]]) ** 2 @ upper)
        total[k] += t
        v = T[i[k]] - T[j[k]]
        M += t * w[k] * np.outer(v, v)
        up, low = up + up_step, low + low_step
    values = np.linalg.eigvalsh(M)
    # Center the eigenvalues at 1.
    center = (values[0] + values[-1]) / 2
    return (total / center).tolist(), float((values[-1] - values[0]) / 2 / center)


# =====================================================================
# Adaptive flow backbone -- Katifori, Szollosi & Magnasco (2010)
# =====================================================================


# An edge withers if its sum of squared currents falls below this share of that
# of an edge that leads to a single node (or see _weakest_needed).
_FLOW_FLOOR = 1e-6


def _weakest_needed(n, i, j, power):
    """The largest *x* so that the edges with ``power >= x`` connect all *n* nodes."""
    import numpy as np
    from scipy.sparse import csr_array
    from scipy.sparse.csgraph import minimum_spanning_tree

    order = np.argsort(-power, kind="stable")
    rank = np.arange(1.0, len(order) + 1)
    ends = i[order].astype(np.intc), j[order].astype(np.intc)  # SciPy 1.15: intc
    tree = minimum_spanning_tree(csr_array((rank, ends), shape=(n, n)))
    return power[order[int(tree.data.max()) - 1]]


@not_implemented_for("directed")
@not_implemented_for("multigraph")
@_dispatchable(edge_attrs="weight")
def adaptive_flow_backbone(
    G: nx.Graph,
    gamma: float = 1.0,
    weight: str = "weight",
    max_iter: int = 20_000,
    tol: float = 1e-4,
) -> nx.Graph:
    r"""Keep the edges of the network that carries flow between all nodes best.

    Read each edge as a pipe of length :math:`1/w_e`.  Send a unit of flow
    from every node to every other node of its component, one pair at a time,
    along the paths that lose the least energy, as an electrical current does.
    Now choose how thick to make each pipe: its *conductivity*
    :math:`D_e \ge 0` gives it the conductance :math:`D_e w_e`, at the cost of
    :math:`D_e^\gamma / w_e` in material.  The backbone is the set of pipes
    with :math:`D_e > 0` in the network that minimizes the energy lost over
    all pairs,

    .. math::

        \sum_{s < t} \sum_e \frac{I_e(s, t)^2}{D_e w_e}
        \quad \text{subject to} \quad
        \sum_e \frac{D_e^\gamma}{w_e} = \text{const},

    where :math:`I_e(s, t)` is the current in edge *e*.  For
    :math:`\gamma \le 1` most pipes wither.  What survives has loops, since no
    single tree serves all pairs well.  The model is that of leaf veins by
    Katifori, Szöllősi and Magnasco [1]_, adapted to networks (see Notes).

    Parameters
    ----------
    G : graph
        An undirected NetworkX graph.
    gamma : float, optional (default=1.0)
        Cost exponent, in (0, 1].  With 1 there is a single best network.
        Smaller values make one thick pipe cheaper than two thin ones and give
        smaller backbones, but the solution is only a local optimum (see
        Notes).
    weight : string, optional (default="weight")
        Edge attribute key used as the weight: larger means closer.  All
        weights must be positive.
    max_iter : int, optional (default=20_000)
        Maximum number of iterations for each component.
    tol : float, optional (default=1e-4)
        Stop when the lost energy is within this relative distance of the
        minimum (``gamma=1``), or when no kept conductivity is further than
        this share of the largest one from its own update (``gamma < 1``).

    Returns
    -------
    H : graph
        A copy of *G* with two more attributes on every edge:

        - ``"flow_conductivity"``: :math:`D_e`, scaled so that the largest is
          1.  It is proportional to :math:`(\sum_{s<t} I_e^2)^{1/(1+\gamma)}`,
          with ``gamma=1`` the root mean squared current in the edge;
        - ``"adaptive_flow_keep"``: ``True`` for the edges that survive.

    Raises
    ------
    ValueError
        If *gamma* is not in (0, 1], *tol* is not positive, or *max_iter* is
        less than 1.
    NetworkXError
        If an edge has no *weight* attribute or a weight that is not positive
        and finite, or if the weights span so many orders of magnitude that
        the currents cannot be computed in double precision.
    ExceededMaxIterations
        If *tol* is not reached in *max_iter* iterations.
    NetworkXNotImplemented
        If *G* is directed or a multigraph.  Collapse parallel edges first
        with :func:`~nx_backbone.multigraph_to_weighted`.

    See Also
    --------
    effective_resistance_sparsifier : Random sample that preserves diffusion.
    high_salience_skeleton : Edges on shortest paths from most nodes.

    Notes
    -----
    **What differs from the paper.**  In [1]_ all links are equally long, one
    node (the stem of the leaf) is the only source, and the sink moves.  Here
    every pair of nodes is a source and a sink, since a network has no stem,
    and an edge's length is the inverse of its weight.  [1]_ finds its networks
    by an annealing method; here the conductivities are replaced by
    :math:`(\sum I_e^2)^{1/(1+\gamma)}` until they settle, which never
    increases the lost energy.

    **One solution for** ``gamma=1``.  The energy lost over all pairs is the
    total effective resistance of the network, a strictly convex function of
    the conductances (Ghosh, Boyd and Saberi [2]_), and with ``gamma=1`` the
    constraint is linear.  So the minimum is unique, and does not depend on a
    starting point.  The function stops once a lower bound shows that it is
    within *tol* of the minimum.

    **Smaller** ``gamma``.  The problem is no longer convex.  The function
    starts from the solution for ``gamma=1``, so the result is reproducible,
    but other starts give other networks.  On eleven networks (34 to 100
    nodes) random starts shared, on average, 95%, 88%, 72% and 58% of
    the kept edges (Jaccard similarity) with a uniform start for ``gamma`` of
    0.9, 0.75, 0.5 and 0.25, and the energy lost differed by up to 1%, 4%,
    18% and 118% between starts.  If edges
    have equal weights, rounding errors decide between equivalent solutions,
    so the order of the nodes can matter.  Do not read much into single edges
    for ``gamma`` below 0.9.

    **What it is good for.**  Keeping diffusion and random walks close to those of
    the whole network with few edges and no random choices.  Relative error of
    the diffusion operator :math:`e^{-tL}` at a time *t* of three over the
    mean strength, with the kept weights scaled up to the original total and
    the same number of edges kept by every method, averaged over 24 networks
    (34 to 379 nodes: three real ones, and seven kinds of simulated ones):

    ===============================  =========  ===========  ===========
    Method                           gamma = 1  gamma = 0.9  gamma = 0.5
    ===============================  =========  ===========  ===========
    Share of edges kept              42%        32%          24%
    Adaptive flow                    0.49       0.67         1.03
    Spanning tree, then current      0.68       0.88         1.18
    flow betweenness
    Spanning tree, then weight       0.73       0.96         1.24
    Highest effective resistance     0.61       0.92         1.43
    times weight
    Salience                         0.66       0.88         1.34
    Disparity                        0.61       0.90         1.38
    Weight                           0.76       1.08         1.58
    Effective resistance sparsifier  0.80       1.08         1.55
    ===============================  =========  ===========  ===========

    It beat every other method on at least 23 of the 24 networks for each
    ``gamma``.  The last row draws edges at random and is made for much larger
    samples.  An error near 1 or more means that too few edges are left to
    preserve diffusion at that time, by any of the methods.  At ten times that
    time, salience was as good for ``gamma=1`` and 0.9.  The backbone minimizes
    a transport cost and tests nothing: it says nothing about the significance
    of an edge.

    **Which edges.**  An edge survives if its root mean squared current is more
    than a thousandth of what a node with a single edge receives.  In a dense
    graph with more than about 1,000 nodes, where the flow has very many ways to
    go, the border is lower if the edges above it would not connect the nodes.  At
    the default *tol*, an edge close to the border can fall on either side.  Each
    connected component keeps its nodes connected.  Bridges are always kept, so
    trees are returned whole.  Self-loops carry no flow and are never kept.
    Components do not exchange flow; one with more nodes carries more, since
    more pairs use it.

    **Weights.**  The kept edges have their original weights.  With those,
    scaled up to the original total, the backbone preserved diffusion better
    than with the fitted conductances :math:`D_e w_e`.  Multiplying all weights
    by a constant changes nothing.

    **Cost.**  Each iteration inverts a dense matrix, which takes time cubic in
    the number of nodes of a component.  The default took hundreds of
    iterations on most networks tried, and up to 1,400: 13 seconds for 500
    nodes and 50 seconds for 1,000 nodes with an average degree of 10, on one
    core.

    References
    ----------
    .. [1] Katifori, E., Szöllősi, G. J., & Magnasco, M. O. (2010). Damage and
       fluctuations induce loops in optimal transport networks. *Physical
       Review Letters*, 104, 048704.
    .. [2] Ghosh, A., Boyd, S., & Saberi, A. (2008). Minimizing effective
       resistance of a graph. *SIAM Review*, 50(1), 37-66.

    Examples
    --------
    A square with one weak diagonal.  The diagonal is too long to be worth its
    material:

    >>> import networkx as nx
    >>> from nx_backbone import adaptive_flow_backbone, boolean_filter
    >>> G = nx.cycle_graph(4)
    >>> nx.set_edge_attributes(G, 2.0, "weight")
    >>> G.add_edge(0, 2, weight=0.5)
    >>> H = adaptive_flow_backbone(G)
    >>> for u, v, d in H.edges(data=True):
    ...     print(u, v, round(d["flow_conductivity"], 2), d["adaptive_flow_keep"])
    0 1 1.0 True
    0 3 1.0 True
    0 2 0.0 False
    1 2 1.0 True
    2 3 1.0 True

    Les Misérables:

    >>> G = nx.les_miserables_graph()
    >>> for gamma in (1, 0.5):
    ...     H = adaptive_flow_backbone(G, gamma=gamma)
    ...     backbone = boolean_filter(H, "adaptive_flow_keep")
    ...     print(backbone.number_of_edges(), nx.is_connected(backbone))
    138 True
    80 True
    """
    if not 0 < gamma <= 1:
        raise ValueError(f"gamma must be in (0, 1], got {gamma!r}")
    if not tol > 0:
        raise ValueError(f"tol must be positive, got {tol!r}")
    max_iter = operator.index(max_iter)
    if max_iter < 1:
        raise ValueError(f"max_iter must be at least 1, got {max_iter}")
    _check_weights(G, weight, "adaptive_flow_backbone", sign="positive")
    H = G.copy()
    flows = {}
    for nodes in nx.connected_components(G):
        flows.update(_adapted_flow(G, nodes, gamma, weight, tol, max_iter))
    largest = max((power for power, _ in flows.values()), default=1.0)
    for u, v, data in H.edges(data=True):
        power, keep = flows.get(_edge_key(G, u, v), (0.0, False))
        data["flow_conductivity"] = (power / largest) ** (1 / (1 + gamma))
        data["adaptive_flow_keep"] = keep
    return H


def _adapted_flow(G, nodes, gamma, weight, tol, max_iter):
    """``{edge key: (sum of squared currents over all pairs, kept)}``.

    For the edges of one connected component, without self-loops.
    """
    # In the order of G: that of a set changes the rounding from run to run.
    index = {v: i for i, v in enumerate(v for v in G if v in nodes)}
    n = len(index)
    edges = [(u, v) for u, v in G.edges(index) if u != v]
    if not edges:
        return {}

    import numpy as np

    i = np.array([index[u] for u, _ in edges])
    j = np.array([index[v] for _, v in edges])
    w = np.array([float(G[u][v][weight]) for u, v in edges])
    w /= w.max()

    step = 1 + 2**22 // n

    def flow(D):
        """Squared currents over all pairs, the same over D^2, and the lost energy.

        With *L* the Laplacian of the conductances, the potentials for a unit
        flow from s to t are ``L^+ (e_s - e_t)``.  Summed over all pairs,
        ``(e_s - e_t)(e_s - e_t)^T`` is ``n I - J``, so the squared potential
        differences between the ends of an edge add up to ``n |L^+ b|^2``, with
        *b* its incidence vector, and the lost energy to ``n tr(L^+)``.
        """
        L = np.zeros((n, n))
        L[i, j] = -D * w
        L += L.T
        strength = -L.sum(axis=1)
        L[np.arange(n), np.arange(n)] = strength
        mean = strength.mean()
        # L + c J is invertible, and its inverse is L^+ + J / (c n^2).
        try:
            P = np.linalg.inv(L + mean / n)
        except np.linalg.LinAlgError:
            P = np.full((n, n), np.nan)
        resistance = P[i, i] + P[j, j] - 2 * P[i, j]
        # Foster's theorem: conductance times resistance adds up to n - 1.
        if not abs((D * w) @ resistance - (n - 1)) <= 1e-6 * (n - 1):
            raise nx.NetworkXError(
                "adaptive_flow_backbone: the weights of a component span too "
                "wide a range to compute the flow in double precision"
            )
        drops = np.concatenate(  # a block of edges at a time, to save memory
            [
                ((P[i[a : a + step]] - P[j[a : a + step]]) ** 2).sum(axis=1)
                for a in range(0, len(w), step)
            ]
        )
        slope = n * w**2 * drops
        return slope * D**2, slope, n * (np.trace(P) - 1 / mean)

    def minimize(D, gamma):
        """Squared currents at a (local) minimum of the lost energy."""

        def scaled(D):
            return D / (D**gamma / w).sum() ** (1 / gamma)

        D = scaled(D)
        power, slope, energy = flow(D)
        stretch = 1.0
        for _ in range(max_iter):
            # In a large dense graph, no edge may carry that much: the flow has
            # very many ways to go.
            floor = _FLOW_FLOOR * (n - 1)
            if not (kept := power > floor).all():
                kept = power > min(floor, _FLOW_FLOOR * _weakest_needed(n, i, j, power))
            N = scaled(power ** (1 / (1 + gamma)))
            if gamma == 1:
                # The energy is convex in D, and thickening an edge saves
                # `slope` per unit of cost, so the minimum is at least
                # 2 energy - max(slope).
                done = slope.max() <= (1 + tol) * energy
            else:
                done = (abs(N[kept] / D[kept] - 1) <= tol).all()
            if done:
                return power, kept
            # Stretched steps are faster; the plain one never increases the
            # energy: N is the best D for the present currents, and the
            # currents then adapt to lose the least energy.
            with np.errstate(divide="ignore", invalid="ignore"):
                trial = scaled(np.where(D > 0, D * (N / D) ** stretch, 0.0))
            result = flow(trial)
            if stretch > 1 and not result[2] <= energy:
                stretch = 1.0
                continue
            D, (power, slope, energy) = trial, result
            stretch *= 1.2
        raise nx.ExceededMaxIterations(
            f"adaptive_flow_backbone did not reach tol={tol:g} in "
            f"max_iter={max_iter} iterations; increase one of them"
        )

    power, kept = minimize(np.ones(len(w)), 1.0)
    if gamma < 1:
        power, kept = minimize(np.sqrt(power), gamma)
    return {
        _edge_key(G, u, v): (float(x), bool(k))
        for (u, v), x, k in zip(edges, power, kept, strict=True)
    }


# =====================================================================
# Hodge decomposition of a directed flow -- Jiang et al. (2011)
# =====================================================================


@not_implemented_for("undirected")
@not_implemented_for("multigraph")
@_dispatchable(edge_attrs="weight")
def hodge_decomposition(
    G: nx.DiGraph,
    weight: str = "weight",
    flow: str = "net",
    part: str = "gradient",
) -> nx.DiGraph:
    r"""Split a directed flow into hierarchy and circulation.

    Every pair of linked nodes carries a **net flow**
    :math:`X_{uv} = w_{uv} - w_{vu} = -X_{vu}`.  The Hodge decomposition of
    Jiang et al. [1]_ writes it as the sum of three mutually orthogonal parts:

    .. math::

        X = \underbrace{\operatorname{grad} s}_{\text{gradient}}
            + \underbrace{\operatorname{curl}^* \Phi}_{\text{curl}}
            + \underbrace{H}_{\text{harmonic}}.

    - The **gradient** is the hierarchy: one potential *s* per node, and a flow
      :math:`s_v - s_u` on every pair.
    - The **curl** is circulation around triangles of linked nodes.
    - The **harmonic** part is circulation around longer cycles that triangles
      do not explain.

    The function returns all three.  To turn them into a backbone, it also
    marks the edges on which one chosen part outweighs the rest.

    Parameters
    ----------
    G : graph
        A directed NetworkX graph.
    weight : string, optional (default="weight")
        Edge attribute key used as the flow.  Weights must not be negative.
    flow : {"net", "mean"}, optional (default="net")
        What is decomposed, and how pairs are weighted in the least squares:

        - ``"net"``: the net flow, every pair counting the same;
        - ``"mean"``: the net flow divided by the total flow of the pair,
          :math:`(w_{uv} - w_{vu}) / (w_{uv} + w_{vu})`, a number in [-1, 1],
          each pair weighted by its total flow.  With counts of comparisons as
          weights, this is the average comparison of [1]_ (equation 8),
          weighted by the number of comparisons.
    part : {"gradient", "cyclic", "curl", "harmonic"}, optional (default="gradient")
        The part that ``"hodge_share"`` and ``"hodge_keep"`` refer to.
        ``"cyclic"`` is the curl plus the harmonic part: everything that is
        not hierarchy.

    Returns
    -------
    H : graph
        A copy of *G* with these attributes.  On every edge *(u, v)*, all
        measured in the direction from *u* to *v*:

        - ``"hodge_flow"``: the flow that is decomposed;
        - ``"hodge_gradient"``, ``"hodge_curl"``, ``"hodge_harmonic"``: its
          parts, which add up to ``"hodge_flow"``;
        - ``"hodge_share"``: the chosen part divided by ``"hodge_flow"``, or 0
          if the net flow does not run from *u* to *v*;
        - ``"hodge_keep"``: ``True`` if ``"hodge_share"`` is above 1/2.

        On every node, ``"hodge_potential"``: *s*, with mean 0 in each weakly
        connected component.  Flow runs toward **higher** potential.

        On the graph, ``"hodge_gradient_share"``, ``"hodge_curl_share"`` and
        ``"hodge_harmonic_share"``: the fraction of the sum of squared flows
        that each part explains.  They add up to 1, or are all 0 if no pair
        has a net flow.

    Raises
    ------
    ValueError
        If *flow* or *part* is not one of the options.
    NetworkXError
        If an edge has no *weight* attribute or a weight that is negative or
        not finite, or if the least-squares solver does not converge.
    NetworkXNotImplemented
        If *G* is undirected or a multigraph.  Collapse parallel edges first
        with :func:`~nx_backbone.multigraph_to_weighted`.

    See Also
    --------
    disparity_filter : Edges that are heavy given their endpoints' flows.

    Notes
    -----
    **Only the net flow counts.**  A reciprocal tie with equal weights in both
    directions has a net flow of zero: it adds nothing to any part's share and
    is never kept, however heavy it is.  It does stay in the network as a pair
    that was compared and came out even, so it pulls the potentials of its two
    nodes together and can close a triangle.  Of a reciprocal tie with unequal
    weights, only the heavier direction can be kept.  Self-loops, and pairs
    whose weights are all zero, are ignored: their attributes are 0.

    **The backbone rule.**  The paper decomposes a flow and does not select
    edges; the rule here is this package's.  The parts are orthogonal over the
    whole network but not on a single edge, where they can have opposite signs,
    so the squares of the parts are not shares of an edge.  The ratio
    ``hodge_share`` is: its average over the pairs, weighted by each pair's
    contribution to the sum of squares, is exactly the share of the whole network
    that the part explains.  It can be negative (the part opposes the net flow)
    or above 1 (the other parts do).  A share above 1/2 means that the chosen
    part is larger on that edge than everything else together, so no cutoff has
    to be chosen.  It follows that

    - every edge that carries net flow is kept by exactly one of ``"gradient"``
      and ``"cyclic"``, except at a share of exactly 1/2, where neither keeps it;
    - the gradient backbone has no directed cycle, because the potential rises
      along every kept edge.  This holds for any positive cutoff in
      ``threshold_filter(H, "hodge_share", cutoff, mode="above")``.

    The edges of the cyclic backbone need not form closed cycles.  The share
    does not depend on how heavy an edge is: combine it with a weight-based
    method if weak edges should go.

    **What random directions give.**  If all net flows have the same size and
    random directions (and ``flow="net"``), the expected gradient share is
    :math:`(n - c) / m`, for *n* nodes, *c* weakly connected components and *m*
    linked pairs.  A sparse network therefore has a large gradient share without
    any hierarchy; compare with this value.  An edge on no cycle is always pure gradient, and always
    kept by ``part="gradient"``: there is no second path to contradict it.

    **When it helps.**  The potentials use indirect paths, so they recover a
    ranking when edges link only nodes of similar rank.  In simulations with 150
    nodes, mean degree 6, edges only between nodes within a tenth of the ranking
    and a fifth of the edges reversed, the share told forward from reversed
    edges with an AUC of 0.80 (5 networks); the difference in the nodes' own
    in-out balance, the weight and the disparity p-value gave 0.49 to 0.52.  The
    gradient backbone kept 49% of the edges; 94% of them ran forward, against 80%
    in the whole network.  On dense networks where any two nodes can be linked,
    the in-out balance does as well as the potentials.

    **Net or mean.**  The two answer different questions and can disagree.
    ``"net"`` describes how much flow goes around; ``"mean"`` describes how
    one-sided the relations are.  To rank nodes, prefer ``"mean"``: on nine
    empirical networks (dominance, faculty hiring, food webs, a connectome)
    with a fifth of the pairs hidden, its potentials predicted the direction of
    the hidden pairs at least as well as those of ``"net"`` (within 0.001), and
    better by 0.02 to 0.08 on six of them.

    **Harmonic part.**  The dimension of its space is the number of independent
    cycles that are not filled in by triangles, the first Betti number of the
    clique complex [1]_.  It is 0 for a complete or chordal graph.

    **Cost.**  Two sparse least-squares problems, solved with LSMR
    (:func:`scipy.sparse.linalg.lsmr`): one with a column per node, one with a
    column per triangle.  Random networks with 50,000 to 100,000 linked pairs and
    up to 97,000 triangles took 5 to 14 seconds.  The solver needs more
    iterations on long thin networks, and with ``flow="mean"`` when the weights
    span many orders of magnitude.  Its result is checked against the conditions
    that define the parts, and an error is raised if they do not hold.  SciPy is
    required.

    References
    ----------
    .. [1] Jiang, X., Lim, L.-H., Yao, Y., & Ye, Y. (2011). Statistical ranking
       and combinatorial Hodge theory. *Mathematical Programming*, 127(1),
       203-244. https://doi.org/10.1007/s10107-010-0419-x

    Examples
    --------
    A chain of command with a shortcut, and a triangle in which flow goes
    around:

    >>> import networkx as nx
    >>> from nx_backbone import boolean_filter, hodge_decomposition
    >>> G = nx.DiGraph()
    >>> G.add_weighted_edges_from([("a", "b", 1), ("b", "c", 1), ("a", "c", 2)])
    >>> G.add_weighted_edges_from([("c", "d", 3), ("d", "e", 3), ("e", "c", 3)])
    >>> H = hodge_decomposition(G)
    >>> for u, v, d in H.edges(data=True):
    ...     print(u, v, f"{d['hodge_gradient']:z.1f} {d['hodge_curl']:z.1f}")
    a b 1.0 0.0
    a c 2.0 0.0
    b c 1.0 0.0
    c d 0.0 3.0
    d e 0.0 3.0
    e c 0.0 3.0
    >>> sorted(boolean_filter(H, "hodge_keep").edges())
    [('a', 'b'), ('a', 'c'), ('b', 'c')]
    >>> cyclic = hodge_decomposition(G, part="cyclic")
    >>> sorted(boolean_filter(cyclic, "hodge_keep").edges())
    [('c', 'd'), ('d', 'e'), ('e', 'c')]

    The shares are those of the squared flow, 6 of 33 and 27 of 33:

    >>> round(H.graph["hodge_gradient_share"], 3), round(H.graph["hodge_curl_share"], 3)
    (0.182, 0.818)
    """
    if flow not in ("net", "mean"):
        raise ValueError(f"flow must be 'net' or 'mean', got {flow!r}")
    if part not in ("gradient", "cyclic", "curl", "harmonic"):
        raise ValueError(
            f"part must be 'gradient', 'cyclic', 'curl' or 'harmonic', got {part!r}"
        )
    _check_weights(G, weight, "hodge_decomposition", sign="nonnegative")
    H = G.copy()
    potential, flows, shares = _hodge_parts(G, weight, flow)
    check_finite(potential.values(), "hodge_decomposition", weight)
    check_finite((x for f in flows.values() for x in f), "hodge_decomposition", weight)
    for node, data in H.nodes(data=True):
        data["hodge_potential"] = potential.get(node, 0.0)
    for name, value in shares.items():
        H.graph[f"hodge_{name}_share"] = value
    zeros = (0.0, 0.0, 0.0, 0.0)
    for u, v, data in H.edges(data=True):
        if (u, v) in flows:
            values = flows[u, v]
        else:  # stored the other way around; 0 - x avoids -0.0
            values = tuple(0.0 - x for x in flows.get((v, u), zeros))
        x, gradient, curl, harmonic = values
        chosen = {
            "gradient": gradient,
            "cyclic": curl + harmonic,
            "curl": curl,
            "harmonic": harmonic,
        }[part]
        share = chosen / x if x > 0 else 0.0
        data["hodge_flow"] = x
        data["hodge_gradient"] = gradient
        data["hodge_curl"] = curl
        data["hodge_harmonic"] = harmonic
        data["hodge_share"] = share
        # Round-off must not decide the edges at a share of exactly 1/2.
        data["hodge_keep"] = share > 0.5 + 1e-9
    return H


def _hodge_parts(G, weight, flow):
    """Potentials, ``{(u, v): (flow, gradient, curl, harmonic)}`` and shares.

    Each linked pair appears once, in the direction from the node that comes
    first in *G* to the other.
    """
    index = {node: i for i, node in enumerate(G)}
    sent: dict = {}  # (i, j) with i < j -> [weight i -> j, weight j -> i]
    for u, v, w in G.edges(data=weight):
        i, j = index[u], index[v]
        if i != j:
            pair = sent.setdefault((min(i, j), max(i, j)), [0.0, 0.0])
            pair[i > j] = float(w)
    # A pair without any flow was not compared (w_ij = 0 in the paper).
    pairs = [(i, j) for (i, j), (a, b) in sent.items() if a > 0 or b > 0]
    shares = dict.fromkeys(("gradient", "curl", "harmonic"), 0.0)
    if not pairs:
        return {}, {}, shares

    import numpy as np
    from scipy import sparse
    from scipy.sparse.csgraph import connected_components

    m, n = len(pairs), len(index)
    ends = np.array(pairs)
    # Scaling the weights to at most 1 keeps sums and squares in range; a power
    # of two does it without round-off.
    scale = 2.0 ** min(math.frexp(max(max(sent[p]) for p in pairs))[1], 1023)
    both = np.array([sent[p] for p in pairs]) / scale
    total = both.sum(axis=1)
    net = both[:, 0] - both[:, 1]
    net[np.abs(net) <= 1e-12 * total] = 0.0  # equal up to round-off
    if flow == "mean":
        scale = 1.0
        net = net / total
        root = np.sqrt(total)
    else:
        root = np.ones(m)

    # With W the diagonal matrix of pair weights and root = W^(1/2), the parts
    # of root * X are its projections on the columns of W^(1/2) grad and of
    # W^(-1/2) curl^T, which are orthogonal because curl grad = 0.
    rows = np.arange(m)
    grad = sparse.csr_array(
        (
            np.concatenate([-root, root]),
            (np.concatenate([rows, rows]), ends.T.ravel()),
        ),
        shape=(m, n),
    )
    x = root * net
    s = _least_squares(grad, x)
    gradient = grad @ s
    rest = x - gradient

    row = {pair: a for a, pair in enumerate(pairs)}
    later: list = [set() for _ in range(n)]  # neighbors with a larger index
    for i, j in pairs:
        later[i].add(j)
    triangles = [
        (row[i, j], row[j, k], row[i, k]) for i, j in pairs for k in later[i] & later[j]
    ]
    curl = np.zeros(m)
    if triangles:
        t = len(triangles)
        edges = np.array(triangles).T.ravel()
        signs = np.repeat([1.0, 1.0, -1.0], t)
        adjoint = sparse.csr_array(
            (signs / root[edges], (edges, np.tile(np.arange(t), 3))), shape=(m, t)
        )
        curl = adjoint @ _least_squares(adjoint, rest)
    harmonic = rest - curl

    size = x @ x
    if size > 0:
        for name, y in zip(shares, (gradient, curl, harmonic), strict=True):
            shares[name] = float(y @ y / size)

    links = sparse.csr_array((np.ones(m), (ends[:, 0], ends[:, 1])), shape=(n, n))
    _, component = connected_components(links, directed=False)
    s = s - (np.bincount(component, s) / np.bincount(component))[component]
    parts = np.column_stack([x, gradient, curl, harmonic]) / root[:, None] * scale
    nodes = list(index)
    flows = {
        (nodes[i], nodes[j]): tuple(values)
        for (i, j), values in zip(pairs, parts.tolist(), strict=True)
    }
    return dict(zip(nodes, (s * scale).tolist(), strict=True)), flows, shares


def _least_squares(A, b):
    """A least-squares solution of ``A y = b`` with a sparse *A*, by LSMR.

    The columns are scaled to unit length, and LSMR is restarted on the
    residual until the residual is orthogonal to the columns.  Zero columns
    get 0.
    """
    import numpy as np
    from scipy.sparse import diags_array
    from scipy.sparse.linalg import lsmr

    length = np.sqrt((A * A).sum(axis=0))
    scale = np.divide(1.0, length, out=np.zeros_like(length), where=length > 0)
    A = A @ diags_array(scale)
    size = np.linalg.norm(b)
    y = np.zeros(A.shape[1])
    residual = b
    for _ in range(5):
        if np.linalg.norm(A.T @ residual) <= 1e-13 * size:
            return y * scale
        y += lsmr(
            A, residual, atol=1e-14, btol=1e-14, conlim=0, maxiter=20 * min(A.shape)
        )[0]
        residual = b - A @ y
    if np.linalg.norm(A.T @ residual) > 1e-10 * size:
        raise nx.NetworkXError(
            "hodge_decomposition: the least-squares solver did not converge; the "
            "weights may span too wide a range"
        )
    return y * scale


# =====================================================================
# 6c. Edge collapse -- Boissonnat & Pritam (2020)
# =====================================================================


@not_implemented_for("directed")
@not_implemented_for("multigraph")
@_dispatchable(edge_attrs="weight")
def edge_collapse_backbone(
    G: nx.Graph, weight: str | None = "weight", persistent: bool = False
) -> nx.Graph:
    r"""Remove edges without changing the network's components and holes.

    Fill in every clique of the graph: each triangle becomes a solid tile,
    each 4-clique a solid tetrahedron, and so on (the *clique complex*).  A
    *hole* is a cycle that the tiles do not fill.  Edge collapse [1]_ removes
    edges that this shape does not need.  An edge :math:`(u, v)` is
    *dominated* if some third node :math:`z` is adjacent to *u*, to *v* and to
    every common neighbor of *u* and *v*,

    .. math::

        N[u] \cap N[v] \subseteq N[z], \qquad z \notin \{u, v\},

    where :math:`N[x]` is *x* and its neighbors.  Removing a dominated edge
    does not change the topology (the homotopy type) of the clique complex.
    The backbone is what remains after removing the weakest dominated edge,
    again and again, until no edge is dominated.

    Parameters
    ----------
    G : graph
        An undirected NetworkX graph.
    weight : string or None, optional (default="weight")
        Edge attribute key used as the weight.  Larger weights mean stronger
        ties, and any finite number is allowed.  Only the order of the weights
        matters.  ``None`` ignores weights; the choice among equivalent
        backbones is then largely arbitrary (see Notes).
    persistent : bool, optional (default=False)
        Preserve the components and holes of *G* at every weight threshold,
        not only those of the whole graph (Algorithm 1 of [1]_).  Keeps more
        edges, and needs *weight*.

    Returns
    -------
    H : graph
        A copy of *G* with boolean ``"edge_collapse_keep"`` on edges.  With
        ``persistent=True`` each edge also has a float
        ``"edge_collapse_weight"``, the largest threshold at which it is
        needed: at most its own weight, and ``-inf`` if it is removed.
        Thresholding this score at any *t* (``mode="above"``) gives a graph
        with the topology of *G* thresholded at *t*.

    Raises
    ------
    ValueError
        If *persistent* is true and *weight* is ``None``.
    NetworkXError
        If an edge has no *weight* attribute or a weight that is not a
        finite number.
    NetworkXNotImplemented
        If *G* is directed or a multigraph.  Collapse parallel edges first
        with :func:`~nx_backbone.multigraph_to_weighted`.

    See Also
    --------
    maximum_spanning_tree_backbone : Keeps the components and no cycle.
    metric_backbone : Keeps the shortest paths.

    Notes
    -----
    **What is preserved.**  The connected components, the holes, and their
    higher-dimensional analogues, exactly.  No significance level or target
    size is involved.  Once no triangle is left, the backbone is a spanning
    forest plus one edge per hole, and no subgraph with the same components
    and number of holes has fewer edges.

    **What it is not for.**  A clique has no holes, so it shrinks to a tree,
    and any dense group shrinks to nearly one: density, clustering, communities,
    degrees and path lengths are not preserved.  It does not separate signal
    from noise either: an edge that is there by chance is kept if it closes a
    hole.  Edges in no triangle are never dominated, so a graph with few
    triangles hardly shrinks.

    **Order.** Different removal orders give different backbones with the
    same topology. The weakest edge goes first; among equal weights, the one
    whose endpoints share the fewest neighbors in *G*; among those, the
    order of the node labels as strings decides. The result therefore does
    not depend on the order of nodes and edges in *G* (unless two labels
    have the same type and string form), but with ties it can depend on the labels.
    No rule avoids this: in a triangle with equal weights one edge must
    go, and nothing but its label tells it apart. On Les Misérables, whose
    weights are small integers, the backbones of two random relabelings
    share 74% of their combined edges on average (40 relabelings), and with
    ``weight=None`` 48%; the number of edges is 79 every time. With distinct
    weights the labels play no part.

    **Thresholds.** The default preserves the topology of the whole graph
    only. Thresholding the default backbone by weight does not in general
    give the topology of *G* at that threshold; use ``persistent=True`` and
    threshold ``"edge_collapse_weight"`` for that, not the original weight.
    How many edges ``persistent=True`` removes depends on the weights. On a
    random geometric graph with 2000 nodes and 56,885 edges it keeps 11% of
    the edges if weights decrease with distance, but 92% if they are random;
    the default keeps 1,999 edges, a spanning tree, in both cases. Between
    tied weights the algorithm adds edges one at a time, in the reverse of
    the order above. The persistent backbone can contain dominated edges.

    Self-loops are never kept.

    References
    ----------
    .. [1] Boissonnat, J.-D., & Pritam, S. (2020). Edge collapse and
       persistence of flag complexes. *36th International Symposium on
       Computational Geometry (SoCG 2020)*, LIPIcs 164, 19:1-19:15.
       https://doi.org/10.4230/LIPIcs.SoCG.2020.19

    Examples
    --------
    A ring of four nodes, with a triangle on one of its sides: the ring is a
    hole and stays, and the triangle loses its weakest edge.

    >>> import networkx as nx
    >>> from nx_backbone import boolean_filter, edge_collapse_backbone
    >>> G = nx.Graph()
    >>> G.add_weighted_edges_from(
    ...     [(1, 2, 5), (2, 3, 5), (3, 4, 5), (4, 1, 5), (1, 5, 2), (2, 5, 1)]
    ... )
    >>> H = edge_collapse_backbone(G)
    >>> [(u, v) for u, v, keep in H.edges(data="edge_collapse_keep") if not keep]
    [(2, 5)]

    Les Misérables has three holes, so its 77 nodes need 76 + 3 edges:

    >>> G = nx.les_miserables_graph()
    >>> H = edge_collapse_backbone(G)
    >>> boolean_filter(H, "edge_collapse_keep").number_of_edges()
    79

    Eight more preserve the components and holes at every weight threshold:

    >>> H = edge_collapse_backbone(G, persistent=True)
    >>> boolean_filter(H, "edge_collapse_keep").number_of_edges()
    87
    """
    if weight is None:
        if persistent:
            raise ValueError("persistent=True needs edge weights, got weight=None")
    else:
        _check_weights(G, weight, "edge_collapse_backbone")

    # Nodes as integers in label order, and their closed neighborhoods.
    index = {
        v: i for i, v in enumerate(sorted(G, key=lambda v: (str(v), type(v).__name__)))
    }
    closed = [{i} for i in range(len(index))]
    edges = []
    for u, v, data in G.edges(data=True):
        i, j = sorted((index[u], index[v]))
        if i != j:
            closed[i].add(j)
            closed[j].add(i)
            edges.append((0.0 if weight is None else float(data[weight]), i, j))
    # Strongest first; the last of them is the first to be removed.
    edges.sort(key=lambda e: (-e[0], -len(closed[e[1]] & closed[e[2]]), e[1], e[2]))
    pairs = [(i, j) for _, i, j in edges]
    if persistent:
        needed_at = _collapse_filtration(pairs, len(index))
    else:
        needed_at = {k: k for k in _collapse_edges(pairs, closed)}
    entry = {pairs[k]: edges[at][0] for k, at in needed_at.items()}

    H = G.copy()
    for u, v, data in H.edges(data=True):
        i, j = sorted((index[u], index[v]))
        data["edge_collapse_keep"] = (i, j) in entry
        if persistent:
            data["edge_collapse_weight"] = entry.get((i, j), -math.inf)
    return H


def _collapse_edges(pairs, closed):
    """Remove the last dominated edge of *pairs* until none is left.

    *closed* holds the closed neighborhoods and is modified.  Returns the
    positions of the edges that remain.  An edge that is not dominated can
    become so only when its common neighborhood shrinks, that is, when an edge
    is removed that forms a triangle with it, so only those are tried again.
    """
    position = {}
    for k, (u, v) in enumerate(pairs):
        position[u, v] = position[v, u] = k
    kept = set(range(len(pairs)))
    queue = [-k for k in reversed(range(len(pairs)))]  # sorted, hence a heap
    waiting = set(kept)
    while queue:
        k = -heapq.heappop(queue)
        waiting.discard(k)
        u, v = pairs[k]
        common = closed[u] & closed[v]
        others = common - {u, v}
        if not any(common <= closed[z] for z in others):
            continue
        kept.discard(k)
        closed[u].discard(v)
        closed[v].discard(u)
        for x in others:
            for again in (position[u, x], position[v, x]):
                if again not in waiting:
                    waiting.add(again)
                    heapq.heappush(queue, -again)
    return kept


def _collapse_filtration(pairs, n):
    """Algorithm 1 of Boissonnat & Pritam (2020) on edges entering in order.

    Returns ``{position: critical index}`` of the kept edges.  Instead of
    copying the graph for every backward loop and deleting edges from it, an
    edge carries the step at which it entered, or -1 once it is critical: the
    graph that the loop sees at edge *j* is the set of edges with a step of at
    most *j*.  The loop visits only the edges next to a new critical edge
    (Lemma 5), latest first.
    """
    step = [{v: -1} for v in range(n)]
    critical: dict[int, int] = {}
    for i, (u, v) in enumerate(pairs):
        step[u][v] = step[v][u] = i
        queue = [-i]
        while queue:
            j = -heapq.heappop(queue)
            if j in critical:
                continue
            a, b = sorted(pairs[j], key=lambda x: len(step[x]))
            common = [
                x
                for x, s in step[a].items()
                if s <= j and step[b].get(x, math.inf) <= j
            ]
            others = [x for x in common if x not in (a, b)]
            if any(all(step[z].get(x, math.inf) <= j for x in common) for z in others):
                continue
            critical[j] = i
            step[a][b] = step[b][a] = -1
            for x in others:
                for s in (step[a][x], step[b][x]):
                    if s >= 0:
                        heapq.heappush(queue, -s)
    return critical


# =====================================================================
# 7. h-backbone -- Zhang et al. (2018)
# =====================================================================


@not_implemented_for("directed")
@not_implemented_for("multigraph")
@_dispatchable(edge_attrs="weight")
def h_backbone(G: nx.Graph, weight: str = "weight") -> nx.Graph:
    r"""Extract the h-backbone of a weighted graph.

    Following Zhang et al. (2018) [1]_, the h-backbone is the union of

    1. the **h-strength network**: the edges whose weight is at least the
       *h-strength* :math:`h_s`, the largest integer such that at least
       :math:`h_s` edges have weight :math:`\ge h_s`; and
    2. the **h-bridge network**: the edges whose *bridge*
       :math:`b(e) = eb(e) / N` is at least the *h-bridge* :math:`h_b`, the
       largest integer such that at least :math:`h_b` edges have
       :math:`b(e) \ge h_b`.  Here :math:`eb(e)` is the (unnormalized)
       edge betweenness of *e* counted over ordered node pairs and *N* is
       the number of nodes.

    Parameters
    ----------
    G : graph
        An undirected NetworkX graph.
    weight : string, optional (default="weight")
        Edge attribute key used as the weight.

    Returns
    -------
    H : graph
        A copy of *G* with the float ``"h_bridge"`` (the bridge value
        :math:`b(e)`) and boolean ``"h_backbone_keep"`` on each edge.

    Raises
    ------
    NetworkXError
        If an edge has no *weight* attribute or a weight that is not a
        finite number.
    NetworkXNotImplemented
        If *G* is directed or a multigraph.  Collapse parallel edges first
        with :func:`~nx_backbone.multigraph_to_weighted`.

    See Also
    --------
    edge_betweenness_filter : Rank edges by betweenness alone.
    global_threshold_filter : Cut on the weight alone.

    Notes
    -----
    As in [1]_, edge betweenness is computed on the whole (unweighted)
    network topology: the h-bridge captures structural importance while
    the weights enter only through the h-strength.  If every weight is
    below 1 then :math:`h_s = 0` and the h-strength network is empty (it
    would otherwise contain every edge); likewise an h-bridge of 0
    contributes no edges.  Weights and bridge values are compared with a relative
    tolerance of ``1e-9``.  Self-loops join no two nodes, so they do not count
    toward :math:`h_s` and are never kept.

    netbone's ``h_backbone`` computes the edge betweenness with the *weights*
    as distances (so heavy edges count as long) and rounds the bridge value to
    three decimals, so its h-bridge part differs; the h-strength part agrees.

    References
    ----------
    .. [1] Zhang, R. J., Stanley, H. E., & Ye, F. Y. (2018). Extracting
       h-backbone as a core structure in weighted networks. *Scientific
       Reports*, 8, 14356.

    Examples
    --------
    >>> import networkx as nx
    >>> from nx_backbone import boolean_filter, h_backbone
    >>> G = nx.les_miserables_graph()
    >>> H = h_backbone(G)
    >>> backbone = boolean_filter(H, "h_backbone_keep")
    >>> backbone.number_of_edges() <= H.number_of_edges()
    True
    """
    _check_weights(G, weight, "h_backbone")
    H = G.copy()
    n = G.number_of_nodes()

    # h-strength
    h_s = _h_index(float(d[weight]) for u, v, d in G.edges(data=True) if u != v)

    # h-bridge: b(e) = eb(e) / N with eb over ordered pairs
    eb = _edge_betweenness(G, ((u, v, 1.0) for u, v in G.edges()))
    keys = [_edge_key(G, u, v) for u, v in G.edges()]
    bridge = {key: eb.get(key, 0.0) / n for key in keys}  # a self-loop has none
    h_b = _h_index(bridge.values())

    for u, v, data in H.edges(data=True):
        b = bridge[_edge_key(G, u, v)]
        data["h_bridge"] = b
        in_strength = u != v and h_s >= 1 and _at_least(float(data[weight]), h_s)
        in_bridge = h_b >= 1 and _at_least(b, h_b)
        data["h_backbone_keep"] = in_strength or in_bridge
    return H


# =====================================================================
# 8. Modularity backbone -- Rajeh et al. (2022)
# =====================================================================


@not_implemented_for("directed")
@not_implemented_for("multigraph")
@py_random_state("seed")
@_dispatchable(edge_attrs="weight")
@ignore_self_loops(modularity_keep=False)
def modularity_backbone(
    G: nx.Graph,
    weight: str | None = "weight",
    seed: Seed = None,
    fraction: float = 0.3,
    sides: str | Collection[Hashable] | None = None,
) -> nx.Graph:
    r"""Keep the nodes that contribute most to the network's modularity.

    Each node *i* is scored by its *modularity vitality* [2]_, the change in
    modularity *Q* when it is removed from the graph and from the community
    partition *C*,

    .. math::

        V_i = Q(G, C) - Q(G \setminus i,\ C \setminus i),

    where *C* is found once, by Louvain community detection on *G*.
    Community hubs have positive vitality and nodes that bridge communities
    negative.  Following Rajeh et al. [1]_, nodes are ranked by the absolute
    value :math:`|V_i|`, which gives both roles equal importance, and the
    backbone is the top *fraction* of the nodes with the edges among them.

    Self-loops join no two nodes: they are left out of the calculation and
    are never kept.

    Parameters
    ----------
    G : graph
        An undirected NetworkX graph.
    weight : string or None, optional (default="weight")
        Edge attribute key used as the weight.  Every edge must have it; for an
        unweighted graph, set it with
        ``nx.set_edge_attributes(G, 1, "weight")``.  ``None`` ignores the
        weights: every edge counts as 1.
    seed : integer, random_state, or None (default)
        Random state for
        :func:`~networkx.algorithms.community.louvain.louvain_communities`: an
        integer, a :class:`random.Random`, or a NumPy ``RandomState`` or
        ``Generator``.  See :ref:`Randomness<networkx:randomness>`.
    fraction : float, optional (default=0.3)
        Share of the nodes to keep, in (0, 1].  The default is the backbone
        size used in the experiments of [1]_.
    sides : string, collection of nodes, or None, optional (default=None)
        For a graph of two kinds of nodes with edges only between the kinds,
        such as people and events: the node attribute that tells them apart
        (``"bipartite"`` by NetworkX's convention), or the nodes of one kind.
        The modularity then expects edges only between the kinds; see Notes.
        ``None`` means that any two nodes could have an edge.

    Returns
    -------
    H : graph
        A copy of *G* with the signed ``"vitality"`` as a node attribute and
        a boolean ``"modularity_keep"`` on edges, ``True`` when both
        endpoints are among the nodes kept.

    Raises
    ------
    ValueError
        If *fraction* is outside (0, 1], or *sides* names an attribute with
        more than two values, or a node that is not in *G*.
    NetworkXError
        If an edge has no *weight* attribute or a weight that is negative or
        not a finite number.
        If an edge joins two nodes of the same kind, with ``sides=``.
    NetworkXNotImplemented
        If *G* is directed or a multigraph.  Collapse parallel edges first
        with :func:`~nx_backbone.multigraph_to_weighted`.

    See Also
    --------
    ricci_curvature_backbone : Score edges, not nodes, as inside a group or
        between groups.
    s_core_backbone : Keep nodes by strength instead.

    Notes
    -----
    **Partition.**  *C* is held fixed when a node is removed, as in [2]_
    ("regrouping is typically not considered"), so a vitality measures the
    node and not a second run of the community detection.  All vitalities
    are computed from one pass over the edges, as [2]_ derives (Eq. (11)).
    A graph, or a graph without node *i*, whose total edge weight is zero has
    modularity 0.

    **Size and ties.**  The ``max(1, floor(fraction * n))`` nodes with the
    largest :math:`|V_i|` are kept, together with every node tied with the
    last of them (within a relative tolerance of ``1e-9``), so more nodes can
    be kept and no tie is broken by input order.  If all weights are zero,
    every vitality is 0 and every edge is kept.  For another cut, filter on
    the absolute value of ``"vitality"``.

    **Two kinds of nodes** (``sides=``).  The usual modularity compares the
    weight inside the communities with a random network in which any two nodes
    can have an edge.  With *sides*, it is Barber's modularity [3]_, in which
    only nodes of different kinds can,

    .. math::

        Q = \frac{1}{m} \sum_{i, j} \Big(w_{ij} - \frac{s_i s_j}{m}\Big)
        \, \delta(c_i, c_j),

    where *i* runs over the nodes of one kind, *j* over those of the other,
    *m* is the total weight and *s* the strength.  It is used to find the
    communities, which hold nodes of both kinds, and for the vitality.
    *fraction* counts the nodes of both kinds together.

    **Order and seed.**  Given the partition, the result does not depend on
    the order of nodes and edges.  The partition does: Louvain is randomized,
    and with a fixed *seed* it still visits nodes in graph order, so the same
    network built in a different order can be partitioned differently.  On Les
    Misérables with ``seed=42``, nine of ten shuffled rebuilds gave the 63
    edges of the original and one gave 73.  A network without a clear
    partition varies more: the karate club's ten rebuilds kept between 8 and
    15 edges (9 on the original).  Report the seed and the input order, or
    keep the edges that several shuffles agree on with
    :func:`~nx_backbone.consensus_backbone`.

    **Differences from netbone.**  netbone's ``modularity_backbone`` (v0.2.3)
    also ranks by :math:`|V_i|` with a fixed partition, but on a weighted
    graph it combines weighted degrees with the *number* of edges where the
    definition has their total weight.  Its ranking therefore differs: the top
    23 nodes of Les Misérables have an average weighted degree of 39.48 within
    the backbone, the value in Table 2 of [1]_, against 26.43 here.  On an
    unweighted graph the two agree.

    References
    ----------
    .. [1] Rajeh, S., Savonnet, M., Leclercq, E., & Cherifi, H. (2022).
       Modularity-based backbone extraction in weighted complex networks.
       *NetSci-X 2022*, 67-79.
    .. [2] Magelinski, T., Bartulovic, M., & Carley, K. M. (2021). Measuring
       node contribution to community structure with modularity vitality.
       *IEEE Transactions on Network Science and Engineering*, 8(1), 707-723.
    .. [3] Barber, M. J. (2007). Modularity and community detection in bipartite
       networks. *Physical Review E*, 76(6), 066102.

    Examples
    --------
    >>> import networkx as nx
    >>> from nx_backbone import boolean_filter, modularity_backbone
    >>> G = nx.les_miserables_graph()
    >>> H = modularity_backbone(G, seed=42)
    >>> backbone = boolean_filter(H, "modularity_keep")
    >>> backbone.number_of_edges() <= H.number_of_edges()
    True

    Two triangles joined by an edge: the ends of the bridge weaken the
    communities and have negative vitality.

    >>> H = modularity_backbone(nx.barbell_graph(3, 0), seed=1, weight=None)
    >>> [v for v, x in H.nodes(data="vitality") if x < 0]
    [2, 3]
    """
    if not 0.0 < fraction <= 1.0:
        raise ValueError("fraction must be in (0, 1]")
    if weight is not None:
        _check_weights(G, weight, "modularity_backbone", sign="nonnegative")
    first = None
    if sides is not None:
        from nx_backbone.statistical import _first_side

        first = _first_side(G, sides, "modularity_backbone")
    H = G.copy()
    if not len(G):
        return H

    G = python_weights(G, weight)
    if first is not None:
        # The modularity of a directed graph whose edges all go from one kind to
        # the other is Barber's: only such pairs have both an out- and in-strength.
        D: nx.DiGraph = nx.DiGraph()
        D.add_nodes_from(G)
        D.add_edges_from(
            (u, v, data) if u in first else (v, u, data)
            for u, v, data in G.edges(data=True)
        )
        G = D
    if G.size(weight=weight) > 0:
        with weight_range("modularity_backbone", weight):
            communities = nx.community.louvain_communities(
                G,
                weight=weight,
                seed=seed,  # type: ignore[arg-type]
            )
            score = _modularity_vitality if first is None else _two_mode_vitality
            vitality = score(G, communities, weight)
        check_finite(vitality.values(), "modularity_backbone", weight)
    else:
        vitality = dict.fromkeys(G, 0.0)

    # floor(fraction * n), but 0.57 * 100 = 56.99999999999999 counts as 57.
    n_keep = max(1, math.floor(fraction * len(G) + 1e-9))
    cutoff = heapq.nlargest(n_keep, map(abs, vitality.values()))[-1]
    kept = {
        v
        for v, x in vitality.items()
        if abs(x) >= cutoff or math.isclose(abs(x), cutoff, rel_tol=1e-9, abs_tol=1e-12)
    }
    nx.set_node_attributes(H, vitality, "vitality")
    for u, v, data in H.edges(data=True):
        data["modularity_keep"] = u in kept and v in kept
    return H


def _modularity_vitality(G, communities, weight):
    """Modularity vitality of every node for a fixed partition.

    Eqs. (8) and (11) of Magelinski et al. (2021), extended to self-loops,
    which NetworkX counts once in the total weight and twice in the degree.
    With total weight ``m``, internal weight ``L`` and community degree sums
    ``d_c``, ``Q = L / m - sum_c d_c**2 / (4 m**2)``.  Removing node *i*
    changes ``m`` and ``L`` by its edges, and ``d_c`` by its weight to
    community *c* (plus its own degree in its own community), so only the
    communities it touches are updated.
    """
    community = {v: c for c, members in enumerate(communities) for v in members}
    degree = dict(G.degree(weight=weight))
    total = G.size(weight=weight)
    degree_sum = [0.0] * len(communities)
    for v, k in degree.items():
        degree_sum[community[v]] += k
    internal = 0.0
    n_positive = 0  # edges of positive weight
    for u, v, w in G.edges(data=weight, default=1):
        n_positive += w > 0
        if community[u] == community[v]:
            internal += w
    squares = sum(d * d for d in degree_sum)
    modularity = internal / total - squares / (4 * total**2)

    vitality = {}
    for i in G:
        own = community[i]
        to_community = {own: 0.0}  # weight from i to each community it touches
        loop = 0.0
        incident = 0
        for j, data in G[i].items():
            w = data.get(weight, 1)
            incident += w > 0
            if j == i:
                loop = w
            else:
                c = community[j]
                to_community[c] = to_community.get(c, 0.0) + w
        if incident == n_positive:  # no weight is left: modularity 0
            vitality[i] = modularity
            continue
        rest = total - sum(to_community.values()) - loop
        if rest < 1e-2 * total:  # at most two nodes: avoid the cancellation
            others = G.subgraph(v for v in G if v != i)
            groups = [set(members) - {i} for members in communities]
            vitality[i] = modularity - nx.community.modularity(
                others, [g for g in groups if g], weight=weight
            )
            continue
        rest_internal = internal - to_community[own] - loop
        rest_squares = squares
        for c, w in to_community.items():
            lost = w + (degree[i] if c == own else 0.0)
            rest_squares += (degree_sum[c] - lost) ** 2 - degree_sum[c] ** 2
        vitality[i] = modularity - (rest_internal / rest - rest_squares / (4 * rest**2))
    return vitality


def _two_mode_vitality(D, communities, weight):
    """:func:`_modularity_vitality` for Barber's modularity.

    Every edge of *D* goes from one kind of node to the other.  With the strengths
    ``r_c`` and ``q_c`` of the two kinds in each community, ``Q = L / m - sum_c r_c
    * q_c / m**2``.  The sums are exact, so that symmetric nodes tie.
    """
    community = {v: c for c, members in enumerate(communities) for v in members}
    edges = [
        (u, v, Fraction(w)) for u, v, w in D.edges(data=weight, default=1) if w > 0
    ]
    size = len(communities)
    total, internal = Fraction(0), Fraction(0)
    strengths = ([Fraction(0)] * size, [Fraction(0)] * size)
    incident = {v: [] for v in D}
    for u, v, w in edges:
        total += w
        internal += w if community[u] == community[v] else 0
        strengths[0][community[u]] += w
        strengths[1][community[v]] += w
        incident[u].append((v, w))
        incident[v].append((u, w))
    expected = sum(map(operator.mul, *strengths))
    modularity = internal / total - expected / total**2

    sources = {u for u, _, _ in edges}
    vitality = {}
    for i, links in incident.items():
        own = community[i]
        mine, theirs = strengths if i in sources else strengths[::-1]
        strength = sum((w for _, w in links), Fraction(0))
        rest = total - strength
        if not rest:  # no weight is left: modularity 0
            vitality[i] = float(modularity)
            continue
        to_community = {own: Fraction(0)}  # weight from i to each community
        for j, w in links:
            c = community[j]
            to_community[c] = to_community.get(c, 0) + w
        rest_expected = expected
        for c, w in to_community.items():
            left = mine[c] - (strength if c == own else 0)
            rest_expected += left * (theirs[c] - w) - mine[c] * theirs[c]
        left = (internal - to_community[own]) / rest - rest_expected / rest**2
        vitality[i] = float(modularity - left)
    return vitality


# =====================================================================
# 9. Planar Maximally Filtered Graph -- Tumminello et al. (2005)
# =====================================================================


@not_implemented_for("directed")
@not_implemented_for("multigraph")
@_dispatchable(edge_attrs="weight")
def planar_maximally_filtered_graph(G: nx.Graph, weight: str = "weight") -> nx.Graph:
    """Construct the Planar Maximally Filtered Graph (PMFG).

    Iteratively adds edges from heaviest to lightest, keeping only
    those whose addition preserves planarity [1]_.

    Parameters
    ----------
    G : graph
        An undirected NetworkX graph.
    weight : string, optional (default="weight")
        Edge attribute key used as the weight (may be negative, e.g.
        correlations).

    Returns
    -------
    H : graph
        A copy of *G* with boolean ``"pmfg_keep"`` on edges.

    Raises
    ------
    NetworkXError
        If an edge has no *weight* attribute or a weight that is not a
        finite number.
    NetworkXNotImplemented
        If *G* is directed or a multigraph.  Collapse parallel edges first
        with :func:`~nx_backbone.multigraph_to_weighted`.

    See Also
    --------
    triangulated_maximally_filtered_graph : A faster planar backbone.
    maximum_spanning_tree_backbone : A tree, with fewer edges.
    correlation_filter : Make a graph from a correlation matrix first.

    Notes
    -----
    Self-loops are never kept and do not count toward the ``3(n - 2)`` edges
    of a maximal planar graph.

    The construction is greedy, and edges with equal weight are tried in
    edge-insertion order.  When weights tie, which tied edge goes in first
    can change which later edges still fit in a planar graph, so the same
    network built in a different order can give a different PMFG.  This
    matters for integer or rounded weights: on Les Misérables, the PMFGs of
    five shuffled rebuilds kept 163 or 164 edges against 162 on the
    original, and 29 to 36 edges were in one but not the other.  With
    distinct weights the result does not depend on order.  Report the input
    order, or keep the edges that several shuffles agree on with
    :func:`~nx_backbone.consensus_backbone`.

    References
    ----------
    .. [1] Tumminello, M., Aste, T., Di Matteo, T., & Mantegna, R. N.
       (2005). A tool for filtering information in complex systems.
       *PNAS*, 102(30), 10421-10426.

    Examples
    --------
    >>> import networkx as nx
    >>> from nx_backbone import boolean_filter, planar_maximally_filtered_graph
    >>> G = nx.les_miserables_graph()
    >>> H = planar_maximally_filtered_graph(G)
    >>> backbone = boolean_filter(H, "pmfg_keep")
    >>> backbone.number_of_edges() <= H.number_of_edges()
    True
    """
    _check_weights(G, weight, "planar_maximally_filtered_graph")
    n = G.number_of_nodes()
    max_edges = 3 * (n - 2) if n >= 3 else n - 1

    # Sort edges by weight descending
    edges = sorted(
        ((u, v, float(d[weight])) for u, v, d in G.edges(data=True) if u != v),
        key=lambda e: e[2],
        reverse=True,
    )

    candidate: nx.Graph = nx.Graph()
    candidate.add_nodes_from(G)

    for u, v, _ in edges:
        if candidate.number_of_edges() >= max_edges:
            break
        candidate.add_edge(u, v)
        is_planar, _ = nx.check_planarity(candidate)
        if not is_planar:
            candidate.remove_edge(u, v)

    keep_edges = {_edge_key(candidate, u, v) for u, v in candidate.edges()}
    H = G.copy()
    _mark_kept_edges(H, keep_edges, "pmfg_keep")
    return H


# =====================================================================
# 10. Triangulated Maximally Filtered Graph (TMFG)
# =====================================================================


def _heaviest_tetrahedron(adj):
    """Return four nodes whose six pairs have the largest total weight.

    *adj* maps the nodes ``0..n-1`` (``n >= 4``) to ``{neighbor: weight}``
    with weights ``>= 0``; a missing pair weighs 0.  The search is exact.  It
    takes each edge ``ij`` as the heaviest of the tetrahedron, so that
    ``6 * w_ij`` bounds the total and the search can stop early.
    """
    edges = sorted((-w, i, j) for i in adj for j, w in adj[i].items() if i < j)
    best, found = 0.0, ()
    if edges:
        # The case that the search below skips: no edge between ij and km.
        w, i, j = edges[0]
        best, found = -w, (i, j)
        for w2, k, m in edges:
            if not {i, j} & {k, m}:
                best, found = -w - w2, (i, j, k, m)
                break
    for w, i, j in edges:
        w = -w
        if 6 * w <= best:
            break
        to_pair = dict(adj[i])
        for k, x in adj[j].items():
            to_pair[k] = to_pair.get(k, 0.0) + x
        del to_pair[i], to_pair[j]
        order = sorted(to_pair, key=lambda k: (-to_pair[k], k))
        for k in order:
            # With k the better attached of the last two nodes k and m, both
            # add at most to_pair[k], and the edge km weighs at most w.
            total = w + to_pair[k]
            if total + to_pair[k] + w <= best:
                break
            if total > best:
                best, found = total, (i, j, k)
            other = order[0] if order[0] != k else order[1] if order[1:] else None
            if other is not None:
                x = total + to_pair[other] + adj[k].get(other, 0.0)
                if x > best:
                    best, found = x, (i, j, k, other)
            for m, x in adj[k].items():
                if m != i and m != j:
                    x += total + to_pair.get(m, 0.0)
                    if x > best:
                        best, found = x, (i, j, k, m)
    spare = (v for v in adj if v not in found)
    return sorted([*found, *(next(spare) for _ in range(4 - len(found)))])


@not_implemented_for("directed")
@not_implemented_for("multigraph")
@_dispatchable(edge_attrs="weight")
def triangulated_maximally_filtered_graph(
    G: nx.Graph, weight: str = "weight"
) -> nx.Graph:
    """Construct the Triangulated Maximally Filtered Graph (TMFG).

    Starts from the four nodes with the largest total weight and repeatedly
    inserts the node that adds the most weight into a triangular face,
    joining it to the three corners [1]_.  The graph stays planar at every
    step, so no planarity test is needed.

    Parameters
    ----------
    G : graph
        An undirected NetworkX graph, usually complete, such as a
        correlation matrix.
    weight : string, optional (default="weight")
        Edge attribute key used as the weight (may be negative, e.g.
        correlations).

    Returns
    -------
    H : graph
        A copy of *G* with boolean ``"tmfg_keep"`` on edges.

    Raises
    ------
    NetworkXError
        If an edge has no *weight* attribute or a weight that is not a
        finite number.
    NetworkXNotImplemented
        If *G* is directed or a multigraph.  Collapse parallel edges first
        with :func:`~nx_backbone.multigraph_to_weighted`.

    See Also
    --------
    planar_maximally_filtered_graph : Adds single edges, heaviest first.

    Notes
    -----
    This is Algorithm 1 of [1]_, which uses only the node insertion (the "T2"
    move) and the sum of the three new weights as the gain.  The paper's
    variants that rewire edges or swap nodes afterward are not implemented.
    The first four nodes are the exact maximum over all sets of four.

    On a complete graph with ``n >= 3`` nodes the backbone has ``3(n - 2)``
    edges and is planar, chordal and connected.  Like the PMFG it is a greedy
    solution, and either can retain more weight.  On correlation matrices of
    *n* series of length 1000 (1, 5 or 20 common normal factors plus noise of
    equal variance), it retained on average 99.8% to 102.4% of the weight of
    the PMFG, and between 94.6% and 106.2% on single matrices, at ``n = 50``,
    100 and 200 (10, 5 and 3 matrices per setting).  On a shared machine it
    took 0.03, 0.1 and 0.3 s, against 2, 5 to 10 and 64 to 84 s for the PMFG,
    and 9 s at ``n = 1000``.

    **Missing pairs.**  The algorithm is defined for complete graphs.  Here a
    pair without an edge counts as weight 0, or as the smallest weight if that
    is negative, and is dropped from the result, so the backbone never holds
    an edge that is not in *G*.  It is then still planar, but it can have
    fewer than ``3(n - 2)`` edges, need not be chordal, can leave out edges
    that would still fit in a planar graph, and can be disconnected when *G*
    is not.  With positive weights that takes a start whose four nodes are not
    connected among themselves: of 2770 connected random graphs with 5 to 20
    nodes and mean degree 2.5 to 4.5, it happened to 31 with very heavy-tailed
    weights (Pareto, exponent 0.3) and to none with uniform ones.  On five random graphs with 60 nodes, edge probability 0.1 and
    uniform weights, it retained 80% to 88% of the weight of the PMFG; at
    probability 0.5, 104% to 109%.  Prefer
    :func:`~nx_backbone.planar_maximally_filtered_graph` for sparse graphs.

    **Signs.**  Strongly negative weights are the last to be kept.  To keep
    strong correlations of either sign, pass their squares, as [1]_ does, or
    their absolute values.

    **Ties.**  Among placements with the same gain, the face whose corners
    come first in the string order of the node labels is filled first, with
    the node that comes first.  Tied choices for the first four nodes are also
    settled by label.  The result does not depend on node or edge order, but
    relabeling the nodes can change it when weights tie.  Ties are common in
    sparse graphs: a node with a single edge into the graph built so far fits
    equally well into every face at that neighbor.

    Self-loops are never kept.  With fewer than four nodes every other edge is
    kept.

    References
    ----------
    .. [1] Massara, G. P., Di Matteo, T., & Aste, T. (2016). Network
       filtering for big data: Triangulated maximally filtered graph.
       *Journal of Complex Networks*, 5(2), 161-178.
       https://doi.org/10.1093/comnet/cnw015

    Examples
    --------
    >>> import networkx as nx
    >>> from nx_backbone import boolean_filter, triangulated_maximally_filtered_graph
    >>> G = nx.complete_graph(8)
    >>> for u, v in G.edges:
    ...     G[u][v]["weight"] = 1 / (1 + abs(u - v))
    >>> H = triangulated_maximally_filtered_graph(G)
    >>> backbone = boolean_filter(H, "tmfg_keep")
    >>> backbone.number_of_edges() == 3 * (8 - 2)
    True
    >>> nx.is_planar(backbone), nx.is_chordal(backbone)
    (True, True)
    """
    _check_weights(G, weight, "triangulated_maximally_filtered_graph")
    H = G.copy()
    # Work on ranks: sorting labels by their string form makes ties, and the
    # order of floating-point sums, independent of node and edge order.
    nodes = sorted(G, key=lambda v: (str(v), type(v).__name__))
    rank = {v: i for i, v in enumerate(nodes)}
    edges = [
        (rank[u], rank[v], float(d[weight])) for u, v, d in G.edges(data=True) if u != v
    ]
    e = _exponent(w for *_, w in edges)
    edges = [(i, j, math.ldexp(w, -e)) for i, j, w in edges]
    # Shift the weights so that a missing pair weighs 0 and none is negative.
    # Each step adds the same number of pairs, so the shift changes no choice.
    lowest = min(0.0, min((w for *_, w in edges), default=0.0))
    adj: dict[int, dict[int, float]] = {i: {} for i in range(len(nodes))}
    for i, j, w in edges:
        adj[i][j] = adj[j][i] = w - lowest

    if len(nodes) < 4:
        keep_edges = {_edge_key(G, nodes[i], nodes[j]) for i, j, _ in edges}
        _mark_kept_edges(H, keep_edges, "tmfg_keep")
        return H

    remaining = dict.fromkeys(adj)
    pairs = []  # the edges of the triangulation, in the input or not
    faces: list[tuple] = []

    def insert(v, face):
        pairs.extend((u, v) for u in face)
        del remaining[v]
        # The rows of inserted nodes list only the nodes still to be inserted.
        for u in adj[v]:
            if u not in remaining:
                del adj[u][v]
        adj[v] = {u: w for u, w in adj[v].items() if u in remaining}

    def candidates(face):
        # Yield (gain, node) from the best remaining node down: MaxGain and
        # BestVertex of the paper, for one face.  Ever longer lists keep the
        # number of scans small when many faces want the same nodes.
        size = 1
        while True:
            gains = dict(adj[face[0]])
            for u in face[1:]:
                for v, w in adj[u].items():
                    gains[v] = gains.get(v, 0.0) + w
            gain = max(gains.values(), default=0.0)
            if gain <= 0:
                break
            if size == 1:
                top = [min(v for v, g in gains.items() if g == gain)]
            else:
                top = sorted(gains, key=lambda v: (-gains[v], v))[:size]
            gains = {v: gains[v] for v in top if gains[v] > 0}
            for v, gain in gains.items():
                if v in remaining:
                    yield gain, v
            size *= 8
        while True:  # no remaining node adds anything to this face
            yield 0.0, next(iter(remaining))

    def push(face, ranked):
        gain, v = next(ranked)
        heapq.heappush(faces, (-gain, face, v, ranked))

    start = _heaviest_tetrahedron(adj)
    for i, v in enumerate(start):
        insert(v, start[:i])
    if remaining:
        for face in itertools.combinations(start, 3):
            push(face, candidates(face))
    while remaining:
        _, face, v, ranked = heapq.heappop(faces)
        if v not in remaining:
            # Gains only fall as nodes are used up, so the outdated entry was
            # an upper bound and only faces that reach the top need an update.
            push(face, ranked)
            continue
        insert(v, face)
        if remaining:
            for a, b in itertools.combinations(face, 2):
                new = tuple(sorted((a, b, v)))
                push(new, candidates(new))

    present = {(i, j) for i, j, _ in edges} | {(j, i) for i, j, _ in edges}
    keep_edges = {
        _edge_key(G, nodes[i], nodes[j]) for i, j in pairs if (i, j) in present
    }
    _mark_kept_edges(H, keep_edges, "tmfg_keep")
    return H


# =====================================================================
# 11. Maximum spanning tree backbone
# =====================================================================


@not_implemented_for("directed")
@not_implemented_for("multigraph")
@_dispatchable(edge_attrs="weight")
def maximum_spanning_tree_backbone(
    G: nx.Graph, weight: str | None = "weight"
) -> nx.Graph:
    """Extract the maximum spanning tree as a backbone.

    Parameters
    ----------
    G : graph
        A NetworkX graph.
    weight : string or None, optional (default="weight")
        Edge attribute key used as the weight.  Every edge must have it; for an
        unweighted graph, set it with
        ``nx.set_edge_attributes(G, 1, "weight")``.  ``None`` ignores the
        weights: every edge counts as 1.

    Returns
    -------
    H : graph
        A copy of *G* with boolean ``"mst_keep"`` on edges.

    Raises
    ------
    NetworkXError
        If an edge has no *weight* attribute or a weight that is not a
        finite number.
    NetworkXNotImplemented
        If *G* is directed or a multigraph.  Collapse parallel edges first
        with :func:`~nx_backbone.multigraph_to_weighted`.

    See Also
    --------
    ultrametric_backbone : The union of all maximum spanning trees.
    orthogonal_mst_backbone : Add further spanning trees to keep some loops.
    planar_maximally_filtered_graph : Add edges while the graph stays planar.

    Notes
    -----
    When weights tie, a graph can have many maximum spanning trees, and
    which one is returned depends on the order in which edges were added.
    On Les Misérables, five shuffled rebuilds each gave a tree in which 10
    to 15 of the original tree's 76 edges were swapped for tied ones.  For positive weights,
    :func:`~nx_backbone.ultrametric_backbone` keeps exactly the union
    of all maximum spanning trees, so it does not depend on order; use it
    when the choice among tied trees should not matter.

    Examples
    --------
    >>> import networkx as nx
    >>> from nx_backbone import boolean_filter, maximum_spanning_tree_backbone
    >>> G = nx.les_miserables_graph()
    >>> H = maximum_spanning_tree_backbone(G)
    >>> backbone = boolean_filter(H, "mst_keep")
    >>> backbone.number_of_edges() == G.number_of_nodes() - 1
    True
    """
    if weight is not None:
        _check_weights(G, weight, "maximum_spanning_tree_backbone")
    tree = nx.maximum_spanning_tree(python_weights(G, weight), weight=weight)  # type: ignore[arg-type]
    keep_edges = {_edge_key(tree, u, v) for u, v in tree.edges()}
    H = G.copy()
    _mark_kept_edges(H, keep_edges, "mst_keep")
    return H


# =====================================================================
# 11. Orthogonal minimum spanning trees -- Dimitriadis et al. (2017)
# =====================================================================


def _spanning_forest_rounds(G, weight):
    """Peel maximum spanning forests off *G* until no edge is left.

    Returns one list of edges ``(u, v, w)`` per round.  Round *r* is Kruskal's
    forest of the edges that rounds ``1..r-1`` left over.  The ends of an edge
    that reaches round *r* are connected in every earlier round, so a binary
    search over the rounds finds its place and one pass over the sorted edges
    gives every forest.
    """
    edges = [(u, v, float(d[weight])) for u, v, d in G.edges(data=True) if u != v]
    edges.sort(key=lambda e: e[2], reverse=True)  # stable, as in NetworkX
    rounds: list[list] = []
    components: list[UnionFind] = []
    for u, v, w in edges:
        low, high = 0, len(rounds)
        while low < high:
            mid = (low + high) // 2
            if components[mid][u] == components[mid][v]:
                low = mid + 1
            else:
                high = mid
        if low == len(rounds):
            rounds.append([])
            components.append(UnionFind())
        components[low].union(u, v)
        rounds[low].append((u, v, w))
    return rounds


def _inverse_distance_sum(edges, index):
    """Sum of ``1 / d(i, j)`` over the ordered node pairs, with length ``1 / w``.

    *index* numbers the nodes that have an edge; other nodes add nothing.
    """
    import numpy as np
    from scipy.sparse import csr_array
    from scipy.sparse.csgraph import dijkstra

    rows = [index[u] for u, _, _ in edges]
    cols = [index[v] for _, v, _ in edges]
    # A weight can be 0 here, if it is over 1e308 times smaller than the largest one.
    lengths = np.array([edge_length(w) if w else np.inf for *_, w in edges])
    n = len(index)
    dist = dijkstra(csr_array((lengths, (rows, cols)), shape=(n, n)), directed=False)
    np.fill_diagonal(dist, np.inf)
    return float((1.0 / dist).sum())


@not_implemented_for("directed")
@not_implemented_for("multigraph")
@_dispatchable(edge_attrs="weight")
def orthogonal_mst_backbone(
    G: nx.Graph, weight: str = "weight", max_trees: int | None = None
) -> nx.Graph:
    r"""Keep the orthogonal spanning trees that maximize cost efficiency.

    Takes the maximum spanning tree, removes its edges, takes the maximum
    spanning tree of what is left, and so on, so that no two trees share an
    edge ("orthogonal" minimum spanning trees of the distances ``1 / weight``,
    OMST).  The backbone is the union of the first *m* trees, with *m* chosen
    to maximize the global cost efficiency [1]_.

    Parameters
    ----------
    G : graph
        An undirected NetworkX graph.  All weights must be positive.
    weight : string, optional (default="weight")
        Edge attribute key used as the weight.  All weights must be positive.
    max_trees : int, optional (default=None)
        Largest number of trees the backbone may hold.  ``None`` sets no
        limit.  Each tree tried costs one all-pairs shortest path computation.

    Returns
    -------
    H : graph
        A copy of *G* with boolean ``"omst_keep"`` and integer
        ``"omst_round"`` on edges: the number of the tree that holds the edge,
        counted from 1 (0 for a self-loop).  Every edge gets its round,
        whatever *max_trees* is.

    Raises
    ------
    NetworkXError
        If an edge has no *weight* attribute or a weight that is not positive
        and finite.
    NetworkXNotImplemented
        If *G* is directed or a multigraph.  Collapse parallel edges first
        with :func:`~nx_backbone.multigraph_to_weighted`.
    ValueError
        If *max_trees* is less than 1.

    See Also
    --------
    maximum_spanning_tree_backbone : The first tree alone.

    Notes
    -----
    The global cost efficiency of the union :math:`B_m` of the first *m*
    trees is

    .. math::

        J(m) = \frac{E(B_m)}{E(G)} - \frac{\sum_{e \in B_m} w_e}{\sum_{e \in G} w_e},
        \qquad
        E(B) = \frac{1}{n(n-1)} \sum_{i \ne j} \frac{1}{d_B(i, j)},

    where :math:`d_B` is the shortest-path distance with edge lengths
    :math:`1/w`; a pair that is not connected adds 0.  Both terms are at most
    1 and do not depend on the unit of the weights.

    Two points of [1]_ are open to interpretation:

    - Its equation 4 reads "GE - Cost" without saying that the efficiency is
      divided by that of the full network.  Its Figure 3 shows a cost
      efficiency of 0 at a cost of 1, which the division guarantees, so it is
      used here.  Without it the result depends on the unit of the weights.
    - It describes adding the connections one by one, so that the best
      backbone may end partway through a tree.  Here, as in the *dyconnmap*
      package that the paper's first author co-wrote, only whole trees are
      added, so the order of the edges within a tree does not matter.

    *dyconnmap* 1.0.4 finds the same trees but can keep fewer: it divides the
    sum over both halves of the weight matrix by the sum over one half, which
    doubles the cost.  On its 100-node test matrix it keeps 4 trees and this
    function 6.

    The maximum is taken over all rounds up to *max_trees*, not up to the
    first decrease; the smallest number of trees wins a tie.  Because the
    first term is at most 1 and the cost only grows, the search ends without
    changing the answer once no later round can beat the best.  On complete
    graphs of absolute correlations (series of length 1000 with 1, 5 or 20
    common normal factors plus noise of equal variance), it ran 8 to 11
    shortest path computations at ``n = 100``, 20 to 38 at ``n = 400`` and 50
    to 76 at ``n = 1000`` (1 and 5 factors only), in 0.1 to 0.2 s, 2 to 4 s
    and 30 to 70 s on a shared machine.  Of 51 to 643 trees it kept 2 to 22.

    Self-loops are in no tree and do not count toward the cost.

    A whole tree is a large share of the weight of a sparse network, so there
    the backbone is often the first tree alone, as on Les Misérables and the
    karate club.  With uniform random weights on 120 nodes, it kept 2 trees at
    a mean degree of 24, 4 at 59 and 7 on the complete graph.

    On a disconnected graph, or once the edges left over no longer connect
    it, a round is a maximum spanning forest.

    When weights tie, which tied edge goes into which tree depends on the
    order in which edges were added, as in
    :func:`~nx_backbone.maximum_spanning_tree_backbone`; the first round is
    always the tree that function returns.

    References
    ----------
    .. [1] Dimitriadis, S. I., Salis, C., Tarnanas, I., & Linden, D. E.
       (2017). Topological filtering of dynamic functional brain networks
       unfolds informative chronnectomics: A novel data-driven thresholding
       scheme based on orthogonal minimal spanning trees (OMSTs). *Frontiers
       in Neuroinformatics*, 11, 28. https://doi.org/10.3389/fninf.2017.00028

    Examples
    --------
    >>> import networkx as nx
    >>> from nx_backbone import boolean_filter, orthogonal_mst_backbone
    >>> G = nx.complete_graph(12)
    >>> for u, v in G.edges:  # weights fall with the distance on a ring
    ...     G[u][v]["weight"] = (1 + min(v - u, 12 - v + u)) ** -0.5
    >>> H = orthogonal_mst_backbone(G)
    >>> max(r for *_, r in H.edges(data="omst_round"))
    7
    >>> boolean_filter(H, "omst_keep").number_of_edges() == 2 * (12 - 1)
    True
    """
    if max_trees is not None and max_trees < 1:
        raise ValueError("max_trees must be at least 1")
    _check_weights(G, weight, "orthogonal_mst_backbone", sign="positive")
    H = G.copy()
    rounds = _spanning_forest_rounds(G, weight)
    round_of = {
        _edge_key(G, u, v): r
        for r, forest in enumerate(rounds, start=1)
        for u, v, _ in forest
    }

    best, chosen = -math.inf, 0
    if rounds:
        # The efficiency does not depend on the unit of the weights.
        x = _exponent(w for forest in rounds for *_, w in forest)
        rounds = [[(u, v, math.ldexp(w, -x)) for u, v, w in f] for f in rounds]
        edges = [e for forest in rounds for e in forest]
        index = {
            v: i for i, v in enumerate(dict.fromkeys(x for e in edges for x in e[:2]))
        }
        total = math.fsum(w for *_, w in edges)
        full = _inverse_distance_sum(edges, index)
        kept: list = []
        for r, forest in enumerate(rounds[:max_trees], start=1):
            kept += forest
            cost = math.fsum(w for *_, w in kept) / total
            # The efficiency ratio is at most 1 and the cost only grows, so no
            # later round can beat the best one from here on.
            if 1.0 - cost <= best:
                break
            score = _inverse_distance_sum(kept, index) / full - cost
            if score > best:
                best, chosen = score, r

    for u, v, data in H.edges(data=True):
        data["omst_round"] = round_of.get(_edge_key(H, u, v), 0)
        data["omst_keep"] = 0 < data["omst_round"] <= chosen
    return H


_COMPLEXITY = {
    "global_threshold_filter": {
        "time": "O(m)",
        "space": "O(n + m)",
        "notes": "n=|V|, m=|E|.",
    },
    "strongest_n_ties": {
        "time": "O(m log n)",
        "space": "O(n + m)",
        "notes": "Worst-case across per-node strongest-edge selection.",
    },
    "global_sparsification": {
        "time": "O(m log m)",
        "space": "O(n + m)",
    },
    "primary_linkage_analysis": {
        "time": "O(m)",
        "space": "O(n + m)",
    },
    "edge_betweenness_filter": {
        "time": "O(nm + n^2 log n)",
        "space": "O(n + m)",
        "notes": "Dominated by weighted Brandes edge-betweenness.",
    },
    "node_degree_filter": {
        "time": "O(n + m)",
        "space": "O(n + m)",
    },
    "s_core_backbone": {
        "time": "O(m log m)",
        "space": "O(n + m)",
        "notes": "Peels the nodes with a heap; one pass scores every threshold.",
    },
    "high_salience_skeleton": {
        "time": "O(nm + n^2 log n)",
        "space": "O(n + m)",
        "notes": "Runs a shortest-path tree from each root.",
    },
    "metric_backbone": {
        "time": "O(nm + n^2 log n)",
        "space": "O(n + m)",
        "notes": "Shortest paths from every node, in blocks.",
    },
    "ultrametric_backbone": {
        "time": "O(m log m)",
        "space": "O(n + m)",
        "notes": "One pass over the edges, sorted by length (Kruskal).",
    },
    "spanner_backbone": {
        "time": "O(m^2 + mn log n)",
        "space": "O(n + m)",
        "notes": "Worst case; the length-limited searches usually end after "
        "a few nodes.",
    },
    "doubly_stochastic_filter": {
        "time": "O(I * (n + m) + m log m)",
        "space": "O(n + m)",
        "notes": "I=max_iter for Sinkhorn-Knopp normalization; the "
        "connectivity stage sorts the edges once. smoothing > 0 fills the "
        "matrix: O(I * n^2 + m log m) time, O(n^2) space.",
    },
    "local_scaling_backbone": {
        "time": "O(m log k)",
        "space": "O(n + m)",
        "notes": "Finds each node's k-th largest weight with a heap.",
    },
    "effective_resistance_sparsifier": {
        "time": "O(b^3 + m log m + q log m)",
        "space": "O(b^2 + m)",
        "notes": "b=nodes of the largest biconnected component (exact "
        "resistances by dense Cholesky), q=samples.",
    },
    "spectral_sparsifier": {
        "time": "O(d b^4 + m log m)",
        "space": "O(b^2 + m)",
        "notes": "b=nodes of the largest biconnected component, d=edges_per_node (one "
        "eigendecomposition for each of the d b steps).",
    },
    "edge_collapse_backbone": {
        "time": "O(m log m + m k^3)",
        "space": "O(n + m)",
        "notes": "k=maximum degree. persistent=True: O(m p k^2 log m), p=edges not "
        "dominated when they enter. Worst cases; fast when neighborhoods are "
        "small.",
    },
    "hodge_decomposition": {
        "time": "O(sum_v deg(v)^2 + k (m + t))",
        "space": "O(n + m + t)",
        "notes": "t=triangles, k=LSMR iterations, which grow with the "
        "condition number.",
    },
    "adaptive_flow_backbone": {
        "time": "O(I * n^3)",
        "space": "O(n^2 + m)",
        "notes": "I=iterations (typically hundreds); n and m per connected "
        "component, each iteration inverts a dense matrix.",
    },
    "h_backbone": {
        "time": "O(nm + m log m)",
        "space": "O(n + m)",
        "notes": "Dominated by unweighted edge betweenness (Brandes).",
    },
    "modularity_backbone": {
        "time": "O(n log n + m)",
        "space": "O(n + m)",
        "notes": "Plus one Louvain run, near-linear in m in practice.",
    },
    "planar_maximally_filtered_graph": {
        "time": "O(mn + m log m)",
        "space": "O(n + m)",
    },
    "triangulated_maximally_filtered_graph": {
        "time": "O(n^2 log^2 n)",
        "space": "O(n^2)",
        "notes": "Plus an exact search for the first four nodes, "
        "O(m^2 + mn log n) at worst.",
    },
    "maximum_spanning_tree_backbone": {
        "time": "O(m log n)",
        "space": "O(n + m)",
    },
    "orthogonal_mst_backbone": {
        "time": "O(T * nm log n)",
        "space": "O(n^2 + m)",
        "notes": "T=trees tried (at most max_trees), each with one "
        "all-pairs shortest path computation.",
    },
}

append_complexity_docstrings(globals(), _COMPLEXITY)
