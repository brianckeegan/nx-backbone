"""Evaluation measures for backbones.

Most functions here compare a backbone with the network it came from.
:func:`~nx_backbone.bootstrap_support` measures how much a backbone depends on
chance in the counts.
:func:`~nx_backbone.qap_test` instead tests whether a backbone is associated
with *another* network on the same nodes, such as friendship, geography or an
earlier period.
:func:`~nx_backbone.check_null` compares the network with the null model behind a
backbone's p-values.
"""

from __future__ import annotations

import inspect
import itertools
import math
import operator
from functools import partial
from typing import TYPE_CHECKING, Any, NamedTuple

import networkx as nx

from nx_backbone._docstrings import append_complexity_docstrings
from nx_backbone._typing import as_generator, not_implemented_for
from nx_backbone._weights import python_number

if TYPE_CHECKING:
    from collections.abc import Callable, Hashable, Iterable, Mapping
    from typing import Any, Literal

    import numpy as np
    import numpy.typing as npt

    from nx_backbone._typing import GraphInput, Seed

__all__ = [
    "node_fraction",
    "edge_fraction",
    "weight_fraction",
    "reachability",
    "ks_degree",
    "ks_weight",
    "compare_backbones",
    "bootstrap_support",
    "check_null",
    "qap_test",
]

_QAP_STATISTICS = ("pearson", "spearman")
_QAP_ALTERNATIVES = ("two-sided", "greater", "less")


def node_fraction(original: nx.Graph, backbone: nx.Graph) -> float:
    """Compute the fraction of original nodes that appear in the backbone.

    Only nodes that have at least one edge in the respective graph are
    counted.  Isolated nodes are ignored, and so are nodes of the backbone
    that *original* lacks.

    Parameters
    ----------
    original : graph
        The original NetworkX graph.
    backbone : graph
        The backbone NetworkX graph.

    Returns
    -------
    fraction : float
        Fraction in [0, 1].  Returns 0.0 if *original* has no nodes
        with edges.

    See Also
    --------
    edge_fraction : The share of edges kept.
    compare_backbones : Several measures of several backbones.

    Examples
    --------
    >>> import networkx as nx

    >>> from nx_backbone import node_fraction
    >>> G = nx.les_miserables_graph()
    >>> H = G.edge_subgraph(list(G.edges())[:100]).copy()
    >>> 0.0 < node_fraction(G, H) <= 1.0
    True
    """
    bb_nodes_with_edges = {n for n in backbone.nodes() if backbone.degree(n) > 0}
    orig_nodes_with_edges = {n for n in original.nodes() if original.degree(n) > 0}
    if len(orig_nodes_with_edges) == 0:
        return 0.0
    shared = bb_nodes_with_edges & orig_nodes_with_edges
    return len(shared) / len(orig_nodes_with_edges)


def _check_same_direction(original, backbone):
    """Refuse to match the edges of a directed graph with those of an undirected one."""
    if original.is_directed() != backbone.is_directed():
        a, b = (
            "directed" if G.is_directed() else "undirected"
            for G in (original, backbone)
        )
        raise nx.NetworkXError(
            f"The original graph is {a} and the backbone is {b}, so their edges "
            "cannot be matched. Convert one of them, for example with "
            "G.to_undirected()."
        )


def _shared_edges(original, backbone):
    """The edges ``(u, v, data)`` of *backbone* that *original* also has."""
    _check_same_direction(original, backbone)
    if original.is_multigraph() and backbone.is_multigraph():
        for u, v, key, data in backbone.edges(keys=True, data=True):
            if original.has_edge(u, v, key):
                yield u, v, data
        return
    for u, v, data in backbone.edges(data=True):
        if original.has_edge(u, v):
            yield u, v, data


def edge_fraction(original: nx.Graph, backbone: nx.Graph) -> float:
    """Compute the fraction of original edges preserved in the backbone.

    Edges of the backbone that *original* lacks are ignored.  Parallel edges
    are matched by their keys.

    Parameters
    ----------
    original : graph
        The original NetworkX graph.
    backbone : graph
        The backbone NetworkX graph.

    Returns
    -------
    fraction : float
        Fraction in [0, 1].  Returns 0.0 if *original* has no edges.

    Raises
    ------
    networkx.NetworkXError
        If one graph is directed and the other is not.

    See Also
    --------
    weight_fraction : The share of weight kept.
    compare_backbones : Several measures of several backbones.

    Examples
    --------
    >>> import networkx as nx

    >>> from nx_backbone import edge_fraction
    >>> G = nx.les_miserables_graph()
    >>> H = G.edge_subgraph(list(G.edges())[:100]).copy()
    >>> 0.0 < edge_fraction(G, H) < 1.0
    True
    """
    if backbone.is_multigraph() and not original.is_multigraph():
        # Parallel edges of the backbone are one edge of the original.
        backbone = (nx.DiGraph if backbone.is_directed() else nx.Graph)(backbone)
    shared = sum(1 for _ in _shared_edges(original, backbone))
    if original.number_of_edges() == 0:
        return 0.0
    return shared / original.number_of_edges()


def _edge_weights(edges, weight, func_name):
    """The weight of every edge, or 1 for each if *weight* is ``None``."""
    if weight is None:
        return [1 for _ in edges]
    values = []
    for u, v, data in edges:
        if weight not in data:
            raise nx.NetworkXError(
                f"{func_name}: edge ({u!r}, {v!r}) has no {weight!r} attribute; "
                f"pass the name of the weight attribute via `weight=`, or "
                f"weight=None for an unweighted graph"
            )
        # Python numbers, so that sums do not overflow as NumPy's do.
        values.append(python_number(data[weight]))
    return values


def weight_fraction(
    original: nx.Graph, backbone: nx.Graph, weight: str | None = "weight"
) -> float:
    """Compute the fraction of total edge weight preserved in the backbone.

    Edges of the backbone that *original* lacks are ignored.

    Parameters
    ----------
    original : graph
        The original NetworkX graph.
    backbone : graph
        The backbone NetworkX graph.
    weight : string or None, optional (default="weight")
        Edge attribute key used as the weight.  Every edge of both graphs must
        have it.  ``None`` counts every edge as 1.

    Returns
    -------
    fraction : float
        Fraction in [0, 1], if the shared edges have the same weights in both
        graphs.  Returns 0.0 if *original* has zero total weight.

    Raises
    ------
    NetworkXError
        If an edge has no *weight* attribute, or if one graph is directed and the
        other is not.

    See Also
    --------
    edge_fraction : The share of edges kept.
    compare_backbones : Several measures of several backbones.

    Examples
    --------
    >>> import networkx as nx

    >>> from nx_backbone import (
    ...     weight_fraction,
    ...     global_threshold_filter,
    ...     boolean_filter,
    ... )
    >>> G = nx.les_miserables_graph()
    >>> scored = global_threshold_filter(G, threshold=2)
    >>> H = boolean_filter(scored, "global_threshold_keep")
    >>> 0.0 < weight_fraction(G, H) <= 1.0
    True
    """
    _check_same_direction(original, backbone)
    total_orig = sum(
        _edge_weights(original.edges(data=True), weight, "weight_fraction")
    )
    total_bb = sum(
        _edge_weights(_shared_edges(original, backbone), weight, "weight_fraction")
    )
    return total_bb / total_orig if total_orig != 0 else 0.0


def reachability(G: nx.Graph) -> float:
    """Compute the fraction of ordered node pairs joined by a path.

    For a connected undirected graph (or a strongly connected directed graph)
    this is 1.0.  For a graph with all isolated nodes this is 0.0.  For a
    directed graph, a pair *(i, j)* counts only if *j* can be reached from
    *i* along edge directions.  Graphs with fewer than two nodes have no
    pairs; their reachability is defined as 1.0.

    Parameters
    ----------
    G : graph
        A NetworkX graph.

    Returns
    -------
    fraction : float
        Fraction in [0, 1] of ordered node pairs *(i, j)* for which a
        path exists.

    See Also
    --------
    node_fraction : The share of nodes that keep an edge.

    Examples
    --------
    >>> import networkx as nx

    >>> from nx_backbone import reachability
    >>> G = nx.les_miserables_graph()
    >>> reachability(G)
    1.0
    >>> H = nx.Graph()
    >>> H.add_nodes_from(G.nodes())
    >>> reachability(H)
    0.0
    """
    n = G.number_of_nodes()
    if n <= 1:
        return 1.0
    total_pairs = n * (n - 1)

    if not G.is_directed():
        reachable = sum(len(c) * (len(c) - 1) for c in nx.connected_components(G))
        return reachable / total_pairs

    # Every node of a strongly connected component reaches the rest of its
    # component and every node of each component downstream of it.
    C = nx.condensation(G)  # type: ignore[call-overload]
    size = {c: len(C.nodes[c]["members"]) for c in C}
    reachable = 0
    for c in C:
        downstream = sum(size[d] for d in nx.descendants(C, c))
        reachable += size[c] * (size[c] - 1 + downstream)
    return reachable / total_pairs


def ks_degree(original: nx.Graph, backbone: nx.Graph) -> float:
    """Compute the Kolmogorov-Smirnov statistic between degree distributions.

    Parameters
    ----------
    original : graph
        The original NetworkX graph.
    backbone : graph
        The backbone NetworkX graph.

    Returns
    -------
    statistic : float
        KS statistic in [0, 1].

    See Also
    --------
    ks_weight : The same for edge weights.

    Examples
    --------
    >>> import networkx as nx

    >>> from nx_backbone import ks_degree, global_threshold_filter, boolean_filter
    >>> G = nx.les_miserables_graph()
    >>> H = boolean_filter(global_threshold_filter(G, threshold=2), "global_threshold_keep")
    >>> 0.0 <= ks_degree(G, H) <= 1.0
    True
    """
    import numpy as np
    from scipy import stats as sp_stats

    orig_deg = np.array([d for _, d in original.degree()])
    bb_deg = np.array([d for _, d in backbone.degree()])
    if len(orig_deg) == 0 or len(bb_deg) == 0:
        return 1.0
    stat, _ = sp_stats.ks_2samp(orig_deg, bb_deg)
    return float(stat)


def ks_weight(
    original: nx.Graph, backbone: nx.Graph, weight: str | None = "weight"
) -> float:
    """Compute the Kolmogorov-Smirnov statistic between weight distributions.

    Parameters
    ----------
    original : graph
        The original NetworkX graph.
    backbone : graph
        The backbone NetworkX graph.
    weight : string or None, optional (default="weight")
        Edge attribute key used as the weight.  Every edge of both graphs must
        have it.  ``None`` counts every edge as 1.

    Returns
    -------
    statistic : float
        KS statistic in [0, 1].

    Raises
    ------
    NetworkXError
        If an edge has no *weight* attribute.

    See Also
    --------
    ks_degree : The same for node degrees.
    weight_fraction : The share of weight kept.

    Examples
    --------
    >>> import networkx as nx

    >>> from nx_backbone import ks_weight, global_threshold_filter, boolean_filter
    >>> G = nx.les_miserables_graph()
    >>> H = boolean_filter(global_threshold_filter(G, threshold=2), "global_threshold_keep")
    >>> 0.0 <= ks_weight(G, H) <= 1.0
    True
    """
    import numpy as np
    from scipy import stats as sp_stats

    orig_w = np.array(_edge_weights(original.edges(data=True), weight, "ks_weight"))
    bb_w = np.array(_edge_weights(backbone.edges(data=True), weight, "ks_weight"))
    if len(orig_w) == 0 or len(bb_w) == 0:
        return 1.0
    stat, _ = sp_stats.ks_2samp(orig_w, bb_w)
    return float(stat)


def compare_backbones(
    original: nx.Graph,
    backbones: Mapping[Hashable, nx.Graph],
    measures: Iterable[Callable[..., float]] | None = None,
    weight: str | None = "weight",
) -> dict[Hashable, dict[str, float]]:
    """Compare multiple backbones on a set of evaluation measures.

    Parameters
    ----------
    original : graph
        The original NetworkX graph.
    backbones : dict
        Mapping ``{name: backbone_graph}``.
    measures : iterable of callable, optional
        Each callable has signature ``(original, backbone)`` and returns a
        float; wrap a measure of one graph such as :func:`reachability` in a
        function of both.  Defaults to ``[node_fraction, edge_fraction,
        weight_fraction]``.
    weight : string or None, optional (default="weight")
        Weight attribute, forwarded to every measure that accepts a
        ``weight`` keyword (such as :func:`weight_fraction` and
        :func:`ks_weight`).  Use ``None`` for an unweighted graph.

    Returns
    -------
    results : dict
        ``{backbone_name: {measure_name: value}}``.

    Raises
    ------
    NetworkXError
        If a measure needs weights, as :func:`weight_fraction` among the
        defaults does, and an edge has no *weight* attribute.
    ValueError
        If two different *measures* have the same name.

    See Also
    --------
    graph_difference : Which nodes and edges a backbone drops.
    qap_test : Compare a backbone with another network.

    Examples
    --------
    >>> import networkx as nx

    >>> from nx_backbone import (
    ...     compare_backbones,
    ...     edge_fraction,
    ...     global_threshold_filter,
    ...     boolean_filter,
    ... )
    >>> G = nx.les_miserables_graph()
    >>> H = boolean_filter(global_threshold_filter(G, threshold=2), "global_threshold_keep")
    >>> results = compare_backbones(G, {"threshold": H}, measures=[edge_fraction])
    >>> "edge_fraction" in results["threshold"]
    True
    """
    if measures is None:
        measures = [node_fraction, edge_fraction, weight_fraction]
    measures = list(measures)  # it is iterated once per backbone
    named: dict[str, Any] = {}
    for m in measures:
        name = getattr(m, "__name__", repr(m))
        if named.setdefault(name, m) is not m:
            raise ValueError(
                f"Two measures are named {name!r}, but the result has one entry per "
                "name. Define them as functions with different names."
            )

    takes_weight = {m: _accepts_weight(m) for m in measures}
    results: dict[Hashable, dict[str, float]] = {}
    for name, bb in backbones.items():
        results[name] = {}
        for m in measures:
            kwargs = {"weight": weight} if takes_weight[m] else {}
            results[name][getattr(m, "__name__", repr(m))] = m(original, bb, **kwargs)
    return results


# Statistics that check_null compares, in the order it reports them.
_NULL_STATISTICS = (
    "edges",
    "max_weight",
    "max_degree",
    "max_strength",
    "transitivity",
    "shared_partners",
    "mean_distance",
)

# Why a method has no null that check_null can simulate.
_PER_NODE = (
    "it tests how each node divides its strength among its links, one node at a "
    "time, and defines no distribution of whole networks"
)
_NO_NULL = {
    "disparity_filter": _PER_NODE,
    "disparity": _PER_NODE,
    "polya_filter": _PER_NODE,
    "direction_filter": (
        "it takes the total weight of every pair of nodes from the network and "
        "only models how that weight splits between the two directions"
    ),
    "lans_filter": (
        "it ranks each weight among the weights of its node and has no null model"
    ),
    "lans": "it ranks each weight among the weights of its node and has no null model",
    "multiple_linkage_analysis": "it fits ideal distributions and has no null model",
    "mdl_backbone": "it minimizes a description length and has no null model",
    "glab_filter": (
        "it tests one edge at a time and defines no distribution of whole networks"
    ),
}


def _null_models():
    """``{method: (sampler, statistics that the null reproduces)}``.

    ``sampler(G, rng, **parameters)`` yields networks from the null without
    end.  Those statistics equal the observed ones, always or on average.
    """
    from nx_backbone import bipartite, statistical

    unit_edges = statistical._marginal_likelihood_null
    models = {
        "marginal_likelihood_filter": (unit_edges, ()),
        "mlf": (unit_edges, ()),
        "noise_corrected_filter": (unit_edges, ()),
        "hypergeometric_filter": (statistical._hypergeometric_null, ()),
        "covariate_filter": (statistical._covariate_null, ()),
        "ecm_filter": (statistical._ecm_null, ("edges",)),
        "gloss_filter": (
            statistical._gloss_null,
            (
                "edges",
                "max_degree",
                "transitivity",
                "shared_partners",
                "mean_distance",
            ),
        ),
    }
    for model in ("sdsm", "fdsm", "fixedfill", "fixedrow", "fixedcol"):
        models[model] = (partial(bipartite._null_projections, model), ())
    return models


def _network_statistics(H, weight, names):
    """The statistics *names* of :data:`_NULL_STATISTICS`, without self-loops."""
    import numpy as np
    import scipy.sparse as sp
    from scipy.sparse.csgraph import shortest_path

    index = {v: i for i, v in enumerate(H)}
    n = len(index)
    links = [
        (index[u], index[v], float(w)) for u, v, w in H.edges(data=weight) if u != v
    ]
    i, j = np.array([e[:2] for e in links], dtype=np.intp).reshape(-1, 2).T
    w = np.array([e[2] for e in links])
    ends = np.concatenate([i, j])
    degree = np.bincount(ends, minlength=n)
    out: dict[str, float] = {
        "edges": len(w),
        "max_weight": float(w.max(initial=0.0)),
        "max_degree": int(degree.max(initial=0)),
        "max_strength": float(
            np.bincount(ends, weights=np.concatenate([w, w])).max(initial=0.0)
        ),
    }
    if {"transitivity", "shared_partners"} & set(names):
        # Links in either direction, once per ordered pair.
        A = sp.csr_array((np.ones(2 * len(w)), (ends, np.r_[j, i])), shape=(n, n))
        A.data[:] = 1.0
        k = A.sum(axis=1)
        closed = float((A @ A).multiply(A).sum())
        out["transitivity"] = closed / max(float((k * (k - 1)).sum()), 1.0)
        out["shared_partners"] = closed / max(A.nnz, 1)
    if "mean_distance" in names:
        A = sp.csr_array((np.ones(len(w)), (i, j)), shape=(n, n))
        total = pairs = 0
        for start in range(0, n, 256):  # a dense block of rows at a time
            d = shortest_path(
                A,
                directed=H.is_directed(),
                unweighted=True,
                indices=np.arange(start, min(start + 256, n)),
            )
            reached = d[np.isfinite(d)]
            total += reached.sum()
            pairs += np.count_nonzero(reached)
        out["mean_distance"] = float(total / pairs) if pairs else math.nan
    return {name: out[name] for name in names}


def check_null(
    G: GraphInput,
    method: str | Callable[..., nx.Graph] = "marginal_likelihood_filter",
    n_simulations: int = 100,
    statistics: Iterable[str | Callable[[nx.Graph], float]] | None = None,
    weight: str = "weight",
    seed: Seed = None,
    return_simulations: bool = False,
    **null_kwargs: Any,
) -> dict[str, dict[str, Any]]:
    r"""Compare a network with simulations of the null model behind a filter.

    The p-values of a backbone method are only as good as its null model.
    This function draws *n_simulations* networks from the null that *method*
    fits to *G*, computes the same statistics on each, and shows where the
    observed network falls among them: the usual check of a network model
    [1]_, [2]_, applied to the nulls of this package.  It describes how the
    network differs from the null; it does not say whether to use the method.

    Parameters
    ----------
    G : graph
        The network that *method* scores: a weighted graph or, for a bipartite
        method, a bipartite graph or an agents x artifacts incidence matrix.
        For bipartite methods the statistics are those of the projection on
        the agents, weighted by co-occurrence (:func:`simple_projection`).
    method : string or callable, optional (default="marginal_likelihood_filter")
        The method whose null is simulated, by name or as the function itself
        (or a :func:`functools.partial` of it with *null_kwargs*): ``"marginal_likelihood_filter"``
        (or ``"mlf"``), ``"noise_corrected_filter"``,
        ``"hypergeometric_filter"``, ``"covariate_filter"``, ``"ecm_filter"``,
        ``"gloss_filter"``,
        ``"sdsm"``, ``"fdsm"``, ``"fixedfill"``, ``"fixedrow"`` or
        ``"fixedcol"``.  Other methods have no null for a whole network; see
        Notes.
    n_simulations : int, optional (default=100)
        Number of networks to simulate.
    statistics : iterable of string or callable, optional
        What to compare: names from the list in Notes, or functions that take
        a graph and return a number, reported under their ``__name__``.
        Defaults to every statistic in the list.
    weight : string, optional (default="weight")
        Edge attribute key used as the weight.
    seed : integer, random_state, or None (default)
        Random state for the simulated networks: an integer, a
        :class:`random.Random`, or a NumPy ``RandomState`` or ``Generator``.
        See :ref:`Randomness<networkx:randomness>`.  For a given seed the
        result does not depend on the order of the nodes and edges of *G*,
        unless two nodes have the same string form.
    return_simulations : bool, optional (default=False)
        If ``True``, each entry also holds the simulated values, under
        ``"simulated"``, for a histogram or a box plot.
    **null_kwargs : dict
        The arguments of *method* that change its null: ``unit``; ``sides`` of
        :func:`marginal_likelihood_filter`, :func:`noise_corrected_filter`,
        :func:`covariate_filter` and :func:`ecm_filter`;
        ``groups`` and ``self_loops`` of :func:`hypergeometric_filter`;
        ``covariates`` and ``family`` of :func:`covariate_filter`;
        ``max_iter`` and ``tol`` of :func:`ecm_filter`; ``agent_nodes`` of the
        bipartite methods.

    Returns
    -------
    results : dict
        ``{statistic: entry}``, where each entry is a dictionary with

        - ``"observed"``: the value for *G*;
        - ``"median"``, ``"low"`` and ``"high"``: the median and the 2.5% and
          97.5% quantiles of the simulated values;
        - ``"pvalue"``: the two-sided Monte Carlo p-value, twice the smaller
          of the shares of networks, *G* included, with a value at least as
          large or at least as small.  It cannot be below
          ``2 / (n_simulations + 1)``;
        - ``"constrained"``: ``True`` if the null reproduces this statistic by
          construction, so that agreement says nothing.

        A value that is undefined (NaN) for *G* gives NaN; simulated
        networks for which it is undefined are left out.

    Raises
    ------
    NetworkXError
        If *G* has no edge between distinct nodes, or is not valid input for
        *method*.
    NetworkXNotImplemented
        If *G* is a multigraph, or is directed and *method* is bipartite.
    TypeError
        If *null_kwargs* has an argument that the null does not depend on.
    ValueError
        If *method* has no null that can be simulated, a statistic is
        unknown or named twice, or *n_simulations* is less than 1.

    See Also
    --------
    compare_backbones : Compare backbones with the original network.

    Notes
    -----
    **Reading the result.**  A null model is meant to differ from the data
    where the data have structure: backbones look for ties that the null does
    not explain.  A mismatch is therefore no reason to reject a method, nor a
    match a reason to trust it, and a small p-value here only says that the
    difference is not simulation noise.  Look at *which* statistics differ,
    and whether that is what you mean to test:

    - *edges*, *max_weight*: fewer edges and larger weights than simulated
      mean that weight is concentrated on fewer pairs than the null allows.
      If that reflects how the weights arise (events come in bursts, or most
      pairs never meet) rather than ties you want to find, p-values are too
      small.
    - *max_degree*, *max_strength*: whether the null reproduces the hubs.
    - *transitivity*, *shared_partners*, *mean_distance*: clustering and
      distances.  None of the nulls has clustering beyond what the degrees or
      strengths imply, except :func:`gloss_filter`, which keeps the links
      as they are.  An excess is structure that the p-values of single edges
      do not account for.

    For example, networks of 100 nodes were simulated with nothing to find
    and a mean strength of 100 (8 each).  With Poisson weights,
    :func:`marginal_likelihood_filter` gave 2% of the node pairs a p-value of
    at most 0.05, and the number of edges was within 1% of the simulated
    median on average.  With negative binomial weights of the same mean, whose
    variance grows as :math:`\mu + 2\mu^2`, it gave 8% of the pairs such a
    p-value; the networks had 28% fewer edges than the null, and a largest
    weight 2.7 times as large.

    **What it does not show.**  A network can match its null and still have
    many small p-values on its edges, because the p-values of these filters
    are over all pairs of nodes (see the Notes of :func:`ecm_filter`).  To see
    how many edges a filter would keep if the null were true, count them as a
    statistic of your own, as in the second example.

    **Statistics.**  All ignore self-loops.  *edges*: number of edges;
    *max_weight*, *max_degree*, *max_strength*: the largest values, over in-
    and out-edges for directed graphs; *transitivity*: share of connected
    triples that are closed; *shared_partners*: mean number of common
    neighbors of linked nodes (both ignore edge directions);
    *mean_distance*: mean number of steps between nodes joined by a path,
    along edge directions.

    **The nulls.**  Each is fitted to *G* and simulated as follows.

    - ``marginal_likelihood_filter`` and ``noise_corrected_filter``: each
      unit edge picks both endpoints in proportion to their strengths.  A
      unit edge can join a node to itself; if *G* has no self-loops, these
      are discarded, so that the simulated networks have slightly less
      weight than *G*.  With ``sides=``, it joins nodes of different kinds.
    - ``hypergeometric_filter``: the same within each pair of groups, with
      the block totals fixed.  Unit edges are drawn with replacement; the
      filter draws without, from an urn so large that this changes the
      variance of a weight by a share of at most one over the strength of
      its group.
    - ``covariate_filter``: independent negative binomial or Poisson counts
      with the fitted means.
    - ``ecm_filter``: independent links with the fitted probabilities, and
      geometric weights.  With ``sides=``, both join only nodes of different
      kinds.
    - ``gloss_filter``: the links of *G*, with weights drawn from the
      observed ones.
    - ``sdsm``: independent cells with the :func:`bicm` probabilities.
      ``fdsm``: a curveball Markov chain with fixed agent and artifact
      degrees, so successive networks are not quite independent.
      ``fixedfill``, ``fixedrow`` and ``fixedcol``: uniform incidence
      matrices with that margin fixed.

    :func:`disparity_filter` and :func:`polya_filter` have nulls for the links
    of one node at a time, which do not combine into a network: each weight
    would be drawn twice.  :func:`direction_filter` takes the total weight of
    every pair of nodes as given and only models its direction, so its null
    says nothing about which nodes are linked or how strongly.
    :func:`lans_filter`,
    :func:`multiple_linkage_analysis`, :func:`mdl_backbone` and the
    structural methods have no null model.  All raise :class:`ValueError`.

    **Calibration.**  The null is fitted to the network it is compared with,
    so the p-values are not exact.  Over 40 networks simulated from each of
    seven nulls (fitted to Les Misérables, as it is or with random edge
    directions, and to the karate club with groups) and then checked with 39
    simulations, between 0% and 7% of all p-values were at most 0.05.  The
    exception was *mean_distance*, at up to 25%: nodes that lose all
    their links in one simulation cannot get them back in the next.

    **Cost.**  Each simulation builds a graph; the default statistics add a
    breadth-first search from every node.  Leaving out ``"mean_distance"``
    saves half or more of the time for networks of thousands of nodes.

    References
    ----------
    .. [1] Hunter, D. R., Goodreau, S. M., & Handcock, M. S. (2008). Goodness
       of fit of social network models. *Journal of the American Statistical
       Association*, 103(481), 248-258.
    .. [2] Cranmer, S. J., Leifeld, P., McClurg, S. D., & Rolfe, M. (2017).
       Navigating the range of statistical tools for inferential network
       analysis. *American Journal of Political Science*, 61(1), 237-251.

    Examples
    --------
    The null of the marginal likelihood filter spreads the weights of Les
    Misérables over far more pairs than are linked.  The enhanced
    configuration model reproduces the number of links and the largest
    weight, but not the clustering:

    >>> import networkx as nx
    >>> from nx_backbone import check_null, marginal_likelihood_filter
    >>> G = nx.les_miserables_graph()
    >>> names = ["edges", "max_weight", "transitivity"]
    >>> for method in ["marginal_likelihood_filter", "ecm_filter"]:
    ...     print(method)
    ...     for name, r in check_null(G, method, statistics=names, seed=1).items():
    ...         print(f"{name:13}{r['observed']:7.2f}{r['low']:8.2f}{r['high']:8.2f}")
    marginal_likelihood_filter
    edges         254.00  435.00  483.52
    max_weight     31.00    9.00   17.05
    transitivity    0.50    0.43    0.48
    ecm_filter
    edges         254.00  230.95  278.52
    max_weight     31.00   19.48   70.35
    transitivity    0.50    0.20    0.28

    Any function of a graph can be a statistic.  This one counts the edges
    that the marginal likelihood filter would keep.  It keeps 126 of the
    observed ones, and about 40 in networks from its own null:

    >>> def kept(H):
    ...     scored = marginal_likelihood_filter(H)
    ...     return sum(p < 0.05 for *_, p in scored.edges(data="ml_pvalue"))
    >>> r = check_null(G, "marginal_likelihood_filter", statistics=[kept], seed=1)
    >>> r["kept"]["observed"], r["kept"]["median"]
    (126.0, 41.0)
    """
    import numpy as np

    from nx_backbone import bipartite, statistical
    from nx_backbone.temporal import _bound_kwargs

    models = _null_models()
    if callable(method):
        null_kwargs = _bound_kwargs(method, null_kwargs)
        base = getattr(method, "func", method)  # look through functools.partial
        method = getattr(base, "__name__", repr(base))
    if method in _NO_NULL:
        raise ValueError(f"{method} has no null to simulate: {_NO_NULL[method]}.")
    if method not in models:
        raise ValueError(
            f"check_null cannot simulate a null for method {method!r}. Choose one "
            f"of: {', '.join(models)}."
        )
    sampler, constrained = models[method]
    allowed = set(inspect.signature(sampler).parameters) - {"B", "G", "rng", "weight"}
    if unknown := set(null_kwargs) - allowed:
        raise TypeError(
            f"check_null got unexpected arguments {sorted(unknown)} for {method}, "
            f"whose null depends on {sorted(allowed) or 'no arguments'}."
        )
    if n_simulations < 1:
        raise ValueError(f"n_simulations must be at least 1, got {n_simulations!r}.")
    wanted: dict[str, Callable[[nx.Graph], float] | None] = {}
    for s in _NULL_STATISTICS if statistics is None else statistics:
        name = s if isinstance(s, str) else getattr(s, "__name__", repr(s))
        if isinstance(s, str) and s not in _NULL_STATISTICS:
            raise ValueError(
                f"Unknown statistic {s!r}. Pass a function of a graph, or one of: "
                f"{', '.join(_NULL_STATISTICS)}."
            )
        if name in wanted:
            raise ValueError(f"Two statistics are named {name!r}.")
        wanted[name] = None if isinstance(s, str) else s
    built_in = [name for name, func in wanted.items() if func is None]

    def measure(H):
        values = _network_statistics(H, weight, built_in) if built_in else {}
        for name, func in wanted.items():
            values[name] = values[name] if func is None else float(func(H))
        return values

    rng = as_generator(seed)
    if isinstance(sampler, partial):  # a bipartite model: compare projections
        bipartite._reject_directed_or_multigraph(G)
        inc = bipartite._incidence(G, null_kwargs.get("agent_nodes"))
        observed = bipartite._projection_graph(inc, "simple", weight=weight)
        networks = sampler(G, rng, weight=weight, **null_kwargs)
    else:
        if not isinstance(G, nx.Graph):
            raise nx.NetworkXError(f"{method} needs a graph, got {type(G).__name__}.")
        if G.is_multigraph():
            raise nx.NetworkXNotImplemented("not implemented for multigraph type")
        # A fixed order, so that a seed does not depend on the input order.
        observed = G.__class__()
        observed.add_nodes_from(sorted(G.nodes(data=True), key=lambda nd: str(nd[0])))
        rank = {v: i for i, v in enumerate(observed)}
        edges = (
            (u, v, d) if G.is_directed() or rank[u] <= rank[v] else (v, u, d)
            for u, v, d in G.edges(data=True)
        )
        observed.add_edges_from(sorted(edges, key=lambda e: (rank[e[0]], rank[e[1]])))
        if "covariates" in null_kwargs:  # arrays follow the order of G
            order = [i for i, _ in sorted(enumerate(G), key=lambda e: rank[e[1]])]
            sides, first = null_kwargs.get("sides"), None
            if sides is not None:
                first = statistical._first_side(G, sides, "check_null")
            tables = statistical._covariate_tables(G, null_kwargs["covariates"], first)
            null_kwargs["covariates"] = {
                name: x[np.ix_(order, order)] for name, x in tables.items()
            }
        networks = sampler(observed, rng, weight=weight, **null_kwargs)
    if observed.number_of_edges() == nx.number_of_selfloops(observed):
        raise nx.NetworkXError(
            "The network has no edges between distinct nodes, so there is nothing "
            "to compare with a null model."
        )
    loops = nx.number_of_selfloops(observed) > 0

    simulated: dict[str, list[float]] = {name: [] for name in wanted}
    for H in itertools.islice(networks, n_simulations):
        if not loops:
            H.remove_edges_from(list(nx.selfloop_edges(H)))
        for name, value in measure(H).items():
            simulated[name].append(value)

    actual = measure(observed)
    result: dict[str, dict[str, Any]] = {}
    for name, draws in simulated.items():
        value = actual[name]
        x = np.array([v for v in draws if not math.isnan(v)])
        low = median = high = pvalue = math.nan
        if len(x) and not math.isnan(value):
            low, median, high = np.quantile(x, [0.025, 0.5, 0.975]).tolist()
            # Values that differ by rounding only are ties.
            near = np.isclose(x, value, rtol=1e-9, atol=0.0)
            tail = min((near | (x > value)).sum(), (near | (x < value)).sum())
            pvalue = min(1.0, 2.0 * (int(tail) + 1) / (len(x) + 1))
        result[name] = {
            "observed": value,
            "median": median,
            "low": low,
            "high": high,
            "pvalue": pvalue,
            "constrained": name in constrained and wanted[name] is None,
        }
        if return_simulations:
            result[name]["simulated"] = draws
    return result


def _accepts_weight(func):
    try:
        params = inspect.signature(func).parameters
    except (TypeError, ValueError):
        return False
    return "weight" in params or any(
        p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()
    )


@not_implemented_for("multigraph")
def bootstrap_support(
    G: nx.Graph,
    method: str | Callable[..., nx.Graph],
    *,
    key: str | None = None,
    threshold: float | None = None,
    mode: Literal["below", "above"] | None = None,
    mtc: str | None = None,
    sign: Literal[1, -1] | None = 1,
    unit: float = 1,
    n_resamples: int = 200,
    seed: Seed = None,
    **method_kwargs: Any,
) -> nx.Graph:
    """Score each edge by how often a backbone keeps it when counts are redrawn.

    Weights that count events would come out differently if the events were
    observed again.  This draws a new count for every edge from a Poisson
    distribution with the observed count as its mean (the parametric
    bootstrap of [1]_), extracts the backbone of the redrawn network,
    repeats, and reports for every edge the share of redraws whose backbone
    contains it.  It shows which edges of a backbone hang on a few events.

    Parameters
    ----------
    G : graph
        A NetworkX graph whose edge weights are counts, or multiples of
        *unit*.
    method : str or callable
        The backbone method, as a function or by name (``"disparity_filter"``
        or an alias such as ``"disparity"``): any static weighted or
        unweighted scorer.  It is called as ``method(G, **method_kwargs)`` on
        *G* and on each redrawn network.
    key : str or None, optional (default=None)
        The edge attribute to cut on.  ``None`` looks the method up in
        ``nx_backbone.describe.SCORE_KEYS`` (``"disparity_pvalue"``
        for the disparity filter, ``"mst_keep"`` for the maximum spanning
        tree, ...); a function outside the registry needs *key*.
    threshold : float or None, optional (default=None)
        The cut for a numeric *key*, applied with
        :func:`~nx_backbone.threshold_filter` to every redraw.  ``None``
        means 0.05 for a p-value (a key ending in ``_pvalue``) and is an
        error for other scores.  Not used with a ``*_keep`` flag, which is
        applied with :func:`~nx_backbone.boolean_filter`.
    mode : {"below", "above"} or None, optional (default=None)
        As in :func:`~nx_backbone.threshold_filter`.  ``None`` means
        ``"below"`` for a p-value and ``"above"`` for other scores.
    mtc : string or None, optional (default=None)
        Multiple-testing correction applied within each redraw (see
        :func:`~nx_backbone.adjust_pvalues`); p-values only.  ``None`` and
        ``"none"`` apply no correction.
    sign : {1, -1} or None, optional (default=1)
        For signed scorers (``signed=True``, which add a ``sign``
        attribute): keep only the significantly strong (``1``) or weak
        (``-1``) edges, or both (``None``).  Ignored for edges without a
        ``sign`` attribute.
    unit : float, optional (default=1)
        Weight of one count: the redrawn weight is *unit* times a Poisson
        draw with mean ``weight / unit``.  Also passed to *method* if it has a
        ``unit`` parameter.
    n_resamples : int, optional (default=200)
        Number of redrawn networks.
    seed : integer, random_state, or None (default)
        Random state for the redraws: an integer, a :class:`random.Random`, or
        a NumPy ``RandomState`` or ``Generator``.  See
        :ref:`Randomness<networkx:randomness>`.
    **method_kwargs
        Passed to *method*.  A ``weight`` entry also names the attribute that
        is redrawn (default ``"weight"``).

    Returns
    -------
    H : graph
        The graph *method* returns for *G*, with its scores, plus the edge
        attribute ``bootstrap_support``: the share of the redraws, from 0 to
        1, whose backbone contains the edge.  Filter *H* on the method's own
        score as usual to get the backbone with the support of each of its
        edges, or on ``bootstrap_support`` with
        :func:`~nx_backbone.threshold_filter` and ``mode="above"``.

    Raises
    ------
    ValueError
        If *method* is not a static weighted or unweighted method, *key* is
        needed but not given, *threshold*, *mode* or *mtc* do not fit *key*,
        *sign* is unknown or needs a signed scorer, *unit* is not a finite
        number above 0, or *n_resamples* is below 1.
    NetworkXError
        If a weight is missing, not numeric, negative, NaN or infinite, or if
        *method* gives an edge of a redrawn network a NaN *key*.
    NetworkXNotImplemented
        If *G* is a multigraph, or *method* does not support its graph type.

    Warns
    -----
    UserWarning
        If a count ``weight / unit`` is not an integer.  Weights that are not
        counts (correlations, distances, shares) should not be redrawn this
        way.

    See Also
    --------
    backbone_stability : How often the backbones of the successive steps of a
        temporal network keep each edge: change over time, not chance.
    consensus_backbone : The edges that several methods agree on.

    Notes
    -----
    **What it does not say.**  The support measures how sensitive the backbone
    is to chance in the counts.  It is not the probability that an edge is
    real, and it is not an error rate: an edge can be in every redraw and
    still be what the method keeps by mistake.  Each redraw adds a second
    round of noise to counts that are already noisy.

    **It is too optimistic for the edges that were kept.**  They were kept
    partly because their counts happened to be high, and the redraws are
    centered on those counts.  In simulations where the true rates were known
    (three networks, six methods, Poisson counts), the edges that a backbone kept were kept again in 51% to 84% of
    independent samples, depending on the network and the method, while their
    mean support was 3 to 19 points higher: 0.70 against 0.51 for the maximum
    spanning tree of a network with the weights of Les Misérables as rates.
    Use the support to compare the edges of one backbone, not as an estimate
    of how often a new sample would confirm them.

    **For which methods.**  It says most for methods that only flag edges,
    such as spanning trees and the metric backbone, which otherwise give no
    hint of which edges are close calls.  In the same simulations the rank
    correlation between the support of the kept edges and how often
    independent samples kept them again averaged 0.71 for these methods,
    against 0.58 for the weight.  For methods with p-values it adds little to
    the p-value: the two ranked the kept edges nearly alike (0.80 to 0.97).

    **What is redrawn.**  Draws are independent, so the total weight and the
    strengths vary too.  An edge whose draw is 0 is absent from that redraw
    and counts as not kept; a count of 1 is lost in 37% of the redraws.  A
    pair without an edge stays without one: its rate is estimated as 0,
    although an observed count of 0 is compatible with a small positive rate.

    **Other noise.**  Events that come in bursts vary more than Poisson
    counts, and the support is then too optimistic: when every event in the
    simulations above came in a group of three, independent samples kept 39%
    to 75% of the edges again and the mean support was 0.65 to 0.94.  The
    variance of a redrawn weight is ``unit * weight``, so if events arrive in groups of
    about ten, ``unit=10`` gives noise of about the right size, but also a
    warning about the counts that are not multiples of ten.  If the
    events themselves are at hand, resample them (or the days, people or
    documents they come from) instead.

    **Subsampling.**  Stability selection [2]_ takes random halves of the data
    instead of a bootstrap, and bounds the number of false selections under
    assumptions about exchangeable noise that a backbone does not meet, so no
    such bound is offered here.  In the simulations above random halves
    ranked the kept edges about as well as Poisson redraws did.

    **Precision, order and cost.**  With *r* redraws the standard error of a
    support *p* is :math:`\\sqrt{p(1 - p)/r}`, at most 0.035 for 200.  Draws
    are assigned to the edges sorted by the string form of their endpoints,
    so for a given *seed* they do not depend on the order of nodes and edges,
    provided the nodes have distinct string forms.  The cost is that of
    *method* times ``n_resamples + 1``.  To pass *method* an argument named
    like one of this function's own (the ``seed`` of
    :func:`~nx_backbone.modularity_backbone`, for example), bind it with
    :func:`functools.partial`; the score key is still looked up.

    References
    ----------
    .. [1] Rosvall, M., & Bergstrom, C. T. (2010). Mapping change in large
       networks. *PLoS ONE*, 5(1), e8694.
    .. [2] Meinshausen, N., & Bühlmann, P. (2010). Stability selection.
       *Journal of the Royal Statistical Society: Series B*, 72(4), 417-473.

    Examples
    --------
    The disparity filter keeps 9 edges of Les Misérables at the 0.05 level.
    Most of them would often be missing if the scenes were counted again:

    >>> import networkx as nx
    >>> import nx_backbone as nb
    >>> G = nx.les_miserables_graph()
    >>> H = nb.bootstrap_support(G, "disparity_filter", seed=1)
    >>> backbone = nb.threshold_filter(H, "disparity_pvalue", 0.05)
    >>> backbone.number_of_edges()
    9
    >>> firm = nb.threshold_filter(backbone, "bootstrap_support", 0.9, mode="above")
    >>> firm.number_of_edges()
    2
    """
    import numpy as np

    from nx_backbone.filters import _copy_keep_order
    from nx_backbone.statistical import (
        _as_count,
        _validate_unit,
        _warn_non_integer_counts,
    )
    from nx_backbone.structural import _check_weights, _edge_key, _str_tie_key
    from nx_backbone.temporal import (
        _bound_kwargs,
        _cut_settings,
        _kept_edges,
        _resolve_scorer,
        _score_graph,
    )

    caller = "bootstrap_support"
    name, func, key = _resolve_scorer(method, key, caller)
    flag, cut, side = _cut_settings(key, threshold, mode, mtc, sign)
    _validate_unit(unit)
    n_resamples = operator.index(n_resamples)
    if n_resamples < 1:
        raise ValueError(f"n_resamples must be at least 1, got {n_resamples}")
    bound = _bound_kwargs(method, method_kwargs)
    weight = bound.get("weight", "weight")
    if "unit" not in bound and "unit" in inspect.signature(func).parameters:
        method_kwargs["unit"] = unit

    if G.number_of_edges() == 0:
        return func(G, **method_kwargs)
    _check_weights(G, weight, caller, sign="nonnegative")
    _warn_non_integer_counts(
        G, weight, unit, caller, "each is used as the mean of its redraws."
    )
    H = _copy_keep_order(_score_graph(G, name, func, key, method_kwargs, "input"))

    edges = list(G.edges(data=True))
    order = sorted(range(len(edges)), key=lambda i: _str_tie_key(G, *edges[i][:2]))
    mean = np.array([_as_count(edges[i][2][weight], unit) for i in order], dtype=float)
    if mean.max() > 9.2e18:  # the limit of numpy.random.Generator.poisson
        raise ValueError(
            f"{caller}: counts above 9.2e18 cannot be redrawn, and the largest weight "
            f"is {mean.max():.3g} units. Pass a larger unit=."
        )
    rng = as_generator(seed)
    n_kept = dict.fromkeys((_edge_key(G, u, v) for u, v, _ in edges), 0)
    counts = [0] * len(edges)
    for k in range(n_resamples):
        for i, count in zip(order, rng.poisson(mean).tolist()):
            counts[i] = count
        R = G.__class__()
        R.graph.update(G.graph)
        R.add_nodes_from(G.nodes(data=True))
        R.add_edges_from(
            (u, v, {**d, weight: count if unit == 1 else count * unit})
            for (u, v, d), count in zip(edges, counts)
            if count
        )
        if R.number_of_edges() == 0:
            continue
        scored = _score_graph(R, name, func, key, method_kwargs, f"redraw {k}")
        for u, v in _kept_edges(R, scored, name, key, (flag, cut, side, mtc, sign)):
            n_kept[_edge_key(G, u, v)] += 1

    for u, v, d in H.edges(data=True):
        d["bootstrap_support"] = n_kept.get(_edge_key(G, u, v), 0) / n_resamples
    return H


class QAPResult(NamedTuple):
    """Result of :func:`qap_test`.

    Attributes
    ----------
    statistic : float
        The observed correlation.
    pvalue : float
        The p-value of the test.
    null_distribution : numpy.ndarray
        The correlation after each random relabeling.

    Examples
    --------
    >>> import networkx as nx
    >>> from nx_backbone import qap_test
    >>> G = nx.les_miserables_graph()
    >>> statistic, pvalue, null = qap_test(G, G, n_permutations=99, seed=0)
    >>> round(statistic, 6), pvalue, len(null)
    (1.0, 0.01, 99)
    """

    statistic: float
    pvalue: float
    null_distribution: npt.NDArray[np.float64]


def qap_test(
    G: nx.Graph,
    H: nx.Graph,
    weight: str | None = None,
    statistic: Literal["pearson", "spearman"] = "pearson",
    alternative: Literal["two-sided", "greater", "less"] = "two-sided",
    n_permutations: int = 999,
    seed: Seed = None,
) -> QAPResult:
    """Test whether two networks on the same nodes are associated.

    **Do not use this test to compare two backbones of the same graph, or a
    backbone with the graph it came from.** Their edges come from the same
    source, so they are associated by construction, and a small p-value says
    nothing. Use it to compare a backbone with a network measured
    independently of it: friendship, geography, an earlier period.

    The quadratic assignment procedure (QAP, or Mantel test) [1]_ correlates
    the two networks over all pairs of nodes, then relabels the nodes of one
    of them at random, many times, and correlates again. The p-value is the
    share of relabelings with an association at least as strong as the
    observed one. A relabeling moves whole rows and columns of the adjacency
    matrix together, so each network keeps its structure, hubs included. An
    ordinary correlation test treats the pairs as independent, which they are
    not: pairs that share a node are related.

    Parameters
    ----------
    G, H : graph
        Two NetworkX graphs with the same nodes, both directed or both
        undirected. Node order does not matter, and self-loops are ignored.
        A pair without an edge has the value 0, and pairs without an edge in
        either network count too.
    weight : string or None, optional (default=None)
        Edge attribute that holds the value of a pair, in both graphs. With
        None, every edge has the value 1, so the test compares which pairs
        are linked. The two graphs may use different units.
    statistic : {"pearson", "spearman"}, optional (default="pearson")
        The correlation. ``"spearman"`` correlates the ranks of the values
        instead, so a few very large weights do not dominate it. The two are
        equal if ``weight`` is None.
    alternative : {"two-sided", "greater", "less"}, optional (default="two-sided")
        Which relabelings count as at least as strong: those whose correlation
        is at least as large as the observed one (``"greater"``), at most as
        large (``"less"``), or at least as far from zero (``"two-sided"``).
    n_permutations : int, optional (default=999)
        Number of random relabelings. The smallest possible p-value is
        ``1 / (n_permutations + 1)``.
    seed : integer, random_state, or None (default)
        Random state for the relabelings: an integer, a :class:`random.Random`,
        or a NumPy ``RandomState`` or ``Generator``.  See
        :ref:`Randomness<networkx:randomness>`.

    Returns
    -------
    result : QAPResult
        A named tuple with fields ``statistic`` (the observed correlation),
        ``pvalue``, and ``null_distribution`` (the correlations of the random
        relabelings, a NumPy array of length *n_permutations*).

    Raises
    ------
    NetworkXError
        If the graphs do not have the same nodes, if one is directed and the
        other is not, if an edge has no numeric, finite *weight*, or if one
        network has the same value on every pair (no edges, for example), so
        that no correlation is defined.
    NetworkXNotImplemented
        If a graph is a multigraph.
    ValueError
        If *statistic*, *alternative* or *n_permutations* is invalid.

    See Also
    --------
    compare_backbones : Compare backbones of one graph descriptively.

    Notes
    -----
    **What the test assumes.** The p-value is valid if, when the networks are
    unrelated, every assignment of the nodes of one network to the nodes of
    the other is equally likely. It counts the observed labeling as one of
    the relabelings, ``(count + 1) / (n_permutations + 1)``, so it is never 0.

    **What a small p-value means.** That the labels matter, not that the two
    networks agree pair by pair. If the same nodes are hubs in both networks,
    the hubs' pairs are linked in both, and the test rejects even if the ties
    are otherwise independent. In 1000 simulated pairs of networks with 50
    nodes, at most 125 expected edges and heavy-tailed node activities, it
    rejected at the 0.05 level in 4% of the pairs with independent activities
    (an ordinary correlation test: 13%), and in more than 99% of the pairs
    that shared their activities. Controlling for a third network, or for
    activity, needs a regression with permuted residuals [1]_ [2]_, which
    this function does not do.

    A significant association with *H* also does not show that a backbone is
    *more* related to *H* than the full network is: test both, and compare the
    correlations.

    **Missing nodes raise.** A node that one network lacks may have no ties
    there, or may never have been observed, and only you know which. Adding
    unobserved nodes to both networks as isolates gives them the same empty
    rows, which the test takes for an association: with 30 observed nodes and
    20 added ones, it rejected for all of 300 pairs of independent random
    networks. If the node has no ties, add it
    (``H.add_nodes_from(G)``); if it was not observed, leave it out of both
    (``G.subgraph(H)``). Keep the isolated nodes of a backbone for the same
    reason (``include_all_nodes=True``, the default of the filters).

    **Distances.** A pair without an edge has the value 0, so a network of
    distances needs an edge for every pair, or must be turned into
    proximities first. Closer pairs then have smaller values, and the
    correlation with a network of ties is negative.

    References
    ----------
    .. [1] Dekker, D., Krackhardt, D. & Snijders, T. A. B. (2007).
       Sensitivity of MRQAP tests to collinearity and autocorrelation
       conditions. *Psychometrika*, 72(4), 563-581.
       https://doi.org/10.1007/s11336-007-9016-1
    .. [2] Cranmer, S. J., Leifeld, P., McClurg, S. D. & Rolfe, M. (2017).
       Navigating the range of statistical tools for inferential network
       analysis. *American Journal of Political Science*, 61(1), 237-251.
       https://doi.org/10.1111/ajps.12263

    Examples
    --------
    Marriages and business ties among Florentine families, two networks that
    were recorded separately:

    >>> import networkx as nx
    >>> from nx_backbone import qap_test
    >>> marriage = nx.florentine_families_graph()
    >>> business = nx.Graph()
    >>> business.add_nodes_from(marriage)
    >>> business.add_edges_from(
    ...     [
    ...         ("Medici", "Barbadori"),
    ...         ("Medici", "Ridolfi"),
    ...         ("Medici", "Tornabuoni"),
    ...         ("Peruzzi", "Strozzi"),
    ...     ]
    ... )
    >>> result = qap_test(marriage, business, seed=0)
    >>> result.pvalue < 0.05
    True
    """
    import numpy as np

    if statistic not in _QAP_STATISTICS:
        raise ValueError(
            f"statistic must be one of {_QAP_STATISTICS}, got {statistic!r}"
        )
    if alternative not in _QAP_ALTERNATIVES:
        raise ValueError(
            f"alternative must be one of {_QAP_ALTERNATIVES}, got {alternative!r}"
        )
    if n_permutations < 1:
        raise ValueError(f"n_permutations must be at least 1, got {n_permutations}")
    if G.is_multigraph() or H.is_multigraph():
        raise nx.NetworkXNotImplemented("not implemented for multigraph type")
    if G.is_directed() != H.is_directed():
        raise nx.NetworkXError(
            "qap_test: G and H must be both directed or both undirected"
        )
    _check_same_nodes(G, H)

    n = G.number_of_nodes()
    n_pairs = n * (n - 1) if G.is_directed() else n * (n - 1) // 2
    index = {v: i for i, v in enumerate(G)}
    a = _pair_values(G, "G", index, weight, statistic, n_pairs)
    b = _pair_values(H, "H", index, weight, statistic, n_pairs)
    if len(a.value) > len(b.value):
        a, b = b, a  # relabel the network with fewer edges: less work, same null

    order = np.argsort(b.source * n + b.target)
    codes = (b.source * n + b.target)[order]
    b_value = b.value[order]
    scale = n_pairs * a.sd * b.sd

    def correlation(label):
        """Correlation once node ``i`` of the first network is ``label[i]``."""
        i, j = label[a.source], label[a.target]
        if not G.is_directed():
            i, j = np.minimum(i, j), np.maximum(i, j)
        code = i * n + j
        at = np.minimum(np.searchsorted(codes, code), len(codes) - 1)
        product = a.value @ np.where(codes[at] == code, b_value[at], 0.0)
        return (product - n_pairs * a.mean * b.mean) / scale

    rng = as_generator(seed)
    observed = correlation(np.arange(n))
    null = np.array([correlation(rng.permutation(n)) for _ in range(n_permutations)])

    # Relabelings with the same correlation must count as ties, although their
    # sums are added up in different orders.
    tol = 1e-12 * a.rms * b.rms / (a.sd * b.sd)
    if alternative == "greater":
        count = np.count_nonzero(null >= observed - tol)
    elif alternative == "less":
        count = np.count_nonzero(null <= observed + tol)
    else:
        count = np.count_nonzero(np.abs(null) >= abs(observed) - tol)
    pvalue = (int(count) + 1) / (n_permutations + 1)
    return QAPResult(float(observed), pvalue, null)


def _check_same_nodes(G, H):
    """Raise unless *G* and *H* have the same nodes, saying how to fix it."""
    for name, other, missing in (
        ("H", "G", [v for v in G if v not in H]),
        ("G", "H", [v for v in H if v not in G]),
    ):
        if missing:
            raise nx.NetworkXError(
                f"qap_test: {len(missing)} node(s) of {other} are not in {name}, "
                f"such as {missing[0]!r}. If they have no ties there, add them "
                f"({name}.add_nodes_from({other})); if they were not observed "
                f"there, leave them out ({other}.subgraph({name}))."
            )


class _PairValues(NamedTuple):
    """Off-diagonal values of a network, shifted so that non-edges have 0."""

    source: npt.NDArray[np.int64]
    target: npt.NDArray[np.int64]
    value: npt.NDArray[np.float64]
    mean: float  # of all pairs, as are the next two
    sd: float
    rms: float


def _pair_values(G, name, index, weight, statistic, n_pairs):
    import numpy as np

    from nx_backbone.structural import _check_weights, _exponent

    if weight is not None:
        _check_weights(G, weight, "qap_test")
    source, target, value = [], [], []
    for u, v, data in G.edges(data=True):
        i, j = index[u], index[v]
        if i == j:
            continue
        if not G.is_directed() and i > j:
            i, j = j, i
        source.append(i)
        target.append(j)
        value.append(1.0 if weight is None else float(data[weight]))
    # A correlation does not depend on the unit of the weights.
    x = np.ldexp(np.array(value, dtype=float), -_exponent(value))
    n_absent = n_pairs - len(x)
    if len(x) == 0 or (x.min() == x.max() and (n_absent == 0 or x[0] == 0)):
        raise nx.NetworkXError(
            f"qap_test: every pair of {name} has the same value, so its "
            "correlation with another network is undefined"
        )
    if statistic == "spearman":
        x = _ranks_from_zero(x, n_absent) / n_pairs
    mean = x.sum() / n_pairs
    # The absent pairs, all 0, each add mean**2.
    variance = (((x - mean) ** 2).sum() + n_absent * mean**2) / n_pairs
    return _PairValues(
        np.array(source, dtype=np.int64),
        np.array(target, dtype=np.int64),
        x,
        float(mean),
        math.sqrt(variance),
        math.sqrt((x @ x) / n_pairs),
    )


def _ranks_from_zero(x, n_zeros):
    """Average ranks of *x* and *n_zeros* zeros, minus the rank of zero."""
    import numpy as np

    values, inverse, counts = np.unique(
        np.append(x, 0.0), return_inverse=True, return_counts=True
    )
    counts[np.searchsorted(values, 0.0)] += n_zeros - 1  # one zero was appended
    ranks = np.cumsum(counts) - (counts - 1) / 2
    ranks -= ranks[np.searchsorted(values, 0.0)]
    return ranks[inverse[:-1]]


_COMPLEXITY = {
    "node_fraction": {
        "time": "O(n)",
        "space": "O(n)",
    },
    "edge_fraction": {
        "time": "O(m)",
        "space": "O(m)",
    },
    "weight_fraction": {
        "time": "O(m)",
        "space": "O(m)",
    },
    "reachability": {
        "time": "O(n (n + m))",
        "space": "O(n)",
        "notes": "n=|V|, m=|E|. O(n + m) time for undirected graphs.",
    },
    "ks_degree": {
        "time": "O(n)",
        "space": "O(n)",
    },
    "ks_weight": {
        "time": "O(m)",
        "space": "O(m)",
    },
    "compare_backbones": {
        "time": "O(b * C)",
        "space": "O(b * q)",
        "notes": "b=backbones, q=measures, C=cost per measure evaluation.",
    },
    "bootstrap_support": {
        "time": "O(r C)",
        "space": "O(n + m)",
        "notes": "r=n_resamples, C=cost of the backbone method; plus the "
        "method's own space.",
    },
    "check_null": {
        "time": "O(b * (S + n * m))",
        "space": "O(S + n + m)",
        "notes": (
            "b=simulations, m=edges of a simulated network, S=cost of one draw "
            "from the null: O(T) or O(n^2), whichever is smaller, for T unit "
            "edges; O(n^2) time and space for the ECM, whose fit is extra. "
            "n * m is for mean_distance."
        ),
    },
    "qap_test": {
        "time": "O(p * (n + m log m))",
        "space": "O(n + m + p)",
        "notes": "p=permutations; m is the larger of the two edge counts.",
    },
}

append_complexity_docstrings(globals(), _COMPLEXITY)
