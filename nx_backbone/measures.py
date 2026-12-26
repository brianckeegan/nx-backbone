"""Evaluation measures for backbones.

Most functions here compare a backbone with the network it came from.
:func:`~nx_backbone.qap_test` instead tests whether a backbone is associated with *another*
network on the same nodes, such as friendship, geography or an earlier period.
"""

from __future__ import annotations

import inspect
import math
from typing import TYPE_CHECKING, NamedTuple

import networkx as nx

from nx_backbone._docstrings import append_complexity_docstrings
from nx_backbone._weights import python_number

if TYPE_CHECKING:
    from collections.abc import Callable, Hashable, Iterable, Mapping
    from typing import Literal

    import numpy as np
    import numpy.typing as npt

    from nx_backbone._typing import Seed

__all__ = [
    "node_fraction",
    "edge_fraction",
    "weight_fraction",
    "reachability",
    "ks_degree",
    "ks_weight",
    "compare_backbones",
    "qap_test",
]

_QAP_STATISTICS = ("pearson", "spearman")
_QAP_ALTERNATIVES = ("two-sided", "greater", "less")


def node_fraction(original: nx.Graph, backbone: nx.Graph) -> float:
    """Compute the fraction of original nodes that appear in the backbone.

    Only nodes that have at least one edge in the respective graph are
    counted.  Isolated nodes are ignored.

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
    return len(bb_nodes_with_edges) / len(orig_nodes_with_edges)


def edge_fraction(original: nx.Graph, backbone: nx.Graph) -> float:
    """Compute the fraction of original edges preserved in the backbone.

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

    Examples
    --------
    >>> import networkx as nx

    >>> from nx_backbone import edge_fraction
    >>> G = nx.les_miserables_graph()
    >>> H = G.edge_subgraph(list(G.edges())[:100]).copy()
    >>> 0.0 < edge_fraction(G, H) < 1.0
    True
    """
    if original.number_of_edges() == 0:
        return 0.0
    return backbone.number_of_edges() / original.number_of_edges()


def _total_weight(G, weight):
    """Sum of the edge weights (0 where missing), without NumPy overflow."""
    return sum(python_number(d.get(weight, 0)) for _, _, d in G.edges(data=True))


def weight_fraction(
    original: nx.Graph, backbone: nx.Graph, weight: str = "weight"
) -> float:
    """Compute the fraction of total edge weight preserved in the backbone.

    Parameters
    ----------
    original : graph
        The original NetworkX graph.
    backbone : graph
        The backbone NetworkX graph.
    weight : string, optional (default="weight")
        Edge attribute key used as the weight.

    Returns
    -------
    fraction : float
        Fraction in [0, 1].  Returns 0.0 if *original* has zero total
        weight.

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
    total_orig = _total_weight(original, weight)
    if total_orig == 0:
        return 0.0
    total_bb = _total_weight(backbone, weight)
    return total_bb / total_orig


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


def ks_weight(original: nx.Graph, backbone: nx.Graph, weight: str = "weight") -> float:
    """Compute the Kolmogorov-Smirnov statistic between weight distributions.

    Parameters
    ----------
    original : graph
        The original NetworkX graph.
    backbone : graph
        The backbone NetworkX graph.
    weight : string, optional (default="weight")
        Edge attribute key used as the weight.

    Returns
    -------
    statistic : float
        KS statistic in [0, 1].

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

    orig_w = np.array([d.get(weight, 0) for _, _, d in original.edges(data=True)])
    bb_w = np.array([d.get(weight, 0) for _, _, d in backbone.edges(data=True)])
    if len(orig_w) == 0 or len(bb_w) == 0:
        return 1.0
    stat, _ = sp_stats.ks_2samp(orig_w, bb_w)
    return float(stat)


def compare_backbones(
    original: nx.Graph,
    backbones: Mapping[Hashable, nx.Graph],
    measures: Iterable[Callable[..., float]] | None = None,
    weight: str = "weight",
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
    weight : string, optional (default="weight")
        Weight attribute, forwarded to every measure that accepts a
        ``weight`` keyword (such as :func:`weight_fraction` and
        :func:`ks_weight`).

    Returns
    -------
    results : dict
        ``{backbone_name: {measure_name: value}}``.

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

    takes_weight = {m: _accepts_weight(m) for m in measures}
    results: dict[Hashable, dict[str, float]] = {}
    for name, bb in backbones.items():
        results[name] = {}
        for m in measures:
            kwargs = {"weight": weight} if takes_weight[m] else {}
            results[name][getattr(m, "__name__", repr(m))] = m(original, bb, **kwargs)
    return results


def _accepts_weight(func):
    try:
        params = inspect.signature(func).parameters
    except (TypeError, ValueError):
        return False
    return "weight" in params or any(
        p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()
    )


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
        None, every edge has the value 1, so the test asks whether the same
        pairs are linked. The two graphs may use different units.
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
    seed : int, numpy.random.Generator, numpy.random.RandomState or None, optional
        Seed for the random relabelings.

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

    from nx_backbone.bipartite import _as_generator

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

    rng = _as_generator(seed)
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

    from nx_backbone.structural import _check_weights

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
    x = np.array(value, dtype=float)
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
        "time": "O(1)",
        "space": "O(1)",
    },
    "weight_fraction": {
        "time": "O(m)",
        "space": "O(1)",
    },
    "reachability": {
        "time": "O(n + m)",
        "space": "O(n)",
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
    "qap_test": {
        "time": "O(p * (n + m log m))",
        "space": "O(n + m + p)",
        "notes": "p=permutations; m is the larger of the two edge counts.",
    },
}

append_complexity_docstrings(globals(), _COMPLEXITY)
