"""
Filtering utilities for backbone extraction.

After a backbone method annotates edges (or nodes) with scores or p-values,
these functions extract the final subgraph.
"""

from __future__ import annotations

import math
import numbers
import operator
import warnings
from decimal import Decimal
from typing import TYPE_CHECKING, cast

import networkx as nx

from nx_backbone._dispatch import _dispatchable
from nx_backbone._docstrings import append_complexity_docstrings
from nx_backbone._typing import not_implemented_for
from nx_backbone._weights import python_number

if TYPE_CHECKING:
    from collections.abc import Callable, Hashable, Iterable
    from typing import Any

__all__ = [
    "multigraph_to_weighted",
    "threshold_filter",
    "select_threshold",
    "fraction_filter",
    "boolean_filter",
    "consensus_backbone",
    "adjust_pvalues",
    "transform_weights",
]


_MTC_METHODS = ("none", "bonferroni", "holm", "hochberg", "bh", "fdr", "by")


def adjust_pvalues(
    pvalues: Iterable[float], method: str | None = "bh", n_tests: int | None = None
) -> list[float]:
    """Apply a multiple-testing correction to a collection of p-values.

    Reproduces R's ``p.adjust`` for the methods used by Neal's *Backbone 3.0*
    ``mtc`` option, so statistical backbone p-values can be corrected for the
    number of edges tested before thresholding.

    Parameters
    ----------
    pvalues : iterable of float
        The raw p-values.
    method : string or None, optional (default="bh")
        One of ``"none"`` (or ``None``), ``"bonferroni"``, ``"holm"`` (step-down),
        ``"hochberg"`` (step-up), ``"bh"``/``"fdr"`` (Benjamini-Hochberg), or
        ``"by"`` (Benjamini-Yekutieli).
    n_tests : int or None, optional (default=None)
        Number of tests to correct for, if more were made than there are
        *pvalues*; the others count as p-values of 1.  Same as ``n`` in R's
        ``p.adjust``.  ``None`` counts the p-values given.

    Returns
    -------
    adjusted : list of float
        Adjusted p-values in the same order as the input, each in ``[0, 1]``.
        Missing values (NaN) stay NaN and, as in R's ``p.adjust``, do not
        count toward the number of tests.

    Raises
    ------
    ValueError
        If *method* is not recognized, or *n_tests* is smaller than the
        number of p-values.

    See Also
    --------
    threshold_filter : Correct and cut in one call, with ``mtc``.

    References
    ----------
    .. [1] Holm, S. (1979). A simple sequentially rejective multiple test
       procedure. *Scandinavian Journal of Statistics*, 6(2), 65-70.
    .. [2] Hochberg, Y. (1988). A sharper Bonferroni procedure for multiple
       tests of significance. *Biometrika*, 75(4), 800-802.
    .. [3] Benjamini, Y., & Hochberg, Y. (1995). Controlling the false discovery
       rate. *J. Royal Statistical Society B*, 57(1), 289-300.
    .. [4] Benjamini, Y., & Yekutieli, D. (2001). The control of the false
       discovery rate in multiple testing under dependency. *Annals of
       Statistics*, 29(4), 1165-1188.

    Examples
    --------
    >>> from nx_backbone import adjust_pvalues
    >>> adjust_pvalues([0.01, 0.02, 0.5], method="bonferroni")
    [0.03, 0.06, 1.0]
    >>> adjust_pvalues([0.01, 0.02, 0.5], method="bonferroni", n_tests=10)
    [0.1, 0.2, 1.0]
    """
    method_l = "none" if method is None else method.lower()
    if method_l not in _MTC_METHODS:
        raise ValueError(
            f"unknown multiple-testing correction {method!r}; "
            f"choose one of {_MTC_METHODS}"
        )

    raw = [float(x) for x in pvalues]
    finite = [i for i, x in enumerate(raw) if not math.isnan(x)]
    m = len(finite) if n_tests is None else operator.index(n_tests)
    if m < len(finite):
        raise ValueError(
            f"n_tests must be at least the number of p-values ({len(finite)}), got {m}"
        )
    adjusted = [math.nan] * len(raw)
    for i, val in zip(finite, _adjust([raw[i] for i in finite], method_l, m)):
        adjusted[i] = min(1.0, max(0.0, val))
    return adjusted


def _adjust(p, method_l, m):
    """Adjust non-missing p-values for *m* tests (helper for adjust_pvalues)."""
    n = len(p)
    if n == 0:
        return []
    if method_l == "none":
        return list(p)
    if method_l == "bonferroni":
        return [m * x for x in p]

    if method_l == "holm":
        # Step-down over ascending p-values with running maximum.
        order = sorted(range(n), key=lambda k: p[k])
        out = [0.0] * n
        running = 0.0
        for rank, idx in enumerate(order):
            running = max(running, (m - rank) * p[idx])
            out[idx] = min(1.0, running)
        return out

    # Step-up methods over descending p-values with running minimum.
    order = sorted(range(n), key=lambda k: p[k], reverse=True)
    out = [0.0] * n
    running = float("inf")
    if method_l == "hochberg":
        for j, idx in enumerate(order):
            running = min(running, (m - n + j + 1) * p[idx])
            out[idx] = min(1.0, running)
        return out
    if method_l in ("bh", "fdr"):
        for j, idx in enumerate(order):
            running = min(running, (m / (n - j)) * p[idx])
            out[idx] = min(1.0, running)
        return out
    # Benjamini-Yekutieli
    c = sum(1.0 / k for k in range(1, m + 1))
    for j, idx in enumerate(order):
        running = min(running, c * (m / (n - j)) * p[idx])
        out[idx] = min(1.0, running)
    return out


@_dispatchable(edge_attrs="weight")
def multigraph_to_weighted(
    G: nx.Graph,
    weight: str = "weight",
    edge_type_attr: str | None = None,
    aggregate: str = "count",
) -> nx.Graph:
    """Convert a MultiGraph/MultiDiGraph into a weighted simple graph.

    Parallel edges between the same node pair are collapsed into a single
    weighted edge.

    Parameters
    ----------
    G : graph
        A NetworkX graph. If ``G`` is a ``MultiGraph`` or ``MultiDiGraph``,
        parallel edges are aggregated. For simple graphs, a copy is returned
        with missing weights filled as 1.
    weight : string, optional (default="weight")
        Edge attribute name used to store the aggregated weight.
    edge_type_attr : string or None, optional (default=None)
        If provided, weight is the count of distinct values of this edge
        attribute among parallel edges. If missing on all parallel edges,
        falls back to the number of parallel edges.  Only used with
        ``aggregate="count"``.
    aggregate : {"count", "sum", "max", "min", "mean"}, optional (default="count")
        How parallel edges are combined.  ``"count"`` sets the weight to the
        number of parallel edges (or of distinct edge types).  The other
        options combine the existing *weight* attribute of the parallel edges,
        treating a missing weight as 1.  Numbers stored as text are read as
        numbers.

    Returns
    -------
    H : graph
        ``nx.Graph`` for undirected input and ``nx.DiGraph`` for directed
        input. Each collapsed edge includes:

        - ``weight``: aggregated weight
        - ``"edge_count"``: number of parallel edges collapsed
        - ``"edge_type_count"``: number of distinct edge types (only when
          ``edge_type_attr`` is provided)

    Raises
    ------
    ValueError
        If *aggregate* is not recognized.
    NetworkXError
        If a weight to combine is not a number.

    See Also
    --------
    backbone_from_weighted : Collapses a multigraph by itself.
    flatten_temporal : Combine the edges of a temporal network.

    Examples
    --------
    >>> import networkx as nx
    >>> from nx_backbone import multigraph_to_weighted
    >>> B = nx.davis_southern_women_graph()
    >>> MG = nx.MultiGraph()
    >>> MG.add_nodes_from(B.nodes(data=True))
    >>> u, v = next(iter(B.edges()))
    >>> _ = MG.add_edge(u, v, edge_type="attendance_a")
    >>> _ = MG.add_edge(u, v, edge_type="attendance_b")
    >>> H = multigraph_to_weighted(MG, edge_type_attr="edge_type")
    >>> H[u][v]["weight"]
    2

    Sum existing weights instead of counting edges:

    >>> M = nx.MultiGraph([(0, 1, {"weight": 10}), (0, 1, {"weight": 20})])
    >>> multigraph_to_weighted(M, aggregate="sum")[0][1]["weight"]
    30
    """
    combiners: dict[str, Callable[[list[Any]], Any]] = {
        "sum": sum,
        "max": max,
        "min": min,
        "mean": lambda ws: sum(ws) / len(ws),
    }
    if aggregate != "count" and aggregate not in combiners:
        raise ValueError(
            f"aggregate must be 'count', 'sum', 'max', 'min', or 'mean', got {aggregate!r}"
        )

    if not G.is_multigraph():
        H = G.copy()
        for _, _, data in H.edges(data=True):
            data.setdefault(weight, 1)
        return H

    H = nx.DiGraph() if G.is_directed() else nx.Graph()
    H.graph.update(G.graph)
    H.add_nodes_from(G.nodes(data=True))

    grouped: dict[tuple[Hashable, Hashable], list[dict[str, Any]]] = {}
    for u, v, _, data in G.edges(keys=True, data=True):  # type: ignore[call-overload]
        key = (u, v)
        grouped.setdefault(key, []).append(data)

    def number(u, v, w):
        try:
            return python_number(float(w) if isinstance(w, str | bytes) else w) + 0
        except (TypeError, ValueError):
            raise nx.NetworkXError(
                f"multigraph_to_weighted: edge ({u!r}, {v!r}) has non-numeric "
                f"weight {w!r}"
            ) from None

    for (u, v), edge_datas in grouped.items():
        edge_count = len(edge_datas)
        out_data: dict[str, Any] = {"edge_count": edge_count}

        if aggregate != "count":
            out_data[weight] = combiners[aggregate](
                [number(u, v, data.get(weight, 1)) for data in edge_datas]
            )
        elif edge_type_attr is None:
            out_data[weight] = edge_count
        else:
            present_types = [
                data[edge_type_attr] for data in edge_datas if edge_type_attr in data
            ]
            type_count = len(set(present_types)) if present_types else edge_count
            out_data[weight] = type_count
            out_data["edge_type_count"] = type_count

        H.add_edges_from([(u, v, out_data)])

    return H


@not_implemented_for("multigraph")
@_dispatchable(edge_attrs="weight")
def transform_weights(
    G: nx.Graph, transformer: Any, weight: str = "weight", out: str | None = None
) -> nx.Graph:
    """Return a copy of *G* with transformed edge weights.

    Applies *transformer* to the edge weights before scoring, for example a
    log, power, or Box-Cox transform.  Transforming weights changes the
    hypothesis a statistical method tests: the disparity filter applied to
    ``log1p(w)`` tests whether the *log*-weights' shares are uniform, not
    whether the weights' shares are.  Some methods give the same result for
    every increasing transform, some only for rescaling, and some for
    neither; see :doc:`/user_guide/weight_transforms`.

    Parameters
    ----------
    G : networkx.Graph or networkx.DiGraph
        A weighted graph.  Every edge needs a finite, real *weight*.
    transformer : callable or object with ``fit_transform`` or ``transform``
        Either an object with a scikit-learn style ``fit_transform`` method
        (or only ``transform``, for one that is already fitted), which is
        called once with the weights as a column of shape ``(m, 1)`` in
        ``G.edges`` order and must return ``m`` values; or a plain callable
        such as :func:`math.log1p` or ``numpy.sqrt``, which is called on each
        weight in turn.  scikit-learn is not needed: any object with these
        methods works, and a plain callable needs neither NumPy nor
        scikit-learn.
    weight : string, optional (default="weight")
        Edge attribute holding the weights to transform.
    out : string or None, optional (default=None)
        Edge attribute that receives the transformed weights.  ``None``
        overwrites *weight*; another name keeps the original weights.

    Returns
    -------
    H : graph
        A copy of *G* (same type) with the transformed weights in *out*.  The
        neighbor order of every node is the same as in *G*, so methods that
        break ties by neighbor order behave as on *G*.  The transform is
        appended to the list ``H.graph["weight_transforms"]`` as a dict with
        keys ``"transform"`` (a description of *transformer*), ``"weight"``
        and ``"out"``; :func:`~nx_backbone.describe_backbone` reports
        it.

    Raises
    ------
    NetworkXError
        If an edge has a missing, non-numeric, or non-finite weight.
    NetworkXNotImplemented
        If *G* is a multigraph.  Collapse parallel edges first with
        :func:`~nx_backbone.multigraph_to_weighted`.
    TypeError
        If *transformer* is neither callable nor has ``fit_transform`` or
        ``transform``.
    ValueError
        If the transformer returns the wrong number of values, a non-finite
        value, or the same value for every edge although the weights differ
        (for example scikit-learn's ``Normalizer``, which scales each row,
        maps a column of weights to all ones).

    Warns
    -----
    UserWarning
        If the transform does not preserve the order of the weights (a larger
        weight gets a smaller value, or equal weights get different values),
        or if it maps different weights to the same value.  Methods that only
        use the ranks of the weights change in either case.

    See Also
    --------
    marginal_likelihood_filter : Count models take ``unit=`` for a change of
        unit instead of a transform.

    Notes
    -----
    The transformed weights are not checked for positivity; the statistical
    scorers reject non-positive weights themselves.  Transforms that center
    or standardize (``StandardScaler``, ``PowerTransformer`` with its default
    ``standardize=True``, ``QuantileTransformer`` with a normal output)
    produce negative weights.

    Count-based null models (:func:`~nx_backbone.marginal_likelihood_filter`,
    :func:`~nx_backbone.hypergeometric_filter`,
    :func:`~nx_backbone.covariate_filter`,
    :func:`~nx_backbone.ecm_filter`,
    :func:`~nx_backbone.direction_filter`,
    :func:`~nx_backbone.noise_corrected_filter`,
    :func:`~nx_backbone.polya_filter`) treat weights as numbers of
    events, which a continuous transform does not preserve, and binning
    (for example ``KBinsDiscretizer``) gives ordinal labels, not counts.  To
    change the size of one count use the ``unit=`` argument of the first
    five instead (``polya_filter`` has none).

    Examples
    --------
    >>> import math
    >>> import networkx as nx
    >>> from nx_backbone import disparity_filter, transform_weights
    >>> G = nx.les_miserables_graph()
    >>> H = transform_weights(G, math.log1p)
    >>> round(H["Valjean"]["Javert"]["weight"], 4)
    2.8904
    >>> H.graph["weight_transforms"]
    [{'transform': 'math.log1p', 'weight': 'weight', 'out': 'weight'}]
    >>> scored = disparity_filter(H)

    Any object with a scikit-learn style ``fit_transform`` works, such as a
    Box-Cox power transform without standardization:

    >>> from sklearn.preprocessing import PowerTransformer  # doctest: +SKIP
    >>> pt = PowerTransformer(method="box-cox", standardize=False)  # doctest: +SKIP
    >>> H = transform_weights(G, pt, out="boxcox")  # doctest: +SKIP
    """
    if hasattr(transformer, "fit_transform"):
        how = "fit_transform"
    elif hasattr(transformer, "transform"):
        how = "transform"
    elif callable(transformer):
        how = None
    else:
        raise TypeError(
            "transformer must be callable or have a fit_transform or transform "
            f"method, got {type(transformer).__name__}."
        )
    out = weight if out is None else out

    H = _copy_keep_order(G)
    edges = list(H.edges(data=True))
    ws = []
    for u, v, data in edges:
        w = data.get(weight)
        if isinstance(w, Decimal):
            w = float(w)
        if (
            isinstance(w, bool)
            or not isinstance(w, numbers.Real)
            or not math.isfinite(w)
        ):
            raise nx.NetworkXError(
                f"Edge ({u}, {v}) has a missing, non-numeric, or non-finite "
                f"{weight!r} attribute: {w!r}."
            )
        ws.append(w)

    if ws:
        if how is None:
            ys = [float(transformer(w)) for w in ws]
        else:
            ys = _apply_array_transformer(transformer, how, ws)
        _check_transformed(ws, ys)
        for (_, _, data), y in zip(edges, ys):
            data[out] = y

    record = {"transform": _transformer_name(transformer), "weight": weight, "out": out}
    H.graph["weight_transforms"] = [*G.graph.get("weight_transforms", []), record]
    return H


def _copy_keep_order(G):
    """Copy of a simple graph with every node's neighbor order unchanged.

    ``G.copy()`` re-adds the edges, which can reorder neighbors; methods that
    break weight ties by neighbor order would then differ on the copy.  Node
    and edge attribute dicts are new, their values shared, as in ``G.copy()``.
    """
    H = G.__class__()
    H.graph.update(G.graph)
    H.add_nodes_from((n, d.copy()) for n, d in G.nodes(data=True))
    edge_data = {}
    if G.is_directed():
        for u, nbrs in G._succ.items():
            for v, d in nbrs.items():
                edge_data[u, v] = H._succ[u][v] = d.copy()
        for v, nbrs in G._pred.items():
            for u in nbrs:
                H._pred[v][u] = edge_data[u, v]
    else:
        for u, nbrs in G._adj.items():
            for v, d in nbrs.items():
                # An undirected edge has one data dict, shared by both ends.
                data = edge_data.get((v, u))
                if data is None:
                    data = edge_data[u, v] = d.copy()
                H._adj[u][v] = data
    return H


def _apply_array_transformer(transformer, how, ws):
    """Run ``fit_transform`` or ``transform`` on the ``(m, 1)`` weight column."""
    import numpy as np

    X = np.asarray(ws, dtype=float).reshape(-1, 1)
    Y = getattr(transformer, how)(X)
    if hasattr(Y, "toarray"):  # sparse output
        Y = Y.toarray()
    Y = np.asarray(Y, dtype=float)
    if Y.shape not in ((len(ws),), (len(ws), 1)):
        raise ValueError(
            f"transformer.{how} returned shape {Y.shape}; expected "
            f"({len(ws)}, 1) or ({len(ws)},), one value per edge."
        )
    return Y.reshape(-1).tolist()


def _check_transformed(ws, ys):
    """Reject non-finite or degenerate output; warn on order changes."""
    from nx_backbone.statistical import _external_stacklevel

    if not all(math.isfinite(y) for y in ys):
        raise ValueError("The transformed weights contain NaN or infinite values.")
    if len(set(ys)) == 1 and len(set(ws)) > 1:
        raise ValueError(
            f"The transformer maps every weight to {ys[0]!r}, although the "
            "weights differ (scikit-learn's Normalizer does this to a single "
            "column)."
        )
    reversed_order = new_ties = False
    running_max = -math.inf
    pairs = sorted(zip(ws, ys))
    i = 0
    while i < len(pairs):
        j = i
        while j < len(pairs) and pairs[j][0] == pairs[i][0]:
            j += 1
        lo, hi = pairs[i][1], pairs[j - 1][1]  # sorted by y within equal w
        if lo != hi or lo < running_max:
            reversed_order = True
        elif lo == running_max:
            new_ties = True
        running_max = max(running_max, hi)
        i = j
    if reversed_order:
        warnings.warn(
            "transform_weights: the transform does not preserve the order of "
            "the weights (a larger weight gets a smaller value, or equal "
            "weights get different values), so rank-based methods such as "
            "lans_filter or maximum_spanning_tree_backbone will change too.",
            UserWarning,
            stacklevel=_external_stacklevel(),
        )
    elif new_ties:
        warnings.warn(
            "transform_weights: the transform maps different weights to the "
            "same value, creating ties; rank-based methods such as lans_filter "
            "or strongest_n_ties may change.",
            UserWarning,
            stacklevel=_external_stacklevel(),
        )


def _transformer_name(transformer):
    """Readable description of a transformer for ``H.graph`` and reports."""
    if hasattr(transformer, "fit_transform") or hasattr(transformer, "transform"):
        return repr(transformer)
    name = getattr(transformer, "__qualname__", None) or getattr(
        transformer, "__name__", None
    )
    if not isinstance(name, str):
        return repr(transformer)
    if "<" in name:
        # A lambda or a function defined inside another: "<lambda>" or "g".
        return getattr(transformer, "__name__", name)
    module = getattr(transformer, "__module__", None)
    if isinstance(module, str) and module != "builtins":
        return f"{module}.{name}"
    return name


def _empty_like(G, nodes=True):
    """New graph of the same type carrying G's graph (and node) attributes."""
    H = G.__class__()
    H.graph.update(G.graph)
    if nodes:
        H.add_nodes_from(G.nodes(data=True))
    return H


def _edge_iter(G):
    """Yield ``(u, v, key, data)``; ``key`` is None for simple graphs."""
    if G.is_multigraph():
        yield from G.edges(keys=True, data=True)
    else:
        for u, v, data in G.edges(data=True):
            yield u, v, None, data


def _add_edge(H, G, u, v, key, data):
    """Copy one edge (with its key on multigraphs) and its endpoints' data."""
    for node in (u, v):
        if node not in H:
            H.add_nodes_from([(node, G.nodes[node])])
    # Not add_edge(**data): attribute names can be "key" or not be strings.
    H.add_edges_from([(u, v, data) if key is None else (u, v, key, data)])


def _is_score(val):
    val = python_number(val)  # np.float32 is not a float
    return val is not None and not (isinstance(val, float) and math.isnan(val))


def _require_score(G, score, filter_on="edges"):
    """Raise if *G* has edges (or nodes) and none has the attribute *score*."""
    found = set()
    data = None
    for *_, data in getattr(G, filter_on)(data=True):
        if score in data:
            return
        found.update(data)
    if data is not None:
        names = ", ".join(sorted(map(repr, found))) or "none"
        raise nx.NetworkXError(
            f"none of the {filter_on} of G has the score {score!r}; "
            f"attributes on its {filter_on}: {names}"
        )


def _warn_monte_carlo_floor(G, score, alpha, mtc, values, n_tests):
    """Warn if *G* records a Monte Carlo floor that no *score* can pass.

    Scorers with Monte Carlo p-values (:func:`~nx_backbone.fdsm`) store the
    smallest possible p-value in ``G.graph["<score>_floor"]`` and the number
    of samples in ``G.graph["<method>_trials"]`` (``score`` is
    ``"<method>_pvalue"``).
    """
    floor = G.graph.get(f"{score}_floor")
    # ``values`` can go below the floor when some pairs were refined.
    if floor is None or any(_is_score(val) and val < floor for val in values):
        return
    from nx_backbone._montecarlo import warn_if_unreachable

    method = score.removesuffix("_pvalue")
    present = sum(1 for val in values if _is_score(val))
    warn_if_unreachable(
        method,
        trials=G.graph.get(f"{method}_trials"),
        floor=floor,
        m=present if n_tests is None else n_tests,
        alpha=alpha,
        mtc=mtc,
        present=present,
    )


@_dispatchable
def threshold_filter(
    G: nx.Graph,
    score: str,
    threshold: float,
    mode: str = "below",
    filter_on: str = "edges",
    include_all_nodes: bool = True,
    mtc: str | None = "none",
    n_tests: int | None = None,
) -> nx.Graph:
    """Retain edges or nodes whose score passes a threshold test.

    Parameters
    ----------
    G : graph
        A NetworkX graph with a computed score attribute on edges or nodes.
    score : string
        Attribute name to filter on.
    threshold : float
        Cutoff value.
    mode : {"below", "above"}, optional (default="below")
        ``"below"`` keeps elements with ``score < threshold`` (typical for
        p-values).  ``"above"`` keeps elements with ``score >= threshold``
        (typical for salience or importance scores).
    filter_on : {"edges", "nodes"}, optional (default="edges")
        Whether to filter edges or nodes.
    include_all_nodes : bool, optional (default=True)
        Controls isolate retention in the output.

        - If ``filter_on="edges"`` and ``True``, all input nodes are kept.
          If ``False``, only nodes incident to retained edges are kept.
        - If ``filter_on="nodes"`` and ``True``, all retained nodes are kept
          even if isolated in the induced subgraph. If ``False``, retained
          nodes with degree 0 are removed.
    mtc : string or None, optional (default="none")
        Multiple-testing correction applied before thresholding (see
        :func:`adjust_pvalues`); only valid with ``mode="below"`` (p-values).
        ``None`` and ``"none"`` apply no correction.
    n_tests : int or None, optional (default=None)
        Number of tests that *mtc* corrects for.  ``None`` counts the scored
        elements.  For p-values that are probabilities over all node pairs,
        such as those of :func:`~nx_backbone.ecm_filter`, use the number of
        pairs: ``n * (n - 1) // 2`` for an undirected graph with ``n`` nodes,
        ``n * (n - 1)`` for a directed one.

    Returns
    -------
    H : graph
        Filtered subgraph of the same type as *G*.  When filtering edges,
        all original nodes are preserved by default.  When filtering nodes,
        only retained nodes and their mutual edges are preserved.  Graph,
        node, and edge attributes are copied (as are edge keys of
        multigraphs).  Elements without the *score* attribute (or with a NaN
        score) are dropped.

    Raises
    ------
    ValueError
        If *threshold* is NaN, if *mode* is not ``"below"`` or ``"above"``,
        if *filter_on* is not ``"edges"`` or ``"nodes"``, if *mtc* is used with
        ``mode="above"``, or if *n_tests* is used without *mtc* or is smaller
        than the number of scored elements.
    NetworkXError
        If *G* has edges (or nodes, with ``filter_on="nodes"``) and none of
        them has the attribute *score*, as when the name is misspelled.

    Warns
    -----
    RuntimeWarning
        If *G* records a Monte Carlo p-value floor for *score*, as
        :func:`~nx_backbone.fdsm` does (``G.graph["fdsm_pvalue_floor"]``
        for ``score="fdsm_pvalue"``), and with ``mode="below"`` the floor
        leaves no edge able to pass *threshold* after *mtc*, whatever the
        data.  The message gives the number of trials needed.

    See Also
    --------
    select_threshold : Choose *threshold* from the backbone's connectivity.
    fraction_filter : Keep a fixed share of elements instead.
    boolean_filter : Keep edges flagged by a ``*_keep`` attribute.
    adjust_pvalues : The multiple-testing corrections behind ``mtc``.

    Examples
    --------
    >>> import networkx as nx

    >>> from nx_backbone import disparity_filter, threshold_filter
    >>> G = nx.les_miserables_graph()
    >>> H = disparity_filter(G)
    >>> filtered = threshold_filter(H, "disparity_pvalue", 0.5)
    >>> filtered.number_of_edges() <= H.number_of_edges()
    True
    """
    if mode not in ("below", "above"):
        raise ValueError(f"mode must be 'below' or 'above', got {mode!r}")
    if threshold != threshold:  # NaN
        raise ValueError("threshold must be a number, got nan")
    if mtc is None:
        mtc = "none"
    if mtc != "none" and mode != "below":
        raise ValueError("mtc correction requires mode='below' (p-values)")
    if n_tests is not None and mtc == "none":
        raise ValueError("n_tests has no effect without a correction; set mtc")

    def _passes(val):
        return (mode == "below" and val < threshold) or (
            mode == "above" and val >= threshold
        )

    if filter_on == "edges":
        _require_score(G, score)
        H = _empty_like(G, nodes=include_all_nodes)
        scored = [e for e in _edge_iter(G) if e[3].get(score) is not None]
        if mode == "below":
            _warn_monte_carlo_floor(
                G, score, threshold, mtc, [e[3][score] for e in scored], n_tests
            )
        if mtc != "none":
            values = adjust_pvalues([e[3][score] for e in scored], mtc, n_tests)
        else:
            values = [e[3][score] for e in scored]
        for (u, v, key, data), val in zip(scored, values):
            if _passes(val):
                _add_edge(H, G, u, v, key, data)
        return H

    elif filter_on == "nodes":
        _require_score(G, score, "nodes")
        scored = [
            (node, data)
            for node, data in G.nodes(data=True)
            if data.get(score) is not None
        ]
        if mtc != "none":
            values = adjust_pvalues([data[score] for _, data in scored], mtc, n_tests)
        else:
            values = [data[score] for _, data in scored]
        keep = {node for (node, _), val in zip(scored, values) if _passes(val)}
        H = G.subgraph(keep).copy()
        if not include_all_nodes:
            isolates = list(nx.isolates(H))
            if isolates:
                H.remove_nodes_from(isolates)
        return H

    else:
        raise ValueError(f"filter_on must be 'edges' or 'nodes', got {filter_on!r}")


def select_threshold(
    G: nx.Graph, score: str, mode: str = "below", min_component: float = 1.0
) -> float:
    """Return the strictest cutoff that keeps the largest component together.

    Raises the bar of :func:`threshold_filter` as far as possible while the
    backbone's largest connected component still has at least the share
    *min_component* of the nodes in the largest connected component of *G*.
    With ``min_component=1`` this is the percolation threshold of [1]_: the
    last cutoff before the largest component starts breaking apart.

    Parameters
    ----------
    G : graph
        A NetworkX graph with a computed score attribute on edges.  Directed
        graphs are measured by their weakly connected components.
    score : string
        Edge attribute to cut on.
    mode : {"below", "above"}, optional (default="below")
        The *mode* the cutoff will be used with in :func:`threshold_filter`:
        ``"below"`` for scores where small values are kept (p-values),
        ``"above"`` where large ones are (weights, salience).
    min_component : float, optional (default=1.0)
        Share of the size of the largest component of *G* that the largest
        component of the backbone must reach, in (0, 1].

    Returns
    -------
    threshold : float
        The cutoff.  ``threshold_filter(G, score, threshold, mode=mode)``
        meets the target, and no stricter cutoff that keeps any edge does.
        In mode ``"above"`` it equals the score of the weakest edge kept.  In
        mode ``"below"``, where :func:`threshold_filter` keeps only scores
        strictly less than the cutoff, it is the next floating-point number
        after that score, so it exceeds 1 if edges with p-value 1 are needed.

    Raises
    ------
    ValueError
        If *mode* is not ``"below"`` or ``"above"``, or *min_component* is not
        in (0, 1].
    NetworkXError
        If no edge has a score, or if the edges that have one cannot reach
        the target whatever the cutoff.

    See Also
    --------
    threshold_filter : Apply the cutoff.
    fraction_filter : Keep a fixed share of the edges instead.
    maximum_spanning_tree_backbone : Keep only the edges connectivity needs.

    Notes
    -----
    **The cutoff is not a significance level.**  It is computed from the same
    scores that it is then compared with.  P-values filtered this way have no
    error-rate meaning: the result controls neither the chance of a false
    positive per edge nor a family-wise error or false discovery rate, however
    small the cutoff is.  Report it as a connectivity criterion, and use a
    level fixed in advance (with ``mtc`` if needed) to claim significance.
    The cutoff refers to the scores as stored, so do not combine it with the
    ``mtc`` argument of :func:`threshold_filter`, which changes them.

    With ``min_component=1`` a single edge sets the cutoff: the weakest edge
    of a maximum spanning tree (a minimum one in mode ``"below"``) of the
    largest component.  One node attached only by a poorly scored edge
    therefore keeps every better scored edge of the graph in the backbone.  A
    *min_component* below 1 lets such nodes go.  [1]_ cuts edge weights
    (correlations); applying the rule to p-values or other scores is an
    extension.

    Edges with equal scores are kept or dropped together, so the backbone can
    be larger than connectivity requires.  Edges whose score is missing or NaN
    are never kept, as in :func:`threshold_filter`, but they do count toward
    the components of *G*, which is why the target can be out of reach.

    The target is a number of nodes.  Isolated nodes and the smaller
    components of a disconnected *G* do not affect it, and may break apart; if
    another component is nearly as large as the largest one, it may be the one
    that meets a *min_component* below 1.

    References
    ----------
    .. [1] Bordier, C., Nicolini, C., & Bifone, A. (2017). Graph analysis and
       modularity of brain functional connectivity networks: Searching for the
       optimal threshold. *Frontiers in Neuroscience*, 11, 441.
       https://doi.org/10.3389/fnins.2017.00441

    Examples
    --------
    Two triangles joined by an edge of weight 2.  Any cutoff above 2
    separates them:

    >>> import networkx as nx
    >>> from nx_backbone import select_threshold, threshold_filter
    >>> G = nx.Graph()
    >>> G.add_weighted_edges_from(
    ...     [(0, 1, 5), (1, 2, 4), (0, 2, 1), (2, 3, 2), (3, 4, 6), (4, 5, 3), (3, 5, 1)]
    ... )
    >>> t = select_threshold(G, "weight", mode="above")
    >>> t
    2.0
    >>> backbone = threshold_filter(G, "weight", t, mode="above")
    >>> sorted(backbone.edges())
    [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5)]

    Half of the nodes stay together up to a cutoff of 4:

    >>> select_threshold(G, "weight", mode="above", min_component=0.5)
    4.0

    On p-values the cutoff is not a significance level.  Keeping half of the
    characters of Les Misérables connected takes one far above 0.05:

    >>> from nx_backbone import disparity_filter
    >>> H = disparity_filter(nx.les_miserables_graph())
    >>> t = select_threshold(H, "disparity_pvalue", min_component=0.5)
    >>> round(t, 3)
    0.263
    >>> backbone = threshold_filter(H, "disparity_pvalue", t)
    >>> len(max(nx.connected_components(backbone), key=len)), len(H)
    (39, 77)

    Keeping all of them connected takes every edge, because the edge with the
    largest p-value is some node's only link to the rest:

    >>> t = select_threshold(H, "disparity_pvalue")
    >>> backbone = threshold_filter(H, "disparity_pvalue", t)
    >>> backbone.number_of_edges(), H.number_of_edges()
    (254, 254)
    """
    if mode not in ("below", "above"):
        raise ValueError(f"mode must be 'below' or 'above', got {mode!r}")
    if not 0 < min_component <= 1:
        raise ValueError(f"min_component must be in (0, 1], got {min_component!r}")

    from nx_backbone.structural import _ceil_share

    # Sort Python numbers: NumPy would round a float64 to compare it with a
    # float32.  No score is below an infinite one, so mode "below" cannot keep
    # an edge that scores inf.
    unreachable = math.inf if mode == "below" else None
    edges = []
    low_precision = False
    for u, v, data in G.edges(data=True):
        raw: Any = data.get(score)
        val = python_number(raw)
        if val is None or val != val or val == unreachable:
            continue
        if not isinstance(raw, float) and hasattr(raw, "dtype"):
            low_precision = low_precision or raw.dtype.kind == "f"
        edges.append((val, u, v))
    if not edges:
        raise nx.NetworkXError(f"no edge of G has a usable {score!r} score")
    edges.sort(key=lambda e: e[0], reverse=mode == "above")

    components = (
        nx.weakly_connected_components(cast("nx.DiGraph", G))
        if G.is_directed()
        else nx.connected_components(G)
    )
    size = max(map(len, components))
    needed = _ceil_share(min_component, size)

    # Add the edges from the best score down, one group of ties at a time.
    forest: Any = nx.utils.UnionFind()
    largest = 1
    for i, (val, u, v) in enumerate(edges):
        forest.union(u, v)
        largest = max(largest, forest.weights[forest[u]])
        last_of_ties = i + 1 == len(edges) or edges[i + 1][0] != val
        if largest >= needed and last_of_ties:
            break
    else:
        raise nx.NetworkXError(
            f"no cutoff on {score!r} connects {needed} nodes "
            f"(min_component={min_component:g} of the {size} in the largest "
            f"component of G): the {len(edges)} of {G.number_of_edges()} edges "
            f"with a usable score connect at most {largest}"
        )

    # The strictest float that *val* passes.  float() is exact for floats, but
    # can round a large integer or a long double in either direction.
    threshold = float(val)
    if mode == "below":
        threshold = math.nextafter(threshold, math.inf)
    elif threshold > val:
        threshold = math.nextafter(threshold, -math.inf)
    if low_precision:
        # A NumPy float32 rounds a Python float to its own precision before
        # comparing, but not a NumPy float64 (a subclass of float).
        import numpy as np

        threshold = np.float64(threshold)
    return threshold


@_dispatchable
def fraction_filter(
    G: nx.Graph,
    score: str,
    fraction: float,
    ascending: bool = True,
    filter_on: str = "edges",
) -> nx.Graph:
    """Retain the top or bottom fraction of edges or nodes by score.

    Parameters
    ----------
    G : graph
        A NetworkX graph with a computed score attribute.
    score : string
        Attribute name to sort on.
    fraction : float
        Fraction of elements to retain, in (0, 1].
    ascending : bool, optional (default=True)
        If ``True``, keep the elements with the *smallest* scores (e.g.
        lowest p-values).  If ``False``, keep the *largest*.
    filter_on : {"edges", "nodes"}, optional (default="edges")
        Whether to filter edges or nodes.

    Returns
    -------
    H : graph
        Filtered subgraph of the same type as *G*.  Elements without the
        *score* attribute are never kept; the fraction is taken of the scored
        elements, rounded down to a whole number of them (at least 1).  Ties
        are broken by input order.

    Raises
    ------
    ValueError
        If *fraction* is not in (0, 1] or *filter_on* is invalid.
    NetworkXError
        If *G* has edges (or nodes, with ``filter_on="nodes"``) and none of
        them has the attribute *score*, as when the name is misspelled, or if a
        score is not a number.

    See Also
    --------
    threshold_filter : Keep elements passing a fixed cutoff instead.
    select_threshold : Choose that cutoff from the backbone's connectivity.

    Examples
    --------
    >>> import networkx as nx

    >>> from nx_backbone import disparity_filter, fraction_filter
    >>> G = nx.les_miserables_graph()
    >>> H = disparity_filter(G)
    >>> filtered = fraction_filter(H, "disparity_pvalue", 0.5)
    >>> filtered.number_of_edges() <= H.number_of_edges()
    True
    """
    if not 0 < fraction <= 1:
        raise ValueError("fraction must be in (0, 1]")

    def rank(data):
        val = data[score]
        try:
            return float(val) if isinstance(val, str | bytes) else python_number(val)
        except ValueError:
            raise nx.NetworkXError(
                f"fraction_filter: the {score!r} score {val!r} is not a number"
            ) from None

    if filter_on == "edges":
        _require_score(G, score)
        scored = [e for e in _edge_iter(G) if _is_score(e[3].get(score))]
        # A stable sort keeps input order among ties, also in reverse.
        scored.sort(key=lambda e: rank(e[3]), reverse=not ascending)
        n_keep = _n_to_keep(len(scored), fraction)
        H = _empty_like(G)
        for u, v, key, data in scored[:n_keep]:
            _add_edge(H, G, u, v, key, data)
        return H

    elif filter_on == "nodes":
        _require_score(G, score, "nodes")
        scored = [
            node for node, data in G.nodes(data=True) if _is_score(data.get(score))
        ]
        scored.sort(key=lambda node: rank(G.nodes[node]), reverse=not ascending)
        n_keep = _n_to_keep(len(scored), fraction)
        return G.subgraph(scored[:n_keep]).copy()

    else:
        raise ValueError(f"filter_on must be 'edges' or 'nodes', got {filter_on!r}")


def _n_to_keep(n, fraction):
    """``floor(n * fraction)``, at least 1 if ``n > 0``, safe from rounding.

    ``100 * 0.29`` is 28.999999999999996, which stands for 29.
    """
    exact = n * fraction
    nearest = round(exact)
    if not math.isclose(exact, nearest, rel_tol=1e-12):
        nearest = math.floor(exact)
    return max(1, nearest) if n else 0


@_dispatchable
def boolean_filter(G: nx.Graph, score: str) -> nx.Graph:
    """Retain edges whose boolean score attribute is truthy.

    Parameters
    ----------
    G : graph
        A NetworkX graph.
    score : string
        Edge attribute name (should contain boolean values).

    Returns
    -------
    H : graph
        A new graph of the same type as *G* containing only edges for
        which ``data[score]`` is truthy.  All original nodes are preserved,
        along with graph, node, and edge attributes.

    Raises
    ------
    NetworkXError
        If *G* has edges and none of them has the attribute *score*, as
        when the name is misspelled.

    See Also
    --------
    threshold_filter : Filter on a numeric score.

    Examples
    --------
    >>> import networkx as nx

    >>> from nx_backbone import boolean_filter, global_threshold_filter
    >>> G = nx.les_miserables_graph()
    >>> scored = global_threshold_filter(G, threshold=2)
    >>> H = boolean_filter(scored, "global_threshold_keep")
    >>> H.number_of_edges() <= scored.number_of_edges()
    True
    """
    _require_score(G, score)
    H = _empty_like(G)
    for u, v, key, data in _edge_iter(G):
        if data.get(score):
            _add_edge(H, G, u, v, key, data)
    return H


def consensus_backbone(*backbones: nx.Graph) -> nx.Graph:
    """Return the intersection of multiple backbone graphs.

    An edge is in the consensus backbone if and only if it appears in
    **every** input backbone.  Only nodes that are endpoints of consensus
    edges are retained.

    Parameters
    ----------
    *backbones : graph
        Two or more backbone graphs (must share the same node identifiers).
        All must be directed or all undirected.

    Returns
    -------
    H : graph
        A new graph of the same type as the first backbone, containing
        only edges present in every input, with the edge, node, and graph
        attributes of the first backbone.  Edges keep the order of the first
        backbone.  Parallel edges of multigraphs are matched by node pair.

    Raises
    ------
    ValueError
        If fewer than 2 backbones are provided.
    NetworkXError
        If some backbones are directed and others undirected.  Convert them
        first, for example with ``G.to_undirected()``.

    See Also
    --------
    backbone_stability : How often each edge is kept over several steps.
    bootstrap_support : How often each edge is kept over redrawn weights.

    Examples
    --------
    >>> import networkx as nx

    >>> from nx_backbone import (
    ...     consensus_backbone,
    ...     jaccard_backbone,
    ...     cosine_backbone,
    ...     fraction_filter,
    ... )
    >>> G = nx.les_miserables_graph()
    >>> B1 = fraction_filter(jaccard_backbone(G), "jaccard", 0.3, ascending=False)
    >>> B2 = fraction_filter(cosine_backbone(G), "cosine", 0.3, ascending=False)
    >>> H = consensus_backbone(B1, B2)
    >>> H.number_of_edges() <= min(B1.number_of_edges(), B2.number_of_edges())
    True
    """
    if len(backbones) < 2:
        raise ValueError("consensus_backbone requires at least 2 graphs")
    if len({bb.is_directed() for bb in backbones}) > 1:
        raise nx.NetworkXError(
            "consensus_backbone cannot mix directed and undirected graphs; "
            "convert them first, for example with G.to_undirected()."
        )

    def pair(bb, u, v):
        # frozenset keys work for nodes of mixed, unorderable types.
        return (u, v) if bb.is_directed() else frozenset((u, v))

    others = [{pair(bb, u, v) for u, v in bb.edges()} for bb in backbones[1:]]

    ref = backbones[0]
    H = _empty_like(ref, nodes=False)
    for u, v, key, data in _edge_iter(ref):
        if all(pair(ref, u, v) in es for es in others):
            _add_edge(H, ref, u, v, key, data)
    return H


_COMPLEXITY = {
    "multigraph_to_weighted": {
        "time": "O(m)",
        "space": "O(n + m)",
        "notes": "m counts input edge instances for multigraphs.",
    },
    "threshold_filter": {
        "time": "O(n + m)",
        "space": "O(n + m)",
    },
    "select_threshold": {
        "time": "O(n + m log m)",
        "space": "O(n + m)",
        "notes": "One sort of the edges and one union-find pass.",
    },
    "fraction_filter": {
        "time": "O(m log m)",
        "space": "O(n + m)",
        "notes": "Edge mode; node mode is O(n log n).",
    },
    "boolean_filter": {
        "time": "O(n + m)",
        "space": "O(n + m)",
    },
    "consensus_backbone": {
        "time": "O(km)",
        "space": "O(m)",
        "notes": "k=number of input backbones, m=edges per backbone.",
    },
    "transform_weights": {
        "time": "O(n + m log m)",
        "space": "O(n + m)",
        "notes": "Plus the transformer's own cost; the sort checks the order.",
    },
}

append_complexity_docstrings(globals(), _COMPLEXITY)
