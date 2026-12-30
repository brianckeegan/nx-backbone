"""
Statistical backbone extraction methods.

These methods evaluate edge significance using hypothesis testing against
a null model. Each method computes a p-value (or score) for every edge,
which can then be filtered using functions in :mod:`nx_backbone.filters`.

Methods
-------
disparity_filter
    Serrano et al. (2009) -- uniform distribution null model.
noise_corrected_filter
    Coscia & Neffke (2017) -- Bayesian noise-corrected lift score.
marginal_likelihood_filter
    Dianati (2016) -- binomial null considering both endpoints.
hypergeometric_filter
    Casiraghi et al. (2017) -- urn null conditional on known node groups.
covariate_filter
    This package -- count null with node effects and covariates of node pairs.
ecm_filter
    Gemmetto et al. (2017) -- enhanced configuration model.
direction_filter
    Bradley-Terry model of how each pair's weight splits between directions.
lans_filter
    Foti et al. (2011) -- nonparametric, empirical CDF-based.
multiple_linkage_analysis
    Van Nuffel (2007) -- dominant links by fitting ideal distributions.
mdl_backbone
    Kirkley (2025) -- the edges that give the shortest description of the weights.
polya_filter
    Marcaccioli & Livan (2019) -- Polya urn (beta-binomial) null model.
gloss_filter
    Radicchi et al. (2011) -- global null with the empirical weight distribution.
"""

from __future__ import annotations

import math
import sys
import warnings
from bisect import bisect_left, bisect_right
from collections.abc import Collection, Mapping
from typing import TYPE_CHECKING, Any, Literal

import networkx as nx

from nx_backbone._covariate import (
    count_tails,
    fit_dispersion,
    fit_means,
    pair_values,
)
from nx_backbone._dispatch import _dispatchable
from nx_backbone._docstrings import append_complexity_docstrings
from nx_backbone._params import check_alpha, check_solver
from nx_backbone._self_loops import ignore_self_loops
from nx_backbone._typing import not_implemented_for
from nx_backbone._weights import (
    NonNumericWeightError,
    check_finite,
    python_number,
    strengths,
    weight_range,
)

if TYPE_CHECKING:
    from collections.abc import Hashable

__all__ = [
    "disparity_filter",
    "noise_corrected_filter",
    "marginal_likelihood_filter",
    "hypergeometric_filter",
    "covariate_filter",
    "ecm_filter",
    "direction_filter",
    "lans_filter",
    "multiple_linkage_analysis",
    "mdl_backbone",
    "polya_filter",
    "gloss_filter",
    # Short alias names
    "disparity",
    "mlf",
    "lans",
]


# =====================================================================
# Helper: validate positive weights
# =====================================================================


def _validate_weights(G, weight):
    """Check that all edges have a positive, finite weight attribute."""
    for u, v, data in G.edges(data=True):
        w = data.get(weight)
        try:
            # ``0 < w < inf`` also rejects NaN, which fails every comparison.
            ok = w is not None and 0 < w < math.inf
        except TypeError:
            raise NonNumericWeightError(
                f"Edge ({u}, {v}) has a non-numeric {weight!r} attribute: {w!r}."
            ) from None
        if not ok:
            raise nx.NetworkXError(
                f"Edge ({u}, {v}) has a non-positive, non-finite, or missing "
                f"{weight!r} attribute."
            )


def _validate_unit(unit):
    """Check the ``unit=`` argument of the count-based scorers."""
    try:
        ok = not isinstance(unit, bool) and 0 < unit < math.inf
    except TypeError:
        ok = False
    if not ok:
        raise ValueError(f"unit must be a finite number > 0, got {unit!r}.")


def _as_count(w, unit):
    """Weight *w* in counts of *unit*; the weight itself when ``unit == 1``."""
    w = python_number(w)
    return w if unit == 1 else w / unit


def _warn_non_integer_counts(G, weight, unit, func_name, consequence):
    """Warn once if some ``weight / unit`` is not an integer.

    The quotient of two decimal numbers is rounded: 1234567.89 / 0.01 is off by
    1.5e-8.  So the tolerance is 1e-9, or a few roundings of a larger count.
    """
    bad = [
        n
        for n in (_as_count(d[weight], unit) for _, _, d in G.edges(data=True))
        if abs(n - round(n)) > max(1e-9, 4 * sys.float_info.epsilon * abs(n))
    ]
    if bad:
        warnings.warn(
            f"{func_name}: {len(bad)} of {G.number_of_edges()} weights are not "
            f"integer counts in units of unit={unit!r} (for example "
            f"{bad[0]:g}); {consequence} Set unit= to the weight of one "
            "count.",
            UserWarning,
            stacklevel=_external_stacklevel(),
        )


def _combine_tails(p_hi, p_lo, z=None):
    """Combine upper/lower-tail p-values into a two-sided p-value and a sign.

    Returns ``(two_sided_pvalue, sign)`` where ``sign`` is ``+1`` for a
    significantly strong (over-represented) edge and ``-1`` for a significantly
    weak (under-represented) edge.  Used by the signed backbone variants.

    The sign is ``+1`` when ``upper < lower`` and ``-1`` otherwise, so an
    exact tie ``upper == lower`` is signed ``-1``, as in R ``backbone``
    3.0.4 (``.retain``: ``upper_tail <- (p$upper < p$lower)``).  Callers
    compute their tails so that a tie is equal by construction.  *z*, when
    given, is the standardized statistic that a normal model's tails were
    computed from (``upper = P(Z >= z)``): its sign orders the tails, because
    for ``0 < |z| < 1e-16`` both tails round to 0.5 although only ``z == 0``
    is a tie.
    """
    p_hi = min(max(p_hi, 0.0), 1.0)
    p_lo = min(max(p_lo, 0.0), 1.0)
    pval = min(1.0, 2.0 * min(p_hi, p_lo))
    if z is None:
        sign = 1 if p_hi < p_lo else -1
    else:
        sign = 1 if z > 0 else -1
    return pval, sign


# =====================================================================
# Helper: missing_as_zero (absent dyads scored as weight-0 edges)
# =====================================================================

# Above this many absent dyads, ``missing_as_zero=True`` warns: every one of
# them is stored as an edge of the returned graph (O(n^2) memory).
_MISSING_AS_ZERO_WARN_DYADS = 1_000_000


def _external_stacklevel():
    """``warnings.warn`` stacklevel of the first frame outside this package.

    Frame 1 (the caller of this helper) is stacklevel 1.  Frames in
    nx-backbone and in NetworkX's decorator and backend-dispatch
    machinery are skipped, so the warning points at the user's call whether
    they called a scorer directly or through a wrapper such as
    ``backbone_from_weighted``.
    """
    import os
    import sys

    package_dir = os.path.dirname(os.path.abspath(__file__))
    nx_files = {nx.utils.decorators.__file__, nx.utils.backends.__file__}
    frame = sys._getframe(1)
    level = 1
    while frame is not None:
        filename = frame.f_code.co_filename
        if not (
            filename.startswith(package_dir)
            or filename in nx_files
            or "argmap" in filename
        ):
            break
        frame = frame.f_back
        level += 1
    return level


def _marked_two_mode(G):
    """Whether *G* is undirected and its ``"bipartite"`` marks split every edge."""
    if G.is_directed() or G.number_of_edges() == 0:
        return False
    side = dict(G.nodes(data="bipartite"))
    if None in side.values():
        return False
    return all(side[u] != side[v] for u, v in G.edges())


def _warn_two_mode(G, func_name, argument):
    """Warn if *G* is marked as two-mode and the null ignores that."""
    if _marked_two_mode(G):
        warnings.warn(
            f"{func_name}: the graph has two kinds of nodes, but the null model "
            "also joins nodes of the same kind. It expects half the weight that it "
            "should between the kinds, so nearly every p-value is too small. Pass "
            f"{argument}='bipartite'.",
            UserWarning,
            stacklevel=_external_stacklevel(),
        )


def _warn_no_shared_neighbors(G, func_name):
    """Warn if *G* is marked as two-mode, where edges never close a triangle."""
    if _marked_two_mode(G):
        fix = "Pass sides='bipartite' to compare the nodes of each kind"
        if func_name == "sparsify":
            fix = "Use escore='quadrangles', or lspar with sides='bipartite'"
        warnings.warn(
            f"{func_name}: the graph has two kinds of nodes, so two nodes that are "
            "joined by an edge never share a neighbor, and every edge gets the same "
            f"score. {fix}, or score a projection onto one kind of node.",
            UserWarning,
            stacklevel=_external_stacklevel(),
        )


def _first_side(G, sides, func_name):
    """The nodes of one kind, as a set, from ``sides=``; ``None`` without it."""
    if sides is None:
        _warn_two_mode(G, func_name, "sides")
        return None
    if G.is_directed():
        raise nx.NetworkXError(
            f"{func_name}: sides= is for undirected graphs. In a directed graph "
            "whose edges all go from one kind of node to the other, the null "
            "joins only nodes of different kinds without it."
        )
    if isinstance(sides, str):
        side = dict(G.nodes(data=sides))
        missing = [v for v, d in G.nodes(data=True) if sides not in d]
        if missing:
            raise nx.NetworkXError(f"Node {missing[0]!r} has no {sides!r} attribute.")
        values = list(dict.fromkeys(side.values()))
        if len(values) > 2:
            raise ValueError(
                f"The node attribute {sides!r} must have two values, not {len(values)}."
            )
        first = {v for v in G if side[v] == values[0]}
    else:
        first = set(sides)
        if unknown := first.difference(G):
            raise ValueError(f"sides has {next(iter(unknown))!r}, which is not a node.")
    for u, v in G.edges():
        if (u in first) == (v in first):
            raise nx.NetworkXError(
                f"The edge ({u!r}, {v!r}) joins two nodes of the same kind (sides=)."
            )
    return first


def _only_side(G, sides, only, func_name):
    """``(chosen, first)``: the nodes with the value *only*, and :func:`_first_side`.

    *chosen* is ``None`` if *only* is: the rule then applies to every node.
    """
    if only is None:
        return None, None
    if not isinstance(sides, str):
        raise TypeError(
            f"{func_name}: with only=, sides must be the name of a node attribute, "
            f"not {type(sides).__name__}."
        )
    first = _first_side(G, sides, func_name)
    side = dict(G.nodes(data=sides))
    chosen = {v for v in G if side[v] == only}
    if len(G) and not chosen:
        values = " and ".join(map(repr, dict.fromkeys(side.values())))
        raise ValueError(
            f"{func_name}: no node has {sides!r} = {only!r}; the values are {values}."
        )
    return chosen, first


def _absent_dyads(G, func_name, first=None):
    """List the node pairs of *G* that have no edge (``missing_as_zero``).

    Self-pairs are never included.  Undirected graphs give each unordered
    pair once; directed graphs give every ordered pair ``(u, v)`` without an
    edge ``u -> v``.  With *first*, the nodes of one kind, only pairs of
    different kinds are listed.  Warns when the list is larger than
    ``_MISSING_AS_ZERO_WARN_DYADS``.
    """
    n = G.number_of_nodes()
    m = G.number_of_edges() - nx.number_of_selfloops(G)
    n_pairs = n * (n - 1) if G.is_directed() else n * (n - 1) // 2
    if first is not None:
        n_pairs = len(first) * (n - len(first))
    n_absent = n_pairs - m
    if n_absent > _MISSING_AS_ZERO_WARN_DYADS:
        warnings.warn(
            f"{func_name}: missing_as_zero=True adds {n_absent:,} weight-0 "
            "edges, one for every absent node pair; the result needs O(n^2) "
            "memory.",
            RuntimeWarning,
            stacklevel=_external_stacklevel(),
        )
    nodes = list(G)
    if G.is_directed():
        succ = G.succ
        return [(u, v) for u in nodes for v in nodes if u != v and v not in succ[u]]
    adj = G.adj
    if first is not None:
        others = [v for v in nodes if v not in first]
        return [(u, v) for u in nodes if u in first for v in others if v not in adj[u]]
    return [
        (u, v) for i, u in enumerate(nodes) for v in nodes[i + 1 :] if v not in adj[u]
    ]


def _add_certain_edges(
    G, H, weight, func_name, pvalue_attr, signed, extra=(), first=None
):
    """Add every absent pair of *G*, whose counts are all 0, with p-value 1."""
    _add_zero_edges(
        H,
        _absent_dyads(G, func_name, first),
        weight,
        lambda u, v: (1.0, 1.0, dict(extra)),
        pvalue_attr,
        signed,
    )


def _add_zero_edges(H, dyads, weight, tails, pvalue_attr, signed):
    """Add each scored absent dyad to *H* as a weight-0 edge.

    ``tails(u, v)`` returns ``(p_hi, p_lo, extra_attrs)`` for a dyad of
    weight 0, or ``None`` when the null model cannot test that dyad, in which
    case the pair is not added.  A normal model may append the statistic *z*
    of :func:`_combine_tails`: ``(p_hi, p_lo, extra_attrs, z)``.
    """
    for u, v in dyads:
        scored = tails(u, v)
        if scored is None:
            continue
        p_hi, p_lo, extra, *z = scored
        attrs = {weight: 0, **extra}
        if signed:
            attrs[pvalue_attr], attrs["sign"] = _combine_tails(p_hi, p_lo, *z)
        else:
            attrs[pvalue_attr] = min(max(p_hi, 0.0), 1.0)
        H.add_edges_from([(u, v, attrs)])


# =====================================================================
# 1. Disparity filter -- Serrano et al. (2009)
# =====================================================================


@not_implemented_for("multigraph")
@_dispatchable(edge_attrs="weight")
@ignore_self_loops(disparity_pvalue=1.0)
def disparity_filter(
    G: nx.Graph,
    weight: str = "weight",
    signed: bool = False,
    missing_as_zero: bool = False,
    a: float | str = 1.0,
    sides: str = "bipartite",
    only: Hashable | None = None,
) -> nx.Graph:
    r"""Compute disparity filter p-values for each edge.

    The disparity filter [1]_ tests whether an edge's weight is
    statistically significant compared to a null model where each node's
    total strength is uniformly distributed across its edges.

    For each node *u* with degree *k_u* and strength *s_u*, the normalized
    weight of edge (u, v) is ``p_uv = w_uv / s_u``.  Under the null the
    probability of observing a normalized weight >= p_uv is::

        alpha_uv = (1.0 - p_uv) ** (k_u - 1)

    With ``a != 1`` the uniform null is generalized to a symmetric Dirichlet
    null with concentration :math:`1/a` (see Notes); ``a=1`` is the filter
    of [1]_.

    For an undirected edge the p-value is the *minimum* of the values
    computed from each endpoint.  For a directed edge (u, v) the test is run
    from the source's outgoing links (out-strength and out-degree of *u*) and
    from the target's incoming links (in-strength and in-degree of *v*), and
    the p-value is the minimum of the two, following [1]_.

    Self-loops join no two nodes: they are left out of the calculation and
    get a p-value of 1.

    Parameters
    ----------
    G : networkx.Graph or networkx.DiGraph
        A NetworkX graph.
    weight : string, optional (default="weight")
        Edge attribute key used as the weight.  All weights must be positive.
    signed : bool, optional (default=False)
        If ``True``, run a two-tailed test: the stored p-value becomes two-sided
        and a ``"sign"`` edge attribute marks significantly strong (``+1``)
        versus significantly weak (``-1``) edges.
    missing_as_zero : bool, optional (default=False)
        If ``True``, also test every pair of distinct nodes that has no edge,
        as an observed edge of weight 0, and add the tested pairs to the result
        as edges with ``weight`` 0.  This follows ``missing_as_zero=TRUE`` in
        the R backbone package (version 3.0).  Meant for ``signed=True``; see
        Notes.
    a : float or "ml", optional (default=1.0)
        Heterogeneity parameter of the null model, ``a > 0``.  Under the
        null a node's weight shares follow a symmetric Dirichlet
        distribution with concentration :math:`1/a`.  ``a=1`` is the
        uniform null of [1]_.  Values above 1 tolerate more heterogeneous weights than
        the uniform null.  ``"ml"`` fits *a* by maximum likelihood and
        stores it in ``H.graph["disparity_a"]`` (see Notes).
    sides : string, optional (default="bipartite")
        Node attribute that tells the two kinds of nodes apart.  Only used
        with *only*.
    only : optional (default=None)
        For an undirected graph of two kinds of nodes with edges only between
        the kinds: the value of the attribute *sides* of the nodes whose
        view counts.  An edge is then tested only as a share of the weight of
        its node of this kind, such as the edits of an article; see Notes.
        ``None`` means both kinds, and any other graph.

    Returns
    -------
    H : graph
        A copy of *G* (same type) with ``"disparity_pvalue"`` added as an
        edge attribute (and ``"sign"`` when ``signed=True``).  With
        ``missing_as_zero=True`` it also has the tested weight-0 edges.
        With ``a="ml"``, ``H.graph["disparity_a"]`` holds the estimate of
        *a* (``nan`` if no endpoint has degree above 1, in which case every
        p-value is 1).

    Raises
    ------
    NetworkXError
        If any edge has a missing, non-numeric, non-positive or non-finite
        weight.
        If *G* is directed, a node has no attribute *sides*, or an edge joins
        two nodes of the same kind, with ``only=``.
    NetworkXNotImplemented
        If *G* is a multigraph.  Collapse parallel edges first with
        :func:`~nx_backbone.multigraph_to_weighted`.
    ValueError
        If *a* is not ``"ml"`` or a finite number greater than 0; or if no node
        has the value *only*, or the attribute has more than two values.

    Warns
    -----
    RuntimeWarning
        If ``missing_as_zero=True`` would add more than one million edges,
        or if the maximum-likelihood estimate of *a* lies at the edge of the
        search interval :math:`[10^{-4}, 10^{4}]`.

    See Also
    --------
    threshold_filter : Keep edges whose p-value is below a threshold.
    marginal_likelihood_filter : Null model that uses both endpoints jointly.
    polya_filter : Integer-weight urn null whose large-strength limit is this
        filter with the same *a*.

    Notes
    -----
    An endpoint of degree 1 cannot reject the null model, so it contributes a
    p-value of 1 and the edge's p-value comes from the other endpoint.  With
    ``signed=True`` it contributes 1 to both tails, so an edge between two
    degree-1 nodes has equal tails; as in R, an edge whose upper and lower
    tails are equal is signed ``-1``.

    **Generalized null** (``a != 1``).  The uniform null of [1]_ places the
    :math:`k - 1` cut points of a node's strength uniformly at random, so a
    single share :math:`x = w / s` is Beta(1, *k* - 1) distributed.  With
    :math:`c = 1/a`, the shares are instead taken to be symmetric Dirichlet
    with concentration *c*, so a single share is Beta(:math:`c`,
    :math:`(k-1)c`) and the upper-tail p-value is the regularized incomplete
    beta function

    .. math::

        P(X \geq x) = I_{1 - x}\big((k - 1)c,\; c\big),

    which equals :math:`(1 - x)^{k - 1}` at ``a=1``.  Equivalently, the
    node's weights are independent Gamma(:math:`c`, :math:`\theta`)
    variables conditioned on their sum, the node's strength; :math:`\theta`
    cancels, so the p-values still depend only on the shares and do not
    change when all weights are multiplied by a constant.  Exponential
    weights (:math:`c = 1`) give the uniform null.  Only this symmetric
    family is offered: links of the same node are exchangeable under the
    null, so every share has mean :math:`1/k`.

    The beta-binomial null of :func:`~nx_backbone.polya_filter`
    (Eq. (1) of Marcaccioli & Livan, 2019, with shape parameters
    :math:`1/a` and :math:`(k-1)/a`) converges to this Beta distribution
    when the strength *s* grows with the share *w/s* held fixed, so these
    p-values are the large-strength limit of ``polya_filter``'s exact
    p-values with the same *a* (the tests check this numerically).
    ``polya_filter`` uses the same limit for non-integer weights.

    **Fitting a** (``a="ml"``).  The concentration *c* maximizes the
    composite log-likelihood of the symmetric Dirichlet over the share
    profile of every node with degree :math:`k_i \geq 2`,

    .. math::

        \ell(c) = \sum_i \Big[\ln\Gamma(k_i c) - k_i \ln\Gamma(c)
        + (c - 1) \sum_j \ln \frac{w_{ij}}{s_i}\Big],

    which is concave in *c*; the root of its derivative is found with
    Brent's method, and ``H.graph["disparity_a"]`` is :math:`1/\hat c`.
    For a directed graph the sum runs over the out-link profiles and the
    in-link profiles, the two profiles each edge is tested against.
    Weight-0 pairs added by ``missing_as_zero=True`` are not used.  The
    estimate uses the same weights it then tests; with one parameter fitted
    to many links the per-endpoint p-values stay close to uniform in
    simulations (``tests/test_calibration.py``), but the backbone is no
    longer a fixed-*a* test, so report the estimate with the result.

    **Combining the endpoints.**  Each endpoint test is calibrated under
    its null model, but the edge p-value is the smaller of the two
    endpoint p-values, so the share of edges below a threshold
    :math:`\alpha` is larger than :math:`\alpha` even when the null model
    holds: about 0.08 at :math:`\alpha = 0.05` on 8-regular graphs with
    independent exponential weights (``tests/test_calibration.py``).

    **Two kinds of nodes** (``only=``).  In a two-mode network, the two ends of
    an edge ask different questions: is this editor important for the article,
    and is this article important for the editor?  With *only*, one of them is
    asked, and its p-value is used as it is, without taking the smaller of two.
    ``a="ml"`` is then fitted to the nodes of this kind.  An edge of a node of
    this kind with no other edge has a p-value of 1.  With
    ``missing_as_zero=True``, only pairs of different kinds are tested, also
    if the node of the other kind has no links.

    **Comparison with R backbone.**  The one-tailed p-values equal R
    ``backbone::disparity`` and netbone ``disparity``.  For ``signed=True`` R
    takes the lower tail as ``1 - upper``, the complement of the combined
    upper tail ``min(alpha_u, alpha_v)``; here the OR rule is applied to each
    tail, giving ``min(1 - alpha_u, 1 - alpha_v)``.  The lower tail is
    therefore never larger than R's, so an edge can be significantly weak
    here and not in R (``tests/test_reference_implementations.py``).

    **Absent pairs** (``missing_as_zero=True``).  A weight-0 pair does not
    count toward any node's degree or strength; the null model of every
    existing edge is unchanged, as in R.  From an endpoint of degree
    :math:`k \geq 2` a weight of 0 has upper tail
    :math:`(1 - 0)^{k - 1} = 1` and lower tail 0, because the null
    distribution of the normalized weight is continuous.  So with
    ``signed=True`` every absent pair with such an endpoint gets a two-sided
    p-value of 0 and ``sign`` -1, as in R.  (R also gives a lower tail of 0
    when both endpoints have degree 1; here both endpoints then contribute
    1, by the degree-1 rule above.)  A pair with an endpoint that has no
    links (for a directed pair ``(u, v)``: *u* has no out-links or *v* no
    in-links) cannot be tested, because its normalized weight is
    :math:`0/0`; R gives it a missing p-value, and it is not added here.
    With ``signed=False`` the added pairs all have p-value 1.

    References
    ----------
    .. [1] Serrano, M. A., Boguna, M., & Vespignani, A. (2009).
       Extracting the multiscale backbone of complex weighted networks.
       *PNAS*, 106(16), 6483-6488.

    Examples
    --------
    >>> import networkx as nx
    >>> from nx_backbone import disparity_filter, threshold_filter
    >>> G = nx.les_miserables_graph()
    >>> H = disparity_filter(G)
    >>> backbone = threshold_filter(H, "disparity_pvalue", 0.05, mode="below")
    >>> backbone.number_of_edges()
    9

    Fitting *a* shows that Les Misérables' weight shares are more even than
    the uniform null expects (:math:`\hat a < 1`), which keeps more edges:

    >>> H = disparity_filter(G, a="ml")
    >>> round(H.graph["disparity_a"], 3)
    0.525
    >>> threshold_filter(H, "disparity_pvalue", 0.05).number_of_edges()
    19
    """
    if a != "ml":
        try:
            ok = not isinstance(a, bool | str) and 0.0 < float(a) < math.inf
        except (TypeError, ValueError):
            ok = False
        if not ok:
            raise ValueError(f"a must be 'ml' or a finite number > 0, got {a!r}.")

    H = G.copy()
    _validate_weights(H, weight)
    chosen, first = _only_side(G, sides, only, "disparity_filter")

    s_out, s_in = strengths(G, weight)
    if G.is_directed():
        k_out = dict(G.out_degree())  # type: ignore[attr-defined]
        k_in = dict(G.in_degree())  # type: ignore[attr-defined]
    else:
        k_out = k_in = dict(G.degree())

    if a == "ml":
        a_value = _disparity_ml_a(G, weight, chosen)
        H.graph["disparity_a"] = a_value
    else:
        a_value = float(a)
    if a_value == 1.0:
        node_tails = _disparity_node_tails
    else:
        tests = set()
        for u, v, data in G.edges(data=True):
            w = python_number(data[weight])
            tests.add((w, s_out[u], k_out[u]))
            tests.add((w, s_in[v], k_in[v]))
        table = _disparity_beta_tails(tests, 1.0 / a_value)

        def node_tails(w, s, k):
            return table[(w, s, k)]

    def tails(u, v, w):
        if chosen is not None:
            # The rule of one kind of node: both ends stand for that node.
            u = v = u if u in chosen else v
        if w == 0:
            # missing_as_zero: from an endpoint of degree >= 2 a share of 0
            # has upper tail 1 and lower tail 0 for every a.
            hi_u, lo_u = (1.0, 1.0) if k_out[u] <= 1 else (1.0, 0.0)
            hi_v, lo_v = (1.0, 1.0) if k_in[v] <= 1 else (1.0, 0.0)
            return min(hi_u, hi_v), min(lo_u, lo_v)
        hi_u, lo_u = node_tails(w, s_out[u], k_out[u])
        hi_v, lo_v = node_tails(w, s_in[v], k_in[v])
        # OR rule: strong/weak if significant from either endpoint.
        return min(hi_u, hi_v), min(lo_u, lo_v)

    # Without edges no pair can be tested.
    tested = missing_as_zero and G.number_of_edges() > 0
    dyads = _absent_dyads(G, "disparity_filter", first) if tested else []

    for u, v, data in H.edges(data=True):
        p_hi, p_lo = tails(u, v, python_number(data[weight]))
        if signed:
            data["disparity_pvalue"], data["sign"] = _combine_tails(p_hi, p_lo)
        else:
            data["disparity_pvalue"] = p_hi

    def zero_tails(u, v):
        if chosen is not None:
            u = v = u if u in chosen else v
        if k_out[u] == 0 or k_in[v] == 0:
            return None  # 0/0 normalized weight: not testable
        return (*tails(u, v, 0.0), {})

    _add_zero_edges(H, dyads, weight, zero_tails, "disparity_pvalue", signed)
    return H


def _disparity_node_tails(w, s, k):
    """Upper- and lower-tail disparity p-values from one node's perspective."""
    if k <= 1:
        return 1.0, 1.0
    p_hi = (1.0 - min(w / s, 1.0)) ** (k - 1)
    return p_hi, 1.0 - p_hi


def _disparity_beta_tails(tests, c):
    """Upper and lower Beta(c, (k-1)c) tails for every ``(w, s, k)`` test.

    Returns ``{(w, s, k): (p_hi, p_lo)}``; endpoints of degree at most 1 get
    ``(1.0, 1.0)``.  One vectorized ``betainc`` call covers all tests.
    """
    table = {t: (1.0, 1.0) for t in tests if t[2] <= 1}
    todo = [t for t in tests if t[2] > 1]
    if not todo:
        return table
    import numpy as np
    from scipy.special import betainc

    w, s, k = (np.array(col, dtype=float) for col in zip(*todo))
    x = np.minimum(w / s, 1.0)
    p_hi = betainc((k - 1.0) * c, c, 1.0 - x)
    p_lo = betainc(c, (k - 1.0) * c, x)
    for t, hi, lo in zip(todo, p_hi.tolist(), p_lo.tolist()):
        table[t] = (min(max(hi, 0.0), 1.0), min(max(lo, 0.0), 1.0))
    return table


def _disparity_profiles(G, weight, chosen=None):
    """``(k, sum_j log(w_j / s))`` for every share profile with ``k >= 2``.

    With *chosen*, only for these nodes.

    An undirected node's profile holds the weights of its links; a directed
    graph contributes the out-link profile and the in-link profile of every
    node.
    """
    profiles = {}
    for u, v, d in G.edges(data=True):
        w = python_number(d[weight])
        profiles.setdefault(("out", u), []).append(w)
        side = "in" if G.is_directed() else "out"
        profiles.setdefault((side, v), []).append(w)
    rows = []
    for (_, node), ws in profiles.items():
        if len(ws) < 2 or (chosen is not None and node not in chosen):
            continue
        log_s = math.log(math.fsum(ws))
        rows.append((len(ws), math.fsum(math.log(w) - log_s for w in ws)))
    return rows


# Search interval of the maximum-likelihood a (and of c = 1/a).
_DISPARITY_A_BOUNDS = (1e-4, 1e4)


def _disparity_ml_a(G, weight, chosen=None):
    """Maximum-likelihood *a* of the symmetric Dirichlet share null.

    Maximizes the composite log-likelihood over every share profile with at
    least two links (see the Notes of :func:`disparity_filter`).  Returns
    ``nan`` when there is no such profile.
    """
    rows = _disparity_profiles(G, weight, chosen)
    if not rows:
        return math.nan
    import numpy as np
    from scipy.optimize import brentq
    from scipy.special import digamma

    k, log_shares = (np.array(col, dtype=float) for col in zip(*rows))

    def score(t):
        # d ell / dc at c = exp(t); decreasing in c because ell is concave.
        c = math.exp(t)
        return float(np.sum(k * (digamma(k * c) - digamma(c)) + log_shares))

    lo, hi = (math.log(b) for b in _DISPARITY_A_BOUNDS)
    if score(hi) >= 0.0 or score(lo) <= 0.0:
        # The maximum is at c >= 1e4 (shares at least as even as 1/k) or at
        # c <= 1e-4; use the bound.
        c = math.exp(hi) if score(hi) >= 0.0 else math.exp(lo)
        warnings.warn(
            "disparity_filter: the maximum-likelihood a is at the edge of the "
            f"search interval [{_DISPARITY_A_BOUNDS[0]:g}, "
            f"{_DISPARITY_A_BOUNDS[1]:g}]; using a = {1.0 / c:g}.",
            RuntimeWarning,
            stacklevel=_external_stacklevel(),
        )
        return 1.0 / c
    return 1.0 / math.exp(brentq(score, lo, hi, xtol=1e-12, rtol=1e-12))


# =====================================================================
# 2. Noise-corrected filter -- Coscia & Neffke (2017)
# =====================================================================


@not_implemented_for("multigraph")
@_dispatchable(edge_attrs="weight")
def noise_corrected_filter(
    G: nx.Graph,
    weight: str = "weight",
    method: str = "bayesian",
    signed: bool = False,
    missing_as_zero: bool = False,
    unit: float = 1,
    pvalue_method: str = "binomial",
    sides: str | Collection[Hashable] | None = None,
) -> nx.Graph:
    r"""Compute noise-corrected (NC) edge scores (Coscia & Neffke, 2017).

    The noise-corrected backbone [1]_ estimates how much more weight an edge
    carries than expected from the strengths of its endpoints, and how certain
    that is, given that edge weights are noisy counts.  Write :math:`n_{ij}`
    for the weight of edge :math:`(i, j)`, :math:`n_{i.}` and :math:`n_{.j}`
    for the row and column sums of the weight matrix (out- and in-strength)
    and :math:`n_{..}` for its total.  The edge score is the *lift*
    :math:`L_{ij} = \kappa_{ij} n_{ij}`, with
    :math:`\kappa_{ij} = n_{..} / (n_{i.} n_{.j})`, mapped to
    :math:`(-1, 1)`:

    .. math::

        \text{nc\_score}_{ij} = \frac{\kappa_{ij} n_{ij} - 1}{\kappa_{ij} n_{ij} + 1}.

    A score of 0 means the edge has exactly the weight expected from its
    endpoints; positive scores mean more.  The standard deviation of the score
    comes from a Bayesian model of :math:`n_{ij}` (see Notes).  The paper keeps
    an edge when

    .. math::

        \text{nc\_score}_{ij} > \delta \cdot \text{nc\_sdev}_{ij},

    with :math:`\delta = 1.64` the usual choice, described in the paper as
    roughly a one-tailed test at the 5% level.  It is not one: on low-count
    graphs it keeps most edges even when the weights are pure noise (see
    Notes).

    ``nc_pvalue`` is therefore, by default, the exact p-value of the null
    model the score is built on: each of the :math:`n_{..}` unit
    interactions falls in cell :math:`(i, j)` with probability
    :math:`n_{i.} n_{.j} / n_{..}^2`, so

    .. math::

        \text{nc\_pvalue}_{ij} = P(X \geq n_{ij}), \qquad
        X \sim \text{Binomial}\left(n_{..}, \frac{n_{i.} n_{.j}}{n_{..}^2}\right),

    the p-value that the paper's footnote 2 gives as an alternative to the
    :math:`\delta` rule.  ``pvalue_method="delta"`` instead gives the
    normal-approximation p-value of the :math:`\delta` rule,
    :math:`P(Z \geq \text{nc\_score} / \text{nc\_sdev})`, so that
    ``score > delta * sdev`` is the same as ``nc_pvalue < 1 - Phi(delta)``.
    Either composes with :func:`~nx_backbone.threshold_filter` and its
    multiple-testing corrections.

    Parameters
    ----------
    G : networkx.Graph or networkx.DiGraph
        A NetworkX graph.  The model treats weights as counts.
    weight : string, optional (default="weight")
        Edge attribute key used as the weight.  All weights must be positive.
    method : {"bayesian", "zscore"}, optional (default="bayesian")
        ``"bayesian"`` is the published noise-corrected backbone, matching the
        authors' reference implementation (``backboning.noise_corrected``).
        ``"zscore"`` is the binomial z-score computed by nx-backbone
        0.2 and earlier, kept for backward compatibility (see Notes).
    signed : bool, optional (default=False)
        If ``True``, run a two-tailed test: ``nc_pvalue`` becomes two-sided
        and a ``"sign"`` edge attribute marks significantly strong (``+1``)
        versus significantly weak (``-1``) edges.  With the binomial
        p-values the sign is ``+1`` when the upper tail is the smaller one;
        with ``pvalue_method="delta"`` (or ``method="zscore"``) it is ``+1``
        when the standardized score is positive.  Otherwise it is ``-1``:
        ties, including untestable edges, are signed ``-1`` as in R backbone.
    missing_as_zero : bool, optional (default=False)
        If ``True``, also test every pair of distinct nodes that has no edge,
        as an observed edge of weight 0, and add the tested pairs to the result
        as edges with ``weight`` 0.  This mirrors ``missing_as_zero=TRUE`` in
        the R backbone package (version 3.0), which has no noise-corrected
        model.  Meant for ``signed=True``; see Notes.
    unit : float, optional (default=1)
        Weight of one count: the model is applied to the counts
        ``weight / unit``.  The p-values depend on it (see Notes); the
        default uses the weights themselves as counts.
    pvalue_method : {"binomial", "delta"}, optional (default="binomial")
        How ``nc_pvalue`` is computed with ``method="bayesian"``.
        ``"binomial"`` is the exact upper tail of the binomial null model
        (calibrated; see Notes).  ``"delta"`` is the normal tail of
        ``nc_score / nc_sdev``, the p-value reading of the paper's
        :math:`\delta` rule, kept to reproduce the paper; it is far too
        small on low-count graphs.  ``nc_score`` and ``nc_sdev``
        do not depend on it.  Ignored with ``method="zscore"``.
    sides : string, collection of nodes, or None, optional (default=None)
        For an undirected graph of two kinds of nodes with edges only between
        the kinds, such as people and events: the node attribute that tells
        them apart (``"bipartite"`` by NetworkX's convention), or the nodes of
        one kind.  The null then joins only nodes of different kinds; see
        Notes.  ``None`` means that any two nodes could have an edge.

    Returns
    -------
    H : graph
        A copy of *G* (same type).  Every edge gets ``"nc_score"`` and
        ``"nc_pvalue"``; with ``method="bayesian"`` also ``"nc_sdev"``; with
        ``signed=True`` also ``"sign"``.  With ``missing_as_zero=True`` it
        also has the scored weight-0 edges.

    Raises
    ------
    NetworkXError
        If any edge has a missing, non-numeric, non-positive or non-finite
        weight.
        If *G* is directed or an edge joins two nodes of the same kind, with
        ``sides=``.
    NetworkXNotImplemented
        If *G* is a multigraph.
    ValueError
        If *method* is not ``"bayesian"`` or ``"zscore"``, *pvalue_method*
        is not ``"binomial"`` or ``"delta"``, or *unit* is not a finite
        number greater than 0; or if *sides* names an attribute with more than
        two values, or a node that is not in *G*.

    Warns
    -----
    UserWarning
        If a count ``weight / unit`` is not an integer.  The counts are used
        as they are, not rounded.
    UserWarning
        If *G* is undirected, every node has a ``"bipartite"`` attribute, every
        edge joins two values of it, and *sides* is ``None``; not with
        ``method="zscore"``.
    RuntimeWarning
        If ``missing_as_zero=True`` would add more than one million edges.

    See Also
    --------
    threshold_filter : Keep edges with ``nc_pvalue`` below a threshold.
    marginal_likelihood_filter : Binomial null model with exact p-values.

    Notes
    -----
    **Two kinds of nodes** (``sides=``).  With it, :math:`n_{..}` counts every
    undirected edge once instead of twice, as in a directed graph whose edges
    go from one kind to the other; see :func:`marginal_likelihood_filter`.
    ``method="zscore"`` counts them once anyway, so *sides* only limits the
    pairs of ``missing_as_zero=True``.

    **Prior.**  Under the null hypothesis the edge probability
    :math:`p_{ij}` has the mean and variance of drawing the :math:`n_{..}`
    units of weight without replacement (hypergeometric) given the margins:

    .. math::

        E[p_{ij}] = \frac{n_{i.} n_{.j}}{n_{..}^2}, \qquad
        V[p_{ij}] = \frac{n_{i.} n_{.j} (n_{..} - n_{i.}) (n_{..} - n_{.j})}
                         {n_{..}^4 (n_{..} - 1)}.

    A Beta(:math:`\alpha, \beta`) prior is fitted to these moments,
    :math:`\alpha = E^2 (1 - E) / V - E` and
    :math:`\beta = E (1 - E^2) / V - (1 - E)` (the latter exactly as in the
    reference code).

    **Posterior.**  Observing :math:`n_{ij}` successes in :math:`n_{..}`
    trials gives the posterior mean
    :math:`\hat p_{ij} = (\alpha + n_{ij}) / (\alpha + \beta + n_{..})` and
    the binomial variance
    :math:`V[n_{ij}] = n_{..} \hat p_{ij} (1 - \hat p_{ij})`.

    **Delta method.**  The variance of the score is
    :math:`V[n_{ij}] \, (\partial\, \text{nc\_score} / \partial n_{ij})^2`,
    where the derivative also accounts for :math:`n_{ij}` being part of
    :math:`n_{i.}`, :math:`n_{.j}` and :math:`n_{..}`:

    .. math::

        \frac{\partial\, \text{nc\_score}}{\partial n_{ij}}
        = \frac{2 (\kappa_{ij} + n_{ij} d_{ij})}{(\kappa_{ij} n_{ij} + 1)^2},
        \qquad
        d_{ij} = \frac{1}{n_{i.} n_{.j}}
               - n_{..} \frac{n_{i.} + n_{.j}}{(n_{i.} n_{.j})^2}.

    ``nc_sdev`` is the square root of this variance.  When the prior is
    degenerate (total weight of at most 1, or one node carrying all of it)
    ``nc_sdev`` is ``inf``, and with ``pvalue_method="delta"`` the edge
    cannot be tested: its ``nc_pvalue`` is 1.

    **Calibration.**  The :math:`\delta` rule divides the score by a
    standard deviation evaluated at the *observed* weight, through a
    transform that flattens as the lift grows: the slope of ``nc_score``
    falls like :math:`(\kappa_{ij} n_{ij} + 1)^{-2}`, so ``nc_sdev``
    shrinks faster than ``nc_score`` and their ratio has no bound.  On
    ``gnm_random_graph(30, 40, seed=1)`` with every weight 1, the median
    edge joins nodes of strength 5 and 2: the null model expects a weight
    of 0.125, and seeing 1 has probability 0.12, yet ``nc_score / nc_sdev``
    is 17 and the ``"delta"`` p-value :math:`10^{-65}`; all 40 edges pass
    the :math:`\delta` rule, against 4 at ``nc_pvalue < 0.05`` with the
    default.  The default ``"binomial"`` p-value is the exact upper tail
    of the null model, so it is valid (discrete, hence conservative) for
    every pair.  In simulations from that null (unit interactions whose
    endpoints are drawn with probabilities proportional to lognormal node
    propensities, so a node can interact with itself and self-loops are
    kept; 20 seeds each), the share of edges with ``nc_pvalue < 0.05`` was:

    ===============================================  =========  ==========
    null graphs                                      "delta"    "binomial"
    ===============================================  =========  ==========
    2,000 interactions among 50 nodes, undirected    0.242      0.043
    2,000 interactions among 50 nodes, directed      0.336      0.050
    complete graph on 30 nodes, Poisson(3) weights   0.128      0.033
    100 interactions among 50 nodes, undirected      0.767      0.154
    same, all pairs (``missing_as_zero=True``)       0.080      0.016
    ===============================================  =========  ==========

    The last two rows show the limit of testing only the edges that are
    present: in a very sparse graph an edge exists only where the null
    drew at least one interaction, and for two weak nodes even one is
    unlikely.  Over all pairs the binomial test holds its level.  The
    binomial p-values do not use ``nc_sdev``; they are the test the paper
    names as the alternative to the :math:`\delta` rule (its footnote 2).

    **Directed and undirected graphs.**  For a directed graph,
    :math:`n_{i.}` is the out-strength of *i*, :math:`n_{.j}` the in-strength
    of *j* and :math:`n_{..}` the total weight.  An undirected graph is
    treated as a symmetric weight matrix, as the reference implementation
    expects: every edge is counted in both directions, so :math:`n_{i.}` is
    the strength of *i* and :math:`n_{..} = 2W` for total edge weight *W*
    (a self-loop is a single diagonal entry, counted once).  The score is
    symmetric in *i* and *j*.  Self-loops count and are tested, because under
    this null model a unit of weight can join a node to itself.

    **Count unit.**  The model counts unit interactions: :math:`n_{..}` is
    a number of binomial trials.  With ``unit=u`` every :math:`n_{ij}` is
    ``weight / u``, so the same network recorded in other units (for example
    minutes instead of hours) gives different p-values; on Les Misérables,
    ``unit=0.1`` (each weight counted as ten interactions) keeps 215 edges
    at ``nc_pvalue < 0.05`` instead of 126.  Non-integer counts are not
    rounded: the binomial tails are evaluated through the regularized
    incomplete beta function, which equals them at integers and
    interpolates between them.  Choose the weight of one
    observed event.  The Bayesian ``nc_score`` does not depend on the unit;
    ``nc_sdev`` does.

    **Legacy z-score.**  ``method="zscore"`` returns
    :math:`z = (w - W p) / \sqrt{W p (1 - p)}` with
    :math:`p = s_u s_v / W^2`, where *W* counts each undirected edge once but
    strengths count it at both endpoints.  That mismatch makes expected
    weights sum to about :math:`2W`, so on a unit-weight complete graph every
    edge gets a negative score.  Its ``nc_pvalue`` is :math:`P(Z \geq z)`.

    **Comparison with netbone.**  netbone's ``noise_corrected`` uses the same
    score and standard deviation formulas but sums each undirected edge once
    for :math:`n_{..}` while counting it at both endpoints for the strengths,
    i.e. :math:`n_{..} = W`.  Its values equal ``nc_score`` and ``nc_sdev``
    computed with :math:`n_{..} = W` instead of :math:`2W`.

    **Comparison with the reference binomial p-values.**  The authors'
    code (``noise_corrected(..., calculate_p_value=True)``) and netbone's
    default (``approximation=True``) both use the binomial null, but
    report the CDF at :math:`n_{ij}`, whose complement is
    :math:`P(X > n_{ij})`, not :math:`P(X \geq n_{ij})`: a test at level
    0.05 on it rejects too often.  ``nc_pvalue`` is the usual upper tail,
    :math:`P(X \geq n_{ij})`.  netbone also draws :math:`W` times with the
    doubled strengths above, which doubles every expected weight.  For a
    directed graph the default ``nc_pvalue`` equals the p-value of
    :func:`~nx_backbone.marginal_likelihood_filter` on integer
    weights, except for self-loops, to which that filter gives 1.  For an
    undirected graph the two differ only in counting a
    pair as two cells of :math:`n_{..} = 2W` trials or one of :math:`W`;
    on Les Misérables and the karate club they keep the same edges at 0.05.

    **Absent pairs** (``missing_as_zero=True``).  The margins
    :math:`n_{i.}`, :math:`n_{.j}` and :math:`n_{..}` are computed from the
    existing edges only and are not changed by the weight-0 pairs.  A pair
    is scored with :math:`n_{ij} = 0` in the formulas above: its lift is 0,
    so ``nc_score`` is -1, and ``nc_sdev`` comes from the posterior with
    :math:`n_{ij} = 0`.  Its binomial upper tail is 1 and its lower tail
    :math:`P(X = 0)`, so with ``signed=True`` a pair of strong nodes that
    never interact can be significantly weak.  With ``method="zscore"`` the
    score is
    :math:`-\sqrt{W p / (1 - p)}`.  A pair with an endpoint whose margin is
    0 (no links; for a directed pair ``(i, j)``, no out-links of *i* or no
    in-links of *j*) has an undefined lift and is not added.  The R backbone
    package has no noise-corrected model to compare against; this is the
    model of the paper evaluated at a weight of 0.

    References
    ----------
    .. [1] Coscia, M. & Neffke, F. M. (2017). Network backboning with
       noisy data. *Proc. IEEE ICDE*, 425-436. arXiv:1701.07336.

    Examples
    --------
    >>> import networkx as nx
    >>> from nx_backbone import noise_corrected_filter, threshold_filter
    >>> G = nx.les_miserables_graph()
    >>> H = noise_corrected_filter(G)
    >>> backbone = threshold_filter(H, "nc_pvalue", 0.05, mode="below")
    >>> backbone.number_of_edges()
    126

    The paper's :math:`\delta` rule keeps more, and so does its p-value
    reading:

    >>> kept = [(u, v) for u, v, d in H.edges(data=True)
    ...         if d["nc_score"] > 1.64 * d["nc_sdev"]]
    >>> len(kept)
    195
    >>> D = noise_corrected_filter(G, pvalue_method="delta")
    >>> threshold_filter(D, "nc_pvalue", 0.05).number_of_edges()
    195
    """
    if method not in ("bayesian", "zscore"):
        raise ValueError(f"method must be 'bayesian' or 'zscore', got {method!r}")
    if pvalue_method not in ("binomial", "delta"):
        raise ValueError(
            f"pvalue_method must be 'binomial' or 'delta', got {pvalue_method!r}"
        )
    _validate_unit(unit)

    H = G.copy()
    _validate_weights(H, weight)
    first = None
    if sides is not None or method != "zscore":  # its null is right without sides=
        first = _first_side(G, sides, "noise_corrected_filter")

    if G.number_of_edges() == 0:
        return H

    _warn_non_integer_counts(
        G,
        weight,
        unit,
        "noise_corrected_filter",
        "the model treats weights as counts, so its results depend on unit.",
    )
    dyads = _absent_dyads(G, "noise_corrected_filter", first) if missing_as_zero else []

    if method == "zscore":
        _noise_corrected_zscore(G, H, weight, signed, dyads, unit)
        return H

    # Row and column sums of the (symmetric, for undirected graphs) weight
    # matrix, counting each undirected non-loop edge in both directions.
    s_out: dict[Hashable, float] = {}
    s_in: dict[Hashable, float] = {}
    total = 0.0
    for u, v, d in G.edges(data=True):
        w = _as_count(d[weight], unit)
        s_out[u] = s_out.get(u, 0.0) + w
        s_in[v] = s_in.get(v, 0.0) + w
        total += w
        if not G.is_directed() and u != v:
            s_out[v] = s_out.get(v, 0.0) + w
            s_in[u] = s_in.get(u, 0.0) + w
            total += w
    if first is not None:  # no unit edge joins two nodes of the same kind
        total /= 2.0
    check_finite([total], "noise_corrected_filter", weight)

    betainc = _betainc_function() if pvalue_method == "binomial" else None

    def tails(n_ij, n_i, n_j):
        with weight_range("noise_corrected_filter", weight):
            score, sdev = _nc_score_sdev(n_ij, n_i, n_j, total)
        extra = {"nc_score": score, "nc_sdev": sdev}
        if betainc is not None:
            # Exact tails of the null B(n.., n_i. n_.j / n..^2) (see Notes).
            p_null = min(n_i * n_j / (total * total), 1.0)
            return (*_binomial_tails(n_ij, total, p_null, betainc), extra)
        if math.isinf(sdev):
            # Degenerate prior: nothing to test, so the tails tie.
            return 1.0, 1.0, extra, 0.0
        if sdev == 0.0:
            z = math.copysign(math.inf, score) if score else 0.0
        else:
            z = score / sdev
        return (*_normal_tails(z), extra, z)

    for u, v, data in H.edges(data=True):
        p_hi, p_lo, extra, *z = tails(_as_count(data[weight], unit), s_out[u], s_in[v])
        data.update(extra)
        if signed:
            data["nc_pvalue"], data["sign"] = _combine_tails(p_hi, p_lo, *z)
        else:
            data["nc_pvalue"] = p_hi

    def zero_tails(u, v):
        n_i, n_j = s_out.get(u, 0.0), s_in.get(v, 0.0)
        if n_i == 0.0 or n_j == 0.0:
            return None  # zero margin: the lift is undefined
        return tails(0.0, n_i, n_j)

    _add_zero_edges(H, dyads, weight, zero_tails, "nc_pvalue", signed)
    return H


def _nc_score_sdev(n_ij, n_i, n_j, n):
    """NC score and its standard deviation for one cell of the weight matrix.

    Mirrors ``backboning.noise_corrected`` of Coscia & Neffke (2017) term by
    term.  ``n_i`` and ``n_j`` are the row and column sums and ``n`` the total.
    """
    kappa = n / (n_i * n_j)
    lift = kappa * n_ij
    score = (lift - 1.0) / (lift + 1.0)
    if n <= 1.0:
        return score, math.inf
    mean_prior = (n_i * n_j / n) * (1.0 / n)
    var_prior = (1.0 / n**2) * (n_i * n_j * (n - n_i) * (n - n_j)) / (n**2 * (n - 1.0))
    if not var_prior > 0.0:
        return score, math.inf
    alpha_prior = (mean_prior**2 / var_prior) * (1.0 - mean_prior) - mean_prior
    beta_prior = (mean_prior / var_prior) * (1.0 - mean_prior**2) - (1.0 - mean_prior)
    alpha_post = alpha_prior + n_ij
    beta_post = n - n_ij + beta_prior
    expected_p = alpha_post / (alpha_post + beta_post)
    variance_n = expected_p * (1.0 - expected_p) * n
    d = 1.0 / (n_i * n_j) - n * ((n_i + n_j) / (n_i * n_j) ** 2)
    deriv = 2.0 * (kappa + n_ij * d) / (lift + 1.0) ** 2
    variance = variance_n * deriv**2
    if not (variance >= 0.0 and math.isfinite(variance)):
        return score, math.inf
    return score, math.sqrt(variance)


# From this variance on, binomial tails use the normal approximation.
_BINOMIAL_NORMAL_VARIANCE = 1e13


def _binomial_tails(k, n, p, betainc):
    """Tails ``(P(X >= k), P(X <= k))`` of ``X ~ B(n, p)`` for real ``k``.

    Uses the regularized incomplete beta function, which equals the binomial
    tails for integer ``0 <= k <= n`` and interpolates them for real counts
    (and a real number of trials *n*).
    """
    if n * p * (1.0 - p) >= _BINOMIAL_NORMAL_VARIANCE:
        return _binomial_normal_tails(k, n, p)
    p_hi = 1.0 if k <= 0.0 else betainc(k, n - k + 1.0, p)
    p_lo = 1.0 if k >= n else betainc(n - k, k + 1.0, 1.0 - p)
    if math.isnan(p_hi) or math.isnan(p_lo):
        return _binomial_normal_tails(k, n, p)
    return min(max(p_hi, 0.0), 1.0), min(max(p_lo, 0.0), 1.0)


def _binomial_normal_tails(k, n, p):
    """Normal approximation of the binomial tails, with continuity correction.

    For huge counts SciPy's incomplete beta function returns NaN (about 1e17
    trials) or, in older releases, silently wrong values: SciPy 1.15 gives
    0.84 for a tail of 0.5 at 1e16 trials and is off by 3e-3 at 1e15.  At the
    variance where this function takes over, its relative error is about 5e-8
    near the mean and 1e-3 for a tail of 1e-198.
    """
    sd = math.sqrt(n * p * (1.0 - p))
    if sd == 0.0:
        return float(k <= n * p), float(k >= n * p)
    p_hi, _ = _normal_tails((k - n * p - 0.5) / sd)
    _, p_lo = _normal_tails((k - n * p + 0.5) / sd)
    return p_hi, p_lo


def _betainc_function():
    """SciPy's regularized incomplete beta function, returning a float."""
    from scipy.special import betainc

    return lambda a, b, x: float(betainc(a, b, x))


def _normal_tails(z):
    """Upper and lower standard-normal tail probabilities at ``z``."""
    return 0.5 * math.erfc(z / math.sqrt(2.0)), 0.5 * math.erfc(-z / math.sqrt(2.0))


def _noise_corrected_zscore(G, H, weight, signed, dyads, unit=1):
    """Legacy binomial z-score (nx-backbone <= 0.2), written into *H*.

    *dyads* are absent pairs to score as weight-0 edges (``missing_as_zero``);
    weights are divided by *unit*.
    """
    W = sum(_as_count(d[weight], unit) for _, _, d in G.edges(data=True))
    s_out, s_in = strengths(G, weight)
    if unit != 1:
        s_out = {node: s / unit for node, s in s_out.items()}
        s_in = {node: s / unit for node, s in s_in.items()}

    def tails(w, s_u, s_v):
        p_ij = (s_u * s_v) / (W * W)
        variance = W * p_ij * (1 - p_ij)
        if variance > 0:
            z = (w - W * p_ij) / math.sqrt(variance)
        else:
            z = 0.0
        return (*_normal_tails(z), {"nc_score": z}, z)

    for u, v, data in H.edges(data=True):
        p_hi, p_lo, extra, z = tails(_as_count(data[weight], unit), s_out[u], s_in[v])
        data.update(extra)
        if signed:
            data["nc_pvalue"], data["sign"] = _combine_tails(p_hi, p_lo, z)
        else:
            data["nc_pvalue"] = p_hi

    def zero_tails(u, v):
        s_u, s_v = s_out[u], s_in[v]
        if s_u == 0 or s_v == 0:
            return None  # zero margin: the lift is undefined
        return tails(0.0, s_u, s_v)

    _add_zero_edges(H, dyads, weight, zero_tails, "nc_pvalue", signed)


# =====================================================================
# 3. Marginal likelihood filter -- Dianati (2016)
# =====================================================================


@not_implemented_for("multigraph")
@_dispatchable(edge_attrs="weight")
def marginal_likelihood_filter(
    G: nx.Graph,
    weight: str = "weight",
    signed: bool = False,
    missing_as_zero: bool = False,
    unit: float = 1,
    sides: str | Collection[Hashable] | None = None,
) -> nx.Graph:
    r"""Compute marginal likelihood p-values for each edge.

    The marginal likelihood filter [1]_ treats an integer edge weight as a
    count of unit edges.  Under the null model each of the *T* unit edges
    picks its two endpoints independently with probability proportional to
    their strengths, so the weight of the pair (u, v) is binomial,
    ``B(T, p_uv)``, with

    .. math::

        T = \frac{1}{2}\sum_i s_i, \qquad p_{uv} = \frac{s_u s_v}{2 T^2}

    for undirected graphs, and :math:`T = \sum_i s^{out}_i`,
    :math:`p_{uv} = s^{out}_u s^{in}_v / T^2` for directed graphs.  The
    p-value is the upper tail :math:`P(X \geq w_{uv})`.  This null preserves
    the strength sequence in expectation and is symmetric in *u* and *v*.

    Parameters
    ----------
    G : networkx.Graph or networkx.DiGraph
        A NetworkX graph.  The counts ``weight / unit`` are rounded to the
        nearest integer, so the method is meant for count data.
    weight : string, optional (default="weight")
        Edge attribute key used as the weight.  All weights must be positive.
    signed : bool, optional (default=False)
        If ``True``, run a two-tailed test: the stored p-value becomes
        two-sided and a ``"sign"`` edge attribute marks significantly strong
        (``+1``) versus significantly weak (``-1``) edges.
    missing_as_zero : bool, optional (default=False)
        If ``True``, also test every pair of distinct nodes that has no edge,
        as an observed edge of weight 0, and add the tested pairs to the result
        as edges with ``weight`` 0.  This follows ``missing_as_zero=TRUE`` in
        the R backbone package (version 3.0).  Meant for ``signed=True``; see
        Notes.
    unit : float, optional (default=1)
        Weight of one count: the model is applied to the counts
        ``round(weight / unit)``.  The p-values depend on it (see Notes); the
        default uses the weights themselves as counts.
    sides : string, collection of nodes, or None, optional (default=None)
        For an undirected graph of two kinds of nodes with edges only between
        the kinds, such as people and events: the node attribute that tells
        them apart (``"bipartite"`` by NetworkX's convention), or the nodes of
        one kind.  The null then joins only nodes of different kinds; see
        Notes.  ``None`` means that any two nodes could have an edge.

    Returns
    -------
    H : graph
        A copy of *G* (same type) with ``"ml_pvalue"`` edge attribute.  With
        ``missing_as_zero=True`` it also has the tested weight-0 edges.

    Raises
    ------
    NetworkXError
        If any edge has a missing, non-numeric, non-positive or non-finite
        weight.
        If *G* is directed or an edge joins two nodes of the same kind, with
        ``sides=``.
    NetworkXNotImplemented
        If *G* is a multigraph.
    ValueError
        If *unit* is not a finite number greater than 0, or *sides* names an
        attribute with more than two values, or a node that is not in *G*.

    Warns
    -----
    UserWarning
        If a count ``weight / unit`` is not an integer, so that rounding
        changes it.  A count below 0.5 rounds to 0: the edge then adds
        nothing to *T* or the strengths, and its upper-tail p-value is 1
        (with ``signed=True`` it is tested as a weight of 0).
    UserWarning
        If *G* is undirected, every node has a ``"bipartite"`` attribute, every
        edge joins two values of it, and *sides* is ``None``.
    RuntimeWarning
        If ``missing_as_zero=True`` would add more than one million edges.

    See Also
    --------
    disparity_filter : Tests each endpoint separately.
    ecm_filter : Maximum-entropy null that also fixes degrees.
    check_null : Whether the null model fits the network.

    Notes
    -----
    The p-values, one-tailed and signed, equal R ``backbone::mlf`` and netbone's
    marginal likelihood filter on Les Misérables and karate
    (``tests/test_reference_implementations.py``).

    **Two kinds of nodes** (``sides=``).  Without it, a unit edge can join two
    people or two events, which never happens in the data.  Half of the
    expected weight goes to such pairs, and every real edge looks twice as
    heavy as it should.  With it, a unit edge picks one node of each kind and
    :math:`p_{uv} = s_u s_v / T^2`.  In 8 simulated networks of 60 and 40
    nodes with 6,000 events, 40 edges were made heavier.  With the
    Benjamini-Hochberg correction at 5% over all 2,400 pairs, 65% of the kept
    edges were false without ``sides=``, and 1% with it; it found 88% of the
    heavier ones.  For the correction, pass ``n_tests=`` the number of nodes of
    one kind times that of the other.

    **Counts that come in bursts.**  The null takes every unit edge as an
    independent event.  Most real counts vary more than that, and the filter
    then keeps noise, whatever the correction.  The table shows simulated
    networks of 150 nodes with a mean degree of 5 and of 25, filtered at 10%
    with the Benjamini-Hochberg correction over all pairs (``n_tests=``): the
    share of false edges among those kept when 25 edges were made six times as
    heavy, and the share of all edges kept when none was (12 networks per
    number).  The negative binomial weights have variance
    :math:`\mu + 2\mu^2`; the geometric ones do not depend on the nodes.

    =========================  =================  =====================
    Weights                    False among kept   Kept, nothing planted
    =========================  =================  =====================
    Poisson, the null is true  2% / 2%            0% / 0%
    Negative binomial          7% / 67%           0% / 2%
    Geometric                  85% / 94%          39% / 22%
    =========================  =================  =====================

    :func:`check_null` shows this misfit where it is large: the network has
    fewer edges and larger weights than the null expects.
    :func:`noise_corrected_filter` has the same null.
    :func:`disparity_filter`, with the same correction over the edges, kept 0%
    to 9% false edges in these networks, but found 1% to 26% of the heavy ones,
    against 93% or more here.

    **Count unit.**  [1]_ assumes positive integer weights, each a number of
    unit edges.  The counts are ``round(weight / unit)``, so p-values change
    with the unit the weights are recorded in: on Les Misérables,
    ``unit=0.1`` (each weight counted as ten unit edges) keeps 215 edges at
    ``ml_pvalue < 0.05`` instead of 126.  Choose the weight of one observed
    event.  With ``unit=u`` the result for weights ``u * n`` equals the
    result for integer weights *n*.

    **Absent pairs** (``missing_as_zero=True``).  *T* and the strengths are
    computed from the existing edges only, so the null model of every
    existing edge is unchanged, as in R.  An absent pair is tested as
    :math:`X = 0` under :math:`B(T, p_{uv})`: the upper tail is
    :math:`P(X \geq 0) = 1` and the lower tail is
    :math:`P(X \leq 0) = (1 - p_{uv})^T`, so with ``signed=True`` a pair
    of strong nodes that never interact can be significantly weak.  As in R,
    every pair is tested, including pairs with a node of strength 0, whose
    p-value is 1.

    References
    ----------
    .. [1] Dianati, N. (2016). Unwinding the hairball graph: Pruning
       algorithms for weighted complex networks. *Physical Review E*,
       93, 012304.

    Examples
    --------
    >>> import networkx as nx
    >>> from nx_backbone import marginal_likelihood_filter, threshold_filter
    >>> G = nx.les_miserables_graph()
    >>> H = marginal_likelihood_filter(G)
    >>> backbone = threshold_filter(H, "ml_pvalue", 0.05, mode="below")
    >>> backbone.number_of_edges() <= H.number_of_edges()
    True
    """
    import numpy as np
    from scipy import stats as sp_stats

    _validate_unit(unit)
    H = G.copy()
    _validate_weights(H, weight)
    name, key = "marginal_likelihood_filter", "ml_pvalue"
    first = _first_side(G, sides, name)

    if G.number_of_edges() == 0:
        if missing_as_zero:
            _add_certain_edges(G, H, weight, name, key, signed, first=first)
        return H

    _warn_non_integer_counts(
        G,
        weight,
        unit,
        name,
        "they are rounded to the nearest integer, and a count below 0.5 "
        "becomes 0 (upper-tail p-value 1).",
    )
    s_out, s_in, T = _unit_strengths(G, weight, unit)
    norm = T * T if G.is_directed() or first is not None else 2 * T * T

    def tails(pairs, counts):
        """Yield the upper and lower tail of each pair, computed together."""
        # Floats: SciPy rejects Python integers beyond 64 bits.
        n, ks = float(T), np.array([float(k) for k in counts])
        ps = [
            min(s_out[u] * s_in[v] / norm, 1.0) if T > 0 and u != v else math.nan
            for u, v in pairs
        ]
        his = sp_stats.binom.sf(ks - 1.0, n, ps).tolist()
        los = sp_stats.binom.cdf(ks, n, ps).tolist()
        for k, p, p_hi, p_lo in zip(ks.tolist(), ps, his, los, strict=True):
            if math.isnan(p):  # a self-loop, or no weight in the whole graph
                yield 1.0, 1.0
            elif (
                n * p * (1.0 - p) >= _BINOMIAL_NORMAL_VARIANCE
                or math.isnan(p_hi)
                or math.isnan(p_lo)
            ):
                yield _binomial_normal_tails(k, n, p)
            else:
                yield p_hi, p_lo

    counts = [round(_as_count(d[weight], unit)) for *_, d in H.edges(data=True)]
    scored = zip(H.edges(data=True), tails(H.edges(), counts), strict=True)
    for (*_, data), (p_hi, p_lo) in scored:
        if signed:
            data["ml_pvalue"], data["sign"] = _combine_tails(p_hi, p_lo)
        else:
            data["ml_pvalue"] = float(p_hi)

    if missing_as_zero and T == 0:
        _add_certain_edges(G, H, weight, name, key, signed, first=first)
    elif missing_as_zero:
        dyads = _absent_dyads(G, name, first)
        absent = tails(dyads, [0] * len(dyads))
        _add_zero_edges(
            H, dyads, weight, lambda u, v: (*next(absent), {}), "ml_pvalue", signed
        )
    return H


def _unit_strengths(G, weight, unit):
    """Strengths and total ``(s_out, s_in, T)`` of the counts ``round(w / unit)``.

    For undirected graphs *s_in* is *s_out*, and a self-loop counts twice.
    """
    s_out = dict.fromkeys(G, 0)
    s_in = dict.fromkeys(G, 0) if G.is_directed() else s_out
    T = 0
    for u, v, d in G.edges(data=True):
        w = round(_as_count(d[weight], unit))
        T += w
        s_out[u] += w
        s_in[v] += w
    return s_out, s_in, T


def _draw_unit_edges(rng, m, x, y, same=False):
    """Endpoints and counts of *m* independent unit edges, as three arrays.

    Each has source *i* and target *j* with probability in proportion to
    ``x[i] * y[j]``.  With *same*, *x* and *y* list the same nodes and no unit
    edge joins a node to itself.
    """
    import numpy as np

    if m > len(x) * len(y):  # a draw per pair is cheaper than one per unit edge
        p = np.outer(x, y)
        if same:
            np.fill_diagonal(p, 0.0)
        counts = rng.multinomial(m, p.ravel() / p.sum())
        cells = np.flatnonzero(counts)
        return *np.divmod(cells, len(y)), counts[cells]
    rest = y.sum() - (y if same else 0.0)
    p = x * rest
    i = rng.choice(len(x), size=m, p=p / p.sum())
    ends = np.cumsum(y)
    r = rng.random(m) * (rest[i] if same else rest)
    if same:  # step over the target's own interval
        r += np.where(r >= ends[i] - y[i], y[i], 0.0)
    j = np.minimum(np.searchsorted(ends, r, side="right"), len(y) - 1)
    cells, counts = np.unique(i * len(y) + j, return_counts=True)
    return *np.divmod(cells, len(y)), counts


def _simulated_graph(G, edges, weight, unit):
    """Graph on the nodes of *G* with weight ``unit`` times the sum of the counts.

    *edges* yields ``(u, v, count)``; a pair may appear more than once.
    """
    H = G.__class__()
    H.add_nodes_from(G.nodes(data=True))
    for u, v, count in edges:
        if H.has_edge(u, v):
            count += H[u][v][weight]
        H.add_edge(u, v, **{weight: count})
    if unit != 1:
        for _, _, d in H.edges(data=True):
            d[weight] *= unit
    return H


def _marginal_likelihood_null(G, rng, weight="weight", unit=1, sides=None):
    """Yield networks from the null of :func:`marginal_likelihood_filter`.

    Each of the *T* unit edges picks both endpoints in proportion to their
    strengths, so a network has self-loops, whether *G* does or not.  The
    expected strengths are the observed ones.  With *sides*, a unit edge joins
    nodes of different kinds.
    """
    import numpy as np

    _validate_unit(unit)
    _validate_weights(G, weight)
    s_out, s_in, T = _unit_strengths(G, weight, unit)
    first = _first_side(G, sides, "check_null")
    heads = tails = list(G)
    if first is not None:
        heads, tails = [v for v in G if v in first], [v for v in G if v not in first]
    x = np.array([s_out[v] for v in heads], dtype=float)
    y = np.array([s_in[v] for v in tails], dtype=float)
    while True:
        i, j, counts = _draw_unit_edges(rng, T, x, y) if T else ((), (), np.zeros(0))
        edges = (
            (heads[a], tails[b], c)
            for a, b, c in zip(i, j, counts.tolist(), strict=True)
        )
        yield _simulated_graph(G, edges, weight, unit)


# =====================================================================
# Hypergeometric filter -- Casiraghi et al. (2017)
# =====================================================================


@not_implemented_for("multigraph")
@_dispatchable(edge_attrs="weight")
def hypergeometric_filter(
    G: nx.Graph,
    weight: str = "weight",
    signed: bool = False,
    missing_as_zero: bool = False,
    unit: float = 1,
    groups: str | Mapping[Hashable, Hashable] | None = None,
    self_loops: bool | None = None,
) -> nx.Graph:
    r"""Compute hypergeometric p-values for each edge, given known node groups.

    An integer edge weight counts unit edges, as in
    :func:`marginal_likelihood_filter`.  The null model of [1]_ and [2]_ draws
    them *without replacement* from an urn that holds every way to join one
    stub of *u* to one stub of *v*:

    .. math::

        \Xi_{uv} = 2 s_u s_v \;(u \neq v), \quad \Xi_{uu} = s_u^2
        \qquad \text{or, directed,} \qquad
        \Xi_{uv} = s^{out}_u s^{in}_v .

    With ``groups=``, each pair of groups (each group with itself included)
    is a *block* with its own urn.  A block *b* whose pairs hold
    :math:`M_b = \sum \Xi_{uv}` stub pairs and whose observed weights sum to
    :math:`m_b` gives the pair (u, v) the hypergeometric null

    .. math::

        P(X = x) = \binom{\Xi_{uv}}{x} \binom{M_b - \Xi_{uv}}{m_b - x}
        \Big/ \binom{M_b}{m_b},

    and the p-value is the upper tail :math:`P(X \geq w_{uv})`.  An edge is
    then significant when it is heavier than the strengths of its endpoints
    *and* the total weight between their groups explain.  Without groups the
    whole graph is one block, and the p-values are close to those of
    :func:`marginal_likelihood_filter`.

    Parameters
    ----------
    G : networkx.Graph or networkx.DiGraph
        A NetworkX graph.  The counts ``weight / unit`` are rounded to the
        nearest integer, so the method is meant for count data.
    weight : string, optional (default="weight")
        Edge attribute key used as the weight.  All weights must be positive.
    signed : bool, optional (default=False)
        If ``True``, run a two-tailed test: the stored p-value becomes
        two-sided and a ``"sign"`` edge attribute marks significantly strong
        (``+1``) versus significantly weak (``-1``) edges.
    missing_as_zero : bool, optional (default=False)
        If ``True``, also test every pair of distinct nodes that has no edge,
        as an observed edge of weight 0, and add the tested pairs to the result
        as edges with ``weight`` 0.  Meant for ``signed=True``; see
        :func:`marginal_likelihood_filter`.
    unit : float, optional (default=1)
        Weight of one count: the model is applied to the counts
        ``round(weight / unit)``.  The p-values depend on it; the default uses
        the weights themselves as counts.
    groups : string, mapping, or None, optional (default=None)
        The group of every node: a node attribute key, or a mapping from node
        to group label.  Groups must be known independently of the weights
        (departments, classes, regions); see Notes.  ``None`` puts all nodes
        in one group.  For a graph of two kinds of nodes with edges only
        between the kinds, pass the attribute that tells them apart, normally
        ``"bipartite"``; see Notes.
    self_loops : bool or None, optional (default=None)
        Whether a node can interact with itself.  If ``True``, the urn holds
        the self-pairs, as in [2]_, and self-loops are tested.  If ``False``,
        the self-pairs are taken out of the urn, whose other balls get odds
        that keep the expected strengths equal to the observed ones, and
        self-loops of *G* are ignored: they add nothing to the strengths and
        get a p-value of 1.  ``None`` means ``True`` if *G* has a self-loop,
        else ``False``.

    Returns
    -------
    H : graph
        A copy of *G* (same type) with ``"hypergeometric_pvalue"`` edge
        attribute.  With ``missing_as_zero=True`` it also has the tested
        weight-0 edges; a pair of groups without any weight between them
        cannot be tested.

    Raises
    ------
    NetworkXError
        If any edge has a missing, non-numeric, non-positive or non-finite
        weight, or a
        node lacks the *groups* attribute.
    ExceededMaxIterations
        If the odds for ``self_loops=False`` do not converge, which happens
        with large weights when nearly all links of a group have one node in
        common (a star).
    NetworkXNotImplemented
        If *G* is a multigraph.
    TypeError
        If *groups* is not a string, a mapping, or ``None``.
    ValueError
        If *unit* is not a finite number greater than 0, or a *groups*
        mapping lacks a node of *G*.

    Warns
    -----
    UserWarning
        If a count ``weight / unit`` is not an integer, so that rounding
        changes it.
    UserWarning
        If *G* is undirected, every node has a ``"bipartite"`` attribute, every
        edge joins two values of it, and *groups* is ``None``.
    RuntimeWarning
        If ``missing_as_zero=True`` would add more than one million edges.

    See Also
    --------
    marginal_likelihood_filter : The same null with replacement, without groups.
    covariate_filter : Adjusts for distances and other covariates of node pairs.
    ecm_filter : Maximum-entropy null that also fixes degrees.

    Notes
    -----
    **When to use it.**  Use it when nodes have known groups that explain part
    of the weights.  Without ``groups=``, prefer
    :func:`marginal_likelihood_filter`, its binomial (with replacement)
    counterpart: with the same urn (``self_loops=True``) the two keep the
    same edges at 0.05 on Les Misérables (126) and the karate club (39), and
    no p-value differs by more than 0.0002.  The default for graphs without
    self-loops, ``self_loops=False``, keeps 122 and 38.

    **Two kinds of nodes.**  With ``groups="bipartite"`` all the weight is
    between the two groups, so the null never joins two nodes of the same kind.
    Without it the p-values are far too small, as described for ``sides=`` in
    :func:`marginal_likelihood_filter`.

    **Groups instead of odds.**  [1]_ and [2]_ describe a preference for some
    pairs by odds and use Wallenius' noncentral hypergeometric distribution.
    Here the odds of the blocks are left free and the test conditions on
    the block totals :math:`m_b`.  Given these totals the odds of the blocks
    cancel, because all stub pairs of a block share them: the distribution
    above is exact whatever they are, and they need not be estimated from the
    weights that are tested.  The null keeps the total of every block and the
    expected strength of every node equal to the observed ones.  A block with
    a single pair of nodes is fully explained by its total: the p-value of
    that pair is 1.

    **Groups found in the same weights** (by community detection, say) are
    not known groups: they are chosen so that weights inside them are large,
    and the p-values do not account for that choice.

    **Self-pairs.**  A null that expects self-loops where none can occur
    expects too little weight on the other pairs, and the error grows with
    the weights and as groups shrink.  ``self_loops=False`` therefore removes
    the self-pairs and gives the remaining stub pairs odds
    :math:`x_u y_v` (the propensities of [2]_), fitted so that the expected
    strengths and block totals still equal the observed ones.  The null is
    then the noncentral hypergeometric distribution (Fisher's form) with
    those odds.  In graphs simulated from known groups of 8 nodes, without
    self-loops, the share of within-group pairs with a p-value of at most
    0.05 was 0.02 at 30 unit edges per node and 0.03 at 3000; with
    ``self_loops=True`` it was 0.08 and 0.57, and without ``groups=`` 0.55
    and 1.00.

    **Calibration.**  P-values are discrete, so with small counts fewer than
    a share *alpha* of them fall below *alpha*.  The strengths come from the
    tested weights too, which makes the test conservative for a pair that
    holds a large share of its nodes' strengths, as in small groups.

    **Numerics.**  Tails are summed term by term, with a relative error below
    1e-12 against exact integer arithmetic.  Where the weight or its
    expectation is above 10,000 unit edges, the binomial approximation of
    Wise [3]_ is used instead; it agreed with the sum to a
    relative error of 3e-4 for expectations up to 1e12 and tails down to
    1e-138.

    References
    ----------
    .. [1] Casiraghi, G., Nanumyan, V., Scholtes, I., & Schweitzer, F. (2017).
       From relational data to graphs: Inferring significant links using
       generalized hypergeometric ensembles. In *Social Informatics*
       (SocInfo 2017), 111-120.
    .. [2] Casiraghi, G., & Nanumyan, V. (2021). Configuration models as an
       urn problem. *Scientific Reports*, 11, 13416.
    .. [3] Wise, M. E. (1954). A quickly convergent expansion for cumulative
       hypergeometric probabilities, direct and inverse. *Biometrika*,
       41(3/4), 317-329.

    Examples
    --------
    The members of a karate club who later joined the same faction meet more
    often than their strengths alone predict.  Given the factions, fewer
    pairs within them stand out, and more pairs between them do:

    >>> import networkx as nx
    >>> from nx_backbone import hypergeometric_filter, threshold_filter
    >>> G = nx.karate_club_graph()
    >>> club = nx.get_node_attributes(G, "club")
    >>> for groups in (None, "club"):
    ...     H = hypergeometric_filter(G, groups=groups)
    ...     backbone = threshold_filter(H, "hypergeometric_pvalue", 0.05)
    ...     between = sum(club[u] != club[v] for u, v in backbone.edges)
    ...     print(backbone.number_of_edges() - between, between)
    37 1
    14 8
    """
    _validate_unit(unit)
    H = G.copy()
    _validate_weights(H, weight)
    label = _node_groups(G, groups)
    if groups is None:
        _warn_two_mode(G, "hypergeometric_filter", "groups")

    if G.number_of_edges() == 0:
        if missing_as_zero:
            name, key = "hypergeometric_filter", "hypergeometric_pvalue"
            _add_certain_edges(G, H, weight, name, key, signed)
        return H

    _warn_non_integer_counts(
        G,
        weight,
        unit,
        "hypergeometric_filter",
        "they are rounded to the nearest integer, and a count below 0.5 "
        "becomes 0 (upper-tail p-value 1).",
    )
    if self_loops is None:
        self_loops = nx.number_of_selfloops(G) > 0
    directed = G.is_directed()
    s_out, s_in, drawn = _block_totals(G, weight, unit, label, self_loops)

    group_out: dict[int, int] = {}
    group_in: dict[int, int] = {}
    self_pairs: dict[int, int] = {}
    for v, g in label.items():
        group_out[g] = group_out.get(g, 0) + s_out[v]
        group_in[g] = group_in.get(g, 0) + s_in[v]
        self_pairs[g] = self_pairs.get(g, 0) + s_out[v] * s_in[v]
    if not self_loops:
        x, y, b = _fit_block_model(s_out, s_in, label, drawn)

    def expected(u, v):
        return x[u] * y[v] * b.get((label[u], label[v]), 0.0)

    def tails(u, v, k):
        loop = u == v
        ways = s_out[u] * s_in[v]
        if ways == 0 or (loop and not self_loops):
            return 1.0, 1.0
        g, h = label[u], label[v]
        urn = group_out[g] * group_in[h]
        draws = drawn.get((g, h), 0)
        if g == h and not self_loops:
            urn -= self_pairs[g]
        if not directed:
            # A pair can be drawn in either order: twice the balls.  Within a
            # group the urn has both orders already, and draws is doubled.
            ways *= 1 if loop else 2
            if g == h:
                draws //= 2
            else:
                urn *= 2
        if self_loops:
            return _hypergeometric_tails(k, urn, ways, draws)
        mean = expected(u, v) if directed else (expected(u, v) + expected(v, u)) / 2
        return _hypergeometric_tails(k, urn, ways, draws, mean)

    for u, v, data in H.edges(data=True):
        p_hi, p_lo = tails(u, v, round(_as_count(data[weight], unit)))
        if signed:
            data["hypergeometric_pvalue"], data["sign"] = _combine_tails(p_hi, p_lo)
        else:
            data["hypergeometric_pvalue"] = p_hi

    def zero_tails(u, v):
        # Nothing is drawn between these groups: the count is 0 for certain.
        if not drawn.get((label[u], label[v])):
            return None
        return (*tails(u, v, 0), {})

    if missing_as_zero:
        _add_zero_edges(
            H,
            _absent_dyads(G, "hypergeometric_filter"),
            weight,
            zero_tails,
            "hypergeometric_pvalue",
            signed,
        )
    return H


def _node_groups(G, groups):
    """Integer group label of every node (see ``hypergeometric_filter``)."""
    if groups is None:
        return dict.fromkeys(G, 0)
    if isinstance(groups, str):
        missing = [v for v, d in G.nodes(data=True) if groups not in d]
        if missing:
            raise nx.NetworkXError(f"Node {missing[0]!r} has no {groups!r} attribute.")
        groups = dict(G.nodes(data=groups))
    elif not isinstance(groups, Mapping):
        raise TypeError(
            "groups must be a node attribute key, a mapping from node to group, "
            f"or None, got {type(groups).__name__}."
        )
    else:
        missing = [v for v in G if v not in groups]
        if missing:
            raise ValueError(f"groups has no entry for node {missing[0]!r}.")
    index: dict[Hashable, int] = {}
    return {v: index.setdefault(groups[v], len(index)) for v in G}


def _block_totals(G, weight, unit, label, self_loops):
    """Strengths and block totals ``(s_out, s_in, drawn)`` of the counts.

    ``drawn[g, h]`` is the weight from group *g* to group *h*.  For undirected
    graphs it is filled in both directions, so within a group each unit edge
    counts twice.  Self-loops are left out unless *self_loops*.
    """
    directed = G.is_directed()
    s_out = dict.fromkeys(G, 0)
    s_in = dict.fromkeys(G, 0) if directed else s_out
    drawn: dict[tuple[int, int], int] = {}
    for u, v, d in G.edges(data=True):
        if u == v and not self_loops:
            continue
        w = round(_as_count(d[weight], unit))
        s_out[u] += w
        s_in[v] += w
        g, h = label[u], label[v]
        drawn[g, h] = drawn.get((g, h), 0) + w
        if not directed:
            drawn[h, g] = drawn.get((h, g), 0) + w
    return s_out, s_in, drawn


def _hypergeometric_null(G, rng, weight="weight", unit=1, groups=None, self_loops=None):
    """Yield networks from the null of :func:`hypergeometric_filter`.

    The unit edges of each block are drawn with replacement; the filter draws
    without, from an urn so large that the variance of a weight differs by a
    share of at most one over the strength of a group.
    """
    import numpy as np

    _validate_unit(unit)
    _validate_weights(G, weight)
    label = _node_groups(G, groups)
    if self_loops is None:
        self_loops = nx.number_of_selfloops(G) > 0
    x, y, drawn = _block_totals(G, weight, unit, label, self_loops)
    if not self_loops:
        x, y, _ = _fit_block_model(x, y, label, drawn)
    members: dict[int, list[Hashable]] = {}
    for v, g in label.items():
        members.setdefault(g, []).append(v)
    px = {g: np.array([x[v] for v in vs], dtype=float) for g, vs in members.items()}
    py = {g: np.array([y[v] for v in vs], dtype=float) for g, vs in members.items()}
    blocks = []
    for (g, h), m in drawn.items():
        if m and (G.is_directed() or g <= h):
            m = m // 2 if g == h and not G.is_directed() else m
            blocks.append((g, h, m, g == h and not self_loops))
    while True:
        edges = []
        for g, h, m, same in blocks:
            i, j, counts = _draw_unit_edges(rng, m, px[g], py[h], same)
            edges += [
                (members[g][a], members[h][b], c)
                for a, b, c in zip(i, j, counts.tolist(), strict=True)
            ]
        yield _simulated_graph(G, edges, weight, unit)


def _fit_block_model(s_out, s_in, label, drawn, max_iter=10_000):
    """Expected weight of a node pair when no node can link to itself.

    The expected weight is ``x[u] * y[v] * b[g, h]`` for *u* != *v* in the
    groups *g* and *h*.  Iterative proportional fitting makes the row sums,
    column sums and block sums equal *s_out*, *s_in* and *drawn*, to within
    1e-6 of the Poisson standard deviation of each strength.  Convergence is
    slow when one node takes part in every link of a block (a star), where the
    fit is a limit; after 1000 iterations a difference of 0.1 standard
    deviations is accepted.  Returns ``(x, y, b)``.
    """
    total = sum(s_out.values()) or 1
    x = {v: s / total for v, s in s_out.items()}
    y = {v: s / total for v, s in s_in.items()}
    b = dict.fromkeys((gh for gh, w in drawn.items() if w), 1.0 * total)

    def group_sums(z):
        sums: dict[int, float] = {}
        for v, g in label.items():
            sums[g] = sums.get(g, 0.0) + z[v]
        return sums

    def rescale(z, other, target, side):
        """Match one set of margins; return the largest misfit before that."""
        sums = group_sums(other)
        reach: dict[int, float] = {}
        for gh, factor in b.items():
            g = gh[side]
            reach[g] = reach.get(g, 0.0) + factor * sums[gh[1 - side]]
        misfit = 0.0
        for v, s in target.items():
            if s:
                g = label[v]
                fit = z[v] * (reach[g] - b.get((g, g), 0.0) * other[v])
                misfit = max(misfit, abs(fit - s) / math.sqrt(s))
                if fit > 0.0:
                    z[v] *= s / fit
        return misfit

    for i in range(max_iter):
        misfit = rescale(x, y, s_out, 0)
        misfit = max(misfit, rescale(y, x, s_in, 1))
        out, into = group_sums(x), group_sums(y)
        diagonal = group_sums({v: x[v] * y[v] for v in x})
        for g, h in b:
            mass = out[g] * into[h] - (diagonal[g] if g == h else 0.0)
            if mass > 0.0:
                b[g, h] = drawn[g, h] / mass
        if misfit < (1e-6 if i < 1000 else 0.1):
            break
    else:
        raise nx.ExceededMaxIterations(
            "hypergeometric_filter: the expected strengths did not converge to "
            f"the observed ones in {max_iter} iterations (largest difference "
            f"{misfit:.2g} standard deviations). This happens with large weights "
            "when nearly all links of a group have one node in common. "
            "self_loops=True needs no fit, but expects self-loops."
        )
    return x, y, b


# Hypergeometric tails are summed exactly up to this count and expected count,
# and approximated by binomial tails beyond it.
_HYPERGEOMETRIC_MAX_SUM = 10_000


def _hypergeometric_tails(k, N, K, n, mean=None):
    """Tails ``(P(X >= k), P(X <= k))`` for *n* draws from an urn of *N* balls.

    *X* counts the draws among the *K* marked balls; these arguments are
    integers of any size.  With *mean*, the marked balls have the odds that
    give *X* about that mean (Fisher's noncentral distribution).  The tails
    are sums of ratios to the probability of *k*, all positive.  SciPy's own
    function is not used: the relative error of ``scipy.stats.hypergeom.sf``
    (1.15 and 1.18) reaches 7e-4 at N = 4e12, the urn of a graph with a
    million unit edges.
    """
    lo, hi, rest = max(0, n - (N - K)), min(K, n), N - K - n
    fitted = mean is not None
    if not fitted:
        mean = n * K / N
    if not lo < mean < hi:
        return 1.0, 1.0  # X has one possible value
    if max(k, mean) > _HYPERGEOMETRIC_MAX_SUM:
        # Wise (1954), first order: P(X <= k) is about P(B(n, w) <= k) with
        # w = (mean / n) (2 K - k) / (2 K - mean).  The relative error is of
        # order k**3 / (24 K**2), and K >= k**2 for the urns of this module.
        betainc = _betainc_function()
        scale = mean / n / (1.0 - mean * (1 / (2 * K)))
        p_hi, _ = _binomial_tails(
            float(k), float(n), scale * ((2 * K - k + 1) / (2 * K)), betainc
        )
        _, p_lo = _binomial_tails(
            float(k), float(n), scale * ((2 * K - k) / (2 * K)), betainc
        )
        return p_hi, p_lo

    odds = 1.0
    if fitted:
        # The odds of a 2 x 2 table with the expected counts in its cells.
        # Divisions first: N can exceed the range of a float.
        odds = mean / (K - mean) * ((rest / n + mean / n) / (1.0 - mean / n))

    def total_ratio(step):
        total, term, i = 0.0, 1.0, 0
        while total < 1e300:
            term *= step(i)
            if term <= 1e-17 * total or term == 0.0:
                return total
            total += term
            i += 1
        return math.inf

    def up(i):  # P(k + i + 1) / P(k + i)
        j = k + i
        return (K - j) * (n - j) / ((j + 1) * (rest + j + 1)) * odds

    def down(i):  # P(k - i - 1) / P(k - i)
        j = k - i
        return j * (rest + j) / ((K - j + 1) * (n - j + 1)) / odds

    above, below = total_ratio(up), total_ratio(down)
    return 1.0 / (1.0 + below / (1.0 + above)), 1.0 / (1.0 + above / (1.0 + below))


# =====================================================================
# Covariate filter
# =====================================================================


@not_implemented_for("multigraph")
@_dispatchable(edge_attrs="weight")
def covariate_filter(
    G: nx.Graph,
    covariates: Mapping[str, Any],
    weight: str = "weight",
    family: Literal["negative_binomial", "poisson"] = "negative_binomial",
    signed: bool = False,
    missing_as_zero: bool = False,
    unit: float = 1,
    sides: str | Collection[Hashable] | None = None,
) -> nx.Graph:
    r"""Compute p-values given node strengths and known facts about node pairs.

    Two places trade a lot because both are large, and because they are close.
    This filter finds edges that are heavier than expected from the strengths of
    their endpoints *and* covariates of the pair, such as distance, a common
    language or a shared affiliation.  The weight of the
    pair (u, v) is a count with mean

    .. math::

        \mu_{uv} = \exp\Big(a_u + b_v + \sum_k \beta_k x^{(k)}_{uv}\Big),

    with a sender effect *a* and a receiver effect *b* per node (:math:`a = b`
    for undirected graphs), and the p-value is the upper tail
    :math:`P(X \geq w_{uv})`.  These are the means of a gravity model with
    fixed effects [1]_ and of a valued exponential random graph model without
    dependence between pairs [2]_.  Using them as the null of a backbone is a
    construction of this package, not a published method.

    Parameters
    ----------
    G : networkx.Graph or networkx.DiGraph
        A NetworkX graph.  The counts ``weight / unit`` are rounded to the
        nearest integer, so the method is meant for count data.
    covariates : mapping
        ``{name: values}``, where *values* covers **every pair of distinct
        nodes, with or without an edge**: that two close places do *not* trade
        is evidence too.  Each is one of

        - a function ``f(u, v)`` that returns a number;
        - a mapping ``{(u, v): number}``;
        - a pandas ``DataFrame`` whose index and columns are the nodes;
        - an ``n x n`` array in the order of ``list(G)``.  The temporal functions
          refuse one, because every step can have its own order.

        A missing or non-finite value raises an error, and so does the name of
        an edge attribute, which absent pairs do not have.  Entry (u, v) is for
        the edge from *u* to *v*; for undirected graphs both orders must agree.
        An empty mapping leaves the strengths alone.
    weight : string, optional (default="weight")
        Edge attribute key used as the weight.  All weights must be positive.
    family : {"negative_binomial", "poisson"}, optional
        Distribution of a weight around its mean.  The default,
        ``"negative_binomial"``, has variance :math:`\mu + \phi\mu^2` with one
        dispersion :math:`\phi` estimated from all pairs.  ``"poisson"`` has
        variance :math:`\mu`; it is right only if events are independent, and
        warns if the counts vary more than that.
    signed : bool, optional (default=False)
        If ``True``, run a two-tailed test: the stored p-value becomes
        two-sided and a ``"sign"`` edge attribute marks significantly strong
        (``+1``) versus significantly weak (``-1``) edges.
    missing_as_zero : bool, optional (default=False)
        If ``True``, also test every pair of distinct nodes that has no edge,
        as an observed edge of weight 0, and add the tested pairs to the result
        as edges with ``weight`` 0.  Meant for ``signed=True``; see
        :func:`marginal_likelihood_filter`.
    unit : float, optional (default=1)
        Weight of one count: the model is applied to the counts
        ``round(weight / unit)``.  The p-values depend on it; the default uses
        the weights themselves as counts.
    sides : string, collection of nodes, or None, optional (default=None)
        For an undirected graph of two kinds of nodes with edges only between
        the kinds, such as people and events: the node attribute that tells
        them apart (``"bipartite"`` by NetworkX's convention), or the nodes of
        one kind.  The null then joins only nodes of different kinds; see
        Notes.  ``None`` means that any two nodes could have an edge.

    Returns
    -------
    H : graph
        A copy of *G* (same type) with two edge attributes:
        ``"covariate_pvalue"``, and ``"covariate_expected"``, the expected
        weight.  ``H.graph["covariate_coefficients"]`` holds
        :math:`\beta_k` by name and ``H.graph["covariate_dispersion"]`` holds
        :math:`\phi` (0 for Poisson); all are 0 if *G* has no edges.  With
        ``missing_as_zero=True`` it also
        has the tested weight-0 edges.

    Raises
    ------
    NetworkXError
        If any edge has a missing, non-numeric, non-positive or non-finite
        weight.
        If *G* is directed or an edge joins two nodes of the same kind, with
        ``sides=``.
    ExceededMaxIterations
        If the fit does not reproduce the strengths.
    NetworkXNotImplemented
        If *G* is a multigraph.
    TypeError
        If *covariates* is not a mapping, or one of its values is a string.
    ValueError
        If a covariate lacks a finite value for some pair, has the wrong shape,
        differs between (u, v) and (v, u) in an undirected graph, or cannot be
        told apart from the node effects or the other covariates (a constant,
        or a sum of one term per node such as population); if *family* is
        unknown; if *unit* is not a finite number greater than 0; or if *sides*
        names an attribute with more than two values, or a node that is not in
        *G*.

    Warns
    -----
    UserWarning
        If a count ``weight / unit`` is not an integer, or if
        ``family="poisson"`` and the counts vary clearly more than Poisson
        counts (likelihood-ratio statistic of :math:`\phi` above 9.55).
    UserWarning
        If *G* is undirected, every node has a ``"bipartite"`` attribute, every
        edge joins two values of it, and *sides* is ``None``.
    RuntimeWarning
        If ``missing_as_zero=True`` would add more than one million edges.

    See Also
    --------
    hypergeometric_filter : The better choice when the only covariate is a grouping.
    marginal_likelihood_filter : The null with strengths alone.
    check_null : Compare the network with simulations of this null.

    Notes
    -----
    **When it helps.**  In simulated networks of 100 nodes in a square, whose
    ties decay with distance, 3% of the pairs had their expected weight
    multiplied by 4.  The table gives the share of the *other* edges with a
    p-value of at most 0.05, and after the slash the share of the special ones
    (8 networks per column; overdispersed counts have :math:`\phi = 0.5`;
    "blocks" is :func:`hypergeometric_filter` with the square cut into 3 x 3
    groups):

    ===============================  =========  =============  =============  =========
    mean strength                    200        200            30             6
    mean degree                      55         51             18             6
    counts                           Poisson    overdispersed  overdispersed  Poisson
    ===============================  =========  =============  =============  =========
    disparity_filter                 .07 / .32  .08 / .30      .03 / .14      .00 / .03
    marginal_likelihood_filter       .14 / .51  .16 / .48      .18 / .40      .27 / .45
    blocks                           .07 / .59  .13 / .53      .14 / .42      .20 / .40
    covariate_filter                 .03 / .61  .05 / .43      .10 / .35      .20 / .38
    covariate_filter, Poisson        .04 / .63  .11 / .55      .12 / .40      .20 / .38
    ===============================  =========  =============  =============  =========

    The gain over the strengths alone is clear in dense networks, and there is
    none in the sparse one.  The case is favorable, because the covariate that
    drives the ties is known and enters in the right form.  With the
    logarithm of the distance in its place, the first column was .03 / .55.
    The best of five other cuts gave the blocks .05 / .58 there.

    **Sparse graphs.**  P-values are over all pairs of nodes, as in
    :func:`marginal_likelihood_filter`.  They hold their level over the pairs
    (0.8% to 3.6% of all pairs at or below 0.05 in simulations with nothing to
    find, directed and undirected, with a second, irrelevant covariate), but
    in a sparse graph most of those pairs are edges: about 35% and 54% of the
    edges of networks with 150 and 300 nodes and a mean degree of 5, against
    less than 1% for :func:`disparity_filter`.  Count every pair as a test,
    ``threshold_filter(H, "covariate_pvalue", 0.05, mtc="bh", n_tests=n * (n -
    1) // 2)`` (twice that for directed graphs), which kept fewer than 1 in
    1,000 edges of any kind of these networks.  It is strict: in the first
    column of the table it kept 5% of the special edges.

    **Overdispersion.**  Real counts vary more than Poisson counts, because
    events come in bursts and because no list of covariates is complete.
    The dispersion absorbs both, and also the special ties you look for, so
    the default is cautious.  It does not change the order of the edges much,
    only where a threshold falls.  Compare the two families with
    :func:`check_null`.

    **Fit.**  The means maximize the Poisson likelihood, which is concave.
    They reproduce the strength of every node and the total
    :math:`\sum w_{uv} x^{(k)}_{uv}` of every covariate.  Estimates of this
    kind are consistent even if the counts are not Poisson, as long as the form
    of the mean is right [1]_.  The dispersion is then the maximum-likelihood
    value given these means.  Because the strengths come from the tested
    weights, a pair that holds much of its nodes' strength is tested
    conservatively.

    **Choosing covariates.**  Weights change by a factor :math:`e^{\beta}` per
    unit of a covariate; use the logarithm of a distance for a power law.  Only
    use covariates that do not depend on the weights.  There are no standard
    errors for the coefficients: ties that share a node are not independent,
    so the usual ones mislead [3]_.  Where a covariate separates linked from
    unlinked pairs perfectly, its coefficient grows without bound, and the
    reported value only shows where the fit stopped.

    **Two kinds of nodes** (``sides=``).  Without it, the model also expects
    weight between two people or two events, and only about half of what it
    should between the kinds.  The dispersion then has to explain the
    difference, and hides the heavy edges.  In 8 simulated networks of 60 and 40
    nodes with 6,000 events, 40 edges were made heavier.  With the
    Benjamini-Hochberg correction at 5% over all 2,400 pairs, 65% of them were
    found with ``sides=``, and 10% without it.  Covariates then need values only
    for two nodes of different kinds.

    **Groups.**  For known groups, prefer
    ``hypergeometric_filter(groups=...)``.  It fixes the total weight between
    every two groups, where one covariate ("same group") has a single
    coefficient for all of them.

    **No covariates.**  With ``covariates={}`` and Poisson counts, p-values
    are within 0.003 of those of :func:`hypergeometric_filter` on Les Misérables
    and the karate club.  Self-loops are ignored and get a p-value of 1.

    **Cost.**  Every pair of nodes takes part, so memory grows with
    :math:`n^2` and each step of the fit solves a dense system in the node
    effects: 5 s and 0.5 GB for 2,000 nodes and one covariate.

    References
    ----------
    .. [1] Santos Silva, J. M. C., & Tenreyro, S. (2006). The log of gravity.
       *Review of Economics and Statistics*, 88(4), 641-658.
    .. [2] Krivitsky, P. N. (2012). Exponential-family random graph models for
       valued networks. *Electronic Journal of Statistics*, 6, 1100-1128.
    .. [3] Cranmer, S. J., Leifeld, P., McClurg, S. D., & Rolfe, M. (2017).
       Navigating the range of statistical tools for inferential network
       analysis. *American Journal of Political Science*, 61(1), 237-251.

    Examples
    --------
    Twelve towns on a line trade less the farther apart they are.  Only towns
    0 and 11, at the two ends, trade more than that: 15 units.

    >>> import math
    >>> import networkx as nx
    >>> from nx_backbone import covariate_filter, marginal_likelihood_filter
    >>> G = nx.Graph()
    >>> for u in range(12):
    ...     for v in range(u + 1, 12):
    ...         trade = round(40 * math.exp(-abs(u - v) / 2))
    ...         if trade:
    ...             G.add_edge(u, v, weight=trade)
    >>> G.add_edge(0, 11, weight=15)

    Given the strengths alone, all 11 pairs of neighbors stand out, and 5
    others.  Given the distances too, only that one pair does:

    >>> ml = marginal_likelihood_filter(G)
    >>> sum(p < 0.05 for *_, p in ml.edges(data="ml_pvalue"))
    16
    >>> H = covariate_filter(G, {"distance": lambda u, v: abs(u - v)})
    >>> [(u, v) for u, v, p in H.edges(data="covariate_pvalue") if p < 0.05]
    [(0, 11)]
    >>> round(H[0][11]["covariate_expected"], 1)
    0.4
    """
    _validate_unit(unit)
    if family not in _COVARIATE_FAMILIES:
        raise ValueError(
            f"family must be one of {_COVARIATE_FAMILIES}, got {family!r}."
        )
    H = G.copy()
    _validate_weights(H, weight)
    first = _first_side(G, sides, "covariate_filter")
    if G.number_of_edges() == 0:
        # Errors do not wait for the first edge.
        tables = _covariate_tables(G, covariates, first)
        H.graph["covariate_coefficients"] = dict.fromkeys(tables, 0.0)
        H.graph["covariate_dispersion"] = 0.0
        if missing_as_zero:
            name, key = "covariate_filter", "covariate_pvalue"
            extra = {"covariate_expected": 0.0}
            _add_certain_edges(G, H, weight, name, key, signed, extra, first=first)
        return H
    _warn_non_integer_counts(
        G,
        weight,
        unit,
        "covariate_filter",
        "they are rounded to the nearest integer, and a count below 0.5 "
        "becomes 0 (upper-tail p-value 1).",
    )
    means, coefficients, phi, gain = _covariate_model(
        G, covariates, weight, unit, family, first
    )
    if family == "poisson" and gain > _OVERDISPERSION_GAIN:
        warnings.warn(
            "covariate_filter: the counts vary more than Poisson counts with the "
            f"fitted means (variance about mu + {phi:.2g} * mu**2), so p-values "
            "are too small unless strong ties are the cause. Use "
            "family='negative_binomial'.",
            UserWarning,
            stacklevel=_external_stacklevel(),
        )
    if family == "poisson":
        phi = 0.0
    H.graph["covariate_coefficients"] = coefficients
    H.graph["covariate_dispersion"] = phi
    index = {v: i for i, v in enumerate(G)}

    def tails(u, v, count):
        mean = float(means[index[u], index[v]])
        return (*count_tails(count, mean, phi), {"covariate_expected": mean * unit})

    for u, v, data in H.edges(data=True):
        # Self-loops have mean 0 and are not tested: equal tails of 1.
        p_hi, p_lo, extra = tails(u, v, round(_as_count(data[weight], unit)))
        data.update(extra)
        if signed:
            data["covariate_pvalue"], data["sign"] = _combine_tails(p_hi, p_lo)
        else:
            data["covariate_pvalue"] = p_hi

    if missing_as_zero:
        _add_zero_edges(
            H,
            _absent_dyads(G, "covariate_filter", first),
            weight,
            lambda u, v: tails(u, v, 0),
            "covariate_pvalue",
            signed,
        )
    return H


_COVARIATE_FAMILIES = ("negative_binomial", "poisson")
# Twice the log-likelihood gained by a free dispersion above which the Poisson
# family warns: 0.1% of Poisson networks exceed it if the means are known.
_OVERDISPERSION_GAIN = 9.55


def _covariate_tables(G, covariates, first=None):
    """``{name: n x n array}`` in the node order of *G*, checked for every pair.

    With *first*, the nodes of one kind, only for pairs of different kinds.
    """
    if not isinstance(covariates, Mapping):
        raise TypeError(
            "covariates must be a mapping from a name to the values of all pairs, "
            f"got {type(covariates).__name__}."
        )
    return {name: pair_values(G, name, x, first) for name, x in covariates.items()}


def _covariate_model(G, covariates, weight, unit, family, first=None):
    """``(means, coefficients, dispersion, gain)`` of the null of *G*, in counts.

    With *first*, the nodes of one kind, every edge is taken to go from this kind
    to the other.  The means of two nodes of the same kind are then 0.
    """
    import numpy as np

    tables = _covariate_tables(G, covariates, first)
    index = {v: i for i, v in enumerate(G)}
    counts = np.zeros((len(index), len(index)))
    directed = G.is_directed()
    for u, v, d in G.edges(data=True):
        if u != v:
            i, j = index[u], index[v]
            if first is not None and u not in first:
                i, j = j, i
            counts[i, j] = round(_as_count(d[weight], unit))
            if not directed and first is None:
                counts[j, i] = counts[i, j]
    means, coefficients = fit_means(counts, tables, directed or first is not None)
    if first is not None:
        counts, means = counts + counts.T, means + means.T
    i, j = _node_pairs(len(index), directed)
    phi, gain = fit_dispersion(counts[i, j], means[i, j])
    return means, coefficients, phi, gain


def _node_pairs(n, directed):
    """Index arrays of the ordered or unordered pairs of distinct nodes."""
    import numpy as np

    return np.nonzero(~np.eye(n, dtype=bool)) if directed else np.triu_indices(n, 1)


def _covariate_null(
    G,
    rng,
    covariates,
    weight="weight",
    unit=1,
    family="negative_binomial",
    sides=None,
):
    """Yield networks from the null of :func:`covariate_filter`.

    Independent negative binomial (gamma-mixed Poisson) counts, one per pair.
    The expected strengths and covariate totals are the observed ones.
    """
    _validate_unit(unit)
    _validate_weights(G, weight)
    first = _first_side(G, sides, "check_null")
    means, _, phi, _ = _covariate_model(G, covariates, weight, unit, family, first)
    nodes = list(G)
    i, j = _node_pairs(len(nodes), G.is_directed())
    mean = means[i, j]
    while True:
        rate = mean
        if family == "negative_binomial" and phi:
            rate = mean * rng.gamma(1.0 / phi, phi, size=len(mean))
        counts = rng.poisson(rate)
        linked = counts.nonzero()[0]
        ends = (i[linked].tolist(), j[linked].tolist(), counts[linked].tolist())
        edges = ((nodes[a], nodes[b], c) for a, b, c in zip(*ends, strict=True))
        yield _simulated_graph(G, edges, weight, unit)


# =====================================================================
# 4. ECM filter -- Gemmetto et al. (2017)
# =====================================================================


@not_implemented_for("multigraph")
@_dispatchable(edge_attrs="weight")
def ecm_filter(
    G: nx.Graph,
    weight: str = "weight",
    max_iter: int = 1000,
    tol: float = 1e-6,
    signed: bool = False,
    missing_as_zero: bool = False,
    unit: float = 1,
    nonconvergence: Literal["raise", "warn"] = "raise",
    sides: str | Collection[Hashable] | None = None,
) -> nx.Graph:
    r"""Compute ECM (Enhanced Configuration Model) p-values.

    The ECM [1]_ is the maximum-entropy ensemble of integer-weighted graphs
    whose expected degree *and* strength sequences equal the observed ones.
    Each node gets two Lagrange multipliers, :math:`x_i > 0` and
    :math:`0 < y_i < 1`.  The probability that *i* and *j* are linked and
    the distribution of the weight of an existing link are

    .. math::

        p_{ij} = \frac{x_i x_j y_i y_j}{1 - y_i y_j + x_i x_j y_i y_j},
        \qquad
        P(w_{ij} \geq w) = p_{ij} (y_i y_j)^{w - 1}, \; w \geq 1,

    and the p-value of an observed link is :math:`P(w_{ij} \geq w)`.  The
    multipliers are found by maximizing the likelihood (damped Newton with
    the analytic gradient and Hessian), which is equivalent to solving
    :math:`\sum_j p_{ij} = k_i` and :math:`\sum_j \langle w_{ij}\rangle = s_i`.

    For directed graphs, each node has separate out- and in-multipliers that
    reproduce its out- and in-degree and strength.

    Parameters
    ----------
    G : networkx.Graph or networkx.DiGraph
        A NetworkX graph.  The counts ``weight / unit`` are rounded to the
        nearest integer (at least 1), so the method is meant for count data.
    weight : string, optional (default="weight")
        Edge attribute key used as the weight.  All weights must be positive.
    max_iter : int, optional (default=1000)
        Maximum number of solver iterations.
    tol : float, optional (default=1e-6)
        Tolerance on the largest relative error of the reproduced degrees and
        strengths.  What happens if it is not met is set by
        *nonconvergence*.
    signed : bool, optional (default=False)
        If ``True``, run a two-tailed test: the stored p-value becomes
        two-sided and a ``"sign"`` edge attribute marks significantly strong
        (``+1``) versus significantly weak (``-1``) edges.  The lower tail is
        :math:`P(w_{ij} \leq w) = 1 - p_{ij} (y_i y_j)^w`, using the same
        fitted multipliers.
    missing_as_zero : bool, optional (default=False)
        If ``True``, also test every pair of distinct nodes that has no edge,
        as an observed edge of weight 0, and add the tested pairs to the
        result as edges with ``weight`` 0.  This mirrors
        ``missing_as_zero=TRUE`` in the R backbone package (version 3.0),
        which has no ECM model.  Meant for ``signed=True``; see Notes.
    unit : float, optional (default=1)
        Weight of one count: the model is applied to the counts
        ``max(round(weight / unit), 1)``.  The p-values depend on it (see
        Notes); the default uses the weights themselves as counts.
    nonconvergence : {"raise", "warn"}, optional (default="raise")
        What to do if the solver does not reproduce the degrees and
        strengths to within *tol*: ``"raise"`` raises
        :class:`~networkx.ExceededMaxIterations`; ``"warn"`` returns the
        p-values of the last iterate with a :class:`RuntimeWarning`.  Those
        p-values can be far from the model's (see Notes).
    sides : string, collection of nodes, or None, optional (default=None)
        For an undirected graph of two kinds of nodes with edges only between
        the kinds, such as people and events: the node attribute that tells
        them apart (``"bipartite"`` by NetworkX's convention), or the nodes of
        one kind.  The null then joins only nodes of different kinds; see
        Notes.  ``None`` means that any two nodes could have an edge.

    Returns
    -------
    H : graph
        A copy of *G* (same type) with ``"ecm_pvalue"`` edge attribute (and
        ``"sign"`` when ``signed=True``).  With ``missing_as_zero=True`` it
        also has the tested weight-0 edges.

    Raises
    ------
    NetworkXError
        If any edge has a missing, non-numeric, non-positive or non-finite
        weight.
        If *G* is directed or an edge joins two nodes of the same kind, with
        ``sides=``.
    NetworkXNotImplemented
        If *G* is a multigraph.
    ExceededMaxIterations
        If the solver does not reproduce the degree and strength sequences
        to within *tol* and ``nonconvergence="raise"`` (the default).  The
        message names a node whose degree or strength is furthest off.
    ValueError
        If *unit* is not a finite number greater than 0, *nonconvergence* is
        not ``"raise"`` or ``"warn"``, *max_iter* is below 1, *tol* is
        negative, or *sides* names an attribute with more than two values or a
        node that is not in *G*.

    Warns
    -----
    UserWarning
        If a count ``weight / unit`` is not an integer, so that rounding
        changes it.  A count below 1.5 becomes 1, since every existing link
        has weight at least 1 in the ECM.
    UserWarning
        If *G* is undirected, every node has a ``"bipartite"`` attribute, every
        edge joins two values of it, and *sides* is ``None``.
    RuntimeWarning
        If the solver does not reproduce the degree and strength sequences to
        within *tol* and ``nonconvergence="warn"``, or if
        ``missing_as_zero=True`` would add more than one million edges.

    See Also
    --------
    marginal_likelihood_filter : Binomial null that fixes only strengths.
    disparity_filter : Tests weights given the links; preferable for sparse graphs.

    Notes
    -----
    **Sparse graphs.**  The p-value is a probability over all node pairs, and
    it is never above :math:`p_{ij}`, the probability that the pair has a link
    at all.  In a sparse graph most existing edges therefore have a small
    p-value whatever their weight, and ``ecm_pvalue < 0.05`` keeps mostly
    noise.  To correct for it, count every pair as a test:
    ``threshold_filter(H, "ecm_pvalue", 0.05, mtc="bh", n_tests=n * (n - 1) //
    2)`` for *n* nodes (``n * (n - 1)`` for a directed graph).  The noise is
    then gone, but so is most of the power.  Simulated ECM graphs (10 per row,
    heterogeneous nodes), first with nothing to find, then with the weights of
    5% of the edges multiplied by 10:

    =====  ===========  ===========  ====================  =================
    nodes  mean degree  noise kept   same, ``n_tests=``    heavy edges found
                                                           with ``n_tests=``
    =====  ===========  ===========  ====================  =================
    150    3            76%          0%                    0%
    150    8            54%          0%                    0%
    300    4            90%          0%                    0%
    150    30           19%          0%                    18%
    =====  ===========  ===========  ====================  =================

    :func:`disparity_filter`, which tests how a node's strength is divided
    among the links it has, kept 5% of the noise edges in every row at 0.05
    and found 64% to 84% of the heavy ones.  Prefer it when the question is
    which existing links are heavy.

    **Two kinds of nodes** (``sides=``).  Without it, the model also links two
    people or two events, which never happens in the data, and expects only about
    half of the weight that it should between the kinds.  With it, :math:`p_{ij}`
    is 0 for two nodes of the same kind.  In 8 simulated networks of 60 and 40
    nodes with 800 events and nothing to find, 14% of the edges had a p-value
    below 0.05 without ``sides=``, and 6% with it.  For the correction, pass
    ``n_tests=`` the number of nodes of one kind times that of the other.

    Self-loops are ignored when fitting the null model and get a p-value
    of 1; with ``signed=True`` both of their tails are 1, a tie, so their
    ``sign`` is -1 (see :func:`lans_filter` for the tie rule).

    **Count unit.**  [1]_ assumes integer weights.  The counts are
    ``max(round(weight / unit), 1)``, so p-values change with the unit the
    weights are recorded in: on Les Misérables, ``unit=0.1`` keeps 89 edges
    at ``ecm_pvalue < 0.05`` instead of 72.  Choose the weight of one
    observed event.  With ``unit=u`` the result for weights ``u * n``
    equals the result for integer weights *n*.

    Nodes with the same degree and strength (for directed graphs, the same
    out- and in-degree and strength) have the same multipliers, so the
    likelihood is maximized over these :math:`C` classes rather than over
    the :math:`n` nodes.  This is exact, and :math:`C` is usually much
    smaller than :math:`n` (520 classes for a 2,000-node Barabási-Albert
    graph with weights 1-20, 1,695 for 20,000 nodes; directed graphs have
    more classes).  A node whose links all have weight 1 gets
    :math:`y_i = 0`, the maximum-likelihood value.

    The fit uses damped Newton steps.  Each costs :math:`O(C^2)` time, with
    pair sums computed in fixed-size chunks so that their memory does not
    grow with :math:`C`.  The step is a dense solve, :math:`O(C^3)` time and
    :math:`O(C^2)` memory, for up to 4,000 parameters (2 per class, 4 for
    directed graphs), and conjugate gradients with Hessian-vector products,
    :math:`O(C^2)` time each, above that.

    Only pairs of distinct nodes are linked, so a node's own product
    :math:`y_i y_j` (out- and in-multiplier of the same node) may exceed 1;
    it does for a hub whose out- and in-links are both heavy.

    **Pairs the degrees fix.**  Some degree sequences allow only graphs in
    which certain pairs are never linked (the two ends of a path on four
    nodes) or always linked (a node linked to every other node).  The
    maximum-likelihood multipliers are then infinite, and the fit is their
    limit: :math:`p_{ij} = 0` or :math:`1` for those pairs, so an edge on an
    always-linked pair has p-value :math:`(y_i y_j)^{w - 1}`.  If the fit does
    not converge, the pairs that no graph with the observed degrees links
    are found from the observed graph (when there are at most about four
    million class pairs) and the fit is repeated without them.

    **Non-convergence.**  If the fit still does not reproduce the degrees
    and strengths to within *tol*, ``ecm_filter`` raises
    :class:`~networkx.ExceededMaxIterations` by default, with a message that
    names a node whose margin is furthest off.  ``nonconvergence="warn"``
    returns the p-values of the last iterate with a :class:`RuntimeWarning`
    instead; they can be far from the ECM's, in either direction.

    **Absent pairs** (``missing_as_zero=True``).  The multipliers are fitted
    to the degrees and strengths of the existing edges only, so the null
    model of every existing edge is unchanged.  The ECM gives a weight of 0
    probability :math:`1 - p_{ij}`, so an absent pair has upper tail
    :math:`P(w_{ij} \geq 0) = 1` and lower tail
    :math:`P(w_{ij} \leq 0) = 1 - p_{ij}`.  A pair with a node of degree 0
    (for a directed pair ``(i, j)``, out-degree of *i* or in-degree of *j*)
    has :math:`p_{ij} = 0` and p-value 1.  The R backbone package has no ECM
    model to compare against; this is the ECM evaluated at a weight of 0.

    The p-values agree with netbone's ``ecm`` to about ``1e-5``, the
    tolerance of the two solvers (``tests/test_reference_implementations.py``).

    References
    ----------
    .. [1] Gemmetto, V., Cardillo, A., & Garlaschelli, D. (2017).
       Irreducible network backbones: unbiased graph filtering via
       maximum entropy. arXiv:1706.00230.

    Examples
    --------
    >>> import networkx as nx
    >>> from nx_backbone import ecm_filter, threshold_filter
    >>> G = nx.les_miserables_graph()
    >>> H = ecm_filter(G)
    >>> backbone = threshold_filter(H, "ecm_pvalue", 0.05, mode="below")
    >>> backbone.number_of_edges() < H.number_of_edges()
    True
    """
    _validate_unit(unit)
    if nonconvergence not in ("raise", "warn"):
        raise ValueError(
            f"nonconvergence must be 'raise' or 'warn'; got {nonconvergence!r}."
        )
    check_solver(max_iter, tol)
    H = G.copy()
    _validate_weights(H, weight)
    first = _first_side(G, sides, "ecm_filter")

    if G.number_of_edges() == 0:
        if missing_as_zero:
            name, key = "ecm_filter", "ecm_pvalue"
            _add_certain_edges(G, H, weight, name, key, signed, first=first)
        return H

    _warn_non_integer_counts(
        G,
        weight,
        unit,
        "ecm_filter",
        "they are rounded to the nearest integer, and a count below 1.5 becomes 1.",
    )
    dyads = _absent_dyads(G, "ecm_filter", first) if missing_as_zero else []
    if G.number_of_edges() == nx.number_of_selfloops(G):
        # Nothing to fit: self-loops are not tested, and no pair is linked.
        for _, _, data in H.edges(data=True):
            if signed:
                data["ecm_pvalue"], data["sign"] = _combine_tails(1.0, 1.0)
            else:
                data["ecm_pvalue"] = 1.0
        _add_zero_edges(
            H, dyads, weight, lambda u, v: (1.0, 1.0, {}), "ecm_pvalue", signed
        )
        return H
    idx = {v: i for i, v in enumerate(G)}
    a_out, b_out, a_in, b_in, act_out, act_in, never = _ecm_multipliers(
        G, weight, unit, max_iter, tol, nonconvergence, first
    )

    def pair(u, v):
        """Positions of the two nodes, the one of the first kind before the other."""
        return (
            (idx[v], idx[u])
            if first is not None and u not in first
            else (idx[u], idx[v])
        )

    def tails(i, j, w):
        # x_i x_j y_i y_j = exp(-(a_i + a_j)); y_i y_j = exp(-(b_i + b_j)).
        # Work in log space: x can be huge when y is tiny.
        log_xxyy = -float(a_out[i] + a_in[j])
        log_yy = -float(b_out[i] + b_in[j])
        log_one_minus_yy = math.log(-math.expm1(log_yy))
        hi = max(log_xxyy, log_one_minus_yy)
        log_denom = hi + math.log(
            math.exp(log_xxyy - hi) + math.exp(log_one_minus_yy - hi)
        )
        log_p_link = log_xxyy - log_denom  # log p_ij = log P(w_ij >= 1)
        # y is 0 (b and log_yy infinite) for nodes whose links all have
        # weight 1, so (y_i y_j)^e is only formed for positive exponents e.
        if w == 0:
            p_hi = 1.0
        else:
            # Upper tail P(w_ij >= w) = p_ij (y_i y_j)^(w - 1) for w >= 1.
            log_p_hi = log_p_link + ((w - 1) * log_yy if w > 1 else 0.0)
            p_hi = float(min(max(math.exp(log_p_hi), 0.0), 1.0))
        # Lower tail P(w_ij <= w) = 1 - P(w_ij >= w + 1) = 1 - p_ij (y_i y_j)^w.
        log_p_next = log_p_link + (w * log_yy if w > 0 else 0.0)
        p_lo = -math.expm1(min(log_p_next, 0.0))
        return p_hi, p_lo

    for u, v, data in H.edges(data=True):
        if u == v:  # self-loops are not tested: equal tails of 1
            if signed:
                data["ecm_pvalue"], data["sign"] = _combine_tails(1.0, 1.0)
            else:
                data["ecm_pvalue"] = 1.0
            continue
        count = max(round(_as_count(data[weight], unit)), 1)
        i, j = pair(u, v)
        p_hi, p_lo = tails(i, j, count)
        if signed:
            data["ecm_pvalue"], data["sign"] = _combine_tails(p_hi, p_lo)
        else:
            data["ecm_pvalue"] = p_hi

    def zero_tails(u, v):
        i, j = pair(u, v)
        if not (act_out[i] and act_in[j]) or never(i, j):
            return 1.0, 1.0, {}  # p_ij = 0: the pair is never linked
        return (*tails(i, j, 0), {})

    _add_zero_edges(H, dyads, weight, zero_tails, "ecm_pvalue", signed)
    return H


def _ecm_multipliers(G, weight, unit, max_iter, tol, nonconvergence, first=None):
    """Fitted ECM of *G*: the first seven values of :func:`_fit_ecm`.

    With *first*, the nodes of one kind, every edge is taken to go from this kind
    to the other, so that two nodes of the same kind are never linked.

    Raises or warns, as *nonconvergence* says, if the fit misses *tol*.
    """
    import numpy as np

    nodes = list(G)
    n = len(nodes)
    idx = {v: i for i, v in enumerate(nodes)}
    k_out = np.zeros(n)
    k_in = np.zeros(n)
    s_out = np.zeros(n)
    s_in = np.zeros(n)
    links = []
    for u, v, d in G.edges(data=True):
        if u == v:
            continue
        w = max(round(_as_count(d[weight], unit)), 1)
        i, j = idx[u], idx[v]
        if first is not None and u not in first:
            i, j = j, i
        links.append((i, j))
        k_out[i] += 1
        s_out[i] += w
        k_in[j] += 1
        s_in[j] += w
    directed = G.is_directed() or first is not None
    if not directed:
        k_out = k_in = k_out + k_in
        s_out = s_in = s_out + s_in

    total = float(s_out.sum())
    check_finite([total * total], "ecm_filter", weight)  # the fit multiplies strengths
    a_out, b_out, a_in, b_in, act_out, act_in, never, worst, stalled, err = _fit_ecm(
        k_out, s_out, k_in, s_in, directed, max_iter, tol, links
    )
    if not err <= tol:
        margin, members = worst
        side = ("out-", "in-")[margin // 2] if G.is_directed() else ""
        where = (
            f"the {side}{('degree', 'strength')[margin % 2]} of node "
            f"{nodes[members[0]]!r}"
        )
        if len(members) > 1:
            where += (
                f" (and of {len(members) - 1} other nodes with the same "
                f"degrees and strengths)"
            )
        message = (
            f"ecm_filter: the ECM solver did not converge: the largest "
            f"relative error of the fitted degrees and strengths is "
            f"{err:.2e} > tol={tol:g}, in {where}."
        )
        if stalled:
            message += (
                " The line search found no further improvement, so a larger "
                "max_iter would not help."
            )
        if nonconvergence == "raise":
            advice = (
                "Try a coarser unit= (smaller counts)"
                if stalled
                else f"Try a larger max_iter (now {max_iter}) or tol"
            )
            raise nx.ExceededMaxIterations(
                f"{message} Its p-values would be inaccurate. {advice}, or pass "
                f"nonconvergence='warn' to return them with a warning."
            )
        warnings.warn(
            f"{message} The p-values may be inaccurate.",
            RuntimeWarning,
            stacklevel=_external_stacklevel(),
        )
    return a_out, b_out, a_in, b_in, act_out, act_in, never


def _ecm_null(G, rng, weight="weight", unit=1, max_iter=1000, tol=1e-6, sides=None):
    """Yield networks from the null of :func:`ecm_filter`.

    Every pair of distinct nodes is linked with its fitted probability, and a
    link's weight is geometric.  The expected degrees and strengths are the
    observed ones.
    """
    import numpy as np

    _validate_unit(unit)
    _validate_weights(G, weight)
    first = _first_side(G, sides, "check_null")
    if G.number_of_edges() == nx.number_of_selfloops(G):
        while True:
            yield _simulated_graph(G, (), weight, unit)
    a_out, b_out, a_in, b_in, act_out, act_in, never = _ecm_multipliers(
        G, weight, unit, max_iter, tol, "raise", first
    )
    nodes = list(G)
    n = len(nodes)
    i, j = _node_pairs(n, G.is_directed() or first is not None)
    active = act_out[i] & act_in[j]
    i, j = i[active], j[active]
    log_xxyy = -(a_out[i] + a_in[j])
    no_more = -np.expm1(-(b_out[i] + b_in[j]))  # 1 - y_i y_j
    p_link = np.exp(log_xxyy - np.logaddexp(log_xxyy, np.log(no_more)))
    while True:
        linked = np.flatnonzero(rng.random(len(i)) < p_link)
        counts = rng.geometric(no_more[linked])
        ends = zip(i[linked].tolist(), j[linked].tolist(), counts.tolist(), strict=True)
        edges = ((nodes[a], nodes[b], c) for a, b, c in ends if not never(a, b))
        yield _simulated_graph(G, edges, weight, unit)


# Largest number of class parameters for which Newton steps use a dense
# Hessian solve; larger problems use Newton-CG with Hessian-vector products.
_ECM_NEWTON_MAX_PARAMS = 4000
# Number of class pairs evaluated at once; bounds the solver's working memory.
_ECM_CHUNK = 1 << 19
# Newton-CG keeps the per-pair curvature between Hessian-vector products when
# there are at most this many class pairs.
_ECM_CACHE_PAIRS = 1 << 22
# Pairs that the degrees never allow to be linked are looked for before the
# fit for up to this many class pairs, and after a fit that does not converge
# for up to _ECM_FORCED_MAX_PAIRS.
_ECM_FORCED_EAGER_PAIRS = 1 << 16
_ECM_FORCED_MAX_PAIRS = 1 << 22


def _ecm_never_linked(link_rows, link_cols, mo, mi, excluded):
    """Class pairs that no graph with the observed degrees links.

    ``mo`` and ``mi`` are the sizes of the out- (row) and in- (column)
    classes, ``excluded = (row, col, count)`` the node pairs that are not
    pairs (self-pairs), and ``link_rows``, ``link_cols`` the classes of the
    ends of each observed link (both orientations for undirected graphs).

    Link probabilities ``p_ij`` in ``[0, 1]`` with the observed degrees as
    their sums form a polytope, the convex hull of the graphs with those
    degrees.  By symmetry between nodes with equal degrees, its class-pair
    totals ``P_cd`` form a transportation polytope with capacities
    ``W_cd``, the number of node pairs, and the observed graph is one point
    of it.  ``P_cd`` can move away from 0 only along a cycle of the residual
    graph (arcs ``c -> d`` where ``P_cd < W_cd`` and ``d -> c`` where
    ``P_cd > 0``), so an unlinked pair is never linked exactly when its two
    classes are in different strongly connected components.  For undirected
    graphs the same holds for the symmetric (bipartite double cover)
    problem.  Returns a boolean ``(rows, cols)`` matrix.
    """
    import numpy as np
    from scipy.sparse import coo_array
    from scipy.sparse.csgraph import connected_components

    n_rows, n_cols = len(mo), len(mi)
    W = mo[:, None] * mi[None, :]
    np.subtract.at(W, (excluded[0], excluded[1]), excluded[2])
    P = np.zeros((n_rows, n_cols))
    np.add.at(P, (link_rows, link_cols), 1.0)
    fwd_r, fwd_c = np.nonzero((W > 0) & (P < W))
    back_r, back_c = np.nonzero(P > 0)
    arcs = coo_array(
        (
            np.ones(len(fwd_r) + len(back_r)),
            (
                np.concatenate([fwd_r, n_rows + back_c]),
                np.concatenate([n_rows + fwd_c, back_r]),
            ),
        ),
        shape=(n_rows + n_cols, n_rows + n_cols),
    )
    _, label = connected_components(arcs, directed=True, connection="strong")
    split = label[:n_rows, None] != label[None, n_rows:]
    return (W > 0) & (P == 0) & split


def _fit_ecm(k_out, s_out, k_in, s_in, directed, max_iter, tol, links=()):
    """Maximum-likelihood ECM multipliers.

    Works with ``x * y = exp(-a)`` and ``y = exp(-b)``.  Parameterizing by
    ``x * y`` keeps the problem well conditioned for nodes whose links all
    have weight 1: their ``y`` is exactly 0 (``b = inf``) at the optimum,
    with ``x * y`` finite.

    The likelihood is strictly convex up to the directed gauge, so nodes
    that the constraints cannot tell apart share their multipliers at the
    optimum: nodes with the same degree and strength (undirected), or the
    same out- and in-degree and strength (directed).  The fit runs over
    these classes, which is exact.  For directed graphs it is warm-started
    from the cheaper fit over separate out- and in-classes, which is exact
    except for the excluded self-pairs.

    Nodes with zero degree are left out of the fit.

    Some degree sequences allow only graphs in which certain pairs are never
    linked (for example, the two ends of a path on four nodes).  The
    maximum-likelihood multipliers are then infinite, and the fit converges
    to the limit, the ECM over the other pairs.  Given *links* (the
    ``(i, j)`` node indices of the observed links, each undirected link
    once), such pairs are found with :func:`_ecm_never_linked` and left out:
    before the fit for up to :data:`_ECM_FORCED_EAGER_PAIRS` class pairs,
    otherwise only if the fit does not converge, for up to
    :data:`_ECM_FORCED_MAX_PAIRS`.

    Returns ``(a_out, b_out, a_in, b_in, active_out, active_in, never,
    worst, stalled, max_relative_error)`` with one entry per node in the first six.
    ``never(i, j)`` tells whether the pair ``(i, j)`` was found never to be
    linked (``p_ij = 0``).
    ``worst = (margin, nodes)`` locates the largest relative error: *margin*
    is 0-3 for out-degree, out-strength, in-degree and in-strength (the
    same margins twice for undirected graphs), and *nodes* are the indices
    of the nodes of that class.  *stalled* tells whether the line search
    stopped the fit before *max_iter*.
    """
    import numpy as np

    n = len(k_out)
    act_out = k_out > 0
    act_in = k_in > 0

    def unique_rows(*columns):
        keys, inverse, counts = np.unique(
            np.stack(columns, axis=1),
            axis=0,
            return_inverse=True,
            return_counts=True,
        )
        return keys, inverse.reshape(-1), counts.astype(float)

    def self_pairs(row, col, counts, n_rows, n_cols):
        # Aggregate (row, col, count) triples; result sorted by row.
        flat, inverse = np.unique(row * n_cols + col, return_inverse=True)
        total = np.bincount(inverse.reshape(-1), weights=counts, minlength=len(flat))
        r, c = np.divmod(flat, n_cols)
        return r, c, total

    if not directed:
        keys, node_class, mult = unique_rows(k_out, s_out)
        rows = np.flatnonzero(keys[:, 0] > 0)
        pos = np.full(len(keys), -1)
        pos[rows] = np.arange(len(rows))
        k, s, m = keys[rows, 0], keys[rows, 1], mult[rows]
        diag = np.arange(len(rows))
        cols = rows
        out_side = in_side = (k, s, m)
        selfp = (diag, diag, m)
        out_pos = in_pos = pos[node_class]

        def warm_start():
            return None

    else:
        keys, node_class, mult = unique_rows(k_out, s_out, k_in, s_in)
        rows = np.flatnonzero(keys[:, 0] > 0)
        cols = np.flatnonzero(keys[:, 2] > 0)
        row_pos = np.full(len(keys), -1)
        row_pos[rows] = np.arange(len(rows))
        col_pos = np.full(len(keys), -1)
        col_pos[cols] = np.arange(len(cols))
        both = np.flatnonzero((row_pos >= 0) & (col_pos >= 0))
        out_side = (keys[rows, 0], keys[rows, 1], mult[rows])
        in_side = (keys[cols, 2], keys[cols, 3], mult[cols])
        selfp = (row_pos[both], col_pos[both], mult[both])
        out_pos = row_pos[node_class]
        in_pos = col_pos[node_class]

        def warm_start():
            # Classes of (k_out, s_out) and of (k_in, s_in) alone.
            okeys, ocls, _ = unique_rows(*out_side[:2])
            ikeys, icls, _ = unique_rows(*in_side[:2])
            if len(okeys) == len(rows) and len(ikeys) == len(cols):
                return None
            coarse = _ecm_newton(
                (okeys[:, 0], okeys[:, 1], np.bincount(ocls, weights=out_side[2])),
                (ikeys[:, 0], ikeys[:, 1], np.bincount(icls, weights=in_side[2])),
                self_pairs(
                    ocls[selfp[0]], icls[selfp[1]], selfp[2], len(okeys), len(ikeys)
                ),
                True,
                None,
                max_iter,
                tol,
            )
            return (
                coarse[0][ocls],
                coarse[1][ocls],
                coarse[2][icls],
                coarse[3][icls],
            )

    # Pairs that no graph with the observed degrees links have infinite
    # multipliers; the fit leaves them out.  They are looked for up front
    # when that is cheap, and otherwise only if the fit does not converge.
    n_rows, n_cols = len(out_side[0]), len(in_side[0])
    n_pairs = n_rows * n_cols if len(links) else _ECM_FORCED_MAX_PAIRS + 1

    def never_linked():
        src, dst = np.asarray(links, dtype=np.intp).T
        if not directed:
            src, dst = np.concatenate([src, dst]), np.concatenate([dst, src])
        found = _ecm_never_linked(
            out_pos[src], in_pos[dst], out_side[2], in_side[2], selfp
        )
        return found if found.any() else None

    def fit_without(never_cls):
        # Exclude every node pair of those class pairs.  Each class pair
        # appears once, sorted by row, as _ecm_newton requires.
        r, c = np.nonzero(never_cls)
        never_key = r * n_cols + c
        self_key = selfp[0] * n_cols + selfp[1]
        keep = ~np.isin(self_key, never_key)
        flat = np.concatenate([self_key[keep], never_key])
        counts = np.concatenate([selfp[2][keep], out_side[2][r] * in_side[2][c]])
        order = np.argsort(flat)
        excluded = (*np.divmod(flat[order], n_cols), counts[order])
        return _ecm_newton(out_side, in_side, excluded, directed, None, max_iter, tol)

    eager = n_pairs <= _ECM_FORCED_EAGER_PAIRS
    never_cls = never_linked() if eager else None
    if never_cls is not None:
        fit = fit_without(never_cls)
    else:
        fit = _ecm_newton(
            out_side, in_side, selfp, directed, warm_start(), max_iter, tol
        )
        if fit[4] > tol and not eager and n_pairs <= _ECM_FORCED_MAX_PAIRS:
            never_cls = never_linked()
            if never_cls is not None:
                refit = fit_without(never_cls)
                if refit[4] < fit[4]:
                    fit = refit
                else:
                    never_cls = None
    a_o, b_o, a_i, b_i, err, (margin, cls), stalled = fit
    key = (rows if margin < 2 else cols)[cls]
    worst = (margin, np.flatnonzero(node_class == key))

    def per_node(values, pos, default):
        out = np.full(n, default)
        out[pos >= 0] = values[pos[pos >= 0]]
        return out

    def never(i, j):
        if never_cls is None or out_pos[i] < 0 or in_pos[j] < 0:
            return False
        return bool(never_cls[out_pos[i], in_pos[j]])

    return (
        per_node(a_o, out_pos, 0.0),
        per_node(b_o, out_pos, 1.0),
        per_node(a_i, in_pos, 0.0),
        per_node(b_i, in_pos, 1.0),
        act_out,
        act_in,
        never,
        worst,
        stalled,
        err,
    )


def _ecm_newton(out_side, in_side, self_pairs, directed, theta0, max_iter, tol):
    """Damped Newton fit of the class-reduced ECM likelihood.

    ``out_side = (k, s, m)`` holds the out-degree, out-strength and number of
    nodes of each out-class (row), and ``in_side`` the same for the
    in-classes (columns).  Class pair ``(c, d)`` stands for
    ``m_out[c] * m_in[d]`` ordered node pairs, less the self-pairs: the
    ``self_pairs = (row, col, count)`` triples, sorted by row, count the
    nodes in out-class ``row`` and in-class ``col``.  For undirected graphs
    the two sides are the same classes and share their multipliers, and
    every unordered pair is counted twice.

    Pair sums are computed in chunks of about :data:`_ECM_CHUNK` class pairs.
    Newton steps are solved densely for up to
    :data:`_ECM_NEWTON_MAX_PARAMS` parameters and by block-Jacobi-preconditioned
    conjugate gradients (Hessian-vector products) above.

    Returns ``(a_out, b_out, a_in, b_in, max_relative_error, worst,
    stalled)``: the multipliers per class, ``worst = (margin, class)`` for the
    largest relative error, with *margin* 0-3 for out-degree, out-strength,
    in-degree and in-strength, and whether the line search found no
    acceptable step.
    """
    import numpy as np
    from scipy.linalg import LinAlgWarning, solve

    ko, so, mo = out_side
    ki, si, mi = in_side
    self_row, self_col, self_counts = self_pairs
    n_out, n_in = len(ko), len(ki)

    step_rows = max(1, _ECM_CHUNK // max(n_in, 1))
    chunks = []
    for r0 in range(0, n_out, step_rows):
        r1 = min(r0 + step_rows, n_out)
        lo, hi = np.searchsorted(self_row, [r0, r1])
        chunks.append((r0, r1, lo, hi))

    def pair_counts(r0, r1, lo, hi):
        W = mo[r0:r1, None] * mi[None, :]
        W[self_row[lo:hi] - r0, self_col[lo:hi]] -= self_counts[lo:hi]
        return W

    # Class pairs that stand for no node pair at all: the self-pair of a
    # class with a single node.  Their y_i y_j may exceed 1 at the optimum
    # (e.g. a hub whose out- and in-links are both heavy), since only
    # distinct nodes are linked, so they must not reach log(1 - y_i y_j).
    empty = mo[self_row] * mi[self_col] == self_counts

    # Parameter layout.  Undirected graphs share out- and in-multipliers;
    # their objective is half the directed one, which counts each unordered
    # pair twice.
    ao = np.arange(n_out)
    bo = ao + n_out
    if directed:
        ai = np.arange(n_in) + 2 * n_out
        bi = ai + n_in
        n_par = 2 * (n_out + n_in)
        scale = 1.0
    else:
        ai, bi = ao, bo
        n_par = 2 * n_out
        scale = 0.5

    def pairs(theta, r0, r1, lo, hi):
        # log of x_i x_j y_i y_j and of y_i y_j for out-class rows r0:r1.
        log_yy = -(theta[bo[r0:r1], None] + theta[bi][None, :])
        log_xxyy = -(theta[ao[r0:r1], None] + theta[ai][None, :])
        # Empty class pairs get placeholder values inside the domain; their
        # pair count is 0, so they add nothing.
        e = lo + np.flatnonzero(empty[lo:hi])
        log_yy[self_row[e] - r0, self_col[e]] = -1.0
        log_xxyy[self_row[e] - r0, self_col[e]] = 0.0
        one_minus_yy = -np.expm1(log_yy)
        # q = x_i x_j y_i y_j / (1 - y_i y_j); log Z = log(1 + q)
        log_q = log_xxyy - np.log(one_minus_yy)
        log_z = np.logaddexp(0.0, log_q)
        p = np.exp(log_q - log_z)  # link probability
        return p, one_minus_yy, log_yy, log_z

    def evaluate(theta):
        """Objective, gradient and largest relative error."""
        # With x*y = exp(-a), the sufficient statistic of b is s - k.
        # Pinned classes (b = inf) have s = k and contribute nothing.
        b_o = np.where(free[bo], theta[bo], 0.0)
        b_i = np.where(free[bi], theta[bi], 0.0)
        nll = mo @ (theta[ao] * ko + b_o * (so - ko)) + mi @ (
            theta[ai] * ki + b_i * (si - ki)
        )
        k_o, s_o = np.zeros(n_out), np.zeros(n_out)
        k_i, s_i = np.zeros(n_in), np.zeros(n_in)
        for r0, r1, lo, hi in chunks:
            W = pair_counts(r0, r1, lo, hi)
            p, one_minus_yy, _, log_z = pairs(theta, r0, r1, lo, hi)
            nll += np.sum(W * log_z)
            Wp = W * p
            Ww = Wp / one_minus_yy  # times the expected weight
            k_o[r0:r1] = Wp.sum(1)
            s_o[r0:r1] = Ww.sum(1)
            k_i += Wp.sum(0)
            s_i += Ww.sum(0)
        grad = np.zeros(n_par)
        grad[ao] += mo * ko - k_o
        grad[bo] += mo * (so - ko) - (s_o - k_o)
        grad[ai] += mi * ki - k_i
        grad[bi] += mi * (si - ki) - (s_i - k_i)

        def rel(obs, total, mult):
            return np.max(np.abs(total / mult - obs) / obs, initial=0.0)

        err = max(
            rel(ko, k_o, mo), rel(so, s_o, mo), rel(ki, k_i, mi), rel(si, s_i, mi)
        )
        return scale * nll, scale * grad, float(err)

    def curvature(theta, r0, r1, lo, hi):
        """Pair-count-weighted second derivatives of log Z in (a, b)."""
        W = pair_counts(r0, r1, lo, hi)
        p, one_minus_yy, log_yy, _ = pairs(theta, r0, r1, lo, hi)
        g = np.exp(log_yy) / one_minus_yy  # (expected weight - p) / p
        A = W * p * (1.0 - p)  # d2/da2
        B = A * g  # d2/da db
        C = B * g + W * p * g * (1.0 + g)  # d2/db2
        return A, B, C

    def dense_hessian(theta):
        # Each parameter block is a contiguous range, so the pair blocks are
        # added through slices.  Only one triangle of each symmetric pair of
        # blocks is filled (diagonal terms halved), then H += H.T.
        Hm = np.zeros((n_par, n_par))
        i_a = slice(ai[0], ai[-1] + 1) if n_in else slice(0, 0)
        i_b = slice(bi[0], bi[-1] + 1) if n_in else slice(0, 0)
        for r0, r1, lo, hi in chunks:
            A, B, C = curvature(theta, r0, r1, lo, hi)
            ro, rb = ao[r0:r1], bo[r0:r1]
            Hm[ro, ro] += 0.5 * A.sum(1)
            Hm[ro, rb] += B.sum(1)
            Hm[rb, rb] += 0.5 * C.sum(1)
            Hm[ai, ai] += 0.5 * A.sum(0)
            Hm[ai, bi] += B.sum(0)
            Hm[bi, bi] += 0.5 * C.sum(0)
            o_a = slice(ao[r0], ao[r0] + r1 - r0)
            o_b = slice(bo[r0], bo[r0] + r1 - r0)
            Hm[o_a, i_a] += A
            Hm[o_a, i_b] += B
            Hm[o_b, i_a] += B
            Hm[o_b, i_b] += C
        Hm += Hm.T
        Hm *= scale
        return Hm

    def newton_cg_step(theta, grad, eta):
        """Approximately solve H d = grad by block-Jacobi-preconditioned CG."""
        if n_out * n_in <= _ECM_CACHE_PAIRS:
            cached = [(c, curvature(theta, *c)) for c in chunks]

            def curvatures():
                return cached
        else:

            def curvatures():
                return ((c, curvature(theta, *c)) for c in chunks)

        # H = (2x2 block per class, from the pair-curvature row and column
        # sums) + (pair-curvature matrices coupling out- and in-parameters).
        a_idx = np.concatenate([ao, ai]) if directed else ao
        b_idx = np.concatenate([bo, bi]) if directed else bo
        d_aa, d_ab, d_bb = np.zeros(n_par), np.zeros(n_par), np.zeros(n_par)
        for (r0, r1, _, _), (A, B, C) in curvatures():
            for M, d in ((A, d_aa), (B, d_ab), (C, d_bb)):
                d[ao[r0:r1]] += M.sum(1)
                d[ai] += M.sum(0)
        d_aa, d_ab, d_bb = scale * d_aa[a_idx], scale * d_ab[a_idx], scale * d_bb[a_idx]
        b_free = free[b_idx]
        det = np.where(b_free, d_aa * d_bb - d_ab**2, 1.0)

        def hessp(v):
            out = np.zeros(n_par)
            for (r0, r1, _, _), (A, B, C) in curvatures():
                va, vb = v[ao[r0:r1]], v[bo[r0:r1]]
                out[ao[r0:r1]] += A @ v[ai] + B @ v[bi]
                out[bo[r0:r1]] += B @ v[ai] + C @ v[bi]
                out[ai] += va @ A + vb @ B
                out[bi] += va @ B + vb @ C
            out *= scale
            va, vb = v[a_idx], v[b_idx]
            out[a_idx] += d_aa * va + d_ab * vb
            out[b_idx] += d_ab * va + d_bb * vb
            return out

        def precondition(r):
            # Inverse of the 2x2 diagonal blocks (just d_aa for pinned b).
            z = np.zeros(n_par)
            ra, rb = r[a_idx], r[b_idx]
            z[a_idx] = np.where(b_free, (d_bb * ra - d_ab * rb) / det, ra / d_aa)
            z[b_idx] = np.where(b_free, (d_aa * rb - d_ab * ra) / det, 0.0)
            return z

        target = eta * np.linalg.norm(grad)
        x = np.zeros(n_par)
        r = grad.copy()
        z = precondition(r)
        d = z.copy()
        rz = r @ z
        for _ in range(max(100, n_par // 20)):
            Hd = hessp(d)
            curv = d @ Hd
            if curv <= 0:
                break
            alpha = rz / curv
            x += alpha * d
            r -= alpha * Hd
            if np.linalg.norm(r) <= target:
                break
            z = precondition(r)
            rz_new = r @ z
            d = z + (rz_new / rz) * d
            rz = rz_new
        return x if x.any() else precondition(grad)

    theta = np.zeros(n_par)
    if theta0 is None:
        total = max(mo @ ko, 1.0)

        def start(k, s):
            # Mean link weight 1/(1-y) ~ s/k, and a Chung-Lu-like guess
            # q_ij = x_i x_j y_i y_j / (1 - y_i y_j) ~ k_i k_j / total, with
            # 1 - y_i y_j ~ (k_i k_j / (s_i s_j))**0.5.  Without that factor
            # every p_ij starts near 1 when the weights are large, where the
            # Hessian is nearly singular.
            ratio = np.maximum(s / k, 1.0 + 1e-3)
            a = -np.log(k / np.sqrt(total)) + 0.5 * np.log(ratio)
            return a, -np.log1p(-1.0 / ratio)

        theta[ao], theta[bo] = start(ko, so)
        theta[ai], theta[bi] = start(ki, si)
    else:
        theta[ao], theta[bo], theta[ai], theta[bi] = theta0
    # A class whose links all have weight 1 (s = k) has y = 0 at the optimum:
    # its b is pinned to infinity and left out of the Newton system.
    free = np.ones(n_par, dtype=bool)
    free[bo[so == ko]] = False
    free[bi[si == ki]] = False
    theta[~free] = np.inf
    idx = np.flatnonzero(free)

    # The directed model has a gauge freedom: shifting every out-parameter
    # up and every in-parameter down by the same amount changes nothing, so
    # the Hessian is singular along these directions.  Adding them as
    # rank-one terms makes it invertible without changing the Newton step,
    # because the gradient is orthogonal to them.
    gauge = []
    if directed:
        for out_idx, in_idx in ((ao, ai), (bo, bi)):
            u = np.zeros(n_par)
            u[out_idx] = 1.0
            u[in_idx] = -1.0
            u[~free] = 0.0
            if u.any():
                gauge.append(u[idx])

    # Damped Newton.  The negative log-likelihood is convex and grows
    # without bound as any y_i y_j -> 1, so with a backtracking line search
    # (which rejects steps leaving that domain) it converges globally and,
    # near the optimum, quadratically.
    dense = len(idx) <= _ECM_NEWTON_MAX_PARAMS
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        f, grad, err = evaluate(theta)
        polish = True
        stalled = False
        for _ in range(max_iter):
            # Once within tol, one more (quadratically convergent) step makes
            # the result essentially independent of where the solver stopped.
            if err <= tol:
                if not polish or err <= 1e-3 * tol:
                    break
                polish = False
            if dense:
                Hm = dense_hessian(theta)
                if len(idx) < n_par:
                    Hm = Hm[np.ix_(idx, idx)]
                # Scale to a unit diagonal: the curvatures of a and b differ
                # by about the squared mean link weight.
                scaling = np.sqrt(np.diag(Hm))
                scaling[~(scaling > 0)] = 1.0
                Hm /= scaling[:, None]
                Hm /= scaling
                for u in gauge:
                    u = u * scaling
                    u /= np.linalg.norm(u)
                    Hm += np.outer(u, u)
                rhs = grad[idx] / scaling
                step = np.zeros(n_par)
                try:
                    # Positive definite: a Cholesky solve.  An ill-conditioned
                    # Hessian is fine here; the line search guards the step.
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore", LinAlgWarning)
                        step[idx] = solve(Hm, rhs, assume_a="pos") / scaling
                except (np.linalg.LinAlgError, ValueError):
                    step[idx] = np.linalg.lstsq(Hm, rhs, rcond=None)[0] / scaling
            else:
                # Inexact Newton: solve more accurately as the margins
                # converge, for superlinear convergence.
                step = newton_cg_step(theta, grad, min(0.5, np.sqrt(err)))
            step[~free] = 0.0
            t = 1.0
            while t > 1e-10:
                cand = theta - t * step
                f_new, grad_new, err_new = evaluate(cand)
                # Near the optimum f is flat to rounding error; then accept
                # a step that reduces the error in the margins.  A step that
                # changes neither is no progress.
                if (f_new < f or err_new < err) and (
                    f_new <= f - 1e-4 * t * (grad @ step)
                    or (f_new - f <= 1e-12 * abs(f) and err_new < err)
                ):
                    break
                t *= 0.5
            else:
                stalled = True
                break
            theta, f, grad, err = cand, f_new, grad_new, err_new

    # The margin furthest from its target, for the non-convergence message.
    # The gradient is (observed - expected) total degree for a and the same
    # for strength - degree for b, per class and side.
    with np.errstate(divide="ignore", invalid="ignore"):
        rel_errors = [
            np.abs(grad[ao]) / (mo * ko),
            np.abs(grad[ao] + grad[bo]) / (mo * so),
            np.abs(grad[ai]) / (mi * ki),
            np.abs(grad[ai] + grad[bi]) / (mi * si),
        ]
    margin = max(range(4), key=lambda q: np.nanmax(rel_errors[q], initial=0.0))
    worst = (margin, int(np.nanargmax(rel_errors[margin])))
    return theta[ao], theta[bo], theta[ai], theta[bi], err, worst, stalled


# =====================================================================
# Direction filter -- Bradley-Terry split of each pair's total weight
# =====================================================================


@not_implemented_for("undirected")
@not_implemented_for("multigraph")
@_dispatchable(edge_attrs="weight")
def direction_filter(
    G: nx.DiGraph,
    weight: str = "weight",
    unit: float = 1,
) -> nx.DiGraph:
    r"""Test whether each edge outweighs its reverse more than expected.

    The other filters test how heavy an edge is.  This one takes the total
    weight of each pair of nodes, :math:`t_{ij} = w_{ij} + w_{ji}`, as given
    and tests how it is split between the two directions.  Under the null
    model each of the :math:`t_{ij}` unit edges points from *i* to *j*
    independently with probability

    .. math::

        q_{ij} = \frac{r_i}{r_i + r_j},

    where :math:`r_i > 0` measures how much node *i* sends rather than
    receives.  This is the Bradley-Terry model of paired comparisons [1]_, in
    which *i* "beats" *j* :math:`w_{ij}` times.  The :math:`r_i` are fitted by
    maximum likelihood, which makes the expected out- and in-strength of every
    node equal to the observed ones.  The p-value of the edge *i* → *j* is the
    binomial upper tail :math:`P(X \geq w_{ij})`,
    :math:`X \sim B(t_{ij}, q_{ij})`.

    Parameters
    ----------
    G : networkx.DiGraph
        A directed NetworkX graph.  The counts ``weight / unit`` are rounded
        to the nearest integer, so the method is meant for count data.
    weight : string, optional (default="weight")
        Edge attribute key used as the weight.  All weights must be positive.
    unit : float, optional (default=1)
        Weight of one count: the model is applied to the counts
        ``round(weight / unit)``.  The p-values depend on it; the default uses
        the weights themselves as counts.

    Returns
    -------
    H : graph
        A copy of *G* with edge attributes ``"direction_pvalue"`` and
        ``"direction_expected"``, the expected weight
        :math:`t_{ij} q_{ij}` in the units of *weight*.

    Raises
    ------
    NetworkXError
        If any edge has a missing, non-numeric, non-positive or non-finite
        weight.
    NetworkXNotImplemented
        If *G* is undirected or a multigraph.
    ExceededMaxIterations
        If the fit does not converge.
    ValueError
        If *unit* is not a finite number greater than 0.

    Warns
    -----
    UserWarning
        If a count ``weight / unit`` is not an integer, so that rounding
        changes it.  A count below 0.5 rounds to 0, and its p-value is 1.

    See Also
    --------
    disparity_filter : Tests how heavy an edge is among its node's edges.
    marginal_likelihood_filter : Binomial null for the weight of an edge.
    hodge_decomposition : Splits net flows into hierarchy and circulation.

    Notes
    -----
    **What it finds.**  Edges whose direction the two nodes' overall roles do
    not explain: a flow that is not returned between nodes that otherwise give
    and take, or one that runs against the usual direction.  A heavy edge that
    is returned in proportion is not significant, and a light one can be.  To
    require both, also apply a filter for weight.  The total of a pair carries
    no information here, so clusters, distance, or whatever else makes two
    nodes interact much *in both directions* does not affect the test.

    The two edges of a pair are tested one-sided, and their tails are
    complementary: an edge that is weaker than expected has a reverse edge
    that is stronger than expected.  There is therefore no ``signed=`` option.

    **One-way ties can be untestable.**  If no path leads back from *j* to
    *i*, the likelihood is largest when all of the pair's weight points from
    *i* to *j*.  The model then expects exactly what was observed, and the
    p-value is 1.  This holds for every edge between two strongly connected
    components: for all edges of an acyclic graph, and for all edges of a node
    that only sends or only receives.  Within a strongly connected component
    the maximum-likelihood :math:`r_i` are finite and unique up to a common
    factor [1]_.

    **Level and power.**  The test is conservative, because counts are
    discrete and because the fit absorbs part of every deviation, the more so
    the fewer neighbors a node has.  In simulated networks of 120 nodes with
    unequal roles, 10% of the pairs had the odds of their split multiplied by
    5.  The columns give the share of the other edges with a p-value of at
    most 0.05, and the share of the tilted edges found (20 networks per row,
    about 40 units per pair on average):

    ==============  ==========  =============  =================================
    mean number of  noise kept  tilted edges   same, :func:`disparity_filter`
    neighbors                   found          (noise kept, tilted edges found)
    ==============  ==========  =============  =================================
    3               1%          20%            9%, 18%
    8               3%          62%            10%, 20%
    30              4%          72%            9%, 20%
    ==============  ==========  =============  =================================

    With nothing planted it kept 0.2%, 1% and 2%.

    The null assumes that units choose their direction independently.
    Bursts, such as a thread of messages, violate this and make the test
    reject too often: when each pair's log-odds varied with a standard
    deviation of 0.6 around the model, it kept 10% of the edges with nothing
    planted (8 neighbors).

    **Why not a model of reciprocated weight.**  The Weighted Reciprocated
    Configuration Model [2]_ splits each pair into a reciprocated part,
    :math:`\min(w_{ij}, w_{ji})`, and the rest, and fixes the totals of both
    for every node.  Its p-values are probabilities over all pairs of nodes,
    so they share the problem described in :func:`ecm_filter`: with the model
    refitted to each of its own simulated networks, 10% to 15% of the edges
    with a non-reciprocated part had one of at most 0.05 with nothing to find.

    The fit takes a few Newton steps, each solved by conjugate gradients in
    time proportional to the number of edges.

    References
    ----------
    .. [1] Newman, M. E. J. (2023). Efficient computation of rankings from
       pairwise comparisons. *Journal of Machine Learning Research*, 24(238),
       1-25. arXiv:2207.00076.
    .. [2] Squartini, T., Picciolo, F., Ruzzenenti, F., & Garlaschelli, D.
       (2013). Reciprocity of weighted networks. *Scientific Reports*, 3,
       2729. https://doi.org/10.1038/srep02729

    Examples
    --------
    Four people write to each other about equally often, except that *a*
    rarely answers *b*:

    >>> import networkx as nx
    >>> from nx_backbone import direction_filter, threshold_filter
    >>> G = nx.DiGraph()
    >>> G.add_weighted_edges_from((u, v, 20) for u in "abcd" for v in "abcd" if u != v)
    >>> G["a"]["b"]["weight"] = 4
    >>> H = direction_filter(G)
    >>> backbone = threshold_filter(H, "direction_pvalue", 0.05)
    >>> list(backbone.edges)
    [('b', 'a')]
    """
    import numpy as np

    _validate_unit(unit)
    H = G.copy()
    _validate_weights(H, weight)
    if G.number_of_edges() == 0:
        return H
    _warn_non_integer_counts(
        G,
        weight,
        unit,
        "direction_filter",
        "they are rounded to the nearest integer, and a count below 0.5 "
        "becomes 0 (p-value 1).",
    )

    index = {v: i for i, v in enumerate(G)}
    # Counts of each pair of nodes, in both directions, keyed by index order.
    pairs: dict[tuple[int, int], list[float]] = {}
    for u, v, d in G.edges(data=True):
        i, j = index[u], index[v]
        if i != j:
            counts = pairs.setdefault((min(i, j), max(i, j)), [0.0, 0.0])
            counts[i > j] = float(round(_as_count(d[weight], unit)))
    ends = np.array(list(pairs), dtype=np.int64).reshape(-1, 2)
    split = np.array(list(pairs.values()), dtype=float).reshape(-1, 2)
    log_odds = dict(zip(pairs, _fit_bradley_terry(len(G), ends, split).tolist()))

    betainc = _betainc_function()
    for u, v, data in H.edges(data=True):
        i, j = index[u], index[v]
        k = float(round(_as_count(data[weight], unit)))
        total, q = k, 1.0
        if i != j:
            key = (min(i, j), max(i, j))
            total = sum(pairs[key])
            x = log_odds[key] if i < j else -log_odds[key]
            q = 1 / (1 + math.exp(-x)) if x > -700 else 0.0
        testable = 0 < q < 1 and k > 0
        p_hi = _binomial_tails(k, total, q, betainc)[0] if testable else 1.0
        data["direction_pvalue"] = float(p_hi)
        data["direction_expected"] = float(total * q * unit)
    return H


def _fit_bradley_terry(n, ends, split, max_iter=200, tol=1e-10):
    """Maximum-likelihood log-odds that a unit of each pair points forward.

    Row *k* of *ends* is a pair of node indices ``(i, j)``, and row *k* of
    *split* its counts ``(w_ij, w_ji)``.  The log-odds are ``x_i - x_j`` with
    ``x = log r``.  Pairs in two strongly connected components have infinite
    log-odds in the observed direction (see ``direction_filter``); pairs
    without counts have 0.  The concave log-likelihood is maximized by damped
    Newton steps; its Hessian is minus a graph Laplacian.
    """
    import numpy as np
    from scipy import sparse
    from scipy.sparse.linalg import cg
    from scipy.special import expit

    i, j = ends.T
    forward, backward = split.T
    sends = np.concatenate([i, j]), np.concatenate([j, i])
    counts = np.concatenate([forward, backward])
    seen = counts > 0
    A = sparse.coo_array((counts[seen], (sends[0][seen], sends[1][seen])), shape=(n, n))
    _, component = sparse.csgraph.connected_components(A, connection="strong")
    inside = component[i] == component[j]
    log_odds = np.where(forward > 0, np.inf, -np.inf)
    log_odds[forward + backward == 0] = 0.0
    if not inside.any():
        return log_odds

    i, j, forward, backward = i[inside], j[inside], forward[inside], backward[inside]
    total = forward + backward

    def at_nodes(at_i, at_j):
        return np.bincount(i, at_i, n) + np.bincount(j, at_j, n)

    def loss(x):
        d = x[i] - x[j]
        return forward @ np.logaddexp(0, -d) + backward @ np.logaddexp(0, d)

    # Allowed error of each node's strength: relative to the smaller of its
    # out- and in-strength, plus rounding error.
    strength = at_nodes(total, total)
    smaller = np.minimum(at_nodes(forward, backward), at_nodes(backward, forward))
    allowed = np.where(strength > 0, tol * smaller + 1e-13 * strength, 1.0)
    x = np.zeros(n)
    current = loss(x)
    for _ in range(max_iter):
        d = x[i] - x[j]
        residual = forward - total * expit(d)
        gradient = at_nodes(residual, -residual)
        error = np.max(np.abs(gradient) / allowed)
        if error <= 1:
            log_odds[inside] = d
            return log_odds
        curvature = total * expit(d) * expit(-d)
        diagonal = at_nodes(curvature, curvature)
        off = sparse.coo_array((curvature, (i, j)), shape=(n, n))
        laplacian = (sparse.diags_array(diagonal) - off - off.T).tocsr()
        relative = np.max(np.abs(gradient) / np.maximum(strength, 1.0))
        step, _ = cg(
            laplacian,
            gradient,
            rtol=min(0.1, math.sqrt(relative)),
            maxiter=10 * n,
            M=sparse.diags_array(1 / np.where(diagonal > 0, diagonal, 1.0)),
        )
        size = 1.0
        while size > 1e-10:
            candidate = loss(x + size * step)
            if candidate <= current * (1 + 1e-12):
                break
            size /= 2
        x = x + size * step
        current = candidate
    raise nx.ExceededMaxIterations(
        "direction_filter: the fit of the Bradley-Terry model did not converge "
        f"in {max_iter} iterations."
    )


# =====================================================================
# 5. LANS -- Foti et al. (2011)
# =====================================================================


@not_implemented_for("multigraph")
@_dispatchable(edge_attrs="weight")
@ignore_self_loops(lans_pvalue=1.0)
def lans_filter(
    G: nx.Graph,
    weight: str = "weight",
    signed: bool = False,
    missing_as_zero: bool = False,
) -> nx.Graph:
    r"""Compute LANS (Locally Adaptive Network Sparsification) p-values.

    LANS [1]_ is a nonparametric method that makes no distributional
    assumptions.  For each edge (u, v), it computes the fraction of
    edges at node *u* (and node *v*) that have weight <= w_uv --- the
    empirical CDF value.  The edge p-value is one minus the maximum
    of the two eCDF values (so lower p means more significant).

    For directed graphs, the source node's out-edges and the target node's
    in-edges are both used, and the edge p-value is computed from the more
    significant of the two sides.

    The p-value is ``1 - F(w)``, where ``F`` is the empirical CDF of the
    node's weights.  The strongest link of each node therefore gets a p-value
    of 0, and so does the only link of a degree-1 node.  LANS always keeps
    these links; this is how the method guarantees that no node becomes
    isolated.

    Self-loops join no two nodes: they are left out of the calculation and
    get a p-value of 1.

    Parameters
    ----------
    G : networkx.Graph or networkx.DiGraph
        A NetworkX graph.
    weight : string, optional (default="weight")
        Edge attribute key used as the weight.  All weights must be positive.
    signed : bool, optional (default=False)
        If ``True``, run a two-tailed test: the stored p-value becomes
        two-sided and a ``"sign"`` edge attribute marks significantly strong
        (``+1``) versus significantly weak (``-1``) edges.
    missing_as_zero : bool, optional (default=False)
        If ``True``, also test every pair of distinct nodes that has no edge,
        as an observed edge of weight 0, and add the tested pairs to the result
        as edges with ``weight`` 0.  This follows ``missing_as_zero=TRUE`` in
        the R backbone package (version 3.0).  Meant for ``signed=True``; see
        Notes.

    Returns
    -------
    H : graph
        A copy of *G* (same type) with ``"lans_pvalue"`` edge attribute.  With
        ``missing_as_zero=True`` it also has the tested weight-0 edges.

    Raises
    ------
    NetworkXError
        If any edge has a missing, non-numeric, non-positive or non-finite
        weight.
    NetworkXNotImplemented
        If *G* is a multigraph.

    Warns
    -----
    RuntimeWarning
        If ``missing_as_zero=True`` would add more than one million edges.

    See Also
    --------
    disparity_filter : Parametric counterpart with a uniform null model.

    Notes
    -----
    **Signed test.**  With ``signed=True`` the upper tail is
    ``#{weights > w} / k`` and the lower tail is its mirror image,
    ``#{weights < w} / k``; neither counts the link itself.  Each is the
    minimum over the two sides of the link, and the two-sided p-value is
    ``min(1, 2 min(upper, lower))``.  The weakest link of a node therefore
    gets a lower tail of 0, just as its strongest link gets an upper tail of
    0.  The sign is ``+1`` when upper < lower and ``-1`` otherwise, so a link
    whose tails are equal is signed ``-1``, as in R.  Ties are common: the
    only link of a degree-1 node (both tails 0), the links of a node whose
    links all have the same weight, and a link that is the strongest of one
    endpoint and the weakest of the other.  The tails are counts over the
    same *k*, so equal counts give exactly equal tails.

    **Comparison with R backbone.**  The one-tailed p-values equal R
    ``backbone::lans`` and netbone ``lans``.  With ``signed=True`` the
    two-sided p-values and the signs equal R's.  On Les Misérables at
    alpha = 0.05 the signed backbone has 68 positive and 126 negative links,
    40 of the negative ones exact ties, as in R.  (Earlier versions used the
    empirical CDF ``#{weights <= w} / k`` as the lower tail, which counts the
    link itself, and this backbone had no negative links.)

    **Absent pairs** (``missing_as_zero=True``).  As in R, each node's
    empirical CDF is built from its existing links only; weight-0 pairs do
    not enter it, so the p-values of existing edges are unchanged.  A weight
    of 0 is below every link of a node, so an absent pair has upper tail 1
    and lower tail ``#{weights < 0} / k = 0``: with ``signed=True`` every absent pair
    gets a two-sided p-value of 0 and ``sign`` -1, as in R.  A pair with an
    endpoint that has no links (for a directed pair ``(u, v)``: *u* has no
    out-links or *v* no in-links) has no empirical CDF to compare against;
    R gives it a missing p-value, and it is not added here.

    References
    ----------
    .. [1] Foti, N. J., Hughes, J. M., & Rockmore, D. N. (2011).
       Nonparametric sparsification of complex multiscale networks.
       *PLoS ONE*, 6(2), e16431.

    Examples
    --------
    >>> import networkx as nx
    >>> from nx_backbone import lans_filter, threshold_filter
    >>> G = nx.les_miserables_graph()
    >>> H = lans_filter(G)
    >>> backbone = threshold_filter(H, "lans_pvalue", 0.05, mode="below")
    >>> backbone.number_of_edges() <= H.number_of_edges()
    True
    """
    H = G.copy()
    _validate_weights(H, weight)

    # Pre-compute sorted weight lists per node
    if G.is_directed():
        out_weights = {}
        in_weights = {}
        for u in G.nodes():
            out_weights[u] = sorted(d[weight] for _, _, d in G.out_edges(u, data=True))  # type: ignore[attr-defined]
            in_weights[u] = sorted(d[weight] for _, _, d in G.in_edges(u, data=True))  # type: ignore[attr-defined]
    else:
        out_weights = in_weights = {
            u: sorted(G[u][v][weight] for v in G[u]) for u in G.nodes()
        }

    def tails(u, v, w):
        above_u, below_u = _rank_tails(w, out_weights[u])
        above_v, below_v = _rank_tails(w, in_weights[v])
        # OR rule: strong/weak if significant from either side of the edge.
        return min(above_u, above_v), min(below_u, below_v)

    # Without edges no pair can be tested.
    tested = missing_as_zero and G.number_of_edges() > 0
    dyads = _absent_dyads(G, "lans_filter") if tested else []

    for u, v, data in H.edges(data=True):
        p_hi, p_lo = tails(u, v, data[weight])
        if signed:
            data["lans_pvalue"], data["sign"] = _combine_tails(p_hi, p_lo)
        else:
            data["lans_pvalue"] = p_hi

    def zero_tails(u, v):
        if not out_weights[u] or not in_weights[v]:
            return None  # no links to compare against
        return (*tails(u, v, 0.0), {})

    _add_zero_edges(H, dyads, weight, zero_tails, "lans_pvalue", signed)
    return H


@not_implemented_for("multigraph")
@_dispatchable(edge_attrs="weight")
def multiple_linkage_analysis(
    G: nx.Graph,
    alpha: float = 0.05,
    weight: str = "weight",
    method: str = "dominance",
    deviation: str = "cod",
) -> nx.Graph:
    r"""Extract a backbone using Multiple Linkage Analysis (MLA).

    With ``method="dominance"`` (the default) this is the multiple linkage
    analysis of Van Nuffel [1]_, [2]_, which decides how many of a node's
    links are *dominant*.  For each node:

    1. Sort its link weights in decreasing order and divide by their sum,
       giving the profile :math:`p_1 \geq p_2 \geq \dots \geq p_n`.  With
       the default ``deviation="cod"`` the profile also holds a zero for
       every other node the node has no link to, so :math:`n` is the number
       of other nodes in *G*.
    2. Compare the profile with the ideal distributions in which *k* links
       share the weight equally and the others have none,
       :math:`t^{(k)} = (1/k, \dots, 1/k, 0, \dots, 0)`, for *k* from 1 to
       the number of links.
    3. Keep the *k* strongest links of the best-fitting ideal distribution.

    The goodness of fit is set by *deviation*:

    ``"cod"`` (default)
        The coefficient of determination of [2]_, the squared Pearson
        correlation between :math:`p` and :math:`t^{(k)}` over all :math:`n`
        entries.  The largest value wins.
    ``"profile"``
        The squared deviation summed over the whole profile,
        :math:`D_k = \sum_{r=1}^{n} (p_r - t^{(k)}_r)^2`, so links outside
        the dominant set count against a fit.  The smallest value wins.
        This was the default in the development versions of 0.3.0.
    ``"weaver"``
        The mean squared deviation over the *k* links of the candidate set
        only, :math:`V_k = \frac{1}{k} \sum_{r=1}^{k} (p_r - 1/k)^2`, the
        variance of Weaver's crop-combination method [3]_.  The smallest
        value wins.

    Each node with a link to another node keeps at least one.  Self-loops
    are not links to another node: they are left out of the profiles (and,
    with ``method="lans"``, of the empirical distributions) and are never
    kept.  For a directed graph the profile is
    built from each node's out-links (the setting of [1]_) and an edge is kept
    when it is dominant for its source.  For an undirected graph each node
    uses all of its links, and an edge is kept when it is dominant for
    *either* endpoint (OR rule).

    With ``method="lans"`` the edge p-values of :func:`lans_filter` are
    thresholded at ``alpha`` instead, as networkx-backbone 0.2 and earlier
    did.

    Parameters
    ----------
    G : networkx.Graph or networkx.DiGraph
        A NetworkX graph.
    alpha : float, optional (default=0.05)
        Significance threshold in [0, 1].  Only used by ``method="lans"``.
    weight : string, optional (default="weight")
        Edge attribute key used as the weight.  All weights must be positive.
    method : {"dominance", "lans"}, optional (default="dominance")
        ``"dominance"`` fits ideal dominance distributions as in [1]_;
        ``"lans"`` keeps edges with LANS p-value <= ``alpha``, as
        networkx-backbone 0.2 and earlier did.
    deviation : {"cod", "profile", "weaver"}, optional (default="cod")
        How ``method="dominance"`` measures the fit between a node's profile
        and an ideal distribution; see above.  Ignored by ``method="lans"``.

    Returns
    -------
    H : graph
        A copy of *G*.  With ``method="dominance"`` every edge gets a boolean
        ``"mla_keep"`` attribute and every node an integer ``"mla_rank"``
        attribute, the number of dominant links it keeps (0 for a node with
        no links, or no out-links in a directed graph).  With
        ``method="lans"`` every edge gets ``"lans_pvalue"``, ``"mla_pvalue"``
        and boolean ``"mla_keep"``.  A self-loop gets ``mla_keep=False`` (and
        p-values of 1).

    Raises
    ------
    ValueError
        If ``alpha`` is outside [0, 1], or *method* or *deviation* is
        unknown.
    NetworkXError
        If any edge has a missing, non-numeric, non-positive or non-finite
        weight.
    NetworkXNotImplemented
        If *G* is a multigraph.

    See Also
    --------
    lans_filter : Empirical-CDF p-values used by ``method="lans"``.
    primary_linkage_analysis : Keeps only each node's single strongest link.
    boolean_filter : Keep the edges flagged ``mla_keep``.

    Notes
    -----
    The 2007 paper [1]_ was not available to us.  The default follows its
    restatement by the same first author in [2]_ (Section "Determination of
    the number of significant connections", and Table 1): the flows of a
    spatial unit, including zero flows to the units it is not linked to, are
    compared with each ideal distribution by the coefficient of
    determination, and "the number of significant flows corresponds to the
    jth cycle with the highest COD value".  The tests reproduce every COD
    value of Table 1 of [2]_.  A footnote of [2]_ describes MLA as an
    extension of Weaver's method [3]_, which "uses the sum of the squared
    differences (instead of the coefficient of determination) between the
    fictive and the real percentages".  ``deviation="weaver"`` implements
    Weaver's measure in its usual form, averaged over the *k* candidate
    links; this form has not been checked against [3]_ itself.

    Because the coefficient of determination depends on the number of zero
    entries, ``deviation="cod"`` results depend on the number of nodes in
    *G*, as in [2]_.  The other two measures do not.  If a node is linked to
    every other node, the ideal distribution with all :math:`n` links equal
    is constant, so its correlation is undefined and it is used only when
    all of the node's weights are tied.

    Ideal distributions that would split a group of tied weights are not
    considered, so tied links are kept or dropped together and ``mla_rank``
    is always the number of links the node keeps.  For ``"cod"`` and
    ``"profile"`` such a split never fits strictly better; for ``"weaver"``
    it sometimes does, so there this rule can change the result.  If two
    fits are equally good, the smaller *k* wins.

    Unlike LANS, which tests each link against the empirical distribution of
    its node's weights, the dominance fit chooses *how many* links each node
    keeps: a node with one overwhelming link keeps one, a node whose weight is
    spread evenly keeps all of them.

    netbone [4]_ (version 0.2.3, ``mlam``) fits the same ideal distributions
    by the squared correlation (rounded to two decimals) and stops at the
    first fit that does not improve; neither method here reproduces it.  It
    keeps fewer links than ``method="dominance"``: 134 on Les Misérables
    versus 205 with the default ``deviation="cod"`` (223 with ``"profile"``,
    253 with ``"weaver"``), all of them also kept here (``method="lans"``
    keeps 109).

    References
    ----------
    .. [1] Van Nuffel, N. (2007). Determination of the number of significant
       flows in origin-destination specific analysis: the case of commuting in
       Flanders. *Regional Studies*, 41(4), 509-524.
       https://doi.org/10.1080/00343400701281808
    .. [2] Van Nuffel, N., Derudder, B., & Witlox, F. (2010). Even important
       connections are not always meaningful: on the use of a polarisation
       measure in a typology of European cities in air transport networks.
       *Tijdschrift voor Economische en Sociale Geografie*, 101(3), 333-348.
       https://doi.org/10.1111/j.1467-9663.2009.00547.x
    .. [3] Weaver, J. C. (1954). Crop-combination regions in the Middle West.
       *Geographical Review*, 44(2), 175-200. https://doi.org/10.2307/212355
    .. [4] Yassin, A., Haidar, A., Cherifi, H., Seba, H., & Togni, O. (2023).
       An evaluation tool for backbone extraction techniques in weighted
       complex networks. *Scientific Reports*, 13, 17000.

    Examples
    --------
    A node with one dominant link keeps one; a node with two equally strong
    links keeps both:

    >>> import networkx as nx
    >>> from nx_backbone import boolean_filter, multiple_linkage_analysis
    >>> G = nx.DiGraph()
    >>> G.add_weighted_edges_from([("a", "x", 10), ("a", "y", 1), ("a", "z", 1)])
    >>> G.add_weighted_edges_from([("b", "x", 10), ("b", "y", 10), ("b", "z", 1)])
    >>> H = multiple_linkage_analysis(G)
    >>> H.nodes["a"]["mla_rank"], H.nodes["b"]["mla_rank"]
    (1, 2)
    >>> sorted(boolean_filter(H, "mla_keep").edges())
    [('a', 'x'), ('b', 'x'), ('b', 'y')]

    The deviation measures can disagree.  For flows (50, 43, 42, 21, 12, 7)
    to six of eight other units (Table 1 of [2]_), the coefficient of
    determination picks three links, the whole-profile deviation four:

    >>> G = nx.DiGraph()
    >>> G.add_nodes_from("abcdefgh")
    >>> G.add_weighted_edges_from(
    ...     [("X", "h", 50), ("X", "a", 43), ("X", "d", 42),
    ...      ("X", "g", 21), ("X", "c", 12), ("X", "e", 7)]
    ... )
    >>> multiple_linkage_analysis(G).nodes["X"]["mla_rank"]
    3
    >>> multiple_linkage_analysis(G, deviation="profile").nodes["X"]["mla_rank"]
    4

    The LANS variant thresholds LANS p-values:

    >>> G = nx.les_miserables_graph()
    >>> H = multiple_linkage_analysis(G, alpha=0.05, method="lans")
    >>> backbone = boolean_filter(H, "mla_keep")
    >>> backbone.number_of_edges() <= H.number_of_edges()
    True
    """
    if method not in ("dominance", "lans"):
        raise ValueError(f"method must be 'dominance' or 'lans', got {method!r}")
    if deviation not in ("cod", "profile", "weaver"):
        raise ValueError(
            f"deviation must be 'cod', 'profile' or 'weaver', got {deviation!r}"
        )
    check_alpha(alpha)

    if method == "lans":
        H = G.copy()
        _validate_weights(H, weight)
        loops = list(nx.selfloop_edges(G))
        if loops:
            G = G.copy()
            G.remove_edges_from(loops)
        scored = lans_filter(G, weight=weight)
        for u, v, data in H.edges(data=True):
            pvalue = scored[u][v]["lans_pvalue"] if u != v else 1.0
            data["lans_pvalue"] = data["mla_pvalue"] = pvalue
            data["mla_keep"] = u != v and pvalue <= alpha
        return H

    H = G.copy()
    _validate_weights(H, weight)

    neighbors = G.succ if G.is_directed() else G.adj  # type: ignore[attr-defined]
    others = G.number_of_nodes() - 1
    cutoff = {}
    for node in G:
        weights = sorted(
            (python_number(d[weight]) for v, d in neighbors[node].items() if v != node),
            reverse=True,
        )
        with weight_range("multiple_linkage_analysis", weight):
            k = _dominance_rank(weights, deviation, others)
        H.nodes[node]["mla_rank"] = k
        cutoff[node] = weights[k - 1] if k else math.inf

    for u, v, data in H.edges(data=True):
        w = python_number(data[weight])
        keep = w >= cutoff[u] or (not G.is_directed() and w >= cutoff[v])
        data["mla_keep"] = bool(keep and u != v)
    return H


def _dominance_rank(weights, deviation="cod", n=None):
    """Number of dominant links for a node's weights sorted in decreasing order.

    Returns the *k* whose ideal distribution (*k* equal links, the rest zero)
    fits the normalized profile best under *deviation*; *k* never splits a
    run of tied weights, and ties in the fit go to the smaller *k*.  *n* is
    the length of the profile once padded with zero flows (``"cod"`` only;
    defaults to ``len(weights)``).

    Each measure is reduced to a loss that is minimized, written so that it
    keeps full relative precision when the weights are nearly equal.  With
    ``W_k`` the sum of the *k* largest weights and ``W`` the sum of all:

    - ``"profile"``: ``sum_r (p_r - t_r)**2`` minus the constant
      ``sum_r p_r**2``, i.e. ``(1 - 2 W_k / W) / k``.
    - ``"weaver"``: ``sum_{r<=k} (p_r - 1/k)**2 / k``, split into the
      deviations from the mean of the *k* weights (Welford's recurrence) and
      the weight left out, ``(W - W_k)**2 / k``, over ``k W**2``.
    - ``"cod"``: minus the squared correlation.  It does not change when a
      constant is subtracted from the weights, so the smallest entry of the
      profile is.

    Two losses are equal if they differ by at most a relative 1e-12.
    """
    m = len(weights)
    if m == 0:
        return 0
    if n is None:
        n = m
    # Smallest entry of the profile, 0 if it is padded.
    base = weights[-1] if deviation == "cod" and n <= m else 0.0
    values = [w - base for w in weights]
    total = math.fsum(values)
    tails = [0.0] * (m + 1)  # tails[k]: sum of all but the k largest
    for k in range(m - 1, -1, -1):
        tails[k] = tails[k + 1] + values[k]
    mean_all = total / n
    var = math.fsum((x - mean_all) ** 2 for x in values) + (n - m) * mean_all**2
    best_k, best_loss = m, math.inf
    cum = mean = squares = 0.0
    for k, x in enumerate(values, start=1):
        cum += x
        delta = x - mean
        mean += delta / k
        squares += delta * (x - mean)
        if k < m and weights[k] == weights[k - 1]:
            continue  # would split a group of tied weights
        if deviation == "profile":
            loss = (1.0 - 2.0 * (cum / total)) / k
        elif deviation == "weaver":
            loss = (squares + tails[k] ** 2 / k) / (k * total * total)
        else:
            if k >= n:
                continue  # constant ideal: correlation undefined
            loss = -((cum - k * mean_all) ** 2) / (var * k * (1.0 - k / n))
        if best_loss == math.inf or loss < best_loss - 1e-12 * abs(best_loss):
            best_k, best_loss = k, loss
    return best_k


def _rank_tails(w, sorted_weights):
    """Tails ``(#{weights > w} / k, #{weights < w} / k)`` of a sorted list.

    The upper tail is 1 - F(w) for the empirical CDF F; neither tail counts
    the link itself.  Each is one division of counts, so it is the float
    nearest to the fraction (``1 - 19/20`` is not the float ``0.05``), and
    equal fractions are equal floats: an exact tie is always signed -1 (#59).
    """
    k = len(sorted_weights)
    above = k - bisect_right(sorted_weights, w)
    return above / k, bisect_left(sorted_weights, w) / k


# =====================================================================
# MDL backbone -- Kirkley (2025)
# =====================================================================


@not_implemented_for("multigraph")
@_dispatchable(edge_attrs="weight")
@ignore_self_loops(mdl_keep=False)
def mdl_backbone(
    G: nx.Graph,
    weight: str = "weight",
    scope: Literal["local", "global"] = "local",
    model: Literal["canonical", "microcanonical"] = "canonical",
    at_most_half: bool = True,
    unit: float = 1,
) -> nx.Graph:
    r"""Flag the edges that give the shortest description of the weights.

    The minimum description length (MDL) backbone [1]_ splits the edges into
    a backbone and the rest, describes the weights of the two parts by
    separate distributions, and keeps the split that takes the fewest bits to
    write down.  The size of the backbone follows from the data: there is no
    significance level and no threshold, and the backbone is empty when the
    weights are too similar for a split to pay for itself.

    For *E* edges of total weight *W*, of which the backbone holds
    :math:`E_b` edges of total weight :math:`W_b`, the two codes are, in bits
    (:math:`\log = \log_2`),

    .. math::

        L_{C} &= \log(E + 1) + \log\binom{E}{E_b}
            + \log(W_b + 1) + \log\binom{W_b}{E_b}
            + \log(W - W_b + 1) + \log\binom{W - W_b}{E - E_b}, \\
        L_{M} &= \log(E + 1) + \log(W - E + 1) + \log\binom{E}{E_b}
            + \log\binom{W_b - 1}{E_b - 1}
            + \log\binom{W - W_b - 1}{E - E_b - 1},

    where the binomial coefficient of an empty part is 1.  :math:`L_C`
    (``model="canonical"``, Eqs. 7 and A1 of [1]_) gives each part a geometric
    weight distribution whose parameter has a uniform prior; :math:`L_M`
    (``model="microcanonical"``, Eq. 13) fixes the total weight of each part
    and makes all ways to split it equally likely.

    With ``scope="global"`` all edges are split at once.  With
    ``scope="local"`` the code is applied to the edges of each node
    separately, *E* and *W* becoming the node's degree and strength.

    Self-loops join no two nodes: they are left out of the calculation and
    are never kept.

    Parameters
    ----------
    G : networkx.Graph or networkx.DiGraph
        A NetworkX graph.  The counts ``weight / unit`` are rounded to the
        nearest integer (at least 1), so the method is meant for count data.
    weight : string, optional (default="weight")
        Edge attribute key used as the weight.  All weights must be positive.
    scope : {"local", "global"}, optional (default="local")
        ``"local"`` splits each node's edges.  An undirected edge is kept if
        *either* endpoint keeps it; a directed edge belongs to its source
        only (score ``G.reverse()`` to split in-edges instead).
        ``"global"`` splits all edges of the graph at once.
    model : {"canonical", "microcanonical"}, optional (default="canonical")
        The code for the weights; see above.  The experiments of [1]_ use
        ``"microcanonical"``, which keeps an edge at most nodes even when
        the weights are pure noise (see Notes).
    at_most_half : bool, optional (default=True)
        If ``True``, a backbone holds at most half of the edges it is chosen
        from (of each node's edges with ``scope="local"``), as in Algorithm 1
        of [1]_.  If ``False``, every size is considered.  See Notes.
    unit : float, optional (default=1)
        Weight of one count: the model is applied to the counts
        ``max(round(weight / unit), 1)``.  The backbone depends on it; the
        default uses the weights themselves as counts.

    Returns
    -------
    H : graph
        A copy of *G* (same type) with a boolean ``"mdl_keep"`` edge
        attribute.  ``H.graph["mdl_description_length"]`` is the description
        length in bits, and ``H.graph["mdl_compression_ratio"]`` the inverse
        compression ratio of [1]_ (Eq. 20): the description length divided by
        that of an empty backbone (the longer of the local and the global
        one), at most 1, lower for better compression.

    Raises
    ------
    NetworkXError
        If any edge has a missing, non-numeric, non-positive or non-finite
        weight.
    NetworkXNotImplemented
        If *G* is a multigraph.
    ValueError
        If *scope* or *model* is unknown, or *unit* is not a finite number
        greater than 0.

    Warns
    -----
    UserWarning
        If a count ``weight / unit`` is not an integer, so that rounding
        changes it.  A count below 1.5 becomes 1.

    See Also
    --------
    multiple_linkage_analysis : Also chooses how many links each node keeps.
    mdl_hypergraph_backbone : A different MDL objective, for hypergraphs.
    boolean_filter : Keep the edges flagged ``mdl_keep``.

    Notes
    -----
    **Search.**  For a fixed number of backbone edges both codes are
    shortest when the backbone holds either the heaviest or the lightest
    edges, and both are symmetric in the two parts.  So the shortest
    description over *all* subsets of edges is found among the sets of the
    :math:`E_b` heaviest edges, one pass over the sorted weights, when
    :math:`E_b` runs from 0 to *E* (``at_most_half=False``).  The heavier part
    is the backbone.  If no split is shorter than none, the backbone is empty
    (never all the edges it is chosen from, which describes them equally
    well).

    ``at_most_half=True`` stops at :math:`E_b = \lfloor E/2 \rfloor`, because
    "it is arguably not meaningful to suggest that more than half of the
    edges in G have statistically significant weights" [1]_.  The result is
    then the best set of heaviest edges of that size, not always the
    shortest description: if a node has five links of weight 10 and four of
    weight 1, the shortest description separates the five from the four, and
    the best one with at most four edges in the backbone does not.  With
    ``at_most_half=False`` a node with a few unusually *light* links keeps
    all the others.

    **Ties.**  Edges of equal weight are kept or dropped together, so the
    backbone does not depend on the order of nodes or edges.  The algorithm
    of [1]_ may keep some of a group of tied edges and not others, chosen by
    the sort.  With the canonical code that was never shorter in the 4,000
    random weight lists tried; with the microcanonical code it sometimes
    is, by up to 3 bits (it keeps one of four edges of weight 100, for
    example).

    **Which model.**  The two codes agree for large degrees and strengths up
    to terms of order :math:`\log W + \log E` [1]_, but those terms decide
    the backbone of a node with few links.  The microcanonical code spends
    :math:`\log(W - E + 1)` bits on the backbone's total weight even when the
    backbone is empty and that total is known, so a backbone of one edge
    comes almost for free.  With weights drawn from one geometric
    distribution of mean 100, where there is nothing to find, it gives a
    non-empty backbone at more than 99% of nodes of degree 2 to 100, and the
    canonical code at 0% to 7% (at 7% to 28% with ``at_most_half=False``;
    400 nodes for each of six degrees).  For a node with two
    links whose total weight is above 3, the microcanonical code always keeps
    the heavier one.  The default is therefore the canonical code.

    The canonical code tends to find nothing at nodes of low degree: a node
    of degree 1 never keeps its edge, and a node of degree 3 whose other two
    links weigh 1, 10 or 100 each keeps the third only from a weight of 5,
    228 or 8,082.  An edge between two nodes of degree 1 is always dropped.

    **Undirected graphs.**  As in [1]_, an undirected edge enters the codes
    once from each endpoint, so with ``scope="global"`` *E* and *W* are twice
    the number and the total weight of the edges.

    **Comparing scopes.**  The description lengths of the two scopes of one
    model describe the same data, so the shorter one is the better model
    [1]_.  For the microcanonical local code the description length includes
    the cost of the node strengths,
    :math:`\log\binom{N + W - E - 1}{W - E}` with *N* the number of nodes that
    have an edge (Eq. 14), which does not affect the backbone.

    The weights must be counts: the backbone changes when the weights are
    rescaled.  With ``unit=u`` the result for weights ``u * n`` equals the
    result for integer weights *n*.

    **Reference implementation.**  With ``model="microcanonical"``,
    ``at_most_half=False`` and no tied weights, the backbones and compression
    ratios equal those of the author's PANINIpy package (version 1.8), except
    for undirected graphs with ``scope="global"``.  There PANINIpy may keep
    one of the two directions of the heaviest edge and not the other, which
    has a shorter microcanonical description; here both directions are kept or
    dropped together, like other tied weights.

    References
    ----------
    .. [1] Kirkley, A. (2025). Fast nonparametric inference of network
       backbones for weighted graph sparsification. *Physical Review X*, 15,
       031013. https://doi.org/10.1103/4pg6-mtmt

    Examples
    --------
    A hub with two heavy links among ten:

    >>> import networkx as nx
    >>> from nx_backbone import boolean_filter, mdl_backbone
    >>> G = nx.Graph()
    >>> G.add_weighted_edges_from(
    ...     ("hub", i, w) for i, w in enumerate([90, 80, 3, 2, 2, 1, 1, 1, 1, 1])
    ... )
    >>> H = mdl_backbone(G)
    >>> sorted(boolean_filter(H, "mdl_keep").edges("hub"))
    [('hub', 0), ('hub', 1)]
    >>> round(H.graph["mdl_compression_ratio"], 2)
    0.76

    Equal weights give an empty backbone:

    >>> nx.set_edge_attributes(G, 50, "weight")
    >>> any(keep for *_, keep in mdl_backbone(G).edges(data="mdl_keep"))
    False
    """
    if scope not in ("local", "global"):
        raise ValueError(f"scope must be 'local' or 'global', got {scope!r}")
    if model not in ("canonical", "microcanonical"):
        raise ValueError(
            f"model must be 'canonical' or 'microcanonical', got {model!r}"
        )
    _validate_unit(unit)
    H = G.copy()
    _validate_weights(H, weight)
    _warn_non_integer_counts(
        G,
        weight,
        unit,
        "mdl_backbone",
        "they are rounded to the nearest integer, and a count below 1.5 becomes 1.",
    )

    # Each node's counts: out-edges, or all edges.  An undirected edge is in the
    # lists of both endpoints.
    count = {
        u: {v: max(round(_as_count(d[weight], unit)), 1) for v, d in nbrs.items()}
        for u, nbrs in G.adj.items()
        if nbrs
    }
    everything = [n for nbrs in count.values() for n in nbrs.values()]
    canonical = model == "canonical"

    # (smallest count kept or inf, nats of the best split, nats of an empty one)
    split_all = _mdl_split(everything, canonical, at_most_half)
    split = {
        u: _mdl_split(nbrs.values(), canonical, at_most_half)
        for u, nbrs in count.items()
    }
    excess = sum(everything) - len(everything)
    linked = sum(1 for v in G if G.degree(v))
    strengths_nats = (
        0.0 if canonical or not linked else _log_binomial(linked + excess - 1, excess)
    )
    empty = max(split_all[2], strengths_nats + math.fsum(s[2] for s in split.values()))

    if scope == "global":
        nats = split_all[1]
        cutoff = dict.fromkeys(count, split_all[0])
    else:
        nats = strengths_nats + math.fsum(s[1] for s in split.values())
        cutoff = {u: s[0] for u, s in split.items()}

    directed = G.is_directed()
    for u, v, data in H.edges(data=True):
        n = count[u][v]
        data["mdl_keep"] = n >= cutoff[u] or (not directed and n >= cutoff[v])
    H.graph["mdl_description_length"] = nats / math.log(2)
    H.graph["mdl_compression_ratio"] = nats / empty if empty > 0 else 1.0
    return H


def _log_binomial(n, k):
    """Natural log of ``C(n, k)`` for integers ``0 <= k <= n``.

    ``lgamma`` alone loses all digits for a huge *n* and a small *k* (its
    value at 1e15 is about 3e16), so the ratio ``n! / (n - k)!`` is then taken
    from Stirling's series, whose error is below 3e-12.
    """
    k = min(k, n - k)
    if k == 0:
        return 0.0
    m = n - k
    if m < 1000:
        return math.lgamma(n + 1) - math.lgamma(m + 1) - math.lgamma(k + 1)
    ratio = k * math.log(n) + (m + 0.5) * math.log1p(k / m) - k
    ratio += 1 / (12 * n) - 1 / (12 * m)
    return ratio - math.lgamma(k + 1)


def _mdl_split(counts, canonical, at_most_half):
    """Best split of positive integer *counts* into backbone and rest.

    Returns ``(cutoff, nats, empty)``: the backbone is the counts of at least
    *cutoff* (``inf`` if it is empty), *nats* its description length and
    *empty* that of an empty backbone.  Only splits that keep equal counts
    together are considered; the smallest of equally short ones wins.
    """
    ordered = sorted(counts, reverse=True)
    E, W = len(ordered), sum(ordered)

    def length(e, w):
        nats = math.log(E + 1) + _log_binomial(E, e)
        if canonical:
            nats += math.log(w + 1) + _log_binomial(w, e)
            nats += math.log(W - w + 1) + _log_binomial(W - w, E - e)
        else:
            nats += math.log(W - E + 1)
            if e > 0:
                nats += _log_binomial(w - 1, e - 1)
            if e < E:
                nats += _log_binomial(W - w - 1, E - e - 1)
        return nats

    empty = best = length(0, 0)
    cutoff = math.inf
    w = 0
    for e, n in enumerate(ordered[: E // 2 if at_most_half else E], 1):
        w += n
        if e < E and ordered[e] == n:
            continue  # would split a group of equal counts
        nats = length(e, w)
        if nats < best - 1e-9 - 1e-12 * best:  # an equal length is a tie
            best, cutoff = nats, n
    return cutoff, best, empty


# =====================================================================
# 7. Polya filter -- Marcaccioli & Livan (2019)
# =====================================================================


@not_implemented_for("multigraph")
@_dispatchable(edge_attrs="weight")
@ignore_self_loops(polya_pvalue=1.0)
def polya_filter(
    G: nx.Graph,
    weight: str = "weight",
    a: float | None = None,
    approximate: bool | None = None,
) -> nx.Graph:
    r"""Compute Pólya filter p-values for each edge.

    The Pólya filter [1]_ tests each edge's weight against a null model in
    which a node hands out its strength over its links through a Pólya urn,
    a self-reinforcing process: every unit of weight placed on a link makes
    the next unit more likely to land on the same link.  The reinforcement
    parameter *a* sets how much heterogeneity the null model tolerates.

    From the viewpoint of a node with degree *k* and strength *s*, the
    weight of one of its links follows a beta-binomial distribution with
    *s* draws and shape parameters :math:`1/a` and :math:`(k-1)/a`
    (Eq. (1) of [1]_):

    .. math::

        P(w \mid k, s, a) = \binom{s}{w}
        \frac{B\left(\frac{1}{a} + w, \frac{k-1}{a} + s - w\right)}
        {B\left(\frac{1}{a}, \frac{k-1}{a}\right)},

    which is the Pólya urn that starts with one red ball and *k* - 1 black
    balls and adds *a* balls of the drawn color after each of the *s*
    draws.  The p-value is the upper tail (Eq. (2) of [1]_)

    .. math::

        \pi_P(w \mid k, s, a) = 1 - \sum_{x=0}^{w-1} P(x \mid k, s, a).

    At ``a=0`` the urn draws with simple replacement and the null is the
    binomial distribution with *s* trials and success probability *1/k*.

    Each edge is tested from both of its endpoints and ``polya_pvalue`` is
    the smaller of the two p-values: [1]_ keeps a link when at least one of
    its p-values is significant.  For a directed edge (u, v) the two tests
    use the out-degree and out-strength of *u* and the in-degree and
    in-strength of *v* (Supplementary Note 2 of [1]_).

    Self-loops join no two nodes: they are left out of the calculation and
    get a p-value of 1.

    Parameters
    ----------
    G : networkx.Graph or networkx.DiGraph
        A NetworkX graph.
    weight : string, optional (default="weight")
        Edge attribute key used as the weight.  All weights must be positive.
        Integer weights (counts) are tested exactly; see *approximate*.
    a : float or None, optional (default=None)
        Reinforcement parameter, ``a >= 0``.  ``a=1`` is close to the
        disparity filter, larger values give sparser backbones.  If ``None``,
        *a* is set to its maximum-likelihood estimate :math:`a_{ML}`
        (Supplementary Note 5 of [1]_), which needs integer weights.
    approximate : bool or None, optional (default=None)
        If ``False``, compute the exact p-values of Eq. (2), which needs
        integer weights.  If ``True``, use their limit for large strengths (see
        Notes), which needs ``a > 0``.  If ``None``, use the exact p-values when
        every weight is an integer and the limit otherwise.  The exact p-values
        take time in proportion to the node strengths; use ``True`` when these
        are many millions.

    Returns
    -------
    H : graph
        A copy of *G* (same type) with a ``"polya_pvalue"`` edge attribute.
        ``H.graph["polya_a"]`` holds the value of *a* used (the estimate
        when ``a=None``; ``nan`` if no endpoint has degree above 1, in
        which case every p-value is 1 whatever *a* is).

    Raises
    ------
    NetworkXError
        If any edge has a missing, non-numeric, non-positive or non-finite
        weight, or if
        a weight is not an integer when ``approximate=False`` or ``a=None``.
    NetworkXNotImplemented
        If *G* is a multigraph.
    ValueError
        If *a* is negative or not finite, if *approximate* is not ``None``,
        ``True`` or ``False``, or if ``approximate=True`` with ``a=0``.

    See Also
    --------
    disparity_filter : Large-strength limit of the Pólya filter at ``a=1``.
    threshold_filter : Keep edges whose p-value is below a threshold.

    Notes
    -----
    **Choosing a.**  [1]_ gives three criteria: sweeping *a* until the
    backbone reaches a target sparsity (backbones shrink monotonically as
    *a* grows, Eq. (3)), maximum likelihood, and a salience-based optimum.
    The default is the maximum-likelihood one, the only one that needs no
    further choice.  It maximizes the log-likelihood of Eq. (15) in the
    Supplementary Information of [1]_,

    .. math::

        \mathcal{L}(a) = \sum_{i,j} \log P(w_{ij} \mid k_i, s_i, a),

    over :math:`a \in [0, \infty)`, summing over every link from each of its
    endpoints.  The maximum is bracketed on a log-spaced grid from
    :math:`10^{-4}` to :math:`10^{4}` and refined by solving the score
    equation (16) of the Supplementary Information with Brent's method.  An
    endpoint of degree 1 contributes nothing to the likelihood
    (:math:`P = 1`).  For a directed graph Eq. (15) is applied as written to
    the non-symmetric weight matrix, that is with out-degrees and
    out-strengths; [1]_ does not spell out the directed likelihood.

    **Non-integer weights.**  Eq. (1) is defined for integer weights only.
    For other weights, the p-value is its limit for a large strength
    (:math:`s \gg k/a`), where the share *w/s* that the urn gives to one link
    follows a beta distribution with parameters :math:`1/a` and
    :math:`(k-1)/a`:

    .. math::

        \pi_P(w \mid k, s, a) \approx
        1 - I_{w/s}\left(\frac{1}{a}, \frac{k-1}{a}\right),

    with *I* the regularized incomplete beta function.  This is the test of
    :func:`disparity_filter` with the same *a*, and at ``a=1`` it is
    :math:`(1 - w/s)^{k-1}`.  It tests the rate of interaction *w/s* and not the
    weight itself, so the unit of the weights does not matter.  The exact test
    also allows for the chance in a small number of interactions, so it keeps
    fewer edges if the strengths are small.  With *a* fitted to Les Misérables,
    the exact test keeps 12 edges at 0.05 and the limit 25; with all counts
    multiplied by 100, both keep 25.

    [1]_ simplifies the limit further, in Eq. (6), which also needs
    :math:`w \gg 1` and a small share.  That formula is not used here, because
    with :math:`a < 1` it goes to 0 for the *smallest* weights and would keep the
    weakest edges.

    **Degree-1 endpoints.**  An endpoint of degree 1 holds all of its
    strength on the one link, so its p-value is 1 and the edge is tested
    from the other endpoint only, as [1]_ prescribes.

    **Multiple testing.**  [1]_ applies a Bonferroni correction over
    :math:`L = 2m` tests for *m* undirected links, i.e. it keeps a link when
    ``polya_pvalue < alpha / (2 * m)``.  ``threshold_filter(..., mtc=...)``
    corrects over the *m* edge p-values instead.

    [1]_ defines only this upper-tail test, so there is no ``signed``
    variant.

    References
    ----------
    .. [1] Marcaccioli, R., & Livan, G. (2019). A Pólya urn approach to
       information filtering in complex networks. *Nature Communications*,
       10, 745. https://doi.org/10.1038/s41467-019-08667-3

    Examples
    --------
    The toy network of Fig. 1 of [1]_: node A has degree 3 and strength 4,
    and its link to B has weight 2.  At ``a=1`` the p-value is 6/15.

    >>> import networkx as nx
    >>> from nx_backbone import polya_filter, threshold_filter
    >>> G = nx.Graph()
    >>> G.add_weighted_edges_from([("A", "B", 2), ("A", "C", 1), ("A", "D", 1)])
    >>> H = polya_filter(G, a=1)
    >>> round(H["A"]["B"]["polya_pvalue"], 12)
    0.4

    With ``a=None`` the reinforcement parameter is fitted by maximum
    likelihood:

    >>> G = nx.les_miserables_graph()
    >>> H = polya_filter(G)
    >>> round(H.graph["polya_a"], 4)
    0.3397
    >>> backbone = threshold_filter(H, "polya_pvalue", 0.05, mode="below")
    >>> backbone.number_of_edges() <= H.number_of_edges()
    True
    """
    if approximate not in (None, True, False):
        raise ValueError(
            f"approximate must be None, True or False, got {approximate!r}."
        )
    if a is not None:
        a = float(a)
        if not (0.0 <= a < math.inf):
            raise ValueError(f"a must be a finite number >= 0, got {a!r}.")

    H = G.copy()
    _validate_weights(H, weight)
    integer = all(float(d[weight]).is_integer() for _, _, d in H.edges(data=True))
    if approximate is None:
        approximate = not integer
    if not integer and (approximate is False or a is None):
        why = "approximate=False" if approximate is False else "a=None"
        raise nx.NetworkXError(
            f"polya_filter with {why} needs integer weights (Eq. (1) of "
            "Marcaccioli & Livan, 2019, is defined for counts); pass a "
            "value for a and approximate=None or True."
        )
    if approximate and a == 0.0:
        raise ValueError("approximate=True needs a > 0.")

    def num(w):
        return int(w) if integer else float(w)

    # Two tests per edge: (k, s) of the endpoint the test is run from.
    directed = G.is_directed()
    k_u, k_v = (G.out_degree, G.in_degree) if directed else (G.degree, G.degree)  # type: ignore[attr-defined]
    s_u: dict[Hashable, float] = {}
    s_v: dict[Hashable, float] = {}
    for u, v, d in H.edges(data=True):
        w = num(d[weight])
        s_u[u] = s_u.get(u, 0) + w
        s_v[v] = s_v.get(v, 0) + w
    if not directed:
        for node, val in s_v.items():
            s_u[node] = s_u.get(node, 0) + val
        s_v = s_u
    tests = [
        (
            (num(d[weight]), k_u[u], s_u[u]),
            (num(d[weight]), k_v[v], s_v[v]),
        )
        for u, v, d in H.edges(data=True)
    ]

    if a is None:
        # Eq. (15) sums over the rows of the weight matrix: both endpoints of
        # an undirected link, the source (out-) side of a directed one.
        rows = [t for pair in tests for t in (pair if not directed else pair[:1])]
        a = _polya_ml_estimate([t for t in rows if t[1] > 1])
        if approximate and a == 0.0:
            raise ValueError(
                "The maximum-likelihood estimate of a is 0, where "
                "approximate=True is undefined; use approximate=False."
            )
    H.graph["polya_a"] = a

    informative = {t for pair in tests for t in pair if t[1] > 1}
    if approximate:
        pvalue = {t: _polya_approx_pvalue(*t, a) for t in informative}
    else:
        pvalue = _polya_exact_pvalues(informative, a)

    for (t_u, t_v), (_, _, data) in zip(tests, H.edges(data=True), strict=True):
        data["polya_pvalue"] = min(pvalue.get(t_u, 1.0), pvalue.get(t_v, 1.0))
    return H


# Below this a, the beta-binomial is computed as a product over the urn's draws.
_POLYA_SMALL_A = 1e-4


def _polya_logpmf(x, k, s, a):
    """Log of Eq. (1) of Marcaccioli & Livan (2019) at array *x*; binomial at a=0."""
    import numpy as np
    from scipy.special import betaln, gammaln

    log_binom = gammaln(s + 1) - gammaln(x + 1) - gammaln(s - x + 1)
    if a < _POLYA_SMALL_A:
        logpmf = log_binom + x * np.log(1.0 / k) + (s - x) * np.log1p(-1.0 / k)
        if a > 0:
            # For small a the beta functions below are huge and cancel.  Their
            # ratio is a product over the draws of an urn that starts with 1
            # and k - 1 balls and gains a after each draw; dividing it by the
            # binomial term leaves factors 1 + a i, 1 + a i / (k - 1) and
            # 1 + a i / k.
            i = np.arange(int(s), dtype=float)
            red, black, both = (
                np.concatenate([[0.0], np.cumsum(np.log1p(i * (a / m)))])
                for m in (1.0, k - 1.0, k)
            )
            n = x.astype(np.int64)
            logpmf += red[n] + black[int(s) - n] - both[-1]
        return logpmf
    alpha, beta = 1.0 / a, (k - 1) / a
    return log_binom + betaln(alpha + x, beta + s - x) - betaln(alpha, beta)


# Terms of the exact tail held in memory at once (8 MB per array).
_POLYA_BLOCK = 1_000_000


def _polya_exact_pvalues(tests, a):
    """Eq. (2) for every ``(w, k, s)`` test, one tail sum per distinct (k, s)."""
    import numpy as np

    by_node = {}
    for w, k, s in tests:
        by_node.setdefault((k, s), []).append(w)
    pvalue = {}
    for (k, s), ws in by_node.items():
        todo = sorted(ws)
        # Upper tail P(X >= w) summed from the smallest terms up, in logs, and in
        # blocks, because s can be larger than an array that fits in memory.
        total = np.empty(0)
        high = int(s)
        while todo:
            low = max(int(todo[0]), high - _POLYA_BLOCK + 1)
            logpmf = _polya_logpmf(np.arange(high, low - 1, -1, dtype=float), k, s, a)
            tail = np.logaddexp.accumulate(np.concatenate([total, logpmf]))
            tail = tail[len(total) :]
            while todo and todo[-1] >= low:
                w = todo.pop()
                pvalue[(w, k, s)] = min(float(np.exp(tail[high - int(w)])), 1.0)
            total = tail[-1:]
            high = low - 1
    return pvalue


def _polya_approx_pvalue(w, k, s, a):
    """Upper tail of the share *w/s*, which is Beta(1/a, (k-1)/a) for a large *s*."""
    from scipy.special import betainc

    # From the share of the other links: 1 - w / s can round to 0 when w is large.
    return float(betainc((k - 1) / a, 1.0 / a, max(s - w, 0.0) / s))


def _polya_ml_estimate(rows):
    """Maximum-likelihood *a* (Supplementary Note 5 of Marcaccioli & Livan, 2019).

    *rows* are the ``(w, k, s)`` terms of Eq. (15) with ``k > 1``.  Returns
    ``nan`` when there are none (the likelihood does not depend on *a*).
    """
    import numpy as np
    from scipy.optimize import brentq, minimize_scalar
    from scipy.special import betaln, digamma

    if not rows:
        return math.nan
    # Distinct terms in sorted order: the sums do not depend on edge order.
    terms, counts = np.unique(np.array(rows, dtype=float), axis=0, return_counts=True)
    w, k, s = terms.T

    def loglik(a):
        # Eq. (15) without the binomial coefficient, which does not depend on a.
        if a == 0:
            ll = w * np.log(1.0 / k) + (s - w) * np.log1p(-1.0 / k)
        else:
            ll = betaln(1 / a + w, (k - 1) / a + s - w) - betaln(1 / a, (k - 1) / a)
        return float(np.dot(counts, ll))

    def score(a):
        # Left-hand side of Eq. (16), which equals a**2 * dL/da.
        lhs = (
            -(k - 1) * digamma((k + a * s - a * w - 1) / a)
            + k * digamma(k / a + s)
            + (k - 1) * digamma((k - 1) / a)
            - k * digamma(k / a)
            - digamma(w + 1 / a)
            + digamma(1 / a)
        )
        return float(np.dot(counts, lhs))

    grid = np.logspace(-4, 4, 81)
    values = [loglik(x) for x in grid]
    i = int(np.argmax(values))
    if i == len(grid) - 1:
        warnings.warn(
            "polya_filter: the likelihood of a is still increasing at "
            f"a = {grid[-1]:g}; using that value.",
            RuntimeWarning,
            stacklevel=_external_stacklevel(),
        )
        return float(grid[-1])
    if i == 0:
        # Maximum in [0, 1e-4]: compare the a = 0 (binomial) end with the
        # best interior point.
        res = minimize_scalar(
            lambda x: -loglik(x),
            bounds=(0.0, grid[1]),
            method="bounded",
            options={"xatol": 1e-12},
        )
        return 0.0 if loglik(0.0) >= -res.fun else float(res.x)
    lo, hi = grid[i - 1], grid[i + 1]
    if score(lo) > 0 > score(hi):
        return float(brentq(score, lo, hi, xtol=1e-14, rtol=1e-12))
    res = minimize_scalar(
        lambda t: -loglik(math.exp(t)),
        bounds=(math.log(lo), math.log(hi)),
        method="bounded",
        options={"xatol": 1e-12},
    )
    return float(math.exp(res.x))


# =====================================================================
# 8. GloSS filter -- Radicchi, Ramasco & Fortunato (2011)
# =====================================================================


@not_implemented_for("multigraph")
@_dispatchable(edge_attrs="weight")
def gloss_filter(
    G: nx.Graph, weight: str = "weight", resolution: float | None = None
) -> nx.Graph:
    r"""Compute Global Statistical Significance (GloSS) p-values for each edge.

    The GloSS filter [1]_ tests every edge weight against a *global* null
    model: the topology of *G* is kept as it is and every edge draws its
    weight independently from :math:`P_{obs}(w)`, the empirical
    distribution of all the edge weights of *G*.  The test of edge
    :math:`(i, j)` conditions on the degrees :math:`k_i, k_j` and strengths
    :math:`s_i, s_j` of its endpoints.  The weights of the other
    :math:`k_i - 1` edges of *i* must add up to :math:`s_i - w`, and those of
    *j* to :math:`s_j - w`, so the weight of :math:`(i, j)` has the
    posterior (Eqs. 1-2 of [1]_)

    .. math::

        P(w \mid s_i, k_i, s_j, k_j) \propto
        P_{obs}(w)\, F(s_i - w, k_i - 1)\, F(s_j - w, k_j - 1),

    where :math:`F(s, k)` is the probability that *k* independent draws from
    :math:`P_{obs}` sum to *s*, the *k*-fold convolution of
    :math:`P_{obs}` (Eq. 3; :math:`F(s, 0)` is 1 at :math:`s = 0` and 0
    elsewhere).  The p-value is the posterior probability of a weight at
    least as large as the observed one (Eq. 4):

    .. math::

        \alpha_{ij} = \frac{\sum_{w \geq w_{ij}} P_{obs}(w)\,
                            F(s_i - w, k_i - 1)\, F(s_j - w, k_j - 1)}
                           {\sum_{w} P_{obs}(w)\,
                            F(s_i - w, k_i - 1)\, F(s_j - w, k_j - 1)}.

    For a directed edge :math:`i \to j` the source's out-degree and
    out-strength replace :math:`k_i, s_i`, and the target's in-degree and
    in-strength replace :math:`k_j, s_j`, as in [1]_.  The p-values are
    computed from these formulas; nothing is simulated.

    Parameters
    ----------
    G : networkx.Graph or networkx.DiGraph
        A NetworkX graph.
    weight : string, optional (default="weight")
        Edge attribute key used as the weight.  All weights must be positive.
        They are read as 64-bit floats, so whole numbers above ``2**53``
        (about 9e15) are rounded.
    resolution : float or None, optional (default=None)
        Spacing of the lattice on which the weights are placed to compute
        the convolutions.  If ``None``, integer weights use the largest
        spacing that represents them exactly (the greatest common divisor of
        their differences from the smallest weight), and other weights use
        the smallest gap between two distinct weights, as in Appendix A of
        [1]_ (weights that differ by a relative 1e-9 or less, such as 0.3
        and ``0.1 + 0.2``, count as equal).  A coarser lattice is faster but rounds the weights more.

    Returns
    -------
    H : graph
        A copy of *G* (same type) with ``"gloss_pvalue"`` added as an edge
        attribute.

    Raises
    ------
    NetworkXError
        If any edge has a missing, non-numeric, non-positive or non-finite
        weight.
    NetworkXNotImplemented
        If *G* is a multigraph.  Collapse parallel edges first with
        :func:`~nx_backbone.multigraph_to_weighted`.
    ValueError
        If *resolution* is not a positive finite number, or if the lattice
        it implies (or the default one) is too fine to compute with; the
        message suggests a coarser *resolution*.

    See Also
    --------
    threshold_filter : Keep edges whose p-value is below a threshold.
    disparity_filter : Local null model that tests each node's edges.

    Notes
    -----
    In a simple graph the other edges of *i* and the other edges of *j* are
    disjoint sets, so :math:`\alpha_{ij}` is exactly the probability, under
    the null model, that edge :math:`(i, j)` gets a weight of at least
    :math:`w_{ij}` given the strengths of its endpoints.  The tail includes
    the observed weight, which makes it a valid p-value for discrete
    weights.  If an endpoint has degree 1, its strength fixes the weight of
    the edge (Sec. II A of [1]_) and the p-value is 1.  Self-loops are left
    out of the null model (of :math:`P_{obs}`, the degrees and the
    strengths) and get a p-value of 1.

    The weights are placed on the lattice :math:`w_{min} + n\,\delta` before
    convolving.  Every endpoint has a fixed number of free weights, so
    shifting all weights by the same constant only shifts each
    :math:`F(s, k)` by a known amount and leaves :math:`\alpha_{ij}`
    unchanged; integer weights are therefore represented exactly.
    Non-integer weights are rounded to the nearest lattice point, which
    approximates the p-values as the binning in [1]_ does.

    [1]_ evaluates the convolutions with fast Fourier transforms.  FFT
    round-off is absolute, about :math:`10^{-16}` times the largest
    probability, while the probabilities that matter for an endpoint whose
    strength is far from typical can be much smaller than that.  This
    implementation convolves directly instead, rescaling at every step and
    recomputing in log space any probability too small for that, so every
    term keeps full relative precision for any degree.  It takes
    :math:`O(k_{max}^2 L^2)` time, where *L* is the number of lattice steps
    between the smallest and the largest weight; pass a coarser
    *resolution* to reduce *L*.

    References
    ----------
    .. [1] Radicchi, F., Ramasco, J. J., & Fortunato, S. (2011).
       Information filtering in complex weighted networks.
       *Physical Review E*, 83(4), 046101.

    Examples
    --------
    >>> import networkx as nx
    >>> from nx_backbone import gloss_filter, threshold_filter
    >>> G = nx.les_miserables_graph()
    >>> H = gloss_filter(G)
    >>> backbone = threshold_filter(H, "gloss_pvalue", 0.05, mode="below")
    >>> backbone.number_of_edges() <= H.number_of_edges()
    True

    An edge whose endpoint has degree 1 is fully determined by that
    endpoint's strength, so its p-value is 1:

    >>> P = nx.path_graph(3)
    >>> nx.set_edge_attributes(P, {(0, 1): 1, (1, 2): 3}, "weight")
    >>> gloss_filter(P)[0][1]["gloss_pvalue"]
    1.0
    """
    if resolution is not None and not (0 < resolution < math.inf):
        raise ValueError(
            f"resolution must be a positive finite number, got {resolution!r}."
        )
    H = G.copy()
    _validate_weights(H, weight)
    for _, _, data in nx.selfloop_edges(H, data=True):
        data["gloss_pvalue"] = 1.0
    edges = [(u, v) for u, v in H.edges() if u != v]
    if not edges:
        return H

    import numpy as np

    w = np.array([H[u][v][weight] for u, v in edges], dtype=float)
    x = _gloss_lattice(w, resolution)
    values, counts = np.unique(x, return_counts=True)
    logp = np.log(counts / counts.sum())

    # Each edge (u, v) is tested from a row for u and a row for v.  A row
    # holds the degree and lattice strength of a node (undirected), or of its
    # out-side (rows 0..n-1) or in-side (rows n..2n-1) in a directed graph.
    index = {node: i for i, node in enumerate(H)}
    n = len(index)
    a = np.array([index[u] for u, _ in edges])
    b = np.array([index[v] for _, v in edges])
    if H.is_directed():
        b += n
    n_rows = 2 * n if H.is_directed() else n
    degree = np.bincount(np.concatenate([a, b]), minlength=n_rows)
    strength = np.zeros(n_rows, dtype=np.int64)
    np.add.at(strength, a, x)
    np.add.at(strength, b, x)
    _check_gloss_lattice(w, int(values[-1]), int(degree.max()) - 1)

    # log F(s_r - w, k_r - 1) for every row r and every distinct weight w.
    log_f = _gloss_log_windows(degree - 1, strength, values, logp)

    pos = np.searchsorted(values, x)
    pvals = np.empty(len(edges))
    chunk = max(1, 2**22 // len(values))
    for start in range(0, len(edges), chunk):
        sl = slice(start, start + chunk)
        terms = logp + log_f[a[sl]] + log_f[b[sl]]
        # tail[:, t] = log of the sum of exp(terms[:, t:]) (Eq. 4 numerator).
        tail = np.logaddexp.accumulate(terms[:, ::-1], axis=1)[:, ::-1]
        num = tail[np.arange(len(tail)), pos[sl]]
        pvals[sl] = np.exp(num - tail[:, 0])
    np.clip(pvals, 0.0, 1.0, out=pvals)

    for (u, v), p in zip(edges, pvals):
        H[u][v]["gloss_pvalue"] = float(p)
    return H


def _gloss_null(G, rng, weight="weight"):
    """Yield networks from the null of :func:`gloss_filter`.

    The links of *G*, each with a weight drawn from all the observed weights.
    """
    _validate_weights(G, weight)
    links = [(u, v) for u, v in G.edges() if u != v]
    weights = [G[u][v][weight] for u, v in links]
    loops = [(u, u, G[u][u][weight]) for u in nx.nodes_with_selfloops(G)]
    while True:
        drawn = rng.integers(len(links), size=len(links)).tolist() if links else []
        edges = [(u, v, weights[k]) for (u, v), k in zip(links, drawn, strict=True)]
        yield _simulated_graph(G, edges + loops, weight, 1)


def _gloss_lattice(w, resolution):
    """Integer lattice coordinates ``round((w - min(w)) / resolution)``.

    With ``resolution=None``, integer weights use the gcd of their offsets
    from the minimum (exact); other weights use the smallest gap between
    distinct weights (Radicchi et al., 2011, Appendix A), where weights within
    a relative 1e-9 of the next smaller one are not distinct.
    """
    import numpy as np

    offset = w - w.min()
    if not offset.any():
        return np.zeros(len(w), dtype=np.int64)
    if resolution is None:
        if np.all(w == np.floor(w)) and w.max() < 2**53:
            ints = offset.astype(np.int64)
            return ints // np.gcd.reduce(ints)
        distinct, group = np.unique(w, return_inverse=True)
        gaps = np.diff(distinct)
        new = np.concatenate([[True], gaps > _GLOSS_SAME * distinct[1:]])
        if new.sum() == 1:
            return np.zeros(len(w), dtype=np.int64)
        distinct = distinct[new]
        resolution = float(np.diff(distinct).min())
        offset = (distinct - distinct[0])[(np.cumsum(new) - 1)[group.reshape(-1)]]
    if offset.max() / resolution >= 2**53:
        raise ValueError(_gloss_lattice_message(offset.max() / resolution))
    return np.floor(offset / resolution + 0.5).astype(np.int64)


# Weights that differ by at most this relative amount are equal up to rounding.
_GLOSS_SAME = 1e-9
# Limits on the lattice: length of the longest probability array, and number
# of multiplications of all convolutions together.
_GLOSS_MAX_LENGTH = 1 << 28
_GLOSS_MAX_WORK = 10**14


def _gloss_lattice_message(steps):
    return (
        f"gloss_filter: the weights span {steps:.3g} lattice steps, too many "
        "to convolve; pass a coarser resolution= (its cost grows with the "
        "square of the number of steps between the smallest and largest weight)."
    )


def _check_gloss_lattice(w, steps, free):
    """Raise if convolving up to *free* weights on *steps* steps is infeasible."""
    if free < 2:
        return  # nothing to convolve
    length = free * steps
    if length > _GLOSS_MAX_LENGTH or length * (free - 1) * steps > 2 * _GLOSS_MAX_WORK:
        raise ValueError(_gloss_lattice_message(steps))


def _gloss_log_windows(free, strength, values, logp):
    """``log F(strength[r] - values[u], free[r])`` for every row *r* and *u*.

    ``F(., d)`` is the d-fold convolution of the lattice pmf ``exp(logp)``
    supported on ``values``, kept in log space and built one convolution at a
    time.  Each step convolves directly (no FFT, so every output has full
    relative precision) after scaling by the maximum; outputs below
    ``_GLOSS_TINY`` of that maximum, where underflow could have cost precision,
    are recomputed as log-sum-exps.  Rows with ``free < 0`` stay at ``-inf``.
    """
    import numpy as np

    out = np.full((len(free), len(values)), -np.inf)
    active = np.flatnonzero(free >= 0)
    if active.size == 0:
        return out
    order = active[np.argsort(free[active], kind="stable")]
    d_max = int(free[order[-1]])
    if d_max < 2:
        # At most one free weight: no convolution, and the grid can be huge.
        rest = strength[active, None] - values
        at = np.minimum(np.searchsorted(values, rest), len(values) - 1)
        one = np.where(values[at] == rest, logp[at], -np.inf)
        none = np.where(rest == 0, 0.0, -np.inf)
        out[active] = np.where(free[active, None] == 0, none, one)
        return out
    bounds = np.searchsorted(free[order], np.arange(d_max + 2))
    pmf = np.zeros(int(values[-1]) + 1)
    pmf[values] = np.exp(logp)
    chunk = max(1, 2**22 // len(values))
    log_f = np.zeros(1)  # F(., 0): all the mass at 0
    for d in range(d_max + 1):
        if d:
            top = log_f.max()
            conv = np.convolve(np.exp(log_f - top), pmf)
            with np.errstate(divide="ignore"):
                nxt = np.log(conv) + top
            bad = np.flatnonzero(conv < _GLOSS_TINY)
            for i in range(0, len(bad), chunk):
                pos = bad[i : i + chunk]
                terms = _gloss_lookup(log_f, pos[:, None] - values) + logp
                nxt[pos] = np.logaddexp.reduce(terms, axis=1)
            log_f = nxt
        rows = order[bounds[d] : bounds[d + 1]]
        if rows.size:
            out[rows] = _gloss_lookup(log_f, strength[rows, None] - values)
    return out


# Relative size below which a directly convolved probability is recomputed in
# log space: far above the ~1e-308 at which the scaled inputs underflow.
_GLOSS_TINY = 1e-250


def _gloss_lookup(log_f, idx):
    """``log_f[idx]``, with ``-inf`` where *idx* is outside the array."""
    import numpy as np

    ok = (idx >= 0) & (idx < len(log_f))
    return np.where(ok, log_f[np.clip(idx, 0, len(log_f) - 1)], -np.inf)


# Short names of the same functions.
disparity = disparity_filter
mlf = marginal_likelihood_filter
lans = lans_filter


_COMPLEXITY = {
    "disparity_filter": {
        "time": "O(n + m)",
        "space": "O(n + m)",
        "notes": (
            "n=|V|, m=|E|. a != 1 adds one incomplete beta function per "
            "distinct endpoint test; a='ml' adds O(n) per likelihood "
            "evaluation. missing_as_zero=True adds O(n^2) time and space."
        ),
    },
    "noise_corrected_filter": {
        "time": "O(n + m)",
        "space": "O(n + m)",
        "notes": "n=|V|, m=|E|. missing_as_zero=True adds O(n^2) time and space.",
    },
    "marginal_likelihood_filter": {
        "time": "O(n + m)",
        "space": "O(n + m)",
        "notes": "n=|V|, m=|E|. missing_as_zero=True adds O(n^2) time and space.",
    },
    "hypergeometric_filter": {
        "time": "O(I * (n + B) + m * T)",
        "space": "O(n + m + B)",
        "notes": (
            "n=|V|, m=|E|, B=group pairs with edges, I=iterations of the "
            "strength fit (none with self_loops=True), T=terms of a tail sum, "
            "at most about 2e4. "
            "missing_as_zero=True adds O(n^2) time and space."
        ),
    },
    "covariate_filter": {
        "time": "O(I * (n + k)^3)",
        "space": "O(k * n^2)",
        "notes": (
            "k=covariates, I=Newton iterations; twice as many node effects for "
            "directed graphs."
        ),
    },
    "ecm_filter": {
        "time": "O(I * C^2 + n log n + m)",
        "space": "O(C^2 + n + m)",
        "notes": (
            "C=distinct (degree, strength) classes (directed: (k_out, s_out, "
            "k_in, s_in)), I=Newton iterations; a dense O(C^3) Newton solve "
            "is used up to 4000 parameters, Newton-CG above. "
            "missing_as_zero=True adds O(n^2) time and space."
        ),
    },
    "direction_filter": {
        "time": "O(I * (n + m))",
        "space": "O(n + m)",
        "notes": "n=|V|, m=|E|, I=conjugate-gradient iterations, summed over the Newton steps.",
    },
    "lans_filter": {
        "time": "O(m log n)",
        "space": "O(n + m)",
        "notes": "Worst-case over node-local sorted edge-weight lookups. missing_as_zero=True adds O(n^2) time and space.",
    },
    "multiple_linkage_analysis": {
        "time": "O(m log n)",
        "space": "O(n + m)",
        "notes": "Dominated by sorting each node's link weights (or lans_filter).",
    },
    "mdl_backbone": {
        "time": "O(m log m)",
        "space": "O(n + m)",
        "notes": "Dominated by sorting the weights.",
    },
    "polya_filter": {
        "time": "O(n + m + S)",
        "space": "O(n + m + s_max)",
        "notes": "S=sum of distinct node strengths (exact tails); "
        "a=None adds O(m) per likelihood evaluation.",
    },
    "gloss_filter": {
        "time": "O(k_max^2 * L^2 + m * u)",
        "space": "O(k_max * L + n * u + m)",
        "notes": (
            "k_max=max degree, L=lattice steps spanned by the weights, "
            "u=distinct weights."
        ),
    },
    "disparity": {
        "time": "O(n + m)",
        "space": "O(n + m)",
        "notes": "Alias for disparity_filter. missing_as_zero=True adds O(n^2) time and space.",
    },
    "mlf": {
        "time": "O(n + m)",
        "space": "O(n + m)",
        "notes": "Alias for marginal_likelihood_filter. missing_as_zero=True adds O(n^2) time and space.",
    },
    "lans": {
        "time": "O(m log n)",
        "space": "O(n + m)",
        "notes": "Alias for lans_filter. missing_as_zero=True adds O(n^2) time and space.",
    },
}

append_complexity_docstrings(globals(), _COMPLEXITY)
