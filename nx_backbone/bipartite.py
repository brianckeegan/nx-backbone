"""
Bipartite projection backbone methods.

These methods operate on bipartite networks and extract significant edges
in the one-mode projection among "agent" nodes.

Every function accepts either an undirected bipartite NetworkX graph ``B``
with its agent nodes, or an agents x artifacts incidence matrix (a NumPy
array, a SciPy sparse array or matrix, or a pandas ``DataFrame``) with
optional ``agent_labels`` / ``artifact_labels``, as R ``backbone`` does.
Internally the incidence is kept as a SciPy CSR sparse array and agent
co-occurrences are computed with sparse products, one block of agent rows at
a time, so no dense agents x agents matrix is ever formed.

Methods
-------
simple_projection
    Shared-neighbor (co-occurrence count) projection.
hyper_projection
    Hyperbolic projection, ``1 / d(z)`` per shared artifact (or Newman's
    ``1 / (d(z) - 1)`` with ``newman=True``).
probs_projection
    ProbS (mass-diffusion) random-walk projection.
ycn_projection
    YCN stationary random-walk flow projection.
sdsm
    Stochastic Degree Sequence Model (Neal 2014).
fdsm
    Fixed Degree Sequence Model (Neal et al. 2021).
fixedfill, fixedrow, fixedcol
    Fixed fill / row / column null models (Neal et al. 2021).
transitivity_filter
    Bipartite clustering of the agents against random bipartite graphs
    (Ramirez et al. 2026).  The result is bipartite, not a projection.
hierarchical_backbone
    Directed edges from general to specific agents (Jo et al. 2020).
"""

from __future__ import annotations

import inspect
import itertools
import sys
import warnings
from typing import TYPE_CHECKING, Any, Literal, NamedTuple, cast, overload

import networkx as nx

from nx_backbone._docstrings import append_complexity_docstrings
from nx_backbone._params import check_alpha, check_solver, no_effect
from nx_backbone._typing import as_generator

if TYPE_CHECKING:
    from collections.abc import Hashable, Iterable, Sequence

    import numpy as np
    import numpy.typing as npt

    from nx_backbone._typing import GraphInput, IdentityDecorator, Seed

__all__ = [
    # Bipartite projection methods
    "simple_projection",
    "hyper_projection",
    "probs_projection",
    "ycn_projection",
    "bipartite_projection",
    # Projection methods
    "sdsm",
    "fdsm",
    "fixedfill",
    "fixedrow",
    "fixedcol",
    # Without a projection
    "transitivity_filter",
    # Directed
    "hierarchical_backbone",
    # Utilities
    "bicm",
    "fastball",
    # High-level wrappers
    "backbone_from_projection",
    "backbone_from_weighted",
    "backbone_from_unweighted",
    "backbone",
]

# Agent-pair cells evaluated per block of agent rows (8 MB per float64 array);
# bounds the memory used for co-occurrence counts, weights and p-values.
_MAX_BLOCK_CELLS = 1 << 20

# Default Monte Carlo samples of fdsm (and of method="fdsm" in the wrappers).
_FDSM_TRIALS = 1000
# Defaults of fdsm(refine="splitting"): particles, survival fraction per
# level, and the largest plain Monte Carlo count of a refined pair.
_REFINE_PARTICLES = 1000
_REFINE_LEVEL_FRAC = 0.1
_REFINE_MAX_COUNT = 2

# Method names of backbone_from_weighted: every weighted scorer with p-values
# that needs no further input, by its function name, and two without p-values.
_WEIGHTED_METHODS = {
    "disparity": "disparity_filter",
    "disparity_filter": "disparity_filter",
    "mlf": "marginal_likelihood_filter",
    "marginal_likelihood": "marginal_likelihood_filter",
    "marginal_likelihood_filter": "marginal_likelihood_filter",
    "lans": "lans_filter",
    "lans_filter": "lans_filter",
    "noise_corrected_filter": "noise_corrected_filter",
    "hypergeometric_filter": "hypergeometric_filter",
    "ecm_filter": "ecm_filter",
    "polya_filter": "polya_filter",
    "gloss_filter": "gloss_filter",
    "glab_filter": "glab_filter",
    "direction_filter": "direction_filter",
    "global": "global_threshold_filter",
    "global_threshold": "global_threshold_filter",
    "global_threshold_filter": "global_threshold_filter",
    "strongest_n_ties": "strongest_n_ties",
}

_PROJECTIONS = ("simple", "hyper", "newman", "probs", "ycn")
_PROJECTION_ALIASES = {"hyperbolic": "hyper", "collaboration": "newman"}
_PROJECTION_ERROR = (
    "Unknown projection method. Choose one of: "
    "'simple', 'hyper', 'newman', 'probs', 'ycn'."
)


# =====================================================================
# Input handling: graphs and incidence matrices
# =====================================================================


def _reject_directed_or_multigraph(B):
    """Raise for directed or multigraph *graph* input; matrices pass through.

    Plays the role of :func:`networkx.utils.not_implemented_for`, which
    cannot be used here because ``B`` may also be an incidence matrix.
    """
    if isinstance(B, nx.Graph):
        if B.is_directed():
            raise nx.NetworkXNotImplemented("not implemented for directed type")
        if B.is_multigraph():
            raise nx.NetworkXNotImplemented("not implemented for multigraph type")
    return B


# The cast keeps the decorated functions' signatures for type checkers
# (types-networkx types ``argmap`` as returning ``Callable[..., Any]``).
_graph_or_matrix = cast(
    "IdentityDecorator", nx.utils.argmap(_reject_directed_or_multigraph, 0)
)


def _validate_bipartite(B, agent_nodes):
    """Validate that ``agent_nodes`` is one side of the bipartite graph ``B``.

    Returns ``agent_nodes`` materialized as a list, so that generators are
    consumed exactly once.
    """
    agent_nodes = list(agent_nodes)
    if not nx.is_bipartite(B):
        raise nx.NetworkXError("Input graph B is not bipartite.")
    try:
        agent_set = set(agent_nodes)
    except TypeError as err:
        raise nx.NetworkXError("agent_nodes must contain hashable nodes.") from err
    if not agent_set.issubset(B):
        raise nx.NetworkXError("agent_nodes contains nodes not in B.")
    for u, v in B.edges():
        u_in = u in agent_set
        if u_in == (v in agent_set):
            where = "inside" if u_in else "outside"
            raise nx.NetworkXError(
                "agent_nodes is not one side of the bipartition: edge "
                f"({u!r}, {v!r}) has both endpoints {where} agent_nodes."
            )
    return agent_nodes


def _infer_agent_nodes(B):
    """Infer the agent partition of ``B``.

    Nodes with ``bipartite == 0`` are agents when that node attribute is set.
    Otherwise a two-coloring is used, which is only unique for connected
    graphs; disconnected graphs raise :exc:`networkx.AmbiguousSolution`.  Which
    color is the agents' is then a guess, so it warns.
    """
    attr_agents = [n for n, d in B.nodes(data=True) if d.get("bipartite") == 0]
    if attr_agents:
        return sorted(attr_agents, key=str)
    if B.number_of_nodes() == 0:
        return []
    if not nx.is_bipartite(B):
        raise nx.NetworkXError("Input graph B is not bipartite.")
    if not nx.is_connected(B):
        raise nx.AmbiguousSolution(
            "B is disconnected, so its bipartition is ambiguous. Pass "
            "agent_nodes explicitly or set the 'bipartite' node attribute "
            "(0 for agents, 1 for artifacts)."
        )
    colors = nx.algorithms.bipartite.color(B)
    color0 = sorted((n for n, c in colors.items() if c == 0), key=str)
    from nx_backbone.statistical import _external_stacklevel

    warnings.warn(
        f"No node has the attribute bipartite=0, so the agents were guessed: "
        f"{len(color0)} node(s), for example {color0[0]!r}, and not the "
        f"{len(B) - len(color0)} on the other side. Pass agent_nodes to choose.",
        UserWarning,
        stacklevel=_external_stacklevel(),
    )
    return color0


def _warn_unlinked(B, agent_set):
    """Warn about nodes that count as artifacts only because they have no edges.

    An edge shows which side a node is on.  A node without edges that is not among
    the agents is an artifact, which changes the null models if it is a person who
    took part in nothing.
    """
    unlinked = [
        v
        for v, data in B.nodes(data=True)
        if v not in agent_set and not B.degree(v) and data.get("bipartite", 0) == 0
    ]
    if unlinked:
        from nx_backbone.statistical import _external_stacklevel

        warnings.warn(
            f"{len(unlinked)} node(s) without edges are not among the agents, so "
            f"they count as artifacts (for example {unlinked[0]!r}). Add them to "
            "agent_nodes if they are agents, or set their 'bipartite' attribute "
            "to 1 if they are artifacts.",
            UserWarning,
            stacklevel=_external_stacklevel(),
        )


class _Incidence(NamedTuple):
    """Agents, artifacts and their binary incidence as a sorted CSR array."""

    agents: list
    artifacts: list
    R: object  # scipy.sparse.csr_array of int64 0/1 values, sorted indices
    # The nodes in the order of the result: the rows and columns of a matrix without
    # labels, otherwise the order of the lists above.
    agent_order: list
    artifact_order: list


def _check_labels(labels, n, name):
    if labels is None:
        return list(range(n))
    labels = list(labels)
    if len(labels) != n:
        raise ValueError(
            f"{name} has {len(labels)} entries but the incidence matrix has {n}."
        )
    try:
        unique = len(set(labels)) == n
    except TypeError as err:
        raise ValueError(f"{name} must be hashable.") from err
    if not unique:
        raise ValueError(f"{name} must not contain duplicates.")
    return labels


def _binary_csr(M):
    """Convert an array-like or sparse incidence matrix to a binary CSR array."""
    import numpy as np
    import scipy.sparse as sp

    if sp.issparse(M):
        if M.ndim != 2:
            raise ValueError("The incidence matrix B must be two-dimensional.")
        A = sp.csr_array(M, copy=True)
        A.sum_duplicates()
        A.eliminate_zeros()
        values = A.data
    else:
        A = np.asarray(M)
        if A.ndim != 2:
            raise ValueError("The incidence matrix B must be two-dimensional.")
        values = A
    try:
        values = np.asarray(values, dtype=float)
    except (TypeError, ValueError) as err:
        raise ValueError("The incidence matrix B must be numeric.") from err
    if not np.isin(values, (0.0, 1.0)).all():
        raise ValueError("The incidence matrix B must be binary (0/1).")
    if sp.issparse(A):
        ones = np.ones(A.nnz, dtype=np.int64)
        return sp.csr_array((ones, A.indices, A.indptr), shape=A.shape)
    return sp.csr_array(values.astype(np.int64))


def _incidence(B, agent_nodes=None, agent_labels=None, artifact_labels=None):
    """Return the :class:`_Incidence` of a bipartite graph or incidence matrix.

    Agents and artifacts are ordered by ``str`` of their label (as the
    graph path always has been), so a graph and the incidence matrix of the
    same graph give bit-identical results.  Without labels, the nodes of a result
    get the order of the rows of the matrix (``agent_order``).
    """
    import numpy as np
    import scipy.sparse as sp

    plain_rows = plain_cols = False
    if isinstance(B, nx.Graph):
        if agent_labels is not None or artifact_labels is not None:
            raise ValueError(
                "agent_labels and artifact_labels are only used when B is an "
                "incidence matrix; for a graph, pass agent_nodes."
            )
        if agent_nodes is None:
            agent_nodes = _infer_agent_nodes(B)
        agent_set = set(_validate_bipartite(B, agent_nodes))
        _warn_unlinked(B, agent_set)
        # Sorting B's own node order, not a set, keeps labels with the same
        # ``str`` (4 and "4") in an order that does not depend on hashing.
        agents = sorted((v for v in B if v in agent_set), key=str)
        artifacts = sorted((v for v in B if v not in agent_set), key=str)
        a_idx = {v: i for i, v in enumerate(agents)}
        f_idx = {v: i for i, v in enumerate(artifacts)}
        rows, cols = [], []
        for u, v in B.edges():
            if u in a_idx:
                rows.append(a_idx[u])
                cols.append(f_idx[v])
            else:
                rows.append(a_idx[v])
                cols.append(f_idx[u])
        R = sp.csr_array(
            (
                np.ones(len(rows), dtype=np.int64),
                (np.asarray(rows, dtype=np.intp), np.asarray(cols, dtype=np.intp)),
            ),
            shape=(len(agents), len(artifacts)),
        )
    else:
        if agent_nodes is not None:
            raise ValueError(
                "agent_nodes selects one side of a bipartite graph; when B is "
                "an incidence matrix its rows are the agents. Use agent_labels "
                "to name them."
            )
        plain_rows = agent_labels is None and _is_unlabeled(B, "index")
        plain_cols = artifact_labels is None and _is_unlabeled(B, "columns")
        # pandas DataFrame: use its index and columns as default labels.
        if hasattr(B, "index") and hasattr(B, "columns"):
            if agent_labels is None:
                agent_labels = list(B.index)
            if artifact_labels is None:
                artifact_labels = list(B.columns)
        R = _binary_csr(B)
        agents = _check_labels(agent_labels, R.shape[0], "agent_labels")
        artifacts = _check_labels(artifact_labels, R.shape[1], "artifact_labels")
        row_order = sorted(range(len(agents)), key=lambda i: str(agents[i]))
        col_order = sorted(range(len(artifacts)), key=lambda i: str(artifacts[i]))
        R = R[np.asarray(row_order, dtype=np.intp)][
            :, np.asarray(col_order, dtype=np.intp)
        ]
        R = sp.csr_array(R)
        agents = [agents[i] for i in row_order]
        artifacts = [artifacts[i] for i in col_order]
    R.sum_duplicates()
    R.sort_indices()
    agent_order = sorted(agents) if plain_rows else agents
    artifact_order = sorted(artifacts) if plain_cols else artifacts
    return _Incidence(agents, artifacts, R, agent_order, artifact_order)


def _is_unlabeled(B, axis):
    """True if a matrix, or the *axis* of a ``DataFrame``, has only positions."""
    import numpy as np

    if not (hasattr(B, "index") and hasattr(B, "columns")):
        return True
    labels = np.asarray(getattr(B, axis))
    return labels.dtype.kind in "iu" and np.array_equal(labels, np.arange(len(labels)))


def _degrees(R: Any) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(agent_degrees, artifact_degrees)`` of a sparse incidence."""
    import numpy as np

    row_deg = np.asarray(R.sum(axis=1)).ravel().astype(np.int64)
    col_deg = np.asarray(R.sum(axis=0)).ravel().astype(np.int64)
    return row_deg, col_deg


# =====================================================================
# Agent-pair blocks, p-values and multiple-testing correction
# =====================================================================


def _row_blocks(n):
    """Yield ``(start, stop)`` agent-row ranges of at most ``_MAX_BLOCK_CELLS`` cells."""
    step = max(1, _MAX_BLOCK_CELLS // max(n, 1))
    for start in range(0, n, step):
        yield start, min(start + step, n)


def _upper_positions(start, stop, n):
    """Row-major ``(local_row, col)`` cells of a row block with ``col > row``.

    Over consecutive blocks this enumerates the pairs in the order of
    ``np.triu_indices(n, 1)``.
    """
    import numpy as np

    mask = np.arange(n)[None, :] > np.arange(start, stop)[:, None]
    return np.nonzero(mask)


def _signed_pvalues(p_hi, p_lo):
    """Vectorized two-sided p-value and sign from upper/lower tails.

    ``sign`` is ``+1`` for a significantly strong (over-represented)
    co-occurrence and ``-1`` for a significantly weak (under-represented) one.
    As in R ``backbone`` 3.0.4 (``.retain``), it is ``+1`` only when
    ``upper < lower``, so an exact tie ``upper == lower`` is ``-1``; this is
    the rule of ``_combine_tails`` in ``statistical.py``.
    """
    import numpy as np

    p_hi = np.clip(np.asarray(p_hi, dtype=float), 0.0, 1.0)
    p_lo = np.clip(np.asarray(p_lo, dtype=float), 0.0, 1.0)
    pval = np.minimum(1.0, 2.0 * np.minimum(p_hi, p_lo))
    sign = np.where(p_hi < p_lo, 1, -1)
    return pval, sign


def _adjust_array(p, method):
    """Vectorized :func:`~nx_backbone.adjust_pvalues` for a float array.

    Bit-for-bit identical to the list version (same tie order and the same
    floating-point operations), but fast enough for millions of agent pairs.
    """
    import numpy as np

    from nx_backbone.filters import _MTC_METHODS

    method_l = "none" if method is None else method.lower()
    if method_l not in _MTC_METHODS:
        raise ValueError(
            f"unknown multiple-testing correction {method!r}; "
            f"choose one of {_MTC_METHODS}"
        )
    p = np.asarray(p, dtype=float)
    n = p.size
    if n == 0 or method_l == "none":
        out = p.copy()
    elif method_l == "bonferroni":
        out = n * p
    elif method_l == "holm":
        order = np.argsort(p, kind="stable")
        vals = (n - np.arange(n)) * p[order]
        out = np.empty(n)
        out[order] = np.minimum(1.0, np.maximum.accumulate(np.maximum(vals, 0.0)))
    else:
        order = np.argsort(-p, kind="stable")
        j = np.arange(n)
        if method_l == "hochberg":
            vals = (j + 1) * p[order]
        elif method_l in ("bh", "fdr"):
            vals = (n / (n - j)) * p[order]
        else:  # Benjamini-Yekutieli; harmonic sum in the list version's order
            c = sum(1.0 / k for k in range(1, n + 1))
            vals = c * (n / (n - j)) * p[order]
        out = np.empty(n)
        out[order] = np.minimum(1.0, np.minimum.accumulate(vals))
    return np.clip(out, 0.0, 1.0)


# =====================================================================
# Poisson-binomial helpers
# =====================================================================


def _poisson_binomial_pmf(probs):
    """Exact Poisson-binomial pmf by sequential convolution.

    ``probs`` has shape ``(..., n)``; the result has shape ``(..., n + 1)``
    where ``pmf[..., k] = P(X = k)`` for ``X`` the sum of independent
    Bernoulli(``probs[..., t]``) variables.
    """
    import numpy as np

    q = np.clip(np.asarray(probs, dtype=float), 0.0, 1.0)
    n = q.shape[-1]
    pmf = np.zeros((*q.shape[:-1], n + 1), dtype=float)
    pmf[..., 0] = 1.0
    for t in range(n):
        p = q[..., t : t + 1]
        pmf[..., 1 : t + 2] = pmf[..., 1 : t + 2] * (1.0 - p) + pmf[..., 0 : t + 1] * p
        pmf[..., 0] *= 1.0 - p[..., 0]
    return pmf


def _pmf_tails(pmf, k):
    """Return ``(P(X >= k), P(X <= k))`` for 1-D ``pmf`` and integer array ``k``."""
    import numpy as np

    k = np.asarray(k, dtype=int)
    n = len(pmf) - 1
    sf = np.cumsum(pmf[::-1])[::-1]  # sf[j] = P(X >= j)
    cdf = np.cumsum(pmf)  # cdf[j] = P(X <= j)
    upper = np.where(k <= 0, 1.0, np.where(k > n, 0.0, sf[np.clip(k, 0, n)]))
    lower = np.where(k < 0, 0.0, np.where(k >= n, 1.0, cdf[np.clip(k, 0, n)]))
    return np.clip(upper, 0.0, 1.0), np.clip(lower, 0.0, 1.0)


def _rna_tails(mu, s2, s3, k):
    """Refined normal approximation (Hong 2013) to Poisson-binomial tails.

    Parameters are vectorized: ``mu = sum p``, ``s2 = sum p^2``,
    ``s3 = sum p^3`` for each test, and ``k`` the observed count.  Returns
    ``(P(X >= k), P(X <= k))`` where ``P(X <= k) ~ G((k + 0.5 - mu) / sigma)``
    with ``G(x) = Phi(x) + gamma (1 - x^2) phi(x) / 6``.
    """
    import numpy as np
    from scipy.stats import norm

    mu = np.asarray(mu, dtype=float)
    k = np.asarray(k, dtype=float)
    var = np.asarray(mu - s2, dtype=float)
    skew = np.asarray(mu - 3.0 * s2 + 2.0 * s3, dtype=float)  # sum p(1-p)(1-2p)
    degenerate = var <= 1e-12
    sigma = np.sqrt(np.where(degenerate, 1.0, var))
    gamma = np.where(degenerate, 0.0, skew / sigma**3)

    x_hi = (k - 0.5 - mu) / sigma  # P(X >= k) = 1 - P(X <= k - 1)
    upper = norm.sf(x_hi) - gamma * (1.0 - x_hi**2) * norm.pdf(x_hi) / 6.0
    x_lo = (k + 0.5 - mu) / sigma
    lower = norm.cdf(x_lo) + gamma * (1.0 - x_lo**2) * norm.pdf(x_lo) / 6.0

    # Degenerate case: X is (numerically) the constant round(mu).
    m0 = np.round(mu)
    upper = np.where(degenerate, (k <= m0).astype(float), upper)
    lower = np.where(degenerate, (k >= m0).astype(float), lower)
    upper = np.where(k <= 0, 1.0, upper)
    lower = np.where(k < 0, 0.0, lower)
    return np.clip(upper, 0.0, 1.0), np.clip(lower, 0.0, 1.0)


# Cost model of the truncated exact recursion (:func:`_pb_tail_table`), in
# cell updates: one Bernoulli step of one table truncated at ``K`` updates
# ``K + 2`` cells, and each step of each chunk adds a fixed NumPy overhead
# worth about ``_PB_STEP_OVERHEAD`` cells.  Measured at 3-10 ns per cell
# and about 12 us per step (issue #108).
_PB_CHUNK_CELLS = 1 << 20
_PB_STEP_OVERHEAD = 2000
# ``pvalue_method="auto"`` computes exact tails within a budget of this many
# cell updates (about 4 s), or ``_PB_EXACT_PER_PAIR`` per agent pair if that
# is larger (scoring a pair costs about 100 ns, i.e. 25 cell updates).
_PB_EXACT_BUDGET = 1e9
_PB_EXACT_PER_PAIR = 25


def _pb_tail_table(A, ia, ib, K):
    """Exact Poisson-binomial tails up to ``K``, by truncated convolution.

    Table ``r`` is the law of ``X_r = sum_t Bernoulli(A[t, ia[r]] *
    A[t, ib[r]])``.  Returns ``(sf, cdf)`` of shape ``(len(ia), K + 1)`` with
    ``sf[:, k] = P(X >= k)`` and ``cdf[:, k] = P(X <= k)``.  Only
    ``P(X = 0), ..., P(X = K)`` and the mass above ``K`` are tracked, so a
    step costs ``O(K)`` instead of ``O(n)``.  The mass above ``K`` is
    accumulated from what crosses ``K`` at each step (a sum of non-negative
    terms), so tiny upper tails keep full relative precision.
    """
    import numpy as np

    n = A.shape[0]
    m = len(ia)
    pmf = np.zeros((m, K + 1), dtype=float)
    pmf[:, 0] = 1.0
    above = np.zeros(m, dtype=float)
    for t in range(n):
        p = A[t, ia] * A[t, ib]
        if t >= K:
            above += pmf[:, K] * p
        top = min(t + 1, K)
        if top:
            pc = p[:, None]
            pmf[:, 1 : top + 1] = pmf[:, 1 : top + 1] * (1.0 - pc) + pmf[:, :top] * pc
        pmf[:, 0] *= 1.0 - p
    sf = np.cumsum(np.concatenate([above[:, None], pmf[:, ::-1]], axis=1), axis=1)
    sf = sf[:, :0:-1]
    sf[:, 0] = 1.0
    return np.clip(sf, 0.0, 1.0), np.clip(np.cumsum(pmf, axis=1), 0.0, 1.0)


def _pb_chunks(K):
    """Group tables by truncation point for :func:`_pb_tail_table`.

    Returns ``(order, chunks)``: ``order`` sorts ``K`` ascending, and each
    chunk ``(start, stop, Kc)`` covers ``order[start:stop]`` truncated at
    ``Kc = max K`` of the chunk.  A chunk spans at most a factor of two in
    ``K + 1`` (so padding at most doubles the work) and about
    ``_PB_CHUNK_CELLS`` cells.
    """
    import numpy as np

    K = np.asarray(K, dtype=np.int64)
    order = np.argsort(K, kind="stable")
    Ks = K[order]
    chunks = []
    start, n = 0, len(Ks)
    while start < n:
        hi = int(np.searchsorted(Ks, 2 * Ks[start] + 1, side="right"))
        rows = max(1, _PB_CHUNK_CELLS // (int(Ks[hi - 1]) + 1))
        stop = min(hi, start + rows)
        chunks.append((start, stop, int(Ks[stop - 1])))
        start = stop
    return order, chunks


def _pb_cost(K, n_steps, n_zero=0):
    """Cell updates :func:`_pb_tables` needs for truncation points ``K``.

    ``n_zero`` more pairs need only ``P(X = 0)``, a product of ``n_steps``
    gathered terms each (measured at about two cell updates per term).
    """
    _, chunks = _pb_chunks(K)
    return n_steps * (
        sum((stop - start) * (Kc + 2) for start, stop, Kc in chunks)
        + 2 * n_zero
        + _PB_STEP_OVERHEAD * len(chunks)
    )


def _warn_rna_fallback(cost, scope):
    """Warn that ``pvalue_method="auto"`` used the RNA for ``scope``."""
    from nx_backbone.statistical import _external_stacklevel

    warnings.warn(
        f"sdsm: exact Poisson-binomial tails for every pair would take about "
        f"{cost:.1e} cell updates, so pvalue_method='auto' uses the refined "
        f"normal approximation (RNA) for {scope}. The RNA's upper tail is "
        "anti-conservative when the expected co-occurrence is small. Pass "
        "pvalue_method='exact' to compute every tail exactly, or 'rna' to use "
        "the RNA everywhere (as R backbone does) without this warning.",
        RuntimeWarning,
        stacklevel=_external_stacklevel(),
    )


def _pb_tables(A, ia, ib, K):
    """Upper and lower exact tails ``P(X_r >= K_r)``, ``P(X_r <= K_r)``.

    ``X_r`` is the Poisson-binomial count of :func:`_pb_tail_table` for the
    pair ``(ia[r], ib[r])``; tables are truncated at ``K_r`` in chunks of
    similar ``K`` (:func:`_pb_chunks`).
    """
    import numpy as np

    K = np.asarray(K, dtype=np.int64)
    upper = np.ones(len(K), dtype=float)
    lower = np.ones(len(K), dtype=float)
    order, chunks = _pb_chunks(K)
    for start, stop, Kc in chunks:
        idx = order[start:stop]
        sf, cdf = _pb_tail_table(A, ia[idx], ib[idx], Kc)
        rows = np.arange(len(idx))
        upper[idx] = sf[rows, K[idx]]
        lower[idx] = cdf[rows, K[idx]]
    return upper, lower


def _check_pvalue_method(method):
    if method not in ("auto", "exact", "rna"):
        raise ValueError("pvalue_method must be one of 'auto', 'exact', 'rna'.")


def _exact_budget(n_pairs):
    """Cell updates ``pvalue_method="auto"`` may spend on exact tails."""
    return max(_PB_EXACT_BUDGET, _PB_EXACT_PER_PAIR * n_pairs)


def _resolve_pvalue_method(method, cost, n_pairs):
    """Resolve ``pvalue_method="auto"`` to ``"exact"`` or ``"rna"``.

    ``cost`` is the number of cell updates the exact tails need
    (:func:`_pb_cost`); ``"auto"`` is exact unless that exceeds
    :func:`_exact_budget`.
    """
    _check_pvalue_method(method)
    if method != "auto":
        return method
    return "exact" if cost <= _exact_budget(n_pairs) else "rna"


def _pairwise_pb_tails(P, k, method="auto", need_lower=False, pairs=None):
    """Poisson-binomial tails for agent pairs under edge probabilities ``P``.

    For agents ``i < j`` the co-occurrence count is a sum of independent
    Bernoulli(``P[i, t] * P[j, t]``) variables.  ``pairs`` is an
    ``(iu, ju)`` tuple of pair indices (default: every pair, in
    ``np.triu_indices`` order) aligned with the observed counts ``k``.
    ``method`` is ``"exact"`` or ``"rna"`` (``"auto"`` resolves on the cost
    of these pairs).
    """
    import numpy as np

    na, nf = P.shape
    iu, ju = np.triu_indices(na, 1) if pairs is None else pairs
    iu, ju = np.asarray(iu), np.asarray(ju)
    n_pairs = len(iu)
    k = np.asarray(k, dtype=np.int64)
    if method == "auto":
        kk = np.clip(k, 0, nf)
        method = _resolve_pvalue_method(
            method, _pb_cost(kk if need_lower else kk[kk > 0], nf), n_pairs
        )
    _check_pvalue_method(method)
    if method == "rna":
        # Products are taken one block of distinct rows at a time.
        rows, pos = np.unique(iu, return_inverse=True)
        mu = (P[rows] @ P.T)[pos, ju]
        P2 = P * P
        s2 = (P2[rows] @ P2.T)[pos, ju]
        P3 = P2 * P
        s3 = (P3[rows] @ P3.T)[pos, ju]
        upper, lower = _rna_tails(mu, s2, s3, k)
        return upper, (lower if need_lower else None)

    # Exact: P(X >= k) needs the law only up to k (P(X <= k) too), so each
    # pair's table is truncated at its own observed count.  A pair with
    # k <= 0 has upper tail 1 and lower tail P(X = 0) = prod(1 - p).
    Pc = np.clip(np.asarray(P, dtype=float), 0.0, 1.0)
    kk = np.clip(k, 0, nf)
    upper = np.ones(n_pairs, dtype=float)
    lower = np.ones(n_pairs, dtype=float) if need_lower else None
    sel = kk > 0
    up, lo = _pb_tables(np.ascontiguousarray(Pc.T), iu[sel], ju[sel], kk[sel])
    upper[sel] = up
    if need_lower:
        lower[sel] = lo
        zero = np.flatnonzero(~sel)
        step = max(1, _PB_CHUNK_CELLS // max(nf, 1))
        for start in range(0, len(zero), step):
            z = zero[start : start + step]
            lower[z] = np.prod(1.0 - Pc[iu[z]] * Pc[ju[z]], axis=1)
        lower[k < 0] = 0.0
    return upper, lower


# =====================================================================
# Projection weightings
# =====================================================================


def _lower(method):
    """*method* in lower case, or ``""``, which is unknown, if it is not text."""
    return method.lower() if isinstance(method, str) else ""


def _projection_name(method):
    method_l = _lower(method)
    method_l = _PROJECTION_ALIASES.get(method_l, method_l)
    if method_l not in _PROJECTIONS:
        raise ValueError(_PROJECTION_ERROR)
    return method_l


class _ProjectionWeights:
    """Row blocks of a projection weight matrix, from a sparse incidence ``R``.

    With ``H = R diag(w) R^T`` (``w_z = 1 / d(z)``, or ``1 / (d(z) - 1)`` for
    Newman's variant) the weights are ``R R^T`` (simple), ``H`` (hyper /
    newman), ``H_uv / d(u)`` (ProbS) and ``pi_u H_uv / d(u)`` (YCN); the
    symmetric versions average the two directions.  Only one block of agent
    rows is densified at a time.
    """

    def __init__(self, R, method="simple", directed=False):
        import numpy as np
        import scipy.sparse as sp

        self.method = _projection_name(method)
        if directed and self.method not in ("probs", "ycn"):
            raise ValueError(f"{method} projection does not support directed=True")
        self.directed = directed
        self.R = R
        self.RT = sp.csr_array(R.T)
        row_deg, col_deg = _degrees(R)
        self.n = R.shape[0]
        if self.method != "simple":
            discount = col_deg - (1.0 if self.method == "newman" else 0.0)
            w = np.zeros(len(col_deg), dtype=float)
            np.divide(1.0, discount, out=w, where=discount > 0)
            self.Rw = sp.csr_array(R @ sp.diags_array(w))
        inv_deg = np.zeros(self.n, dtype=float)
        np.divide(1.0, row_deg, out=inv_deg, where=row_deg > 0)
        if self.method == "probs":
            self.scale = inv_deg
        elif self.method == "ycn":
            self.scale = self._stationary(row_deg) * inv_deg

    def _stationary(self, row_deg):
        """Stationary distribution of the two-step walk ``T = D^-1 H``.

        The limit of the power iteration of Yildirim & Coscia (2014, Eq. 4)
        from the uniform vector, in closed form.  The walk is reversible and
        ``T`` has no negative eigenvalues, so within a component with ``n_c``
        agents and ``E_c`` edges it converges to ``d(u) / E_c`` and keeps the
        component's initial mass ``n_c / n``.  Agents without artifacts keep
        their mass too.
        """
        import numpy as np
        import scipy.sparse as sp

        n = self.n
        if n == 0:
            return np.zeros(0)
        # Components of the bipartite graph; the first n labels are agents'.
        # (Its adjacency has O(e_b) entries, unlike the projection's.)
        graph = sp.block_array([[None, self.R], [self.RT, None]], format="csr")
        _, label = sp.csgraph.connected_components(graph, directed=False)
        label = label[:n]
        agents = np.bincount(label)[label]
        edges = np.bincount(label, weights=row_deg)[label]
        pi = np.full(n, 1.0 / n)
        linked = row_deg > 0
        pi[linked] = (agents * row_deg)[linked] / (n * edges[linked])
        return pi

    def cooccurrence(self, start, stop):
        """Dense block ``(R R^T)[start:stop]`` of co-occurrence counts."""
        return (self.R[start:stop] @ self.RT).toarray()

    def block(self, start, stop, counts=None):
        """Dense weight block ``W[start:stop]`` with a zero diagonal."""
        import numpy as np

        if self.method == "simple":
            if counts is None:
                counts = self.cooccurrence(start, stop)
            W = counts.astype(float)
        else:
            W = (self.Rw[start:stop] @ self.RT).toarray()
            if self.method in ("probs", "ycn"):
                if self.directed:
                    W *= self.scale[start:stop, None]
                else:
                    W *= 0.5 * (self.scale[start:stop, None] + self.scale[None, :])
        rows = np.arange(stop - start)
        W[rows, rows + start] = 0.0
        return W


def _projection_graph(inc, method, weight="weight", directed=False):
    """Weighted projection graph on the agents of ``inc``."""
    import numpy as np

    weights = _ProjectionWeights(inc.R, method, directed=directed)
    agents = inc.agents
    n = len(agents)
    G = nx.DiGraph() if directed else nx.Graph()
    G.add_nodes_from(inc.agent_order)
    for start, stop in _row_blocks(n):
        W = weights.block(start, stop)
        keep = W > 0
        if not directed:
            keep &= np.arange(n)[None, :] > np.arange(start, stop)[:, None]
        r, c = np.nonzero(keep)
        G.add_edges_from(
            (agents[start + i], agents[j], {weight: w})
            for i, j, w in zip(r.tolist(), c.tolist(), W[r, c].tolist())
        )
    return G


@_graph_or_matrix
def simple_projection(
    B: GraphInput,
    agent_nodes: Iterable[Hashable] | None = None,
    weight: str = "weight",
    *,
    agent_labels: Sequence[Hashable] | None = None,
    artifact_labels: Sequence[Hashable] | None = None,
) -> nx.Graph:
    r"""Project a bipartite graph using shared-neighbor counts.

    The weight of agents ``u`` and ``v`` is the number of artifacts they
    share [1]_:

    .. math::

        w_{uv} = |\Gamma(u) \cap \Gamma(v)|

    This equals :func:`~networkx.algorithms.bipartite.projection.weighted_projected_graph`.

    Parameters
    ----------
    B : graph or array-like
        An undirected bipartite NetworkX graph, or an agents x artifacts
        binary incidence matrix (NumPy array, SciPy sparse array or matrix,
        or pandas ``DataFrame``).
    agent_nodes : iterable or None, optional (default=None)
        Nodes in the "agent" partition of a graph *B* (one full side of the
        bipartition).  If ``None`` they are inferred as in
        :func:`backbone_from_projection`.  Must be ``None`` for a matrix *B*.
    weight : string, optional (default="weight")
        Edge attribute name for the projection weight.
    agent_labels, artifact_labels : sequence or None, optional
        Row and column labels of a matrix *B* (default ``0, 1, ...``, or a
        ``DataFrame``'s index and columns).  Only valid with a matrix *B*.

    Returns
    -------
    projection : graph
        Undirected graph on the agent nodes; pairs with a positive weight are
        joined by an edge carrying the *weight* attribute.

    Raises
    ------
    NetworkXError
        If *B* is not bipartite or *agent_nodes* is not one side of it.
    NetworkXNotImplemented
        If *B* is directed or a multigraph.
    ValueError
        If a matrix *B* is not two-dimensional and binary, or its labels do
        not match its shape.

    See Also
    --------
    bipartite_projection, hyper_projection, probs_projection, ycn_projection

    References
    ----------
    .. [1] Coscia, M. & Rossi, L. (2019). The impact of projection and
       backboning on network topologies. *Proc. IEEE/ACM ASONAM 2019*.
       https://doi.org/10.1145/3341161.3342862 (arXiv:1906.09081).

    Examples
    --------
    >>> import networkx as nx
    >>> from nx_backbone import simple_projection
    >>> B = nx.Graph([(1, "a"), (1, "b"), (2, "a"), (2, "c"), (3, "b"), (3, "c")])
    >>> P = simple_projection(B, agent_nodes=[1, 2, 3])
    >>> sorted(P.edges(data="weight"))
    [(1, 2, 1.0), (1, 3, 1.0), (2, 3, 1.0)]

    An agents x artifacts incidence matrix works directly:

    >>> import numpy as np
    >>> M = np.array([[1, 1, 0], [1, 0, 1], [0, 1, 1]])
    >>> P = simple_projection(M, agent_labels=[1, 2, 3])
    >>> sorted(P.edges(data="weight"))
    [(1, 2, 1.0), (1, 3, 1.0), (2, 3, 1.0)]
    """
    inc = _incidence(B, agent_nodes, agent_labels, artifact_labels)
    return _projection_graph(inc, "simple", weight=weight)


@_graph_or_matrix
def hyper_projection(
    B: GraphInput,
    agent_nodes: Iterable[Hashable] | None = None,
    weight: str = "weight",
    *,
    newman: bool = False,
    agent_labels: Sequence[Hashable] | None = None,
    artifact_labels: Sequence[Hashable] | None = None,
) -> nx.Graph:
    r"""Project a bipartite graph with hyperbolic (degree-discounted) weights.

    Each shared artifact ``z`` contributes the inverse of its degree
    ``d(z) = |\Gamma(z)|``, so sharing a small artifact counts for more than
    sharing a large one:

    .. math::

        w_{uv} = \sum_{z \in \Gamma(u) \cap \Gamma(v)} \frac{1}{d(z)}

    This is the "hyperbolic" projection as defined by Coscia & Rossi [1]_,
    who attribute the idea to Newman [2]_.  Newman's own collaboration
    weight [3]_ discounts by ``d(z) - 1`` instead, the number of *other*
    co-authors, so that each author's ties sum to the number of their
    multi-author papers:

    .. math::

        w_{uv} = \sum_{z \in \Gamma(u) \cap \Gamma(v)} \frac{1}{d(z) - 1}

    Pass ``newman=True`` for that variant; it equals
    :func:`~networkx.algorithms.bipartite.projection.collaboration_weighted_projected_graph`.  The
    two weightings coincide only up to a constant when every artifact has the
    same degree, so they can rank pairs differently.

    Parameters
    ----------
    B : graph or array-like
        An undirected bipartite NetworkX graph, or an agents x artifacts
        binary incidence matrix (NumPy array, SciPy sparse array or matrix,
        or pandas ``DataFrame``).
    agent_nodes : iterable or None, optional (default=None)
        Nodes in the "agent" partition of a graph *B*.  If ``None`` they are
        inferred as in :func:`backbone_from_projection`.  Must be ``None``
        for a matrix *B*.
    weight : string, optional (default="weight")
        Edge attribute name for the projection weight.
    newman : bool, optional (default=False)
        If ``True`` use Newman's ``1 / (d(z) - 1)`` discount.
    agent_labels, artifact_labels : sequence or None, optional
        Row and column labels of a matrix *B*.  Only valid with a matrix *B*.

    Returns
    -------
    projection : graph
        Undirected weighted graph on the agent nodes.

    Raises
    ------
    NetworkXError
        If *B* is not bipartite or *agent_nodes* is not one side of it.
    NetworkXNotImplemented
        If *B* is directed or a multigraph.
    ValueError
        If a matrix *B* is not two-dimensional and binary, or its labels do
        not match its shape.

    See Also
    --------
    bipartite_projection, simple_projection, ycn_projection

    References
    ----------
    .. [1] Coscia, M. & Rossi, L. (2019). The impact of projection and
       backboning on network topologies. *Proc. IEEE/ACM ASONAM 2019*.
       https://doi.org/10.1145/3341161.3342862 (arXiv:1906.09081).
    .. [2] Newman, M. E. J. (2001). Scientific collaboration networks. I.
       Network construction and fundamental results. *Physical Review E*,
       64, 016131.
    .. [3] Newman, M. E. J. (2001). Scientific collaboration networks. II.
       Shortest paths, weighted networks, and centrality. *Physical Review
       E*, 64, 016132.

    Examples
    --------
    >>> import networkx as nx
    >>> from nx_backbone import hyper_projection
    >>> B = nx.Graph([(1, "a"), (1, "b"), (2, "a"), (2, "c"), (3, "b"), (3, "c")])
    >>> P = hyper_projection(B, agent_nodes=[1, 2, 3])
    >>> sorted(P.edges(data="weight"))
    [(1, 2, 0.5), (1, 3, 0.5), (2, 3, 0.5)]
    >>> P = hyper_projection(B, agent_nodes=[1, 2, 3], newman=True)
    >>> sorted(P.edges(data="weight"))
    [(1, 2, 1.0), (1, 3, 1.0), (2, 3, 1.0)]
    """
    inc = _incidence(B, agent_nodes, agent_labels, artifact_labels)
    return _projection_graph(inc, "newman" if newman else "hyper", weight=weight)


@_graph_or_matrix
def probs_projection(
    B: GraphInput,
    agent_nodes: Iterable[Hashable] | None = None,
    weight: str = "weight",
    directed: bool = False,
    *,
    agent_labels: Sequence[Hashable] | None = None,
    artifact_labels: Sequence[Hashable] | None = None,
) -> nx.Graph:
    r"""Project a bipartite graph using ProbS random-walk weights.

    ProbS (probabilistic spreading, or mass diffusion) [1]_ [2]_ sends a unit
    of resource from agent ``u`` evenly to its artifacts, and from each
    artifact evenly to that artifact's agents.  The share of ``u``'s resource
    that reaches ``v`` is the directed weight

    .. math::

        w_{u \to v} = \frac{1}{d(u)}
            \sum_{z \in \Gamma(u) \cap \Gamma(v)} \frac{1}{d(z)},

    the probability that a two-step random walk from ``u`` ends at ``v``.
    Zhou et al. [2]_ write the same matrix with the indices swapped
    (``w_{vu}``).  As in Coscia & Rossi [1]_, the undirected projection
    averages the two directions, ``(w_{u \to v} + w_{v \to u}) / 2``.

    Parameters
    ----------
    B : graph or array-like
        An undirected bipartite NetworkX graph, or an agents x artifacts
        binary incidence matrix (NumPy array, SciPy sparse array or matrix,
        or pandas ``DataFrame``).
    agent_nodes : iterable or None, optional (default=None)
        Nodes in the "agent" partition of a graph *B*.  If ``None`` they are
        inferred as in :func:`backbone_from_projection`.  Must be ``None``
        for a matrix *B*.
    weight : string, optional (default="weight")
        Edge attribute name for the projection weight.
    directed : bool, optional (default=False)
        If ``True`` return the asymmetric scores as a :class:`~networkx.DiGraph`;
        otherwise the two directions are averaged.
    agent_labels, artifact_labels : sequence or None, optional
        Row and column labels of a matrix *B*.  Only valid with a matrix *B*.

    Returns
    -------
    projection : graph
        Weighted :class:`~networkx.Graph` (or :class:`~networkx.DiGraph`) on
        the agent nodes.

    Raises
    ------
    NetworkXError
        If *B* is not bipartite or *agent_nodes* is not one side of it.
    NetworkXNotImplemented
        If *B* is directed or a multigraph.
    ValueError
        If a matrix *B* is not two-dimensional and binary, or its labels do
        not match its shape.

    See Also
    --------
    bipartite_projection, ycn_projection

    References
    ----------
    .. [1] Coscia, M. & Rossi, L. (2019). The impact of projection and
       backboning on network topologies. *Proc. IEEE/ACM ASONAM 2019*.
       https://doi.org/10.1145/3341161.3342862 (arXiv:1906.09081).
    .. [2] Zhou, T., Ren, J., Medo, M., & Zhang, Y.-C. (2007). Bipartite
       network projection and personal recommendation. *Physical Review E*,
       76, 046115.

    Examples
    --------
    >>> import networkx as nx
    >>> from nx_backbone import probs_projection
    >>> B = nx.Graph([("a", "x"), ("a", "y"), ("b", "x"), ("c", "y")])
    >>> P = probs_projection(B, agent_nodes=["a", "b", "c"], directed=True)
    >>> P["a"]["b"]["weight"], P["b"]["a"]["weight"]
    (0.25, 0.5)
    """
    inc = _incidence(B, agent_nodes, agent_labels, artifact_labels)
    return _projection_graph(inc, "probs", weight=weight, directed=directed)


@no_effect("max_iter", "tol")
@_graph_or_matrix
def ycn_projection(
    B: GraphInput,
    agent_nodes: Iterable[Hashable] | None = None,
    weight: str = "weight",
    directed: bool = False,
    max_iter: int = 1000,
    tol: float = 1e-12,
    *,
    agent_labels: Sequence[Hashable] | None = None,
    artifact_labels: Sequence[Hashable] | None = None,
) -> nx.Graph:
    r"""Project a bipartite graph using YCN random-walk stationary flow.

    YCN (Yildirim & Coscia [1]_, who call it BPR) extends ProbS to random
    walks of unbounded length.  With the ProbS transition matrix
    ``T_{uv} = w_{u \to v}`` (including the walk's return to ``u``) and its
    stationary distribution ``pi``, reached from the uniform vector, the
    directed weight is the stationary flow

    .. math::

        U_{uv} = \pi_u T_{uv}.

    The undirected projection averages ``U_{uv}`` and ``U_{vu}`` [2]_.  On a
    connected bipartite graph ``pi_u = d(u) / |E|``, so YCN equals the
    hyperbolic weight divided by the number of bipartite edges ``|E|`` and is
    already symmetric.  On a disconnected graph the walk keeps each
    component's initial mass, ``pi_u = (n_c / n) d(u) / |E_c|`` for a
    component with ``n_c`` of the ``n`` agents and ``|E_c|`` edges.  These
    closed forms are what is computed, so the weights are exact.  Agents
    without artifacts get no edges.

    Parameters
    ----------
    B : graph or array-like
        An undirected bipartite NetworkX graph, or an agents x artifacts
        binary incidence matrix (NumPy array, SciPy sparse array or matrix,
        or pandas ``DataFrame``).
    agent_nodes : iterable or None, optional (default=None)
        Nodes in the "agent" partition of a graph *B*.  If ``None`` they are
        inferred as in :func:`backbone_from_projection`.  Must be ``None``
        for a matrix *B*.
    weight : string, optional (default="weight")
        Edge attribute name for the projection weight.
    directed : bool, optional (default=False)
        If ``True`` return the asymmetric flows as a :class:`~networkx.DiGraph`;
        otherwise the two directions are averaged.
    max_iter : int, optional (default=1000)
        Deprecated: it has no effect, because the stationary distribution is
        computed in closed form, and setting it gives a
        :class:`DeprecationWarning`.
    tol : float, optional (default=1e-12)
        Deprecated: no effect, as for *max_iter*.
    agent_labels, artifact_labels : sequence or None, optional
        Row and column labels of a matrix *B*.  Only valid with a matrix *B*.

    Returns
    -------
    projection : graph
        Weighted :class:`~networkx.Graph` (or :class:`~networkx.DiGraph`) on
        the agent nodes.

    Raises
    ------
    NetworkXError
        If *B* is not bipartite or *agent_nodes* is not one side of it.
    NetworkXNotImplemented
        If *B* is directed or a multigraph.
    ValueError
        If a matrix *B* is not two-dimensional and binary, or its labels do
        not match its shape.

    See Also
    --------
    bipartite_projection, probs_projection, hyper_projection

    References
    ----------
    .. [1] Yildirim, M. A., & Coscia, M. (2014). Using random walks to
       generate associations between objects. *PLoS ONE*, 9(8), e104813.
    .. [2] Coscia, M. & Rossi, L. (2019). The impact of projection and
       backboning on network topologies. *Proc. IEEE/ACM ASONAM 2019*.
       https://doi.org/10.1145/3341161.3342862 (arXiv:1906.09081).

    Examples
    --------
    >>> import networkx as nx
    >>> from nx_backbone import ycn_projection
    >>> B = nx.Graph([(1, "a"), (1, "b"), (2, "a"), (2, "c"), (3, "b"), (3, "c")])
    >>> P = ycn_projection(B, agent_nodes=[1, 2, 3])
    >>> round(P[1][2]["weight"], 4)  # hyperbolic weight 0.5 / 6 edges
    0.0833
    """
    inc = _incidence(B, agent_nodes, agent_labels, artifact_labels)
    return _projection_graph(inc, "ycn", weight=weight, directed=directed)


@no_effect("max_iter", "tol")
@_graph_or_matrix
def bipartite_projection(
    B: GraphInput,
    agent_nodes: Iterable[Hashable] | None = None,
    method: str = "simple",
    weight: str = "weight",
    directed: bool = False,
    max_iter: int = 1000,
    tol: float = 1e-12,
    *,
    agent_labels: Sequence[Hashable] | None = None,
    artifact_labels: Sequence[Hashable] | None = None,
) -> nx.Graph:
    """Dispatch weighted bipartite projections by method name.

    Parameters
    ----------
    B : graph or array-like
        An undirected bipartite NetworkX graph, or an agents x artifacts
        binary incidence matrix (NumPy array, SciPy sparse array or matrix,
        or pandas ``DataFrame``).
    agent_nodes : iterable or None, optional (default=None)
        Nodes in the "agent" partition of a graph *B*.  If ``None`` they are
        inferred as in :func:`backbone_from_projection`.  Must be ``None``
        for a matrix *B*.
    method : {"simple", "hyper", "newman", "probs", "ycn"}, optional
        Projection weighting (default ``"simple"``): see
        :func:`simple_projection`, :func:`hyper_projection` (``"hyper"``,
        alias ``"hyperbolic"``; ``"newman"``, alias ``"collaboration"``, is
        ``hyper_projection(..., newman=True)``), :func:`probs_projection`
        and :func:`ycn_projection`.
    weight : string, optional (default="weight")
        Edge attribute name for the projection weight.
    directed : bool, optional (default=False)
        Return directed scores; only supported for ``"probs"`` and ``"ycn"``.
    max_iter : int, optional (default=1000)
        Deprecated: no effect (see :func:`ycn_projection`).
    tol : float, optional (default=1e-12)
        Deprecated: no effect (see :func:`ycn_projection`).
    agent_labels, artifact_labels : sequence or None, optional
        Row and column labels of a matrix *B*.  Only valid with a matrix *B*.

    Returns
    -------
    projection : graph
        Weighted projection on the agent nodes.

    Raises
    ------
    ValueError
        If *method* is unknown, ``directed=True`` is requested for a
        symmetric method, or a matrix *B* is invalid.
    NetworkXError
        If *B* is not bipartite or *agent_nodes* is not one side of it.
    NetworkXNotImplemented
        If *B* is directed or a multigraph.

    See Also
    --------
    simple_projection, hyper_projection, probs_projection, ycn_projection

    Examples
    --------
    >>> import networkx as nx
    >>> from nx_backbone import bipartite_projection
    >>> B = nx.davis_southern_women_graph()
    >>> women = [n for n, d in B.nodes(data=True) if d["bipartite"] == 0]
    >>> P = bipartite_projection(B, women, method="hyper")
    >>> P.number_of_nodes()
    18
    """
    method_l = _projection_name(method)
    if directed and method_l not in ("probs", "ycn"):
        raise ValueError(f"{method} projection does not support directed=True")
    inc = _incidence(B, agent_nodes, agent_labels, artifact_labels)
    return _projection_graph(inc, method_l, weight=weight, directed=directed)


# =====================================================================
# Scoring every agent pair
# =====================================================================


def _score_pairs(
    inc,
    tails,
    attr,
    *,
    signed=False,
    alpha=None,
    mtc="none",
    projection="simple",
    projection_weight="weight",
    projection_directed=False,
    missing_as_zero=True,
    mc_trials=None,
):
    """Score every agent pair and return the (thresholded) backbone graph.

    ``tails(i, j, k)`` returns the upper and lower tail probabilities of the
    observed co-occurrence counts ``k`` for agent index arrays ``i < j`` (the
    lower tail may be ``None`` when ``signed`` is false); ``tails=None``
    scores no pairs.  Pairs are visited in blocks of agent rows, in the
    order of ``np.triu_indices``.  With ``alpha`` only pairs whose p-value
    (after the correction *mtc*, which needs every p-value) is ``< alpha``
    become edges; each edge stores the unadjusted p-value, the ``"sign"``
    when *signed*, and the *projection* weight (0.0 for non-co-occurring
    pairs).  With ``missing_as_zero=False`` (only used with ``alpha``) pairs
    that never co-occur are not tests: they are left out of the correction
    *mtc* and never become edges.

    ``mc_trials`` marks Monte Carlo p-values ``(count + 1) / (mc_trials +
    1)`` (FDSM): each edge also gets ``<attr>_se`` and ``<attr>_upper``
    (:func:`nx_backbone._montecarlo.pvalue_resolution`), the graph gets
    ``"<method>_trials"`` and ``"<attr>_floor"``, and with ``alpha`` a
    ``RuntimeWarning`` says when the floor leaves no pair able to pass
    (:func:`nx_backbone._montecarlo.warn_if_unreachable`).  With refined
    p-values (``tails.refined``) the floor is recorded only if
    ``tails.unresolved`` pairs could not be refined and stayed near it, and
    the warning also needs that no refined p-value is below it.
    """
    import numpy as np

    from nx_backbone import _montecarlo

    if projection_directed:
        raise ValueError(
            "projection_directed=True is not supported for undirected backbones"
        )
    weights = _ProjectionWeights(inc.R, projection)
    if mtc is None:
        mtc = "none"
    use_mtc = mtc.lower() != "none"
    if use_mtc:
        _adjust_array([], mtc)  # validate the method name early
        if alpha is None:
            raise ValueError('alpha=None keeps every pair; it needs mtc="none"')
    agents = inc.agents
    n = len(agents)
    G = nx.Graph()
    G.add_nodes_from(inc.agent_order)
    sides = 2 if signed else 1
    refined = getattr(tails, "refined", None)
    if mc_trials is not None:
        method = attr.removesuffix("_pvalue")
        floor = _montecarlo.pvalue_floor(mc_trials, sides)
        G.graph[f"{method}_trials"] = mc_trials
        # A refined p-value has no floor, and a pair that did not need
        # refinement is not at it; an unresolved pair still can be.
        has_floor = refined is None or tails.unresolved > 0
        if has_floor:
            G.graph[f"{attr}_floor"] = floor
        if refined is not None:
            G.graph[f"{method}_refine"] = "splitting"
            G.graph[f"{method}_refined_pairs"] = len(refined[0])
            has_floor = has_floor and not (refined[1] < floor).any()

        def warn_floor(m):
            if alpha is not None and m > 0 and has_floor:
                _montecarlo.warn_if_unreachable(
                    method, trials=mc_trials, floor=floor, m=m, alpha=alpha, mtc=mtc
                )

    if n < 2 or tails is None:
        return G

    def add_edges(start, stop, r, c, pval, sign, counts=None):
        if not len(r):
            return
        w = weights.block(start, stop, counts)[r, c]
        rows = (start + r).tolist()
        cols = c.tolist()
        if mc_trials is not None:
            se, upper = _montecarlo.pvalue_resolution(pval, mc_trials, sides)
            columns = [(attr, pval), ("sign", sign)] if signed else [(attr, pval)]
            columns += [(projection_weight, w), (f"{attr}_se", se)]
            columns.append((f"{attr}_upper", upper))
            if refined is not None:
                keys = (start + r).astype(np.int64) * n + c
                pos, hit = _lookup(refined[0], keys)
                se[hit] = refined[2][pos[hit]]
                upper[hit] = refined[3][pos[hit]]
                columns.append((f"{method}_refined", hit))
            names = [name for name, _ in columns]
            data = (
                dict(zip(names, vals))
                for vals in zip(*(v.tolist() for _, v in columns))
            )
        elif signed:
            data = (
                {attr: p, "sign": s, projection_weight: x}
                for p, s, x in zip(pval.tolist(), sign.tolist(), w.tolist())
            )
        else:
            data = (
                {attr: p, projection_weight: x}
                for p, x in zip(pval.tolist(), w.tolist())
            )
        G.add_edges_from((agents[i], agents[j], d) for i, j, d in zip(rows, cols, data))

    def score_block(start, stop):
        r, c = _upper_positions(start, stop, n)
        counts = weights.cooccurrence(start, stop)
        p_hi, p_lo = tails(start + r, c, counts[r, c])
        if signed:
            pval, sign = _signed_pvalues(p_hi, p_lo)
        else:
            pval, sign = np.clip(np.asarray(p_hi, dtype=float), 0.0, 1.0), None
        return r, c, counts, pval, sign

    if not use_mtc:
        if mc_trials is not None:
            warn_floor(n * (n - 1) // 2)  # m does not matter without mtc
        for start, stop in _row_blocks(n):
            r, c, counts, pval, sign = score_block(start, stop)
            if alpha is not None or not missing_as_zero:
                keep = np.ones(len(pval), dtype=bool)
                if alpha is not None:
                    keep &= pval < alpha
                if not missing_as_zero:
                    keep &= counts[r, c] > 0
                r, c, pval = r[keep], c[keep], pval[keep]
                sign = sign[keep] if signed else None
            add_edges(start, stop, r, c, pval, sign, counts)
        return G

    # Multiple-testing correction needs all p-values before thresholding.
    blocks = list(_row_blocks(n))
    pvals, signs, tested = [], [], []
    for start, stop in blocks:
        r, c, counts, pval, sign = score_block(start, stop)
        pvals.append(pval)
        signs.append(sign)
        tested.append(
            np.ones(len(pval), dtype=bool) if missing_as_zero else counts[r, c] > 0
        )
    tested = np.concatenate(tested)
    if mc_trials is not None:
        warn_floor(int(tested.sum()))
    keep_all = np.zeros(len(tested), dtype=bool)
    keep_all[tested] = _adjust_array(np.concatenate(pvals)[tested], mtc) < alpha
    offset = 0
    for (start, stop), pval, sign in zip(blocks, pvals, signs):
        keep = keep_all[offset : offset + len(pval)]
        offset += len(pval)
        if keep.any():
            r, c = _upper_positions(start, stop, n)
            add_edges(
                start,
                stop,
                r[keep],
                c[keep],
                pval[keep],
                sign[keep] if signed else None,
            )
    return G


# =====================================================================
# Bipartite Configuration Model
# =====================================================================


def _bicm_fit(R, required=None, prohibited=None, tol=1e-8, max_iter=10000):
    """Fit Bipartite Configuration Model probabilities to ``R``.

    Solves the maximum-entropy (Saracco et al. 2015) fixed point
    ``p_ik = x_i y_k / (1 + x_i y_k)`` with expected row and column sums equal
    to the observed ones.  Cells in the boolean masks ``required`` /
    ``prohibited`` are fixed at probability 1 / 0 and the model is fitted on
    the remaining (free) cells with correspondingly reduced margins
    (SDSM-EC, Neal & Neal 2024).  Rows or columns whose residual degree is 0
    or equal to their number of free cells are fixed at 0 / 1 outside the
    solve (iteratively, since fixing them changes the other margins).
    """
    import numpy as np

    R = (np.asarray(R) > 0).astype(int)
    n_rows, n_cols = R.shape
    P = np.zeros((n_rows, n_cols), dtype=float)
    free = np.ones((n_rows, n_cols), dtype=bool)
    if required is not None:
        P[required] = 1.0
        free &= ~required
    if prohibited is not None:
        free &= ~prohibited
    if n_rows == 0 or n_cols == 0:
        return P

    row_deg = R.sum(axis=1)
    col_deg = R.sum(axis=0)

    # Peel rows/columns whose free cells are all forced to 0 or 1.
    while True:
        fixed_mass = np.where(free, 0.0, P)
        r_res = row_deg - np.rint(fixed_mass.sum(axis=1)).astype(int)
        c_res = col_deg - np.rint(fixed_mass.sum(axis=0)).astype(int)
        r_free = free.sum(axis=1)
        c_free = free.sum(axis=0)
        if (
            (r_res < 0).any()
            or (r_res > r_free).any()
            or (c_res < 0).any()
            or (c_res > c_free).any()
        ):
            raise nx.NetworkXError(
                "Edge constraints are inconsistent with the observed degrees."
            )
        rows0 = (r_free > 0) & (r_res == 0)
        rows1 = (r_free > 0) & (r_res == r_free)
        cols0 = (c_free > 0) & (c_res == 0)
        cols1 = (c_free > 0) & (c_res == c_free)
        if not (rows0.any() or rows1.any() or cols0.any() or cols1.any()):
            break
        for mask_r, val in ((rows0, 0.0), (rows1, 1.0)):
            cells = free & mask_r[:, None]
            P[cells] = val
            free &= ~cells
        for mask_c, val in ((cols0, 0.0), (cols1, 1.0)):
            cells = free & mask_c[None, :]
            P[cells] = val
            free &= ~cells

    rows = np.flatnonzero(free.any(axis=1))
    cols = np.flatnonzero(free.any(axis=0))
    if rows.size == 0:
        return P

    r = r_res[rows].astype(float)
    c = c_res[cols].astype(float)
    F = free[np.ix_(rows, cols)]
    total = r.sum()

    if F.all():
        # No edge constraints: rows (columns) with equal degree share x (y),
        # so solve on the unique degrees weighted by multiplicity.
        ru, rinv, rn = np.unique(r, return_inverse=True, return_counts=True)
        cu, cinv, cn = np.unique(c, return_inverse=True, return_counts=True)
        x = ru / np.sqrt(total)
        y = cu / np.sqrt(total)
        err = np.inf
        for _ in range(max_iter):
            xy = x[:, None] * y[None, :]
            x = ru / ((cn * y)[None, :] / (1.0 + xy)).sum(axis=1)
            xy = x[:, None] * y[None, :]
            y = cu / ((rn * x)[:, None] / (1.0 + xy)).sum(axis=0)
            xy = x[:, None] * y[None, :]
            Pu = xy / (1.0 + xy)
            err = max(
                np.abs((Pu * cn).sum(axis=1) - ru).max(),
                np.abs((Pu * rn[:, None]).sum(axis=0) - cu).max(),
            )
            if err < tol:
                break
        sub = Pu[np.ix_(rinv.ravel(), cinv.ravel())]
    else:
        Ff = F.astype(float)
        x = r / np.sqrt(total)
        y = c / np.sqrt(total)
        err = np.inf
        for _ in range(max_iter):
            xy = x[:, None] * y[None, :]
            x = r / (Ff * y[None, :] / (1.0 + xy)).sum(axis=1)
            xy = x[:, None] * y[None, :]
            y = c / (Ff * x[:, None] / (1.0 + xy)).sum(axis=0)
            xy = x[:, None] * y[None, :]
            sub = Ff * xy / (1.0 + xy)
            err = max(
                np.abs(sub.sum(axis=1) - r).max(), np.abs(sub.sum(axis=0) - c).max()
            )
            if err < tol:
                break

    if not err < tol:
        from nx_backbone.statistical import _external_stacklevel

        warnings.warn(
            f"BiCM fit did not converge in {max_iter} iterations "
            f"(max margin error {err:.3g} > tol={tol:g}).",
            RuntimeWarning,
            stacklevel=_external_stacklevel(),
        )

    block = P[np.ix_(rows, cols)]
    block[F] = sub[F]
    P[np.ix_(rows, cols)] = block
    return P


def _bicm_classes(row_deg, col_deg, tol=1e-8, max_iter=10000):
    """Unconstrained BiCM probabilities grouped by degree.

    Without edge constraints ``P[i, k]`` depends only on the degrees of row
    ``i`` and column ``k``, so the fit is returned compactly as
    ``(Q, row_class, col_class)`` with ``P = Q[row_class][:, col_class]``,
    where the classes index the distinct row and column degrees.  This
    follows :func:`_bicm_fit` step by step (same peeling of empty and full
    rows/columns, same fixed-point iteration on the distinct residual
    degrees), so the expanded matrix is bit-identical to ``_bicm_fit(R)``,
    but needs only the degree sequences: memory is ``O(n_rows + n_cols)``
    instead of ``O(n_rows * n_cols)``.
    """
    import numpy as np

    row_deg = np.asarray(row_deg, dtype=np.int64)
    col_deg = np.asarray(col_deg, dtype=np.int64)
    n_rows, n_cols = len(row_deg), len(col_deg)
    _, r_rep, row_class = np.unique(row_deg, return_index=True, return_inverse=True)
    _, c_rep, col_class = np.unique(col_deg, return_index=True, return_inverse=True)
    Q = np.zeros((len(r_rep), len(c_rep)), dtype=float)
    if n_rows == 0 or n_cols == 0:
        return Q, row_class, col_class

    # Peel rows/columns whose free cells are all forced to 0 or 1.  Cells are
    # fixed a whole row or column at a time, so an unpeeled row's free cells
    # are exactly the unpeeled columns, and its fixed mass is the number of
    # columns peeled at 1 (and vice versa).
    never = np.iinfo(np.int64).max
    r_round = np.full(n_rows, never)
    c_round = np.full(n_cols, never)
    r_val = np.zeros(n_rows)
    c_val = np.zeros(n_cols)
    r_active = np.ones(n_rows, dtype=bool)
    c_active = np.ones(n_cols, dtype=bool)
    ones_r = ones_c = 0
    rnd = 0
    while True:
        r_free = int(c_active.sum())
        c_free = int(r_active.sum())
        r_res = row_deg - ones_c
        c_res = col_deg - ones_r
        rows0 = r_active & (r_free > 0) & (r_res == 0)
        rows1 = r_active & (r_free > 0) & (r_res == r_free)
        cols0 = c_active & (c_free > 0) & (c_res == 0)
        cols1 = c_active & (c_free > 0) & (c_res == c_free)
        if not (rows0.any() or rows1.any() or cols0.any() or cols1.any()):
            break
        r_val[rows1] = 1.0
        c_val[cols1] = 1.0
        r_round[rows0 | rows1] = rnd
        c_round[cols0 | cols1] = rnd
        r_active &= ~(rows0 | rows1)
        c_active &= ~(cols0 | cols1)
        ones_r += int(rows1.sum())
        ones_c += int(cols1.sum())
        rnd += 1

    rows = np.flatnonzero(r_active) if c_active.any() else np.zeros(0, dtype=int)
    cols = np.flatnonzero(c_active) if r_active.any() else np.zeros(0, dtype=int)
    Pu = None
    if rows.size:
        r = (row_deg - ones_c)[rows].astype(float)
        c = (col_deg - ones_r)[cols].astype(float)
        total = r.sum()
        ru, rinv, rn = np.unique(r, return_inverse=True, return_counts=True)
        cu, cinv, cn = np.unique(c, return_inverse=True, return_counts=True)
        x = ru / np.sqrt(total)
        y = cu / np.sqrt(total)
        err = np.inf
        for _ in range(max_iter):
            xy = x[:, None] * y[None, :]
            x = ru / ((cn * y)[None, :] / (1.0 + xy)).sum(axis=1)
            xy = x[:, None] * y[None, :]
            y = cu / ((rn * x)[:, None] / (1.0 + xy)).sum(axis=0)
            xy = x[:, None] * y[None, :]
            Pu = xy / (1.0 + xy)
            err = max(
                np.abs((Pu * cn).sum(axis=1) - ru).max(),
                np.abs((Pu * rn[:, None]).sum(axis=0) - cu).max(),
            )
            if err < tol:
                break
        if not err < tol:
            from nx_backbone.statistical import _external_stacklevel

            warnings.warn(
                f"BiCM fit did not converge in {max_iter} iterations "
                f"(max margin error {err:.3g} > tol={tol:g}).",
                RuntimeWarning,
                stacklevel=_external_stacklevel(),
            )
        r_pos = np.zeros(n_rows, dtype=np.intp)
        c_pos = np.zeros(n_cols, dtype=np.intp)
        r_pos[rows] = rinv.ravel()
        c_pos[cols] = cinv.ravel()

    # A cell takes the value of whichever of its row and column was peeled
    # first (rows first within a round), else the fitted probability.
    rr = r_round[r_rep][:, None]
    cr = c_round[c_rep][None, :]
    free = (rr == never) & (cr == never)
    Q = np.where(rr <= cr, r_val[r_rep][:, None], c_val[c_rep][None, :])
    if Pu is not None and free.any():
        Q[free] = Pu[np.ix_(r_pos[r_rep], c_pos[c_rep])][free]
    return Q, row_class, col_class


@overload
def bicm(
    B: GraphInput,
    agent_nodes: Iterable[Hashable] | None = ...,
    return_labels: Literal[False] = ...,
    *,
    tol: float = ...,
    max_iter: int = ...,
    agent_labels: Sequence[Hashable] | None = ...,
    artifact_labels: Sequence[Hashable] | None = ...,
) -> np.ndarray: ...  # numpydoc ignore=GL08
@overload
def bicm(
    B: GraphInput,
    agent_nodes: Iterable[Hashable] | None = ...,
    *,
    return_labels: Literal[True],
    tol: float = ...,
    max_iter: int = ...,
    agent_labels: Sequence[Hashable] | None = ...,
    artifact_labels: Sequence[Hashable] | None = ...,
) -> tuple[np.ndarray, list[Hashable], list[Hashable]]: ...  # numpydoc ignore=GL08
@overload
def bicm(
    B: GraphInput,
    agent_nodes: Iterable[Hashable] | None = ...,
    return_labels: bool = ...,
    *,
    tol: float = ...,
    max_iter: int = ...,
    agent_labels: Sequence[Hashable] | None = ...,
    artifact_labels: Sequence[Hashable] | None = ...,
) -> (
    np.ndarray | tuple[np.ndarray, list[Hashable], list[Hashable]]
): ...  # numpydoc ignore=GL08
@_graph_or_matrix
def bicm(
    B: GraphInput,
    agent_nodes: Iterable[Hashable] | None = None,
    return_labels: bool = False,
    *,
    tol: float = 1e-8,
    max_iter: int = 10000,
    agent_labels: Sequence[Hashable] | None = None,
    artifact_labels: Sequence[Hashable] | None = None,
) -> np.ndarray | tuple[np.ndarray, list[Hashable], list[Hashable]]:
    """Estimate Bipartite Configuration Model edge probabilities.

    Fits the maximum-entropy BiCM [1]_: ``P[i, k] = x_i y_k / (1 + x_i y_k)``
    where the fitness parameters solve ``sum_k P[i, k] = r_i`` and
    ``sum_i P[i, k] = c_k`` for the observed agent degrees ``r`` and artifact
    degrees ``c``.  The fixed point
    ``x_i = r_i / sum_k y_k / (1 + x_i y_k)``,
    ``y_k = c_k / sum_i x_i / (1 + x_i y_k)`` is iterated to convergence.
    Degree-0 rows/columns get probability 0 and full-degree rows/columns get
    probability 1 (they are fixed before solving).

    Parameters
    ----------
    B : graph or array-like
        An undirected bipartite NetworkX graph, or an agents x artifacts
        binary incidence matrix (NumPy array, SciPy sparse array or matrix,
        or pandas ``DataFrame``).
    agent_nodes : iterable or None, optional (default=None)
        Nodes in the "agent" partition of a graph *B*.  If ``None`` they are
        inferred as in :func:`backbone_from_projection`.  Must be ``None``
        for a matrix *B*.
    return_labels : bool, optional (default=False)
        If ``True``, also return ``(agents, artifacts)`` labels.
    tol : float, optional (default=1e-8)
        Convergence tolerance on the maximum absolute error between expected
        and observed degrees.
    max_iter : int, optional (default=10000)
        Maximum number of fixed-point iterations.  A :class:`RuntimeWarning` is
        emitted if the fit has not converged.
    agent_labels, artifact_labels : sequence or None, optional
        Row and column labels of a matrix *B*.  Only valid with a matrix *B*.

    Returns
    -------
    P : np.ndarray
        Probability matrix of shape ``(n_agents, n_artifacts)`` where
        ``P[i, k]`` is the estimated probability of an edge between
        agent ``i`` and artifact ``k``.  Rows and columns are ordered by
        ``str`` of their labels, or as in *B* if *B* is an array or a
        ``DataFrame`` without labels (pandas numbers them from 0).
    (P, agents, artifacts) : tuple
        Returned when ``return_labels=True``.

    Raises
    ------
    NetworkXError
        If *B* is not bipartite or *agent_nodes* is not one side of it.
    NetworkXNotImplemented
        If *B* is directed or a multigraph.
    ValueError
        If a matrix *B* is not two-dimensional and binary, or its labels do
        not match its shape, if *max_iter* is below 1, or if *tol* is
        negative.

    Warns
    -----
    RuntimeWarning
        If the fixed point did not converge within *max_iter* iterations.

    See Also
    --------
    sdsm

    References
    ----------
    .. [1] Saracco, F., Di Clemente, R., Gabrielli, A., & Squartini, T. (2015).
       Randomizing bipartite networks: the case of the World Trade Web.
       *Scientific Reports*, 5, 10595.

    Examples
    --------
    >>> import networkx as nx
    >>> import numpy as np
    >>> from nx_backbone import bicm
    >>> B = nx.davis_southern_women_graph()
    >>> women = [n for n, d in B.nodes(data=True) if d["bipartite"] == 0]
    >>> P, agents, artifacts = bicm(B, women, return_labels=True)
    >>> degrees = np.array([B.degree(a) for a in agents])
    >>> bool(np.allclose(P.sum(axis=1), degrees, atol=1e-6))
    True
    """
    import numpy as np

    check_solver(max_iter, tol)
    inc = _incidence(B, agent_nodes, agent_labels, artifact_labels)
    Q, row_class, col_class = _bicm_classes(
        *_degrees(inc.R), tol=tol, max_iter=max_iter
    )
    P = Q[row_class][:, col_class]
    agents, artifacts = inc.agents, inc.artifacts
    if not isinstance(B, nx.Graph):
        # Without labels the result has the order of the matrix or table.
        if agent_labels is None and _is_unlabeled(B, "index"):
            P = P[np.argsort(agents)]
            agents = sorted(agents)
        if artifact_labels is None and _is_unlabeled(B, "columns"):
            P = P[:, np.argsort(artifacts)]
            artifacts = sorted(artifacts)
    if return_labels:
        return P, agents, artifacts
    return P


# =====================================================================
# Curveball / fastball sampling
# =====================================================================


def _curveball_trades(row_sets, n_swaps, rng):
    """Apply ``n_swaps`` curveball trades in place to a list of row sets."""
    n_rows = len(row_sets)
    if n_rows < 2 or n_swaps <= 0:
        return
    first = rng.integers(0, n_rows, size=n_swaps)
    second = rng.integers(0, n_rows - 1, size=n_swaps)
    second = second + (second >= first)
    for r1, r2 in zip(first.tolist(), second.tolist()):
        s1 = row_sets[r1]
        s2 = row_sets[r2]
        only1 = s1 - s2
        if not only1:
            continue
        only2 = s2 - s1
        if not only2:
            continue
        common = s1 & s2
        trade_pool = list(only1) + list(only2)
        rng.shuffle(trade_pool)
        keep1 = len(only1)
        row_sets[r1] = common | set(trade_pool[:keep1])
        row_sets[r2] = common | set(trade_pool[keep1:])


def _rows_to_matrix(row_sets, n_cols):
    import numpy as np

    out = np.zeros((len(row_sets), n_cols), dtype=int)
    for i, cols in enumerate(row_sets):
        if cols:
            out[i, list(cols)] = 1
    return out


def fastball(
    matrix: npt.ArrayLike, n_swaps: int | None = None, seed: Seed = None
) -> np.ndarray:
    """Randomize a binary matrix while preserving row and column sums.

    This is a Curveball-style randomizer commonly used for bipartite
    null-model generation.

    Parameters
    ----------
    matrix : array-like
        Binary matrix with shape ``(n_rows, n_cols)``.
    n_swaps : int or None, optional
        Number of row-pair trades. Defaults to ``5 * n_rows``.
    seed : integer, random_state, or None (default)
        Random state for the trades: an integer, a :class:`random.Random`, or a
        NumPy ``RandomState`` or ``Generator``.  See
        :ref:`Randomness<networkx:randomness>`.

    Returns
    -------
    randomized : np.ndarray
        Randomized binary matrix with preserved row/column sums.

    Raises
    ------
    ValueError
        If *matrix* is not two-dimensional or *n_swaps* is negative.

    Warns
    -----
    UserWarning
        If *matrix* has entries other than 0 and 1.

    See Also
    --------
    fdsm

    References
    ----------
    .. [1] Godard, K., & Neal, Z. P. (2022). fastball: a fast algorithm to
       randomly sample bipartite graphs with fixed degree sequences. *Journal of Complex
       Networks*, 10(6), cnac049.

    Examples
    --------
    >>> import numpy as np
    >>> from nx_backbone import fastball
    >>> M = np.array([[1, 0, 1], [0, 1, 1], [1, 1, 0]])
    >>> S = fastball(M, seed=1)
    >>> bool((S.sum(axis=0) == M.sum(axis=0)).all() and (S.sum(axis=1) == M.sum(axis=1)).all())
    True
    """
    import numpy as np

    M = np.asarray(matrix)
    if M.ndim != 2:
        raise ValueError("matrix must be two-dimensional")

    if n_swaps is not None and n_swaps < 0:
        raise ValueError("n_swaps must be >= 0")

    R = (M > 0).astype(int)
    if (R != M).any():
        warnings.warn(
            "fastball: the matrix has entries other than 0 and 1; entries above 0 "
            "count as 1, all others as 0.",
            UserWarning,
            stacklevel=2,
        )
    n_rows, n_cols = R.shape
    if n_rows == 0 or n_cols == 0:
        return R.copy()

    if n_swaps is None:
        n_swaps = max(1, n_rows * 5)

    rng = as_generator(seed)
    row_sets = [set(np.flatnonzero(R[i]).tolist()) for i in range(n_rows)]
    _curveball_trades(row_sets, n_swaps, rng)
    return _rows_to_matrix(row_sets, n_cols)


def _row_sets(R):
    """Row supports of a dense or sparse binary matrix as a list of sets."""
    import numpy as np
    import scipy.sparse as sp

    if sp.issparse(R):
        R = sp.csr_array(R)
        R.sort_indices()
        return [
            set(R.indices[R.indptr[i] : R.indptr[i + 1]].tolist())
            for i in range(R.shape[0])
        ]
    return [set(np.flatnonzero(row).tolist()) for row in np.asarray(R)]


def _row_sets_to_csr(row_sets, n_cols):
    import numpy as np
    import scipy.sparse as sp

    lengths = np.fromiter(
        (len(s) for s in row_sets), dtype=np.int64, count=len(row_sets)
    )
    indptr = np.concatenate(([0], np.cumsum(lengths)))
    indices = np.fromiter(
        itertools.chain.from_iterable(row_sets), dtype=np.int64, count=int(indptr[-1])
    )
    data = np.ones(len(indices), dtype=np.int64)
    return sp.csr_array((data, indices, indptr), shape=(len(row_sets), n_cols))


def _fdsm_row_sets(R, trials, rng, burn_in=None, thin=None):
    """Yield ``trials`` FDSM samples (as row sets) via a curveball Markov chain.

    The chain starts at the observed matrix ``R`` (dense or sparse), runs
    ``burn_in`` trades, then yields a sample every ``thin`` trades.  Every
    sample has exactly the row and column sums of ``R``.  The same list of
    sets is yielded each time, updated in place.
    """
    n_rows = R.shape[0]
    if burn_in is None:
        burn_in = 10 * n_rows
    if thin is None:
        thin = 5 * n_rows
    if burn_in < 0 or thin < 0:
        raise ValueError("burn_in and thin must be >= 0")
    row_sets = _row_sets(R)
    _curveball_trades(row_sets, burn_in, rng)
    for _ in range(trials):
        _curveball_trades(row_sets, thin, rng)
        yield row_sets


def _sorted_upper_keys(C, n):
    """``(keys, values)`` of the strict upper triangle of sparse ``C``, by key."""
    import numpy as np

    C = C.tocoo()
    up = C.row < C.col
    keys = C.row[up].astype(np.int64) * n + C.col[up]
    vals = C.data[up]
    order = np.argsort(keys, kind="stable")
    return keys[order], vals[order]


def _lookup(keys, query):
    """Positions of ``query`` in sorted ``keys`` and a found mask."""
    import numpy as np

    pos = np.searchsorted(keys, query)
    if len(keys) == 0:
        return pos, np.zeros(len(query), dtype=bool)
    pos = np.minimum(pos, len(keys) - 1)
    return pos, keys[pos] == query


# =====================================================================
# Fixed fill / row / column models -- Neal et al. (2021)
# =====================================================================


def _fixedfill_pmf(n_agents, n_artifacts, n_filled):
    """Exact co-occurrence pmf for one agent pair under the fixed-fill model.

    The null is uniform over all ``n_agents x n_artifacts`` binary matrices
    with ``n_filled`` ones.  If the two agents' rows hold ``s`` ones (a
    hypergeometric count), the number of placements with exactly ``x`` shared
    columns is ``C(n, x) C(n - x, s - 2x) 2^(s - 2x)``, so

    ``P(X = x) = sum_s C(n, x) C(n - x, s - 2x) 2^(s - 2x) C(N - 2n, F - s) / C(N, F)``

    with ``n`` artifacts, ``N = n_agents * n`` cells and ``F`` filled cells.
    """
    import numpy as np
    from scipy.special import gammaln, logsumexp

    n = int(n_artifacts)
    N = int(n_agents) * n
    F = int(n_filled)
    K = 2 * n

    def lchoose(a, b):
        return gammaln(a + 1) - gammaln(b + 1) - gammaln(a - b + 1)

    pmf = np.zeros(n + 1, dtype=float)
    log_total = lchoose(N, F)
    for x in range(n + 1):
        lo = max(2 * x, F - (N - K))
        hi = min(K, F, n + x)
        if lo > hi:
            continue
        s = np.arange(lo, hi + 1, dtype=float)
        log_terms = (
            lchoose(n, x)
            + lchoose(n - x, s - 2 * x)
            + (s - 2 * x) * np.log(2.0)
            + lchoose(N - K, F - s)
            - log_total
        )
        pmf[x] = np.exp(logsumexp(log_terms))
    total = pmf.sum()
    if total > 0:
        pmf /= total
    return pmf


def _per_distinct(func, k, a, b, base):
    """Evaluate ``func(k, a, b)`` once per distinct ``(k, a, b)`` triple.

    ``k``, ``a`` and ``b`` are non-negative integer arrays with ``a, b <
    base``.  The results (a tuple of arrays or ``None``) are broadcast back to
    every pair; element-wise functions give exactly the values they would
    give on the full arrays.
    """
    import numpy as np

    k = np.asarray(k, dtype=np.int64)
    a = np.asarray(a, dtype=np.int64)
    b = np.asarray(b, dtype=np.int64)
    keys = (k * base + a) * base + b
    _, first, inverse = np.unique(keys, return_index=True, return_inverse=True)
    out = func(k[first], a[first], b[first])
    return tuple(None if x is None else np.asarray(x)[inverse] for x in out)


def _certain_tails(i, j, k):
    """Pair tails without artifacts: no pair ever shares one."""
    import numpy as np

    return np.ones(len(i)), np.ones(len(i))


def _fixedfill_tails(inc, *, signed=False):
    """Pair tails under the fixed-fill model (identical for every pair)."""
    na, nf = inc.R.shape
    if na < 2:
        return None
    if nf == 0:
        return _certain_tails
    pmf = _fixedfill_pmf(na, nf, int(inc.R.sum()))
    return lambda i, j, k: _pmf_tails(pmf, k)


def _fixedrow_tails(inc, *, signed=False):
    """Pair tails under the fixed-row model: hypergeometric in the degrees."""
    import numpy as np
    from scipy import stats as sp_stats

    na, nf = inc.R.shape
    if na < 2:
        return None
    if nf == 0:
        return _certain_tails
    deg, _ = _degrees(inc.R)

    def hypergeom_tails(k, di, dj):
        # The law is symmetric in the two degrees, so evaluate it in one
        # order: the floating-point tails then do not depend on which agent
        # comes first.
        d_lo, d_hi = np.minimum(di, dj), np.maximum(di, dj)
        p_hi = sp_stats.hypergeom.sf(k - 1, nf, d_lo, d_hi)
        if not signed:
            return p_hi, None
        p_lo = sp_stats.hypergeom.cdf(k, nf, d_lo, d_hi)
        # A degree of exactly nf / 2 makes the law symmetric about its mean
        # di * dj / nf; a count at that mean has equal tails in exact
        # arithmetic, which make a tie (sign -1) here too.
        tie = ((2 * di == nf) | (2 * dj == nf)) & (k * nf == di * dj)
        return p_hi, np.where(tie, p_hi, p_lo)

    # The tails depend only on (k, d_i, d_j).
    return lambda i, j, k: _per_distinct(hypergeom_tails, k, deg[i], deg[j], nf + 1)


def _fixedcol_tails(inc, *, signed=False):
    """Pair tails under the fixed-column model (identical for every pair)."""
    import numpy as np

    na, nf = inc.R.shape
    if na < 2:
        return None
    if nf == 0:
        return _certain_tails
    _, col_deg = _degrees(inc.R)
    col_sums = col_deg.astype(float)
    pair_prob = np.clip(col_sums * (col_sums - 1) / (na * (na - 1)), 0.0, 1.0)
    pmf = _poisson_binomial_pmf(pair_prob)
    return lambda i, j, k: _pmf_tails(pmf, k)


def _null_projections(model, B, rng, weight="weight", agent_nodes=None):
    """Yield projections of networks from the null of a bipartite *model*.

    *model* is ``"sdsm"``, ``"fdsm"``, ``"fixedfill"``, ``"fixedrow"`` or
    ``"fixedcol"``.  Each graph is the :func:`simple_projection` of an incidence
    matrix drawn from the null of that function.
    """
    import numpy as np
    import scipy.sparse as sp

    inc = _incidence(B, agent_nodes)
    R = inc.R
    row_deg, col_deg = _degrees(R)

    def fixed_rows(degrees, n_cols):
        # The ranks of random numbers put each row's ones in random places.
        order = np.argsort(rng.random((len(degrees), n_cols)), axis=1)
        return (np.argsort(order, axis=1) < degrees[:, None]).astype(np.int64)

    def fixed_fill():
        M = np.zeros(R.shape[0] * R.shape[1], dtype=np.int64)
        M[rng.choice(len(M), size=int(R.sum()), replace=False)] = 1
        return M.reshape(R.shape)

    if model == "fdsm":
        chain = _fdsm_row_sets(R, sys.maxsize, rng)
        matrices = (_row_sets_to_csr(row_sets, R.shape[1]) for row_sets in chain)
    else:
        if model == "sdsm":
            Q, row_class, col_class = _bicm_classes(row_deg, col_deg)
            P = Q[row_class][:, col_class]
        draw = {
            "sdsm": lambda: (rng.random(R.shape) < P).astype(np.int64),
            "fixedfill": fixed_fill,
            "fixedrow": lambda: fixed_rows(row_deg, R.shape[1]),
            "fixedcol": lambda: fixed_rows(col_deg, R.shape[0]).T,
        }[model]
        matrices = (sp.csr_array(draw()) for _ in itertools.count())
    for M in matrices:
        yield _projection_graph(inc._replace(R=M), "simple", weight=weight)


@no_effect("projection_max_iter", "projection_tol")
@_graph_or_matrix
def fixedfill(
    B: GraphInput,
    agent_nodes: Iterable[Hashable] | None = None,
    alpha: float | None = 0.05,
    signed: bool = False,
    projection: str = "simple",
    projection_weight: str = "weight",
    projection_directed: bool = False,
    projection_max_iter: int = 1000,
    projection_tol: float = 1e-12,
    *,
    agent_labels: Sequence[Hashable] | None = None,
    artifact_labels: Sequence[Hashable] | None = None,
) -> nx.Graph:
    """Backbone from the fixed-fill null model for bipartite projections.

    Under the fixed fill model (FFM) [1]_ every bipartite matrix with the same
    number of agents, artifacts and edges (filled cells) is equally likely.
    The co-occurrence count of every agent pair then has the same exact
    distribution, obtained by conditioning on how many of the filled cells
    fall in the pair's two rows; the p-value is its upper tail at the
    observed count (and the lower tail too when ``signed=True``).

    Parameters
    ----------
    B : graph or array-like
        An undirected bipartite NetworkX graph, or an agents x artifacts
        binary incidence matrix (NumPy array, SciPy sparse array or matrix,
        or pandas ``DataFrame``).
    agent_nodes : iterable or None, optional (default=None)
        Nodes in the "agent" partition of a graph *B*.  If ``None`` they are
        inferred as in :func:`backbone_from_projection`.  Must be ``None``
        for a matrix *B*.
    alpha : float or None, optional (default=0.05)
        Significance level; only pairs with p-value ``< alpha`` are kept.
        ``None`` keeps every pair.
    signed : bool, optional (default=False)
        If ``True``, run a two-tailed test: the stored p-value becomes
        two-sided and a ``"sign"`` edge attribute marks significantly strong
        (``+1``) versus significantly weak (``-1``) co-occurrences.
    projection : {"simple", "hyper", "newman", "probs", "ycn"}, optional
        Projection weighting assigned to each returned edge (see
        :func:`bipartite_projection`).
    projection_weight : str, optional (default="weight")
        Edge attribute name for the projection weight.
    projection_directed : bool, optional (default=False)
        Not supported for the undirected backbone (raises if ``True``).
    projection_max_iter : int, optional (default=1000)
        Deprecated: no effect (see :func:`ycn_projection`).
    projection_tol : float, optional (default=1e-12)
        Deprecated: no effect (see :func:`ycn_projection`).
    agent_labels, artifact_labels : sequence or None, optional
        Row and column labels of a matrix *B*.  Only valid with a matrix *B*.

    Returns
    -------
    backbone : graph
        Graph on the agent nodes whose edges are the significant pairs, each
        with a ``"fixedfill_pvalue"`` attribute and the projection weight.

    Raises
    ------
    NetworkXError
        If *B* is not bipartite or *agent_nodes* is not one side of it.
    NetworkXNotImplemented
        If *B* is directed or a multigraph.
    ValueError
        If *alpha* is outside [0, 1], *projection* is unknown,
        ``projection_directed=True``, or a matrix *B* is invalid.

    See Also
    --------
    fixedrow, fixedcol, sdsm, fdsm, backbone_from_projection

    References
    ----------
    .. [1] Neal, Z. P., Domagalski, R., & Sagan, B. (2021). Comparing
       alternatives to the fixed degree sequence model. *Scientific
       Reports*, 11, 23929.

    Examples
    --------
    >>> import networkx as nx
    >>> from nx_backbone import fixedfill
    >>> B = nx.davis_southern_women_graph()
    >>> women = [n for n, d in B.nodes(data=True) if d["bipartite"] == 0]
    >>> H = fixedfill(B, women, alpha=0.05)
    >>> all(d["fixedfill_pvalue"] < 0.05 for _, _, d in H.edges(data=True))
    True
    """
    check_alpha(alpha, optional=True)
    inc = _incidence(B, agent_nodes, agent_labels, artifact_labels)
    return _score_pairs(
        inc,
        _fixedfill_tails(inc, signed=signed),
        "fixedfill_pvalue",
        signed=signed,
        alpha=alpha,
        projection=projection,
        projection_weight=projection_weight,
        projection_directed=projection_directed,
    )


@no_effect("projection_max_iter", "projection_tol")
@_graph_or_matrix
def fixedrow(
    B: GraphInput,
    agent_nodes: Iterable[Hashable] | None = None,
    alpha: float | None = 0.05,
    signed: bool = False,
    projection: str = "simple",
    projection_weight: str = "weight",
    projection_directed: bool = False,
    projection_max_iter: int = 1000,
    projection_tol: float = 1e-12,
    *,
    agent_labels: Sequence[Hashable] | None = None,
    artifact_labels: Sequence[Hashable] | None = None,
) -> nx.Graph:
    """Backbone from the fixed-row null model for bipartite projections.

    Under the fixed row model (FRM) [1]_ each agent keeps its degree ``d_i``
    and its artifacts are a uniformly random ``d_i``-subset of all
    artifacts, so the co-occurrence of agents ``i`` and ``j`` is exactly
    hypergeometric with parameters ``(n_artifacts, d_i, d_j)``.

    Parameters
    ----------
    B : graph or array-like
        An undirected bipartite NetworkX graph, or an agents x artifacts
        binary incidence matrix (NumPy array, SciPy sparse array or matrix,
        or pandas ``DataFrame``).
    agent_nodes : iterable or None, optional (default=None)
        Nodes in the "agent" partition of a graph *B*.  If ``None`` they are
        inferred as in :func:`backbone_from_projection`.  Must be ``None``
        for a matrix *B*.
    alpha : float or None, optional (default=0.05)
        Significance level; only pairs with p-value ``< alpha`` are kept.
        ``None`` keeps every pair.
    signed : bool, optional (default=False)
        If ``True``, run a two-tailed test: the stored p-value becomes
        two-sided and a ``"sign"`` edge attribute marks significantly strong
        (``+1``) versus significantly weak (``-1``) co-occurrences.
    projection : {"simple", "hyper", "newman", "probs", "ycn"}, optional
        Projection weighting assigned to each returned edge (see
        :func:`bipartite_projection`).
    projection_weight : str, optional (default="weight")
        Edge attribute name for the projection weight.
    projection_directed : bool, optional (default=False)
        Not supported for the undirected backbone (raises if ``True``).
    projection_max_iter : int, optional (default=1000)
        Deprecated: no effect (see :func:`ycn_projection`).
    projection_tol : float, optional (default=1e-12)
        Deprecated: no effect (see :func:`ycn_projection`).
    agent_labels, artifact_labels : sequence or None, optional
        Row and column labels of a matrix *B*.  Only valid with a matrix *B*.

    Returns
    -------
    backbone : graph
        Graph on the agent nodes whose edges are the significant pairs, each
        with a ``"fixedrow_pvalue"`` attribute and the projection weight.

    Raises
    ------
    NetworkXError
        If *B* is not bipartite or *agent_nodes* is not one side of it.
    NetworkXNotImplemented
        If *B* is directed or a multigraph.
    ValueError
        If *alpha* is outside [0, 1], *projection* is unknown,
        ``projection_directed=True``, or a matrix *B* is invalid.

    See Also
    --------
    fixedfill, fixedcol, sdsm, fdsm, backbone_from_projection

    Notes
    -----
    With ``signed=True`` a pair is signed ``+1`` when its upper tail is
    smaller than its lower tail and ``-1`` otherwise, as in R ``backbone``,
    so a tie is ``-1``.  When ``d_i`` or ``d_j`` is half the number of
    artifacts the hypergeometric law is symmetric about its mean
    ``d_i d_j / n_artifacts``, and a pair observed at that mean has two
    equal tails.  They are made exactly equal, so the pair is signed ``-1``
    whatever the floating-point rounding (R signs such pairs by the
    rounding).  Its two-sided p-value is 1.

    References
    ----------
    .. [1] Neal, Z. P., Domagalski, R., & Sagan, B. (2021). Comparing
       alternatives to the fixed degree sequence model. *Scientific
       Reports*, 11, 23929.

    Examples
    --------
    >>> import networkx as nx
    >>> from nx_backbone import fixedrow
    >>> B = nx.davis_southern_women_graph()
    >>> women = [n for n, d in B.nodes(data=True) if d["bipartite"] == 0]
    >>> H = fixedrow(B, women, alpha=0.05)
    >>> all(d["fixedrow_pvalue"] < 0.05 for _, _, d in H.edges(data=True))
    True
    """
    check_alpha(alpha, optional=True)
    inc = _incidence(B, agent_nodes, agent_labels, artifact_labels)
    return _score_pairs(
        inc,
        _fixedrow_tails(inc, signed=signed),
        "fixedrow_pvalue",
        signed=signed,
        alpha=alpha,
        projection=projection,
        projection_weight=projection_weight,
        projection_directed=projection_directed,
    )


@no_effect("projection_max_iter", "projection_tol")
@_graph_or_matrix
def fixedcol(
    B: GraphInput,
    agent_nodes: Iterable[Hashable] | None = None,
    alpha: float | None = 0.05,
    signed: bool = False,
    projection: str = "simple",
    projection_weight: str = "weight",
    projection_directed: bool = False,
    projection_max_iter: int = 1000,
    projection_tol: float = 1e-12,
    *,
    agent_labels: Sequence[Hashable] | None = None,
    artifact_labels: Sequence[Hashable] | None = None,
) -> nx.Graph:
    """Backbone from the fixed-column null model for bipartite projections.

    Under the fixed column model (FCM) [1]_ each artifact ``k`` keeps its
    degree ``c_k`` and its agents are a uniformly random ``c_k``-subset of the
    ``m`` agents, independently across artifacts.  A given pair co-occurs on
    artifact ``k`` with probability ``c_k (c_k - 1) / (m (m - 1))``, so the
    co-occurrence count is a Poisson-binomial variable with the same
    distribution for every pair; it is computed exactly once and its tails
    give the p-values.

    Parameters
    ----------
    B : graph or array-like
        An undirected bipartite NetworkX graph, or an agents x artifacts
        binary incidence matrix (NumPy array, SciPy sparse array or matrix,
        or pandas ``DataFrame``).
    agent_nodes : iterable or None, optional (default=None)
        Nodes in the "agent" partition of a graph *B*.  If ``None`` they are
        inferred as in :func:`backbone_from_projection`.  Must be ``None``
        for a matrix *B*.
    alpha : float or None, optional (default=0.05)
        Significance level; only pairs with p-value ``< alpha`` are kept.
        ``None`` keeps every pair.
    signed : bool, optional (default=False)
        If ``True``, run a two-tailed test: the stored p-value becomes
        two-sided and a ``"sign"`` edge attribute marks significantly strong
        (``+1``) versus significantly weak (``-1``) co-occurrences.
    projection : {"simple", "hyper", "newman", "probs", "ycn"}, optional
        Projection weighting assigned to each returned edge (see
        :func:`bipartite_projection`).
    projection_weight : str, optional (default="weight")
        Edge attribute name for the projection weight.
    projection_directed : bool, optional (default=False)
        Not supported for the undirected backbone (raises if ``True``).
    projection_max_iter : int, optional (default=1000)
        Deprecated: no effect (see :func:`ycn_projection`).
    projection_tol : float, optional (default=1e-12)
        Deprecated: no effect (see :func:`ycn_projection`).
    agent_labels, artifact_labels : sequence or None, optional
        Row and column labels of a matrix *B*.  Only valid with a matrix *B*.

    Returns
    -------
    backbone : graph
        Graph on the agent nodes whose edges are the significant pairs, each
        with a ``"fixedcol_pvalue"`` attribute and the projection weight.

    Raises
    ------
    NetworkXError
        If *B* is not bipartite or *agent_nodes* is not one side of it.
    NetworkXNotImplemented
        If *B* is directed or a multigraph.
    ValueError
        If *alpha* is outside [0, 1], *projection* is unknown,
        ``projection_directed=True``, or a matrix *B* is invalid.

    See Also
    --------
    fixedfill, fixedrow, sdsm, fdsm, backbone_from_projection

    Notes
    -----
    The tail is the exact Poisson-binomial one; R ``backbone::fixedcol`` uses the
    refined normal approximation, which differs by up to 0.008 on Davis
    Southern Women.  ``fixedfill`` and ``fixedrow`` equal R to rounding error.

    References
    ----------
    .. [1] Neal, Z. P., Domagalski, R., & Sagan, B. (2021). Comparing
       alternatives to the fixed degree sequence model. *Scientific
       Reports*, 11, 23929.

    Examples
    --------
    >>> import networkx as nx
    >>> from nx_backbone import fixedcol
    >>> B = nx.davis_southern_women_graph()
    >>> women = [n for n, d in B.nodes(data=True) if d["bipartite"] == 0]
    >>> H = fixedcol(B, women, alpha=0.05)
    >>> all(d["fixedcol_pvalue"] < 0.05 for _, _, d in H.edges(data=True))
    True
    """
    check_alpha(alpha, optional=True)
    inc = _incidence(B, agent_nodes, agent_labels, artifact_labels)
    return _score_pairs(
        inc,
        _fixedcol_tails(inc, signed=signed),
        "fixedcol_pvalue",
        signed=signed,
        alpha=alpha,
        projection=projection,
        projection_weight=projection_weight,
        projection_directed=projection_directed,
    )


# =====================================================================
# High-level wrappers
# =====================================================================


@no_effect("projection_max_iter", "projection_tol")
@_graph_or_matrix
def backbone_from_projection(
    B: GraphInput,
    agent_nodes: Iterable[Hashable] | None = None,
    method: str = "sdsm",
    alpha: float | None = 0.05,
    projection: str = "simple",
    projection_weight: str = "weight",
    projection_directed: bool = False,
    projection_max_iter: int = 1000,
    projection_tol: float = 1e-12,
    mtc: str | None = "none",
    *,
    missing_as_zero: bool = True,
    agent_labels: Sequence[Hashable] | None = None,
    artifact_labels: Sequence[Hashable] | None = None,
    **kwargs: Any,
) -> nx.Graph:
    """Extract a bipartite projection backbone using method-name dispatch.

    Mirrors ``backbone::backbone_from_projection`` in R: the selected null
    model scores every agent pair, the optional multiple-testing correction
    *mtc* is applied across all tested pairs (every pair unless
    ``missing_as_zero=False``), and the pairs with (adjusted) p-value
    ``< alpha`` are returned.  The result is thresholded the same way for
    every *method*.  Pairs are scored in blocks of agent rows and only the
    significant ones become edges, so memory stays bounded for large
    projections (with *mtc* the p-values of all pairs are kept, 8 bytes
    each).

    Parameters
    ----------
    B : graph or array-like
        An undirected bipartite NetworkX graph, or an agents x artifacts
        binary incidence matrix (NumPy array, SciPy sparse array or matrix,
        or pandas ``DataFrame``), as accepted by R ``backbone``.
    agent_nodes : iterable or None, optional (default=None)
        Nodes in the "agent" partition of a graph *B*.  If ``None`` they are
        taken from the ``bipartite`` node attribute (value 0) when present,
        or from a two-coloring of a connected *B*.  With the coloring, the
        agents are the side that the first node of *B* is *not* on, and a
        warning says so, because that is often the wrong side.  Must be ``None``
        for a matrix *B*, whose rows are the agents.
    method : {"sdsm", "fdsm", "fixedfill", "fixedrow", "fixedcol"}, optional
        Null model (default ``"sdsm"``).
    alpha : float or None, optional (default=0.05)
        Significance level for the returned backbone.  ``None`` keeps every
        pair; it needs ``mtc="none"``.
    projection : {"simple", "hyper", "newman", "probs", "ycn"}, optional
        Projection weighting assigned to each returned edge (see
        :func:`bipartite_projection`).
    projection_weight : str, optional (default="weight")
        Edge attribute name for the projection weight.
    projection_directed : bool, optional (default=False)
        Not supported for the undirected backbone (raises if ``True``).
    projection_max_iter : int, optional (default=1000)
        Deprecated: no effect (see :func:`ycn_projection`).
    projection_tol : float, optional (default=1e-12)
        Deprecated: no effect (see :func:`ycn_projection`).
    mtc : string or None, optional (default="none")
        Multiple-testing correction applied before thresholding, over all
        tested agent pairs (see :func:`~nx_backbone.adjust_pvalues`).  ``None``
        and ``"none"`` apply no correction.
    missing_as_zero : bool, optional (default=True)
        If ``True``, every agent pair is tested, including pairs that never
        co-occur (co-occurrence 0).  If ``False``, as with R
        ``backbone_from_projection`` (whose default is
        ``missing_as_zero = FALSE``), pairs that never co-occur are not
        tested: they do not count toward the *mtc* correction and are never
        retained, not even as significantly weak pairs with
        ``signed=True``.  The p-values of the tested pairs are the same
        either way.  The default is ``False`` in
        :func:`backbone_from_weighted`, because a missing edge there often
        means missing data, while two agents that never meet are an
        observation.  See Notes.
    agent_labels, artifact_labels : sequence or None, optional
        Row and column labels of a matrix *B* (default ``0, 1, ...``, or a
        ``DataFrame``'s index and columns).  Only valid with a matrix *B*.
    **kwargs
        Passed to the selected model (e.g. ``signed``, ``trials``, ``seed``,
        ``prohibited``, ``required``, ``pvalue_method``).  SDSM-EC
        constraints follow :func:`sdsm`: pairs that contradict *B* are
        ignored with a ``RuntimeWarning``.

    Returns
    -------
    backbone : graph
        Graph on the agent nodes containing the significant pairs, each with
        a ``"<method>_pvalue"`` attribute (unadjusted), the projection weight
        and, for ``signed=True``, a ``"sign"`` attribute.  With
        ``method="fdsm"`` the edges and the graph also carry the Monte Carlo
        diagnostics of :func:`fdsm` (``"fdsm_pvalue_se"``,
        ``"fdsm_pvalue_upper"``; ``"fdsm_trials"``,
        ``"fdsm_pvalue_floor"``).

    Raises
    ------
    ValueError
        If *method* is unknown, *alpha* is outside [0, 1], or a matrix *B* is
        invalid.
    TypeError
        If the method does not have one of the *kwargs*.
    NetworkXError
        If *B* is not bipartite or *agent_nodes* is not one side of it, or
        an SDSM-EC constraint names nodes that are not an ``(agent,
        artifact)`` pair of *B* or is both required and prohibited.
    AmbiguousSolution
        If *agent_nodes* is ``None`` and *B* is disconnected without
        ``bipartite`` node attributes.
    NetworkXNotImplemented
        If *B* is directed or a multigraph.

    Warns
    -----
    UserWarning
        If a node without edges counts as an artifact only because it is not in
        *agent_nodes*: such a node changes the null models if it is an agent.
        Every function that reads a two-mode graph gives this warning.  A node
        whose ``bipartite`` attribute is 1 is an artifact without a warning.
    RuntimeWarning
        With ``method="fdsm"``, if no pair can be significant whatever the
        data: the Monte Carlo floor ``1 / (trials + 1)`` (``2 / (trials +
        1)`` with ``signed=True``) is so high that its smallest attainable
        adjusted p-value under *mtc*, over the tested pairs, is not below
        *alpha*.  The message gives the number of trials needed; see
        :func:`fdsm`.  The selected model may warn as well (for example
        :func:`sdsm` about ignored constraints).

    See Also
    --------
    sdsm, fdsm, fixedfill, fixedrow, fixedcol, backbone

    Notes
    -----
    By default (``missing_as_zero=True``) every agent pair counts as a test
    for *mtc*, including pairs that never co-occur; R
    ``backbone_from_projection`` with its default ``missing_as_zero = FALSE``
    counts only co-occurring pairs, so its correction is less strict when
    some pairs never meet.  Likewise, with ``signed=True`` a pair that never
    co-occurs can be significantly weak here but is never tested by R.
    ``missing_as_zero=False`` reproduces R's default; ``missing_as_zero=True``
    reproduces R's ``missing_as_zero = TRUE``.  Without *mtc* and with
    ``signed=False`` the two settings give the same backbone, because a pair
    that never co-occurs has upper-tail p-value 1.  When both tails are
    exactly equal the pair is signed ``-1``, as in R.

    Examples
    --------
    >>> import networkx as nx
    >>> from nx_backbone import backbone_from_projection
    >>> B = nx.davis_southern_women_graph()
    >>> H = backbone_from_projection(B, method="sdsm", alpha=0.05)
    >>> all(d["sdsm_pvalue"] < 0.05 for _, _, d in H.edges(data=True))
    True

    An incidence matrix gives the same backbone:

    >>> women = sorted((n for n, d in B.nodes(data=True) if d["bipartite"] == 0), key=str)
    >>> events = sorted((n for n, d in B.nodes(data=True) if d["bipartite"] == 1), key=str)
    >>> M = nx.bipartite.biadjacency_matrix(B, row_order=women, column_order=events)
    >>> H2 = backbone_from_projection(
    ...     M, method="sdsm", alpha=0.05, agent_labels=women, artifact_labels=events
    ... )
    >>> sorted(H2.edges()) == sorted(H.edges())
    True

    With ``missing_as_zero=False`` only the pairs that co-occur count toward
    the Bonferroni correction, as in R:

    >>> all_pairs = backbone_from_projection(B, method="fixedfill", alpha=0.06, mtc="bonferroni")
    >>> cooccurring = backbone_from_projection(
    ...     B, method="fixedfill", alpha=0.06, mtc="bonferroni", missing_as_zero=False
    ... )
    >>> all_pairs.number_of_edges(), cooccurring.number_of_edges()
    (0, 1)
    """
    builders: dict[str, Any] = {
        "sdsm": _sdsm_tails,
        "fdsm": _fdsm_tails,
        "fixedfill": _fixedfill_tails,
        "fixedrow": _fixedrow_tails,
        "fixedcol": _fixedcol_tails,
    }
    method_l = _lower(method)
    if method_l not in builders:
        raise ValueError(
            "Unknown projection method. Choose one of: "
            "'sdsm', 'fdsm', 'fixedfill', 'fixedrow', 'fixedcol'."
        )
    options = [
        k for k in inspect.signature(builders[method_l]).parameters if k != "inc"
    ]
    if unknown := [k for k in kwargs if k not in options]:
        raise TypeError(
            f"backbone_from_projection() with method={method!r} got unexpected "
            f"keyword argument(s) {', '.join(map(repr, unknown))}"
        )
    check_alpha(alpha, optional=True)
    if method_l == "sdsm" and "weight" in kwargs:
        from nx_backbone.statistical import _external_stacklevel

        warnings.warn(
            "backbone_from_projection: weight has no effect and is deprecated; "
            "leave it out.",
            DeprecationWarning,
            stacklevel=_external_stacklevel(),
        )
    inc = _incidence(B, agent_nodes, agent_labels, artifact_labels)
    # Score every pair, then threshold uniformly so ``mtc`` sees every test.
    return _score_pairs(
        inc,
        builders[method_l](inc, **kwargs),
        f"{method_l}_pvalue",
        signed=kwargs.get("signed", False),
        alpha=alpha,
        mtc=mtc,
        projection=projection,
        projection_weight=projection_weight,
        projection_directed=projection_directed,
        missing_as_zero=missing_as_zero,
        mc_trials=kwargs.get("trials", _FDSM_TRIALS) if method_l == "fdsm" else None,
    )


def backbone_from_weighted(
    G: GraphInput,
    method: str = "disparity",
    weight: str = "weight",
    alpha: float = 0.05,
    signed: bool = False,
    mtc: str | None = "none",
    collapse_multiedges: bool = True,
    edge_type_attr: str | None = None,
    missing_as_zero: bool = False,
    *,
    nodelist: Sequence[Hashable] | None = None,
    directed: bool = False,
    source: str = "source",
    target: str = "target",
    **kwargs: Any,
) -> nx.Graph:
    """Extract a weighted-network backbone using method-name dispatch.

    Multi-edge inputs can be collapsed automatically before scoring.

    Parameters
    ----------
    G : graph, array-like, sparse array or DataFrame
        A weighted NetworkX graph, a weighted adjacency matrix (NumPy array
        or SciPy sparse array or matrix), or a pandas edge-list
        ``DataFrame``; non-graph input is converted with
        :func:`~nx_backbone.to_graph`.
    method : string, optional (default="disparity")
        Backbone method.  With p-values: ``"disparity"``, ``"mlf"``,
        ``"lans"`` and, by function name, ``"noise_corrected_filter"``,
        ``"hypergeometric_filter"``, ``"ecm_filter"``, ``"polya_filter"``,
        ``"gloss_filter"``, ``"glab_filter"`` and ``"direction_filter"``
        (directed graphs only).  Without: ``"global"`` and
        ``"strongest_n_ties"``.  The function names of the first three and of
        ``"global"``, such as ``"disparity_filter"``, are accepted too.
    weight : string, optional (default="weight")
        Edge weight attribute (and the edge-list column or attribute that
        holds the matrix entries for non-graph *G*).
    alpha : float, optional (default=0.05)
        Significance level for the statistical methods.  ``"global"`` and
        ``"strongest_n_ties"`` compute no p-values and ignore *alpha*,
        *signed* and *mtc*.
    signed : bool, optional (default=False)
        If ``True``, use a two-tailed test so the backbone retains
        significantly strong and significantly weak edges, each annotated with
        a ``"sign"`` attribute.  Not available for ``"polya_filter"``,
        ``"gloss_filter"``, ``"glab_filter"`` and ``"direction_filter"``.
    mtc : string or None, optional (default="none")
        Multiple-testing correction applied before thresholding (see
        :func:`~nx_backbone.adjust_pvalues`).  ``None`` and ``"none"`` apply no
        correction.
    collapse_multiedges : bool, optional (default=True)
        If ``True`` and ``G`` is a ``MultiGraph`` or ``MultiDiGraph``,
        collapse parallel edges using
        :func:`~nx_backbone.multigraph_to_weighted`.
    edge_type_attr : string or None, optional (default=None)
        Edge attribute used when collapsing multi-edges. If provided, edge
        weights count distinct edge types per node pair; otherwise they count
        parallel edges.
    missing_as_zero : bool, optional (default=False)
        If ``True``, every pair of distinct nodes without an edge is tested as
        an edge of weight 0, as with ``missing_as_zero=TRUE`` in the R
        backbone package (version 3.0), and the significant ones are returned
        as edges with weight 0.  With ``signed=True`` this keeps pairs that
        interact significantly less than expected (``sign`` -1).  The tested
        pairs also count toward the ``mtc`` correction.  As in R, the
        ``"disparity"`` and ``"lans"`` nulls give a weight of 0 a lower-tail
        p-value of 0, so they keep every absent pair they can test (for
        ``"disparity"``, except pairs of two degree-1 nodes); ``"mlf"`` gives
        a graded binomial test.  See the Notes of
        :func:`~nx_backbone.disparity_filter`,
        :func:`~nx_backbone.marginal_likelihood_filter` and
        :func:`~nx_backbone.lans_filter` for how each model scores
        them.  Not available for the methods without *signed*, ``"global"``
        and ``"strongest_n_ties"``.
    nodelist : sequence or None, optional (default=None)
        Node labels for the rows and columns of an adjacency matrix *G*.
    directed : bool, optional (default=False)
        Read an adjacency matrix or edge list *G* as a directed graph; if
        ``False`` an adjacency matrix must be symmetric.
    source, target : str, optional (default="source", "target")
        Columns of an edge-list *G* holding the endpoints of each edge.
    **kwargs
        The other parameters of the method's own function, such as ``a`` of
        :func:`~nx_backbone.disparity_filter`, ``unit`` of
        :func:`~nx_backbone.ecm_filter`, or ``n`` and ``rule`` of
        :func:`~nx_backbone.strongest_n_ties`.  ``method="global"`` requires
        ``threshold=...``.  The one exception is ``method="zscore"`` of
        :func:`~nx_backbone.noise_corrected_filter`, whose name is taken here:
        call that function itself.

    Returns
    -------
    backbone : graph
        The filtered graph.

    Raises
    ------
    TypeError
        If *kwargs* holds an argument that *method* does not take.
    ValueError
        If *method* is unknown, *alpha* is outside [0, 1] for a method with
        p-values, ``method="global"`` lacks ``threshold``,
        *missing_as_zero* is ``True`` for a method that does not have it, or
        *signed* is ``True`` for a method with scores that does not have it
        (methods that only mark edges to keep ignore *signed*), an option of
        the method is invalid, or a non-graph *G* is invalid (see
        :func:`~nx_backbone.to_graph`).

    Warns
    -----
    RuntimeWarning
        If ``missing_as_zero=True`` would test more than one million absent
        node pairs.

    See Also
    --------
    backbone, backbone_from_projection, backbone_from_unweighted, to_graph

    Notes
    -----
    *nodelist*, *directed*, *source* and *target* only apply to non-graph
    input; a NetworkX graph is used as given.

    *mtc* corrects for the edges of *G* (with ``missing_as_zero=True``, for all
    pairs of nodes).  The p-values of :func:`~nx_backbone.ecm_filter` are
    probabilities over all pairs, so correct them with *missing_as_zero*, or
    call the function and :func:`~nx_backbone.threshold_filter` with
    ``n_tests``.

    Examples
    --------
    >>> import networkx as nx
    >>> from nx_backbone import backbone_from_weighted
    >>> G = nx.les_miserables_graph()
    >>> H = backbone_from_weighted(G, method="disparity", alpha=0.05)
    >>> H.number_of_edges() <= G.number_of_edges()
    True

    A SciPy sparse adjacency matrix gives the same backbone:

    >>> nodes = list(G)
    >>> A = nx.to_scipy_sparse_array(G, nodelist=nodes)
    >>> H2 = backbone_from_weighted(A, method="disparity", nodelist=nodes)
    >>> dict(H2.edges) == dict(H.edges)
    True

    The edges among the three strongest of both of their endpoints:

    >>> M = backbone_from_weighted(G, method="strongest_n_ties", n=3, rule="both")
    >>> M.number_of_edges()
    57

    With ``missing_as_zero=True`` and ``signed=True``, pairs of strong nodes
    that never interact are kept as significantly weak, with weight 0:

    >>> G = nx.Graph()
    >>> G.add_weighted_edges_from([("a", "b", 20), ("c", "d", 20), ("a", "c", 1)])
    >>> S = backbone_from_weighted(G, method="mlf", signed=True, missing_as_zero=True)
    >>> sorted((u, v, d["sign"]) for u, v, d in S.edges(data=True) if d["weight"] == 0)
    [('a', 'd', -1), ('b', 'c', -1), ('b', 'd', -1)]
    """
    import nx_backbone as nb
    from nx_backbone.describe import SCORE_KEYS

    G = nb.to_graph(
        G,
        nodelist=nodelist,
        directed=directed,
        source=source,
        target=target,
        weight=weight,
    )
    if collapse_multiedges and G.is_multigraph():
        G = nb.multigraph_to_weighted(G, weight=weight, edge_type_attr=edge_type_attr)

    name = _WEIGHTED_METHODS.get(_lower(method))
    if name is None:
        raise ValueError(
            "Unknown weighted method. Choose one of: 'disparity', 'mlf', 'lans', "
            "'global', "
            + ", ".join(repr(k) for k, v in _WEIGHTED_METHODS.items() if k == v)
            + "."
        )
    scorer, key = getattr(nb, name), SCORE_KEYS[name]
    options = set(inspect.signature(scorer).parameters)
    if hasattr(scorer, "backends"):  # NetworkX passes the call to a backend
        options |= {"backend", "backend_kwargs"}
    own = {"G", "weight", "signed", "missing_as_zero"}
    if unknown := [k for k in kwargs if k not in options - own]:
        raise TypeError(
            f"backbone_from_weighted() with method={method!r} got unexpected "
            f"keyword argument(s) {', '.join(map(repr, unknown))}"
        )
    if name == "global_threshold_filter" and kwargs.get("threshold") is None:
        raise ValueError("global threshold method requires `threshold=...`")

    flag = key.endswith("_keep")  # no p-values: alpha, signed and mtc do nothing
    for option, value in (("signed", signed), ("missing_as_zero", missing_as_zero)):
        if option in options:
            kwargs[option] = value
        elif value and not (flag and option == "signed"):
            raise ValueError(f"method={method!r} does not support {option}=True.")

    if not flag:
        check_alpha(alpha)
    scored = scorer(G, weight=weight, **kwargs)
    if flag:
        return nb.boolean_filter(scored, key)
    return nb.threshold_filter(scored, key, alpha, mode="below", mtc=mtc)


def backbone_from_unweighted(
    G: GraphInput,
    method: str = "sparsify",
    *,
    nodelist: Sequence[Hashable] | None = None,
    directed: bool = False,
    source: str = "source",
    target: str = "target",
    **kwargs: Any,
) -> nx.Graph:
    """Extract an unweighted-network backbone using method-name dispatch.

    Parameters
    ----------
    G : graph, array-like, sparse array or DataFrame
        An unweighted NetworkX graph, an adjacency matrix (NumPy array or
        SciPy sparse array or matrix; every nonzero entry is an edge), or a
        pandas edge-list ``DataFrame``; non-graph input is converted with
        :func:`~nx_backbone.to_graph`, with edge weights only if *weight* is
        passed to ``"sparsify"``.
    method : {"sparsify", "lspar", "local_degree"}, optional
        Sparsification method (default ``"sparsify"``).
    nodelist : sequence or None, optional (default=None)
        Node labels for the rows and columns of an adjacency matrix *G*.
    directed : bool, optional (default=False)
        Read an adjacency matrix or edge list *G* as a directed graph; if
        ``False`` an adjacency matrix must be symmetric.
    source, target : str, optional (default="source", "target")
        Columns of an edge-list *G* holding the endpoints of each edge.
    **kwargs
        Passed to the selected method (e.g. ``s`` for ``"lspar"``, or
        ``weight="weight"`` for ``"sparsify"``).

    Returns
    -------
    backbone : graph
        Graph containing the retained edges.

    Raises
    ------
    ValueError
        If *method* is unknown or a non-graph *G* is invalid (see
        :func:`~nx_backbone.to_graph`).

    See Also
    --------
    backbone, backbone_from_weighted, to_graph

    Notes
    -----
    *nodelist*, *directed*, *source* and *target* only apply to non-graph
    input; a NetworkX graph is used as given.

    Examples
    --------
    >>> import networkx as nx
    >>> from nx_backbone import backbone_from_unweighted
    >>> G = nx.karate_club_graph()
    >>> H = backbone_from_unweighted(G, method="lspar", s=0.5)
    >>> H.number_of_nodes() == G.number_of_nodes()
    True

    The same backbone from a NumPy adjacency matrix:

    >>> A = nx.to_numpy_array(G, weight=None)
    >>> H2 = backbone_from_unweighted(A, method="lspar", s=0.5, nodelist=list(G))
    >>> sorted(H2.edges()) == sorted(H.edges())
    True
    """
    from nx_backbone.convert import to_graph
    from nx_backbone.filters import boolean_filter
    from nx_backbone.unweighted import local_degree, lspar, sparsify

    G = to_graph(
        G,
        nodelist=nodelist,
        directed=directed,
        source=source,
        target=target,
        weight=kwargs.get("weight"),
    )
    method_l = _lower(method)
    if method_l == "sparsify":
        scored = sparsify(G, **kwargs)
        return boolean_filter(scored, "sparsify_keep")
    if method_l == "lspar":
        scored = lspar(G, **kwargs)
        return boolean_filter(scored, "sparsify_keep")
    if method_l in ("local_degree", "localdegree"):
        scored = local_degree(G, **kwargs)
        return boolean_filter(scored, "sparsify_keep")

    raise ValueError(
        "Unknown unweighted method. Choose one of: 'sparsify', 'lspar', 'local_degree'."
    )


def backbone(G: GraphInput, method: str | None = None, **kwargs: Any) -> nx.Graph:
    """Unified dispatch wrapper across projection, weighted, and unweighted methods.

    Parameters
    ----------
    G : graph, array-like, sparse array or DataFrame
        A NetworkX graph; a matrix (NumPy array, SciPy sparse array or
        matrix, or pandas ``DataFrame``); or a pandas edge-list
        ``DataFrame``.  A matrix is read as an agents x artifacts incidence
        matrix for the projection methods (and when *method* is ``None``),
        and as an adjacency matrix for the weighted and unweighted methods.
        For those a ``DataFrame`` must be an edge list, with the *source*
        and *target* columns (default ``"source"`` and ``"target"``); pass an
        adjacency ``DataFrame`` as ``df.to_numpy()`` with
        ``nodelist=df.index``.  Without a *method* a ``DataFrame`` with those
        columns is an edge list too, and so is a list of tuples ``(source,
        target)`` or ``(source, target, weight)``.  Non-graph input to the weighted and
        unweighted methods is converted with :func:`~nx_backbone.to_graph`.
    method : string or None, optional (default=None)
        Any method name accepted by :func:`backbone_from_projection`,
        :func:`backbone_from_weighted` or :func:`backbone_from_unweighted`.
        If ``None``, the method family is chosen from *G*: incidence
        matrices and undirected simple graphs with ``bipartite`` node
        attributes use the SDSM projection backbone, graphs (and edge
        lists) with *weight* edge attributes (default ``"weight"``) use the
        disparity filter, and other graphs use ``sparsify``.
    **kwargs
        Passed to the selected wrapper (e.g. ``alpha``, ``agent_nodes``,
        ``mtc``, ``signed``, the SDSM-EC constraints ``prohibited`` and
        ``required`` (contradictory pairs are ignored with a warning, see
        :func:`sdsm`), or the conversion options ``nodelist``,
        ``directed``, ``source`` and ``target``).

    Returns
    -------
    backbone : graph
        The extracted backbone.

    Raises
    ------
    TypeError
        If *kwargs* holds an argument that the selected method does not take.
    ValueError
        If *method* is not recognized, or non-graph *G* is invalid.

    See Also
    --------
    backbone_from_projection, backbone_from_weighted, backbone_from_unweighted,
    to_graph

    Examples
    --------
    >>> import networkx as nx
    >>> from nx_backbone import backbone
    >>> B = nx.davis_southern_women_graph()
    >>> H = backbone(B, alpha=0.05)  # bipartite attributes -> SDSM
    >>> all(d["sdsm_pvalue"] < 0.05 for _, _, d in H.edges(data=True))
    True

    Naming a weighted method reads a matrix as a weighted adjacency matrix:

    >>> G = nx.les_miserables_graph()
    >>> A = nx.to_scipy_sparse_array(G, nodelist=list(G))
    >>> H = backbone(A, method="disparity", nodelist=list(G))
    >>> dict(H.edges) == dict(backbone(G, method="disparity").edges)
    True
    """
    from nx_backbone.convert import _is_dataframe, _is_edge_tuples, to_graph

    if method is not None and not isinstance(method, str):
        raise ValueError(f"Unknown method {method!r}")
    method_l = None if method is None else method.lower()
    weight = kwargs.get("weight", "weight")
    if method_l is None and _is_dataframe(G):
        source = kwargs.get("source", "source")
        target = kwargs.get("target", "target")
        if source in G.columns and target in G.columns:
            # An edge list: convert it, then choose the method from the graph.
            G = to_graph(
                G,
                directed=kwargs.pop("directed", False),
                source=kwargs.pop("source", "source"),
                target=kwargs.pop("target", "target"),
                weight=weight,
            )
    elif method_l is None and isinstance(G, list) and _is_edge_tuples(G):
        G = to_graph(G, directed=kwargs.pop("directed", False), weight=weight)
    if not isinstance(G, nx.Graph) and method_l is None:
        # Any other matrix is an incidence matrix for a bipartite projection.
        return backbone_from_projection(G, **kwargs)

    projection_methods = {"sdsm", "fdsm", "fixedfill", "fixedrow", "fixedcol"}
    unweighted_methods = {"sparsify", "lspar", "local_degree", "localdegree"}

    if method_l in projection_methods:
        return backbone_from_projection(G, method=method_l, **kwargs)
    if method_l in _WEIGHTED_METHODS:
        return backbone_from_weighted(G, method=method_l, **kwargs)
    if method_l in unweighted_methods:
        return backbone_from_unweighted(G, method=method_l, **kwargs)
    if method is not None:
        raise ValueError(f"Unknown method {method!r}")

    # Only graphs reach this point (matrices returned above); tell mypy so.
    G = cast("nx.Graph", G)
    has_bipartite_attr = any("bipartite" in data for _, data in G.nodes(data=True))
    if (
        has_bipartite_attr
        and not G.is_directed()
        and not G.is_multigraph()
        and nx.is_bipartite(G)
    ):
        return backbone_from_projection(G, **kwargs)

    weighted = any(weight in data for _, _, data in G.edges(data=True))
    if weighted:
        return backbone_from_weighted(G, **kwargs)
    return backbone_from_unweighted(G, **kwargs)


# =====================================================================
# 1. SDSM -- Neal (2014)
# =====================================================================


def _constraint_mask(pairs, name, a_idx, f_idx, shape):
    """Validate ``(agent, artifact)`` constraint pairs into a boolean mask."""
    import numpy as np

    mask = np.zeros(shape, dtype=bool)
    if pairs is None:
        return mask
    for pair in pairs:
        try:
            a, f = pair
        except (TypeError, ValueError) as err:
            raise nx.NetworkXError(
                f"{name} must contain (agent, artifact) pairs; got {pair!r}."
            ) from err
        try:
            if a in a_idx and f in f_idx:
                mask[a_idx[a], f_idx[f]] = True
                continue
            reversed_pair = f in a_idx and a in f_idx
        except TypeError as err:
            raise nx.NetworkXError(
                f"{name} must contain hashable (agent, artifact) pairs; got {pair!r}."
            ) from err
        if reversed_pair:
            raise nx.NetworkXError(
                f"{name} pairs must be ordered (agent, artifact); got "
                f"(artifact, agent) pair {pair!r}."
            )
        raise nx.NetworkXError(
            f"{name} pair {pair!r} is not an (agent, artifact) pair of nodes in B."
        )
    return mask


_MAX_LISTED_CONSTRAINTS = 5


def _drop_contradictory_constraints(R, req_mask, pro_mask, agents, artifacts):
    """Drop constraints that contradict the observed incidence matrix *R*.

    ``required`` cells that are not edges of *R* and ``prohibited`` cells that
    are edges of *R* are removed from the masks, with one ``RuntimeWarning``
    that counts and lists (up to ``_MAX_LISTED_CONSTRAINTS``) the dropped
    pairs of each kind.  A cell in both masks raises ``NetworkXError``.
    Returns the cleaned ``(req_mask, pro_mask)``.
    """
    import numpy as np

    def listed(mask):
        rows, cols = np.nonzero(mask)
        pairs = [
            (agents[i], artifacts[k])
            for i, k in zip(
                rows[:_MAX_LISTED_CONSTRAINTS], cols[:_MAX_LISTED_CONSTRAINTS]
            )
        ]
        text = ", ".join(repr(p) for p in pairs)
        if len(rows) > _MAX_LISTED_CONSTRAINTS:
            text += ", ..."
        return text

    both = req_mask & pro_mask
    if both.any():
        raise nx.NetworkXError(
            f"sdsm: {int(both.sum())} pair(s) are both required and prohibited: "
            f"{listed(both)}."
        )
    bad_req = req_mask & (R == 0)
    bad_pro = pro_mask & (R != 0)
    parts = []
    if bad_req.any():
        parts.append(
            f"{int(bad_req.sum())} required pair(s) that are not edges of B "
            f"[{listed(bad_req)}]"
        )
    if bad_pro.any():
        parts.append(
            f"{int(bad_pro.sum())} prohibited pair(s) that are edges of B "
            f"[{listed(bad_pro)}]"
        )
    if parts:
        from nx_backbone.statistical import _external_stacklevel

        warnings.warn(
            "sdsm: ignoring SDSM-EC constraints that contradict the data: "
            f"{'; '.join(parts)}.",
            RuntimeWarning,
            stacklevel=_external_stacklevel(),
        )
    return req_mask & ~bad_req, pro_mask & ~bad_pro


def _sdsm_tails(
    inc,
    *,
    signed=False,
    prohibited=None,
    required=None,
    pvalue_method="auto",
    weight=None,
):
    """Pair tails under the SDSM (``None`` when no pair can be scored).

    Without edge constraints the BiCM probabilities depend only on the
    degrees (:func:`_bicm_classes`), so the Poisson-binomial tails are
    computed once per pair of agent-degree classes and looked up per pair.
    With constraints the full probability matrix is fitted; constraints that
    contradict *B* are dropped with a warning
    (:func:`_drop_contradictory_constraints`), and if none remain the
    unconstrained path is used.
    """
    import numpy as np

    _check_pvalue_method(pvalue_method)
    agents, artifacts, R = inc.agents, inc.artifacts, inc.R
    na, nf = R.shape

    constrained = required is not None or prohibited is not None
    if constrained:
        a_idx = {v: idx for idx, v in enumerate(agents)}
        f_idx = {v: idx for idx, v in enumerate(artifacts)}
        Rd = R.toarray()
        req_mask = _constraint_mask(required, "required", a_idx, f_idx, Rd.shape)
        pro_mask = _constraint_mask(prohibited, "prohibited", a_idx, f_idx, Rd.shape)
        req_mask, pro_mask = _drop_contradictory_constraints(
            Rd, req_mask, pro_mask, agents, artifacts
        )
        constrained = bool(req_mask.any() or pro_mask.any())

    if na < 2:
        return None
    n_pairs = na * (na - 1) // 2

    if constrained:
        P = _bicm_fit(Rd, required=req_mask, prohibited=pro_mask)
        method = pvalue_method
        if method == "auto":
            # Each pair's exact table is truncated at its observed count.
            _, k_obs = _sorted_upper_keys(R @ R.T, na)
            k_obs = np.minimum(k_obs, nf)
            n_zero = (n_pairs - len(k_obs)) if signed else 0
            cost = _pb_cost(k_obs, nf, n_zero=n_zero)
            method = _resolve_pvalue_method(method, cost, n_pairs)
            if method == "rna":
                _warn_rna_fallback(cost, "every pair (edge constraints)")
        return lambda i, j, k: _pairwise_pb_tails(
            P, k, method=method, need_lower=signed, pairs=(i, j)
        )

    row_deg, col_deg = _degrees(R)
    Q, row_class, col_class = _bicm_classes(row_deg, col_deg)
    Prow = Q[:, col_class]  # the P row of each agent-degree class
    n_cls = Prow.shape[0]
    # One table per unordered pair of degree classes (P[i] * P[j] is the
    # same product for both orders).  Two agents of degrees d_a and d_b
    # co-occur at most min(d_a, d_b) times, so the table stops there.
    ca, cb = np.triu_indices(n_cls)
    cls_deg = np.unique(row_deg)
    K_tab = np.minimum(np.minimum(cls_deg[ca], cls_deg[cb]), nf)
    # A class with a single agent never pairs with itself.
    cls_size = np.bincount(row_class, minlength=n_cls)
    used = np.flatnonzero((ca != cb) | (cls_size[ca] > 1))
    method = pvalue_method
    exact_tab = used
    if method == "auto":
        method = "exact"
        cost = _pb_cost(K_tab[used], nf)
        budget = _exact_budget(n_pairs)
        if cost > budget:
            # Over budget: exact tails for the class pairs with the smallest
            # expected co-occurrence (where the RNA's tail fails), in that
            # order while they fit, and the RNA for the rest.
            mu_tab = (Prow @ Prow.T)[ca[used], cb[used]]
            rank = np.argsort(mu_tab, kind="stable")
            by_mu = used[rank]
            spent = np.cumsum(nf * (K_tab[by_mu] + 2.0))
            n_exact = int(np.searchsorted(spent, budget, side="right"))
            if n_exact < len(by_mu):
                exact_tab = np.sort(by_mu[:n_exact])
                approx = by_mu[n_exact:]
                size_a, size_b = cls_size[ca[approx]], cls_size[cb[approx]]
                n_approx = np.where(
                    ca[approx] == cb[approx],
                    size_a * (size_a - 1) // 2,
                    size_a * size_b,
                ).sum()
                method = "mixed" if n_exact else "rna"
                _warn_rna_fallback(
                    cost,
                    f"{n_approx / n_pairs:.1%} of agent pairs (those whose "
                    f"expected co-occurrence is at least {mu_tab[rank[n_exact]]:.3g})",
                )

    if method in ("rna", "mixed"):
        mu = Prow @ Prow.T
        P2 = Prow * Prow
        s2 = P2 @ P2.T
        P3 = P2 * Prow
        s3 = P3 @ P3.T

        def rna_tails(k, a, b):
            upper, lower = _rna_tails(mu[a, b], s2[a, b], s3[a, b], k)
            return upper, (lower if signed else None)

        if method == "rna":
            # The tails depend only on (k, class_i, class_j).
            return lambda i, j, k: _per_distinct(
                rna_tails, k, row_class[i], row_class[j], len(mu)
            )

    # Exact tables are stored back to back, table t at
    # offsets[t] : offsets[t] + K_tab[t] + 1.
    pair_id = np.zeros((n_cls, n_cls), dtype=np.intp)
    pair_id[ca, cb] = pair_id[cb, ca] = np.arange(len(ca))
    is_exact = np.zeros(len(ca), dtype=bool)
    is_exact[exact_tab] = True
    width = np.where(is_exact, K_tab + 1, 0)
    offsets = np.concatenate([[0], np.cumsum(width)])
    sf_flat = np.ones(int(offsets[-1]) + 1, dtype=float)
    cdf_flat = np.ones(int(offsets[-1]) + 1, dtype=float) if signed else None
    A = np.clip(np.ascontiguousarray(Prow.T, dtype=float), 0.0, 1.0)
    order, chunks = _pb_chunks(K_tab[exact_tab])
    for start, stop, Kc in chunks:
        sel = exact_tab[order[start:stop]]
        sf, cdf = _pb_tail_table(A, ca[sel], cb[sel], Kc)
        cols = np.arange(Kc + 1)
        keep = cols[None, :] <= K_tab[sel][:, None]
        pos = (offsets[sel][:, None] + cols[None, :])[keep]
        sf_flat[pos] = sf[keep]
        if signed:
            cdf_flat[pos] = cdf[keep]

    def tails(i, j, k):
        a, b = row_class[i], row_class[j]
        pid = pair_id[a, b]
        at = offsets[pid] + np.clip(k, 0, np.maximum(width[pid] - 1, 0))
        upper = sf_flat[at]
        lower = cdf_flat[at] if signed else None
        if method == "mixed":
            approx = ~is_exact[pid]
            if approx.any():
                up, lo = _per_distinct(
                    rna_tails, k[approx], a[approx], b[approx], n_cls
                )
                upper[approx] = up
                if signed:
                    lower[approx] = lo
        return upper, lower

    return tails


def _check_refine(refine, signed, particles, level_frac, max_count, moves):
    """Validate the ``refine*`` arguments of :func:`fdsm`."""
    if refine is None:
        return
    if refine != "splitting":
        raise ValueError(f"refine must be None or 'splitting', got {refine!r}")
    if signed:
        raise ValueError("refine='splitting' supports only signed=False")
    if particles < 2:
        raise ValueError("refine_particles must be >= 2")
    if not 0 < level_frac < 1:
        raise ValueError("refine_level_frac must be in (0, 1)")
    if max_count < 0:
        raise ValueError("refine_max_count must be >= 0")
    if moves is not None and moves < 1:
        raise ValueError("refine_moves must be >= 1")


def _fdsm_tails(
    inc,
    *,
    trials=_FDSM_TRIALS,
    seed=None,
    signed=False,
    burn_in=None,
    thin=None,
    refine=None,
    refine_particles=_REFINE_PARTICLES,
    refine_level_frac=_REFINE_LEVEL_FRAC,
    refine_max_count=_REFINE_MAX_COUNT,
    refine_moves=None,
):
    """Monte Carlo pair tails under the FDSM.

    Only pairs that co-occur in the data need per-sample counts: a pair with
    observed count 0 always satisfies ``random >= 0``, and for the lower tail
    it only needs the number of samples in which it co-occurs, which is
    accumulated sparsely.

    With ``refine="splitting"`` the pairs whose upper-tail count is at most
    ``refine_max_count`` are re-estimated by adaptive multilevel splitting
    (:func:`nx_backbone._splitting._refine_pairs`), starting from
    ``refine_particles`` further states of the same chain.  The returned
    function then has a ``refined`` attribute ``(keys, p, se, upper)``
    (sorted pair keys ``i * n_agents + j``), and its upper tails use the
    refined p-values.  Its ``unresolved`` attribute is the number of chosen
    pairs that splitting could not resolve, which keep their plain p-value.
    """
    import numpy as np
    import scipy.sparse as sp

    if trials < 1:
        raise ValueError("trials must be >= 1")
    _check_refine(
        refine,
        signed,
        refine_particles,
        refine_level_frac,
        refine_max_count,
        refine_moves,
    )
    R = inc.R
    na, nf = R.shape
    rng = as_generator(seed)
    obs_keys, obs_vals = _sorted_upper_keys(R @ R.T, na)
    exceed = np.zeros(len(obs_keys), dtype=np.int64)
    below = np.zeros(len(obs_keys), dtype=np.int64)
    zero_hits = sp.csr_array((na, na), dtype=np.int64)
    row_sets = None
    for row_sets in _fdsm_row_sets(R, trials, rng, burn_in=burn_in, thin=thin):
        Rs = _row_sets_to_csr(row_sets, nf)
        keys, vals = _sorted_upper_keys(Rs @ Rs.T, na)
        pos, hit = _lookup(obs_keys, keys)
        rand = np.zeros(len(obs_keys), dtype=np.int64)
        rand[pos[hit]] = vals[hit]
        exceed += rand >= obs_vals
        if signed:
            below += rand <= obs_vals
            miss = keys[~hit]
            zero_hits = zero_hits + sp.csr_array(
                (np.ones(len(miss), dtype=np.int64), (miss // na, miss % na)),
                shape=(na, na),
            )
    zero_keys, zero_counts = _sorted_upper_keys(zero_hits, na)
    refined = None
    unresolved = 0
    if refine is not None:
        from nx_backbone._splitting import _refine_pairs

        chosen = exceed <= refine_max_count
        refined = _refine_pairs(
            row_sets,
            obs_keys[chosen],
            obs_vals[chosen],
            na,
            rng,
            n_particles=refine_particles,
            level_frac=refine_level_frac,
            n_moves=refine_moves,
            thin=5 * na if thin is None else thin,
        )
        n_chosen = int(chosen.sum())
        unresolved = n_chosen - len(refined[0])
        if unresolved:
            from nx_backbone.statistical import _external_stacklevel

            warnings.warn(
                f"fdsm: refine='splitting' could not resolve {unresolved} of "
                f"{n_chosen} pair(s): no particle could reach the observed "
                "co-occurrence. They keep their Monte Carlo p-value "
                "(fdsm_refined=False). Use more than "
                f"refine_particles={refine_particles}, or more refine_moves.",
                RuntimeWarning,
                stacklevel=_external_stacklevel(),
            )

    def tails(i, j, k):
        keys = i.astype(np.int64) * na + j
        exceed_ij = np.full(len(keys), trials, dtype=np.int64)
        pos, hit = _lookup(obs_keys, keys)
        exceed_ij[hit] = exceed[pos[hit]]
        p_hi = (exceed_ij + 1) / (trials + 1)
        if refined is not None:
            rpos, rhit = _lookup(refined[0], keys)
            p_hi[rhit] = refined[1][rpos[rhit]]
        if not signed:
            return p_hi, None
        below_ij = np.full(len(keys), trials, dtype=np.int64)
        below_ij[hit] = below[pos[hit]]
        zpos, zhit = _lookup(zero_keys, keys)
        zhit &= ~hit
        below_ij[zhit] -= zero_counts[zpos[zhit]]
        return p_hi, (below_ij + 1) / (trials + 1)

    tails.refined = refined
    tails.unresolved = unresolved
    return tails


@no_effect("alpha", "weight", "projection_max_iter", "projection_tol")
@_graph_or_matrix
def sdsm(
    B: GraphInput,
    agent_nodes: Iterable[Hashable] | None = None,
    alpha: float = 0.05,
    weight: str | None = None,
    signed: bool = False,
    prohibited: Iterable[tuple[Hashable, Hashable]] | None = None,
    required: Iterable[tuple[Hashable, Hashable]] | None = None,
    projection: str = "simple",
    projection_weight: str = "weight",
    projection_directed: bool = False,
    projection_max_iter: int = 1000,
    projection_tol: float = 1e-12,
    pvalue_method: str = "auto",
    *,
    agent_labels: Sequence[Hashable] | None = None,
    artifact_labels: Sequence[Hashable] | None = None,
) -> nx.Graph:
    """Score a bipartite projection using the SDSM.

    The Stochastic Degree Sequence Model [1]_ treats each bipartite edge as
    an independent Bernoulli variable whose probability ``P[i, k]`` comes from
    the Bipartite Configuration Model (BiCM, see :func:`bicm`), the
    maximum-entropy model whose *expected* row and column sums equal the
    observed agent and artifact degrees.  The co-occurrence count of agents
    ``i`` and ``j`` is then a Poisson-binomial variable with success
    probabilities ``P[i, k] * P[j, k]``, and the p-value is its upper tail at
    the observed count.  By default the tail is computed exactly, by
    convolution; R ``backbone`` evaluates it with the refined normal
    approximation (RNA) of Hong (2013) [3]_, which is available with
    ``pvalue_method="rna"`` (see Notes).

    Without edge constraints the BiCM probabilities depend only on the
    agent and artifact degrees, so the tails are computed once per pair of
    distinct agent degrees and the incidence matrix stays sparse.

    Parameters
    ----------
    B : graph or array-like
        An undirected bipartite NetworkX graph, or an agents x artifacts
        binary incidence matrix (NumPy array, SciPy sparse array or matrix,
        or pandas ``DataFrame``).
    agent_nodes : iterable or None, optional (default=None)
        Nodes in the "agent" partition of a graph *B*.  If ``None`` they are
        inferred as in :func:`backbone_from_projection`.  Must be ``None``
        for a matrix *B*.
    alpha : float, optional (default=0.05)
        Deprecated: it has no effect, and setting it gives a
        :class:`DeprecationWarning`.  This function returns the full projected
        graph with p-values on all edges; apply
        :func:`~nx_backbone.threshold_filter` (or use
        :func:`backbone_from_projection`) to select significant edges.
    weight : None or string, optional (default=None)
        Deprecated: it has no effect, because the model takes the bipartite
        graph as unweighted, and setting it gives a
        :class:`DeprecationWarning`.
    signed : bool, optional (default=False)
        If ``True``, run a two-tailed test: the stored p-value becomes two-sided
        and a ``"sign"`` edge attribute marks significantly strong (``+1``)
        versus significantly weak (``-1``) co-occurrences.
    prohibited : iterable of (agent, artifact) pairs or None, optional
        SDSM-EC edge constraints (Neal & Neal, 2024) [2]_: cells fixed to
        probability 0 in the null model (edges that cannot occur).  Pairs
        that are edges of *B* contradict the data and are ignored with a
        ``RuntimeWarning``.
    required : iterable of (agent, artifact) pairs or None, optional
        SDSM-EC edge constraints: cells fixed to probability 1 in the null
        model (edges that must occur).  Pairs that are not edges of *B*
        contradict the data and are ignored with a ``RuntimeWarning``.
        With constraints the BiCM is refitted on the unconstrained cells only,
        so expected degrees still match the observed ones.  Constraints use a
        dense ``n_agents x n_artifacts`` probability matrix.  If no
        constraint remains (none given, or all ignored), the result equals
        the unconstrained SDSM.
    projection : {"simple", "hyper", "newman", "probs", "ycn"}, optional
        Projection weighting assigned to each returned edge (see
        :func:`bipartite_projection`).
    projection_weight : str, optional (default="weight")
        Edge attribute name for the projection weight.
    projection_directed : bool, optional (default=False)
        Whether to use directed projection scores. Not supported for the
        undirected backbone output.
    projection_max_iter : int, optional (default=1000)
        Deprecated: no effect (see :func:`ycn_projection`).
    projection_tol : float, optional (default=1e-12)
        Deprecated: no effect (see :func:`ycn_projection`).
    pvalue_method : {"auto", "exact", "rna"}, optional (default="auto")
        How to evaluate Poisson-binomial tails.  ``"exact"``: convolution,
        truncated at the largest count that can be observed, so
        ``O(n_artifacts * K)`` per pair of agent-degree classes, with ``K``
        the smaller of the two degrees (with edge constraints: per agent
        pair, with ``K`` its observed co-occurrence).  ``"rna"``: the
        refined normal approximation, as in R ``backbone``; its upper tail
        is anti-conservative when a pair's expected co-occurrence is small
        (sparse data), see Notes.  ``"auto"``: exact whenever that is
        affordable (an estimated cost of at most about ``1e9`` cell
        updates, a few seconds, or about the cost of scoring the pairs if
        larger); otherwise exact for the pairs of degree classes with the
        smallest expected co-occurrence and the RNA for the rest (with edge
        constraints: the RNA for every pair), with a ``RuntimeWarning``.
    agent_labels, artifact_labels : sequence or None, optional
        Row and column labels of a matrix *B*.  Only valid with a matrix *B*.

    Returns
    -------
    backbone : graph
        Full unipartite projection among agent nodes.  Each edge has a
        ``"sdsm_pvalue"`` attribute and projection weights.

    Raises
    ------
    NetworkXError
        If *B* is not bipartite, *agent_nodes* is not one side of it, a
        constraint is not an ``(agent, artifact)`` pair of nodes of *B*
        (unknown node, two nodes of the same side, or reversed order), or a
        pair is both required and prohibited.
    NetworkXNotImplemented
        If *B* is directed or a multigraph.
    ValueError
        If *pvalue_method* or *projection* is unknown, or a matrix *B* is
        invalid.

    Warns
    -----
    RuntimeWarning
        If the BiCM fit does not converge, or if constraints that contradict
        *B* (required non-edges, prohibited edges) are ignored.  One warning
        per call gives the number of ignored pairs of each kind and lists up
        to five of them.  Also if ``pvalue_method="auto"`` uses the RNA for
        some pairs because exact tails would be too costly.

    See Also
    --------
    bicm, fdsm, backbone_from_projection

    Notes
    -----
    **Contradictory constraints.**  A ``required`` pair that is not an edge
    of *B*, or a ``prohibited`` pair that is, contradicts the observed data:
    fixing that cell would make the null model's expected degrees differ
    from the observed ones.  Such pairs are dropped from the constraints
    with a warning, and the others are kept.  A pair listed as both required
    and prohibited is an error in the constraints themselves and raises.
    R ``backbone`` 3.0.4 has no such case: it encodes constraints in the
    incidence matrix itself (in its SDSM-EC code a cell value of 10 is a
    prohibited edge and 11 a required edge), so each cell is either an
    observed 0/1 or a constraint.  R counts a 10 cell as absent and an 11
    cell as present in the observed co-occurrences, so marking an observed
    edge 10 (or an absent edge 11) silently overrides the data rather than
    being ignored or flagged.


    **Exact tails by default.**  The RNA matches the mean, variance and
    skewness of the Poisson-binomial, but its far upper tail is too light
    when a pair's expected co-occurrence is small, which is the typical
    pair of a sparse incidence matrix.  On a 2000 x 500 pure-noise matrix
    of density 0.01 (``numpy.random.default_rng(0)``) the RNA gives a
    smallest p-value of 5.7e-37 for a co-occurrence of 2, and
    Benjamini-Hochberg at 0.05 keeps 1,498 noise pairs; the exact tail's
    smallest p-value is 3.9e-05 and BH keeps none.  Under SDSM's own null
    (600 x 300 agents x artifacts at density 0.01, five draws) the share of
    pairs with RNA p-values below 1e-4 is 7.2e-04 and below 1e-6 is 2.0e-04,
    against 1.1e-06 and 0 exactly.  ``"auto"`` used to switch to the RNA
    above 200 artifacts (issue #108).  Truncating each convolution at the
    largest count that can be observed makes the exact tails cheap enough to
    be the default: on that 2000 x 500 matrix they take 0.02 s.  The
    truncation keeps every probability exact: the mass above the truncation
    point is accumulated as it crosses it, a sum of non-negative terms, so
    tiny upper tails keep full relative precision.

    **Comparison with R backbone.**  With ``pvalue_method="rna"`` the p-values
    equal R ``backbone::sdsm`` up to the BiCM fit (``1e-8``), except that a
    pair that never co-occurs gets the exact value 1 (R evaluates the
    approximation there, but only when ``missing_as_zero = TRUE``).  The
    default uses the exact tail, which on Davis Southern Women (14 events)
    differs from R's approximation by up to 0.017: the smallest p-value is
    0.088 (R: 0.097), and neither finds a significant pair at alpha = 0.05.  With edge constraints R estimates the
    probabilities of the unconstrained cells by a logistic regression on the
    row and column sums instead of refitting the BiCM, so its expected
    degrees are not exactly the observed ones; on Davis with a few
    constraints the p-values differ by up to 0.09.

    References
    ----------
    .. [1] Neal, Z. P. (2014). The backbone of bipartite projections:
       Inferring relationships from co-authorship, co-sponsorship,
       co-attendance and other co-behaviors. *Social Networks*, 39, 84-97.
    .. [2] Neal, Z. P., & Neal, J. W. (2024). Stochastic Degree Sequence Model
       with Edge Constraints (SDSM-EC) for Backbone Extraction. *Complex
       Networks 12*, 127-136.
    .. [3] Hong, Y. (2013). On computing the distribution function for the
       Poisson binomial distribution. *Computational Statistics & Data
       Analysis*, 59, 41-51.

    Examples
    --------
    >>> import networkx as nx
    >>> from nx_backbone import sdsm
    >>> B = nx.davis_southern_women_graph()
    >>> women = [n for n, d in B.nodes(data=True) if d["bipartite"] == 0]
    >>> scored = sdsm(B, agent_nodes=women)
    >>> from nx_backbone import threshold_filter
    >>> backbone = threshold_filter(scored, "sdsm_pvalue", 0.05, mode="below")
    >>> all("sdsm_pvalue" in data for _, _, data in backbone.edges(data=True))
    True
    """
    _check_pvalue_method(pvalue_method)
    inc = _incidence(B, agent_nodes, agent_labels, artifact_labels)
    tails = _sdsm_tails(
        inc,
        signed=signed,
        prohibited=prohibited,
        required=required,
        pvalue_method=pvalue_method,
    )
    return _score_pairs(
        inc,
        tails,
        "sdsm_pvalue",
        signed=signed,
        projection=projection,
        projection_weight=projection_weight,
        projection_directed=projection_directed,
    )


# =====================================================================
# 2. FDSM -- Neal et al. (2021)
# =====================================================================


@no_effect("alpha", "projection_max_iter", "projection_tol")
@_graph_or_matrix
def fdsm(
    B: GraphInput,
    agent_nodes: Iterable[Hashable] | None = None,
    alpha: float = 0.05,
    trials: int = 1000,
    seed: Seed = None,
    signed: bool = False,
    projection: str = "simple",
    projection_weight: str = "weight",
    projection_directed: bool = False,
    projection_max_iter: int = 1000,
    projection_tol: float = 1e-12,
    burn_in: int | None = None,
    thin: int | None = None,
    *,
    agent_labels: Sequence[Hashable] | None = None,
    artifact_labels: Sequence[Hashable] | None = None,
    refine: str | None = None,
    refine_particles: int = _REFINE_PARTICLES,
    refine_level_frac: float = _REFINE_LEVEL_FRAC,
    refine_max_count: int = _REFINE_MAX_COUNT,
    refine_moves: int | None = None,
) -> nx.Graph:
    """Score a bipartite projection using the FDSM.

    The Fixed Degree Sequence Model [1]_ uses Monte Carlo simulation to
    estimate p-values.  Random bipartite graphs that *exactly* preserve both
    the row sums (agent degrees) and column sums (artifact degrees) are drawn
    with a curveball Markov chain (:func:`fastball`) started at the observed
    graph: after ``burn_in`` trades, one sample is taken every ``thin``
    trades.  The p-value is ``(count + 1) / (trials + 1)``, where ``count``
    is the number of samples whose co-occurrence is at least (for the lower
    tail: at most) the observed one, so it is never exactly zero, and never
    below ``1 / (trials + 1)`` either (see *Monte Carlo resolution* in the
    Notes).  Each p-value comes with its Monte Carlo standard error and an
    upper confidence bound.  Samples are kept as sparse matrices.

    With ``refine="splitting"`` the pairs whose p-value sits at or near that
    floor are re-estimated by adaptive multilevel splitting [3]_, which
    resolves p-values far below ``1 / (trials + 1)`` at a small fraction of
    the cost of more trials (see *Refinement by splitting* in the Notes).

    Parameters
    ----------
    B : graph or array-like
        An undirected bipartite NetworkX graph, or an agents x artifacts
        binary incidence matrix (NumPy array, SciPy sparse array or matrix,
        or pandas ``DataFrame``).
    agent_nodes : iterable or None, optional (default=None)
        Nodes in the "agent" partition of a graph *B*.  If ``None`` they are
        inferred as in :func:`backbone_from_projection`.  Must be ``None``
        for a matrix *B*.
    alpha : float, optional (default=0.05)
        Deprecated: it has no effect, and setting it gives a
        :class:`DeprecationWarning`.  This function returns the full projected
        graph with p-values on all edges; apply
        :func:`~nx_backbone.threshold_filter` (or use
        :func:`backbone_from_projection`) to select significant edges.
    trials : int, optional (default=1000)
        Number of Monte Carlo samples.  No p-value can be smaller than
        ``1 / (trials + 1)`` (``2 / (trials + 1)`` with ``signed=True``); a
        multiple-testing correction over many pairs needs many more trials
        than the default (see Notes).
    seed : integer, random_state, or None (default)
        Random state for the sampled matrices: an integer, a
        :class:`random.Random`, or a NumPy ``RandomState`` or ``Generator``.
        See :ref:`Randomness<networkx:randomness>`.
    signed : bool, optional (default=False)
        If ``True``, run a two-tailed test: the stored p-value becomes two-sided
        and a ``"sign"`` edge attribute marks significantly strong (``+1``)
        versus significantly weak (``-1``) co-occurrences.
    projection : {"simple", "hyper", "newman", "probs", "ycn"}, optional
        Projection weighting assigned to each returned edge (see
        :func:`bipartite_projection`).
    projection_weight : str, optional (default="weight")
        Edge attribute name for the projection weight.
    projection_directed : bool, optional (default=False)
        Whether to use directed projection scores. Not supported for the
        undirected backbone output.
    projection_max_iter : int, optional (default=1000)
        Deprecated: no effect (see :func:`ycn_projection`).
    projection_tol : float, optional (default=1e-12)
        Deprecated: no effect (see :func:`ycn_projection`).
    burn_in : int or None, optional (default=None)
        Curveball trades before the first sample (default ``10 * n_agents``).
    thin : int or None, optional (default=None)
        Curveball trades between consecutive samples (default
        ``5 * n_agents``).
    agent_labels, artifact_labels : sequence or None, optional
        Row and column labels of a matrix *B*.  Only valid with a matrix *B*.
    refine : {None, "splitting"}, optional (default=None)
        ``"splitting"`` re-estimates the upper-tail p-value of every
        co-occurring pair whose Monte Carlo count is at most
        *refine_max_count* by adaptive multilevel splitting (see Notes).
        Requires ``signed=False``.
    refine_particles : int, optional (default=1000)
        Number of particles ``N`` of the splitting estimator.  Its relative
        standard error shrinks like ``1 / sqrt(N)``.
    refine_level_frac : float, optional (default=0.1)
        Target share ``rho`` of the particles that reach each next level.
    refine_max_count : int, optional (default=2)
        Pairs with at most this many Monte Carlo samples at or above the
        observed co-occurrence are refined, so p-values up to
        ``(refine_max_count + 1) / (trials + 1)``.  A pair whose exact
        p-value is below the floor ``1 / (trials + 1)`` has at most 2 such
        samples with probability above 0.9.
    refine_moves : int or None, optional (default=None)
        Moves per particle after each resampling step (default
        ``n_agents``).

    Returns
    -------
    backbone : graph
        Full unipartite projection among agent nodes.  Each edge has the
        attributes

        - ``"fdsm_pvalue"``: the Monte Carlo p-value;
        - ``"fdsm_pvalue_se"``: its Monte Carlo standard error
          ``sqrt(p (1 - p) / trials)`` (with ``signed=True``,
          ``2 sqrt(q (1 - q) / trials)`` for the smaller tail ``q = p / 2``);
        - ``"fdsm_pvalue_upper"``: a one-sided 95% Clopper-Pearson upper
          confidence bound on the exact FDSM p-value;
        - the projection weight *projection_weight* and, with
          ``signed=True``, ``"sign"``.

        The graph attribute ``"fdsm_trials"`` holds *trials* and
        ``"fdsm_pvalue_floor"`` the smallest possible p-value,
        ``1 / (trials + 1)`` (``2 / (trials + 1)`` with ``signed=True``).

        With ``refine="splitting"`` every edge also has ``"fdsm_refined"``:
        ``True`` for a refined pair, whose ``"fdsm_pvalue"`` is the
        splitting estimate, ``"fdsm_pvalue_se"`` its estimated standard
        error and ``"fdsm_pvalue_upper"`` the one-sided 95% upper bound
        ``p exp(1.645 se / p)``.  The graph has ``"fdsm_refine"`` (the
        method) and ``"fdsm_refined_pairs"`` (how many pairs were refined).
        It has no ``"fdsm_pvalue_floor"``, since no p-value is held at the
        floor, unless some pairs could not be resolved: those keep their
        Monte Carlo attributes, with ``"fdsm_refined"`` ``False``, and the
        floor applies to them.

    Raises
    ------
    NetworkXError
        If *B* is not bipartite or *agent_nodes* is not one side of it.
    NetworkXNotImplemented
        If *B* is directed or a multigraph.
    ValueError
        If ``trials < 1``, *burn_in* / *thin* is negative, a matrix *B* is
        invalid, *refine* is not ``None`` or ``"splitting"``, *refine* is
        combined with ``signed=True``, or a ``refine_*`` argument is out of
        range.

    Warns
    -----
    RuntimeWarning
        If ``refine="splitting"`` could not resolve some pairs, because no
        particle could reach their observed co-occurrence.  One warning per
        call gives their number.

    See Also
    --------
    fastball, sdsm, backbone_from_projection

    Notes
    -----
    **Comparison with R backbone.**  R ``backbone::fdsm`` draws every sample
    independently with ``fastball()`` from the observed matrix, using 5 trades
    per row of the smaller side, and reports ``count / trials``.  On Davis
    Southern Women that is 70 trades per sample, too few to forget the
    observed matrix, and its p-values are biased upward by up to about 0.03;
    with 100 trades per row R's p-values match these within Monte Carlo
    error.  Both find the same 5 significant pairs at alpha = 0.05.

    **Monte Carlo resolution.**  A p-value is never below the floor
    ``f = 1 / (trials + 1)`` (``2 / (trials + 1)`` with ``signed=True``),
    stored in ``H.graph["fdsm_pvalue_floor"]``.  Without a correction that
    rarely matters, but a correction over ``m`` agent pairs (``m = n (n -
    1) / 2`` for ``n`` agents) can make significance unreachable *whatever
    the data*:

    - Bonferroni and Holm multiply the smallest p-value by ``m``, so no pair
      can pass unless ``m f < alpha``, about ``trials > m / alpha``;
    - Benjamini-Yekutieli needs ``H_m f < alpha``, where ``H_m = 1 + 1/2 +
      ... + 1/m`` is about ``ln m + 0.58``;
    - Benjamini-Hochberg and Hochberg need only ``f < alpha``, but then the
      pairs tied at the floor pass or fail together, depending on how many
      are tied rather than on how strong each pair is.

    :func:`backbone_from_projection` (and :func:`backbone`) with
    ``method="fdsm"``, and :func:`~nx_backbone.threshold_filter` on this
    function's output, emit a ``RuntimeWarning`` with the number of trials
    needed when the floor makes significance unreachable at the requested
    *alpha* and correction, and stay silent otherwise.

    That number of trials is only a necessary condition.  Near the
    corrected threshold ``p*`` (``alpha / m`` for Bonferroni) the standard
    error is about ``sqrt(p* / trials)``, a relative error of
    ``1 / sqrt(p* trials)``: classifying such pairs to within 10% takes
    about ``trials = 100 / p*``, or ``100 m / alpha`` for Bonferroni.  The
    cost grows linearly with *trials* (see the complexity note below), so
    for large projections with a family-wise correction prefer
    :func:`sdsm`, one of the alternatives compared in [1]_, whose analytic
    p-values have no floor.  ``"fdsm_pvalue_upper"`` shows which p-values
    are resolved: a pair is reliably significant when even the upper bound
    passes the (corrected) threshold.  Both ``"fdsm_pvalue_se"`` and
    ``"fdsm_pvalue_upper"`` treat the samples as independent; they come from
    one curveball chain, ``thin`` trades apart, so with a chain that mixes
    slowly they understate the uncertainty.

    **Refinement by splitting.**  ``refine="splitting"`` removes the floor
    for the pairs that need it.  For a pair ``(i, j)`` with observed
    co-occurrence ``x``, the tail ``P(C_ij >= x)`` is a product of
    conditional probabilities over increasing integer levels ``l_1 < l_2 <
    ... < l_n = x``,

    ``P(C_ij >= x) = P(C_ij >= l_1) P(C_ij >= l_2 | C_ij >= l_1) ...``

    and each factor, about *refine_level_frac*, is estimated well by ``N =
    refine_particles`` particles.  This is the sequential Monte Carlo form
    of multilevel splitting with adaptive levels [3]_:

    1. The ``N`` particles are further states of the curveball chain.
    2. The next level is the largest integer at most ``x`` that at least a
       share *refine_level_frac* of the particles are at (and at least one
       more than the current level).  The factor is the mean over particles
       of the probability that one curveball trade on row ``i`` or ``j``,
       conditioned on staying at or above the current level, ends at the
       next one (a Rao-Blackwellized estimate).  It does not need any
       particle to be there yet, so on sparse data, where a factor can be
       far below ``1 / N``, the levels still reach ``x``.
    3. Particles are resampled with these probabilities as weights, and
       each takes the trade conditioned on reaching the level (a fully
       adapted particle filter [6]_).  Each then moves *refine_moves* times
       by curveball trades conditioned on staying at or above the level.
       These moves keep the uniform law on the level set, as curveball
       trades keep the uniform law on all matrices with the observed
       margins [4]_.  They include trades that move the columns rows ``i``
       and ``j`` share to other columns, which the chain needs when the two
       rows must be identical.
    4. The standard error is estimated from the particles' genealogy [5]_.

    With fixed levels the estimate is unbiased.  If no particle can reach
    the next level in one trade, which takes very few particles, the pair is
    *unresolved*: it keeps its plain Monte Carlo p-value, and a
    ``RuntimeWarning`` counts such pairs.

    The relative standard error is at most about ``sqrt(n (1 - rho) / (N
    rho))`` for ``n`` levels near ``rho``, so it grows like ``sqrt(log(1 / p))`` rather than as
    the ``1 / sqrt(p trials)`` of plain Monte Carlo.  On seven matrices of 10
    to 40 agents whose exact p-values (from 7e-3 down to 1e-9) were computed
    by enumeration, 100 runs with the defaults per p-value gave a mean
    estimate within -1% to +3% of the exact p-value (adaptive levels can
    have a small upward bias), a relative standard error of 0.07 to 0.19,
    and an upper bound that covered the exact p-value in 89% to 97% of the
    runs; every run was resolved.  When each level is far rarer than ``1 /
    N`` only a few initial particles have descendants at the end, and the
    error is larger and underestimated: for two of 40 agents sharing three
    otherwise unused artifacts (exact p-value 1.2e-10), 300 runs had a mean
    within 3% (one standard error is 5%), a relative standard error of 0.80
    and an upper bound that covered in 77%.  Each refined pair costs about ``N
    n`` times *refine_moves* moves, so refining suits tens to hundreds of
    pairs.  All pairs start from the same particles, so their refined
    p-values are not independent.

    References
    ----------
    .. [1] Neal, Z. P., Domagalski, R., & Sagan, B. (2021). Comparing
       alternatives to the fixed degree sequence model. *Scientific
       Reports*, 11, 23929.
    .. [2] Godard, K., & Neal, Z. P. (2022). fastball: a fast algorithm to
       randomly sample bipartite graphs with fixed degree sequences. *Journal of
       Complex Networks*, 10(6), cnac049.
    .. [3] Cérou, F., Del Moral, P., Furon, T., & Guyader, A. (2012).
       Sequential Monte Carlo for rare event estimation. *Statistics and
       Computing*, 22(3), 795-808.
    .. [4] Carstens, C. J. (2015). Proof of uniform sampling of binary
       matrices with fixed row sums and column sums for the fast Curveball
       algorithm. *Physical Review E*, 91, 042812.
    .. [5] Lee, A., & Whiteley, N. (2018). Variance estimation in the
       particle filter. *Biometrika*, 105(3), 609-625.
    .. [6] Pitt, M. K., & Shephard, N. (1999). Filtering via simulation:
       Auxiliary particle filters. *Journal of the American Statistical
       Association*, 94(446), 590-599.

    Examples
    --------
    >>> import networkx as nx
    >>> from nx_backbone import fdsm
    >>> B = nx.davis_southern_women_graph()
    >>> women = [n for n, d in B.nodes(data=True) if d["bipartite"] == 0]
    >>> scored = fdsm(B, agent_nodes=women, trials=100, seed=42)
    >>> from nx_backbone import threshold_filter
    >>> backbone = threshold_filter(scored, "fdsm_pvalue", 0.05, mode="below")
    >>> all("fdsm_pvalue" in data for _, _, data in backbone.edges(data=True))
    True

    No p-value can be below the floor ``1 / (trials + 1)``, and each comes
    with its Monte Carlo standard error and 95% upper bound:

    >>> scored.graph
    {'fdsm_trials': 100, 'fdsm_pvalue_floor': 0.009900990099009901}
    >>> u, v, d = min(scored.edges(data=True), key=lambda e: e[2]["fdsm_pvalue"])
    >>> [round(d[k], 3) for k in ("fdsm_pvalue", "fdsm_pvalue_se", "fdsm_pvalue_upper")]
    [0.02, 0.014, 0.047]

    ``refine="splitting"`` re-estimates the pairs at or near the floor (here
    with fewer particles than the default, to keep the example fast):

    >>> refined = fdsm(
    ...     B, agent_nodes=women, trials=100, seed=42, refine="splitting",
    ...     refine_particles=200,
    ... )
    >>> sorted(refined.graph)
    ['fdsm_refine', 'fdsm_refined_pairs', 'fdsm_trials']
    >>> d = min((d for _, _, d in refined.edges(data=True)), key=lambda d: d["fdsm_pvalue"])
    >>> d["fdsm_refined"], d["fdsm_pvalue"] < scored.graph["fdsm_pvalue_floor"]
    (True, True)
    """
    if trials < 1:
        raise ValueError("trials must be >= 1")
    _check_refine(
        refine,
        signed,
        refine_particles,
        refine_level_frac,
        refine_max_count,
        refine_moves,
    )
    inc = _incidence(B, agent_nodes, agent_labels, artifact_labels)
    tails = _fdsm_tails(
        inc,
        trials=trials,
        seed=seed,
        signed=signed,
        burn_in=burn_in,
        thin=thin,
        refine=refine,
        refine_particles=refine_particles,
        refine_level_frac=refine_level_frac,
        refine_max_count=refine_max_count,
        refine_moves=refine_moves,
    )
    return _score_pairs(
        inc,
        tails,
        "fdsm_pvalue",
        signed=signed,
        projection=projection,
        projection_weight=projection_weight,
        projection_directed=projection_directed,
        mc_trials=trials,
    )


# =====================================================================
# Transitivity filter -- Ramirez et al. (2026)
# =====================================================================


def _bipartite_clustering(M):
    """Clustering of the rows of a sparse binary matrix (Ramirez et al., eq. 3).

    For every pair of a row's columns: the number of *other* rows that both
    have, over the largest number that their degrees allow; averaged over the
    pairs.  Rows with fewer than two columns score 0.
    """
    import numpy as np
    import scipy.sparse as sp

    k_row, k_col = np.diff(M.indptr), np.bincount(M.indices, minlength=M.shape[1])
    C = (M.T @ M).tocoo()
    off = C.row != C.col
    a, b = C.row[off], C.col[off]
    # Two columns that share a row besides this one have degree 2 or more.
    most = np.maximum(np.minimum(k_col[a], k_col[b]) - 1, 1)
    closed = sp.csr_array(((C.data[off] - 1) / most, (a, b)), shape=C.shape)
    total = np.asarray((M @ closed).multiply(M).sum(axis=1)).ravel()
    return total / np.maximum(k_row * (k_row - 1), 1)


def _closed_four_paths(M):
    """``(closed, all)`` four-paths centered on each row of a sparse binary matrix.

    A four-path ``a - p - i - q - b`` joins five different nodes, with the rows
    ``a`` and ``b`` at its ends.  It is closed if ``a`` and ``b`` share a column
    other than ``p`` and ``q`` (Opsahl, 2013).  Every path counts twice, once in
    each direction.

    For two rows ``a`` and ``b``, let ``S`` be the number of columns that they
    share and ``T`` the number of these that row ``i`` has too.  Of the
    ``C[i, a] * C[i, b]`` ways to choose ``p`` and ``q``, ``T`` have ``p = q``
    and are no paths.  All others are closed if ``S > 2``.  If ``S = 2`` those
    that use both shared columns are open, ``T * (T - 1)``.  If ``S = 1`` those
    that use the shared column are open.  All sums below follow from this.
    """
    import numpy as np
    import scipy.sparse as sp

    R = sp.csr_array(M, dtype=float)
    k_col = np.bincount(R.indices, minlength=R.shape[1])
    C = sp.csr_array(R @ R.T)
    C.setdiag(0)
    C.eliminate_zeros()
    reach = C.sum(axis=1)
    total = reach**2 - (C * C).sum(axis=1) - (R @ (k_col - 1.0) ** 2 - reach)

    one, two = sp.csr_array(C == 1, dtype=float), sp.csr_array(C == 2, dtype=float)
    some = sp.csr_array(C > 0, dtype=float)
    # both[p, q]: how many pairs of rows share exactly the columns p and q.
    pairs = sp.csr_array(sp.triu(two)).tocoo()
    shared = R[pairs.coords[0]] * R[pairs.coords[1]]
    both = sp.csr_array(shared.T @ shared)
    both.setdiag(0)
    n_both = ((R @ both) * R).sum(axis=1) - 2 * two.sum(axis=1)

    if C.nnz > 0.05 * C.shape[0] ** 2:  # dense products are faster
        C, one, some, R = (A.toarray() for A in (C, one, some, R))
    closed = ((C @ some) * C).sum(axis=1) - 2 * n_both
    # Take out T for the pairs with S > 1.
    at = ((some - one) @ R) * R
    closed -= R @ at.sum(axis=0) - 2 * at.sum(axis=1)
    # Take out C[i, a] + C[i, b] - 1 for the pairs with S = T = 1.
    at = (one @ R) * R
    closed += R @ at.sum(axis=0) - 2 * ((C @ at) * R).sum(axis=1)
    closed += one.sum(axis=1) - at.sum(axis=1)
    return closed, total


def _triadic_closure(M):
    """Share of the four-paths centered on each row that are closed, or 0."""
    import numpy as np

    closed, total = _closed_four_paths(M)
    return closed / np.maximum(total, 1)


def _two_mode_graph(B, inc):
    """A copy of the graph *B*, or a graph from the incidence matrix *B*."""
    if isinstance(B, nx.Graph):
        return B.copy()
    if not set(inc.agents).isdisjoint(inc.artifacts):
        raise ValueError(
            "the result contains agents and artifacts, so their labels must differ; "
            "pass agent_labels and artifact_labels."
        )
    H = nx.Graph()
    H.add_nodes_from(inc.agent_order, bipartite=0)
    H.add_nodes_from(inc.artifact_order, bipartite=1)
    R = inc.R.tocoo()
    H.add_edges_from(
        (inc.agents[i], inc.artifacts[k])
        for i, k in zip(R.row.tolist(), R.col.tolist(), strict=True)
    )
    return H


@_graph_or_matrix
def transitivity_filter(
    B: GraphInput,
    agent_nodes: Iterable[Hashable] | None = None,
    trials: int = 1000,
    seed: Seed = None,
    burn_in: int | None = None,
    thin: int | None = None,
    *,
    agent_labels: Sequence[Hashable] | None = None,
    artifact_labels: Sequence[Hashable] | None = None,
    statistic: str = "shared",
) -> nx.Graph:
    r"""Score the nodes on one side of a bipartite graph by their clustering.

    The transitivity filter [1]_ keeps both kinds of nodes: its result is a
    bipartite graph, not a projection.  It asks of each agent whether the
    artifacts it is linked to also share *other* agents, more than they would
    by chance.  An agent that joins artifacts with nothing else in common is
    likely to be there for no reason that the network can show, such as a
    language spoken in countries that share no other language.

    The clustering of agent :math:`i` with degree :math:`k_i` is the average
    over all pairs of its artifacts,

    .. math::

        C_i = \frac{2}{k_i (k_i - 1)} \sum_{\alpha < \beta}
              \frac{T_{\alpha\beta}(i)}{\min(k_\alpha, k_\beta) - 1},

    where :math:`T_{\alpha\beta}(i)` is the number of agents other than
    :math:`i` that are linked to both :math:`\alpha` and :math:`\beta`, and
    the denominator is the largest number that their degrees allow.  So
    :math:`C_i` is 1 if every pair shares as many agents as it can.  It is 0
    for an agent with fewer than two artifacts.

    The p-value compares :math:`C_i` with the clustering of agents of the same
    degree in random bipartite graphs in which every node keeps its degree.

    With ``statistic="closure"`` the question is another one, that of Opsahl
    [2]_.  Ada meets Bob at one event and Cem at a second one: do Bob and Cem
    meet at a third?  The clustering is then the share of such paths, Bob --
    event -- Ada -- event -- Cem, whose ends have another artifact in common.

    Parameters
    ----------
    B : graph or array-like
        An undirected bipartite NetworkX graph, or an agents x artifacts
        binary incidence matrix (NumPy array, SciPy sparse array or matrix,
        or pandas ``DataFrame``).  Edge weights are ignored.
    agent_nodes : iterable or None, optional (default=None)
        The nodes to test, one side of the graph *B*.  If ``None`` they are
        inferred as in :func:`backbone_from_projection`.  Must be ``None``
        for a matrix *B*.  The two sides give different results: see Notes.
    trials : int, optional (default=1000)
        Number of random bipartite graphs.
    seed : integer, random_state, or None (default)
        Random state for the random graphs: an integer, a
        :class:`random.Random`, or a NumPy ``RandomState`` or ``Generator``.
        See :ref:`Randomness<networkx:randomness>`.
    burn_in, thin : int or None, optional (default=None)
        Trades of the curveball Markov chain (see :func:`fastball`) before the
        first random graph and between two of them.  Defaults to 10 and 5
        times the number of nodes on the smaller side.
    agent_labels, artifact_labels : sequence or None, optional
        Row and column labels of a matrix *B*.  Only valid with a matrix *B*,
        and needed unless it is a ``DataFrame``.
    statistic : {"shared", "closure"}, optional (default="shared")
        How clustering is measured: by the agents that the artifacts of an
        agent share, or by the paths through an agent that are closed.  See
        Notes for when to use which.

    Returns
    -------
    H : graph
        A copy of *B*, or for a matrix a bipartite graph with the node
        attribute ``"bipartite"``.  Every agent has the attributes
        ``"bipartite_clustering"``, :math:`C_i`, or ``"triadic_closure"`` with
        ``statistic="closure"``, and ``"transitivity_pvalue"``.  Every edge has the
        ``"transitivity_pvalue"`` of its agent, so
        :func:`~nx_backbone.threshold_filter` keeps or drops the edges of an
        agent together.

    Raises
    ------
    NetworkXError
        If *B* is not bipartite, or *agent_nodes* is not one side of it.
    NetworkXNotImplemented
        If *B* is directed or a multigraph.
    ValueError
        If *trials* is below 1, *burn_in* or *thin* is negative, *statistic* is
        unknown, or a matrix *B* is invalid or has the same label for a row and
        a column.

    See Also
    --------
    sdsm : Which pairs of agents share more artifacts than by chance.
    fdsm : The same with the random graphs that this function uses.

    Notes
    -----
    **Only the agents are tested.**  An artifact stays as long as one of its
    agents does.  To test the other side, pass its nodes as *agent_nodes*; to
    ask the question of both, run the function twice on *B*.  Running it again
    on the result of the first run changes the degrees, and so the null model.

    **Agents of the same degree share a null distribution.**  All agents with
    a given degree are interchangeable in the random graphs, so their values
    from all trials are pooled, as in [1]_.  With :math:`m` agents of degree
    :math:`k_i` the p-value is :math:`(1 + x) / (1 + m \cdot trials)`, where
    :math:`x` counts the random values that are at least :math:`C_i`.  Agents
    with one artifact always score 0, and their p-value is 1.  So no p-value is
    below :math:`1 / (1 + m \cdot trials)`, for the largest :math:`m`.  This number
    is in ``H.graph["transitivity_pvalue_floor"]``, and
    :func:`~nx_backbone.threshold_filter` warns if nothing can pass a correction
    for multiple tests because of it.

    **Differences from the paper.**  [1]_ keeps an agent if :math:`C_i`
    exceeds a percentile of the random values, such as the 95th.  That is a
    p-value below 0.05 here.  The random graphs come from a curveball chain
    instead of single edge swaps; both draw all graphs with the given degrees
    with equal probability.

    **Shared artifacts or closure.**  The default finds agents whose neighbors
    meet *the same* agents again and again.  Three people who meet in pairs,
    each pair at its own event, do not count: no two events share more than one
    person.  ``statistic="closure"`` finds them.  In simulations of 90 agents,
    with 60 random graphs for each of 3 networks and :math:`p < 0.05`:

    =============================  ====================  ====================
    Agents kept                    ``"shared"``          ``"closure"``
    =============================  ====================  ====================
    in groups with many artifacts  98%                   77%
    in threes that meet in pairs   1%                    95%
    linked at random               7% and 1%             0% and 3%
    =============================  ====================  ====================

    Closure takes longer: 1.2 times as long for the authors of
    ``social_networks_journal`` and 3.3 times for the languages of
    ``country_languages``.  An agent on no path of this kind has the value 0.  The paper [2]_
    has no test; it compares the value of a whole network with random ones.  It
    also has a variant for weights, which is not available here because the
    random graphs have none.

    **Correcting for many tests.**  Correct over the agents, not over the
    edges, which repeat the p-value of their agent::

        passed = nb.threshold_filter(
            H, "transitivity_pvalue", 0.05, filter_on="nodes", mtc="bh"
        )
        backbone = H.edge_subgraph(H.edges(passed))

    References
    ----------
    .. [1] Ramirez, L. S., Aliakbarisani, R., Serrano, M. Á., & Boguñá, M.
       (2026). Extracting the transitivity backbone of bipartite networks.
       *Nature Communications*, 17, 8111.
       https://doi.org/10.1038/s41467-026-74723-4
    .. [2] Opsahl, T. (2013). Triadic closure in two-mode networks: Redefining
       the global and local clustering coefficients. *Social Networks*, 35(2),
       159-167. https://doi.org/10.1016/j.socnet.2011.07.001

    Examples
    --------
    Ada and Bob go to the same three events and Cem and Dee to three others.
    Eva goes to one event of each group.  Her two events share nobody else:

    >>> import networkx as nx
    >>> from nx_backbone import threshold_filter, transitivity_filter
    >>> groups = {"Ada": "123", "Bob": "123", "Cem": "456", "Dee": "456", "Eva": "14"}
    >>> B = nx.Graph((person, event) for person in groups for event in groups[person])
    >>> H = transitivity_filter(B, groups, seed=1)
    >>> [(v, H.nodes[v]["bipartite_clustering"]) for v in groups]
    [('Ada', 1.0), ('Bob', 1.0), ('Cem', 1.0), ('Dee', 1.0), ('Eva', 0.0)]
    >>> backbone = threshold_filter(H, "transitivity_pvalue", 0.05)
    >>> sorted(v for v in groups if backbone.degree(v))
    ['Ada', 'Bob', 'Cem', 'Dee']

    Three people who meet in pairs have no two events with the same guests, but
    every path between two of them is closed:

    >>> B = nx.Graph([("Ada", 1), ("Bob", 1), ("Bob", 2), ("Cem", 2), ("Cem", 3)])
    >>> B.add_edge("Ada", 3)
    >>> for statistic, name in [
    ...     ("shared", "bipartite_clustering"), ("closure", "triadic_closure")
    ... ]:
    ...     H = transitivity_filter(B, ["Ada", "Bob", "Cem"], seed=1, statistic=statistic)
    ...     print(statistic, H.nodes["Ada"][name])
    shared 0.0
    closure 1.0
    """
    import numpy as np
    import scipy.sparse as sp

    if trials < 1:
        raise ValueError("trials must be >= 1")
    if statistic not in ("shared", "closure"):
        raise ValueError(f"statistic must be 'shared' or 'closure', got {statistic!r}")
    if statistic == "shared":
        measure, attribute = _bipartite_clustering, "bipartite_clustering"
    else:
        measure, attribute = _triadic_closure, "triadic_closure"
    inc = _incidence(B, agent_nodes, agent_labels, artifact_labels)
    H = _two_mode_graph(B, inc)
    R = inc.R
    degree = np.diff(R.indptr)
    observed = measure(R)

    # One number per agent that sorts by degree first and clustering second
    # (which is at most 1), so that one search counts within each degree.
    _, group = np.unique(degree, return_inverse=True)
    size = np.bincount(group)
    end = np.cumsum(size)[group]
    target = 2.0 * group + observed - 1e-9  # equal values can differ by rounding
    at_least = np.zeros(len(degree), dtype=np.int64)

    # The chain trades between pairs of rows: put the smaller side there.
    flip = R.shape[0] > R.shape[1]
    chain = sp.csr_array(R.T) if flip else R
    for rows in _fdsm_row_sets(chain, trials, as_generator(seed), burn_in, thin):
        sample = _row_sets_to_csr(rows, chain.shape[1])
        sample = sp.csr_array(sample.T) if flip else sample
        random = np.sort(2.0 * group + measure(sample))
        at_least += end - np.searchsorted(random, target)
    pvalue = (1 + at_least) / (1 + trials * size[group])

    p_of = dict(zip(inc.agents, pvalue.tolist(), strict=True))
    for agent, clustering in zip(inc.agents, observed.tolist(), strict=True):
        H.nodes[agent][attribute] = clustering
        H.nodes[agent]["transitivity_pvalue"] = p_of[agent]
    for u, v, data in H.edges(data=True):
        data["transitivity_pvalue"] = p_of[u if u in p_of else v]
    # So that threshold_filter can warn if no p-value passes a correction.
    H.graph["transitivity_pvalue_floor"] = 1 / (1 + trials * int(size.max(initial=1)))
    return H


# =====================================================================
# Hierarchical backbone -- Jo et al. (2020)
# =====================================================================


@_graph_or_matrix
def hierarchical_backbone(
    B: GraphInput,
    agent_nodes: Iterable[Hashable] | None = None,
    alpha: float = 0.05,
    mtc: str | None = "none",
    *,
    agent_labels: Sequence[Hashable] | None = None,
    artifact_labels: Sequence[Hashable] | None = None,
) -> nx.DiGraph:
    r"""Score directed edges from general to specific agents.

    Suppose that the agents are keywords and the artifacts papers.  Nearly
    every paper on statistical physics is also a paper on physics, but most
    papers on physics are not on statistical physics.  Two things show that
    one keyword is a part of the other: they occur together more often than by
    chance, and one mostly occurs where the other does, but not the reverse.
    The hierarchical backbone [1]_ looks for both.  The result is a directed
    graph on the agents only.

    **Pairs.**  Two agents are compared if they share more artifacts than the
    fixed row model explains (:func:`fixedrow` [2]_, p-value below *alpha*).

    **Direction and score.**  Let :math:`N_u` be the number of artifacts of
    agent :math:`u`, and :math:`N_{uv}` the number that :math:`u` and
    :math:`v` share.  An edge runs from the agent with more artifacts,
    :math:`u`, to the one with fewer, :math:`v`, with the score

    .. math::

        \frac{\min(k_u, k_v)}{\max_w k_w}
        \left(\frac{N_{uv}}{N_v} - \frac{N_{uv}}{N_u}\right),

    where :math:`k` counts the pairs from the first step that an agent is in.
    The term in brackets is the share of :math:`v`'s artifacts that :math:`u`
    has, less the share of :math:`u`'s that :math:`v` has.  The factor before
    it favors edges between agents with many such pairs.

    Parameters
    ----------
    B : graph or array-like
        An undirected bipartite NetworkX graph, or an agents x artifacts
        binary incidence matrix (NumPy array, SciPy sparse array or matrix,
        or pandas ``DataFrame``).  Edge weights are ignored.
    agent_nodes : iterable or None, optional (default=None)
        The nodes to put in a hierarchy, one side of the graph *B*.  If
        ``None`` they are inferred as in :func:`backbone_from_projection`.
        Must be ``None`` for a matrix *B*.
    alpha : float, optional (default=0.05)
        Significance level for the pairs of the first step.  It also affects
        the scores, through :math:`k`.
    mtc : string or None, optional (default="none")
        Multiple-testing correction over all pairs of agents, see
        :func:`~nx_backbone.adjust_pvalues`.
    agent_labels, artifact_labels : sequence or None, optional
        Row and column labels of a matrix *B*.  Only valid with a matrix *B*.

    Returns
    -------
    H : directed graph
        All agents, and an edge for every pair of the first step with
        different numbers of artifacts.  Edges have the score
        ``"hierarchy"``, in (0, 1); ``"weight"``, the number of shared
        artifacts; and ``"fixedrow_pvalue"``.  *H* has no directed cycles.
        Keep the strong edges with
        ``threshold_filter(H, "hierarchy", 0.1, mode="above")``.

    Raises
    ------
    NetworkXError
        If *B* is not bipartite, or *agent_nodes* is not one side of it.
    NetworkXNotImplemented
        If *B* is directed or a multigraph.
    ValueError
        If *alpha* is outside [0, 1], *mtc* is unknown, or a matrix *B* is
        invalid.

    See Also
    --------
    fixedrow : The undirected pairs of the first step.
    hodge_decomposition : The hierarchy in a network of directed flows.

    Notes
    -----
    **Leaving out shortcuts.**  If physics leads to statistical physics and
    that to spin glasses, there is often also an edge from physics to spin
    glasses.  [1]_ removes such edges as an optional last step.  Do it after
    the threshold::

        backbone = nb.threshold_filter(H, "hierarchy", 0.1, mode="above")
        backbone = backbone.edge_subgraph(nx.transitive_reduction(backbone).edges)

    **Choosing the threshold.**  The scores are not probabilities and depend
    on the network, through the largest :math:`k`.  [1]_ uses 0.03 and 0.06.

    **Differences from the paper.**  [1]_ compares the shared artifacts with
    the same hypergeometric distribution, but asks for a minimum z-score.
    Here the exact tail probability is used, because a z-score misleads if few
    shared artifacts are expected, and because *mtc* needs a p-value.

    **What the direction means.**  It comes from the number of artifacts
    alone.  An agent that is merely more frequent than another also comes
    first, so read the edges as candidates for a hierarchy.

    References
    ----------
    .. [1] Jo, W. S., Park, J., Luhur, A., Kim, B. J., & Ahn, Y.-Y. (2020).
       Extracting hierarchical backbones from bipartite networks.
       arXiv:2002.07239.
    .. [2] Neal, Z. P., Domagalski, R., & Sagan, B. (2021). Comparing
       alternatives to the fixed degree sequence model. *Scientific
       Reports*, 11, 23929.

    Examples
    --------
    Twenty papers and their keywords:

    >>> import networkx as nx
    >>> from nx_backbone import hierarchical_backbone, threshold_filter
    >>> papers = {
    ...     "physics": range(10),
    ...     "optics": range(5),
    ...     "spin glasses": range(5, 10),
    ...     "biology": range(10, 20),
    ...     "genetics": range(10, 15),
    ... }
    >>> B = nx.Graph((word, paper) for word in papers for paper in papers[word])
    >>> H = hierarchical_backbone(B, papers)
    >>> for u, v, score in sorted(H.edges(data="hierarchy")):
    ...     print(f"{u} -> {v}: {score:.2f}")
    biology -> genetics: 0.25
    physics -> optics: 0.25
    physics -> spin glasses: 0.25
    """
    check_alpha(alpha)
    inc = _incidence(B, agent_nodes, agent_labels, artifact_labels)
    pairs = _score_pairs(
        inc, _fixedrow_tails(inc), "fixedrow_pvalue", alpha=alpha, mtc=mtc
    )
    size = dict(zip(inc.agents, _degrees(inc.R)[0].tolist(), strict=True))
    k = dict(pairs.degree())
    k_max = max(k.values(), default=0)

    H: nx.DiGraph = nx.DiGraph()
    H.add_nodes_from(pairs.nodes(data=True))
    for u, v, data in pairs.edges(data=True):
        if size[u] < size[v]:
            u, v = v, u
        shared = data["weight"]
        if size[u] > size[v] and shared:
            score = shared / size[v] - shared / size[u]
            score *= min(k[u], k[v]) / k_max
            H.add_edge(u, v, hierarchy=score, **data)
    return H


_COMPLEXITY = {
    "simple_projection": {
        "time": "O(e_b + n_a^2 + sum_z d(z)^2)",
        "space": "O(e_b + B)",
        "notes": (
            "n_a=agents, n_f=artifacts, e_b=bipartite edges, d(z)=artifact "
            "degree; sparse products over blocks of B = 2^20 agent-pair cells."
        ),
    },
    "hyper_projection": {
        "time": "O(e_b + n_a^2 + sum_z d(z)^2)",
        "space": "O(e_b + B)",
    },
    "probs_projection": {
        "time": "O(e_b + n_a^2 + sum_z d(z)^2)",
        "space": "O(e_b + B)",
    },
    "ycn_projection": {
        "time": "O(e_b + n_a^2 + sum_z d(z)^2)",
        "space": "O(e_b + B)",
        "notes": "The stationary flow has a closed form per connected component.",
    },
    "bipartite_projection": {
        "time": "O(e_b + n_a^2 + sum_z d(z)^2)",
        "space": "O(e_b + B)",
        "notes": "Worst-case over supported projection methods.",
    },
    "sdsm": {
        "time": "O(I (n_a + n_f) + c^2 n_f^2 + n_a^2 + sum_z d(z)^2)",
        "space": "O(e_b + c^2 n_f + B) plus the n_a^2 output edges",
        "notes": (
            "c=distinct agent degrees, I=BiCM iterations; the c^2 n_f^2 term "
            "is the exact Poisson-binomial path (RNA: c^2 n_f).  Edge "
            "constraints use a dense n_a x n_f probability matrix."
        ),
    },
    "fdsm": {
        "time": "O(T (S d + sum_z d(z)^2) + n_a^2)",
        "space": "O(e_b + nnz(R R^T) + B) plus the n_a^2 output edges",
        "notes": (
            "T=trials, S=curveball trades per sample, d=max agent degree.  "
            'refine="splitting" adds O(K N L (M + n_a) d) for K refined pairs, N '
            "particles, L levels (about log(1/p) / log(1/rho)) and M moves "
            "per particle and level, plus O(N e_b) memory for the particles."
        ),
    },
    "fixedfill": {
        "time": "O(n_f^2 + n_a^2 + sum_z d(z)^2)",
        "space": "O(e_b + n_f + B)",
    },
    "fixedrow": {
        "time": "O(n_a^2 + sum_z d(z)^2)",
        "space": "O(e_b + B)",
    },
    "fixedcol": {
        "time": "O(n_f^2 + n_a^2 + sum_z d(z)^2)",
        "space": "O(e_b + n_f + B)",
    },
    "hierarchical_backbone": {
        "time": "O(n_a^2 + sum_z d(z)^2)",
        "space": "O(e_b + B + kept edges); O(n_a^2) floats with mtc",
    },
    "transitivity_filter": {
        "time": "O(T (S d + sum_i sum_a c(a)))",
        "space": "O(e_b + nnz(R^T R))",
        "notes": (
            "T=trials, S=curveball trades per random graph, d=max degree; the sum "
            "runs over the agents i and their artifacts a, and c(a) is the number "
            "of artifacts that share an agent with a.  statistic='closure' "
            "takes O(n_a^3) at most, less if few agents share artifacts."
        ),
    },
    "bicm": {
        "time": "O(I c_a c_f + n_a n_f + e_b)",
        "space": "O(n_a n_f)",
        "notes": "I=fixed-point iterations, c_a/c_f=distinct degrees; output is dense.",
    },
    "fastball": {
        "time": "O(r c + S c)",
        "space": "O(r c)",
        "notes": "r=rows, c=cols, S=n_swaps.",
    },
    "backbone_from_projection": {
        "time": "Cost of the selected model",
        "space": "O(e_b + B + kept edges); O(n_a^2) floats with mtc",
        "notes": "Pairs are thresholded block by block; only significant ones become edges.",
    },
    "backbone_from_weighted": {
        "time": "O(m) + cost of the selected method",
        "space": "O(n + m) + space of the selected method",
        "notes": "O(m log n) time for disparity, mlf, lans, global, strongest_n_ties.",
    },
    "backbone_from_unweighted": {
        "time": "O(mn)",
        "space": "O(n + m)",
        "notes": "Worst-case over {sparsify, lspar, local_degree}.",
    },
    "backbone": {
        "time": "O(n + m) dispatch checks + selected method cost",
        "space": "O(1) additional beyond selected method",
    },
}

append_complexity_docstrings(globals(), _COMPLEXITY)
