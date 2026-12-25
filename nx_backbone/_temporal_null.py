"""Null models behind the p-values of ``nx_backbone.temporal``.

Two unrelated helpers:

- :func:`observation_pvalues`: the upper tail of an edge's number of observed
  steps, given that it is observed at all, when every step is an independent
  draw from the binary configuration model with that step's degrees (numpy);
- :func:`runs_pvalue`: the lower tail of the number of runs of observed steps
  when every order of the edge's eligible steps is equally likely (exact
  integer arithmetic, no dependencies).
"""

from __future__ import annotations

from functools import lru_cache
from math import comb
from typing import TYPE_CHECKING

import networkx as nx

if TYPE_CHECKING:
    import numpy as np

# Largest error, in edges, that a fitted expected degree may have.
_TOL = 1e-9
_MAX_ITER = 500
# Edges are tested in blocks of about this many (edge, step) cells.
_BLOCK_CELLS = 1 << 23


def configuration_probabilities(
    k_out: np.ndarray, k_in: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Link probabilities of the binary configuration model without self-loops.

    The maximum-entropy model with expected degrees *k_out* and *k_in* links
    ``i`` to ``j != i`` with probability ``x_i y_j / (1 + x_i y_j)``; the
    undirected model with degrees *k* is the case ``k_out = k_in = k``, whose
    solution has ``x = y`` (Squartini & Garlaschelli 2011).  Nodes with the
    same degrees share their multipliers, so the fit works on the distinct
    degree pairs.  Returns ``(Q, c)``: node ``i`` links to ``j`` with
    probability ``Q[c[i], c[j]]``.

    The fit is a damped Newton ascent of the concave log-likelihood in
    ``log x`` and ``log y``.  Where the degrees force a pair to be linked or
    not (a node linked to every other node), the multipliers diverge and the
    probabilities converge to 1 or 0.
    """
    import numpy as np

    pairs, c, size = np.unique(
        np.stack([k_out, k_in], axis=1), axis=0, return_inverse=True, return_counts=True
    )
    c = c.reshape(-1)
    n_c = len(pairs)
    k = pairs.T.reshape(-1).astype(float)  # out-degrees, then in-degrees
    active = np.flatnonzero(k > 0)
    # Ordered pairs of distinct nodes between each two classes.
    W = np.outer(size, size) - np.diag(size)
    sizes = np.concatenate([size, size]).astype(float)
    theta = np.full(2 * n_c, -np.inf)
    if not active.size:
        return np.zeros((n_c, n_c)), c
    theta[active] = np.log(k[active]) - 0.5 * np.log((size * pairs[:, 0]).sum())

    def fit(theta):
        s = theta[:n_c, None] + theta[None, n_c:]
        with np.errstate(over="ignore"):
            P = 1.0 / (1.0 + np.exp(-s))
        value = (sizes * k)[active] @ theta[active] - (W * np.logaddexp(0.0, s)).sum()
        WP = W * P
        grad = sizes * k - np.concatenate([WP.sum(axis=1), WP.sum(axis=0)])
        return P, value, grad

    P, value, grad = fit(theta)
    for _ in range(_MAX_ITER):
        if np.abs(grad[active] / sizes[active]).max() <= _TOL:
            return P, c
        V = W * P * (1.0 - P)
        H = np.block([[np.diag(V.sum(axis=1)), V], [V.T, np.diag(V.sum(axis=0))]])
        H = H[np.ix_(active, active)]
        # The likelihood does not change when x is scaled up and y down.
        H[np.diag_indices_from(H)] += 1e-12 * max(1.0, H.diagonal().max())
        step = np.zeros_like(theta)
        step[active] = np.linalg.solve(H, grad[active])
        step *= min(1.0, 5.0 / np.abs(step).max())
        gain = grad[active] @ step[active]
        scale = 1.0
        while True:
            new = theta.copy()
            new[active] += scale * step[active]
            P_new, value_new, grad_new = fit(new)
            better = np.abs(grad_new[active]).max() < np.abs(grad[active]).max()
            if value_new >= value + 1e-4 * scale * gain or better or scale < 1e-8:
                break
            scale /= 2
        theta, P, value, grad = new, P_new, value_new, grad_new
    raise nx.ExceededMaxIterations(
        "The configuration model of a step did not converge: an expected degree "
        f"is off by {np.abs(grad[active] / sizes[active]).max():.3g}."
    )


def observation_pvalues(
    observed: np.ndarray, u: np.ndarray, v: np.ndarray, n_nodes: int, directed: bool
) -> np.ndarray:
    """P(X >= x | X >= 1) for each edge's number of observed steps ``x``.

    ``observed`` is the ``m x T`` mask of the steps in which edge ``j`` (from
    node ``u[j]`` to ``v[j]``) is observed.  ``X`` is a sum of independent
    Bernoulli variables, one per step, whose probabilities come from
    :func:`configuration_probabilities` with the step's degrees; a node that
    is absent from a step has degree 0 there, hence probability 0, so the
    edge's ineligible steps add nothing.  Self-loops are left out of the
    degrees and get p-value 1, as do edges observed once.
    """
    import numpy as np

    from nx_backbone.bipartite import _pb_tables

    m, n_steps = observed.shape
    x = observed.sum(axis=1)
    p = np.ones(m)
    tested = np.flatnonzero((x > 1) & (u != v))
    if not tested.size:
        return p
    fits = []
    for t in range(n_steps):
        at = observed[:, t] & (u != v)
        k_out = np.bincount(u[at], minlength=n_nodes)
        k_in = np.bincount(v[at], minlength=n_nodes)
        if not directed:
            k_out = k_in = k_out + k_in
        fits.append(configuration_probabilities(k_out, k_in))
    block = max(1, _BLOCK_CELLS // n_steps)
    for start in range(0, tested.size, block):
        j = tested[start : start + block]
        # _pb_tables multiplies two columns of A; the second is all ones.
        A = np.ones((n_steps, j.size + 1))
        for t, (Q, c) in enumerate(fits):
            A[t, :-1] = Q[c[u[j]], c[v[j]]]
        ones = np.full(j.size, j.size)
        upper, _ = _pb_tables(A, np.arange(j.size), ones, x[j])
        with np.errstate(divide="ignore"):
            ever = -np.expm1(np.log1p(-A[:, :-1]).sum(axis=0))
        p[j] = np.minimum(1.0, upper / ever)
    return p


@lru_cache(maxsize=1 << 16)
def runs_pvalue(n_runs: int, n_obs: int, n_eligible: int) -> float:
    """P(at most *n_runs* runs) when *n_obs* of *n_eligible* steps are observed.

    Every one of the ``comb(n_eligible, n_obs)`` orders is equally likely.
    ``r`` runs of observed steps split the observed steps in
    ``comb(n_obs - 1, r - 1)`` ways and take ``r`` of the
    ``n_eligible - n_obs + 1`` places before, between and after the
    unobserved steps.
    """
    places = n_eligible - n_obs + 1
    term = places  # comb(n_obs - 1, r - 1) * comb(places, r) at r = 1
    total = term
    for r in range(1, n_runs):
        term = term * (n_obs - r) * (places - r) // (r * (r + 1))
        total += term
    return total / comb(n_eligible, n_obs)
