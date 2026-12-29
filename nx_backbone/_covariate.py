"""Fit of the null model of ``covariate_filter`` (private).

Counts on pairs of distinct nodes have means ``exp(a_i + b_j + beta . x_ij)``,
with ``a = b`` for undirected graphs.  The Poisson likelihood of this model is
concave; damped Newton steps maximize it.
"""

from __future__ import annotations

import math
from collections.abc import Mapping

import networkx as nx

__all__: list[str] = []


def pair_values(G, name, values, first=None):
    """Covariate *values* as an ``n x n`` array in the node order of *G*.

    Every pair of distinct nodes must have a finite value, and an undirected
    graph a symmetric one; the errors say which pair does not.  With *first*, the
    nodes of one kind, two nodes of the same kind need no value and get 0.
    """
    import numpy as np

    nodes = list(G)
    n = len(nodes)
    directed = G.is_directed()

    def unused(u, v):
        return u == v or (first is not None and (u in first) == (v in first))

    if isinstance(values, str):
        raise TypeError(
            f"Covariate {name!r} is the string {values!r}. An edge attribute has no "
            "value for the pairs without an edge, which the model needs too. Pass a "
            "function of two nodes, a mapping with every pair, or an n x n table."
        )
    if callable(values):
        rows = [[0.0 if unused(u, v) else values(u, v) for v in nodes] for u in nodes]
    elif isinstance(values, Mapping):
        missing = []

        def look_up(u, v):
            if unused(u, v):
                return 0.0
            if (u, v) in values:
                return values[u, v]
            if not directed and (v, u) in values:
                return values[v, u]
            missing.append((u, v))
            return 0.0

        rows = [[look_up(u, v) for v in nodes] for u in nodes]
        if missing:
            count = len(missing) if directed else len(missing) // 2
            raise ValueError(
                f"Covariate {name!r} has no value for {count} pairs of nodes, for "
                f"example {missing[0]!r}. The model needs every pair, with or "
                "without an edge."
            )
    elif hasattr(values, "loc"):  # a pandas DataFrame, labeled by node
        absent = [v for v in nodes if v not in values.index or v not in values.columns]
        if absent:
            raise ValueError(
                f"Covariate {name!r} has no row or no column for node {absent[0]!r}."
            )
        rows = values.loc[nodes, nodes].to_numpy()
    else:
        rows = values
    x = np.array(rows, dtype=float)
    if not n:
        return np.zeros((0, 0))
    if x.shape != (n, n):
        raise ValueError(
            f"Covariate {name!r} has shape {x.shape}; expected {(n, n)}, a row and a "
            "column for every node."
        )
    np.fill_diagonal(x, 0.0)
    if first is not None:
        kind = np.array([v in first for v in nodes])
        x[kind[:, None] == kind] = 0.0
    bad = np.argwhere(~np.isfinite(x))
    if len(bad):
        u, v = (nodes[k] for k in bad[0])
        raise ValueError(
            f"Covariate {name!r} is not finite for {len(bad)} ordered pairs of nodes, "
            f"for example {(u, v)!r}. The model needs every pair, with or without an "
            "edge."
        )
    if not directed:
        bad = np.argwhere(np.abs(x - x.T) > 1e-9 * np.abs(x).max(initial=0.0))
        if len(bad):
            u, v = (nodes[k] for k in bad[0])
            raise ValueError(
                f"Covariate {name!r} differs between {(u, v)!r} and {(v, u)!r}, but G "
                "is undirected."
            )
    return x


def fit_means(counts, covariates, directed, max_iter=200):
    """Maximum-likelihood means and coefficients of the Poisson model.

    *counts* is an ``n x n`` array with a zero diagonal, symmetric unless
    *directed*, and *covariates* a mapping from name to such an array.  Row sums,
    column sums and covariate totals of the means equal those of the counts, to
    within 1e-6 of their Poisson standard deviations.  Returns ``(means,
    coefficients)``; means are 0 in the rows and columns without counts.
    """
    import numpy as np
    from scipy.linalg import LinAlgError, solve

    n = len(counts)
    names = list(covariates)
    s_out, s_in = counts.sum(axis=1), counts.sum(axis=0)
    rows, cols = np.flatnonzero(s_out), np.flatnonzero(s_in)
    means = np.zeros((n, n))
    if not len(rows):
        return means, dict.fromkeys(names, 0.0)
    W = counts[np.ix_(rows, cols)].astype(float)
    pairs = rows[:, None] != cols[None, :]
    r, c, k = len(rows), len(cols), len(names)

    # Centered and scaled covariates condition the Newton steps.
    X, scale = np.empty((k, r, c)), np.ones(k)
    for i, name in enumerate(names):
        x = covariates[name][np.ix_(rows, cols)]
        center, scale[i] = x[pairs].mean(), x[pairs].std() or 1.0
        X[i] = np.where(pairs, (x - center) / scale[i], 0.0)

    # Undirected graphs have one effect per node, so half the parameters, and
    # the symmetric table counts every pair twice.
    half = 1.0 if directed else 0.5
    nodes = r + c if directed else r
    target = np.concatenate([s_out[rows], s_in[cols]] if directed else [s_out[rows]])
    target = np.concatenate([target, half * (X * W).sum(axis=(1, 2))])
    size = np.concatenate([target[:nodes], half * (X * X * W).sum(axis=(1, 2)) + 1.0])

    def evaluate(theta):
        a, b = theta[:r], theta[r:nodes] if directed else theta[:r]
        eta = a[:, None] + b[None, :] + np.tensordot(theta[nodes:], X, axes=1)
        with np.errstate(over="ignore"):
            M = np.where(pairs, np.exp(eta), 0.0)
        return M, float(target @ theta) - half * float(M.sum())

    def margins(M):
        sides = [M.sum(axis=1), M.sum(axis=0)] if directed else [M.sum(axis=1)]
        return np.concatenate([*sides, half * (X * M).sum(axis=(1, 2))])

    def curvature(M):
        H = np.zeros((nodes + k, nodes + k))
        if directed:
            H[:r, r:nodes] = M
            H[r:nodes, :r] = M.T
        else:
            H[:r, :r] = M
        XM = X * M
        for i in range(k):
            sides = [XM[i].sum(axis=1), XM[i].sum(axis=0)] if directed else None
            H[nodes + i, :nodes] = np.concatenate(sides) if sides else XM[i].sum(axis=1)
            H[:nodes, nodes + i] = H[nodes + i, :nodes]
            H[nodes + i, nodes:] = half * (XM[i] * X).sum(axis=(1, 2))
        diagonal = np.arange(nodes)
        H[diagonal, diagonal] += margins(M)[:nodes]
        # Directed effects are fixed up to a constant moved from a to b.
        H[np.diag_indices_from(H)] *= 1.0 + 1e-10
        return H

    def newton_step(H, gradient):
        try:
            return solve(H, gradient, assume_a="pos")
        except (LinAlgError, ValueError):
            return np.linalg.lstsq(H, gradient, rcond=1e-12)[0]

    total = W.sum()
    start = [np.log(s_out[rows] / math.sqrt(total))]
    if directed:
        start.append(np.log(s_in[cols] / math.sqrt(total)))
    theta = np.concatenate([*start, np.zeros(k)])
    M, value = evaluate(theta)
    if k:
        # A covariate that the node effects or other covariates add up to has
        # no curvature of its own.
        H = curvature(M)
        for i, name in enumerate(names):
            others = np.arange(nodes + i)
            h = H[others, nodes + i]
            own = H[nodes + i, nodes + i]
            if own - h @ newton_step(H[np.ix_(others, others)], h) <= 1e-7 * own:
                raise ValueError(
                    f"The effect of covariate {name!r} cannot be told apart from the "
                    "node effects and the covariates before it: it is constant, a sum "
                    "of one term per node, or a combination of the others."
                )
    for _ in range(max_iter):
        gradient = target - margins(M)
        if (np.abs(gradient) <= 1e-6 * np.sqrt(size)).all():
            break
        step = newton_step(curvature(M), gradient)
        gain, t = float(gradient @ step), 1.0
        while True:
            M_new, new = evaluate(theta + t * step)
            if new >= value + 1e-4 * t * gain - 1e-12 * abs(value):
                break
            t /= 2
            if t < 1e-12:
                raise nx.ExceededMaxIterations(
                    "covariate_filter: the fit stalled before it reproduced the "
                    "strengths. Rescale covariates with extreme values."
                )
        theta, M, value = theta + t * step, M_new, new
    else:
        raise nx.ExceededMaxIterations(
            f"covariate_filter: the fit did not reproduce the strengths in {max_iter} "
            "iterations."
        )
    means[np.ix_(rows, cols)] = M
    beta = theta[nodes:] / scale
    return means, dict(zip(names, beta.tolist(), strict=True))


def fit_dispersion(counts, means):
    """Maximum-likelihood ``phi`` of variances ``mu + phi * mu**2``, given the means.

    *counts* and *means* are 1-d, one entry per pair.  Returns ``(phi, gain)``,
    where *gain* is twice the log-likelihood gained over ``phi = 0`` (Poisson).
    """
    import numpy as np
    from scipy.optimize import minimize_scalar
    from scipy.special import gammaln, xlogy

    keep = means > 0
    w, m = counts[keep].astype(float), means[keep]
    positive = w > 0
    wp, mp = w[positive], m[positive]
    poisson = float((xlogy(w, m) - m).sum())

    def loss(log_phi):
        phi = math.exp(log_phi)
        size = 1.0 / phi
        value = -(size * np.log1p(phi * m)).sum()
        value += (gammaln(wp + size) - gammaln(size)).sum()
        value += (wp * (np.log(phi * mp) - np.log1p(phi * mp))).sum()
        return -float(value)

    # Below 1e-5 the difference of the gamma functions loses its accuracy.
    fit = minimize_scalar(
        loss, bounds=(math.log(1e-5), math.log(1e4)), method="bounded"
    )
    gain = 2.0 * (-float(fit.fun) - poisson)
    return (math.exp(fit.x), gain) if gain > 1e-6 else (0.0, 0.0)


def count_tails(w, mean, phi):
    """Tails ``(P(X >= w), P(X <= w))`` of the negative binomial, Poisson at 0."""
    from scipy import special

    if mean <= 0.0:
        return 1.0, 1.0
    if phi == 0.0:
        upper = special.gammainc(w, mean) if w else 1.0
        return float(upper), float(special.gammaincc(w + 1.0, mean))
    size, p = 1.0 / phi, 1.0 / (1.0 + phi * mean)
    upper = special.betaincc(size, w, p) if w else 1.0
    return float(upper), float(special.betainc(size, w + 1.0, p))
