"""Tests for ``partial_correlation_filter``."""

import math

import networkx as nx
import numpy as np
import pytest

import nx_backbone as nb


def _matrix(G, n):
    return nx.to_numpy_array(G, nodelist=range(n))


def _factor_data(seed=0, n=8, n_obs=60):
    """One row per variable, correlated through three hidden factors."""
    rng = np.random.default_rng(seed)
    return rng.normal(size=(n, 3)) @ rng.normal(size=(3, n_obs)) + rng.normal(
        size=(n, n_obs)
    )


def _markov_network(seed, n=30, m=45):
    """A random graph and the covariance of Gaussian data with those edges."""
    rng = np.random.default_rng(seed)
    G = nx.gnm_random_graph(n, m, seed=seed)
    K = np.zeros((n, n))
    for a, b in G.edges():
        K[a, b] = K[b, a] = -rng.uniform(0.5, 1) * rng.choice([1, 1, 1, -1])
    K += np.eye(n) * (0.25 - np.linalg.eigvalsh(K).min())
    return rng, G, K


def test_without_penalty_equals_correlation_of_regression_residuals():
    # The definition: regress both variables on all others, correlate the rest.
    X = _factor_data()
    X = X - X.mean(axis=1, keepdims=True)
    P = _matrix(nb.partial_correlation_filter(np.corrcoef(X), ridge=0), 8)
    for i in range(8):
        for j in range(i):
            others = X[[k for k in range(8) if k not in (i, j)]].T
            left = [
                X[v] - others @ np.linalg.lstsq(others, X[v], rcond=None)[0]
                for v in (i, j)
            ]
            assert P[i, j] == pytest.approx(np.corrcoef(*left)[0, 1], abs=1e-10)


def test_penalty_equals_residuals_of_padded_data():
    # C + ridge I is the correlation of standardized data with one extra
    # observation of size sqrt(ridge) per variable (ridge regression as data
    # augmentation), so the unpenalized definition applies to the longer data.
    X = _factor_data(1, n=8, n_obs=6)  # fewer observations than variables
    Z = X - X.mean(axis=1, keepdims=True)
    Z /= np.linalg.norm(Z, axis=1, keepdims=True)
    Z = np.hstack([Z, math.sqrt(0.3) * np.eye(8)])
    P = _matrix(nb.partial_correlation_filter(np.corrcoef(X), ridge=0.3), 8)
    for i in range(8):
        for j in range(i):
            others = Z[[k for k in range(8) if k not in (i, j)]].T
            a, b = (
                Z[v] - others @ np.linalg.lstsq(others, Z[v], rcond=None)[0]
                for v in (i, j)
            )
            expected = a @ b / math.sqrt((a @ a) * (b @ b))
            assert P[i, j] == pytest.approx(expected, abs=1e-10)


def test_penalty_from_n_observations_is_the_limit_of_the_papers_iteration():
    # Chen et al. (2010), eqs. (20)-(21), iterated from the matrix itself.
    for seed, n_obs in [(0, 60), (1, 12), (2, 7), (3, 500)]:
        X = _factor_data(seed, n_obs=n_obs)
        S, p, n = np.corrcoef(X), 8, n_obs
        F = np.trace(S) / p * np.eye(p)
        estimate = S
        for _ in range(5000):
            cross, square = np.trace(estimate @ S), np.trace(estimate) ** 2
            rho = ((1 - 2 / p) * cross + square) / (
                (n + 1 - 2 / p) * cross + (1 - n / p) * square
            )
            estimate = (1 - rho) * S + rho * F
        assert 0 < rho < 1
        G = nb.partial_correlation_filter(S, n_observations=n_obs)
        assert G.graph["ridge"] == pytest.approx(rho / (1 - rho), rel=1e-6)
        Q = np.linalg.inv(estimate)
        expected = -Q / np.sqrt(np.outer(np.diag(Q), np.diag(Q)))
        np.fill_diagonal(expected, 0)
        np.testing.assert_allclose(_matrix(G, p), expected, atol=1e-6)


def test_network_deconvolution_is_the_same_up_to_scaling():
    # Feizi et al. (2013): eigenvalues l of the scaled matrix become l / (1 + l).
    C = np.corrcoef(_factor_data(4))
    m = 1.7
    values, vectors = np.linalg.eigh((C - np.eye(8)) / m)
    direct = (vectors * (values / (1 + values))) @ vectors.T
    Q = np.linalg.inv(C + (m - 1) * np.eye(8))
    scale = np.sqrt(np.diag(Q))
    P = _matrix(nb.partial_correlation_filter(C, ridge=m - 1), 8)
    off = ~np.eye(8, dtype=bool)
    rescaled = direct / (m * np.outer(scale, scale))
    np.testing.assert_allclose(rescaled[off], P[off], atol=1e-12)


def test_recovers_direct_links_better_than_correlations():
    # The docstring's table, on fewer simulations: 0.69 against 0.94 at T = 300
    # and 0.71 against 1.00 at T = 3000.
    for n_obs, low, high in [(300, 0.76, 0.88), (3000, 0.78, 0.98)]:
        shares = []
        for seed in range(6):
            rng, truth, K = _markov_network(seed)
            X = rng.multivariate_normal(np.zeros(30), np.linalg.inv(K), n_obs)
            C = np.corrcoef(X.T)
            P = _matrix(nb.partial_correlation_filter(C, n_obs), 30)
            pairs = np.triu_indices(30, 1)
            is_edge = np.array([truth.has_edge(*e) for e in zip(*pairs, strict=True)])
            shares.append(
                [is_edge[np.argsort(-np.abs(M[pairs]))[:45]].mean() for M in (C, P)]
            )
        raw, partial = np.mean(shares, axis=0)
        assert raw < low
        assert partial > high


def test_noise_and_uncorrelated_variables():
    # Nothing to shrink toward but the identity: no edges, infinite penalty.
    G = nb.partial_correlation_filter(np.eye(4), 50)
    assert len(G) == 4 and G.number_of_edges() == 0
    assert G.graph == {"ridge": math.inf}
    # The docstring's rate for unrelated variables is 47% to 86%.
    rng = np.random.default_rng(5)
    empty = [
        nb.partial_correlation_filter(np.corrcoef(rng.normal(size=(30, 90))), 90)
        for _ in range(200)
    ]
    assert 0.65 < np.mean([G.number_of_edges() == 0 for G in empty]) < 0.9


def test_independent_of_order_and_labels():
    rng = np.random.default_rng(6)
    C = np.corrcoef(_factor_data(6))
    names = [("x", i) if i % 2 else str(i) for i in range(8)]
    G = nb.partial_correlation_filter(C, 60, nodelist=names)
    order = rng.permutation(8)
    P = nb.partial_correlation_filter(
        C[np.ix_(order, order)], 60, nodelist=[names[i] for i in order]
    )
    assert set(P) == set(G) == set(names)
    assert G.number_of_edges() == P.number_of_edges() == 28
    for u, v, w in G.edges(data="weight"):
        assert P[u][v]["weight"] == pytest.approx(w, abs=1e-12)


def test_small_input():
    for kwargs in ({"ridge": 0}, {"n_observations": 5}):
        assert len(nb.partial_correlation_filter(np.empty((0, 0)), **kwargs)) == 0
        G = nb.partial_correlation_filter([[1]], **kwargs)
        assert list(G) == [0] and G.number_of_edges() == 0
    # Two variables have nothing to hold fixed.
    G = nb.partial_correlation_filter([[1, -0.4], [-0.4, 1]], ridge=0)
    assert G[0][1]["weight"] == pytest.approx(-0.4)
    G = nb.partial_correlation_filter([[1, -0.4], [-0.4, 1]], ridge=1)
    assert G[0][1]["weight"] == pytest.approx(-0.2)


def test_matrix_without_usable_inverse_raises():
    # Fewer observations than variables, and a duplicated variable.
    Y = _factor_data(8)
    for X in (_factor_data(7, n_obs=6), np.vstack([Y, Y[:1]])):
        with pytest.raises(ValueError, match="not positive definite"):
            nb.partial_correlation_filter(np.corrcoef(X), ridge=0)
    # Possible with pairwise deletion of missing values: not a correlation
    # matrix of any data. A large enough penalty repairs it.
    bad = np.array([[1, 0.9, -0.9], [0.9, 1, 0.9], [-0.9, 0.9, 1]])
    with pytest.raises(ValueError, match="Pass a larger ridge"):
        nb.partial_correlation_filter(bad, ridge=0.5)
    assert nb.partial_correlation_filter(bad, ridge=1).number_of_edges() == 3


def test_input_is_validated_and_not_changed():
    C = np.corrcoef(_factor_data(9))
    before = C.copy()
    nb.partial_correlation_filter(C, 60)
    np.testing.assert_array_equal(C, before)

    def changed(i, j, value, both=True):
        A = C.copy()
        A[i, j] = value
        if both:
            A[j, i] = value
        return A

    for bad, match in [
        (C[:3], "square"),
        (changed(0, 1, 0.5, both=False), "not symmetric"),
        (changed(2, 2, 0.9), "diagonal"),
        (4 * C, "diagonal"),
        (changed(0, 1, 1.5), r"outside \[-1, 1\]"),
        (changed(0, 1, np.nan), "NaN"),
        (C.astype(complex), "real-valued"),
    ]:
        with pytest.raises(ValueError, match=match):
            nb.partial_correlation_filter(bad, 60)
    for n_observations in (0, -5, math.nan, math.inf, True, "50"):
        with pytest.raises(ValueError, match="n_observations"):
            nb.partial_correlation_filter(C, n_observations)
    for ridge in (-0.1, math.nan, math.inf, False, "1"):
        with pytest.raises(ValueError, match="ridge"):
            nb.partial_correlation_filter(C, ridge=ridge)
    for kwargs in ({}, {"n_observations": 60, "ridge": 0.1}):
        with pytest.raises(TypeError, match="exactly one"):
            nb.partial_correlation_filter(C, **kwargs)
    with pytest.raises(ValueError, match="nodelist has 2 entries"):
        nb.partial_correlation_filter(C, 60, nodelist="ab")
    # A missing edge is an unknown correlation, not a zero.
    with pytest.raises(TypeError, match="got a graph"):
        nb.partial_correlation_filter(nx.path_graph(3), 60)


def test_dataframe_labels():
    pd = pytest.importorskip("pandas")
    names = [f"s{i}" for i in range(8)]
    C = pd.DataFrame(_factor_data(10).T, columns=names).corr()
    G = nb.partial_correlation_filter(C, 60)
    assert list(G) == names
    expected = nb.partial_correlation_filter(C.to_numpy(), 60, nodelist=names)
    assert nx.utils.graphs_equal(G, expected)
    with pytest.raises(ValueError, match="same labels"):
        nb.partial_correlation_filter(C.reset_index(drop=True), 60)
