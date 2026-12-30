"""Tests for ``correlation_filter`` (MacMahon & Garlaschelli, 2015)."""

import math
import warnings

import networkx as nx
import numpy as np
import pytest

import nx_backbone as nb
from nx_backbone.convert import _correlation_parts


def _series(rng, n_obs, sizes, common=1.0, group=0.7, noise=1.0):
    """One row per variable: a common factor, a factor per group, and noise."""
    signals = np.repeat(rng.normal(size=(len(sizes), n_obs)), sizes, axis=0)
    X = common * rng.normal(size=n_obs) + group * signals
    return X + noise * rng.normal(size=signals.shape)


def _matrix(G, n):
    return nx.to_numpy_array(G, nodelist=range(n))


def test_matches_a_literal_transcription():
    # Eqs. (12), (16) and (17), one eigenvector of numpy's SVD at a time: for
    # standardized series, C = Z Z' / T has the singular vectors of Z.
    rng = np.random.default_rng(1)
    X = _series(rng, 200, (6, 5, 9), group=1.5)
    Z = (X - X.mean(axis=1, keepdims=True)) / X.std(axis=1, keepdims=True)
    C = np.corrcoef(X)
    U, singular, _ = np.linalg.svd(Z, full_matrices=False)
    eigenvalues = singular**2 / 200
    bound = (1 + math.sqrt(20 / 200)) ** 2
    group = np.zeros((20, 20))
    for i in range(1, 20):
        if eigenvalues[i] > bound:
            group += eigenvalues[i] * np.outer(U[:, i], U[:, i])
    both = group + eigenvalues[0] * np.outer(U[:, 0], U[:, 0])
    for remove, expected in ((True, group), (False, both)):
        G = nb.correlation_filter(C, 200, remove_global_mode=remove)
        assert G.number_of_edges() == 190
        np.fill_diagonal(expected, 0)
        np.testing.assert_allclose(_matrix(G, 20), expected, atol=1e-12)
        assert G.graph["lambda_plus"] == pytest.approx(bound)
        above = [x for x in eigenvalues if x > bound]
        assert G.graph["eigenvalues"] == pytest.approx(above)
        assert len(above) == 3


def test_parts_sum_to_the_matrix_and_are_orthogonal():
    rng = np.random.default_rng(2)
    for C, n_modes in [
        (np.corrcoef(_series(rng, 100, (8, 8), group=1.5)), 2),
        (np.eye(5), 0),
        (np.corrcoef(_series(rng, 100, (12,), group=0.0)), 1),
    ]:
        random, group, common, _, above, _ = _correlation_parts(C, 100)
        np.testing.assert_allclose(random + group + common, C, atol=1e-12)
        for a, b in ((random, group), (random, common), (group, common)):
            np.testing.assert_allclose(a @ b, 0, atol=1e-10)
        assert len(above) == n_modes
        # Without a global mode above the bound, all of the matrix is noise.
        assert np.any(common) == (n_modes > 0)
        assert np.any(group) == (n_modes > 1)


def test_removes_noise_and_keeps_planted_groups():
    # Different loadings on the common factor hide the groups from a cutoff on
    # the raw correlations (the docstring's simulation).
    within = {"raw": [], "filtered": []}
    for seed in range(12):
        rng = np.random.default_rng(seed)
        loading = rng.uniform(0.2, 1.5, size=(40, 1))
        C = np.corrcoef(_series(rng, 400, (10,) * 4, common=loading)).round(8)
        graphs = {
            "raw": nb.to_graph(C - np.eye(40)),
            "filtered": nb.correlation_filter(C, 400),
        }
        for name, G in graphs.items():
            H = nb.global_sparsification(G, s=100 / G.number_of_edges())
            backbone = nb.boolean_filter(H, "global_sparsification_keep")
            assert backbone.number_of_edges() == 100
            within[name].append(sum(u // 10 == v // 10 for u, v in backbone.edges))
    assert np.mean(within["filtered"]) > 99
    assert np.mean(within["raw"]) < 85


def _share_with_structure(phi, n=100, n_obs=1000, reps=40):
    """Share of matrices of unrelated AR(1) series with an eigenvalue too large."""
    from scipy import signal

    rng = np.random.default_rng(3)
    found = 0
    for _ in range(reps):
        e = rng.normal(size=(n, n_obs + 200))
        X = signal.lfilter([1], [1, -phi], e)[:, 200:]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)  # mixed signs
            G = nb.correlation_filter(np.corrcoef(X), n_obs, remove_global_mode=False)
        found += bool(G.graph["eigenvalues"])
        assert bool(G.graph["eigenvalues"]) == (G.number_of_edges() > 0)
    return found / reps


def test_pure_noise_and_autocorrelation():
    # The rates quoted in the docstring: 9% without and 99% with a lag-one
    # autocorrelation of 0.3.
    assert _share_with_structure(0.0) < 0.25
    assert _share_with_structure(0.3) > 0.9


def test_strong_global_mode_hides_weak_groups():
    # The limitation described in the docstring.
    for seed in range(3):
        rng = np.random.default_rng(seed)
        C = np.corrcoef(_series(rng, 300, (10,) * 3, group=0.4))
        assert nb.correlation_filter(C, 300).number_of_edges() == 0


def test_invariant_under_permutation():
    rng = np.random.default_rng(4)
    C = np.corrcoef(_series(rng, 150, (7, 5, 4), group=1.5))
    names = [("x", i) if i % 2 else str(i) for i in range(16)]
    G = nb.correlation_filter(C, 150, nodelist=names)
    order = rng.permutation(16)
    P = nb.correlation_filter(
        C[np.ix_(order, order)], 150, nodelist=[names[i] for i in order]
    )
    assert set(P) == set(names) == set(G)
    assert G.number_of_edges() == 120
    for u, v, w in G.edges(data="weight"):
        assert P[u][v]["weight"] == pytest.approx(w, abs=1e-12)


def test_warns_when_the_removed_mode_is_a_group():
    rng = np.random.default_rng(5)
    C = np.corrcoef(_series(rng, 300, (12, 8), common=0.0))
    with pytest.warns(UserWarning, match="it may be a group"):
        nb.correlation_filter(C, 300)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        nb.correlation_filter(C, 300, remove_global_mode=False)
        # A factor common to all variables does not warn.
        nb.correlation_filter(np.corrcoef(_series(rng, 300, (12, 8))), 300)


def test_small_and_short_input():
    assert len(nb.correlation_filter(np.empty((0, 0)), 10)) == 0
    G = nb.correlation_filter([[1]], 10)
    assert list(G) == [0] and G.number_of_edges() == 0
    # The sample size can be an effective, fractional one.
    G = nb.correlation_filter(np.eye(2), 8.0)
    assert G.graph == {"lambda_plus": pytest.approx(2.25), "eigenvalues": []}
    with pytest.warns(UserWarning, match="more observations than variables"):
        nb.correlation_filter(np.eye(5), 5)


def test_matrix_is_validated_and_not_changed():
    C = np.corrcoef(np.random.default_rng(6).normal(size=(4, 50)))
    before = C.copy()
    nb.correlation_filter(C, 50)
    np.testing.assert_array_equal(C, before)

    def changed(i, j, value, both=True):
        A = C.copy()
        A[i, j] = value
        if both:
            A[j, i] = value
        return A

    for bad, match in [
        (C[:3], "square"),
        (np.ones(4), "square"),
        (changed(0, 1, 0.5, both=False), "not symmetric"),
        (changed(2, 2, 0.9), "diagonal"),
        (4 * C, "diagonal"),
        (changed(0, 1, 1.5), r"outside \[-1, 1\]"),
        (changed(0, 1, np.nan), "NaN"),
        (changed(0, 1, np.inf), "NaN or infinite"),
        (C.astype(complex), "real-valued"),
        (C.astype(str), "real-valued"),
    ]:
        with pytest.raises(ValueError, match=match):
            nb.correlation_filter(bad, 50)
    for n_observations in (0, -5, math.nan, math.inf, True, None, "50"):
        with pytest.raises(ValueError, match="n_observations"):
            nb.correlation_filter(C, n_observations)
    with pytest.raises(ValueError, match="nodelist has 2 entries"):
        nb.correlation_filter(C, 50, nodelist="ab")
    with pytest.raises(TypeError, match="got a graph"):
        nb.correlation_filter(nx.path_graph(3), 50)


def test_dataframe_labels():
    pd = pytest.importorskip("pandas")
    X = _series(np.random.default_rng(7), 200, (5, 5), group=1.5)
    names = [f"s{i}" for i in range(10)]
    C = pd.DataFrame(X.T, columns=names).corr()
    G = nb.correlation_filter(C, 200)
    assert list(G) == names
    expected = nb.correlation_filter(C.to_numpy(), 200, nodelist=names)
    assert nx.utils.graphs_equal(G, expected) and G.number_of_edges() == 45
    with pytest.raises(ValueError, match="same labels"):
        nb.correlation_filter(C.reset_index(drop=True), 200)


def test_warns_if_the_removed_mode_is_a_group():
    # #441: the stronger of two groups is the largest mode, without opposite signs.
    C = np.full((6, 6), 0.01)
    C[:3, :3], C[3:, 3:] = 0.8, 0.6
    np.fill_diagonal(C, 1)
    with pytest.warns(UserWarning, match="rests on about 51% of the 6 variables"):
        H = nb.correlation_filter(C, n_observations=200)
    assert abs(H[0][1]["weight"]) < 0.01
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        H = nb.correlation_filter(C, n_observations=200, remove_global_mode=False)
        assert H[0][1]["weight"] > 0.5
        # A common factor that the variables follow to different degrees is global.
        load = np.linspace(0.3, 0.9, 10)
        C = np.outer(load, load)
        np.fill_diagonal(C, 1)
        nb.correlation_filter(C, n_observations=400)
