"""Null-model p-values of observation_fraction and persistence (#71).

Exactness is checked against enumeration on small cases, validity by
simulating each null (with its parameters fitted to the simulated data, as in
use), and power on planted edges.
"""

import itertools
import math
import warnings

import networkx as nx
import pytest

import nx_backbone as nb
from nx_backbone import temporal
from nx_backbone._temporal_null import runs_pvalue
from tests.test_minimal_deps import _run


def _snapshots(X, pairs, n, cls=nx.Graph):
    """Snapshots with nodes 0..n-1 all present and edge j present where X[t, j]."""
    S = []
    for row in X:
        G = cls()
        G.add_nodes_from(range(n))
        G.add_edges_from(pairs[j] for j in row.nonzero()[0])
        S.append(G)
    return S


def _noise(rng, n, n_steps, mean_degree):
    """Independent steps of a configuration model with heterogeneous activity."""
    pairs = list(itertools.combinations(range(n), 2))
    a = rng.beta(1, 3, n) + 0.05
    odds = rng.uniform(0.3, 1.7, n_steps)[:, None] * [a[i] * a[j] for i, j in pairs]
    odds *= mean_degree * n * n_steps / 2 / odds.sum()
    P = odds / (1 + odds)
    return rng.random(P.shape) < P, pairs


# ---------------------------------------------------------------------------
# Exactness
# ---------------------------------------------------------------------------


def test_runs_pvalue_matches_enumeration():
    for total in range(1, 10):
        for n in range(1, total + 1):
            orders = [set(s) for s in itertools.combinations(range(total), n)]
            n_runs = [sum(k - 1 not in s for k in s) for s in orders]
            for r in set(n_runs):
                exact = sum(x <= r for x in n_runs) / len(orders)
                assert runs_pvalue(r, n, total) == pytest.approx(exact, rel=1e-12)


def test_persistence_pvalue_uses_the_eligible_steps_of_each_edge():
    # (a, b) is seen in steps 0-3 of 8.  c is absent in steps 2-3, so (b, c) is
    # seen in 3 of its 6 eligible steps, in one run once the gap is skipped.
    seen_ab, seen_bc = {0, 1, 2, 3}, {1, 4, 5}
    S = []
    for t in range(8):
        G = nx.Graph()
        G.add_nodes_from("ab" if t in (2, 3) else "abc")
        G.add_edges_from([("a", "b")] * (t in seen_ab) + [("b", "c")] * (t in seen_bc))
        S.append(G)
    S[7].add_edge("a", "z")  # one eligible step
    S[7].add_edge("z", "z")
    for use_numpy in (True, False):
        with pytest.MonkeyPatch.context() as mp:
            if not use_numpy:
                mp.setattr(temporal, "_numpy", lambda: None)
            H = nb.persistence(S, null="permutation")
        assert H["a"]["b"]["persistence_pvalue"] == 5 / math.comb(8, 4)
        assert H["b"]["c"]["persistence_pvalue"] == 4 / math.comb(6, 3)
        assert H["a"]["z"]["persistence_pvalue"] == 1.0
        assert H["z"]["z"]["persistence_pvalue"] == 1.0


def test_edges_observed_in_every_step_carry_no_order():
    S = [nx.path_graph(4) for _ in range(6)]
    P = nb.persistence(S, null="permutation")
    assert {d["persistence_pvalue"] for *_, d in P.edges(data=True)} == {1.0}


def test_configuration_probabilities_reproduce_the_degrees():
    np = pytest.importorskip("numpy")
    from nx_backbone._temporal_null import configuration_probabilities

    rng = np.random.default_rng(0)
    graphs = [
        nx.to_numpy_array(G) for G in nx.graph_atlas_g()[1:] if G.number_of_nodes() <= 5
    ]
    for _ in range(100):
        n = int(rng.integers(2, 12))
        A = (rng.random((n, n)) < rng.random() ** 2).astype(float)
        np.fill_diagonal(A, 0)
        graphs.append(A)
    for A in graphs:
        k_out, k_in = A.sum(axis=1).astype(int), A.sum(axis=0).astype(int)
        Q, c = configuration_probabilities(k_out, k_in)
        P = Q[np.ix_(c, c)]
        np.fill_diagonal(P, 0)
        assert np.abs(P.sum(axis=1) - k_out).max() < 1e-8
        assert np.abs(P.sum(axis=0) - k_in).max() < 1e-8


def test_configuration_probabilities_match_the_uniform_graph_when_regular():
    # Among the graphs with the same degrees, m disjoint edges link two given
    # nodes with probability 1 / (2m - 1), as in the maximum-entropy model.
    np = pytest.importorskip("numpy")
    from nx_backbone._temporal_null import configuration_probabilities

    for m in (1, 2, 5, 40):
        k = np.ones(2 * m, dtype=int)
        Q, _ = configuration_probabilities(k, k)
        assert Q[0, 0] == pytest.approx(1 / (2 * m - 1))


def test_obs_pvalue_matches_enumeration():
    np = pytest.importorskip("numpy")
    from nx_backbone.bipartite import _bicm_fit

    rng = np.random.default_rng(3)
    for cls in (nx.Graph, nx.DiGraph):
        S = []
        for t in range(7):
            G = cls()
            G.add_nodes_from(range(4 if t in (2, 5) else 8))  # nodes that come and go
            for i, j in itertools.permutations(list(G), 2):
                if rng.random() < 0.15:
                    G.add_edge(i, j, weight=1.0)
            G.add_edge(0, 1, weight=1.0)
            S.append(G)
        S[1].add_edge(3, 3, weight=1.0)
        S[4].add_edge(3, 3, weight=1.0)
        S[0].add_edge(0, 2, weight=0.5)  # not observed: at most min_weight
        S[0].remove_edges_from([(2, 0)] if cls is nx.DiGraph else [])
        H = nb.observation_fraction(
            S, weight="weight", min_weight=0.5, null="configuration"
        )
        # The configuration model, fitted by the bipartite solver instead.
        prob = []
        for G in S:
            A = nx.to_numpy_array(G, nodelist=[v for v in range(8) if v in G])
            A = np.pad(A, (0, 8 - len(A))) > 0.5
            np.fill_diagonal(A, False)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                prob.append(_bicm_fit(A, prohibited=np.eye(8, dtype=bool), tol=1e-10))
        for u, v, d in H.edges(data=True):
            if u == v:
                assert d["n_obs"] == 2 and d["obs_pvalue"] == 1.0
                continue
            pmf = np.zeros(len(S) + 1)
            for outcome in itertools.product((0, 1), repeat=len(S)):
                pmf[sum(outcome)] += math.prod(
                    P[u, v] if x else 1 - P[u, v] for x, P in zip(outcome, prob)
                )
            exact = pmf[d["n_obs"] :].sum() / pmf[1:].sum()
            assert d["obs_pvalue"] == pytest.approx(exact, rel=1e-4), (u, v)


def test_isolated_nodes_do_not_change_obs_pvalue():
    np = pytest.importorskip("numpy")
    X, pairs = _noise(np.random.default_rng(0), 15, 12, 1.0)
    S = _snapshots(X, pairs, 15)
    bare = [nx.Graph(G.edges) for G in S]
    E = nx.MultiGraph((u, v, {"time": t}) for t, G in enumerate(S) for u, v in G.edges)
    full = nb.observation_fraction(S, null="configuration")
    for other in (bare, E):
        H = nb.observation_fraction(other, null="configuration")
        for u, v, d in full.edges(data=True):
            assert H[u][v]["obs_pvalue"] == pytest.approx(d["obs_pvalue"])


# ---------------------------------------------------------------------------
# Validity and power
# ---------------------------------------------------------------------------


def test_runs_test_is_uniform_when_randomized():
    # P(R < r) + U P(R = r) is exactly uniform if the null law is right.
    np = pytest.importorskip("numpy")
    stats = pytest.importorskip("scipy.stats")
    rng = np.random.default_rng(1)
    p = []
    for _ in range(4000):
        total = int(rng.integers(4, 40))
        x = rng.random(total) < rng.uniform(0.1, 0.9)
        n = int(x.sum())
        if not n:
            continue
        r = int(x[0]) + int((x[1:] & ~x[:-1]).sum())
        below = runs_pvalue(r - 1, n, total) if r > 1 else 0.0
        p.append(below + rng.random() * (runs_pvalue(r, n, total) - below))
    assert stats.kstest(p, "uniform").pvalue > 0.01


def test_both_tests_hold_their_size_with_fitted_parameters():
    # The degrees that fix the null are those of the data being tested.
    np = pytest.importorskip("numpy")
    rng = np.random.default_rng(2)
    for n_steps, mean_degree in ((10, 1.0), (60, 1.0), (60, 4.0)):
        p_obs, p_runs = [], []
        for _ in range(8):
            X, pairs = _noise(rng, 30, n_steps, mean_degree)
            S = _snapshots(X, pairs, 30)
            H = nb.observation_fraction(S, null="configuration")
            p_obs += [d["obs_pvalue"] for *_, d in H.edges(data=True)]
            P = nb.persistence(S, null="permutation")
            p_runs += [d["persistence_pvalue"] for *_, d in P.edges(data=True)]
        for p in (np.array(p_obs), np.array(p_runs)):
            for alpha in (0.05, 0.01):
                se = math.sqrt(alpha * (1 - alpha) / len(p))
                assert np.mean(p <= alpha) < alpha + 3 * se
        if (n_steps, mean_degree) == (60, 4.0):  # enough counts not to be empty
            assert np.mean(np.array(p_obs) <= 0.05) > 0.02


def test_correction_over_observed_edges_holds_on_sparse_noise():
    # Only observed edges are listed, so the test is conditional on being
    # observed.  The plain tail P(X >= x) is not valid on that list: an edge
    # seen once out of an expected 0.01 has p = 0.01, and Benjamini-Hochberg
    # over the listed edges then keeps nearly all of them.
    np = pytest.importorskip("numpy")
    from nx_backbone._temporal_null import configuration_probabilities

    n = 1000
    rng = np.random.default_rng(4)
    S = [nx.gnm_random_graph(n, 250, seed=int(rng.integers(2**31))) for _ in range(10)]
    H = nb.observation_fraction(S, null="configuration")
    assert H.number_of_edges() > 2400
    assert nb.threshold_filter(H, "obs_pvalue", 0.05, mtc="bh").number_of_edges() == 0
    never = np.ones((n, n))
    for G in S:
        k = np.array([G.degree(v) for v in range(n)])
        Q, c = configuration_probabilities(k, k)
        never *= 1 - Q[np.ix_(c, c)]
    for u, v, d in H.edges(data=True):
        d["plain"] = float(d["obs_pvalue"] * (1 - never[u, v]))
    B = nb.threshold_filter(H, "plain", 0.05, mtc="bh")
    assert B.number_of_edges() > 0.9 * H.number_of_edges()


def test_planted_edges_are_found():
    np = pytest.importorskip("numpy")
    rng = np.random.default_rng(5)
    X, pairs = _noise(rng, 40, 50, 2.0)
    frequent, steady = {(0, 1), (2, 3), (4, 5)}, {(6, 7), (8, 9)}
    for j, e in enumerate(pairs):
        if e in frequent:
            X[:, j] = rng.random(50) < 0.4
        elif e in steady:
            X[:, j] = False
            X[20:32, j] = True
    S = _snapshots(X, pairs, 40)
    H = nb.observation_fraction(S, null="configuration")
    B = nb.threshold_filter(H, "obs_pvalue", 0.05, mtc="bh")
    kept = {tuple(sorted(e)) for e in B.edges}
    assert frequent | steady <= kept and len(kept) <= 7
    P = nb.persistence(S, null="permutation")
    B = nb.threshold_filter(P, "persistence_pvalue", 0.05, mtc="bh")
    assert {tuple(sorted(e)) for e in B.edges} == steady


# ---------------------------------------------------------------------------
# Interface
# ---------------------------------------------------------------------------


def test_null_only_adds_the_pvalue():
    pytest.importorskip("numpy")
    S = [nx.gnp_random_graph(10, 0.3, seed=t) for t in range(5)]
    for func, null, key in (
        (nb.observation_fraction, "configuration", "obs_pvalue"),
        (nb.persistence, "permutation", "persistence_pvalue"),
    ):
        plain, tested = func(S), func(S, null=null)
        assert "null" not in plain.graph["temporal"]["parameters"]
        assert tested.graph["temporal"]["parameters"]["null"] == null
        for u, v, d in tested.edges(data=True):
            p = d.pop(key)
            assert 0 < p <= 1 and key not in plain[u][v]
            assert repr(d) == repr(plain[u][v])
        with pytest.raises(ValueError, match="null must be"):
            func(S, null="poisson")
    with pytest.raises(ValueError, match="ineligible='skip'"):
        nb.persistence(S, null="permutation", ineligible="break")
    # Nothing observed: an empty union, not an error.
    H = nb.observation_fraction([nx.empty_graph(3)] * 2, null="configuration")
    assert H.number_of_edges() == 0


def test_describe_backbone_reports_the_null():
    pytest.importorskip("numpy")
    S = [nx.gnp_random_graph(10, 0.3, seed=t) for t in range(5)]
    H = nb.observation_fraction(S, null="configuration")
    B = nb.threshold_filter(H, "obs_pvalue", 0.05, mtc="bh")
    text = nb.describe_backbone(
        "observation_fraction", alpha=0.05, mtc="bh", original=H, backbone=B
    )
    assert "binary configuration model" in text
    assert "Squartini & Garlaschelli, 2011; Nadini et al., 2020" in text
    assert "p-value was below alpha = 0.05 after a Benjamini-Hochberg" in text
    text = nb.describe_backbone("persistence", alpha=0.05, null="permutation")
    assert "exact one-sided runs test" in text and "Other parameters" not in text
    assert "configuration" not in nb.describe_backbone("observation_fraction")
    with pytest.raises(ValueError, match=r"does with null="):
        nb.describe_backbone("persistence", alpha=0.05)
    with pytest.raises(ValueError, match="null must be one of"):
        nb.describe_backbone("persistence", null="configuration")


def test_persistence_null_needs_only_networkx():
    _run(
        """
        import networkx as nx
        import nx_backbone as nb
        S = [nx.Graph([(0, 1)]) for _ in range(6)]
        for G in S[3:]:
            G.remove_edge(0, 1)
        assert nb.persistence(S, null="permutation")[0][1]["persistence_pvalue"] == 0.2
        try:
            nb.observation_fraction(S, null="configuration")
        except ImportError as err:
            assert "numpy" in str(err)
        else:
            raise AssertionError("expected ImportError")
        """
    )
