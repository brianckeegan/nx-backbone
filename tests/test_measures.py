"""Tests for nx_backbone.measures."""

import itertools
import math

import networkx as nx
import numpy as np
import pytest
from scipy import stats

import nx_backbone as nb
from nx_backbone import (
    compare_backbones,
    disparity_filter,
    edge_fraction,
    ks_degree,
    ks_weight,
    node_fraction,
    reachability,
    threshold_filter,
    weight_fraction,
)


def test_fraction_measures(weighted_triangle):
    G = nx.path_graph(4)
    assert node_fraction(G, G) == 1.0
    assert node_fraction(G, nx.path_graph(3)) == 0.75
    G = nx.complete_graph(4)  # 6 edges
    assert edge_fraction(G, G) == 1.0
    assert edge_fraction(G, nx.path_graph(4)) == 0.5  # 3 edges
    H = nx.Graph()
    H.add_weighted_edges_from([(0, 1, 3.0)])
    assert weight_fraction(weighted_triangle, H) == 0.5
    # Empty graphs.
    E = nx.Graph()
    assert edge_fraction(E, E) == 0.0
    assert node_fraction(E, E) == 0.0
    assert weight_fraction(E, E) == 0.0


def test_ks_identical_graphs_is_zero(weighted_triangle):
    assert ks_degree(nx.complete_graph(5), nx.complete_graph(5)) == 0.0
    assert ks_weight(weighted_triangle, weighted_triangle) == 0.0


def test_reachability():
    assert reachability(nx.path_graph(4)) == 1.0
    assert reachability(nx.empty_graph(3)) == 0.0
    assert reachability(nx.empty_graph(1)) == 1.0
    # Directed: a path, a cycle, and two cycles joined by one edge, where
    # SCC {0,1} -> SCC {2,3} gives 2*1 + 2*1 within, 2*2 across = 8 of 12.
    assert reachability(nx.DiGraph([(0, 1), (1, 2)])) == pytest.approx(0.5)
    assert reachability(nx.cycle_graph(4, create_using=nx.DiGraph)) == 1.0
    G = nx.DiGraph([(0, 1), (1, 0), (2, 3), (3, 2), (1, 2)])
    assert reachability(G) == pytest.approx(8 / 12)


class TestCompareBackbones:
    def test_returns_named_measures(self):
        G = nx.complete_graph(5)
        results = compare_backbones(G, {"path": nx.path_graph(5)}, [edge_fraction])
        assert results == {"path": {"edge_fraction": 0.4}}

    def test_measures_may_be_a_generator(self):
        G = nx.complete_graph(5)
        backbones = {"path": nx.path_graph(5), "all": G}
        results = compare_backbones(G, backbones, (m for m in [edge_fraction]))
        assert results == {
            "path": {"edge_fraction": 0.4},
            "all": {"edge_fraction": 1.0},
        }

    def test_forwards_weight(self):
        pytest.importorskip("scipy")
        G = nx.Graph()
        G.add_edge(0, 1, w=1)
        G.add_edge(1, 2, w=5)
        H = nx.Graph()
        H.add_edge(1, 2, w=5)
        out = compare_backbones(G, {"h": H}, measures=[ks_weight], weight="w")
        assert out["h"]["ks_weight"] == pytest.approx(ks_weight(G, H, weight="w"))

    def test_default_measures(self, les_miserables_weighted):
        bb = threshold_filter(
            disparity_filter(les_miserables_weighted), "disparity_pvalue", 0.05
        )
        out = compare_backbones(les_miserables_weighted, {"d": bb})
        assert set(out["d"]) == {"node_fraction", "edge_fraction", "weight_fraction"}

    def test_accepts_lambdas(self, les_miserables_weighted):
        out = compare_backbones(
            les_miserables_weighted,
            {"same": les_miserables_weighted},
            measures=[lambda G, H: 1.0],
        )
        assert list(out["same"].values()) == [1.0]


def test_weight_fraction_small_numpy_weights(request):
    # #153: uint8 sums wrapped around at 256, for fractions above 1.
    if request.config.nx_test_backend:
        pytest.skip("the backend test harness rejects NumPy scalar attributes")
    np = pytest.importorskip("numpy")
    G = nx.star_graph(4)
    nx.set_edge_attributes(G, np.uint8(100), "weight")
    B = G.edge_subgraph([(0, 1), (0, 2)]).copy()
    assert nb.weight_fraction(G, B) == 0.5
    assert nb.compare_backbones(G, {"b": B})["b"]["edge_fraction"] == 0.5


# ---------------------------------------------------------------------------
# qap_test
# ---------------------------------------------------------------------------


def _random_network(rng, n, m, directed=False, hubs=False):
    """Poisson weights with *m* expected edges, and heavy-tailed activities."""
    activity = (1 - rng.random(n)) ** (-1 / 1.2) if hubs else np.ones(n)
    activity = np.minimum(activity, activity.sum() / 5)
    rate = np.outer(activity, activity)
    np.fill_diagonal(rate, 0)
    if not directed:
        rate = np.triu(rate)
    G = nx.DiGraph() if directed else nx.Graph()
    G.add_nodes_from(range(n))
    W = rng.poisson(rate * m / rate.sum())
    G.add_weighted_edges_from((int(i), int(j), int(W[i, j])) for i, j in np.argwhere(W))
    return G


def _enumerate_qap(G, H, weight, correlate):
    """Observed and all n! correlations, from dense matrices and scipy."""
    nodes = list(G)
    A, B = (
        nx.to_numpy_array(X, nodelist=nodes, weight=weight, dtype=float) for X in (G, H)
    )
    if weight is None:
        A, B = (A != 0).astype(float), (B != 0).astype(float)
    off = ~np.eye(len(nodes), dtype=bool)
    if not G.is_directed():
        off = np.triu(off)
    every = [
        correlate(A[np.ix_(p, p)][off], B[off])[0]
        for p in itertools.permutations(range(len(nodes)))
    ]
    return every[0], np.array(every)


def test_qap_matches_full_enumeration():
    rng = np.random.default_rng(1)
    T = 3000
    for directed, weight, statistic in [
        (False, None, "pearson"),
        (False, "weight", "pearson"),
        (False, "weight", "spearman"),
        (True, "weight", "pearson"),
        (True, "weight", "spearman"),
    ]:
        case = (directed, weight, statistic)
        G = _random_network(rng, 5, 12, directed)
        H = _random_network(rng, 5, 7, directed)
        observed, every = _enumerate_qap(G, H, weight, getattr(stats, f"{statistic}r"))
        exact = {
            "greater": np.mean(every >= observed - 1e-9),
            "less": np.mean(every <= observed + 1e-9),
            "two-sided": np.mean(np.abs(every) >= abs(observed) - 1e-9),
        }
        for alternative, p in exact.items():
            result = nb.qap_test(
                G, H, weight, statistic, alternative, n_permutations=T, seed=2
            )
            assert result.statistic == pytest.approx(observed), case
            se = math.sqrt(p * (1 - p) / T)
            assert abs(result.pvalue - p) < 4 * se + 2 / T, (case, alternative)
        # Only values of the enumeration occur, and all of them do.
        null = np.unique(result.null_distribution.round(9))
        np.testing.assert_allclose(null, np.unique(every.round(9)), atol=2e-9)


def test_qap_holds_its_level_with_hubs_where_the_naive_test_fails():
    rng = np.random.default_rng(3)
    pairs = np.triu_indices(40, 1)
    qap, naive = [], []
    for _ in range(400):
        G, H = (_random_network(rng, 40, 120, hubs=True) for _ in range(2))
        qap.append(nb.qap_test(G, H, n_permutations=99, seed=rng).pvalue)
        a, b = (nx.to_numpy_array(X, weight=None)[pairs] for X in (G, H))
        naive.append(stats.pearsonr(a, b).pvalue)
    # 0.05 plus three standard errors of 400 draws is 0.083.
    assert np.mean(np.array(qap) <= 0.05) < 0.083
    assert np.mean(np.array(naive) <= 0.05) > 0.1


def test_qap_finds_an_association_but_also_one_made_by_the_source():
    rng = np.random.default_rng(4)
    G = _random_network(rng, 40, 200)
    noise = _random_network(rng, 40, 60)
    H = nx.compose(noise, G.edge_subgraph(list(G.edges)[::3]))
    assert nb.qap_test(G, H, seed=0).pvalue == 0.001
    assert nb.qap_test(G, H, alternative="less", seed=0).pvalue == 1.0
    # Two random halves of a graph of pure noise: the misuse the docs warn of.
    halves = [nx.Graph(e for e in G.edges if rng.random() < 0.5) for _ in range(2)]
    for half in halves:
        half.add_nodes_from(G)
    assert nb.qap_test(*halves, seed=0).pvalue == 0.001


def test_qap_ignores_labels_order_scale_and_self_loops():
    rng = np.random.default_rng(5)
    for directed in (False, True):
        G = _random_network(rng, 12, 30, directed)
        H = _random_network(rng, 12, 20, directed)
        expected = nb.qap_test(G, H, "weight", seed=0)
        labels = {v: (str(v) if v % 2 else v) for v in G}
        G2, H2 = nx.relabel_nodes(G, labels), nx.relabel_nodes(H, labels)
        shuffled = H2.__class__()
        shuffled.add_nodes_from(reversed(list(H2)))
        shuffled.add_edges_from(
            (u, v, d) for u, v, d in reversed(list(H2.edges(data=True)))
        )
        for _, _, d in shuffled.edges(data=True):
            d["weight"] *= 1000
        shuffled.add_edge(3 if 3 in H2 else "3", "3", weight=50)
        result = nb.qap_test(G2, shuffled, "weight", seed=0)
        assert result.statistic == pytest.approx(expected.statistic)
        assert result.pvalue == expected.pvalue
        np.testing.assert_allclose(
            result.null_distribution, expected.null_distribution, atol=1e-12
        )


def test_qap_handles_negative_zero_and_complete_weights():
    rng = np.random.default_rng(6)
    G = nx.complete_graph(6)
    H = nx.gnp_random_graph(6, 0.6, seed=1)
    for X in (G, H):
        for _, _, d in X.edges(data=True):
            d["weight"] = int(rng.integers(-2, 3))
    for statistic in ("pearson", "spearman"):
        A, B = (nx.to_numpy_array(X)[np.triu_indices(6, 1)] for X in (G, H))
        observed = getattr(stats, f"{statistic}r")(A, B)[0]
        result = nb.qap_test(G, H, "weight", statistic, n_permutations=1)
        assert result.statistic == pytest.approx(observed), statistic


def test_qap_rejects_bad_input():
    G = nx.path_graph(5)
    H = nx.star_graph(4)
    with pytest.raises(nx.NetworkXError, match=r"H\.add_nodes_from\(G\)"):
        nb.qap_test(G, nx.path_graph(4))
    with pytest.raises(nx.NetworkXError, match=r"H\.subgraph\(G\)"):
        nb.qap_test(nx.path_graph(4), G)
    with pytest.raises(nx.NetworkXError, match="both directed"):
        nb.qap_test(G, H.to_directed())
    with pytest.raises(nx.NetworkXError, match="has no 'weight'"):
        nb.qap_test(G, H, weight="weight")
    with pytest.raises(nx.NetworkXNotImplemented):
        nb.qap_test(G, nx.MultiGraph(H))
    for constant in (nx.empty_graph(5), nx.complete_graph(5)):
        with pytest.raises(nx.NetworkXError, match="same value"):
            nb.qap_test(G, constant)
    with pytest.raises(nx.NetworkXError, match="same value"):
        nb.qap_test(nx.Graph(), nx.Graph())
    for bad in ({"statistic": "x"}, {"alternative": "x"}, {"n_permutations": 0}):
        with pytest.raises(ValueError, match=next(iter(bad))):
            nb.qap_test(G, H, **bad)
