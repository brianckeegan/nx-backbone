"""Tests for nx_backbone.measures."""

import itertools
import math
import random
from functools import partial

import networkx as nx
import numpy as np
import pytest
from scipy import stats

import nx_backbone as nb
from nx_backbone import (
    check_null,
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


def test_fractions_count_only_what_both_graphs_have():
    G = nx.Graph([(0, 1, {"weight": 10})])
    H = nx.Graph([(0, 1, {"weight": 10}), (0, 2, {"weight": 5}), (3, 4, {"weight": 1})])
    assert nb.node_fraction(G, H) == 1.0
    assert nb.edge_fraction(G, H) == 1.0
    assert nb.weight_fraction(G, H) == 1.0
    assert nb.weight_fraction(G, H, weight=None) == 1.0
    M = nx.MultiGraph([(0, 1), (0, 1), (1, 2)])
    kept = nx.MultiGraph([(0, 1), (0, 1), (0, 1)])
    assert nb.edge_fraction(M, kept) == pytest.approx(2 / 3)
    assert nb.edge_fraction(M, nx.Graph([(0, 1), (0, 2)])) == pytest.approx(1 / 3)

    parallel = nx.MultiGraph([(0, 1), (0, 1), (0, 1)])
    assert nb.edge_fraction(nx.path_graph(3), parallel) == 0.5  # it was 1.5


def test_directed_and_undirected_graphs_are_not_compared():
    """The fraction was 2.0 for all edges in both directions."""
    G = nx.cycle_graph(4)
    pairs = [(G, G.to_directed()), (G.to_directed(), G)]
    for original, backbone in pairs:
        for compare in (nb.edge_fraction, nb.weight_fraction, nb.graph_difference):
            with pytest.raises(nx.NetworkXError, match="cannot be matched"):
                compare(original, backbone)
        with pytest.raises(nx.NetworkXError, match="cannot be matched"):
            nb.describe_backbone(
                "disparity_filter", original=original, backbone=backbone
            )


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
    G = nx.star_graph(4)
    nx.set_edge_attributes(G, np.uint8(100), "weight")
    B = G.edge_subgraph([(0, 1), (0, 2)]).copy()
    assert nb.weight_fraction(G, B) == 0.5
    assert nb.compare_backbones(G, {"b": B})["b"]["edge_fraction"] == 0.5


def my_filter(G):
    return G


class TestCheckNull:
    def test_statistics_match_networkx(self):
        rng = np.random.default_rng(0)
        failed = []
        for seed in range(6):
            G = nx.gnp_random_graph(
                25, 0.06 * (1 + seed % 3), seed=seed, directed=seed > 2
            )
            G.add_edge(3, 3)  # self-loops are ignored
            for *_, d in G.edges(data=True):
                d["w"] = int(rng.integers(1, 9))
            H = G.copy()
            H.remove_edge(3, 3)
            U = nx.Graph(H)
            steps = [
                d
                for _, reach in nx.all_pairs_shortest_path_length(H)
                for d in reach.values()
                if d
            ]
            shared = [len(list(nx.common_neighbors(U, u, v))) for u, v in U.edges()]
            expected = {
                "edges": H.number_of_edges(),
                "max_weight": max(w for *_, w in H.edges(data="w")),
                "max_degree": max(k for _, k in H.degree()),
                "max_strength": max(s for _, s in H.degree(weight="w")),
                "transitivity": nx.transitivity(U),
                "shared_partners": np.mean(shared),
                "mean_distance": np.mean(steps),
            }
            result = check_null(G, "gloss_filter", 3, weight="w", seed=0)
            got = {name: r["observed"] for name, r in result.items()}
            if got != pytest.approx(expected):
                failed.append((seed, got, expected))
        assert not failed

    def test_summary_of_the_simulated_values(self, les_miserables_weighted):
        out = check_null(
            les_miserables_weighted, "ecm_filter", 19, seed=3, return_simulations=True
        )
        for name, r in out.items():
            x, value = r["simulated"], r["observed"]
            assert len(x) == 19
            assert r["median"] == pytest.approx(np.median(x))
            assert r["low"] <= r["median"] <= r["high"]
            above = 1 + sum(v >= value for v in x)
            below = 1 + sum(v <= value for v in x)
            assert r["pvalue"] == min(1, 2 * min(above, below) / 20), name
            assert r["constrained"] == (name == "edges")

    def test_seed_and_input_order(self, les_miserables_weighted):
        G = les_miserables_weighted
        before = nx.to_dict_of_dicts(G.copy())
        flipped = nx.Graph()
        flipped.add_nodes_from(reversed(list(G.nodes(data=True))))
        flipped.add_edges_from(
            (v, u, d) for u, v, d in reversed(list(G.edges(data=True)))
        )
        for method in ("mlf", "hypergeometric_filter", "ecm_filter", "gloss_filter"):
            first = check_null(G, method, 5, ["edges", "max_strength"], seed=7)
            assert first == check_null(G, method, 5, ["edges", "max_strength"], seed=7)
            other = check_null(flipped, method, 5, ["edges", "max_strength"], seed=7)
            assert first == other, method
        assert nx.to_dict_of_dicts(G) == before

    def test_null_arguments(self):
        G = nx.karate_club_graph()
        club = G.nodes(data="club")

        def between(H):
            return sum(w for u, v, w in H.edges(data="weight") if club[u] != club[v])

        # Groups: the null keeps the weight between the factions.
        plain, grouped = (
            check_null(G, "hypergeometric_filter", 20, [between], seed=1, **kw)
            for kw in ({}, {"groups": "club"})
        )
        assert plain["between"]["low"] > plain["between"]["observed"]
        for end in ("low", "high"):
            assert grouped["between"][end] == grouped["between"]["observed"]
        # unit=: the same counts recorded in units of 0.5.
        half = G.copy()
        for *_, d in half.edges(data=True):
            d["weight"] /= 2
        for method in ("mlf", "ecm_filter"):
            a = check_null(G, method, 5, ["max_weight"], seed=1)["max_weight"]
            b = check_null(half, method, 5, ["max_weight"], seed=1, unit=0.5)
            assert b["max_weight"]["median"] == a["median"] / 2

    def test_custom_statistics_see_the_simulated_graphs(self):
        G = nx.karate_club_graph()
        seen = []

        def graph_check(H):
            seen.append(H)
            return math.nan if len(seen) == 3 else H.number_of_edges()

        r = check_null(G, n_simulations=4, statistics=[graph_check], seed=0)
        assert len(seen) == 5
        assert all(
            dict(H.nodes(data="club")) == dict(G.nodes(data="club")) for H in seen
        )
        # G has no self-loops, so the simulated graphs lose theirs.
        assert not any(nx.number_of_selfloops(H) for H in seen)
        assert 0 < r["graph_check"]["pvalue"] <= 1  # over the three that are defined
        undefined = check_null(G, statistics=[lambda H: math.nan], n_simulations=2)
        assert math.isnan(undefined["<lambda>"]["pvalue"])

    def test_directed_mixed_labels_and_disconnected(self):
        D = nx.DiGraph()
        D.add_weighted_edges_from([(1, "a", 3), ("a", (2, 3), 1), ("x", "y", 2)])
        D.add_node("alone")
        for method in ("mlf", "hypergeometric_filter", "ecm_filter", "gloss_filter"):
            r = check_null(D, method, 5, seed=0)
            assert r["edges"]["observed"] == 3
            assert r["mean_distance"]["observed"] == pytest.approx(5 / 4)

    def test_bipartite_graph_and_matrix(self):
        B = nx.davis_southern_women_graph()
        women = [v for v, side in B.nodes(data="bipartite") if side == 0]
        events = [v for v in B if v not in women]
        P = nb.simple_projection(B, women)
        r = check_null(B, "sdsm", 10, seed=1, agent_nodes=women)
        assert r["edges"]["observed"] == P.number_of_edges()
        M = nx.bipartite.biadjacency_matrix(B, women, events).toarray()
        frame = pytest.importorskip("pandas").DataFrame(M, women, events)
        assert r == check_null(frame, "sdsm", 10, seed=1)

    def test_errors(self):
        G = nx.karate_club_graph()
        for method in nb.measures._NO_NULL:
            with pytest.raises(ValueError, match="no null to simulate"):
                check_null(G, method)
        for kwargs, error, match in [
            ({"method": "metric_backbone"}, ValueError, "Choose one of"),
            ({"n_simulations": 0}, ValueError, "at least 1"),
            ({"statistics": ["edge"]}, ValueError, "Unknown statistic 'edge'"),
            ({"statistics": ["edges", "edges"]}, ValueError, "named 'edges'"),
            ({"signed": True}, TypeError, "'signed'.*depends on.*'unit'"),
            ({"weight": "missing"}, nx.NetworkXError, "missing"),
        ]:
            with pytest.raises(error, match=match):
                check_null(G, **kwargs)
        for empty in (nx.Graph(), nx.empty_graph(3), nx.Graph([(0, 0, {"weight": 1})])):
            with pytest.raises(nx.NetworkXError, match="no edges between"):
                check_null(empty)
        for bad, method in [
            (nx.MultiGraph(G), "mlf"),
            (nx.MultiGraph(G), "sdsm"),
            (nx.DiGraph(G), "sdsm"),
        ]:
            with pytest.raises(nx.NetworkXNotImplemented):
                check_null(bad, method)
        with pytest.raises(nx.NetworkXError, match="needs a graph"):
            check_null(np.eye(3), "mlf")

    def test_method_as_a_function(self):
        """The function, or a partial of it, means the same as its name (#202)."""
        G, B = nx.les_miserables_graph(), nx.davis_southern_women_graph()
        for method in nb.measures._null_models():
            func = getattr(nb, method)
            bipartite = method in ("sdsm", "fdsm", "fixedfill", "fixedrow", "fixedcol")
            kw = {"covariates": {}} if method == "covariate_filter" else {}
            net, args = B if bipartite else G, (3, ["edges"], "weight", 1)
            expected = check_null(net, method, *args, **kw)
            assert check_null(net, func, *args, **kw) == expected, method
            assert check_null(net, partial(func, **kw), *args) == expected, method
        for method in nb.measures._NO_NULL:
            with pytest.raises(ValueError, match="no null to simulate"):
                check_null(G, getattr(nb, method))
        with pytest.raises(ValueError, match="method 'my_filter'"):
            check_null(G, my_filter)

    def test_unit_edges_without_self_pairs(self):
        # Exact pair probabilities x_i y_j / sum, for few and for many draws,
        # and with one node that would take most self-pairs.
        from nx_backbone.statistical import _draw_unit_edges

        x, y = np.array([50.0, 1.0, 2.0, 0.0]), np.array([80.0, 3.0, 0.0, 1.0])
        p = np.outer(x, y) * (1 - np.eye(4))
        p /= p.sum()
        rng = np.random.default_rng(0)
        few = np.zeros((4, 4))
        for _ in range(4000):
            i, j, c = _draw_unit_edges(rng, 10, x, y, same=True)
            few[i, j] += c
        many = np.zeros((4, 4))
        i, j, c = _draw_unit_edges(rng, 40000, x, y, same=True)
        many[i, j] = c
        for counts in (few, many):
            assert counts.sum() == 40000
            se = np.sqrt(p * (1 - p) / 40000)
            assert (np.abs(counts / 40000 - p) <= 4.5 * se).all()


def test_check_null_tells_bursty_weights_from_poisson():
    # The simulations quoted in the docstring: nothing to find in either, but
    # the marginal likelihood filter's p-values are too small for one.
    rng = np.random.default_rng(0)
    n = 100
    i, j = np.triu_indices(n, 1)
    quoted = {"poisson": (0.02, 1.0, 1.2), "negative binomial": (0.08, 0.72, 2.7)}
    for kind, expected in quoted.items():
        rows = []
        for _ in range(4):
            theta = rng.lognormal(0.0, 0.7, n)
            mean = theta[i] * theta[j]
            mean *= 5000 / mean.sum()
            if kind != "poisson":
                mean = mean * rng.gamma(0.5, 2.0, len(mean))
            w = rng.poisson(mean)
            G = nx.empty_graph(n)
            G.add_weighted_edges_from(
                (int(a), int(b), int(c)) for a, b, c in zip(i, j, w, strict=True) if c
            )
            scored = nb.marginal_likelihood_filter(G)
            r = check_null(G, "mlf", 10, ["edges", "max_weight"], seed=rng)
            rows.append(
                [
                    sum(p <= 0.05 for *_, p in scored.edges(data="ml_pvalue")) / len(i),
                    *(r[s]["observed"] / r[s]["median"] for s in r),
                ]
            )
        got = np.mean(rows, axis=0)
        assert got[0] == pytest.approx(expected[0], abs=0.01), kind
        assert got[1] == pytest.approx(expected[1], abs=0.02), kind
        assert got[2] == pytest.approx(expected[2], abs=0.5), kind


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


def test_qap_with_weights_near_the_largest_float():
    G, H = nx.gnm_random_graph(9, 20, seed=1), nx.gnm_random_graph(9, 20, seed=2)
    huge = []
    for i, X in enumerate((G, H)):
        rng = random.Random(i)
        for *_, d in X.edges(data=True):
            d["weight"] = rng.uniform(1, 1.9)
        huge.append(X.copy())
        for *_, d in huge[-1].edges(data=True):
            d["weight"] *= 2.0**1023
    options = {"weight": "weight", "n_permutations": 20, "seed": 3}
    expected, result = nb.qap_test(G, H, **options), nb.qap_test(*huge, **options)
    assert result[:2] == expected[:2]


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


# ---------------------------------------------------------------------------
# bootstrap_support
# ---------------------------------------------------------------------------


def _support(G, method, **kwargs):
    H = nb.bootstrap_support(G, method, **kwargs)
    return {frozenset(e[:2]): e[2] for e in H.edges(data="bootstrap_support")}


def test_bootstrap_support_matches_exact_enumeration():
    # The exact probability that each edge of a small graph is kept, summed
    # over every vector of counts up to 10 (P(X > 10) = 3e-4 for a mean of 3).
    counts = {(0, 1): 1, (1, 2): 2, (0, 2): 3}
    G = nx.Graph()
    G.add_weighted_edges_from((u, v, w) for (u, v), w in counts.items())
    cases = [
        ("maximum_spanning_tree_backbone", "mst_keep", {}),
        ("metric_backbone", "metric_keep", {}),
        ("global_threshold_filter", "global_threshold_keep", {}),
        ("disparity_filter", "disparity_pvalue", {"threshold": 0.3}),
    ]
    r = 1500
    for name, key, cut in cases:
        method = getattr(nb, name)
        if name == "global_threshold_filter":  # its threshold is not the cut
            method = partial(method, threshold=3)
        exact = dict.fromkeys(counts, 0.0)
        for draw in itertools.product(range(11), repeat=3):
            p = math.prod(
                stats.poisson.pmf(k, w) for k, w in zip(draw, counts.values())
            )
            R = nx.Graph()
            R.add_nodes_from(G)
            R.add_weighted_edges_from((*e, k) for e, k in zip(counts, draw) if k)
            if p < 1e-8 or not R.number_of_edges():
                continue
            H = method(R)
            for (u, v), k in zip(counts, draw):
                if k and (H[u][v][key] < 0.3 if cut else H[u][v][key]):
                    exact[u, v] += p
        got = _support(G, method, n_resamples=r, seed=7, **cut)
        for e, p in exact.items():
            error = 4 * math.sqrt(p * (1 - p) / r) + 1e-3
            assert got[frozenset(e)] == pytest.approx(p, abs=error), (name, e)
    # A cut at 3 has a closed form: the Poisson tail.
    for e, w in counts.items():
        got = _support(G, partial(nb.global_threshold_filter, threshold=3), seed=1)
        assert got[frozenset(e)] == pytest.approx(stats.poisson.sf(2, w), abs=0.15)


def test_bootstrap_support_returns_the_scored_graph(les_miserables_weighted):
    G = les_miserables_weighted
    G.graph["name"] = "lm"
    G.nodes["Valjean"]["group"] = 1
    scored = nb.disparity_filter(G)
    H = nb.bootstrap_support(G, "disparity", n_resamples=20, seed=0)
    support = nx.get_edge_attributes(H, "bootstrap_support")
    assert len(support) == G.number_of_edges()
    for _, _, d in H.edges(data=True):
        del d["bootstrap_support"]
    assert nx.utils.graphs_equal(H, scored)
    assert set(support.values()) <= {k / 20 for k in range(21)}


def test_bootstrap_support_goes_to_0_or_1_with_large_counts():
    # The relative noise of a count w is 1 / sqrt(w), so with a factor of 1e8
    # only edges on the edge of the cut can change; distinct weights have none.
    G = nx.gnp_random_graph(20, 0.4, seed=2)
    rng = random.Random(0)
    for u, v in G.edges():
        G[u][v]["weight"] = round(1e8 * rng.uniform(1, 10))
    for method, key in (
        (nb.maximum_spanning_tree_backbone, "mst_keep"),
        (partial(nb.strongest_n_ties, n=2), "strongest_n_ties_keep"),
    ):
        kept = method(G).edges(data=key)
        assert _support(G, method, n_resamples=10, seed=0) == {
            frozenset((u, v)): float(k) for u, v, k in kept
        }


def test_bootstrap_support_names_the_unit_for_huge_counts():
    G = nx.Graph([("a", "b", {"weight": 1e30}), ("b", "c", {"weight": 1e29})])
    with pytest.raises(ValueError, match="larger unit="):
        nb.bootstrap_support(G, "disparity", seed=1)
    nb.bootstrap_support(G, "disparity", unit=1e28, n_resamples=5, seed=1)


def test_bootstrap_support_order_seed_and_direction(les_miserables_weighted):
    G = les_miserables_weighted
    R = nx.Graph()
    R.add_nodes_from(reversed(list(G)))
    R.add_edges_from((v, u, d) for u, v, d in reversed(list(G.edges(data=True))))
    kwargs = {"n_resamples": 15}
    base = _support(G, "noise_corrected_filter", seed=5, **kwargs)
    assert _support(R, "noise_corrected_filter", seed=5, **kwargs) == base
    assert _support(G, "noise_corrected_filter", seed=6, **kwargs) != base
    rng = np.random.default_rng(5)  # a generator starts at the same state
    assert _support(G, "noise_corrected_filter", seed=rng, **kwargs) == base

    # The two directions of a pair are drawn and counted separately.
    D = nx.DiGraph()
    D.add_weighted_edges_from([(0, 1, 40), (1, 0, 1), (1, 2, 40), (2, 0, 40)])
    H = nb.bootstrap_support(
        D, partial(nb.global_threshold_filter, threshold=10), seed=0
    )
    assert [d["bootstrap_support"] for *_, d in sorted(H.edges(data=True))] == [
        1.0,
        0.0,
        1.0,
        1.0,
    ]


def test_bootstrap_support_unit_and_weight_name(les_miserables_weighted):
    # Weights of 10 per event with unit=10 are the same data; the unit reaches
    # the method, whose p-values depend on it.
    G = les_miserables_weighted
    T = nx.Graph()
    T.add_edges_from((u, v, {"w": 10 * d["weight"]}) for u, v, d in G.edges(data=True))
    kwargs = {"n_resamples": 10, "seed": 3}
    for method in ("noise_corrected_filter", "disparity_filter"):
        assert _support(T, method, unit=10, weight="w", **kwargs) == _support(
            G, method, **kwargs
        )
    bound = partial(nb.noise_corrected_filter, weight="w", unit=10)
    assert _support(T, bound, unit=10, **kwargs) == _support(
        G, "noise_corrected_filter", **kwargs
    )
    # Counts in other units are noisier: the variance is unit * weight.
    G = nx.Graph()
    G.add_edge(0, 1, weight=100)
    cut = partial(nb.global_threshold_filter, threshold=95)
    fine = _support(G, cut, n_resamples=2000, seed=0)[frozenset((0, 1))]
    coarse = _support(G, cut, n_resamples=2000, seed=0, unit=20)[frozenset((0, 1))]
    assert fine == pytest.approx(stats.poisson.sf(94, 100), abs=0.04)
    assert coarse == pytest.approx(stats.poisson.sf(4, 5), abs=0.04)


def test_bootstrap_support_zero_weights_and_empty_redraws():
    G = nx.Graph()
    G.add_weighted_edges_from([(0, 1, 0), (1, 2, 1)])
    cut = partial(nb.global_threshold_filter, threshold=0)
    got = _support(G, cut, n_resamples=2000, seed=0)
    assert got[frozenset((0, 1))] == 0  # a count of 0 is redrawn as 0
    assert got[frozenset((1, 2))] == pytest.approx(1 - math.exp(-1), abs=0.04)
    H = nb.bootstrap_support(nx.empty_graph(3), "disparity_filter")
    assert list(H) == [0, 1, 2] and H.number_of_edges() == 0


def test_bootstrap_support_rejects_bad_input():
    G = nx.Graph()
    G.add_weighted_edges_from([(0, 1, 3), (1, 2, 2)])
    for error, match, kwargs in (
        (ValueError, "Unknown method", {"method": "no_such_method"}),
        (ValueError, "bipartite method", {"method": "sdsm"}),
        (ValueError, "temporal method", {"method": "persistence"}),
        (ValueError, "pass threshold=", {"method": "high_salience_skeleton"}),
        (ValueError, "keep flag", {"method": "metric_backbone", "threshold": 1}),
        (ValueError, "n_resamples", {"n_resamples": 0}),
        (ValueError, "unit must be", {"unit": 0}),
        (ValueError, "sign must be", {"sign": 2}),
        (ValueError, "no sign attribute", {"sign": -1}),
        (nx.NetworkXError, "no 'w' attribute", {"weight": "w"}),
        (nx.NetworkXError, "input; pass key=", {"key": "nope", "threshold": 0.1}),
    ):
        with pytest.raises(error, match=match):
            nb.bootstrap_support(G, **{"method": "disparity_filter", **kwargs})
    with pytest.raises(nx.NetworkXNotImplemented):
        nb.bootstrap_support(nx.MultiGraph(G), "disparity_filter")
    with pytest.raises(nx.NetworkXNotImplemented):
        nb.bootstrap_support(G.to_directed(), "metric_backbone")
    G[0][1]["weight"] = -1
    with pytest.raises(nx.NetworkXError, match="negative"):
        nb.bootstrap_support(G, "maximum_spanning_tree_backbone")
    G[0][1]["weight"] = 0.4
    with pytest.warns(UserWarning, match="1 of 2 weights are not integer counts"):
        nb.bootstrap_support(G, "maximum_spanning_tree_backbone", n_resamples=2)

    calls = []

    def fails_on_redraw(G):
        calls.append(G)
        if len(calls) > 1:
            raise RuntimeError("too small")
        return nb.disparity_filter(G)

    G[0][1]["weight"] = 50
    with pytest.raises(RuntimeError) as info:
        nb.bootstrap_support(G, fails_on_redraw, key="disparity_pvalue")
    assert "redraw 0" in info.value.__notes__[0]


def test_missing_weights_raise_and_none_means_unweighted():
    G = nx.path_graph(4)  # no weights
    B = nx.Graph([(0, 1)])
    for call in (
        lambda **kw: nb.weight_fraction(G, B, **kw),
        lambda **kw: nb.ks_weight(G, B, **kw),
        lambda **kw: nb.compare_backbones(G, {"b": B}, **kw),
    ):
        with pytest.raises(nx.NetworkXError, match="no 'weight' attribute"):
            call()
        call(weight=None)
    assert nb.weight_fraction(G, B, weight=None) == nb.edge_fraction(G, B)
    # One edge is enough, in either graph, and zero is a weight.
    nx.set_edge_attributes(G, 0, "weight")
    with pytest.raises(nx.NetworkXError, match=r"edge \(0, 1\)"):
        nb.weight_fraction(G, B)
    B[0][1]["weight"] = 0
    assert nb.weight_fraction(G, B) == 0.0
    assert nb.weight_fraction(nx.empty_graph(3), nx.empty_graph(3)) == 0.0


def test_two_measures_with_one_name_are_refused():
    G = nx.path_graph(3)
    with pytest.raises(ValueError, match="Two measures are named '<lambda>'"):
        nb.compare_backbones(
            G, {"all": G}, measures=[lambda G, B: 1.0, lambda G, B: 2.0]
        )
    same = nb.compare_backbones(G, {"all": G}, measures=[nb.edge_fraction] * 2)
    assert same == {"all": {"edge_fraction": 1.0}}
