"""Tests for nx_backbone.measures."""

import math

import networkx as nx
import numpy as np
import pytest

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
