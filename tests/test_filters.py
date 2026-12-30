"""Tests for nx_backbone.filters."""

import math
import random
from decimal import Decimal

import networkx as nx
import numpy as np
import pytest

import nx_backbone as nb
from nx_backbone import (
    adjust_pvalues,
    boolean_filter,
    consensus_backbone,
    disparity_filter,
    fraction_filter,
    multigraph_to_weighted,
    select_threshold,
    threshold_filter,
)


@pytest.fixture
def scored():
    G = nx.Graph(name="toy")
    G.add_node("a", color="red")
    G.add_node("b", color="blue")
    G.add_node("c", color="green")
    G.add_edge("a", "b", p=0.01, keep=True)
    G.add_edge("b", "c", p=0.5, keep=False)
    return G


class TestAdjustPvalues:
    @pytest.mark.parametrize("method", ["bonferroni", "holm", "hochberg", "bh", "by"])
    def test_n_tests_counts_the_rest_as_ones(self, method):
        rng = random.Random(1)
        for k in (0, 1, 2, 9):
            p = [rng.random() ** 4 for _ in range(k)]
            for m in (k, k + 1, 50):
                padded = adjust_pvalues([*p, *[1.0] * (m - k)], method)[:k]
                assert adjust_pvalues(p, method, n_tests=m) == padded
        with_nan = adjust_pvalues([0.01, math.nan], method, n_tests=1)
        assert with_nan[0] == 0.01
        with pytest.raises(ValueError, match=r"at least the number of p-values \(2\)"):
            adjust_pvalues([0.01, 0.02], method, n_tests=1)
        with pytest.raises(TypeError):
            adjust_pvalues([0.01], method, n_tests=2.5)

    PS = [0.001, 0.008, 0.012, 0.03, 0.04, 0.2, 0.5, 0.9]

    def test_bonferroni(self):
        assert adjust_pvalues([0.01, 0.02, 0.5], "bonferroni") == [0.03, 0.06, 1.0]

    def test_holm_step_down(self):
        assert adjust_pvalues([0.01, 0.02, 0.5], "holm") == pytest.approx(
            [0.03, 0.04, 0.5]
        )

    def test_hochberg_matches_r(self):
        # R: p.adjust(c(0.01, 0.02, 0.03, 0.5), "hochberg")
        assert adjust_pvalues([0.01, 0.02, 0.03, 0.5], "hochberg") == pytest.approx(
            [0.04, 0.06, 0.06, 0.5]
        )

    def test_matches_scipy(self):
        import numpy as np
        from scipy import stats as sp

        for method in ("bh", "fdr", "by"):
            expected = sp.false_discovery_control(
                self.PS, method="by" if method == "by" else "bh"
            )
            assert np.allclose(adjust_pvalues(self.PS, method), expected), method

    def test_clips_to_unit_interval(self):
        assert adjust_pvalues([0.2, 1.5, -0.1], "none") == [0.2, 1.0, 0.0]
        assert adjust_pvalues([-0.2, 0.4], "bonferroni") == [0.0, 0.8]

    def test_nan_is_kept_and_not_counted(self):
        for method in ("bonferroni", "holm", "hochberg", "bh", "by"):
            with_nan = adjust_pvalues([0.01, math.nan, 0.04, 0.03], method)
            without = adjust_pvalues([0.01, 0.04, 0.03], method)
            assert math.isnan(with_nan[1]), method
            assert [with_nan[0], with_nan[2], with_nan[3]] == pytest.approx(without)

    def test_empty(self):
        assert adjust_pvalues([], "bh") == []

    def test_unknown_method(self):
        with pytest.raises(ValueError, match="unknown multiple-testing correction"):
            adjust_pvalues([0.1], "hommel")


def _largest(G):
    """Size of the largest (weakly) connected component."""
    H = nx.Graph(list(G.edges()))
    H.add_nodes_from(G)
    return max(map(len, nx.connected_components(H)), default=0)


def _edge_ids(G):
    """Edges as the ``id`` attribute the tests give them."""
    return {i for *_, i in G.edges(data="id")}


class TestSelectThreshold:
    def _random_scored(self, rng, trial):
        """Random graph with ties, unusable scores, loops, several components."""
        kind = [nx.Graph, nx.DiGraph, nx.MultiGraph, nx.MultiDiGraph][trial % 4]
        n = rng.randint(2, 14)
        labels = [i if i % 3 else str(i) for i in range(n)]
        G = kind()
        G.add_nodes_from(labels)
        for i in range(rng.randint(1, 3 * n)):
            u, v = rng.choice(labels), rng.choice(labels)
            s = rng.choice([rng.random(), rng.randint(0, 4) / 4])
            data = {"id": i, "s": s}
            if trial % 3 == 0 and rng.random() < 0.15:
                data["s"] = rng.choice([math.nan, None])
            if trial % 3 == 0 and rng.random() < 0.05:
                del data["s"]
            G.add_edges_from([(u, v, data)])
        return G

    def test_matches_brute_force(self):
        # Oracle: try every distinct score as the cutoff, strictest first.
        rng = random.Random(169)
        reached = unreached = 0
        for trial in range(600):
            G = self._random_scored(rng, trial)
            share = rng.choice([1.0, 1.0, rng.uniform(0.01, 1), 0.5])
            scores = {
                i: s
                for *_, i, s in (
                    (*e[:2], e[-1]["id"], e[-1].get("s")) for e in G.edges(data=True)
                )
                if s is not None and not math.isnan(s)
            }
            for mode in ("below", "above"):
                expected = None
                for c in sorted(set(scores.values()), reverse=mode == "above"):
                    ids = {
                        i
                        for i, s in scores.items()
                        if (s <= c if mode == "below" else s >= c)
                    }
                    B = nx.Graph()
                    B.add_nodes_from(G)
                    B.add_edges_from(
                        (u, v) for u, v, i in G.edges(data="id") if i in ids
                    )
                    if _largest(B) >= share * _largest(G):
                        expected = ids
                        break
                if expected is None:
                    unreached += 1
                    with pytest.raises(nx.NetworkXError):
                        select_threshold(G, "s", mode, share)
                    continue
                reached += 1
                t = select_threshold(G, "s", mode, share)
                assert isinstance(t, float)
                backbone = threshold_filter(G, "s", t, mode=mode)
                assert _edge_ids(backbone) == expected, (trial, mode)
                # The next float in the strict direction loses an edge.
                stricter = math.nextafter(t, -math.inf if mode == "below" else math.inf)
                backbone = threshold_filter(G, "s", stricter, mode=mode)
                assert _edge_ids(backbone) < expected, (trial, mode)
        assert reached > 900
        assert unreached > 50

    def test_percolation_threshold_is_the_spanning_tree_bottleneck(
        self, les_miserables_weighted
    ):
        H = disparity_filter(les_miserables_weighted)
        R = nx.gnp_random_graph(60, 0.15, seed=3)
        rng = random.Random(3)
        nx.set_edge_attributes(R, {e: rng.random() for e in R.edges}, "s")
        assert nx.is_connected(R)
        for G, score in ((H, "weight"), (H, "disparity_pvalue"), (R, "s")):
            T = nx.maximum_spanning_tree(G, weight=score)
            bottleneck = min(s for *_, s in T.edges(data=score))
            assert select_threshold(G, score, mode="above") == bottleneck
            T = nx.minimum_spanning_tree(G, weight=score)
            bottleneck = max(s for *_, s in T.edges(data=score))
            expected = math.nextafter(bottleneck, math.inf)
            assert select_threshold(G, score) == expected

    def test_keeps_pvalues_of_one(self):
        # threshold_filter(mode="below") is strict, so a cutoff of 1 would
        # drop them.
        G = nx.path_graph(3)
        nx.set_edge_attributes(G, {(0, 1): 0.01, (1, 2): 1.0}, "p")
        t = select_threshold(G, "p")
        assert t == math.nextafter(1.0, 2.0)
        assert threshold_filter(G, "p", t).number_of_edges() == 2

    def test_other_components_and_isolates_do_not_matter(self):
        G = nx.path_graph(5)
        nx.set_edge_attributes(G, 3, "weight")
        G.add_edge("x", "y", weight=1)
        G.add_node("alone")
        t = select_threshold(G, "weight", mode="above")
        assert t == 3
        assert not threshold_filter(G, "weight", t, mode="above").has_edge("x", "y")

    def test_directed_uses_weak_components(self):
        G = nx.DiGraph()
        G.add_weighted_edges_from([(0, 1, 3), (2, 1, 2), (2, 3, 3), (0, 3, 1)])
        assert select_threshold(G, "weight", mode="above") == 2

    def test_node_count_is_safe_from_rounding(self):
        # 0.07 * 100 is 7.000000000000001: seven nodes, not eight.
        G = nx.path_graph(100)
        nx.set_edge_attributes(G, {(i, i + 1): 200 - i for i in range(99)}, "w")
        t = select_threshold(G, "w", mode="above", min_component=0.07)
        assert _largest(threshold_filter(G, "w", t, mode="above")) == 7

    def test_scores_that_floats_do_not_represent(self):
        import numpy as np

        big = 2**53
        cases = {
            # Rounded to double, these tie or change places with the cutoff.
            "int": [big + 1, big + 3, big + 5, big + 7],
            "int64": [np.int64(big + k) for k in (1, 3, 5, 7)],
            # A float32 rounds a Python float before comparing with it.
            "float32": [np.float32(x) for x in (0.1, 0.2, 0.3, 0.7)],
            "float16": [np.float16(x) for x in (0.1, 0.2, 0.3, 0.7)],
            "mixed": [0.1, np.float32(0.1), np.float64(0.3), np.float32(0.3)],
            "longdouble": [np.longdouble(k) / 10 for k in (1, 2, 3, 7)],
        }
        failures = []
        for name, values in cases.items():
            # Scores increase along the path: k edges connect k + 1 nodes.
            assert values == sorted(values)
            G = nx.Graph()
            G.add_edges_from((i, i + 1, {"s": s}) for i, s in enumerate(values))
            for mode in ("below", "above"):
                for share in (1.0, 0.8, 0.6, 0.4):
                    t = select_threshold(G, "s", mode, share)
                    # Undispatched: the nx_loopback harness rejects graphs
                    # that hold NumPy scalars.
                    backbone = threshold_filter.orig_func(G, "s", t, mode=mode)
                    if _largest(backbone) < share * 5:
                        failures.append((name, mode, share, "too strict"))
                    # Exact for every type no wider than a double.
                    if name in ("float32", "float16", "mixed") and _largest(
                        backbone
                    ) != round(share * 5):
                        failures.append((name, mode, share, "too loose"))
        assert not failures

    def test_infinite_scores(self):
        G = nx.path_graph(3)
        nx.set_edge_attributes(G, {(0, 1): 1.0, (1, 2): math.inf}, "d")
        t = select_threshold(G, "d", mode="above", min_component=0.5)
        assert t == math.inf
        assert threshold_filter(G, "d", t, mode="above").number_of_edges() == 1
        # Nothing is above infinity, so mode "below" can never keep the edge.
        with pytest.raises(nx.NetworkXError, match="connect at most 2"):
            select_threshold(G, "d")

    def test_unreachable_target(self):
        G = nx.path_graph(4)
        nx.set_edge_attributes(G, {(0, 1): 0.1, (1, 2): 0.2, (2, 3): math.nan}, "p")
        with pytest.raises(nx.NetworkXError, match=r"2 of 3 edges.*at most 3"):
            select_threshold(G, "p")
        t = select_threshold(G, "p", min_component=0.75)
        assert threshold_filter(G, "p", t).number_of_edges() == 2

    def test_invalid_arguments(self):
        G = nx.path_graph(3)
        nx.set_edge_attributes(G, 0.5, "p")
        with pytest.raises(ValueError, match="mode"):
            select_threshold(G, "p", mode="under")
        for share in (0, -0.5, 1.01, math.nan):
            with pytest.raises(ValueError, match="min_component"):
                select_threshold(G, "p", min_component=share)
        for H in (G, nx.empty_graph(3), nx.Graph()):
            with pytest.raises(nx.NetworkXError, match="no edge"):
                select_threshold(H, "missing")


class TestThresholdFilter:
    def test_below_and_above_partition_edges(self, les_miserables_weighted):
        H = disparity_filter(les_miserables_weighted)
        below = threshold_filter(H, "disparity_pvalue", 0.3, mode="below")
        above = threshold_filter(H, "disparity_pvalue", 0.3, mode="above")
        assert set(below) == set(above) == set(H)
        assert all(p < 0.3 for *_, p in below.edges(data="disparity_pvalue"))
        assert all(p >= 0.3 for *_, p in above.edges(data="disparity_pvalue"))
        assert below.number_of_edges() + above.number_of_edges() == len(H.edges)

    def test_invalid_mode_raises(self, weighted_triangle):
        with pytest.raises(ValueError):
            threshold_filter(weighted_triangle, "weight", 1.0, mode="invalid")

    def test_removes_isolates_on_edge_filter(self, weighted_triangle):
        H = disparity_filter(weighted_triangle)
        filtered = threshold_filter(
            H,
            "disparity_pvalue",
            0.0,  # keep no edges in below mode
            mode="below",
            include_all_nodes=False,
        )
        assert filtered.number_of_edges() == 0
        assert filtered.number_of_nodes() == 0

    def test_node_filter(self):
        G = nx.Graph()
        G.add_node(0, score=0.1)
        G.add_node(1, score=0.9)
        G.add_node(2, score=0.5)
        G.add_edge(0, 1)
        G.add_edge(1, 2)
        filtered = threshold_filter(G, "score", 0.5, mode="below", filter_on="nodes")
        assert 0 in filtered.nodes()
        assert 1 not in filtered.nodes()

    def test_node_filter_remove_isolates_option(self):
        G = nx.Graph()
        G.add_node(0, score=0.1)
        G.add_node(1, score=0.1)
        G.add_node(2, score=0.9)
        G.add_edge(0, 2)

        kept_with_isolates = threshold_filter(
            G, "score", 0.5, mode="below", filter_on="nodes", include_all_nodes=True
        )
        assert set(kept_with_isolates.nodes()) == {0, 1}

        kept_without_isolates = threshold_filter(
            G, "score", 0.5, mode="below", filter_on="nodes", include_all_nodes=False
        )
        assert set(kept_without_isolates.nodes()) == set()

    def test_keeps_graph_and_node_attrs(self, scored):
        H = threshold_filter(scored, "p", 0.05, include_all_nodes=False)
        assert H.graph["name"] == "toy"
        assert dict(H.nodes(data=True)) == {
            "a": {"color": "red"},
            "b": {"color": "blue"},
        }

    def test_drops_nan_scores(self, scored):
        scored["b"]["c"]["p"] = math.nan
        H = threshold_filter(scored, "p", 1.0)
        assert list(H.edges()) == [("a", "b")]

    def test_multigraph_preserves_keys(self):
        M = nx.MultiGraph()
        M.add_edge(0, 1, key="x", p=0.01)
        M.add_edge(0, 1, key="y", p=0.9)
        H = threshold_filter(M, "p", 0.05)
        assert list(H.edges(keys=True)) == [(0, 1, "x")]


def test_threshold_filter_mtc(les_miserables_weighted):
    H = disparity_filter(les_miserables_weighted)
    raw = threshold_filter(H, "disparity_pvalue", 0.05).number_of_edges()
    for method in ("bonferroni", "bh"):
        corrected = threshold_filter(
            H, "disparity_pvalue", 0.05, mtc=method
        ).number_of_edges()
        assert corrected <= raw, method
    # mtc="none" is the plain filter.
    a = threshold_filter(H, "disparity_pvalue", 0.3).number_of_edges()
    b = threshold_filter(H, "disparity_pvalue", 0.3, mtc="none").number_of_edges()
    assert a == b
    # A correction needs mode="below".
    with pytest.raises(ValueError):
        threshold_filter(H, "disparity_pvalue", 0.05, mode="above", mtc="bh")


class TestFractionFilter:
    def test_keeps_lowest_fraction(self, les_miserables_weighted):
        H = disparity_filter(les_miserables_weighted)
        filtered = fraction_filter(H, "disparity_pvalue", 0.5)
        assert filtered.number_of_edges() == math.ceil(0.5 * H.number_of_edges())
        cutoff = max(p for *_, p in filtered.edges(data="disparity_pvalue"))
        dropped = set(H.edges()) - set(filtered.edges())
        assert all(H.edges[e]["disparity_pvalue"] >= cutoff for e in dropped)
        all_kept = fraction_filter(H, "disparity_pvalue", 1.0)
        assert all_kept.number_of_edges() == H.number_of_edges()

    def test_invalid_fraction_raises(self, weighted_triangle):
        with pytest.raises(ValueError):
            fraction_filter(weighted_triangle, "weight", 0.0)

    def test_keeps_graph_attrs(self, scored):
        assert fraction_filter(scored, "p", 0.5).graph["name"] == "toy"

    def test_unscored_edges_never_kept(self):
        G = nx.Graph()
        G.add_edge(0, 1, s=0.1)
        G.add_edge(1, 2)
        assert list(fraction_filter(G, "s", 1.0).edges()) == [(0, 1)]

    def test_nodes_mode(self):
        G = nx.path_graph(4)
        nx.set_node_attributes(G, {0: 3.0, 1: 1.0, 2: 2.0, 3: 0.5}, "s")
        assert set(fraction_filter(G, "s", 0.5, filter_on="nodes")) == {3, 1}
        assert set(
            fraction_filter(G, "s", 0.5, ascending=False, filter_on="nodes")
        ) == {0, 2}

    def test_invalid_filter_on(self):
        with pytest.raises(ValueError):
            fraction_filter(nx.path_graph(2), "s", 0.5, filter_on="faces")

    def test_tie_break_is_input_order(self):
        G = nx.Graph()
        G.add_edges_from([(0, 1), (2, 3), (4, 5)], s=1.0)
        assert list(fraction_filter(G, "s", 0.5).edges()) == [(0, 1)]

    def test_fraction_is_safe_from_rounding(self):
        # #153: 100 * 0.29 is 28.999999999999996 and kept 28 edges.
        for m in (100, 200, 1000):
            G = nx.path_graph(m + 1)
            nx.set_edge_attributes(G, {e: i for i, e in enumerate(G.edges)}, "s")
            for v in G:
                G.nodes[v]["s"] = v
            for pct in range(1, 101):
                got = fraction_filter(G, "s", pct / 100).number_of_edges()
                assert got == pct * m // 100, (m, pct)
            H = fraction_filter(G.subgraph(range(m)), "s", 0.29, filter_on="nodes")
            assert len(H) == 29 * m // 100
        G = nx.path_graph(11)  # other fractions still round down
        nx.set_edge_attributes(G, 1, "s")
        assert fraction_filter(G, "s", 0.2999).number_of_edges() == 2
        assert fraction_filter(G, "s", 0.01).number_of_edges() == 1


@pytest.mark.parametrize("kind", ["float16", "float32", "float64"])
def test_fraction_filter_drops_every_kind_of_nan(kind):
    import numpy as np

    number = getattr(np, kind)
    G = nx.Graph()
    G.add_edge(0, 1, score=number("nan"))
    G.add_edge(1, 2, score=number(0.5))
    kept = fraction_filter(G, "score", 1.0, ascending=True)
    assert list(kept.edges()) == [(1, 2)]


def test_filters_copy_any_attribute_name():
    # #153: attributes named "key" (or like another argument of add_edge) and
    # non-string names raised TypeError.
    attrs = {"key": "x", "u_for_edge": 1, "node_for_adding": 2, 7: "y", "s": 0.01}
    for cls in (nx.Graph, nx.DiGraph, nx.MultiGraph, nx.MultiDiGraph):
        G = cls()
        G.add_nodes_from([(0, dict(attrs)), (1, {})])
        G.add_edges_from([(0, 1, dict(attrs))])
        for H in (
            threshold_filter(G, "s", 0.05),
            threshold_filter(G, "s", 0.05, include_all_nodes=False),
            fraction_filter(G, "s", 1.0),
            boolean_filter(G, "s"),
            consensus_backbone(G, G),
        ):
            assert nx.utils.graphs_equal(H, G), cls.__name__


class TestBooleanFilter:
    def test_filters_by_boolean_and_keeps_nodes(self):
        G = nx.Graph(name="toy")
        G.add_node(5)
        G.add_edge(0, 1, keep=True)
        G.add_edge(1, 2, keep=False)
        G.add_edge(2, 3, keep=True)
        H = boolean_filter(G, "keep")
        assert sorted(H.edges()) == [(0, 1), (2, 3)]
        assert set(H) == set(G)
        assert H.graph["name"] == "toy"


class TestMultigraphToWeighted:
    def test_multigraph_parallel_edge_count(self):
        G = nx.MultiGraph()
        G.add_edge(0, 1)
        G.add_edge(0, 1)
        G.add_edge(0, 1)

        H = multigraph_to_weighted(G)
        assert isinstance(H, nx.Graph)
        assert H.number_of_edges() == 1
        assert H[0][1]["weight"] == 3
        assert H[0][1]["edge_count"] == 3

    def test_multigraph_edge_type_count(self):
        G = nx.MultiGraph()
        G.add_edge(0, 1, edge_type="a")
        G.add_edge(0, 1, edge_type="b")
        G.add_edge(0, 1, edge_type="b")

        H = multigraph_to_weighted(G, edge_type_attr="edge_type")
        assert H[0][1]["weight"] == 2
        assert H[0][1]["edge_count"] == 3
        assert H[0][1]["edge_type_count"] == 2

    def test_multidigraph_direction_preserved(self):
        G = nx.MultiDiGraph()
        G.add_edge(0, 1)
        G.add_edge(0, 1)
        G.add_edge(1, 0)

        H = multigraph_to_weighted(G)
        assert isinstance(H, nx.DiGraph)
        assert H.number_of_edges() == 2
        assert H[0][1]["weight"] == 2
        assert H[1][0]["weight"] == 1

    def test_simple_graph_fills_missing_weight(self):
        G = nx.Graph()
        G.add_edge(0, 1)

        H = multigraph_to_weighted(G)
        assert H[0][1]["weight"] == 1

    def test_aggregate(self):
        M = nx.MultiGraph([(0, 1, {"weight": 10}), (0, 1, {"weight": 20})])
        got = {
            aggregate: multigraph_to_weighted(M, aggregate=aggregate)[0][1]["weight"]
            for aggregate in ("count", "sum", "max", "min", "mean")
        }
        assert got == {"count": 2, "sum": 30, "max": 20, "min": 10, "mean": 15}
        with pytest.raises(ValueError):
            multigraph_to_weighted(nx.MultiGraph(), aggregate="median")

    def test_aggregate_small_numpy_integers(self):
        # #153: uint8 weights wrapped around at 256.
        import numpy as np

        M = nx.MultiGraph()
        M.add_weighted_edges_from([(0, 1, np.uint8(200))] * 3)
        got = {
            a: multigraph_to_weighted(M, aggregate=a)[0][1]["weight"]
            for a in ("sum", "mean", "max", "min")
        }
        assert got == {"sum": 600, "mean": 200, "max": 200, "min": 200}


@pytest.mark.parametrize(
    ("aggregate", "weight"), [("max", 10), ("min", 9), ("sum", 19), ("mean", 9.5)]
)
def test_multigraph_weights_stored_as_text(aggregate, weight):
    M = nx.MultiGraph([(0, 1, {"weight": "9"}), (0, 1, {"weight": "10"})])
    H = multigraph_to_weighted(M, aggregate=aggregate)
    assert H[0][1]["weight"] == weight  # as text, "9" is larger than "10"
    for bad in ("x", None):
        M[0][1][0]["weight"] = bad
        with pytest.raises(nx.NetworkXError, match="non-numeric"):
            multigraph_to_weighted(M, aggregate=aggregate)
    assert multigraph_to_weighted(M)[0][1]["weight"] == 2  # counts the edges


class TestConsensusBackbone:
    def test_intersection_of_edges(self):
        G1 = nx.Graph([(0, 1), (1, 2)])
        G2 = nx.Graph([(0, 1), (2, 3)])
        assert sorted(consensus_backbone(G1, G2).edges()) == [(0, 1)]
        G3 = nx.Graph([(2, 3)])
        assert consensus_backbone(nx.Graph([(0, 1)]), G3).number_of_edges() == 0

    def test_requires_at_least_two(self):
        with pytest.raises(ValueError):
            consensus_backbone(nx.Graph([(0, 1)]))

    def test_mixed_directedness_raises(self):
        # #153: this returned an empty graph.
        U = nx.path_graph(4)
        for graphs in ((U, nx.DiGraph(U)), (nx.DiGraph(U), U), (U, U, nx.DiGraph(U))):
            with pytest.raises(nx.NetworkXError, match="directed and undirected"):
                consensus_backbone(*graphs)

    def test_mixed_type_nodes(self):
        B1 = nx.Graph([(1, "a"), (2, "b")])
        B2 = nx.Graph([("a", 1)])
        assert list(consensus_backbone(B1, B2).edges()) == [(1, "a")]

    def test_order_follows_first_backbone(self):
        edges = [(i, i + 1) for i in range(20)]
        B1 = nx.Graph(edges)
        B2 = nx.Graph(list(reversed(edges)))
        assert list(consensus_backbone(B1, B2).edges()) == edges

    def test_directed_respects_direction(self):
        B1 = nx.DiGraph([(0, 1), (1, 2)])
        B2 = nx.DiGraph([(1, 0), (1, 2)])
        assert list(consensus_backbone(B1, B2).edges()) == [(1, 2)]

    def test_multigraph(self):
        M1 = nx.MultiGraph([(0, 1), (1, 2)])
        M2 = nx.MultiGraph([(0, 1)])
        assert list(consensus_backbone(M1, M2).edges()) == [(0, 1)]


def test_threshold_n_tests(scored):
    def kept(**kwargs):
        return threshold_filter(scored, "p", 0.05, **kwargs).number_of_edges()

    assert kept(mtc="bonferroni") == kept(mtc="bonferroni", n_tests=4) == 1
    assert kept(mtc="bonferroni", n_tests=5) == 0
    with pytest.raises(ValueError, match="n_tests has no effect"):
        kept(n_tests=5)
    with pytest.raises(ValueError, match="at least the number"):
        kept(mtc="bh", n_tests=1)
    nx.set_node_attributes(scored, {"a": 0.01, "b": 0.6}, "p")
    nodes = {"filter_on": "nodes", "mtc": "bh"}
    assert list(threshold_filter(scored, "p", 0.05, **nodes)) == ["a"]
    assert not len(threshold_filter(scored, "p", 0.05, **nodes, n_tests=6))


@pytest.mark.parametrize("convert", [str, np.uint8, np.int8, Decimal, float])
def test_fraction_filter_orders_scores_of_every_type(convert):
    """The largest scores used to be found by ``-1 * score``.

    That is an empty text for a text, overflows for uint8, and -128 for the int8 -128.
    """
    G = nx.path_graph(5)
    lowest = -128 if convert is np.int8 else 3
    for (*_, data), x in zip(G.edges(data=True), (9, 100, lowest, 100), strict=True):
        data["x"] = convert(x)
    nx.set_node_attributes(
        G, {v: convert(x) for v, x in enumerate((9, 10, 3, 2, 1))}, "x"
    )

    def edges(share, ascending):
        return list(nb.fraction_filter(G, "x", share, ascending=ascending).edges())

    assert edges(0.5, False) == [(1, 2), (3, 4)]
    assert edges(0.25, False) == [(1, 2)]  # the first of two ties
    assert edges(0.25, True) == [(2, 3)]
    H = nb.fraction_filter(G, "x", 0.2, ascending=False, filter_on="nodes")
    assert list(H) == [1]


def test_fraction_filter_refuses_text_that_is_not_a_number():
    G = nx.Graph([(0, 1, {"x": "high"}), (1, 2, {"x": "low"})])
    with pytest.raises(nx.NetworkXError, match="'high' is not a number"):
        nb.fraction_filter(G, "x", 0.5)
