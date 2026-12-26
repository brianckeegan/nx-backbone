"""Known-answer and regression tests for nx_backbone.structural.

Shared behavior (attributes, weight validation, directed/multigraph
rejection, empty graphs, mixed labels, no input mutation) is covered by
``test_api_contract.py``.
"""

import itertools
import random
import warnings
from fractions import Fraction

import networkx as nx
import pytest

import nx_backbone as nb
from nx_backbone import (
    boolean_filter,
    doubly_stochastic_filter,
    edge_betweenness_filter,
    global_sparsification,
    global_threshold_filter,
    h_backbone,
    high_salience_skeleton,
    maximum_spanning_tree_backbone,
    metric_backbone,
    modularity_backbone,
    node_degree_filter,
    planar_maximally_filtered_graph,
    primary_linkage_analysis,
    s_core_backbone,
    strongest_n_ties,
    structural,
    threshold_filter,
    ultrametric_backbone,
)


def _kept(H, attr):
    return {frozenset((u, v)) for u, v, keep in H.edges(data=attr) if keep}


def test_global_threshold_filter(weighted_triangle):
    H = global_threshold_filter(weighted_triangle, threshold=2.0)
    assert H[0][1]["global_threshold_keep"] is True
    assert H[0][2]["global_threshold_keep"] is True
    assert H[1][2]["global_threshold_keep"] is False
    H = global_threshold_filter(weighted_triangle, threshold=10.0)
    backbone = boolean_filter(H, "global_threshold_keep")
    assert set(backbone) == set(weighted_triangle)
    assert backbone.number_of_edges() == 0


def test_invalid_parameter_raises(weighted_triangle):
    for func, kwargs in [
        (strongest_n_ties, {"n": 0}),
        (global_sparsification, {"s": 0.0}),
        (edge_betweenness_filter, {"s": 1.5}),
        (node_degree_filter, {"min_degree": -1}),
    ]:
        with pytest.raises(ValueError):
            func(weighted_triangle, **kwargs)


def test_custom_weight_name():
    G = nx.Graph()
    G.add_edge(0, 1, strength=2.0)
    G.add_edge(1, 2, strength=1.0)
    H = metric_backbone(G, weight="strength")
    assert all(keep for *_, keep in H.edges(data="metric_keep"))


def _reversed_rebuild(G):
    """The same graph built in reverse node and edge order, edges flipped."""
    R = G.__class__()
    R.add_nodes_from(reversed(list(G.nodes(data=True))))
    R.add_edges_from((v, u, d) for u, v, d in reversed(list(G.edges(data=True))))
    return R


class TestStrongestNTiesAndPrimaryLinkage:
    @pytest.fixture
    def digraph(self):
        D = nx.DiGraph()
        D.add_weighted_edges_from(
            [("a", "b", 3), ("a", "c", 1), ("b", "c", 2), ("c", "a", 5), ("b", "a", 1)]
        )
        return D

    def test_strongest_n_ties_undirected(self, weighted_triangle):
        H = strongest_n_ties(weighted_triangle, n=1)
        assert _kept(H, "strongest_n_ties_keep") == {
            frozenset((0, 1)),
            frozenset((0, 2)),
        }

    def test_strongest_n_ties_directed(self, digraph):
        H = strongest_n_ties(digraph, n=1)
        assert _kept(H, "strongest_n_ties_keep") == {
            frozenset(e) for e in [("a", "b"), ("b", "c"), ("c", "a")]
        }
        assert H["b"]["a"]["strongest_n_ties_keep"] is False
        assert H["a"]["b"]["strongest_n_ties_keep"] is True
        H = strongest_n_ties(digraph, n=2)
        kept = {(u, v) for u, v, k in H.edges(data="strongest_n_ties_keep") if k}
        assert kept == {("a", "b"), ("a", "c"), ("b", "c"), ("b", "a"), ("c", "a")}

    @pytest.fixture
    def tied_hub(self):
        # Hub "h" has one heaviest edge and three edges tied for second
        # place; "e" has two edges tied for first place.
        G = nx.Graph()
        G.add_weighted_edges_from(
            [
                ("h", "a", 5),
                ("h", "b", 3),
                ("h", "c", 3),
                ("h", "d", 3),
                ("h", "e", 1),
                ("a", "b", 2),
                ("d", "e", 1),
            ]
        )
        return G

    def test_strongest_n_ties_keeps_ties_together(self, tied_hub):
        H = strongest_n_ties(tied_hub, n=1)
        assert _kept(H, "strongest_n_ties_keep") == {
            frozenset(e) for e in [("h", "a"), ("h", "b"), ("h", "c"), ("h", "d")]
        } | {frozenset(("h", "e")), frozenset(("d", "e"))}  # e's two tied edges
        assert H["a"]["b"]["strongest_n_ties_keep"] is False
        # With n=2 "h" keeps all three edges tied for second place; every
        # other node has at most two edges, so every edge is kept.
        H = strongest_n_ties(tied_hub, n=2)
        assert all(keep for *_, keep in H.edges(data="strongest_n_ties_keep"))

    def test_strongest_n_ties_directed_ties(self):
        D = nx.DiGraph()
        D.add_weighted_edges_from(
            [("h", v, w) for v, w in zip("abcde", (5, 3, 3, 3, 1))]
            + [("x", "h", 10), ("x", "a", 10), ("x", "b", 1)]
        )
        H = strongest_n_ties(D, n=2)
        kept = {(u, v) for u, v, k in H.edges(data="strongest_n_ties_keep") if k}
        # Only successors count: "h" keeps 5 and the three 3s, not the 1;
        # the heavy in-edge from "x" does not change h's selection.
        assert kept == {
            ("h", "a"),
            ("h", "b"),
            ("h", "c"),
            ("h", "d"),
            ("x", "h"),
            ("x", "a"),
        }

    def test_strongest_n_ties_mixed_type_labels(self):
        G = nx.Graph()
        G.add_weighted_edges_from(
            [(1, "1", 2), (1, (2, 3), 2), (1, 2.5, 1), ("1", 2.5, 1), ((2, 3), 2.5, 1)]
        )
        # Node 1 has two weight-2 edges tied, to labels of different types,
        # and 2.5 has three weight-1 edges tied, so each keeps all of them;
        # no tie is broken, so the labels are never compared.
        expected = {
            frozenset(e)
            for e in [(1, "1"), (1, (2, 3)), (1, 2.5), ("1", 2.5), ((2, 3), 2.5)]
        }
        for H in (G, G.copy(), _reversed_rebuild(G)):
            assert _kept(strongest_n_ties(H, n=1), "strongest_n_ties_keep") == expected
        # The weakest edge of both endpoints, so neither selects it.
        G.add_edge("1", (2, 3), weight=0.5)
        for H in (G, G.copy(), _reversed_rebuild(G)):
            assert _kept(strongest_n_ties(H, n=1), "strongest_n_ties_keep") == expected

    def test_strongest_n_ties_unweighted_keeps_every_edge(self, karate):
        U = nx.Graph(karate.edges())
        H = strongest_n_ties(U, n=1)
        assert all(keep for *_, keep in H.edges(data="strongest_n_ties_keep"))

    def test_strongest_n_ties_order_invariant(self, les_miserables_weighted):
        G = les_miserables_weighted
        # The n=2 count (146) is pinned in test_les_miserables.py.
        for n, expected in [(1, 108), (2, None), (3, 165)]:
            kept = [
                _kept(strongest_n_ties(H, n=n), "strongest_n_ties_keep")
                for H in (G, G.copy(), _reversed_rebuild(G))
            ]
            assert kept[0] == kept[1] == kept[2], n
            assert expected is None or len(kept[0]) == expected, n

    def test_strongest_n_ties_matches_definition(self):
        rng = random.Random(7)
        for _ in range(20):
            G = nx.gnm_random_graph(15, 40, seed=rng.randrange(10**6))
            for u, v in G.edges():
                G[u][v]["weight"] = rng.randint(1, 3)
            n = rng.randint(1, 4)
            expected = set()
            for u in G:
                ws = sorted((d["weight"] for d in G[u].values()), reverse=True)
                if ws:
                    cutoff = ws[min(n, len(ws)) - 1]
                    expected |= {
                        frozenset((u, v))
                        for v, d in G[u].items()
                        if d["weight"] >= cutoff
                    }
            H = strongest_n_ties(G, n=n)
            assert _kept(H, "strongest_n_ties_keep") == expected

    def test_primary_linkage_directed(self, digraph):
        H = primary_linkage_analysis(digraph)
        kept = {(u, v) for u, v, k in H.edges(data="primary_linkage_keep") if k}
        assert kept == {("a", "b"), ("b", "c"), ("c", "a")}

    def test_primary_linkage_directed_sink(self, digraph):
        digraph.add_edge("c", "sink", weight=0.5)
        digraph.add_edge("sink2", "sink", weight=0.1)
        H = primary_linkage_analysis(digraph)
        kept = {(u, v) for u, v, k in H.edges(data="primary_linkage_keep") if k}
        assert kept == {("a", "b"), ("b", "c"), ("c", "a"), ("sink2", "sink")}

    def test_primary_linkage_undirected_known(self, weighted_triangle):
        H = primary_linkage_analysis(weighted_triangle)
        assert _kept(H, "primary_linkage_keep") == {
            frozenset((0, 1)),
            frozenset((0, 2)),
        }


class TestGlobalAndBetweenness:
    def test_global_sparsification_known(self, weighted_triangle):
        H = global_sparsification(weighted_triangle, s=0.5)  # ceil(0.5 * 3) = 2
        assert _kept(H, "global_sparsification_keep") == {
            frozenset((0, 1)),
            frozenset((0, 2)),
        }
        G = nx.Graph()
        G.add_weighted_edges_from([(0, 1, 5.0), (1, 2, 1.0), (2, 3, 4.0), (3, 0, 2.0)])
        H = global_sparsification(G, s=0.75)
        assert _kept(H, "global_sparsification_keep") == {
            frozenset((0, 1)),
            frozenset((2, 3)),
            frozenset((0, 3)),
        }

    def test_ties_ignore_edge_orientation(self):
        for flip in (False, True):
            # global_sparsification: two edges tie at the cutoff.  Ties go to
            # the larger string form of the sorted endpoints,
            # ("d", "a") > ("c", "b"), however each edge happens to be stored.
            G = nx.Graph()
            edges = [("x", "y", 5), ("a", "d", 1), ("b", "c", 1)]
            G.add_weighted_edges_from(
                (v, u, w) if flip else (u, v, w) for u, v, w in edges
            )
            H = global_sparsification(G, s=0.5)  # ceil(0.5 * 3) = 2
            assert _kept(H, "global_sparsification_keep") == {
                frozenset(("x", "y")),
                frozenset(("a", "d")),
            }, flip
            # edge_betweenness_filter: every edge of a 4-cycle has the same
            # betweenness.  Sorted endpoint strings rank
            # ("d", "c") > ("d", "a") > ("c", "b") > ("b", "a").
            G = nx.Graph()
            edges = [("a", "b"), ("b", "c"), ("c", "d"), ("d", "a")]
            G.add_edges_from((v, u) if flip else (u, v) for u, v in edges)
            H = edge_betweenness_filter(G, s=0.5)
            assert _kept(H, "edge_betweenness_keep") == {
                frozenset(("c", "d")),
                frozenset(("a", "d")),
            }, flip

    def test_edge_betweenness_uses_inverse_weight_distance(self):
        # Square 0-1-2-3-0; the strong edges make 0-1-2 the shortest route.
        G = nx.Graph()
        G.add_weighted_edges_from(
            [(0, 1, 10.0), (1, 2, 10.0), (2, 3, 1.0), (3, 0, 1.0)]
        )
        H = edge_betweenness_filter(G, s=0.5)
        dist = nx.Graph()
        for u, v, w in G.edges(data="weight"):
            dist.add_edge(u, v, d=1.0 / w)
        expected = nx.edge_betweenness_centrality(dist, weight="d")
        for u, v, eb in H.edges(data="edge_betweenness"):
            assert eb == pytest.approx(expected.get((u, v), expected.get((v, u))))
        assert _kept(H, "edge_betweenness_keep") == {
            frozenset((0, 1)),
            frozenset((1, 2)),
        }

    def test_edge_betweenness_rounding_unweighted_and_nonpositive(
        self, weighted_triangle
    ):
        H = edge_betweenness_filter(weighted_triangle, s=0.5)  # ceil(1.5) = 2
        assert len(_kept(H, "edge_betweenness_keep")) == 2
        H = edge_betweenness_filter(nx.barbell_graph(3, 0), s=0.1)
        assert _kept(H, "edge_betweenness_keep") == {frozenset((2, 3))}
        G = nx.path_graph(3)
        G[0][1]["weight"] = 0.0
        G[1][2]["weight"] = 1.0
        H = edge_betweenness_filter(G, s=1.0)
        assert all(k for *_, k in H.edges(data="edge_betweenness_keep"))


def test_node_degree_filter_known():
    G = nx.path_graph(4)
    H = node_degree_filter(G, min_degree=2)
    assert H.nodes[1]["node_degree_keep"] is True
    assert H.nodes[0]["node_degree_keep"] is False
    backbone = boolean_filter(H, "node_degree_keep")
    assert backbone.number_of_edges() == 1


class TestHighSalienceSkeleton:
    def test_hand_computed_triangle(self, weighted_triangle):
        # distances: d01 = 1/3, d12 = 1, d02 = 1/2.  Every root's tree is
        # {(0, 1), (0, 2)}, because 1 -> 2 is shorter via node 0.
        H = high_salience_skeleton(weighted_triangle)
        assert H[0][1]["salience"] == 1.0
        assert H[0][2]["salience"] == 1.0
        assert H[1][2]["salience"] == 0.0

    def test_c4_ties_split_credit(self):
        G = nx.cycle_graph(4)
        nx.set_edge_attributes(G, 1.0, "weight")
        H = high_salience_skeleton(G)
        saliences = nx.get_edge_attributes(H, "salience")
        assert all(v == pytest.approx(0.75) for v in saliences.values())
        assert sum(saliences.values()) == pytest.approx(G.number_of_nodes() - 1)

    def test_saliences_sum_to_n_minus_one(self):
        for seed in range(3):
            rng = random.Random(seed)
            G = nx.connected_watts_strogatz_graph(25, 4, 0.3, seed=seed)
            for u, v in G.edges():
                G[u][v]["weight"] = rng.choice([1.0, 2.0, 4.0])  # creates ties
            H = high_salience_skeleton(G)
            total = sum(nx.get_edge_attributes(H, "salience").values())
            assert total == pytest.approx(G.number_of_nodes() - 1), seed


class TestMetricUltrametric:
    def test_semi_metric_triangle(self):
        G = nx.Graph()
        # distances 1, 1 and 2.5: the direct 0-2 edge is semi-metric
        G.add_weighted_edges_from([(0, 1, 1.0), (1, 2, 1.0), (0, 2, 0.4)])
        assert _kept(metric_backbone(G), "metric_keep") == {
            frozenset((0, 1)),
            frozenset((1, 2)),
        }
        assert _kept(ultrametric_backbone(G), "ultrametric_keep") == {
            frozenset((0, 1)),
            frozenset((1, 2)),
        }

    def test_metric_but_not_ultrametric(self):
        G = nx.Graph()
        # direct distance 1/0.6 = 1.67 < 2 (metric) but > max(1, 1) (not ultrametric)
        G.add_weighted_edges_from([(0, 1, 1.0), (1, 2, 1.0), (0, 2, 0.6)])
        assert metric_backbone(G)[0][2]["metric_keep"] is True
        assert ultrametric_backbone(G)[0][2]["ultrametric_keep"] is False

    def test_exact_ties_kept(self):
        G = nx.Graph()
        G.add_weighted_edges_from([(0, 1, 1.0), (1, 2, 1.0), (0, 2, 0.5)])
        assert metric_backbone(G)[0][2]["metric_keep"] is True
        G[0][2]["weight"] = 1.0
        assert ultrametric_backbone(G)[0][2]["ultrametric_keep"] is True

    def test_metric_relative_tolerance(self):
        """Regression: an absolute 1e-12 tolerance missed ties at large scales."""
        rng = random.Random(0)
        for _ in range(2000):
            a, b = rng.randint(1, 999), rng.randint(1, 999)
            scale = 10.0 ** rng.randint(-6, 6)
            G = nx.Graph()
            G.add_edge(0, 1, weight=1 / (a * scale))
            G.add_edge(1, 2, weight=1 / (b * scale))
            G.add_edge(0, 2, weight=1 / ((a + b) * scale))
            assert metric_backbone(G)[0][2]["metric_keep"] is True

    def test_self_loops(self):
        G = nx.Graph()
        G.add_weighted_edges_from([(0, 1, 1.0), (1, 2, 2.0), (0, 0, 3.0)])
        for func, attr in [
            (metric_backbone, "metric_keep"),
            (ultrametric_backbone, "ultrametric_keep"),
        ]:
            H = func(G)
            assert H[0][0][attr] is False
            assert H[0][1][attr] is True and H[1][2][attr] is True


class TestDoublyStochastic:
    def test_row_and_column_sums(self):
        G = nx.complete_graph(5)
        rng = random.Random(1)
        for u, v in G.edges():
            G[u][v]["weight"] = rng.uniform(0.5, 5.0)
        G.add_node("isolated")
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            H = doubly_stochastic_filter(G)
        for node in range(5):
            total = sum(d["ds_weight"] for *_, d in H.edges(node, data=True))
            assert total == pytest.approx(1.0, abs=1e-7)

    def test_single_edge_mixed_labels(self):
        G = nx.Graph()
        G.add_edge("a", 1, weight=2.0)
        H = doubly_stochastic_filter(G)
        assert H["a"][1]["ds_weight"] == pytest.approx(1.0)

    def test_warns_when_not_scalable(self):
        for G in (nx.path_graph(3), nx.star_graph(4)):
            nx.set_edge_attributes(G, 1.0, "weight")
            for _ in range(2):  # first call compiles the decorator; check both
                with pytest.warns(RuntimeWarning, match="did not converge") as rec:
                    doubly_stochastic_filter(G)
                assert rec[0].filename == __file__


class TestDoublyStochasticSymmetryAndSmoothing:
    def _reorder(self, G):
        R = nx.Graph()
        R.add_nodes_from(reversed(list(G)))
        R.add_edges_from((v, u, d) for u, v, d in G.edges(data=True))
        return R

    def _weights(self, H):
        return {
            frozenset(e): w for e, w in nx.get_edge_attributes(H, "ds_weight").items()
        }

    def test_non_converged_scores_do_not_depend_on_node_order(
        self, les_miserables_weighted
    ):
        # Regression: without convergence the Sinkhorn iterate diag(r) A
        # diag(c) is not symmetric, and ds_weight used to depend on which
        # orientation an edge was stored in (differences up to 0.86).
        G = les_miserables_weighted
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            a = self._weights(doubly_stochastic_filter(G))
            b = self._weights(doubly_stochastic_filter(self._reorder(G)))
            # smoothing=0.0 is the default.
            assert self._weights(doubly_stochastic_filter(G, smoothing=0.0)) == a
        assert a.keys() == b.keys()
        for e, w in a.items():
            assert b[e] == pytest.approx(w, rel=1e-12, abs=1e-15)

    def test_converged_scores_unchanged_by_symmetrization(self):
        # When Sinkhorn-Knopp converges, the geometric mean of D and D.T
        # equals the doubly stochastic limit: rows still sum to one and the
        # matrix is symmetric.
        G = nx.complete_graph(6)
        rng = random.Random(3)
        for u, v in G.edges():
            G[u][v]["weight"] = rng.uniform(0.5, 5.0)
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            H = doubly_stochastic_filter(G, tol=1e-12, max_iter=10000)
        for node in G:
            total = sum(d["ds_weight"] for *_, d in H.edges(node, data=True))
            assert total == pytest.approx(1.0, abs=1e-10)

    def test_smoothing_makes_unscalable_graphs_converge(self):
        for G in (nx.path_graph(3), nx.star_graph(4)):
            nx.set_edge_attributes(G, 1.0, "weight")
            with warnings.catch_warnings():
                warnings.simplefilter("error", RuntimeWarning)
                H = doubly_stochastic_filter(G, smoothing=1e-3)
            assert all(0 < d["ds_weight"] < 1 for *_, d in H.edges(data=True))
            assert nx.is_connected(
                nx.Graph((u, v) for u, v, d in H.edges(data=True) if d["ds_keep"])
            )

    def test_smoothing_hand_computed_path(self):
        # P3 a-b-c with unit weights plus eps on every off-diagonal cell is
        # [[0, 1+e, e], [1+e, 0, 1+e], [e, 1+e, 0]].  By symmetry its doubly
        # stochastic scaling is diag(x, y, x) A diag(x, y, x) with
        # x(1+e)y + x e x = 1 and 2 y (1+e) x = 1.
        e = 0.01
        G = nx.Graph()
        G.add_weighted_edges_from([("a", "b", 1.0), ("b", "c", 1.0)])
        H = doubly_stochastic_filter(G, smoothing=e, tol=1e-13, max_iter=100000)
        # Solve: y = 1 / (2 (1+e) x)  ->  1/2 + e x^2 = 1  ->  x^2 = 1 / (2e).
        x = (1 / (2 * e)) ** 0.5
        y = 1 / (2 * (1 + e) * x)
        assert H["a"]["b"]["ds_weight"] == pytest.approx(x * (1 + e) * y, rel=1e-8)
        assert H["a"]["b"]["ds_weight"] == pytest.approx(0.5, rel=1e-8)

    def test_smoothing_converges_on_les_miserables(self, les_miserables_weighted):
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            H = doubly_stochastic_filter(les_miserables_weighted, smoothing=1e-4)
        assert all(d["ds_weight"] > 0 for *_, d in H.edges(data=True))

    def test_invalid_smoothing_raises(self, weighted_triangle):
        for bad in (-1e-3, float("nan"), float("inf")):
            with pytest.raises(ValueError, match="smoothing"):
                doubly_stochastic_filter(weighted_triangle, smoothing=bad)


# Every node has strength 100, so the matrix is already doubly stochastic after
# dividing by 100: ds_weight == weight / 100 (hand-computable).
DS_TWO_TRIANGLES = [
    ("a", "b", 60),
    ("e", "f", 60),
    ("b", "c", 40),
    ("d", "f", 40),
    ("a", "c", 35),
    ("d", "e", 35),
    ("c", "d", 25),  # bridge needed for connectivity
    ("a", "e", 5),  # weaker second link between the triangles
]
# A 4-clique whose two strongest "levels" (0.43, then 0.30) connect it; the
# 0.27 edges lie above the two-triangle graph's threshold of 0.25.
DS_CLIQUE = [
    ("p", "q", 43),
    ("r", "s", 43),
    ("p", "r", 30),
    ("q", "s", 30),
    ("p", "s", 27),
    ("q", "r", 27),
]


def _ds_graph(*edge_lists, nodes=()):
    G = nx.Graph()
    G.add_nodes_from(nodes)
    for edges in edge_lists:
        G.add_weighted_edges_from(edges)
    return G


class TestDoublyStochasticConnectivity:
    def test_hand_computed_two_triangles(self):
        G = _ds_graph(DS_TWO_TRIANGLES)
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            H = doubly_stochastic_filter(G)
        for u, v, w in DS_TWO_TRIANGLES:
            assert H[u][v]["ds_weight"] == pytest.approx(w / 100)
        # Levels 0.6, 0.4, 0.35 leave two triangles; 0.25 adds the bridge.
        kept = {frozenset((u, v)) for u, v, _ in DS_TWO_TRIANGLES[:-1]}
        assert _kept(H, "ds_keep") == kept
        assert all(isinstance(k, bool) for *_, k in H.edges(data="ds_keep"))
        # A plain threshold above the bridge's value misses it.
        cut = threshold_filter(H, "ds_weight", 0.3, mode="above")
        assert not nx.is_connected(cut)
        assert nx.is_connected(boolean_filter(H, "ds_keep"))

    def test_ds_weight_unchanged(self):
        """The stage only adds ds_keep; ds_weight is the Sinkhorn output."""
        import numpy as np

        G = nx.complete_graph(5)
        rng = random.Random(3)
        for u, v in G.edges():
            G[u][v]["weight"] = rng.uniform(0.5, 5.0)
        H = doubly_stochastic_filter(G)
        nodes = list(G)
        A = nx.to_numpy_array(G, nodelist=nodes)
        for _ in range(1000):
            A = A / A.sum(axis=1, keepdims=True)
            A = A / A.sum(axis=0, keepdims=True)
        idx = {v: i for i, v in enumerate(nodes)}
        for u, v, d in H.edges(data=True):
            assert d["ds_weight"] == pytest.approx(A[idx[u], idx[v]], abs=1e-8)
            assert set(d) == {"weight", "ds_weight", "ds_keep"}
        assert np.isclose(A.sum(axis=0), 1).all()

    def test_tie_level_added_as_a_block(self):
        """All edges of a cycle tie at 0.5; a prefix rule would drop one."""
        G = nx.cycle_graph(7)
        nx.set_edge_attributes(G, 1.0, "weight")
        H = doubly_stochastic_filter(G)
        assert all(keep for *_, keep in H.edges(data="ds_keep"))

    def test_near_ties_within_tol(self):
        """Opposite 4-clique edges are equal in exact arithmetic only."""
        G = nx.complete_graph(4)
        nx.set_edge_attributes(
            G, dict(zip(G.edges(), [1.0, 2.0, 3.0, 4.0, 5.0, 6.0])), "weight"
        )
        H = doubly_stochastic_filter(G)
        assert H[0][2]["ds_weight"] != H[1][3]["ds_weight"]  # float noise
        assert _kept(H, "ds_keep") == {
            frozenset(e) for e in [(0, 3), (1, 2), (0, 2), (1, 3)]
        }

    def test_disconnected_input(self):
        """Each component gets its own threshold (Slater: analyze separately)."""
        G = _ds_graph(DS_TWO_TRIANGLES, DS_CLIQUE, [("x", "y", 2.0)], nodes=["z"])
        H = doubly_stochastic_filter(G)
        expected = {frozenset((u, v)) for u, v, _ in DS_TWO_TRIANGLES[:-1]}
        expected |= {frozenset((u, v)) for u, v, _ in DS_CLIQUE[:4]}
        expected.add(frozenset(("x", "y")))
        assert _kept(H, "ds_keep") == expected
        backbone = boolean_filter(H, "ds_keep")
        assert nx.number_connected_components(backbone) == 4  # incl. "z"
        # A single global cut low enough for the triangles (0.25) would also
        # keep the clique's 0.27 edges.
        assert H["p"]["s"]["ds_weight"] > H["c"]["d"]["ds_weight"]
        # Same answer as scoring each component on its own.
        for comp in nx.connected_components(G):
            Hc = doubly_stochastic_filter(G.subgraph(comp).copy())
            assert _kept(Hc, "ds_keep") == {e for e in expected if e <= frozenset(comp)}

    def test_zero_weight_edges_are_not_links(self):
        G = _ds_graph(DS_TWO_TRIANGLES[:-2])  # two triangles, no links between
        G.add_edge("c", "d", weight=0.0)
        H = doubly_stochastic_filter(G)
        assert H["c"]["d"]["ds_weight"] == 0.0
        assert H["c"]["d"]["ds_keep"] is False
        assert len(_kept(H, "ds_keep")) == 6

    # Isolated nodes only (nx.empty_graph(3)): see test_api_contract.py.

    def test_insertion_order_independent(self):
        edges = DS_TWO_TRIANGLES + DS_CLIQUE + [("x", "y", 2.0)]
        expected = _kept(doubly_stochastic_filter(_ds_graph(edges)), "ds_keep")
        for seed in range(5):
            rng = random.Random(seed)
            shuffled = [
                (v, u, w) if rng.random() < 0.5 else (u, v, w) for u, v, w in edges
            ]
            rng.shuffle(shuffled)
            nodes = sorted({n for e in edges for n in e[:2]})
            rng.shuffle(nodes)
            G = _ds_graph(shuffled, nodes=nodes)
            assert _kept(doubly_stochastic_filter(G), "ds_keep") == expected, seed


class TestHBackbone:
    def test_all_weights_below_one(self):
        """Regression: h = 0 used to keep every edge (weight >= 0)."""
        G = nx.barbell_graph(4, 0)
        nx.set_edge_attributes(G, 0.5, "weight")
        H = h_backbone(G)
        kept = _kept(H, "h_backbone_keep")
        assert len(kept) < G.number_of_edges()
        # Only the h-bridge part remains: the bridge and the edges into it.
        assert kept == {frozenset((3, 4))} | {frozenset((i, 3)) for i in range(3)} | {
            frozenset((4, j)) for j in range(5, 8)
        }

    def test_bridge_values_and_strength_part(self):
        G = nx.barbell_graph(4, 0)
        nx.set_edge_attributes(G, 0.5, "weight")
        G[0][1]["weight"] = 10.0
        H = h_backbone(G)
        # bridge = ordered-pair edge betweenness / N
        assert H[3][4]["h_bridge"] == pytest.approx(2 * 16 / 8)
        assert H[0][3]["h_bridge"] == pytest.approx(2 * 5 / 8)
        assert H[0][1]["h_bridge"] == pytest.approx(2 * 1 / 8)
        assert H[0][1]["h_backbone_keep"] is True  # h-strength = 1
        assert H[1][2]["h_backbone_keep"] is False
        assert len(_kept(H, "h_backbone_keep")) == 8

    def test_star_known(self):
        star = nx.Graph()
        star.add_weighted_edges_from([(0, 1, 5.0), (0, 2, 3.0), (0, 3, 1.0)])
        # h_s = 2 -> edges with weight >= 2; bridges are 6/4 = 1.5 -> h_b = 1
        H = h_backbone(star)
        assert all(k for *_, k in H.edges(data="h_backbone_keep"))
        assert H[0][1]["h_bridge"] == pytest.approx(1.5)


class TestModularityBackbone:
    # The pinned Les Misérables count (seed=42) is in test_les_miserables.py.

    def test_seed_reproducible(self, karate):
        v1 = nx.get_node_attributes(modularity_backbone(karate, seed=3), "vitality")
        v2 = nx.get_node_attributes(modularity_backbone(karate, seed=3), "vitality")
        assert v1 == v2
        v3 = nx.get_node_attributes(
            modularity_backbone(karate, seed=random.Random(3)), "vitality"
        )
        assert set(v3) == set(v1)

    def test_zero_total_weight(self):
        G = nx.path_graph(3)
        nx.set_edge_attributes(G, 0.0, "weight")
        H = modularity_backbone(G, seed=1)
        assert set(nx.get_node_attributes(H, "vitality").values()) == {0.0}
        assert all(k for *_, k in H.edges(data="modularity_keep"))  # all tied

    def test_hand_computed_barbell(self):
        # Two triangles joined by the edge (2, 3).  Q = 6/7 - 2 * 7**2 / 14**2.
        # Without node 2: 4 edges, all internal, degree sums 2 and 6.
        # Without node 0: 5 edges, 4 internal, degree sums 3 and 7.
        Q = 6 / 7 - 1 / 2
        bridge = Q - (1 - (2**2 + 6**2) / 8**2)
        corner = Q - (4 / 5 - (3**2 + 7**2) / 10**2)
        H = modularity_backbone(nx.barbell_graph(3, 0), seed=1, fraction=0.3)
        expected = dict.fromkeys((0, 1, 4, 5), corner) | {2: bridge, 3: bridge}
        assert dict(H.nodes(data="vitality")) == pytest.approx(expected)
        assert bridge < 0 < corner
        # floor(0.3 * 6) = 1 node, but the four corners tie and stay together.
        kept = {frozenset((0, 1)), frozenset((4, 5))}
        assert _kept(H, "modularity_keep") == kept

    def test_vitality_matches_brute_force(self):
        # Q(G, C) - Q(G - i, C - i) from NetworkX's modularity, for arbitrary
        # partitions of weighted graphs with self-loops, isolated nodes, zero
        # and missing weights, and nodes that carry all of the weight.
        def modularity(G, partition):
            if G.size(weight="weight") == 0:
                return 0.0
            return nx.community.modularity(G, [c for c in partition if c])

        graphs = [nx.star_graph(4), nx.empty_graph(2)]
        graphs[0].add_node("isolated")
        graphs[1].add_edge(0, 0, weight=2.0)
        for seed in range(150):
            rng = random.Random(seed)
            G = nx.gnp_random_graph(rng.randint(2, 12), rng.random(), seed=seed)
            for u, v in list(G.edges()):
                w = rng.choice([rng.uniform(0.01, 9), rng.randint(0, 5), None, 1e6])
                if w is not None:
                    G[u][v]["weight"] = w
            loops = [v for v in G if rng.random() < 0.2]
            G.add_weighted_edges_from((v, v, rng.uniform(0, 6)) for v in loops)
            graphs.append(G)
        checked = 0
        for k, G in enumerate(graphs):
            if G.size(weight="weight") == 0:
                continue
            rng = random.Random(k)
            label = {v: rng.randrange(3) for v in G}
            partition = [{v for v in G if label[v] == c} for c in range(3)]
            partition = [c for c in partition if c]
            got = structural._modularity_vitality(G, partition, "weight")
            for i in G:
                rest = G.subgraph(set(G) - {i})
                expected = modularity(G, partition) - modularity(
                    rest, [c - {i} for c in partition]
                )
                assert got[i] == pytest.approx(expected, abs=1e-9), (k, i)
            checked += 1
        assert checked > 100

    def test_ranks_by_absolute_vitality(self, les_miserables_weighted):
        G = les_miserables_weighted
        for fraction, n_keep in ((0.3, 23), (0.2, 15), (0.001, 1)):
            H = modularity_backbone(G, seed=42, fraction=fraction)
            size = {v: abs(x) for v, x in H.nodes(data="vitality")}
            top = sorted(size, key=size.get, reverse=True)
            assert size[top[n_keep - 1]] > size[top[n_keep]] + 1e-9  # no tie
            kept = {frozenset(e) for e in G.subgraph(top[:n_keep]).edges()}
            assert _kept(H, "modularity_keep") == kept, fraction
        # Community bridges (negative vitality) are kept like hubs.
        H = modularity_backbone(G, seed=42)
        vitality = nx.get_node_attributes(H, "vitality")
        assert any(
            min(vitality[u], vitality[v]) < 0
            for u, v, k in H.edges(data="modularity_keep")
            if k
        )
        H = modularity_backbone(G, seed=42, fraction=1.0)
        assert all(k for *_, k in H.edges(data="modularity_keep"))

    def test_order_independent_given_the_partition(self, karate, monkeypatch):
        partition = nx.community.louvain_communities(karate, seed=1)
        monkeypatch.setattr(
            nx.community, "louvain_communities", lambda *args, **kwargs: partition
        )
        for fraction in (0.1, 0.3, 0.5, 0.8):
            expected = _kept(
                modularity_backbone(karate, fraction=fraction), "modularity_keep"
            )
            for seed in range(5):
                rng = random.Random(seed)
                edges = list(karate.edges(data=True))
                rng.shuffle(edges)
                G = nx.Graph()
                G.add_nodes_from(rng.sample(list(karate), len(karate)))
                G.add_edges_from((v, u, d) for u, v, d in edges)
                H = modularity_backbone(G, fraction=fraction)
                assert _kept(H, "modularity_keep") == expected, (fraction, seed)

    def test_invalid_fraction_raises(self, karate):
        for bad in (0.0, -0.1, 1.5, float("nan")):
            with pytest.raises(ValueError, match="fraction"):
                modularity_backbone(karate, fraction=bad)


class TestPMFG:
    def test_maximal_planar_on_complete_graph(self):
        # Equal weights (all ties) and random weights of either sign.
        for seed in (None, 2):
            G = nx.complete_graph(10)
            rng = random.Random(seed)
            for u, v in G.edges():
                G[u][v]["weight"] = 1.0 if seed is None else rng.uniform(-1, 1)
            backbone = boolean_filter(planar_maximally_filtered_graph(G), "pmfg_keep")
            assert backbone.number_of_edges() == 3 * (10 - 2), seed
            assert nx.check_planarity(backbone)[0], seed

    def test_small_graph(self, weighted_triangle):
        G = nx.Graph()
        G.add_edge(0, 1, weight=1.0)
        assert planar_maximally_filtered_graph(G)[0][1]["pmfg_keep"] is True
        H = planar_maximally_filtered_graph(weighted_triangle)
        assert all(k for *_, k in H.edges(data="pmfg_keep"))


def test_maximum_spanning_tree_selects_heaviest_edges():
    G = nx.Graph()
    G.add_weighted_edges_from([(0, 1, 5.0), (1, 2, 3.0), (0, 2, 1.0)])
    backbone = boolean_filter(maximum_spanning_tree_backbone(G), "mst_keep")
    assert {frozenset(e) for e in backbone.edges()} == {
        frozenset((0, 1)),
        frozenset((1, 2)),
    }


# ---------------------------------------------------------------------------
# Regressions of #154
# ---------------------------------------------------------------------------


def test_mixed_int_and_numpy_int_labels():
    # NetworkX treats 1 and np.int64(1) as one node but stores the object it
    # was given, so an edge can be (1, np.int64(2)) from one end and
    # (2, np.int64(1)) from the other.
    np = pytest.importorskip("numpy")
    P = nx.Graph()
    P.add_nodes_from(range(34))
    P.add_weighted_edges_from(nx.karate_club_graph().edges(data="weight"))
    G = nx.Graph()
    G.add_nodes_from(range(34))
    for (u, v), w in zip(
        np.array(P.edges()), nx.get_edge_attributes(P, "weight").values()
    ):
        G.add_edge(u, v, weight=w)
    assert nx.utils.graphs_equal(G, P)
    scorers = [
        global_sparsification,
        edge_betweenness_filter,
        strongest_n_ties,
        primary_linkage_analysis,
        high_salience_skeleton,
        metric_backbone,
        ultrametric_backbone,
        h_backbone,
        planar_maximally_filtered_graph,
        maximum_spanning_tree_backbone,
    ]
    wrong = [f.__name__ for f in scorers if not nx.utils.graphs_equal(f(G), f(P))]
    assert not wrong


def test_self_loops_take_no_slot_in_linkage():
    # "a" and "b" send most of their weight to themselves, as in a commuting
    # matrix; their strongest link to another node must still be found.
    G = nx.DiGraph()
    G.add_weighted_edges_from(
        [("a", "a", 100), ("a", "b", 5), ("a", "c", 1), ("b", "b", 90), ("b", "a", 7)]
    )
    kept = {("a", "b"), ("b", "a")}
    H = strongest_n_ties(G)
    assert {(u, v) for u, v, k in H.edges(data="strongest_n_ties_keep") if k} == kept
    H = primary_linkage_analysis(G)
    assert {(u, v) for u, v, k in H.edges(data="primary_linkage_keep") if k} == kept
    U = nx.Graph()
    U.add_weighted_edges_from([(0, 0, 9), (0, 1, 1), (1, 2, 3), (3, 3, 1)])
    links = {frozenset((0, 1)), frozenset((1, 2))}
    assert _kept(strongest_n_ties(U), "strongest_n_ties_keep") == links
    assert _kept(primary_linkage_analysis(U), "primary_linkage_keep") == links


def test_pmfg_ignores_self_loops():
    G = nx.complete_graph(6)
    for i, (u, v) in enumerate(G.edges()):
        G[u][v]["weight"] = 1 + i / 100
    expected = _kept(planar_maximally_filtered_graph(G), "pmfg_keep")
    assert len(expected) == 3 * (6 - 2)
    G.add_weighted_edges_from([(u, u, 10.0) for u in range(6)])
    assert _kept(planar_maximally_filtered_graph(G), "pmfg_keep") == expected


def test_pmfg_accepts_non_string_attribute_keys(weighted_triangle):
    weighted_triangle[0][1][5] = "x"
    H = planar_maximally_filtered_graph(weighted_triangle)
    assert all(k for *_, k in H.edges(data="pmfg_keep"))


def test_edge_betweenness_leaves_out_nonpositive_edges():
    # Without its middle edge the path 0-1-2-3 is two components of one edge:
    # each edge carries 1 of the 6 node pairs.
    for w in (0.0, -2.0):
        for graph, per_pair in ((nx.Graph, 6), (nx.DiGraph, 12)):
            G = graph()
            G.add_weighted_edges_from([(0, 1, 1.0), (1, 2, w), (2, 3, 1.0)])
            scores = nx.get_edge_attributes(
                edge_betweenness_filter(G), "edge_betweenness"
            )
            assert scores == pytest.approx(
                {(0, 1): 1 / per_pair, (1, 2): 0.0, (2, 3): 1 / per_pair}
            )
    # A directed edge left out must not get the score of its reverse.
    G = nx.DiGraph()
    G.add_weighted_edges_from([(0, 1, 1.0), (1, 0, 0.0)])
    H = edge_betweenness_filter(G)
    assert H[0][1]["edge_betweenness"] == 0.5
    assert H[1][0]["edge_betweenness"] == 0.0


def test_salience_with_extreme_weight_ratios():
    # 1 + 1e-17 == 1, so "a" and "b" are equally far from "r".  Every edge of
    # a path is in every shortest-path tree.
    G = nx.Graph()
    G.add_weighted_edges_from([("r", "a", 1.0), ("a", "b", 1e17), ("b", "c", 1e17)])
    saliences = [s for *_, s in high_salience_skeleton(G).edges(data="salience")]
    assert saliences == pytest.approx([1.0, 1.0, 1.0])
    # A direct edge to "b" makes both ends of the short edge real children.
    G.add_edge("r", "b", weight=1.0)
    total = sum(s for *_, s in high_salience_skeleton(G).edges(data="salience"))
    assert total == pytest.approx(3.0)


def test_ds_weight_does_not_underflow():
    # Both entries of D for the light edge are about 1e-200, which a float can
    # hold, but their product cannot.
    G = nx.complete_graph(4)
    nx.set_edge_attributes(G, 1.0, "weight")
    G[0][1]["weight"] = 1e-200
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        H = doubly_stochastic_filter(G, max_iter=5)
    assert 1e-202 < H[0][1]["ds_weight"] < 1e-198


def test_fraction_of_edges_is_safe_from_rounding():
    # #153: 0.07 * 100 is 7.000000000000001 and kept 8 edges.
    G = nx.path_graph(101)
    nx.set_edge_attributes(G, {e: i + 1 for i, e in enumerate(G.edges)}, "weight")
    for scorer, flag in (
        (nb.global_sparsification, "global_sparsification_keep"),
        (nb.edge_betweenness_filter, "edge_betweenness_keep"),
    ):
        for pct in range(1, 101):
            H = scorer(G, s=pct / 100)
            kept = sum(keep for *_, keep in H.edges(data=flag))
            assert kept == pct, (scorer.__name__, pct)
        # Other shares still round up.
        H = scorer(G, s=0.0701)
        assert sum(keep for *_, keep in H.edges(data=flag)) == 8


def test_modularity_backbone_small_numpy_weights(request):
    # #153: NetworkX sums degrees in the weights' own type, so uint8 and int8
    # weights wrapped around.
    if request.config.nx_test_backend:
        pytest.skip("the backend test harness rejects NumPy scalar attributes")
    np = pytest.importorskip("numpy")
    G = nx.karate_club_graph()
    for i, (*_, d) in enumerate(G.edges(data=True)):
        d["weight"] = 40 + 7 * i % 80
    want = nb.modularity_backbone(G, seed=1)
    for dtype in (np.uint8, np.int8, np.float16):
        N = G.copy()
        for *_, d in N.edges(data=True):
            d["weight"] = dtype(d["weight"])
        got = nb.modularity_backbone(N, seed=1)
        assert dict(got.nodes.items()) == dict(want.nodes.items()), dtype
        assert dict(got.edges.items()) == dict(want.edges.items()), dtype
        assert all(type(w) is dtype for *_, w in got.edges(data="weight"))


# ---------------------------------------------------------------------------
# s-core (Eidsaa & Almaas 2013)
# ---------------------------------------------------------------------------


def _s_core_by_removal(nodes, weights, s, rng):
    """Remove one node of strength <= *s* at a time, in random order.

    *weights* maps node pairs to exact numbers; strengths are summed afresh
    after every removal.
    """
    left = set(nodes)
    while True:
        strength = dict.fromkeys(left, 0)
        for (u, v), w in weights.items():
            if u in left and v in left and u != v:
                strength[u] += w
                strength[v] += w
        weak = [v for v in nodes if v in left and strength[v] <= s]
        if not weak:
            return left
        left.remove(rng.choice(weak))


class TestSCoreBackbone:
    def test_unit_weights_give_core_numbers(self, karate):
        graphs = [
            karate,
            nx.les_miserables_graph(),
            nx.gnp_random_graph(60, 0.08, seed=1),  # disconnected
            nx.gnp_random_graph(40, 0.1, seed=2, directed=True),
        ]
        for G in graphs:
            nx.set_edge_attributes(G, 1, "one")
            H = s_core_backbone(G, weight="one")
            want = nx.core_number(G)
            assert dict(H.nodes(data="s_core")) == want
            for s in range(max(want.values()) + 1):  # strict: s is (s + 1)
                H = s_core_backbone(G, s=s, weight="one")
                core = {v for v, keep in H.nodes(data="s_core_keep") if keep}
                assert core == set(nx.k_core(G, s + 1))

    def test_matches_repeated_removal(self):
        # Weights in tenths: floats for the method, exact fractions here, so
        # ties and thresholds that floats blur are decided correctly.
        rng = random.Random(0)
        for trial in range(30):
            directed = trial % 3 == 0
            G = nx.gnp_random_graph(12, 0.35, seed=trial, directed=directed)
            exact = {e: Fraction(rng.randint(0, 12), 10) for e in G.edges()}
            nx.set_edge_attributes(G, {e: float(w) for e, w in exact.items()}, "weight")
            scores = dict(s_core_backbone(G).nodes(data="s_core"))
            for tenths in range(60):
                s = Fraction(tenths, 10)
                core = _s_core_by_removal(G, exact, s, rng)
                H = s_core_backbone(G, s=float(s))
                assert dict(H.nodes(data="s_core")) == scores
                for v, keep in H.nodes(data="s_core_keep"):
                    assert keep is (v in core), (trial, tenths, v)
                assert _kept(H, "s_core_keep") == {
                    frozenset(e) for e in G.subgraph(core).edges()
                }
            # Every score is a threshold at which the node is just removed.
            for v, c in scores.items():
                assert c * 10 == pytest.approx(round(c * 10), abs=1e-9)
                s = Fraction(round(c * 10), 10)
                assert v not in _s_core_by_removal(G, exact, s, rng)
                below = s - Fraction(1, 1000)
                assert c == 0 or v in _s_core_by_removal(G, exact, below, rng)

    def test_score_is_the_best_minimum_strength(self):
        # Exhaustive search over all node sets, with real-valued weights.
        rng = random.Random(3)
        for seed in range(5):
            G = nx.gnp_random_graph(8, 0.6, seed=seed)
            for *_, d in G.edges(data=True):
                d["weight"] = rng.lognormvariate(0, 2)
            best = dict.fromkeys(G, 0.0)
            for size in range(2, len(G) + 1):
                for nodes in itertools.combinations(G, size):
                    low = min(x for _, x in G.subgraph(nodes).degree(weight="weight"))
                    for v in nodes:
                        best[v] = max(best[v], low)
            H = s_core_backbone(G)
            assert dict(H.nodes(data="s_core")) == pytest.approx(best, rel=1e-12)
            for u, v, c in H.edges(data="s_core"):
                assert c == min(H.nodes[u]["s_core"], H.nodes[v]["s_core"])

    def test_threshold_is_strict_and_safe_from_rounding(self):
        G = nx.complete_graph(4)  # strength 0.1 + 0.1 + 0.1 = 0.30000000000000004
        nx.set_edge_attributes(G, 0.1, "weight")
        for s, kept in ((0.3, 0), (0.29, 6), (0.31, 0)):
            H = s_core_backbone(G, s=s)
            assert len(_kept(H, "s_core_keep")) == kept, s
        assert s_core_backbone(G).nodes[0]["s_core"] == pytest.approx(0.3)
        # The k-core convention keeps a score equal to the threshold.
        c = s_core_backbone(G).nodes[0]["s_core"]
        B = threshold_filter(s_core_backbone(G), "s_core", c, mode="above")
        assert B.number_of_edges() == 6

    def test_no_rounding_error_builds_up(self):
        # The hub of a star loses its 200 links one by one, weakest first, and
        # must end with exactly the weight of the last one.
        G = nx.star_graph(200)
        nx.set_edge_attributes(G, {e: 0.1 * e[1] for e in G.edges()}, "weight")
        H = s_core_backbone(G)
        for leaf in range(1, 201):
            assert H.nodes[leaf]["s_core"] == 0.1 * leaf
        assert H.nodes[0]["s_core"] == 0.1 * 200

    def test_order_does_not_matter(self):
        G = nx.gnp_random_graph(50, 0.2, seed=1)
        rng = random.Random(1)
        for *_, d in G.edges(data=True):
            d["weight"] = rng.random()
        want = dict(s_core_backbone(G).nodes(data="s_core"))
        # Exactly equal, not only up to rounding.
        assert dict(s_core_backbone(_reversed_rebuild(G)).nodes(data="s_core")) == want

    def test_self_loops_isolates_and_directions(self):
        G = nx.Graph()
        G.add_weighted_edges_from([(0, 1, 2), (1, 1, 50), (2, 2, 9), (3, 4, 0)])
        G.add_node(5)
        H = s_core_backbone(G, s=0)
        assert dict(H.nodes(data="s_core")) == {0: 2, 1: 2, 2: 0, 3: 0, 4: 0, 5: 0}
        assert [v for v, k in H.nodes(data="s_core_keep") if k] == [0, 1]
        # A loop on a kept node belongs to the subgraph among kept nodes.
        assert _kept(H, "s_core_keep") == {frozenset((0, 1)), frozenset((1,))}
        # Directed: links in both directions add up.
        D = nx.DiGraph()
        D.add_weighted_edges_from([(0, 1, 2), (1, 0, 3), (1, 2, 1), (0, 2, 2)])
        U = nx.Graph()
        U.add_weighted_edges_from([(0, 1, 5), (1, 2, 1), (0, 2, 2)])
        assert dict(s_core_backbone(D).nodes(data="s_core")) == dict(
            s_core_backbone(U).nodes(data="s_core")
        )

    def test_s(self, weighted_triangle):
        H = s_core_backbone(weighted_triangle)
        assert all("s_core_keep" not in d for *_, d in H.edges(data=True))
        assert all("s_core_keep" not in d for _, d in H.nodes(data=True))
        for bad in (-1, float("nan"), float("inf")):
            with pytest.raises(ValueError, match="non-negative"):
                s_core_backbone(weighted_triangle, s=bad)
