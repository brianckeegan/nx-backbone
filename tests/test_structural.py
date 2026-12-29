"""Known-answer and regression tests for nx_backbone.structural.

Shared behavior (attributes, weight validation, directed/multigraph
rejection, empty graphs, mixed labels, no input mutation) is covered by
``test_api_contract.py``.
"""

import contextlib
import itertools
import math
import random
import warnings
from fractions import Fraction
from functools import partial
from types import SimpleNamespace

import networkx as nx
import numpy as np
import pytest

import nx_backbone as nb
from nx_backbone import (
    _paths,
    boolean_filter,
    doubly_stochastic_filter,
    edge_betweenness_filter,
    effective_resistance_sparsifier,
    glab_filter,
    global_sparsification,
    global_threshold_filter,
    h_backbone,
    high_salience_skeleton,
    hybrid,
    local_scaling_backbone,
    maximum_spanning_tree_backbone,
    metric_backbone,
    modularity_backbone,
    node_degree_filter,
    orthogonal_mst_backbone,
    planar_maximally_filtered_graph,
    primary_linkage_analysis,
    s_core_backbone,
    spanner_backbone,
    strongest_n_ties,
    structural,
    threshold_filter,
    triangulated_maximally_filtered_graph,
    ultrametric_backbone,
)
from nx_backbone.structural import _heaviest_tetrahedron


def _kept(H, attr):
    return {frozenset((u, v)) for u, v, keep in H.edges(data=attr) if keep}


def _pairs(H, attr):
    """Kept edges as ordered pairs if *H* is directed, else as frozensets."""
    if not H.is_directed():
        return _kept(H, attr)
    return {(u, v) for u, v, keep in H.edges(data=attr) if keep}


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
        (strongest_n_ties, {"rule": "mutual"}),
        (global_sparsification, {"s": 0.0}),
        (edge_betweenness_filter, {"s": 1.5}),
        (node_degree_filter, {"min_degree": -1}),
        (spanner_backbone, {"stretch": 0.99}),
        (spanner_backbone, {"stretch": math.nan}),
        (spanner_backbone, {"stretch": "2"}),
        (spanner_backbone, {"stretch": None}),
        (spanner_backbone, {"stretch": True}),
    ]:
        with pytest.raises(ValueError):
            func(weighted_triangle, **kwargs)


def test_weight_beyond_the_float_range_raises():
    G = nx.Graph([(0, 1, {"weight": 10**400}), (1, 2, {"weight": 1})])
    for method in (nb.strongest_n_ties, nb.metric_backbone, nb.h_backbone):
        with pytest.raises(nx.NetworkXError, match="too large for a float"):
            method(G)


def test_custom_weight_name():
    G = nx.Graph()
    G.add_edge(0, 1, strength=2.0)
    G.add_edge(1, 2, strength=1.0)
    H = metric_backbone(G, weight="strength")
    assert all(keep for *_, keep in H.edges(data="metric_keep"))


def test_nan_cutoffs_raise(weighted_triangle):
    with pytest.raises(ValueError, match="n must be >= 1"):
        nb.strongest_n_ties(weighted_triangle, n=math.nan)
    with pytest.raises(ValueError, match="min_degree must be >= 0"):
        nb.node_degree_filter(weighted_triangle, min_degree=math.nan)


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
        H = strongest_n_ties(U, n=1, weight=None)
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

    def test_strongest_n_ties_both_directed(self, digraph):
        # Every node's strongest out-edge is also its target's strongest in-edge.
        def both(D, n):
            H = strongest_n_ties(D, n=n, rule="both")
            return {(u, v) for u, v, k in H.edges(data="strongest_n_ties_keep") if k}

        assert both(digraph, 1) == {("a", "b"), ("b", "c"), ("c", "a")}
        # A stronger in-edge of c displaces b -> c, although it stays b's
        # strongest out-edge, which is all that "either" looks at.
        digraph.add_edge("d", "c", weight=9)
        assert both(digraph, 1) == {("a", "b"), ("d", "c"), ("c", "a")}
        H = strongest_n_ties(digraph, n=1)
        assert H["b"]["c"]["strongest_n_ties_keep"] is True

    def test_strongest_n_ties_both_limits_hubs(self):
        # Every leaf selects the hub; the hub selects its two strongest.
        G = nx.star_graph(6)
        for v in range(1, 7):
            G[0][v]["weight"] = v
        assert len(_kept(strongest_n_ties(G, n=2), "strongest_n_ties_keep")) == 6
        H = strongest_n_ties(G, n=2, rule="both")
        assert _kept(H, "strongest_n_ties_keep") == {
            frozenset((0, 5)),
            frozenset((0, 6)),
        }

    def test_strongest_n_ties_rules_match_brute_force(self):
        # Oracle: v selects edge e if fewer than n of the other edges at v
        # (out-edges of the source, in-edges of the target) are heavier.
        def selects(edges, e, end, n, directed):
            x = e[end]
            rivals = [
                f
                for f in edges
                if f != e and (f[end] == x if directed else x in f) and f[0] != f[1]
            ]
            return sum(edges[f] > edges[e] for f in rivals) < n

        rng = random.Random(168)
        kept_counts = {"either": 0, "both": 0}
        for trial in range(120):
            directed = trial % 2 == 1
            size = rng.randint(2, 11)
            n = rng.randint(1, 4)
            G = nx.gnp_random_graph(size, rng.random(), seed=trial, directed=directed)
            G.add_edges_from((v, v) for v in range(size) if rng.random() < 0.2)
            # Labels of mixed types; few distinct weights on 2 of 3 graphs.
            G = nx.relabel_nodes(G, {0: "0", 1: (1, "x"), 2: 2.5})
            for *_, d in G.edges(data=True):
                d["weight"] = rng.randint(-1, 3) if trial % 3 else rng.random()
            edges = {(u, v): w for u, v, w in G.edges(data="weight")}
            for rule in ("either", "both"):
                expected = set()
                for u, v in edges:
                    if u == v:
                        continue
                    source = selects(edges, (u, v), 0, n, directed)
                    target = selects(edges, (u, v), 1, n, directed)
                    if rule == "both":
                        keep = source and target
                    else:
                        keep = source or (target and not directed)
                    if keep:
                        expected.add((u, v))
                H = strongest_n_ties(G, n=n, rule=rule)
                kept = {e for e in H.edges if H.edges[e]["strongest_n_ties_keep"]}
                assert kept == expected, (trial, rule)
                kept_counts[rule] += len(kept)
                # Neither node nor edge order matters.
                R = G.__class__()
                R.add_nodes_from(reversed(list(G)))
                R.add_edges_from(
                    (u, v, d) if directed else (v, u, d)
                    for u, v, d in reversed(list(G.edges(data=True)))
                )
                S = strongest_n_ties(R, n=n, rule=rule)
                assert all(
                    S.edges[e]["strongest_n_ties_keep"] == (e in expected)
                    for e in edges
                ), (trial, rule)
                if rule == "either":
                    either = expected
                    continue
                assert expected <= either
                if trial % 3 == 0:  # no ties
                    B = nx.DiGraph(list(expected)) if directed else nx.Graph(expected)
                    degrees = [B.out_degree, B.in_degree] if directed else [B.degree]
                    assert all(d <= n for deg in degrees for _, d in deg())
        assert 0 < kept_counts["both"] < kept_counts["either"]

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
            H = edge_betweenness_filter(G, s=0.5, weight=None)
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
        H = edge_betweenness_filter(nx.barbell_graph(3, 0), s=0.1, weight=None)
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


def test_weights_stored_as_text_are_compared_as_numbers():
    ties = [("a", "b", 10), ("a", "c", 2), ("b", "c", 9), ("c", "d", 30)]
    G, text = nx.Graph(), nx.Graph()
    G.add_weighted_edges_from(ties)
    text.add_weighted_edges_from((u, v, str(w)) for u, v, w in ties)
    for method, key in (
        (nb.strongest_n_ties, "strongest_n_ties_keep"),
        (nb.global_sparsification, "global_sparsification_keep"),
        (nb.primary_linkage_analysis, "primary_linkage_keep"),
        (partial(nb.global_threshold_filter, threshold=9), "global_threshold_keep"),
        (nb.maximum_spanning_tree_backbone, "mst_keep"),
        (partial(nb.modularity_backbone, seed=1), "modularity_keep"),
    ):
        expected = list(method(G).edges(data=key))
        scored = method(text)
        assert list(scored.edges(data=key)) == expected, key
        assert scored["a"]["b"]["weight"] == "10", key  # the input is not changed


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


class TestSpanner:
    @staticmethod
    def _random_graphs(count, seed=0):
        """Sparse to dense, connected or not, with and without tied weights."""
        for i in range(count):
            rng = random.Random(f"{seed}-{i}")
            G = nx.gnp_random_graph(
                rng.randint(2, 20),
                rng.choice([0.08, 0.2, 0.5]),
                seed=i,
                directed=i % 2 == 1,
            )
            for u, v in G.edges():
                w = rng.randint(1, 3) if i % 4 < 2 else rng.lognormvariate(0, 1)
                G[u][v].update(weight=w, length=1 / w)
            yield G

    @staticmethod
    def _greedy(G, stretch):
        """Algorithm 2 of Ahmed et al. (2020), with unlimited searches."""

        def order(edge):
            u, v, d = edge
            pair = (str(u), str(v))
            if not G.is_directed():
                pair = tuple(sorted(pair, reverse=True))
            return d["length"], pair

        S = G.__class__()
        S.add_nodes_from(G)
        for u, v, d in sorted(G.edges(data=True), key=order):
            limit = stretch * d["length"] * (1 + 1e-9)
            if (
                not nx.has_path(S, u, v)
                or nx.dijkstra_path_length(S, u, v, "length") > limit
            ):
                S.add_edge(u, v, **d)
        return S

    def test_matches_literal_greedy_and_keeps_its_guarantee(self):
        # The guarantee is checked over all pairs with NetworkX's Dijkstra.
        for G in self._random_graphs(120):
            full = dict(nx.all_pairs_dijkstra_path_length(G, weight="length"))
            for stretch in (1, 1.3, 2, 3, math.inf):
                B = boolean_filter(spanner_backbone(G, stretch), "spanner_keep")
                assert nx.utils.graphs_equal(
                    nx.create_empty_copy(B), nx.create_empty_copy(G)
                )
                expected = self._greedy(G, stretch)
                assert all(expected.has_edge(u, v) for u, v in B.edges())
                assert B.number_of_edges() == expected.number_of_edges()
                for u, dist in nx.all_pairs_dijkstra_path_length(B, weight="length"):
                    assert dist.keys() == full[u].keys()
                    for v, d in dist.items():
                        assert d <= stretch * full[u][v] * (1 + 1e-8) or u == v

    def test_between_metric_backbone_and_spanning_forest(self):
        for G in self._random_graphs(120, seed=1):
            if G.is_directed():
                continue
            exact = _kept(spanner_backbone(G, 1), "spanner_keep")
            metric = _kept(metric_backbone(G), "metric_keep")
            assert exact <= metric
            if len({w for *_, w in G.edges(data="weight")}) > 3:  # no ties
                assert exact == metric
            forest = boolean_filter(spanner_backbone(G, math.inf), "spanner_keep")
            assert nx.is_forest(forest)
            assert nx.number_connected_components(
                forest
            ) == nx.number_connected_components(G)
            assert math.isclose(
                forest.size("weight"), nx.maximum_spanning_tree(G).size("weight")
            )

    def test_no_short_cycles_and_smaller_than_networkx_spanner(self):
        G = nx.gnp_random_graph(60, 0.4, seed=3)
        rng = random.Random(0)
        for u, v in G.edges():
            w = rng.lognormvariate(0, 1)
            G[u][v].update(weight=w, length=1 / w)
        for k in (2, 3):
            t = 2 * k - 1
            B = boolean_filter(spanner_backbone(G, t), "spanner_keep")
            assert nx.girth(B) > 2 * k
            other = nx.spanner(G, t, weight="length", seed=0)
            assert B.number_of_edges() < other.number_of_edges() / 2

    def test_directed_distances(self):
        # Every edge goes from one side to the other: none can be replaced.
        G = nx.DiGraph((i, 10 + j) for i in range(4) for j in range(4))
        nx.set_edge_attributes(G, 1, "weight")
        H = spanner_backbone(G, math.inf)
        assert all(keep for *_, keep in H.edges(data="spanner_keep"))
        # The way back does not replace an edge.
        G = nx.DiGraph()
        G.add_weighted_edges_from([(0, 1, 2), (1, 2, 2), (0, 2, 1), (2, 0, 1)])
        H = spanner_backbone(G, 1)
        assert [e[:2] for e in H.edges(data="spanner_keep") if not e[2]] == [(0, 2)]

    def test_ties_and_rounding(self):
        # A path exactly as long as the limit replaces the edge, also when
        # rounding makes it longer: 0.1 + 0.2 > 0.3 in floating point.
        G = nx.Graph()
        G.add_edge(0, 1, weight=1 / 0.1)
        G.add_edge(1, 2, weight=1 / 0.2)
        G.add_edge(0, 2, weight=1 / 0.3)
        assert _kept(spanner_backbone(G, 1), "spanner_keep") == {
            frozenset((0, 1)),
            frozenset((1, 2)),
        }
        # Of three equal edges the one with the largest labels goes.
        T = nx.cycle_graph(3)
        nx.set_edge_attributes(T, 1, "weight")
        T.add_edge(0, 0, weight=9)
        H = spanner_backbone(T, 2)
        assert H[2][1]["spanner_keep"] is False
        assert H[0][0]["spanner_keep"] is False  # self-loop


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


class TestLocalScaling:
    @staticmethod
    def _random(seed, directed):
        rng = random.Random(seed)
        G = nx.gnp_random_graph(12, rng.uniform(0.1, 0.9), seed=seed, directed=directed)
        # Few distinct weights, so that many edges tie at a node's cutoff.
        for *_, d in G.edges(data=True):
            d["weight"] = rng.choice([0.1, 0.3, 0.7, 1, 2, 4, 9])
        return G

    @pytest.mark.parametrize("directed", [False, True])
    def test_matches_exact_arithmetic(self, directed):
        # The definition with fractions: s >= 1 iff w^2 >= w_(k)(u) w_(k)(v).
        for seed in range(40):
            G = self._random(seed, directed)
            weights = nx.to_dict_of_dicts(G, edge_data=None)
            k = 1 + seed % 5
            H = local_scaling_backbone(G, k=k)

            def scale(values, k=k):
                values = sorted(map(Fraction, values), reverse=True)
                return values[k - 1] if len(values) >= k else values[-1]

            for u, v, d in H.edges(data=True):
                out = [x["weight"] for x in weights[u].values()]
                into = [weights[a][b]["weight"] for a, b in G.edges if b == v]
                if not directed:
                    into = [x["weight"] for x in weights[v].values()]
                ratio = Fraction(d["weight"]) ** 2 / (scale(out) * scale(into))
                assert d["local_scale"] == pytest.approx(math.sqrt(ratio))
                if abs(ratio - 1) > 1e-9:  # 0.3 * 0.3 against 0.1 * 0.9 and the like
                    assert d["local_scale_keep"] is (ratio > 1)
                else:
                    assert d["local_scale"] == 1.0 and d["local_scale_keep"] is True

    def test_lies_between_the_strongest_ties_rules(self):
        strict = 0
        for seed in range(40):
            for directed in (False, True):
                G = self._random(seed, directed)
                keep = _pairs(local_scaling_backbone(G, k=3), "local_scale_keep")
                both, either = (
                    _pairs(strongest_n_ties(G, 3, rule=r), "strongest_n_ties_keep")
                    for r in ("both", "either")
                )
                assert both <= keep
                if not directed:
                    assert keep <= either
                    strict += both < keep < either
        assert strict > 10

    def test_scale_and_power_do_not_matter(self, les_miserables_weighted):
        G = les_miserables_weighted
        base = local_scaling_backbone(G)
        for c, p in ((0.1, 1), (1e-200, 1), (1e200, 1), (1, 3), (7, 0.5)):
            H = local_scaling_backbone(
                nb.transform_weights(G, lambda w, c=c, p=p: c * w**p)
            )
            for u, v, d in base.edges(data=True):
                assert H[u][v]["local_scale"] == pytest.approx(d["local_scale"] ** p)
                assert H[u][v]["local_scale_keep"] is d["local_scale_keep"]

    def test_equal_weights_and_few_ties(self):
        G = nx.gnp_random_graph(20, 0.3, seed=1)
        nx.set_edge_attributes(G, 0.1, "weight")
        assert {s for *_, s in local_scaling_backbone(G).edges(data="local_scale")} == {
            1
        }
        # No node has more than k edges: every edge is kept, whatever its weight.
        G = nx.path_graph(6)
        nx.set_edge_attributes(G, {e: 10.0**i for i, e in enumerate(G.edges)}, "weight")
        H = local_scaling_backbone(G, k=2)
        assert all(keep for *_, keep in H.edges(data="local_scale_keep"))
        with pytest.raises(ValueError, match="k must be >= 1"):
            local_scaling_backbone(G, k=0)

    def test_self_loops_are_not_ranked(self):
        G = nx.path_graph(4)
        nx.set_edge_attributes(G, {e: i for i, e in enumerate(G.edges, 1)}, "weight")
        base = local_scaling_backbone(G, k=1)
        G.add_edge(1, 1, weight=100)
        G.add_edge("alone", "alone", weight=1)
        H = local_scaling_backbone(G, k=1)
        assert all(H.edges[e] == base.edges[e] for e in base.edges)
        for v in (1, "alone"):
            assert H[v][v]["local_scale"] == 0
            assert H[v][v]["local_scale_keep"] is False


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


def test_h_backbone_ignores_self_loops():
    G = nx.Graph()
    G.add_weighted_edges_from([(1, 2, 1), (2, 3, 1), (3, 1, 1)])
    expected = {frozenset(e) for e in h_backbone(G).edges()}
    G.add_weighted_edges_from([(1, 1, 4), (2, 2, 4)])
    kept = nb.boolean_filter(h_backbone(G), "h_backbone_keep")
    assert {frozenset(e) for e in kept.edges()} == expected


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
        H = modularity_backbone(
            nx.barbell_graph(3, 0), seed=1, fraction=0.3, weight=None
        )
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


def _literal_tmfg(W):
    """Algorithm 1 of Massara et al. (2016) on a full matrix, with no cache.

    Ties go to the first face, then the first node, in index order.
    """
    n = len(W)
    start = max(
        itertools.combinations(range(n), 4),
        key=lambda c: sum(W[i][j] for i, j in itertools.combinations(c, 2)),
    )
    edges = set(itertools.combinations(start, 2))
    faces = set(itertools.combinations(start, 3))
    left = set(range(n)) - set(start)
    while left:
        (a, b, c), v = min(
            itertools.product(faces, left),
            key=lambda p: (
                -(W[p[0][0]][p[1]] + W[p[0][1]][p[1]] + W[p[0][2]][p[1]]),
                p,
            ),
        )
        left.remove(v)
        faces.remove((a, b, c))
        faces |= {tuple(sorted(f)) for f in ((a, b, v), (a, c, v), (b, c, v))}
        edges |= {tuple(sorted((u, v))) for u in (a, b, c)}
    return edges


class TestTMFG:
    @staticmethod
    def _random_graph(rng, n, p, draw):
        # Two-digit labels, so that string order is the order of the indices.
        G = nx.Graph()
        G.add_nodes_from(f"{i:02d}" for i in range(n))
        for u, v in itertools.combinations(list(G), 2):
            if rng.random() < p:
                G.add_edge(u, v, weight=draw())
        return G

    @staticmethod
    def _kept_pairs(G):
        return {
            tuple(sorted((int(u), int(v))))
            for u, v, k in triangulated_maximally_filtered_graph(G).edges(
                data="tmfg_keep"
            )
            if k
        }

    def test_matches_literal_transcription(self):
        rng = random.Random(0)
        draws = [
            rng.random,
            lambda: rng.gauss(0, 1),
            lambda: rng.paretovariate(1),
            lambda: float(rng.randint(-2, 3)),  # many ties
        ]
        wrong = []
        sparse = 0
        for trial in range(240):
            n, p = rng.randint(4, 13), (1.0, 1.0, 0.7, 0.4)[trial % 4]
            draw = draws[trial // 4 % 4]
            G = self._random_graph(rng, n, p, draw)
            lowest = min([0.0, *(w for *_, w in G.edges(data="weight"))])
            W = [[0.0] * n for _ in range(n)]
            for i, j in itertools.permutations(range(n), 2):
                u, v = f"{i:02d}", f"{j:02d}"
                W[i][j] = G[u][v]["weight"] - lowest if G.has_edge(u, v) else 0.0
            # The start is unique unless weights tie; pin it to the one used,
            # after checking that its total is the maximum.
            adj = {
                i: {j: W[i][j] for j in range(n) if G.has_edge(f"{i:02d}", f"{j:02d}")}
                for i in range(n)
            }

            def total(c, W=W):
                return sum(W[i][j] for i, j in itertools.combinations(c, 2))

            start = _heaviest_tetrahedron(adj)
            best = max(map(total, itertools.combinations(range(n), 4)))
            if not math.isclose(total(start), best, abs_tol=1e-9):
                wrong.append((trial, "start"))
                continue
            for i, j in itertools.permutations(start, 2):
                W[i][j] += 1e6  # makes the literal search start there too
            expected = {
                (i, j)
                for i, j in _literal_tmfg(W)
                if G.has_edge(f"{i:02d}", f"{j:02d}")
            }
            sparse += len(expected) < 3 * (n - 2)
            if self._kept_pairs(G) != expected:
                wrong.append((trial, n, p))
        assert not wrong
        assert sparse > 50

    def test_planar_and_chordal(self):
        rng = random.Random(1)
        for n in (3, 4, 5, 20, 60):
            for draw in (rng.random, lambda: rng.uniform(-1, 1), lambda: 1.0):
                G = self._random_graph(rng, n, 1.0, draw)
                H = triangulated_maximally_filtered_graph(G)
                backbone = boolean_filter(H, "tmfg_keep")
                assert backbone.number_of_edges() == 3 * (n - 2)
                assert nx.check_planarity(backbone)[0]
                assert nx.is_chordal(backbone)

    def test_missing_pairs_are_never_added(self):
        rng = random.Random(2)
        for p in (0.0, 0.03, 0.1, 0.3, 0.8):
            for draw in (rng.random, lambda: rng.uniform(-1, 1)):
                G = self._random_graph(rng, 40, p, draw)
                H = triangulated_maximally_filtered_graph(G)
                assert set(H.edges) == set(G.edges)
                backbone = boolean_filter(H, "tmfg_keep")
                assert nx.check_planarity(backbone)[0]

    def test_ties_and_order(self):
        # Integer weights: the same edges whatever the order of construction.
        rng = random.Random(3)
        for p in (1.0, 0.4):
            G = self._random_graph(rng, 25, p, lambda: rng.randint(1, 3))
            expected = self._kept_pairs(G)
            for _ in range(5):
                nodes, edges = list(G), list(G.edges(data=True))
                rng.shuffle(nodes)
                rng.shuffle(edges)
                H = nx.Graph()
                H.add_nodes_from(nodes)
                H.add_edges_from((v, u, d) for u, v, d in edges)
                assert self._kept_pairs(H) == expected

    def test_retained_weight_close_to_pmfg(self):
        np = pytest.importorskip("numpy")
        for seed in range(3):
            rng = np.random.default_rng(seed)
            factors = rng.normal(size=(30, 5)) @ rng.normal(size=(5, 500))
            C = np.corrcoef(factors / 5**0.5 + rng.normal(size=(30, 500)))
            G = nx.complete_graph(30)
            for u, v, d in G.edges(data=True):
                d["weight"] = float(C[u, v])
            tmfg = boolean_filter(triangulated_maximally_filtered_graph(G), "tmfg_keep")
            pmfg = boolean_filter(planar_maximally_filtered_graph(G), "pmfg_keep")
            assert 0.9 < tmfg.size("weight") / pmfg.size("weight") < 1.1

    def test_small_and_mixed_labels(self):
        G = nx.Graph()
        assert len(triangulated_maximally_filtered_graph(G)) == 0
        G.add_weighted_edges_from([(0, "a", -1.0), ("a", (1, 2), 2.0), (0, 0, 9.0)])
        H = triangulated_maximally_filtered_graph(G)
        assert H[0]["a"]["tmfg_keep"] is H["a"][(1, 2)]["tmfg_keep"] is True
        assert H[0][0]["tmfg_keep"] is False
        # A single edge among six nodes, and two edges that share no node.
        for pairs in ([(4, 5)], [(4, 5), (1, 3)]):
            G = nx.empty_graph(6)
            G.add_edges_from(pairs, weight=1.0)
            H = triangulated_maximally_filtered_graph(G)
            assert all(k for *_, k in H.edges(data="tmfg_keep"))


def test_maximum_spanning_tree_selects_heaviest_edges():
    G = nx.Graph()
    G.add_weighted_edges_from([(0, 1, 5.0), (1, 2, 3.0), (0, 2, 1.0)])
    backbone = boolean_filter(maximum_spanning_tree_backbone(G), "mst_keep")
    assert {frozenset(e) for e in backbone.edges()} == {
        frozenset((0, 1)),
        frozenset((1, 2)),
    }


@pytest.mark.parametrize("factor", [2.0**1023, 2.0**-1030])
def test_extreme_weights_give_the_same_scores(factor):
    rng = random.Random(1)
    G, extreme = nx.complete_graph(9), nx.complete_graph(9)
    for u, v in G.edges:
        # Whole numbers, so that the smallest weights are exact too.
        G[u][v]["weight"] = rng.randint(2**20, 2**21) / 2**20
        extreme[u][v]["weight"] = G[u][v]["weight"] * factor
    sparsifier = partial(nb.effective_resistance_sparsifier, samples=20, seed=1)
    for method, keys in (
        (nb.doubly_stochastic_filter, ("ds_weight", "ds_keep")),
        (nb.orthogonal_mst_backbone, ("omst_round", "omst_keep")),
        (nb.triangulated_maximally_filtered_graph, ("tmfg_keep",)),
        (sparsifier, ("resistance_leverage", "resistance_keep")),
    ):
        expected, H = method(G), method(extreme)
        for key in keys:
            assert list(H.edges(data=key)) == list(expected.edges(data=key)), key
    smooth = nb.doubly_stochastic_filter(G, smoothing=0.5)
    H = nb.doubly_stochastic_filter(extreme, smoothing=0.5 * factor)
    assert list(H.edges(data="ds_weight")) == list(smooth.edges(data="ds_weight"))


class TestOrthogonalMST:
    @staticmethod
    def _brute_force(G):
        """Every tree, and the cost efficiency of every union, with NetworkX."""
        n = G.number_of_nodes()
        left = nx.Graph(G)
        left.remove_edges_from(list(nx.selfloop_edges(left)))

        def efficiency(H):
            paths = nx.all_pairs_dijkstra_path_length(
                H, weight=lambda u, v, d: 1 / d["weight"]
            )
            return sum(1 / d for s, ds in paths for t, d in ds.items() if s != t) / (
                n * (n - 1)
            )

        full, total = efficiency(left), left.size("weight")
        union = nx.empty_graph(G)
        trees, scores = [], []
        while left.number_of_edges():
            tree = nx.maximum_spanning_tree(left)
            trees.append({frozenset(e) for e in tree.edges})
            left.remove_edges_from(tree.edges)
            union.add_edges_from(tree.edges(data=True))
            scores.append(efficiency(union) / full - union.size("weight") / total)
        return trees, scores

    @staticmethod
    def _graphs(count):
        # Sparse to complete, some disconnected; a third have tied weights.
        rng = random.Random(0)
        for trial in range(count):
            n, p = rng.randint(2, 18), rng.choice([0.15, 0.4, 1.0])
            G = nx.gnp_random_graph(n, p, seed=trial)
            for *_, d in G.edges(data=True):
                d["weight"] = (
                    rng.uniform(0.01, 1),
                    rng.randint(1, 4),
                    rng.paretovariate(0.7),
                )[trial % 3]
            if G.number_of_edges():
                yield G

    def test_matches_brute_force(self, dispatch_once):
        chosen, disconnected = [], 0
        for G in self._graphs(150):
            trees, scores = self._brute_force(G)
            disconnected += not nx.is_connected(G)
            for max_trees in (None, 1, 2):
                H = orthogonal_mst_backbone(G, max_trees=max_trees)
                found = [set() for _ in trees]
                for u, v, r in H.edges(data="omst_round"):
                    found[r - 1].add(frozenset((u, v)))
                assert found == trees
                kept = _kept(H, "omst_keep")
                m = sum(len(kept & tree) > 0 for tree in trees)
                assert kept == set().union(*trees[:m])
                assert scores[m - 1] >= max(scores[:max_trees]) - 1e-12
                if max_trees is None:
                    chosen.append(m)
        assert max(chosen) > 1 and disconnected > 10

    def test_correlations_keep_several_trees(self):
        np = pytest.importorskip("numpy")
        rng = np.random.default_rng(0)
        X = rng.normal(size=(40, 5)) @ rng.normal(size=(5, 500))
        C = abs(np.corrcoef(X / 5**0.5 + rng.normal(size=(40, 500))))
        G = nx.complete_graph(40)
        for u, v, d in G.edges(data=True):
            d["weight"] = float(C[u, v])
        trees, scores = self._brute_force(G)
        best = int(np.argmax(scores)) + 1
        kept = _kept(orthogonal_mst_backbone(G), "omst_keep")
        assert best > 1 and kept == set().union(*trees[:best])
        # All of the network has all of the efficiency at all of the cost.
        assert scores[-1] == pytest.approx(0)

    def test_first_round_is_the_spanning_tree(self):
        G = nx.les_miserables_graph()  # integer weights, many ties
        H = orthogonal_mst_backbone(G, max_trees=1)
        assert _kept(H, "omst_keep") == _kept(
            maximum_spanning_tree_backbone(G), "mst_keep"
        )

    def test_loops_and_invalid_max_trees(self, weighted_triangle):
        weighted_triangle.add_edge(0, 0, weight=100.0)
        H = orthogonal_mst_backbone(weighted_triangle)
        assert H[0][0]["omst_keep"] is False and H[0][0]["omst_round"] == 0
        assert sorted(r for *_, r in H.edges(data="omst_round")) == [0, 1, 1, 2]
        G = nx.Graph([(0, 0, {"weight": 1.0})])
        assert orthogonal_mst_backbone(G)[0][0]["omst_keep"] is False
        with pytest.raises(ValueError, match="max_trees"):
            orthogonal_mst_backbone(weighted_triangle, max_trees=0)


# ---------------------------------------------------------------------------
# Regressions of #154
# ---------------------------------------------------------------------------


def test_mixed_int_and_numpy_int_labels(dispatch_once):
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
        spanner_backbone,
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


@pytest.mark.parametrize("smoothing", [0, 0.5])
def test_ds_weight_equals_the_scaled_matrix(smoothing):
    """The textbook iteration on the full matrix, also if it does not converge."""
    rng = random.Random(4)
    for seed in range(20):
        G = nx.gnp_random_graph(9, 0.3, seed=seed)
        G.add_edge(0, 0)
        for *_, data in G.edges(data=True):
            data["weight"] = rng.choice([0, 0.2, 1, 7])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            H = doubly_stochastic_filter(G, max_iter=7, smoothing=smoothing)
        D = nx.to_numpy_array(G) + smoothing * (1 - np.eye(9))
        for _ in range(7):
            for axis in (1, 0):
                sums = D.sum(axis=axis, keepdims=True)
                D = D / np.where(sums == 0, 1, sums)
        for u, v, x in H.edges(data="ds_weight"):
            assert x == pytest.approx(math.sqrt(D[u, v] * D[v, u]), abs=1e-6)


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


def _mixed_core_by_removal(G, s, exponent, rng):
    """Remove any node whose mixed degree is not above *s*, in random order."""
    left = set(G)
    while True:
        value = {}
        for v in left:
            ws = [d["weight"] for u, d in G[v].items() if u in left and u != v]
            value[v] = len(ws) ** (1 - exponent) * sum(ws) ** exponent if ws else 0
        out = [v for v in left if value[v] <= s * (1 + 1e-9)]
        if not out:
            return left
        left.remove(rng.choice(sorted(out)))


@pytest.mark.parametrize("exponent", [0.25, 0.5, 0.8])
def test_mixed_core_is_what_repeated_removal_leaves(exponent):
    rng = random.Random(3)
    for seed in range(6):
        G = nx.gnp_random_graph(14, 0.3, seed=seed)
        for u, v in G.edges():
            G[u][v]["weight"] = rng.choice([0, 0.5, 1, 2, 3, 20])
        scores = dict(s_core_backbone(G, weight_exponent=exponent).nodes(data="s_core"))
        for s in {0.0, *scores.values()}:
            core = _mixed_core_by_removal(G, s, exponent, rng)
            assert core == {v for v in G if scores[v] > s * (1 + 1e-9)}


def test_mixed_core_ends_at_the_two_known_cores():
    G = nx.les_miserables_graph()
    G.add_edge("Valjean", "Valjean", weight=9)
    zero = dict(s_core_backbone(G, weight_exponent=0).nodes(data="s_core"))
    G.remove_edge("Valjean", "Valjean")
    assert zero == nx.core_number(G)
    same = s_core_backbone(G, weight_exponent=1)
    assert dict(same.nodes(data="s_core")) == dict(
        s_core_backbone(G).nodes(data="s_core")
    )
    D = nx.gnp_random_graph(20, 0.2, seed=1, directed=True)
    nx.set_edge_attributes(D, 2.5, "weight")
    assert dict(
        s_core_backbone(D, weight_exponent=0).nodes(data="s_core")
    ) == nx.core_number(D)
    half = dict(s_core_backbone(D, weight_exponent=0.5).nodes(data="s_core"))
    assert half == pytest.approx(
        {v: 2.5**0.5 * k for v, k in nx.core_number(D).items()}
    )


def test_mixed_core_does_not_stop_at_one_heavy_pair():
    G = nx.complete_graph(6)
    nx.set_edge_attributes(G, 2, "weight")
    G.add_edge("a", "b", weight=30)
    for exponent, innermost in (
        (1, {"a", "b"}),
        (0.5, set(range(6))),
        (0, set(range(6))),
    ):
        scores = dict(s_core_backbone(G, weight_exponent=exponent).nodes(data="s_core"))
        assert {v for v in G if scores[v] == max(scores.values())} == innermost
    lesmis = nx.les_miserables_graph()
    for exponent, size in ((1, 3), (0.5, 9)):  # stated in the tutorial
        scores = list(
            dict(
                s_core_backbone(lesmis, weight_exponent=exponent).nodes(data="s_core")
            ).values()
        )
        assert scores.count(max(scores)) == size


@pytest.mark.parametrize("exponent", [-0.1, 1.5, float("nan")])
def test_mixed_core_needs_exponent_between_0_and_1(exponent):
    with pytest.raises(ValueError, match="weight_exponent must be between 0 and 1"):
        s_core_backbone(nx.les_miserables_graph(), weight_exponent=exponent)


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


# ---------------------------------------------------------------------------
# Effective-resistance sparsifier (Spielman & Srivastava 2011)
# ---------------------------------------------------------------------------


def _lumpy_graph():
    """Two weighted blocks joined by a bridge, a tree, self-loops, an isolate."""
    G = nx.barbell_graph(5, 1)
    G.add_edges_from([("a", "b"), ("b", "c"), ("b", "b"), (0, 0), ("d", "d")])
    G.add_node("e")
    rng = random.Random(4)
    for *_, d in G.edges(data=True):
        d["weight"] = rng.uniform(0.1, 10)
    return G


def _laplacian(H, weight):
    """Dense Laplacian summed edge by edge."""
    np = pytest.importorskip("numpy")
    index = {v: i for i, v in enumerate(H)}
    L = np.zeros((len(H), len(H)))
    for u, v, w in H.edges(data=weight):
        b = np.zeros(len(H))
        b[index[u]] += 1
        b[index[v]] -= 1
        L += w * np.outer(b, b)
    return L


def _exact_resistances(G):
    """Effective resistances in exact rational arithmetic (connected *G*)."""
    nodes = list(G)[1:]  # the first node is grounded
    index = {v: i for i, v in enumerate(nodes)}
    n = len(nodes)
    A = [[Fraction(0)] * n + [Fraction(i == j) for j in range(n)] for i in range(n)]
    for u, v, w in G.edges(data="weight"):
        for x, y in ((u, v), (v, u)):
            if x in index:
                A[index[x]][index[x]] += Fraction(w)
                if y in index:
                    A[index[x]][index[y]] -= Fraction(w)
    for c in range(n):  # Gauss-Jordan
        A[c] = [x / A[c][c] for x in A[c]]
        for r in range(n):
            if r != c and A[r][c]:
                A[r] = [x - A[r][c] * y for x, y in zip(A[r], A[c], strict=True)]

    def inverse(u, v):
        if u not in index or v not in index:
            return Fraction(0)
        return A[index[u]][n + index[v]]

    return {
        (u, v): inverse(u, u) + inverse(v, v) - 2 * inverse(u, v) for u, v in G.edges()
    }


class TestEffectiveResistanceSparsifier:
    @pytest.fixture(autouse=True)
    def _needs_scipy(self):
        pytest.importorskip("scipy")

    def test_resistances_match_networkx(self):
        for G in (nx.les_miserables_graph(), _lumpy_graph()):
            H = effective_resistance_sparsifier(G, seed=1)
            for nodes in nx.connected_components(G):
                C = G.subgraph(nodes)
                for u, v in C.edges():
                    if u == v:
                        continue
                    want = nx.resistance_distance(
                        C, u, v, weight="weight", invert_weight=False
                    )
                    assert H[u][v]["effective_resistance"] == pytest.approx(
                        want, rel=1e-9
                    )

    def test_leverages(self):
        for G in (nx.les_miserables_graph(), _lumpy_graph()):
            H = effective_resistance_sparsifier(G, seed=1)
            assert dict(nx.get_edge_attributes(H, "weight")) == dict(
                nx.get_edge_attributes(G, "weight")
            )
            leverage = nx.get_edge_attributes(H, "resistance_leverage")
            assert all(0 <= x <= 1 for x in leverage.values())
            assert sum(leverage.values()) == pytest.approx(
                len(G) - nx.number_connected_components(G), rel=1e-12
            )
            bridges = {frozenset(e) for e in nx.bridges(G)}
            assert {frozenset(e) for e, x in leverage.items() if x == 1} == bridges
            for u, v in nx.selfloop_edges(G):
                d = H[u][v]
                assert d["effective_resistance"] == d["resistance_leverage"] == 0
                assert d["resistance_keep"] is False and d["resistance_weight"] == 0

    def test_leverage_is_the_spanning_tree_probability(self):
        # Every spanning tree of a small graph, weighted by its edges' product.
        G = nx.wheel_graph(6)
        for i, (*_, d) in enumerate(G.edges(data=True)):
            d["weight"] = 1 + i % 4
        total, share = 0, dict.fromkeys(G.edges(), 0)
        for tree in itertools.combinations(G.edges(), len(G) - 1):
            if nx.is_connected(nx.Graph(tree)) and len(nx.Graph(tree)) == len(G):
                w = math.prod(G.edges[e]["weight"] for e in tree)
                total += w
                for e in tree:
                    share[e] += w
        H = effective_resistance_sparsifier(G, seed=1)
        for e, x in share.items():
            assert H.edges[e]["resistance_leverage"] == pytest.approx(x / total)

    def test_wide_weight_range(self):
        rng = random.Random(0)
        for _ in range(5):
            G = nx.complete_graph(8)
            for *_, d in G.edges(data=True):
                d["weight"] = 10 ** rng.uniform(0, 10)
            H = effective_resistance_sparsifier(G, seed=1)
            for e, r in _exact_resistances(G).items():
                got = H.edges[e]["effective_resistance"]
                assert got == pytest.approx(float(r), rel=1e-6)
        # Bridges need no arithmetic, however extreme the weights are.
        P = nx.path_graph(3)
        nx.set_edge_attributes(P, {(0, 1): 1e-200, (1, 2): 1e200}, "weight")
        H = effective_resistance_sparsifier(P, seed=1)
        assert H[0][1]["effective_resistance"] == pytest.approx(1e200)
        assert H[0][1]["resistance_leverage"] == H[1][2]["resistance_leverage"] == 1
        # A range no double-precision inverse can resolve is refused.
        K = nx.complete_graph(4)
        nx.set_edge_attributes(K, 1.0, "weight")
        K[0][1]["weight"] = 1e25
        with pytest.raises(nx.NetworkXError, match="too wide a range"):
            effective_resistance_sparsifier(K)

    def test_new_weights_are_counts_of_draws(self):
        # k w / (q p) for integers k that add up to q.
        G = _lumpy_graph()
        rank = len(G) - nx.number_connected_components(G)
        n = sum(1 for v in G if set(G[v]) - {v})
        for samples, q in ((7, 7), (400, 400), (None, math.ceil(n * math.log(n)))):
            H = effective_resistance_sparsifier(G, samples, seed=3)
            total = 0
            for u, v, d in H.edges(data=True):
                assert d["resistance_keep"] == (d["resistance_weight"] > 0)
                if u != v:
                    p = d["resistance_leverage"] / rank
                    k = d["resistance_weight"] * q * p / d["weight"]
                    assert k == pytest.approx(round(k), abs=1e-6)
                    total += round(k)
            assert total == q

    def test_laplacian_is_unbiased(self):
        np = pytest.importorskip("numpy")
        G = _lumpy_graph()
        L = _laplacian(G, "weight")
        edges = [e for e in G.edges() if e[0] != e[1]]
        runs, q = 2000, 15
        new = np.zeros((runs, len(edges)))
        old = np.zeros((runs, len(edges)))
        mean = np.zeros_like(L)
        for seed in range(runs):
            H = effective_resistance_sparsifier(G, q, seed=seed)
            d = [H.edges[e] for e in edges]
            new[seed] = [x["resistance_weight"] for x in d]
            old[seed] = [x["weight"] * x["resistance_keep"] for x in d]
            if seed < 3:  # the Laplacian is linear in the weights
                direct = _laplacian(H, "resistance_weight")
                rebuilt = sum(
                    w * _laplacian(_single(G, e), "one")
                    for w, e in zip(new[seed], edges, strict=True)
                )
                assert direct == pytest.approx(rebuilt)
        w = np.array([G.edges[e]["weight"] for e in edges])
        leverage = np.array([H.edges[e]["resistance_leverage"] for e in edges])
        p = leverage / leverage.sum()
        # Standard error of the mean new weight from the binomial law of k_e.
        se = w * np.sqrt((1 - p) / (p * q * runs))
        z = (new.mean(axis=0) - w) / se
        assert np.abs(z).max() < 4
        # Pearson's statistic of all draws against p: neither too large nor,
        # as for draws that are not independent, too small.
        from scipy.stats import chi2

        counts = new.sum(axis=0) * q * p / w
        expected = runs * q * p
        pearson = ((counts - expected) ** 2 / expected).sum()
        assert 1e-3 < chi2.sf(pearson, len(edges) - 1) < 1 - 1e-3
        # The whole Laplacian, node strengths included, entry by entry.
        units = np.array([_laplacian(_single(G, e), "one") for e in edges])
        mean = np.tensordot(new, units, axes=1)
        se = mean.std(axis=0, ddof=1) / math.sqrt(runs)
        zero = se == 0
        assert np.abs(mean.mean(axis=0) - L)[zero].max() < 1e-9
        assert np.abs((mean.mean(axis=0) - L)[~zero] / se[~zero]).max() < 4
        # The same check tells the sparsifier from the unweighted one.
        se = old.std(axis=0, ddof=1) / math.sqrt(runs)
        assert (np.abs(old.mean(axis=0) - w) / se).min() > 20

    def test_spectral_error_shrinks_with_samples(self):
        np = pytest.importorskip("numpy")
        G = nx.les_miserables_graph()
        values, vectors = np.linalg.eigh(_laplacian(G, "weight"))
        assert values[0] < 1e-9 < values[1]
        Z = vectors[:, 1:] / np.sqrt(values[1:])

        def error(samples, seed):
            """Smallest epsilon with (1-eps) L <= new L <= (1+eps) L."""
            H = effective_resistance_sparsifier(G, samples, seed=seed)
            ratios = np.linalg.eigvalsh(Z.T @ _laplacian(H, "resistance_weight") @ Z)
            return np.abs(ratios - 1).max()

        errors = [
            np.mean([error(q, seed) for seed in range(10)])
            for q in (1000, 4000, 16000, 64000)
        ]
        for coarse, fine in itertools.pairwise(errors):  # about 1 / sqrt(q)
            assert 1.6 < coarse / fine < 2.6
        # The number of draws given in the docstring for epsilon = 0.5.
        r = len(G) - 1
        q = math.ceil(3 * r * math.log(2 * r / 0.05) / 0.5**2)
        assert q == 7314
        assert max(error(q, seed) for seed in range(20)) < 0.5

    def test_seed(self, request):
        G = nx.les_miserables_graph()
        first = effective_resistance_sparsifier(G, 200, seed=5)
        kept = _kept(first, "resistance_keep")
        assert kept == _kept(
            effective_resistance_sparsifier(G, 200, seed=random.Random(5)),
            "resistance_keep",
        )
        assert kept != _kept(
            effective_resistance_sparsifier(G, 200, seed=6), "resistance_keep"
        )
        # A seed gives the same draws for any order of nodes and edges.
        again = effective_resistance_sparsifier(_reversed_rebuild(G), 200, seed=5)
        for u, v, d in first.edges(data=True):
            assert again[u][v] == pytest.approx(d)
        # Rescaled weights: same draws, resistances and new weights in step.
        scaled = effective_resistance_sparsifier(
            nb.transform_weights(G, lambda w: 4 * w), 200, seed=5
        )
        for u, v, d in first.edges(data=True):
            got = scaled[u][v]
            assert got["resistance_keep"] == d["resistance_keep"]
            assert got["resistance_leverage"] == pytest.approx(d["resistance_leverage"])
            assert 4 * got["effective_resistance"] == pytest.approx(
                d["effective_resistance"]
            )
            assert got["resistance_weight"] == pytest.approx(4 * d["resistance_weight"])
        if not request.config.nx_test_backend:  # the harness draws twice
            np = pytest.importorskip("numpy")
            one, two = (
                effective_resistance_sparsifier(G, 200, seed=np.random.default_rng(5))
                for _ in range(2)
            )
            assert _kept(one, "resistance_keep") == _kept(two, "resistance_keep")

    def test_samples(self):
        G = nx.path_graph(3)
        nx.set_edge_attributes(G, 1, "flow")
        for bad, error in ((0, ValueError), (-3, ValueError), (2.5, TypeError)):
            with pytest.raises(error):
                effective_resistance_sparsifier(G, samples=bad, weight="flow")
        H = effective_resistance_sparsifier(G, samples=1, weight="flow", seed=0)
        assert sorted(w for *_, w in H.edges(data="resistance_weight")) == [0, 2]
        assert all(d["flow"] == 1 for *_, d in H.edges(data=True))


def _single(G, edge):
    """The nodes of *G* with only *edge*, of weight 1."""
    S = nx.Graph()
    S.add_nodes_from(G)
    S.add_edge(*edge, one=1.0)
    return S


# -- shortest paths with SciPy ----------------------------------------------------
_LENGTH_CASES = {
    "ties": lambda rng: rng.randint(1, 3),
    "no ties": lambda rng: rng.random() + 0.01,
    "wide range": lambda rng: 10.0 ** rng.uniform(-17, 17),
    "float32": lambda rng: np.float32(rng.randint(1, 5)),
    "uint8": lambda rng: np.uint8(rng.randint(1, 5)),
    "infinite length": lambda rng: rng.choice([5e-324, 1e-308, 1.0]),
}


@pytest.mark.parametrize("case", _LENGTH_CASES)
def test_shortest_path_backbones_match_networkx(case):
    """Salience and the metric backbone by definition, from NetworkX's searches."""
    rng = random.Random(case)
    for seed in range(25):
        G = nx.gnp_random_graph(rng.randint(0, 12), 0.35, seed=seed)
        G.add_edges_from([(0, 0)] if len(G) else [])
        for *_, data in G.edges(data=True):
            data["weight"] = _LENGTH_CASES[case](rng)
        with np.errstate(over="ignore"):
            salience = high_salience_skeleton(G)
            metric = metric_backbone(G)
            for *_, data in G.edges(data=True):
                data["length"] = 1.0 / data["weight"]
        shares = dict.fromkeys(map(frozenset, G.edges()), 0.0)
        for root in G:
            pred, dist = nx.dijkstra_predecessor_and_distance(G, root, weight="length")
            reached = []
            for v in dist:
                last = [p for p in pred[v] if dist[p] < dist[v]]
                last = last or [p for p in pred[v] if p in reached]
                reached.append(v)
                for p in last:
                    shares[frozenset((p, v))] += 1 / len(last)
            for v in G[root]:
                kept = v != root and math.isclose(
                    G[root][v]["length"], dist[v], rel_tol=1e-9
                )
                assert metric[root][v]["metric_keep"] == kept
        for u, v, x in salience.edges(data="salience"):
            assert x == pytest.approx(shares[frozenset((u, v))] / len(G), abs=1e-12)


def test_searches_in_blocks_give_the_same_result(monkeypatch):
    G = nx.les_miserables_graph()
    whole = high_salience_skeleton(G), metric_backbone(G)
    n = len(G)
    monkeypatch.setattr(_paths, "_BLOCK", 5 * n)
    arrays = structural._inverse_lengths(G, "weight")
    assert sum(1 for _ in _paths.distances_from_each(n, *arrays)) == n
    parts = high_salience_skeleton(G), metric_backbone(G)
    for a, b in zip(whole, parts, strict=True):
        assert nx.utils.graphs_equal(a, b)


def _random_lengths(case, directed):
    """Small random graphs with the weights of ``_LENGTH_CASES[case]``."""
    rng = random.Random(case)
    for seed in range(25):
        G = nx.gnp_random_graph(rng.randint(0, 12), 0.35, seed=seed, directed=directed)
        for *_, data in G.edges(data=True):
            data["weight"] = _LENGTH_CASES[case](rng)
        yield G


@pytest.mark.parametrize("directed", [False, True])
@pytest.mark.parametrize("case", _LENGTH_CASES)
def test_edge_betweenness_matches_networkx(case, directed):
    for G in _random_lengths(case, directed):
        P = G.copy()
        for u, v, data in G.edges(data=True):
            data["length"] = 1 / float(data["weight"])
            if not math.isfinite(1 / float(data["weight"])):
                P.remove_edge(u, v)
            else:
                P[u][v]["length"] = data["length"]
        for weight, paths, length in (("weight", P, "length"), (None, G, None)):
            H = edge_betweenness_filter(G, weight=weight)
            expected = nx.edge_betweenness_centrality(paths, weight=length)
            for u, v, score in H.edges(data="edge_betweenness"):
                other_way = 0 if directed else expected.get((v, u), 0)
                known = expected.get((u, v), other_way)
                assert score == pytest.approx(known, abs=1e-12)


@pytest.mark.parametrize("directed", [False, True])
@pytest.mark.parametrize("case", _LENGTH_CASES)
def test_glab_involvement_matches_the_search_from_each_node(case, directed):
    def length(u, v, data):
        return 1.0 / float(data["weight"])

    for G in _random_lengths(case, directed):
        G.add_edges_from([(0, 0, {"weight": 1})] if len(G) else [])
        for by in (length, None):
            with contextlib.suppress(_paths.NotComputable):
                found = list(hybrid._involvements(G, list(G), by))
                for i, shares in zip(G, found, strict=True):
                    assert shares == pytest.approx(hybrid._involvement(G, i, by))


def test_paths_counted_in_blocks_are_the_same(monkeypatch):
    G = nx.les_miserables_graph()
    methods = (edge_betweenness_filter, h_backbone, glab_filter)
    whole = [method(G) for method in methods]
    monkeypatch.setattr(_paths, "_BLOCK", 1)  # one node at a time
    for method, H in zip(methods, whole, strict=True):
        for (*_, a), (*_, b) in zip(
            method(G).edges(data=True), H.edges(data=True), strict=True
        ):
            assert a == pytest.approx(b)


def test_too_many_paths_are_left_to_networkx():
    G = nx.Graph()  # 1,100 squares in a row: 2 ** 1100 paths from end to end
    for i in range(0, 3300, 3):
        G.add_edges_from([(i, i + 1), (i, i + 2), (i + 1, i + 3), (i + 2, i + 3)])
    arrays = _paths.length_arrays(G, [(u, v, 1.0) for u, v in G.edges()])
    with np.errstate(over="ignore"), pytest.raises(_paths.NotComputable):
        list(_paths.path_dependencies(len(G), *arrays, [0]))


def test_edge_betweenness_runs_on_a_backend_that_is_set_up(monkeypatch, request):
    if request.config.nx_test_backend:
        pytest.skip("runs under a test backend already")
    G = nx.karate_club_graph()
    methods = (edge_betweenness_filter, h_backbone)
    default = [method(G) for method in methods]
    calls = []
    original = nx.edge_betweenness_centrality

    def spy(*args, **kwargs):
        calls.append(kwargs)
        return original(*args, **kwargs)

    monkeypatch.setattr(nx, "edge_betweenness_centrality", spy)
    assert [len(method(G)) for method in methods] == [34, 34] and not calls
    # A list with an unknown name is refused, so replace how the list is read.
    config = SimpleNamespace(backend_priority=SimpleNamespace(algos=["gpu"]))
    monkeypatch.setattr(nx, "config", config)
    found = [getattr(m, "orig_func", m)(G) for m in methods]
    assert len(calls) == 2
    for A, B in zip(default, found, strict=True):
        for (*_, a), (*_, b) in zip(
            A.edges(data=True), B.edges(data=True), strict=True
        ):
            assert a == pytest.approx(b)


def test_edge_betweenness_breaks_ties_by_name_despite_rounding():
    G = nx.star_graph(30)  # every edge has the same betweenness
    H = edge_betweenness_filter(G, s=0.2, weight=None)
    names = sorted((sorted((str(u), str(v))) for u, v in G.edges()), reverse=True)
    kept = [
        sorted((str(u), str(v)))
        for u, v in boolean_filter(H, "edge_betweenness_keep").edges()
    ]
    assert sorted(kept, reverse=True) == names[:6]
