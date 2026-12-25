"""Tests for nx_backbone.measures."""

import networkx as nx
import pytest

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
