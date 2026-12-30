"""Tests for nx_backbone.kron_reduction."""

import itertools
import random
from decimal import Decimal
from fractions import Fraction

import networkx as nx
import numpy as np
import pytest

import nx_backbone as nb


def _random(n, p, seed, span=0):
    """A random network with weights that span about *span* orders of magnitude."""
    G = nx.gnp_random_graph(n, p, seed=seed)
    rng = random.Random(seed)
    for _, _, d in G.edges(data=True):
        d["weight"] = (
            10 ** rng.uniform(-span / 2, span / 2) if span else rng.randint(1, 9)
        )
    return G


def _one_by_one(G, keep):
    """The definition in exact fractions: remove one node after the other."""
    W = {v: {} for v in G}
    for u, v, w in G.edges(data="weight"):
        if u != v and w:
            W[u][v] = W[v][u] = Fraction(w)
    for v in set(G) - set(keep):
        row = W.pop(v)
        for i in row:
            del W[i][v]
        for i, j in itertools.permutations(row, 2):
            W[i][j] = W[i].get(j, 0) + row[i] * row[j] / sum(row.values())
    return {frozenset((u, v)): w for u in W for v, w in W[u].items()}


def _weights(H):
    return {frozenset((u, v)): w for u, v, w in H.edges(data="weight")}


def _resistances(G):
    """Effective resistances of a connected network, from the inverse of L + J / n."""
    A = nx.to_numpy_array(G)
    X = np.linalg.inv(np.diag(A.sum(1)) - A + A.mean())
    return np.diag(X)[:, None] + np.diag(X) - 2 * X


@pytest.mark.parametrize("p", [0.05, 0.12, 0.3])
@pytest.mark.parametrize("seed", range(5))
def test_removes_one_node_after_the_other(p, seed):
    G = _random(30, p, seed)  # with p = 0.05, in several components
    keep = random.Random(seed).sample(range(30), 8)
    H = nb.kron_reduction(G, keep)
    # The same edges, not only the same weights: no cutoff is needed.
    assert _weights(H) == pytest.approx(
        {e: float(w) for e, w in _one_by_one(G, keep).items()}, rel=1e-12, abs=0
    )


@pytest.mark.parametrize("name", ["karate_club", "les_miserables", "us_airports"])
def test_resistances_stay_the_same(name):
    G = nb.load_dataset("us_airports") if name == "us_airports" else (
        getattr(nx, f"{name}_graph")()
    )  # fmt: skip
    G = G.subgraph(max(nx.connected_components(G), key=len))
    nodes = list(G)
    chosen = sorted(random.Random(1).sample(range(len(G)), len(G) // 5))
    H = nb.kron_reduction(G, [nodes[i] for i in chosen])
    np.testing.assert_allclose(
        _resistances(H), _resistances(G)[np.ix_(chosen, chosen)], rtol=1e-9, atol=1e-12
    )


def test_example_of_the_paper():
    """Figure 3.2 and its eigenvalues 0.30 and 0.45 (Doerfler & Bullo, 2013), no loops."""
    G = nx.Graph("1a ab ac bd cd cg de ef eg 2f 3g".split())
    H = nb.kron_reduction(G, "1 2 3".split(), weight=None)
    assert nx.laplacian_spectrum(G)[1] == pytest.approx(0.30, abs=0.005)
    assert nx.laplacian_spectrum(H)[1] == pytest.approx(0.45)
    assert set(H.edges) == {("1", "2"), ("1", "3"), ("2", "3")}


@pytest.mark.parametrize("span, error", [(4, 4e-15), (8, 2e-12), (12, 2e-12)])
def test_weights_of_very_different_size(span, error):
    """The numbers in the docstring, with some room for other builds of LAPACK."""
    for seed in range(40):
        G = _random(14, 0.4, seed, span=span)
        exact = {e: float(w) for e, w in _one_by_one(G, range(4)).items()}
        found = _weights(nb.kron_reduction(G, range(4)))
        assert found == pytest.approx(exact, rel=10 * error, abs=0)


@pytest.mark.parametrize("size, error", [(20, 1e-14), (600, 1e-4)])
def test_removed_nodes_with_very_weak_edges_to_the_rest(size, error):
    """``L[b, b]`` is almost singular here, and a plain solution loses about 7 digits."""
    G = nx.random_regular_graph(3, size, seed=1)  # 600: the sparse factorization
    nx.set_edge_attributes(G, 1.0, "weight")
    ends = [("x", 0, 1.0), ("y", 1, 2.0), ("z", 2, 3.0)]
    G.add_weighted_edges_from((u, v, w * 1e-7) for u, v, w in ends)
    H = nb.kron_reduction(G, "x y z".split())
    if size == 20:
        exact = _one_by_one(G, "xyz")
    else:  # seen from outside, the removed nodes are almost a single point
        exact = {frozenset(e): w * 1e-7 for e, w in zip(H.edges, (2 / 6, 1 / 2, 1))}
    assert _weights(H) == pytest.approx(
        {e: float(w) for e, w in exact.items()}, rel=error, abs=0
    )
    G.add_weighted_edges_from((u, v, w * 1e-20) for u, v, w in ends)
    with pytest.raises(nx.NetworkXError, match="orders of magnitude"):
        nb.kron_reduction(G, "x y z".split())


def test_sparse_factorization():
    """The same as elimination in steps of fewer than 500 nodes, which is dense."""
    G = nx.connected_watts_strogatz_graph(1500, 4, 0.1, seed=1)
    rng = random.Random(1)
    nx.set_edge_attributes(G, {e: rng.randint(1, 9) for e in G.edges}, "weight")
    order = rng.sample(range(1500), 1500)
    steps = G
    for left in (1100, 700, 300, 60):
        steps = nb.kron_reduction(steps, order[:left])
    H = nb.kron_reduction(G, order[:60])
    assert _weights(H) == pytest.approx(_weights(steps), rel=1e-9, abs=0)
    assert max(len(c) for c in nx.connected_components(G.subgraph(order[60:]))) > 500


def test_edges_of_a_graph_that_stays_sparse():
    """An edge for every path through removed nodes, and no other."""
    G = nx.path_graph(10)
    H = nb.kron_reduction(G, [9, 0, 4, 5], weight=None)
    assert [(u, v, round(w, 12)) for u, v, w in H.edges(data="weight")] == [
        (0, 4, 0.25), (4, 5, 1.0), (5, 9, 0.25),
    ]  # fmt: skip
    assert [d for *_, d in H.edges(data="direct_weight")] == [0.0, 1.0, 0.0]


def test_what_the_result_contains():
    G = nx.Graph(name="six", when=1)
    G.add_nodes_from("abcdef", color="red")
    G.add_weighted_edges_from(
        [("a", "b", 2), ("b", "c", 2), ("a", "c", 3), ("c", "c", 5), ("d", "e", 1)],
        weight="n",
    )
    G.edges["a", "c"]["label"] = "x"
    G.add_edge("a", "f", n=0)
    before = nx.to_dict_of_dicts(G.copy())
    H = nb.kron_reduction(G, {"f", "c", "a"}, weight="n")
    # Nodes in the order of G; d and e, a component without a kept node, are gone, and so
    # are the loop and the edge of weight 0.
    assert list(H.nodes(data=True)) == [(v, {"color": "red"}) for v in "acf"]
    assert list(H.edges(data=True)) == [("a", "c", {"n": 4.0, "direct_weight": 3.0})]
    assert H.graph == {"name": "six", "when": 1}
    H.nodes["a"]["color"] = "blue"
    assert G.nodes["a"]["color"] == "red"
    assert nx.to_dict_of_dicts(G) == before


def test_small_choices():
    G = nx.karate_club_graph()
    one = nb.kron_reduction(G, [3])
    assert list(one) == [3] and not one.edges
    everything = nb.kron_reduction(G, iter(G))
    assert _weights(everything) == _weights(G)
    assert _weights(nb.kron_reduction(G, [0, 1, 1, 0])) == _weights(
        nb.kron_reduction(G, [0, 1])
    )
    assert len(nb.kron_reduction(nx.Graph(), [])) == 0
    assert not nb.kron_reduction(nx.empty_graph(3), [0, 1]).edges


@pytest.mark.parametrize("size", [1e-300, 1e300])
def test_very_small_and_large_weights(size):
    G = nx.star_graph(3)
    nx.set_edge_attributes(G, size, "weight")
    H = nb.kron_reduction(G, [1, 2, 3])
    assert [w for *_, w in H.edges(data="weight")] == pytest.approx([size / 3] * 3)


def test_numbers_of_other_types():
    G = nx.star_graph(2)
    G.add_edge(0, 1, weight=Decimal(1))
    G.add_edge(0, 2, weight=np.int8(1))
    assert nb.kron_reduction(G, [1, 2]).edges[1, 2]["weight"] == 0.5


def test_measures_for_merged_nodes_say_that_they_do_not_apply():
    G = nx.karate_club_graph()
    H = nb.kron_reduction(G, range(10))
    with pytest.raises(nx.NetworkXError, match="no list of members"):
        nb.uncoarsen(H, "club")
    with pytest.raises(nx.NetworkXError, match="no list of members"):
        nb.coarsening_quality(G, H)


def test_description():
    G = nx.karate_club_graph()
    text = nb.describe_backbone(
        "kron_reduction", original=G, backbone=nb.kron_reduction(G, range(10))
    )
    assert text.startswith("We coarsened the network by Kron reduction (")
    assert "10 nodes in place of 34" in text


@pytest.mark.parametrize(
    "nodes, error, message",
    [
        ([0, 9], ValueError, "9, which is not a node"),
        ([], ValueError, "nodes is empty"),
        ("01", TypeError, "collection of nodes"),
        (0, TypeError, "collection of nodes"),
    ],
)
def test_wrong_nodes(nodes, error, message):
    with pytest.raises(error, match=message):
        nb.kron_reduction(nx.path_graph(3), nodes, weight=None)


def test_wrong_graphs():
    G = nx.path_graph(3)
    with pytest.raises(nx.NetworkXError, match="no 'weight' attribute"):
        nb.kron_reduction(G, [0, 2])
    G.add_edge(0, 1, weight=-1)
    G.add_edge(1, 2, weight=1)
    with pytest.raises(nx.NetworkXError, match="kron_reduction: edge"):
        nb.kron_reduction(G, [0, 2])
    for cls in (nx.DiGraph, nx.MultiGraph):
        with pytest.raises(nx.NetworkXNotImplemented):
            nb.kron_reduction(cls(G), [0, 2])
