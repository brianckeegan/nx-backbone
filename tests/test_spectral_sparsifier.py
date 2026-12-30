"""Tests for nx_backbone.spectral_sparsifier."""

import math
import random

import networkx as nx
import numpy as np
import pytest

import nx_backbone as nb


def _laplacian(G, nodes, weight="weight"):
    A = nx.to_numpy_array(G, nodes, weight=weight)
    np.fill_diagonal(A, 0)
    return np.diag(A.sum(1)) - A


def _factors(G, H, nodes, weight="spectral_weight"):
    """The least and the most by which H scales the quadratic form of a connected part of G."""
    values, vectors = np.linalg.eigh(_laplacian(G, nodes))
    Z = vectors[:, 1:] / np.sqrt(values[1:])
    ratios = np.linalg.eigvalsh(Z.T @ _laplacian(H, nodes, weight) @ Z)
    return ratios[0], ratios[-1]


def _kept(H):
    return {frozenset(e[:2]) for e in H.edges(data="spectral_keep") if e[2]}


def _random(n, p, seed=1, low=1.0, high=10.0):
    G = nx.gnp_random_graph(n, p, seed=seed)
    rng = np.random.default_rng(seed)
    for *_, d in G.edges(data=True):
        d["weight"] = float(rng.uniform(low, high))
    return G


def _pieces():
    """Components of 1, 2, 6, 12 and 25 nodes, with bridges and self-loops."""
    G = nx.disjoint_union_all(
        [
            nx.empty_graph(1),
            nx.path_graph(2),
            nx.barbell_graph(3, 0),
            nx.complete_graph(12),
            nx.connected_watts_strogatz_graph(25, 8, 0.3, seed=1),
        ]
    )
    rng = random.Random(1)
    nx.set_edge_attributes(G, {e: rng.randint(1, 9) for e in G.edges}, "weight")
    G.add_edge(0, 0, weight=5)
    G.add_edge(10, 10, weight=5)
    return G


NETWORKS = {
    "karate_club": nx.karate_club_graph,
    "les_miserables": nx.les_miserables_graph,
    "southern_women": lambda: nx.Graph(nb.load_dataset("southern_women")),
    "complete": lambda: _random(40, 1.0, low=1.0, high=1.0),
    "weights over six orders": lambda: nx.Graph(
        (u, v, {"weight": 10 ** (d["weight"] - 5)})
        for u, v, d in _random(40, 0.5, high=7.0).edges(data=True)
    ),
    "in pieces": _pieces,
}


@pytest.mark.parametrize("d", [1.05, 1.5, 2, 4, 9])
@pytest.mark.parametrize("name", NETWORKS)
def test_theorem(name, d):
    """Theorem 1.1, for each component."""
    G = NETWORKS[name]()
    if name == "southern_women":
        nx.set_edge_attributes(G, 1, "weight")
    H = nb.spectral_sparsifier(G, d)
    root, errors = math.sqrt(d), [0.0]
    bound = (d + 1 + 2 * root) / (d + 1 - 2 * root)
    for nodes in nx.connected_components(G):
        nodes = sorted(nodes, key=str)
        if len(nodes) == 1:
            continue
        part = H.subgraph(nodes)
        assert nx.is_connected(nb.boolean_filter(part, "spectral_keep"))
        least, most = _factors(G, H, nodes)
        assert most / least <= bound * (1 + 1e-9)
        errors += [1 - least, most - 1]
        # At most d (n - 1) edges, rounded up for every biconnected component.
        blocks = [len(b) - 1 for b in nx.biconnected_components(part)]
        assert sum(blocks) == len(nodes) - 1
        assert len(_kept(part)) <= sum(math.ceil(d * b) for b in blocks)
    error = H.graph["spectral_error"]
    assert error == pytest.approx(max(errors), abs=1e-8)
    assert error <= 2 * root / (d + 1) + 1e-9


def _plain(G, d):
    """The algorithm as the paper writes it, with matrix inverses (one block only)."""
    nodes, edges = sorted(G, key=str), sorted(G.edges, key=lambda e: (*map(str, e),))
    w = np.array([G.edges[e]["weight"] for e in edges], dtype=float)
    values, vectors = np.linalg.eigh(_laplacian(G, nodes))
    root_inverse = vectors[:, 1:] / np.sqrt(values[1:])
    at = {v: i for i, v in enumerate(nodes)}
    V = np.array([root_inverse[at[u]] - root_inverse[at[v]] for u, v in edges])
    V *= np.sqrt(w)[:, None]
    N, r = len(nodes) - 1, math.sqrt(d)
    np.testing.assert_allclose(V.T @ V, np.eye(N), atol=1e-9)
    # Section 3.3: the constants, and the start of the barriers.
    d_low, d_up = 1, (r + 1) / (r - 1)
    e_low, e_up = 1 / r, (r - 1) / (d + r)
    low, up = -N / e_low, N / e_up
    eye, A, s = np.eye(N), np.zeros((N, N)), np.zeros(len(edges))

    def phi_up(u, A):
        return np.trace(np.linalg.inv(u * eye - A))

    def phi_low(x, A):
        return np.trace(np.linalg.inv(A - x * eye))

    for _ in range(math.ceil(d * N)):
        U = np.linalg.inv((up + d_up) * eye - A)
        W = np.linalg.inv(A - (low + d_low) * eye)
        U_A = np.array(
            [
                v @ U @ U @ v / (phi_up(up, A) - phi_up(up + d_up, A)) + v @ U @ v
                for v in V
            ]
        )
        L_A = np.array(
            [v @ W @ W @ v / (phi_low(low + d_low, A) - phi_low(low, A)) - v @ W @ v
             for v in V]
        )  # fmt: skip
        assert L_A.sum() >= U_A.sum()  # Lemma 3.5
        k = int(np.argmax(L_A - U_A))
        s[k] += 1 / U_A[k]
        B = A + np.outer(V[k], V[k]) / U_A[k]
        # Neither potential grows, and no eigenvalue crosses a barrier.
        assert phi_up(up + d_up, B) <= phi_up(up, A) * (1 + 1e-9) <= e_up * (1 + 1e-6)
        assert (
            phi_low(low + d_low, B)
            <= phi_low(low, A) * (1 + 1e-9)
            <= e_low * (1 + 1e-6)
        )
        A, low, up = B, low + d_low, up + d_up
        ends = np.linalg.eigvalsh(A)
        assert low < ends[0] and ends[-1] < up
    return {
        frozenset(e): x * y * 2 / (ends[0] + ends[-1])
        for e, x, y in zip(edges, w, s, strict=True)
    }


@pytest.mark.parametrize("d", [1.3, 2, 3])
@pytest.mark.parametrize("seed", [1, 2, 3])
def test_the_algorithm_of_the_paper(d, seed):
    G = _random(12, 0.6, seed=seed)
    assert nx.is_biconnected(G)
    H = nb.spectral_sparsifier(G, d)
    found = {frozenset(e[:2]): e[2] for e in H.edges(data="spectral_weight")}
    assert found == pytest.approx(_plain(G, d), rel=1e-8)


def test_bridges_and_loops():
    G = _pieces()
    H = nb.spectral_sparsifier(G)
    for u, v in nx.bridges(G):
        assert H.edges[u, v]["spectral_weight"] == G.edges[u, v]["weight"]
    for e in [(0, 0), (10, 10)]:
        assert H.edges[e]["spectral_keep"] is False
        assert H.edges[e]["spectral_weight"] == 0
    tree = nx.random_labeled_tree(30, seed=1)
    nx.set_edge_attributes(tree, 3, "weight")
    H = nb.spectral_sparsifier(tree, 1.01)
    assert H.graph["spectral_error"] == 0
    assert {w for *_, w in H.edges(data="spectral_weight")} == {3}


def test_components_do_not_affect_each_other():
    G = _pieces()
    H = nb.spectral_sparsifier(G, 1.7)
    for nodes in nx.connected_components(G):
        alone = nb.spectral_sparsifier(G.subgraph(nodes), 1.7)
        assert nx.utils.edges_equal(
            list(alone.edges(data=True)), list(H.subgraph(nodes).edges(data=True))
        )


def test_order_and_unit_do_not_matter():
    G = nx.les_miserables_graph()
    H = nb.spectral_sparsifier(G)
    R = nx.Graph()
    R.add_nodes_from(reversed(list(G)))
    R.add_edges_from((v, u, d) for u, v, d in reversed(list(G.edges(data=True))))
    for u, v, d in nb.spectral_sparsifier(R).edges(data=True):
        assert d == H.edges[u, v]
    for _, _, d in R.edges(data=True):
        d["weight"] *= 1e200
    scaled = nb.spectral_sparsifier(R)
    assert _kept(scaled) == _kept(H)
    for u, v, w in scaled.edges(data="spectral_weight"):
        assert w == pytest.approx(1e200 * H.edges[u, v]["spectral_weight"], rel=1e-6)


@pytest.mark.parametrize("d", [1.05, 1.5, 2])
def test_ties(d):
    """Every edge of a complete graph is alike; the first in order wins, not the rounding."""
    G = nx.complete_graph(9)
    kept = []
    for a in (1, 0.1, 3, 7e-9):
        nx.set_edge_attributes(G, a, "weight")
        kept.append(_kept(nb.spectral_sparsifier(G, d)))
    assert frozenset((0, 1)) in kept[0]
    assert all(k == kept[0] for k in kept)


def test_numbers_in_the_docstring():
    G = nx.les_miserables_graph()
    for d, edges, error in [(2, 117, 0.61), (4, 161, 0.39)]:
        H = nb.spectral_sparsifier(G, d)
        assert len(_kept(H)) == edges
        assert H.graph["spectral_error"] == pytest.approx(error, abs=0.005)
    # The random draws of effective_resistance_sparsifier with as many edges.
    edges, errors, connected = [], [], 0
    for seed in range(100):
        H = nb.effective_resistance_sparsifier(G, 200, seed=seed)
        kept = nb.boolean_filter(H, "resistance_keep")
        edges.append(kept.number_of_edges())
        connected += nx.is_connected(kept)
        least, most = _factors(G, H, list(G), "resistance_weight")
        errors.append(max(1 - least, most - 1))
    assert np.mean(edges) == pytest.approx(121, abs=0.5)
    assert np.mean(errors) == pytest.approx(1.74, abs=0.005)
    assert connected == 6


def test_random_graph_in_the_docstring():
    G = _random(100, 0.5)
    assert G.number_of_edges() == 2466
    H = nb.spectral_sparsifier(G, 8)
    assert len(_kept(H)) == 786
    assert H.graph["spectral_error"] == pytest.approx(0.31, abs=0.005)


def test_input_errors():
    G = nx.complete_graph(4)
    with pytest.raises(nx.NetworkXError, match="no 'weight' attribute"):
        nb.spectral_sparsifier(G)
    nx.set_edge_attributes(G, 1, "weight")
    for bad in (1, 0.5, 0, -2, math.nan, math.inf):
        with pytest.raises(ValueError, match="edges_per_node must be"):
            nb.spectral_sparsifier(G, bad)
    G.add_edge(0, 1, weight=0)
    with pytest.raises(nx.NetworkXError, match="strictly positive"):
        nb.spectral_sparsifier(G)
    for cls in (nx.DiGraph, nx.MultiGraph):
        with pytest.raises(nx.NetworkXNotImplemented):
            nb.spectral_sparsifier(cls(G))
    H = nb.spectral_sparsifier(nx.empty_graph(3))
    assert len(H) == 3 and H.graph["spectral_error"] == 0


@pytest.mark.parametrize("small", [1e-18, 1e-60, 1e-300])
def test_weights_that_are_too_far_apart(small):
    G = nx.barbell_graph(6, 0)
    nx.set_edge_attributes(G, 1.0, "weight")
    G.add_weighted_edges_from([(5, 6, small), (4, 7, small)])
    with pytest.raises(nx.NetworkXError, match="too wide a range"):
        nb.spectral_sparsifier(G)
