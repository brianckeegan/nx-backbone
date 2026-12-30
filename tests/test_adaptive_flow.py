"""Tests for ``adaptive_flow_backbone`` (Katifori, Szollosi & Magnasco, 2010)."""

import itertools
import random

import networkx as nx
import numpy as np
import pytest

import nx_backbone as nb
from nx_backbone import structural


def _weighted(G, seed=0):
    rng = random.Random(seed)
    for *_, d in G.edges(data=True):
        d["weight"] = 0.2 + rng.expovariate(1)
    return G


def _pair_currents(G, conductance):
    """Current in every edge for a unit flow between every pair, one at a time."""
    nodes = list(G)
    L = np.zeros((len(nodes), len(nodes)))
    for (u, v), g in conductance.items():
        i, j = nodes.index(u), nodes.index(v)
        L[i, i] += g
        L[j, j] += g
        L[i, j] -= g
        L[j, i] -= g
    for s, t in itertools.combinations(range(len(nodes)), 2):
        demand = np.zeros(len(nodes))
        demand[s], demand[t] = 1, -1
        x = dict(zip(nodes, np.linalg.lstsq(L, demand, rcond=None)[0], strict=True))
        yield {(u, v): g * (x[u] - x[v]) for (u, v), g in conductance.items()}


def _lost_energy(G, D, gamma):
    """The objective of the docstring, at a material cost of 1."""
    w = nx.get_edge_attributes(G, "weight")
    scale = sum(D[e] ** gamma / w[e] for e in D) ** (1 / gamma)
    g = {e: x / scale * w[e] for e, x in D.items() if x > 0}
    return sum(i**2 / g[e] for flow in _pair_currents(G, g) for e, i in flow.items())


def _solution(G, **kwargs):
    H = nb.adaptive_flow_backbone(G, **kwargs)
    return (
        nx.get_edge_attributes(H, "flow_conductivity"),
        {e for e, k in nx.get_edge_attributes(H, "adaptive_flow_keep").items() if k},
    )


def test_minimum_agrees_with_a_general_optimizer():
    # SciPy on the total effective resistance times the cost, a function of the
    # proportions of D only.  D = z^2 keeps it nonnegative.
    from scipy import optimize

    for seed in range(5):
        G = _weighted(nx.gnm_random_graph(7, 13, seed=seed + 1), seed)
        assert nx.is_connected(G)
        edges = list(G.edges())
        w = np.array([G.edges[e]["weight"] for e in edges])
        b = np.zeros((len(edges), 7))
        for k, (u, v) in enumerate(edges):
            b[k, u], b[k, v] = 1, -1

        def loss(z, w=w, b=b):
            D = z**2
            P = np.linalg.inv((b.T * (D * w)) @ b + 1)
            resistance = 7 * (np.trace(P) - 1 / 7)
            cost = (D / w).sum()
            slope = -7 * w * ((b @ P) ** 2).sum(axis=1)
            return resistance * cost, 2 * z * (slope * cost + resistance / w)

        best = optimize.minimize(
            loss, np.ones(len(edges)), jac=True, method="BFGS", options={"gtol": 1e-7}
        )
        D, kept = _solution(G, tol=1e-8)
        assert _lost_energy(G, D, 1) == pytest.approx(best.fun, rel=1e-7)
        want = best.x**2 / (best.x**2).max()
        assert [D[e] for e in edges] == pytest.approx(want, abs=1e-3)
        assert 6 <= len(kept) < len(edges)
        # The default tolerance is a promise about the energy.
        assert _lost_energy(G, _solution(G)[0], 1) <= best.fun * (1 + 1e-4)


def test_conductivity_follows_the_current():
    # The rule of the model, with currents from one linear solve per pair.
    G = _weighted(nx.gnm_random_graph(14, 40, seed=2))
    for gamma in (1, 0.75, 0.4):
        D, kept = _solution(G, gamma=gamma, tol=1e-9)
        g = {e: D[e] * G.edges[e]["weight"] for e in D if D[e] > 0}
        power = dict.fromkeys(g, 0.0)
        for flow in _pair_currents(G, g):
            for e, i in flow.items():
                power[e] += i**2
        top = max(power.values())
        for e in kept:
            want = (power[e] / top) ** (1 / (1 + gamma))
            assert D[e] == pytest.approx(want, rel=1e-4, abs=1e-4)
        assert max((D[e] for e in D if e not in kept), default=0) < 1e-3


def test_local_minimum_for_small_gamma():
    rng = np.random.default_rng(0)
    G = _weighted(nx.gnm_random_graph(12, 34, seed=3))
    sizes = []
    for gamma in (1, 0.8, 0.5, 0.25):
        D, kept = _solution(G, gamma=gamma, tol=1e-8)
        D = {e: x if e in kept else 0 for e, x in D.items()}
        energy = _lost_energy(G, D, gamma)
        for size in (0.01, 0.1):
            for _ in range(10):
                near = {e: x * np.exp(size * rng.normal()) for e, x in D.items()}
                assert _lost_energy(G, near, gamma) >= energy * (1 - 1e-9)
        sizes.append(len(kept))
    assert sizes == sorted(sizes, reverse=True)
    assert sizes[0] < 34 and sizes[-1] < sizes[0]


def test_trees_components_and_self_loops():
    # In a tree the current is fixed: an edge serves the pairs it separates.
    T = _weighted(nx.random_labeled_tree(20, seed=1))
    for gamma in (1, 0.5):
        D, kept = _solution(T, gamma=gamma)
        assert kept == set(T.edges())
        pairs = {}
        for e in T.edges():
            F = nx.restricted_view(T, [], [e])
            side = len(nx.node_connected_component(F, e[0]))
            pairs[e] = side * (20 - side)
        top = max(pairs.values())
        for e, x in pairs.items():
            assert D[e] == pytest.approx((x / top) ** (1 / (1 + gamma)))
    # Components are solved on their own, on a common scale.
    G = nx.disjoint_union(T, _weighted(nx.complete_graph(6), 1))
    G.add_node("alone")
    G.add_edge(0, 0, weight=5.0)
    G.add_edge("loop", "loop", weight=1.0)
    D, kept = _solution(G)
    single, single_kept = _solution(G.subgraph(range(20, 26)))
    ratio = {D[e] / single[e] for e in single_kept}
    assert max(ratio) == pytest.approx(min(ratio))
    assert {e for e in kept if e[0] >= 20} == single_kept
    assert D[0, 0] == D["loop", "loop"] == 0
    assert not kept & {(0, 0), ("loop", "loop")}
    for empty in (nx.empty_graph(3), nx.Graph()):
        assert nb.adaptive_flow_backbone(empty).number_of_edges() == 0


def test_backbone_stays_connected():
    for seed in range(4):
        G = _weighted(nx.watts_strogatz_graph(40, 8, 0.2, seed=seed), seed)
        for gamma in (1, 0.6, 0.2):
            _, kept = _solution(G, gamma=gamma)
            K = nx.Graph(kept)
            assert len(K) == 40 and nx.is_connected(K)


def test_default_does_not_depend_on_order_and_keeps_symmetry():
    G = _weighted(nx.gnm_random_graph(25, 90, seed=4))
    G = nx.relabel_nodes(G, {i: ("t", i) if i % 2 else str(i) for i in G})
    D, kept = _solution(G)
    nodes, edges = list(G), list(G.edges(data=True))
    random.Random(0).shuffle(nodes)
    random.Random(1).shuffle(edges)
    P = nx.Graph()
    P.add_nodes_from(nodes)
    P.add_edges_from((v, u, d) for u, v, d in edges)
    H = nb.adaptive_flow_backbone(P)
    for e, x in D.items():
        assert H.edges[e]["flow_conductivity"] == pytest.approx(x, abs=1e-9)
        assert H.edges[e]["adaptive_flow_keep"] == (e in kept)
    # All edges of a complete graph are alike.
    K = nx.complete_graph(8)
    nx.set_edge_attributes(K, 3, "weight")
    D, kept = _solution(K)
    assert len(kept) == 28 and min(D.values()) == pytest.approx(1)


def _diffusion(G, scale, time):
    L = np.zeros((len(G), len(G)))
    index = {v: i for i, v in enumerate(G)}
    for u, v, w in G.edges(data="weight"):
        i, j = index[u], index[v]
        L[i, i] += w * scale
        L[j, j] += w * scale
        L[i, j] -= w * scale
        L[j, i] -= w * scale
    values, vectors = np.linalg.eigh(L)
    return (vectors * np.exp(-time * values)) @ vectors.T


def test_preserves_diffusion_better_at_equal_size():
    # The docstring's comparison, on six of its kinds of networks.
    networks = [
        nx.les_miserables_graph(),
        *(
            _weighted(G)
            for G in (
                nx.triangular_lattice_graph(8, 16),
                nx.barabasi_albert_graph(100, 6, seed=0),
                nx.watts_strogatz_graph(100, 10, 0.1, seed=0),
                nx.gnm_random_graph(100, 800, seed=0),
                nx.complete_graph(50),
            )
        ),
    ]
    for G in networks:
        total = G.size(weight="weight")
        time = 1.5 * len(G) / total  # three over the mean strength
        target = _diffusion(G, 1, time)
        flow = nb.boolean_filter(nb.adaptive_flow_backbone(G), "adaptive_flow_keep")
        k = flow.number_of_edges()
        score = {
            "salience": nb.high_salience_skeleton(G),
            "resistance_leverage": nb.effective_resistance_sparsifier(G, 1, seed=0),
            "weight": G,
        }

        def error(B, target=target, total=total, time=time):
            scale = total / B.size(weight="weight")
            return np.linalg.norm(_diffusion(B, scale, time) - target)

        for name, H in score.items():
            top = sorted(G.edges(), key=lambda e: -H.edges[e][name])[:k]
            other = nx.create_empty_copy(G)
            other.add_edges_from((u, v, G.edges[u, v]) for u, v in top)
            assert error(flow) < error(other), name


def test_invalid_input():
    G = _weighted(nx.gnm_random_graph(12, 30, seed=5))
    for bad in (0, -1, 1.5, float("nan")):
        with pytest.raises(ValueError, match="gamma"):
            nb.adaptive_flow_backbone(G, gamma=bad)
    for bad in (0, -1e-3, float("nan")):
        with pytest.raises(ValueError, match="tol"):
            nb.adaptive_flow_backbone(G, tol=bad)
    with pytest.raises(ValueError, match="max_iter"):
        nb.adaptive_flow_backbone(G, max_iter=0)
    with pytest.raises(nx.ExceededMaxIterations, match="max_iter=3"):
        nb.adaptive_flow_backbone(G, max_iter=3)
    K = nx.complete_graph(4)
    nx.set_edge_attributes(K, 1.0, "weight")
    K[0][1]["weight"] = 1e25
    with pytest.raises(nx.NetworkXError, match="too wide a range"):
        nb.adaptive_flow_backbone(K)


def test_the_order_of_a_set_does_not_matter():
    """The components are sets: names are hashed anew in every run."""
    from nx_backbone.structural import _adapted_flow

    G = _weighted(nx.connected_watts_strogatz_graph(30, 6, 0.3, seed=1))
    args = (1.0, "weight", 1e-4, 1000)
    nodes = list(G)
    expected = _adapted_flow(G, nodes, *args)
    for seed in range(3):
        random.Random(seed).shuffle(nodes)
        assert _adapted_flow(G, nodes, *args) == expected


@pytest.mark.parametrize("gamma", [1, 0.5])
def test_dense_graphs_stay_connected(gamma, monkeypatch):
    """The flow through a dense graph has many ways, so that no edge carries much.

    With the real floor this takes more than 1,400 nodes; all edges used to wither.
    """
    monkeypatch.setattr(structural, "_FLOW_FLOOR", 0.05)
    G = nx.complete_graph(40)
    nx.set_edge_attributes(G, 1.0, "weight")
    if gamma == 1:  # the start is optimal, and all edges are alike
        assert len(_solution(G)[1]) == G.number_of_edges()
    G.add_edge(0, 40, weight=1.0)  # one edge that carries much
    for H in (G, _weighted(G.copy())):
        assert nx.is_connected(nx.Graph(list(_solution(H, gamma=gamma)[1])))
