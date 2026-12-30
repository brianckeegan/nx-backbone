"""Ollivier-Ricci curvature.

Checked against a literal linear program (all mass, all shortest-path
distances from NetworkX, no shortcuts), against closed forms, and against the
theorem that curvature is linear in the idleness once that is large enough.
"""

import math
import random

import networkx as nx
import numpy as np
import pytest
from scipy import optimize

import nx_backbone as nb

SCORE = "ricci_curvature"


def _curvature(G, **kwargs):
    H = nb.ricci_curvature_backbone(G, **kwargs)
    return {frozenset(e): H.edges[e][SCORE] for e in H.edges}


def _transport_lp(a, b, cost):
    m, n = len(a), len(b)
    rows = [[i == k for i in range(m) for _ in range(n)] for k in range(m)]
    columns = [[j == k for _ in range(m) for j in range(n)] for k in range(n)]
    result = optimize.linprog(
        np.ravel(cost),
        A_eq=np.array(rows + columns, dtype=float),
        b_eq=np.concatenate([a, b]),
        method="highs",
    )
    assert result.status == 0
    return result.fun


def _oracle(G, weight=None, idleness=0.0):
    """The definition, one linear program per edge."""
    distance = dict(nx.all_pairs_shortest_path_length(G))

    def measure(u):
        mass = {v: G[u][v][weight] if weight else 1 for v in G[u] if v != u}
        total = sum(mass.values())
        mass = {v: (1 - idleness) * w / total for v, w in mass.items()}
        return {u: idleness, **mass}

    scores = {}
    for u, v in G.edges:
        if u == v:
            continue
        mu, mv = measure(u), measure(v)
        cost = [[distance[x][y] for y in mv] for x in mu]
        w = _transport_lp(list(mu.values()), list(mv.values()), cost)
        scores[frozenset((u, v))] = 1 - w / distance[u][v]
    return scores


def _networks():
    G = nx.disjoint_union(nx.cycle_graph(5), nx.lollipop_graph(4, 2))
    G.add_edge(0, 0)  # ignored
    H = nx.gnm_random_graph(30, 45, seed=2)
    H.add_edges_from((0, v) for v in range(1, 30, 2))  # a hub
    return {
        "karate": nx.Graph(nx.karate_club_graph().edges),
        "sparse with a hub": H,
        "dense": nx.gnm_random_graph(12, 40, seed=3),
        "disconnected": G,
    }


def test_matches_the_linear_program():
    rng = random.Random(1)
    for name, G in _networks().items():
        for _, _, d in G.edges(data=True):
            d["count"] = rng.randint(1, 20)
            d["real"] = rng.lognormvariate(0, 2)
        for weight, idleness, tol in [
            (None, 0.0, 1e-12),
            ("count", 0.1, 1e-12),
            ("real", 0.123456, 1e-7),
        ]:
            got = _curvature(G, weight=weight, idleness=idleness)
            expected = _oracle(G, weight, idleness)
            for edge, value in expected.items():
                assert got[edge] == pytest.approx(value, abs=tol), (name, weight, edge)


def test_transport_solver():
    # Costs that are not distances, and masses with very different sizes.
    from nx_backbone.proximity import _transport_cost

    rng = np.random.default_rng(0)
    for trial in range(60):
        m, n = rng.integers(1, 9, size=2)
        a = rng.integers(1, 10 ** rng.integers(1, 6), size=m)
        b = rng.integers(1, 10 ** rng.integers(1, 6), size=n)
        a, b = a * b.sum(), b * a.sum()  # equal sums
        scale = math.gcd(*a.tolist(), *b.tolist())
        a, b = a // scale, b // scale
        if a.sum() >= 2**31:
            continue
        cost = rng.integers(0, 4, size=(m, n))
        got = _transport_cost(a, b, cost)
        total = a.sum()
        expected = _transport_lp(a / total, b / total, cost)
        assert got / total == pytest.approx(expected, abs=1e-9), trial


def test_closed_forms():
    for n in (3, 4, 7):  # one of n - 1 units moves one step
        for value in _curvature(nx.complete_graph(n)).values():
            assert value == pytest.approx(1 - 1 / (n - 1))
    for G in (
        nx.cycle_graph(4),
        nx.cycle_graph(9),
        nx.complete_bipartite_graph(3, 5),
        nx.path_graph(2),
        nx.star_graph(6),
        nx.hypercube_graph(3),
    ):
        assert set(_curvature(G).values()) == {0.0}
    # On a tree all the mass crosses the edge: -2 (1 - 1/d_u - 1/d_v)^+.
    T = nx.random_labeled_tree(40, seed=3)
    for edge, value in _curvature(T).items():
        u, v = edge
        expected = -2 * max(0, 1 - 1 / T.degree(u) - 1 / T.degree(v))
        assert value == pytest.approx(expected, abs=1e-12)


def test_linear_in_large_idleness():
    # kappa_p = (1 - p) kappa* for p >= 1 / (1 + largest degree of the ends).
    G = nx.Graph(nx.karate_club_graph().edges)
    half, most = _curvature(G, idleness=0.5), _curvature(G, idleness=0.9)
    for edge, value in half.items():
        assert most[edge] == pytest.approx(value / 5, abs=1e-12)


def test_weights():
    G = nx.gnm_random_graph(25, 70, seed=4)
    plain = _curvature(G)
    rng = random.Random(0)
    for _, _, d in G.edges(data=True):
        d["same"], d["w"] = 2.5, rng.randint(1, 9)
        d["big"] = d["w"] * 10**9
        d["ignored"] = -1
    assert _curvature(G, weight="same") == pytest.approx(plain, abs=1e-8)
    assert _curvature(G, weight="w") != pytest.approx(plain, abs=1e-3)
    # Whole numbers too large for exact masses are rounded, not overflowed.
    expected = _oracle(G, "w")
    assert _curvature(G, weight="big") == pytest.approx(expected, abs=1e-7)


def test_large_whole_weights_do_not_overflow():
    # Moving all the mass costs about 5e9; its square does not fit in 64 bits.
    G = nx.Graph()
    G.add_weighted_edges_from([("x", "u", 20_000_000), ("u", "v", 1), ("v", "y", 4)])
    H = nb.ricci_curvature_backbone(G, idleness=0.05, weight="weight")
    assert H["u"]["v"]["ricci_curvature"] == pytest.approx(-1.52, abs=1e-6)
    P = nx.Graph()
    P.add_weighted_edges_from([(0, 1, 1_996_000), (1, 2, 2_000), (2, 3, 1_996_000)])
    H = nb.ricci_curvature_backbone(P, idleness=0.001, weight="weight")
    assert H[1][2]["ricci_curvature"] == pytest.approx(-1.994)


def test_relabeling_and_order_do_not_matter():
    G = nx.Graph(nx.karate_club_graph().edges)
    expected = _curvature(G)
    labels = {v: (v, str(v), (v,))[v % 3] for v in G}
    nodes, edges = list(G), [tuple(e) for e in G.edges]
    rng = random.Random(5)
    rng.shuffle(nodes)
    rng.shuffle(edges)
    H = nx.Graph()
    H.add_nodes_from(labels[v] for v in nodes)
    H.add_edges_from((labels[v], labels[u]) for u, v in edges)
    got = _curvature(H)
    # Exact, so that ties stay ties.
    assert got == {frozenset(labels[v] for v in e): x for e, x in expected.items()}


def test_separates_groups_that_share_few_neighbors():
    # Sparse groups (the Notes): most edges inside groups are in no triangle.
    def auc(G, scores):
        inside = [scores[e] for e in scores if len({v // 20 for v in e}) == 1]
        between = [scores[e] for e in scores if len({v // 20 for v in e}) == 2]
        wins = sum((x > y) + (x == y) / 2 for x in inside for y in between)
        return wins / (len(inside) * len(between))

    ricci, jaccard = [], []
    for seed in range(6):
        P = [[0.2 if i == j else 0.03 for j in range(4)] for i in range(4)]
        G = nx.Graph(nx.stochastic_block_model([20] * 4, P, seed=seed).edges)
        ricci.append(auc(G, _curvature(G)))
        H = nb.jaccard_backbone(G)
        jaccard.append(auc(G, {frozenset(e): H.edges[e]["jaccard"] for e in H.edges}))
    # Over 20 networks: 0.79 and 0.67.
    assert np.mean(ricci) > 0.7
    assert np.mean(ricci) > np.mean(jaccard) + 0.05


def test_self_loops_and_invalid_input():
    G = nx.Graph([(0, 0), (0, 1), (2, 2)])
    assert _curvature(G) == {frozenset({0}): 1, frozenset({2}): 1, frozenset({0, 1}): 0}
    for idleness in (-0.1, 1, 2, math.nan):
        with pytest.raises(ValueError, match="idleness"):
            nb.ricci_curvature_backbone(G, idleness=idleness)
    with pytest.raises(nx.NetworkXError, match="no 'weight' attribute"):
        nb.ricci_curvature_backbone(G, weight="weight")


def test_weights_stored_as_text():
    G = nx.les_miserables_graph()
    expected = _curvature(G, weight="weight")
    for *_, data in G.edges(data=True):
        data["weight"] = str(data["weight"])
    assert _curvature(G, weight="weight") == expected
