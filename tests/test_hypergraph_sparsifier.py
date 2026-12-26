"""Tests for ``hypergraph_resistance_sparsifier`` (Lee, 2023)."""

import math
import random
from itertools import combinations

import networkx as nx
import pytest

import nx_backbone as nb

np = pytest.importorskip("numpy")
pytest.importorskip("scipy")


def _random_hypergraph(rng, n=14, m=40, largest=5):
    """Distinct hyperedges and their weights; two parts joined by one hyperedge."""
    half = n // 2
    edges = {frozenset({half - 1, half, half + 1}): 0.3}
    while len(edges) < m:
        side = half * rng.randrange(2)
        size = rng.randint(2, largest)
        e = frozenset(rng.sample(range(side, side + half), size))
        edges.setdefault(e, rng.uniform(0.5, 3))
    return list(edges), list(edges.values())


def _energy(weights, x):
    """The definition: every pair of every hyperedge."""
    return sum(
        w * max((x[u] - x[v]) ** 2 for u, v in combinations(e, 2))
        for e, w in weights.items()
        if len(e) > 1
    )


def _literal_importance(edges, weights):
    """w_e * R_max(e) from eqs. (3.1), (3.2), (3.11) and (3.12) of Lee (2023)."""
    nodes = sorted(set().union(*edges))
    chi = {v: np.eye(len(nodes))[i] for i, v in enumerate(nodes)}
    L = np.zeros((len(nodes), len(nodes)))
    for e, w in zip(edges, weights, strict=True):
        pairs = list(combinations(e, 2))
        for i, j in pairs:
            L += w / len(pairs) * np.outer(chi[i] - chi[j], chi[i] - chi[j])
    P = np.linalg.pinv(L, hermitian=True)
    return [
        w
        * max((chi[i] - chi[j]) @ P @ (chi[i] - chi[j]) for i, j in combinations(e, 2))
        for e, w in zip(edges, weights, strict=True)
    ]


def test_probabilities_match_a_literal_transcription():
    for seed in range(4):
        edges, weights = _random_hypergraph(random.Random(seed))
        result = nb.hypergraph_resistance_sparsifier(edges, 10, weights, seed=1)
        importance = _literal_importance(edges, weights)
        assert result.total_importance == pytest.approx(sum(importance))
        for e, x in zip(edges, importance, strict=True):
            assert result.probabilities[e] == pytest.approx(x / sum(importance))
        assert sum(result.probabilities.values()) == pytest.approx(1)
        assert result.total_importance >= 14 - 1


def test_agrees_with_the_graph_sparsifier_for_size_two():
    # Also disconnected, with a bridge, and with labels of different types.
    G = nx.les_miserables_graph()
    G.add_edge("x", 7, weight=2.5)
    G.add_edge(7, (1, 2), weight=0.5)
    edges = list(G.edges())
    weights = [G.edges[e]["weight"] for e in edges]
    for samples in (None, 50, 400):
        H = nb.effective_resistance_sparsifier(G, samples, seed=4)
        result = nb.hypergraph_resistance_sparsifier(edges, samples, weights, seed=4)
        assert result.total_importance == pytest.approx(
            len(G) - nx.number_connected_components(G)
        )
        kept = {frozenset(e) for e in edges if H.edges[e]["resistance_keep"]}
        assert set(result.backbone) == kept == set(result.weights)
        for e in edges:
            d, key = H.edges[e], frozenset(e)
            assert result.probabilities[key] == pytest.approx(
                d["resistance_leverage"] / result.total_importance
            )
            assert result.weights.get(key, 0) == pytest.approx(d["resistance_weight"])


def test_energy_is_unbiased():
    edges, weights = _random_hypergraph(random.Random(5), n=10, m=25)
    rng = np.random.default_rng(0)
    cut = [float(v < 5) for v in range(10)]
    vectors = [cut, *np.eye(10)[:3], *rng.normal(size=(6, 10))]
    exact = [_energy(dict(zip(edges, weights, strict=True)), x) for x in vectors]
    runs = np.array(
        [
            [_energy(result.weights, x) for x in vectors]
            for result in (
                nb.hypergraph_resistance_sparsifier(edges, 20, weights, seed=seed)
                for seed in range(1500)
            )
        ]
    )
    z = (runs.mean(axis=0) - exact) / (runs.std(axis=0, ddof=1) / math.sqrt(len(runs)))
    assert np.abs(z).max() < 4


def test_importance_bounds_the_share_of_the_energy():
    # The bound behind the sampling, against a search for the worst vector.
    rng = np.random.default_rng(1)
    edges, weights = _random_hypergraph(random.Random(6), n=10, m=25)
    given = dict(zip(edges, weights, strict=True))
    result = nb.hypergraph_resistance_sparsifier(edges, 10, weights, seed=0)
    vectors = [
        [float(v in s) for v in range(10)]
        for k in range(1, 6)
        for s in combinations(range(10), k)
    ] + list(rng.normal(size=(300, 10)))
    totals = [_energy(given, x) for x in vectors]
    for e, w in given.items():
        share = max(
            _energy({e: w}, x) / q for x, q in zip(vectors, totals, strict=True)
        )
        assert share <= result.probabilities[e] * result.total_importance + 1e-9
    # The only hyperedge between the two halves holds all the energy of that cut.
    link = frozenset({4, 5, 6})
    assert result.probabilities[link] * result.total_importance >= 1


def test_protects_light_links_better_than_weights_do():
    # The first rows of the docstring's table, on fewer runs: worst error 0.34
    # against 1 for the heaviest hyperedges, over cuts between the groups.
    errors = {"sparsifier": [], "heaviest": []}
    for seed in range(5):
        rng = random.Random(seed)
        given = {}
        for group in range(3):
            for _ in range(250):
                e = rng.sample(range(20 * group, 20 * group + 20), rng.randint(2, 6))
                given[frozenset(e)] = rng.expovariate(1) + 0.2
        for a, b in [(0, 1), (0, 1), (1, 2), (1, 2), (0, 2), (0, 2)]:
            link = {20 * a + rng.randrange(20), 20 * b + rng.randrange(20)}
            given[frozenset(link)] = 0.05
        result = nb.hypergraph_resistance_sparsifier(given, 1000, given.values(), seed)
        heavy = sorted(given, key=given.get, reverse=True)[: len(result)]
        scale = sum(given.values()) / sum(given[e] for e in heavy)
        for name, new in [
            ("sparsifier", result.weights),
            ("heaviest", {e: given[e] * scale for e in heavy}),
        ]:
            for group in range(3):
                x = [float(v // 20 == group) for v in range(60)]
                errors[name].append(abs(_energy(new, x) / _energy(given, x) - 1))
    assert np.mean(errors["heaviest"]) == 1
    assert np.mean(errors["sparsifier"]) < 0.3


def test_new_weights_are_counts_of_draws():
    edges, weights = _random_hypergraph(random.Random(7))
    default = nb.hypergraph_resistance_sparsifier(edges, None, weights, seed=0)
    assert default.samples == math.ceil(
        max(14, default.total_importance) * math.log(14)
    )
    for samples in (1, 30, 500, None):
        result = nb.hypergraph_resistance_sparsifier(edges, samples, weights, seed=2)
        given = dict(zip(edges, weights, strict=True))
        draws = [
            result.weights[e] * result.samples * result.probabilities[e] / given[e]
            for e in result.backbone
        ]
        assert draws == pytest.approx([round(k) for k in draws])
        assert sum(map(round, draws)) == result.samples
        assert len(result) == len(result.weights) <= result.samples
        assert list(result) == [e for e in edges if e in result.weights]
        assert result.fraction_kept == len(result) / 40


def test_seed_and_input_order():
    edges, weights = _random_hypergraph(random.Random(8))
    names = {
        v: ("t", v) if v % 3 == 0 else v if v % 3 == 1 else str(v) for v in range(14)
    }
    edges = [tuple(names[v] for v in e) for e in edges]
    first = nb.hypergraph_resistance_sparsifier(edges, 30, weights, seed=1)
    order = list(range(len(edges)))
    random.Random(0).shuffle(order)
    again = nb.hypergraph_resistance_sparsifier(
        [edges[i][::-1] for i in order], 30, [weights[i] for i in order], seed=1
    )
    assert again.weights == pytest.approx(first.weights)
    assert set(again.backbone) == set(first.backbone)
    other = nb.hypergraph_resistance_sparsifier(edges, 30, weights, seed=2)
    assert set(other.backbone) != set(first.backbone)


def test_duplicates_singletons_and_empty_input():
    H = [("a", "b", "c"), ("c", "b", "a"), ("c", "d"), ("d",), (), ("e",)]
    result = nb.hypergraph_resistance_sparsifier(H, samples=200, seed=0)
    merged = nb.hypergraph_resistance_sparsifier(
        [("a", "b", "c"), ("c", "d")], samples=200, weights=[2, 1], seed=0
    )
    assert result.weights == merged.weights
    assert result.n_nodes == 5
    assert result.probabilities[frozenset("d")] == 0
    assert set(result.backbone) == {frozenset("abc"), frozenset("cd")}
    # Two hyperedges in a row: c-d has importance 1, the triangle 2 (weight 2/3
    # on each side, so R = 1 / (2/3 + 1/3)).
    assert result.total_importance == pytest.approx(3)
    for empty in ([], [()], [("a",), ("b",)]):
        result = nb.hypergraph_resistance_sparsifier(empty, seed=0)
        assert result.backbone == [] and result.weights == {}
        assert result.total_importance == result.samples == 0
        assert result.n_nodes == len(set().union(*empty))
    assert result.fraction_kept == 0


def test_invalid_arguments():
    H = [(1, 2, 3), (3, 4)]
    for bad in ([1], [1, 0], [1, -2], [1, math.nan], [1, math.inf]):
        with pytest.raises(ValueError, match="weights must"):
            nb.hypergraph_resistance_sparsifier(H, weights=bad)
    for bad, error in ((0, ValueError), (-3, ValueError), (2.5, TypeError)):
        with pytest.raises(error):
            nb.hypergraph_resistance_sparsifier(H, samples=bad)
    # A range no double-precision inverse can resolve is refused, by name.
    K = list(combinations(range(4), 2))
    with pytest.raises(nx.NetworkXError, match="hypergraph_resistance_sparsifier"):
        nb.hypergraph_resistance_sparsifier(K, weights=[1e25, 1, 1, 1, 1, 1])


def test_describe():
    H = list(combinations(range(8), 3))
    result = nb.hypergraph_resistance_sparsifier(H, samples=20, seed=0)
    text = nb.describe_backbone(
        "hypergraph_resistance_sparsifier", original=H, backbone=result
    )
    assert f"retains {len(result)} of 56 distinct hyperedges" in text
    assert "Lee, 2023" in text
