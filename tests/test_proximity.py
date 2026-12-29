"""Known-answer and convention tests for nx_backbone.proximity.

Shared behavior (attributes, multigraph rejection, empty graphs, mixed labels,
no input mutation) is covered by ``test_api_contract.py``.
"""

import itertools
import math
import random
from fractions import Fraction
from itertools import combinations, product

import networkx as nx
import pytest

import nx_backbone as nb
from nx_backbone import (
    adamic_adar_index,
    cosine_backbone,
    dice_backbone,
    graph_distance_proximity,
    hub_depressed_index,
    hub_promoted_index,
    jaccard_backbone,
    lhn_local_index,
    link_reliability,
    local_path_index,
    neighborhood_overlap,
    preferential_attachment_score,
    resource_allocation_index,
)

NEIGHBORHOOD_SCORES = [
    (neighborhood_overlap, "overlap"),
    (jaccard_backbone, "jaccard"),
    (dice_backbone, "dice"),
    (cosine_backbone, "cosine"),
    (hub_promoted_index, "hpi"),
    (hub_depressed_index, "hdi"),
    (lhn_local_index, "lhn_local"),
    (preferential_attachment_score, "pa"),
    (adamic_adar_index, "adamic_adar"),
    (resource_allocation_index, "resource_allocation"),
]


def test_complete_graph_known_values(complete4):
    # In K4 every pair has degree 3 and shares 2 common neighbors (degree 3).
    # Local path: (A^2)_{01} = 2 and (A^3)_{01} = 7, so 2 + 0.01 * 7.
    expected = {
        "overlap": 2,
        "jaccard": 2 / 4,
        "dice": 2 * 2 / 6,
        "cosine": 2 / 3,
        "hpi": 2 / 3,
        "hdi": 2 / 3,
        "lhn_local": 2 / 9,
        "pa": 9,
        "adamic_adar": 2 / math.log(3),
        "resource_allocation": 2 / 3,
        "lp": 2.07,
    }
    for func, attr in [*NEIGHBORHOOD_SCORES, (local_path_index, "lp")]:
        H = func(complete4)
        for u, v, score in H.edges(data=attr):
            assert score == pytest.approx(expected[attr]), (attr, u, v)


def test_neighborhood_overlap_path_graph():
    # Nodes 1 and 2 share no common neighbors.
    assert neighborhood_overlap(nx.path_graph(4))[1][2]["overlap"] == 0


class TestGraphDistanceProximity:
    def test_existing_edges_only_by_default(self):
        G = nx.path_graph(4)
        H = graph_distance_proximity(G)
        assert H[0][1]["dist"] == 1.0
        assert H.number_of_edges() == G.number_of_edges()
        assert not H.has_edge(0, 2)

    def test_all_pairs_mode(self):
        G = nx.path_graph(4)
        H = graph_distance_proximity(G, all_pairs=True)
        assert H.number_of_edges() == 6
        assert H[0][2]["dist"] == 0.5
        assert H[0][3]["dist"] == 1.0 / 3.0

    def test_all_pairs_mode_directed(self):
        G = nx.DiGraph([(0, 1), (1, 2)])
        H = graph_distance_proximity(G, all_pairs=True)
        assert H.number_of_edges() == 6
        assert H[0][2]["dist"] == 0.5
        assert H[2][0]["dist"] == 0.0


class TestSelfLoops:
    @pytest.fixture
    def looped(self):
        G = nx.Graph([(0, 1), (1, 2), (0, 2), (2, 3)])
        G.add_edge(0, 0)
        return G

    def test_self_loop_is_not_a_common_neighbor(self):
        G = nx.Graph([(0, 1)])
        G.add_edge(0, 0)
        assert neighborhood_overlap(G)[0][1]["overlap"] == 0
        assert jaccard_backbone(G)[0][1]["jaccard"] == 0.0
        assert resource_allocation_index(G)[0][1]["resource_allocation"] == 0.0

    def test_degrees_ignore_self_loops(self, looped):
        # Same scores as without the self-loop.
        plain = looped.copy()
        plain.remove_edge(0, 0)
        for func, attr in NEIGHBORHOOD_SCORES:
            H, P = func(looped), func(plain)
            for u, v in plain.edges():
                assert H[u][v][attr] == P[u][v][attr], attr

    def test_self_loops_score_zero(self, looped):
        # A node shares all its neighbors with itself, which would beat every edge.
        for func, attr in [*NEIGHBORHOOD_SCORES, (local_path_index, "lp")]:
            for G in (looped, looped.to_directed()):
                assert func(G)[0][0][attr] == 0, attr

    def test_local_path_index_ignores_self_loops(self, looped):
        plain = looped.copy()
        plain.remove_edge(0, 0)
        H, P = local_path_index(looped), local_path_index(plain)
        for u, v in plain.edges():
            assert H[u][v]["lp"] == pytest.approx(P[u][v]["lp"])

    def test_graph_distance_self_loop_zero(self, looped):
        H = graph_distance_proximity(looped)
        assert H[0][0]["dist"] == 0.0
        assert H[0][1]["dist"] == 1.0


class TestDirected:
    @pytest.fixture
    def D(self):
        # successors: 0 -> {1, 2}, 1 -> {2}, 2 -> {3}, 3 -> {0, 1}
        return nx.DiGraph([(0, 1), (0, 2), (1, 2), (2, 3), (3, 0), (3, 1)])

    def test_out_degree_denominators(self, D):
        # common successors of (0, 1): {2}; out-degrees k0 = 2, k1 = 1
        assert neighborhood_overlap(D)[0][1]["overlap"] == 1
        assert jaccard_backbone(D)[0][1]["jaccard"] == pytest.approx(1 / 2)
        assert dice_backbone(D)[0][1]["dice"] == pytest.approx(2 / 3)
        assert cosine_backbone(D)[0][1]["cosine"] == pytest.approx(1 / math.sqrt(2))
        assert hub_promoted_index(D)[0][1]["hpi"] == pytest.approx(1.0)
        assert hub_depressed_index(D)[0][1]["hdi"] == pytest.approx(0.5)
        assert lhn_local_index(D)[0][1]["lhn_local"] == pytest.approx(0.5)
        assert preferential_attachment_score(D)[0][1]["pa"] == 2
        # z = 2 has out-degree 1: RA adds 1/1; AA skips log(1) = 0
        assert resource_allocation_index(D)[0][1]["resource_allocation"] == 1.0
        assert adamic_adar_index(D)[0][1]["adamic_adar"] == 0.0

    def test_local_path_directed_walks(self, D):
        np = pytest.importorskip("numpy")
        pytest.importorskip("scipy")
        H = local_path_index(D, epsilon=0.5)
        A = nx.to_numpy_array(D, nodelist=list(D), weight=None)
        S = A @ A + 0.5 * (A @ A @ A)
        idx = {n: i for i, n in enumerate(D)}
        for u, v in D.edges():
            assert H[u][v]["lp"] == pytest.approx(S[idx[u], idx[v]])
        assert np.isfinite(H[0][1]["lp"])


class TestLocalPathWeight:
    def test_default_is_unweighted(self, weighted_triangle):
        pytest.importorskip("scipy")
        H = local_path_index(weighted_triangle, epsilon=0.1)
        # each edge: one 2-walk and three 3-walks in a triangle; weights ignored
        for u, v in H.edges():
            assert H[u][v]["lp"] == pytest.approx(1 + 0.1 * 3)

    def test_weighted_variant(self, weighted_triangle):
        pytest.importorskip("scipy")
        H = local_path_index(weighted_triangle, epsilon=0.0, weight="weight")
        # (A^2)_{01} = w02 * w21 = 2 * 1
        assert H[0][1]["lp"] == pytest.approx(2.0)

    def test_large_integer_weights_do_not_overflow(self):
        # K4 with equal weights w: A^2 = 2 w^2, A^3 = 7 w^3 off the diagonal,
        # and 7 w^3 is above 2^63 here (#154).
        pytest.importorskip("scipy")
        w = 3_000_000
        G = nx.complete_graph(4)
        nx.set_edge_attributes(G, w, "weight")
        H = local_path_index(G, epsilon=0.01, weight="weight")
        assert H[0][1]["lp"] == pytest.approx(2 * w**2 + 0.01 * 7 * w**3)


def test_graph_distance_searches_only_for_all_pairs(monkeypatch):
    for G in (
        nx.gnp_random_graph(9, 0.2, seed=s, directed=s % 2 == 1) for s in range(8)
    ):
        dist = dict(nx.all_pairs_shortest_path_length(G))
        H = graph_distance_proximity(G, all_pairs=True)
        pairs = itertools.permutations(G, 2)
        assert H.number_of_edges() == (72 if G.is_directed() else 36)
        for u, v in pairs:
            assert H[u][v]["dist"] == (1 / dist[u][v] if v in dist[u] else 0)

    def refuse(*args):
        raise AssertionError("no search is needed")

    monkeypatch.setattr(nx, "single_source_shortest_path_length", refuse)
    H = graph_distance_proximity(nx.path_graph(4))
    assert [d for *_, d in H.edges(data="dist")] == [1, 1, 1]


def test_graph_distance_all_pairs_keeps_attributes():
    G = nx.path_graph(3, create_using=nx.Graph)
    G.graph["name"] = "path"
    G[0][1][5] = "non-string key"
    H = graph_distance_proximity(G, all_pairs=True)
    assert H.graph == {"name": "path"}
    assert H[0][1] == {5: "non-string key", "dist": 1.0}
    assert H[0][2] == {"dist": 0.5}


def test_local_path_index_small_numpy_weights(request):
    # #153: sums of products of uint8 weights wrapped around at 256.
    if request.config.nx_test_backend:
        pytest.skip("the backend test harness rejects NumPy scalar attributes")
    np = pytest.importorskip("numpy")
    G = nx.complete_graph(4)
    nx.set_edge_attributes(G, 100, "weight")
    want = nb.local_path_index(G, weight="weight")
    for dtype in (np.uint8, np.int8, np.float16):
        N = G.copy()
        nx.set_edge_attributes(N, dtype(100), "weight")
        got = nb.local_path_index(N, weight="weight")
        assert dict(got.edges.items()) == dict(want.edges.items()), dtype


def _partitions(nodes):
    """Every partition of a list into groups."""
    if not nodes:
        yield []
        return
    first, *rest = nodes
    for partition in _partitions(rest):
        yield [[first], *partition]
        for i, block in enumerate(partition):
            yield [*partition[:i], [first, *block], *partition[i + 1 :]]


def _exact_reliability(G):
    """Eqs. 3 and 4 of Guimera & Sales-Pardo (2009), summed over all partitions."""
    total, scores = Fraction(0), dict.fromkeys(G.edges(), Fraction(0))
    for partition in _partitions(list(G)):
        weight, value = Fraction(1), {}
        for i, a in enumerate(partition):
            for b in partition[i:]:
                pairs = [*combinations(a, 2)] if a is b else [*product(a, b)]
                r, n_links = len(pairs), sum(G.has_edge(*p) for p in pairs)
                weight /= (r + 1) * math.comb(r, n_links)
                for u, v in pairs:
                    value[u, v] = value[v, u] = Fraction(n_links + 1, r + 2)
        total += weight
        for e in scores:
            scores[e] += weight * value[e]
    return {e: float(x / total) for e, x in scores.items()}


class TestLinkReliability:
    @pytest.fixture(autouse=True)
    def _numpy(self):
        pytest.importorskip("numpy")

    def test_partitions_are_all_partitions(self):
        assert [len([*_partitions([*range(n)])]) for n in range(7)] == [
            1, 1, 2, 5, 15, 52, 203,
        ]  # fmt: skip

    def test_matches_the_sum_over_all_partitions(self):
        two_triangles = nx.Graph(nx.barbell_graph(3, 0))
        isolated = nx.star_graph(3)
        isolated.add_nodes_from("xy")
        graphs = {
            "single edge": nx.path_graph(2),
            "path": nx.path_graph(5),
            "two triangles": two_triangles,
            "two-mode": nx.complete_bipartite_graph(2, 4),
            "star and isolated nodes": isolated,
            "random": nx.gnm_random_graph(7, 11, seed=4),
        }
        for name, G in graphs.items():
            H = link_reliability(G, samples=100, burn_in=10, chains=150, seed=1)
            for (u, v), want in _exact_reliability(G).items():
                got = H[u][v]["link_reliability"]
                assert got == pytest.approx(want, abs=0.015), (name, u, v)

    def test_finds_added_links_where_common_neighbors_cannot(self):
        # Two-mode network: links within a mode are the false ones, and they
        # are the only ones whose endpoints share neighbors.
        G = nx.davis_southern_women_graph()
        added = [
            ("Evelyn Jefferson", "Theresa Anderson"),
            ("E1", "E4"),
            ("Nora Fayette", "Sylvia Avondale"),
        ]
        G.add_edges_from(added)
        H, J = link_reliability(G, seed=3), jaccard_backbone(G)

        def rank(scored, attr):
            order = sorted(scored.edges, key=lambda e: scored.edges[e][attr])
            return [i for i, e in enumerate(order) if set(e) in map(set, added)]

        assert max(rank(H, "link_reliability")) < 12
        assert min(rank(J, "jaccard")) > 80

    def test_order_and_seed(self):
        G = nx.karate_club_graph()
        kwargs = {"samples": 5, "burn_in": 5, "chains": 2}
        scores = nx.get_edge_attributes(
            link_reliability(G, seed=5, **kwargs), "link_reliability"
        )
        same = link_reliability(G, seed=random.Random(5), **kwargs)
        reordered = nx.Graph()
        reordered.add_nodes_from(reversed([*G]))
        reordered.add_edges_from((v, u) for u, v in reversed([*G.edges()]))
        again = link_reliability(reordered, seed=5, **kwargs)
        other = link_reliability(G, seed=6, **kwargs)
        for (u, v), x in scores.items():
            assert same[u][v]["link_reliability"] == x
            assert again[u][v]["link_reliability"] == x
        assert scores != nx.get_edge_attributes(other, "link_reliability")

    def test_self_loops_and_weights_are_ignored(self):
        G = nx.karate_club_graph()
        plain = nx.Graph(G.edges())
        looped = G.copy()
        looped.add_edge(3, 3, weight=float("nan"))
        kwargs = {"samples": 3, "burn_in": 3, "chains": 2, "seed": 1}
        H, P = link_reliability(looped, **kwargs), link_reliability(plain, **kwargs)
        assert H[3][3]["link_reliability"] == 0
        for u, v, x in P.edges(data="link_reliability"):
            assert H[u][v]["link_reliability"] == x

    def test_only_self_loops(self):
        H = link_reliability(nx.Graph([(0, 0)]))
        assert H[0][0]["link_reliability"] == 0

    def test_invalid_arguments(self):
        G = nx.path_graph(3)
        for kwargs in ({"samples": 0}, {"burn_in": -1}, {"chains": 0}):
            with pytest.raises(ValueError, match=next(iter(kwargs))):
                link_reliability(G, **kwargs)
        assert link_reliability(G, samples=1, burn_in=0, chains=1).number_of_edges()


def _weighted_by_definition(G, u, v):
    """Weighted Dice and cosine from rows of the weight matrix."""
    import numpy as np

    W = nx.to_numpy_array(G)
    np.fill_diagonal(W, 0)
    nodes = list(G)
    a, b = W[nodes.index(u)], W[nodes.index(v)]
    common = np.array([z in G[u] and z in G[v] and z not in (u, v) for z in nodes])
    dice = (a + b)[common].sum() / max(a.sum() + b.sum(), 1e-300)
    return dice, a @ b / max(np.sqrt((a @ a) * (b @ b)), 1e-300)


@pytest.mark.parametrize("directed", [False, True])
def test_weighted_dice_and_cosine_are_as_defined(directed):
    rng = random.Random(5)
    for seed in range(5):
        G = nx.gnp_random_graph(12, 0.5, seed=seed, directed=directed)
        G.add_edge(3, 3)
        for *_, data in G.edges(data=True):
            data["weight"] = rng.choice([0, 0.1, 1, 2.5, 40])
        D = dice_backbone(G, weight="weight")
        C = cosine_backbone(G, weight="weight")
        for u, v in G.edges():
            want = (0, 0) if u == v else _weighted_by_definition(G, u, v)
            assert D[u][v]["dice"] == pytest.approx(want[0], abs=1e-12)
            assert C[u][v]["cosine"] == pytest.approx(want[1], abs=1e-12)
            assert 0 <= C[u][v]["cosine"] <= 1 and 0 <= D[u][v]["dice"] <= 1


@pytest.mark.parametrize(
    ("score", "key"), [(dice_backbone, "dice"), (cosine_backbone, "cosine")]
)
def test_weighted_similarity_does_not_depend_on_unit_or_order(score, key):
    G = nx.les_miserables_graph()
    want = nx.get_edge_attributes(score(G, weight="weight"), key)
    R = nx.Graph()
    R.add_edges_from((v, u, d) for u, v, d in reversed(list(G.edges(data=True))))
    other = score(R, weight="weight")
    assert want == {(u, v): other[u][v][key] for u, v in want}
    for unit in (1e-300, 1e305):
        scaled = nx.Graph()
        scaled.add_weighted_edges_from(
            (u, v, w * unit) for u, v, w in G.edges.data("weight")
        )
        got = score(scaled, weight="weight")
        assert want == pytest.approx({(u, v): got[u][v][key] for u, v in want})
    # Equal weights change nothing, and None ignores them.
    plain = nx.get_edge_attributes(score(G), key)
    assert nx.get_edge_attributes(score(G, weight=None), key) == plain
    nx.set_edge_attributes(G, 0.3, "same")
    assert nx.get_edge_attributes(score(G, weight="same"), key) == pytest.approx(plain)


@pytest.mark.parametrize("score", [dice_backbone, cosine_backbone])
def test_weighted_similarity_checks_its_input(score):
    G = nx.complete_graph(4)
    with pytest.raises(nx.NetworkXError, match="has no 'weight' attribute"):
        score(G, weight="weight")
    nx.set_edge_attributes(G, 0, "weight")
    assert {
        s for *_, d in score(G, weight="weight").edges(data=True) for s in d.values()
    } == {0}
    G[0][1]["weight"] = -1
    with pytest.raises(nx.NetworkXError, match="negative"):
        score(G, weight="weight")
    B = nx.complete_bipartite_graph(2, 3)
    with pytest.raises(ValueError, match="do not work together"):
        score(B, sides="bipartite", weight="weight")


def test_weights_help_only_if_they_show_the_groups():
    """The claim in the Notes: larger inside groups, or without information."""
    rng = random.Random(2)
    better = {}
    for ratio in (3, 1):
        G = nx.Graph()
        for i, j in itertools.combinations(range(120), 2):
            same = i % 4 == j % 4
            if rng.random() < (0.55 if same else 0.25):
                w = rng.expovariate(1) * (ratio if same else 1) + 0.05
                G.add_edge(i, j, weight=w, same=same)
        for weight in (None, "weight"):
            H = cosine_backbone(G, weight=weight)
            pair = {True: [], False: []}
            for *_, d in H.edges(data=True):
                pair[d["same"]].append(d["cosine"])
            wins = sum(a > b for a in pair[True] for b in pair[False])
            better[ratio, weight] = wins / (len(pair[True]) * len(pair[False]))
    assert better[3, "weight"] > better[3, None] + 0.03
    assert better[1, "weight"] < better[1, None] - 0.03
