"""Tests for nx_backbone.structural_equivalence."""

import warnings
from decimal import Decimal
from functools import partial

import networkx as nx
import numpy as np
import pytest

import nx_backbone as nb
from nx_backbone import equivalence


def _random(seed, directed, weights=(1, 2), most=9):
    rng = np.random.default_rng(seed)
    n = int(rng.integers(1, most))
    G = nx.gnp_random_graph(n, rng.random(), seed=seed, directed=directed)
    for *_, d in G.edges(data=True):
        d["weight"] = weights[rng.integers(len(weights))]
    return G


def _matrix(G, weight):
    """The weights, with NaN where there is no edge, and without self-loops."""
    A = nx.to_numpy_array(G, weight=weight, nonedge=np.nan)
    np.fill_diagonal(A, np.nan)
    return A


def _slow(G, weight, within=None):
    """Swap every pair of nodes and look for a difference: the definition."""
    A = _matrix(G, weight)
    nodes, classes, names = list(G), {}, {}
    for i, v in enumerate(nodes):
        classes[v] = i
        for j, u in enumerate(nodes[:i]):
            swapped = np.arange(len(A))
            swapped[[i, j]] = j, i
            same = np.array_equal(A[np.ix_(swapped, swapped)], A, equal_nan=True)
            if same and (within is None or within[u] == within[v]):
                classes[v] = classes[u]
                break
    return {v: names.setdefault(c, len(names)) for v, c in classes.items()}


def _groups(classes):
    found = {}
    for v, c in classes.items():
        found.setdefault(c, []).append(v)
    return list(found.values())


def _r_squared(G, classes, weight="weight"):
    H = nb.coarsen_graph(G, classes, weight=weight)
    return nb.coarsening_quality(G, H, weight=weight, k=1)["r_squared"]


@pytest.mark.parametrize("directed", [False, True])
def test_exact_classes_follow_the_definition(directed):
    for seed in range(150):
        G = _random(seed, directed)
        kind = {v: v % 2 for v in G}
        for weight in ("weight", None):
            assert nb.structural_equivalence(G, weight=weight) == _slow(G, weight)
            found = nb.structural_equivalence(G, weight=weight, within=kind)
            assert found == _slow(G, weight, kind)


def test_example_of_hanneman_and_riddle():
    # Chapter 12, figure 12.1: seven classes.
    G = nx.Graph(["AB", "AC", "AD", "BE", "BF", "CG", "DH", "DI"])
    classes = nb.structural_equivalence(G, weight=None)
    assert _groups(classes) == [["A"], ["B"], ["C"], ["D"], ["E", "F"], ["G"], [*"HI"]]
    assert list(classes.values()) == [0, 1, 2, 3, 4, 4, 5, 6, 6]


def test_merging_exact_classes_loses_nothing():
    for name, exact, unweighted in (
        ("karate_club", 34, 29),
        ("c_elegans", 439, 426),
        ("us_airports", 497, 381),
    ):
        G = nb.load_dataset(name)
        for weight, expected in (("weight", exact), (None, unweighted)):
            classes = nb.structural_equivalence(G, weight=weight)
            assert len(set(classes.values())) == expected, name
            assert _r_squared(G, classes, weight) == pytest.approx(1, abs=1e-12)


def test_a_network_with_two_kinds_of_nodes():
    G = nb.load_dataset("sp500_boards")
    assert len(G) == 5036
    assert len(set(nb.structural_equivalence(G).values())) == 1764


def test_an_edge_between_equivalent_nodes():
    # Two friends with the same other friend, and a complete network.
    G = nx.Graph([(0, 1), (0, 2), (1, 2), (2, 3)])
    assert _groups(nb.structural_equivalence(G, weight=None)) == [[0, 1], [2], [3]]
    K = nx.complete_graph(5)
    assert set(nb.structural_equivalence(K, weight=None).values()) == {0}
    # One direction only: they differ.  Both, with the same weight: they do not.
    D = nx.DiGraph([(0, 1), (0, 2), (1, 2)])
    assert len(set(nb.structural_equivalence(D, weight=None).values())) == 3
    D.add_weighted_edges_from([(0, 1, 2), (1, 0, 2), (0, 2, 1), (1, 2, 1)])
    assert _groups(nb.structural_equivalence(D)) == [[0, 1], [2]]
    D.edges[1, 0]["weight"] = 3
    assert len(set(nb.structural_equivalence(D).values())) == 3


def test_self_loops_and_nodes_without_edges():
    G = nx.star_graph(3)
    G.add_edge(1, 1)
    G.add_nodes_from("ab")
    before = nx.to_dict_of_dicts(G)
    groups = _groups(nb.structural_equivalence(G, weight=None))
    assert groups == [[0], [1, 2, 3], ["a", "b"]]
    assert nx.to_dict_of_dicts(G) == before


def test_weights_of_other_types_and_signs():
    G = nx.Graph()
    G.add_weighted_edges_from(
        [("a", "x", 1), ("b", "x", Decimal(1)), ("c", "x", np.float32(1))]
    )
    G.add_weighted_edges_from([("d", "x", -1), ("e", "x", 0)])
    assert _groups(nb.structural_equivalence(G)) == [
        ["a", "b", "c"],
        ["x"],
        ["d"],
        ["e"],
    ]
    # Whole numbers beyond the precision of a float.
    G = nx.Graph()
    G.add_weighted_edges_from([(0, 1, 2**60), (0, 2, 2**60 + 1), (0, 3, 2**60)])
    assert _groups(nb.structural_equivalence(G)) == [[0], [1, 3], [2]]


def test_a_collision_of_the_random_numbers_is_found(monkeypatch):
    # The first sums are all equal, which would put every node into one class.
    calls = []
    mix = equivalence._mix

    def bad(x):
        calls.append(len(x))
        return x * np.uint64(0) if len(calls) <= 2 else mix(x)

    monkeypatch.setattr(equivalence, "_mix", bad)
    G = nx.path_graph(6)
    assert len(set(nb.structural_equivalence(G, weight=None).values())) == 6
    assert len(calls) == 4


@pytest.mark.parametrize("directed", [False, True])
def test_distances_and_centers_of_k_means(directed):
    # Each class of equal nodes counts as many rows, without the entry of a node itself.
    rng = np.random.default_rng(1)
    for seed in range(30):
        G = _random(seed, directed, most=12)
        n = len(G)
        A = nx.to_scipy_sparse_array(G, dtype=float, format="csr")
        classes = np.array([*nb.structural_equivalence(G).values()])
        rep = np.unique(classes, return_index=True)[1][classes]
        rows = equivalence._Rows(A, rep, directed, np.zeros(n, dtype=int))
        q = len(rows.size)
        k = int(rng.integers(1, q + 1))
        label = rng.permutation(np.r_[np.arange(k), rng.integers(k, size=q - k)])
        found = rows.distances(rows.centers(label, k))[classes]
        X = np.hstack([A.toarray(), A.toarray().T][: 1 + directed])
        own = np.arange(X.shape[1]) % n == np.arange(n)[:, None]
        group = label[classes]
        for g in range(k):
            inside = np.ma.array(X, mask=own | (group != g)[:, None])
            center = inside.mean(0).filled(0)
            expected = np.where(own, 0, (X - center) ** 2).sum(1)
            assert found[:, g] == pytest.approx(expected, abs=1e-9)


def test_similar_nodes_find_planted_positions():
    rng = np.random.default_rng(0)
    for directed in (False, True):
        for _ in range(3):
            role = rng.permutation(np.repeat(np.arange(4), 20))
            # Positions with edges mostly to one other position.
            p = np.full((4, 4), 0.05)
            p[[0, 1, 2, 3], [1, 0, 3, 2]] = 0.7
            if directed:
                p[1, 0] = p[3, 2] = 0.05
            A = rng.random((80, 80)) < p[np.ix_(role, role)]
            if not directed:
                A = np.triu(A, 1)
            np.fill_diagonal(A, 0)
            G = nx.from_numpy_array(
                A, create_using=nx.DiGraph if directed else nx.Graph
            )
            for method in ("kmeans", "correlation"):
                found = nb.structural_equivalence(
                    G, n_groups=4, weight=None, method=method, seed=1
                )
                pairs = set(zip(found.values(), role.tolist(), strict=True))
                assert len(pairs) == 4, (directed, method)


@pytest.mark.parametrize("method", ["kmeans", "correlation", "distance"])
def test_number_of_groups(method):
    G = nx.les_miserables_graph()
    exact = nb.structural_equivalence(G)
    n = len(set(exact.values()))
    for k in (1, 2, 10, n - 1):
        classes = nb.structural_equivalence(G, n_groups=k, method=method, seed=3)
        assert list(classes) == list(G)
        assert list(dict.fromkeys(classes.values())) == list(range(k))
        # Equivalent nodes stay together.
        assert len(set(zip(exact.values(), classes.values(), strict=True))) == n
    for k in (n, len(G), 1000):
        assert nb.structural_equivalence(G, n_groups=k, method=method) == exact


def _pair_similarity(A, i, j, method, directed):
    """The formulas for one pair: rows i and j, after i and j have traded places."""
    swapped = np.arange(len(A))
    swapped[[i, j]] = j, i
    x = np.r_[A[i], A[:, i]] if directed else A[i]
    y = np.r_[A[j, swapped], A[swapped, j]] if directed else A[j, swapped]
    if method == "distance":
        return np.linalg.norm(x - y)
    return 1 - np.corrcoef(x, y)[0, 1]


@pytest.mark.parametrize("method", ["correlation", "distance"])
@pytest.mark.parametrize("directed", [False, True])
def test_linkage_of_pairs(method, directed):
    from scipy.cluster.hierarchy import fcluster, linkage

    G = nx.gnp_random_graph(25, 0.3, seed=4, directed=directed)
    rng = np.random.default_rng(4)
    for *_, d in G.edges(data=True):
        d["weight"] = rng.random()
    A = nx.to_numpy_array(G)
    condensed = [
        _pair_similarity(A, i, j, method, directed)
        for i in range(25)
        for j in range(i + 1, 25)
    ]
    expected = fcluster(linkage(condensed, "average"), 6, "maxclust")
    found = nb.structural_equivalence(G, n_groups=6, method=method)
    assert len(set(zip(found.values(), expected, strict=True))) == 6


def test_k_means_is_reproducible_and_better_than_random_groups():
    G = nb.load_dataset("florida_bay")
    first = nb.structural_equivalence(G, n_groups=8, weight=None, seed=5)
    assert first == nb.structural_equivalence(G, n_groups=8, weight=None, seed=5)
    values = np.random.default_rng(0).permutation([*first.values()]).tolist()
    mixed = dict(zip(G, values, strict=True))
    assert _r_squared(G, first, None) > 0.33 > 0.1 > _r_squared(G, mixed, None)


@pytest.mark.parametrize("method", ["kmeans", "correlation", "distance"])
def test_groups_that_must_not_mix(method):
    G = nx.davis_southern_women_graph()
    side = dict(G.nodes(data="bipartite"))
    for k in (2, 5, 12):
        classes = nb.structural_equivalence(
            G, k, weight=None, method=method, within="bipartite", seed=1
        )
        assert len(set(classes.values())) == k
        assert len({(classes[v], side[v]) for v in G}) == k
    assert {len({side[v] for v in g}) for g in _groups(classes)} == {1}
    with pytest.raises(ValueError, match="2 groups in within"):
        nb.structural_equivalence(G, 1, weight=None, within="bipartite")


def test_disconnected_tiny_and_empty_networks():
    for G in (nx.Graph(), nx.DiGraph()):
        assert nb.structural_equivalence(G) == {}
        assert nb.structural_equivalence(G, n_groups=2) == {}
        G.add_node("a")
        assert nb.structural_equivalence(G, n_groups=1) == {"a": 0}
        G.add_nodes_from("bc")
        assert nb.structural_equivalence(G) == {"a": 0, "b": 0, "c": 0}
    G = nx.disjoint_union(nx.star_graph(4), nx.complete_graph(3))
    exact = nb.structural_equivalence(G, weight=None)
    assert _groups(exact) == [[0], [1, 2, 3, 4], [5, 6, 7]]
    for method in ("kmeans", "correlation", "distance"):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            two = nb.structural_equivalence(G, 2, weight=None, method=method, seed=0)
        assert len(set(two.values())) == 2


def test_errors():
    G = nx.karate_club_graph()
    for wrong in (0, -1, 2.5, "3"):
        with pytest.raises(ValueError, match="n_groups must be an integer"):
            nb.structural_equivalence(G, n_groups=wrong)
    with pytest.raises(ValueError, match="method must be"):
        nb.structural_equivalence(G, method="concor")
    with pytest.raises(nx.NetworkXError, match="has no 'w' attribute"):
        nb.structural_equivalence(G, weight="w")
    with pytest.raises(nx.NetworkXError, match="has no 'side' attribute"):
        nb.structural_equivalence(G, within="side")
    with pytest.raises(nx.NetworkXNotImplemented):
        nb.structural_equivalence(nx.MultiGraph(G))


def test_description():
    G = nx.karate_club_graph()
    H = nb.coarsen_graph(G, nb.structural_equivalence(G, weight=None), weight=None)
    text = nb.describe_backbone("structural_equivalence", original=G, backbone=H)
    assert text.startswith(
        "We coarsened the network by merging structurally equivalent nodes (Lorrain & "
        "White, 1971), which have the same edges to the same other nodes. The coarse "
        "network has 29 nodes in place of 34"
    )
    for method, paper in (
        (
            "kmeans",
            "k-means on the rows of the adjacency matrix (Riondato et al., 2017)",
        ),
        (
            "correlation",
            "correlations between the rows of the adjacency matrix (Breiger",
        ),
        ("distance", "distances between the rows of the adjacency matrix (Burt, 1976)"),
    ):
        chosen = partial(
            nb.structural_equivalence, n_groups=8, method=method, within="club"
        )
        text = nb.describe_backbone(chosen)
        assert (
            "To get n_groups = 8 groups, nodes with similar edges were merged" in text
        )
        assert paper in text and "attribute 'club' were never merged" in text
