"""Tests for nx_backbone.regular_equivalence."""

from functools import partial
from itertools import pairwise

import networkx as nx
import numpy as np
import pytest

import nx_backbone as nb
from nx_backbone import equivalence


def _numbered(classes):
    names = {}
    return [names.setdefault(c, len(names)) for c in classes]


def _random(seed, directed, most=6):
    rng = np.random.default_rng(seed)
    G = nx.gnp_random_graph(
        int(rng.integers(1, most)), rng.random(), seed=seed, directed=directed
    )
    for *_, d in G.edges(data=True):
        d["weight"] = int(rng.integers(1, 3))
    return G


def _classes(G, *args, **options):
    options.setdefault("weight", None)
    return [*nb.regular_equivalence(G, *args, **options).values()]


def _looks(G, weight):
    """The other nodes that every node has edges to, with the weights both ways."""

    def w(u, v):
        return G.edges[u, v].get(weight, 1) if G.has_edge(u, v) else None

    return {
        v: {(w(v, u), w(u, v), u) for u in nx.all_neighbors(G, v) if u != v} for v in G
    }


def _is_regular(looks, classes):
    """The definition: equal nodes have the same edges to the same classes."""
    seen = {}
    return all(
        seen.setdefault(classes[v], look) == look
        for v, look in (
            (v, {(a, b, classes[u]) for a, b, u in looks[v]}) for v in looks
        )
    )


def _partitions(n):
    if not n:
        yield []
        return
    for p in _partitions(n - 1):
        for c in range(max(p, default=-1) + 2):
            yield [*p, c]


@pytest.mark.parametrize("directed", [False, True])
def test_exact_classes_are_the_fewest_that_follow_the_definition(directed):
    for seed in range(60):
        G = _random(seed, directed)
        for weight in ("weight", None):
            if directed:
                start = [0] * len(G)
                found = _classes(G, weight=weight)
            else:
                start = [v % 2 for v in G]
                found = _classes(G, weight=weight, within=dict(enumerate(start)))
            looks = _looks(G, weight)
            valid = [
                p
                for p in _partitions(len(G))
                if len({*zip(p, start, strict=True)}) == len({*p})
                and _is_regular(looks, p)
            ]
            assert found in valid, seed
            for p in valid:  # every other one only splits the classes
                assert len({*zip(p, found, strict=True)}) == len({*p}), seed


def test_example_of_hanneman_and_riddle():
    # Chapter 15: A, BCD and EFGHI.
    edges = ["AB", "AC", "AD", "BE", "BF", "CG", "DH", "DI"]
    G = nx.DiGraph(edges)
    assert dict(zip(G, _classes(G), strict=True)) == {
        "A": 0, "B": 1, "C": 1, "D": 1, "E": 2, "F": 2, "G": 2, "H": 2, "I": 2
    }  # fmt: skip
    # All three kinds of equivalence, 7, 5 and 3 classes, each split by the one before.
    kinds = [
        _numbered(find(H, weight=None).values())
        for find, H in (
            (nb.structural_equivalence, nx.Graph(edges)),
            (nb.automorphic_equivalence, nx.Graph(edges)),
            (nb.regular_equivalence, G),
        )
    ]
    assert [len({*k}) for k in kinds] == [7, 5, 3]
    for fine, coarse in pairwise(kinds):
        assert len({*zip(fine, coarse, strict=True)}) == len({*fine})


def test_an_undirected_graph_needs_a_start():
    G = nx.Graph(["AB", "AC", "AD", "BE", "BF", "CG", "DH", "DI"])
    for n_groups in (None, 3):
        with pytest.raises(ValueError, match=r"within=.*automorphic_equivalence"):
            nb.regular_equivalence(G, n_groups, weight=None)
    leaf = {v: G.degree(v) == 1 for v in G}
    assert _classes(G, within=leaf) == [0, 1, 1, 1, 2, 2, 2, 2, 2]
    # Weights tell edges apart: heavy between A and its managers.
    for u, v, d in G.edges(data=True):
        d["weight"] = 1 + ("A" in (u, v))
    assert _classes(G, weight="weight") == [0, 1, 1, 1, 2, 2, 2, 2, 2]
    # Without edges, there is nothing to ask for.
    assert _classes(nx.empty_graph(3)) == [0, 0, 0]
    # A directed graph can have a single class as well.
    assert _classes(nx.cycle_graph(5, create_using=nx.DiGraph)) == [0] * 5


def test_example_networks():
    for name, plain, weighted in (("c_elegans", 426, 439), ("florida_bay", 124, 128)):
        G = nb.load_dataset(name)
        for weight, n in ((None, plain), ("weight", weighted)):
            classes = nb.regular_equivalence(G, weight=weight)
            assert len(set(classes.values())) == n
            assert _is_regular(_looks(G, weight), classes)
        H = nb.coarsen_graph(G, classes)
        assert nb.coarsening_quality(G, H, k=1)["regular_blocks"] == 1


def test_equal_random_numbers_do_not_give_wrong_classes(monkeypatch):
    mix = equivalence._mix
    expected = [_classes(_random(seed, True, 9)) for seed in range(60)]
    monkeypatch.setattr(equivalence, "_mix", lambda x: mix(x) & np.uint64(15))
    assert [_classes(_random(seed, True, 9)) for seed in range(60)] == expected


def _plain_rege(A, start, rounds=3):
    """REGE, pair by pair and neighbor by neighbor."""
    n = len(A)
    nbrs = [[k for k in range(n) if A[i, k] or A[k, i]] for i in range(n)]
    M = {(i, j): float(start[i] == start[j]) for i in range(n) for j in range(n)}
    for _ in range(rounds):
        new = {}
        for i, j in M:
            total = most = 0.0
            for a, b in ((i, j), (j, i)):
                for k in nbrs[a]:
                    options = [
                        (
                            M[k, m] * (min(A[a, k], A[b, m]) + min(A[k, a], A[m, b])),
                            -max(A[a, k], A[b, m]) - max(A[k, a], A[m, b]),
                        )
                        for m in nbrs[b]
                    ]
                    if options:
                        best = max(options)[0]
                        total += best
                        most -= max(u for s, u in options if s >= best - 1e-12)
            new[i, j] = total / most if most else float(not nbrs[i] and not nbrs[j])
            if start[i] != start[j] or i == j:
                new[i, j] = float(i == j)
        M = new
    return np.array([[M[i, j] for j in range(n)] for i in range(n)])


@pytest.mark.parametrize("weighted", [False, True])
def test_rege_equals_the_plain_version(weighted):
    rng = np.random.default_rng(3)
    for seed in range(12):
        directed = seed % 3 > 0
        n = 14
        G = nx.gnp_random_graph(n, 0.15, seed=seed, directed=directed)
        for *_, d in G.edges(data=True):
            d["weight"] = rng.random() if weighted else 1.0
        A = nx.to_numpy_array(G)
        start = np.zeros(n, dtype=int) if seed % 2 else np.arange(n) % 2
        source, target, _, _ = equivalence._neighbors(G, None, "")
        out, back = A[source, target], A[target, source]
        found = equivalence._rege(start, source, target, out, back)
        assert found == pytest.approx(_plain_rege(A, start), abs=1e-9)


def test_exact_classes_have_similarity_one():
    G = nb.load_dataset("florida_bay")
    exact = np.array(_classes(G))
    source, target, _, _ = equivalence._neighbors(G, None, "")
    A = nx.to_numpy_array(G, weight=None)
    M = equivalence._rege(
        np.zeros(len(G), dtype=int),
        source,
        target,
        A[source, target],
        A[target, source],
    )
    assert M[exact[:, None] == exact] == pytest.approx(1)
    assert M.min() >= 0 and M.max() <= 1 + 1e-12


@pytest.mark.parametrize("method", ["rege", "shares"])
def test_ranks_in_an_organization(method):
    rng = np.random.default_rng(0)
    G, rank = nx.DiGraph(), {}
    for _ in range(6):
        head = len(rank)
        managers, workers = range(head + 1, head + 4), range(head + 4, head + 14)
        rank |= {head: 0} | dict.fromkeys(managers, 1) | dict.fromkeys(workers, 2)
        G.add_edges_from((head, m) for m in managers)
        G.add_edges_from((int(rng.choice(managers)), w) for w in workers)
        G.add_edges_from((m, int(rng.choice(workers))) for m in managers)
    assert _classes(G) == _numbered(rank[v] for v in G)
    # One worker now also gives an order: more classes, but the same three groups.
    G.add_edge(5, 20)
    assert len(set(_classes(G))) > 3
    found = _classes(G, 3, method=method)
    wrong = [v for v, a in zip(G, found, strict=True) if a != rank[v]]
    assert len(wrong) <= 2


@pytest.mark.parametrize("method", ["rege", "shares"])
def test_number_of_groups(method):
    G = nb.load_dataset("c_elegans")
    exact = _classes(G)
    n = len(set(exact))
    for k in (1, 2, 10, n - 1):
        classes = nb.regular_equivalence(G, k, weight=None, method=method)
        assert list(classes) == list(G) and len(set(classes.values())) == k
        assert list(dict.fromkeys(classes.values())) == list(range(k))
    for k in (n, 1000):
        assert _classes(G, k, method=method) == exact
    # Equivalent nodes stay together.
    classes = _classes(G, 20, method=method)
    assert len({*zip(exact, classes, strict=True)}) == len({*exact})


@pytest.mark.parametrize("method", ["rege", "shares"])
def test_groups_that_must_not_mix(method):
    G = nx.davis_southern_women_graph()
    side = [G.nodes[v]["bipartite"] for v in G]
    for k in (2, 3, 6):
        classes = _classes(G, k, method=method, within="bipartite")
        # All women have edges to events, and all events to women.
        assert _numbered(classes) == _numbered(side)
    rng = np.random.default_rng(1)
    for *_, d in G.edges(data=True):
        d["weight"] = int(rng.integers(1, 4))
    for k in (2, 3, 6):
        classes = _classes(G, k, weight="weight", method=method, within="bipartite")
        assert len({*zip(classes, side, strict=True)}) == len({*classes}) <= k
    with pytest.raises(ValueError, match="2 groups in within"):
        nb.regular_equivalence(G, 1, within="bipartite")


def test_self_loops_isolated_nodes_and_tiny_networks():
    G = nx.DiGraph([(0, 1), (0, 2), (1, 1)])
    G.add_nodes_from("ab")
    before = nx.to_dict_of_dicts(G)
    assert _classes(G) == [0, 1, 1, 2, 2]
    for method in ("rege", "shares"):
        two = _classes(G, 2, method=method)
        assert len(set(two)) == 2 and two[1] == two[2] and two[3] == two[4]
    assert nx.to_dict_of_dicts(G) == before
    for G in (nx.Graph(), nx.DiGraph()):
        assert _classes(G) == _classes(G, 3) == []
        G.add_node("a")
        assert _classes(G) == _classes(G, 1) == [0]


def test_errors():
    G = nx.karate_club_graph().to_directed()
    with pytest.raises(ValueError, match="n_groups must be an integer"):
        nb.regular_equivalence(G, n_groups=0)
    with pytest.raises(ValueError, match="method must be"):
        nb.regular_equivalence(G, method="catrege")
    with pytest.raises(nx.NetworkXError, match="has no 'w' attribute"):
        nb.regular_equivalence(G, weight="w")
    with pytest.raises(nx.NetworkXNotImplemented):
        nb.regular_equivalence(nx.MultiGraph(G))
    G.edges[0, 1]["weight"] = -1
    assert len(nb.regular_equivalence(G)) == 34
    with pytest.raises(nx.NetworkXError, match="negative weight"):
        nb.regular_equivalence(G, n_groups=3)


def test_description():
    text = nb.describe_backbone("regular_equivalence")
    assert "White & Reitz, 1983; Everett & Borgatti, 1994" in text
    text = nb.describe_backbone("regular_equivalence", n_groups=4)
    assert "similar roles" in text and "REGE" in text and "Borgatti & Everett" in text
    text = nb.describe_backbone(
        partial(nb.regular_equivalence, n_groups=4, method="shares", within="club")
    )
    assert "Kayali & Suciu, 2022" in text and "REGE" not in text
    assert "attribute 'club' were never merged" in text and "shares" not in text
