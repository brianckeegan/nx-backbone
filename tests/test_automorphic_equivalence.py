"""Tests for nx_backbone.automorphic_equivalence."""

import networkx as nx
import numpy as np
import pytest

import nx_backbone as nb
from nx_backbone import equivalence


def _numbered(classes):
    names = {}
    return [names.setdefault(c, len(names)) for c in classes]


def _slow(G, within=None):
    """All automorphisms from NetworkX, joined into classes."""
    of = nx.algorithms.isomorphism
    matcher = of.DiGraphMatcher if G.is_directed() else of.GraphMatcher
    H = G.copy()
    nx.set_node_attributes(H, dict.fromkeys(G, 0) if within is None else within, "in")
    found = nx.utils.UnionFind(H)
    for mapping in matcher(
        H,
        H,
        node_match=lambda a, b: a["in"] == b["in"],
        edge_match=lambda a, b: a.get("weight") == b.get("weight"),
    ).isomorphisms_iter():
        for u, v in mapping.items():
            found.union(u, v)
    return _numbered(found[v] for v in G)


def _random(seed, directed):
    rng = np.random.default_rng(seed)
    G = nx.gnp_random_graph(
        int(rng.integers(1, 8)), rng.random(), seed=seed, directed=directed
    )
    for *_, d in G.edges(data=True):
        d["weight"] = int(rng.integers(1, 3)) if seed % 2 else 1
    return G


def _classes(G, **options):
    options.setdefault("weight", None)
    return [*nb.automorphic_equivalence(G, **options).values()]


@pytest.mark.parametrize("directed", [False, True])
def test_exact_classes_equal_those_of_all_isomorphisms(directed):
    for seed in range(120):
        G = _random(seed, directed)
        assert _classes(G, weight="weight") == _slow(G), seed
        kind = {v: v % 2 for v in G}
        assert _classes(G, weight="weight", within=kind) == _slow(G, kind), seed


def test_example_of_hanneman_and_riddle():
    # Chapter 12, figure 12.1: five classes.
    G = nx.Graph(["AB", "AC", "AD", "BE", "BF", "CG", "DH", "DI"])
    classes = nb.automorphic_equivalence(G, weight=None)
    assert [*classes.values()] == [0, 1, 2, 1, 3, 3, 4, 3, 3]


def test_regular_networks_that_color_refinement_cannot_split():
    triangles = nx.disjoint_union(nx.cycle_graph(3), nx.cycle_graph(3))
    shrikhande = nx.Graph(
        ((i, j), ((i + a) % 4, (j + b) % 4))
        for i in range(4)
        for j in range(4)
        for a, b in ((0, 1), (1, 0), (1, 1))
    )
    rook = nx.line_graph(nx.complete_bipartite_graph(4, 4))
    expected = {
        "frucht": (nx.frucht_graph(), 12),
        "petersen": (nx.petersen_graph(), 1),
        "hexagon and triangles": (nx.disjoint_union(triangles, nx.cycle_graph(6)), 2),
        "directed cycle": (nx.cycle_graph(40, create_using=nx.DiGraph), 1),
        "cube": (nx.hypercube_graph(5), 1),
        "torus": (nx.grid_2d_graph(8, 8, periodic=True), 1),
        "tutte": (nx.tutte_graph(), 16),
        # Both are strongly regular with the same parameters.
        "shrikhande and rook": (nx.disjoint_union(shrikhande, rook), 2),
        "random": (nx.random_regular_graph(3, 60, seed=1), 59),
    }
    for name, (G, n) in expected.items():
        assert len(set(_classes(G))) == n, name
        start = np.zeros(len(G), dtype=int)
        source, target, out, _ = equivalence._neighbors(G, None, "")
        assert not equivalence._refine(start, source, target, out).any(), name


def test_example_networks():
    # Without weights, these are the numbers of Bliss, a program for graph isomorphism.
    for name, plain, weighted in (
        ("karate_club", 27, 34),
        ("us_airports", 379, 497),
        ("social_networks_journal", 1606, 1606),
        ("power_grid", 6806, 6900),
    ):
        G = nb.load_dataset(name)
        assert len(set(_classes(G))) == plain, name
        assert len(set(_classes(G, weight="weight"))) == weighted, name


@pytest.mark.parametrize("directed", [False, True])
def test_color_refinement(directed):
    def slow(G):
        color = dict.fromkeys(G, 0)
        while True:
            look = {
                v: (
                    color[v],
                    sorted(
                        (color[u], d["weight"]) for _, u, d in G.edges(v, data=True)
                    ),
                    sorted(
                        (color[u], d["weight"]) for u, _, d in G.in_edges(v, data=True)
                    )
                    if directed
                    else None,
                )
                for v in G
            }
            names = {}
            new = {v: names.setdefault(repr(look[v]), len(names)) for v in G}
            if len(names) == len(set(color.values())):
                return [*new.values()]
            color = new

    for seed in range(60):
        n = 10 + seed
        G = nx.gnp_random_graph(n, 1.5 / n, seed=seed, directed=directed)
        for u, v, d in G.edges(data=True):
            d["weight"] = 1 + (u * v) % 2
        s, t, out, back = equivalence._neighbors(G, "weight", "")
        code = equivalence._pair_codes(out, back)
        found = equivalence._refine(np.zeros(n, dtype=int), s, t, code)
        assert _numbered(found.tolist()) == slow(G)
    path = _classes(nx.path_graph(3001))
    assert path == [*range(1501), *range(1499, -1, -1)]


def test_equal_random_numbers_do_not_give_wrong_classes(monkeypatch):
    mix = equivalence._mix
    monkeypatch.setattr(equivalence, "_mix", lambda x: mix(x) & np.uint64(255))
    for seed in range(40):
        G = _random(seed, seed % 3 == 0)
        assert _classes(G, weight="weight") == _slow(G)
    assert len(set(_classes(nx.frucht_graph()))) == 12


def test_a_search_that_takes_too_long_is_reported(monkeypatch):
    G = nx.disjoint_union(
        nx.cycle_graph(8, create_using=nx.DiGraph), nx.DiGraph([(0, 1)])
    )
    assert _classes(G) == [0] * 8 + [1, 2]
    monkeypatch.setattr(equivalence, "_LIMIT", 0)
    with pytest.warns(
        UserWarning, match=r"stopped its search in 1 group\(s\)"
    ) as record:
        classes = _classes(G)
    assert record[0].filename == __file__
    # What is certain stays, and nothing else is claimed.
    assert classes[8:] == [classes[8], classes[8] + 1]
    # Without a search there is nothing to report.
    assert _classes(nx.star_graph(5)) == [0, 1, 1, 1, 1, 1]


def test_similar_positions_have_similar_sums():
    # The rule of the algorithm: split the group with the widest range at its mean.
    def slow(A, k):
        group = np.zeros(len(A), dtype=int)
        while (count := group.max() + 1) < k:
            into = np.hstack([M[:, group == j].sum(1)[:, None] for M in (A, A.T)
                              for j in range(count)])  # fmt: skip
            spread = np.array([np.ptp(into[group == i], axis=0) for i in range(count)])
            i, j = np.unravel_index(spread.argmax(), spread.shape)
            if not spread[i, j]:
                break
            group[(group == i) & (into[:, j] > into[group == i, j].mean())] = count
        return _numbered(group.tolist())

    G = nb.load_dataset("florida_bay")
    A = nx.to_numpy_array(G, weight=None)
    np.fill_diagonal(A, 0)
    for k in (1, 2, 7, 25):
        assert _classes(G, n_groups=k) == slow(A, k)
    A = nx.to_numpy_array(nx.karate_club_graph())
    G = nx.karate_club_graph()
    for k in (2, 5, 12):
        assert _classes(G, n_groups=k, weight="weight") == slow(A, k)


def _organization(rng, directed):
    """Six departments with a head, three managers and ten workers each."""
    G, rank = nx.DiGraph() if directed else nx.Graph(), []
    for _ in range(6):
        head = len(rank)
        managers, workers = range(head + 1, head + 4), range(head + 4, head + 14)
        rank += [0] + [1] * 3 + [2] * 10
        G.add_edges_from((head, m) for m in managers)
        G.add_edges_from((int(rng.choice(managers)), w) for w in workers)
        G.add_edges_from((m, int(rng.choice(workers))) for m in managers)
    return G.subgraph(range(len(rank))).copy(), rank


def test_similar_positions_find_ranks_and_structural_groups_do_not():
    rng = np.random.default_rng(0)

    def purity(classes, rank):
        table = np.zeros((3, 3))
        np.add.at(table, (classes, rank), 1)
        return table.max(1).sum() / len(rank)

    ours, structural = [], []
    for _ in range(10):
        G, rank = _organization(rng, directed=False)
        rank = [rank[v] for v in G]
        ours.append(purity(_classes(G, n_groups=3), rank))
        other = nb.structural_equivalence(G, n_groups=3, weight=None, seed=1)
        structural.append(purity([*other.values()], rank))
    assert np.mean(ours) > 0.9 > 0.8 > np.mean(structural)


def test_more_groups_split_the_ones_before():
    G = nx.les_miserables_graph()
    exact = nb.automorphic_equivalence(G)
    n = len(set(exact.values()))
    before = dict.fromkeys(G, 0)
    for k in (1, 2, 3, 10, 40):
        classes = nb.automorphic_equivalence(G, n_groups=k)
        assert list(classes) == list(G) and len(set(classes.values())) == k
        assert len(set(zip(classes.values(), before.values(), strict=True))) == k
        assert len(set(zip(exact.values(), classes.values(), strict=True))) == n
        before = classes
    for k in (n, 1000):
        assert nb.automorphic_equivalence(G, n_groups=k) == exact
    # Every node has as many neighbors in every group: nothing to split.
    assert set(_classes(nx.frucht_graph(), n_groups=4)) == {0}
    assert len(set(_classes(nx.frucht_graph(), n_groups=12))) == 12


def test_groups_that_must_not_mix():
    G = nx.davis_southern_women_graph()
    side = dict(G.nodes(data="bipartite"))
    for k in (2, 6, None):
        classes = nb.automorphic_equivalence(G, k, weight=None, within="bipartite")
        found = len(set(classes.values()))
        assert len({(classes[v], side[v]) for v in G}) == found
        assert k is None or found == k
    with pytest.raises(ValueError, match="2 groups in within"):
        nb.automorphic_equivalence(G, 1, weight=None, within="bipartite")


def test_self_loops_isolated_nodes_and_tiny_networks():
    G = nx.star_graph(3)
    G.add_edge(1, 1)
    G.add_nodes_from("ab")
    before = nx.to_dict_of_dicts(G)
    assert _classes(G) == [0, 1, 1, 1, 2, 2]
    assert _classes(G, n_groups=2) == [0, 1, 1, 1, 1, 1]
    assert nx.to_dict_of_dicts(G) == before
    for G in (nx.Graph(), nx.DiGraph()):
        assert _classes(G) == _classes(G, n_groups=3) == []
        G.add_node("a")
        assert _classes(G) == _classes(G, n_groups=1) == [0]
        G.add_edge("a", "b")
        assert _classes(G) == ([0, 1] if G.is_directed() else [0, 0])


def test_errors():
    G = nx.karate_club_graph()
    with pytest.raises(ValueError, match="n_groups must be an integer"):
        nb.automorphic_equivalence(G, n_groups=0)
    with pytest.raises(nx.NetworkXError, match="has no 'w' attribute"):
        nb.automorphic_equivalence(G, weight="w")
    with pytest.raises(nx.NetworkXNotImplemented):
        nb.automorphic_equivalence(nx.MultiGraph(G))


def test_description():
    text = nb.describe_backbone("automorphic_equivalence")
    assert "merging automorphically equivalent nodes (Everett & Borgatti, 1988" in text
    text = nb.describe_backbone("automorphic_equivalence", n_groups=4, within="club")
    assert (
        "merging nodes in similar positions" in text and "Kayali & Suciu, 2022" in text
    )
    assert "McKay" not in text and "n_groups=4" in text
    assert "attribute 'club' were never merged" in text
