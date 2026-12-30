"""Tests for nx_backbone.matching_coarsening."""

import math
import warnings

import networkx as nx
import numpy as np
import pytest

import nx_backbone as nb

SCORES = ("weight", "strength", "algebraic_distance")


def _members(H):
    return [d["members"] for _, d in H.nodes(data=True)]


def _random(n=40, p=0.12, seed=0, directed=False):
    rng = np.random.default_rng(seed)
    G = nx.gnp_random_graph(n, p, seed=seed, directed=directed)
    for _, _, d in G.edges(data=True):
        d["weight"] = int(rng.integers(1, 6))
    return G


def _slow(G, n_nodes, score, max_members=None):
    """The rule of the docstring, in plain Python, with exact arithmetic."""
    from fractions import Fraction

    order = {v: k for k, v in enumerate(G)}
    groups = [[v] for v in G]
    strength = {v: sum(d["weight"] for *_, d in G.edges(v, data=True)) for v in G}
    if G.is_directed():
        strength = dict(G.degree(weight="weight"))
    limit = max_members or max(2, math.ceil(4 * len(G) / n_nodes))
    while len(groups) > n_nodes:
        n = len(groups)
        pairs = []
        for a in range(n):
            for b in range(a + 1, n):
                w = sum(
                    d["weight"]
                    for u, v, d in G.edges(data=True)
                    if (u in groups[a] and v in groups[b])
                    or (u in groups[b] and v in groups[a])
                )
                if w:
                    value = Fraction(w)
                    if score == "strength":
                        value /= sum(strength[v] for v in groups[a])
                        value /= sum(strength[v] for v in groups[b])
                    pairs.append((-value, len(groups[a]) + len(groups[b]), a, b))
        if pairs and max_members is None and min(p[1] for p in pairs) > limit:
            limit = max(min(p[1] for p in pairs), math.ceil(1.25 * limit))
        pairs = [(a, b) for _, size, a, b in sorted(pairs) if size <= limit]
        if not pairs:
            break
        joined, left = {}, n
        for a, b in pairs:
            if a not in joined and b not in joined and left > n_nodes:
                joined[a] = joined[b] = a
                left -= 1
        if left > max(n_nodes, 0.7 * n):
            size = {
                g: sum(len(groups[x]) for x in joined if joined[x] == g)
                for g in joined.values()
            }
            for a, b in pairs:
                if (a in joined) != (b in joined) and left > n_nodes:
                    inside, alone = (a, b) if a in joined else (b, a)
                    g = joined[inside]
                    if size[g] + len(groups[alone]) <= limit:
                        joined[alone] = g
                        size[g] += len(groups[alone])
                        left -= 1
        merged = {}
        for a in range(n):
            merged.setdefault(joined.get(a, a), []).extend(groups[a])
        groups = sorted(
            (sorted(g, key=order.get) for g in merged.values()),
            key=lambda g: order[g[0]],
        )
    return groups


@pytest.mark.parametrize("score", ["strength", "weight"])
@pytest.mark.parametrize("directed", [False, True])
def test_same_groups_as_a_slow_version(score, directed):
    for seed in range(6):
        G = _random(seed=seed, directed=directed, p=0.06 if directed else 0.12)
        G.remove_nodes_from(list(nx.isolates(G)))
        parts = nx.number_connected_components(G.to_undirected(as_view=True))
        for n_nodes in {max(parts, k) for k in (4, 12, 25)}:
            H = nb.matching_coarsening(G, n_nodes, score=score)
            assert _members(H) == _slow(G, n_nodes, score), (seed, n_nodes)
            assert list(H) == list(range(n_nodes))


def test_slow_version_agrees_for_hubs_and_limits():
    for G in (nx.barabasi_albert_graph(60, 1, seed=3), nx.star_graph(30)):
        nx.set_edge_attributes(G, 1, "weight")
        for score in ("strength", "weight"):
            for n_nodes in (3, 20):
                H = nb.matching_coarsening(G, n_nodes, score=score)
                assert _members(H) == _slow(G, n_nodes, score)
    G = _random(seed=2)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        H = nb.matching_coarsening(G, 5, max_members=3)
    assert _members(H) == _slow(G, 5, "weight", max_members=3)


def test_the_two_scores_by_hand():
    # Strengths 1, 11, 13, 3: the scores divided by both are 1/11, 10/143 and 3/39.
    G = nx.Graph()
    G.add_weighted_edges_from([("a", "b", 1), ("b", "c", 10), ("c", "d", 3)])
    H = nb.matching_coarsening(G, 3, score="strength")
    assert _members(H) == [["a", "b"], ["c"], ["d"]]
    assert H.edges[0, 1]["weight"] == 10
    H = nb.matching_coarsening(G, 2, score="strength")
    assert _members(H) == [["a", "b"], ["c", "d"]]
    H = nb.matching_coarsening(G, 3)  # the default is the weight
    assert _members(H) == [["a"], ["b", "c"], ["d"]]
    # The next pass adds up: a - bc has weight 1, bc - d weight 3.
    H = nb.matching_coarsening(G, 2, score="weight")
    assert _members(H) == [["a"], ["b", "c", "d"]]


def test_algebraic_distance_joins_nodes_in_the_same_dense_part():
    # Two cliques, joined by an edge as heavy as the others.
    G = nx.barbell_graph(8, 0)
    for seed in range(5):
        H = nb.matching_coarsening(
            G, 2, weight=None, score="algebraic_distance", seed=seed
        )
        assert _members(H) == [list(range(8)), list(range(8, 16))]
    once, again, other = (
        nb.matching_coarsening(_random(), 12, score="algebraic_distance", seed=seed)
        for seed in (1, 1, 2)
    )
    assert _members(once) == _members(again) != _members(other)


@pytest.mark.parametrize("score", SCORES)
def test_size_connection_and_weight(score):
    G = nx.connected_watts_strogatz_graph(200, 6, 0.2, seed=1)
    nx.set_edge_attributes(G, 2.5, "weight")
    for n_nodes in (1, 2, 37, 150, 199, 200):
        H = nb.matching_coarsening(G, n_nodes, score=score, seed=1)
        assert len(H) == n_nodes
        assert sorted(v for m in _members(H) for v in m) == list(G)
        assert all(nx.is_connected(G.subgraph(m)) for m in _members(H))
        inside = sum(w for _, w in H.nodes(data="internal_weight"))
        assert H.size("weight") + inside == G.size("weight")


def test_groups_stay_below_the_limit_where_that_is_possible():
    G = nb.load_dataset("us_airports")
    for score in SCORES:
        H = nb.matching_coarsening(G, 150, score=score, seed=1)
        assert max(map(len, _members(H))) <= math.ceil(4 * len(G) / 150)
        # A limit of the user's own is never exceeded, so the result can be larger.
        with pytest.warns(UserWarning, match="exceed max_members=6"):
            H = nb.matching_coarsening(G, 150, score=score, max_members=6, seed=1)
        assert len(H) > 150 and max(map(len, _members(H))) <= 6
    # The center of a star must be in every merger, so the limit has to rise.
    H = nb.matching_coarsening(nx.star_graph(99), 20, weight=None)
    assert sorted(map(len, _members(H))) == [1] * 19 + [81]


def test_warnings_if_the_size_cannot_be_reached():
    G = nx.Graph([(0, 1), (2, 3), (4, 5)])
    G.add_node(6)
    with pytest.warns(UserWarning, match=r"at 4 instead of 2 nodes.*components") as w:
        H = nb.matching_coarsening(G, 2, weight=None)
    assert w[0].filename == __file__
    assert _members(H) == [[0, 1], [2, 3], [4, 5], [6]]
    with pytest.warns(UserWarning, match=r"at 5 instead of 1 nodes.*max_members=2"):
        H = nb.matching_coarsening(nx.path_graph(10), 1, weight=None, max_members=2)
    assert len(H) == 5
    # An edge of weight 0 does not connect.
    G = nx.Graph()
    G.add_weighted_edges_from([(0, 1, 0), (1, 2, 1)])
    with pytest.warns(UserWarning, match="at 2 instead of 1"):
        assert _members(nb.matching_coarsening(G, 1)) == [[0], [1, 2]]


def test_ties_follow_the_order_of_the_nodes_not_of_the_edges():
    G = nx.grid_2d_graph(6, 6)
    H = nb.matching_coarsening(G, 9, weight=None)
    J = nx.Graph()
    J.add_nodes_from(G)
    J.add_edges_from((v, u) for u, v in reversed(list(G.edges)))
    assert _members(nb.matching_coarsening(J, 9, weight=None)) == _members(H)
    # A pair with fewer members comes first: no group of four next to single nodes.
    assert set(map(len, _members(nb.matching_coarsening(G, 18, weight=None)))) == {2}


def test_scale_of_the_weights_does_not_matter():
    G = _random(seed=4)
    expected = _members(nb.matching_coarsening(G, 10))
    for factor in (0.1, 1e-200, 1e200):
        J = G.copy()
        for *_, d in J.edges(data=True):
            d["weight"] *= factor
        for score in SCORES[:2]:
            assert _members(nb.matching_coarsening(J, 10, score=score)) == _members(
                nb.matching_coarsening(G, 10, score=score)
            )
    assert len(expected) == 10


def test_directed_graphs_add_up_both_directions():
    D = nx.DiGraph()
    D.add_weighted_edges_from([(0, 1, 3), (1, 0, 3), (1, 2, 5), (2, 3, 1)])
    H = nb.matching_coarsening(D, 3, score="weight")
    assert _members(H) == [[0, 1], [2], [3]]
    assert H.is_directed() and list(H.edges(data="weight")) == [(0, 1, 5), (1, 2, 1)]


def test_tiny_graphs_self_loops_and_other_attributes():
    G = nx.Graph([("x", "x"), ("x", "y")])
    nx.set_edge_attributes(G, {("x", "x"): 7, ("x", "y"): 2}, "n")
    H = nb.matching_coarsening(G, 2, weight="n")
    assert H.nodes[0]["internal_weight"] == 7 and H.edges[0, 1]["n"] == 2
    H = nb.matching_coarsening(G, 1, weight="n")
    assert H.nodes[0]["internal_weight"] == 9
    one = nb.matching_coarsening(nx.empty_graph(1), 1, seed=1)
    assert _members(one) == [[0]]
    assert _members(nb.matching_coarsening(nx.empty_graph(3), 3)) == [[0], [1], [2]]


def test_errors():
    G = nx.path_graph(4)
    nx.set_edge_attributes(G, 1, "weight")
    with pytest.raises(ValueError, match="n_nodes is 5, but G has only 4 nodes"):
        nb.matching_coarsening(G, 5)
    with pytest.raises(ValueError, match="has only 0 nodes"):
        nb.matching_coarsening(nx.Graph(), 1)
    for wrong in ({"n_nodes": 0}, {"n_nodes": 2, "max_members": 0}):
        with pytest.raises(ValueError, match="must be at least 1"):
            nb.matching_coarsening(G, **wrong)
    for wrong in (0.5, "2", True, None):
        with pytest.raises(TypeError, match="n_nodes must be an integer"):
            nb.matching_coarsening(G, wrong)
    with pytest.raises(TypeError, match="max_members must be an integer"):
        nb.matching_coarsening(G, 2, max_members=1.5)
    with pytest.raises(ValueError, match="score must be"):
        nb.matching_coarsening(G, 2, score="heavy")
    with pytest.raises(nx.NetworkXNotImplemented):
        nb.matching_coarsening(nx.MultiGraph(G), 2)
    with pytest.raises(nx.NetworkXError, match="no 'w' attribute"):
        nb.matching_coarsening(G, 2, weight="w")
    G.edges[0, 1]["weight"] = -1
    with pytest.raises(nx.NetworkXError, match="negative"):
        nb.matching_coarsening(G, 2)
    assert len(nb.matching_coarsening(G, np.int64(2), weight=None)) == 2


def _undirected_component(name):
    G = nb.load_dataset(name)
    U = nx.Graph()
    U.add_nodes_from(G)
    for u, v, w in G.edges(data="weight", default=1):
        U.add_edge(u, v, weight=w + (U[u][v]["weight"] if U.has_edge(u, v) else 0))
    return U.subgraph(max(nx.connected_components(U), key=len)).copy()


def test_comparison_of_the_scores_in_the_docstring():
    names = (
        "karate_club", "us_airports", "cs_faculty_hiring", "c_elegans", "florida_bay",
        "country_languages", "us_senators", "power_grid", "shakespeare_sonnets",
    )  # fmt: skip
    counts = dict.fromkeys(("eigen", "algebraic", "r_squared", "smaller", "larger"), 0)
    for name in names:
        G = _undirected_component(name)
        for share in (0.3, 0.1):
            quality, largest = {}, {}
            for score in SCORES:
                H = nb.matching_coarsening(G, int(share * len(G)), score=score, seed=1)
                quality[score] = nb.coarsening_quality(G, H)
                largest[score] = max(map(len, _members(H)))
            error = {s: q["eigenvalue_error"] for s, q in quality.items()}
            fit = {s: q["r_squared"] for s, q in quality.items()}
            counts["eigen"] += error["weight"] < error["strength"]
            counts["algebraic"] += error["algebraic_distance"] < error["strength"]
            counts["r_squared"] += fit["strength"] > fit["weight"]
            counts["smaller"] += largest["strength"] < largest["weight"]
            counts["larger"] += largest["strength"] > largest["weight"]
    assert counts == {
        "eigen": 13, "algebraic": 13, "r_squared": 14, "smaller": 11, "larger": 0
    }  # fmt: skip


def test_planted_communities_in_the_docstring():
    def found(G, score):
        """The adjusted Rand index of the groups and the communities."""
        H = nb.matching_coarsening(G, 10, score=score)
        table = np.zeros((10, 10))
        for g, nodes in enumerate(_members(H)):
            for v in nodes:
                table[g, v // 30] += 1

        def pairs(x):
            return (x * (x - 1) / 2).sum()

        rows, columns = pairs(table.sum(axis=1)), pairs(table.sum(axis=0))
        chance = rows * columns / pairs(table.sum())
        return (pairs(table) - chance) / ((rows + columns) / 2 - chance)

    gain = {"equal": 0.0, "inside": 0.0, "uneven": 0.0}
    for seed in range(8):
        G = nx.planted_partition_graph(10, 30, 0.3, 0.02, seed=seed)
        G.remove_nodes_from(list(nx.isolates(G)))
        rng = np.random.default_rng(seed)
        activity = rng.lognormal(0, 1, 300)
        for kind in gain:
            for u, v, d in G.edges(data=True):
                same = u // 30 == v // 30
                d["weight"] = {
                    "equal": 1.0,
                    "inside": rng.exponential(3 if same else 1),
                    "uneven": activity[u] * activity[v] * rng.exponential(1),
                }[kind]
            gain[kind] += found(G, "weight") - found(G, "strength")
    assert gain["equal"] > 0 and gain["inside"] < 0 and gain["uneven"] < 0


def test_description():
    G = nx.karate_club_graph()
    H = nb.matching_coarsening(G, 10, max_members=5)
    text = nb.describe_backbone(
        "matching_coarsening", original=G, backbone=H, n_nodes=10, max_members=5
    )
    for part in (
        "We coarsened the network by merging neighbors pair by pair (",
        "(heavy edge matching)",
        "A group could have at most 5 members.",
        "10 nodes in place of 34",
    ):
        assert part in text
    assert "Holtgrewe" not in text and "Ron et al." not in text
    text = nb.describe_backbone("matching_coarsening", score="strength")
    assert "divided by the strengths of both nodes" in text
    assert "Holtgrewe et al., 2010" in text and "heavy edge" not in text
    text = nb.describe_backbone("matching_coarsening", score="algebraic_distance")
    assert "Ron et al., 2011" in text and "Holtgrewe" not in text
