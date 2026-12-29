"""Scores that count shared neighbors say so if edges never close a triangle (#360)."""

import math
import random
import warnings

import networkx as nx
import pytest

import nx_backbone as nb

SCORES = [
    "neighborhood_overlap",
    "jaccard_backbone",
    "dice_backbone",
    "cosine_backbone",
    "hub_promoted_index",
    "hub_depressed_index",
    "lhn_local_index",
    "adamic_adar_index",
    "resource_allocation_index",
    "lspar",
    "sparsify",
]


@pytest.mark.parametrize("name", SCORES)
def test_warns_and_scores_are_all_the_same(name):
    B = nb.load_dataset("southern_women")
    with pytest.warns(UserWarning, match=f"{name}: .*never share a neighbor") as caught:
        H = getattr(nb, name)(B)
    assert len(caught) == 1
    assert caught[0].filename == __file__
    before = set(next(iter(B.edges(data=True)))[2])
    for key in set(next(iter(H.edges(data=True)))[2]) - before:
        assert len(set(nx.get_edge_attributes(H, key).values())) == 1


@pytest.mark.parametrize("name", SCORES)
def test_no_warning_on_other_graphs(name):
    B = nb.load_dataset("southern_women")
    unmarked = nx.Graph(B.edges())
    marked = nx.Graph([(0, 1), (1, 2), (2, 0)])  # one edge inside a kind
    nx.set_node_attributes(marked, {0: 0, 1: 1, 2: 0}, "bipartite")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        getattr(nb, name)(unmarked)
        getattr(nb, name)(marked)
        getattr(nb, name)(nx.karate_club_graph())


@pytest.mark.parametrize("escore", ["jaccard", "triangles", "degree", "quadrangles"])
def test_sparsify_warns_only_for_scores_from_shared_neighbors(escore):
    B = nb.load_dataset("southern_women")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        nb.sparsify(B, escore=escore)
    assert len(caught) == (escore in ("jaccard", "triangles"))


SIMILARITY = {
    "neighborhood_overlap": ("overlap", lambda c, a, b: c),
    "jaccard_backbone": ("jaccard", lambda c, a, b: c / (a + b - c)),
    "dice_backbone": ("dice", lambda c, a, b: 2 * c / (a + b)),
    "cosine_backbone": ("cosine", lambda c, a, b: c / math.sqrt(a * b)),
    "hub_promoted_index": ("hpi", lambda c, a, b: c / min(a, b)),
    "hub_depressed_index": ("hdi", lambda c, a, b: c / max(a, b)),
    "lhn_local_index": ("lhn_local", lambda c, a, b: c / (a * b)),
    "adamic_adar_index": ("adamic_adar", nx.adamic_adar_index),
    "resource_allocation_index": ("resource_allocation", nx.resource_allocation_index),
}


def _score_by_definition(B, u, v, similarity):
    """The mean similarity of each end with the other neighbors of the other end."""
    pairs = [(u, w) for w in B[v] if w != u] + [(v, x) for x in B[u] if x != v]
    if similarity in (nx.adamic_adar_index, nx.resource_allocation_index):
        values = [value for *_, value in similarity(B, pairs)]
    else:
        values = [
            similarity(len(set(B[a]) & set(B[b])), B.degree(a), B.degree(b))
            for a, b in pairs
        ]
    return sum(values) / len(values) if values else 0


@pytest.mark.parametrize("name", SIMILARITY)
def test_scores_with_sides_are_what_they_say(name):
    attribute, similarity = SIMILARITY[name]
    graphs = [nb.load_dataset("southern_women")]
    for seed in range(4):
        graphs.append(nx.bipartite.random_graph(9, 6, 0.35, seed=seed))
    graphs.append(nx.bipartite.random_graph(1100, 30, 0.01, seed=1))  # two blocks
    for B in graphs:
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            H = getattr(nb, name)(B, sides="bipartite")
        scores = nx.get_edge_attributes(H, attribute)
        assert len(scores) == B.number_of_edges() and H.nodes == B.nodes
        for (u, v), score in scores.items():
            want = _score_by_definition(B, u, v, similarity)
            assert score == pytest.approx(want, rel=1e-11, abs=1e-15)
        # The order of nodes and edges, and the way to name the sides, do not matter.
        R = nx.Graph()
        R.add_nodes_from(reversed(list(B.nodes(data=True))))
        R.add_edges_from((v, u) for u, v in reversed(list(B.edges())))
        side = [v for v, s in B.nodes(data="bipartite") if s == 1]
        other = nx.get_edge_attributes(getattr(nb, name)(R, side), attribute)
        assert scores == {
            (u, v): other.get((u, v), other.get((v, u))) for u, v in scores
        }


def test_two_mode_scores_find_the_groups():
    """Zhang et al. (2008) plant groups; the edges between them score lowest."""
    rng = random.Random(1)
    B = nx.Graph()
    B.add_nodes_from((("p", i) for i in range(64)), bipartite=0)
    B.add_nodes_from((("e", j) for j in range(64)), bipartite=1)
    for i in range(64):
        for j in range(64):
            if rng.random() < (9 / 16 if i % 4 == j % 4 else 7 / 48):
                B.add_edge(("p", i), ("e", j))
    H = nb.jaccard_backbone(B, sides="bipartite")
    inside = [s for u, v, s in H.edges(data="jaccard") if u[1] % 4 == v[1] % 4]
    between = [s for u, v, s in H.edges(data="jaccard") if u[1] % 4 != v[1] % 4]
    better = sum(a > b for a in inside for b in between)
    assert better / (len(inside) * len(between)) > 0.85


def test_lspar_with_sides_ranks_the_edges_of_each_node():
    B = nb.load_dataset("southern_women")
    scores = nb.jaccard_backbone(B, sides="bipartite")
    H = nb.lspar(B, 0.5, sides="bipartite")
    kept = nb.boolean_filter(H, "sparsify_keep")
    want = set()
    for u in B:
        ranked = sorted((d["jaccard"] for d in scores[u].values()), reverse=True)
        least = ranked[math.ceil(math.sqrt(len(ranked)) - 1e-12) - 1]
        want |= {
            frozenset((u, v)) for v, d in scores[u].items() if d["jaccard"] >= least
        }
    assert {frozenset(e) for e in kept.edges()} == want and len(want) < 89
    with pytest.raises(ValueError, match="convention='satuluri'"):
        nb.lspar(B, sides="bipartite", convention="r")


@pytest.mark.parametrize("name", [*SIMILARITY, "lspar"])
def test_sides_are_checked(name):
    score = getattr(nb, name)
    B = nb.load_dataset("southern_women")
    with pytest.raises(nx.NetworkXError, match="has no 'kind' attribute"):
        score(B, sides="kind")
    with pytest.raises(nx.NetworkXError, match="two nodes of the same kind"):
        score(nx.karate_club_graph(), sides=[0, 1])
    with pytest.raises(ValueError, match="not a node"):
        score(B, sides=["nobody"])
    if name != "lspar":  # not for directed graphs at all
        with pytest.raises(nx.NetworkXError, match="undirected"):
            score(B.to_directed(), sides="bipartite")
    empty = nx.empty_graph(3)
    nx.set_node_attributes(empty, 0, "bipartite")
    assert score(empty, sides="bipartite").number_of_nodes() == 3


def test_two_mode_scores_are_reported():
    text = nb.describe_backbone("cosine_backbone", sides="bipartite")
    assert "nodes of the same kind" in text and "Zhang, P." in text
    assert "sides" not in text
    assert "Zhang" not in nb.describe_backbone("cosine_backbone")
