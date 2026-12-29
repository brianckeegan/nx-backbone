"""``modularity_backbone(sides=...)``: Barber's modularity (#360)."""

import random

import networkx as nx
import pytest

import nx_backbone as nb
from nx_backbone import structural

louvain = nx.community.louvain_communities


def _network(seed, weights=(1, 2, 3.5)):
    rng = random.Random(seed)
    B = nx.Graph()
    B.add_nodes_from(range(9), bipartite=0)
    B.add_nodes_from("abcdefg", bipartite=1)
    for u in range(9):
        for v in rng.sample("abcdefg", rng.randint(0, 4)):
            B.add_edge(*rng.sample([u, v], 2), weight=rng.choice(weights))
    return B


def _barber(B, partition):
    """The definition, summed over all pairs of nodes of different kinds."""
    m = B.size(weight="weight")
    if not m:
        return 0.0
    s = dict(B.degree(weight="weight"))
    total = 0.0
    for part in partition:
        rows = [v for v in part if B.nodes[v]["bipartite"] == 0]
        columns = [v for v in part if B.nodes[v]["bipartite"] == 1]
        for i in rows:
            for j in columns:
                w = B[i][j]["weight"] if B.has_edge(i, j) else 0
                total += w - s[i] * s[j] / m
    return total / m


def _directed(B):
    D = nx.DiGraph()
    D.add_nodes_from(B)
    D.add_edges_from(
        (u, v, d) if B.nodes[u]["bipartite"] == 0 else (v, u, d)
        for u, v, d in B.edges(data=True)
    )
    return D


@pytest.mark.parametrize("seed", range(8))
def test_vitality_is_the_change_of_barbers_modularity(seed):
    B = _network(seed)
    rng = random.Random(seed)
    parts = [set() for _ in range(4)]
    for v in B:
        rng.choice(parts).add(v)
    got = structural._two_mode_vitality(_directed(B), parts, "weight")
    for i in B:
        rest = B.copy()
        rest.remove_node(i)
        expected = _barber(B, parts) - _barber(rest, [p - {i} for p in parts])
        assert got[i] == pytest.approx(expected, abs=1e-12)


def test_communities_and_nodes_kept():
    B = _network(3)
    H = nb.modularity_backbone(B, seed=1, sides="bipartite", fraction=0.5)
    parts = louvain(_directed(B), weight="weight", seed=1)
    expected = structural._two_mode_vitality(_directed(B), parts, "weight")
    assert dict(H.nodes(data="vitality")) == expected
    top = sorted(expected, key=lambda v: -abs(expected[v]))[: len(B) // 2]
    for u, v, keep in H.edges(data="modularity_keep"):
        if keep:
            assert min(abs(expected[u]), abs(expected[v])) >= abs(expected[top[-1]])
        else:
            assert not {u, v} <= set(top)
    assert type(H) is nx.Graph
    assert dict(H.nodes(data="bipartite")) == dict(B.nodes(data="bipartite"))


def test_two_blocks_and_their_bridge():
    B = nx.Graph()
    for k in range(2):
        people = [f"p{k}{i}" for i in range(3)]
        events = [f"e{k}{i}" for i in range(3)]
        B.add_nodes_from(people, bipartite=0)
        B.add_nodes_from(events, bipartite=1)
        B.add_edges_from((p, e) for p in people for e in events)
    B.add_edge("p00", "e10")
    H = nb.modularity_backbone(B, weight=None, seed=1, sides="bipartite")
    lowest = sorted(H, key=lambda v: H.nodes[v]["vitality"])[:2]
    assert set(lowest) == {"p00", "e10"}


def test_sides_as_nodes_and_errors():
    B = _network(1)
    by_name = nb.modularity_backbone(B, seed=2, sides="bipartite")
    by_node = nb.modularity_backbone(B, seed=2, sides=range(9))
    assert dict(by_name.nodes(data=True)) == dict(by_node.nodes(data=True))
    with pytest.raises(nx.NetworkXError, match="same kind"):
        nb.modularity_backbone(B, sides=["a"])
    with pytest.raises(nx.NetworkXError, match="no 'kind' attribute"):
        nb.modularity_backbone(B, sides="kind")
    with pytest.raises(nx.NetworkXNotImplemented):
        nb.modularity_backbone(_directed(B), sides=range(9))
    empty = nx.create_empty_copy(B)
    H = nb.modularity_backbone(empty, sides="bipartite")
    assert set(dict(H.nodes(data="vitality")).values()) == {0.0}


def test_report_says_so():
    text = nb.describe_backbone("modularity_backbone", sides="bipartite")
    assert "only between nodes of different kinds (Barber, 2007)" in text
    assert "sides" not in text
    assert "Barber" not in nb.describe_backbone("modularity_backbone")


def test_what_the_page_says():
    B = nb.load_dataset("southern_women")
    assert len(louvain(B, weight=None, seed=1)) == 3
    assert len(louvain(_directed(B), weight=None, seed=1)) == 5
    B = nb.load_dataset("wikipedia_editors")
    D = _directed(B)
    scores = [
        nx.community.modularity(D, louvain(G, weight="weight", seed=1), weight="weight")
        for G in (B, D)
    ]
    assert scores[0] == pytest.approx(scores[1], abs=0.01)
