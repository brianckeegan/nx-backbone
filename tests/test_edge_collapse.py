"""Tests for nx_backbone.edge_collapse_backbone.

The topology is checked with an independent persistent homology: the textbook
reduction of the boundary matrix over GF(2), which knows nothing of dominated
edges.  Shared behavior is covered by ``test_api_contract.py``.
"""

import itertools
import math
import random
from collections import Counter

import networkx as nx
import pytest

from nx_backbone import boolean_filter, edge_collapse_backbone, threshold_filter


def _kept(H):
    return {frozenset((u, v)) for u, v, k in H.edges(data="edge_collapse_keep") if k}


def _diagram(nodes, time, top=2):
    """Persistence diagram of a clique complex in dimensions 0 to *top*.

    *time* maps each edge (a frozenset) to the time at which it enters; nodes
    enter with the first edge.  Returns a Counter of ``(dimension, birth,
    death)`` without the classes that die at birth.
    """
    G = nx.Graph()
    G.add_nodes_from(nodes)
    G.add_edges_from(time)
    simplices = []
    for clique in nx.enumerate_all_cliques(G):
        if len(clique) > top + 2:
            break
        entry = max(
            (time[frozenset(e)] for e in itertools.combinations(clique, 2)),
            default=min(time.values(), default=0),
        )
        simplices.append((entry, len(clique), frozenset(clique)))
    simplices.sort(key=lambda s: s[:2])
    row = {s: i for i, (*_, s) in enumerate(simplices)}
    column = {}  # lowest row -> reduced column, as a bit set
    paired = set()
    diagram = Counter()
    for i, (death, size, s) in enumerate(simplices):
        boundary = sum(1 << row[s - {x}] for x in s) if size > 1 else 0
        while boundary and (low := boundary.bit_length() - 1) in column:
            boundary ^= column[low]
        if boundary:
            column[low] = boundary
            paired |= {low, i}
            birth, faces, _ = simplices[low]
            if birth < death:
                diagram[faces - 1, birth, death] += 1
    for i, (birth, size, _) in enumerate(simplices):
        if i not in paired and size <= top + 1:
            diagram[size - 1, birth, math.inf] += 1
    return diagram


def _dominated(G, u, v):
    """Lemma 1 of the paper: a third node is in every maximal clique of (u, v)."""
    shared = set.intersection(
        *(set(c) for c in nx.find_cliques(G) if u in c and v in c)
    )
    return len(shared) > 2


def _transcribed_filtration(E):
    """Algorithm 1 of the paper, line by line; edges in order of entry."""

    def nbd(G, u, v):
        common = set(G[u]) & set(G[v])
        return {frozenset((x, y)) for x in (u, v) for y in common}

    critical = {}
    for i, e in enumerate(E):
        G = nx.Graph(E[: i + 1])
        if _dominated(G, *e):
            continue
        critical[e] = i
        near = nbd(G, *e)
        for f in reversed(E[:i]):
            if f in critical:
                continue
            if frozenset(f) in near and not _dominated(G, *f):
                critical[f] = i
                near |= nbd(G, *f)
            else:
                G.remove_edge(*f)
    return critical


def _random_graphs(count, max_nodes=16):
    """Random and geometric graphs, with distinct and with tied weights."""
    for seed in range(count):
        rng = random.Random(seed)
        n = rng.randint(3, max_nodes)
        if seed % 2:
            G = nx.gnp_random_graph(n, rng.uniform(0.2, 0.9), seed=seed)
        else:
            G = nx.random_geometric_graph(n, rng.uniform(0.3, 0.8), seed=seed)
        for *_, d in G.edges(data=True):
            d["weight"] = rng.randint(-2, 3) if seed % 3 else rng.random()
        yield G


def test_oracle_on_known_spaces():
    def betti(G):
        diagram = _diagram(G, {frozenset(e): 0 for e in G.edges()})
        assert all(death == math.inf for _, _, death in diagram)
        counts = Counter()
        for (dim, *_), count in diagram.items():
            counts[dim] += count
        return [counts[d] for d in range(3)]

    assert betti(nx.cycle_graph(5)) == [1, 1, 0]
    assert betti(nx.complete_graph(6)) == [1, 0, 0]
    assert betti(nx.octahedral_graph()) == [1, 0, 1]  # a sphere
    assert betti(nx.disjoint_union(nx.cycle_graph(4), nx.path_graph(2))) == [2, 1, 0]


def test_topology_is_preserved():
    # Let the backbone enter first and the other edges after it.  The
    # inclusion is an isomorphism in homology exactly if nothing is born or
    # dies when they enter, which is more than equal Betti numbers.
    graphs = [
        *_random_graphs(150),
        nx.les_miserables_graph(),
        nx.karate_club_graph(),
        nx.octahedral_graph(),
    ]
    removed = 0
    for G in graphs:
        for weight in ("weight", None):
            if weight and not nx.get_edge_attributes(G, weight):
                continue
            kept = _kept(edge_collapse_backbone(G, weight=weight))
            time = {frozenset(e): frozenset(e) not in kept for e in G.edges()}
            diagram = _diagram(G, time)
            assert all(b < 1 and d == math.inf for _, b, d in diagram)
            removed += len(time) - len(kept)
    assert removed > 1000


def test_removes_the_weakest_dominated_edge_first():
    # A literal version, with the paper's other characterization of dominated.
    for G in _random_graphs(60, max_nodes=11):
        shared = {e: len(set(G[e[0]]) & set(G[e[1]])) for e in G.edges()}
        order = sorted(
            G.edges(data="weight"),
            key=lambda e: (e[2], shared[e[:2]]),
        )
        if len({(w, shared[u, v]) for u, v, w in order}) < len(order):
            continue  # labels decide: tested below
        K = nx.Graph(G)
        while e := next(((u, v) for u, v, _ in order if K.has_edge(u, v)
                         and _dominated(K, u, v)), None):  # fmt: skip
            K.remove_edge(*e)
        assert _kept(edge_collapse_backbone(G)) == set(map(frozenset, K.edges()))


def test_no_dominated_edge_remains():
    for G in _random_graphs(60):
        K = boolean_filter(edge_collapse_backbone(G), "edge_collapse_keep")
        assert not any(_dominated(K, u, v) for u, v in K.edges())
        if not any(nx.triangles(K).values()):
            forest = len(G) - nx.number_connected_components(G)
            holes = sum(
                count
                for (dim, *_), count in _diagram(
                    G, {frozenset(e): 0 for e in G.edges()}, top=1
                ).items()
                if dim == 1
            )
            assert K.number_of_edges() == forest + holes


def test_persistent_diagram_is_preserved():
    for G in [*_random_graphs(150), nx.les_miserables_graph(), nx.karate_club_graph()]:
        H = edge_collapse_backbone(G, persistent=True)
        kept = _kept(H)
        before, after = {}, {}
        for u, v, d in H.edges(data=True):
            edge = frozenset((u, v))
            before[edge] = -d["weight"]
            if edge in kept:
                after[edge] = -d["edge_collapse_weight"]
                assert after[edge] >= before[edge]
            else:
                assert d["edge_collapse_weight"] == -math.inf
        assert _diagram(G, before) == _diagram(G, after)


def test_persistent_matches_the_transcribed_algorithm():
    for G in _random_graphs(90, max_nodes=11):
        rng = random.Random(len(G))
        E = list(G.edges())
        rng.shuffle(E)
        for i, (u, v) in enumerate(E):
            G[u][v]["weight"] = -i
        H = edge_collapse_backbone(G, persistent=True)
        expected = _transcribed_filtration(E)
        for u, v in E:
            assert H[u][v]["edge_collapse_weight"] == -expected.get((u, v), math.inf)


def test_thresholds():
    # Only the persistent score follows the holes of G through the thresholds.
    G = nx.les_miserables_graph()
    H = edge_collapse_backbone(G, persistent=True)
    plain = boolean_filter(edge_collapse_backbone(G), "edge_collapse_keep")

    def betti(K):
        time = {frozenset(e): 0 for e in K.edges()}
        counts = Counter()
        for (dim, *_), count in _diagram(K, time, top=1).items():
            counts[dim] += count
        return counts

    wrong = 0
    for t in sorted({w for *_, w in G.edges(data="weight")}):
        expected = betti(threshold_filter(G, "weight", t, mode="above"))
        got = threshold_filter(H, "edge_collapse_weight", t, mode="above")
        assert betti(got) == expected
        wrong += betti(threshold_filter(plain, "weight", t, mode="above")) != expected
    assert wrong > 0


def test_known_answers():
    # A hole keeps its cycle, a clique keeps a tree, a triangle-free graph stays.
    for G, size in (
        (nx.cycle_graph(4), 4),
        (nx.complete_graph(7), 6),
        (nx.petersen_graph(), 15),
        (nx.octahedral_graph(), 12),
        (nx.empty_graph(3), 0),
    ):
        assert len(_kept(edge_collapse_backbone(G, weight=None))) == size
    G = nx.Graph()
    G.add_weighted_edges_from([(1, 2, 3), (2, 3, 1), (1, 3, 2)])
    assert _kept(edge_collapse_backbone(G)) == {frozenset((1, 2)), frozenset((1, 3))}


def test_order_of_input_does_not_matter():
    # Many ties, mixed label types, and every edge given in both orientations.
    names = [0, "a", (1, 2), 3.5, None, frozenset({1}), "b", 7, "c", -1]
    names = [x for x in names if x is not None]
    for seed in range(20):
        rng = random.Random(seed)
        edges = [
            (u, v, {"weight": rng.randint(1, 2)})
            for u, v in itertools.combinations(names, 2)
            if rng.random() < 0.7
        ]
        results = set()
        for _ in range(6):
            G = nx.Graph()
            G.add_nodes_from(rng.sample(names, len(names)))
            for u, v, d in rng.sample(edges, len(edges)):
                G.add_edges_from([(u, v, d) if rng.random() < 0.5 else (v, u, d)])
            for persistent in (False, True):
                H = edge_collapse_backbone(G, persistent=persistent)
                results.add((persistent, frozenset(_kept(H))))
        assert len(results) == 2


def test_ties_and_labels():
    # Relabeling Les Misérables changes which tied edges stay, not how many.
    G = nx.les_miserables_graph()
    for weight, share in (("weight", 0.74), (None, 0.48)):
        backbones = []
        for seed in range(40):
            labels = list(range(len(G)))
            random.Random(seed).shuffle(labels)
            H = nx.relabel_nodes(G, dict(zip(G, labels, strict=True)))
            back = dict(zip(labels, G, strict=True))
            kept = _kept(edge_collapse_backbone(H, weight=weight))
            backbones.append({frozenset(back[x] for x in e) for e in kept})
        assert {len(b) for b in backbones} == {79}
        pairs = list(itertools.combinations(backbones, 2))
        mean = sum(len(a & b) / len(a | b) for a, b in pairs) / len(pairs)
        assert mean == pytest.approx(share, abs=0.006)


def test_self_loops_and_weights():
    G = nx.complete_graph(4)
    G.add_edge(0, 0)
    nx.set_edge_attributes(G, 1.0, "flow")
    for persistent in (False, True):
        H = edge_collapse_backbone(G, weight="flow", persistent=persistent)
        assert H[0][0]["edge_collapse_keep"] is False
        assert len(_kept(H)) == 3
    with pytest.raises(nx.NetworkXError, match="no 'weight' attribute"):
        edge_collapse_backbone(G)
    with pytest.raises(ValueError, match="weight=None"):
        edge_collapse_backbone(G, weight=None, persistent=True)
