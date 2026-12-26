"""The section of ``docs/user_guide/workflow.rst`` on a backbone around chosen
nodes: its code is right, and its table is what it computes (#211).
"""

import itertools
import re
import textwrap
from pathlib import Path

import networkx as nx
import pytest
from networkx.algorithms.approximation import steiner_tree

import nx_backbone as nb

np = pytest.importorskip("numpy")
pytest.importorskip("scipy")

PAGE = Path(__file__).resolve().parents[1] / "docs" / "user_guide" / "workflow.rst"
NETWORKS = 20
OLDER_NETWORKX = tuple(map(int, nx.__version__.split(".")[:2])) < (3, 6)


def _section():
    if not PAGE.exists():
        pytest.skip("docs not available")
    text = PAGE.read_text(encoding="utf-8")
    start = text.index(".. _workflow-chosen-nodes:")
    return text[start : text.index("\n.. _workflow-correlations:", start)]


def _run(G, chosen=None):
    """Run the code blocks of the section on *G*; return what they define."""
    blocks = re.findall(r"::\n\n((?:    .*\n|\n)+)", _section())
    code = "\n".join(textwrap.dedent(b) for b in blocks)
    if chosen is not None:
        code, n = re.subn(r"chosen = \[.*\]\n", "", code)
        assert n == 1
    space = {"nx": nx, "nb": nb, "G": G, "chosen": chosen}
    exec(code, space)
    return space


def _length(G, edges):
    return sum(1 / G.edges[e]["weight"] for e in edges)


def _shortest_connection(G, chosen):
    """Length of the best tree over the chosen nodes: try every set of links."""
    others = [v for v in G if v not in chosen]
    best = float("inf")
    for k in range(len(others) + 1):
        for links in itertools.combinations(others, k):
            S = G.subgraph([*chosen, *links])
            if nx.is_connected(S):
                T = nx.minimum_spanning_tree(S, weight="length")
                best = min(best, _length(G, T.edges))
    return best


def test_page_example_runs():
    G = nx.les_miserables_graph()
    out = _run(G)
    chosen = set(out["chosen"])
    assert chosen <= set(out["tree"])
    assert nx.is_tree(out["tree"])
    assert nx.is_connected(out["paths"].edge_subgraph(out["paths"].edges))
    assert set(out["closeness"]) == set(G)


def test_tree_and_routes_against_exhaustive_search():
    rng = np.random.default_rng(0)
    for _ in range(25):
        G = nx.gnp_random_graph(9, 0.35, seed=int(rng.integers(10**6)))
        for _, _, d in G.edges(data=True):
            d["weight"] = float(rng.uniform(0.2, 5))
        chosen = [int(v) for v in rng.choice(9, 4, replace=False)]
        out = _run(G, chosen)
        H, tree = out["H"], out["tree"]
        assert nx.is_forest(tree)
        for c in nx.connected_components(G):
            inside = [v for v in chosen if v in c]
            if len(inside) < 2:
                assert not set(tree) & c
                continue
            kept = [e for e in tree.edges if e[0] in c]
            assert nx.is_connected(tree.edge_subgraph(kept))
            assert set(inside) <= set(tree)
            best = _shortest_connection(H.subgraph(c), inside)
            assert best * (1 - 1e-9) <= _length(G, kept) <= 2 * best
        # Every edge on a shortest path between two chosen nodes, and no other.
        routes = set()
        for s, t in itertools.combinations(chosen, 2):
            if nx.has_path(G, s, t):
                for path in nx.all_shortest_paths(H, s, t, weight="length"):
                    routes |= {frozenset(e) for e in nx.utils.pairwise(path)}
        assert {frozenset(e) for e in out["paths"].edges} == routes


def _network(rng, boost):
    """200 nodes in 8 groups; a connected set of 20 nodes has heavier ties."""
    n = 200
    g = np.arange(n) % 8
    near = np.where(g[:, None] == g, 0.28, 0.012)
    G = nx.Graph()
    for u, v in np.argwhere(np.triu(rng.random((n, n)) < near, 1)).tolist():
        G.add_edge(u, v, weight=float(rng.lognormal(0, 0.8)))
    G = G.subgraph(max(nx.connected_components(G), key=len)).copy()
    hidden = [int(rng.choice(sorted(G)))]
    while len(hidden) < 20:
        around = [v for u in hidden for v in G[u] if v not in hidden]
        hidden.append(around[rng.integers(len(around))])
    for u, v in G.subgraph(hidden).edges:
        G.edges[u, v]["weight"] *= boost
    return G, hidden


def _percentages(boost):
    rows = {"tree": [], "paths": [], "wrong": []}
    for seed in range(NETWORKS):
        rng = np.random.default_rng(seed)
        G, hidden = _network(rng, boost)
        chosen = [int(v) for v in rng.choice(hidden, 8, replace=False)]
        out = _run(G, chosen)
        out["wrong"] = steiner_tree(G, chosen, weight="weight")
        true = {frozenset(e) for e in G.subgraph(hidden).edges}
        for name, row in rows.items():
            kept = {frozenset(e) for e in out[name].edges}
            row.append((len(kept & true) / len(kept), len(kept & true) / len(true)))
    return {name: 100 * np.mean(row, 0) for name, row in rows.items()}


def test_section_states_the_computed_percentages():
    cells = [int(x) for x in re.findall(r"^     - (\d+)$", _section(), re.MULTILINE)]
    planted = _percentages(boost=3)
    computed = [x for name in ("tree", "paths", "wrong") for x in planted[name]]
    if OLDER_NETWORKX:
        # The trees are longer there (see the last test); the routes are the same.
        cells, computed = cells[2:4], computed[2:4]
    # A little slack: random streams may differ between NumPy versions.
    assert len(cells) == len(computed)
    assert np.allclose(cells, computed, rtol=0, atol=1.5), np.round(computed, 1)
    null = re.search(r"only (\d+)% of the\s+tree's ties", _section())
    computed = _percentages(boost=1)["tree"][0]
    assert abs(int(null[1]) - computed) < 1.5, computed


def test_default_steiner_method_in_older_networkx():
    # "NetworkX 3.4 and 3.5 return longer trees (by 15%)".
    default, kou = [], []
    for seed in range(NETWORKS):
        rng = np.random.default_rng(seed)
        G, hidden = _network(rng, boost=3)
        chosen = [int(v) for v in rng.choice(hidden, 8, replace=False)]
        out = _run(G, chosen)
        default.append(_length(G, out["tree"].edges))
        T = steiner_tree(out["H"], chosen, weight="length", method="kou")
        kou.append(_length(G, T.edges))
    expected = 1.15 if OLDER_NETWORKX else 1
    assert sum(default) / sum(kou) == pytest.approx(expected, abs=0.01)
