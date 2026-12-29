"""The section of ``docs/user_guide/workflow.rst`` on edges that must be in the
backbone: its code is right, and so is what it says about it (#348).
"""

import random
import re
import textwrap
from pathlib import Path

import networkx as nx
import pytest

import nx_backbone as nb

pytest.importorskip("scipy")

PAGE = Path(__file__).resolve().parents[1] / "docs" / "user_guide" / "workflow.rst"


def _run(G, required=None):
    """Run the code blocks of the section on *G*; return what they define."""
    if not PAGE.exists():
        pytest.skip("docs not available")
    text = PAGE.read_text(encoding="utf-8")
    text = text[text.index(".. _workflow-required-edges:") :]
    blocks = re.findall(r"::\n\n((?:    .*\n|\n)+)", text)
    assert len(blocks) == 3
    code = "\n".join(textwrap.dedent(b) for b in blocks)
    if required is not None:
        code, n = re.subn(r"required = \[.*\]\n", "", code)
        assert n == 1
    space = {"nx": nx, "nb": nb, "G": G, "required": required}
    exec(code, space)
    return space


def _edges(edges):
    return {frozenset(e) for e in edges}


def test_page_example():
    G = nx.les_miserables_graph()
    out = _run(G)
    assert out["not_in_network"] == [("Myriel", "Fantine")]
    assert out["dropped"] == [("Javert", "Fantine")]
    edge = out["complete"].edges["Javert", "Fantine"]
    assert edge["disparity_pvalue"] == pytest.approx(0.17, abs=0.005)
    assert out["complete"].size() == out["backbone"].size() + 1


def _network(seed):
    G = nx.gnm_random_graph(40, 160, seed=seed)
    rng = random.Random(seed)
    for _, _, d in G.edges(data=True):
        d["weight"] = rng.randint(1, 100)
    return G, rng.sample(sorted(G.edges), 6)


def test_required_edges_are_kept_at_the_size_of_a_tree():
    by_tree = 0
    for seed in range(64):
        G, required = _network(seed)
        plain = nb.boolean_filter(nb.maximum_spanning_tree_backbone(G), "mst_keep")
        by_tree += sum(plain.has_edge(*e) for e in required)
        if not nx.is_forest(nx.Graph(required)):
            continue
        out = _run(G, required)
        assert _edges(required) <= _edges(out["complete"].edges)
        assert _edges(out["backbone"].edges) <= _edges(out["complete"].edges)
        tree = out["tree"]
        assert _edges(required) <= _edges(tree.edges)
        assert tree.size() == plain.size()
        assert nx.is_forest(tree)
        assert all(
            d["weight"] == G.edges[u, v]["weight"] for u, v, d in tree.edges(data=True)
        )
        # No tree with the required edges is heavier: contract them and compare.
        rest = nx.Graph()
        part = {v: i for i, c in enumerate(_components(G, required)) for v in c}
        for u, v, w in G.edges(data="weight"):
            a, b = part[u], part[v]
            if a != b and w > rest.get_edge_data(a, b, {"weight": 0})["weight"]:
                rest.add_edge(a, b, weight=w)
        best = nx.maximum_spanning_tree(rest).size(weight="weight")
        best += sum(G.edges[e]["weight"] for e in required)
        assert tree.size(weight="weight") == best
    # "kept about a quarter of them"
    assert 0.2 < by_tree / (64 * 6) < 0.32


def _components(G, edges):
    F = nx.Graph(edges)
    F.add_nodes_from(G)
    return nx.connected_components(F)


def test_a_loop_of_required_edges_is_refused():
    G = nx.complete_graph(4)
    nx.set_edge_attributes(G, 1, "weight")
    with pytest.raises(ValueError, match="loop"):
        _run(G, [(0, 1), (1, 2), (2, 0)])


def test_nothing_to_keep():
    G, _ = _network(0)
    out = _run(G, [])
    assert out["dropped"] == [] and nx.is_forest(out["tree"])
    assert nx.utils.edges_equal(out["complete"].edges, out["backbone"].edges)
