"""``only=``: a rule for one of two kinds of nodes (#360)."""

import math

import networkx as nx
import pytest

import nx_backbone as nb

METHODS = ("strongest_n_ties", "disparity_filter", "node_degree_filter")


@pytest.fixture
def B():
    B = nx.Graph()
    B.add_nodes_from("abcd", bipartite=0)
    B.add_nodes_from("xyz", bipartite=1)
    B.add_weighted_edges_from(
        [
            ("a", "x", 9),
            ("x", "b", 7),  # stored the other way round
            ("c", "x", 2),
            ("c", "y", 5),
            ("d", "y", 5),
            ("a", "y", 1),
            ("d", "z", 3),
        ]
    )
    return B


def _kept(H, key):
    return {"".join(sorted(e)) for e in nb.boolean_filter(H, key).edges}


@pytest.mark.parametrize(
    ("n", "only", "expected"),
    [
        (1, 1, {"ax", "cy", "dy", "dz"}),  # c and d tie at y
        (2, 1, {"ax", "bx", "cy", "dy", "dz"}),
        (1, 0, {"ax", "bx", "cy", "dy"}),
        (1, None, {"ax", "bx", "cy", "dy", "dz"}),
    ],
)
def test_strongest_n_ties(B, n, only, expected):
    H = nb.strongest_n_ties(B, n=n, only=only)
    assert _kept(H, "strongest_n_ties_keep") == expected


def test_strongest_n_ties_of_both_kinds_is_the_union(B):
    key = "strongest_n_ties_keep"
    one, other = (_kept(nb.strongest_n_ties(B, only=k), key) for k in (0, 1))
    assert one | other == _kept(nb.strongest_n_ties(B), key)
    with pytest.raises(ValueError, match="both kinds"):
        nb.strongest_n_ties(B, only=1, rule="both")


@pytest.mark.parametrize("signed", [False, True])
def test_disparity_filter(B, signed):
    H = nb.disparity_filter(B, only=1, signed=signed)
    for person, event, w in (("a", "x", 9), ("b", "x", 7), ("a", "y", 1)):
        k, s = B.degree(event), B.degree(event, weight="weight")
        upper = (1 - w / s) ** (k - 1)
        expected = min(1, 2 * min(upper, 1 - upper)) if signed else upper
        assert H[person][event]["disparity_pvalue"] == pytest.approx(expected)
    assert H["d"]["z"]["disparity_pvalue"] == 1  # the only edge of z
    if not signed:
        sides = [nb.disparity_filter(B, only=k) for k in (0, 1)]
        for u, v, p in nb.disparity_filter(B).edges(data="disparity_pvalue"):
            assert p == min(S[u][v]["disparity_pvalue"] for S in sides)


def test_disparity_filter_fits_one_kind():
    B = nx.Graph()
    # Events have one share each of 1/2, and people very uneven shares.
    people = {"a": (90, 1, 1), "b": (1, 90, 1), "c": (1, 1, 90)}
    for person, weights in people.items():
        B.add_node(person, bipartite=0)
        for event, w in zip("xyz", weights, strict=True):
            B.add_node(event, bipartite=1)
            B.add_edge(person, event, weight=w)
    B.add_node("e", bipartite=1)
    B.add_edge("a", "e", weight=1)
    fitted = {
        k: nb.disparity_filter(B, a="ml", only=k).graph["disparity_a"] for k in (0, 1)
    }
    alone = nx.Graph()
    for person, weights in people.items():
        for i, w in enumerate((*weights, 1) if person == "a" else weights):
            alone.add_edge(person, (person, i), weight=w)
    assert fitted[0] == pytest.approx(
        nb.disparity_filter(alone, a="ml").graph["disparity_a"]
    )
    assert fitted[1] != pytest.approx(fitted[0], rel=0.01)


def test_disparity_filter_absent_pairs(B):
    H = nb.disparity_filter(B, only=1, signed=True, missing_as_zero=True)
    assert H.number_of_edges() == 4 * 3
    assert nx.is_bipartite(H)
    # x and y have several edges and expect some weight; z has one and does not.
    assert H["d"]["x"]["disparity_pvalue"] == 0
    assert H["a"]["z"]["disparity_pvalue"] == 1


def test_node_degree_filter(B):
    H = nb.node_degree_filter(B, 2, only=0)
    assert {v for v, k in H.nodes(data="node_degree_keep") if not k} == {"b"}
    assert _kept(H, "node_degree_keep") == {"ax", "ay", "cx", "cy", "dy", "dz"}
    H = nb.node_degree_filter(B, 2, only=1)
    assert _kept(H, "node_degree_keep") == {"ax", "bx", "cx", "ay", "cy", "dy"}
    assert H.nodes["b"]["node_degree_keep"]


@pytest.mark.parametrize("name", METHODS)
def test_names_and_errors(B, name):
    method = getattr(nb, name)
    renamed = B.copy()
    for _, data in renamed.nodes(data=True):
        data["kind"] = ("person", "event")[data.pop("bipartite")]
    one = method(B, only=1)
    other = method(renamed, sides="kind", only="event")
    assert {frozenset(e[:2]): e[2] for e in one.edges(data=True)} == {
        frozenset(e[:2]): e[2] for e in other.edges(data=True)
    }
    with pytest.raises(ValueError, match="the values are 0 and 1"):
        method(B, only="event")
    with pytest.raises(nx.NetworkXError, match="no 'bipartite' attribute"):
        method(renamed, only=1)
    with pytest.raises(TypeError, match="name of a node attribute"):
        method(B, sides=["x", "y", "z"], only=1)
    with pytest.raises(nx.NetworkXError, match="undirected"):
        method(B.to_directed(), only=1)
    B.add_edge("a", "b", weight=1)
    with pytest.raises(nx.NetworkXError, match="same kind"):
        method(B, only=1)
    method(B)  # without only=, nothing changes
    assert method(nx.Graph(), only=1).number_of_nodes() == 0


@pytest.mark.parametrize("name", METHODS)
def test_report_says_so(name):
    text = nb.describe_backbone(name, only=0)
    assert "applied only to the nodes whose attribute 'bipartite' is 0" in text
    assert "only=" not in text
    assert "two kinds" not in nb.describe_backbone(name)


def test_wikipedia_example():
    B = nb.load_dataset("wikipedia_editors")
    kept = nb.boolean_filter(nb.strongest_n_ties(B, n=3), "strongest_n_ties_keep")
    assert kept.number_of_edges() == 9334
    degrees = [d for v, d in B.degree() if B.nodes[v]["bipartite"] == 1]
    assert len(degrees) == 6391 and degrees.count(1) > len(degrees) / 2
    assert min(d for v, d in B.degree() if B.nodes[v]["bipartite"] == 0) > 1
    H = nb.disparity_filter(B, only=0)
    assert not any(math.isnan(p) for *_, p in H.edges(data="disparity_pvalue"))


def test_only_testable_pairs_are_added():
    """#443: they count as tests in a correction."""
    B = nx.Graph()
    B.add_nodes_from(["a1", "a2", "a3"], bipartite=0)
    B.add_nodes_from(["e1", "e2", "e3"], bipartite=1)
    B.add_weighted_edges_from([("a1", "e1", 5), ("a1", "e2", 4), ("a2", "e2", 3)])
    between = {
        frozenset((a, e)) for a in ("a1", "a2", "a3") for e in ("e1", "e2", "e3")
    }
    H = nb.hypergeometric_filter(B, groups="bipartite", missing_as_zero=True)
    assert {frozenset(e) for e in H.edges} == between
    # The rule of the articles does not ask how many edges the editor has: e3 has none.
    H = nb.disparity_filter(B, only=0, missing_as_zero=True, signed=True)
    assert {frozenset(e) for e in H.edges} == {p for p in between if "a3" not in p}
    assert H["a1"]["e3"]["sign"] == -1
