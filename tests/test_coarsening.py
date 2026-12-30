"""Tests for nx_backbone.coarsening."""

import warnings

import networkx as nx
import numpy as np
import pytest

import nx_backbone as nb


def _random(directed, seed=0, n=30, p=0.2):
    rng = np.random.default_rng(seed)
    G = nx.gnp_random_graph(n, p, seed=seed, directed=directed)
    for _, _, d in G.edges(data=True):
        d["weight"] = int(rng.integers(1, 9))
    return G, {v: f"g{rng.integers(5)}" for v in G}


@pytest.mark.parametrize("directed", [False, True])
def test_weights_and_laplacian_are_matrix_products(directed):
    G, groups = _random(directed)
    H = nb.coarsen_graph(G, groups)
    Q = np.array([[groups[v] == g for g in H] for v in G], dtype=float)
    A = nx.to_numpy_array(G)
    P = Q.T @ A @ Q
    inside = np.diag(P) / (1 if directed else 2)
    B = nx.to_numpy_array(H)
    np.testing.assert_array_equal(B, P - np.diag(np.diag(P)))
    np.testing.assert_array_equal(
        [w for _, w in H.nodes(data="internal_weight")], inside
    )
    # No weight is lost.
    assert H.size("weight") + inside.sum() == G.size("weight")
    if not directed:
        laplacian = np.diag(A.sum(1)) - A
        np.testing.assert_allclose(Q.T @ laplacian @ Q, np.diag(B.sum(1)) - B)


@pytest.mark.parametrize("directed", [False, True])
def test_counts_and_densities(directed):
    G, groups = _random(directed)
    H = nb.coarsen_graph(G, groups)
    for g, h, d in H.edges(data=True):
        a, b = H.nodes[g]["members"], H.nodes[h]["members"]
        assert d["n_edges"] == sum(G.has_edge(u, v) for u in a for v in b)
        assert d["density"] == d["n_edges"] / (len(a) * len(b))
    for _, d in H.nodes(data=True):
        assert d["internal_density"] == pytest.approx(
            nx.density(G.subgraph(d["members"]))
        )
        assert d["n_members"] == len(d["members"])


def test_groups_can_be_given_in_three_ways():
    G = nx.karate_club_graph()
    club = dict(G.nodes(data="club"))
    H = nb.coarsen_graph(G, "club")
    assert nx.utils.graphs_equal(H, nb.coarsen_graph(G, club))
    sets = [[v for v in G if club[v] == c] for c in H]
    J = nb.coarsen_graph(G, iter(sets))
    assert list(J) == [0, 1]
    assert nx.utils.graphs_equal(J, nx.relabel_nodes(H, {"Mr. Hi": 0, "Officer": 1}))
    # Every node on its own: the same network.
    same = nb.coarsen_graph(G, {v: v for v in G})
    assert nx.to_dict_of_dicts(same).keys() == set(G)
    assert all(same.edges[e]["weight"] == d["weight"] for *e, d in G.edges(data=True))
    # Everything in one group: no edges.
    one = nb.coarsen_graph(G, [G])
    assert one.number_of_edges() == 0 and one.nodes[0]["internal_weight"] == 231


def test_cuts_between_groups_stay_the_same():
    G, groups = _random(False, seed=1)
    H = nb.coarsen_graph(G, groups)
    side = list(H)[:2]
    members = [v for g in side for v in H.nodes[g]["members"]]
    assert nx.cut_size(H, side, weight="weight") == nx.cut_size(
        G, members, weight="weight"
    )


def test_self_loops_and_unweighted_edges():
    G = nx.Graph([(0, 1), (1, 1), (1, 2)])
    H = nb.coarsen_graph(G, [{0, 1}, {2}], weight=None)
    assert H.nodes[0]["internal_weight"] == 2  # the edge and the loop
    assert H.nodes[0]["internal_density"] == 1  # the only pair
    assert H.nodes[1]["internal_density"] == 0
    assert dict(H.edges[0, 1]) == {"weight": 1, "n_edges": 1, "density": 0.5}
    nx.set_edge_attributes(G, np.uint8(200), "n")
    H = nb.coarsen_graph(G, [{0, 1}, {2}], weight="n")
    assert H.nodes[0]["internal_weight"] == 400  # no overflow
    assert H.edges[0, 1]["n"] == 200


def test_node_attributes_are_summarized():
    G = nx.empty_graph(4)
    values = {
        "age": [10, 20, 40, 41],
        "year": [1990, 1990, 2000, 2000],
        "city": ["Bern", "Bern", "Rome", "Oslo"],
        "member": [True, True, True, False],
        "bipartite": [0, 1, 1, 1],
        "tags": [["a"], ["a"], ["a"], ["a"]],
    }
    for name, column in values.items():
        nx.set_node_attributes(G, dict(zip(G, column, strict=True)), name)
    G.nodes[3]["note"] = "only here"
    G.graph["name"] = "four"
    before = {v: dict(d) for v, d in G.nodes(data=True)}
    H = nb.coarsen_graph(G, [[0, 1], [2, 3]])
    first = {k: H.nodes[0].get(k) for k in values}
    assert first == {
        "age": 15, "year": 1990, "city": "Bern", "member": True,
        "bipartite": None, "tags": None,
    }  # fmt: skip
    assert H.nodes[1]["age"] == 40.5
    assert H.nodes[1]["city"] == "Rome"  # as common as Oslo, and first
    assert H.nodes[1]["bipartite"] == 1 and H.nodes[1]["note"] == "only here"
    assert isinstance(H.nodes[0]["year"], int)
    assert H.graph == {"name": "four"}
    assert dict(G.nodes(data=True)) == before


def test_uncoarsen():
    G, groups = _random(False)
    H = nb.coarsen_graph(G, groups)
    rank = {g: i for i, g in enumerate(H)}
    assert nb.uncoarsen(H, rank) == {v: rank[groups[v]] for v in G}
    sizes = nb.uncoarsen(H, "n_members")
    assert sum(1 / n for n in sizes.values()) == pytest.approx(len(H))
    with pytest.raises(nx.NetworkXError, match="must come from coarsen_graph"):
        nb.uncoarsen(G, groups)
    with pytest.raises(nx.NetworkXError, match="no 'other' attribute"):
        nb.uncoarsen(H, "other")
    with pytest.raises(ValueError, match="no entry for node"):
        nb.uncoarsen(H, {})


def test_coarsening_again_warns():
    G, groups = _random(False)
    H = nb.coarsen_graph(G, groups)
    with pytest.warns(
        UserWarning, match="'internal_density', 'internal_weight'"
    ) as seen:
        nb.coarsen_graph(H, [H])
    assert seen[0].filename == __file__
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        nb.coarsen_graph(G, groups)


@pytest.mark.parametrize(
    "groups, error, message",
    [
        ("club", nx.NetworkXError, "Node 0 has no 'club' attribute"),
        ({0: 1}, ValueError, "no entry for node 1"),
        ([[0, 1]], ValueError, "Node 2 is in no group"),
        ([[0, 1], [1, 2]], ValueError, "Node 1 is in more than one group"),
        ([[0, 1, 2, 9]], ValueError, "9, which is not a node"),
        (["ab"], TypeError, "in place of a collection"),
        ([0, 1, 1], TypeError, "in place of a collection"),
        (3, TypeError, "got int"),
        ({0: None, 1: 1, 2: 1}, ValueError, "group of node 0 is None"),
        ({0: [], 1: 1, 2: 1}, TypeError, "not hashable"),
    ],
)
def test_wrong_groups(groups, error, message):
    with pytest.raises(error, match=message):
        nb.coarsen_graph(nx.path_graph(3), groups, weight=None)


def test_wrong_graphs():
    G = nx.path_graph(3)
    with pytest.raises(nx.NetworkXError, match="has no 'weight' attribute"):
        nb.coarsen_graph(G, [G])
    G.edges[0, 1]["weight"], G.edges[1, 2]["weight"] = 1, float("nan")
    with pytest.raises(nx.NetworkXError, match="NaN"):
        nb.coarsen_graph(G, [G])
    with pytest.raises(nx.NetworkXNotImplemented):
        nb.coarsen_graph(nx.MultiGraph(G), [G])


def test_description():
    G = nx.karate_club_graph()
    H = nb.coarsen_graph(G, "club")
    text = nb.describe_backbone("coarsen_graph", original=G, backbone=H, groups="club")
    for part in (
        "We coarsened the network by merging given groups of nodes (Loukas, 2019; Joly",
        "The groups were given by the node attribute 'club'.",
        "2 nodes in place of 34 and 1 edge in place of 78; the largest group has 17",
        "Calculations were done with nx-backbone",
    ):
        assert part in text
    assert "ackbone with" not in text and "Backbones were" not in text


# ---------------------------------------------------------------------------
# coarsening_quality
# ---------------------------------------------------------------------------


def _plain_quality(G, H, k):
    """The definitions, with dense matrices and loops."""
    nodes, groups = list(G), [d["members"] for _, d in H.nodes(data=True)]
    A = nx.to_numpy_array(G)
    np.fill_diagonal(A, 0)
    Q = np.array([[v in g for g in groups] for v in nodes], dtype=float)
    n = len(nodes)
    rebuilt = np.zeros_like(A)
    blocks = []
    for a in range(len(groups)):
        for b in range(len(groups)):
            mask = np.outer(Q[:, a], Q[:, b]).astype(bool) & ~np.eye(n, dtype=bool)
            if not A[mask].any():
                continue
            rebuilt[mask] = A[mask].mean()
            block = A[np.ix_(Q[:, a] > 0, Q[:, b] > 0)]
            if G.is_directed() or a <= b:
                blocks.append(bool(block.any(0).all() and block.any(1).all()))
    off = ~np.eye(n, dtype=bool)
    S = A if not G.is_directed() else A + A.T
    L = np.diag(S.sum(1)) - S
    values, U = np.linalg.eigh(L)
    U, lam = U[:, 1 : k + 1], values[1 : k + 1]
    P = Q / np.sqrt(Q.sum(0))
    lost = (np.eye(n) - P @ P.T) @ U / np.sqrt(lam)
    coarse = np.linalg.eigvalsh(P.T @ L @ P)[1 : k + 1]
    lam = lam[: len(coarse)]
    assert (coarse >= lam - 1e-9).all()  # as the docstring says
    return {
        "node_fraction": len(groups) / n,
        "edge_fraction": H.number_of_edges() / (G.number_of_edges() - 1),
        "internal_weight": np.trace(Q.T @ A @ Q) / A.sum(),
        "r_squared": 1 - ((A - rebuilt)[off] ** 2).sum() / (n * (n - 1) * A[off].var()),
        "reconstruction_error": ((A - rebuilt) ** 2).sum() / (A**2).sum(),
        "regular_blocks": np.mean(blocks),
        "eigenvalue_error": np.mean((coarse - lam) / lam),
        "spectral_error": np.sqrt(np.linalg.eigvalsh(lost.T @ L @ lost)[-1]),
    }


@pytest.mark.parametrize("directed", [False, True])
@pytest.mark.parametrize("k", [3, 10])
def test_quality_matches_the_definitions(directed, k):
    G, groups = _random(directed, seed=2, p=0.3)
    G.add_edge(4, 4, weight=50)  # ignored
    H = nb.coarsen_graph(G, groups)
    assert nb.coarsening_quality(G, H, k=k) == pytest.approx(_plain_quality(G, H, k))


def test_quality_of_groups_that_lose_nothing():
    G = nx.complete_multipartite_graph(3, 4, 5)
    nx.set_edge_attributes(G, 2.5, "weight")
    q = nb.coarsening_quality(G, nb.coarsen_graph(G, "subset"), k=1)
    assert q["r_squared"] == 1 and q["regular_blocks"] == 1
    assert q["reconstruction_error"] == pytest.approx(0, abs=1e-12)
    same = nb.coarsening_quality(G, nb.coarsen_graph(G, {v: v for v in G}))
    for name in ("node_fraction", "edge_fraction", "r_squared", "regular_blocks"):
        assert same[name] == pytest.approx(1)
    for name in ("internal_weight", "eigenvalue_error", "spectral_error"):
        assert same[name] == pytest.approx(0, abs=1e-6)


def test_quality_of_a_regular_equivalence():
    """Every manager has a worker, and every worker a manager, but not equally many."""
    G = nx.Graph([("m1", "w1"), ("m1", "w2"), ("m1", "w3"), ("m2", "w4"), ("m1", "m2")])
    H = nb.coarsen_graph(G, {v: v[0] for v in G}, weight=None)
    q = nb.coarsening_quality(G, H, weight=None)
    assert q["regular_blocks"] == 1 and q["r_squared"] < 1


def test_quality_with_several_components():
    G = nx.disjoint_union(nx.path_graph(4), nx.cycle_graph(5))
    G.add_nodes_from([9, 10])
    inside = nb.coarsen_graph(G, [[0, 1], [2, 3], [4, 5], [6, 7, 8], [9, 10]], None)
    q = nb.coarsening_quality(G, inside, None)
    assert 0 < q["spectral_error"] < np.inf and np.isfinite(q["eigenvalue_error"])
    across = nb.coarsen_graph(G, [[0, 4], [1, 2, 3], [5, 6, 7, 8], [9, 10]], None)
    q = nb.coarsening_quality(G, across, None)
    assert q["spectral_error"] == np.inf and np.isnan(q["eigenvalue_error"])


def test_quality_of_a_large_network():
    """More than 1,000 nodes use the sparse solver, with the same result."""
    from nx_backbone import coarsening

    G = nx.disjoint_union(nx.barabasi_albert_graph(900, 1, seed=0), nx.cycle_graph(300))
    L = nx.laplacian_matrix(G).astype(float)
    values, vectors = coarsening._smallest_eigenpairs(L, 9)
    np.testing.assert_allclose(values, np.linalg.eigvalsh(L.toarray())[:9], atol=1e-10)
    np.testing.assert_allclose(L @ vectors, vectors * values, atol=1e-8)
    H = nb.coarsen_graph(G, {v: v // 2 for v in G}, None)
    q = nb.coarsening_quality(G, H, None)
    assert q == nb.coarsening_quality(G, H, None)


def test_quality_of_small_and_wrong_input():
    G = nx.empty_graph(3)
    q = nb.coarsening_quality(G, nb.coarsen_graph(G, [[0, 1], [2]]))
    assert q["r_squared"] == 1 and q["internal_weight"] == 0
    nothing = nb.coarsening_quality(nx.Graph(), nb.coarsen_graph(nx.Graph(), []))
    assert nothing["node_fraction"] == 0
    G, groups = _random(False)
    H = nb.coarsen_graph(G, groups)
    with pytest.raises(ValueError, match="k must be at least 1"):
        nb.coarsening_quality(G, H, k=0)
    with pytest.raises(nx.NetworkXError, match="must come from coarsen_graph"):
        nb.coarsening_quality(G, G)
    with pytest.raises(nx.NetworkXError, match="every node of G exactly once"):
        nb.coarsening_quality(G.subgraph(range(9)), H)
    G.edges[next(iter(G.edges))]["weight"] = -1
    with pytest.raises(nx.NetworkXError, match="negative weight"):
        nb.coarsening_quality(G, H)
