"""Tests for nx_backbone.spectral_coarsening."""

import math

import networkx as nx
import numpy as np
import pytest

import nx_backbone as nb
from nx_backbone import coarsening


def _members(H):
    return [d["members"] for _, d in H.nodes(data=True)]


def _random(n=40, p=0.15, seed=0, directed=False):
    rng = np.random.default_rng(seed)
    G = nx.gnp_random_graph(n, p, seed=seed, directed=directed)
    for _, _, d in G.edges(data=True):
        d["weight"] = float(rng.exponential(2)) + 0.1
    parts = nx.connected_components(G.to_undirected(as_view=True))
    return G.subgraph(max(parts, key=len)).copy()


def _laplacian(W):
    return np.diag(W.sum(axis=1)) - W


def _root(M):
    values, vectors = np.linalg.eigh(M)
    return vectors @ np.diag(np.sqrt(np.maximum(values, 0))) @ vectors.T


def _slow(G, n_nodes, k):
    """The paper's definitions with full matrices: ``(groups, variation costs)``."""
    W = nx.to_numpy_array(G)
    W = W + W.T if G.is_directed() else W
    np.fill_diagonal(W, 0)
    values, vectors = np.linalg.eigh(_laplacian(W))
    B = vectors[:, 1 : k + 1] / np.sqrt(values[1 : k + 1])
    groups, costs = [[v] for v in range(len(G))], []
    while len(groups) > n_nodes:
        n, L = len(groups), _laplacian(W)
        size = np.array([len(g) for g in groups], dtype=float)
        # A = B (B' L B)^(-1/2)
        values, vectors = np.linalg.eigh(B.T @ L @ B)
        keep = values > 1e-9 * values.max()
        A = B @ vectors[:, keep] / np.sqrt(values[keep])
        pairs = []
        for i, j in zip(*np.nonzero(np.triu(W)), strict=True):
            inside = np.zeros(n, dtype=bool)
            inside[[i, j]] = True
            # Equation (5): edges within C count once, edges to other nodes twice.
            local = np.where(inside[:, None] & inside, W, 0)
            local = np.where(inside[:, None] ^ inside, 2 * W, local)
            lost = np.zeros_like(A)
            lost[[i, j]] = A[[i, j]] - np.average(
                A[[i, j]], axis=0, weights=size[[i, j]]
            )
            cost = np.linalg.norm(_root(_laplacian(local)) @ lost, 2) ** 2
            pairs.append(
                (round(math.log2(max(cost, 1e-18)), 6), size[i] + size[j], i, j)
            )
        target = max(n_nodes, min(n - 1, math.ceil(0.95 * n)))
        joined, left = {}, n
        for *_, i, j in sorted(pairs):
            if i not in joined and j not in joined and left > target:
                joined[i] = joined[j] = i
                left -= 1
        for *_, i, j in sorted(pairs):
            if (i in joined) != (j in joined) and left > target:
                alone, other = (j, i) if i in joined else (i, j)
                joined[alone] = joined[other]
                left -= 1
        merged = {}
        for i in range(n):
            merged.setdefault(joined.get(i, i), []).append(i)
        parts = sorted(
            merged.values(), key=lambda part: min(min(groups[i]) for i in part)
        )
        Q = np.array([[float(i in part) for part in parts] for i in range(n)])
        P = (Q * size[:, None]).T / (Q.T @ size)[:, None]
        costs.append(np.linalg.norm(_root(L) @ (A - Q @ P @ A), 2))
        groups = [sorted(v for i in part for v in groups[i]) for part in parts]
        W, B = Q.T @ W @ Q, P @ B
        np.fill_diagonal(W, 0)
    nodes = list(G)
    return [[nodes[v] for v in g] for g in groups], costs


def _groups_and_costs(G, n_nodes, k, weight="weight"):
    i, j, w = coarsening._undirected_edges(G, weight)
    X = coarsening._slowest_vectors(i, j, w, len(G), k)
    return coarsening._local_variation_groups(i, j, w, len(G), n_nodes, X)


@pytest.mark.parametrize("directed", [False, True])
def test_same_groups_as_the_definitions_of_the_paper(directed):
    for seed in range(5):
        G = _random(seed=seed, directed=directed, p=0.08 if directed else 0.15)
        for n_nodes, k in ((25, 3), (12, 10), (4, 5)):
            groups, costs = _slow(G, n_nodes, k)
            H = nb.spectral_coarsening(G, n_nodes, k=k)
            assert _members(H) == groups, (seed, n_nodes, k)
            assert list(H) == list(range(n_nodes))
            np.testing.assert_allclose(_groups_and_costs(G, n_nodes, k)[1], costs)


def test_slow_version_agrees_for_leftover_nodes():
    # Two hubs with leaves: the pairs of a level run out at once.
    G = nx.disjoint_union(nx.star_graph(30), nx.star_graph(15))
    G.add_edge(0, 31)
    for number, (_, _, d) in enumerate(G.edges(data=True)):
        d["weight"] = 1 + number / 7
    H = nb.spectral_coarsening(G, 5, k=4)
    assert _members(H) == _slow(G, 5, 4)[0]


NETWORKS = (
    "karate_club", "us_airports", "cs_faculty_hiring", "c_elegans", "florida_bay",
    "us_senators", "shakespeare_sonnets", "country_languages", "power_grid",
)  # fmt: skip


def _undirected_component(name):
    G = nb.load_dataset(name)
    U = nx.Graph()
    U.add_nodes_from(G)
    for u, v, w in G.edges(data="weight", default=1):
        U.add_edge(u, v, weight=w + (U[u][v]["weight"] if U.has_edge(u, v) else 0))
    return U.subgraph(max(nx.connected_components(U), key=len)).copy()


def test_spectral_error_is_within_the_bound_of_the_paper():
    graphs = [_undirected_component(name) for name in NETWORKS]
    graphs += [_random(seed=seed) for seed in range(10)]
    one_level = 0
    for G in graphs:
        for share in (0.96, 0.7, 0.3, 0.1):
            for k in (3, 10):
                n_nodes = math.ceil(share * len(G))
                group, costs = _groups_and_costs(G, n_nodes, k)
                H = nb.coarsen_graph(G, dict(zip(G, group.tolist(), strict=True)))
                assert _members(H) == _members(nb.spectral_coarsening(G, n_nodes, k=k))
                error = nb.coarsening_quality(G, H, k=k)["spectral_error"]
                bound = math.prod(1 + cost for cost in costs) - 1
                assert error <= bound * (1 + 1e-6)
                if len(costs) == 1:  # then the bound is exact
                    one_level += 1
                    assert error == pytest.approx(bound, rel=1e-5, abs=1e-7)
    assert one_level >= 20


def test_error_says_how_much_mixtures_of_the_eigenvectors_change():
    # Corollary 3.2 of the paper, for the example network of the guide.
    G = nx.les_miserables_graph()
    H = nb.spectral_coarsening(G, 20)
    error = nb.coarsening_quality(G, H)["spectral_error"]
    assert error < 0.4
    X = coarsening._slowest_vectors(
        *coarsening._undirected_edges(G, "weight"), len(G), 10
    )
    rng = np.random.default_rng(0)
    for _ in range(50):
        x = dict(zip(G, X @ rng.standard_normal(10), strict=True))
        y = {g: np.mean([x[v] for v in m]) for g, m in H.nodes(data="members")}
        before, after = (
            math.sqrt(sum(w * (z[u] - z[v]) ** 2 for u, v, w in F.edges(data="weight")))
            for F, z in ((G, x), (H, y))
        )
        assert abs(after - before) <= error * before


def test_comparison_in_the_docstring():
    methods = {
        "spectral": nb.spectral_coarsening,
        "matching": nb.matching_coarsening,
        "roles": nb.reconstruction_coarsening,
    }
    counts = dict.fromkeys(("eigen", "spectral", "roles", "roles_of"), 0)
    largest = {"spectral": [], "matching": []}
    alone = {"spectral": [], "matching": []}
    for name in NETWORKS:
        G = _undirected_component(name)
        for share in (0.5, 0.3, 0.1):
            n_nodes = int(share * len(G))
            quality = {}
            for label, method in methods.items():
                if label == "roles" and len(G) >= 1000:
                    continue
                H = method(G, n_nodes)
                quality[label] = nb.coarsening_quality(G, H)
                if label in largest:
                    sizes = [len(m) for m in _members(H)]
                    largest[label].append(max(sizes) * n_nodes / len(G))
                    alone[label].append(sizes.count(1) / n_nodes)
            a, b = quality["spectral"], quality["matching"]
            counts["eigen"] += a["eigenvalue_error"] < b["eigenvalue_error"]
            counts["spectral"] += a["spectral_error"] < b["spectral_error"]
            if "roles" in quality:
                counts["roles_of"] += 1
                counts["roles"] += quality["roles"]["r_squared"] > a["r_squared"]
    assert counts == {"eigen": 26, "spectral": 27, "roles": 21, "roles_of": 21}
    assert [round(float(np.median(x))) for x in largest.values()] == [17, 3]
    assert [round(100 * float(np.median(x))) for x in alone.values()] == [76, 28]


def test_planted_parts():
    G = nx.connected_caveman_graph(6, 7)
    H = nb.spectral_coarsening(G, 6, weight=None)
    assert _members(H) == [list(range(a, a + 7)) for a in range(0, 42, 7)]
    # A weak edge between two cliques: one eigenvector is enough.
    G = nx.barbell_graph(10, 0)
    nx.set_edge_attributes(G, 1, "weight")
    G.edges[9, 10]["weight"] = 0.01
    assert _members(nb.spectral_coarsening(G, 2, k=1)) == [
        list(range(10)), list(range(10, 20))
    ]  # fmt: skip


def test_size_connection_and_weight():
    G = _random(80, 0.08, seed=5)
    for n_nodes in (1, 2, 33, len(G) - 1, len(G)):
        H = nb.spectral_coarsening(G, n_nodes)
        assert len(H) == n_nodes
        assert sorted(v for m in _members(H) for v in m) == sorted(G)
        assert all(nx.is_connected(G.subgraph(m)) for m in _members(H))
        inside = sum(w for _, w in H.nodes(data="internal_weight"))
        assert H.size("weight") + inside == pytest.approx(G.size("weight"))
    expected = _members(nb.spectral_coarsening(G, 20))
    for factor in (1e-100, 1e100):
        J = G.copy()
        for *_, d in J.edges(data=True):
            d["weight"] *= factor
        assert _members(nb.spectral_coarsening(J, 20)) == expected


def test_components_stay_apart():
    G = nx.disjoint_union(_random(seed=1), _random(seed=2))
    G.add_nodes_from(["alone", "too"])
    H = nb.spectral_coarsening(G, 10)
    assert len(H) == 10
    assert all(nx.is_connected(G.subgraph(m)) for m in _members(H))
    assert math.isfinite(nb.coarsening_quality(G, H)["spectral_error"])
    with pytest.warns(UserWarning, match=r"at 4 instead of 2 nodes.*components") as w:
        H = nb.spectral_coarsening(G, 2)
    assert w[0].filename == __file__
    assert len(H) == 4 and H.number_of_edges() == 0


def test_tiny_graphs_and_large_k():
    assert _members(nb.spectral_coarsening(nx.empty_graph(3), 3)) == [[0], [1], [2]]
    with pytest.warns(UserWarning, match="at 3 instead of 1"):
        nb.spectral_coarsening(nx.empty_graph(3), 1)
    G = nx.path_graph(3)
    G.add_edge(1, 1)
    H = nb.spectral_coarsening(G, 2, weight=None, k=50)
    assert _members(H) == [[0, 1], [2]]
    D = nx.DiGraph([(0, 1), (1, 0), (1, 2)])
    H = nb.spectral_coarsening(D, 1, weight=None)
    assert H.is_directed() and H.nodes[0]["internal_weight"] == 3


def test_errors():
    G = _random()
    with pytest.raises(ValueError, match="but G has only"):
        nb.spectral_coarsening(G, 1000)
    with pytest.raises(ValueError, match="has only 0 nodes"):
        nb.spectral_coarsening(nx.Graph(), 1)
    with pytest.raises(ValueError, match="n_nodes must be at least 1"):
        nb.spectral_coarsening(G, 0)
    with pytest.raises(ValueError, match="k must be at least 1"):
        nb.spectral_coarsening(G, 5, k=0)
    for wrong in ({"n_nodes": 0.5}, {"n_nodes": True}, {"n_nodes": 2, "k": 2.0}):
        with pytest.raises(TypeError, match="must be an integer"):
            nb.spectral_coarsening(G, **wrong)
    with pytest.raises(nx.NetworkXNotImplemented):
        nb.spectral_coarsening(nx.MultiGraph(G), 2)
    with pytest.raises(nx.NetworkXError, match="no 'w' attribute"):
        nb.spectral_coarsening(G, 2, weight="w")
    G.edges[next(iter(G.edges))]["weight"] = -1
    with pytest.raises(nx.NetworkXError, match="negative"):
        nb.spectral_coarsening(G, 2)


def test_eigenpairs_without_factors():
    from scipy import sparse

    rng = np.random.default_rng(1)
    weighted = nx.barabasi_albert_graph(1200, 5, seed=1)
    for _, _, d in weighted.edges(data=True):
        d["weight"] = float(10 ** rng.uniform(-3, 3))
    parts = [nx.gnp_random_graph(40, 0.3, seed=seed) for seed in range(30)]
    for G in (weighted, nx.disjoint_union_all([*parts, nx.empty_graph(5)])):
        L = sparse.csr_array(_laplacian(nx.to_numpy_array(G)))
        exact = np.linalg.eigvalsh(L.toarray())
        for k in (1, 11, nx.number_connected_components(G) + 10):
            values, X = coarsening._eigenpairs_without_factors(L, k)
            np.testing.assert_allclose(values, exact[:k], atol=1e-9, rtol=1e-9)
            np.testing.assert_allclose(L @ X, X * values, atol=1e-8)
            np.testing.assert_allclose(X.T @ X, np.eye(k), atol=1e-9)
    # Weights over 16 orders of magnitude do not converge; the caller has another way.
    for _, _, d in weighted.edges(data=True):
        d["weight"] = float(10 ** rng.uniform(-8, 8))
    L = sparse.csr_array(_laplacian(nx.to_numpy_array(weighted)))
    assert coarsening._eigenpairs_without_factors(L, 11) is None
    values, X = coarsening._smallest_eigenpairs(L, 11)
    assert np.isfinite(X).all() and np.isfinite(values).all()


def test_description():
    G = nx.karate_club_graph()
    text = nb.describe_backbone(
        "spectral_coarsening",
        original=G,
        backbone=nb.spectral_coarsening(G, 10),
        n_nodes=10,
        k=10,
    )
    for part in (
        "We coarsened the network by merging neighbors by local variation (Loukas, 2019)",
        "10 nodes in place of 34",
        "k=10",
    ):
        assert part in text
