"""Hodge decomposition of directed flows (Jiang, Lim, Yao & Ye, 2011).

The parts are checked against a literal dense transcription of the paper's
operators (grad, curl, their weighted adjoints and the projections of Theorem
5.1), its closed form for complete graphs, and flows whose parts are known by
construction.  The size of the harmonic space is checked against the number of
unfilled cycles, counted in exact arithmetic.
"""

import math
from itertools import combinations

import networkx as nx
import numpy as np
import pytest

import nx_backbone as nb

PARTS = ("hodge_gradient", "hodge_curl", "hodge_harmonic")


def _random_flow(U, seed, reciprocal=0.3):
    """A random weighted digraph on the edges of the undirected graph *U*."""
    rng = np.random.default_rng(seed)
    G = nx.DiGraph()
    G.add_nodes_from(U)
    for u, v in U.edges:
        if rng.random() < 0.5:
            u, v = v, u
        G.add_edge(u, v, weight=float(rng.lognormal()))
        if rng.random() < reciprocal:
            G.add_edge(v, u, weight=float(rng.lognormal()))
    return G


def _shapes():
    return {
        "sparse": nx.gnm_random_graph(25, 40, seed=1),
        "dense": nx.gnm_random_graph(20, 90, seed=2),
        "clustered": nx.connected_watts_strogatz_graph(30, 6, 0.1, seed=3),
        "disconnected": nx.disjoint_union(nx.cycle_graph(5), nx.complete_graph(5)),
        "tree": nx.random_labeled_tree(15, seed=4),
        "grid": nx.grid_2d_graph(4, 5),
        "complete": nx.complete_graph(8),
    }


def _oracle(G, flow):
    """The paper's definitions with dense matrices.

    ``{(u, v): (X, gradient, curl, harmonic)}`` in both directions, and the
    minimum-norm potential s* of equation 23.
    """
    nodes = list(G)
    A = nx.to_numpy_array(G, nodelist=nodes)
    E = [(i, j) for i, j in combinations(range(len(A)), 2) if A[i, j] + A[j, i] > 0]
    T = [
        (i, j, k)
        for i, j, k in combinations(range(len(A)), 3)
        if {(i, j), (j, k), (i, k)} <= set(E)
    ]
    X = np.array([A[i, j] - A[j, i] for i, j in E])
    w = np.ones(len(E))
    if flow == "mean":  # equation 8
        w = np.array([A[i, j] + A[j, i] for i, j in E])
        X = X / w
    grad = np.zeros((len(E), len(A)))  # (grad s)(i, j) = s_j - s_i
    for e, (i, j) in enumerate(E):
        grad[e, j], grad[e, i] = 1, -1
    curl = np.zeros((len(T), len(E)))  # X_ij + X_jk + X_ki
    for t, (i, j, k) in enumerate(T):
        curl[t, E.index((i, j))] = curl[t, E.index((j, k))] = 1
        curl[t, E.index((i, k))] = -1
    grad_adj = grad.T * w  # adjoints for <X, Y> = sum w X Y
    curl_adj = (curl / w).T
    s = np.linalg.pinv(grad_adj @ grad, rcond=1e-10) @ grad_adj @ X
    gradient = grad @ s
    circulation = (
        curl_adj @ np.linalg.pinv(curl @ curl_adj, rcond=1e-10) @ curl @ X
        if T
        else 0 * X
    )
    # harmonic: I - pinv(Laplacian) Laplacian, in coordinates where the inner
    # product is the ordinary one
    r = np.sqrt(w)
    laplacian = grad @ grad_adj + curl_adj @ curl
    symmetric = r[:, None] * laplacian / r
    harmonic = X - np.linalg.pinv(symmetric, rcond=1e-10) @ symmetric @ (r * X) / r
    parts = {}
    for e, (i, j) in enumerate(E):
        values = np.array([X[e], gradient[e], circulation[e], harmonic[e]])
        parts[nodes[i], nodes[j]] = values
        parts[nodes[j], nodes[i]] = -values
    return parts, dict(zip(nodes, s, strict=True))


@pytest.mark.parametrize("flow", ["net", "mean"])
def test_matches_the_paper(flow):
    for name, U in _shapes().items():
        G = _random_flow(U, seed=5)
        H = nb.hodge_decomposition(G, flow=flow)
        parts, potential = _oracle(G, flow)
        for u, v, d in H.edges(data=True):
            got = [d["hodge_flow"], *(d[p] for p in PARTS)]
            assert got == pytest.approx(list(parts[u, v]), abs=1e-9), (name, u, v)
        got = nx.get_node_attributes(H, "hodge_potential")
        assert got == pytest.approx(potential, abs=1e-9), name


@pytest.mark.parametrize("flow", ["net", "mean"])
def test_sum_orthogonality_and_shares(flow):
    for name, U in _shapes().items():
        G = _random_flow(U, seed=6)
        H = nb.hodge_decomposition(G, flow=flow)
        rows, weights = [], []
        for u, v in U.edges:
            if not H.has_edge(u, v):
                u, v = v, u
            rows.append([H[u][v]["hodge_flow"], *(H[u][v][p] for p in PARTS)])
            total = sum(G.get_edge_data(*e, {"weight": 0})["weight"] for e in
                        ((u, v), (v, u)))  # fmt: skip
            weights.append(total if flow == "mean" else 1)
        X = np.array(rows) * np.sqrt(weights)[:, None]
        size = X[:, 0] @ X[:, 0]
        assert X[:, 1:].sum(axis=1) == pytest.approx(X[:, 0], abs=1e-12)
        gram = X[:, 1:].T @ X[:, 1:] / size
        assert gram - np.diag(np.diag(gram)) == pytest.approx(0, abs=1e-12), name
        shares = [H.graph[f"{p}_share"] for p in PARTS]
        assert shares == pytest.approx(np.diag(gram), abs=1e-12)
        assert sum(shares) == pytest.approx(1)
        # The edges' shares average to the share of the whole.
        for part, expected in zip(PARTS, shares, strict=True):
            S = nb.hodge_decomposition(G, flow=flow, part=part.removeprefix("hodge_"))
            total = sum(
                w * d["hodge_flow"] ** 2 * d["hodge_share"]
                for (u, v), w in zip(U.edges, weights, strict=True)
                for d in (S.get_edge_data(u, v), S.get_edge_data(v, u))
                if d and d["hodge_flow"] > 0
            )
            assert total / size == pytest.approx(expected, abs=1e-12)


def test_complete_graph_potential_is_the_borda_count():
    # Equation 26: s_i = -(1/n) sum_j X_ij.
    G = _random_flow(nx.complete_graph(9), seed=7)
    H = nb.hodge_decomposition(G)
    for i in G:
        out = G.out_degree(i, weight="weight") - G.in_degree(i, weight="weight")
        assert H.nodes[i]["hodge_potential"] == pytest.approx(-out / 9)
    assert H.graph["hodge_harmonic_share"] == pytest.approx(0, abs=1e-20)


# ---------------------------------------------------------------------------
# Flows with known parts
# ---------------------------------------------------------------------------


def _shares(H):
    return [H.graph[f"{p}_share"] for p in PARTS]


def test_flow_from_potentials_is_all_gradient():
    U = nx.connected_watts_strogatz_graph(30, 4, 0.2, seed=1)
    s = {v: float(x) for v, x in zip(U, np.random.default_rng(0).normal(size=30))}
    mean = sum(s.values()) / len(s)
    G = nx.DiGraph()
    for u, v in U.edges:
        u, v = sorted((u, v), key=s.get)
        G.add_edge(u, v, weight=s[v] - s[u])
    H = nb.hodge_decomposition(G)
    assert _shares(H) == pytest.approx([1, 0, 0], abs=1e-12)
    for v, x in H.nodes(data="hodge_potential"):
        assert x == pytest.approx(s[v] - mean)
    assert all(d["hodge_keep"] for *_, d in H.edges(data=True))


def test_directed_cycles():
    for n in (3, 4, 7):
        G = nx.cycle_graph(n, create_using=nx.DiGraph)
        nx.set_edge_attributes(G, 2.0, "weight")
        H = nb.hodge_decomposition(G)
        expected = [0, 1, 0] if n == 3 else [0, 0, 1]  # a triangle is filled in
        assert _shares(H) == pytest.approx(expected, abs=1e-12)
        assert not any(d["hodge_keep"] for *_, d in H.edges(data=True))
        for part in ("cyclic", "curl" if n == 3 else "harmonic"):
            H = nb.hodge_decomposition(G, part=part)
            assert all(d["hodge_keep"] for *_, d in H.edges(data=True))
            assert [d["hodge_share"] for *_, d in H.edges(data=True)] == pytest.approx(
                [1] * n
            )


# ---------------------------------------------------------------------------
# The harmonic space
# ---------------------------------------------------------------------------


def _unfilled_cycles(U):
    """Independent cycles minus independent triangles, in exact arithmetic.

    The rank of the triangle boundaries is taken modulo a large prime.
    """
    prime = 2**31 - 1
    edges = {frozenset(e): i for i, e in enumerate(U.edges)}
    order = {v: i for i, v in enumerate(U)}
    pivots = {}
    for clique in nx.enumerate_all_cliques(U):
        if len(clique) != 3:
            continue
        i, j, k = sorted(clique, key=order.get)
        row = {
            edges[frozenset((i, j))]: 1,
            edges[frozenset((j, k))]: 1,
            edges[frozenset((i, k))]: prime - 1,
        }
        while row:
            lead = min(row)
            if lead not in pivots:
                inverse = pow(row[lead], -1, prime)
                pivots[lead] = {e: x * inverse % prime for e, x in row.items()}
                break
            factor = row[lead]
            for e, x in pivots[lead].items():
                row[e] = (row.get(e, 0) - factor * x) % prime
                if not row[e]:
                    del row[e]
    cycles = len(edges) - len(U) + nx.number_connected_components(U)
    return cycles - len(pivots)


def _harmonic_dimension(U):
    """Trace of the harmonic projection: decompose each edge's unit flow."""
    trace = 0.0
    for edge in U.edges:
        G = nx.DiGraph()
        G.add_nodes_from(U)
        for u, v in U.edges:  # balanced pairs, except one
            G.add_edge(u, v, weight=2.0 if (u, v) == edge else 1.0)
            G.add_edge(v, u, weight=1.0)
        trace += nb.hodge_decomposition(G).edges[edge]["hodge_harmonic"]
    return trace


def _torus(k):
    """Triangulated k x k torus; for k >= 4 its only triangles are its faces."""
    U = nx.Graph()
    for i in range(k):
        for j in range(k):
            for a, b in ((1, 0), (0, 1), (1, 1)):
                U.add_edge((i, j), ((i + a) % k, (j + b) % k))
    return U


def test_harmonic_dimension_counts_unfilled_cycles():
    known = {
        "cycle": (nx.cycle_graph(6), 1),
        "grid": (nx.grid_2d_graph(3, 4), 6),  # its six squares
        "wheel": (nx.wheel_graph(7), 0),
        "octahedron": (nx.octahedral_graph(), 0),  # a sphere
        "torus": (_torus(4), 2),
        "two cycles": (nx.disjoint_union(nx.cycle_graph(4), nx.cycle_graph(5)), 2),
        "bipartite": (nx.complete_bipartite_graph(3, 4), 6),  # 2 x 3
        "tree": (nx.path_graph(5), 0),
        "complete": (nx.complete_graph(6), 0),
    }
    for name, (U, expected) in known.items():
        assert _unfilled_cycles(U) == expected, name
        assert _harmonic_dimension(U) == pytest.approx(expected, abs=1e-9), name
    for seed in range(4):
        U = nx.gnm_random_graph(16, 24 + 8 * seed, seed=seed)
        count = _unfilled_cycles(U)
        assert _harmonic_dimension(U) == pytest.approx(count, abs=1e-9), seed


def test_random_directions():
    # Equal net flows in random directions: the expected gradient share is
    # (n - c) / m and the expected harmonic share is dim / m.
    U = nx.gnm_random_graph(30, 60, seed=3)
    m, c = U.number_of_edges(), nx.number_connected_components(U)
    rng = np.random.default_rng(0)
    draws = []
    for _ in range(400):
        G = nx.DiGraph()
        G.add_nodes_from(U)
        G.add_weighted_edges_from(
            (u, v, 1) if rng.random() < 0.5 else (v, u, 1) for u, v in U.edges
        )
        draws.append(_shares(nb.hodge_decomposition(G)))
    mean = np.mean(draws, axis=0)
    error = np.std(draws, axis=0) / math.sqrt(len(draws))
    assert abs(mean[0] - (len(U) - c) / m) < 4 * error[0]
    assert abs(mean[2] - _unfilled_cycles(U) / m) < 4 * error[2]


# ---------------------------------------------------------------------------
# The backbone
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("flow", ["net", "mean"])
def test_backbone_is_acyclic_and_complements_the_cyclic_one(flow):
    for name, U in _shapes().items():
        G = _random_flow(U, seed=8)
        H = nb.hodge_decomposition(G, flow=flow)
        C = nb.hodge_decomposition(G, flow=flow, part="cyclic")
        assert nx.is_directed_acyclic_graph(nb.boolean_filter(H, "hodge_keep")), name
        loose = nb.threshold_filter(H, "hodge_share", 0.01, mode="above")
        assert nx.is_directed_acyclic_graph(loose), name
        for u, v, d in H.edges(data=True):
            back = G.get_edge_data(v, u, {"weight": 0})["weight"]
            carries = d["weight"] > back
            assert (d["hodge_keep"] + C[u][v]["hodge_keep"]) == carries
            if carries:
                assert d["hodge_share"] == pytest.approx(
                    d["hodge_gradient"] / d["hodge_flow"]
                )
                larger = abs(d["hodge_gradient"]) > abs(
                    d["hodge_curl"] + d["hodge_harmonic"]
                )
                assert d["hodge_keep"] == larger
            else:
                assert d["hodge_share"] == 0.0


def test_finds_a_hierarchy_that_degrees_miss():
    # Edges link nearby ranks only, one in five reversed (see the Notes).
    kept_forward = kept = 0
    for seed in range(3):
        rng = np.random.default_rng(seed)
        G = nx.DiGraph()
        while G.number_of_edges() < 450:
            u, v = sorted(int(x) for x in rng.integers(150, size=2))
            if u == v or v - u > 15 or G.has_edge(u, v) or G.has_edge(v, u):
                continue
            if G.number_of_edges() % 5 == 0:
                u, v = v, u
            G.add_edge(u, v, weight=float(rng.lognormal(0, 0.5)))
        backbone = nb.boolean_filter(nb.hodge_decomposition(G), "hodge_keep")
        kept += backbone.number_of_edges()
        kept_forward += sum(u < v for u, v in backbone.edges)
    assert kept_forward / kept > 0.9  # 0.8 of all edges
    assert kept > 0.4 * 3 * 450


def test_reciprocal_ties_count_by_their_net_flow():
    G = nx.DiGraph()
    G.add_weighted_edges_from([(0, 1, 9), (1, 0, 9), (1, 2, 5), (2, 1, 3)])
    H = nb.hodge_decomposition(G)
    for e in ((0, 1), (1, 0)):
        assert [H.edges[e][a] for a in PARTS] == pytest.approx([0, 0, 0], abs=1e-12)
    assert not H[0][1]["hodge_keep"] and not H[1][0]["hodge_keep"]
    # A balanced pair still says "equal": 0 and 1 share a potential.
    s = nx.get_node_attributes(H, "hodge_potential")
    assert s[0] == pytest.approx(s[1]) and s[2] == pytest.approx(s[1] + 2)
    assert H[1][2]["hodge_flow"] == 2 and H[2][1]["hodge_flow"] == -2
    assert H[1][2]["hodge_keep"] and not H[2][1]["hodge_keep"]
    assert nb.hodge_decomposition(G, flow="mean")[1][2]["hodge_flow"] == 0.25

    # 0.1 + 0.2 and 0.3 differ by round-off only.
    G = nx.DiGraph()
    G.add_weighted_edges_from([(0, 1, 0.1 + 0.2), (1, 0, 0.3)])
    H = nb.hodge_decomposition(G)
    assert H[0][1]["hodge_flow"] == 0 and not H[0][1]["hodge_keep"]


def test_share_of_exactly_one_half_is_kept_by_neither():
    # Two units around a square of which two edges carry none: 1/2 each.
    G = nx.DiGraph()
    G.add_weighted_edges_from([(0, 1, 1), (1, 2, 1), (2, 3, 1), (3, 2, 1)])
    G.add_weighted_edges_from([(3, 0, 1), (0, 3, 1)])
    for part in ("gradient", "cyclic", "harmonic"):
        H = nb.hodge_decomposition(G, part=part)
        assert H[0][1]["hodge_share"] == pytest.approx(0.5)
        assert not any(d["hodge_keep"] for *_, d in H.edges(data=True)), part


def test_self_loops_and_pairs_without_flow_are_ignored():
    G = nx.DiGraph()
    G.add_weighted_edges_from([(0, 1, 1), (1, 2, 1), (2, 0, 1)])
    expected = nb.hodge_decomposition(G)
    G.add_weighted_edges_from([(0, 0, 7), (3, 3, 2), (0, 4, 0), (4, 0, 0)])
    for flow in ("net", "mean"):
        H = nb.hodge_decomposition(G, flow=flow, part="cyclic")
        assert _shares(H) == pytest.approx(_shares(expected), abs=1e-12)
        for e in ((0, 0), (3, 3), (0, 4), (4, 0)):
            assert all(H.edges[e][a] == 0 for a in ("hodge_flow", "hodge_share"))
            assert not H.edges[e]["hodge_keep"]
        assert H.nodes[3]["hodge_potential"] == H.nodes[4]["hodge_potential"] == 0
    only = nx.DiGraph([(0, 0)])
    nx.set_edge_attributes(only, 1, "weight")
    assert _shares(nb.hodge_decomposition(only)) == [0, 0, 0]


def test_scale():
    G = _random_flow(nx.gnm_random_graph(12, 30, seed=1), seed=1)
    base = nb.hodge_decomposition(G)
    for factor in (1e-200, 1e200):
        H = nb.hodge_decomposition(nb.transform_weights(G, lambda w: w * factor))  # noqa: B023
        for u, v, d in H.edges(data=True):
            assert d["hodge_share"] == pytest.approx(base[u][v]["hodge_share"])
            assert d["hodge_curl"] / factor == pytest.approx(
                base[u][v]["hodge_curl"], abs=1e-12
            )


def test_small_numpy_weights_do_not_wrap_around(request):
    if request.config.nx_test_backend:
        pytest.skip("the backend test harness rejects NumPy scalar attributes")
    # In uint8, 100 - 200 is 156.
    G = nx.DiGraph()
    G.add_edge(0, 1, weight=np.uint8(100))
    G.add_edge(1, 0, weight=np.uint8(200))
    H = nb.hodge_decomposition(G)
    assert H[0][1]["hodge_flow"] == -100
    assert type(H[0][1]["hodge_flow"]) is float
    assert type(H.nodes[0]["hodge_potential"]) is float


def test_wide_weight_range():
    # Weights over about eight orders of magnitude, on a graph with triangles.
    U = nx.gnm_random_graph(40, 160, seed=2)
    rng = np.random.default_rng(3)
    G = nx.DiGraph()
    G.add_weighted_edges_from(
        (u, v, float(10 ** rng.uniform(-4, 4))) for u, v in U.edges
    )
    H = nb.hodge_decomposition(G, flow="mean")
    # Divergence-free and curl-free, in the weighted inner product.
    for v in G:
        div = sum(
            sign * d["weight"] * (d["hodge_curl"] + d["hodge_harmonic"])
            for sign, edges in ((1, H.out_edges), (-1, H.in_edges))
            for *_, d in edges(v, data=True)
        )
        assert div == pytest.approx(0, abs=1e-9 * 1e4)
    for a, b, c in (q for q in nx.enumerate_all_cliques(U) if len(q) == 3):
        turn = sum(
            H[u][v]["hodge_harmonic"]
            if H.has_edge(u, v)
            else -H[v][u]["hodge_harmonic"]
            for u, v in ((a, b), (b, c), (c, a))
        )
        assert turn == pytest.approx(0, abs=1e-6)


def test_invalid_input(monkeypatch):
    G = nx.DiGraph()
    G.add_weighted_edges_from([(0, 1, 1), (1, 2, 1), (0, 2, 1)])
    with pytest.raises(ValueError, match="flow must be"):
        nb.hodge_decomposition(G, flow="gross")
    with pytest.raises(ValueError, match="part must be"):
        nb.hodge_decomposition(G, part="hierarchy")
    with pytest.raises(nx.NetworkXNotImplemented):
        nb.hodge_decomposition(G.to_undirected())
    # A solver that gives up must not pass unnoticed.
    import scipy.sparse.linalg

    monkeypatch.setattr(
        scipy.sparse.linalg, "lsmr", lambda A, b, **kw: (np.zeros(A.shape[1]), 7)
    )
    with pytest.raises(nx.NetworkXError, match="did not converge"):
        nb.hodge_decomposition(G)


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_weights_too_far_apart_get_a_clear_error():
    G = nx.DiGraph(nx.karate_club_graph())
    weights = [1e300, 1.0, 1e-30]
    for k, (*_, data) in enumerate(G.edges(data=True)):
        data["weight"] = weights[k % 3]
    with pytest.raises(nx.NetworkXError, match="too far apart"):
        nb.hodge_decomposition(G, flow="mean")  # the shares were NaN
