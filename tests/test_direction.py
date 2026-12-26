"""Known-answer tests for ``direction_filter``.

The oracles are independent of the implementation: the Bradley-Terry model is
fitted with the iteration of Newman (2023), Eq. (12), one strongly connected
component at a time, and the binomial tails are summed in integer arithmetic.
"""

import math
import warnings

import networkx as nx
import pytest

import nx_backbone as nb

np = pytest.importorskip("numpy")
pytest.importorskip("scipy")


def _network(rng, n, m, spread=1.0, mean=10, tilt=()):
    """Random pairs with geometric totals, split by the nodes' roles.

    The log-odds of the pairs numbered in *tilt* are shifted by log 5 toward
    their first node.  Returns the graph and the list of pairs.
    """
    role = rng.normal(0, spread, n)
    G = nx.DiGraph()
    G.add_nodes_from(range(n))
    seed = int(rng.integers(2**31))
    pairs = list(nx.gnm_random_graph(n, m, seed=seed).edges)
    tilt = set(tilt)
    for k, (i, j) in enumerate(pairs):
        total = int(rng.geometric(1 / mean))
        odds = role[i] - role[j] + (math.log(5) if k in tilt else 0)
        w = int(rng.binomial(total, 1 / (1 + math.exp(-odds))))
        if w:
            G.add_edge(i, j, weight=w)
        if total - w:
            G.add_edge(j, i, weight=total - w)
    return G, pairs


def _attribute(H, name):
    return {(u, v): x for u, v, x in H.edges(data=name)}


def _newman_strengths(G):
    """Newman (2023), Eq. (12), on the strongly connected graph *G*."""
    r = dict.fromkeys(G, 1.0)
    for _ in range(100_000):
        change = 0.0
        for i in G:
            won = sum(w * r[j] / (r[i] + r[j]) for _, j, w in G.out_edges(i, "weight"))
            lost = sum(w / (r[i] + r[j]) for j, _, w in G.in_edges(i, "weight"))
            change = max(change, abs(math.log(won / lost / r[i])))
            r[i] = won / lost
        if change < 1e-12:
            return r
    raise AssertionError("the oracle did not converge")


def _tail(k, n, q):
    return math.fsum(
        math.comb(n, x) * q**x * (1 - q) ** (n - x) for x in range(k, n + 1)
    )


def test_matches_newmans_iteration_and_exact_tails():
    rng = np.random.default_rng(1)
    between = within = 0
    # 12 nodes, from sparse graphs with one-way ties to all 66 pairs.
    for m, mean in ((14, 2), (20, 2), (20, 10), (40, 10), (66, 10)):
        G, _ = _network(rng, 12, m, mean=mean)
        r, component = {}, {}
        for c, nodes in enumerate(nx.strongly_connected_components(G)):
            component |= dict.fromkeys(nodes, c)
            if len(nodes) > 1:
                r |= _newman_strengths(G.subgraph(nodes))
        H = nb.direction_filter(G)
        for i, j, d in H.edges(data=True):
            w = d["weight"]
            total = w + G.get_edge_data(j, i, {"weight": 0})["weight"]
            if component[i] == component[j]:
                q = r[i] / (r[i] + r[j])
                expected = _tail(w, total, q)
                within += 1
            else:
                assert not G.has_edge(j, i)
                q = expected = 1.0
                between += 1
            assert d["direction_pvalue"] == pytest.approx(expected, rel=1e-7)
            assert d["direction_expected"] == pytest.approx(total * q, rel=1e-7)
    assert between >= 10 and within >= 100  # both kinds occur


def test_expected_strengths_equal_the_observed_ones():
    rng = np.random.default_rng(2)
    for spread, mean in ((1, 5), (3, 5), (3, 10**9)):
        G, _ = _network(rng, 300, 900, spread, mean)
        H = nb.direction_filter(G)
        expected = dict.fromkeys(G, 0.0)
        for i, j, d in H.edges(data=True):
            expected[i] += d["direction_expected"]
            if not G.has_edge(j, i):  # the absent reverse edge's expected weight
                expected[j] += d["weight"] - d["direction_expected"]
        for v, s in G.out_degree(weight="weight"):
            assert expected[v] == pytest.approx(s, rel=1e-8), (spread, mean)


def test_roles_explain_a_quasi_symmetric_network():
    # w_ij = r_i s_ij with s symmetric fits exactly, however uneven s is.
    rng = np.random.default_rng(3)
    r = rng.integers(1, 6, 15)
    G = nx.DiGraph()
    for i, j in nx.gnm_random_graph(15, 50, seed=1).edges:
        s = int(rng.integers(1, 1000))
        G.add_edge(i, j, weight=int(r[i]) * s)
        G.add_edge(j, i, weight=int(r[j]) * s)
    H = nb.direction_filter(G)
    for *_, d in H.edges(data=True):
        assert d["direction_expected"] == pytest.approx(d["weight"], rel=1e-8)
        assert d["direction_pvalue"] > 0.5  # X >= its mean


def test_edges_off_directed_cycles_are_untestable():
    G = nx.DiGraph()
    G.add_weighted_edges_from([("a", "b", 100), ("b", "a", 1)])  # a cycle
    G.add_weighted_edges_from([("b", "c", 500), ("c", "d", 1), ("b", "d", 7)])
    H = nb.direction_filter(G)
    for u, v in (("b", "c"), ("c", "d"), ("b", "d")):
        assert H[u][v]["direction_pvalue"] == 1.0
        assert H[u][v]["direction_expected"] == G[u][v]["weight"]
    # The fit reproduces a pair that is a component of its own.
    assert H["a"]["b"]["direction_expected"] == pytest.approx(100)


def test_self_loops_units_and_rounding():
    rng = np.random.default_rng(4)
    G, _ = _network(rng, 15, 60)
    base = nb.direction_filter(G)
    L = G.copy()
    L.add_edge(0, 0, weight=1000)
    looped = nb.direction_filter(L)
    assert looped[0][0]["direction_pvalue"] == 1.0
    assert looped[0][0]["direction_expected"] == 1000
    looped.remove_edge(0, 0)
    assert _attribute(looped, "direction_pvalue") == _attribute(
        base, "direction_pvalue"
    )
    # unit= recovers integer counts, and expected weights keep the unit.
    scaled = nb.transform_weights(G, lambda w: 0.1 * w)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        H = nb.direction_filter(scaled, unit=0.1)
    assert _attribute(H, "direction_pvalue") == _attribute(base, "direction_pvalue")
    expected = {e: 0.1 * x for e, x in _attribute(base, "direction_expected").items()}
    assert _attribute(H, "direction_expected") == pytest.approx(expected)
    # A count that rounds to 0 is not tested and leaves the rest unchanged.
    pair = next((u, v) for u in G for v in G if u != v and not G.has_edge(u, v))
    tiny = G.copy()
    tiny.add_edge(*pair, weight=0.4)
    with pytest.warns(UserWarning, match="1 of .* below 0.5 becomes 0"):
        H = nb.direction_filter(tiny)
    assert H.edges[pair]["direction_pvalue"] == 1.0
    H.remove_edge(*pair)
    assert _attribute(H, "direction_pvalue") == _attribute(base, "direction_pvalue")
    only_tiny = nx.DiGraph()
    only_tiny.add_edge(0, 1, weight=0.4)
    with pytest.warns(UserWarning, match="below 0.5"):
        H = nb.direction_filter(only_tiny)
    assert H[0][1]["direction_pvalue"] == 1.0
    assert H[0][1]["direction_expected"] == 0.0
    for unit in (0, -1.0, math.nan, True, "1"):
        with pytest.raises(ValueError, match="unit must be"):
            nb.direction_filter(G, unit=unit)


def test_small_numpy_weights_do_not_overflow(request):
    if request.config.nx_test_backend:
        pytest.skip("the backend test harness rejects NumPy scalar attributes")
    G = nx.DiGraph()
    G.add_weighted_edges_from(
        (u, v, 100 + 10 * u + v) for u in range(5) for v in range(5) if u != v
    )
    N = G.copy()
    for *_, d in N.edges(data=True):
        d["weight"] = np.uint8(d["weight"])
    assert _attribute(nb.direction_filter(N), "direction_pvalue") == _attribute(
        nb.direction_filter(G), "direction_pvalue"
    )


def test_finds_one_sided_ties_that_weight_filters_miss():
    rng = np.random.default_rng(5)
    kept = {"direction": [], "disparity": []}
    noise = []
    for _ in range(5):
        tilt = range(0, 480, 10)
        G, pairs = _network(rng, 120, 480, mean=40, tilt=tilt)
        tilted = [pairs[k] for k in tilt if G.has_edge(*pairs[k])]
        H = nb.direction_filter(nb.disparity_filter(G))
        for name, found in kept.items():
            found += [H.edges[e][f"{name}_pvalue"] <= 0.05 for e in tilted]
        either = {frozenset(pairs[k]) for k in tilt}
        noise += [
            d["direction_pvalue"] <= 0.05
            for u, v, d in H.edges(data=True)
            if frozenset((u, v)) not in either
        ]
    assert np.mean(noise) < 0.05
    assert np.mean(kept["direction"]) > 0.5 > 2 * np.mean(kept["disparity"])
