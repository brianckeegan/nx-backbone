"""Known-answer tests for ``hypergeometric_filter`` (Casiraghi et al., 2017).

The oracles are independent of the implementation: an urn of stub pairs
written out ball by ball and enumerated, Wallenius' biased urn stepped one
draw at a time in exact arithmetic, and tails in integer arithmetic.
"""

import itertools
import math
import random
from collections import Counter
from fractions import Fraction

import networkx as nx
import pytest

import nx_backbone as nb
from nx_backbone import statistical

ATTR = "hypergeometric_pvalue"


def _weighted(cls, edges):
    G = cls()
    G.add_weighted_edges_from(edges)
    return G


def _pvalues(G, **kw):
    H = nb.hypergeometric_filter(G, **kw)
    return {(u, v): d[ATTR] for u, v, d in H.edges(data=True)}


def _urn_pvalues(G, group):
    """p-values by listing every ball of the urn and every possible sample.

    A ball joins one stub to another (undirected: in either order), and a
    sample is a set of as many balls as there are unit edges.  Only samples
    with the observed total in every block count.
    """
    directed = G.is_directed()
    tails, heads = [], []
    for u, v, w in G.edges(data="weight"):
        tails += [u] * w
        heads += [v] * w
    m = len(tails)
    if not directed:
        tails = heads = tails + heads

    def pair(u, v):
        return (u, v) if directed else tuple(sorted((u, v)))

    def block(p):
        return pair(group[p[0]], group[p[1]])

    balls = [pair(u, v) for u in tails for v in heads]
    observed = {pair(u, v): w for u, v, w in G.edges(data="weight")}
    totals = Counter()
    for p, w in observed.items():
        totals[block(p)] += w
    hits, n_samples = Counter(), 0
    for sample in itertools.combinations(balls, m):
        if Counter(map(block, sample)) == totals:
            n_samples += 1
            drawn = Counter(sample)
            hits.update(p for p, w in observed.items() if drawn[p] >= w)
    return {p: hits[p] / n_samples for p in observed}


def test_matches_enumerated_urn():
    group = {"a": 0, "b": 0, "c": 1, "d": 1, "e": 1}
    cases = [
        (nx.Graph, [("a", "b", 1), ("a", "c", 2)]),
        (nx.Graph, [("a", "a", 1), ("a", "b", 2)]),
        (nx.Graph, [("a", "b", 1), ("b", "b", 1), ("b", "c", 1)]),
        (nx.DiGraph, [("a", "b", 2), ("b", "a", 1), ("b", "c", 1), ("d", "c", 1)]),
        (nx.DiGraph, [("a", "b", 1), ("a", "a", 2), ("c", "e", 1), ("a", "e", 1)]),
    ]
    for cls, edges in cases:
        G = _weighted(cls, edges)
        for groups in (dict.fromkeys(group, 0), group):
            expected = _urn_pvalues(G, groups)
            got = _pvalues(G, groups=groups, self_loops=True)
            assert got == pytest.approx(expected, rel=1e-12), (edges, groups)


def _expected_without_self_pairs(A, group, steps=3000):
    """Dense iterative proportional fitting with a zero diagonal."""
    np = pytest.importorskip("numpy")
    Z = np.eye(max(group) + 1)[group]
    M = 1.0 - np.eye(len(A))
    for _ in range(steps):
        for axis in (1, 0):
            fit = M.sum(axis=axis, keepdims=True)
            M = M * A.sum(axis=axis, keepdims=True) / np.where(fit > 0, fit, 1)
        blocks = Z.T @ M @ Z
        M = M * (Z @ (Z.T @ A @ Z / np.where(blocks > 0, blocks, 1)) @ Z.T)
    return M


@pytest.mark.parametrize("cls", [nx.Graph, nx.DiGraph])
def test_without_self_pairs_matches_a_dense_fit(cls):
    np = pytest.importorskip("numpy")
    rng = np.random.default_rng(5)
    n, group = 9, [0, 0, 0, 0, 1, 1, 1, 2, 2]
    A = rng.integers(0, 4, (n, n)) * (1 - np.eye(n, dtype=int))
    if cls is nx.Graph:
        A = np.triu(A) + np.triu(A).T
    G = _weighted(
        cls, [(u, v, int(A[u, v])) for u, v in zip(*np.nonzero(A), strict=True)]
    )
    G = nx.relabel_nodes(G, {np.int64(v): v for v in range(n)})
    for groups in ([0] * n, group):
        M = _expected_without_self_pairs(A, groups)
        np.testing.assert_allclose(M.sum(axis=1), A.sum(axis=1), rtol=1e-9)
        got = _pvalues(G, groups=dict(enumerate(groups)))
        s_out, s_in = A.sum(axis=1), A.sum(axis=0)
        for (u, v), p in got.items():
            pairs = [
                (i, j)
                for i, j in itertools.permutations(range(n), 2)
                if (groups[i], groups[j]) == (groups[u], groups[v])
                or (
                    cls is nx.Graph and (groups[j], groups[i]) == (groups[u], groups[v])
                )
            ]
            # Balls, marked balls, draws and mean; an undirected pair is
            # listed in both orders and its weight counted twice.
            N = sum(int(s_out[i] * s_in[j]) for i, j in pairs)
            draws = sum(int(A[i, j]) for i, j in pairs)
            K = int(s_out[u] * s_in[v])
            if cls is nx.Graph:
                draws, K = draws // 2, 2 * K
            if K == N:
                assert p == 1.0  # the only pair of its block
                continue
            mean = M[u, v]
            odds = mean * (N - K - draws + mean) / ((K - mean) * (draws - mean))
            terms = [
                math.comb(K, j) * math.comb(N - K, draws - j) * odds**j
                for j in range(min(K, draws) + 1)
            ]
            expected = sum(terms[G[u][v]["weight"] :]) / sum(terms)
            assert p == pytest.approx(expected, rel=1e-5), (u, v, groups)


def test_block_totals_make_the_odds_cancel():
    # Wallenius' urn, one draw at a time: given the number of balls drawn from
    # a block, the count of each pair in it is hypergeometric for any odds.
    sizes, odds, draws = (4, 8, 9), (Fraction(5), Fraction(5), Fraction(1, 3)), 6
    states = {(0, 0, 0): Fraction(1)}
    for _ in range(draws):
        new = Counter()
        for x, prob in states.items():
            share = [o * (n - k) for o, n, k in zip(odds, sizes, x, strict=True)]
            for i, s in enumerate(share):
                y = tuple(k + (i == j) for j, k in enumerate(x))
                new[y] += prob * s / sum(share)
        states = new
    for total in range(1, draws + 1):
        given = {x[0]: p for x, p in states.items() if x[0] + x[1] == total and p}
        for k, p in given.items():
            exact = Fraction(math.comb(4, k) * math.comb(8, total - k), math.comb(12, total))  # fmt: skip
            assert p / sum(given.values()) == exact


def _exact_tails(k, N, K, n):
    counts = [math.comb(K, j) * math.comb(N - K, n - j) for j in range(min(K, n) + 1)]
    total = math.comb(N, n)
    return Fraction(sum(counts[k:]), total), Fraction(sum(counts[: k + 1]), total)


def test_tails_match_integer_arithmetic():
    rng = random.Random(1)
    for _ in range(300):
        n = rng.choice([1, 5, 20, 100])
        N = rng.choice([4 * n * n + 1, n * n + 1, 3 * n])
        K = rng.randint(1, N)
        k = rng.randint(max(0, n - (N - K)), min(K, n))
        got = statistical._hypergeometric_tails(k, N, K, n)
        exact = tuple(map(float, _exact_tails(k, N, K, n)))
        assert got == pytest.approx(exact, rel=1e-11, abs=0), (k, N, K, n)


def test_large_counts_use_an_accurate_approximation(monkeypatch):
    # Wise's approximation against the full sum, with and without odds.
    pytest.importorskip("scipy")
    rng = random.Random(3)
    pairs = list(itertools.combinations(range(6), 2))
    for cls in (nx.Graph, nx.DiGraph):
        G = _weighted(cls, [(u, v, 20_000 + rng.randint(-800, 800)) for u, v in pairs])
        for kw in ({}, {"signed": True}, {"self_loops": True}):
            with monkeypatch.context() as m:
                m.setattr(statistical, "_HYPERGEOMETRIC_MAX_SUM", math.inf)
                exact = _pvalues(G, **kw)
            assert _pvalues(G, **kw) == pytest.approx(exact, rel=1e-5, abs=1e-200)
            if not kw:
                assert min(exact.values()) < 0.01 < 0.5 < max(exact.values())


def test_integer_weights_beyond_float_range():
    big = 10**160
    G = _weighted(
        nx.Graph, [("a", "b", big), ("c", "d", big), ("a", "c", 1), ("e", "f", 1)]
    )
    for self_loops in (True, False):
        p = _pvalues(G, self_loops=self_loops)
        assert p["a", "b"] == p["c", "d"] == 0.0
        assert p["a", "c"] == 1.0
        assert 0 < p["e", "f"] < 1e-150


def test_close_to_mlf_with_the_same_urn():
    # The numbers quoted in the docstring.
    pytest.importorskip("scipy")
    kept = {}
    for name, G in [
        ("les_miserables", nx.les_miserables_graph()),
        ("karate", nx.karate_club_graph()),
    ]:
        H = nb.marginal_likelihood_filter(G)
        ml = {(u, v): p for u, v, p in H.edges(data="ml_pvalue")}
        same = _pvalues(G, self_loops=True)
        assert max(abs(same[e] - ml[e]) for e in ml) < 2e-4
        assert {e for e in ml if ml[e] < 0.05} == {e for e in ml if same[e] < 0.05}
        default = _pvalues(G)
        kept[name] = [sum(x < 0.05 for x in p.values()) for p in (ml, default)]
    assert kept == {"les_miserables": [126, 122], "karate": [39, 38]}


def test_groups_explain_within_group_weight():
    # Two groups of six that meet ten times as often inside: the strengths
    # alone call every inside pair strong, the groups only the planted one.
    G = nx.Graph()
    for u, v in itertools.combinations(range(12), 2):
        G.add_edge(u, v, weight=30 if u // 6 == v // 6 else 3)
    G[0][1]["weight"] = 60
    G[2][9]["weight"] = 15
    nx.set_node_attributes(G, {v: v // 6 for v in G}, "side")
    alone = {e for e, p in _pvalues(G).items() if p < 0.01}
    given = {e for e, p in _pvalues(G, groups="side").items() if p < 0.01}
    assert len(alone) == 30
    assert all(u // 6 == v // 6 for u, v in alone)
    assert given == {(0, 1), (2, 9)}


def test_groups_as_attribute_or_mapping():
    G = nx.karate_club_graph()
    club = nx.get_node_attributes(G, "club")
    expected = _pvalues(G, groups="club")
    assert expected != _pvalues(G)
    # Labels only have to be hashable, in any mix of types.
    labels = {"Mr. Hi": ("x", 1), "Officer": 7}
    got = _pvalues(G, groups={v: labels[c] for v, c in club.items()})
    assert got == pytest.approx(expected, rel=1e-9)
    # Node order and names do not matter.
    names = {v: (v, str(v), (v,))[v % 3] for v in G}
    R = nx.Graph()
    R.add_nodes_from((names[v], d) for v, d in reversed(list(G.nodes(data=True))))
    R.add_edges_from((names[v], names[u], d) for u, v, d in G.edges(data=True))
    got = {frozenset(e): p for e, p in _pvalues(R, groups="club").items()}
    renamed = {frozenset(map(names.get, e)): p for e, p in expected.items()}
    assert got == pytest.approx(renamed, rel=1e-9)


def test_directed_blocks_have_a_direction():
    # x -> y and y -> x are different blocks, each with its own total.
    edges = [("a", "c", 9), ("a", "d", 1), ("b", "c", 1), ("b", "d", 9), ("c", "a", 2), ("d", "b", 2)]  # fmt: skip
    G = _weighted(nx.DiGraph, edges)
    group = {"a": "x", "b": "x", "c": "y", "d": "y"}
    p = _pvalues(G, groups=group)
    # x -> y: 20 draws from an urn of 20 * 20 balls, 10 * 10 for each pair.
    assert p["a", "c"] == pytest.approx(float(_exact_tails(9, 400, 100, 20)[0]))
    assert p["c", "a"] == pytest.approx(float(_exact_tails(2, 16, 4, 4)[0]))


def test_single_pair_block_is_fully_explained():
    G = _weighted(nx.Graph, [("a", "b", 50), ("c", "d", 1), ("a", "c", 1)])
    group = {"a": 0, "b": 0, "c": 1, "d": 1}
    p = _pvalues(G, groups=group)
    assert p["a", "b"] == p["c", "d"] == 1.0


def test_self_loops():
    G = _weighted(nx.Graph, [("a", "b", 3), ("b", "c", 2), ("a", "c", 1)])
    L = G.copy()
    L.add_edge("a", "a", weight=4)
    # By default a graph with a self-loop has self-pairs in its urn: 10 units,
    # strength of a = 12, so 144 of 400 balls are a-a.
    p = _pvalues(L)
    assert p == _pvalues(L, self_loops=True)
    assert p["a", "a"] == pytest.approx(float(_exact_tails(4, 400, 144, 10)[0]))
    # self_loops=False ignores the loop.
    p = _pvalues(L, self_loops=False)
    assert p.pop(("a", "a")) == 1.0
    assert p == _pvalues(G)


def test_star_is_fully_explained_or_raises():
    # Without self-pairs, a hub's strength fixes the weight of every spoke.
    star = [("hub", i, 10 * (i + 1)) for i in range(5)]
    p = _pvalues(_weighted(nx.Graph, star))
    assert all(0.5 < x < 0.6 for x in p.values())
    G = _weighted(nx.Graph, [(u, v, w * 10**8) for u, v, w in star])
    with pytest.raises(nx.ExceededMaxIterations, match="one node in common"):
        nb.hypergeometric_filter(G)


def test_signed_and_missing_pairs():
    G = _weighted(nx.Graph, [("a", "b", 20), ("c", "d", 20), ("a", "c", 1)])
    G.add_node("e")
    kw = {"signed": True, "missing_as_zero": True, "self_loops": True}
    H = nb.hypergeometric_filter(G, **kw)
    assert H.number_of_edges() == 10
    # Strengths 21, 20, 21, 20: a-d expects 2 * 21 * 20 / 82**2 of 41 units.
    low = _exact_tails(0, 82**2, 2 * 21 * 20, 41)[1]
    assert H["a"]["d"][ATTR] == pytest.approx(float(2 * low))
    assert (H["a"]["d"]["weight"], H["a"]["d"]["sign"]) == (0, -1)
    high = _exact_tails(20, 82**2, 2 * 21 * 20, 41)[0]
    assert H["a"]["b"][ATTR] == pytest.approx(float(2 * high))
    assert H["a"]["b"]["sign"] == 1
    assert (H["a"]["e"][ATTR], H["a"]["e"]["sign"]) == (1.0, -1)
    # Equal tails are signed -1: one of two draws from an evenly split urn.
    D = _weighted(nx.DiGraph, [("a", "x", 1), ("a", "y", 1)])
    H = nb.hypergeometric_filter(D, signed=True)
    assert [d["sign"] for *_, d in H.edges(data=True)] == [-1, -1]


def test_invalid_groups():
    G = nx.karate_club_graph()
    with pytest.raises(nx.NetworkXError, match="Node 0 has no 'team' attribute"):
        nb.hypergeometric_filter(G, groups="team")
    with pytest.raises(ValueError, match="no entry for node 1"):
        nb.hypergeometric_filter(G, groups={0: "x"})
    with pytest.raises(TypeError, match="groups must be"):
        nb.hypergeometric_filter(G, groups=[{0, 1}, {2, 3}])


def test_description_names_the_groups():
    text = nb.describe_backbone("hypergeometric_filter", alpha=0.05, groups="club")
    assert "within and between the node groups given by the attribute 'club'" in text
    assert "Other parameters" not in text
    text = nb.describe_backbone("hypergeometric_filter", groups={0: "x", 1: "y"})
    assert "within and between known node groups" in text
    plain = nb.describe_backbone("hypergeometric_filter")
    assert nb.describe_backbone("hypergeometric_filter", groups=None) == plain
    assert "conditioned" not in plain
