"""Tests of ``increase_filter``: known growth, hard cases, and simulated networks."""

from __future__ import annotations

import warnings
from itertools import combinations, permutations

import networkx as nx
import numpy as np
import pytest
from scipy.optimize import minimize
from scipy.stats import binom

import nx_backbone as nb

P = "increase_pvalue"


def _graph(C, directed=False):
    """The network with the counts of the matrix *C*, and all its nodes."""
    G = nx.DiGraph() if directed else nx.Graph()
    G.add_nodes_from(range(len(C)))
    pairs = permutations if directed else combinations
    G.add_weighted_edges_from(
        (u, v, int(C[u, v])) for u, v in pairs(range(len(C)), 2) if C[u, v]
    )
    return G


def _counts(rng, mean, growth=None, *, steps=3, directed=False, extra=None, burst=0):
    """Poisson counts around *mean*; the last step has the *growth* of the nodes.

    *extra* ``= (steps, weight)`` adds the weight to the pair (0, 1).  *burst* makes
    the counts vary more than Poisson counts.
    """
    out = []
    for t in range(steps):
        mu = mean.copy()
        if growth is not None and t == steps - 1:
            mu = mu * np.outer(growth, growth)
        if extra and t in extra[0]:
            mu[0, 1] += extra[1]
            mu[1, 0] += extra[1]
        if burst:
            mu = mu * rng.gamma(1 / burst, burst, mu.shape)
        C = rng.poisson(mu)
        if not directed:
            C = np.triu(C, 1) + np.triu(C, 1).T
        out.append(_graph(C, directed))
    return out


def _means(rng, n=30, mean=5):
    s = rng.lognormal(0, 0.6, n)
    mu = np.outer(s, s)
    np.fill_diagonal(mu, 0)
    return mu * mean / mu[mu > 0].mean()


def _share(graphs, near=()):
    """Share of edges with p < 0.05; only edges with one end in *near*, if given."""
    p = [
        d[P]
        for H in graphs
        for u, v, d in H.edges(data=True)
        if not near or (u in near) != (v in near)
    ]
    assert len(p) > 200
    return np.mean(np.array(p) < 0.05)


def _clubs():
    S = [nx.Graph() for _ in range(3)]
    for u, v in combinations("ABCDEFGH", 2):
        S[0].add_edge(u, v, weight=10)
        S[1].add_edge(u, v, weight=10)
        S[2].add_edge(u, v, weight=20 if u == "A" else 10)
    S[2].edges["C", "D"]["weight"] = 35
    return S


def test_pvalues_follow_the_fitted_model():
    """Fit the same likelihood with SciPy; no pair is unusual, so none is left out."""
    rng = np.random.default_rng(0)
    S = _counts(rng, _means(rng, 8, 20), np.linspace(0.7, 1.5, 8))
    H = nb.increase_filter(S)
    pairs = list(H.edges)
    k = np.array([S[2].edges[e]["weight"] if S[2].has_edge(*e) else 0 for e in pairs])
    K = np.array([H.edges[e]["weight"] for e in pairs])
    i, j = np.array(pairs).T
    centre = np.log((k.sum() + 0.5) / ((K - k).sum() + 0.5)) / 2

    def loss(a):
        x = a[i] + a[j]
        fit = (K * np.logaddexp(0, x) - k * x).sum()
        return fit + 0.025 * ((a - centre) ** 2).sum()

    a = minimize(loss, np.zeros(8), tol=1e-12).x
    q = 1 / (1 + np.exp(-(a[i] + a[j])))
    p = [H.edges[e][P] for e in pairs]
    assert min(p) > 0.005  # else a pair may have been left out
    assert p == pytest.approx(binom.sf(k - 1, K, q), abs=1e-4)
    expected = [H.edges[e]["increase_expected"] for e in pairs]
    assert expected == pytest.approx(K * q, abs=1e-2)
    assert [H.edges[e]["increase_weight"] for e in pairs] == k.tolist()


def test_growth_of_a_node_is_not_an_increase_of_its_edges():
    H = nb.increase_filter(_clubs())
    assert min(H.edges["A", v][P] for v in "BCDEFGH") > 0.3
    assert H.edges["C", "D"][P] < 1e-5
    B = nb.threshold_filter(H, P, 0.05, mtc="bh")
    assert set(map(frozenset, B.edges)) == {frozenset("CD")}
    assert H.edges["C", "D"]["increase_expected"] == pytest.approx(18.3, abs=0.1)


@pytest.mark.parametrize("change", ["nothing", "growth", "ends", "starts"])
def test_few_false_alarms_without_a_new_relationship(change):
    """Below 7.5%, the limit set in #490, also next to a heavy edge that changes."""
    rng = np.random.default_rng(1)
    graphs = []
    for _ in range(8):
        mu = _means(rng)
        extra = {"ends": ((0, 1), 0.1 * mu.sum()), "starts": ((2,), 0.1 * mu.sum())}
        growth = rng.lognormal(0, 0.4, len(mu)) if change == "growth" else None
        S = _counts(rng, mu, growth, extra=extra.get(change))
        graphs.append(nb.increase_filter(S))
    heavy = change in extra
    assert _share(graphs, near=(0, 1) if heavy else ()) < 0.075
    if change == "starts":
        assert all(H.edges[0, 1][P] < 1e-6 for H in graphs)
    if change == "ends":
        assert all(H.edges[0, 1][P] > 0.99 for H in graphs)
    assert all(H.graph["temporal"]["dispersion"] < 1.5 for H in graphs)


def test_sent_and_received_weight_grow_separately():
    rng = np.random.default_rng(2)
    mu = _means(rng, 20, 10)
    S = _counts(rng, mu, directed=True, steps=2)
    mu[0] *= 3  # node 0 sends more, but does not receive more
    mu[3, 4] += 60
    S += _counts(rng, mu, directed=True, steps=1)
    H = nb.increase_filter(S)
    assert H.is_directed()
    assert min(d[P] for *_, d in H.out_edges(0, data=True)) > 0.001
    assert H.edges[3, 4][P] < 1e-6 < H.edges[4, 3][P]
    out = [d["increase_expected"] / d["weight"] for *_, d in H.out_edges(0, data=True)]
    into = [d["increase_expected"] / d["weight"] for *_, d in H.in_edges(0, data=True)]
    assert np.mean(out) > 0.5 > 0.4 > np.mean(into)


def test_warns_if_counts_come_in_bursts():
    rng = np.random.default_rng(3)
    S = _counts(rng, _means(rng), burst=1)
    with pytest.warns(UserWarning, match="come in bursts") as caught:
        H = nb.increase_filter(S)
    assert caught[0].filename == __file__
    assert H.graph["temporal"]["dispersion"] > 2
    # Too few pairs to tell: no value and no warning.
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert nb.increase_filter(_clubs()).graph["temporal"]["dispersion"] is None


def test_step_and_baseline():
    S = dict(zip([1, 2, 5, 9], [*_clubs(), nx.Graph([("A", "B", {"weight": 7})])]))
    H = nb.increase_filter(S, at=5)
    want = nb.increase_filter(_clubs())
    assert H.edges["C", "D"][P] == want.edges["C", "D"][P]
    assert H.graph["temporal"]["times"] == [1, 2, 5]
    assert H.edges["C", "D"]["first"] == 1 and H.edges["C", "D"]["weight"] == 55
    H = nb.increase_filter(S, at=5, baseline=1)
    assert H.edges["C", "D"]["weight"] == 45
    assert H.graph["temporal"]["parameters"]["baseline"] == 1
    # The last step has one edge; the others are absent there.
    H = nb.increase_filter(S)
    assert H.edges["C", "D"][P] == 1 and H.edges["C", "D"]["increase_weight"] == 0
    assert H.edges["A", "B"]["increase_weight"] == 7


def test_three_forms_and_units_agree():
    S = _clubs()
    want = {frozenset(e): d for *e, d in nb.increase_filter(S).edges(data=True)}
    E = nx.MultiGraph()
    for t, G in enumerate(S):
        for u, v, d in G.edges(data=True):
            E.add_edges_from([(u, v, {"time": t})] * d["weight"])
    tens = [nx.Graph(G) for G in S]
    for G in tens:
        nx.set_edge_attributes(
            G, {e: w * 10 for e, w in nx.get_edge_attributes(G, "weight").items()}, "w"
        )
    for H, unit in (
        (nb.increase_filter(E), 1),
        (nb.increase_filter(E, freq=1), 1),
        (nb.increase_filter(nb.spans_from_snapshots(dict(enumerate(S)))), 1),
        (nb.increase_filter(tens, weight="w", unit=10), 10),
    ):
        for *e, d in H.edges(data=True):
            same = want[frozenset(e)]
            assert d[P] == pytest.approx(same[P])
            assert d["increase_weight"] == same["increase_weight"] * unit
            assert d["increase_expected"] == pytest.approx(
                same["increase_expected"] * unit
            )


def test_two_mode_networks_step_by_step():
    """Shared members after a projection, with a club that has none at first."""
    rng = np.random.default_rng(4)
    steps = []
    for t in range(3):
        B = nx.Graph()
        clubs = "ABCDEFG"[: 6 + (t == 2)]
        B.add_nodes_from(clubs, bipartite=0)
        B.add_nodes_from(range(300), bipartite=1)
        for person in range(300):
            joined = [c for c in clubs if rng.random() < 0.25]
            if t == 2 and "C" in joined:
                joined.append("D")
            B.add_edges_from((person, c) for c in joined)
        steps.append(nb.simple_projection(B, clubs))
    H = nb.increase_filter(steps)
    B = nb.threshold_filter(H, P, 0.05, mtc="bh")
    assert set(map(frozenset, B.edges)) == {frozenset("CD")}
    assert min(H.edges["G", v][P] for v in "ABCDEF") > 0.3  # new, so only growth


def test_odd_input():
    empty = nx.Graph()
    empty.add_nodes_from([1, 2])
    H = nb.increase_filter([empty] * 3)
    assert set(H) == {1, 2} and H.number_of_edges() == 0
    loop = nx.Graph([(1, 1, {"weight": 3}), (1, 2, {"weight": 0}), (3, 4)])
    H = nb.increase_filter([loop] * 3)
    assert all(0 < d[P] <= 1 for *_, d in H.edges(data=True))
    assert H.edges[1, 2][P] == 1 and H.edges[1, 2]["increase_expected"] == 0


def test_input_errors():
    S = _clubs()
    for baseline in (1.5, True, "2"):
        with pytest.raises(TypeError, match="baseline must be an integer"):
            nb.increase_filter(S, baseline=baseline)
    with pytest.raises(ValueError, match="at least 1"):
        nb.increase_filter(S, baseline=0)
    with pytest.raises(ValueError, match="needs 3 steps before"):
        nb.increase_filter(S, baseline=3)
    with pytest.raises(ValueError, match="is not one of the 3 steps"):
        nb.increase_filter(S, at="May")
    with pytest.raises(ValueError, match="unit must be"):
        nb.increase_filter(S, unit=0)
    S[1].edges["A", "B"]["weight"] = 2.5
    with pytest.warns(UserWarning, match="1 of 84 weights are not integer counts"):
        nb.increase_filter(S)
    S[1].edges["A", "B"]["weight"] = -1
    with pytest.raises(nx.NetworkXError, match="at least 0"):
        nb.increase_filter(S)


def test_describe():
    H = nb.increase_filter(_clubs())
    B = nb.threshold_filter(H, P, 0.05, mtc="bh")
    text = nb.describe_backbone(
        "increase_filter", alpha=0.05, mtc="bh", original=H, backbone=B
    )
    assert "Przyborowski" in text and "3 time steps" in text
    assert "retains 1 of 28 edges" in text
    assert "compared with the 2 steps before it" in text
    assert "eligible" not in text
    text = nb.describe_backbone("increase_filter", alpha=0.05, baseline=1)
    assert "One step was compared with the step before it" in text
