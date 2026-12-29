"""Tests for nx_backbone.bipartite: projections, null models, wrappers.

Shared behavior of every projection scorer (attributes, p-value ranges,
agent-set validation, directed/multigraph rejection, generator input, empty
graphs, mixed labels, no input mutation) is covered by ``test_api_contract.py``.
"""

import importlib.util
import inspect
import itertools
import os
import subprocess
import sys
import warnings

import networkx as nx
import numpy as np
import pytest
from scipy import sparse as sp
from scipy import stats

import nx_backbone as nb
from nx_backbone import _montecarlo as mc
from nx_backbone import (
    backbone,
    backbone_from_projection,
    backbone_from_unweighted,
    backbone_from_weighted,
    bipartite_projection,
    fastball,
    fdsm,
    hyper_projection,
    probs_projection,
    sdsm,
    simple_projection,
    ycn_projection,
)
from nx_backbone import bipartite as bp

AGENTS = [1, 2, 3]


def _davis_matrix(B, women):
    """Dense ``(agents, artifacts, R, co-occurrence)`` of a bipartite graph."""
    agents, artifacts, R = bp._incidence(B, women)
    R = R.toarray()
    observed = R @ R.T
    np.fill_diagonal(observed, 0)
    return agents, artifacts, R, observed


def _brute_pb_pmf(p):
    """Poisson-binomial pmf by enumerating all outcomes."""
    pmf = np.zeros(len(p) + 1)
    for bits in itertools.product([0, 1], repeat=len(p)):
        pmf[sum(bits)] += np.prod([q if b else 1 - q for q, b in zip(p, bits)])
    return pmf


def _weights(G):
    return {frozenset((u, v)): w for u, v, w in G.edges(data="weight")}


# ---------------------------------------------------------------------------
# Projections
# ---------------------------------------------------------------------------


def test_davis_southern_women_fixture(davis_southern_women_graph, davis_women_nodes):
    assert nx.is_bipartite(davis_southern_women_graph)
    assert davis_southern_women_graph.number_of_nodes() == 32
    assert davis_southern_women_graph.number_of_edges() == 89
    assert len(davis_women_nodes) == 18


def test_projection_weights(bipartite_graph):
    # Function == bipartite_projection(method=...): see
    # test_projection_functions_match_dispatch.
    for func, weight in [
        (simple_projection, 1.0),
        (hyper_projection, 0.5),
        (probs_projection, 0.25),
        (ycn_projection, 1.0 / 12.0),
    ]:
        projection = func(bipartite_graph, agent_nodes=AGENTS)
        assert projection.number_of_nodes() == 3, func.__name__
        assert projection.number_of_edges() == 3, func.__name__
        for _, _, data in projection.edges(data=True):
            assert data["weight"] == pytest.approx(weight), func.__name__


def test_probs_projection_directed():
    B = nx.Graph()
    B.add_edges_from([("a", "x"), ("a", "y"), ("b", "x"), ("c", "y")])
    projection = probs_projection(B, agent_nodes=["a", "b", "c"], directed=True)
    assert isinstance(projection, nx.DiGraph)
    assert projection["a"]["b"]["weight"] == pytest.approx(0.25)
    assert projection["b"]["a"]["weight"] == pytest.approx(0.5)


def test_bipartite_projection_dispatch_unknown_method_raises(bipartite_graph):
    with pytest.raises(ValueError):
        bipartite_projection(bipartite_graph, agent_nodes=AGENTS, method="unknown")


def test_scorers_annotate_projection_weights(
    davis_southern_women_graph, davis_women_nodes
):
    B, women = davis_southern_women_graph, davis_women_nodes
    for scored, method in [
        (sdsm(B, women, projection="hyper"), "hyper"),
        (fdsm(B, women, trials=20, seed=42, projection="ycn"), "ycn"),
        (backbone_from_projection(B, women, "fixedrow", 0.5, "probs"), "probs"),
    ]:
        expected = _weights(bipartite_projection(B, women, method=method))
        got = _weights(scored)
        assert got, method
        assert got == {e: pytest.approx(expected.get(e, 0.0)) for e in got}, method


def test_invalid_projection_raises(bipartite_graph):
    with pytest.raises(ValueError):
        sdsm(bipartite_graph, agent_nodes=AGENTS, projection="invalid")


def test_validation_errors(bipartite_graph):
    with pytest.raises(nx.NetworkXError, match="not bipartite"):
        sdsm(nx.complete_graph(3), agent_nodes=[0, 1])
    with pytest.raises(nx.NetworkXError, match="not in B"):
        sdsm(bipartite_graph, agent_nodes=[99])


# ---------------------------------------------------------------------------
# BiCM
# ---------------------------------------------------------------------------


class TestBiCM:
    def test_margins_match_observed_degrees(
        self, davis_southern_women_graph, davis_women_nodes
    ):
        B = davis_southern_women_graph
        P, agents, artifacts = nb.bicm(B, davis_women_nodes, return_labels=True)
        row = np.array([B.degree(a) for a in agents])
        col = np.array([B.degree(f) for f in artifacts])
        np.testing.assert_allclose(P.sum(axis=1), row, atol=1e-6)
        np.testing.assert_allclose(P.sum(axis=0), col, atol=1e-6)
        assert np.all((P > 0) & (P < 1))

    def test_is_maximum_entropy_form(
        self, davis_southern_women_graph, davis_women_nodes
    ):
        # p_ik = x_i y_k / (1 + x_i y_k)  <=>  logit(P) has rank one in the
        # additive sense: logit(p_ik) = a_i + b_k.
        P = nb.bicm(davis_southern_women_graph, davis_women_nodes)
        L = np.log(P / (1 - P))
        resid = L - L.mean(1, keepdims=True) - L.mean(0, keepdims=True) + L.mean()
        assert np.abs(resid).max() < 1e-8

    def test_degenerate_rows_and_columns_fixed(self):
        # agent "full" links every artifact, "iso" links none; artifact "z"
        # is linked only by "full" (column degree 1).
        B = nx.Graph()
        B.add_edges_from([("full", f) for f in "xyz"])
        B.add_edges_from([("a", "x"), ("b", "y"), ("a", "y")])
        B.add_node("iso")
        P, agents, artifacts = nb.bicm(B, ["full", "iso", "a", "b"], return_labels=True)
        ai = {v: i for i, v in enumerate(agents)}
        fi = {v: i for i, v in enumerate(artifacts)}
        np.testing.assert_array_equal(P[ai["full"]], 1.0)
        np.testing.assert_array_equal(P[ai["iso"]], 0.0)
        assert P[ai["a"], fi["z"]] == 0.0 and P[ai["b"], fi["z"]] == 0.0
        R = np.array([[int(B.has_edge(a, f)) for f in artifacts] for a in agents])
        np.testing.assert_allclose(P.sum(axis=1), R.sum(axis=1), atol=1e-6)
        np.testing.assert_allclose(P.sum(axis=0), R.sum(axis=0), atol=1e-6)

    def test_non_convergence_warns(self, davis_southern_women_graph, davis_women_nodes):
        with pytest.warns(RuntimeWarning, match="did not converge"):
            nb.bicm(davis_southern_women_graph, davis_women_nodes, max_iter=1)

    def test_converged_fit_does_not_warn(
        self, davis_southern_women_graph, davis_women_nodes
    ):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            nb.bicm(davis_southern_women_graph, davis_women_nodes)


def test_fastball_preserves_marginals():
    m = np.array(
        [
            [1, 0, 1, 0, 0],
            [0, 1, 0, 1, 0],
            [1, 1, 0, 0, 1],
            [0, 0, 1, 1, 1],
        ],
        dtype=int,
    )
    randomized = fastball(m, n_swaps=50, seed=42)
    assert randomized.shape == m.shape
    assert np.array_equal(randomized.sum(axis=1), m.sum(axis=1))
    assert np.array_equal(randomized.sum(axis=0), m.sum(axis=0))


def test_nonconvergence_warning_points_at_the_caller():
    R = np.array([[1, 1, 1, 0], [1, 1, 0, 1], [1, 0, 0, 0], [0, 1, 0, 0]])
    for call in (
        lambda: nb.bicm(R, max_iter=2),
        lambda: nb.sdsm(R),
        lambda: nb.sdsm(R, prohibited=[(2, 2)]),
        lambda: backbone_from_projection(R),
    ):
        with pytest.warns(RuntimeWarning, match="did not converge") as record:
            call()
        assert record[0].filename == __file__


# ---------------------------------------------------------------------------
# Poisson-binomial helpers and SDSM p-values
# ---------------------------------------------------------------------------


class TestPoissonBinomial:
    def test_exact_matches_brute_force(self):
        for seed in range(4):
            p = np.random.default_rng(seed).random(9)
            pmf = _brute_pb_pmf(p)
            np.testing.assert_allclose(bp._poisson_binomial_pmf(p), pmf, atol=1e-13)
            for k in range(-1, 11):
                expected_sf = pmf[max(k, 0) :].sum()
                expected_cdf = pmf[: max(k + 1, 0)].sum()
                assert bp._poisson_binomial_sf(p, k) == pytest.approx(
                    expected_sf, abs=1e-12
                ), (seed, k)
                assert bp._poisson_binomial_cdf(p, k) == pytest.approx(
                    expected_cdf, abs=1e-12
                ), (seed, k)

    def test_rna_formula(self):
        p = np.random.default_rng(1).random(30) * 0.6
        mu, sigma = p.sum(), np.sqrt((p * (1 - p)).sum())
        gamma = (p * (1 - p) * (1 - 2 * p)).sum() / sigma**3

        def G(k):
            x = (k + 0.5 - mu) / sigma
            val = stats.norm.cdf(x) + gamma * (1 - x**2) * stats.norm.pdf(x) / 6
            return min(max(val, 0.0), 1.0)

        for k in range(20):
            upper, lower = bp._rna_tails(mu, (p**2).sum(), (p**3).sum(), np.array([k]))
            assert upper[0] == pytest.approx(1 - G(k - 1) if k > 0 else 1.0, abs=1e-12)
            assert lower[0] == pytest.approx(G(k), abs=1e-12)

    def test_rna_close_to_exact(self, davis_southern_women_graph, davis_women_nodes):
        _, _, R, obs = _davis_matrix(davis_southern_women_graph, davis_women_nodes)
        P = bp._bicm_fit(R)
        k = obs[np.triu_indices(len(R), 1)]
        exact, _ = bp._pairwise_pb_tails(P, k, method="exact")
        rna, _ = bp._pairwise_pb_tails(P, k, method="rna")
        assert np.abs(exact - rna).max() < 0.03

    def test_sdsm_exact_pvalues_match_brute_force(self):
        B = nx.Graph()
        B.add_edges_from(
            [
                ("a", 1),
                ("a", 2),
                ("a", 3),
                ("b", 1),
                ("b", 2),
                ("c", 3),
                ("c", 4),
                ("d", 1),
                ("d", 4),
                ("d", 5),
                ("e", 2),
                ("e", 5),
            ]
        )
        agents = ["a", "b", "c", "d", "e"]
        P, ag, _ = nb.bicm(B, agents, return_labels=True)
        R = np.array([[int(B.has_edge(u, f)) for f in [1, 2, 3, 4, 5]] for u in ag])
        obs = R @ R.T
        for method in ("exact", "auto"):
            for signed in (False, True):
                H = nb.sdsm(B, agents, signed=signed, pvalue_method=method)
                for i, j in itertools.combinations(range(len(ag)), 2):
                    pmf = _brute_pb_pmf(P[i] * P[j])
                    hi, lo = pmf[obs[i, j] :].sum(), pmf[: obs[i, j] + 1].sum()
                    expected = min(1.0, 2 * min(hi, lo)) if signed else hi
                    got = H[ag[i]][ag[j]]["sdsm_pvalue"]
                    assert got == pytest.approx(expected, abs=1e-10)

    def test_invalid_pvalue_method(self, bipartite_graph):
        with pytest.raises(ValueError):
            nb.sdsm(bipartite_graph, [1, 2, 3], pvalue_method="normal")

    @pytest.mark.parametrize("K", [0, 1, 4, 11, 12, 20])
    def test_truncated_table_matches_full_pmf(self, K):
        rng = np.random.default_rng(K)
        # Small probabilities put the upper tail far below 1e-16.
        A = rng.random((12, 3)) * np.array([1.0, 0.05, 0.002])
        ia, ib = np.array([0, 1, 2, 0]), np.array([1, 1, 2, 2])
        sf, cdf = bp._pb_tail_table(A, ia, ib, K)
        pmf = bp._poisson_binomial_pmf((A[:, ia] * A[:, ib]).T)
        width = min(K, 12) + 1
        full_sf = np.cumsum(pmf[:, ::-1], axis=1)[:, ::-1]
        np.testing.assert_allclose(sf[:, :width], full_sf[:, :width], rtol=1e-12)
        np.testing.assert_allclose(cdf[:, :width], np.cumsum(pmf, 1)[:, :width])
        assert sf[3, min(K, 12)] < 1e-30 or K < 11

    @pytest.mark.parametrize("signed", [False, True])
    def test_pairwise_exact_matches_brute_force(self, signed):
        P = np.random.default_rng(3).random((5, 8)) * 0.7
        iu, ju = np.triu_indices(5, 1)
        for k in (np.zeros(len(iu), int), np.arange(len(iu)) % 9 - 1):
            upper, lower = bp._pairwise_pb_tails(
                P, k, method="exact", need_lower=signed
            )
            for r, (i, j) in enumerate(zip(iu, ju)):
                pmf = _brute_pb_pmf(P[i] * P[j])
                assert upper[r] == pytest.approx(pmf[max(k[r], 0) :].sum(), abs=1e-13)
                if signed:
                    assert lower[r] == pytest.approx(
                        pmf[: max(k[r] + 1, 0)].sum(), abs=1e-13
                    )

    def test_auto_keeps_no_pure_noise_pairs(self):
        # Issue #108: with more than 200 artifacts "auto" used the RNA, whose
        # far upper tail made 20 pure-noise pairs survive Benjamini-Hochberg.
        R = (np.random.default_rng(0).random((300, 250)) < 0.01).astype(int)
        kw = {"method": "sdsm", "alpha": 0.05, "mtc": "bh"}
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            auto = backbone_from_projection(R, **kw)
        assert auto.number_of_edges() == 0
        rna = backbone_from_projection(R, pvalue_method="rna", **kw)
        assert rna.number_of_edges() >= 10

    def test_auto_over_budget_uses_exact_for_small_means(self, monkeypatch):
        rng = np.random.default_rng(1)
        R = (rng.random((60, 40)) < rng.random((60, 1)) * 0.5).astype(int)
        H = {m: nb.sdsm(R, pvalue_method=m) for m in ("exact", "rna")}
        monkeypatch.setattr(bp, "_PB_EXACT_BUDGET", 5e4)
        monkeypatch.setattr(bp, "_PB_EXACT_PER_PAIR", 0)
        with pytest.warns(RuntimeWarning, match="RNA.*for .*% of agent pairs"):
            mixed = nb.sdsm(R, pvalue_method="auto")
        inc = bp._incidence(R)
        row_deg, col_deg = bp._degrees(inc.R)
        Q, row_class, col_class = bp._bicm_classes(row_deg, col_deg)
        mu = (Q[:, col_class] @ Q[:, col_class].T)[row_class][:, row_class]
        row = {a: r for r, a in enumerate(inc.agents)}
        source = {"exact": [], "rna": []}
        for u, v, p in mixed.edges(data="sdsm_pvalue"):
            ex, rn = H["exact"][u][v]["sdsm_pvalue"], H["rna"][u][v]["sdsm_pvalue"]
            if ex != pytest.approx(rn, rel=1e-6):
                is_exact = p == pytest.approx(ex, rel=1e-12)
                assert is_exact or p == pytest.approx(rn, rel=1e-12)
                source["exact" if is_exact else "rna"].append(mu[row[u], row[v]])
        # Both tails are used, and the exact ones are the small means.
        assert source["exact"] and source["rna"]
        assert max(source["exact"]) <= min(source["rna"])

    def test_auto_over_budget_with_constraints_uses_rna(self, monkeypatch):
        R = (np.random.default_rng(2).random((30, 20)) < 0.2).astype(int)
        i, j = np.argwhere(R == 1)[0]
        kw = {"required": [(int(i), int(j))], "signed": True}
        rna = nb.sdsm(R, pvalue_method="rna", **kw)
        monkeypatch.setattr(bp, "_PB_EXACT_BUDGET", 0)
        monkeypatch.setattr(bp, "_PB_EXACT_PER_PAIR", 0)
        with pytest.warns(RuntimeWarning, match="edge constraints"):
            auto = nb.sdsm(R, pvalue_method="auto", **kw)
        assert dict(auto.edges) == dict(rna.edges)


# ---------------------------------------------------------------------------
# SDSM-EC
# ---------------------------------------------------------------------------


class TestSDSMEC:
    def _cells(self, B, women):
        agents, artifacts, R, _ = _davis_matrix(B, women)
        required = [(agents[0], artifacts[k]) for k in np.flatnonzero(R[0])[:2]]
        prohibited = [
            (agents[i], artifacts[k])
            for i in range(1, 4)
            for k in range(5)
            if R[i, k] == 0
        ]
        return agents, artifacts, R, required, prohibited

    def test_refit_preserves_margins(
        self, davis_southern_women_graph, davis_women_nodes
    ):
        agents, artifacts, R, required, prohibited = self._cells(
            davis_southern_women_graph, davis_women_nodes
        )
        a_idx = {v: i for i, v in enumerate(agents)}
        f_idx = {v: i for i, v in enumerate(artifacts)}
        req = bp._constraint_mask(required, "required", a_idx, f_idx, R.shape)
        pro = bp._constraint_mask(prohibited, "prohibited", a_idx, f_idx, R.shape)
        P = bp._bicm_fit(R, required=req, prohibited=pro)
        np.testing.assert_allclose(P.sum(axis=1), R.sum(axis=1), atol=1e-6)
        np.testing.assert_allclose(P.sum(axis=0), R.sum(axis=0), atol=1e-6)
        assert np.all(P[req] == 1.0) and np.all(P[pro] == 0.0)

    def test_constraints_accept_numpy_array(
        self, davis_southern_women_graph, davis_women_nodes
    ):
        _, _, _, _, prohibited = self._cells(
            davis_southern_women_graph, davis_women_nodes
        )
        as_list = nb.sdsm(
            davis_southern_women_graph, davis_women_nodes, prohibited=prohibited
        )
        as_array = nb.sdsm(
            davis_southern_women_graph,
            davis_women_nodes,
            prohibited=np.array(prohibited),
        )
        for u, v, p in as_list.edges(data="sdsm_pvalue"):
            assert as_array[u][v]["sdsm_pvalue"] == pytest.approx(p)

    def test_reversed_pair_raises(self, davis_southern_women_graph, davis_women_nodes):
        _, _, _, _, prohibited = self._cells(
            davis_southern_women_graph, davis_women_nodes
        )
        a, f = prohibited[0]
        with pytest.raises(nx.NetworkXError, match="ordered"):
            nb.sdsm(davis_southern_women_graph, davis_women_nodes, prohibited=[(f, a)])

    def test_malformed_pairs_raise(self, davis_southern_women_graph, davis_women_nodes):
        for bad in [["abc"], [("x",)], [("a", "b", "c")], [5]]:
            with pytest.raises(nx.NetworkXError, match="pairs"):
                nb.sdsm(davis_southern_women_graph, davis_women_nodes, required=bad)

    def test_unknown_constraint_nodes_raise(
        self, davis_southern_women_graph, davis_women_nodes
    ):
        B = davis_southern_women_graph
        with pytest.raises(nx.NetworkXError):
            sdsm(B, agent_nodes=davis_women_nodes, prohibited=[("missing", "absent")])

    def test_agent_agent_pair_raises(
        self, davis_southern_women_graph, davis_women_nodes
    ):
        pair = (davis_women_nodes[0], davis_women_nodes[1])
        with pytest.raises(nx.NetworkXError):
            nb.sdsm(davis_southern_women_graph, davis_women_nodes, prohibited=[pair])

    @staticmethod
    def _pvalues(H):
        return {frozenset((u, v)): p for u, v, p in H.edges(data="sdsm_pvalue")}

    def test_contradictory_constraints_warn_and_are_ignored(
        self, davis_southern_women_graph, davis_women_nodes
    ):
        B, women = davis_southern_women_graph, davis_women_nodes
        _, _, _, edges, non_edges = self._cells(B, women)
        base = self._pvalues(nb.sdsm(B, women))
        with pytest.warns(RuntimeWarning, match=r"1 prohibited pair\(s\)") as rec:
            H = nb.sdsm(B, women, prohibited=edges[:1])
        assert len(rec) == 1 and repr(edges[0]) in str(rec[0].message)
        assert "required" not in str(rec[0].message)
        assert self._pvalues(H) == base
        with pytest.warns(RuntimeWarning, match=r"1 required pair\(s\)") as rec:
            H = nb.sdsm(B, women, required=non_edges[:1])
        assert len(rec) == 1 and repr(non_edges[0]) in str(rec[0].message)
        assert self._pvalues(H) == base

    def test_all_dropped_equals_unconstrained_signed(
        self, davis_southern_women_graph, davis_women_nodes
    ):
        B, women = davis_southern_women_graph, davis_women_nodes
        _, _, _, edges, non_edges = self._cells(B, women)
        base = nb.sdsm(B, women, signed=True, pvalue_method="rna")
        with pytest.warns(RuntimeWarning):
            H = nb.sdsm(
                B,
                women,
                signed=True,
                pvalue_method="rna",
                required=non_edges,
                prohibited=edges,
            )
        assert dict(H.edges) == dict(base.edges)

    def test_one_warning_counts_and_lists_both_kinds(
        self, davis_southern_women_graph, davis_women_nodes
    ):
        B, women = davis_southern_women_graph, davis_women_nodes
        _, _, _, edges, non_edges = self._cells(B, women)
        assert len(non_edges) > 5
        with pytest.warns(RuntimeWarning) as rec:
            nb.sdsm(B, women, required=non_edges + non_edges, prohibited=edges)
        assert len(rec) == 1
        msg = str(rec[0].message)
        # Duplicates count once; at most five pairs are listed per kind.
        assert f"{len(non_edges)} required pair(s)" in msg
        assert f"{len(edges)} prohibited pair(s)" in msg
        assert sum(repr(p) in msg for p in non_edges) == 5
        assert "..." in msg
        assert all(repr(p) in msg for p in edges)

    def test_valid_constraints_kept_when_others_dropped(
        self, davis_southern_women_graph, davis_women_nodes
    ):
        B, women = davis_southern_women_graph, davis_women_nodes
        _, _, _, edges, non_edges = self._cells(B, women)
        valid = nb.sdsm(B, women, required=edges[1:], prohibited=non_edges[2:])
        with pytest.warns(RuntimeWarning, match="ignoring"):
            mixed = nb.sdsm(
                B,
                women,
                required=edges[1:] + non_edges[:2],
                prohibited=non_edges[2:] + edges[:1],
            )
        assert self._pvalues(mixed) == self._pvalues(valid)
        assert self._pvalues(valid) != self._pvalues(nb.sdsm(B, women))

    def test_contradiction_warning_points_at_caller(
        self, davis_southern_women_graph, davis_women_nodes
    ):
        B, women = davis_southern_women_graph, davis_women_nodes
        _, _, _, edges, _ = self._cells(B, women)
        calls = [
            lambda: nb.sdsm(B, women, prohibited=edges[:1]),
            lambda: nb.backbone_from_projection(B, women, prohibited=edges[:1]),
            lambda: nb.backbone(B, agent_nodes=women, prohibited=edges[:1]),
            lambda: nb.backbone(
                B, method="sdsm", agent_nodes=women, prohibited=edges[:1]
            ),
        ]
        for call in calls:
            with pytest.warns(RuntimeWarning, match="prohibited") as rec:
                call()
            assert len(rec) == 1
            assert rec[0].filename == __file__

    def test_wrappers_ignore_contradictions_like_sdsm(
        self, davis_southern_women_graph, davis_women_nodes
    ):
        B, women = davis_southern_women_graph, davis_women_nodes
        _, _, _, _, non_edges = self._cells(B, women)
        kwargs = {"agent_nodes": women, "alpha": 0.5, "required": non_edges[:3]}
        base = nb.backbone_from_projection(B, women, alpha=0.5)
        with pytest.warns(RuntimeWarning, match="required"):
            H = nb.backbone_from_projection(B, **kwargs)
        assert dict(H.edges) == dict(base.edges)
        with pytest.warns(RuntimeWarning, match="required"):
            H = nb.backbone(B, method="sdsm", **kwargs)
        assert dict(H.edges) == dict(base.edges)

    def test_matrix_input_contradiction_warns(self):
        M = np.array([[1, 1, 0, 0], [1, 0, 1, 0], [0, 1, 1, 1], [1, 1, 1, 0]])
        with pytest.warns(RuntimeWarning, match=r"\(0, 0\)"):
            H = nb.sdsm(M, prohibited=[(0, 0)])
        assert dict(H.edges) == dict(nb.sdsm(M).edges)

    def test_required_and_prohibited_pair_raises(
        self, davis_southern_women_graph, davis_women_nodes
    ):
        B, women = davis_southern_women_graph, davis_women_nodes
        _, _, _, edges, non_edges = self._cells(B, women)
        for pair in (edges[0], non_edges[0]):
            with pytest.raises(nx.NetworkXError, match="both required and prohib"):
                nb.sdsm(B, women, required=[pair], prohibited=[pair])

    def test_unknown_node_raises_even_with_contradictions(
        self, davis_southern_women_graph, davis_women_nodes
    ):
        B, women = davis_southern_women_graph, davis_women_nodes
        _, _, _, edges, _ = self._cells(B, women)
        with pytest.raises(nx.NetworkXError, match="not an"):
            nb.sdsm(B, women, prohibited=[*edges[:1], ("missing", "E1")])
        with pytest.raises(nx.NetworkXError, match="not an"):
            nb.backbone_from_projection(B, women, required=[(women[0], "missing")])

    def test_empty_constraints_equal_unconstrained(
        self, davis_southern_women_graph, davis_women_nodes
    ):
        base = nb.sdsm(davis_southern_women_graph, davis_women_nodes)
        empty = nb.sdsm(
            davis_southern_women_graph,
            davis_women_nodes,
            prohibited=[],
            required=np.empty((0, 2)),
        )
        for u, v, p in base.edges(data="sdsm_pvalue"):
            assert empty[u][v]["sdsm_pvalue"] == pytest.approx(p)


# ---------------------------------------------------------------------------
# FDSM
# ---------------------------------------------------------------------------


class TestFDSMNull:
    def test_samples_preserve_degree_sequence(
        self, davis_southern_women_graph, davis_women_nodes
    ):
        _, _, R, _ = _davis_matrix(davis_southern_women_graph, davis_women_nodes)
        samples = list(bp._fdsm_samples(R, 200, np.random.default_rng(0)))
        assert len(samples) == 200
        for M in samples:
            np.testing.assert_array_equal(M.sum(axis=1), R.sum(axis=1))
            np.testing.assert_array_equal(M.sum(axis=0), R.sum(axis=0))
            assert set(np.unique(M)) <= {0, 1}
        # The chain actually moves.
        assert any(not np.array_equal(M, R) for M in samples)

    def test_pvalues_strictly_positive(
        self, davis_southern_women_graph, davis_women_nodes
    ):
        trials = 50
        for signed in (False, True):
            H = nb.fdsm(
                davis_southern_women_graph,
                davis_women_nodes,
                trials=trials,
                seed=0,
                signed=signed,
            )
            pvals = [p for *_, p in H.edges(data="fdsm_pvalue")]
            assert min(pvals) >= 1 / (trials + 1) - 1e-12, signed
            assert max(pvals) <= 1.0, signed

    def test_pvalue_matches_exact_null_on_tiny_graph(self):
        # 2x2 identity-like matrix: the FDSM space is {I, anti-I}, both with
        # co-occurrence 0, so the upper-tail p-value is exactly 1.
        B = nx.Graph([("a", "x"), ("b", "y"), ("c", "x"), ("c", "y")])
        H = nb.fdsm(B, ["a", "b", "c"], trials=20, seed=1)
        assert H["a"]["b"]["fdsm_pvalue"] == pytest.approx(1.0)

    def test_seed_types_reproducible(
        self, davis_southern_women_graph, davis_women_nodes
    ):
        def pvalues(seed):
            H = nb.fdsm(
                davis_southern_women_graph, davis_women_nodes, trials=30, seed=seed
            )
            return dict(nx.get_edge_attributes(H, "fdsm_pvalue"))

        for make_seed in (np.random.default_rng, np.random.RandomState, int):
            assert pvalues(make_seed(3)) == pvalues(make_seed(3)), make_seed

    def test_invalid_trials_and_burn_in_raise(self, bipartite_graph):
        with pytest.raises(ValueError):
            fdsm(bipartite_graph, agent_nodes=AGENTS, trials=0)
        with pytest.raises(ValueError):
            nb.fdsm(bipartite_graph, AGENTS, trials=5, burn_in=-1)


# Two blocks of three agents: 15 agent pairs, 6 of which co-occur.
_TWO_BLOCKS = np.array(
    [
        [1, 1, 0, 0, 0, 0],
        [1, 1, 1, 0, 0, 0],
        [0, 1, 1, 0, 0, 0],
        [0, 0, 0, 1, 1, 0],
        [0, 0, 0, 1, 1, 1],
        [0, 0, 0, 0, 1, 1],
    ]
)
_MTC = ("none", "bonferroni", "holm", "hochberg", "bh", "fdr", "by")


def _floor_warnings(record):
    return [w for w in record if "no pair can be significant" in str(w.message)]


class TestFDSMResolution:
    """Monte Carlo resolution: the p-value floor, its SE and upper bound (#76)."""

    @pytest.mark.parametrize("mtc", _MTC)
    @pytest.mark.parametrize("m", [1, 2, 15, 1128])
    def test_min_adjusted_pvalue_is_attained_lower_bound(self, mtc, m):
        floor = mc.pvalue_floor(640)
        bound = mc.min_adjusted_pvalue(floor, m, mtc)
        # Attained: by one p-value at the floor (family-wise) or by all of them.
        one = [floor] + [1.0] * (m - 1)
        attained = one if mtc in ("bonferroni", "holm") else [floor] * m
        assert min(nb.adjust_pvalues(attained, mtc)) == bound
        assert bp._adjust_array(np.array(attained), mtc).min() == bound
        # A lower bound for any p-values at or above the floor.
        rng = np.random.default_rng(m)
        p = floor + (1 - floor) * rng.random((20, m)) ** 4
        p[:, 0] = floor
        assert all(bp._adjust_array(row, mtc).min() >= bound for row in p)
        # The same with more tests than p-values.
        bound = mc.min_adjusted_pvalue(floor, 3 * m, mtc, present=m)
        adjusted = nb.adjust_pvalues([floor] * m, mtc, n_tests=3 * m)
        assert min(adjusted) == pytest.approx(bound, rel=1e-14)
        t = mc.trials_needed(3 * m, 0.05, mtc, present=m)
        for trials, passes in ((t, True), (t - 1, False)):
            if trials:
                p = [mc.pvalue_floor(trials)] * m
                best = min(nb.adjust_pvalues(p, mtc, n_tests=3 * m))
                assert (best < 0.05) is passes

    @pytest.mark.parametrize("mtc", _MTC)
    @pytest.mark.parametrize("sides", [1, 2])
    def test_trials_needed_is_the_boundary(self, mtc, sides):
        for m, alpha in ((1128, 0.05), (15, 0.3), (91, 0.01)):
            t = mc.trials_needed(m, alpha, mtc, sides)
            ok = [
                mc.min_adjusted_pvalue(mc.pvalue_floor(x, sides), m, mtc) < alpha
                for x in (t - 1, t)
            ]
            assert ok == [t == 1, True], (m, alpha)
        assert mc.trials_needed(1128, 0.05, "holm") == 22560
        assert mc.trials_needed(10, 0.0, "holm") is None

    @pytest.mark.parametrize("trials", [1, 20, 100, 1000])
    @pytest.mark.parametrize("sides", [1, 2])
    def test_upper_bound_has_nominal_coverage(self, trials, sides):
        # Exact coverage over binomial tail counts, for a grid of true tails.
        counts = np.arange(trials + 1)
        p_hat = np.minimum(1.0, sides * (counts + 1) / (trials + 1))
        se, upper = mc.pvalue_resolution(p_hat, trials, sides)
        assert np.all((0 <= se) & (se <= 1) & (p_hat <= upper) & (upper <= 1))
        for pi in np.linspace(0.0, 1.0, 201)[1:-1]:
            covered = sides * pi <= upper + 1e-12
            if sides == 2 and pi > 0.5:
                break  # the two-sided p-value is capped at 1
            coverage = stats.binom.pmf(counts, trials, pi)[covered].sum()
            assert coverage >= mc.CONFIDENCE - 1e-9, (pi, coverage)
        q = p_hat[p_hat < 1] / sides
        np.testing.assert_allclose(se[p_hat < 1], sides * np.sqrt(q * (1 - q) / trials))

    @pytest.mark.parametrize("signed", [False, True])
    def test_scores_record_resolution(
        self, davis_southern_women_graph, davis_women_nodes, signed
    ):
        trials = 60
        sides = 2 if signed else 1
        H = nb.fdsm(
            davis_southern_women_graph,
            davis_women_nodes,
            trials=trials,
            seed=0,
            signed=signed,
        )
        floor = sides / (trials + 1)
        assert H.graph == {"fdsm_trials": trials, "fdsm_pvalue_floor": floor}
        p = np.array([d["fdsm_pvalue"] for *_, d in H.edges(data=True)])
        assert p.min() >= floor
        se, upper = mc.pvalue_resolution(p, trials, sides)
        for (*_, d), s, u in zip(H.edges(data=True), se, upper):
            assert (d["fdsm_pvalue_se"], d["fdsm_pvalue_upper"]) == (s, u)
        # The metadata travels through thresholding and the wrappers.
        kept = nb.threshold_filter(H, "fdsm_pvalue", 0.2)
        assert kept.graph == H.graph
        W = backbone_from_projection(
            davis_southern_women_graph,
            davis_women_nodes,
            method="fdsm",
            alpha=0.2,
            trials=trials,
            seed=0,
            signed=signed,
        )
        assert W.graph == H.graph
        assert {frozenset(e) for e in W.edges} == {frozenset(e) for e in kept.edges}
        for u, v, d in W.edges(data=True):
            assert d == H.edges[u, v]

    @pytest.mark.parametrize("signed", [False, True])
    def test_pvalues_unchanged_by_diagnostics(
        self, davis_southern_women_graph, davis_women_nodes, signed
    ):
        # The same scoring without mc_trials is the pre-#76 code path.
        B, women = davis_southern_women_graph, davis_women_nodes
        inc = bp._incidence(B, women)
        kw = {"trials": 50, "seed": 3, "signed": signed}
        old = bp._score_pairs(
            inc, bp._fdsm_tails(inc, **kw), "fdsm_pvalue", signed=signed
        )
        new = nb.fdsm(B, women, **kw)
        new_attrs = {"fdsm_pvalue_se", "fdsm_pvalue_upper"}
        assert list(old.edges) == list(new.edges)
        for u, v, d in new.edges(data=True):
            assert set(d) - set(old.edges[u, v]) == new_attrs
            assert {k: x for k, x in d.items() if k not in new_attrs} == old.edges[u, v]
        for mtc in ("none", "bh", "by"):
            tails = bp._fdsm_tails(inc, **kw)
            old = bp._score_pairs(
                inc, tails, "fdsm_pvalue", signed=signed, alpha=0.5, mtc=mtc
            )
            new = backbone_from_projection(
                B, women, method="fdsm", alpha=0.5, mtc=mtc, **kw
            )
            assert list(old.edges) == list(new.edges), mtc

    @pytest.mark.parametrize("mtc", _MTC)
    @pytest.mark.parametrize("signed", [False, True])
    @pytest.mark.parametrize("maz", [True, False])
    def test_warns_exactly_when_significance_unreachable(
        self, mtc, signed, maz, dispatch_once
    ):
        # maz: missing_as_zero, whether the 9 pairs that never co-occur count.
        alpha = 0.3
        m = 15 if maz else 6
        needed = mc.trials_needed(m, alpha, mtc, 2 if signed else 1)
        for trials in (needed - 1, needed):
            kw = {"trials": trials, "seed": 0, "signed": signed, "mtc": mtc}
            with warnings.catch_warnings(record=True) as record:
                warnings.simplefilter("always")
                H = backbone_from_projection(
                    _TWO_BLOCKS, method="fdsm", alpha=alpha, missing_as_zero=maz, **kw
                )
                if maz:
                    scored = nb.fdsm(_TWO_BLOCKS, trials=trials, seed=0, signed=signed)
                    nb.threshold_filter(scored, "fdsm_pvalue", alpha, mtc=mtc)
                    backbone(_TWO_BLOCKS, method="fdsm", alpha=alpha, **kw)
            found = _floor_warnings(record)
            if trials < needed:
                assert len(found) == (3 if maz else 1), trials
                assert all(w.category is RuntimeWarning for w in found)
                assert all(w.filename == __file__ for w in found)
                assert f"trials={needed}" in str(found[0].message)
                assert H.number_of_edges() == 0
            else:
                assert not found, (trials, [str(w.message) for w in found])

    def test_no_warning_without_alpha_or_floor(self):
        with warnings.catch_warnings(record=True) as record:
            warnings.simplefilter("always")
            H = nb.fdsm(_TWO_BLOCKS, trials=2, seed=0)  # floor 1/3, no alpha
            nb.threshold_filter(H, "fdsm_pvalue", 0.5, mode="above")
            S = nb.sdsm(_TWO_BLOCKS)  # no floor recorded
            nb.threshold_filter(S, "sdsm_pvalue", 1e-9, mtc="bonferroni")
            nb.threshold_filter(H, "fdsm_pvalue", 0.0)  # nothing passes anyway
        assert not _floor_warnings(record)
        with pytest.warns(RuntimeWarning, match="trials=3 .*refine='splitting'"):
            nb.threshold_filter(H, "fdsm_pvalue", 0.3)


def _planted_pair(n_others, n_cols, degree, other_max, seed):
    """Incidence matrix whose rows 0 and 1 are identical with *degree* ones.

    The other rows are sparse (1 to *other_max* ones), so the exact null of
    the pair's co-occurrence is cheap and its upper tail is very small.
    """
    rng = np.random.default_rng(seed)
    R = np.zeros((2 + n_others, n_cols), dtype=int)
    R[:2, rng.permutation(n_cols)[:degree]] = 1
    for r in range(2, 2 + n_others):
        R[r, rng.choice(n_cols, int(rng.integers(1, other_max + 1)), replace=False)] = 1
    return R


def _one_shared_block(n, degree):
    """Rows 0 and 1 share *degree* columns; every other row has its own."""
    R = np.zeros((n, degree * (n - 1)), dtype=int)
    R[:2, :degree] = 1
    for r in range(2, n):
        R[r, degree * (r - 1) : degree * r] = 1
    return R


def _all_matrices(rows, cols):
    """Every binary matrix with these margins, as tuples of row sets."""
    out = []

    def rec(k, left, sets):
        if k == len(rows):
            if not any(left):
                out.append(tuple(sets))
            return
        for ch in itertools.combinations(range(len(cols)), rows[k]):
            if all(left[c] for c in ch):
                nxt = list(left)
                for c in ch:
                    nxt[c] -= 1
                rec(k + 1, nxt, [*sets, frozenset(ch)])

    rec(0, list(cols), [])
    return out


class TestFDSMSplitting:
    """Adaptive multilevel splitting below the Monte Carlo floor (#77)."""

    @pytest.mark.parametrize(
        "rows, cols, pair",
        [
            ([2, 3, 1, 2], [2, 1, 2, 3], (0, 3)),
            ([3, 3, 2, 2, 3], [3, 2, 3, 3, 2], (0, 1)),
            ([4, 4, 4, 3], [2, 2, 3, 3, 2, 3], (1, 3)),
        ],
    )
    def test_exact_pmf_matches_enumeration(self, rows, cols, pair):
        from nx_backbone._splitting import _exact_cooccurrence_pmf

        states = _all_matrices(rows, cols)
        counts = np.bincount([len(s[pair[0]] & s[pair[1]]) for s in states])
        pmf, total = _exact_cooccurrence_pmf(rows, cols, *pair)
        assert total == len(states)
        assert [f * total for f in pmf] == counts.tolist() + [0] * (
            len(pmf) - len(counts)
        )

    @pytest.mark.parametrize("block", [0.0, 0.2])
    def test_level_moves_keep_uniform_law(self, block):
        from nx_backbone._splitting import _move, _Rand

        # Rows 0 and 1 (degree 4) must be identical on {C_01 >= 4}: only the
        # pair-block trades connect that level set.
        rows, cols, level = [4, 4, 4, 3], [2, 2, 3, 3, 2, 3], 4
        L = [s for s in _all_matrices(rows, cols) if len(s[0] & s[1]) >= level]
        index = {s: k for k, s in enumerate(L)}
        prng = _Rand(np.random.default_rng(0))
        draws = 3000
        P = np.zeros((len(L), len(L)))
        for a, s in enumerate(L):
            for _ in range(draws):
                cur = [set(x) for x in s]
                _move(cur, 0, 1, level, 1, prng, block=block)
                assert len(cur[0] & cur[1]) >= level
                P[a, index[tuple(frozenset(x) for x in cur)]] += 1
        P /= draws
        # Reversible for the uniform law: P is symmetric up to sampling error.
        assert np.abs(P - P.T).max() < 5 * np.sqrt(0.25 / draws)
        reach = np.linalg.matrix_power(P > 0, len(L)).astype(bool)
        assert reach.all() == (block > 0)

    def test_restricted_trades_keep_margins(self):
        from nx_backbone._splitting import _move, _Rand

        R = _planted_pair(10, 14, 6, 4, seed=1)
        rows = [set(np.flatnonzero(r).tolist()) for r in R]
        prng = _Rand(np.random.default_rng(1))
        level = 5
        for _ in range(200):
            _move(rows, 0, 1, level, 5, prng)
            M = bp._rows_to_matrix(rows, R.shape[1])
            assert len(rows[0] & rows[1]) >= level
            np.testing.assert_array_equal(M.sum(axis=0), R.sum(axis=0))
            np.testing.assert_array_equal(M.sum(axis=1), R.sum(axis=1))

    def test_rao_blackwell_phi_matches_one_move(self):
        from nx_backbone._splitting import _Rand, _reach_probs, _restricted_trade

        R = _planted_pair(8, 12, 5, 4, seed=2)
        rows = [set(np.flatnonzero(r).tolist()) for r in R]
        prng = _Rand(np.random.default_rng(2))
        level, x = 3, 5
        hits, draws = 0, 20000
        for _ in range(draws):
            cur = [set(s) for s in rows]
            a = int(prng.random() * 2)
            b = 2 + int(prng.random() * (len(rows) - 2))
            _restricted_trade(cur, a, b, 0, 1, level, prng)
            hits += len(cur[0] & cur[1]) >= x
        probs = _reach_probs(rows, 0, 1, level, x)
        phi = sum(probs) / len(probs)
        assert 0 < phi < 1
        assert abs(hits / draws - phi) < 4 * np.sqrt(phi * (1 - phi) / draws)

    @pytest.mark.parametrize(
        "planted, x", [((8, 16, 7, 4, 3), 7), ((16, 30, 12, 3, 3), 11)]
    )
    def test_estimate_matches_exact_tail(self, planted, x):
        from nx_backbone._splitting import (
            _exact_upper_tail,
            _initial_particles,
            _splitting_tail,
        )

        R = _planted_pair(*planted)
        exact = _exact_upper_tail(R.sum(1), R.sum(0), 0, 1, x)
        assert exact < 1e-4  # far below a 1/(trials + 1) floor
        rng = np.random.default_rng(5)
        res = _splitting_tail(_initial_particles(R, 300, rng), 0, 1, x, rng=rng)
        assert res.levels[-1] == x and len(res.levels) >= 3
        assert res.resolved
        assert abs(res.pvalue - exact) < 3 * res.se
        assert 0 < res.se < res.pvalue

    def test_level_factor_and_advance_are_exact(self):
        """The two halves of a level step, against enumeration.

        Over all matrices of a level set, the mean one-trade probability of
        reaching the next level is exactly the conditional probability, and
        resampling by it plus the conditioned trade gives the uniform law on
        the next level set.
        """
        from nx_backbone._splitting import _advance, _Rand, _reach_probs

        states = _all_matrices([4, 4, 4, 3], [2, 2, 3, 3, 2, 3])
        counts = np.array([len(s[0] & s[1]) for s in states])
        for level, x in itertools.combinations(range(5), 2):
            L = np.flatnonzero(counts >= level)
            probs = [_reach_probs(states[k], 0, 1, level, x) for k in L]
            phi = np.array([np.mean(p) for p in probs])
            assert phi.mean() == pytest.approx(np.mean(counts[L] >= x), abs=1e-12)
        # Last pair: from {C >= 3} to {C >= 4}.
        target = np.flatnonzero(counts >= x)
        index = {states[k]: t for t, k in enumerate(target)}
        rng = np.random.default_rng(0)
        prng = _Rand(rng)
        draws = 12000
        freq = np.zeros(len(target))
        for t in rng.choice(len(L), size=draws, p=phi / phi.sum()):
            cur = [set(r) for r in states[L[t]]]
            _advance(cur, probs[t], 0, 1, x, [2, 3], prng)
            freq[index[tuple(frozenset(r) for r in cur)]] += 1
        expected = draws / len(target)
        chi2 = ((freq - expected) ** 2 / expected).sum()
        df = len(target) - 1
        assert abs(chi2 - df) < 5 * np.sqrt(2 * df)

    def test_sparse_pair_reaches_observed_count(self):
        """A level far rarer than 1 / particles is still reached (#152).

        P(C >= 3) = 2.8e-9 here, against 1.9e-5 for C >= 2, the last level
        that particles reached before: the estimate was then the tail of that
        lower count, thousands of times too large.
        """
        from nx_backbone._splitting import _exact_upper_tail

        R = _one_shared_block(24, 3)
        exact = _exact_upper_tail(R.sum(1), R.sum(0), 0, 1, 3)
        assert exact == pytest.approx(2.789e-9, rel=1e-3)
        for seed in range(3):
            H = nb.fdsm(
                R, trials=100, seed=seed, refine="splitting", refine_particles=300
            )
            e = H.edges[0, 1]
            assert e["fdsm_refined"]
            assert abs(np.log(e["fdsm_pvalue"] / exact)) < np.log(5)

    def test_unresolved_pairs_keep_floor(self):
        """Pairs that splitting cannot resolve keep their p-value and floor."""
        # With two particles, seed 0 never reaches the observed count.
        R = _one_shared_block(16, 3)
        plain = nb.fdsm(R, trials=200, seed=0)
        kw = {"refine": "splitting", "refine_particles": 2, "refine_moves": 1}
        with pytest.warns(RuntimeWarning, match=r"could not resolve 1 of 1 pair") as w:
            H = nb.fdsm(R, trials=200, seed=0, **kw)
        assert w[0].filename == __file__
        floor = 1 / 201
        assert plain.edges[0, 1]["fdsm_pvalue"] == floor
        assert H.edges[0, 1] == {**plain.edges[0, 1], "fdsm_refined": False}
        assert H.graph == {
            "fdsm_trials": 200,
            "fdsm_pvalue_floor": floor,
            "fdsm_refine": "splitting",
            "fdsm_refined_pairs": 0,
        }
        with pytest.warns(RuntimeWarning, match="no pair can be significant"):
            nb.threshold_filter(H, "fdsm_pvalue", floor)
        with pytest.warns(RuntimeWarning) as record:
            backbone_from_projection(
                R, method="fdsm", alpha=floor, trials=200, seed=0, **kw
            )
        assert len(record) == 2 and len(_floor_warnings(record)) == 1

    def test_floor_warning_silent_when_a_refined_pair_is_below(self, monkeypatch):
        """With some pairs resolved, "no pair can be significant" is false."""
        from nx_backbone import _splitting

        real = _splitting._refine_pairs

        def drop_last(*args, **kwargs):
            return tuple(a[:-1] for a in real(*args, **kwargs))

        monkeypatch.setattr(_splitting, "_refine_pairs", drop_last)
        kw = {"refine": "splitting", "refine_particles": 200, "trials": 20, "seed": 4}
        kw["refine_max_count"] = 10  # more pairs than (0, 1), the first one
        R = _planted_pair(10, 16, 7, 4, seed=3)
        with pytest.warns(RuntimeWarning) as record:
            H = nb.fdsm(R, **kw)
            nb.threshold_filter(H, "fdsm_pvalue", 0.05, mtc="holm")
            backbone_from_projection(R, method="fdsm", alpha=0.05, mtc="holm", **kw)
        assert H.graph["fdsm_pvalue_floor"] == 1 / 21
        assert H.edges[0, 1]["fdsm_pvalue"] < 1 / 21
        assert len(record) == 2
        assert all("could not resolve 1 of" in str(w.message) for w in record)

    def test_fdsm_refines_pairs_at_the_floor(self):
        R = _planted_pair(10, 16, 7, 4, seed=3)
        trials = 50
        plain = nb.fdsm(R, trials=trials, seed=4)
        H = nb.fdsm(R, trials=trials, seed=4, refine="splitting", refine_particles=200)
        assert H.graph == {
            "fdsm_trials": trials,
            "fdsm_refine": "splitting",
            "fdsm_refined_pairs": sum(d for *_, d in H.edges(data="fdsm_refined")),
        }
        assert list(H.edges) == list(plain.edges)
        n_refined = 0
        for u, v, d in H.edges(data=True):
            old = plain.edges[u, v]
            if d["fdsm_refined"]:
                n_refined += 1
                # Plain count at most 2 (p <= 3/51); the estimate is a probability.
                assert old["fdsm_pvalue"] <= 3 / (trials + 1)
                assert 0 < d["fdsm_pvalue"] <= d["fdsm_pvalue_upper"] <= 1
                assert 0 < d["fdsm_pvalue_se"] < d["fdsm_pvalue"]
            else:
                assert old["fdsm_pvalue"] > 3 / (trials + 1)
                assert d == {**old, "fdsm_refined": False}
        assert n_refined >= 1
        top = H.edges[0, 1]
        assert top["fdsm_refined"] and top["fdsm_pvalue"] < 1 / (trials + 1)
        # Reproducible, and the wrapper passes refine through without the
        # floor warning (Holm over 66 pairs would need trials >= 1320).
        again = nb.fdsm(
            R, trials=trials, seed=4, refine="splitting", refine_particles=200
        )
        assert dict(again.edges) == dict(H.edges)
        with warnings.catch_warnings(record=True) as record:
            warnings.simplefilter("always")
            W = backbone_from_projection(
                R,
                method="fdsm",
                alpha=0.05,
                mtc="holm",
                trials=trials,
                seed=4,
                refine="splitting",
                refine_particles=200,
            )
            nb.threshold_filter(H, "fdsm_pvalue", 0.05, mtc="holm")
        assert not _floor_warnings(record)
        assert W.graph == H.graph
        assert (0, 1) in W.edges and W.edges[0, 1] == top
        with pytest.warns(RuntimeWarning, match="no pair can be significant"):
            backbone_from_projection(
                R, method="fdsm", alpha=0.05, mtc="holm", trials=trials, seed=4
            )

    @pytest.mark.parametrize(
        "kw",
        [
            {"refine": "importance"},
            {"refine": "splitting", "signed": True},
            {"refine": "splitting", "refine_particles": 1},
            {"refine": "splitting", "refine_level_frac": 1.0},
            {"refine": "splitting", "refine_max_count": -1},
            {"refine": "splitting", "refine_moves": 0},
        ],
    )
    def test_invalid_refine_raises(self, kw):
        with pytest.raises(ValueError, match="refine"):
            nb.fdsm(_TWO_BLOCKS, trials=5, **kw)


# ---------------------------------------------------------------------------
# Fixed fill / row / column models
# ---------------------------------------------------------------------------


def _random_bipartite(n_agents, n_artifacts, density, seed):
    rng = np.random.default_rng(seed)
    R = (rng.random((n_agents, n_artifacts)) < density).astype(int)
    B = nx.Graph()
    agents = [f"a{i}" for i in range(n_agents)]
    artifacts = [f"f{k}" for k in range(n_artifacts)]
    B.add_nodes_from(agents)
    B.add_nodes_from(artifacts)
    B.add_edges_from((agents[i], artifacts[k]) for i, k in zip(*np.nonzero(R)))
    return B, agents, artifacts, R


@pytest.mark.parametrize("signed", [False, True])
@pytest.mark.parametrize("shape", [(4, 5), (3, 0)])
def test_sdsm_and_fdsm_score_every_pair_of_an_edgeless_matrix(shape, signed):
    """``sdsm`` used to return no pairs at all (#152)."""
    M = np.zeros(shape, dtype=int)
    pairs = list(itertools.combinations(range(shape[0]), 2))
    S = nb.sdsm(M, signed=signed)
    F = nb.fdsm(M, trials=5, signed=signed)
    assert sorted(S.edges) == sorted(F.edges) == pairs
    for e in pairs:
        assert S.edges[e]["sdsm_pvalue"] == F.edges[e]["fdsm_pvalue"] == 1.0
        assert S.edges[e]["weight"] == 0.0
        assert S.edges[e].get("sign") == F.edges[e].get("sign")


def test_label_order_does_not_depend_on_hashing():
    """Labels with equal ``str`` keep the graph's order (#152)."""
    script = (
        "import networkx as nx, nx_backbone as nb\n"
        "A = [1, '1', 2, '2', 3, '3', 4, '4']\n"
        "B = nx.Graph((a, f'z{(i * j) % 7}') for i, a in enumerate(A)"
        " for j in range(1, 4))\n"
        "print(nb.bicm(B, A, return_labels=True)[1])\n"
    )
    seen = set()
    for hash_seed in ("1", "2", "3", "4"):
        out = subprocess.run(
            [sys.executable, "-c", script],
            env={**os.environ, "PYTHONHASHSEED": hash_seed},
            capture_output=True,
            text=True,
            check=True,
        )
        seen.add(out.stdout.strip())
    assert seen == {"[1, '1', 2, '2', 3, '3', 4, '4']"}


class TestFixedModels:
    def test_fixedfill_pmf_matches_enumeration(self):
        for na, nf, T in [(3, 3, 4), (4, 3, 7), (3, 4, 5), (2, 4, 6), (4, 4, 3)]:
            counts = np.zeros(nf + 1)
            for cells in itertools.combinations(range(na * nf), T):
                M = np.zeros(na * nf, dtype=int)
                M[list(cells)] = 1
                M = M.reshape(na, nf)
                counts[M[0] @ M[1]] += 1
            np.testing.assert_allclose(
                bp._fixedfill_pmf(na, nf, T),
                counts / counts.sum(),
                atol=1e-12,
                err_msg=f"{(na, nf, T)}",
            )

    def test_fixedfill_pvalues(self):
        B, agents, _, R = _random_bipartite(3, 4, 0.5, seed=2)
        pmf = bp._fixedfill_pmf(3, 4, int(R.sum()))
        H = nb.fixedfill(B, agents, alpha=None, signed=False)
        obs = R @ R.T
        for i, j in itertools.combinations(range(3), 2):
            assert H[agents[i]][agents[j]]["fixedfill_pvalue"] == pytest.approx(
                pmf[obs[i, j] :].sum()
            )

    def test_fixedcol_matches_enumeration(self):
        # Columns: x={a,b}, y={a,b}, z={a,c,d}, w={b,c}
        B = nx.Graph()
        cols = {"x": "ab", "y": "ab", "z": "acd", "w": "bc"}
        for f, members in cols.items():
            B.add_edges_from((a, f) for a in members)
        agents = ["a", "b", "c", "d"]
        counts = np.zeros(len(cols) + 1)
        combos = [list(itertools.combinations(range(4), len(m))) for m in cols.values()]
        for choice in itertools.product(*combos):
            counts[sum(1 for ch in choice if 0 in ch and 1 in ch)] += 1
        pmf = counts / counts.sum()
        H = nb.fixedcol(B, agents, alpha=None, signed=False)
        assert H["a"]["b"]["fixedcol_pvalue"] == pytest.approx(pmf[2:].sum())
        Hs = nb.fixedcol(B, agents, alpha=None, signed=True)
        assert Hs["a"]["b"]["fixedcol_pvalue"] == pytest.approx(
            min(1.0, 2 * min(pmf[2:].sum(), pmf[:3].sum()))
        )

    def test_fixedrow_matches_hypergeometric(self):
        B, agents, _, R = _random_bipartite(6, 8, 0.4, seed=5)
        H = nb.fixedrow(B, agents, alpha=None)
        obs = R @ R.T
        d = R.sum(axis=1)
        for i, j in itertools.combinations(range(6), 2):
            expected = stats.hypergeom.sf(obs[i, j] - 1, 8, d[i], d[j])
            assert H[agents[i]][agents[j]]["fixedrow_pvalue"] == pytest.approx(expected)


# ---------------------------------------------------------------------------
# Agent-set inference
# ---------------------------------------------------------------------------


class TestAgentInference:
    def test_disconnected_inference_ambiguous(self):
        B = nx.Graph([("a", "x"), ("b", "x"), ("c", "y"), ("d", "y")])
        with pytest.raises(nx.AmbiguousSolution):
            nb.backbone_from_projection(B, method="fixedrow")

    def test_inference_uses_bipartite_attribute(self):
        B = nx.Graph([("a", "x"), ("b", "x"), ("c", "y"), ("d", "y")])
        nx.set_node_attributes(B, {n: 0 if n in "abcd" else 1 for n in B}, "bipartite")
        H = nb.backbone_from_projection(B, method="fixedrow", alpha=1.0)
        assert set(H.nodes()) == {"a", "b", "c", "d"}

    def test_inference_connected_graph(self, bipartite_graph):
        H = nb.backbone_from_projection(bipartite_graph, method="fixedrow", alpha=1.0)
        assert set(H.nodes()) in ({1, 2, 3}, {"a", "b", "c"})


# ---------------------------------------------------------------------------
# Wrapper thresholding
# ---------------------------------------------------------------------------


class TestWrapperThresholding:
    def test_threshold_consistent_across_methods(
        self, davis_southern_women_graph, davis_women_nodes
    ):
        B, women = davis_southern_women_graph, davis_women_nodes
        alpha = 0.2
        failures = []
        for method in ("sdsm", "fdsm", "fixedfill", "fixedrow", "fixedcol"):
            kw = {"trials": 100, "seed": 4} if method == "fdsm" else {}
            attr = f"{method}_pvalue"
            for signed in (False, True):
                case = f"{method} signed={signed}"
                H = nb.backbone_from_projection(
                    B, women, method=method, alpha=alpha, signed=signed, **kw
                )
                if not all(d[attr] < alpha for *_, d in H.edges(data=True)):
                    failures.append(f"{case}: kept a p-value >= alpha")
                if signed and not all(
                    d["sign"] in (-1, 1) for *_, d in H.edges(data=True)
                ):
                    failures.append(f"{case}: sign not in (-1, 1)")
                # Same set as scoring every pair and thresholding by hand.
                scored = _score_all(method, B, women, signed=signed, **kw)
                expected = {
                    frozenset((u, v))
                    for u, v, p in scored.edges(data=attr)
                    if p < alpha
                }
                if {frozenset(e) for e in H.edges()} != expected:
                    failures.append(f"{case}: differs from thresholding by hand")
                if H.number_of_edges() >= len(women) * (len(women) - 1) // 2:
                    failures.append(f"{case}: kept every pair")
        assert not failures, "\n".join(failures)

    def test_mtc_forwarded(self, davis_southern_women_graph, davis_women_nodes):
        alpha = 0.3
        for method in ("sdsm", "fixedrow"):
            scored = _score_all(method, davis_southern_women_graph, davis_women_nodes)
            attr = f"{method}_pvalue"
            edges = list(scored.edges(data=attr))
            adjusted = nb.adjust_pvalues([p for *_, p in edges], "bonferroni")
            expected = {
                frozenset((u, v)) for (u, v, _), q in zip(edges, adjusted) if q < alpha
            }
            H = nb.backbone_from_projection(
                davis_southern_women_graph,
                davis_women_nodes,
                method=method,
                alpha=alpha,
                mtc="bonferroni",
            )
            assert {frozenset(e) for e in H.edges()} == expected, method

    def test_backbone_auto_dispatch_thresholds(self, davis_southern_women_graph):
        H = nb.backbone(davis_southern_women_graph, alpha=0.1)
        assert all(d["sdsm_pvalue"] < 0.1 for *_, d in H.edges(data=True))
        assert H.number_of_edges() < 153


# ---------------------------------------------------------------------------
# High-level wrappers
# ---------------------------------------------------------------------------


def test_backbone_from_projection_sdsm_with_custom_projection(
    davis_southern_women_graph, davis_women_nodes
):
    backbone_graph = backbone_from_projection(
        davis_southern_women_graph,
        davis_women_nodes,
        method="sdsm",
        alpha=0.5,
        projection="ycn",
    )
    scored = sdsm(davis_southern_women_graph, davis_women_nodes, projection="ycn")
    expected = {
        frozenset((u, v)) for u, v, p in scored.edges(data="sdsm_pvalue") if p < 0.5
    }
    assert backbone_graph.number_of_nodes() == len(davis_women_nodes)
    assert {frozenset(e) for e in backbone_graph.edges()} == expected
    assert expected
    for _, _, data in backbone_graph.edges(data=True):
        assert data["sdsm_pvalue"] < 0.5
        assert "weight" in data


def test_backbone_from_weighted_dispatch(weighted_triangle):
    backbone_graph = backbone_from_weighted(
        weighted_triangle, method="disparity", alpha=1.0
    )
    assert backbone_graph.number_of_nodes() == weighted_triangle.number_of_nodes()
    with pytest.raises(ValueError):
        backbone_from_weighted(weighted_triangle, method="global")


class TestWeightedMissingAsZero:
    """``backbone_from_weighted(missing_as_zero=...)`` (Backbone 3.0, #26)."""

    @pytest.fixture
    def two_pairs(self):
        # T = 41; strengths a=21, b=20, c=21, d=20.  Absent: a-d, b-c, b-d.
        G = nx.Graph()
        G.add_weighted_edges_from([("a", "b", 20), ("c", "d", 20), ("a", "c", 1)])
        return G

    @staticmethod
    def _zeros(H):
        return {
            tuple(sorted((u, v))): d["sign"]
            for u, v, d in H.edges(data=True)
            if d["weight"] == 0
        }

    def test_default_returns_no_absent_pairs(self, two_pairs):
        for method in ("disparity", "mlf", "lans"):
            H = backbone_from_weighted(two_pairs, method=method, signed=True)
            assert self._zeros(H) == {}
            assert set(map(frozenset, H.edges())) <= set(
                map(frozenset, two_pairs.edges())
            )

    def test_mlf_keeps_significantly_weak_absent_pairs(self, two_pairs):
        # Two-sided p-values 2 (1 - p)^41: a-d and b-c 0.00841, b-d 0.0111.
        H = backbone_from_weighted(
            two_pairs, method="mlf", signed=True, missing_as_zero=True
        )
        assert self._zeros(H) == {("a", "d"): -1, ("b", "c"): -1, ("b", "d"): -1}
        # The absent pairs join the Bonferroni family (6 tests, not 3), and
        # 6 * 0.00841 > 0.05.
        H = backbone_from_weighted(
            two_pairs, method="mlf", signed=True, missing_as_zero=True, mtc="bonferroni"
        )
        assert self._zeros(H) == {}

    def test_disparity_and_lans_keep_every_testable_absent_pair(self, two_pairs):
        # A weight of 0 has lower tail 0 under both nulls (as in R).
        H = backbone_from_weighted(
            two_pairs, method="lans", signed=True, missing_as_zero=True
        )
        assert self._zeros(H) == {("a", "d"): -1, ("b", "c"): -1, ("b", "d"): -1}
        # For the disparity filter b and d both have degree 1 and cannot
        # reject the null; a and c have degree 2.
        H = backbone_from_weighted(
            two_pairs, method="disparity", signed=True, missing_as_zero=True
        )
        assert self._zeros(H) == {("a", "d"): -1, ("b", "c"): -1}

    def test_backbone_dispatch_forwards_flag(self, two_pairs):
        from nx_backbone import backbone

        H = backbone(two_pairs, method="mlf", signed=True, missing_as_zero=True)
        assert len(self._zeros(H)) == 3

    def test_global_rejects_missing_as_zero(self, two_pairs):
        with pytest.raises(ValueError, match="missing_as_zero"):
            backbone_from_weighted(
                two_pairs, method="global", threshold=1, missing_as_zero=True
            )

    def test_strongest_n_ties_rejects_missing_as_zero(self, two_pairs):
        with pytest.raises(ValueError, match="missing_as_zero"):
            backbone_from_weighted(
                two_pairs, method="strongest_n_ties", missing_as_zero=True
            )


@pytest.mark.parametrize(
    "kw",
    [
        {"method": "disparity", "alhpa": 1e-9},
        {"method": "disparity", "unit": 2},
        {"method": "polya_filter", "unit": 2},
        {"method": "mlf", "threshold": 2},
        {"method": "global", "threshold": 2, "seed": 1},
        {"method": "global", "threshold": 2, "n": 1},
        {"method": "disparity", "rule": "both"},
        {"method": "strongest_n_ties", "threshold": 2},
        {"method": "strongest_n_ties", "nn": 2},
    ],
)
@pytest.mark.parametrize("wrapper", [backbone_from_weighted, nb.backbone])
def test_backbone_from_weighted_rejects_unused_arguments(
    weighted_triangle, wrapper, kw
):
    """They used to be ignored, giving the default result (#152)."""
    unused = [k for k in kw if k not in ("method", "threshold")] or ["threshold"]
    with pytest.raises(TypeError, match=f"unexpected keyword.*'{unused[0]}'"):
        wrapper(weighted_triangle, **kw)


@pytest.mark.parametrize("wrapper", [backbone_from_weighted, nb.backbone])
def test_backbone_from_weighted_strongest_n_ties(les_miserables_weighted, wrapper):
    D = nx.gnp_random_graph(15, 0.4, seed=1, directed=True)
    nx.set_edge_attributes(D, {e: i % 7 for i, e in enumerate(D.edges)}, "weight")
    for G in (les_miserables_weighted, D):
        for kw in ({}, {"n": 3}, {"rule": "both"}, {"n": 3, "rule": "both"}):
            scored = nb.strongest_n_ties(G, **kw)
            expected = nb.boolean_filter(scored, "strongest_n_ties_keep")
            got = wrapper(G, method="strongest_n_ties", **kw)
            assert nx.utils.graphs_equal(got, expected), kw
    with pytest.raises(ValueError, match="rule must be"):
        wrapper(G, method="strongest_n_ties", rule="mutual")
    with pytest.raises(ValueError, match="n must be"):
        wrapper(G, method="strongest_n_ties", n=0)


def test_backbone_from_weighted_passes_the_backend_on(les_miserables_weighted):
    G = les_miserables_weighted
    expected = nb.backbone_from_weighted(G, "disparity")
    H = nb.backbone_from_weighted(G, "disparity", backend="networkx")
    assert dict(H.edges) == dict(expected.edges)
    with pytest.raises(ImportError, match="no_such_backend"):
        nb.backbone_from_weighted(G, "disparity", backend="no_such_backend")


def _weighted_scorers_with_pvalues():
    """Function names of the weighted scorers with p-values and no other input."""
    for name, entry in nb.describe.METHODS.items():
        key = nb.describe.SCORE_KEYS.get(name, "")
        if entry.kind == "weighted" and key.endswith("_pvalue"):
            params = inspect.signature(getattr(nb, name)).parameters.values()
            required = [p for p in params if p.default is p.empty]
            if [p.name for p in required if p.kind is not p.VAR_KEYWORD] == ["G"]:
                yield name, key


@pytest.mark.parametrize("wrapper", [backbone_from_weighted, nb.backbone])
def test_backbone_from_weighted_covers_every_pvalue_method(
    les_miserables_weighted, wrapper
):
    """By function name, with the method's own options (#202)."""
    names = dict(_weighted_scorers_with_pvalues())
    assert len(names) >= 10
    options = {
        "disparity_filter": {"a": "ml"},
        "polya_filter": {"a": 1.0},
        "glab_filter": {"c": 0.2},
        "gloss_filter": {"resolution": 2},
    }
    D = nx.gnp_random_graph(12, 0.6, seed=1, directed=True)
    nx.set_edge_attributes(D, {e: 1 + i % 9 for i, e in enumerate(D.edges)}, "weight")
    for name, key in names.items():
        G = D if name == "direction_filter" else les_miserables_weighted
        func = getattr(nb, name)
        own = options.get(name, {"unit": 0.5})
        if name == "lans_filter":
            own = {}
        for kw in ({}, own):
            scored = func(G, **kw)
            for mtc in ("none", "bh"):
                expected = nb.threshold_filter(scored, key, 0.3, mtc=mtc)
                got = wrapper(G, method=name, alpha=0.3, mtc=mtc, **kw)
                assert nx.utils.graphs_equal(got, expected), (name, kw, mtc)
            assert expected.number_of_edges() < G.number_of_edges(), name
        for option in ("signed", "missing_as_zero"):
            if option in inspect.signature(func).parameters:
                scored = func(G, **{option: True})
                expected = nb.threshold_filter(scored, key, 0.05)
                got = wrapper(G, method=name, **{option: True})
                assert nx.utils.graphs_equal(got, expected), (name, option)
            else:
                with pytest.raises(ValueError, match=f"{name}.*{option}=True"):
                    wrapper(G, method=name, **{option: True})


def test_backbone_from_weighted_multigraph_auto_collapse():
    G = nx.MultiGraph()
    G.add_edge(0, 1, edge_type="a")
    G.add_edge(0, 1, edge_type="b")
    G.add_edge(0, 1, edge_type="b")
    G.add_edge(1, 2, edge_type="a")
    backbone_graph = backbone_from_weighted(
        G, method="global", threshold=2, edge_type_attr="edge_type"
    )
    assert backbone_graph.number_of_edges() == 1
    assert backbone_graph.has_edge(0, 1)


def test_backbone_from_weighted_multidigraph_auto_collapse():
    G = nx.MultiDiGraph()
    G.add_edge(0, 1)
    G.add_edge(0, 1)
    G.add_edge(1, 0)
    backbone_graph = backbone_from_weighted(G, method="global", threshold=2)
    assert isinstance(backbone_graph, nx.DiGraph)
    assert list(backbone_graph.edges()) == [(0, 1)]


def test_backbone_refuses_a_method_that_is_not_text():
    for data in (nx.path_graph(3), np.eye(3)):
        with pytest.raises(ValueError, match="Unknown method 123"):
            nb.backbone(data, method=123)


def test_backbone_from_unweighted_dispatch(karate):
    backbone_graph = backbone_from_unweighted(karate, method="lspar", s=0.5)
    assert backbone_graph.number_of_nodes() == karate.number_of_nodes()


def test_backbone_dispatch(
    davis_southern_women_graph, davis_women_nodes, weighted_triangle
):
    proj_backbone = backbone(
        davis_southern_women_graph,
        method="sdsm",
        agent_nodes=davis_women_nodes,
        alpha=0.5,
    )
    weighted_backbone = backbone(weighted_triangle, method="disparity", alpha=1.0)
    assert set(proj_backbone.nodes()).issubset(set(davis_women_nodes))
    assert weighted_backbone.number_of_nodes() == weighted_triangle.number_of_nodes()

    with pytest.raises(ValueError):
        backbone(weighted_triangle, method="not_a_method")


class TestSignedProjections:
    # Signed fixed models and the wrapper are covered by TestWrapperThresholding.

    def test_sdsm_signed_adds_sign(self, davis_southern_women_graph, davis_women_nodes):
        H = sdsm(davis_southern_women_graph, agent_nodes=davis_women_nodes, signed=True)
        assert {d["sign"] for _, _, d in H.edges(data=True)} == {-1, 1}
        assert all(0.0 <= d["sdsm_pvalue"] <= 1.0 for _, _, d in H.edges(data=True))
        H = sdsm(davis_southern_women_graph, agent_nodes=davis_women_nodes)
        assert all("sign" not in d for _, _, d in H.edges(data=True))

    def test_fdsm_signed_deterministic(
        self, davis_southern_women_graph, davis_women_nodes
    ):
        kw = {
            "agent_nodes": davis_women_nodes,
            "trials": 200,
            "seed": 7,
            "signed": True,
        }
        a = fdsm(davis_southern_women_graph, **kw)
        b = fdsm(davis_southern_women_graph, **kw)
        assert all("sign" in d for _, _, d in a.edges(data=True))
        assert {(u, v): d["sign"] for u, v, d in a.edges(data=True)} == {
            (u, v): d["sign"] for u, v, d in b.edges(data=True)
        }

    def test_tied_tails_are_signed_negative(self):
        # Agent a uses every artifact, so its co-occurrence with any agent is
        # that agent's degree under the null as well: both tails are exactly
        # 1 (fdsm: every sample is >= and <= the observed count).  A tie
        # upper == lower is signed -1, as in R backbone (#59).
        B = nx.Graph()
        B.add_nodes_from("abc", bipartite=0)
        B.add_nodes_from([1, 2, 3, 4], bipartite=1)
        B.add_edges_from([("a", 1), ("a", 2), ("a", 3), ("a", 4)])
        B.add_edges_from([("b", 1), ("b", 2), ("c", 3)])
        for model in ("fixedrow", "fdsm"):
            kw = {"trials": 50, "seed": 1} if model == "fdsm" else {}
            H = _score_all(model, B, "abc", signed=True, **kw)
            for other in "bc":
                assert H["a"][other][f"{model}_pvalue"] == 1.0, model
                assert H["a"][other]["sign"] == -1, model

    def test_fixedrow_symmetric_null_is_an_exact_tie(self):
        # b and d each use 2 of the 4 artifacts, so their co-occurrence is
        # hypergeometric and symmetric about its mean 2 * 2 / 4 = 1, which is
        # the observed count: P(X >= 1) == P(X <= 1) in exact arithmetic.
        B = nx.Graph()
        B.add_nodes_from("bde", bipartite=0)
        B.add_nodes_from([1, 2, 3, 4], bipartite=1)
        B.add_edges_from([("b", 1), ("b", 2), ("d", 1), ("d", 3), ("e", 4)])
        B.add_edges_from([("e", 3), ("e", 2)])
        H = nb.fixedrow(B, "bde", alpha=None, signed=True)
        assert (H["b"]["d"]["fixedrow_pvalue"], H["b"]["d"]["sign"]) == (1.0, -1)
        # The tails do not depend on the order of the agents.
        R = nb.fixedrow(B, "edb", alpha=None, signed=True)
        assert {frozenset(e): d for e, d in H.edges.items()} == {
            frozenset(e): d for e, d in R.edges.items()
        }


class TestSDSMEdgeConstraints:
    def test_constraints_change_null(
        self, davis_southern_women_graph, davis_women_nodes
    ):
        B = davis_southern_women_graph
        women = davis_women_nodes
        artifacts = sorted(
            (n for n, d in B.nodes(data=True) if d["bipartite"] == 1), key=str
        )
        present = next((women[0], f) for f in artifacts if B.has_edge(women[0], f))
        absent = next((women[0], f) for f in artifacts if not B.has_edge(women[0], f))

        base = sdsm(B, agent_nodes=women)
        prohibited = sdsm(B, agent_nodes=women, prohibited=[absent])
        required = sdsm(B, agent_nodes=women, required=[present])

        diff_pro = sum(
            1
            for u, v, d in prohibited.edges(data=True)
            if abs(d["sdsm_pvalue"] - base[u][v]["sdsm_pvalue"]) > 1e-9
        )
        diff_req = sum(
            1
            for u, v, d in required.edges(data=True)
            if abs(d["sdsm_pvalue"] - base[u][v]["sdsm_pvalue"]) > 1e-9
        )
        assert diff_pro > 0 and diff_req > 0

    def test_constraints_compose_with_signed(
        self, davis_southern_women_graph, davis_women_nodes
    ):
        artifact = next(n for n in davis_southern_women_graph[davis_women_nodes[0]])
        H = sdsm(
            davis_southern_women_graph,
            agent_nodes=davis_women_nodes,
            signed=True,
            required=[(davis_women_nodes[0], artifact)],
        )
        assert all("sign" in d for _, _, d in H.edges(data=True))


# ---------------------------------------------------------------------------
# Projection formulas (issue #13): hand-computed values and sources
# ---------------------------------------------------------------------------

# Agents A, B, C; artifact x = {A, B, C} (degree 3), y = {A, B} (degree 2),
# z = {A} (degree 1).  Agent degrees: A = 3, B = 2, C = 1; |E| = 6.
TINY_EDGES = [("A", "x"), ("B", "x"), ("C", "x"), ("A", "y"), ("B", "y"), ("A", "z")]
TINY_AGENTS = ["A", "B", "C"]
TINY_EXPECTED = {
    # |Γ(u) ∩ Γ(v)|
    "simple": {"AB": 2.0, "AC": 1.0, "BC": 1.0},
    # Σ 1/d(z): AB = 1/3 + 1/2, AC = BC = 1/3
    "hyper": {"AB": 5 / 6, "AC": 1 / 3, "BC": 1 / 3},
    # Newman: Σ 1/(d(z) - 1): AB = 1/2 + 1, AC = BC = 1/2
    "newman": {"AB": 3 / 2, "AC": 1 / 2, "BC": 1 / 2},
    # mean of (1/d(u)) Σ 1/d(z) and (1/d(v)) Σ 1/d(z):
    # AB = (5/18 + 5/12) / 2, AC = (1/9 + 1/3) / 2, BC = (1/6 + 1/3) / 2
    "probs": {"AB": 25 / 72, "AC": 2 / 9, "BC": 1 / 4},
    # π = d / |E| = (1/2, 1/3, 1/6); π_u T_uv = hyper / 6
    "ycn": {"AB": 5 / 36, "AC": 1 / 18, "BC": 1 / 18},
}
TINY_PROBS_DIRECTED = {
    ("A", "B"): 5 / 18,
    ("B", "A"): 5 / 12,
    ("A", "C"): 1 / 9,
    ("C", "A"): 1 / 3,
    ("B", "C"): 1 / 6,
    ("C", "B"): 1 / 3,
}


def _tiny():
    return nx.Graph(TINY_EDGES)


def test_projection_hand_computed():
    for method, expected in TINY_EXPECTED.items():
        P = bipartite_projection(_tiny(), TINY_AGENTS, method=method)
        got = {"".join(sorted((u, v))): w for u, v, w in P.edges(data="weight")}
        assert got == pytest.approx(expected, rel=1e-12), method


def test_backbone_from_projection_warns_about_weight():
    B = nx.davis_southern_women_graph()
    expected = backbone_from_projection(B)
    with pytest.warns(DeprecationWarning, match="weight has no effect") as caught:
        H = backbone_from_projection(B, weight="w")
    assert caught[0].filename == __file__
    assert set(H.edges) == set(expected.edges)


def test_projection_functions_match_dispatch():
    B = _tiny()
    for func, kw, method in [
        (simple_projection, {}, "simple"),
        (hyper_projection, {}, "hyper"),
        (hyper_projection, {"newman": True}, "newman"),
        (probs_projection, {}, "probs"),
        (ycn_projection, {}, "ycn"),
    ]:
        got = _weights(func(B, TINY_AGENTS, **kw))
        assert got == _weights(bipartite_projection(B, TINY_AGENTS, method=method))


def test_probs_directed_hand_computed():
    P = probs_projection(_tiny(), TINY_AGENTS, directed=True)
    got = {(u, v): w for u, v, w in P.edges(data="weight")}
    assert got == pytest.approx(TINY_PROBS_DIRECTED, rel=1e-12)
    # Each row is a two-step random walk: with the return to u it sums to 1.
    artifact_degrees = {"A": (3, 2, 1), "B": (3, 2), "C": (3,)}
    for u, d in zip("ABC", (3, 2, 1)):
        back = sum(1 / (d * k) for k in artifact_degrees[u])
        out = sum(w for (s, _), w in got.items() if s == u)
        assert out + back == pytest.approx(1.0)


def test_probs_matches_yildirim_coscia_example():
    # Yildirim & Coscia (2014): a1 = {b1, b4, b5}, a2 = {b1, b3}, no other
    # links.  ProbS s(a1, a2) = 1/4 (the share of a2's resource reaching a1)
    # and HeatS s(a1, a2) = 1/6 (the share of a1's resource reaching a2).
    B = nx.Graph([("a1", "b1"), ("a1", "b4"), ("a1", "b5"), ("a2", "b1"), ("a2", "b3")])
    P = probs_projection(B, ["a1", "a2"], directed=True)
    assert P["a2"]["a1"]["weight"] == pytest.approx(1 / 4)
    assert P["a1"]["a2"]["weight"] == pytest.approx(1 / 6)


def test_ycn_directed_is_stationary_flow():
    # π_u T_uv with T the ProbS transition matrix including returns.
    P = ycn_projection(_tiny(), TINY_AGENTS, directed=True)
    pi = {"A": 1 / 2, "B": 1 / 3, "C": 1 / 6}
    for (u, v), t in TINY_PROBS_DIRECTED.items():
        assert P[u][v]["weight"] == pytest.approx(pi[u] * t, rel=1e-12)


def test_ycn_is_exact_on_slowly_mixing_graph():
    """Power iteration stopped 26% off here, without a warning (#152)."""
    B = nx.path_graph(401)
    B.add_edges_from((0, 1000 + i) for i in range(20))
    agents = list(range(0, 401, 2))
    ycn = _weights(ycn_projection(B, agents))
    hyper = _weights(hyper_projection(B, agents))
    E = B.number_of_edges()
    assert ycn == pytest.approx({e: w / E for e, w in hyper.items()}, rel=1e-12)
    D = ycn_projection(B, agents, directed=True)
    for u, v, w in D.edges(data="weight"):
        assert w == pytest.approx(D[v][u]["weight"], rel=1e-12)


@pytest.mark.parametrize("directed", [False, True])
def test_ycn_equals_eigen_solution_on_disconnected_graphs(directed):
    """Against the limit of the walk from a dense eigendecomposition."""
    rng = np.random.default_rng(0)
    several = 0
    for _ in range(40):
        shape = rng.integers(2, 12, size=2)
        R = (rng.random(shape) < rng.uniform(0.05, 0.5)).astype(int)
        n, deg, d = len(R), R.sum(axis=1), R.sum(axis=0)
        linked = deg > 0
        T = np.eye(n)
        T[linked] = ((R / np.maximum(d, 1)) @ R.T)[linked] / deg[linked, None]
        # S is symmetric, and its eigenvectors at eigenvalue 1 give T^k, k -> oo.
        s = np.sqrt(np.maximum(deg, 1))
        S = s[:, None] * T / s
        vals, vecs = np.linalg.eigh((S + S.T) / 2)
        V = vecs[:, vals > 1 - 1e-9]
        several += V.shape[1] > 1
        pi = np.full(n, 1 / n) @ ((V @ V.T) * s / s[:, None])
        U = np.where(linked[:, None], pi[:, None] * T, 0.0)
        np.fill_diagonal(U, 0.0)
        if not directed:
            U = (U + U.T) / 2
        P = ycn_projection(R, directed=directed)
        W = nx.to_numpy_array(P, nodelist=range(n))
        np.testing.assert_allclose(W, U, rtol=0, atol=1e-14)
    assert several > 10


def test_ycn_equals_hyper_over_edges_on_connected_graph(
    davis_southern_women_graph, davis_women_nodes
):
    B = davis_southern_women_graph
    ycn = _weights(ycn_projection(B, davis_women_nodes))
    hyper = _weights(hyper_projection(B, davis_women_nodes))
    E = B.number_of_edges()
    assert ycn == pytest.approx({e: w / E for e, w in hyper.items()}, rel=1e-9)


def test_ycn_disconnected_components_scaled_by_agent_share():
    # Two components; power iteration from the uniform vector keeps each
    # component's share of agents: π_u = (n_c / n) d(u) / |E_c|.
    B = nx.Graph([("a", "x"), ("b", "x"), ("c", "y"), ("d", "y"), ("e", "y")])
    P = ycn_projection(B, ["a", "b", "c", "d", "e"])
    assert P["a"]["b"]["weight"] == pytest.approx((2 / 5) * (1 / 2) / 2)
    assert P["c"]["d"]["weight"] == pytest.approx((3 / 5) * (1 / 3) / 3)


def _bare(B):
    """*B* without node or graph attributes.

    NetworkX's projections copy them into the result but do not declare that
    to the dispatcher, which fails the ``NETWORKX_TEST_BACKEND`` harness's
    result comparison.  Only the edge weights are compared here.
    """
    return nx.Graph(B.edges())


def test_simple_equals_networkx_weighted_projection(
    davis_southern_women_graph, davis_women_nodes
):
    B = davis_southern_women_graph
    ours = _weights(simple_projection(B, davis_women_nodes))
    theirs = _weights(
        nx.bipartite.weighted_projected_graph(_bare(B), davis_women_nodes)
    )
    assert ours == theirs


def test_newman_equals_networkx_collaboration_projection(
    davis_southern_women_graph, davis_women_nodes
):
    B = davis_southern_women_graph
    ours = _weights(hyper_projection(B, davis_women_nodes, newman=True))
    theirs = _weights(
        nx.bipartite.collaboration_weighted_projected_graph(_bare(B), davis_women_nodes)
    )
    assert ours == pytest.approx(theirs, rel=1e-12)
    for alias in ("newman", "collaboration"):
        got = _weights(bipartite_projection(B, davis_women_nodes, method=alias))
        assert got == pytest.approx(theirs, rel=1e-12)


def test_hyper_differs_from_newman(davis_southern_women_graph, davis_women_nodes):
    # Coscia & Rossi's 1/d(z) and Newman's 1/(d(z) - 1) differ on every pair.
    B = davis_southern_women_graph
    hyper = _weights(hyper_projection(B, davis_women_nodes))
    newman = _weights(hyper_projection(B, davis_women_nodes, newman=True))
    assert hyper.keys() == newman.keys()
    assert all(hyper[e] < newman[e] for e in hyper)
    pair = frozenset(("Olivia Carleton", "Sylvia Avondale"))
    assert hyper[pair] == pytest.approx(1 / 12)
    assert newman[pair] == pytest.approx(1 / 11)


def test_scorers_accept_newman_projection(
    davis_southern_women_graph, davis_women_nodes
):
    B, women = davis_southern_women_graph, davis_women_nodes
    expected = _weights(hyper_projection(B, women, newman=True))
    got = _weights(sdsm(B, women, projection="newman"))
    assert got == {e: pytest.approx(expected.get(e, 0.0)) for e in got}


def test_directed_symmetric_projection_raises():
    for method in ("simple", "hyper", "newman"):
        with pytest.raises(ValueError, match="directed"):
            bipartite_projection(_tiny(), TINY_AGENTS, method=method, directed=True)


# ---------------------------------------------------------------------------
# Sparse end-to-end implementation (issue #30): dense reference
# ---------------------------------------------------------------------------


def _dense_tails(method, R, **kw):
    """Pre-sparse dense implementation: tails for np.triu_indices pairs."""
    na, nf = R.shape
    iu, ju = np.triu_indices(na, 1)
    k = (R @ R.T)[iu, ju]
    if method == "sdsm":
        P = bp._bicm_fit(R)
        return bp._pairwise_pb_tails(P, k, method=kw["pvalue_method"], need_lower=True)
    if method == "fixedfill":
        return bp._pmf_tails(bp._fixedfill_pmf(na, nf, int(R.sum())), k)
    if method == "fixedcol":
        c = R.sum(axis=0).astype(float)
        pmf = bp._poisson_binomial_pmf(np.clip(c * (c - 1) / (na * (na - 1)), 0, 1))
        return bp._pmf_tails(pmf, k)
    if method == "fixedrow":
        d = R.sum(axis=1)
        # Smaller degree first; a symmetric law observed at its mean is a tie.
        lo, hi = np.minimum(d[iu], d[ju]), np.maximum(d[iu], d[ju])
        upper = stats.hypergeom.sf(k - 1, nf, lo, hi)
        tie = ((2 * lo == nf) | (2 * hi == nf)) & (k * nf == lo * hi)
        return upper, np.where(tie, upper, stats.hypergeom.cdf(k, nf, lo, hi))
    if method == "fdsm":
        rng = np.random.default_rng(kw["seed"])
        exceed = np.zeros(len(iu), dtype=np.int64)
        below = np.zeros(len(iu), dtype=np.int64)
        for S in bp._fdsm_samples(R, kw["trials"], rng):
            co = (S @ S.T)[iu, ju]
            exceed += co >= k
            below += co <= k
        return (exceed + 1) / (kw["trials"] + 1), (below + 1) / (kw["trials"] + 1)
    raise AssertionError(method)


def _dense_weights(R, method):
    """Pre-sparse dense projection weight matrix (undirected)."""
    if method == "simple":
        W = (R @ R.T).astype(float)
    else:
        d = R.sum(axis=0).astype(float)
        H = (R * np.divide(1.0, d, out=np.zeros_like(d), where=d > 0)) @ R.T
        deg = R.sum(axis=1).astype(float)
        T = np.divide(H, deg[:, None], out=np.zeros_like(H), where=deg[:, None] > 0)
        if method == "hyper":
            W = H
        elif method == "probs":
            W = 0.5 * (T + T.T)
        else:  # ycn: power iteration from the uniform vector
            pi = np.full(len(R), 1 / len(R))
            for _ in range(1000):  # no early stop: converged to rounding error
                pi = pi @ T
            U = (pi / pi.sum())[:, None] * T
            W = 0.5 * (U + U.T)
    np.fill_diagonal(W, 0.0)
    return W


DENSE_CASES = [
    ("sdsm", {"pvalue_method": "exact"}),
    ("sdsm", {"pvalue_method": "rna"}),
    ("fixedfill", {}),
    ("fixedrow", {}),
    ("fixedcol", {}),
    ("fdsm", {"trials": 60, "seed": 7}),
]


def test_sparse_matches_dense_reference_on_davis(
    davis_southern_women_graph, davis_women_nodes
):
    # Every model x signed x projection; a failure lists every combination
    # that differs from the dense reference.
    B, women = davis_southern_women_graph, davis_women_nodes
    agents, _, R, _ = _davis_matrix(B, women)
    iu, ju = np.triu_indices(len(agents), 1)
    weights = {
        p: _dense_weights(R, p)[iu, ju] for p in ("simple", "hyper", "probs", "ycn")
    }
    failures = []
    for method, kw in DENSE_CASES:
        p_hi, p_lo = _dense_tails(method, R, **kw)
        for signed in (False, True):
            if signed:
                expected, sign = bp._signed_pvalues(p_hi, p_lo)
            else:
                expected, sign = np.clip(p_hi, 0, 1), None
            for projection, W in weights.items():
                case = f"{method}{kw or ''} signed={signed} projection={projection}"
                H = _score_all(
                    method, B, women, signed=signed, projection=projection, **kw
                )
                edges = [H[agents[i]][agents[j]] for i, j in zip(iu, ju)]
                got = np.array([d[f"{method}_pvalue"] for d in edges])
                if method == "sdsm":
                    # RNA, or exact tables truncated at another count.
                    same = np.allclose(got, expected, rtol=1e-12, atol=0)
                else:  # closed forms and Monte Carlo: bit-identical
                    same = np.array_equal(got, expected)
                if not same:
                    failures.append(f"{case}: p-values differ")
                if signed and not np.array_equal([d["sign"] for d in edges], sign):
                    failures.append(f"{case}: signs differ")
                got_w = [d["weight"] for d in edges]
                if not np.allclose(got_w, W, rtol=1e-12, atol=0):
                    failures.append(f"{case}: weights differ")
    assert not failures, "\n".join(failures)


def test_row_blocks_do_not_change_results(
    davis_southern_women_graph, davis_women_nodes, monkeypatch
):
    B, women = davis_southern_women_graph, davis_women_nodes

    def run(method):
        kw = {"trials": 30, "seed": 1} if method == "fdsm" else {}
        common = {"method": method, "alpha": 0.5, "signed": True, "projection": "ycn"}
        return (
            backbone_from_projection(B, women, mtc="bh", **common, **kw),
            backbone_from_projection(B, women, **common, **kw),
            bipartite_projection(B, women, method="probs", directed=True),
        )

    methods = ("sdsm", "fixedrow", "fixedcol", "fdsm")
    one_block = {method: run(method) for method in methods}
    monkeypatch.setattr(bp, "_MAX_BLOCK_CELLS", 40)  # blocks of 2 agent rows
    for method in methods:
        for G, H in zip(one_block[method], run(method)):
            assert list(H.edges(data=True)) == list(G.edges(data=True)), method


def test_bicm_classes_bit_identical_to_dense_fit():
    for seed in range(6):
        rng = np.random.default_rng(seed)
        R = (rng.random((9, 7)) < 0.4).astype(int)
        R[0] = 1  # full row
        R[1] = 0  # empty row
        R[:, 2] = 0  # empty column
        if seed % 2:
            R[:, 3] = 1  # full column
        Q, row_class, col_class = bp._bicm_classes(R.sum(axis=1), R.sum(axis=0))
        np.testing.assert_array_equal(
            Q[row_class][:, col_class], bp._bicm_fit(R), err_msg=f"seed {seed}"
        )


def test_bicm_classes_on_davis(davis_southern_women_graph, davis_women_nodes):
    _, _, R, _ = _davis_matrix(davis_southern_women_graph, davis_women_nodes)
    Q, rc, cc = bp._bicm_classes(R.sum(axis=1), R.sum(axis=0))
    np.testing.assert_array_equal(Q[rc][:, cc], bp._bicm_fit(R))
    assert Q.shape[0] < R.shape[0]  # degree classes compress the fit


def test_adjust_array_matches_adjust_pvalues():
    rng = np.random.default_rng(3)
    p = np.round(rng.random(200) ** 3, 2)  # many ties
    for method in ("none", "bonferroni", "holm", "hochberg", "bh", "fdr", "by"):
        np.testing.assert_array_equal(
            bp._adjust_array(p, method),
            nb.adjust_pvalues(p.tolist(), method),
            err_msg=method,
        )


def test_fastball_checks_its_input():
    with pytest.raises(ValueError, match="n_swaps must be >= 0"):
        nb.fastball(np.zeros((0, 3)), n_swaps=-1)
    with pytest.warns(UserWarning, match="entries other than 0 and 1") as caught:
        R = nb.fastball([[5, 0], [-1, 1]], n_swaps=0)
    assert caught[0].filename == __file__
    assert R.tolist() == [[1, 0], [0, 1]]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        nb.fastball([[1.0, 0.0], [False, True]], seed=1)


def test_invalid_mtc_raises(davis_southern_women_graph, davis_women_nodes):
    with pytest.raises(ValueError, match="unknown multiple-testing correction"):
        backbone_from_projection(
            davis_southern_women_graph, davis_women_nodes, mtc="bogus"
        )


def test_keeping_every_pair_excludes_a_correction(
    davis_southern_women_graph, davis_women_nodes
):
    with pytest.raises(ValueError, match="alpha=None keeps every pair"):
        backbone_from_projection(
            davis_southern_women_graph, davis_women_nodes, alpha=None, mtc="bh"
        )


def test_scale_sparse_incidence_stays_fast():
    # 3000 agents x 800 artifacts at 1% density: 4.5 million agent pairs.
    # The dense implementation needed 40-80 s and about 2 GB per model here;
    # the blocked sparse path takes well under a second per model.
    sp = pytest.importorskip("scipy.sparse")
    M = sp.random_array((3000, 800), density=0.01, rng=np.random.default_rng(0))
    M.data[:] = 1
    for method in ("sdsm", "fixedcol"):
        H = backbone_from_projection(M, method=method, alpha=1e-3)
        assert H.number_of_nodes() == 3000
        assert 0 < H.number_of_edges() < 3000 * 2999 // 2
        assert all(d[f"{method}_pvalue"] < 1e-3 for *_, d in H.edges(data=True))


# ---------------------------------------------------------------------------
# Incidence-matrix input (issue #20)
# ---------------------------------------------------------------------------


def _davis_incidence(B, women, kind):
    sp = pytest.importorskip("scipy.sparse")
    events = sorted(set(B) - set(women), key=str)
    dense = nx.bipartite.biadjacency_matrix(
        B, row_order=women, column_order=events
    ).toarray()
    if kind == "pandas":
        pd = pytest.importorskip("pandas")
        return pd.DataFrame(dense, index=women, columns=events), {}
    M = {
        "numpy": lambda: dense,
        "bool": lambda: dense.astype(bool),
        "csr_array": lambda: sp.csr_array(dense),
        "csr_matrix": lambda: sp.csr_matrix(dense),
        "coo_array": lambda: sp.coo_array(dense),
    }[kind]()
    return M, {"agent_labels": women, "artifact_labels": events}


MATRIX_KINDS = ["numpy", "bool", "csr_array", "csr_matrix", "coo_array"]
if importlib.util.find_spec("pandas") is not None:  # pandas is optional
    MATRIX_KINDS.append("pandas")


def _same_graph(G, H):
    assert list(G.nodes) == list(H.nodes)
    assert list(G.edges(data=True)) == list(H.edges(data=True))


def _score_all(method, B, agents=None, **kw):
    """Every pair with its p-value; the fixed models cut at 0.05 by default."""
    if method.startswith("fixed"):
        kw["alpha"] = None
    return getattr(nb, method)(B, agents, **kw)


def _is_same_graph(G, H):
    return list(G.nodes) == list(H.nodes) and list(G.edges(data=True)) == list(
        H.edges(data=True)
    )


def test_matrix_input_identical_to_graph(davis_southern_women_graph, davis_women_nodes):
    # Every model, from every matrix container; the graph-input results are
    # computed once per model.  A failure lists every (container, model).
    B, women = davis_southern_women_graph, davis_women_nodes
    matrices = {kind: _davis_incidence(B, women, kind) for kind in MATRIX_KINDS}
    failures = []
    for method in ("sdsm", "fdsm", "fixedfill", "fixedrow", "fixedcol"):
        kw = {"trials": 30, "seed": 2} if method == "fdsm" else {}
        common = {"method": method, "alpha": 0.3, "projection": "ycn", "signed": True}
        wrapped = backbone_from_projection(B, women, **common, **kw)
        scored = _score_all(method, B, women, **kw)
        for kind, (M, labels) in matrices.items():
            if not _is_same_graph(
                backbone_from_projection(M, **labels, **common, **kw), wrapped
            ):
                failures.append(f"backbone_from_projection({kind}, {method})")
            if not _is_same_graph(_score_all(method, M, **labels, **kw), scored):
                failures.append(f"{method}({kind})")
    assert not failures, "\n".join(failures)


def test_matrix_input_projections_and_bicm(
    davis_southern_women_graph, davis_women_nodes
):
    B, women = davis_southern_women_graph, davis_women_nodes
    methods = ("simple", "hyper", "newman", "probs", "ycn")
    expected = {m: bipartite_projection(B, women, method=m) for m in methods}
    newman = hyper_projection(B, women, newman=True)
    P0, agents0, artifacts0 = nb.bicm(B, women, return_labels=True)
    for kind in MATRIX_KINDS:
        M, labels = _davis_incidence(B, women, kind)
        for method in methods:
            got = bipartite_projection(M, method=method, **labels)
            assert _is_same_graph(got, expected[method]), (kind, method)
        got = hyper_projection(M, newman=True, **labels)
        assert _is_same_graph(got, newman), (kind, "hyper_projection(newman=True)")
        P, agents, artifacts = nb.bicm(M, return_labels=True, **labels)
        np.testing.assert_array_equal(P, P0, err_msg=kind)
        assert (agents, artifacts) == (agents0, artifacts0), kind


def test_bicm_keeps_the_order_of_an_unlabeled_matrix():
    M = np.triu(np.ones((12, 13), dtype=int))
    M[2, :2] = 1
    P, agents, artifacts = nb.bicm(M, return_labels=True)
    assert (agents, artifacts) == (list(range(12)), list(range(13)))
    np.testing.assert_allclose(P.sum(axis=1), M.sum(axis=1), atol=1e-6)
    np.testing.assert_allclose(P.sum(axis=0), M.sum(axis=0), atol=1e-6)
    np.testing.assert_array_equal(nb.bicm(M), P)
    pd = pytest.importorskip("pandas")
    # A table without names; pandas numbers its rows and columns.
    T, agents, artifacts = nb.bicm(pd.DataFrame(M), return_labels=True)
    assert (agents, artifacts) == (list(range(12)), list(range(13)))
    np.testing.assert_array_equal(T, P)
    # One labeled side is sorted by its labels, the other keeps its order.
    names = [f"a{i}" for i in range(12)]
    Q, agents, _ = nb.bicm(M, return_labels=True, agent_labels=names)
    assert agents == sorted(names)
    np.testing.assert_allclose(Q, P[[names.index(a) for a in agents]], atol=1e-9)


def test_matrix_default_labels_and_constraints():
    M = np.array([[1, 1, 0, 0], [1, 0, 1, 0], [0, 1, 1, 1], [1, 1, 1, 0]])
    B = nx.Graph()
    B.add_nodes_from(range(4), bipartite=0)
    B.add_nodes_from((f"f{k}" for k in range(4)), bipartite=1)
    B.add_edges_from((int(i), f"f{k}") for i, k in zip(*np.nonzero(M)))
    H = sdsm(M, prohibited=[(0, 3)], required=[(2, 3)], signed=True)
    assert set(H) == {0, 1, 2, 3}
    H0 = sdsm(B, prohibited=[(0, "f3")], required=[(2, "f3")], signed=True)
    _same_graph(H, H0)
    # backbone() routes a matrix to the projection backbone.
    _same_graph(nb.backbone(M, alpha=0.5), backbone_from_projection(M, alpha=0.5))


@pytest.mark.parametrize("name", ["fixedfill", "fixedrow", "fixedcol"])
def test_every_pair_is_scored_without_artifacts(name):
    for shape in ((3, 0), (3, 2)):
        H = getattr(nb, name)(np.zeros(shape, dtype=int), alpha=None)
        assert H.number_of_edges() == 3
        assert {d[f"{name}_pvalue"] for *_, d in H.edges(data=True)} == {1.0}
        assert {d["weight"] for *_, d in H.edges(data=True)} == {0.0}


def test_agent_nodes_inferred_by_scorers(davis_southern_women_graph):
    B = davis_southern_women_graph
    women = [n for n, d in B.nodes(data=True) if d["bipartite"] == 0]
    _same_graph(sdsm(B), sdsm(B, women))
    _same_graph(simple_projection(B), simple_projection(B, women))


def test_invalid_matrix_input_raises():
    for M, kw, match in [
        (np.array([[1, 2], [0, 1]]), {}, "binary"),
        (np.array([[1.0, np.nan], [0, 1]]), {}, "binary"),
        (np.array([1, 0, 1]), {}, "two-dimensional"),
        (np.array([["a", "b"]]), {}, "numeric"),
        (np.eye(2), {"agent_labels": ["x"]}, "agent_labels has 1"),
        (np.eye(2), {"artifact_labels": ["x", "x"]}, "duplicates"),
        (np.eye(2), {"agent_labels": [[1], [2]]}, "hashable"),
        (np.eye(2), {"agent_nodes": [0, 1]}, "agent_labels"),
    ]:
        with pytest.raises(ValueError, match=match):
            backbone_from_projection(M, **kw)


def test_sparse_duplicates_and_explicit_zeros():
    sp = pytest.importorskip("scipy.sparse")
    M = sp.coo_array(([1, 1], ([0, 0], [0, 0])), shape=(2, 2))  # sums to 2
    with pytest.raises(ValueError, match="binary"):
        simple_projection(M)
    explicit_zero = sp.csr_array(
        (np.array([1, 0]), np.array([0, 1]), np.array([0, 2, 2])), shape=(2, 2)
    )
    assert simple_projection(explicit_zero).number_of_edges() == 0


def test_labels_rejected_for_graph_input(bipartite_graph):
    with pytest.raises(ValueError, match="incidence matrix"):
        simple_projection(bipartite_graph, AGENTS, agent_labels=AGENTS)


# ---------------------------------------------------------------------------
# missing_as_zero: which agent pairs are tests (exactness against R is
# tested in test_reference_implementations.py)
# ---------------------------------------------------------------------------


def _cooccur(B, u, v):
    return len(set(B[u]) & set(B[v]))


def test_missing_as_zero_signed_drops_non_cooccurring_pairs(
    davis_southern_women_graph, davis_women_nodes
):
    B, women = davis_southern_women_graph, davis_women_nodes
    kw = {"agent_nodes": women, "method": "fixedrow", "alpha": 0.6, "signed": True}
    every = backbone_from_projection(B, **kw)
    tested = backbone_from_projection(B, missing_as_zero=False, **kw)
    never = {frozenset(e) for e in every.edges if _cooccur(B, *e) == 0}
    assert never  # some pairs that never meet are significantly weak
    assert all(every.edges[tuple(e)]["sign"] == -1 for e in never)
    kept = {frozenset(e) for e in tested.edges}
    assert kept == {frozenset(e) for e in every.edges} - never
    for u, v, d in tested.edges(data=True):
        assert d == every.edges[u, v]  # same p-values, signs and weights


def test_missing_as_zero_counts_only_tested_pairs(
    davis_southern_women_graph, davis_women_nodes
):
    B, women = davis_southern_women_graph, davis_women_nodes
    H = nb.fixedfill(B, women, alpha=None)
    p = {frozenset(e): d["fixedfill_pvalue"] for *e, d in H.edges(data=True)}
    n_all = len(p)
    n_tested = sum(1 for e in p if _cooccur(B, *e) > 0)
    assert n_tested < n_all
    best = min(p.values())
    # Bonferroni keeps the best pair only if n * best < alpha.
    alpha = (n_tested + n_all) / 2 * best
    kw = {"agent_nodes": women, "method": "fixedfill", "alpha": alpha}
    every = backbone_from_projection(B, mtc="bonferroni", **kw)
    tested = backbone_from_projection(B, mtc="bonferroni", missing_as_zero=False, **kw)
    assert every.number_of_edges() == 0
    assert tested.number_of_edges() == 1
    # Without mtc an unsigned backbone does not depend on it.
    assert set(backbone_from_projection(B, **kw).edges) == set(
        backbone_from_projection(B, missing_as_zero=False, **kw).edges
    )


# ---------------------------------------------------------------------------
# Transitivity filter
# ---------------------------------------------------------------------------


def _clustering_by_definition(M, i):
    """Equation 3 of Ramirez et al. (2026), pair by pair."""
    mine = np.flatnonzero(M[i])
    total = 0.0
    for a, b in itertools.combinations(mine, 2):
        others = sum(1 for j in range(len(M)) if j != i and M[j, a] and M[j, b])
        if others:
            total += others / (min(M[:, a].sum(), M[:, b].sum()) - 1)
    k = len(mine)
    return 2 * total / (k * (k - 1)) if k > 1 else 0.0


def _two_mode(M):
    """The bipartite graph of a matrix, with labels that sort by position."""
    B = nx.Graph()
    B.add_nodes_from((f"a{i:03}" for i in range(M.shape[0])), bipartite=0)
    B.add_nodes_from((f"x{k:03}" for k in range(M.shape[1])), bipartite=1)
    B.add_edges_from((f"a{i:03}", f"x{k:03}") for i, k in zip(*np.nonzero(M)))
    return B


def _tested(H):
    return [d["transitivity_pvalue"] for v, d in H.nodes(data=True) if v[0] == "a"]


def test_transitivity_clustering_is_the_papers_definition():
    rng = np.random.default_rng(4)
    for shape in ((9, 14), (14, 9)):
        M = (rng.random(shape) < 0.3).astype(int)
        labels = {"agent_labels": [f"a{i:02}" for i in range(shape[0])]}
        labels["artifact_labels"] = [f"x{k:02}" for k in range(shape[1])]
        H = nb.transitivity_filter(M, trials=1, seed=1, **labels)
        for i, agent in enumerate(labels["agent_labels"]):
            got = H.nodes[agent]["bipartite_clustering"]
            assert got == pytest.approx(_clustering_by_definition(M, i))
            assert 0 <= got <= 1 + 1e-12


def test_transitivity_pvalues_are_exact_tail_probabilities():
    """Against every matrix with the observed row and column sums."""
    M = np.array([[1, 1, 1, 0, 0], [1, 1, 0, 0, 0], [0, 0, 1, 1, 0], [0, 0, 0, 1, 1]])
    rows = [
        [np.isin(range(5), c).astype(int) for c in itertools.combinations(range(5), k)]
        for k in M.sum(axis=1)
    ]
    same = [
        X
        for X in map(np.array, itertools.product(*rows))
        if (X.sum(axis=0) == M.sum(axis=0)).all()
    ]
    null = np.array([[_clustering_by_definition(X, i) for i in range(4)] for X in same])
    assert len(same) > 20
    names = {"agent_labels": list("abcd"), "artifact_labels": list("vwxyz")}
    H = nb.transitivity_filter(M, trials=4000, seed=1, **names)
    exact = [
        (null[:, i] >= _clustering_by_definition(M, i) - 1e-9).mean() for i in range(4)
    ]
    got = [H.nodes[a]["transitivity_pvalue"] for a in "abcd"]
    assert got == pytest.approx(exact, abs=0.04)
    assert min(exact) < 0.2 and max(exact) > 0.5  # the comparison can fail


def test_transitivity_filter_keeps_its_level_and_finds_groups():
    rng = np.random.default_rng(7)
    p = np.outer(rng.uniform(0.02, 0.35, 150), rng.uniform(0.2, 1, 80))
    chance = _two_mode(rng.random(p.shape) < p)
    pvalues = _tested(nb.transitivity_filter(chance, trials=200, seed=1))
    share = np.mean(np.array(pvalues) < 0.05)
    assert 0.01 < share < 0.1  # 0.05 expected of 150 agents

    # Ten groups of ten people with ten events each; 30 people go anywhere.
    M = np.zeros((130, 100), dtype=bool)
    for i in range(100):
        block = 10 * (i // 10)
        M[i, block : block + 10] = rng.random(10) < 0.7
    for i in range(100, 130):
        M[i, rng.choice(100, 7, replace=False)] = True
    pvalues = np.array(
        _tested(nb.transitivity_filter(_two_mode(M), trials=200, seed=1))
    )
    assert (pvalues[:100] < 0.05).mean() > 0.95
    assert (pvalues[100:] < 0.05).mean() < 0.1


def test_transitivity_filter_on_davis(davis_southern_women_graph, davis_women_nodes):
    B, women = davis_southern_women_graph, davis_women_nodes
    H = nb.transitivity_filter(B, women, seed=1)
    for v, data in H.nodes(data=True):
        assert ("transitivity_pvalue" in data) == (v in women)
    for u, v, data in H.edges(data=True):
        woman = u if u in women else v
        assert data["transitivity_pvalue"] == H.nodes[woman]["transitivity_pvalue"]

    backbone = nb.threshold_filter(H, "transitivity_pvalue", 0.05)
    kept = {v for v in women if backbone.degree(v)}
    assert len(kept) == 8 and "Evelyn Jefferson" in kept
    assert all(backbone.degree(v) == B.degree(v) for v in kept)  # all or nothing
    # The correction over the women, as the docstring shows it.
    passed = nb.threshold_filter(
        H, "transitivity_pvalue", 0.05, filter_on="nodes", mtc="bh"
    )
    assert set(passed) < kept
    assert set(H.edge_subgraph(H.edges(passed))) & set(women) == set(passed)


def _four_paths_by_definition(M):
    """Closed and all paths a - p - i - q - b, by looking at every one."""
    n, m = M.shape
    closed, total = np.zeros(n), np.zeros(n)
    for i, a, b in itertools.permutations(range(n), 3):
        for p, q in itertools.permutations(range(m), 2):
            if M[i, p] and M[i, q] and M[a, p] and M[b, q]:
                total[i] += 1
                others = [x for x in range(m) if x not in (p, q)]
                closed[i] += any(M[a, x] and M[b, x] for x in others)
    return closed, total


def test_closed_four_paths_are_counted_as_defined():
    seen = set()
    for seed in range(12):
        rng = np.random.default_rng(seed)
        M = rng.random((rng.integers(2, 9), rng.integers(2, 8))) < [0.3, 0.6][seed % 2]
        closed, total = bp._closed_four_paths(sp.csr_array(M.astype(int)))
        want = _four_paths_by_definition(M)
        assert closed.tolist() == want[0].tolist()
        assert total.tolist() == want[1].tolist()
        seen |= set(np.minimum(M.astype(int) @ M.T, 3).ravel().tolist())
    assert seen == {0, 1, 2, 3}
    # A few rows among many others: the sums stay sparse, with the same result.
    big = np.zeros((90, 45), dtype=int)
    for j in range(0, 90, 6):
        big[j : j + 6, j // 2 : j // 2 + 3] = rng.random((6, 3)) < 0.7
    closed, total = bp._closed_four_paths(sp.csr_array(big))
    parts = [
        _four_paths_by_definition(big[j : j + 6, j // 2 : j // 2 + 3])
        for j in range(0, 90, 6)
    ]
    assert closed.tolist() == [x for c, _ in parts for x in c]
    assert total.tolist() == [x for _, t in parts for x in t] and closed.any()


def test_closure_agrees_with_the_paper_on_davis(
    davis_southern_women_graph, davis_women_nodes
):
    """Tables 1 and 2 of Opsahl (2013)."""
    B, women = davis_southern_women_graph, sorted(davis_women_nodes)
    M = nx.bipartite.biadjacency_matrix(B, women, weight=None)
    closed, total = bp._closed_four_paths(sp.csr_array(M))
    assert closed.sum() / total.sum() == pytest.approx(0.7719, abs=5e-5)
    H = nb.transitivity_filter(B, women, trials=20, seed=1, statistic="closure")
    paper = {
        "Evelyn Jefferson": 0.7667,
        "Ruth DeSand": 0.6703,
        "Dorothy Murchison": 0.5407,
        "Flora Price": 0.5806,
    }
    for woman, value in paper.items():
        assert H.nodes[woman]["triadic_closure"] == pytest.approx(value, abs=5e-5)


def test_closure_finds_people_who_meet_in_pairs():
    rng = np.random.default_rng(3)
    M = np.zeros((90, 60), dtype=bool)
    for j in range(0, 60, 3):  # each pair of three people has its own event
        M[j : j + 3, j : j + 3] = ~np.eye(3, dtype=bool)
    for i in range(60, 90):
        M[i, rng.choice(60, 2, replace=False)] = True
    found = {}
    for statistic in ("shared", "closure"):
        H = nb.transitivity_filter(_two_mode(M), trials=60, seed=1, statistic=statistic)
        found[statistic] = np.array(_tested(H)) < 0.05
    assert found["shared"][:60].mean() < 0.1
    assert found["closure"][:60].mean() > 0.9
    assert found["closure"][60:].mean() < 0.1
    # Random networks: about 5 percent.
    p = np.outer(rng.uniform(0.02, 0.35, 150), rng.uniform(0.2, 1, 80))
    chance = _two_mode(rng.random(p.shape) < p)
    H = nb.transitivity_filter(chance, trials=100, seed=1, statistic="closure")
    assert 0.01 < np.mean(np.array(_tested(H)) < 0.05) < 0.1


def test_transitivity_filter_takes_a_matrix(
    davis_southern_women_graph, davis_women_nodes
):
    B, women = davis_southern_women_graph, sorted(davis_women_nodes)
    events = sorted(set(B) - set(women))
    M = nx.to_numpy_array(B, [*women, *events], weight=None)[: len(women), len(women) :]
    names = {"agent_labels": women, "artifact_labels": events}
    H = nb.transitivity_filter(M, trials=50, seed=1, **names)
    G = nb.transitivity_filter(B, women, trials=50, seed=1)
    assert H.adj == G.adj and H.nodes == G.nodes
    with pytest.raises(ValueError, match="labels must differ"):
        nb.transitivity_filter(M)


def test_transitivity_filter_checks_its_input(bipartite_graph):
    for bad in ({"trials": 0}, {"burn_in": -1}, {"thin": -1}):
        with pytest.raises(ValueError, match="must be >="):
            nb.transitivity_filter(bipartite_graph, AGENTS, **bad)
    with pytest.raises(ValueError, match="statistic must be"):
        nb.transitivity_filter(bipartite_graph, AGENTS, statistic="latapy")
    for name in ("shared", "closure"):  # nobody has two events
        star = nb.transitivity_filter(
            nx.star_graph(4), range(1, 5), trials=5, seed=1, statistic=name
        )
        assert {d["transitivity_pvalue"] for *_, d in star.edges(data=True)} == {1.0}


# ---------------------------------------------------------------------------
# Hierarchical backbone
# ---------------------------------------------------------------------------


def test_hierarchical_backbone_is_the_papers_formula(
    davis_southern_women_graph, davis_women_nodes
):
    B, women = davis_southern_women_graph, davis_women_nodes
    H = nb.hierarchical_backbone(B, women)
    events = {w: set(B[w]) for w in women}
    significant = {}
    for u, v in itertools.combinations(women, 2):
        shared = len(events[u] & events[v])
        p = stats.hypergeom.sf(shared - 1, 14, len(events[u]), len(events[v]))
        if p < 0.05:
            significant[u, v] = shared
    k = {w: sum(w in pair for pair in significant) for w in women}
    expected = {}
    for (u, v), shared in significant.items():
        a, b = shared / len(events[v]), shared / len(events[u])  # P(u|v), P(v|u)
        if a != b:
            edge = (u, v) if a > b else (v, u)
            expected[edge] = min(k[u], k[v]) / max(k.values()) * abs(a - b)
    assert len(expected) == 10 < len(significant)
    assert dict(nx.get_edge_attributes(H, "hierarchy")) == pytest.approx(expected)
    assert nx.is_directed_acyclic_graph(H)
    assert nb.hierarchical_backbone(B, women, alpha=0).size() == 0


def test_hierarchical_backbone_finds_the_committee_of_a_subcommittee():
    """A code such as SSAP12 is a subcommittee of SSAP, the known answer."""
    B = nb.load_dataset("us_senators")
    code = {
        c: data["code"]
        for c, data in B.nodes(data=True)
        if data["bipartite"] == 1 and data["congress"] == 119
    }
    senators = {s for c in code for s in B[c]}
    H = nb.hierarchical_backbone(B.subgraph([*code, *senators]), code, mtc="bh")
    subcommittees = [c for c in code if len(code[c]) > 4]
    correct = 0
    for c in subcommittees:
        above = H.in_edges(c, data="hierarchy")
        best = max(above, key=lambda edge: edge[2], default=(c,))[0]
        correct += code[best] == code[c][:4]
    assert (len(code), len(subcommittees), correct) == (91, 70, 68)

    backbone = nb.threshold_filter(H, "hierarchy", 0.1, mode="above")
    shorter = backbone.edge_subgraph(nx.transitive_reduction(backbone).edges)
    assert shorter.size() < backbone.size()
    assert all("hierarchy" in data for *_, data in shorter.edges(data=True))


def test_hierarchical_backbone_takes_a_matrix():
    M = np.zeros((3, 20), dtype=int)
    M[0, :8] = M[1, :4] = M[2, 4:8] = 1
    H = nb.hierarchical_backbone(M, agent_labels=["all", "half", "rest"])
    assert set(H.edges) == {("all", "half"), ("all", "rest")}
    # P(all|half) = 1, P(half|all) = 1/2, one pair of the most, which is two.
    assert H["all"]["half"]["hierarchy"] == pytest.approx(0.25)
    assert H["all"]["half"]["weight"] == 4
