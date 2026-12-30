"""API contract shared by every public graph-scoring function.

Each scorer is registered once in :data:`REGISTRY` with the input it expects,
the attributes it adds and the ways it legitimately differs from the others
(directed support, weight validation, ...).  :func:`test_contract` then checks
every invariant that applies, so adding a scorer means adding one registry row.
It runs once per kind of input and loops over the scorers, so a failure lists
every scorer that broke the contract instead of stopping at the first.

Method-specific behavior (known answers, paper equations, reference
implementations) lives in the per-module test files.
"""

import importlib.util
import inspect
import itertools
import math
import random
import re
import warnings
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any

import networkx as nx
import numpy as np
import pytest

import nx_backbone as nb

P = (0.0, 1.0)  # bounds of a p-value or other unit-interval score
NONNEG = (0.0, math.inf)
ANY = (-math.inf, math.inf)


class _Missing:
    def __repr__(self):
        return "<missing>"


MISSING = _Missing()

# Bad edge weights each validating scorer must reject, with the error message
# pattern where the function documents one.
STATISTICAL_BAD = {
    **dict.fromkeys([math.nan, math.inf, 0, -1.0, MISSING, None]),
    "heavy": "non-numeric",
}
_NO_WEIGHT = "no 'weight' attribute"
_NON_NUMERIC = {
    MISSING: _NO_WEIGHT,
    math.nan: "NaN",
    math.inf: "infinite",
    "heavy": "non-numeric",
    None: "non-numeric",
}
POSITIVE_BAD = {**_NON_NUMERIC, 0.0: "strictly positive", -1.0: "strictly positive"}
NONNEGATIVE_BAD = {**_NON_NUMERIC, -1.0: "negative"}


@dataclass(frozen=True)
class Spec:
    """How to call a scorer and what its output must look like.

    kind
        ``"weighted"`` (Les Misérables), ``"unweighted"`` (Les Misérables
        without weights), ``"directed"`` (a directed Les Misérables; must raise
        NetworkXNotImplemented for undirected graphs), ``"bipartite"`` (Davis Southern Women; called as
        ``func(B, agent_nodes, **kwargs)``) or ``"temporal"`` (called on
        snapshots of Les Misérables, see :func:`_check_temporal_scorer`).
    scores
        Numeric edge attributes added to every edge, mapped to ``(lo, hi)``.
    keep
        Boolean edge attributes added to every edge.
    node_attrs
        Attributes added to every node.
    directed
        Accepts directed graphs; otherwise must raise NetworkXNotImplemented.
    order_invariant
        Scores do not depend on node/edge insertion order (false when ties
        are broken by input order).  Checked by comparing *G* with a copy
        built in reverse node and edge order, with every edge flipped.
    label_ties
        Ties are broken by node label, so relabeling may change which tied
        edge is kept.
    allow_inf
        Scores may be +/-inf by design (never NaN).
    bad_weights
        Weight values the function must reject with NetworkXError, mapped to
        the expected message pattern (or None).
    all_pairs
        Bipartite scorer returns every agent pair, not just co-occurring ones.
    two_mode
        Bipartite scorer returns the graph itself, not a projection.
    """

    func: Any
    kind: str
    scores: dict = field(default_factory=dict)
    keep: tuple = ()
    node_attrs: tuple = ()
    kwargs: dict = field(default_factory=dict)
    directed: bool = False
    order_invariant: bool = True
    label_ties: bool = False
    allow_inf: bool = False
    bad_weights: dict = field(default_factory=dict)
    all_pairs: bool = False
    two_mode: bool = False

    @property
    def name(self):
        return getattr(self.func, "__name__", "scorer")

    def __call__(self, G, *args):
        return self.func(G, *args, **self.kwargs)


W, U, B, TM = "weighted", "unweighted", "bipartite", "temporal"
DI = "directed"

REGISTRY = [
    # --- statistical -------------------------------------------------------
    Spec(nb.disparity_filter, W, {"disparity_pvalue": P}, directed=True,
         bad_weights=STATISTICAL_BAD),
    Spec(nb.disparity_filter, W, {"disparity_pvalue": P}, kwargs={"a": 2.0},
         directed=True, bad_weights=STATISTICAL_BAD),
    Spec(nb.disparity_filter, W, {"disparity_pvalue": P}, kwargs={"a": "ml"},
         directed=True, bad_weights=STATISTICAL_BAD),
    Spec(nb.noise_corrected_filter, W,
         {"nc_score": (-1.0, 1.0), "nc_sdev": NONNEG, "nc_pvalue": P},
         directed=True, bad_weights=STATISTICAL_BAD),
    Spec(nb.noise_corrected_filter, W, {"nc_score": ANY, "nc_pvalue": P},
         kwargs={"method": "zscore"}, directed=True, bad_weights=STATISTICAL_BAD),
    Spec(nb.marginal_likelihood_filter, W, {"ml_pvalue": P}, directed=True,
         bad_weights=STATISTICAL_BAD),
    Spec(nb.hypergeometric_filter, W, {"hypergeometric_pvalue": P}, directed=True,
         bad_weights=STATISTICAL_BAD),
    Spec(nb.covariate_filter, W,
         {"covariate_pvalue": P, "covariate_expected": NONNEG},
         kwargs={"covariates": {}}, directed=True, bad_weights=STATISTICAL_BAD),
    Spec(nb.ecm_filter, W, {"ecm_pvalue": P}, directed=True,
         bad_weights=STATISTICAL_BAD),
    Spec(nb.direction_filter, DI,
         {"direction_pvalue": P, "direction_expected": NONNEG},
         bad_weights=STATISTICAL_BAD),
    Spec(nb.lans_filter, W, {"lans_pvalue": P}, directed=True,
         bad_weights=STATISTICAL_BAD),
    Spec(nb.multiple_linkage_analysis, W, keep=("mla_keep",),
         node_attrs=("mla_rank",), directed=True, bad_weights=STATISTICAL_BAD),
    Spec(nb.multiple_linkage_analysis, W, {"mla_pvalue": P, "lans_pvalue": P},
         keep=("mla_keep",), kwargs={"method": "lans"}, directed=True,
         bad_weights=STATISTICAL_BAD),
    Spec(nb.mdl_backbone, W, keep=("mdl_keep",), directed=True,
         bad_weights=STATISTICAL_BAD),
    Spec(nb.mdl_backbone, W, keep=("mdl_keep",), directed=True,
         kwargs={"scope": "global", "model": "microcanonical"},
         bad_weights=STATISTICAL_BAD),
    Spec(nb.polya_filter, W, {"polya_pvalue": P}, directed=True,
         bad_weights=STATISTICAL_BAD),
    Spec(nb.gloss_filter, W, {"gloss_pvalue": P}, directed=True,
         bad_weights=STATISTICAL_BAD),
    # --- structural --------------------------------------------------------
    Spec(nb.global_threshold_filter, W, keep=("global_threshold_keep",),
         kwargs={"threshold": 2.0}, directed=True, bad_weights=_NON_NUMERIC),
    Spec(nb.strongest_n_ties, W, keep=("strongest_n_ties_keep",), directed=True,
         bad_weights=_NON_NUMERIC),
    Spec(nb.strongest_n_ties, W, keep=("strongest_n_ties_keep",),
         kwargs={"n": 2, "rule": "both"}, directed=True, bad_weights=_NON_NUMERIC),
    Spec(nb.global_sparsification, W, keep=("global_sparsification_keep",),
         directed=True, label_ties=True, bad_weights=_NON_NUMERIC),
    Spec(nb.primary_linkage_analysis, W, keep=("primary_linkage_keep",),
         directed=True, label_ties=True, bad_weights=_NON_NUMERIC),
    Spec(nb.edge_betweenness_filter, W, {"edge_betweenness": P},
         keep=("edge_betweenness_keep",), directed=True, label_ties=True,
         bad_weights=_NON_NUMERIC),
    Spec(nb.node_degree_filter, W, keep=("node_degree_keep",),
         node_attrs=("node_degree_keep",), directed=True),
    Spec(nb.s_core_backbone, W, {"s_core": NONNEG}, keep=("s_core_keep",),
         node_attrs=("s_core", "s_core_keep"), kwargs={"s": 10}, directed=True,
         bad_weights=NONNEGATIVE_BAD),
    Spec(nb.high_salience_skeleton, W, {"salience": P}, bad_weights=POSITIVE_BAD),
    Spec(nb.metric_backbone, W, keep=("metric_keep",), bad_weights=POSITIVE_BAD),
    Spec(nb.ultrametric_backbone, W, keep=("ultrametric_keep",),
         bad_weights=POSITIVE_BAD),
    Spec(nb.spanner_backbone, W, keep=("spanner_keep",), directed=True,
         label_ties=True, bad_weights=POSITIVE_BAD),
    Spec(nb.doubly_stochastic_filter, W, {"ds_weight": P}, keep=("ds_keep",),
         bad_weights=NONNEGATIVE_BAD),
    Spec(nb.local_scaling_backbone, W, {"local_scale": NONNEG},
         keep=("local_scale_keep",), kwargs={"k": 2}, directed=True,
         bad_weights=POSITIVE_BAD),
    Spec(nb.effective_resistance_sparsifier, W,
         {"effective_resistance": NONNEG, "resistance_leverage": P,
          "resistance_weight": NONNEG}, keep=("resistance_keep",),
         kwargs={"seed": 1}, label_ties=True, bad_weights=POSITIVE_BAD),
    Spec(nb.spectral_sparsifier, W, {"spectral_weight": NONNEG},
         keep=("spectral_keep",), label_ties=True, bad_weights=POSITIVE_BAD),
    Spec(nb.adaptive_flow_backbone, W, {"flow_conductivity": P},
         keep=("adaptive_flow_keep",), bad_weights=POSITIVE_BAD),
    Spec(nb.edge_collapse_backbone, W, keep=("edge_collapse_keep",),
         label_ties=True, bad_weights=_NON_NUMERIC),
    Spec(nb.edge_collapse_backbone, W, {"edge_collapse_weight": ANY},
         keep=("edge_collapse_keep",), kwargs={"persistent": True},
         label_ties=True, allow_inf=True, bad_weights=_NON_NUMERIC),
    Spec(nb.hodge_decomposition, DI,
         {"hodge_flow": ANY, "hodge_gradient": ANY, "hodge_curl": ANY,
          "hodge_harmonic": ANY, "hodge_share": ANY}, keep=("hodge_keep",),
         node_attrs=("hodge_potential",), bad_weights=NONNEGATIVE_BAD),
    Spec(nb.hodge_decomposition, DI, {"hodge_flow": (-1.0, 1.0), "hodge_share": ANY},
         keep=("hodge_keep",), kwargs={"flow": "mean", "part": "cyclic"},
         bad_weights=NONNEGATIVE_BAD),
    Spec(nb.h_backbone, W, {"h_bridge": NONNEG}, keep=("h_backbone_keep",),
         bad_weights=_NON_NUMERIC),
    Spec(nb.modularity_backbone, W, keep=("modularity_keep",),
         node_attrs=("vitality",), kwargs={"seed": 1}, order_invariant=False,
         bad_weights=NONNEGATIVE_BAD),
    Spec(nb.planar_maximally_filtered_graph, W, keep=("pmfg_keep",),
         order_invariant=False, bad_weights=_NON_NUMERIC),
    Spec(nb.triangulated_maximally_filtered_graph, W, keep=("tmfg_keep",),
         label_ties=True, bad_weights=_NON_NUMERIC),
    Spec(nb.maximum_spanning_tree_backbone, W, keep=("mst_keep",),
         order_invariant=False, bad_weights=_NON_NUMERIC),
    Spec(nb.orthogonal_mst_backbone, W, {"omst_round": NONNEG},
         keep=("omst_keep",), order_invariant=False, bad_weights=POSITIVE_BAD),
    # --- hybrid ------------------------------------------------------------
    Spec(nb.glab_filter, W, {"glab_pvalue": P}, directed=True,
         bad_weights=STATISTICAL_BAD),
    # --- measures ----------------------------------------------------------
    Spec(nb.bootstrap_support, W, {"bootstrap_support": P, "disparity_pvalue": P},
         kwargs={"method": "disparity_filter", "n_resamples": 10, "seed": 0},
         directed=True, label_ties=True, bad_weights=STATISTICAL_BAD),
    # --- proximity ---------------------------------------------------------
    Spec(nb.neighborhood_overlap, U, {"overlap": NONNEG}, directed=True),
    Spec(nb.jaccard_backbone, U, {"jaccard": P}, directed=True),
    Spec(nb.dice_backbone, U, {"dice": P}, directed=True),
    Spec(nb.cosine_backbone, U, {"cosine": P}, directed=True),
    Spec(nb.hub_promoted_index, U, {"hpi": P}, directed=True),
    Spec(nb.hub_depressed_index, U, {"hdi": P}, directed=True),
    Spec(nb.lhn_local_index, U, {"lhn_local": P}, directed=True),
    Spec(nb.preferential_attachment_score, U, {"pa": NONNEG}, directed=True),
    Spec(nb.adamic_adar_index, U, {"adamic_adar": NONNEG}, directed=True),
    Spec(nb.resource_allocation_index, U, {"resource_allocation": NONNEG},
         directed=True),
    Spec(nb.graph_distance_proximity, U, {"dist": P}, directed=True),
    Spec(nb.local_path_index, U, {"lp": NONNEG}, directed=True),
    Spec(nb.ricci_curvature_backbone, U, {"ricci_curvature": (-2.0, 1.0)}),
    Spec(nb.ricci_curvature_backbone, W, {"ricci_curvature": (-2.0, 1.0)},
         kwargs={"weight": "weight", "idleness": 0.5}, bad_weights=POSITIVE_BAD),
    Spec(nb.link_reliability, U, {"link_reliability": P},
         kwargs={"seed": 1, "samples": 5, "burn_in": 5}, label_ties=True),
    # --- unweighted sparsification -------------------------------------------
    Spec(nb.sparsify, U, {"sparsify_score": ANY}, keep=("sparsify_keep",),
         allow_inf=True),
    Spec(nb.lspar, U, {"sparsify_score": ANY}, keep=("sparsify_keep",),
         allow_inf=True),
    Spec(nb.local_degree, U, {"sparsify_score": ANY}, keep=("sparsify_keep",),
         allow_inf=True),
    # --- bipartite projections (Davis Southern Women) ------------------------
    Spec(nb.simple_projection, B, {"weight": NONNEG}),
    Spec(nb.hyper_projection, B, {"weight": NONNEG}),
    Spec(nb.hyper_projection, B, {"weight": NONNEG}, kwargs={"newman": True}),
    Spec(nb.probs_projection, B, {"weight": NONNEG}),
    Spec(nb.ycn_projection, B, {"weight": NONNEG}),
    Spec(nb.bipartite_projection, B, {"weight": NONNEG}),
    Spec(nb.bicm, B),  # returns the probability matrix
    Spec(nb.sdsm, B, {"sdsm_pvalue": P, "weight": NONNEG}, all_pairs=True),
    Spec(nb.fdsm, B, {"fdsm_pvalue": P, "weight": NONNEG, "fdsm_pvalue_se": P,
                      "fdsm_pvalue_upper": P},
         kwargs={"trials": 20, "seed": 0}, all_pairs=True),
    Spec(nb.fdsm, B, {"fdsm_pvalue": P, "weight": NONNEG, "fdsm_pvalue_se": P,
                      "fdsm_pvalue_upper": P, "sign": (-1, 1)},
         kwargs={"trials": 20, "seed": 0, "signed": True}, all_pairs=True),
    Spec(nb.fixedfill, B, {"fixedfill_pvalue": P, "weight": NONNEG}),
    Spec(nb.fixedrow, B, {"fixedrow_pvalue": P, "weight": NONNEG}),
    Spec(nb.fixedcol, B, {"fixedcol_pvalue": P, "weight": NONNEG}),
    Spec(nb.transitivity_filter, B, {"transitivity_pvalue": P},
         kwargs={"trials": 20, "seed": 0}, two_mode=True),
    Spec(nb.hierarchical_backbone, B,
         {"hierarchy": P, "fixedrow_pvalue": P, "weight": NONNEG}),
    Spec(nb.backbone_from_projection, B, {"fixedrow_pvalue": P, "weight": NONNEG},
         kwargs={"method": "fixedrow"}),
    # --- temporal (snapshots of Les Misérables) ------------------------------
    Spec(nb.observation_fraction, TM,
         {"obs_fraction": P, "n_obs": NONNEG, "n_eligible": NONNEG}),
    Spec(nb.persistence, TM, {"persistence": P, "max_run": NONNEG,
                              "mean_run": NONNEG, "n_runs": NONNEG}),
    Spec(nb.backbone_stability, TM, {"stability": P, "n_kept": NONNEG},
         kwargs={"method": "disparity_filter"}),
    Spec(nb.weight_trend, TM, {"weight_mean": NONNEG, "weight_std": NONNEG,
                               "weight_cv": NONNEG, "weight_slope": ANY}),
    Spec(nb.increase_filter, TM, {"increase_pvalue": P, "increase_weight": NONNEG,
                                  "increase_expected": NONNEG}, kwargs={"baseline": 1}),
    Spec(nb.edge_persistence_hmm, TM, {"hmm_score": P, "hmm_active_fraction": P,
                                       "hmm_n_active": NONNEG}, keep=("hmm_keep",)),
    Spec(nb.kalman_backbone, TM, {"kalman_pvalue": P, "kalman_score": ANY},
         kwargs={"method": "disparity_filter", "q": 0.5, "n_sim": 99, "seed": 0}),
]  # fmt: skip

# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------


def _inputs(kind):
    """Fresh input(s) for one scorer of *kind* (as in conftest.py's fixtures)."""
    if kind == B:
        Bg = nx.davis_southern_women_graph()
        return Bg, [n for n, d in Bg.nodes(data=True) if d["bipartite"] == 0]
    G = nx.les_miserables_graph()
    if kind == U:
        U_ = nx.Graph()
        U_.add_nodes_from(G.nodes(data=True))
        U_.add_edges_from(G.edges())
        return (U_,)
    if kind == DI:
        D_ = nx.DiGraph()
        D_.add_nodes_from(G.nodes(data=True))
        for i, (u, v, d) in enumerate(G.edges(data=True)):
            D_.add_edge(u, v, **d)
            if i % 4 == 0:  # some reciprocated edges, one in two balanced
                D_.add_edge(v, u, weight=d["weight"] + i % 8 // 4)
        return (D_,)
    return (G,)


def _label(spec):
    kwargs = ", ".join(f"{k}={v!r}" for k, v in spec.kwargs.items())
    return f"{spec.name}({kwargs})" if kwargs else spec.name


def _failures(specs, check):
    """Run *check* on every spec; one line per failing spec (empty if none)."""
    failures = []
    for spec in specs:
        try:
            check(spec)
        except (Exception, pytest.fail.Exception) as err:
            msg = str(err).split("\n", 1)[0]
            failures.append(f"{_label(spec)}: {type(err).__name__}: {msg}")
    return failures


def _mixed_labels(G):
    """Relabel to a mix of int, str and tuple labels (insertion order kept)."""
    labels = {}
    for i, n in enumerate(G):
        labels[n] = (i, (str(i), i), str(i))[i % 3]
    return nx.relabel_nodes(G, labels), labels


def _reversed(G):
    """Same graph with nodes and edges inserted in reverse order."""
    R = G.__class__()
    R.add_nodes_from(reversed(list(G.nodes(data=True))))
    edges = reversed(list(G.edges(data=True)))
    if G.is_directed():
        R.add_edges_from(edges)
    else:
        R.add_edges_from((v, u, d) for u, v, d in edges)
    return R


def _snapshot(G):
    return (
        dict(G.graph),
        {n: dict(d) for n, d in G.nodes(data=True)},
        {(u, v): dict(d) for u, v, d in G.edges(data=True)},
    )


def _edge_set(G):
    if G.is_directed():
        return set(G.edges())
    return {frozenset(e) for e in G.edges()}


def _scores(spec, H):
    """{edge: {attr: value}} for every score/keep attribute, direction-aware."""
    attrs = (*spec.scores, *spec.keep)
    out = {}
    for u, v, d in H.edges(data=True):
        key = (u, v) if H.is_directed() else frozenset((u, v))
        out[key] = {a: d[a] for a in attrs}
    return out


def _assert_same_scores(spec, expected, got, what):
    assert expected.keys() == got.keys(), f"{spec.name}: edge set changed {what}"
    for edge, values in expected.items():
        for attr, val in values.items():
            assert got[edge][attr] == pytest.approx(val, rel=1e-6, abs=1e-9), (
                f"{spec.name}: {attr!r} on {set(edge)} changed {what}"
            )


# ---------------------------------------------------------------------------
# Invariant checks
# ---------------------------------------------------------------------------


def _nodes_and_edges(spec, B, agents):
    """What a bipartite scorer returns: *B* itself, or some pairs of agents."""
    return (B, _edge_set(B)) if spec.two_mode else (agents, None)


def _check_scored_graph(spec, G, H, nodes=None, edges=None):
    name = spec.name
    assert H is not G, f"{name}: must return a new graph, not the input"
    assert type(H) is type(G) or spec.kind == B, (
        f"{name}: returned {type(H).__name__} for a {type(G).__name__} input"
    )
    assert set(H) == set(G if nodes is None else nodes), f"{name}: node set changed"
    if edges is not None:
        assert _edge_set(H) == edges, f"{name}: edge set changed"
    for attr in spec.node_attrs:
        missing = [n for n, d in H.nodes(data=True) if attr not in d]
        assert not missing, f"{name}: node attribute {attr!r} missing on {missing[:3]}"
    for u, v, d in H.edges(data=True):
        for attr in spec.keep:
            assert attr in d, f"{name}: edge ({u!r}, {v!r}) lacks {attr!r}"
            assert isinstance(d[attr], bool), f"{name}: {attr!r} is not a bool"
        for attr, (lo, hi) in spec.scores.items():
            assert attr in d, f"{name}: edge ({u!r}, {v!r}) lacks {attr!r}"
            val = d[attr]
            assert not math.isnan(val), f"{name}: {attr!r} is NaN on ({u!r}, {v!r})"
            assert spec.allow_inf or math.isfinite(val), (
                f"{name}: {attr!r} = {val} is not finite on ({u!r}, {v!r})"
            )
            assert math.isinf(val) or lo <= val <= hi, (
                f"{name}: {attr!r} = {val} outside [{lo}, {hi}] on ({u!r}, {v!r})"
            )


def _check_graph_scorer(spec, G):
    name = spec.name
    before = _snapshot(G)
    H = spec(G)
    assert _snapshot(G) == before, f"{name}: input graph was mutated"
    _check_scored_graph(spec, G, H, edges=_edge_set(G))
    scores = _scores(spec, H)

    if spec.order_invariant:
        _assert_same_scores(
            spec,
            scores,
            _scores(spec, spec(_reversed(G))),
            "when insertion order is reversed",
        )

    M, labels = _mixed_labels(G)
    HM = spec(M)
    _check_scored_graph(spec, M, HM, edges=_edge_set(M))
    if spec.order_invariant and not spec.label_ties:
        key = tuple if G.is_directed() else frozenset
        relabeled = {
            key(labels[n] for n in edge): vals for edge, vals in scores.items()
        }
        _assert_same_scores(spec, relabeled, _scores(spec, HM), "with mixed labels")

    other = nx.Graph(G) if G.is_directed() else nx.DiGraph(G)
    if spec.directed:
        before = _snapshot(other)
        HD = spec(other)
        assert _snapshot(other) == before, f"{name}: directed input was mutated"
        _check_scored_graph(spec, other, HD, edges=_edge_set(other))
    else:
        with pytest.raises(nx.NetworkXNotImplemented):
            spec(other)

    empty = G.__class__
    for E in (empty(), nx.empty_graph(3, create_using=empty)):
        HE = spec(E)
        assert set(HE) == set(E), f"{name}: empty graph lost or gained nodes"
        assert HE.number_of_edges() == 0, f"{name}: empty graph gained edges"

    for cls in (nx.MultiGraph, nx.MultiDiGraph):
        multi = cls()
        multi.add_edge(0, 1, weight=5.0)
        multi.add_edge(0, 1, weight=1.0)
        multi.add_edge(1, 2, weight=2.0)
        with pytest.raises(nx.NetworkXNotImplemented):
            spec(multi)


def _check_bipartite_scorer(spec, Bg, women):
    name = spec.name
    before = _snapshot(Bg)
    H = spec(Bg, women)
    assert _snapshot(Bg) == before, f"{name}: input graph was mutated"
    from_gen = spec(Bg, (w for w in women))

    if isinstance(H, np.ndarray):
        n_artifacts = Bg.number_of_nodes() - len(women)
        assert H.shape == (len(women), n_artifacts), f"{name}: wrong matrix shape"
        assert np.all((H >= 0) & (H <= 1)), f"{name}: probabilities outside [0, 1]"
        np.testing.assert_allclose(from_gen, H, err_msg=f"{name}: generator input")
    else:
        nodes, edges = _nodes_and_edges(spec, Bg, women)
        _check_scored_graph(spec, Bg, H, nodes=nodes, edges=edges)
        n = len(women)
        if spec.all_pairs:
            assert H.number_of_edges() == n * (n - 1) // 2, f"{name}: not all pairs"
        assert _edge_set(from_gen) == _edge_set(H), f"{name}: generator input"
        _check_scored_graph(spec, Bg, from_gen, nodes=nodes, edges=edges)

    M, labels = _mixed_labels(Bg)
    HM = spec(M, [labels[w] for w in women])
    if not isinstance(HM, np.ndarray):
        nodes, edges = _nodes_and_edges(spec, M, [labels[w] for w in women])
        _check_scored_graph(spec, M, HM, nodes=nodes, edges=edges)

    E = spec(nx.Graph(), [])
    assert len(E) == 0, f"{name}: empty bipartite graph should give empty output"

    small = nx.Graph([("a", "x"), ("b", "x"), ("a", "y"), ("c", "y")])
    for agents in (["a", "x"], ["a", "b"]):  # an edge inside / outside the set
        with pytest.raises(nx.NetworkXError, match="one side"):
            spec(small, agents)
    for cls in (nx.DiGraph, nx.MultiGraph):
        with pytest.raises(nx.NetworkXNotImplemented):
            spec(cls(small), ["a", "b", "c"])


def _check_temporal_scorer(spec, G):
    """Snapshot k of G lacks every third edge from the k-th; all nodes present.

    Every edge is then eligible in all three steps and observed in two, so
    no score is NaN.
    """
    name = spec.name
    edges = list(G.edges(data=True))
    S = {}
    for k in range(3):
        S[k] = G.__class__()
        S[k].add_nodes_from(G.nodes(data=True))
        S[k].add_edges_from(e for i, e in enumerate(edges) if i % 3 != k)
    before = {t: _snapshot(g) for t, g in S.items()}
    H = spec(S)
    assert {t: _snapshot(g) for t, g in S.items()} == before, f"{name}: mutated"
    _check_scored_graph(spec, nx.Graph(), H, nodes=G, edges=_edge_set(G))
    scores = _scores(spec, H)
    reverse = {t: _reversed(S[t]) for t in reversed(S)}
    for other, what in ((reverse, "in reverse order"), (list(S.values()), "as a list")):
        _assert_same_scores(spec, scores, _scores(spec, spec(other)), what)

    _, labels = _mixed_labels(G)
    HM = spec({t: nx.relabel_nodes(g, labels) for t, g in S.items()})
    relabeled = {frozenset(labels[n] for n in e): x for e, x in scores.items()}
    _assert_same_scores(spec, relabeled, _scores(spec, HM), "with mixed labels")

    D = {t: nx.DiGraph(g) for t, g in S.items()}
    HD = spec(D)
    _check_scored_graph(spec, nx.DiGraph(), HD, nodes=G, edges=_edge_set(nx.DiGraph(G)))

    with pytest.raises(nx.NetworkXNotImplemented):
        spec({**S, 1: nx.MultiGraph(S[1])})
    HE = spec([nx.empty_graph(3), nx.Graph()])
    assert set(HE) == {0, 1, 2} and HE.number_of_edges() == 0


def _check(spec):
    if spec.kind == B:
        _check_bipartite_scorer(spec, *_inputs(B))
    elif spec.kind == TM:
        _check_temporal_scorer(spec, *_inputs(W))
    else:
        _check_graph_scorer(spec, *_inputs(spec.kind))


# One test per input kind, each looping over its scorers; a failure lists every
# scorer that broke the contract, with the first line of its error.
# Les Misérables has leaves, so it cannot be scaled to a doubly stochastic matrix.
@pytest.mark.filterwarnings("ignore:doubly_stochastic_filter:RuntimeWarning")
@pytest.mark.parametrize("kind", [W, U, DI, B, TM])
def test_contract(kind):
    specs = [spec for spec in REGISTRY if spec.kind == kind]
    assert specs
    failures = _failures(specs, _check)
    assert not failures, "\n".join(failures)


def _check_rejects_invalid_weights(spec):
    for bad, pattern in spec.bad_weights.items():
        G = nx.path_graph(4, create_using=nx.DiGraph if spec.kind == DI else nx.Graph)
        nx.set_edge_attributes(G, 1.0, "weight")
        if bad is MISSING:
            del G[1][2]["weight"]
        else:
            G[1][2]["weight"] = bad
        try:
            spec(G)
        except nx.NetworkXError as err:
            assert pattern is None or re.search(pattern, str(err)), (
                f"weight {bad!r} raised {err!r}, expected /{pattern}/"
            )
        else:
            pytest.fail(f"accepted invalid weight {bad!r}")


def test_rejects_invalid_weights():
    validating = [spec for spec in REGISTRY if spec.bad_weights]
    failures = _failures(validating, _check_rejects_invalid_weights)
    assert not failures, "\n".join(failures)


# ---------------------------------------------------------------------------
# Rules for parameters that several functions share (#202)
# ---------------------------------------------------------------------------


def _with_parameter(name):
    """Every public function with a parameter called *name*."""
    functions = {n: getattr(nb, n) for n in nb.__all__}
    return {
        n
        for n, f in functions.items()
        if inspect.isfunction(inspect.unwrap(getattr(f, "orig_func", f)))
        and name in inspect.signature(f).parameters
    }


def test_text_weight_is_rejected_everywhere():
    """Every scorer that reads weights by default refuses a weight that is text."""
    tested = {spec.name for spec in REGISTRY if "heavy" in spec.bad_weights}
    modules = (nb.statistical, nb.structural, nb.hybrid)
    scorers = {n for module in modules for n in module.__all__}
    aliases = {"disparity", "mlf", "lans"}
    assert (_with_parameter("weight") & scorers) - aliases <= tested

    def check(spec):
        G = nx.DiGraph([(0, 1), (1, 2), (2, 0)])
        nx.set_edge_attributes(G, "heavy", "weight")
        with pytest.raises(nx.NetworkXError) as err:
            spec(G)
        # They raised TypeError up to v0.4.0, which code may still catch.
        assert isinstance(err.value, TypeError)

    modules = ("nx_backbone.statistical", "nx_backbone.hybrid")
    specs = [s for s in REGISTRY if inspect.unwrap(s.func).__module__ in modules]
    assert len(specs) > 15
    failures = _failures(specs, check)
    assert not failures, "\n".join(failures)


@pytest.mark.filterwarnings("ignore")
def test_decimal_weights_score_like_floats():
    """A scorer that takes a weight of type Decimal gives the same scores."""
    ties = nx.Graph()
    rng = random.Random(4)
    for u, v in nx.gnm_random_graph(12, 30, seed=4).edges():
        ties.add_edge(u, v, weight=round(rng.uniform(0.1, 9), 1))
    exact = ties.copy()
    for _, _, data in exact.edges(data=True):
        data["weight"] = Decimal(str(data["weight"]))

    def check(spec):
        weights = nx.get_edge_attributes(ties, "weight")
        try:
            expected = spec(ties)
        except nx.NetworkXError:  # polya_filter without a needs whole numbers
            with pytest.raises(nx.NetworkXError):
                spec(exact)
            return
        H = spec(exact)
        assert list(H.edges()) == list(expected.edges())
        for u, v, data in expected.edges(data=True):
            for key, x in data.items():
                if key == "weight" and x == weights[u, v]:
                    continue
                y = H.edges[u, v][key]
                assert y == x or float(y) == pytest.approx(float(x), rel=1e-9), key

    specs = [s for s in REGISTRY if s.kind == "weighted"]
    assert len(specs) > 40
    failures = _failures(specs, check)
    assert not failures, "\n".join(failures)


def _edge_data(H):
    return sorted((str({u, v}), str(d)) for u, v, d in H.edges(data=True))


def _scored_edges(H):
    """``{(u, v): attributes}`` without the weight."""
    return {
        (u, v): {k: x for k, x in d.items() if k != "weight"}
        for u, v, d in H.edges(data=True)
    }


def _snapshots():
    G = nx.les_miserables_graph()
    edges = list(G.edges(data=True))
    return [nx.Graph(e for i, e in enumerate(edges) if i % 4 != k) for k in range(4)]


def _layout(seed):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    G = nx.karate_club_graph()
    fig, ax = nb.compare_graphs(G, G, seed=seed)
    plt.close(fig)
    return [c.get_offsets().tolist() for c in ax.collections]


# {function: result for a seed}.  A new function with a ``seed`` needs a row.
SEEDED = {
    "effective_resistance_sparsifier": lambda s: _edge_data(
        nb.effective_resistance_sparsifier(nx.les_miserables_graph(), 100, seed=s)
    ),
    "modularity_backbone": lambda s: _edge_data(
        nb.modularity_backbone(nx.les_miserables_graph(), seed=s)
    ),
    "link_reliability": lambda s: _edge_data(
        nb.link_reliability(nx.karate_club_graph(), 5, 5, seed=s)
    ),
    "sparsify": lambda s: _edge_data(
        nb.sparsify(nx.karate_club_graph(), escore="random", seed=s)
    ),
    "hypergraph_resistance_sparsifier": lambda s: repr(
        nb.hypergraph_resistance_sparsifier(
            [(i, i + 1, i % 3 + 20) for i in range(15)], 10, seed=s
        )
    ),
    "fdsm": lambda s: _edge_data(nb.fdsm(*_inputs(B), trials=20, seed=s)),
    "transitivity_filter": lambda s: _edge_data(
        nb.transitivity_filter(*_inputs(B), trials=20, seed=s)
    ),
    "fastball": lambda s: nb.fastball(
        np.random.default_rng(0).integers(0, 2, (12, 12)), seed=s
    ).tolist(),
    "bootstrap_support": lambda s: _edge_data(
        nb.bootstrap_support(
            nx.les_miserables_graph(), "disparity_filter", n_resamples=10, seed=s
        )
    ),
    "matching_coarsening": lambda s: _edge_data(
        nb.matching_coarsening(
            nx.les_miserables_graph(), 20, score="algebraic_distance", seed=s
        )
    ),
    "check_null": lambda s: str(
        nb.check_null(
            nx.les_miserables_graph(), n_simulations=3, statistics=["edges"], seed=s
        )
    ),
    "qap_test": lambda s: nb.qap_test(
        nx.karate_club_graph(), nx.path_graph(34), n_permutations=20, seed=s
    ).null_distribution.tolist(),
    "compare_graphs": _layout,
    "edge_persistence_hmm": lambda s: _edge_data(
        nb.edge_persistence_hmm(_snapshots(), n_init=2, seed=s)
    ),
    "kalman_backbone": lambda s: _edge_data(
        nb.kalman_backbone(_snapshots(), "disparity_filter", q=0.5, n_sim=99, seed=s)
    ),
    "structural_equivalence": lambda s: str(
        nb.structural_equivalence(nx.les_miserables_graph(), 20, seed=s)
    ),
    "bipartite_coarsening": lambda s: str(
        nb.bipartite_coarsening(
            nb.load_dataset("southern_women"),
            {0: 5},
            method="label_propagation",
            seed=s,
        ).nodes(data="members")
    ),
}

SEED_KINDS = {
    "None": lambda: None,
    "int": lambda: 5,
    "NumPy integer": lambda: np.int64(5),
    "random.Random": lambda: random.Random(5),
    "RandomState": lambda: np.random.RandomState(5),
    "Generator": lambda: np.random.default_rng(5),
}


def _check_seed_kinds(kinds):
    assert SEEDED.keys() == _with_parameter("seed")
    names = set(SEEDED)
    if importlib.util.find_spec("matplotlib") is None:
        names.remove("compare_graphs")
    failures = []
    for name in sorted(names):
        for kind in kinds:
            try:
                got = [SEEDED[name](SEED_KINDS[kind]()) for _ in range(2)]
                if kind == "NumPy integer":
                    got[0] = SEEDED[name](5)
            except Exception as err:
                failures.append(f"{name}: {kind}: {err!r}")
                continue
            if kind != "None" and got[0] != got[1]:
                failures.append(f"{name}: {kind} does not repeat its result")
    assert not failures, "\n".join(failures)


def test_every_seed_accepts_every_kind():
    """Integers, ``random.Random`` and ``None``; a NumPy integer is an integer."""
    _check_seed_kinds(["None", "int", "NumPy integer", "random.Random"])


def test_every_seed_accepts_numpy_random_objects(dispatch_once):
    _check_seed_kinds(["RandomState", "Generator"])


def test_a_generator_object_moves_on():
    """The same ``random.Random`` gives new draws in the next call."""
    seed = random.Random(5)
    for name in ("fastball", "fdsm", "sparsify"):
        assert SEEDED[name](seed) != SEEDED[name](seed), name


def _with_disparity():
    return nb.disparity_filter(nx.les_miserables_graph())


# {function: result for an mtc}.  A new function with an ``mtc`` needs a row.
CORRECTED = {
    "threshold_filter": lambda mtc: _edge_data(
        nb.threshold_filter(_with_disparity(), "disparity_pvalue", 0.05, mtc=mtc)
    ),
    "backbone_from_weighted": lambda mtc: _edge_data(
        nb.backbone_from_weighted(nx.les_miserables_graph(), "mlf", mtc=mtc)
    ),
    "backbone_from_projection": lambda mtc: _edge_data(
        nb.backbone_from_projection(*_inputs(B), alpha=0.2, mtc=mtc)
    ),
    "hierarchical_backbone": lambda mtc: _edge_data(
        nb.hierarchical_backbone(*_inputs(B), mtc=mtc)
    ),
    "describe_backbone": lambda mtc: nb.describe_backbone(
        "disparity_filter", alpha=0.05, mtc=mtc
    ),
    "bootstrap_support": lambda mtc: _edge_data(
        nb.bootstrap_support(
            nx.les_miserables_graph(), "mlf", n_resamples=5, seed=1, mtc=mtc
        )
    ),
    "backbone_stability": lambda mtc: _edge_data(
        nb.backbone_stability(_snapshots(), "mlf", mtc=mtc)
    ),
    "edge_persistence_hmm": lambda mtc: _edge_data(
        nb.edge_persistence_hmm(_snapshots(), observe="keep", method="mlf", mtc=mtc)
    ),
}


def test_none_means_no_correction_everywhere():
    """``mtc=None`` and ``mtc="none"`` are the same, and a correction is not."""
    assert CORRECTED.keys() == _with_parameter("mtc")
    corrected = {
        **CORRECTED,
        "adjust_pvalues": lambda mtc: nb.adjust_pvalues([0.01, 0.5, math.nan], mtc),
    }
    failures = []
    for name, call in corrected.items():
        try:
            none = str(call("none"))
            if str(call(None)) != none:
                failures.append(f"{name}: None differs from 'none'")
            if str(call("bonferroni")) == none:
                failures.append(f"{name}: the correction has no effect")
        except Exception as err:
            failures.append(f"{name}: {err!r}")
    assert not failures, "\n".join(failures)
    # Where a correction does not apply, neither spelling of "none" is one.
    for mtc in (None, "none"):
        nb.edge_persistence_hmm(_snapshots(), mtc=mtc)
        nb.edge_persistence_hmm(_snapshots(), observe="pvalue", method="mlf", mtc=mtc)
        H = nb.high_salience_skeleton(nx.les_miserables_graph())
        nb.threshold_filter(H, "salience", 0.5, mode="above", mtc=mtc)


def test_solver_limits_come_in_one_order():
    """``max_iter`` right before ``tol``, so that positional calls look alike."""
    for name in _with_parameter("max_iter") & _with_parameter("tol"):
        params = inspect.signature(getattr(nb, name)).parameters
        if params["tol"].kind is inspect.Parameter.KEYWORD_ONLY:
            continue
        order = list(params)
        assert order.index("tol") == order.index("max_iter") + 1, name


# ---------------------------------------------------------------------------
# What is refused or warned about
# ---------------------------------------------------------------------------


def _warned(func, *args, **kwargs):
    """Result of the call and its deprecation messages, all from this file."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = func(*args, **kwargs)
    caught = [w for w in caught if w.category is DeprecationWarning]
    assert all(w.filename == __file__ for w in caught)
    return result, [str(w.message) for w in caught]


# Refuse a missing weight, but take ``weight=None`` for "every edge counts as 1"
# (or as 0 against a threshold, where that makes a difference).
NONE_IS_UNWEIGHTED = {
    "global_threshold_filter": 0,
    "strongest_n_ties": 1,
    "global_sparsification": 1,
    "primary_linkage_analysis": 1,
    "edge_betweenness_filter": 1,
    "maximum_spanning_tree_backbone": 1,
    "modularity_backbone": 1,
}


def test_weight_none_means_unweighted():
    """The missing weights themselves are in :func:`test_rejects_invalid_weights`."""

    def check(spec):
        for G in (_inputs(W)[0], nx.karate_club_graph(), nx.empty_graph(3)):
            bare = nx.Graph(G.edges())
            if bare:
                with pytest.raises(nx.NetworkXError) as err:
                    spec(bare)
                fix = "nx.set_edge_attributes(G, 1, 'weight')"
                assert fix in str(err.value)
            ones = bare.copy()
            nx.set_edge_attributes(ones, NONE_IS_UNWEIGHTED[spec.name], "weight")
            weighted = nx.Graph()
            weighted.add_edges_from(G.edges(data=True))
            expected = spec(ones)
            for H in (bare, weighted):
                got = spec.func(H, weight=None, **spec.kwargs)
                assert _scored_edges(got) == _scored_edges(expected)
                assert got.nodes == expected.nodes
        assert spec(nx.empty_graph(3)).number_of_edges() == 0

    specs = [spec for spec in REGISTRY if spec.name in NONE_IS_UNWEIGHTED]
    assert {spec.name for spec in specs} == NONE_IS_UNWEIGHTED.keys()
    failures = _failures(specs, check)
    assert not failures, "\n".join(failures)


def test_misspelled_score_raises():
    G = nb.disparity_filter(nx.les_miserables_graph())
    nx.set_node_attributes(G, 1, "group")
    filters = {
        "threshold_filter": lambda G, s, **kw: nb.threshold_filter(G, s, 0.5, **kw),
        "fraction_filter": lambda G, s, **kw: nb.fraction_filter(G, s, 0.5, **kw),
        "boolean_filter": nb.boolean_filter,
    }
    for name, keep in filters.items():
        for H in (G, nx.DiGraph(G), nx.MultiGraph(G)):
            with pytest.raises(nx.NetworkXError, match=r"'pval'.*'disparity_pvalue'"):
                keep(H, "pval")
        assert len(keep(nx.empty_graph(3), "pval")) == 3
        some = nx.path_graph(4)
        some[0][1]["pval"] = 0.1
        assert list(keep(some, "pval").edges()) == [(0, 1)]
        # An attribute that is there but empty is not a misspelled one.
        some[0][1]["pval"] = None
        assert keep(some, "pval").number_of_edges() == 0
        if name != "boolean_filter":
            with pytest.raises(nx.NetworkXError, match=r"nodes.*'pval'.*'group'"):
                keep(G, "pval", filter_on="nodes")
            assert len(keep(nx.Graph(), "pval", filter_on="nodes")) == 0


# On these small graphs, two fits have no solution inside their range and say so.
@pytest.mark.filterwarnings("ignore:doubly_stochastic_filter. Sinkhorn-Knopp")
@pytest.mark.filterwarnings("ignore:disparity_filter. the maximum-likelihood a")
def test_no_scorer_leaves_every_edge_unscored():
    """Also on graphs too small to test; the filters would refuse the result."""
    graphs = [nx.Graph([(0, 0)]), nx.path_graph(2), nx.star_graph(3)]
    graphs += [nx.DiGraph([(0, 0)]), nx.path_graph(3, nx.DiGraph)]
    tried, failures = set(), []
    for spec, G in itertools.product(REGISTRY, graphs):
        if spec.kind not in (W, U, DI):
            continue
        G = G.copy()
        nx.set_edge_attributes(G, 2, "weight")
        try:
            H = spec(G)
        except (nx.NetworkXException, ValueError):
            continue
        tried.add(spec.name)
        for key in (*spec.scores, *spec.keep):
            if not any(key in d for *_, d in H.edges(data=True)):
                failures.append(f"{_label(spec)}: {key} on {G}")
    assert len(tried) > 50
    assert not failures, "\n".join(failures)


# {function: call with an alpha}.  A new function with an ``alpha`` needs a row.
ALPHAS = {
    "fixedfill": lambda a: nb.fixedfill(*_inputs(B), alpha=a),
    "fixedrow": lambda a: nb.fixedrow(*_inputs(B), alpha=a),
    "fixedcol": lambda a: nb.fixedcol(*_inputs(B), alpha=a),
    "backbone_from_projection": lambda a: nb.backbone_from_projection(
        *_inputs(B), alpha=a
    ),
    "backbone_from_weighted": lambda a: nb.backbone_from_weighted(*_inputs(W), alpha=a),
    "multiple_linkage_analysis": lambda a: nb.multiple_linkage_analysis(
        *_inputs(W), alpha=a
    ),
    "hierarchical_backbone": lambda a: nb.hierarchical_backbone(*_inputs(B), alpha=a),
    "describe_backbone": lambda a: nb.describe_backbone("disparity_filter", alpha=a),
    "statistically_validated_hypergraph": lambda a: (
        nb.statistically_validated_hypergraph([(1, 2)] * 3, alpha=a)
    ),
    "statistically_validated_cores": lambda a: nb.statistically_validated_cores(
        [(1, 2)] * 3, alpha=a
    ),
}
# {function: call with max_iter and tol}.
SOLVERS = {
    "bicm": lambda **kw: nb.bicm(*_inputs(B), **kw),
    "ecm_filter": lambda **kw: nb.ecm_filter(*_inputs(W), nonconvergence="warn", **kw),
    "doubly_stochastic_filter": lambda **kw: nb.doubly_stochastic_filter(
        *_inputs(W), **kw
    ),
    "adaptive_flow_backbone": lambda **kw: nb.adaptive_flow_backbone(*_inputs(W), **kw),
    "edge_persistence_hmm": lambda **kw: nb.edge_persistence_hmm(_snapshots(), **kw),
}
# {function: call with an exponent}.
EXPONENTS = {
    "lspar": lambda s: nb.lspar(*_inputs(U), s=s),
    "local_degree": lambda s: nb.local_degree(*_inputs(U), s=s),
    "sparsify": lambda s: nb.sparsify(*_inputs(U), s=s, filter="degree"),
}
# {function: its parameters without effect, with their defaults}.
_PROJECTION = {"projection_max_iter": 1000, "projection_tol": 1e-12}
NO_EFFECT = {
    "sdsm": {"alpha": 0.05, "weight": None, **_PROJECTION},
    "fdsm": {"alpha": 0.05, **_PROJECTION},
    "fixedfill": _PROJECTION,
    "fixedrow": _PROJECTION,
    "fixedcol": _PROJECTION,
    "backbone_from_projection": _PROJECTION,
    "ycn_projection": {"max_iter": 1000, "tol": 1e-12},
    "bipartite_projection": {"max_iter": 1000, "tol": 1e-12},
}


@pytest.mark.filterwarnings("ignore::RuntimeWarning")  # one iteration is too few
def test_impossible_values_raise():
    def without_effect(name):
        return {n for n, params in NO_EFFECT.items() if name in params}

    aliases = {"svh", "svc"}
    assert ALPHAS.keys() == _with_parameter("alpha") - without_effect("alpha") - aliases
    for name in ("max_iter", "tol"):
        assert SOLVERS.keys() == _with_parameter(name) - without_effect(name)

    good, bad = [], []
    for name, call in ALPHAS.items():
        # The hypergraph methods never took 0.
        fine = (1,) if name.startswith("statistically") else (0, 1)
        good += [(name, call, (a,), {}) for a in fine]
        bad += [(name, call, (a,), {}) for a in (-0.1, 1.01, math.inf, math.nan)]
    for name, call in EXPONENTS.items():
        good += [(name, call, (s,), {}) for s in (0, 2)]
        bad.append((name, call, (-0.1,), {}))
    for name, call in SOLVERS.items():
        good.append((name, call, (), {"max_iter": 1}))
        if name != "adaptive_flow_backbone":  # needs a positive tolerance
            good.append((name, call, (), {"tol": 0, "max_iter": 20}))
        for kw in ({"max_iter": 0}, {"tol": -1e-9}, {"tol": math.nan}):
            bad.append((name, call, (), kw))
    failures = []
    for name, call, args, kwargs in good:
        try:
            call(*args, **kwargs)
        except nx.ExceededMaxIterations:
            pass  # one iteration was too few, but it is a valid limit
        except ValueError as err:
            failures.append(f"{name}{args or kwargs} raised {err!r}")
    for name, call, args, kwargs in bad:
        try:
            call(*args, **kwargs)
        except ValueError:
            continue
        failures.append(f"{name}{args or kwargs} did not raise")
    assert not failures, "\n".join(failures)
    # Another use of *s* accepts what it did.
    with pytest.raises(ValueError, match="exponent"):
        nb.lspar(*_inputs(U), s=math.nan)
    nb.sparsify(*_inputs(U), s=-1, filter="threshold")
    # The projection models have a way to ask for every pair.
    for name in ("fixedfill", "fixedrow", "fixedcol", "backbone_from_projection"):
        assert ALPHAS[name](None).number_of_edges() == 18 * 17 // 2


def test_parameters_without_effect_warn_when_set(dispatch_once):
    bg, women = _inputs(B)
    for name, params in NO_EFFECT.items():
        func = getattr(nb, name)
        kwargs = {"seed": 1, "trials": 50} if name == "fdsm" else {}
        H, messages = _warned(func, bg, women, **kwargs)
        assert not messages, name
        expected = _edge_data(H)
        signature = inspect.signature(func).parameters
        for param, default in params.items():
            assert signature[param].default == default
            for value in (default, 7):
                call = {**kwargs, param: value}
                H, messages = _warned(func, bg, women, **call)
                assert _edge_data(H) == expected
                assert len(messages) == 1, (name, param)
                start = f"{name}: {param} has no effect"
                assert messages[0].startswith(start)
        # By position as well.
        last = max(list(signature).index(p) for p in params)
        args = [kwargs.get(n, p.default) for n, p in signature.items()][2 : last + 1]
        rest = {k: v for k, v in kwargs.items() if list(signature).index(k) > last}
        H, messages = _warned(func, bg, women, *args, **rest)
        assert _edge_data(H) == expected
        assert len(messages) == 1 and all(p in messages[0] for p in params)
    # Through a wrapper the warning still points at the caller.
    _, messages = _warned(nb.backbone, bg, method="sdsm", projection_tol=1)
    assert len(messages) == 1


def test_seed_record_is_plain():
    """What a result stores about its seed can be written to a file."""
    from nx_backbone._typing import seed_record

    records = {kind: seed_record(seed()) for kind, seed in SEED_KINDS.items()}
    assert records["None"] is None
    assert type(records["int"]) is type(records["NumPy integer"]) is int
    assert all(isinstance(r, str) for k, r in records.items() if k[0] in "rRG")


def test_no_cutoff_takes_nan():
    """Every comparison with NaN is false, so that nothing would be kept."""
    G = nb.disparity_filter(nx.les_miserables_graph())
    calls = {
        "threshold": (
            lambda: nb.threshold_filter(G, "disparity_pvalue", math.nan),
            lambda: nb.threshold_filter(G, "weight", math.nan, mode="above"),
            lambda: nb.global_threshold_filter(G, math.nan),
        ),
        "s must": (lambda: nb.sparsify(G, filter="threshold", s=math.nan),),
        "c must": (lambda: nb.glab_filter(G, c=math.nan),),
    }
    for name, functions in calls.items():
        for call in functions:
            with pytest.raises(ValueError, match=name):
                call()


# Under the null model of these, a unit of weight can join a node to itself, so
# self-loops belong to the data.  Without them the p-values would be too small.
SELF_LOOPS_COUNT = {
    "marginal_likelihood_filter",
    "noise_corrected_filter",
    "hypergeometric_filter",
    "bootstrap_support",  # draws one more number, so the other draws differ
}


# The example graph cannot be scaled to a doubly stochastic matrix.
@pytest.mark.filterwarnings("ignore:doubly_stochastic_filter. Sinkhorn-Knopp")
def test_self_loops_do_not_change_the_other_edges():
    failures = []
    for spec in REGISTRY:
        if spec.kind not in (W, U, DI) or spec.name in SELF_LOOPS_COUNT:
            continue
        (G,) = _inputs(spec.kind)
        L = G.copy()
        node = next(iter(L))
        L.add_edge(node, node, weight=50)
        H, K = spec(G), spec(L)
        loop = K.edges[node, node]
        for name, x in loop.items():
            if name.endswith("_pvalue") and x != 1:
                failures.append(f"{_label(spec)}: {name} of a self-loop is {x}")
            if name.endswith("_keep") and x:
                failures.append(f"{_label(spec)}: keeps the self-loop")
        K.remove_edge(node, node)
        for u, v, data in H.edges(data=True):
            for name, x in data.items():
                y = K.edges[u, v][name]
                if x != y and not (
                    isinstance(x, float) and x == pytest.approx(y, nan_ok=True)
                ):
                    failures.append(f"{_label(spec)}: {name} of {u, v}: {x} != {y}")
                    break
    assert not failures, "\n".join(failures)
