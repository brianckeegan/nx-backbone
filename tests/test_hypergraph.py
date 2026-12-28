"""Tests for hypergraph backbone extraction (MDL method, Kirkley et al. 2026)."""

import itertools
import math
import random
from fractions import Fraction

import pytest

from nx_backbone import (
    HypergraphBackbone,
    ValidatedHypergraph,
    hypergraph_compression_ratio,
    intersection_graph,
    local_mdl_hypergraph_backbone,
    maximal_hyperedges,
    mdl_hypergraph_backbone,
    order_filter,
    s_components,
    statistically_validated_cores,
    statistically_validated_hypergraph,
    svc,
    svh,
)
from nx_backbone import hypergraph as hg
from nx_backbone.hypergraph import (
    _bh_threshold,
    _child_codelength,
    _log2_binom,
    _parent_codelength,
    _reduced_mutual_information,
    _weight_codelength,
)

# ---------------------------------------------------------------------------
# Fixtures / helpers
# ---------------------------------------------------------------------------


def simplex_with_subfaces(nodes, min_order=4):
    """A top face plus all of its nested sub-hyperedges down to ``min_order``."""
    nodes = list(nodes)
    edges = [tuple(nodes)]
    for k in range(min_order, len(nodes)):
        edges.extend(itertools.combinations(nodes, k))
    return edges


# ---------------------------------------------------------------------------
# Information-theoretic primitives
# ---------------------------------------------------------------------------


def test_rmi_symmetric_and_identity():
    n_nodes = 12
    for size_p, size_c, overlap in [
        (5, 4, 4),
        (5, 3, 3),
        (5, 2, 2),
        (4, 4, 3),
        (6, 3, 2),
    ]:
        case = (size_p, size_c, overlap)
        r_pc = _reduced_mutual_information(size_p, size_c, overlap, n_nodes)
        r_cp = _reduced_mutual_information(size_c, size_p, overlap, n_nodes)
        assert r_pc == pytest.approx(r_cp), case  # R is symmetric (Eqs. 9-10)

        # R(c, p) == H(c) - H(c|p)  (Eq. 9), using L=1 so the log L term cancels.
        h_c = _parent_codelength(size_c, 1, n_nodes)
        h_c_given_p = _child_codelength(size_c, size_p, overlap, 1, n_nodes)
        assert r_pc == pytest.approx(h_c - h_c_given_p), case


def test_rmi_positive_for_nesting_when_universe_large():
    # Nested c ⊂ p gives positive RMI once N is sufficiently larger than |p|.
    assert _reduced_mutual_information(5, 4, 4, 20) > 0
    # ...and can be non-positive when the universe is tiny.
    assert _reduced_mutual_information(5, 4, 4, 5) <= 0


# ---------------------------------------------------------------------------
# intersection_graph
# ---------------------------------------------------------------------------


def test_intersection_graph_basic():
    I = intersection_graph([(1, 2, 3), (2, 3, 4), (5, 6)])
    assert I.number_of_nodes() == 3
    assert I.number_of_edges() == 1  # only the first two overlap
    assert I[0][1]["overlap"] == 2
    assert I.nodes[0]["members"] == frozenset({1, 2, 3})


def test_intersection_graph_disjoint_has_no_edges():
    I = intersection_graph([(0, 1), (2, 3), (4, 5)])
    assert I.number_of_nodes() == 3
    assert I.number_of_edges() == 0


def test_intersection_graph_s_threshold():
    G = [(1, 2, 3), (2, 3, 4), (5, 6)]
    assert intersection_graph(G, s=1).number_of_edges() == 1
    assert intersection_graph(G, s=2).number_of_edges() == 1  # overlap is exactly 2
    assert intersection_graph(G, s=3).number_of_edges() == 0


def test_intersection_graph_invalid_s_raises():
    with pytest.raises(ValueError):
        intersection_graph([(1, 2, 3)], s=0)


# ---------------------------------------------------------------------------
# Structural methods: inclusion reduction, order filter, s-components
# ---------------------------------------------------------------------------


def test_maximal_hyperedges_removes_subsets():
    result = maximal_hyperedges([(1, 2, 3), (1, 2), (2, 3), (4, 5), (4, 5, 6)])
    assert set(result) == {frozenset({1, 2, 3}), frozenset({4, 5, 6})}
    # Ordered by decreasing size.
    assert [len(e) for e in result] == sorted((len(e) for e in result), reverse=True)


def test_maximal_hyperedges_nested_chain():
    assert maximal_hyperedges([(1,), (1, 2), (1, 2, 3)]) == [frozenset({1, 2, 3})]


def test_maximal_hyperedges_all_maximal():
    result = maximal_hyperedges([(1, 2), (3, 4), (5, 6)])
    assert set(result) == {frozenset({1, 2}), frozenset({3, 4}), frozenset({5, 6})}


def test_maximal_hyperedges_merges_duplicates():
    assert maximal_hyperedges([(1, 2, 3), (3, 2, 1)]) == [frozenset({1, 2, 3})]


def test_order_filter_min_max_and_orders():
    G = [(1, 2), (1, 2, 3), (1, 2, 3, 4)]
    assert set(order_filter(G, min_order=3)) == {
        frozenset({1, 2, 3}),
        frozenset({1, 2, 3, 4}),
    }
    assert order_filter(G, max_order=2) == [frozenset({1, 2})]
    assert order_filter(G, min_order=3, max_order=3) == [frozenset({1, 2, 3})]
    assert set(order_filter(G, orders=[2, 4])) == {
        frozenset({1, 2}),
        frozenset({1, 2, 3, 4}),
    }


def test_order_filter_invalid_range_raises():
    with pytest.raises(ValueError):
        order_filter([(1, 2, 3)], min_order=4, max_order=2)


def test_s_components_threshold():
    G = [(1, 2, 3), (2, 3, 4), (5, 6, 7)]
    # s=1 and s=2: first two hyperedges connect; the third is isolated.
    for s in (1, 2):
        comps = s_components(G, s=s)
        assert [len(c) for c in comps] == [2, 1]
    # s=3: no pair shares 3 nodes, so every hyperedge is its own component.
    assert [len(c) for c in s_components(G, s=3)] == [1, 1, 1]


def test_s_components_chain():
    comps = s_components([(1, 2), (2, 3), (3, 4), (10, 11)], s=1)
    assert [len(c) for c in comps] == [3, 1]
    # The big component holds the chain; the disjoint pair stands alone.
    assert frozenset({10, 11}) in comps[1]


# ---------------------------------------------------------------------------
# Core MDL backbone behavior
# ---------------------------------------------------------------------------


def test_recovers_top_faces_of_nested_simplices():
    # Two disjoint 5-simplices, each with all size-4 sub-faces. The MDL backbone
    # should keep exactly the two top faces and prune every redundant sub-face.
    a, b = range(5), range(5, 10)
    G = simplex_with_subfaces(a) + simplex_with_subfaces(b)

    for method in ("edge", "node", "auto"):
        result = mdl_hypergraph_backbone(G, method=method)

        assert isinstance(result, HypergraphBackbone), method
        assert set(result.backbone) == {frozenset(a), frozenset(b)}, method
        assert result.compression_ratio < 1.0, method
        assert result.description_length <= result.baseline_description_length
        assert result.n_nodes == 10
        assert result.n_input_hyperedges == len(G)


def test_downward_closure_compresses_and_keeps_tops():
    a, b = range(5), range(5, 10)
    G = simplex_with_subfaces(a, min_order=2) + simplex_with_subfaces(b, min_order=2)

    result = mdl_hypergraph_backbone(G)

    assert frozenset(a) in result.backbone
    assert frozenset(b) in result.backbone
    assert result.fraction_kept < 0.5  # substantial sparsification
    assert 0.0 <= result.compression_ratio < 1.0


def test_disjoint_hyperedges_are_incompressible():
    G = [(0, 1), (2, 3), (4, 5)]
    result = mdl_hypergraph_backbone(G)
    assert len(result.backbone) == 3
    assert result.assignment == {}
    assert result.compression_ratio == pytest.approx(1.0)


def test_description_length_never_exceeds_baseline():
    G = simplex_with_subfaces(range(6), min_order=2)
    result = mdl_hypergraph_backbone(G)
    assert result.description_length <= result.baseline_description_length
    assert 0.0 <= result.compression_ratio <= 1.0


def test_compression_ratio_helper_matches_backbone():
    G = simplex_with_subfaces(range(5)) + simplex_with_subfaces(range(5, 10))
    eta = hypergraph_compression_ratio(G)
    assert eta == pytest.approx(mdl_hypergraph_backbone(G).compression_ratio)
    assert 0.0 <= eta <= 1.0


def test_deterministic():
    G = simplex_with_subfaces(range(5), min_order=2) + simplex_with_subfaces(
        range(5, 10), min_order=2
    )
    r1 = mdl_hypergraph_backbone(G)
    r2 = mdl_hypergraph_backbone(G)
    assert set(r1.backbone) == set(r2.backbone)


# ---------------------------------------------------------------------------
# Weighted model
# ---------------------------------------------------------------------------


def _family_a_with_filler():
    """Family A (top + one size-4 child) plus a disjoint filler simplex.

    The filler raises the node count so the size-4 child of A is topologically
    redundant (pruned) in the unweighted backbone.
    """
    A = [(0, 1, 2, 3, 4), (0, 1, 2, 3)]
    filler = simplex_with_subfaces(range(5, 10))
    return A, filler


def test_gamma_one_equivalent_to_unweighted():
    A, filler = _family_a_with_filler()
    G = A + filler
    weights = [5.0, 5.0] + [5.0] * len(filler)  # uniform weights

    unweighted = mdl_hypergraph_backbone(G)
    g1 = mdl_hypergraph_backbone(G, weights=weights, gamma=1.0)

    assert g1.weighted is True
    assert set(g1.backbone) == set(unweighted.backbone)


def test_low_gamma_forces_high_weight_hyperedge_into_backbone():
    A, filler = _family_a_with_filler()
    G = A + filler
    weights = [1.0, 100.0] + [1.0] * len(filler)  # the size-4 child is heavy

    child = frozenset({0, 1, 2, 3})
    assert child not in mdl_hypergraph_backbone(G).backbone  # topologically redundant
    # The weight keeps it in the backbone, under either prior and also with the
    # node optimizer.
    for kwargs in (
        {"gamma": 0.01},
        {"gamma": 0.05, "prior": "geometric"},
        {"gamma": 0.01, "method": "node"},
    ):
        result = mdl_hypergraph_backbone(G, weights=weights, **kwargs)
        assert child in result.backbone, kwargs


# ---------------------------------------------------------------------------
# Edge cases and input handling
# ---------------------------------------------------------------------------


def test_empty_hypergraph():
    result = mdl_hypergraph_backbone([])
    assert len(result.backbone) == 0
    assert result.compression_ratio == pytest.approx(1.0)


def test_single_hyperedge():
    result = mdl_hypergraph_backbone([(1, 2, 3)])
    assert result.backbone == [frozenset({1, 2, 3})]
    assert result.assignment == {}
    assert result.compression_ratio == pytest.approx(1.0)


def test_duplicate_hyperedges_are_merged():
    result = mdl_hypergraph_backbone([(1, 2, 3), (1, 2, 3), (3, 2, 1)])
    assert result.backbone == [frozenset({1, 2, 3})]
    assert result.n_input_hyperedges == 1


def test_repeated_nodes_within_hyperedge_ignored():
    result = mdl_hypergraph_backbone([(1, 1, 2, 2, 3)])
    assert result.backbone == [frozenset({1, 2, 3})]


def test_duplicate_weighted_hyperedges_sum_weights():
    # Two copies of the same hyperedge merge; their weights add (3 + 4 = 7 > 1),
    # so the merged hyperedge is treated as weighted.
    result = mdl_hypergraph_backbone(
        [(1, 2, 3), (1, 2, 3)], weights=[3.0, 4.0], gamma=0.5
    )
    assert result.backbone == [frozenset({1, 2, 3})]
    assert result.weighted is True


def test_mdl_refuses_weights_beyond_its_range():
    for prior in ("poisson", "geometric"):
        with pytest.raises(ValueError, match="too large to compute description"):
            mdl_hypergraph_backbone(
                [(1, 2), (3, 4)], weights=[1e308, 1e308], prior=prior
            )


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


def test_invalid_arguments_raise():
    for gamma in (0.0, 1.5):  # either side of (0, 1]
        with pytest.raises(ValueError, match="gamma"):
            mdl_hypergraph_backbone([(1, 2, 3)], weights=[2.0], gamma=gamma)
    with pytest.raises(ValueError):
        mdl_hypergraph_backbone([(1, 2, 3)], weights=[2.0], prior="bogus")
    with pytest.raises(ValueError):
        mdl_hypergraph_backbone([(1, 2, 3)], method="bogus")
    with pytest.raises(ValueError):  # weights of the wrong length
        mdl_hypergraph_backbone([(1, 2, 3), (2, 3, 4)], weights=[1.0])
    with pytest.raises(ValueError):  # weight below one
        mdl_hypergraph_backbone([(1, 2, 3)], weights=[0.5])


def test_mdl_auto_is_best_of_edge_and_node():
    # On a downward-closed simplex the two greedy schemes differ; "auto" must
    # match the lower-description-length one.
    G = simplex_with_subfaces(range(6), min_order=2)
    edge = mdl_hypergraph_backbone(G, method="edge").description_length
    node = mdl_hypergraph_backbone(G, method="node").description_length
    auto = mdl_hypergraph_backbone(G, method="auto").description_length
    assert auto == pytest.approx(min(edge, node))


# ---------------------------------------------------------------------------
# Statistically validated hypergraphs (SVH) and cores (SVC)
# ---------------------------------------------------------------------------


def _overlap_tail(observed, n_instances, degrees):
    """P(all sets share >= observed instances), as an exact fraction."""
    law = {degrees[0]: Fraction(1)}
    for d in degrees[1:]:
        new = dict.fromkeys(range(d + 1), Fraction(0))
        for x, p in law.items():
            for y in range(min(x, d) + 1):
                ways = math.comb(x, y) * math.comb(n_instances - x, d - y)
                new[y] += p * Fraction(ways, math.comb(n_instances, d))
        law = new
    return sum(p for y, p in law.items() if y >= observed)


def test_svh_pvalue_is_exact():
    from scipy.stats import hypergeom

    edges = [(1, 2)] * 5 + [(1, 3), (2, 4), (3, 4), (5, 6)]
    result = statistically_validated_hypergraph(edges)
    # order-2 instances N=9; node 1 and 2 each have degree 6; {1,2} co-occurs 5x.
    expected = hypergeom.sf(5 - 1, 9, 6, 6)
    assert result.pvalues[frozenset({1, 2})] == pytest.approx(expected)
    # In every tie of the same size: a binomial approximation gives 0.011.
    edges = [("a", "b")] * 90 + [("c", "d")] * 10
    p = statistically_validated_hypergraph(edges).pvalues[frozenset("ab")]
    assert p == pytest.approx(1 / math.comb(100, 90))
    rng = random.Random(5)
    for _ in range(60):
        n_instances = rng.randint(2, 40)
        degrees = [rng.randint(1, n_instances) for _ in range(rng.randint(2, 6))]
        for observed in {1, (min(degrees) + 1) // 2, min(degrees)}:
            expected = float(_overlap_tail(observed, n_instances, degrees))
            p = hg._intersection_pvalue(observed, n_instances, degrees)
            assert p == pytest.approx(expected, rel=1e-9, abs=0)


def test_svh_pvalues_of_very_active_nodes(monkeypatch):
    # Thousands of possible overlaps, of which only the likely ones are kept.
    from scipy.stats import hypergeom

    args = (1500, 20_000, [5000, 9000, 12_000])
    x = range(1500, 5001)
    expected = sum(
        hypergeom.pmf(x, 20_000, 9000, 5000) * hypergeom.sf(1499, 20_000, 12_000, x)
    )
    p = hg._intersection_pvalue(*args)
    assert 1e-12 < p < 1e-3
    assert p == pytest.approx(expected, rel=1e-8)
    monkeypatch.setattr(hg, "_MAX_CELLS", 7)
    assert hg._intersection_pvalue(*args) == pytest.approx(p, rel=1e-12)


def test_svh_validates_over_represented_pair():
    # {1,2} recurs 5x and these nodes meet no one else; the other nodes meet
    # both of their neighbors equally often.
    edges = [(1, 2)] * 5 + [(3, 4), (4, 5), (5, 6), (6, 3)] * 25
    result = statistically_validated_hypergraph(edges, alpha=0.05)
    assert isinstance(result, ValidatedHypergraph)
    assert frozenset({1, 2}) in result.validated
    assert result.validated == [frozenset({1, 2})]
    assert result.method == "svh"


def test_svh_weights_equal_repeated_edges():
    repeated = statistically_validated_hypergraph([(1, 2)] * 5 + [(3, 4)] * 100)
    weighted = statistically_validated_hypergraph([(1, 2), (3, 4)], weights=[5, 100])
    assert weighted.pvalues[frozenset({1, 2})] == pytest.approx(
        repeated.pvalues[frozenset({1, 2})]
    )
    assert set(weighted.validated) == set(repeated.validated)


def test_svh_alpha_monotonic():
    edges = [(1, 2)] * 5 + [(3, 4)] * 100
    strict = set(svh(edges, alpha=0.001).validated)
    loose = set(svh(edges, alpha=0.5).validated)
    assert strict <= loose


def test_svh_single_occurrences_not_validated():
    result = statistically_validated_hypergraph([(1, 2), (3, 4), (5, 6)], alpha=0.05)
    assert result.validated == []


def test_svh_max_order_restricts_tests():
    edges = [(1, 2)] * 5 + [(3, 4)] * 100 + [(5, 6, 7)] * 5
    result = statistically_validated_hypergraph(edges, max_order=2)
    assert all(len(e) == 2 for e in result.pvalues)


def test_svh_empty():
    result = statistically_validated_hypergraph([])
    assert len(result) == 0
    assert list(result) == []


def test_svc_validates_core_and_drops_subgroups():
    edges = [(1, 2, 3)] * 5 + [(7, 8)] * 200
    result = statistically_validated_cores(edges, alpha=0.05)
    assert result.method == "svc"
    assert frozenset({1, 2, 3}) in result.validated
    # Sub-pairs of a validated core are not separately validated.
    assert frozenset({1, 2}) not in result.validated
    assert frozenset({2, 3}) not in result.validated


def test_svc_counts_subgroup_cooccurrence():
    # {1,2} appears inside both a triangle and a separate pair: co-occurrence 2.
    edges = [(1, 2, 3), (1, 2)]
    result = statistically_validated_cores(edges, min_order=2)
    assert result.counts[frozenset({1, 2})] == 2


def test_svh_svc_invalid_arguments():
    for func in (svh, svc):
        with pytest.raises(ValueError, match="same length"):
            func([(1, 2), (3, 4)], weights=[1])
        for bad in (1.5, 0, 0.5, float("nan")):  # non-integer, or below one
            with pytest.raises(ValueError, match="integer"):
                func([(1, 2), (3, 4)], weights=[2, bad])
        for alpha in (0.0, 1.5):  # either side of (0, 1]
            with pytest.raises(ValueError, match="alpha"):
                func([(1, 2)] * 3, alpha=alpha)
        assert func([(1, 2)] * 3, alpha=1.0).alpha == 1.0


def test_svh_svc_aliases():
    edges = [(1, 2)] * 5 + [(3, 4)] * 100
    assert set(svh(edges).validated) == set(
        statistically_validated_hypergraph(edges).validated
    )
    assert set(svc(edges).validated) == set(
        statistically_validated_cores(edges).validated
    )


# ---------------------------------------------------------------------------
# Regression tests (review fixes)
# ---------------------------------------------------------------------------


def test_child_codelength_matches_documented_equation():
    # H(c|p) = log L + log min(|p|,|c|) + log C(|p|,|p∩c|) + log C(N-|p|,|c|-|p∩c|)
    L, N, sp, sc, o = 3, 20, 6, 4, 2
    expected = (
        math.log2(L)
        + math.log2(min(sp, sc))
        + math.log2(math.comb(sp, o))
        + math.log2(math.comb(N - sp, sc - o))
    )
    assert _child_codelength(sc, sp, o, L, N) == pytest.approx(expected)
    assert _parent_codelength(sc, L, N) == pytest.approx(
        math.log2(L) + math.log2(math.comb(N, sc))
    )


def test_log2_binom_out_of_range_is_minus_inf():
    assert _log2_binom(3, 5) == float("-inf")
    assert _log2_binom(3, -1) == float("-inf")
    assert _log2_binom(-1, 0) == float("-inf")


def test_weight_codelength_degenerate_means_and_bad_prior():
    # mean weight 1 -> expected weight mu == 1 -> zero-cost weights.
    assert _weight_codelength(1.0, 1, 0.5, 1.0, "poisson") == 0.0
    assert _weight_codelength(1.0, 0, 0.5, 1.0, "geometric") == 0.0
    with pytest.raises(ValueError, match="prior"):
        _weight_codelength(2.0, 1, 0.5, 2.0, "uniform")


def test_bh_threshold_empty():
    assert _bh_threshold([], 0.05, 10) == 0.0


def test_svh_with_more_possible_groups_than_a_float_holds():
    groups = [tuple(range(1000)), tuple(range(1000, 2000))]
    result = statistically_validated_hypergraph(groups)
    assert result.validated == []
    assert all(0 <= p <= 1 for p in result.pvalues.values())
    assert _bh_threshold([0.0], 0.05, math.comb(1030, 515)) > 0


def test_backbone_len_and_empty_hyperedges_skipped():
    result = mdl_hypergraph_backbone([(1, 2, 3), (), (1, 2)], weights=[1, 5, 1])
    assert len(result) == len(result.backbone)
    assert result.n_input_hyperedges == 2


MIXED = [(1, "a", 2), (1, "a"), ("b", 3), (("t", 1), 3)]


def test_mixed_type_labels_supported():
    # Regression: sorting mixed int/str/tuple labels raised TypeError.
    maximal = maximal_hyperedges(MIXED)
    assert set(maximal) == {
        frozenset({1, "a", 2}),
        frozenset({"b", 3}),
        frozenset({("t", 1), 3}),
    }
    assert len(maximal[0]) == 3
    comps = s_components([*MIXED, (4, "c")])
    assert [len(c) for c in comps] == [2, 2, 1]
    assert maximal_hyperedges(MIXED) == maximal_hyperedges(list(reversed(MIXED)))
    assert [set(c) for c in s_components(MIXED)] == [
        set(c) for c in s_components(list(reversed(MIXED)))
    ]
    result = mdl_hypergraph_backbone(MIXED)
    assert frozenset({1, "a", 2}) in result.backbone
    assert intersection_graph(MIXED).number_of_edges() == 2


def test_homogeneous_but_incomparable_hyperedges():
    # Each hyperedge is internally sortable, but ints vs strs across edges.
    edges = [(1, 2), ("a", "b"), (3, 4)]
    assert set(maximal_hyperedges(edges)) == {frozenset(e) for e in edges}
    assert len(s_components(edges)) == 3


def test_natural_order_kept_for_comparable_labels():
    # Integer ties are still ordered numerically (not by repr: "10" < "9").
    assert maximal_hyperedges([(10, 11), (9, 12)]) == [
        frozenset({9, 12}),
        frozenset({10, 11}),
    ]
    assert s_components([(10, 11), (9, 12)]) == [
        [frozenset({9, 12})],
        [frozenset({10, 11})],
    ]


def test_svh_svc_skip_empty_hyperedges():
    a = svh([(1, 2), (), (1, 2)], weights=[2, 7, 3])
    assert a.counts == {frozenset({1, 2}): 5}
    assert a.n_instances == 5
    assert len(svc([(), ()])) == 0
    assert svc([]).n_instances == 0


def test_svc_large_hyperedge_guard():
    # Regression: a single 24-node hyperedge (~16.7M sub-groups) never finished.
    big = [tuple(range(24))] + [(0, 1)] * 3
    with pytest.raises(ValueError, match="max_order"):
        svc(big)
    bounded = svc(big, max_order=3)
    assert max(len(g) for g in bounded.pvalues) == 3
    assert len(bounded.pvalues) == math.comb(24, 3) + math.comb(24, 2)
    with pytest.raises(ValueError, match="max_groups"):
        svc(big, max_order=3, max_groups=100)


def test_svc_max_groups_none_disables_guard():
    edges = [tuple(range(6))] * 3 + [(7, 8)]
    assert svc(edges, max_groups=None).pvalues == svc(edges).pvalues
    with pytest.raises(ValueError):
        svc(edges, max_groups=10)


def test_svc_min_order_validated():
    with pytest.raises(ValueError, match="min_order"):
        svc([(1, 2, 3)], min_order=0)
    assert all(len(g) >= 1 for g in svc([(1, 2, 3)], min_order=1).pvalues)


def test_svc_order_with_all_groups_dropped():
    # Once {1,2,3} is validated, every order-2 sub-group is dropped, so there is
    # nothing left to test at order 2.
    edges = [(1, 2, 3)] * 6 + [(i,) for i in range(10, 400)]
    result = svc(edges, alpha=0.05)
    assert result.validated == [frozenset({1, 2, 3})]
    assert all(len(g) == 3 for g in result.pvalues)


def test_svc_vectorized_pvalues_match_scalar():
    from scipy.stats import binom

    rng = random.Random(3)
    edges = [tuple(rng.sample(range(15), rng.randint(2, 4))) for _ in range(60)]
    weights = [rng.randint(1, 5) for _ in edges]
    result = svc(edges, weights=weights)
    n = sum(weights)
    degree = dict.fromkeys(range(15), 0)
    for e, w in zip(edges, weights, strict=True):
        for v in e:
            degree[v] += w
    for g, p in result.pvalues.items():
        assert p == hg._svh_pvalue(result.counts[g], n, [degree[v] for v in g], binom)


def test_svc_exact_pvalues():
    from scipy.stats import hypergeom

    rng = random.Random(3)
    edges = [tuple(rng.sample(range(12), rng.randint(2, 4))) for _ in range(60)]
    exact = svc(edges, alpha=0.5, min_order=1, pvalue_method="exact")
    degree = {v: sum(v in e for e in edges) for v in range(12)}
    for g, p in exact.pvalues.items():
        if len(g) == 1:
            assert p == 1.0
        elif len(g) == 2:  # the hypergeometric distribution
            a, b = (degree[v] for v in g)
            assert p == pytest.approx(
                hypergeom.sf(exact.counts[g] - 1, len(edges), a, b), rel=1e-9
            )
        else:
            degrees = [degree[v] for v in g]
            assert p == hg._intersection_pvalue(exact.counts[g], len(edges), degrees)
    assert svc(edges).pvalues == svc(edges, pvalue_method="binomial").pvalues
    with pytest.raises(ValueError, match="pvalue_method"):
        svc(edges, pvalue_method="normal")


def test_svc_exact_finds_a_pair_that_the_approximation_misses():
    # Two busy nodes that always meet: with activity this high the binomial
    # test expects too much variation.
    edges = [(1, 2)] * 30 + [(3, 4), (4, 5), (5, 3)] * 5
    assert frozenset({1, 2}) not in svc(edges, alpha=1e-8).validated
    assert frozenset({1, 2}) in svc(edges, alpha=1e-8, pvalue_method="exact").validated


def _reference_greedy_node(n_edges, edges, neighbors, wterm):
    """The original O(rounds * (m + P)) node greedy, kept as an oracle.

    Ties in the gain go to the larger hyperedge, then to the smaller index.
    """
    in_backbone = [False] * n_edges
    best_saving = [0.0] * n_edges
    best_parent = [None] * n_edges

    def _attach_children(parent):
        for c, rmi in neighbors[parent]:
            if in_backbone[c]:
                continue
            gain = rmi + wterm[c]
            if gain > best_saving[c]:
                best_saving[c] = gain
                best_parent[c] = parent

    while True:
        chosen, best_gain = None, 1e-12
        for e in sorted(range(n_edges), key=lambda i: -len(edges[i])):
            if in_backbone[e]:
                continue
            gain = -best_saving[e]
            for c, rmi in neighbors[e]:
                if in_backbone[c]:
                    continue
                delta = (rmi + wterm[c]) - best_saving[c]
                if delta > 0.0:
                    gain += delta
            if gain > best_gain:
                best_gain, chosen = gain, e
        if chosen is None:
            break
        in_backbone[chosen] = True
        best_saving[chosen] = 0.0
        best_parent[chosen] = None
        _attach_children(chosen)

    for e in range(n_edges):
        if not in_backbone[e] and best_parent[e] is None:
            in_backbone[e] = True
            _attach_children(e)
    return {e: best_parent[e] for e in range(n_edges) if not in_backbone[e]}


def _random_hypergraph(seed):
    rng = random.Random(seed)
    n_nodes = rng.randint(4, 30)
    m = rng.randint(2, 80)
    edges = [
        tuple(rng.sample(range(n_nodes), rng.randint(1, min(n_nodes, 6))))
        for _ in range(m)
    ]
    weights = [rng.choice([1, 1, 2, 3, 10]) for _ in edges] if seed % 2 else None
    gamma = rng.choice([1.0, 0.5, 0.1])
    return edges, weights, gamma


def test_fast_greedy_node_matches_reference(monkeypatch):
    # method="auto" runs this same _greedy_node and keeps the shorter of the
    # edge and node results (test_mdl_auto_is_best_of_edge_and_node), so
    # comparing method="node" covers it.
    for seed in range(120):
        edges, weights, gamma = _random_hypergraph(seed)
        fast = mdl_hypergraph_backbone(
            edges, weights=weights, gamma=gamma, method="node"
        )
        with monkeypatch.context() as mp:
            mp.setattr(hg, "_greedy_node", _reference_greedy_node)
            ref = mdl_hypergraph_backbone(
                edges, weights=weights, gamma=gamma, method="node"
            )
        assert fast.backbone == ref.backbone, seed
        assert fast.assignment == ref.assignment, seed
        assert fast.description_length == ref.description_length, seed


def test_greedy_node_scales():
    # The previous implementation took ~8 s here; the lazy heap takes well under 1 s.
    import time

    rng = random.Random(0)
    edges = [tuple(rng.sample(range(300), rng.randint(2, 6))) for _ in range(1500)]
    start = time.perf_counter()
    mdl_hypergraph_backbone(edges, method="node")
    assert time.perf_counter() - start < 5.0


# ---------------------------------------------------------------------------
# Local (per-node neighborhood) MDL backbone, Kirkley et al. 2026, Appendix E
# ---------------------------------------------------------------------------


def planted_local_parents(n_communities=1, offset=0):
    """Cores with nested sub-hyperedges plus planted "satellite" hyperedges.

    Each community has a core hyperedge of six nodes, two nested
    sub-hyperedges of it, and four satellites that each join four core nodes
    to three peripheral nodes found in no other hyperedge.  Globally a
    satellite is cheap to encode as a child of the core; locally it is the
    only hyperedge in its peripheral nodes' neighborhoods, so it is a
    planted *local* parent.  Returns ``(hyperedges, cores, nested,
    satellites)``.
    """
    edges, cores, nested, satellites = [], [], [], []
    base = offset
    for _ in range(n_communities):
        c = [base + k for k in range(6)]
        core = tuple(c)
        subs = [tuple(c[:5]), tuple(c[:4] + c[5:])]
        shared = [c[:4], c[:2] + c[4:], c[2:], c[:4]]
        private = base + 6
        sats = []
        for s in shared:
            sats.append(tuple(s) + tuple(range(private, private + 3)))
            private += 3
        edges += [core, *subs, *sats]
        cores.append(frozenset(core))
        nested += [frozenset(e) for e in subs]
        satellites += [frozenset(e) for e in sats]
        base = private
    return edges, cores, nested, satellites


def test_local_recovers_planted_local_parents():
    for n_communities in (1, 3):
        G, cores, nested, satellites = planted_local_parents(n_communities)
        global_bb = set(mdl_hypergraph_backbone(G).backbone)
        local = local_mdl_hypergraph_backbone(G)  # majority rule

        # The global backbone keeps only the cores and drops every satellite ...
        assert global_bb == set(cores)
        # ... while the local backbone recovers every planted local parent and
        # still prunes the nested (locally redundant) sub-hyperedges.
        assert set(local.backbone) == set(cores) | set(satellites)
        assert not set(nested) & set(local.backbone)
        peripheral = [
            v for sat in satellites for v in sat if sum(v in e for e in G) == 1
        ]
        assert len(peripheral) == 3 * len(satellites)
        for v in peripheral:
            (sat,) = (s for s in satellites if v in s)
            assert local.local_backbones[v] == [sat]


RULES = {
    "union": lambda k, n: k >= 1,
    "majority": lambda k, n: 2 * k >= n,
    "all": lambda k, n: k == n,
}


def test_local_aggregation_rules():
    # One local backbone per rule and random hypergraph, shared by the checks.
    for seed in range(15):
        edges, _, _ = _random_hypergraph(seed)
        results = {
            rule: local_mdl_hypergraph_backbone(edges, aggregation=rule)
            for rule in RULES
        }
        # Eq. (E2): each rule keeps the hyperedges with enough votes from
        # their nodes' local backbones ...
        for rule, keep in RULES.items():
            result = results[rule]
            for e in {frozenset(e) for e in edges}:
                votes = sum(e in result.local_backbones[v] for v in e)
                assert (e in result.backbone) == keep(votes, len(e)), (seed, rule, e)
        # ... so the rules are nested ...
        backbones = {rule: set(r.backbone) for rule, r in results.items()}
        assert backbones["all"] <= backbones["majority"] <= backbones["union"], seed
        # ... and the union "guarantee[s] that every node is included in the
        # final backbone".
        covered = set().union(*backbones["union"])
        assert covered == set().union(*map(set, edges)), seed

        # With the union rule B_i* ∩ B^(local) = B_i*, so Eq. (E3) is the sum
        # of the neighborhood optima and eta^(local) (Eq. (E4)) is at most 1.
        union = results["union"]
        assert union.description_length == pytest.approx(
            sum(union.local_description_lengths.values())
        )
        baseline = sum(
            mdl_hypergraph_backbone(
                [e for e in edges if v in e]
            ).baseline_description_length
            for v in union.local_backbones
        )
        assert union.baseline_description_length == pytest.approx(baseline)
        assert union.compression_ratio == pytest.approx(
            union.description_length / baseline
        )
        assert union.compression_ratio <= 1.0 + 1e-12


def test_local_neighborhood_is_considered_in_isolation():
    # Eq. (E1): B_i* is the MDL backbone of G_i as a hypergraph of its own.
    G, *_ = planted_local_parents(2)
    result = local_mdl_hypergraph_backbone(G)
    for v in result.local_backbones:
        G_v = [e for e in G if v in e]
        alone = mdl_hypergraph_backbone(G_v)
        assert set(result.local_backbones[v]) == set(alone.backbone)
        assert result.local_description_lengths[v] == pytest.approx(
            alone.description_length
        )


def test_local_compresses_less_than_global():
    # Appendix E / Table II: local backbones are denser, compressing less.
    G, *_ = planted_local_parents(3)
    glob = mdl_hypergraph_backbone(G)
    local = local_mdl_hypergraph_backbone(G)
    assert len(local.backbone) > len(glob.backbone)
    assert 0.0 < local.compression_ratio < 1.0
    assert local.compression_ratio > glob.compression_ratio


def test_local_majority_equals_union_for_pairwise_edges():
    # For two-node hyperedges, the majority rule reduces to the disparity
    # filter's "either endpoint" convention, like the union rule.
    rng = random.Random(1)
    edges = [tuple(rng.sample(range(12), 2)) for _ in range(40)]
    union = local_mdl_hypergraph_backbone(edges, aggregation="union")
    majority = local_mdl_hypergraph_backbone(edges, aggregation="majority")
    assert set(union.backbone) == set(majority.backbone)


def test_local_result_fields():
    G, *_ = planted_local_parents(1)
    result = local_mdl_hypergraph_backbone(G, aggregation="majority")
    assert isinstance(result, HypergraphBackbone)
    assert result.aggregation == "majority"
    assert result.assignment == {}
    assert result.n_hyperedges == len(G)
    assert result.n_input_hyperedges == len(G)
    assert result.fraction_kept == pytest.approx(len(result.backbone) / len(G))
    assert result.n_nodes == len(set().union(*map(set, G)))
    assert result.n_orders == 3
    assert result.weighted is False
    assert list(result.local_backbones) == sorted(result.local_backbones)
    assert set(result.local_description_lengths) == set(result.local_backbones)
    # Backbone in input order.
    order = [frozenset(e) for e in G]
    assert result.backbone == sorted(result.backbone, key=order.index)
    # Global results do not carry local information.
    glob = mdl_hypergraph_backbone(G)
    assert glob.aggregation is None and glob.local_backbones == {}


def test_local_is_deterministic():
    edges, _, _ = _random_hypergraph(3)
    first = local_mdl_hypergraph_backbone(edges)
    again = local_mdl_hypergraph_backbone(list(edges))
    assert again.backbone == first.backbone
    assert again.local_backbones == first.local_backbones
    assert again.description_length == first.description_length


def test_local_methods():
    G, cores, _, satellites = planted_local_parents(1)
    for method in ("edge", "node", "auto"):
        result = local_mdl_hypergraph_backbone(G, method=method)
        assert set(cores) | set(satellites) <= set(result.backbone), method


def test_local_gamma_one_equivalent_to_unweighted():
    G, *_ = planted_local_parents(2)
    unweighted = local_mdl_hypergraph_backbone(G)
    weighted = local_mdl_hypergraph_backbone(G, weights=[3.0] * len(G), gamma=1.0)
    assert weighted.weighted is True
    assert weighted.backbone == unweighted.backbone
    assert weighted.local_backbones == unweighted.local_backbones


def test_local_low_gamma_keeps_heavy_nested_hyperedge():
    G, _, nested, _ = planted_local_parents(1)
    heavy = nested[0]
    weights = [100.0 if frozenset(e) == heavy else 1.0 for e in G]
    assert heavy not in local_mdl_hypergraph_backbone(G).backbone
    for prior in ("poisson", "geometric"):
        result = local_mdl_hypergraph_backbone(
            G, weights=weights, gamma=0.01, prior=prior
        )
        assert heavy in result.backbone, prior


def test_local_empty_and_trivial_inputs():
    empty = local_mdl_hypergraph_backbone([])
    assert empty.backbone == [] and empty.compression_ratio == 1.0
    single = local_mdl_hypergraph_backbone([(1, 2, 3), (3, 2, 1), ()])
    assert single.backbone == [frozenset({1, 2, 3})]
    assert single.n_hyperedges == 1
    assert single.compression_ratio == pytest.approx(1.0)


def test_local_mixed_labels():
    result = local_mdl_hypergraph_backbone(MIXED)
    assert set(result.local_backbones) == set().union(*map(set, MIXED))


def test_local_invalid_arguments():
    with pytest.raises(ValueError, match="aggregation"):
        local_mdl_hypergraph_backbone([(1, 2)], aggregation="bogus")
    with pytest.raises(ValueError, match="gamma"):
        local_mdl_hypergraph_backbone([(1, 2)], weights=[2.0], gamma=0.0)
    with pytest.raises(ValueError, match="prior"):
        local_mdl_hypergraph_backbone([(1, 2)], prior="bogus")
    with pytest.raises(ValueError, match="method"):
        local_mdl_hypergraph_backbone([(1, 2)], method="local")
    with pytest.raises(ValueError, match="weights"):
        local_mdl_hypergraph_backbone([(1, 2), (2, 3)], weights=[1.0])


def test_local_description_length_hand_computed():
    # Eq. (E3) by hand under the "all" rule.  Node 0's neighborhood keeps only
    # {0, 8}, which must then encode both large hyperedges; nodes 1-7 keep
    # nothing of their backbones and are charged L(G_i, G_i).
    big, sub, pair = (0, 1, 2, 3, 4, 5, 6, 7), (0, 1, 2, 3, 4, 5, 6), (0, 8)
    G = [big, sub, pair]
    result = local_mdl_hypergraph_backbone(G, aggregation="all")
    assert result.backbone == [frozenset(pair)]

    # Node 0: N=9 nodes, L=3 orders; {0, 8} is the parent of both others.
    node0 = (
        _parent_codelength(2, 3, 9)
        + _child_codelength(8, 2, 1, 3, 9)
        + _child_codelength(7, 2, 1, 3, 9)
    )
    # Node 8: a single hyperedge costs nothing.  Nodes 1-6: {big, sub}
    # uncompressed (N=8, L=2); node 7: {big} alone (N=8, L=1).
    rest = 6 * (_parent_codelength(8, 2, 8) + _parent_codelength(7, 2, 8))
    rest += _parent_codelength(8, 1, 8)
    assert result.description_length == pytest.approx(node0 + rest)
    baseline = (
        _parent_codelength(8, 3, 9)
        + _parent_codelength(7, 3, 9)
        + _parent_codelength(2, 3, 9)
    ) + rest
    assert result.baseline_description_length == pytest.approx(baseline)


def test_non_finite_weights_raise():
    for bad in (math.nan, math.inf):
        for func in (mdl_hypergraph_backbone, local_mdl_hypergraph_backbone):
            with pytest.raises(ValueError, match="finite"):
                func([(1, 2, 3), (1, 2)], weights=[bad, 2.0])


def test_node_greedy_keeps_the_larger_of_an_isolated_pair():
    # Either hyperedge of the pair gives the same description length; Appendix
    # D chooses the larger one, whatever the input order.
    pair = [(1, 2), (1, 2, 3)]
    for edges in (pair, pair[::-1]):
        result = mdl_hypergraph_backbone([*edges, (7, 8, 9, 10)], method="node")
        assert set(result.backbone) == {frozenset((1, 2, 3)), frozenset((7, 8, 9, 10))}
