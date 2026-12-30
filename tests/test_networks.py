"""Every scorer on the empirical networks that ship with the package.

``test_api_contract.py`` checks the scorers on Les Misérables (77 nodes, small
counts).  Here the same registry runs on fifteen networks with up to 11,781
edges, whose weights are fractions, capacities, or differ by ten orders of
magnitude, and some of which are in hundreds of pieces.
"""

import math
import warnings

import networkx as nx
import numpy as np
import pytest

import nx_backbone as nb
from benchmarks.benchmarks import networks as nw
from tests import test_api_contract as contract
from tests.slow import NETWORKS

INFO = nb.dataset_info()

# The largest nodes x edges that a slow scorer gets, so that a call takes about a
# second.  The power grid has 61 million; test_network_benchmark.py runs two
# of these scorers on it.
LARGEST = {
    "planar_maximally_filtered_graph": 1e5,
    "spectral_sparsifier": 4e5,
    "adaptive_flow_backbone": 3e5,
    "ricci_curvature_backbone": 5e5,
    "gloss_filter": 1e6,
    "polya_filter": 1e6,
    "doubly_stochastic_filter": 3e6,
    "glab_filter": 3e6,
    "link_reliability": 3e6,
    **dict.fromkeys(
        [
            "covariate_filter",
            "ecm_filter",
            "edge_betweenness_filter",
            "effective_resistance_sparsifier",
            "graph_distance_proximity",
            "h_backbone",
            "high_salience_skeleton",
            "metric_backbone",
            "orthogonal_mst_backbone",
        ],
        5e6,
    ),
}
# Networks up to this many edges also run with their input in reverse order.
REVERSED = 3_000
# Three methods refuse weights that are not counts, or that span too wide a range.
REFUSALS = {
    "polya_filter": (nx.NetworkXError, "needs integer weights"),
    "gloss_filter": (ValueError, "too many to convolve"),
    "adaptive_flow_backbone": (nx.NetworkXError, "span too wide a range"),
}


def _plain(G):
    """A copy with nothing but the weights."""
    H = G.__class__()
    H.add_nodes_from(G)
    H.add_weighted_edges_from(G.edges(data="weight"))
    return H


def _input(name, spec):
    """The arguments for *spec*, or None if the network has the wrong kind."""
    kind = INFO[name]["kind"]
    if spec.kind == contract.B:
        if kind != "bipartite graph":
            return None
        B = nb.load_dataset(name)
        return B, [n for n, side in B.nodes(data="bipartite") if side == 0]
    if spec.kind == contract.TM:
        return None
    if kind == "directed graph" and (spec.directed or spec.kind == contract.DI):
        G = _plain(nb.load_dataset(name))
    elif spec.kind == contract.DI:
        return None
    else:
        G = nw.base_graph(name)
    if spec.kind == contract.U:
        for *_, data in G.edges(data=True):
            data.clear()
    return (G,)


def _table(spec, H, edges):
    names = (*spec.scores, *spec.keep)
    return np.array([[H.edges[e][a] for a in names] for e in edges], dtype=float)


def _check(name, spec):
    """Whether *spec* ran on the network; raises if its output is wrong."""
    args = _input(name, spec)
    if args is None:
        return False
    G = args[0]
    if len(G) * G.number_of_edges() > LARGEST.get(spec.name, math.inf):
        return False
    try:
        _run(spec, *args)
    except tuple(error for error, _ in REFUSALS.values()) as err:
        error, message = REFUSALS.get(spec.name, (None, ""))
        if error is None or message not in str(err):
            raise
        return False
    return True


def _run(spec, G, *agents):
    before = contract._snapshot(G)
    H = spec(G, *agents)
    assert contract._snapshot(G) == before, "input graph was mutated"
    if isinstance(H, np.ndarray):
        assert np.all((H >= 0) & (H <= 1)), "probabilities outside [0, 1]"
    elif spec.kind == contract.B:
        nodes, edges = contract._nodes_and_edges(spec, G, *agents)
        contract._check_scored_graph(spec, G, H, nodes=nodes, edges=edges)
    else:
        contract._check_scored_graph(spec, G, H, edges=contract._edge_set(G))
        if spec.order_invariant and G.number_of_edges() <= REVERSED:
            edges = list(G.edges())
            again = spec(contract._reversed(G))
            # covariate_filter fits a model to about four digits.
            tolerance = 1e-3 if spec.name == "covariate_filter" else 1e-6
            np.testing.assert_allclose(
                _table(spec, again, edges),
                _table(spec, H, edges),
                rtol=tolerance,
                atol=1e-9,
                err_msg="changed when insertion order is reversed",
            )


# Weights that are not counts, and matrices without a doubly stochastic form.
@pytest.mark.filterwarnings("ignore::UserWarning", "ignore::RuntimeWarning")
@pytest.mark.parametrize("name", NETWORKS)
def test_every_scorer(name):
    checked = []
    failures = contract._failures(
        contract.REGISTRY, lambda spec: checked.append(_check(name, spec))
    )
    assert not failures, "\n".join(failures)
    assert sum(checked) >= 35


@pytest.mark.filterwarnings("ignore::UserWarning")
@pytest.mark.parametrize("name", INFO)
def test_filters_keep_a_part_of_the_scored_graph(name):
    G = nw.base_graph(name)
    H = nb.disparity_filter(G)
    m = G.number_of_edges()
    sizes = []
    for alpha in (0.01, 0.05, 0.2):
        kept = nb.threshold_filter(H, "disparity_pvalue", alpha)
        assert set(kept) == set(G)
        assert contract._edge_set(kept) <= contract._edge_set(G)
        sizes.append(kept.number_of_edges())
    corrected = [
        nb.threshold_filter(H, "disparity_pvalue", 0.05, mtc=mtc).number_of_edges()
        for mtc in ("bonferroni", "holm", "bh")
    ]
    assert sizes == sorted(sizes) and sizes[-1] < m
    assert corrected == sorted(corrected) and corrected[-1] <= sizes[1]
    tenth = nb.fraction_filter(H, "disparity_pvalue", 0.1)
    assert abs(tenth.number_of_edges() - 0.1 * m) <= 1


@pytest.mark.parametrize(
    "name", [n for n, r in INFO.items() if r["kind"] == "hypergraph"]
)
def test_hypergraph_methods(name):
    groups, counts = nb.load_hypergraph(name)
    known = set(groups)
    nodes = frozenset().union(*groups)

    short = nb.mdl_hypergraph_backbone(groups, weights=counts)
    assert set(short.backbone) <= known and 0 < short.compression_ratio < 1

    valid = nb.statistically_validated_hypergraph(groups, weights=counts)
    assert set(valid.validated) <= known and valid.n_nodes == len(nodes)
    assert valid.n_instances == sum(counts)
    assert all(0 <= p <= 1 for p in valid.pvalues.values())

    # Counts as weights are the same as repeated groups.
    repeated = [g for g, n in zip(groups, counts, strict=True) for _ in range(n)]
    again = nb.statistically_validated_hypergraph(repeated)
    assert set(again.validated) == set(valid.validated)


@pytest.mark.parametrize(
    "name", [n for n, r in INFO.items() if r["kind"] == "directed graph"]
)
def test_flow_is_split_into_its_parts(name):
    H = nb.hodge_decomposition(_plain(nb.load_dataset(name)))
    parts = ("hodge_gradient", "hodge_curl", "hodge_harmonic")
    flow = np.array([d["hodge_flow"] for *_, d in H.edges(data=True)])
    total = np.array([sum(d[p] for p in parts) for *_, d in H.edges(data=True)])
    np.testing.assert_allclose(total, flow, atol=1e-6 * np.abs(flow).max())


def test_warnings_name_the_weights_that_are_not_counts():
    G = nw.base_graph("power_grid")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        nb.noise_corrected_filter(G)
    assert any("not integer counts" in str(w.message) for w in caught)
