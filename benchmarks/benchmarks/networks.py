"""Methods compared on the networks that ship with the package.

This module is the single definition of the comparison.  Three consumers read
it:

- ``scripts/run_network_benchmark.py`` runs every method on every network and
  stores the results in ``docs/_data``;
- ``docs/_figures/pages`` draws ``docs/user_guide/network_benchmark.rst`` and
  ``docs/user_guide/network_drawings.rst``;
- ``tests/test_network_benchmark.py`` compares the stored results with the code.

Every method runs on, or is reported on, one undirected weighted graph per
network (:func:`base_graph`), so that all of them choose among the same edges.
"""

import csv
from collections.abc import Callable
from dataclasses import dataclass
from functools import cache, partial
from itertools import combinations
from pathlib import Path

import networkx as nx

import nx_backbone as nb

ALPHA = 0.05  # significance level, without a correction
TOP = 0.3  # share of edges that the proximity scores keep
SHARE = 0.1  # share of edges in the comparison at equal size


@cache
def _source(name):
    """The graph, or the hyperedges and weights, as the package loads them."""
    if nb.dataset_info(name)["kind"] == "hypergraph":
        return nb.load_hypergraph(name)
    return nb.load_dataset(name)


def _agents(name):
    return [n for n, side in _source(name).nodes(data="bipartite") if side == 0]


@cache
def _base(name):
    kind = nb.dataset_info(name)["kind"]
    pairs = []
    if kind == "hypergraph":
        for group, n in zip(*_source(name), strict=True):
            pairs += [(u, v, n) for u, v in combinations(sorted(group), 2)]
    elif kind == "bipartite graph":
        projection = nb.simple_projection(_source(name), _agents(name))
        pairs = projection.edges(data="weight")
    else:
        pairs = _source(name).edges(data="weight")
    G = nx.Graph()
    for u, v, w in pairs:
        if w > 0:
            total = G[u][v]["weight"] + w if G.has_edge(u, v) else w
            G.add_edge(u, v, weight=total)
    return G


def base_graph(name):
    """The undirected weighted graph that stands for a network.

    The weights of the two directions of a directed graph are added up, a
    bipartite graph is projected onto side 0 (the weight is the number of
    shared neighbors), and in a hypergraph two nodes are linked if they share a
    group (the weight is how often).  Nodes without an edge are left out.
    """
    return _base(name).copy()


@dataclass(frozen=True)
class Method:
    """One method and how its result becomes a set of edges.

    Parameters
    ----------
    name : str
        Name of the function in ``nx_backbone``.
    family : str
        Class of methods, as a heading.
    arguments : callable
        Takes the name of a network and returns the positional and keyword
        arguments of the function.
    read : callable
        Takes the result and the name of the network, and returns
        ``{edge: score}`` for the edges of :func:`base_graph`.
    usual : callable
        Takes a score and says if the edge is kept with the usual settings.
        ``None`` keeps the best :data:`TOP` of the edges.
    setting : str
        The usual settings in words.
    order : {1, -1, 0}
        1 if low scores are kept first, -1 for high ones, and 0 if the method
        only says yes or no and cannot be cut at a given size.
    kind : str
        Kind of network that the method takes; every kind if empty.
    """

    name: str
    family: str
    arguments: Callable
    read: Callable
    usual: Callable | None
    setting: str
    order: int
    kind: str = ""

    def takes(self, network):
        """Whether the method applies to *network*."""
        return self.kind in ("", nb.dataset_info(network)["kind"])

    def call(self, network):
        """A function without arguments that runs the method."""
        args, kwargs = self.arguments(network)
        return partial(getattr(nb, self.name), *args, **kwargs)

    def scores(self, network):
        """Run the method and return ``{edge: score}``."""
        return self.read(self.call(network)(), network)


# -- arguments and results -----------------------------------------------------
def _graph(network):
    return (base_graph(network),), {}


def _mean_threshold(network):
    weights = edge_weights(network).values()
    return (base_graph(network),), {"threshold": sum(weights) / len(weights)}


def _bipartite(network):
    return (_source(network), _agents(network)), {}


def _every_pair(network):
    return (_source(network), _agents(network)), {"alpha": None}


def _groups(network):
    groups, weights = _source(network)
    return (groups,), {"weights": weights}


def edge_weights(network):
    """``{edge: weight}`` of :func:`base_graph`."""
    return {frozenset((u, v)): w for u, v, w in _base(network).edges(data="weight")}


def _attribute(name):
    def read(H, network):
        return {frozenset((u, v)): s for u, v, s in H.edges(data=name)}

    return read


def _validated(result, network):
    """Each pair gets the smallest p-value of a group that holds both nodes."""
    kept = set(result.validated)
    scores = {}
    for group, p in result.pvalues.items():
        for pair in map(frozenset, combinations(group, 2)):
            scores[pair] = min(scores.get(pair, (1, 1)), (group not in kept, p))
    return scores


def pairs_in(groups):
    """The pairs of nodes that are in a group together."""
    return {frozenset(pair) for group in groups for pair in combinations(group, 2)}


def _described(result, network):
    return dict.fromkeys(pairs_in(result.backbone), True)


def _test(name, attribute, family="Statistical", arguments=_graph, kind=""):
    def below(score):
        return score < ALPHA

    read = _attribute(attribute)
    return Method(name, family, arguments, read, below, f"p < {ALPHA}", 1, kind)


def _proximity(name, attribute):
    read = _attribute(attribute)
    return Method(name, "Proximity", _graph, read, None, f"top {TOP:.0%}", -1)


def _own_size(name, attribute):
    read = _attribute(attribute)
    return Method(name, "Structural", _graph, read, bool, "chooses its size", 0)


BIPARTITE, HYPERGRAPH = "bipartite graph", "hypergraph"

METHODS = [
    _test("disparity_filter", "disparity_pvalue"),
    _test("lans_filter", "lans_pvalue"),
    _test("noise_corrected_filter", "nc_pvalue"),
    _test("marginal_likelihood_filter", "ml_pvalue"),
    Method(
        "global_threshold_filter",
        "Structural",
        _mean_threshold,
        lambda H, network: {
            e: (H.edges[tuple(e)]["global_threshold_keep"], w)
            for e, w in edge_weights(network).items()
        },
        lambda score: score[0],
        "weight at least average",
        -1,
    ),
    Method(
        "high_salience_skeleton",
        "Structural",
        _graph,
        _attribute("salience"),
        lambda score: score >= 0.5,
        "salience ≥ 0.5",
        -1,
    ),
    _own_size("metric_backbone", "metric_keep"),
    _own_size("maximum_spanning_tree_backbone", "mst_keep"),
    _proximity("jaccard_backbone", "jaccard"),
    _proximity("adamic_adar_index", "adamic_adar"),
    _proximity("neighborhood_overlap", "overlap"),
    _test("sdsm", "sdsm_pvalue", "Bipartite", _bipartite, BIPARTITE),
    _test("fixedrow", "fixedrow_pvalue", "Bipartite", _every_pair, BIPARTITE),
    _test("fixedcol", "fixedcol_pvalue", "Bipartite", _every_pair, BIPARTITE),
    Method(
        "statistically_validated_hypergraph",
        "Hypergraph",
        _groups,
        _validated,
        lambda score: not score[0],
        "false discovery rate 0.01",
        1,
        HYPERGRAPH,
    ),
    Method(
        "mdl_hypergraph_backbone",
        "Hypergraph",
        _groups,
        _described,
        bool,
        "chooses its size",
        0,
        HYPERGRAPH,
    ),
]
BY_NAME = {method.name: method for method in METHODS}


# -- backbones -------------------------------------------------------------------
def usual_backbone(network, method, scores):
    """The edges that *method* keeps with its usual settings."""
    edges = edge_weights(network)
    if method.usual is None:
        return sized_backbone(network, method, scores, round(TOP * len(edges)))
    return {e for e in edges if e in scores and method.usual(scores[e])}


def stored_salience():
    """``high_salience_skeleton`` on the power grid, which takes two minutes."""
    data = Path(__file__).resolve().parents[2] / "docs" / "_data"
    G = _base("power_grid")
    with open(data / "power_grid_salience.csv", encoding="utf-8") as handle:
        trees = [int(row["trees"]) for row in csv.DictReader(handle)]
    pairs = zip(G.edges(), trees, strict=True)
    return {frozenset(edge): count / len(G) for edge, count in pairs}


def ranking(network, method, scores):
    """All edges, the best by *method* first; ties go to the larger weight."""
    if not method.order:
        raise ValueError(f"{method.name} has no score to cut")
    weights = edge_weights(network)
    # sorted() is stable, and the edges come in the order of the data.
    edges = sorted(weights, key=weights.get, reverse=True)
    return sorted(edges, key=scores.get, reverse=method.order < 0)


def sized_backbone(network, method, scores, size):
    """The *size* best edges by *method*; ties go to the larger weight."""
    return set(ranking(network, method, scores)[:size])


# -- how a network falls apart ----------------------------------------------------
def pieces(edges):
    """The nodes in the largest component, and in all others, edge by edge.

    Returns two lists.  Position *k* describes the network with the first
    *k + 1* of the *edges*.  Nodes without an edge are in neither.
    """
    parent, size = {}, {}

    def root(node):
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    largest, others, best = [], [], 0
    for edge in edges:
        for node in edge:
            if node not in parent:
                parent[node], size[node] = node, 1
        a, b = sorted(map(root, edge), key=size.get)
        if a != b:
            parent[a] = b
            size[b] += size[a]
        best = max(best, size[b])
        largest.append(best)
        others.append(len(parent) - best)
    return largest, others
