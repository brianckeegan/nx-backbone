"""Figures of ``docs/user_guide/network_drawings.rst``: one per network.

The positions of the nodes and the salience of the power grid's edges take long
to compute and are stored in ``docs/_data`` by
``scripts/run_network_benchmark.py``.  The backbones are computed here.
"""

from __future__ import annotations

import csv
import functools
import warnings

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
from matplotlib.collections import LineCollection

import nx_backbone as nb
from _figures import style
from _figures.pages import figure
from _figures.pages.network_benchmark import DATA, rows
from benchmarks.benchmarks import networks as nw

NETWORKS = tuple(nb.dataset_info())
#: The statistical test that suits each kind of network.
TESTS = {
    "bipartite graph": "sdsm",
    "hypergraph": "statistically_validated_hypergraph",
}


def panels(network):
    """The five methods drawn for *network*, each with its idea."""
    kind = nb.dataset_info(network)["kind"]
    return {
        "global_threshold_filter": "largest weights",
        TESTS.get(kind, "disparity_filter"): "statistical test",
        "high_salience_skeleton": "shortest paths",
        "maximum_spanning_tree_backbone": "spanning tree",
        "jaccard_backbone": "shared neighbors",
    }


@functools.cache
def positions(network):
    """``{node: (x, y)}``."""
    G = nw.base_graph(network)
    if network == "power_grid":
        places = nb.load_dataset(network).nodes(data=True)
        shrink = np.cos(np.radians(50))  # a degree of longitude at 50° north
        return {n: (d["longitude"] * shrink, d["latitude"]) for n, d in places}
    found = [
        (float(r["x"]), float(r["y"]))
        for r in rows("layouts")
        if r["network"] == network
    ]
    return dict(zip(G, found, strict=True))


@functools.cache
def backbones(network):
    """``{method: edges}``, each with as many edges as a spanning tree."""
    G = nw.base_graph(network)
    size = len(G) - nx.number_connected_components(G)
    found = {}
    for name in panels(network):
        method = nw.BY_NAME[name]
        if (network, name) == ("power_grid", "high_salience_skeleton"):
            with open(DATA / "power_grid_salience.csv", encoding="utf-8") as handle:
                trees = [int(row["trees"]) for row in csv.DictReader(handle)]
            scores = dict(zip(map(frozenset, G.edges()), trees, strict=True))
        else:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")  # weights that are not counts
                scores = method.scores(network)
        if method.order:
            found[name] = nw.sized_backbone(network, method, scores, size)
        else:
            found[name] = nw.usual_backbone(network, method, scores)
        assert len(found[name]) == size, (network, name)
    return found


def _nodes(edges):
    return frozenset().union(*edges)


def _alt(network):
    G = nw.base_graph(network)
    found = backbones(network)
    size = len(next(iter(found.values())))
    each = "; ".join(f"{m} {len(_nodes(e)):,}" for m, e in found.items())
    return (
        f"Six drawings of {network} with the nodes in the same places. The first has "
        f"all {G.number_of_edges():,} edges, and the others the {size:,} edges that a "
        f"method keeps. Nodes with an edge, out of {len(G):,}: {each}."
    )


def _caption(network):
    G = nw.base_graph(network)
    size = len(next(iter(backbones(network).values())))
    share = size / G.number_of_edges()
    return (
        f"``{network}``: every method keeps {size:,} of the {G.number_of_edges():,} "
        f"edges ({share:.0%}). Pale dots are nodes without an edge."
    )


def _draw(network, mode):
    pal = style.palette(mode)
    G, pos = nw.base_graph(network), positions(network)
    n, m = len(G), G.number_of_edges()
    dot = float(np.clip(1500 / n, 1.0, 9))
    everything = set(map(frozenset, G.edges()))
    drawings = [("all edges", f"{m:,} edges", everything)]
    drawings += [
        (panels(network)[name], name, edges)
        for name, edges in backbones(network).items()
    ]
    fig, axes = plt.subplots(2, 3, figsize=(7.4, 5.4))
    fig.subplots_adjust(
        wspace=0.04, hspace=0.24, left=0, right=1, top=0.92, bottom=0.03
    )
    for i, (ax, (idea, name, edges)) in enumerate(
        zip(axes.flat, drawings, strict=True)
    ):
        lines = [[pos[u], pos[v]] for u, v in map(tuple, edges)]
        width = float(np.clip(9 / len(edges) ** 0.5, 0.25, 0.7))
        color = pal.muted if i == 0 else pal.kept
        ax.add_collection(
            LineCollection(lines, colors=color, lw=width, alpha=0.8, zorder=1)
        )
        linked = _nodes(edges)
        for on, ink, z in ((False, pal.node_removed, 0), (True, pal.node, 2)):
            xy = [pos[v] for v in G if (v in linked) == on]
            if xy:
                ax.scatter(*zip(*xy, strict=True), s=dot, c=ink, lw=0, zorder=z)
        ax.set_title(f"{idea}\n{name}", fontsize=7.5)
        ax.set_aspect("equal", adjustable="datalim")
        ax.margins(0.03)
        ax.set_axis_off()
    return fig


def _register(network):
    @figure(
        network,
        alt=lambda: _alt(network),
        caption=lambda: _caption(network),
        fmt="png",
    )
    def draw(mode):
        return _draw(network, mode)


for _network in NETWORKS:
    _register(_network)
