"""Figures of ``docs/user_guide/network_drawings.rst``: one per network.

The positions of the nodes and the salience of the power grid's edges take long
to compute and are stored in ``docs/_data`` by
``scripts/run_network_benchmark.py``.  The backbones are computed here.
"""

from __future__ import annotations

import functools
import warnings

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
from matplotlib.collections import LineCollection

import nx_backbone as nb
from _figures import style
from _figures.pages import figure
from _figures.pages.network_benchmark import rows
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


#: States and territories that are drawn as insets, as on most maps of the United
#: States: the middle of the inset (longitude, latitude), where that point goes in
#: the plane of ``us_map``, and the scale.  "TT" are the Pacific islands: Guam and
#: its neighbors and, in the southern hemisphere, American Samoa.
INSETS = {
    "AK": ((-152, 63), (-0.37, -0.22), 0.4),
    "HI": ((-157.5, 20.5), (-0.15, -0.27), 1.1),
    "PR": ((-66, 18), (0.33, -0.27), 1.1),
    "VI": ((-66, 18), (0.33, -0.27), 1.1),
    "TT": ((-215, 14.5), (-0.26, -0.27), 1.1),
    "TT south": ((-171, -14), (-0.06, -0.27), 1.1),
}


def us_map(state, longitude, latitude):
    """``(x, y)`` in an equal-area map of the United States, with insets.

    Albers' conic projection with the standard parallels 29.5 and 45.5 degrees
    north, centered on the lower 48 states.  Places in :data:`INSETS` are placed by
    their distance from the middle of the inset.
    """
    if state in INSETS:
        state += " south" if latitude < 0 else ""
        (lon0, lat0), (x0, y0), scale = INSETS[state]
        east = longitude - 360 if longitude > 0 else longitude  # past the date line
        shrink = np.cos(np.radians(lat0))
        dx = np.radians(east - lon0) * shrink
        return x0 + scale * dx, y0 + scale * np.radians(latitude - lat0)
    south, north, middle = np.radians([29.5, 45.5, 37.5])
    n = (np.sin(south) + np.sin(north)) / 2
    c = np.cos(south) ** 2 + 2 * n * np.sin(south)
    radius, center = (
        np.sqrt(c - 2 * n * np.sin(lat)) / n for lat in (np.radians(latitude), middle)
    )
    angle = n * np.radians(longitude + 96)
    return radius * np.sin(angle), center - radius * np.cos(angle)


@functools.cache
def positions(network):
    """``{node: (x, y)}``."""
    G = nw.base_graph(network)
    if network == "power_grid":
        places = nb.load_dataset(network).nodes(data=True)
        shrink = np.cos(np.radians(50))  # a degree of longitude at 50° north
        return {n: (d["longitude"] * shrink, d["latitude"]) for n, d in places}
    if network == "us_airports":
        places = nb.load_dataset(network).nodes(data=True)
        return {n: us_map(d["state"], d["longitude"], d["latitude"]) for n, d in places}
    if network == "shakespeare_sonnets":  # all pairs are linked: a circle, by number
        turn = 2 * np.pi * np.arange(len(G)) / len(G)
        return dict(zip(G, zip(np.sin(turn), np.cos(turn), strict=True), strict=True))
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
            scores = nw.stored_salience()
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


def _shown(network):
    """The nodes of the drawing in words, and why two of them have an edge."""
    n = f"{len(nw.base_graph(network)):,}"
    sides = nb.dataset_info(network)["sides"]
    if not sides:
        return f"{n} nodes", ""
    shown, shared = sides.split(", ")
    article = "an" if shared[0] in "aeiou" else "a"
    return (
        f"{n} {shown}",
        f", linked if they share {article} {shared.removesuffix('s')}",
    )


def _nodes(edges):
    return frozenset().union(*edges)


def _alt(network):
    G = nw.base_graph(network)
    found = backbones(network)
    size = len(next(iter(found.values())))
    each = "; ".join(f"{m} {len(_nodes(e)):,}" for m, e in found.items())
    shown, linked = _shown(network)
    return (
        f"Six drawings of {network} with the nodes in the same places: {shown}{linked}. "
        "The first has "
        f"all {G.number_of_edges():,} edges, and the others the {size:,} edges that a "
        f"method keeps. Nodes with an edge, out of {len(G):,}: {each}."
    )


def _caption(network):
    G = nw.base_graph(network)
    size = len(next(iter(backbones(network).values())))
    share = size / G.number_of_edges()
    shown, linked = _shown(network)
    return (
        f"``{network}``: {shown}{linked}. Every method keeps {size:,} of the {G.number_of_edges():,} "
        f"edges ({share:.0%}). Faint dots are nodes without an edge."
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
    wide = network == "us_airports"
    fig, axes = plt.subplots(2, 3, figsize=(7.4, 4.5 if wide else 5.4))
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
