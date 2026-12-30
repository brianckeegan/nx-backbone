"""Figure of ``docs/user_guide/coarsening.rst``: a network and its coarse version."""

from __future__ import annotations

import functools

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
from matplotlib.collections import LineCollection

import nx_backbone as nb
from _figures import style
from _figures.pages import figure

#: Labels that would cover a line below their circle.
PLACES = {
    "Fantine": (0, 1, "center", "bottom"),
    "Champmathieu": (-1, 0, "right", "center"),
}


@functools.cache
def _networks():
    """The example of the page."""
    G = nx.les_miserables_graph()
    communities = nx.community.greedy_modularity_communities(G, weight="weight")
    names = {
        v: max(sorted(group), key=lambda u: G.degree(u, weight="weight"))
        for group in communities
        for v in group
    }
    return G, nb.coarsen_graph(G, names)


def _alt() -> str:
    G, H = _networks()
    groups = "; ".join(f"{g}, {n} characters" for g, n in H.nodes(data="n_members"))
    heaviest = sorted(H.edges(data="weight"), key=lambda e: -e[2])[:2]
    edges = " and ".join(f"{u} and {v} ({w})" for u, v, w in heaviest)
    return (
        f"Two drawings side by side. Left, the {G.number_of_nodes()} characters of Les "
        f"Misérables and their {G.number_of_edges()} edges, colored by community. Right, "
        f"one circle for each of the {len(H)} communities in the same color and place, "
        f"larger for more members: {groups}. {H.number_of_edges()} lines join the circles, "
        f"wider for more weight; the widest join {edges}."
    )


def _caption() -> str:
    G, H = _networks()
    inside = sum(w for _, w in H.nodes(data="internal_weight"))
    return (
        "*Les Misérables* and the network of its communities. The area of a circle shows the "
        "number of members, and the width of a line the weight between two communities, "
        f"which is written next to it. The {inside} units of weight inside the communities, "
        f"of {G.size('weight'):g}, are not visible on the right."
    )


@figure("communities", alt=_alt, caption=_caption)
def draw_communities(mode):
    p = style.palette(mode)
    G, H = _networks()
    pos = style.layout(G, "les_miserables")
    color = dict(zip(H, style.categorical(len(H), mode), strict=True))
    group = nb.uncoarsen(H, {g: g for g in H})
    center = {
        g: np.mean([pos[v] for v in members], axis=0)
        for g, members in H.nodes(data="members")
    }
    fig, (left, right) = plt.subplots(
        1, 2, figsize=(7.2, 3.7), layout="constrained", sharex=True, sharey=True
    )
    left.add_collection(
        LineCollection([(pos[u], pos[v]) for u, v in G.edges], colors=p.removed, lw=0.7)
    )
    left.scatter(
        *zip(*(pos[v] for v in G), strict=True),
        c=[color[group[v]] for v in G],
        s=30,
        edgecolors=p.surface,
        linewidths=0.8,
        zorder=3,
    )
    left.set_title(f"{G.number_of_nodes()} characters")

    for u, v, w in H.edges(data="weight"):
        (x0, y0), (x1, y1) = center[u], center[v]
        right.plot([x0, x1], [y0, y1], color=p.removed, lw=max(w / 7, 1), zorder=1)
        right.annotate(
            str(w), ((x0 + x1) / 2, (y0 + y1) / 2), ha="center", va="center", zorder=2
        ).set_bbox({"facecolor": p.surface, "edgecolor": "none", "pad": 1.5})
    for g, n in H.nodes(data="n_members"):
        x, y = center[g]
        size = 26 * n
        right.scatter(x, y, s=size, c=color[g], edgecolors=p.surface, zorder=3)
        dx, dy, ha, va = PLACES.get(g, (0, -1, "center", "top"))
        gap = size**0.5 / 2 + 3
        right.annotate(
            g,
            (x, y),
            (dx * gap, dy * gap),
            textcoords="offset points",
            ha=ha,
            va=va,
            zorder=4,
        )
    right.set_title(f"{len(H)} communities")
    for ax in (left, right):
        ax.set_aspect("equal")
        ax.margins(0.06)
        ax.set_axis_off()
    return fig
