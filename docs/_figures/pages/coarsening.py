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

#: Groups with at least this many members get a color and a label.
LARGE = 3

#: Places of the labels around their circle.
PLACES = {
    "Enjolras": (1, 0.3, "left", "bottom"),
    "Champmathieu": (-1, 0, "right", "center"),
    "Babet": (0, 1, "center", "bottom"),
}


@functools.cache
def _networks():
    """The example of the page."""
    G = nx.les_miserables_graph()
    communities = nx.community.greedy_modularity_communities(
        G, "weight", cutoff=39, best_n=39
    )
    names = {
        v: max(sorted(group), key=lambda u: G.degree(u, weight="weight"))
        for group in communities
        for v in group
    }
    return G, nb.coarsen_graph(G, names)


def _large(H):
    """The groups with a color, largest first."""
    sizes = dict(H.nodes(data="n_members"))
    return sorted((g for g in H if sizes[g] >= LARGE), key=lambda g: -sizes[g])


def _alt() -> str:
    G, H = _networks()
    groups = "; ".join(f"{g}, {H.nodes[g]['n_members']} characters" for g in _large(H))
    return (
        f"Two drawings side by side. Left, the {G.number_of_nodes()} characters of Les "
        f"Misérables and their {G.number_of_edges()} edges. Right, {len(H)} circles in the same "
        f"places, joined by {H.number_of_edges()} lines. The groups with {LARGE} or more members "
        f"have the same color on both sides: {groups}. All other circles are small and gray."
    )


def _caption() -> str:
    G, H = _networks()
    inside = sum(w for _, w in H.nodes(data="internal_weight"))
    return (
        f"*Les Misérables* and the network of its {len(H)} communities. The area of a circle shows "
        "the number of members, and the width of a line the weight between two groups. "
        f"The {inside} units of weight inside the groups, of {G.size('weight'):g}, are not "
        "visible on the right."
    )


@figure("communities", alt=_alt, caption=_caption)
def draw_communities(mode):
    p = style.palette(mode)
    G, H = _networks()
    pos = style.layout(G, "les_miserables")
    large = _large(H)
    color = dict.fromkeys(H, p.node_removed)
    color |= dict(zip(large, style.categorical(len(large), mode), strict=True))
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
        right.plot([x0, x1], [y0, y1], color=p.removed, lw=max(w / 7, 0.7), zorder=1)
    for g, n in H.nodes(data="n_members"):
        x, y = center[g]
        size = 26 * n
        right.scatter(x, y, s=size, c=color[g], edgecolors=p.surface, zorder=3)
        if g not in large:
            continue
        dx, dy, ha, va = PLACES.get(g, (0, -1, "center", "top"))
        gap = size**0.5 / 2 + 2
        right.annotate(
            g,
            (x, y),
            (dx * gap, dy * gap),
            textcoords="offset points",
            ha=ha,
            va=va,
            zorder=4,
        ).set_bbox(
            {"facecolor": p.surface, "edgecolor": "none", "alpha": 0.7, "pad": 1}
        )
    right.set_title(f"{len(H)} groups")
    for ax in (left, right):
        ax.set_aspect("equal")
        ax.margins(0.06)
        ax.set_axis_off()
    return fig
