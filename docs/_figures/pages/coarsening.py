"""Figures of ``docs/user_guide/coarsening.rst``: an example, and a comparison of the methods."""

from __future__ import annotations

import csv
import functools
import statistics
from pathlib import Path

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


# -- what each method keeps ------------------------------------------------------------
DATA = Path(__file__).resolve().parents[2] / "_data" / "coarsening_benchmark.csv"
#: ``{name of the family: its methods}``, in the order of the rows.
FAMILIES = {
    "Merge neighbors": ("communities", "matching_coarsening", "spectral_coarsening"),
    "Merge similar nodes": (
        "reconstruction_coarsening", "structural_equivalence", "automorphic_equivalence",
    ),
    "No rule": ("random pairs",),
}  # fmt: skip
#: Smaller errors are drawn here, because the axis is logarithmic.
FLOOR = 1e-4


@functools.cache
def benchmark():
    """``{(method, measure): values}``, one for each network."""
    with open(DATA, encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    methods = [m for family in FAMILIES.values() for m in family]
    assert {r["method"] for r in rows} == set(methods)
    return {
        (m, measure): [float(r[measure]) for r in rows if r["method"] == m]
        for m in methods
        for measure in ("eigenvalue_error", "r_squared")
    }


def _benchmark_alt() -> str:
    values = benchmark()
    parts = [
        f"{m}: {statistics.median(values[m, 'eigenvalue_error']):.2g} and "
        f"{statistics.median(values[m, 'r_squared']):.2f}"
        for family in FAMILIES.values()
        for m in family
    ]
    return (
        "Two charts with the same seven rows, one for each method, and a dot for each "
        "network. Left, the eigenvalue error, and right, R squared. The medians are, "
        f"in this order: {'; '.join(parts)}."
    )


@figure(
    "benchmark",
    alt=_benchmark_alt,
    caption=(
        "Seven example networks, each merged to half of its nodes. A dot is a network, and the "
        "vertical line the median. Left, low is good; errors below 0.0001 are drawn at the "
        "edge. Right, high is good."
    ),
)
def draw_benchmark(mode):
    p = style.palette(mode)
    values = benchmark()
    fig, axes = plt.subplots(
        1, 2, figsize=(7.2, 3.3), layout="constrained", sharey=True
    )
    y, ticks = 0.0, {}
    for (family, methods), color in zip(
        FAMILIES.items(), (*p.categorical[:2], p.muted), strict=True
    ):
        axes[0].text(
            -0.02, y, family, transform=axes[0].get_yaxis_transform(), ha="right",
            va="center", color=p.ink, weight="bold",
        )  # fmt: skip
        for method in methods:
            y += 1
            ticks[y] = method
            for ax, measure in zip(
                axes, ("eigenvalue_error", "r_squared"), strict=True
            ):
                x = [max(v, FLOOR) for v in values[method, measure]]
                ax.scatter(
                    x, [y] * len(x), s=26, color=color, alpha=0.65, lw=0, zorder=3
                )
                middle = statistics.median(x)
                ax.plot([middle] * 2, [y - 0.32, y + 0.32], color=p.ink, lw=2, zorder=4)
        y += 1.3
    axes[0].set_yticks(list(ticks), list(ticks.values()))
    axes[0].set_ylim(y - 0.6, -0.9)
    axes[0].set_xscale("log")
    axes[0].set_title("Eigenvalue error: low is good")
    axes[1].set_title("R²: high is good")
    axes[1].set_xlim(-0.03, 1.03)
    for ax in axes:
        ax.tick_params(axis="y", length=0)
        ax.grid(axis="x", color=p.removed, lw=0.6, alpha=0.6)
        ax.set_axisbelow(True)
        ax.spines[["left", "top", "right"]].set_visible(False)
    return fig
