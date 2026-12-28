"""Figures of ``docs/user_guide/your_data.rst``."""

from __future__ import annotations

import matplotlib.pyplot as plt
import networkx as nx

import nx_backbone as nb
from _figures import style
from _figures.pages import figure

#: One row per event.  a-b and b-a are the same pair in an undirected graph.
EVENTS = [
    ("a", "b"),
    ("b", "a"),
    ("a", "c"),
    ("b", "c"),
    ("a", "b"),
    ("c", "b"),
    ("c", "d"),
]
POSITIONS = {"a": (0, 1), "b": (1, 1), "c": (0.5, 0.35), "d": (1.1, 0)}


def _graph() -> nx.Graph:
    """The weighted graph: how many events each pair has."""
    log = nx.MultiGraph()
    log.add_edges_from(EVENTS)
    return nb.multigraph_to_weighted(log)


def _rows() -> list[tuple[str, str, int]]:
    edges = _graph().edges(data="weight")
    return sorted((*sorted((u, v)), int(w)) for u, v, w in edges)


def _alt() -> str:
    pairs = ", ".join(f"{u} and {v} {w}" for u, v, w in _rows())
    return (
        f"Three steps. Left, a table with {len(EVENTS)} rows, one per event, each "
        f"with two nodes. Middle, a table with {len(_rows())} rows, one per pair, "
        f"and the number of events as the weight: {pairs}. Right, the graph, with "
        "thicker lines for larger weights."
    )


def _caption() -> str:
    return (
        "From a log of events to a graph. The rows of each pair are added first, "
        "whichever node is named first; then :func:`~nx_backbone.to_graph` makes one "
        "edge per pair."
    )


def _table(ax, header, rows, p):
    height = len(EVENTS) + 1
    ax.set_xlim(-0.6, len(header) - 0.4)
    ax.set_ylim(height + 0.4, -0.6)
    ax.set_axis_off()
    for x, name in enumerate(header):
        ax.text(x, 0, name, ha="center", va="center", color=p.muted, fontsize=9)
    ax.plot([-0.5, len(header) - 0.5], [0.5, 0.5], color=p.hairline, linewidth=1)
    for y, row in enumerate(rows, start=1):
        for x, cell in enumerate(row):
            ax.text(x, y, str(cell), ha="center", va="center", color=p.ink)


@figure("log-to-graph", alt=_alt, caption=_caption)
def draw_log_to_graph(mode):
    p = style.palette(mode)
    fig, axes = plt.subplots(1, 3, figsize=(8, 2.9), width_ratios=(2, 3, 3))
    fig.subplots_adjust(left=0.01, right=0.99, bottom=0.02, top=0.88, wspace=0.12)
    _table(axes[0], ("from", "to"), EVENTS, p)
    axes[0].set_title("1. One row per event")
    _table(axes[1], ("from", "to", "weight"), _rows(), p)
    axes[1].set_title("2. One row per pair")

    ax, G = axes[2], _graph()
    for u, v, w in G.edges(data="weight"):
        (x0, y0), (x1, y1) = POSITIONS[u], POSITIONS[v]
        ax.plot([x0, x1], [y0, y1], color=p.kept, linewidth=1.6 * w, zorder=1)
        ax.annotate(
            str(int(w)),
            ((x0 + x1) / 2, (y0 + y1) / 2),
            ha="center",
            va="center",
            fontsize=9,
            color=p.ink,
            bbox={"boxstyle": "circle,pad=0.25", "fc": p.surface, "ec": "none"},
        )
    for n, (x, y) in POSITIONS.items():
        ax.scatter([x], [y], s=330, color=p.surface, ec=p.ink, lw=1.2, zorder=2)
        ax.text(x, y, n, ha="center", va="center", color=p.ink, zorder=3)
    ax.set_xlim(-0.3, 1.4)
    ax.set_ylim(-0.25, 1.25)
    ax.set_axis_off()
    ax.set_title("3. A weighted graph")
    return fig
