"""Draw the networks and backbones of the examples in ``README.md``.

Runs the code blocks of the README that the drawings illustrate, so that each
drawing shows what the code next to it returns.  Writes one file per example and
mode to ``docs/_static/readme``, and the flow charts of ``docs/_figures/flow.py``.  Run it from the repository root ::

    PYTHONPATH=. python scripts/make_readme_figures.py
"""

import re
import sys
from pathlib import Path

import networkx as nx
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "_static" / "readme"
SIZE = (9.6, 4.8)
# Fill and border of the boxes in the flow charts, as in the documentation.
BOXES = {"light": ("#f3f4f5", "#c9ced4"), "dark": ("#1c232c", "#48566b")}


def run_blocks(readme):
    """Run the Python blocks that a drawing follows: ``{name: its variables}``."""
    results = {}
    pattern = r"```python\n([^`]*)```\n\n<picture>[^`]*?readme/(\w+)-light"
    for code, name in re.findall(pattern, readme):
        variables = {"nx": nx, "nb": __import__("nx_backbone")}
        exec(code, variables)
        results[name] = variables
    return results


def _widths(G, edges, low, high):
    """Line widths that grow with the square root of the weight."""
    w = np.array([abs(G[u][v].get("weight", 1)) for u, v in edges], dtype=float)
    return low + (high - low) * np.sqrt(w / w.max()) if len(w) else w


def _lines(ax, pos, edges, color, widths, zorder):
    from matplotlib.collections import LineCollection

    segments = [(pos[u], pos[v]) for u, v in edges if u != v]
    ax.add_collection(
        LineCollection(
            segments, colors=color, linewidths=widths, capstyle="round", zorder=zorder
        )
    )


def _nodes(ax, pos, nodes, color, size, p, zorder=4):
    if nodes:
        x, y = zip(*(pos[n] for n in nodes), strict=True)
        edge = 0.8 if size > 12 else 0
        ax.scatter(
            x, y, s=size, c=color, edgecolors=p.surface, linewidths=edge, zorder=zorder
        )


def _panels(p, titles):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=SIZE, facecolor=p.surface)
    fig.subplots_adjust(0.01, 0.01, 0.99, 0.91, wspace=0.03)
    for ax, title in zip(axes, titles, strict=True):
        ax.set_axis_off()
        ax.set_title(title, color=p.ink, fontsize=13, pad=8)
    return fig, axes


def draw_network(p, G, backbone, pos, titles, *, width, size, labels=()):
    """All links on the left; on the right, the backbone over the removed links."""
    fig, axes = _panels(p, titles)
    edges = [e for e in G.edges() if G.edges[e].get("weight", 1) != 0]
    kept = [e for e in backbone.edges() if e[0] != e[1]]
    ends = {n for e in kept for n in e}
    _lines(axes[0], pos, edges, p.muted, _widths(G, edges, 0.15, width), 1)
    _nodes(axes[0], pos, list(G), p.node, size, p)
    _lines(axes[1], pos, edges, p.removed, 0.25, 1)
    _lines(axes[1], pos, kept, p.kept, _widths(backbone, kept, 0.8, width * 1.3), 2)
    _nodes(
        axes[1],
        pos,
        [n for n in G if n not in ends],
        p.node_removed,
        size * 0.5,
        p,
        1.5,
    )
    _nodes(axes[1], pos, [n for n in G if n in ends], p.node, size, p)
    for n in labels:
        axes[1].annotate(
            n, pos[n], (0, 6), textcoords="offset points", ha="center", fontsize=9,
            color=p.ink, zorder=6,
            path_effects=[_halo(p)],
        )  # fmt: skip
    for ax in axes:
        ax.autoscale_view()
        ax.margins(0.04, 0.06)
    return fig


def _halo(p):
    from matplotlib.patheffects import withStroke

    return withStroke(linewidth=2.5, foreground=p.surface)


#: Positions of the eight nodes of the hypergraph example.
HYPER_POS = {
    1: (0.0, 1.0), 2: (1.1, 1.75), 3: (1.1, 0.25), 4: (2.2, 1.0),
    8: (3.5, 1.6), 9: (3.5, 0.4),
}  # fmt: skip


def _outline(nodes, radius):
    """The rounded outline around the positions of *nodes*."""
    from scipy.spatial import ConvexHull

    turn = np.linspace(0, 2 * np.pi, 60, endpoint=False)
    circle = radius * np.column_stack([np.cos(turn), np.sin(turn)])
    points = np.concatenate([np.array(HYPER_POS[n]) + circle for n in nodes])
    return points[ConvexHull(points).vertices]


def draw_hypergraph(p, hyperedges, kept):
    """Every hyperedge as an outline around its nodes; the kept ones are filled."""
    from matplotlib.patches import Polygon

    titles = [f"{len(hyperedges)} groups", f"Backbone: {len(kept)} groups"]
    fig, axes = _panels(p, titles)
    kept = {frozenset(e) for e in kept}
    for ax in axes:
        for i, e in enumerate(sorted(hyperedges, key=len)):
            outline = _outline(e, 0.3 + 0.07 * i)
            backbone = ax is axes[1]
            keep = backbone and frozenset(e) in kept
            color = p.kept if keep else p.removed if backbone else p.muted
            if keep:
                ax.add_patch(Polygon(outline, fc=color, ec="none", alpha=0.18))
            style = "--" if backbone and not keep else "-"
            ax.add_patch(Polygon(outline, fill=False, ec=color, lw=2, ls=style))
        for n, (x, y) in HYPER_POS.items():
            ax.scatter(x, y, s=330, c=p.node, zorder=5)
            ax.text(x, y, n, color=p.surface, ha="center", va="center", zorder=6,
                    fontsize=11, weight="bold")  # fmt: skip
        ax.set_xlim(-0.75, 4.15)
        ax.set_ylim(-0.55, 2.55)
        ax.set_aspect("equal")
    return fig


def backbone_layout(G, backbone, *, k, others=0.02):
    """Positions that spread out the backbone.

    The links of the backbone pull their ends together, the removed links between
    the same nodes much less (*others*).  A node without a link in the backbone goes
    next to the mean position of its neighbors.  An extra node in the middle, with
    a weak link to every node, keeps groups that are far apart in the picture.
    """
    core = [n for n, d in backbone.degree() if d > 0]
    pull = nx.Graph()
    pull.add_nodes_from(core)
    pull.add_edges_from(G.subgraph(core).edges, pull=others)
    pull.add_edges_from(backbone.edges, pull=1)
    middle = object()
    pull.add_edges_from(((middle, n) for n in core), pull=0.3)
    pos = nx.spring_layout(pull, seed=2, k=k, iterations=400, weight="pull")
    del pos[middle]
    count = {}
    left = [n for n in G if n not in pos]
    while left:
        placed = {}
        for n in left:
            near = [pos[v] for v in G[n] if v in pos]
            if near:
                center = np.mean(near, axis=0)
                key = tuple(center.round(6))
                i = count[key] = count.get(key, 0) + 1  # the points of a sunflower
                turn = np.array([np.cos(2.4 * i), np.sin(2.4 * i)])
                placed[n] = center + 0.008 * np.sqrt(i + 4) * turn
        if not placed:  # not connected with the backbone
            placed = {left[0]: np.array([1.0, 1.0])}
        pos.update(placed)
        left = [n for n in left if n not in pos]
    return pos


def apart(pos, nodes, number):
    """The first *number* of *nodes* whose labels do not overlap."""
    chosen = []
    for n in nodes:
        gap = [abs(np.array(pos[n]) - pos[m]) for m in chosen]
        if all(dx > 0.42 or dy > 0.12 for dx, dy in gap):
            chosen.append(n)
    return chosen[:number]


def _links(n):
    return f"{n:,} links"


def figures(results):
    """``{name: function of the palette that draws it}``."""
    from _figures import style

    q, s, h, t = (results[k] for k in ("quickstart", "senators", "groups", "edits"))
    G = q["G"]
    les = style.layout(G, "les_miserables")
    strength = dict(q["backbone"].degree(weight="weight"))
    main = apart(les, sorted(strength, key=strength.get, reverse=True), 6)
    pairs = nx.Graph(
        (u, v, d) for u, v, d in s["scored"].edges(data=True) if d["weight"] > 0
    )
    pairs.add_nodes_from(s["scored"])
    flat, edits = t["H"], t["backbone"]
    senators = backbone_layout(pairs, s["backbone"], k=0.25)
    editors = backbone_layout(flat, edits, k=0.12)

    def titles(all_links, backbone):
        kept = backbone.number_of_edges()
        return [_links(all_links.number_of_edges()), f"Backbone: {_links(kept)}"]

    return {
        "quickstart": lambda p: draw_network(
            p, G, q["backbone"], les, titles(G, q["backbone"]), width=3, size=42,
            labels=main,
        ),
        "senators": lambda p: draw_network(
            p, pairs, s["backbone"], senators, titles(pairs, s["backbone"]), width=0.45,
            size=26,
        ),
        "groups": lambda p: draw_hypergraph(p, h["H"], h["result"].backbone),
        "edits": lambda p: draw_network(
            p, flat, edits, editors, titles(flat, edits), width=0.5, size=3,
        ),
    }  # fmt: skip


def flow_charts(style, flow):
    """The flow charts as ``{mode: SVG}``."""
    charts = {}
    for mode in style.MODES:
        p = style.palette(mode)
        colors = {"ink": p.ink, "muted": p.muted, "accent": p.kept}
        box, border = BOXES[mode]
        charts[mode] = flow.static_svg(
            ("choose", "check"), {**colors, "box": box, "border": border}
        )
    return charts


def main():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image

    sys.path.insert(0, str(ROOT / "docs"))
    from _figures import flow, style

    for mode, chart in flow_charts(style, flow).items():
        (OUT / f"flow-{mode}.svg").write_text(chart, encoding="utf-8")
    results = run_blocks((ROOT / "README.md").read_text(encoding="utf-8"))
    OUT.mkdir(exist_ok=True)
    for name, draw in figures(results).items():
        for mode in style.MODES:
            p = style.palette(mode)
            path = OUT / f"{name}-{mode}.png"
            fig = draw(p)
            fig.savefig(path, dpi=170, facecolor=p.surface)
            plt.close(fig)
            # A palette of 64 colors makes the file about a third as large.
            Image.open(path).convert("RGB").quantize(64).save(path, optimize=True)
            print(path.relative_to(ROOT), path.stat().st_size // 1024, "kB")


if __name__ == "__main__":
    main()
