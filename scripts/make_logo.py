"""Draw the logo: a random weighted graph whose backbone spells "nx-backbone".

Strong ties trace the letters, and weak ties join them to random nodes around
them.  :func:`~nx_backbone.disparity_filter` finds the letters, and
:func:`~nx_backbone.graph_difference` says which ties to draw in color.

Writes ``docs/_static/logo-light.svg`` and ``logo-dark.svg``.  Run it from the
repository root::

    PYTHONPATH=. python scripts/make_logo.py
"""

import math
import random
from collections import defaultdict
from itertools import pairwise
from pathlib import Path

import networkx as nx

import nx_backbone as nb

OUT = Path(__file__).resolve().parents[1] / "docs" / "_static"
WORD = "nx-backbone"
SEED = 7
WEAK = 6  # random weak ties that each node starts
ALPHA = 0.05
SCALE, MARGIN = 78, 0.36  # pixels per x-height; space around the word
KEPT, REMOVED = 0.85, 0.8  # pixels of line width per unit of weight
#: Kept ties, their nodes, and the rest.  The blues have more contrast than those of
#: docs/_figures/style.py, so that the word is easy to read at the size of the README.
COLORS = {
    "light": {"kept": "#1a5fb4", "node": "#0b3a78", "removed": "#c3c8cf"},
    "dark": {"kept": "#62a5f5", "node": "#cfe3fc", "removed": "#3a4350"},
}


def _arc(x, y, rx, ry, start, stop, n):
    """*n* + 1 points on an ellipse, from *start* to *stop* degrees."""
    angles = [math.radians(start + (stop - start) * i / n) for i in range(n + 1)]
    return [(x + rx * math.cos(a), y + ry * math.sin(a)) for a in angles]


def _line(x0, y0, x1, y1, n):
    return [(x0 + (x1 - x0) * i / n, y0 + (y1 - y0) * i / n) for i in range(n + 1)]


STEM = [(0, y) for y in (0, 0.25, 0.5, 0.75, 1)]
TALL = [*STEM, (0, 1.3), (0, 1.6)]
#: Width and strokes of each letter; the height of an x is 1.
LETTERS = {
    "n": (
        0.8,
        [STEM, [(0, 0.75), *_arc(0.4, 0.6, 0.4, 0.4, 125, 0, 4), (0.8, 0.3), (0.8, 0)]],
    ),
    "x": (0.8, [_line(0, 0, 0.8, 1, 4), _line(0, 1, 0.8, 0, 4)]),
    "-": (0.5, [_line(0, 0.5, 0.5, 0.5, 2)]),
    "b": (
        0.88,
        [TALL, [(0, 0.75), *_arc(0.44, 0.5, 0.44, 0.5, 115, -115, 7), (0, 0.25)]],
    ),
    "a": (
        0.88,
        [
            [(0.88, y) for _, y in STEM],
            [(0.88, 0.75), *_arc(0.44, 0.5, 0.44, 0.5, 65, 295, 7), (0.88, 0.25)],
        ],
    ),
    "c": (0.76, [_arc(0.44, 0.5, 0.44, 0.5, 45, 315, 8)]),
    "k": (
        0.76,
        [TALL, _line(0, 0.5, 0.72, 1, 3), _line(0.24, 0.5 + 0.5 / 3, 0.76, 0, 3)],
    ),
    "o": (0.88, [_arc(0.44, 0.5, 0.44, 0.5, 0, 360, 11)]),
    "e": (
        0.88,
        [[*_line(0, 0.5, 0.88, 0.5, 3), *_arc(0.44, 0.5, 0.44, 0.5, 0, 315, 10)[1:]]],
    ),
}
GAP = 0.34


def random_graph(seed=SEED):
    """The weighted graph, with positions, and the set of ties in the letters."""
    rng = random.Random(seed)
    pos, letters, left = [], set(), 0.0

    def node(x, y):
        """The number of the node at a point; strokes that meet share one."""
        for i, p in enumerate(pos):
            if math.dist(p, (x, y)) < 0.09:
                return i
        pos.append((x, y))
        return len(pos) - 1

    for letter in WORD:
        width, strokes = LETTERS[letter]
        for stroke in strokes:
            path = [node(left + x, y) for x, y in stroke]
            letters |= {frozenset(e) for e in pairwise(path)}
        left += width + GAP
    width, n_letters = left - GAP, len(pos)

    while len(pos) < n_letters + 100:
        p = (rng.uniform(-MARGIN, width + MARGIN), rng.uniform(-MARGIN, 1.6 + MARGIN))
        if min(math.dist(p, q) for q in pos) > 0.13:
            pos.append(p)

    G = nx.Graph()
    for i, p in enumerate(pos):
        G.add_node(i, pos=p)
    for i, j in sorted(map(sorted, letters)):
        G.add_edge(i, j, weight=rng.uniform(8, 12))
    for i in G:
        near = sorted((math.dist(pos[i], pos[j]), j) for j in G if not G.has_edge(i, j))
        for _, j in rng.sample(near[1 : 2 * WEAK], WEAK):  # near[0] is i
            G.add_edge(i, j, weight=rng.uniform(0.5, 1.5))
    return G, letters


def backbone(G):
    """The ties that the disparity filter keeps, without the lone nodes."""
    H = nb.threshold_filter(nb.disparity_filter(G), "disparity_pvalue", ALPHA)
    return H.subgraph([v for v, degree in H.degree() if degree])


def svg(mode):
    G, _ = random_graph()
    diff = nb.graph_difference(G, backbone(G))
    xs, ys = zip(*nx.get_node_attributes(G, "pos").values(), strict=True)
    left, top = min(xs) - 0.1, max(ys) + 0.1
    at = {
        v: (round((x - left) * SCALE, 1), round((top - y) * SCALE, 1))
        for v, (x, y) in G.nodes(data="pos")
    }
    width = round((max(xs) + 0.1 - left) * SCALE)
    height = round((top - min(ys) + 0.1) * SCALE)

    def lines(edges, scale):
        """One path for all ties of the same width, which grows with the weight."""
        paths = defaultdict(str)
        for u, v in sorted(edges):
            (x1, y1), (x2, y2) = at[u], at[v]
            width = round(G[u][v]["weight"] * scale, 1)
            paths[width] += f"M{x1} {y1}L{x2} {y2}"
        for width, path in sorted(paths.items()):
            yield f'<path stroke-width="{width}" d="{path}"/>'

    def dots(nodes, r):
        for v in sorted(nodes):
            yield f'<circle cx="{at[v][0]}" cy="{at[v][1]}" r="{r}"/>'

    c = COLORS[mode]
    return "\n".join(
        [
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}"'
            f' width="{width}" height="{height}" role="img">',
            f"<title>{WORD}</title>",
            f'<g stroke="{c["removed"]}" opacity="0.7">',
            *lines(diff["removed_edges"], REMOVED),
            f'</g><g fill="{c["removed"]}">',
            *dots(diff["removed_nodes"], 3),
            f'</g><g stroke="{c["kept"]}" stroke-linecap="round">',
            *lines(diff["kept_edges"], KEPT),
            f'</g><g fill="{c["node"]}">',
            *dots(diff["kept_nodes"], 5),
            "</g></svg>\n",
        ]
    )


def main():
    for mode in COLORS:
        (OUT / f"logo-{mode}.svg").write_text(svg(mode), encoding="utf-8")


if __name__ == "__main__":
    main()
