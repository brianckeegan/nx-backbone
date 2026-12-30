"""The rule behind each method in three small drawings.

Methods that share an idea share a drawing (``docs/_ext/method_steps.py`` says which).
Each step is a figure of its own, so that the three can stand side by side or, on a
phone, below each other.  The text below a step is its caption.

The package computes every number, and the drawings assert what the text says.  Blue
stays, gray and dashed goes, orange is what the method looks at.  In two-mode networks,
circles are the nodes that the method is about, and squares are the others.
"""

from __future__ import annotations

import functools
import math

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle

import nx_backbone as nb
from _figures import style
from _figures.pages import figure

SIZE = (2.0, 1.66)
GONE = (0, (2, 2))
ALPHA = 0.05


def _step(idea, number, title, text, alt, size=SIZE):
    """Register ``draw(ax, p)`` as one step; *text* and *alt* may be callables."""

    def register(draw):
        @functools.wraps(draw)
        def wrapped(mode):
            p = style.palette(mode)
            fig = plt.figure(figsize=size)
            # Keeps the margins, so that all steps have the same size.
            fig.add_artist(Rectangle((0, 0), 1, 1, fill=False, lw=0))
            draw(fig.add_axes((0.02, 0.02, 0.96, 0.96)), p)
            return fig

        def caption():
            words = text() if callable(text) else text
            if idea == "compare":
                return f"{title}: {words}" if number > 1 else f"**{title}.** {words}"
            stop = "" if title.endswith("?") else "."
            return f"**{number}. {title}{stop}** {words}"

        return figure(f"{idea}-{number}", alt=alt, caption=caption)(wrapped)

    return register


# -- pieces ----------------------------------------------------------------------
def _canvas(ax, x=(-1.3, 1.3), y=(-1.1, 1.1)):
    ax.set_xlim(*x)
    ax.set_ylim(*y)
    ax.set_aspect("equal")
    ax.axis("off")


def _plot(ax, left=0.08, bottom=0.2, width=0.87, height=0.74):
    ax.set_position((left, bottom, width, height))
    ax.spines[["left", "top", "right"]].set_visible(False)
    ax.set_yticks([])


def _width(w):
    return 0.9 + w * 0.38


def _edge(ax, a, b, color, p, lw=2.0, label=None, gone=False, at=0.5, z=1):
    ax.plot(
        *zip(a, b, strict=True), color=p.node_removed if gone else color,
        lw=min(lw, 1.3) if gone else lw, ls=GONE if gone else "-", zorder=z,
    )  # fmt: skip
    if label is not None:
        x, y = (u + (v - u) * at for u, v in zip(a, b, strict=True))
        ax.text(
            x, y, label, ha="center", va="center", fontsize=8.5, color=p.ink, zorder=4,
            bbox={"fc": p.surface, "ec": "none", "pad": 1},
        )  # fmt: skip


def _node(ax, xy, label, p, r=0.13, square=False, fill=None, gone=False, fs=8.5):
    ink = p.muted if gone else p.ink
    style_ = {
        "fc": fill or p.surface,
        "ec": p.node_removed if gone else p.ink,
        "lw": 1.1,
        "ls": GONE if gone else "-",
        "zorder": 5,
    }
    x, y = xy
    shape = Rectangle((x - r, y - r), 2 * r, 2 * r, **style_) if square else None
    ax.add_patch(shape or Circle(xy, r, **style_))
    ax.text(
        x, y - 0.01, label, ha="center", va="center", fontsize=fs, color=ink, zorder=6
    )


def _arrow(ax, a, b, color, bend=0.0, lw=1.5, z=2, shrink=8):
    ax.add_patch(
        FancyArrowPatch(
            a, b, connectionstyle=f"arc3,rad={bend}", arrowstyle="-|>", lw=lw,
            mutation_scale=10, color=color, shrinkA=shrink, shrinkB=shrink, zorder=z,
        )
    )  # fmt: skip


def _ring(names, r=1.0, start=90):
    turn = 2 * math.pi / len(names)
    first = math.radians(start)
    return {
        n: (r * math.cos(first - i * turn), r * math.sin(first - i * turn))
        for i, n in enumerate(names)
    }


def _pair(*edge):
    return frozenset(edge)


def _scores(H, key):
    return {_pair(u, v): s for u, v, s in H.edges(data=key)}


def _names(pairs):
    return ", ".join("–".join(sorted(pair)) for pair in sorted(pairs, key=sorted))


def _bars(ax, p, rows, top=1.0):
    """Horizontal bars: ``(label, value, text, color)`` from top to bottom."""
    _canvas(ax, (0, 1), (0, 1))
    ax.set_aspect("auto")
    step = 1 / len(rows)
    for i, (label, value, text, color) in enumerate(rows):
        y = 1 - (i + 0.5) * step
        ax.text(0.02, y + 0.06, label, fontsize=8.5, color=p.ink, va="bottom")
        ax.add_patch(
            Rectangle((0.02, y - 0.07), 0.62 * value / top, 0.1, fc=color, lw=0)
        )
        ax.text(
            0.05 + 0.62 * value / top, y - 0.02, text, fontsize=8.5, color=p.ink,
            va="center",
        )  # fmt: skip


# -- share of a node's weight ------------------------------------------------------
STAR = dict(zip("bcdef", (12, 2, 2, 1, 1), strict=True))
STAR_AT = {"a": (0, 0), **_ring("bcdef", 0.95, 60)}


@functools.cache
def _star():
    G = nx.Graph()
    G.add_weighted_edges_from(("a", v, w) for v, w in STAR.items())
    H = nb.disparity_filter(G)
    found = {v: H["a"][v]["disparity_pvalue"] for v in STAR}
    assert [v for v, x in found.items() if x < ALPHA] == ["b"]
    return found


@_step(
    "share", 1, "Look at one node",
    "Node a has a total weight of 18 on five edges.",
    "Node a in the middle with edges to b, c, d, e and f, which weigh 12, 2, 2, 1 and 1.",
)  # fmt: skip
def draw_share_1(ax, p):
    _canvas(ax)
    assert sum(STAR.values()) == 18
    for v, w in STAR.items():
        _edge(ax, STAR_AT["a"], STAR_AT[v], p.categorical[1], p, _width(w), w, at=0.57)
    for n, xy in STAR_AT.items():
        _node(ax, xy, n, p)


@_step(
    "share", 2, "Compare with a random split",
    lambda: "The edge to b has 67% of it. If 18 were split at random, an edge would get "
    f"that much with a probability of {_star()['b']:.2f}.",
    lambda: "A curve of the shares that an edge gets in a random split. It falls from "
    f"left to right. The area beyond 67%, the share of b, is small: p = {_star()['b']:.2f}.",
)  # fmt: skip
def draw_share_2(ax, p):
    _plot(ax)
    k = len(STAR)
    x = np.linspace(0, 1, 200)
    y = (k - 1) * (1 - x) ** (k - 2)
    share = STAR["b"] / 18
    assert round(share, 2) == 0.67 and math.isclose(
        (1 - share) ** (k - 1), _star()["b"]
    )
    ax.plot(x, y, color=p.muted, lw=1.4)
    ax.fill_between(x[x >= share], y[x >= share], color=p.categorical[1])
    ax.plot([share, share], [0, 1.1], color=p.categorical[1], lw=2)
    ax.text(share, 1.25, f"b: 67%\np = {_star()['b']:.2f}", ha="center", color=p.ink)
    ax.set(xlim=(0, 1), ylim=(0, 4.1))
    ax.set_xticks([0, 0.5, 1], ["0%", "50%", "100%"])
    ax.set_xlabel("share of the weight", labelpad=1)


@_step(
    "share", 3, "Keep the surprising edges",
    "Only the edge to b has p < 0.05.",
    "The same six nodes. The edge from a to b stays, and the other four go.",
)  # fmt: skip
def draw_share_3(ax, p):
    _canvas(ax)
    for v, w in STAR.items():
        gone = _star()[v] >= ALPHA
        _edge(ax, STAR_AT["a"], STAR_AT[v], p.kept, p, _width(w), gone=gone)
    for n, xy in STAR_AT.items():
        _node(ax, xy, n, p)


# -- activity of both nodes ----------------------------------------------------------
BUSY = [
    ("a", "b", 5), ("a", "c", 6), ("a", "d", 7), ("a", "e", 6), ("b", "c", 6),
    ("b", "d", 5), ("b", "e", 7), ("e", "f", 1), ("f", "g", 5), ("d", "g", 1),
]  # fmt: skip
BUSY_AT = {
    "a": (-1.1, 0.75), "b": (-1.1, -0.75), "c": (-0.45, 0), "d": (0.15, 0.85),
    "e": (0.15, -0.85), "f": (1.1, -0.6), "g": (1.1, 0.6),
}  # fmt: skip


@functools.cache
def _busy():
    """The p-values, the expected weights and the total weight of each node."""
    G = nx.Graph()
    G.add_weighted_edges_from(BUSY)
    s = dict(G.degree(weight="weight"))
    expected = {_pair(u, v): s[u] * s[v] / sum(s.values()) for u, v in G.edges}
    found = _scores(nb.marginal_likelihood_filter(G), "ml_pvalue")
    kept = {e for e, x in found.items() if x < ALPHA}
    assert _pair("f", "g") in kept and _pair("a", "b") not in kept
    assert s["a"] == 24 and s["b"] == 23 and s["f"] == s["g"] == 6
    return found, expected, s


def _busy_nodes(ax, p):
    strength = _busy()[2]
    for n, xy in BUSY_AT.items():
        _node(ax, xy, n, p, r=0.07 + 0.026 * strength[n] ** 0.5)


@_step(
    "activity", 1, "Look at both ends",
    "a–b and f–g both weigh 5. But a and b have a total weight of 24 and 23 on their "
    "edges, and f and g only 6.",
    "A network of seven nodes. The larger a node, the more weight its edges have. The "
    "edges a–b, between two large nodes, and f–g, between two small ones, both weigh 5.",
)  # fmt: skip
def draw_activity_1(ax, p):
    _canvas(ax)
    for u, v, w in BUSY:
        hot = {u, v} in ({"a", "b"}, {"f", "g"})
        color = p.categorical[1] if hot else p.removed
        _edge(ax, BUSY_AT[u], BUSY_AT[v], color, p, _width(w), w if hot else None)
    _busy_nodes(ax, p)


@_step(
    "activity", 2, "What does their activity explain?",
    lambda: "Between two nodes this busy, chance would put a weight of "
    f"{_busy()[1][_pair('a', 'b')]:.1f} on a–b, and {_busy()[1][_pair('f', 'g')]:.1f} on f–g.",
    lambda: "Bars of the expected and the observed weight. a–b: "
    f"{_busy()[1][_pair('a', 'b')]:.1f} expected, 5 observed. f–g: "
    f"{_busy()[1][_pair('f', 'g')]:.1f} expected, 5 observed.",
)  # fmt: skip
def draw_activity_2(ax, p):
    expected = _busy()[1]
    ab, fg = expected[_pair("a", "b")], expected[_pair("f", "g")]
    rows = [
        ("a–b by chance", ab, f"{ab:.1f}", p.node_removed),
        ("a–b", 5, "5", p.categorical[1]),
        ("f–g by chance", fg, f"{fg:.1f}", p.node_removed),
        ("f–g", 5, "5", p.categorical[1]),
    ]
    _bars(ax, p, rows, top=6)


@_step(
    "activity", 3, "Keep what is heavier",
    lambda: "f–g stays and a–b goes. Edges with p < 0.05: "
    f"{_names(e for e, x in _busy()[0].items() if x < ALPHA)}.",
    lambda: "The same network. These edges stay: "
    f"{_names(e for e, x in _busy()[0].items() if x < ALPHA)}. The others go.",
)  # fmt: skip
def draw_activity_3(ax, p):
    _canvas(ax)
    for u, v, w in BUSY:
        gone = _busy()[0][_pair(u, v)] >= ALPHA
        _edge(ax, BUSY_AT[u], BUSY_AT[v], p.kept, p, _width(w), gone=gone)
    _busy_nodes(ax, p)


# -- shortest paths --------------------------------------------------------------------
DETOUR = [("a", "b", 5), ("b", "c", 5), ("a", "c", 2)]
DETOUR_AT = {"a": (-0.95, -0.7), "b": (0, 0.85), "c": (0.95, -0.7)}


@functools.cache
def _detour():
    G = nx.Graph()
    G.add_weighted_edges_from(DETOUR)
    kept = _scores(nb.metric_backbone(G), "metric_keep")
    assert [e for e, k in kept.items() if not k] == [_pair("a", "c")]
    return kept


@_step(
    "paths", 1, "Strong edges are short",
    "The length of an edge is 1 divided by its weight.",
    "A triangle. The edges a–b and b–c weigh 5, so they have a length of 0.2. a–c weighs "
    "2 and has a length of 0.5.",
)  # fmt: skip
def draw_paths_1(ax, p):
    _canvas(ax)
    for u, v, w in DETOUR:
        color = p.categorical[1] if (u, v) == ("a", "c") else p.muted
        label = f"1/{w} = {1 / w:.1f}"
        _edge(ax, DETOUR_AT[u], DETOUR_AT[v], color, p, _width(w * 1.3), label)
    for n, xy in DETOUR_AT.items():
        _node(ax, xy, n, p)


@_step(
    "paths", 2, "Is there a shorter way?",
    "From a to c, the way through b is shorter than the direct edge.",
    "Two bars. The direct edge a–c has a length of 0.5. The way through b has a length of "
    "0.2 + 0.2 = 0.4.",
)  # fmt: skip
def draw_paths_2(ax, p):
    rows = [
        ("direct, a–c", 0.5, "0.5", p.categorical[1]),
        ("through b, 0.2 + 0.2", 0.4, "0.4", p.kept),
    ]
    _bars(ax, p, rows, top=0.5)
    ax.plot([0.02 + 0.62 * 0.4] * 2, [0.17, 0.29], color=p.surface, lw=1.5)


@_step(
    "paths", 3, "Drop the longer way",
    "a–c goes. The distance from a to c is still 0.4, as before.",
    "The same triangle. a–b and b–c stay, and a–c goes.",
)  # fmt: skip
def draw_paths_3(ax, p):
    _canvas(ax)
    for u, v, w in DETOUR:
        gone = not _detour()[_pair(u, v)]
        _edge(ax, DETOUR_AT[u], DETOUR_AT[v], p.kept, p, _width(w * 1.3), gone=gone)
    for n, xy in DETOUR_AT.items():
        _node(ax, xy, n, p)


# -- spanning tree and loops ---------------------------------------------------------------
LOOPS = [("a", "b", 5), ("b", "c", 4), ("c", "d", 3), ("a", "d", 1), ("b", "d", 2)]
LOOPS_AT = {
    "a": (-0.95, 0.75),
    "b": (0.95, 0.75),
    "c": (0.95, -0.75),
    "d": (-0.95, -0.75),
}


@functools.cache
def _loops():
    G = nx.Graph()
    G.add_weighted_edges_from(LOOPS)
    kept = _scores(nb.maximum_spanning_tree_backbone(G), "mst_keep")
    assert {e for e, k in kept.items() if not k} == {_pair("a", "d"), _pair("b", "d")}
    return kept


def _loop_step(ax, p, hot=(), gone=(), final=False):
    _canvas(ax)
    for u, v, w in LOOPS:
        color = p.categorical[1] if u + v in hot else p.kept if final else p.muted
        out = u + v in gone
        ends = LOOPS_AT[u], LOOPS_AT[v]
        _edge(
            ax, *ends, color, p, _width(w * 1.3), None if final or out else w, gone=out
        )
    for n, xy in LOOPS_AT.items():
        _node(ax, xy, n, p)


@_step(
    "tree", 1, "Find a loop",
    "a, b and d form a loop: one of its three edges is not needed to connect them.",
    "Four nodes and the edges a–b 5, b–c 4, c–d 3, b–d 2 and a–d 1. The loop a, b, d is "
    "marked.",
)  # fmt: skip
def draw_tree_1(ax, p):
    _loop_step(ax, p, hot={"ab", "bd", "ad"})


@_step(
    "tree", 2, "Drop its weakest edge",
    "a–d, with a weight of 1, goes. The next loop is b, c and d.",
    "The edge a–d is gone. The loop b, c, d is marked.",
)  # fmt: skip
def draw_tree_2(ax, p):
    _loop_step(ax, p, hot={"bc", "cd", "bd"}, gone={"ad"})


@_step(
    "tree", 3, "Until no loop is left",
    "Three edges connect the four nodes. This is the strongest tree.",
    "The edges a–b, b–c and c–d stay. a–d and b–d are gone.",
)  # fmt: skip
def draw_tree_3(ax, p):
    gone = {"".join(sorted(e)) for e, k in _loops().items() if not k}
    _loop_step(ax, p, gone=gone, final=True)


# -- strongest edges per node -------------------------------------------------------------
TIES = [
    ("a", "b", 5), ("a", "c", 3), ("b", "c", 2), ("c", "d", 6), ("d", "e", 1), ("c", "e", 4)
]  # fmt: skip
TIES_AT = {
    "a": (-1.1, 0.7), "b": (-1.1, -0.7), "c": (0, 0), "d": (1.1, 0.7), "e": (1.1, -0.7)
}  # fmt: skip


@functools.cache
def _ties():
    G = nx.Graph()
    G.add_weighted_edges_from(TIES)
    kept = _scores(nb.strongest_n_ties(G, n=1), "strongest_n_ties_keep")
    assert {e for e, k in kept.items() if k} == set(map(frozenset, ("ab", "cd", "ce")))
    first = {n: max(G[n], key=lambda v, n=n: G[n][v]["weight"]) for n in G}
    assert {_pair(*e) for e in first.items()} == {e for e, k in kept.items() if k}
    return kept, first


@_step(
    "strongest", 1, "Look at one node's edges",
    "Node c has four edges, with weights from 2 to 6.",
    "Five nodes with the edges a–b 5, a–c 3, b–c 2, c–d 6, c–e 4 and d–e 1. The edges of c "
    "are marked.",
)  # fmt: skip
def draw_strongest_1(ax, p):
    _canvas(ax)
    for u, v, w in TIES:
        color = p.categorical[1] if "c" in (u, v) else p.muted
        _edge(ax, TIES_AT[u], TIES_AT[v], color, p, _width(w), w)
    for n, xy in TIES_AT.items():
        _node(ax, xy, n, p)


@_step(
    "strongest", 2, "Each node picks its strongest",
    "An arrow shows the pick of each node. Weights at other nodes do not matter.",
    lambda: "Arrows from each node along its strongest edge: "
    + ", ".join(f"{u} to {v}" for u, v in _ties()[1].items()) + ".",
)  # fmt: skip
def draw_strongest_2(ax, p):
    _canvas(ax)
    for u, v, w in TIES:
        _edge(ax, TIES_AT[u], TIES_AT[v], p.removed, p, _width(w))
    for u, v in _ties()[1].items():
        both = _ties()[1][v] == u
        _arrow(ax, TIES_AT[u], TIES_AT[v], p.categorical[1], 0.22 if both else 0)
    for n, xy in TIES_AT.items():
        _node(ax, xy, n, p)


@_step(
    "strongest", 3, "Keep what someone picked",
    "Every node keeps at least one edge, but the network can fall apart, as here.",
    "The edges a–b, c–d and c–e stay. a–c, b–c and d–e go, so a and b are cut off.",
)  # fmt: skip
def draw_strongest_3(ax, p):
    _canvas(ax)
    for u, v, w in TIES:
        gone = not _ties()[0][_pair(u, v)]
        _edge(ax, TIES_AT[u], TIES_AT[v], p.kept, p, _width(w), gone=gone)
    for n, xy in TIES_AT.items():
        _node(ax, xy, n, p)


# -- shared neighbors ------------------------------------------------------------------------
GROUPS = ("ab", "ac", "ad", "bc", "bd", "cd", "de", "ef", "eg", "fg", "eh", "fh", "gh")
GROUPS_AT = {
    "a": (-1.15, 0.65), "b": (-1.15, -0.65), "c": (-0.4, -0.65), "d": (-0.4, 0.4),
    "e": (0.4, 0.4), "f": (1.15, 0.65), "g": (1.15, -0.65), "h": (0.4, -0.65),
}  # fmt: skip


@functools.cache
def _groups():
    G = nx.Graph(GROUPS)
    found = _scores(nb.jaccard_backbone(G), "jaccard")
    assert found[_pair("a", "b")] == 0.5 and found[_pair("d", "e")] == 0
    assert [e for e, s in found.items() if s < 0.3] == [_pair("d", "e")]
    return G, found


def _groups_step(ax, p, color, lw, gone=()):
    _canvas(ax)
    for u, v in GROUPS:
        ends = GROUPS_AT[u], GROUPS_AT[v]
        _edge(ax, *ends, color(u + v), p, lw(u + v), gone=u + v in gone)
    for n, xy in GROUPS_AT.items():
        _node(ax, xy, n, p)


@_step(
    "neighbors", 1, "Take one edge",
    "a–b is inside a group. d–e is a bridge between two groups.",
    "Two groups of four nodes, in each of which every pair has an edge. The edge d–e joins "
    "them. a–b, in the left group, and d–e are marked.",
)  # fmt: skip
def draw_neighbors_1(ax, p):
    hot = {"ab", "de"}
    _groups_step(
        ax, p, lambda e: p.categorical[1] if e in hot else p.muted,
        lambda e: 3.2 if e in hot else 1.2,
    )  # fmt: skip


@_step(
    "neighbors", 2, "Count shared neighbors",
    "Filled: a neighbor of both ends. The score is their share among all neighbors.",
    "a–b: of the neighbors a, b, c and d, c and d belong to both ends, a score of 0.5. "
    "d–e: none of eight neighbors belongs to both, a score of 0.",
)  # fmt: skip
def draw_neighbors_2(ax, p):
    G, found = _groups()
    _canvas(ax, (0, 3), (0, 2.5))
    for y, (u, v) in ((1.6, "ab"), (0.35, "de")):
        shared, every = set(G[u]) & set(G[v]), set(G[u]) | set(G[v])
        score = found[_pair(u, v)]
        assert score == len(shared) / len(every)
        text = f"{u}–{v}: {len(shared)} of {len(every)} = {score:g}"
        ax.text(0.05, y + 0.38, text, fontsize=8.5, color=p.ink)
        for i, n in enumerate(sorted(every, key=lambda n: (n not in shared, n))):
            both = n in shared
            ax.scatter(
                0.22 + i * 0.36, y, s=125, c=p.kept if both else p.surface,
                edgecolors=p.kept if both else p.ink, linewidths=1.1, zorder=3,
            )  # fmt: skip
            ax.text(
                0.22 + i * 0.36, y - 0.01, n, ha="center", va="center", fontsize=8,
                color="#ffffff" if both else p.ink, zorder=4,
            )  # fmt: skip


@_step(
    "neighbors", 3, "Keep the high scores",
    "The groups stay, and the bridge goes. Look at the lowest scores instead to find "
    "bridges.",
    "The two groups keep all their edges. The bridge d–e goes.",
)  # fmt: skip
def draw_neighbors_3(ax, p):
    gone = {"".join(sorted(e)) for e, s in _groups()[1].items() if s < 0.3}
    _groups_step(ax, p, lambda e: p.kept, lambda e: 2.2, gone)


# -- planar graphs -----------------------------------------------------------------------------
FLAT = [
    ("a", "b", 9), ("a", "c", 8), ("b", "c", 8), ("a", "e", 7), ("c", "d", 7),
    ("b", "d", 6), ("d", "e", 6), ("c", "e", 5), ("a", "d", 3), ("b", "e", 1),
]  # fmt: skip
FLAT_AT = {
    "a": (-1.15, -0.85), "c": (1.15, -0.85), "b": (0, 0.95), "d": (0, 0.1), "e": (0, -0.5)
}  # fmt: skip


@functools.cache
def _flat():
    G = nx.Graph()
    G.add_weighted_edges_from(FLAT)
    kept = _scores(nb.planar_maximally_filtered_graph(G), "pmfg_keep")
    assert [e for e, k in kept.items() if not k] == [_pair("b", "e")]
    return kept


def _flat_step(ax, p, count, color, labels=False, gone=False, hot=False):
    _canvas(ax)
    for u, v, w in FLAT[:count]:
        _edge(
            ax, FLAT_AT[u], FLAT_AT[v], color, p, _width(w * 0.8), w if labels else None
        )
    if hot or gone:
        ax.add_patch(
            FancyArrowPatch(
                FLAT_AT["b"], FLAT_AT["e"], connectionstyle="arc3,rad=-0.75",
                arrowstyle="-", lw=1.3 if gone else 2.2, ls=GONE if gone else "-",
                color=p.node_removed if gone else p.categorical[1], zorder=3,
            )
        )  # fmt: skip
    for n, xy in FLAT_AT.items():
        _node(ax, xy, n, p)


@_step(
    "planar", 1, "Add the strongest edges first",
    "Five nodes, and every pair has an edge. These are the five strongest of the ten edges.",
    "Five nodes with the edges a–b 9, a–c 8, b–c 8, a–e 7 and c–d 7. No two lines cross.",
)  # fmt: skip
def draw_planar_1(ax, p):
    _flat_step(ax, p, 5, p.muted, labels=True)


@_step(
    "planar", 2, "Does the next one fit?",
    "Nine edges fit without a crossing. The tenth, b–e, has to cross one, however you draw "
    "the network.",
    "Nine edges that do not cross, and the tenth, b–e, which crosses the edge c–d.",
)  # fmt: skip
def draw_planar_2(ax, p):
    assert nx.check_planarity(nx.Graph([e[:2] for e in FLAT[:9]]))[0]
    assert not nx.check_planarity(nx.Graph([e[:2] for e in FLAT]))[0]
    _flat_step(ax, p, 9, p.muted, hot=True)


@_step(
    "planar", 3, "Leave out what crosses",
    "What stays can be drawn flat. Many strong edges and all nodes are in it.",
    "The nine edges without a crossing stay, and b–e goes.",
)  # fmt: skip
def draw_planar_3(ax, p):
    assert not _flat()[_pair("b", "e")]
    _flat_step(ax, p, 9, p.kept, gone=True)


# -- flow and resistance ---------------------------------------------------------------------------
@functools.cache
def _current():
    """The share of the current that takes each edge, and a sample of nine draws."""
    G = nx.Graph(GROUPS)
    nx.set_edge_attributes(G, 1, "weight")
    H = nb.effective_resistance_sparsifier(G, samples=9, seed=6)
    share = _scores(H, "resistance_leverage")
    assert math.isclose(share[_pair("d", "e")], 1)
    assert all(math.isclose(s, 0.5) for e, s in share.items() if e != _pair("d", "e"))
    weight = _scores(H, "resistance_weight")
    assert weight[_pair("d", "e")] > 0
    assert nx.is_connected(nx.Graph(tuple(e) for e, w in weight.items() if w))
    return weight


@_step(
    "flow", 1, "Send a current along an edge",
    "From one of its ends to the other, once for a–b and once for the bridge d–e.",
    "Two groups of four nodes, joined by the edge d–e. The edges a–b, in the left group, "
    "and d–e are marked.",
)  # fmt: skip
def draw_flow_1(ax, p):
    hot = {"ab", "de"}
    _groups_step(
        ax, p, lambda e: p.categorical[1] if e in hot else p.muted,
        lambda e: 3.2 if e in hot else 1.2,
    )  # fmt: skip


@_step(
    "flow", 2, "How much takes the edge itself?",
    "Half of the current from a to b takes detours. Between d and e there are none.",
    "Two bars: 50% of the current takes the edge a–b, and 100% the edge d–e.",
)  # fmt: skip
def draw_flow_2(ax, p):
    _current()
    rows = [
        ("a–b", 0.5, "50%", p.categorical[1]),
        ("d–e", 1.0, "100%", p.categorical[1]),
    ]
    _bars(ax, p, rows, top=1)


@_step(
    "flow", 3, "Draw edges by that share",
    lambda: "The bridge is twice as likely to be drawn as any other edge. Nine draws left "
    f"{sum(w > 0 for w in _current().values())} of the 13 edges, with new, larger weights.",
    lambda: "One random result. These edges stay, and are thicker than before: "
    f"{_names(e for e, w in _current().items() if w)}.",
)  # fmt: skip
def draw_flow_3(ax, p):
    weight = {"".join(sorted(e)): w for e, w in _current().items()}
    gone = {e for e, w in weight.items() if not w}
    _groups_step(ax, p, lambda e: p.kept, lambda e: 1.3 * weight[e] or 1, gone)


# -- cores ------------------------------------------------------------------------------------------
CORE = [
    ("a", "b", 4), ("a", "c", 3), ("b", "c", 5), ("a", "d", 4), ("c", "d", 3),
    ("b", "d", 2), ("d", "e", 3), ("e", "f", 4), ("f", "g", 1), ("c", "g", 2),
]  # fmt: skip
CORE_AT = {
    "a": (-1.0, 0.65), "b": (-1.0, -0.75), "c": (0.0, -0.75), "d": (0.0, 0.65),
    "e": (1.0, 0.7), "f": (1.0, -0.05), "g": (1.0, -0.8),
}  # fmt: skip


@functools.cache
def _core():
    G = nx.Graph()
    G.add_weighted_edges_from(CORE)
    level = dict(nb.s_core_backbone(G).nodes(data="s_core"))
    assert {n for n, s in level.items() if s == 9} == set("abcd")
    assert max(level[n] for n in "efg") == 4
    return G


def _core_step(ax, p, left, hot=(), final=False):
    _canvas(ax)
    G = _core()
    strength = dict(G.subgraph(left).degree(weight="weight"))
    for u, v, w in CORE:
        gone = not {u, v} <= set(left)
        color = p.kept if final else p.muted
        _edge(ax, CORE_AT[u], CORE_AT[v], color, p, _width(w * 0.9), gone=gone)
    for n, xy in CORE_AT.items():
        gone = n not in left
        ink = p.categorical[1] if n in hot else None
        _node(ax, xy, "" if gone else strength[n], p, r=0.17, gone=gone)
        if ink:
            ax.add_patch(Circle(xy, 0.23, fill=False, ec=ink, lw=2, zorder=6))
        ax.text(
            xy[0] - 0.3, xy[1] + 0.23, n, fontsize=8.5, color=p.muted, ha="center",
            va="center",
        )  # fmt: skip
    return strength


@_step(
    "cores", 1, "Add up the weight of each node",
    "The number in a node is the weight of all its edges. g has the least.",
    lambda: "Seven nodes with their total weights: "
    + ", ".join(f"{n} {s}" for n, s in _core().degree(weight="weight")) + ". g is marked.",
)  # fmt: skip
def draw_cores_1(ax, p):
    strength = _core_step(ax, p, "abcdefg", hot="g")
    assert min(strength, key=strength.get) == "g"


@_step(
    "cores", 2, "Remove the weakest, count again",
    "Without g, node f has only 4 left. It is the next to go.",
    "Node g and its edges are gone. The total weight of f is now 4, the least, and f is "
    "marked.",
)  # fmt: skip
def draw_cores_2(ax, p):
    strength = _core_step(ax, p, "abcdef", hot="f")
    assert min(strength, key=strength.get) == "f" and strength["f"] == 4


@_step(
    "cores", 3, "What holds together is the core",
    "Each of a, b, c and d has at least 9 from the others in the core.",
    lambda: "The nodes a, b, c and d stay, with total weights of "
    + ", ".join(str(s) for _, s in _core().subgraph("abcd").degree(weight="weight"))
    + ". e, f and g are gone.",
)  # fmt: skip
def draw_cores_3(ax, p):
    assert min(_core_step(ax, p, "abcd", final=True).values()) == 9


# -- groups --------------------------------------------------------------------------------------------
TEAMS = ("ab", "ac", "ad", "bc", "cd", "ef", "eg", "eh", "fg", "gh", "ci", "ei")
TEAMS_AT = {
    "a": (-1.2, 0.0), "b": (-0.75, 0.75), "c": (-0.45, 0.0), "d": (-0.75, -0.75),
    "i": (0.1, 0.35), "e": (0.6, 0.65), "f": (1.2, 0.5), "g": (0.95, -0.15),
    "h": (0.45, -0.6),
}  # fmt: skip


@functools.cache
def _teams():
    """The groups, and how much the modularity owes to each node."""
    G = nx.Graph()
    G.add_edges_from(TEAMS, weight=1)
    vitality = dict(
        nb.modularity_backbone(G, seed=1, fraction=1 / 3).nodes(data="vitality")
    )
    top = sorted(vitality, key=lambda n: -abs(vitality[n]))[:3]
    assert top == ["g", "c", "i"] and vitality["i"] < 0
    groups = nx.community.louvain_communities(G, weight="weight", seed=1)
    assert sorted(map(sorted, groups)) == [list("abcdi"), list("efgh")]
    kept = _scores(nb.modularity_backbone(G, seed=1, fraction=1 / 3), "modularity_keep")
    assert [e for e, k in kept.items() if k] == [_pair("c", "i")]
    return vitality, top


@_step(
    "groups", 1, "Find the groups",
    "Many edges inside a group and few between them give a high modularity.",
    "Nine nodes in two groups: a, b, c, d and i on the left, and e, f, g and h on the right. "
    "Only the edge e–i joins them.",
)  # fmt: skip
def draw_groups_1(ax, p):
    _teams()
    _canvas(ax, (-1.45, 1.45), (-1.2, 1.2))
    for u, v in TEAMS:
        _edge(ax, TEAMS_AT[u], TEAMS_AT[v], p.muted, p, 1.6)
    for n, xy in TEAMS_AT.items():
        _node(ax, xy, n, p, square=n in "efgh")


@_step(
    "groups", 2, "Take out one node at a time",
    "Without g or c, the groups are weaker. Without i, which stands between them, they are "
    "clearer. Both matter.",
    lambda: "Bars of the change in modularity that a node accounts for: "
    + ", ".join(f"{n} {_teams()[0][n]:+.2f}" for n in "gcia") + ".",
)  # fmt: skip
def draw_groups_2(ax, p):
    vitality = _teams()[0]
    rows = [
        (n, abs(vitality[n]), f"{vitality[n]:+.2f}".replace("-", "−"), p.categorical[1])
        for n in "gcia"
    ]
    _bars(ax, p, rows, top=0.14)


@_step(
    "groups", 3, "Keep the nodes that matter most",
    "The top third, with the edges among them. This method chooses nodes, not edges.",
    "The nodes g, c and i stay, and with them the edge c–i. The other nodes and edges go.",
)  # fmt: skip
def draw_groups_3(ax, p):
    top = _teams()[1]
    _canvas(ax, (-1.45, 1.45), (-1.2, 1.2))
    for u, v in TEAMS:
        gone = not {u, v} <= set(top)
        _edge(ax, TEAMS_AT[u], TEAMS_AT[v], p.kept, p, 2.4, gone=gone)
    for n, xy in TEAMS_AT.items():
        _node(ax, xy, n, p, square=n in "efgh", gone=n not in top)


# -- description length ----------------------------------------------------------------------------------
WEIGHTS = (30, 26, 22, 3, 2, 2, 1, 1, 1)


def _bits(k):
    """Bits to write down :data:`WEIGHTS` with the *k* largest as the backbone."""
    m, total, part = len(WEIGHTS), sum(WEIGHTS), sum(WEIGHTS[:k])

    def log(n, c):
        return math.log2(math.comb(n, c))

    return (
        math.log2(m + 1) + log(m, k) + math.log2(part + 1) + log(part, k)
        + math.log2(total - part + 1) + log(total - part, m - k)
    )  # fmt: skip


@functools.cache
def _description():
    G = nx.Graph()
    G.add_weighted_edges_from(("hub", i, w) for i, w in enumerate(WEIGHTS))
    H = nb.mdl_backbone(G)
    kept = sorted((w for *_, w in H.edges(data="weight") if w > 3), reverse=True)
    marked = [d["weight"] for *_, d in H.edges(data=True) if d["mdl_keep"]]
    assert sorted(marked, reverse=True) == kept == [30, 26, 22]
    bits = [_bits(k) for k in range(len(WEIGHTS) + 1)]
    assert bits.index(min(bits)) == 3
    return bits


def _weights_step(ax, p, color, gone=0):
    _plot(ax)
    colors = [color] * len(WEIGHTS)
    for i, w in enumerate(WEIGHTS):
        out = gone and i >= gone
        ax.bar(
            i, w, width=0.72, fc="none" if out else colors[i], lw=1 if out else 0,
            ec=p.node_removed, ls=GONE if out else "-",
        )  # fmt: skip
        ax.text(i, w + 0.8, w, ha="center", fontsize=8, color=p.ink)
    ax.set_ylim(0, 36)
    ax.set_xticks([])
    ax.set_xlabel("edges, by weight", labelpad=3)


@_step(
    "description", 1, "Sort the weights of one node",
    "Three of its nine edges are much heavier than the others.",
    "Bars of nine weights in falling order: 30, 26, 22, 3, 2, 2, 1, 1, 1.",
)  # fmt: skip
def draw_description_1(ax, p):
    _weights_step(ax, p, p.categorical[1])


@_step(
    "description", 2, "Write them down in two lists",
    lambda: "One list for the backbone, one for the rest. The better the lists separate "
    f"large from small, the fewer bits it takes. With three edges it is {_description()[3]:.0f}.",
    lambda: "The number of bits by the size of the backbone, from 0 to 9 edges: "
    + ", ".join(f"{b:.0f}" for b in _description()) + ". The lowest is at 3.",
)  # fmt: skip
def draw_description_2(ax, p):
    bits = _description()
    _plot(ax, left=0.12, width=0.83)
    ax.plot(bits, color=p.muted, lw=1.4, marker="o", ms=4)
    ax.plot(3, bits[3], "o", ms=8, color=p.categorical[1])
    ax.text(
        3, bits[3] - 2.6, f"{bits[3]:.0f} bits", ha="center", fontsize=8.5, color=p.ink
    )
    ax.text(0, bits[0] - 2.2, f"{bits[0]:.0f}", ha="center", fontsize=8.5, color=p.ink)
    ax.set_ylim(38, 56)
    ax.set_xticks([0, 3, 6, 9])
    ax.set_xlabel("edges in the backbone", labelpad=1)


@_step(
    "description", 3, "Take the shortest description",
    "The data choose the number of edges. There is no significance level to set.",
    "The three heaviest edges, 30, 26 and 22, stay, and the other six go.",
)  # fmt: skip
def draw_description_3(ax, p):
    bits = _description()
    _weights_step(ax, p, p.kept, gone=bits.index(min(bits)))


# -- one two-mode network, three questions ------------------------------------------------------------------
VISITS = {
    "a": (1, 2, 3, 4, 5, 10), "b": (1, 2, 3, 4), "c": (1, 2, 3, 4), "d": (6, 9, 11),
    "e": (5, 9), "f": (8, 9, 11, 12), "g": (7, 8, 11, 12), "h": (7, 8, 9),
}  # fmt: skip
PEOPLE = "".join(VISITS)
PEOPLE_AT = {u: (-1.22 + 2.44 * i / 7, 0.6) for i, u in enumerate(PEOPLE)}
EVENTS_AT = {k: (-1.23 + 2.46 * (k - 1) / 11, -0.6) for k in range(1, 13)}


@functools.cache
def _visits():
    B = nx.Graph((u, k) for u, events in VISITS.items() for k in events)
    assert set(B) == {*PEOPLE, *range(1, 13)}
    return B


def _two_mode(ax, p, hot=(), gone=(), final=False):
    """The network of people and events; *gone* are people, *hot* are edges."""
    _canvas(ax, (-1.4, 1.4), (-1.15, 1.15))
    for u, events in VISITS.items():
        for k in events:
            marked = (u, k) in hot
            color = p.categorical[1] if marked else p.kept if final else p.removed
            _edge(
                ax, PEOPLE_AT[u], EVENTS_AT[k], color, p,
                1.9 if marked or final else 0.9, gone=u in gone, z=2 if marked else 1,
            )  # fmt: skip
    for u, xy in PEOPLE_AT.items():
        _node(ax, xy, u, p, r=0.125, gone=u in gone)
    for k, xy in EVENTS_AT.items():
        lost = bool(gone) and not any(k in VISITS[u] for u in PEOPLE if u not in gone)
        _node(ax, xy, k, p, r=0.092, square=True, gone=lost, fs=6.5)
    ax.text(-1.35, 0.88, "people", fontsize=8.5, color=p.muted)
    ax.text(-1.35, -0.93, "events", fontsize=8.5, color=p.muted)


def _of(*people):
    return {(u, k) for u in people for k in VISITS[u]}


TWO_MODE = "Eight people, a to h, above and twelve events below, with an edge if someone went. "


@functools.cache
def _shared():
    B = _visits()
    found = _scores(nb.sdsm(B, list(PEOPLE)), "sdsm_pvalue")
    assert {e for e, x in found.items() if x < ALPHA} == {_pair("b", "c")}
    chance = nb.bicm(B, list(PEOPLE))
    sharing = [e for e in found if set.intersection(*(set(B[u]) for u in e))]
    return found, np.asarray(getattr(chance, "probabilities", chance)), sharing


@_step(
    "projection", 1, "Count what two nodes share",
    "b and c went to the same four events.",
    TWO_MODE + "The four events 1 to 4 that both b and c went to are marked.",
)  # fmt: skip
def draw_projection_1(ax, p):
    assert VISITS["b"] == VISITS["c"] == (1, 2, 3, 4)
    _two_mode(ax, p, _of("b", "c"))


@_step(
    "projection", 2, "Compare with chance",
    lambda: "If people went as often and events were as large, but who meets whom were left to "
    f"chance, four or more would have a probability of {_shared()[0][_pair('b', 'c')]:.3f}.",
    lambda: "Bars of the number of events that two such people share by chance, most often one. "
    f"Four or more: p = {_shared()[0][_pair('b', 'c')]:.3f}.",
)  # fmt: skip
def draw_projection_2(ax, p):
    found, chance, _ = _shared()
    both = chance[PEOPLE.index("b")] * chance[PEOPLE.index("c")]
    dist = functools.reduce(np.convolve, ([1 - x, x] for x in both), np.array([1.0]))
    assert math.isclose(dist[4:].sum(), found[_pair("b", "c")], rel_tol=1e-6)
    assert dist.argmax() == 1
    _plot(ax)
    colors = [p.categorical[1] if k >= 4 else p.node_removed for k in range(6)]
    ax.bar(range(6), dist[:6], color=colors, width=0.7)
    ax.annotate(
        f"observed: 4\np = {found[_pair('b', 'c')]:.3f}", (4, 0.05), (4.1, 0.2),
        ha="center", fontsize=8.5, color=p.ink,
        arrowprops={"arrowstyle": "-|>", "color": p.muted},
    )  # fmt: skip
    ax.set_xticks(range(6))
    ax.set_xlabel("events shared by chance", labelpad=1)


@_step(
    "projection", 3, "Connect the nodes of one kind",
    lambda: f"Of the {len(_shared()[2])} pairs who share an event, only b–c has p < 0.05. The "
    "events are no longer in the network.",
    "The eight people in a circle, without the events. The edge b–c stays, and the others go.",
)  # fmt: skip
def draw_projection_3(ax, p):
    _canvas(ax)
    at = _ring(PEOPLE, 0.92)
    found, _, sharing = _shared()
    for pair in sharing:
        u, v = sorted(pair)
        gone = found[pair] >= ALPHA
        _edge(ax, at[u], at[v], p.kept, p, 2.6, gone=gone, z=1 if gone else 2)
    for u, xy in at.items():
        _node(ax, xy, u, p)


@functools.cache
def _clustering():
    H = nb.transitivity_filter(_visits(), list(PEOPLE), seed=1)
    score = {u: H.nodes[u]["bipartite_clustering"] for u in PEOPLE}
    found = {u: H.nodes[u]["transitivity_pvalue"] for u in PEOPLE}
    assert "".join(u for u in PEOPLE if found[u] < ALPHA) == "abcfg"
    return score, found


@_step(
    "clustering", 1, "Look at one node's neighbors",
    "b went to events 1 to 4, and e to events 5 and 9.",
    TWO_MODE + "The events of b, which are 1, 2, 3 and 4, and of e, 5 and 9, are marked.",
)  # fmt: skip
def draw_clustering_1(ax, p):
    assert VISITS["e"] == (5, 9)
    _two_mode(ax, p, _of("b", "e"))


@_step(
    "clustering", 2, "Do they share others too?",
    lambda: "All events of b also have a and c. Those of e have nobody else in common. The "
    "p-value compares with random networks in which everyone goes as often.",
    lambda: "Bars of the clustering, the share of others in common. "
    + "; ".join(f"{u}: {_clustering()[0][u]:.2f}, p = {_clustering()[1][u]:.2f}" for u in "bde")
    + ".",
)  # fmt: skip
def draw_clustering_2(ax, p):
    score, found = _clustering()
    assert all({"a", "c"} <= set(_visits()[k]) for k in VISITS["b"])
    assert set(_visits()[5]) & set(_visits()[9]) == {"e"} and score["e"] == 0
    rows = [
        (f"{u}, p {'< 0.01' if found[u] < 0.01 else f'= {found[u]:.2f}'}", score[u],
         f"{score[u]:.2f}", p.categorical[1])
        for u in "bde"
    ]  # fmt: skip
    _bars(ax, p, rows, top=1)


@_step(
    "clustering", 3, "Keep the nodes that pass",
    "a, b, c, f and g stay, with all their edges. The result still has people and events.",
    "The same two-mode network. The people a, b, c, f and g stay with their edges. d, e and h "
    "go, and with them event 6.",
)  # fmt: skip
def draw_clustering_3(ax, p):
    gone = [u for u in PEOPLE if _clustering()[1][u] >= ALPHA]
    lost = [k for k in range(1, 13) if all(u in gone for u in _visits()[k])]
    assert lost == [6]
    _two_mode(ax, p, gone=gone, final=True)


@functools.cache
def _general():
    H = nb.hierarchical_backbone(_visits(), list(PEOPLE))
    found = {(u, v): s for u, v, s in H.edges(data="hierarchy") if s >= 0.1}
    assert set(found) == {("a", "b"), ("a", "c")}
    return found


@_step(
    "hierarchy", 1, "Look at two nodes",
    "a went to six events, and b to four.",
    TWO_MODE + "The events of a, which are 1 to 5 and 10, and of b, 1 to 4, are marked.",
)  # fmt: skip
def draw_hierarchy_1(ax, p):
    assert len(VISITS["a"]) == 6 and len(VISITS["b"]) == 4
    _two_mode(ax, p, _of("a", "b"))


@_step(
    "hierarchy", 2, "Is one a part of the other?",
    "a was at all events of b, but b at only four of the six of a. They also share more events "
    "than chance explains.",
    "Two bars: a was at 100% of the events of b, and b at 67% of the events of a.",
)  # fmt: skip
def draw_hierarchy_2(ax, p):
    a, b = set(VISITS["a"]), set(VISITS["b"])
    there, back = len(a & b) / len(b), len(a & b) / len(a)
    assert math.isclose(there - back, _general()["a", "b"])
    rows = [
        ("events of b with a", there, f"{there:.0%}", p.categorical[1]),
        ("events of a with b", back, f"{back:.0%}", p.categorical[1]),
    ]
    _bars(ax, p, rows, top=1.15)


@_step(
    "hierarchy", 3, "Point from general to specific",
    "An arrow from a to b, and one to c, who went to the same events as b. The events are no "
    "longer in the network.",
    "The eight people in a circle, without the events. Arrows run from a to b and from a to c.",
)  # fmt: skip
def draw_hierarchy_3(ax, p):
    _canvas(ax)
    at = _ring(PEOPLE, 0.92)
    for u, v in _general():
        _arrow(ax, at[u], at[v], p.kept, lw=2.2, shrink=9)
    for u, xy in at.items():
        _node(ax, xy, u, p, gone=not any(u in e for e in _general()))


# -- hypergraphs ---------------------------------------------------------------------------------------
MEETINGS = ("abcde", "abc", "bcd", "ace", "efgh", "fgh", "fg")


@functools.cache
def _meetings():
    result = nb.mdl_hypergraph_backbone([frozenset(m) for m in MEETINGS])
    assert {"".join(sorted(g)) for g in result.backbone} == {"abcde", "efgh"}
    return {
        "".join(sorted(child)): "".join(sorted(parent))
        for parent, children in result.assignment.items()
        for child in children
    }


def _meeting_rows(ax, p, color, gone=()):
    """One row for each group, with a dot for each member."""
    _canvas(ax, (-0.6, 8), (-0.6, 7.6))
    ax.set_aspect("auto")
    for x, n in enumerate("abcdefgh"):
        ax.text(x, 7.15, n, ha="center", va="center", fontsize=8.5, color=p.muted)
    for i, members in enumerate(MEETINGS):
        y, out = 6 - i, members in gone
        at = ["abcdefgh".index(n) for n in members]
        ink = p.node_removed if out else color(members)
        ax.plot([min(at), max(at)], [y, y], color=ink, lw=1.2, ls=GONE if out else "-")
        ax.scatter(
            at, [y] * len(at), s=38, c=p.surface if out else ink, edgecolors=ink,
            linewidths=1.1, zorder=3,
        )  # fmt: skip


@_step(
    "hypergraph", 1, "List the groups",
    "Seven meetings, one in each row, and who was there.",
    "Seven rows of dots for the groups "
    + ", ".join(MEETINGS[:-1]) + " and " + MEETINGS[-1] + ".",
)  # fmt: skip
def draw_hypergraph_1(ax, p):
    _meeting_rows(ax, p, lambda m: p.muted)


@_step(
    "hypergraph", 2, "Which groups describe others?",
    "The smaller groups are parts of the two large ones. Naming a part takes less space than "
    "a new list of names.",
    "The rows abcde and efgh are marked. Every other group lies inside one of them.",
)  # fmt: skip
def draw_hypergraph_2(ax, p):
    assert all(set(child) < set(parent) for child, parent in _meetings().items())
    _meeting_rows(
        ax, p, lambda m: p.removed if m in _meetings() else p.categorical[1]
    )  # fmt: skip


@_step(
    "hypergraph", 3, "Keep those groups",
    "Two groups stay, chosen so that the whole description is as short as possible.",
    "The groups abcde and efgh stay, and the other five go.",
)  # fmt: skip
def draw_hypergraph_3(ax, p):
    assert len(MEETINGS) - len(_meetings()) == 2
    _meeting_rows(ax, p, lambda m: p.kept, _meetings())


# -- correlations ---------------------------------------------------------------------------------------
@functools.cache
def _series():
    """Correlations of eight series in two groups that also follow a common trend."""
    rng = np.random.default_rng(16)
    steps = 60
    group, common = rng.normal(size=(2, steps)), rng.normal(size=steps)
    data = [
        0.8 * group[i // 4] + 0.7 * common + rng.normal(size=steps) for i in range(8)
    ]
    C = np.corrcoef(data)
    H = nb.correlation_filter(C, steps)
    bound = (1 + math.sqrt(8 / steps)) ** 2
    values = np.linalg.eigvalsh(C)[::-1]
    assert sum(values > bound) == 2
    left = nx.to_numpy_array(H)
    same = np.equal.outer(np.arange(8) // 4, np.arange(8) // 4) & ~np.eye(8, dtype=bool)
    assert C.min() > 0
    assert left[same].min() > 0 > left[~same & ~np.eye(8, dtype=bool)].max()
    return C, left, values, bound


def _matrix(ax, p, values):
    _canvas(ax, (-0.6, 8.6), (8.6, -0.6))
    for (i, j), x in np.ndenumerate(values):
        if i != j:
            ink = p.kept if x > 0 else p.categorical[1]
            side = 0.92 * min(1, abs(x) / 0.6) ** 0.5
            ax.add_patch(
                Rectangle(
                    (j + 0.5 - side / 2, i + 0.5 - side / 2), side, side, fc=ink, lw=0
                )
            )
    ax.add_patch(Rectangle((0, 0), 8, 8, fill=False, ec=p.node_removed, lw=0.8))


@_step(
    "correlations", 1, "Correlate the series",
    "Eight series, 60 steps long. All of them are correlated. The larger a square, the more.",
    "A table of the correlations between eight series. All are positive, and they are a "
    "little larger within the first four and within the last four.",
)  # fmt: skip
def draw_correlations_1(ax, p):
    _matrix(ax, p, _series()[0])


@_step(
    "correlations", 2, "Split them into patterns",
    "Each bar is the strength of one pattern. Chance alone stays below the line. The first is "
    "what all series have in common.",
    lambda: "Eight bars in falling order: "
    + ", ".join(f"{x:.1f}" for x in _series()[2])
    + f". A line at {_series()[3]:.1f} is the limit for chance, and only two bars are above it.",
)  # fmt: skip
def draw_correlations_2(ax, p):
    _, _, values, bound = _series()
    _plot(ax)
    colors = [p.node_removed, p.categorical[1], *[p.node_removed] * 6]
    ax.bar(range(8), values, color=colors, width=0.7)
    ax.axhline(bound, color=p.ink, lw=1, ls="--")
    ax.text(7.4, bound + 0.08, "limit", ha="right", fontsize=8.5, color=p.ink)
    ax.text(0, values[0] + 0.07, "all", ha="center", fontsize=8.5, color=p.ink)
    ax.text(1, values[1] + 0.07, "groups", ha="left", fontsize=8.5, color=p.ink)
    ax.set_ylim(0, 3.3)
    ax.set_xticks([])
    ax.set_xlabel("patterns, by strength", labelpad=3)


@_step(
    "correlations", 3, "Keep what is in between",
    "Two groups are left: blue for a positive weight, orange for a negative one. No edges are "
    "gone yet, so a filter has to follow.",
    "The same table without noise and without what all have in common. The weights are "
    "positive within the first four and the last four series, and negative between them.",
)  # fmt: skip
def draw_correlations_3(ax, p):
    _matrix(ax, p, _series()[1])


# -- time -------------------------------------------------------------------------------------------------
SEEN = {("a", "b"): (2, 3, 4, 5, 6), ("c", "d"): (1, 3, 5, 8, 10)}


@functools.cache
def _seen():
    steps = {}
    for t in range(1, 11):
        steps[t] = nx.Graph()
        steps[t].add_nodes_from("abcd")
        steps[t].add_edges_from(e for e, seen in SEEN.items() if t in seen)
    share = nb.observation_fraction(steps)
    assert {s for *_, s in share.edges(data="obs_fraction")} == {0.5}
    H = nb.persistence(steps)
    runs = {e: H.edges[e]["max_run"] for e in SEEN}
    assert runs == {("a", "b"): 5, ("c", "d"): 1}
    return runs, {e: H.edges[e]["persistence"] for e in SEEN}


def _timeline(ax, p, color, notes=None, gone=()):
    _canvas(ax, (0, 10.6), (-0.4, 4.4))
    ax.set_aspect("auto")
    for y, (edge, seen) in zip((2.7, 0.5), SEEN.items(), strict=True):
        note = f", {notes[edge]}" if notes else ""
        ax.text(0.1, y + 1.05, "–".join(edge) + note, fontsize=8.5, color=p.ink)
        for t in range(1, 11):
            on, out = t in seen, edge in gone
            ax.add_patch(
                Rectangle(
                    (t - 0.85, y), 0.84, 0.78, fc=color(edge) if on and not out else "none",
                    ec=p.node_removed if out or not on else color(edge), lw=0.9,
                    ls=GONE if out and on else "-", hatch="////" if out and on else None,
                )
            )  # fmt: skip
    ax.text(0.1, -0.3, "step 1", fontsize=8.5, color=p.muted)
    ax.text(10, -0.3, "10", fontsize=8.5, color=p.muted, ha="right")


@_step(
    "time", 1, "When is an edge there?",
    "Both edges are there in five of ten steps. How often does not tell them apart.",
    "Two rows of ten steps. a–b is there in steps 2 to 6, and c–d in steps 1, 3, 5, 8 and 10.",
)  # fmt: skip
def draw_time_1(ax, p):
    _seen()
    _timeline(ax, p, lambda e: p.categorical[1])


@_step(
    "time", 2, "How long does it last?",
    "a–b lasts five steps in a row, and c–d is gone again after each.",
    "The longest run of a–b is five steps, and that of c–d one step.",
)  # fmt: skip
def draw_time_2(ax, p):
    runs = {e: f"longest run {n}" for e, n in _seen()[0].items()}
    _timeline(ax, p, lambda e: p.categorical[1], runs)


@_step(
    "time", 3, "Keep the lasting edges",
    lambda: f"a–b has a persistence of {_seen()[1]['a', 'b']:g}, and c–d of "
    f"{_seen()[1]['c', 'd']:g}. Where to cut is up to you.",
    "The edge a–b stays, and c–d goes.",
)  # fmt: skip
def draw_time_3(ax, p):
    scores = {e: f"persistence {x:g}" for e, x in _seen()[1].items()}
    _timeline(ax, p, lambda e: p.kept, scores, [("c", "d")])


# -- one network, several methods ---------------------------------------------------------------------------
SAME = [
    ("a", "b", 8), ("a", "c", 5), ("b", "c", 4), ("b", "d", 2), ("c", "d", 6),
    ("a", "d", 1), ("d", "e", 3), ("e", "f", 7), ("e", "g", 2), ("f", "g", 5),
    ("f", "h", 1), ("g", "h", 9), ("e", "h", 1), ("h", "i", 1),
]  # fmt: skip
SAME_AT = {
    "a": (-1.2, 0.8), "b": (-1.2, -0.8), "c": (-0.35, -0.55), "d": (-0.35, 0.45),
    "e": (0.35, 0.45), "f": (0.35, -0.55), "g": (1.2, -0.8), "h": (1.2, 0.4),
    "i": (0.75, 0.95),
}  # fmt: skip


@functools.cache
def _same(method):
    G = nx.Graph()
    G.add_weighted_edges_from(SAME)
    H = getattr(nb, method)(G)
    key = {
        "disparity_filter": "disparity_pvalue",
        "metric_backbone": "metric_keep",
        "maximum_spanning_tree_backbone": "mst_keep",
        "strongest_n_ties": "strongest_n_ties_keep",
        "jaccard_backbone": "jaccard",
    }[method]
    scores = _scores(H, key)
    if key == "disparity_pvalue":
        return {e for e, x in scores.items() if x < 0.25}
    return {e for e, x in scores.items() if (x >= 0.4 if key == "jaccard" else x)}


def _same_drawing(ax, p, kept=None):
    _canvas(ax, (-1.35, 1.35), (-1.1, 1.13))
    crossing = map(frozenset, ("ac", "bd", "eg", "fh"))
    at = dict.fromkeys(crossing, 0.3)
    for u, v, w in SAME:
        pair = _pair(u, v)
        _edge(
            ax, SAME_AT[u], SAME_AT[v], p.muted if kept is None else p.kept, p,
            _width(w * 0.8), w if kept is None else None, at=at.get(pair, 0.5),
            gone=kept is not None and pair not in kept,
        )  # fmt: skip
    for n, xy in SAME_AT.items():
        _node(ax, xy, n, p)


def _same_edges(method):
    return f"{len(_same(method))} of 14 edges stay: {_names(_same(method))}."


@_step(
    "compare", 1, "The network",
    "Nine nodes and 14 edges with their weights.",
    "Nine nodes with these edges and weights: "
    + ", ".join(f"{u}–{v} {w}" for u, v, w in SAME) + ".",
)  # fmt: skip
def draw_compare_1(ax, p):
    _same_drawing(ax, p)


_COMPARED = {
    "disparity_filter": (
        "Disparity filter",
        "Edges with a large share of a node's weight. The cutoff is 0.25, because the "
        "network is tiny.",
    ),
    "metric_backbone": (
        "Metric backbone",
        "Edges without a shorter way around. All distances stay the same.",
    ),
    "maximum_spanning_tree_backbone": (
        "Maximum spanning tree",
        "The strongest edges without a loop. All nodes stay connected.",
    ),
    "strongest_n_ties": (
        "Strongest edges per node",
        "The strongest edge of each node.",
    ),
    "jaccard_backbone": (
        "Jaccard score",
        "Edges whose ends share many neighbors. Weights do not count.",
    ),
}


def _register_compared(number, method, title, text):
    @_step(
        "compare", number, f":func:`{title} <nx_backbone.{method}>`", text,
        lambda: f"The same network after {method}. {_same_edges(method)}",
    )  # fmt: skip
    @functools.wraps(_same_drawing, assigned=())
    def draw(ax, p):
        _same_drawing(ax, p, _same(method))

    return draw


for _number, (_method, _texts) in enumerate(_COMPARED.items(), 2):
    _register_compared(_number, _method, *_texts)


# -- merging neighbors -----------------------------------------------------------------
CHAIN = [
    ("a", "b", 6), ("c", "d", 5), ("e", "f", 4), ("a", "c", 2), ("b", "d", 1),
    ("d", "e", 3), ("d", "f", 1),
]  # fmt: skip
CHAIN_AT = {
    "a": (-1.05, 0.7), "b": (-1.05, -0.7), "c": (-0.05, 0.7), "d": (-0.05, -0.7),
    "e": (1.0, -0.7), "f": (1.0, 0.7),
}  # fmt: skip


@functools.cache
def _chain():
    G = nx.Graph()
    G.add_nodes_from("abcdef")
    G.add_weighted_edges_from(CHAIN)
    H = nb.matching_coarsening(G, 3)
    assert ["".join(m) for _, m in H.nodes(data="members")] == ["ab", "cd", "ef"]
    assert sorted(w for *_, w in H.edges(data="weight")) == [3, 4]
    assert [d for _, d in H.nodes(data="internal_weight")] == [6, 5, 4]
    return H


def _merged(ax, xy, members, p, r=0.24):
    _node(ax, xy, "".join(members), p, r=r, fill=p.surface)


@_step(
    "neighbors_merge", 1, "Rank the pairs",
    "Every edge is a pair of nodes that could merge. The heaviest is a–b with 6, then c–d "
    "and e–f.",
    "Six nodes. The edges a–b, c–d and e–f weigh 6, 5 and 4, and the other four 1 to 3.",
)  # fmt: skip
def draw_neighbors_merge_1(ax, p):
    _canvas(ax)
    for u, v, w in CHAIN:
        color = p.categorical[1] if w > 3 else p.removed
        at = 0.32 if (u, v) == ("d", "f") else 0.5
        _edge(ax, CHAIN_AT[u], CHAIN_AT[v], color, p, _width(w), w, at=at)
    for n, xy in CHAIN_AT.items():
        _node(ax, xy, n, p)


@_step(
    "neighbors_merge", 2, "Merge the heaviest first",
    "Each node merges at most once in a round. Three pairs merge, and three nodes are left.",
    "The same six nodes. An outline goes around a and b, around c and d, and around e and f.",
)  # fmt: skip
def draw_neighbors_merge_2(ax, p):
    _canvas(ax)
    for u, v, w in CHAIN:
        color = p.categorical[1] if w > 3 else p.removed
        _edge(ax, CHAIN_AT[u], CHAIN_AT[v], color, p, _width(w))
    for _, (u, v) in _chain().nodes(data="members"):
        _outline(ax, [CHAIN_AT[u], CHAIN_AT[v]], p)
    for n, xy in CHAIN_AT.items():
        _node(ax, xy, n, p)


@_step(
    "neighbors_merge", 3, "Add up the weights",
    "a–c and b–d become one edge with 2 + 1 = 3. The weight inside a group is kept as a "
    "number of the new node.",
    "Three nodes, ab, cd and ef, in a row. The edge from ab to cd weighs 3, and the edge "
    "from cd to ef weighs 4.",
)  # fmt: skip
def draw_neighbors_merge_3(ax, p):
    _canvas(ax)
    H = _chain()
    at = {g: (x, 0) for g, x in zip(H, (-1.0, 0.0, 1.0), strict=True)}
    for u, v, w in H.edges(data="weight"):
        _edge(ax, at[u], at[v], p.kept, p, _width(w), w)
    for g, members in H.nodes(data="members"):
        _merged(ax, at[g], members, p)


def _outline(ax, points, p, pad=0.24):
    """A rounded box around *points*."""
    xs, ys = zip(*points, strict=True)
    ax.add_patch(
        FancyBboxPatch(
            (min(xs), min(ys)), max(xs) - min(xs), max(ys) - min(ys),
            boxstyle=f"round,pad={pad}", fc="none", ec=p.kept, lw=1.6, zorder=3,
        )
    )  # fmt: skip


# -- the same neighbors ----------------------------------------------------------------
TWINS = ["ac", "ad", "bc", "bd", "ce", "de", "ef"]
TWINS_AT = {
    "a": (-1.1, 0.6), "b": (-1.1, -0.6), "c": (-0.3, 0.6), "d": (-0.3, -0.6), "e": (0.45, 0),
    "f": (1.12, 0),
}  # fmt: skip


@functools.cache
def _twins():
    G = nx.Graph()
    G.add_nodes_from("abcdef")
    G.add_edges_from(TWINS)
    H = nb.coarsen_graph(G, nb.structural_equivalence(G, weight=None), weight=None)
    assert ["".join(m) for _, m in H.nodes(data="members")] == ["ab", "cd", "e", "f"]
    assert nb.coarsening_quality(G, H, weight=None)["r_squared"] == 1
    return G, H


@_step(
    "similar", 1, "Look at the neighbors",
    "a and b have no edge to each other, but the same neighbors, c and d.",
    "Six nodes. a and b, on the left, both have edges to c and d. c and d both have an edge "
    "to e, and e has one to f, on the right.",
)  # fmt: skip
def draw_similar_1(ax, p):
    _canvas(ax)
    for u, v in TWINS:
        color = p.categorical[1] if u in "ab" else p.removed
        _edge(ax, TWINS_AT[u], TWINS_AT[v], color, p)
    for n, xy in TWINS_AT.items():
        _node(ax, xy, n, p)


@_step(
    "similar", 2, "Compare the rows",
    "In the table of all edges, a and b have equal rows, and so do c and d.",
    "A table with a row and a column for each node, and a filled cell for each edge. The rows "
    "of a and b are the same, and so are those of c and d.",
)  # fmt: skip
def draw_similar_2(ax, p):
    G, _ = _twins()
    _canvas(ax, (-1.2, 6.2), (-6.2, 0.9))
    for i, u in enumerate(G):
        ax.text(-0.45, -i - 0.5, u, ha="center", va="center", fontsize=8.5, color=p.ink)
        ax.text(i + 0.5, 0.4, u, ha="center", va="center", fontsize=8.5, color=p.ink)
        for j, v in enumerate(G):
            color = p.surface
            if G.has_edge(u, v):
                color = p.node_removed if u in "ef" else p.categorical[1]
            ax.add_patch(Rectangle((j, -i - 1), 1, 1, fc=color, ec=p.removed, lw=0.8))
    for top, rows in ((0, 2), (2, 2)):
        ax.add_patch(
            Rectangle((0, -top - rows), 6, rows, fc="none", ec=p.kept, lw=1.8, zorder=3)
        )


@_step(
    "similar", 3, "Merge equal nodes",
    "Nothing is lost: every member of ab has an edge to every member of cd.",
    "Four nodes in a row, ab, cd, e and f, each with an edge to the next.",
)  # fmt: skip
def draw_similar_3(ax, p):
    _canvas(ax)
    H = _twins()[1]
    at = {g: (x, 0) for g, x in zip(H, (-1.0, -0.1, 0.62, 1.15), strict=True)}
    for u, v, n in H.edges(data="n_edges"):
        _edge(ax, at[u], at[v], p.kept, p, _width(n), n)
    for g, members in H.nodes(data="members"):
        _merged(ax, at[g], members, p, r=0.24 if len(members) > 1 else 0.13)


# -- the same place in the pattern -------------------------------------------------------
STORES = ["AB", "AC", "AD", "BE", "BF", "CG", "DH", "DI"]
STORES_AT = {
    "A": (0, 0.9), "B": (-0.85, 0.05), "C": (0, 0.05), "D": (0.85, 0.05),
    "E": (-1.12, -0.8), "F": (-0.58, -0.8), "G": (0, -0.8), "H": (0.58, -0.8),
    "I": (1.12, -0.8),
}  # fmt: skip


@functools.cache
def _stores():
    G = nx.Graph(STORES)
    H = nb.coarsen_graph(G, nb.automorphic_equivalence(G, weight=None), weight=None)
    assert ["".join(m) for _, m in H.nodes(data="members")] == [
        "A", "BD", "C", "EFHI", "G",
    ]  # fmt: skip
    return H


def _draw_stores(ax, p, hot=""):
    for u, v in STORES:
        color = p.categorical[1] if {u, v} & set(hot) else p.removed
        _edge(ax, STORES_AT[u], STORES_AT[v], color, p)
    for n, xy in STORES_AT.items():
        _node(ax, xy, n, p)


@_step(
    "position", 1, "Different neighbors",
    "A has three managers. B and D both have two workers, but not the same ones.",
    "A tree. A is at the top. Below it are B, C and D. B has the workers E and F, C has G, "
    "and D has H and I.",
)  # fmt: skip
def draw_position_1(ax, p):
    _canvas(ax)
    _draw_stores(ax, p, "BD")


@_step(
    "position", 2, "Swap them",
    "If B changes places with D, and their workers too, the network looks the same. With C it "
    "does not.",
    "The same tree, with a double arrow between B with its two workers and D with its two.",
)  # fmt: skip
def draw_position_2(ax, p):
    _canvas(ax)
    _draw_stores(ax, p)
    for branch in ("BEF", "DHI"):
        _outline(ax, [STORES_AT[n] for n in branch], p, pad=0.17)
    for a, b in ((STORES_AT["B"], STORES_AT["D"]), (STORES_AT["D"], STORES_AT["B"])):
        bend = -0.55 if a[0] < b[0] else 0.55
        _arrow(ax, a, b, p.categorical[1], bend=bend, shrink=11)


@_step(
    "position", 3, "Merge the same places",
    "Five places are left for nine people. C is a place of its own, because it has only one "
    "worker.",
    "Five nodes. A is at the top, with edges to BD and C. BD has an edge to EFHI, and C to G.",
)  # fmt: skip
def draw_position_3(ax, p):
    _canvas(ax)
    H = _stores()
    places = [(0, 0.88), (-0.6, 0.08), (0.6, 0.08), (-0.6, -0.72), (0.6, -0.72)]
    at = dict(zip(H, places, strict=True))
    for u, v, n in H.edges(data="n_edges"):
        _edge(ax, at[u], at[v], p.kept, p, _width(n))
    for g, members in H.nodes(data="members"):
        r = {1: 0.13, 2: 0.2, 4: 0.3}[len(members)]
        _merged(ax, at[g], members, p, r=r)


# -- removing nodes, keeping the paths -----------------------------------------------------
HUB = [("a", "x", 2), ("b", "x", 2), ("c", "x", 2), ("a", "b", 1)]
HUB_AT = {"x": (0, 0), "a": (-0.95, 0.7), "b": (0.95, 0.7), "c": (0, -0.9)}


@functools.cache
def _hub():
    G = nx.Graph()
    G.add_nodes_from("abcx")
    G.add_weighted_edges_from(HUB)
    H = nb.kron_reduction(G, ["a", "b", "c"])
    for u, v in H.edges:
        before, after = (
            nx.resistance_distance(X, u, v, weight="weight", invert_weight=False)
            for X in (G, H)
        )
        assert math.isclose(before, after)
    assert math.isclose(H.edges["a", "b"]["weight"], 1 + 2 / 3)
    return H


@_step(
    "removal", 1, "Choose the nodes to keep",
    "You want a, b and c. x is only a node in between.",
    "Four nodes. x is in the middle, with an edge of weight 2 to each of a, b and c. a and b "
    "also have an edge of weight 1.",
)  # fmt: skip
def draw_removal_1(ax, p):
    _canvas(ax)
    for u, v, w in HUB:
        _edge(ax, HUB_AT[u], HUB_AT[v], p.removed, p, _width(w * 1.5), w)
    for n, xy in HUB_AT.items():
        _node(ax, xy, n, p, gone=n == "x")


@_step(
    "removal", 2, "Find the paths through the others",
    "x connects a with b, a with c, and b with c. Without x, these paths are gone.",
    "The same four nodes. The three edges of x are highlighted. Any two of them make a path.",
)  # fmt: skip
def draw_removal_2(ax, p):
    _canvas(ax)
    _edge(ax, HUB_AT["a"], HUB_AT["b"], p.removed, p)
    for u, v, _ in HUB[:3]:
        _edge(ax, HUB_AT[u], HUB_AT[v], p.categorical[1], p, 2.4)
    for n, xy in HUB_AT.items():
        _node(ax, xy, n, p, gone=n == "x")


@_step(
    "removal", 3, "Turn the paths into edges",
    lambda: "a–b had 1, and gets 0.67 for the path through x. The resistance between the "
    "nodes is the same as before.",
    lambda: "Three nodes, a, b and c, in a triangle. "
    f"a–b weighs {_hub().edges['a', 'b']['weight']:.2f}, and the other two edges "
    f"{_hub().edges['a', 'c']['weight']:.2f}.",
)  # fmt: skip
def draw_removal_3(ax, p):
    _canvas(ax)
    for u, v, w in _hub().edges(data="weight"):
        _edge(ax, HUB_AT[u], HUB_AT[v], p.kept, p, _width(w * 1.5), f"{w:.2f}")
    for n in "abc":
        _node(ax, HUB_AT[n], n, p)
