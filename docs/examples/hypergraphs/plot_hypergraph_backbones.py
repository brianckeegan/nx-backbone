"""
Hypergraph backbones: keeping the groups that matter
====================================================

Three people write one paper together.  Three other people write three papers, each by a
different two of them.  Draw both as networks of coauthors, and you get the same triangle
twice, although the first three have all worked together and the others only in pairs.

Many social and biological records are lists of *groups* like these: who attended which
meeting, which authors wrote which paper, which proteins form which complex.  The usual
first step turns every group into all of its pairs and analyzes the resulting graph.  This
tutorial is about the cases where that step loses the information you need, and about the
backbone methods that work on the groups directly.

Most sections use one small, real dataset: the 18 women and 14
social events of Davis, Gardner & Gardner's *Deep South* (1941), bundled with
NetworkX as ``nx.davis_southern_women_graph()``. In this tutorial you

1. compare a group view and a pairwise view of the same events;
2. extract the minimum description length (MDL) backbone of Kirkley, Felippe,
   Malizia & Battiston (2026) and look at the trade-off it optimizes;
3. run its local variant and see how its three aggregation rules differ;
4. switch to a synthetic meeting log to test which groups recur more often
   than chance, with the statistically validated hypergraphs and cores of
   Musciotto, Battiston & Mantegna (2021);
5. use the structural helpers (maximal hyperedges, order filtering,
   s-components);
6. shrink a large hypergraph so that its cuts stay the same; and
7. move hypergraphs in and out of the library with the HIF interchange format.

Every number on this page is computed when the documentation is built. The
plotting code is left out of the page and of the downloads to keep the analysis
readable; it is in the `repository
<https://github.com/brianckeegan/nx-backbone/tree/main/docs/examples>`__. For a
shorter, code-first reference to the same functions, see
:doc:`/tutorials/hypergraph_backbone`.

.. admonition:: In short

   - **Which groups describe the others?** Use the :ref:`MDL backbone <hg-mdl>`. If
     you need the important groups of each person more than a short description, use
     its :ref:`local variant <hg-local>`.
   - **Which groups meet more often than chance?** Use the :ref:`statistically
     validated hypergraph <hg-validated>`, or the validated cores if a group always
     meets with others present. The first needs groups that repeat; in the Davis
     data it finds nothing.
   - **Do you need a smaller hypergraph with the same cuts?** Use
     :func:`~nx_backbone.hypergraph_resistance_sparsifier`. Do not read what it keeps
     as important: it is :ref:`a random draw <hg-cuts>`.
   - **Is your question about pairs?** Then use a backbone of the :doc:`projection
     </tutorials/bipartite_backbone>`. Do not project if you need the groups: the
     projection :ref:`cannot tell a trio from three pairs <hg-pairs>`.
   - For other data, see :doc:`/user_guide/choosing_method`.
"""

# sphinx_gallery_thumbnail_path = "_static/example_figures/hypergraphs/thumbnail.png"

import io
import itertools
import json
import math
import random

import matplotlib.pyplot as plt
import networkx as nx
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

import nx_backbone as nb

# sphinx_gallery_start_ignore
# isort: split
from _figures import style
from _figures.tutorial import TutorialFigures

# Figure plumbing, hidden on the rendered page and in the downloads.
#
# Each figure is drawn twice with the shared docs style (docs/_figures/style.py),
# once per theme, and shown as an HTML pair whose ``only-light``/``only-dark``
# classes let the docs theme display the variant that matches the reader's
# theme.
#
# The figures go through the docs' tutorial figure helper
# (docs/_figures/tutorial.py): in the docs build the files are linked from
# docs/_static/example_figures/hypergraphs/; run anywhere else (as a script),
# they are embedded in the output.  Every
# figure here is light enough to stay SVG: the drawings have at most a few
# hundred marks, and PNG would be larger.
figures = TutorialFigures("hypergraphs")


_SQUARE = 64.0  # marker area (pt^2) of a hyperedge (event) square


def _event_color(mode):
    """Events (hyperedges) wear categorical slot 2; people wear the node blue."""
    return style.categorical(2, mode)[1]


def _scatter(ax, xy, **kwargs):
    xy = list(xy)
    if xy:
        ax.scatter([x for x, _ in xy], [y for _, y in xy], **kwargs)


def _legend_marker(label, marker, face, edge=None, size=7.0, width=0.0):
    return Line2D(
        [],
        [],
        linestyle="",
        marker=marker,
        markersize=size,
        markerfacecolor=face,
        markeredgecolor=edge if edge is not None else face,
        markeredgewidth=width,
        label=label,
    )


def _legend_line(label, color, width=style.KEPT_WIDTH):
    return Line2D([], [], color=color, lw=width, label=label)


def _first_name(woman):
    return woman.split()[0]


# sphinx_gallery_end_ignore

# %%
# The data: women and the events they attended
# --------------------------------------------
#
# An edge of a graph joins two nodes. A **hyperedge** joins any number of them, and a
# **hypergraph** is a set of nodes together with a set of hyperedges. The size of a
# hyperedge is its **order**, so an ordinary graph is a hypergraph whose hyperedges
# all have order two. NetworkX has no hypergraph class. ``nx_backbone`` represents a
# hypergraph as a list of hyperedges, each an iterable of node labels.
#
# In the Davis data each event is a hyperedge (the guest list) over the women.
# NetworkX ships the data as a bipartite graph, so the guest lists are the
# neighborhoods of the event nodes.

davis = nx.davis_southern_women_graph()
women = davis.graph["top"]
events = davis.graph["bottom"]
guest_lists = {event: frozenset(davis[event]) for event in events}
hyperedges = list(guest_lists.values())

# Two events can have identical guest lists.  The backbone functions merge
# such duplicates, so keep track of which events share one.
events_of = {}
for event, guests in guest_lists.items():
    events_of.setdefault(guests, []).append(event)
distinct = list(events_of)
label = {guests: "/".join(names) for guests, names in events_of.items()}

sizes = sorted(len(guests) for guests in hyperedges)
print(f"{len(women)} women, {len(events)} events, {len(distinct)} distinct guest lists")
print(f"event sizes (orders): {sizes}")
for guests, names in events_of.items():
    if len(names) > 1:
        print(f"{' and '.join(names)} had the same {len(guests)} guests")

# %%
# .. _hg-pairs:
#
# 1. Groups versus pairs
# ----------------------
#
# The **pairwise projection** (or clique expansion) of a hypergraph links two
# nodes whenever they share at least one hyperedge. It is what you get when
# you analyze co-attendance as a graph of women. The projection is not
# reversible. A meeting of three people and three separate meetings of two
# produce the same triangle:

one_meeting = [("A", "B", "C")]
three_meetings = [("A", "B"), ("B", "C"), ("A", "C")]


def projection(hyperedges):
    """The pairwise projection: one edge per pair of nodes sharing a hyperedge."""
    graph = nx.Graph()
    for members in hyperedges:
        graph.add_nodes_from(members)
        graph.add_edges_from(itertools.combinations(sorted(members), 2))
    return graph


same = nx.utils.edges_equal(
    projection(one_meeting).edges(), projection(three_meetings).edges()
)
print(f"Both hypergraphs project to the same triangle: {same}")

# %%
# The **incidence graph** keeps the difference. It is a bipartite graph with
# one node per person, one node per hyperedge, and an edge for every
# membership; :func:`~nx_backbone.hypergraph_to_bipartite` builds it.

incidence_one, people = nb.hypergraph_to_bipartite(one_meeting)
incidence_three, _ = nb.hypergraph_to_bipartite(three_meetings)
for name, graph in [
    ("one meeting", incidence_one),
    ("three meetings", incidence_three),
]:
    print(
        f"{name}: {graph.number_of_nodes()} nodes "
        f"({len(people)} people), {graph.number_of_edges()} memberships"
    )

# sphinx_gallery_start_ignore
assert same
assert max(len(names) for names in events_of.values()) <= 2


def _draw_groups_vs_pairs(mode):
    p = style.palette(mode)
    corners = {"A": (0.0, 1.0), "B": (-0.87, -0.5), "C": (0.87, -0.5)}
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.7))
    panels = [
        (axes[0], incidence_one, "One meeting of three"),
        (axes[1], incidence_three, "Three meetings of two"),
    ]
    for ax, graph, title in panels:
        pos = dict(corners)
        for node, data in graph.nodes(data=True):
            if data["bipartite"] == 1:
                members = data["members"]
                x = sum(corners[m][0] for m in members) / len(members)
                y = sum(corners[m][1] for m in members) / len(members)
                push = 1.0 if len(members) == 3 else 1.75
                pos[node] = (x * push, y * push)
        for u, v in graph.edges():
            (x0, y0), (x1, y1) = pos[u], pos[v]
            ax.plot([x0, x1], [y0, y1], color=p.kept, lw=style.KEPT_WIDTH, zorder=1)
        groups = [n for n, d in graph.nodes(data=True) if d["bipartite"] == 1]
        _scatter(
            ax,
            (pos[g] for g in groups),
            marker="s",
            s=_SQUARE * 1.6,
            c=_event_color(mode),
            edgecolors=p.surface,
            linewidths=style.RING_WIDTH,
            zorder=3,
        )
        ax.set_title(title)
    axes[2].set_title("Projection of either")
    for u, v in projection(one_meeting).edges():
        (x0, y0), (x1, y1) = corners[u], corners[v]
        axes[2].plot([x0, x1], [y0, y1], color=p.kept, lw=style.KEPT_WIDTH, zorder=1)
    for ax in axes:
        _scatter(
            ax,
            corners.values(),
            s=style.NODE_SIZE * 2.5,
            c=p.node,
            edgecolors=p.surface,
            linewidths=style.RING_WIDTH,
            zorder=4,
        )
        for name, (x, y) in corners.items():
            ax.annotate(
                name,
                (x, y),
                xytext=(0, 9) if y > 0 else (0, -15),
                textcoords="offset points",
                ha="center",
                fontsize=9,
                color=p.ink,
            )
        ax.set_xlim(-1.75, 1.75)
        ax.set_ylim(-1.35, 1.45)
        ax.set_aspect("equal")
        ax.set_axis_off()
    fig.legend(
        handles=[
            _legend_marker("Person", "o", p.node, p.surface, 8, style.RING_WIDTH),
            _legend_marker(
                "Meeting (hyperedge)",
                "s",
                _event_color(mode),
                p.surface,
                8,
                style.RING_WIDTH,
            ),
            _legend_line("Membership, or a pair in the projection", p.kept),
        ],
        loc="lower center",
        ncols=3,
        bbox_to_anchor=(0.5, -0.04),
    )
    return fig


figures.show(
    _draw_groups_vs_pairs,
    "groups-vs-pairs",
    alt="Three panels. Left: three people, A, B and C, joined to one square "
    "meeting node. Middle: the same three people joined in pairs to three "
    "square meeting nodes. Right: a triangle linking A, B and C, the pairwise "
    "projection of both.",
    caption="Figure 1. Two different hypergraphs, drawn as incidence graphs "
    "(people are circles, meetings are squares), have the same pairwise "
    "projection. The projection cannot tell a three-person meeting from three "
    "two-person meetings.",
)
# sphinx_gallery_end_ignore

# %%
# Real data lose the same information. In the Davis data most pairs of women
# attended at least one event together, so the projection is close to a
# complete graph, and every pair of co-attendees looks alike whether they met
# at a small gathering or among a dozen other guests.

women_projection = projection(hyperedges)
print(
    f"incidence graph: {davis.number_of_nodes()} nodes, "
    f"{davis.number_of_edges()} memberships"
)
print(
    f"projection: {women_projection.number_of_nodes()} women, "
    f"{women_projection.number_of_edges()} pairs, "
    f"density {nx.density(women_projection):.2f}"
)

# sphinx_gallery_start_ignore
assert nx.density(women_projection) > 0.5
davis_pos = style.layout(davis, "davis_southern_women")


def _draw_event_squares(ax, mode, kept=None, labels=True):
    """Event squares (and labels) over a Davis drawing; *kept* marks a backbone."""
    p = style.palette(mode)
    kept = set(events) if kept is None else set(kept)
    _scatter(
        ax,
        (davis_pos[e] for e in events if e in kept),
        marker="s",
        s=_SQUARE,
        c=_event_color(mode),
        edgecolors=p.surface,
        linewidths=style.RING_WIDTH,
        zorder=5,
    )
    _scatter(
        ax,
        (davis_pos[e] for e in events if e not in kept),
        marker="s",
        s=_SQUARE,
        c=p.surface,
        edgecolors=p.node_removed,
        linewidths=1.2,
        zorder=5,
    )
    if labels:
        for e, (x, y) in _event_label_positions().items():
            ax.text(
                x,
                y,
                e,
                ha="center",
                va="center",
                fontsize=7,
                color=p.ink if e in kept else p.muted,
                zorder=6,
            )


def _event_label_positions(gap=0.1):
    """A label spot next to each event square that clears the other labels.

    Labels point away from the center of the drawing; when that spot is too
    close to a label or square already placed, the opposite and the two
    perpendicular directions are tried in turn.
    """
    cx = sum(x for x, _ in davis_pos.values()) / len(davis_pos)
    cy = sum(y for _, y in davis_pos.values()) / len(davis_pos)
    placed = {}
    squares = {e: (float(davis_pos[e][0]), float(davis_pos[e][1])) for e in events}
    for e in events:
        x, y = squares[e]
        dx, dy = x - cx, y - cy
        norm = math.hypot(dx, dy) or 1.0
        dx, dy = dx / norm, dy / norm
        options = [(dx, dy), (-dx, -dy), (-dy, dx), (dy, -dx)]
        spots = [(x + gap * u, y + gap * v) for u, v in options]

        def clearance(spot, e=e):
            others = [*placed.values(), *(s for f, s in squares.items() if f != e)]
            return min(math.dist(spot, other) for other in others)

        fits = [s for s in spots if clearance(s) >= 1.2 * gap]
        placed[e] = fits[0] if fits else max(spots, key=clearance)
    return placed


def _draw_davis_views(mode):
    p = style.palette(mode)
    fig, (left, right) = plt.subplots(1, 2, figsize=(7.2, 3.8))
    style.draw_backbone(
        left, davis, davis, davis_pos, mode=mode, legend=False, kept_width=0.8
    )
    _draw_event_squares(left, mode)
    left.set_title(f"Incidence graph: {len(events)} events")
    women_pos = {w: davis_pos[w] for w in women}
    style.draw_backbone(
        right,
        women_projection,
        women_projection,
        women_pos,
        mode=mode,
        legend=False,
        kept_width=0.5,
    )
    for ax in (left, right):  # fixed limits need a box that adjusts
        ax.set_aspect("equal", adjustable="box")
    right.set_xlim(left.get_xlim())
    right.set_ylim(left.get_ylim())
    right.set_title(f"Projection: {women_projection.number_of_edges()} pairs")
    fig.legend(
        handles=[
            _legend_marker("Woman", "o", p.node, p.surface, 7, style.RING_WIDTH),
            _legend_marker(
                "Event (hyperedge)",
                "s",
                _event_color(mode),
                p.surface,
                7,
                style.RING_WIDTH,
            ),
            _legend_line("Attended (left), attended together (right)", p.kept),
        ],
        loc="lower center",
        ncols=3,
        bbox_to_anchor=(0.5, -0.03),
    )
    return fig


figures.show(
    _draw_davis_views,
    "davis-views",
    alt=f"Two network drawings with the same positions for the women. Left: the "
    f"incidence graph, {len(women)} women (circles) linked to the "
    f"{len(events)} events (labeled squares) they attended. Right: the pairwise "
    f"projection, a dense web of {women_projection.number_of_edges()} lines "
    f"between the women.",
    caption=f"Figure 2. The Davis data as a hypergraph (left) and as its pairwise "
    f"projection (right, density {nx.density(women_projection):.2f}). Women "
    f"keep their positions across the panels.",
)
# sphinx_gallery_end_ignore

# %%
# Pairwise backbones of the projection, such as the bipartite projection
# methods in :doc:`/tutorials/bipartite_backbone`, answer "which *pairs* are
# connected more than expected?". The methods below select *groups* instead.
# Their output is a **sub-hypergraph**, a subset of the original hyperedges.
#
# .. _hg-mdl:
#
# 2. The MDL backbone
# -------------------
#
# Suppose you have to read all the guest lists to someone over the phone. After a
# while you would stop reading every name. "The next one is the big party without
# Olivia" is shorter, and says as much. This works because the lists are redundant:
# some small events are almost subsets of bigger ones.
#
# The MDL backbone of Kirkley, Felippe, Malizia & Battiston (2026) turns this into a
# method. It sends the hypergraph to someone in as few bits as possible. You choose a
# **backbone** of **parent** hyperedges, which you send in full. Every other
# hyperedge, a **child**, is sent as an edit of one parent it overlaps: how many nodes
# they share, which ones, and which outside nodes complete the child. A child that
# nearly matches its parent is cheap to send. The parents that make everything else
# cheap are the backbone.
#
# The **description length** :math:`L(G, B)` is the total number of bits
# needed for hypergraph :math:`G` given backbone :math:`B`. It has two parts
# that pull against each other:
#
# - the bits for the parents, which grow with every hyperedge kept, and
# - the bits for the children given their parents, which grow as the backbone
#   shrinks and children must be sent from poorer matches.
#
# The MDL backbone is the :math:`B` with the smallest total. The method has no
# parameters to tune on an unweighted hypergraph: the trade-off is decided by
# the bit counts alone.

result = nb.mdl_hypergraph_backbone(hyperedges)
print(f"kept {len(result.backbone)} of {result.n_input_hyperedges} distinct events")
for parent in result.backbone:
    children = result.assignment.get(parent, [])
    sent_from = ", ".join(label[c] for c in children) or "no children"
    print(f"  {label[parent]:>8} ({len(parent)} guests) encodes: {sent_from}")

# %%
# The description length can be written out. If something is one of :math:`M` equally
# likely possibilities, it takes :math:`\log_2 M` bits to say which. With :math:`N`
# nodes and :math:`\ell` distinct orders, a parent :math:`p` costs :math:`\log_2 \ell
# + \log_2 \binom{N}{|p|}` bits (its size, then which nodes), and a child :math:`c`
# sent from parent :math:`p`, sharing :math:`o = |c \cap p|` nodes, costs
#
# .. math::
#
#    \log_2 \ell + \log_2 \min(|c|, |p|) + \log_2 \binom{|p|}{o}
#    + \log_2 \binom{N - |p|}{|c| - o}
#
# bits: its size, the size of the overlap, which parent nodes are shared, and which
# outside nodes complete it. Each child goes to the overlapping parent that sends it
# most cheaply.
#
# Take event E1, with 3 guests. The events have 8 different sizes, so its size takes 3
# bits. There are 816 ways to choose 3 of 18 women, so the names take :math:`\log_2
# 816 = 9.7` bits, and E1 as a parent costs 12.7 bits. All three guests also attended
# E3, which has 6 guests. As a child of E3, E1 costs 3 bits for its size,
# :math:`\log_2 3 = 1.6` for the overlap and :math:`\log_2 20 = 4.3` for which 3 of
# the 6 guests came, 8.9 bits in all. Sending it as an edit saves 3.8 bits.
#
# The functions below compute this for any choice of parents, so that you can compare
# the library's choice with others.

n_nodes, n_orders = result.n_nodes, result.n_orders


def parent_bits(parent):
    return math.log2(n_orders) + math.log2(math.comb(n_nodes, len(parent)))


def child_bits(child, parent):
    shared = len(child & parent)
    return (
        math.log2(n_orders)
        + math.log2(min(len(child), len(parent)))
        + math.log2(math.comb(len(parent), shared))
        + math.log2(math.comb(n_nodes - len(parent), len(child) - shared))
    )


def description_length(backbone):
    """(bits for the parents, bits for the children) of a candidate backbone."""
    backbone = set(backbone)
    parents = sum(parent_bits(p) for p in backbone)
    children = sum(
        min(child_bits(c, p) for p in backbone if c & p)
        for c in distinct
        if c not in backbone
    )
    return parents, children


# sphinx_gallery_start_ignore
assert math.isclose(sum(description_length(result.backbone)), result.description_length)
assert math.isclose(
    sum(description_length(distinct)), result.baseline_description_length
)
# sphinx_gallery_end_ignore

# %%
# Now compare backbones. One extreme is to send every event in full: there are no
# children, and every bit is spent on parents. Keeping only the **maximal** events
# (those not contained in another event) removes the plain repetitions and nothing
# else. The other extreme is a greedy cover. It keeps the largest event, and after
# that only events that share no guest with what is already kept, which leaves almost
# everything to be sent as children of parents that match badly.
#
# Finding the exact optimum is a combinatorial search, so the library uses the
# two greedy optimizers of the paper's Appendix D. ``method="edge"`` adds
# parent-child links in order of how many bits they save; ``method="node"``
# adds parents in order of their total savings. ``method="auto"`` (the
# default, and what the paper does) runs both and keeps whichever gives the
# shorter description.

by_edge = nb.mdl_hypergraph_backbone(hyperedges, method="edge")
by_node = nb.mdl_hypergraph_backbone(hyperedges, method="node")

cover = []
for guests in sorted(distinct, key=len, reverse=True):
    if not any(guests & kept for kept in cover):
        cover.append(guests)

candidates = {
    "Every event": distinct,
    "Maximal events": nb.maximal_hyperedges(hyperedges),
    'MDL, method="edge"': by_edge.backbone,
    'MDL, method="node"': by_node.backbone,
    "Largest-first cover": cover,
}
baseline = result.baseline_description_length
print(
    f"{'backbone':<22}{'kept':>5}{'parents':>10}{'children':>10}{'total':>9}{'ratio':>7}"
)
for name, backbone in candidates.items():
    parents, children = description_length(backbone)
    total = parents + children
    print(
        f"{name:<22}{len(backbone):>5}{parents:>10.1f}{children:>10.1f}"
        f"{total:>9.1f}{total / baseline:>7.2f}"
    )
print(
    f'method="auto" kept {len(result.backbone)} events, {result.description_length:.1f} bits'
)

# sphinx_gallery_start_ignore
assert (
    result.description_length
    <= min(by_edge.description_length, by_node.description_length) + 1e-9
)
assert all(
    result.description_length <= sum(description_length(b)) + 1e-9
    for b in candidates.values()
)
_bars = {name: description_length(b) for name, b in candidates.items()}
assert sum(_bars["Largest-first cover"]) > baseline


def _draw_tradeoff(mode):
    p = style.palette(mode)
    parent_color, child_color = style.categorical(2, mode)
    fig, ax = plt.subplots(figsize=(7.2, 2.9))
    names = list(_bars)
    for row, name in enumerate(names):
        parents, children = _bars[name]
        ax.barh(
            row,
            parents,
            height=0.62,
            color=parent_color,
            edgecolor=p.surface,
            linewidth=1.5,
        )
        ax.barh(
            row,
            children,
            left=parents,
            height=0.62,
            color=child_color,
            edgecolor=p.surface,
            linewidth=1.5,
        )
        total = parents + children
        ax.annotate(
            f"{total:.0f} bits, ratio {total / baseline:.2f}",
            (total, row),
            xytext=(5, 0),
            textcoords="offset points",
            va="center",
            fontsize=8.5,
            color=p.ink,
            fontweight="bold"
            if math.isclose(total, result.description_length)
            else None,
        )
    ax.set_yticks(
        range(len(names)),
        [
            f"{name}\n{len(candidates[name])} of {len(distinct)} events"
            for name in names
        ],
    )
    ax.invert_yaxis()
    ax.tick_params(axis="y", length=0, labelcolor=p.ink)
    ax.set_xlabel("Description length (bits)")
    ax.set_xlim(0, max(sum(v) for v in _bars.values()) * 1.32)
    ax.grid(axis="x")
    ax.spines["left"].set_visible(False)
    ax.legend(
        handles=[
            _legend_marker("Parents, sent in full", "s", parent_color, size=9),
            _legend_marker("Children, sent from a parent", "s", child_color, size=9),
        ],
        loc="lower center",
        bbox_to_anchor=(0.5, 1.0),
        ncols=2,
    )
    return fig


_lowest = min(_bars, key=lambda n: sum(_bars[n]))
figures.show(
    _draw_tradeoff,
    "description-length",
    alt="Horizontal stacked bars, one per candidate backbone, split into the "
    "bits spent on parents and the bits spent on children. "
    + " ".join(
        f"{name}: {len(candidates[name])} events kept, {_bars[name][0]:.0f} plus "
        f"{_bars[name][1]:.0f} bits."
        for name in _bars
    ),
    caption=f"Figure 3. Description length of five candidate backbones of the "
    f"Davis events. Keeping every event spends all bits on parents; the "
    f"largest-first cover spends almost all of them on children. The shortest "
    f"total ({_lowest}, {sum(_bars[_lowest]):.0f} bits) is the MDL backbone. "
    f"The ratio is the total divided by the cost of sending every event in "
    f"full; the table above gives the same values.",
)
# sphinx_gallery_end_ignore

# %%
# For the MDL backbone, the ratio in the last column is the paper's **inverse
# compression ratio** :math:`\eta = L(G, B^*) / L(G, G)`: the description
# length of the MDL backbone divided by that of sending everything. It lies
# between 0 and 1. A value near 0 means the hypergraph is highly redundant; a
# value of 1 means no backbone shortens the description. A poor backbone can
# do worse than no backbone: the largest-first cover's ratio is above 1. The
# MDL ratio is stored on the result, and
# :func:`~nx_backbone.hypergraph_compression_ratio` returns it directly.

print(f"eta = {result.compression_ratio:.3f}")
print(f"eta = {nb.hypergraph_compression_ratio(hyperedges):.3f}")

# %%
# Figure 4 puts the MDL backbone back on the incidence graph. The kept events
# are the ones the others can be sent from cheaply; the pruned events are
# still in the data, encoded as edits of the kept ones (the printout above
# lists which parent encodes which child). The backbone holds guest lists,
# so map them back to the events:

kept_events = [e for e in events if guest_lists[e] in set(result.backbone)]
pruned_events = [e for e in events if e not in kept_events]
print(f"kept:   {', '.join(kept_events)}")
print(f"pruned: {', '.join(pruned_events)}")

# sphinx_gallery_start_ignore
_kept_events = kept_events
_davis_backbone = davis.edge_subgraph(
    (w, e) for e in _kept_events for w in davis[e]
).copy()


def _draw_mdl_backbone(mode):
    p = style.palette(mode)
    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    counts = style.draw_backbone(
        ax, davis, _davis_backbone, davis_pos, mode=mode, legend=False, kept_width=1.1
    )
    _draw_event_squares(ax, mode, kept=_kept_events)
    dropped_women = len(women) - len(set(_davis_backbone) & set(women))
    handles = [
        _legend_marker(
            "Event in the backbone",
            "s",
            _event_color(mode),
            p.surface,
            7,
            style.RING_WIDTH,
        ),
        _legend_marker("Event pruned", "s", p.surface, p.node_removed, 7, 1.2),
        _legend_line("Attended a kept event", p.kept),
        _legend_line("Attended a pruned event", p.removed),
        _legend_marker("Woman", "o", p.node, p.surface, 7, style.RING_WIDTH),
    ]
    if dropped_women:
        handles.append(
            _legend_marker("Woman at pruned events only", "o", p.node_removed, size=6)
        )
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.03), ncols=2)
    ax.set_title(f"MDL backbone: {len(_kept_events)} of {len(events)} events")
    return fig, counts


_mdl_counts = style.backbone_counts(davis, _davis_backbone)
figures.show(
    lambda mode: _draw_mdl_backbone(mode)[0],
    "mdl-backbone",
    thumbnail=True,
    alt=f"The Davis incidence graph with the {len(_kept_events)} backbone events "
    f"({', '.join(_kept_events)}) drawn as filled squares with solid lines to "
    f"their guests, and the other events as hollow squares with faint lines.",
    caption=f"Figure 4. The MDL backbone of the Davis events. It keeps "
    f"{len(_kept_events)} of {len(events)} events (counting both events of a "
    f"shared guest list) and {_mdl_counts.edges_kept} of "
    f"{_mdl_counts.edges_total} memberships; "
    f"{len(set(_davis_backbone) & set(women))} of {len(women)} women attended "
    f"at least one kept event.",
)
# sphinx_gallery_end_ignore

# %%
# **Weighted hypergraphs.** When hyperedges carry integer weights, such as how
# many times a group met, ``weights=`` and one parameter ``gamma`` in
# :math:`(0, 1]` let the weights pull heavy hyperedges into the backbone;
# ``gamma=1`` ignores them. :doc:`/tutorials/hypergraph_backbone` shows the
# call.
#
# **Reporting.** :func:`~nx_backbone.describe_backbone` writes a methods
# paragraph with the citation, from the same reference list the library uses
# everywhere:

print(
    nb.describe_backbone(
        "mdl_hypergraph_backbone", original=hyperedges, backbone=result
    )
)

# %%
# .. _hg-local:
#
# 3. The local MDL backbone
# -------------------------
#
# The MDL backbone is *global*: it asks which events describe the whole season. An
# event is dropped whenever any overlapping event, anywhere in the data, can send it
# cheaply. A woman can therefore lose every event she went to.
#
# The **local** variant (Appendix E of the paper) asks each woman instead. It is the
# higher-order counterpart of the disparity filter, which judges an edge at each of
# its endpoints. Each woman's **neighborhood** is the set of events she attended. The
# MDL backbone is found for every neighborhood on its own, so each woman "votes" for
# the events in her neighborhood backbone. An **aggregation rule** then decides how
# many votes an event needs:
#
# - ``"union"``: at least one of its guests (every woman keeps at least one
#   event, but the backbone is dense);
# - ``"majority"`` (the default, used for Table II of the paper): at least
#   half of its guests;
# - ``"all"``: every guest (the most conservative rule).

local = {
    rule: nb.local_mdl_hypergraph_backbone(hyperedges, aggregation=rule)
    for rule in ("union", "majority", "all")
}
print(f"{'rule':<10}{'kept':>6}{'eta (local)':>13}")
print(f"{'global':<10}{len(result.backbone):>6}{result.compression_ratio:>13.3f}")
for rule, res in local.items():
    print(f"{rule:<10}{len(res.backbone):>6}{res.compression_ratio:>13.3f}")

# %%
# The per-woman results are on the result object. For example, the first
# woman's neighborhood and its backbone:

first = women[0]
neighborhood = [label[g] for g in distinct if first in g]
own_backbone = [label[g] for g in local["majority"].local_backbones[first]]
print(
    f"{first} attended {len(neighborhood)} distinct events: {', '.join(neighborhood)}"
)
print(f"her neighborhood backbone keeps: {', '.join(own_backbone)}")
print(f"in {local['majority'].local_description_lengths[first]:.1f} bits")

# sphinx_gallery_start_ignore
assert len(local["union"]) >= len(local["majority"]) >= len(local["all"])
assert local["union"].local_backbones == local["all"].local_backbones
assert len(local["majority"]) >= len(result) and all(
    r.compression_ratio >= result.compression_ratio for r in local.values()
)
assert any(
    g not in set(result.backbone)
    and g in set(local["majority"].backbone)
    and 2 * sum(g in set(local["union"].local_backbones[w]) for w in g) > len(g)
    for g in distinct
)
_rows = sorted(distinct, key=lambda g: (-len(g), events.index(events_of[g][0])))
_rules = ["union", "majority", "all"]


def _draw_local_votes(mode):
    p = style.palette(mode)
    n_women = len(women)
    decision_x = {"votes": n_women + 1.0}
    for j, rule in enumerate([*_rules, "global"]):
        decision_x[rule] = n_women + 2.6 + 1.3 * j
    fig, ax = plt.subplots(figsize=(7.2, 4.9))
    neighborhood_backbone = local["union"].local_backbones
    global_kept = set(result.backbone)
    for row, g in enumerate(_rows):
        votes = 0
        for col, w in enumerate(women):
            if w not in g:
                continue
            in_own = g in set(neighborhood_backbone[w])
            votes += in_own
            ax.scatter(
                col,
                row,
                marker="s",
                s=46,
                c=p.kept if in_own else p.surface,
                edgecolors=p.surface if in_own else p.muted,
                linewidths=0.6 if in_own else 0.9,
                zorder=3,
            )
        ax.annotate(
            f"{votes}/{len(g)}",
            (decision_x["votes"], row),
            ha="center",
            va="center",
            fontsize=8,
            color=p.ink,
        )
        for rule in [*_rules, "global"]:
            backbone = global_kept if rule == "global" else set(local[rule].backbone)
            kept = g in backbone
            ax.scatter(
                decision_x[rule],
                row,
                marker="o",
                s=40,
                c=p.node if kept else p.surface,
                edgecolors=p.node if kept else p.node_removed,
                linewidths=1.2,
                zorder=3,
            )
    for x in [n_women - 0.5, decision_x["votes"] + 0.8]:
        ax.axvline(x, color=p.hairline, lw=0.75, zorder=0)
    ax.set_yticks(range(len(_rows)), [f"{label[g]} ({len(g)})" for g in _rows])
    xticks = [*range(n_women), *decision_x.values()]
    xlabels = [
        *(_first_name(w) for w in women),
        "Votes",
        "Union",
        "Majority",
        "All",
        "Global MDL",
    ]
    ax.set_xticks(xticks, xlabels, rotation=90)
    ax.xaxis.tick_top()
    ax.tick_params(length=0, labelcolor=p.ink, labelsize=8)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_xlim(-0.8, max(decision_x.values()) + 0.8)
    ax.set_ylim(len(_rows) - 0.4, -0.6)
    ax.set_ylabel("Event (guests)", color=p.ink)
    ax.legend(
        handles=[
            _legend_marker(
                "In this guest's neighborhood backbone", "s", p.kept, size=7
            ),
            _legend_marker(
                "Attended, not in her neighborhood backbone",
                "s",
                p.surface,
                p.muted,
                7,
                0.9,
            ),
            _legend_marker("Event kept by the rule", "o", p.node, p.node, 7, 1.2),
            _legend_marker(
                "Event dropped by the rule", "o", p.surface, p.node_removed, 7, 1.2
            ),
        ],
        loc="upper center",
        bbox_to_anchor=(0.5, -0.02),
        ncols=2,
    )
    return fig


figures.show(
    _draw_local_votes,
    "local-votes",
    alt=f"A grid with one row per distinct guest list ({len(_rows)} rows) and "
    f"one column per woman ({len(women)} columns). A filled square marks a "
    f"woman whose neighborhood backbone keeps that event; a hollow square marks "
    f"an event she attended that her neighborhood backbone drops. Columns on the "
    f"right give the vote count and whether the union "
    f"({len(local['union'].backbone)} kept), majority "
    f"({len(local['majority'].backbone)} kept), all "
    f"({len(local['all'].backbone)} kept) and global MDL "
    f"({len(result.backbone)} kept) backbones keep the event.",
    caption="Figure 5. How the local MDL backbone votes. Each row is a guest "
    "list (events with identical lists are merged), each column a woman; "
    "filled squares are her votes. The union rule needs one vote, the majority "
    "rule needs votes from at least half of the guests, the all rule from every "
    "guest. "
    "Filled circles mark the events each rule keeps, next to the global MDL "
    "backbone for comparison.",
)
# sphinx_gallery_end_ignore

# %%
# In Figure 5, an event that is the natural parent in many of its guests'
# neighborhoods collects many votes; an event that sits almost inside a bigger
# one collects few or none, whatever its size. The global backbone (last
# column) can still drop an event that most of its guests vote for, when an
# event elsewhere sends it cheaply; the majority rule keeps such events.
# Choose the local backbone when you need each person's important groups more
# than overall compression, and expect it to be denser and to compress less
# than the global one.
#
# .. _hg-validated:
#
# 4. Statistically validated hypergraphs and cores
# ------------------------------------------------
#
# The MDL backbone keeps the groups that *explain the structure*. You may have another
# question: do these four people meet more often than they would by accident? To
# answer it you need repeated observations, and in the Davis data no guest list occurs
# more than twice. This section therefore uses a synthetic **meeting log**: many small
# meetings drawn at random among colleagues, plus a few planted groups that meet again
# and again:
#
# - a pair, a trio and a quartet, each meeting several times on their own;
# - a trio that meets several times too, but every time with a different
#   fourth colleague, so it never appears as a hyperedge by itself.

rng = random.Random(7)
colleagues = list(range(60))
meeting_log = [tuple(rng.sample(colleagues, rng.choice([2, 3, 4]))) for _ in range(600)]
planted = {(0, 1): 8, (2, 3, 4): 6, (5, 6, 7, 8): 5}
for group, times in planted.items():
    meeting_log += [group] * times
hidden_core = (9, 10, 11)
others = [c for c in colleagues if c not in hidden_core]
meeting_log += [(*hidden_core, rng.choice(others)) for _ in range(8)]
rng.shuffle(meeting_log)
print(f"{len(meeting_log)} meetings among {len(colleagues)} colleagues")

# %%
# The **statistically validated hypergraph** (SVH) of Musciotto, Battiston & Mantegna
# (2021) tests every observed hyperedge against a **null model**, a random baseline
# that keeps how active each person is. Suppose there are 300 meetings of two people,
# and that Ann is in 20 of them and Bo in 15. If they went to meetings at random, Bo
# would be in 15/300 = 5% of Ann's meetings, so the two would meet once: :math:`300
# \times (20/300) \times (15/300) = 1`. Eight meetings would be a surprise.
#
# In general, meetings of each order :math:`k` are treated separately. With
# :math:`n_k` meetings of that size and :math:`d_i` of them including person
# :math:`i`, a group is expected to meet :math:`n_k \prod_i (d_i / n_k)` times. The
# **p-value** is the chance of seeing the group meet at least as often as it did under
# that baseline. Because hundreds of groups are tested, the p-values are controlled
# with the Benjamini-Hochberg false discovery rate (FDR) at level ``alpha``, corrected
# for the number of possible groups of each order.

svh = nb.statistically_validated_hypergraph(meeting_log, alpha=0.01)


def expected_meetings(group, log):
    """Mean of the SVH null: n_k * prod(d_i / n_k) over meetings of size k."""
    same_order = [frozenset(m) for m in log if len(set(m)) == len(group)]
    n_k = len(same_order)
    expected = n_k
    for person in group:
        expected *= sum(person in m for m in same_order) / n_k
    return expected


print(f"validated {len(svh.validated)} of {len(svh.pvalues)} tested hyperedges")
print(f"{'group':<16}{'met':>5}{'expected':>10}{'p-value':>11}  validated")
for group in [*planted, hidden_core]:
    key = frozenset(group)
    if key in svh.pvalues:
        print(
            f"{group!s:<16}{svh.counts[key]:>5}{expected_meetings(group, meeting_log):>10.3f}"
            f"{svh.pvalues[key]:>11.1e}  {key in svh.validated}"
        )
    else:
        print(f"{group!s:<16}{0:>5}{'':>10}{'not tested':>11}  {key in svh.validated}")

# sphinx_gallery_start_ignore
assert frozenset((2, 3, 4)) in svh.validated
assert frozenset((5, 6, 7, 8)) in svh.validated
assert frozenset((0, 1)) in svh.validated
assert svh.pvalues[frozenset((5, 6, 7, 8))] < 1e-6 * svh.pvalues[frozenset((0, 1))]
assert frozenset(hidden_core) not in svh.pvalues
_orders = [2, 3, 4]
_order_names = {2: "Pairs", 3: "Trios", 4: "Quartets"}
_jitter = random.Random(0)
_points = {
    k: [
        (
            svh.counts[g] + _jitter.uniform(-0.18, 0.18),
            -math.log10(max(svh.pvalues[g], 1e-300)),
            g in set(svh.validated),
            g,
        )
        for g in svh.pvalues
        if len(g) == k
    ]
    for k in _orders
}


def _draw_svh(mode):
    p = style.palette(mode)
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 3.0), sharey=True)
    for ax, k in zip(axes, _orders):
        points = _points[k]
        _scatter(
            ax,
            ((x, y) for x, y, ok, _ in points if not ok),
            s=16,
            facecolors="none",
            edgecolors=p.muted,
            linewidths=0.7,
            zorder=2,
        )
        _scatter(
            ax,
            ((x, y) for x, y, ok, _ in points if ok),
            s=36,
            c=p.kept,
            edgecolors=p.surface,
            linewidths=style.RING_WIDTH,
            zorder=3,
        )
        for x, y, _, g in points:
            if tuple(sorted(g)) in planted:
                ax.annotate(
                    "{" + ", ".join(map(str, sorted(g))) + "}",
                    (x, y),
                    xytext=(-6, 0),
                    textcoords="offset points",
                    ha="right",
                    va="center",
                    fontsize=8,
                    color=p.ink,
                )
        n_valid = sum(ok for _, _, ok, _ in points)
        ax.set_title(
            f"{_order_names[k]}: {n_valid} of {len(points)} validated", fontsize=9
        )
        ax.set_xlabel("Times the group met")
        ax.grid(axis="y")
        ax.set_xlim(0, max(x for x, *_ in points) + 1)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    axes[0].set_ylabel("−log₁₀ p-value")
    fig.legend(
        handles=[
            _legend_marker(
                "Validated (FDR, alpha = 0.01)",
                "o",
                p.kept,
                p.surface,
                7,
                style.RING_WIDTH,
            ),
            _legend_marker("Not validated", "o", "none", p.muted, 5.5, 0.7),
        ],
        loc="lower center",
        bbox_to_anchor=(0.5, -0.17),
        ncols=2,
    )
    return fig


figures.show(
    _draw_svh,
    "svh",
    alt="Three scatter plots, for pairs, trios and quartets, of how many times "
    "each observed group met (horizontal) against minus log ten of its SVH "
    "p-value (vertical). Almost all groups met once and sit near zero. "
    + " ".join(
        f"The planted group {set(g)} met {svh.counts[frozenset(g)]} times and is "
        f"{'validated' if frozenset(g) in svh.validated else 'not validated'}."
        for g in planted
    ),
    caption="Figure 6. Every hyperedge of the meeting log tested by the SVH, one "
    "panel per order. Filled points are validated, hollow points are not; "
    "points are jittered horizontally so that groups with the same count do "
    "not hide each other. The planted groups are labeled.",
)
# sphinx_gallery_end_ignore

# %%
# The three planted groups that met on their own are all validated, but not with the
# same confidence. The quartet that met 5 times is far more surprising than the pair
# that met 8 times. Random pairs overlap often, while four people almost never end up
# in the same meeting by accident (compare the expected counts in the table). The SVH
# cannot find the trio that always came with a fourth person, since it never appears
# as a hyperedge of its own.
#
# The **statistically validated cores** (SVC) can. They test every
# *sub-group* of every hyperedge, counting how many meetings contain it, from
# the largest order down; once a group is validated its subsets are not
# tested again, so significance goes to the largest validated **core**.

svc = nb.statistically_validated_cores(meeting_log, alpha=0.01)
print(f"tested {len(svc.pvalues)} groups, validated {len(svc.validated)} cores")
for core in svc.validated:
    alone = meeting_log.count(tuple(sorted(core)))
    print(
        f"  {sorted(core)!s:<14} in {svc.counts[core]} meetings "
        f"(alone in {alone}), p = {svc.pvalues[core]:.1e}"
    )

# sphinx_gallery_start_ignore
assert frozenset(hidden_core) in svc.validated
# sphinx_gallery_end_ignore

# %%
# The cores include the hidden trio. SVC enumerates sub-groups, up to
# :math:`2^k` for a hyperedge of size :math:`k`, so on data with large
# hyperedges set ``max_order`` (a guard, ``max_groups``, stops runaway
# enumerations).
#
# 5. Structural helpers
# ---------------------
#
# Three more functions are cheap and have few parameters. They return plain
# lists of hyperedges and need nothing beyond NetworkX.
#
# - :func:`~nx_backbone.maximal_hyperedges` keeps the **toplexes**,
#   hyperedges not contained in any other. This removes exact nesting only;
#   the MDL backbone also removes near-nesting and overlap.
# - :func:`~nx_backbone.order_filter` keeps hyperedges by order, for
#   example only the large gatherings.
# - :func:`~nx_backbone.s_components` groups hyperedges into
#   **s-components**: two hyperedges are *s-adjacent* when they share at
#   least ``s`` nodes, and an s-component is a connected set of them. Raising
#   ``s`` shows at what overlap the hypergraph falls apart.

maximal = nb.maximal_hyperedges(hyperedges)
print(
    f"maximal events: {len(maximal)} of {len(distinct)}: "
    f"{', '.join(label[g] for g in maximal)}"
)
in_both = [label[g] for g in result.backbone if g in set(maximal)]
print(f"MDL backbone events that are also maximal: {', '.join(in_both) or 'none'}")

large = nb.order_filter(hyperedges, min_order=8)
print(f"events with at least 8 guests: {', '.join(label[g] for g in large)}")

print(f"{'s':>3}{'components':>12}{'largest':>9}")
for s in range(1, max(sizes) + 1):
    components = nb.s_components(hyperedges, s=s)
    print(f"{s:>3}{len(components):>12}{len(components[0]):>9}")
    if len(components) == len(distinct):
        break

# %%
# .. _hg-cuts:
#
# 6. A smaller hypergraph with the same cuts
# ------------------------------------------
#
# Sometimes a hypergraph is too large to compute with, and you need a smaller
# one that gives nearly the same answers. If those answers depend on **cuts**, the
# total weight of the hyperedges between one set of nodes and the rest, use
# :func:`~nx_backbone.hypergraph_resistance_sparsifier` (Lee, 2023). It draws
# hyperedges at random, more often those that hold parts of the hypergraph
# together, and gives them new weights to make up for those not drawn.
#
# The test case is three communities of 20 people with many weighted meetings
# inside, and only six light pairs between them. The simple alternative is to
# keep equally many of the heaviest hyperedges and scale their weights up to
# the same total.

rng = random.Random(0)
communities = [range(20), range(20, 40), range(40, 60)]
weight_of = {}
while len(weight_of) < 1500:
    group = rng.sample(rng.choice(communities), rng.randint(2, 6))
    weight_of[frozenset(group)] = rng.randint(1, 10)
for pair in [(0, 20), (5, 30), (25, 45), (39, 59), (10, 50), (19, 40)]:
    weight_of[frozenset(pair)] = 1

sparsifier = nb.hypergraph_resistance_sparsifier(
    list(weight_of), weights=list(weight_of.values()), samples=600, seed=0
)
drawn = sparsifier.weights  # the NEW weights
heaviest = sorted(weight_of, key=weight_of.get, reverse=True)[: len(sparsifier)]
scale = sum(weight_of.values()) / sum(weight_of[e] for e in heaviest)
heaviest = {e: scale * weight_of[e] for e in heaviest}
print(f"hyperedges: {len(weight_of)}, kept by either method: {len(sparsifier)}")


def cut(weights, side):
    """Total weight of the hyperedges with nodes on both sides."""
    return sum(w for e, w in weights.items() if 0 < len(e & side) < len(e))


community_sides = [frozenset(c) for c in communities]
other_sides = [frozenset([v]) for v in range(60)]
other_sides += [frozenset(rng.sample(range(60), 30)) for _ in range(40)]
ratios = {
    name: [
        [cut(kept, side) / cut(weight_of, side) for side in sides]
        for sides in (community_sides, other_sides)
    ]
    for name, kept in [("sparsifier", drawn), ("heaviest", heaviest)]
}
print("cut weight / original cut weight")
for name, (between, rest) in ratios.items():
    print(
        f"{name:>11}: around a community {min(between):.2f} to {max(between):.2f}, "
        f"other cuts {min(rest):.2f} to {max(rest):.2f}"
    )

# sphinx_gallery_start_ignore
assert ratios["heaviest"][0] == [0, 0, 0]
assert min(ratios["sparsifier"][0]) > 0.5
assert max(ratios["heaviest"][1]) < max(ratios["sparsifier"][1])
assert min(ratios["heaviest"][1]) > min(ratios["sparsifier"][1])


def _draw_cuts(mode):
    p = style.palette(mode)
    fig, ax = plt.subplots(figsize=(6.4, 2.5))
    jitter = random.Random(1)
    for y, (between, rest) in zip((1, 0), ratios.values()):
        ax.scatter(
            rest,
            [y + jitter.uniform(-0.13, 0.13) for _ in rest],
            s=16,
            facecolors="none",
            edgecolors=p.muted,
            linewidths=0.8,
        )
        ax.scatter(
            between, [y + 0.27] * 3, s=46, marker="D", color=p.kept, clip_on=False
        )
    ax.text(0.05, 0.27, "all three lost", color=p.ink, fontsize=9, va="center")
    ax.axvline(1, color=p.ink, linewidth=1, zorder=0)
    ax.set_yticks([1, 0], ["Sparsifier", "Heaviest, scaled"])
    ax.tick_params(axis="y", length=0, labelcolor=p.ink)
    ax.set_ylim(-0.35, 1.5)
    ax.set_xlim(-0.06, 1.7)
    ax.set_xlabel("weight of the cut / its original weight (1 = unchanged)")
    ax.spines["left"].set_visible(False)
    ax.legend(
        handles=[
            _legend_marker("Around a community", "D", p.kept, size=6.5),
            _legend_marker(
                "Other cuts", "o", "none", edge=p.muted, size=4.5, width=0.8
            ),
        ],
        loc="lower center",
        bbox_to_anchor=(0.45, 1.0),
        ncols=2,
        frameon=False,
    )
    return fig


_between, _rest = ratios["sparsifier"]
_heavy_rest = ratios["heaviest"][1]
figures.show(
    _draw_cuts,
    "cuts",
    alt=(
        "Two rows of dots, one per way to shrink the hypergraph; the position is "
        "the weight of a cut divided by its original weight. Sparsifier: the three "
        f"cuts around a community are at {min(_between):.2f} to "
        f"{max(_between):.2f}, the {len(_rest)} other cuts at {min(_rest):.2f} to "
        f"{max(_rest):.2f}. Heaviest hyperedges: the three cuts around a community "
        f"are at 0, the others at {min(_heavy_rest):.2f} to {max(_heavy_rest):.2f}."
    ),
    caption=(
        f"Both ways keep {len(sparsifier)} of {len(weight_of)} hyperedges. The "
        "heaviest hyperedges preserve most cuts a little better, but lose all "
        "links between the communities."
    ),
)
# sphinx_gallery_end_ignore

# %%
# The heaviest hyperedges lose every link between the communities, because all six are
# light. In their version the network is in three pieces, which the original is not.
# The sparsifier keeps these links, with an error like that of its other cuts. On
# those other cuts the heaviest hyperedges come *closer* here. So use the sparsifier
# if an important weak link could be hidden in your hypergraph, and the heaviest
# hyperedges if you know there is none.
#
# Use the new weights of the sparsifier; with the old ones every cut is too
# small. Do not read the kept hyperedges as the important ones: they are a
# random draw, and another ``seed`` gives others. Do not use it on a hypergraph
# as small as the Davis data, where there is nothing to spare.
#
# 7. Moving hypergraphs in and out
# --------------------------------
#
# Hypergraph data usually lives in a dedicated library. The **Hypergraph
# Interchange Format** (HIF) is a JSON standard that xgi, HyperNetX,
# HypergraphX and HAT all read and write, and
# :func:`~nx_backbone.write_hif` and :func:`~nx_backbone.read_hif`
# need only the standard library. Here the distinct guest lists go out with a
# weight (how many events share the list) and come back unchanged.

weights = [len(events_of[g]) for g in distinct]
buffer = io.StringIO()
nb.write_hif(distinct, buffer, weights=weights)
text = buffer.getvalue()
hif = json.loads(text)
print(f"{len(text)} characters of HIF JSON with keys {sorted(hif)}")
print(f"first incidences: {hif['incidences'][:2]}")

read_back, read_weights = nb.read_hif(io.StringIO(text), return_weights=True)
print(f"round trip preserved hyperedges: {read_back == distinct}")
print(f"round trip preserved weights: {read_weights == weights}")
again = nb.mdl_hypergraph_backbone(read_back)
print(f"same MDL backbone after the round trip: {again.backbone == result.backbone}")

# sphinx_gallery_start_ignore
assert read_back == distinct and read_weights == weights
assert again.backbone == result.backbone
# sphinx_gallery_end_ignore

# %%
# Pass a path instead of a buffer to write a file. The library-specific
# adapters convert directly. They import their library only when called, and
# the libraries are optional extras (for example,
# ``pip install "nx-backbone[xgi]"``), so the snippets below are shown
# but not run when this page is built.
#
# .. code-block:: python
#
#    import xgi
#
#    H = xgi.read_hif("events.hif.json")        # or any xgi.Hypergraph
#    result = nb.mdl_hypergraph_backbone(nb.from_xgi(H))
#    backbone_xgi = nb.to_xgi(result.backbone)  # back to an xgi.Hypergraph
#
# .. code-block:: python
#
#    import hypernetx as hnx
#
#    H = hnx.Hypergraph({"E1": ["Ann", "Bea"], "E2": ["Bea", "Cy", "Dee"]})
#    result = nb.mdl_hypergraph_backbone(nb.from_hypernetx(H))
#    backbone_hnx = nb.to_hypernetx(result.backbone)
#
# .. code-block:: python
#
#    # HypergraphX keeps multiplicities as weights; SVH treats them as counts.
#    edges, counts = nb.from_hypergraphx(H_hgx, return_weights=True)
#    svh = nb.statistically_validated_hypergraph(edges, weights=counts)
#    validated_hgx = nb.to_hypergraphx(svh.validated)
#
#    # HAT (pip name HypergraphAnalysisToolbox) works the same way:
#    edges = nb.from_hat(H_hat)
#    backbone_hat = nb.to_hat(nb.mdl_hypergraph_backbone(edges).backbone)
#
# Each ``from_*`` function also takes ``return_weights=True``, and each
# ``to_*`` function takes ``weights=``.
#
# Where next
# ----------
#
# - :doc:`/api/hypergraph`: every hypergraph function, with its parameters
#   and the choices the implementation makes where the papers leave details
#   open.
# - :doc:`/tutorials/hypergraph_backbone`: the short, code-first reference
#   for the same functions, including weighted MDL backbones.
# - :doc:`/tutorials/bipartite_backbone`: backbones of the pairwise
#   projection, for questions about pairs.
# - :doc:`/user_guide/choosing_method` and :doc:`/user_guide/evaluation`:
#   choosing among methods and judging the result.
# - :doc:`/tutorials/index`: the other tutorials.
#
# References
# ----------
#
# - Davis, A., Gardner, B. B., & Gardner, M. R. (1941). *Deep South*.
#   University of Chicago Press.
# - Kirkley, A., Felippe, H., Malizia, F., & Battiston, F. (2026). Hypergraph
#   backboning. arXiv:2606.00893.
# - Lee, J. R. (2023). Spectral hypergraph sparsification via chaining.
#   *Proceedings of the 55th Annual ACM Symposium on Theory of Computing*,
#   207-218. https://doi.org/10.1145/3564246.3585165
# - Musciotto, F., Battiston, F., & Mantegna, R. N. (2021). Detecting
#   informative higher-order interactions in statistically validated
#   hypergraphs. *Communications Physics*, 4, 218.
