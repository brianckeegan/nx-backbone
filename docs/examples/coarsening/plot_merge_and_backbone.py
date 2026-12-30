"""
Merge nodes and take a backbone
===============================

A backbone drops edges, and coarsening merges nodes. Large networks often need both. The order
matters: if you merge first, you test the connections between *groups*. If you take the backbone
first, you can merge nodes that became equal, and get a smaller drawing that loses nothing.

This tutorial does both with the nervous system of a worm. You will find connections that no single
pair of cells shows, see when a p-value is wrong after merging, and turn a tangle of 4,841 edges into
a readable drawing.

It takes about fifteen minutes. You should know what a backbone is (:doc:`/quickstart`).
:doc:`/auto_examples/coarsening/plot_airports_to_cities` is a slower introduction to merging.
"""

# sphinx_gallery_thumbnail_path = "_static/example_figures/merge_and_backbone/thumbnail.png"

# %%
# The network
# -----------
#
# The nodes are cells of the worm *C. elegans*: neurons, muscles and a few organs. An edge leads
# from the cell that sends a signal to the cell that receives it. Its weight is the size of the
# synapses, counted in microscope sections.

from collections import Counter

import networkx as nx
import numpy as np

import nx_backbone as nb

# sphinx_gallery_start_ignore
# isort: split
import matplotlib.pyplot as plt
from _figures import style
from _figures.tutorial import TutorialFigures

figures = TutorialFigures("merge_and_backbone")
# sphinx_gallery_end_ignore

G = nb.load_dataset("c_elegans")
print(G)

# %%
# Many cells come in pairs, one on the left and one on the right side of the body. The names of
# the two differ only in the last letter: ``AVAL`` and ``AVAR``. Biologists usually treat such a
# pair as one unit, so we merge them. The dictionary gives each cell the name of its pair, or its
# own name if it has no partner:


def pair_of(cell):
    name = cell[:-1]
    return name if {name + "L", name + "R"} <= set(G) and cell[-1] in "LR" else cell


pair = {cell: pair_of(cell) for cell in G}
H = nb.coarsen_graph(G, pair)
print(H)
print(H.nodes["AVA"]["members"])

# %%
# The 446 cells are now 333 units. That is still far too much for a drawing, because there are
# more than 3,500 edges. Merging does not say which edges matter.
#
# Merge first: test the connections between groups
# ------------------------------------------------
#
# The disparity filter compares each edge with the other edges of its two ends
# (:doc:`/auto_examples/backbone_methods/plot_disparity_filter`). Run it on the merged network, and look at
# the connection from ``SMDV`` to ``RIA``:

alpha = 0.05
cells = nb.disparity_filter(G)
units = nb.disparity_filter(H)

for u in ("SMDVL", "SMDVR"):
    for v in ("RIAL", "RIAR"):
        d = cells.edges[u, v]
        print(f"{u} -> {v}   weight {d['weight']:3}   p = {d['disparity_pvalue']:.3f}")
d = units.edges["SMDV", "RIA"]
print(f"SMDV  -> RIA    weight {d['weight']:3}   p = {d['disparity_pvalue']:.3f}")

# %%
# None of the four edges between single cells passes 0.05, because each cell divides its weight
# between the left and the right partner. The sum is the heaviest output of ``SMDV``, and it
# passes easily.
#
# Backbone first: another question
# --------------------------------
#
# You can also do it the other way round: take the backbone of the cells, then merge the pairs.
# Compare the connections that each order finds:


def keep(scores):
    return nb.threshold_filter(
        scores, "disparity_pvalue", alpha, include_all_nodes=False
    )


merge_first = set(keep(units).edges)
backbone_first = {
    (pair[u], pair[v]) for u, v in keep(cells).edges if pair[u] != pair[v]
}
print("merge, then backbone:", len(merge_first))
print("backbone, then merge:", len(backbone_first))
print("in both:             ", len(merge_first & backbone_first))

# %%
# The two results answer different questions:
#
# - *Merge, then backbone* asks which **pairs** have a strong connection. It alone
#   finds 71 connections. All of them are spread over two or more edges between cells, such as the
#   one from ``SMDV`` to ``RIA``.
# - *Backbone, then merge* asks which pairs contain two **cells** with a strong connection. It alone
#   finds 31. Each of them rests on a single strong edge between two cells, while the sum of the pair
#   is not unusual.
#
# If your unit is the group, merge first. The other order also spoils the sums, because the
# weights of the dropped edges are missing in them.
#
# Check that the test fits the groups
# -----------------------------------
#
# The disparity filter assumes that a node divides its weight evenly among its edges, apart from
# chance. After merging, that can be wrong without any special connection: a group with many
# members gets more weight.
#
# To see how much this matters, build a network with nothing to find. Every cell sends and
# receives as much as before, but its partners are drawn at random. Then merge the cells in two
# ways: the pairs from above, and all 95 muscles of the body wall into one node.

names = list(G)
total = int(G.size(weight="weight"))
sends = np.array([G.out_degree(v, weight="weight") for v in names]) / total
receives = np.array([G.in_degree(v, weight="weight") for v in names]) / total
rng = np.random.default_rng(1)
drawn = Counter(
    zip(
        rng.choice(names, total, p=sends).tolist(),
        rng.choice(names, total, p=receives).tolist(),
        strict=True,
    )
)
noise = nx.DiGraph()
noise.add_nodes_from(G)
noise.add_weighted_edges_from((u, v, w) for (u, v), w in drawn.items() if u != v)

kind = dict(G.nodes(data="type"))
one_muscle = {v: "muscles" if kind[v] == "bodywall muscles" else v for v in G}


def share_kept(scores, attr, target=None):
    p = [d[attr] for _, v, d in scores.edges(data=True) if target in (None, v)]
    return np.mean(np.array(p) < alpha)


small = nb.coarsen_graph(noise, pair)
large = nb.coarsen_graph(noise, one_muscle)
print("random edges with p < 0.05       pairs   into the muscles")
for method, attr in (
    (nb.disparity_filter, "disparity_pvalue"),
    (nb.marginal_likelihood_filter, "ml_pvalue"),
):
    a = share_kept(method(small), attr)
    b = share_kept(method(large), attr, "muscles")
    print(f"{method.__name__:28} {a:9.0%} {b:18.0%}")

# %%
# For the pairs, both methods are close to the 5% that you accept. For the one large group, the
# disparity filter keeps nearly every random edge.
# :func:`~nx_backbone.marginal_likelihood_filter` does not, because it expects more weight
# between nodes that have more weight in total.
#
# So choose the method by the sizes of the groups:
#
# - **Similar sizes**, such as one or two cells: any method.
# - **Very different sizes**, such as cities or departments: a method that takes the total weight of both
#   ends into account, such as :func:`~nx_backbone.marginal_likelihood_filter`.
#
# One more case needs care. If you found the groups with the same weights, for example as
# communities, the weights *between* them are small by construction. Read the p-values as a
# ranking then, not as a test.
#
# Draw it: one layout for all versions
# ------------------------------------
#
# For a drawing, the backbone does most of the work, and merging removes the duplicates. To
# compare versions, put each node at the same place in all of them. Compute the layout for the
# smallest version, and let :func:`~nx_backbone.uncoarsen` give every cell the place of its pair:

backbone = keep(units)
largest = max(nx.weakly_connected_components(backbone), key=len)
backbone = backbone.subgraph(largest).copy()
layout = nx.kamada_kawai_layout(backbone.to_undirected(), weight=None)
place = nb.uncoarsen(H, {unit: layout.get(unit) for unit in H})
print(place["AVAL"] is place["AVAR"])

# %%

# sphinx_gallery_start_ignore
PLACE = {
    v: (xy[0] + {"L": -0.012, "R": 0.012}.get(v[-1], 0) * (pair[v] != v), xy[1])
    for v, xy in place.items()
    if xy is not None
}


def draw_edges(ax, network, at, color, scale=60, alpha=0.7):
    for u, v, w in network.edges(data="weight"):
        if u in at and v in at:
            line = zip(at[u], at[v], strict=True)
            ax.plot(*line, color=color, lw=0.3 + w / scale, alpha=alpha, zorder=1)


def draw_four(mode):
    p = style.palette(mode)
    fig, axes = plt.subplots(2, 2, figsize=(8, 7.4), layout="constrained")
    panels = {
        "The network": (G, PLACE, 0.25),
        "Merged": (H, layout, 0.25),
        "Backbone": (keep(cells), PLACE, 0.8),
        "Merged, then backbone": (backbone, layout, 0.8),
    }
    for ax, (title, (network, at, alpha)) in zip(
        axes.flat, panels.items(), strict=True
    ):
        draw_edges(ax, network, at, p.categorical[0], alpha=alpha)
        dots = [at[v] for v in network if v in at]
        ax.scatter(*zip(*dots, strict=True), s=9, c=p.ink, lw=0, zorder=2)
        shown = sum(u in at and v in at for u, v in network.edges)
        ax.set_title(f"{title}: {shown:,} edges")
        ax.set_aspect("equal")
        ax.set_axis_off()
    return fig


figures.show(
    draw_four,
    "four",
    alt=(
        "Four drawings of the worm's nervous system with every cell at the same place. The network "
        "and the merged network are dense tangles of lines. In the backbone, "
        "single lines are visible, but many are double. After merging and the backbone, "
        "each line is there once, and hubs and branches stand out."
    ),
    caption=(
        f"The {len(backbone)} units in the largest part of the last backbone, their cells, and the edges among them. Left and right cells "
        "are drawn side by side. The width shows the weight."
    ),
    fmt="png",
    thumbnail=True,
)
# sphinx_gallery_end_ignore

# %%
# Merging alone still leaves a tangle. The backbone alone shows many lines twice, once for each
# side of the body. With both, you see each connection once.
#
# Merge again: nodes with the same neighbors
# ------------------------------------------
#
# In a backbone, many nodes have the same few neighbors left. In a drawing, they say the same
# thing several times. :func:`~nx_backbone.structural_equivalence` finds them. Here it uses only
# the edges, not their weights:

same = nb.structural_equivalence(backbone, weight=None)
members = {}
for unit, group in same.items():
    members.setdefault(group, []).append(unit)
simple = nb.coarsen_graph(nx.DiGraph(backbone.edges), same, weight=None)
print(f"{len(backbone)} -> {len(simple)} nodes")
print("largest group:", ", ".join(max(members.values(), key=len)))
exact = nb.coarsening_quality(nx.DiGraph(backbone.edges), simple, weight=None)
print("R squared:", round(exact["r_squared"], 3))

# %%
# The largest group has 13 muscles and one neuron, ``SIBV``. In the backbone, all of them have a
# single edge, and it comes from ``SMDV``. *R²* is 1, so nothing got lost: every member of a
# group has the same edges. In the original network, these muscles do differ. Say in the caption
# that the groups are those of the backbone.

# sphinx_gallery_start_ignore
COLORS = ("interneurons", "motor neurons", "sensory neurons")


def draw_simple(mode):
    p = style.palette(mode)
    at = nx.kamada_kawai_layout(simple.to_undirected(), weight=None)
    kinds = {g: {H.nodes[u]["type"] for u in units} for g, units in members.items()}
    fig, ax = plt.subplots(figsize=(8, 7.2), layout="constrained")
    for u, v in simple.edges:
        ax.annotate(
            "", at[v], at[u], zorder=1,
            arrowprops={
                "arrowstyle": "-|>,head_width=0.12,head_length=0.25", "lw": 0.7,
                "color": p.muted, "alpha": 0.7, "shrinkA": 2, "shrinkB": 4,
            },
        )  # fmt: skip
    for number, name in enumerate((*COLORS, "other or mixed")):
        chosen = [
            g for g in simple
            if (kinds[g] == {name}) or (number == 3 and not any(kinds[g] == {c} for c in COLORS))
        ]  # fmt: skip
        ax.scatter(
            *zip(*(at[g] for g in chosen), strict=True),
            s=[30 * len(members[g]) for g in chosen],
            color=p.categorical[number] if number < 3 else p.node_removed,
            edgecolor=p.surface, lw=1, zorder=2, label=name,
        )  # fmt: skip
    hubs = sorted(simple, key=simple.degree, reverse=True)[:9]
    groups = [g for g in simple if len(members[g]) > 5]
    for g in dict.fromkeys([*hubs, same["SMDV"], *groups]):
        size = len(members[g])
        text = members[g][0] if size == 1 else f"{size} units"
        ax.annotate(
            text, at[g], (0, 6 + 1.6 * size**0.5), textcoords="offset points", ha="center",
            fontsize=9, color=p.ink, zorder=3, weight="bold",
            bbox={"facecolor": p.surface, "edgecolor": "none", "alpha": 0.7, "pad": 0.5},
        )  # fmt: skip
    legend = ax.legend(loc="upper right", frameon=False)
    for handle in legend.legend_handles:
        handle.set_sizes([40])
    ax.set_aspect("equal")
    ax.set_axis_off()
    return fig


hub = max(simple, key=simple.degree)
figures.show(
    draw_simple,
    "simple",
    alt=(
        f"A network of {len(simple)} circles with arrows. The unit with the most connections is "
        f"{members[hub][0]}, in the middle. Two larger circles stand for "
        f"{max(map(len, members.values()))} and {sorted(map(len, members.values()))[-2]} units that have the same neighbors."
    ),
    caption=(
        "The backbone of the merged network, with units that have the same neighbors in one circle. The area "
        "shows the number of units."
    ),
    fmt="png",
)
# sphinx_gallery_end_ignore

# %%
# Take results back to the cells
# ------------------------------
#
# A result for the units is easy to look up for every cell. Here, count how many units each one
# has a strong connection with, and list the first three:

partners = dict(backbone.degree())
by_cell = nb.uncoarsen(H, {unit: partners.get(unit, 0) for unit in H})
for cell in sorted(by_cell, key=by_cell.get, reverse=True)[:6]:
    print(f"{cell}  {by_cell[cell]} connections of {pair[cell]}")

# %%
# ``AVA`` is first. This neuron is known for its part in crawling backward.
#
# Which order for which question
# ------------------------------
#
# .. list-table::
#    :header-rows: 1
#    :widths: 45 55
#
#    * - You want
#      - Do this
#    * - The strong connections between groups that you know
#      - Merge, then take the backbone. If the groups differ much in size, use
#        :func:`~nx_backbone.marginal_likelihood_filter`.
#    * - The groups in which single nodes have a strong connection
#      - Take the backbone, then merge.
#    * - A readable drawing
#      - Merge duplicates if you know them, take the backbone, then merge nodes with the same
#        neighbors.
#    * - The groups themselves, such as communities
#      - Look for them in the whole network. A backbone can change them
#        (:doc:`/user_guide/network_benchmark`). Then merge, and use a backbone only for the drawing.
#
# Report
# ------
#
# Name both steps in their order. For example: "We merged the left and the right cell of each
# pair, which left 333 of 446 nodes, and added up the weights. We then kept the edges with a
# disparity filter p-value below 0.05. For the figure, we drew nodes with identical neighbors in
# the backbone as one circle."
#
# Next
# ----
#
# - :doc:`/user_guide/coarsening` has all ways to merge nodes, and measures of what gets lost.
# - :doc:`/user_guide/choosing_method` helps you choose the backbone.
