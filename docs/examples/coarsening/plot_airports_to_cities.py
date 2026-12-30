"""
From 500 airports to 400 cities
===============================

New York has four airports, and three of them have flights to Boston. In a network of airports,
these are three edges with a medium weight. In a network of cities, they are one heavy edge. A
backbone method that looks at one edge at a time finds only the second.

This tutorial merges the airports of the same city into one node. This is called *coarsening*. You
will see how the picture of the network changes, check what got lost, and compare other ways to
merge the same number of nodes.

It takes about ten minutes. :doc:`/user_guide/coarsening` is the reference for all functions used
here.
"""

# sphinx_gallery_thumbnail_path = "_static/example_figures/coarsening/thumbnail.png"

# %%
# The network
# -----------
#
# The nodes are 500 airports in the United States, and the weight of an edge is the number of seats
# on flights between two of them in 2025, in both directions.

import networkx as nx
import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage

import nx_backbone as nb

# sphinx_gallery_start_ignore
# isort: split
import matplotlib.pyplot as plt
from _figures import style
from _figures.pages.network_drawings import us_map
from _figures.tutorial import TutorialFigures

figures = TutorialFigures("coarsening")
# sphinx_gallery_end_ignore

G = nb.load_dataset("us_airports")
seats = dict(G.degree(weight="weight"))
print(G)
for v in sorted(G, key=seats.get, reverse=True)[:4]:
    print(f"{v}  {seats[v] / 1e6:.0f} million seats")

# %%
# Group the airports by distance
# ------------------------------
#
# The data have no column for the city, but they have coordinates. Here, airports belong together if
# all of them are within 60 km of each other. SciPy finds such groups in two steps: ``linkage``
# merges the closest airports first, and ``fcluster`` stops at the distance that you choose. The
# method ``"complete"`` makes sure that the limit holds for *every* pair in a group:


def positions_in_km(G):
    """Points on a globe with the radius of the Earth."""
    lat, lon = np.radians(
        [(d["latitude"], d["longitude"]) for _, d in G.nodes(data=True)]
    ).T
    return (
        6371 * np.c_[np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)]
    )


tree = linkage(positions_in_km(G), method="complete")
number = dict(zip(G, fcluster(tree, 60, criterion="distance").tolist(), strict=True))

# %%
# ``number`` has a group for every airport. Names make the output easier to read, so each group gets
# the name of its busiest airport. :func:`~nx_backbone.coarsen_graph` then merges every group into one
# node and adds up the seats:

busiest = {}
for v in sorted(G, key=seats.get, reverse=True):
    busiest.setdefault(number[v], v)  # the first of its group
city = {v: busiest[number[v]] for v in G}
H = nb.coarsen_graph(G, city)
print(H)
for c in ("EWR", "LAX", "SFO", "MIA"):
    print(c, "=", ", ".join(H.nodes[c]["members"]))

# %%
# The network still has 400 of its 500 nodes, because most cities have one airport. From here on,
# ``EWR`` stands for New York with all four airports, and ``MIA`` for Miami and Fort Lauderdale.
#
# What changed
# ------------
#
# Compare the busiest nodes and the heaviest edges before and after:

for label, network in {"airports": G, "cities": H}.items():
    total = dict(network.degree(weight="weight"))
    top = sorted(total, key=total.get, reverse=True)[:3]
    u, v, w = max(network.edges(data="weight"), key=lambda e: e[2])
    print(f"{label}: " + ", ".join(f"{c} {total[c] / 1e6:.0f}" for c in top))
    print(f"    heaviest edge {u} - {v}, {w / 1e6:.1f} million seats")

# %%

# sphinx_gallery_start_ignore
POS = {
    v: us_map(d["state"], d["longitude"], d["latitude"]) for v, d in G.nodes(data=True)
}
OFFSET = {"LAX": (-15, -4), "SFO": (-14, 3), "EWR": (15, -4), "JFK": (14, -4)}
OFFSET |= {"LGA": (0, 9), "MIA": (13, -4), "DCA": (15, -7), "MCO": (-14, -2)}
OFFSET |= {"BOS": (14, 6), "HNL": (-12, 2), "SAN": (4, -9)}
NAMES = {
    "EWR": "New York",
    "MIA": "Miami",
    "LAX": "Los Angeles",
    "SFO": "San Francisco",
}
NAMES |= {"DCA": "Washington", "BOS": "Boston", "ORD": "Chicago", "IAH": "Houston"}


def draw_map(ax, network, edges, p, scale, names=None):
    nodes = list(network)
    ax.scatter(
        *zip(*(POS[v] for v in nodes), strict=True), s=2.5, c=p.node_removed, lw=0
    )
    for u, v in edges:
        line = zip(POS[u], POS[v], strict=True)
        ax.plot(
            *line,
            color=p.categorical[0],
            lw=network.edges[u, v]["weight"] / scale,
            alpha=0.75,
        )
    ends = sorted({v for e in edges for v in e})
    ax.scatter(
        *zip(*(POS[v] for v in ends), strict=True), s=14, c=p.ink, lw=0, zorder=5
    )
    for v in ends if names is None else names:
        ax.annotate(
            (names or {}).get(v, v),
            POS[v],
            xytext=OFFSET.get(v, (0, 8)),
            textcoords="offset points",
            ha="center",
            va="center",
            fontsize=7.5,
            color=p.ink,
            zorder=6,
            bbox={
                "facecolor": p.surface,
                "edgecolor": "none",
                "alpha": 0.75,
                "pad": 0.8,
            },
        )
    ax.set_aspect("equal")
    ax.set_axis_off()
    ax.set_xlim(-0.48, 0.42)
    ax.set_ylim(-0.32, 0.26)


def draw_heaviest(mode):
    p = style.palette(mode)
    fig, axes = plt.subplots(1, 2, figsize=(8, 2.9))
    fig.subplots_adjust(wspace=0.02, left=0, right=1, top=0.9, bottom=0)
    for ax, (label, network) in zip(
        axes, {"airports": G, "cities": H}.items(), strict=True
    ):
        top = sorted(network.edges, key=lambda e: -network.edges[e]["weight"])[:10]
        draw_map(ax, network, top, p, 1.8e6)
        ax.set_title(f"{len(network)} {label}, ten heaviest edges")
    return fig


figures.show(
    draw_heaviest,
    "heaviest",
    alt=(
        "Two maps of the United States with the ten heaviest edges. Left, between single airports, "
        "all lines are about equally thin. Right, between cities, the lines are thicker, and most "
        "of them end in New York or in California."
    ),
    caption=(
        "The ten heaviest edges between airports (left) and between cities (right). The width shows "
        "the number of seats, on the same scale. A city has the code of its busiest airport."
    ),
    fmt="png",
    thumbnail=True,
)
# sphinx_gallery_end_ignore

# %%
# Atlanta is the busiest *airport*, but New York is the busiest *city*. Its flights are spread over
# several airports, and so are those of the heaviest edge, from New York to Miami. The sum of the
# seats has not changed. Only the seats inside a city, such as a flight from Miami to Fort Lauderdale,
# are no longer on an edge. They are few:

quality = nb.coarsening_quality(G, H)
print(f"{quality['internal_weight']:.2%} of the seats are inside a city")

# %%
# Merge first, then take a backbone
# ---------------------------------
#
# The disparity filter keeps the edges that are unusually heavy for one of their nodes. Run it on
# both networks, and write the edges between airports as pairs of cities, so that you can compare:


def backbone(network):
    scored = nb.disparity_filter(network)
    return nb.threshold_filter(scored, "disparity_pvalue", 0.05)


of_airports = {frozenset((city[u], city[v])) for u, v in backbone(G).edges}
of_cities = {frozenset(e) for e in backbone(H).edges}
print(len(of_airports & of_cities), "pairs of cities are in both backbones")
print(len(of_cities - of_airports), "only after merging")
print(len(of_airports - of_cities), "only before merging")

# %%
# These are the heaviest pairs that you find only after merging:

new = sorted(of_cities - of_airports, key=lambda pair: -H.edges[tuple(pair)]["weight"])
for u, v in map(sorted, new[:5]):
    d = H.edges[u, v]
    print(f"{u} - {v}: {d['weight'] / 1e6:.1f} million seats on {d['n_edges']} edges")

# %%

# sphinx_gallery_start_ignore


def draw_new(mode):
    p = style.palette(mode)
    fig, ax = plt.subplots(figsize=(6.4, 4.1))
    fig.subplots_adjust(left=0, right=1, top=0.92, bottom=0)
    draw_map(ax, H, [tuple(pair) for pair in new], p, 1.1e6, NAMES)
    ax.set_title(f"{len(new)} edges that only the backbone of the cities has")
    return fig


figures.show(
    draw_new,
    "new_edges",
    alt=(
        f"A map of the United States with {len(new)} lines. Most of them end in New York, "
        "Washington, Miami, Chicago, Houston, Los Angeles or San Francisco."
    ),
    caption=(
        "Edges that are in the backbone of the cities, but in the backbone of the airports not "
        "between any two of their airports."
    ),
    fmt="png",
)
# sphinx_gallery_end_ignore

# %%
# Every one of them has a city with more than one airport at an end. Boston has about one million seats
# to each of three airports of New York. None of the three edges is unusual, but the sum is.
#
# The backbone also lost pairs, because merged nodes have more edges and more weight, and a single
# edge has to be heavier to stand out. Neither backbone is wrong. Decide first whether your question is
# about airports or cities, and merge *before* the backbone. If you merge a backbone instead, the edges
# that it dropped are missing in the sums.
# :doc:`/auto_examples/coarsening/plot_merge_and_backbone` compares both orders. It also shows when
# the disparity filter is the wrong test for merged nodes: if the groups differ much more in size than here,
# where no city has more than five airports.
#
# Does the distance matter?
# -------------------------
#
# We chose 60 km. Try other limits before you rely on a result:

for km in (40, 60, 80):
    groups = dict(
        zip(G, fcluster(tree, km, criterion="distance").tolist(), strict=True)
    )
    network = nb.coarsen_graph(G, groups)
    total = dict(network.degree(weight="weight"))
    first = max(total, key=total.get)
    u, v, w = max(network.edges(data="weight"), key=lambda e: e[2])
    ends = [max(network.nodes[c]["members"], key=seats.get) for c in (u, v)]
    print(
        f"{km} km: {len(network)} nodes, {total[first] / 1e6:.0f} million seats in "
        f"{'/'.join(network.nodes[first]['members'])}, heaviest edge {' - '.join(sorted(ends))}"
    )

# %%
# New York is first each time. The heaviest edge depends on the limit: at 80 km, Los Angeles gets
# the airport of Orange County, and its edge to San Francisco becomes heavier than New York's to Miami.
#
# Other ways to merge
# -------------------
#
# If you know nothing about your nodes, let the edges decide. Here are three rules, each with 250
# groups, next to the distance. The random pairs at the end show what you get without any rule:

find = nx.community
order = np.random.default_rng(1).permutation(list(G)).tolist()
merged = {
    "distance": dict(
        zip(G, fcluster(tree, 250, criterion="maxclust").tolist(), strict=True)
    ),
    "communities": find.greedy_modularity_communities(
        G, "weight", cutoff=250, best_n=250
    ),
    "neighbors": nb.uncoarsen(
        small := nb.matching_coarsening(G, 250), {g: g for g in small}
    ),
    "positions": nb.automorphic_equivalence(G, n_groups=250),
    "random pairs": [order[i : i + 2] for i in range(0, 500, 2)],
}
print("              inside   R²  eigenvalue error")
for label, groups in merged.items():
    q = nb.coarsening_quality(G, nb.coarsen_graph(G, groups))
    print(
        f"{label:13} {q['internal_weight']:6.0%} {q['r_squared']:5.2f} {q['eigenvalue_error']:7.2f}"
    )

# %%
# No rule is best in all columns, because each one keeps something else:
#
# - **Communities** put airports together that have many seats between them. Read the first column:
#   61% of the seats are inside the groups. The last column is small, which means that slow processes on
#   the network, such as a disease that spreads from region to region, look almost the same. One group
#   has 101 airports, though, so look at the sizes too.
# - **Neighbors** are merged pair by pair, and the groups stay small. Use it if you only need a smaller network,
#   for example for a slow method.
# - **Positions** put airports together that have a similar place in the network, such as two small ones
#   with a flight to one hub. Read the column *R²*: the groups predict the seats between two
#   airports almost perfectly. The last column is worse than for random pairs, because these airports
#   need not be close to each other.
#
# :doc:`/user_guide/coarsening` explains the measures and has more rules, also from other packages.
#
# Back to the airports
# --------------------
#
# Results for cities also say something about airports. :func:`~nx_backbone.uncoarsen` gives every
# airport the value of its city, here the number of cities with a direct flight:

reach = nb.uncoarsen(H, dict(H.degree()))
for v in ("EWR", "LGA", "JFK", "HPN"):
    print(f"{v}: {len({city[u] for u in G[v]}):2} cities, all of New York {reach[v]}")

# %%
# Report
# ------
#
# Say which nodes you merged, by which rule, and how many are left. For example: "We merged airports that
# are within 60 km of each other (complete linkage), which left 400 nodes of 500, and added up the
# seats. We then kept the edges with a disparity filter p-value below 0.05."
#
# Next
# ----
#
# - :doc:`/user_guide/coarsening` has the other functions: a given number of nodes, networks with two kinds
#   of nodes, roles in directed networks, and communities from other packages.
# - :doc:`/auto_examples/coarsening/plot_merge_and_backbone` continues with drawings and the order
#   of the two steps.
# - :ref:`choosing-merge` has a flow chart that leads to one of them.
