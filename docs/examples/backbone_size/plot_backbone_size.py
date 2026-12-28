"""
How large should the backbone be?
=================================

A scoring method ranks the edges of a network. Somebody still has to say
where to stop, and that choice can change the backbone as much as the choice
of method. This page takes one network and asks six rules how many edges
to keep. Their answers run from 16 to 175 of its 254 edges, and none of them
is a mistake: each rule answers a different question.

1. :ref:`One ranking, three places to stop <bs-ranking>`: a significance
   level, a fixed share, and a cutoff chosen so that the network stays
   connected.
2. :ref:`Methods that choose their own size <bs-own>`: the shortest
   description, the holes of the network, and the flow it carries.
3. :ref:`What each rule keeps when there is nothing to find <bs-nothing>`.
4. :ref:`Which kept edges are close calls <bs-close>`.
5. :ref:`Which rule to use, and what to call it <bs-choose>`.

It assumes you know what a p-value and a correction for multiple tests are.
Every number below is computed when the page is built.

.. admonition:: In short

   - **To say that edges are stronger than chance,** use a significance level fixed in
     advance, with a correction. It is the only one of the six rules that :ref:`kept
     nothing in every network without structure <bs-nothing>`.
   - **To keep the network connected,** use :func:`~nx_backbone.select_threshold` or a
     structural method. Do not read the result as strong ties: these rules return
     :ref:`a full-sized backbone from pure chance <bs-nothing>` too.
   - **To show where the weight is concentrated,** use
     :func:`~nx_backbone.mdl_backbone`, on counts. Do not rely on its single edges:
     most of them are :ref:`close calls <bs-close>`.
   - **To compare networks at the same density,** keep a fixed share. It :ref:`says
     nothing about any edge <bs-ranking>` except that others scored worse.
   - :ref:`Section 5 <bs-choose>` says how to report each rule. To choose the method
     itself, see :doc:`/user_guide/choosing_method`.
"""

# sphinx_gallery_thumbnail_path = "_static/example_figures/backbone_size/thumbnail.png"

# %%
# The network
# -----------
#
# The nodes are the 77 characters of *Les Misérables*, and the weight of an
# edge is the number of chapters in which two characters appear together.
# The weights are counts, which two of the rules below need.

import networkx as nx
import numpy as np

import nx_backbone as nb

# sphinx_gallery_start_ignore
# isort: split
import matplotlib.pyplot as plt
from _figures import style
from _figures.tutorial import TutorialFigures
from matplotlib.lines import Line2D

figures = TutorialFigures("backbone_size")
# sphinx_gallery_end_ignore

G = nx.les_miserables_graph()
n_nodes, n_edges = G.number_of_nodes(), G.number_of_edges()
n_pairs = n_nodes * (n_nodes - 1) // 2
print(f"{n_nodes} characters, {n_edges} edges among {n_pairs} possible pairs")

# %%
# .. _bs-ranking:
#
# 1. One ranking, three places to stop
# ------------------------------------
#
# Start with a single score, so that only the stopping rule differs. The
# :func:`~nx_backbone.marginal_likelihood_filter` gives each edge a p-value:
# how surprising its weight would be if every co-appearance picked its two
# characters at random, in proportion to how often each appears. Small
# p-values come first in the ranking. Now stop at:
#
# - **a significance level**: p < 0.05 after the Benjamini-Hochberg
#   correction. The method tests every *pair* of characters, and a pair that
#   never meets is one of the tests, so we count all of them with ``n_tests``;
# - **a fixed share**: the best 20% of the edges;
# - **a connectivity cutoff**: :func:`~nx_backbone.select_threshold` finds the
#   strictest cutoff at which all characters are still connected.


def significant(G):
    n = G.number_of_nodes()
    H = nb.marginal_likelihood_filter(G)
    return nb.threshold_filter(H, "ml_pvalue", 0.05, mtc="bh", n_tests=n * (n - 1) // 2)


def fixed_share(G):
    H = nb.marginal_likelihood_filter(G)
    return nb.fraction_filter(H, "ml_pvalue", 0.20)


def connected(G):
    H = nb.marginal_likelihood_filter(G)
    cutoff = nb.select_threshold(H, "ml_pvalue")
    return nb.threshold_filter(H, "ml_pvalue", cutoff)


def largest_piece(H):
    return max(map(len, nx.connected_components(H)), default=0)


rules = {
    "Significance level": significant,
    "Fixed share": fixed_share,
    "Connectivity cutoff": connected,
}
print(f"{'':<22}{'edges':>6}{'largest p kept':>16}{'largest piece':>15}")
for name, rule in rules.items():
    H = rule(G)
    p_max = max(p for *_, p in H.edges(data="ml_pvalue"))
    print(f"{name:<22}{H.number_of_edges():>6}{p_max:>16.2g}{largest_piece(H):>15}")

# sphinx_gallery_start_ignore
_scored = nb.marginal_likelihood_filter(G)
_ranked = sorted(_scored.edges(data="ml_pvalue"), key=lambda e: e[2])
_growing = nx.Graph()
curve = [0.0]
for _u, _v, _ in _ranked:
    _growing.add_edge(_u, _v)
    curve.append(largest_piece(_growing) / n_nodes)
stops = {name: rule(G).number_of_edges() for name, rule in rules.items()}
cutoffs = {
    name: max(p for *_, p in rule(G).edges(data="ml_pvalue"))
    for name, rule in rules.items()
}
assert stops["Significance level"] < stops["Fixed share"] < stops["Connectivity cutoff"]
assert stops["Connectivity cutoff"] > 7 * stops["Significance level"]
assert cutoffs["Connectivity cutoff"] > 0.18
assert curve[stops["Connectivity cutoff"]] == 1.0
assert curve[stops["Connectivity cutoff"] - 1] < 1.0


def draw_ranking(mode):
    pal = style.palette(mode)
    fig, ax = plt.subplots(figsize=(4.9, 3.5), layout="constrained")
    ax.plot(range(len(curve)), curve, color=pal.kept, lw=1.8)
    # Label position (data coordinates) and whether a leader line is needed.
    where = {
        "Significance level": ((5, 0.60), True),
        "Fixed share": ((132, 0.09), True),
        "Connectivity cutoff": ((180, 0.88), False),
    }
    for name, k in stops.items():
        ax.scatter(
            k,
            curve[k],
            s=60,
            color=pal.kept,
            edgecolors=pal.surface,
            linewidths=1.5,
            zorder=3,
        )
        xy, leader = where[name]
        ax.text(
            *xy,
            f"{name}\n{k} edges,\np up to {cutoffs[name]:.2g}",
            va="center",
            fontsize=9,
            color=pal.ink,
        )
        if leader:
            end = (k, xy[1] - 0.12) if xy[0] < k else (xy[0] - 3, xy[1])
            ax.plot([k, end[0]], [curve[k], end[1]], color=pal.muted, lw=0.8, zorder=1)
    ax.set(
        xlim=(0, n_edges),
        ylim=(0, 1.04),
        xlabel="Edges kept, smallest p-value first",
        ylabel="Share of characters in the largest piece",
        title="One ranking, three places to stop",
    )
    ax.yaxis.set_major_formatter(lambda y, _: f"{y:.0%}")
    ax.grid(True, axis="y")
    return fig


figures.show(
    draw_ranking,
    "ranking",
    width=None,
    alt=(
        "A line that rises from left to right: the share of characters in the "
        f"largest connected piece as edges are added, from 0 to {n_edges}, "
        "smallest p-value first. Three points mark where the rules stop: "
        + "; ".join(
            f"{name.lower()} at {k} edges with {curve[k]:.0%} of the characters"
            for name, k in stops.items()
        )
        + "."
    ),
    caption=(
        "The same ranking, cut by three rules. To connect the last character, "
        "the connectivity cutoff accepts p-values up to "
        f"{cutoffs['Connectivity cutoff']:.2g}."
    ),
)
# sphinx_gallery_end_ignore

# %%
# The three numbers look alike in a methods section: "edges with p below x".
# They mean different things.
#
# - The **significance level** was fixed before we saw the data. It limits the
#   expected share of false edges among those kept, as far as the null model
#   fits.
# - The **fixed share** was our choice. It says nothing about any edge except
#   that others scored worse.
# - The **connectivity cutoff** was computed from the same p-values that it
#   then judges. **It is not a significance level**, although it is a number
#   between 0 and 1 compared with p-values. It controls no error rate, and
#   it would control none if it had come out at 0.01. A single character sets
#   it: the one whose best edge has the largest p-value.
#
# The connectivity rule works on any score. On the raw weights it is no help
# here, because some characters appear with others in one chapter only.
# Keeping them connected means keeping every edge:

t = nb.select_threshold(G, "weight", mode="above")
H = nb.threshold_filter(G, "weight", t, mode="above")
print(f"cutoff on the weights: {t:g}, which keeps {H.number_of_edges()} edges")

# sphinx_gallery_start_ignore
assert H.number_of_edges() == n_edges
# sphinx_gallery_end_ignore

# %%
# ``min_component=0.9`` asks for 90% of the largest piece instead of all of
# it, so that a few loosely attached nodes do not decide for the others.
#
# .. _bs-own:
#
# 2. Methods that choose their own size
# -------------------------------------
#
# Other methods have no cutoff to set. That does not make their size neutral.
# Each optimizes something, and the size follows from what it optimizes.
#
# - :func:`~nx_backbone.mdl_backbone` looks for the **shortest description**
#   of the weights. At each node it asks whether describing the heavy edges
#   apart from the others saves bits, and keeps the heavy ones if it does. It
#   needs counts.
# - :func:`~nx_backbone.edge_collapse_backbone` removes every edge that it can
#   without changing the **components and holes** of the network.
# - :func:`~nx_backbone.adaptive_flow_backbone` keeps the edges that carry
#   **flow** between all pairs of nodes at the least cost.


def shortest_description(G):
    return nb.boolean_filter(nb.mdl_backbone(G), "mdl_keep")


def same_holes(G):
    return nb.boolean_filter(nb.edge_collapse_backbone(G), "edge_collapse_keep")


def cheapest_flow(G):
    return nb.boolean_filter(nb.adaptive_flow_backbone(G), "adaptive_flow_keep")


rules |= {
    "Shortest description": shortest_description,
    "Components and holes": same_holes,
    "Flow": cheapest_flow,
}
backbones = {name: rule(G) for name, rule in rules.items()}
backbones = dict(sorted(backbones.items(), key=lambda kv: kv[1].number_of_edges()))
total = G.size(weight="weight")
print(f"{'':<22}{'edges':>6}{'share':>7}{'weight':>8}{'characters':>12}")
for name, H in backbones.items():
    touched = sum(d > 0 for _, d in H.degree())
    print(
        f"{name:<22}{H.number_of_edges():>6}{H.number_of_edges() / n_edges:>7.0%}"
        f"{H.size(weight='weight') / total:>8.0%}{touched:>12}"
    )

# sphinx_gallery_start_ignore
sizes = {name: H.number_of_edges() for name, H in backbones.items()}
_touched = {name: sum(d > 0 for _, d in H.degree()) for name, H in backbones.items()}
# The introduction quotes the range.
assert (min(sizes.values()), max(sizes.values()), n_edges) == (16, 175, 254)
assert min(sizes, key=sizes.get) == "Shortest description"
assert _touched["Shortest description"] == 12
assert backbones["Shortest description"].degree("Valjean") == 8
for _name in ["Components and holes", "Flow", "Connectivity cutoff"]:
    assert _touched[_name] == n_nodes and nx.is_connected(backbones[_name])
SHOWN = [
    "Shortest description",
    "Significance level",
    "Components and holes",
    "Connectivity cutoff",
]


def draw_networks(mode):
    pos = style.layout(G, "les_miserables")
    fig, axes = plt.subplots(2, 2, figsize=(5.4, 4.5), layout="constrained")
    for ax, name in zip(axes.flat, SHOWN):
        counts = style.draw_backbone(
            ax,
            G,
            backbones[name],
            pos,
            mode=mode,
            legend=False,
            node_size=20,
            kept_width=1.3,
        )
        ax.set_title(
            f"{name}\n{counts.edges_kept} edges, {counts.nodes_kept} nodes",
            fontsize=10,
        )
    fig.legend(handles=style.legend_handles(mode), loc="outside lower center", ncols=2)
    return fig


figures.show(
    draw_networks,
    "networks",
    fmt="png",
    width=None,
    thumbnail=True,
    alt=(
        "Four drawings of the Les Misérables network in the same layout, with "
        "the kept edges in solid blue over the removed ones in light gray: "
        + "; ".join(f"{name.lower()}, {sizes[name]} edges" for name in SHOWN)
        + ". The first two cover small parts of the network, the last two reach "
        "every character."
    ),
    caption=(
        "Four of the six backbones. The first two leave most characters "
        "without an edge; the other two reach all of them, one with "
        f"{sizes['Components and holes']} edges and one with "
        f"{sizes['Connectivity cutoff']}."
    ),
)
# sphinx_gallery_end_ignore

# %%
# The shortest description is the smallest. Its 16 edges join only 12
# characters, and half of them belong to Valjean, the protagonist: a node
# repays a separate description only if it has many edges with very uneven
# weights. It is a summary of where the weight is concentrated, not a map of
# the network.
#
# The two structural methods reach everybody by design. Even a tree that
# connects 77 characters needs 76 edges, so the size of such a backbone says
# more about the number of nodes than about the strength of its ties.
#
# .. _bs-nothing:
#
# 3. What each rule keeps when there is nothing to find
# -----------------------------------------------------
#
# A direct way to learn what a rule means is to give it a network without any
# structure. We take the same characters and deal out the same number of
# co-appearances at random: each one picks a pair with a chance proportional
# to the product of the two characters' totals. Popular characters still
# meet often, and no pair is special.


def shuffled_network(G, rng):
    """Deal the weight of G out again: every tie is due to chance."""
    nodes = list(G)
    strength = np.array([G.degree(v, weight="weight") for v in nodes], dtype=float)
    i, j = np.triu_indices(len(nodes), 1)
    chance = strength[i] * strength[j]
    counts = rng.multinomial(int(G.size(weight="weight")), chance / chance.sum())
    R = nx.Graph()
    R.add_nodes_from(nodes)
    R.add_weighted_edges_from(
        (nodes[a], nodes[b], int(w)) for a, b, w in zip(i, j, counts) if w > 0
    )
    return R


rng = np.random.default_rng(0)
shuffled = [shuffled_network(G, rng) for _ in range(20)]
nothing = {
    name: [rules[name](R).number_of_edges() for R in shuffled] for name in backbones
}
print(f"{'':<22}{'real':>6}{'shuffled, mean':>16}{'range':>12}")
for name, kept in nothing.items():
    span = f"{min(kept)} to {max(kept)}"
    real = backbones[name].number_of_edges()
    print(f"{name:<22}{real:>6}{np.mean(kept):>16.1f}{span:>12}")

null_edges = np.mean([R.number_of_edges() for R in shuffled])

# sphinx_gallery_start_ignore
assert max(nothing["Significance level"]) == 0
assert max(nothing["Shortest description"]) <= 6
for _name in ["Fixed share", "Connectivity cutoff", "Components and holes", "Flow"]:
    assert min(nothing[_name]) >= 60
assert null_edges > 1.7 * n_edges
assert np.mean(nothing["Fixed share"]) > sizes["Fixed share"]


def draw_nothing(mode):
    pal = style.palette(mode)
    orange = style.categorical(2, mode)[1]
    names = list(nothing)[::-1]
    fig, ax = plt.subplots(figsize=(4.9, 3.5), layout="constrained")
    for y, name in enumerate(names):
        kept = nothing[name]
        ax.plot([min(kept), max(kept)], [y, y], color=orange, lw=2, zorder=2)
        ax.scatter(
            np.mean(kept),
            y,
            s=48,
            marker="D",
            facecolors=pal.surface,
            edgecolors=orange,
            linewidths=1.5,
            zorder=3,
        )
        ax.scatter(
            sizes[name],
            y,
            s=60,
            color=pal.kept,
            edgecolors=pal.surface,
            linewidths=1.5,
            zorder=4,
        )
    ax.set_yticks(range(len(names)), names, fontsize=9)
    ax.tick_params(axis="y", length=0, labelcolor=pal.ink)
    ax.set(xlim=(-6, 195), ylim=(-0.6, len(names) - 0.4), xlabel="Edges kept")
    ax.grid(True, axis="x")
    fig.suptitle("The real network and shuffled ones", x=0.01, ha="left", fontsize=10)
    handles = [
        Line2D([], [], color=pal.kept, marker="o", ls="", ms=7, label="Les Misérables"),
        Line2D(
            [],
            [],
            color=orange,
            marker="D",
            mfc=pal.surface,
            mew=1.5,
            ms=6,
            lw=2,
            label="Shuffled (mean, range)",
        ),
    ]
    fig.legend(handles=handles, loc="outside lower center", ncols=2)
    return fig


figures.show(
    draw_nothing,
    "nothing_to_find",
    width=None,
    alt=(
        "A dot plot with one row per rule. A filled circle marks the edges kept "
        "of Les Misérables, a hollow diamond with a bar the mean and range over "
        f"{len(shuffled)} shuffled networks. "
        + " ".join(
            f"{name}: {sizes[name]} against {np.mean(kept):.0f}."
            for name, kept in nothing.items()
        )
    ),
    caption=(
        "Edges kept of the real network and of shuffled networks, in which "
        "every tie is due to chance. Only the significance level and the "
        "shortest description come down to zero or close to it."
    ),
)
# sphinx_gallery_end_ignore

# %%
# Only two of the six rules can answer "nothing here":
#
# - The **significance level** kept no edge in any shuffled network. That is
#   what it is for.
# - The **shortest description** kept a handful at most. It has no error rate
#   to promise, but a split must save more bits than it costs.
# - The other four returned full-sized backbones of pure chance. The fixed
#   share must, whatever the data. The connectivity cutoff and the two
#   structural methods keep what holds a network together, and a random
#   network has that too.
#
# So a large backbone from the last four is no evidence of strong ties. That
# is not a defect. A route map is useful whether or not any road is
# surprising. It is a defect only if the text then speaks of significant
# edges.
#
# One caution about the winner. The shuffled networks are drawn from the null
# model of the marginal likelihood filter, so they suit it. The real network
# does not follow that model: it has 254 edges, where the shuffled ones have
# far more, because co-appearances pile up on the same pairs. The 24
# significant edges are surprising *under that null model*, and another null
# would select others.
# :func:`~nx_backbone.check_null` makes this comparison for any network, and
# :doc:`Statistical null models side by side
# </auto_examples/statistical_nulls/plot_statistical_nulls>` compares the
# nulls themselves.

print(f"edges: {n_edges} real, {null_edges:.0f} on average when shuffled")

# %%
# .. _bs-close:
#
# 4. Which kept edges are close calls
# -----------------------------------
#
# Every rule draws a sharp line, and some edges lie next to it. If the
# weights are counts, :func:`~nx_backbone.bootstrap_support` shows which. It
# redraws every count from a Poisson distribution around the observed one,
# repeats the whole recipe, and reports for each edge the share of redraws in
# which it was kept. The recipe can be any function that flags edges, so the
# stopping rule is repeated too:


def flagged(rule):
    """Turn a rule into a scorer that flags the edges the rule keeps."""

    def scorer(G):
        H, kept = G.copy(), rule(G)
        for u, v, data in H.edges(data=True):
            data["rule_keep"] = kept.has_edge(u, v)
        return H

    return scorer


support = {}
print(f"{'':<22}{'kept':>5}{'mean support':>14}{'below one half':>16}")
for name in [
    "Shortest description",
    "Significance level",
    "Components and holes",
    "Connectivity cutoff",
]:
    H = nb.bootstrap_support(
        G, flagged(rules[name]), key="rule_keep", n_resamples=100, seed=0
    )
    support[name] = H
    values = [
        s for u, v, s in H.edges(data="bootstrap_support") if H[u][v]["rule_keep"]
    ]
    close = sum(s < 0.5 for s in values)
    print(f"{name:<22}{len(values):>5}{np.mean(values):>14.2f}{close:>16}")

# sphinx_gallery_start_ignore


def _split(name):
    H = support[name]
    kept, dropped = [], []
    for u, v, d in H.edges(data=True):
        row = (d["bootstrap_support"], f"{u}, {v}", d["weight"])
        (kept if d["rule_keep"] else dropped).append(row)
    return sorted(kept, reverse=True), sorted(dropped, reverse=True)


_mdl_kept, _mdl_dropped = _split("Shortest description")
_sig_kept, _sig_dropped = _split("Significance level")
_mean = {name: np.mean([s for s, *_ in _split(name)[0]]) for name in support}
n_firm = sum(s >= 0.5 for s, *_ in _mdl_kept)
assert (
    _mean["Shortest description"]
    < 0.4
    < 0.5
    < min(v for k, v in _mean.items() if k != "Shortest description")
)
assert n_firm == 3
assert {frozenset(name.split(", ")) for _, name, _ in _mdl_kept[:3]} == {
    frozenset(("Valjean", "Cosette")),
    frozenset(("Cosette", "Marius")),
    frozenset(("Valjean", "Javert")),
}
assert sum(s < 0.5 for s, *_ in _sig_kept) <= 3
near_misses = [row for row in _sig_dropped if row[0] >= 0.5]
_students = {
    "Tholomyes", "Listolier", "Fameuil", "Blacheville",
    "Favourite", "Dahlia", "Zephine", "Fantine",
}  # fmt: skip
_circle = backbones["Significance level"].subgraph(_students)
assert [w for *_, w in _circle.edges(data="weight")] == [5]
assert len(near_misses) >= 3
assert sum(set(name.split(", ")) <= _students for _, name, _ in near_misses) >= 3
rows = _mdl_kept + [row for row in _mdl_dropped if row[0] >= _mdl_kept[-1][0]]
rows.sort()


def draw_support(mode):
    pal = style.palette(mode)
    kept_names = {name for _, name, _ in _mdl_kept}
    fig, ax = plt.subplots(figsize=(4.9, 0.235 * len(rows) + 1.3), layout="constrained")
    ax.axvline(0.5, color=pal.muted, lw=0.9, ls=(0, (3, 2)), zorder=1)
    for y, (s, name, _) in enumerate(rows):
        kept = name in kept_names
        ax.plot([0, s], [y, y], color=pal.hairline, lw=1.5, zorder=1)
        ax.scatter(
            s,
            y,
            s=46,
            facecolors=pal.kept if kept else pal.surface,
            edgecolors=pal.surface if kept else pal.muted,
            linewidths=1.3,
            zorder=3,
        )
    ax.set_yticks(
        range(len(rows)), [f"{name} ({w})" for _, name, w in rows], fontsize=8.5
    )
    ax.tick_params(axis="y", length=0, labelcolor=pal.ink)
    ax.set(xlim=(0, 1.02), ylim=(-0.7, len(rows) - 0.3))
    ax.set_xlabel("Share of redraws that keep the edge")
    ax.grid(True, axis="x")
    fig.suptitle(
        "Support of the shortest-description edges", x=0.01, ha="left", fontsize=10
    )
    dot = {"marker": "o", "ls": "", "ms": 7}
    handles = [
        Line2D([], [], color=pal.kept, label="Kept", **dot),
        Line2D([], [], mfc=pal.surface, mec=pal.muted, mew=1.3, label="Dropped", **dot),
    ]
    fig.legend(handles=handles, loc="outside lower center", ncols=2)
    return fig


figures.show(
    draw_support,
    "support",
    width=None,
    alt=(
        "A dot plot of bootstrap support, one row per pair of characters with "
        f"the pair's weight. Of the {len(_mdl_kept)} edges in the backbone, "
        f"{n_firm} were kept in at least half of the redraws: "
        + ", ".join(f"{name} ({s:.2f})" for s, name, _ in _mdl_kept[:n_firm])
        + f". The others lie between {_mdl_kept[-1][0]:.2f} and "
        f"{_mdl_kept[n_firm][0]:.2f}, among {len(rows) - len(_mdl_kept)} dropped "
        "edges shown as hollow dots."
    ),
    caption=(
        "The edges of the shortest description, with their weights, and the "
        "dropped edges with at least as much support as the weakest of them. "
        f"Only {n_firm} of {len(_mdl_kept)} survive half of the redraws."
    ),
)
# sphinx_gallery_end_ignore

# %%
# The smallest backbone is the least stable one. Only three of its edges, the
# ties that join Cosette with Valjean and with Marius, and Valjean with
# Javert, are kept in at least half of the redraws. The other 13 depend on a
# few chapters more or less, and some dropped edges had as much support. Rely
# on the three and treat the rest as examples.
#
# The significant edges are much steadier. Their close calls are on the other
# side of the line. These are the edges that the rule dropped, but kept in at
# least half of the redraws:

H = support["Significance level"]
for u, v, data in H.edges(data=True):
    if not data["rule_keep"] and data["bootstrap_support"] >= 0.5:
        print(f"{u} and {v}: weight {data['weight']}, {data['bootstrap_support']:.2f}")

# %%
# Most of them belong to one circle, the four students and their girlfriends
# of 1817. The backbone holds a single tie of that circle, with a weight of 5,
# and leaves out the others, many with a weight of 4. That is a difference of
# one chapter, so do not read anything into it.
#
# Three limits. The support measures how much a backbone depends on chance in
# the counts. It is not the probability that a tie is real. It is not
# comparable between rules either: a rule that keeps every edge supports them
# all. And it is too high for the edges that were kept, which were kept
# partly because their counts happened to be large.
#
# .. _bs-choose:
#
# 5. Which rule to use, and what to call it
# -----------------------------------------
#
# Choose the rule from the sentence you want to write.
#
# .. list-table::
#    :header-rows: 1
#    :widths: 34 28 38
#
#    * - You want to say
#      - Use
#      - Report it as
#    * - "These ties are stronger than chance."
#      - A level fixed in advance, with a correction
#      - Significant at that level, under the named null model
#    * - "This is the skeleton that holds the network together."
#      - :func:`~nx_backbone.select_threshold`, or a structural method
#      - A connectivity or structural criterion, never significance
#    * - "The weight is concentrated here."
#      - :func:`~nx_backbone.mdl_backbone`, on counts
#      - The shortest description; no error rate
#    * - "These networks are compared at the same density."
#      - A fixed share
#      - The share, and why that share
#
# If you have no such sentence yet, start with the significance level. It is
# the only rule here that can both find nothing and say how often it is wrong,
# provided that its null model fits.
# If it leaves too little for the analysis you planned, do not raise the level
# until the picture looks right. Say that few ties are significant, and use a
# structural method for the part of the analysis that needs a connected
# network.
#
# Whichever you choose, report the number of edges, the rule and the reason,
# and repeat the main result with a second rule. A finding that holds at 24
# edges and at 175 hardly depends on where you stopped.
#
# Where next
# ----------
#
# - :doc:`What should survive?
#   </auto_examples/what_survives/plot_what_survives>` chooses a backbone by
#   the property it must preserve.
# - :doc:`Comparing, validating, and reporting backbones
#   </auto_examples/validation/plot_compare_validate_report>` shows how the
#   level and the correction trade one kind of error for another.
#
# References
# ----------
#
# - Benjamini, Y., & Hochberg, Y. (1995). Controlling the false discovery
#   rate: a practical and powerful approach to multiple testing. *Journal of
#   the Royal Statistical Society: Series B*, 57(1), 289-300.
# - Boissonnat, J.-D., & Pritam, S. (2020). Edge collapse and persistence of
#   flag complexes. *36th International Symposium on Computational Geometry
#   (SoCG 2020)*, LIPIcs 164, 19:1-19:15.
#   https://doi.org/10.4230/LIPIcs.SoCG.2020.19
# - Bordier, C., Nicolini, C., & Bifone, A. (2017). Graph analysis and
#   modularity of brain functional connectivity networks: Searching for the
#   optimal threshold. *Frontiers in Neuroscience*, 11, 441.
#   https://doi.org/10.3389/fnins.2017.00441
# - Dianati, N. (2016). Unwinding the hairball graph: Pruning algorithms for
#   weighted complex networks. *Physical Review E*, 93, 012304.
#   https://doi.org/10.1103/PhysRevE.93.012304
# - Katifori, E., Szöllősi, G. J., & Magnasco, M. O. (2010). Damage and
#   fluctuations induce loops in optimal transport networks. *Physical
#   Review Letters*, 104, 048704.
# - Kirkley, A. (2025). Fast nonparametric inference of network backbones for
#   weighted graph sparsification. *Physical Review X*, 15, 031013.
#   https://doi.org/10.1103/4pg6-mtmt
# - Rosvall, M., & Bergstrom, C. T. (2010). Mapping change in large networks.
#   *PLoS ONE*, 5(1), e8694.
