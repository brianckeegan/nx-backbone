"""
.. _tutorial-statistical-nulls:

Statistical null models side by side
====================================

Two friends look at the same network and test whether an edge is heavier than chance would
make it.  One says yes, the other says no, and both calculated correctly.  This happens
because "chance" can mean several things.

A **null model** defines it: it describes how the weights would be spread if nothing
interesting were going on.  An edge whose weight would be very unlikely under
the null model gets a small **p-value** and is kept in the **backbone**, the
sparse subgraph of edges that survive.  Choose another null model, and other edges survive.

nx-backbone has several null models.  This tutorial runs those that need
nothing but the network on the same graph, and compares the results:

1. what each null model holds fixed, and which methods have none;
2. whether a method does more than keep the heaviest edges;
3. which backbones contain which, and what each one preserves;
4. why several of them call most edges of a **sparse** network significant,
   and what to do about it;
5. edges that are significantly *weak*, and how ties are signed;
6. how to choose.

A second page, :ref:`tutorial-adapting-nulls`, is about changing a null
model: the count unit, transformed weights, known groups, and distances or
other facts about pairs of nodes.

Every number below is computed when the documentation is built.  For the
calls themselves, method by method, see the short how-to tutorial
:doc:`/tutorials/statistical_backbone`.

.. admonition:: In short

   - **Which edges are heavy for their own nodes?** Use the disparity filter. Do not
     count on it where the nodes have one or two edges: it :ref:`misses planted edges
     there <sn-count-pairs>`.
   - **Which pairs interact more than their activity explains?** Use the marginal
     likelihood filter, with ``mtc="bh"`` and ``n_tests=`` the number of pairs. Do not
     use a plain 0.05 on a sparse network: most edges :ref:`pass with nothing to find
     <sparse-networks>`.
   - **Does only the order of a node's weights mean anything?** Use LANS. Do not use
     it on many tied weights, where it keeps :ref:`nearly every edge
     <sparse-networks>`.
   - **Should the number of edges of each node be explained too?** Use the ECM, but
     not on a sparse network, where it :ref:`loses the planted edges <sn-count-pairs>`
     after a correction.
   - :ref:`The last section <sn-choose>` has the full advice, and
     :doc:`/user_guide/choosing_method` includes methods without a null model.
"""

# sphinx_gallery_thumbnail_path = "_static/example_figures/statistical_nulls/thumbnail.png"

# %%
# The network
# -----------
#
# The example is the Les Misérables co-appearance network that ships with
# NetworkX: 77 characters, joined by an edge when they appear together, with
# an integer **weight** that counts how often they do.  It is small enough
# to draw, and its weights are counts, which some of the null models need.
#
# A node's **degree** is its number of edges and its **strength** is the sum
# of their weights.  The significance level (**alpha**) is 0.05, at first
# without a multiple-testing correction, so that the backbones are
# comparable with the uncorrected comparison of Yassin et al. (2025).  The
# section on :ref:`sparse networks <sparse-networks>` shows what that costs.

from itertools import pairwise

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import NullLocator, PercentFormatter
from scipy.stats import spearmanr

import nx_backbone as nb

# sphinx_gallery_start_ignore
# isort: split
from _figures import style
from _figures.tutorial import TutorialFigures

# Figures are saved as light and dark SVG pairs by the docs' tutorial figure
# helper (docs/_figures/tutorial.py), and the page shows the one that matches
# the reader's theme.
figures = TutorialFigures("statistical_nulls")
# sphinx_gallery_end_ignore

G = nx.les_miserables_graph()
ALPHA = 0.05
print(
    f"{G.number_of_nodes()} nodes, {G.number_of_edges()} edges, "
    f"weights from {min(w for *_, w in G.edges(data='weight'))} "
    f"to {max(w for *_, w in G.edges(data='weight'))}"
)

# %%
# What each null model holds fixed
# --------------------------------
#
# The scorers differ in what they hold fixed when they describe a network
# without structure.  A *local* null model tests an edge from one endpoint
# at a time; a *global* one compares it with the whole network; the rest
# look at both endpoints at once.
#
# .. list-table::
#    :header-rows: 1
#    :widths: 18 52 30
#
#    * - Method
#      - The null model, in one sentence
#      - Conditions on
#    * - :func:`~nx_backbone.disparity_filter`
#        (Serrano et al., 2009)
#      - Each node splits its strength over its edges at random, every share
#        equally likely.
#      - Each endpoint's strength and degree, one endpoint at a time (local).
#    * - :func:`~nx_backbone.polya_filter`
#        (Marcaccioli & Livan, 2019)
#      - Each node hands out its strength one unit at a time through a
#        self-reinforcing urn, so weight attracts more weight.
#      - Each endpoint's strength and degree (local), plus one reinforcement
#        parameter for the whole network.
#    * - :func:`~nx_backbone.gloss_filter`
#        (Radicchi et al., 2011)
#      - The edges stay where they are and every edge draws its weight from
#        the network's own weight distribution.
#      - The global weight distribution, and both endpoints' degree and
#        strength.
#    * - :func:`~nx_backbone.noise_corrected_filter`
#        (Coscia & Neffke, 2017)
#      - Weights are noisy counts, and a pair's expected weight grows with
#        both endpoints' strengths.
#      - Both endpoints' strengths jointly, and the total weight.
#    * - :func:`~nx_backbone.marginal_likelihood_filter`
#        (Dianati, 2016)
#      - Every unit of weight picks its two endpoints at random, in proportion
#        to their strengths.
#      - Both endpoints' strengths jointly, and the total weight.
#    * - :func:`~nx_backbone.hypergeometric_filter`
#        (Casiraghi et al., 2017)
#      - The same, but the units are drawn without replacement and, here, no
#        node can pick itself.
#      - Both endpoints' strengths jointly, and the total weight; with
#        ``groups=``, the total weight between every two groups.
#    * - :func:`~nx_backbone.ecm_filter`
#        (Gemmetto et al., 2017)
#      - The most random (maximum-entropy) integer-weighted graph whose
#        expected degrees and strengths match the observed ones.
#      - Every node's degree and strength at once.
#    * - :func:`~nx_backbone.lans_filter`
#        (Foti et al., 2011)
#      - No parametric model: an edge is compared with the other weights of
#        the same node.
#      - The empirical distribution (empirical CDF) of each endpoint's
#        weights.
#
# Two more null models need something that this network does not have:
#
# - :func:`~nx_backbone.covariate_filter` also holds fixed the effect of
#   facts about each pair of nodes, such as their distance.  It is on
#   :ref:`the second page <tutorial-adapting-nulls>`.
# - :func:`~nx_backbone.direction_filter` needs a directed network.  It takes
#   the total weight between two nodes as given and tests how it splits
#   between the two directions, so a heavy edge that is returned in
#   proportion is not significant, and a light one can be.
#
# Two methods in the same module have *no* null model.
# :func:`~nx_backbone.mdl_backbone` keeps the split of the weights that takes
# the fewest bits to describe, and
# :func:`~nx_backbone.multiple_linkage_analysis` keeps the number of edges
# that best fits an even split of the node's weight.  Both describe the
# weights that are there and choose how many edges to keep.  Neither says how
# often chance would do as well, so there is no p-value, no alpha and no
# error rate to report.
#
# The formulas are in each function's API page.  The disparity, Pólya and
# LANS filters test an edge from each endpoint and keep the *smaller*
# p-value, so an edge needs to stand out at only one of its ends.  (That
# makes them reject more often than alpha even when their null model is true;
# see :doc:`/user_guide/weight_transforms`.)
#
# Every scorer returns a copy of the graph with a p-value on each edge, and
# :func:`~nx_backbone.threshold_filter` keeps the edges below alpha.

METHODS = {
    "Disparity": (nb.disparity_filter, "disparity_pvalue"),
    "Pólya": (nb.polya_filter, "polya_pvalue"),
    "GloSS": (nb.gloss_filter, "gloss_pvalue"),
    "Noise-corrected": (nb.noise_corrected_filter, "nc_pvalue"),
    "MLF": (nb.marginal_likelihood_filter, "ml_pvalue"),
    "Hypergeometric": (nb.hypergeometric_filter, "hypergeometric_pvalue"),
    "ECM": (nb.ecm_filter, "ecm_pvalue"),
    "LANS": (nb.lans_filter, "lans_pvalue"),
}

scored = {name: score(G) for name, (score, _) in METHODS.items()}
backbones = {
    name: nb.threshold_filter(scored[name], attr, ALPHA, include_all_nodes=False)
    for name, (_, attr) in METHODS.items()
}


def table(header, rows):
    """Print rows as an aligned plain-text table."""
    rows = [[str(c) for c in row] for row in [header, *rows]]
    widths = [max(len(r[i]) for r in rows) for i in range(len(header))]
    for k, row in enumerate(rows):
        print("  ".join(c.ljust(w) for c, w in zip(row, widths)).rstrip())
        if k == 0:
            print("  ".join("-" * w for w in widths))


table(
    ["Method", "Edges kept", "Nodes kept"],
    [
        [name, bb.number_of_edges(), bb.number_of_nodes()]
        for name, bb in backbones.items()
    ],
)

# sphinx_gallery_start_ignore
_size = {name: bb.number_of_edges() for name, bb in backbones.items()}
assert min(_size, key=_size.get) == "GloSS"
assert _size["Noise-corrected"] == _size["MLF"] == max(_size.values())
assert 0.4 < _size["MLF"] / G.number_of_edges() < 0.6
assert set(backbones["Noise-corrected"].edges()) == set(backbones["MLF"].edges())
_hyper, _mlf = (
    {frozenset(e) for e in backbones[name].edges()}
    for name in ("Hypergeometric", "MLF")
)
assert _hyper < _mlf and len(_hyper) > 0.95 * len(_mlf)
# sphinx_gallery_end_ignore

# %%
# The strictest backbone keeps a handful of edges and the most permissive
# keeps about half of the network.  Three of the methods are nearly the
# same: the noise-corrected, marginal likelihood and hypergeometric filters
# share a null model in which every unit of weight picks a pair in
# proportion to both endpoints' strengths.  On this network the first two
# keep the same edges, and the third, which rules out self-loops, keeps all
# but a few of them.  (The noise-corrected filter adds a score and its
# standard deviation, which the paper thresholds with a rule that keeps far
# more edges; see the Notes of :func:`~nx_backbone.noise_corrected_filter`
# for why its default p-value is the binomial one.)  The figure draws every
# backbone on the same layout.


# sphinx_gallery_start_ignore
def draw_overview(mode):
    p = style.palette(mode)
    pos = style.layout(G, "les_miserables")
    fig, axes = plt.subplots(3, 3, figsize=(7.8, 7.6))
    for ax, name in zip(axes.flat, METHODS):
        counts = style.draw_backbone(
            ax, G, backbones[name], pos, mode=mode, legend=False, title=name
        )
        ax.text(
            0.0,
            -0.02,
            counts.short,
            transform=ax.transAxes,
            va="top",
            color=p.muted,
            fontsize=8,
        )
    key = axes.flat[-1]
    key.set_axis_off()
    key.legend(handles=style.legend_handles(mode), loc="center left")
    fig.tight_layout()
    return fig


figures.show(
    draw_overview,
    "nulls_overview",
    thumbnail=True,
    # Backbone nodes are dark blue in the light theme, light blue in the dark.
    alt=lambda mode: (
        f"{len(METHODS)} small network drawings of Les Misérables on one shared "
        "layout, one per statistical method. Kept edges are drawn as solid blue lines "
        "over the faint gray original; backbone nodes are "
        f"{'dark' if mode == 'light' else 'light'} blue and dropped nodes gray. "
        "Each panel's caption gives its edge and node counts."
    ),
    caption=(
        f"The backbones at alpha = {ALPHA}, without a correction, drawn over the "
        "original network (kept edges solid, removed edges faint; counts under each "
        "panel)."
    ),
)
# sphinx_gallery_end_ignore


# %%
# P-value against weight
# ----------------------
#
# If a method keeps the same edges as a simple cutoff, you do not need the method. A
# global weight threshold keeps every edge heavier than some cut-off.  A statistical
# method is worth its extra assumptions only if it does something else, for example
# keeping a light edge of a node that has little weight to give, or dropping a heavy
# edge between two hubs that would be heavy anyway.
#
# To check this, plot each edge's p-value against its weight, and summarize
# the relation with **Spearman's rank correlation** (rho), which is -1 when
# the p-value falls whenever the weight rises.  Yassin et al. (2025) made
# the same comparison over 27 real networks.

weights = np.array([w for *_, w in G.edges(data="weight")], dtype=float)
pvals = {
    name: np.array([scored[name][u][v][attr] for u, v in G.edges()])
    for name, (_, attr) in METHODS.items()
}
rho = {name: spearmanr(weights, pv).statistic for name, pv in pvals.items()}
table(
    ["Method", "Spearman rho (p-value vs weight)"],
    [[name, f"{rho[name]:+.2f}"] for name in sorted(rho, key=rho.get)],
)

# sphinx_gallery_start_ignore
assert all(rho[n] < -0.75 for n in ("Disparity", "Pólya", "GloSS"))
JOINT = ("Noise-corrected", "MLF", "Hypergeometric")
assert all(-0.75 < rho[n] < -0.5 for n in JOINT)
assert all(rho[n] > -0.5 for n in ("ECM", "LANS"))
# sphinx_gallery_end_ignore

# %%
# The weights are small integers, so the points are jittered a little to
# the left and right.  P-values below one in a million are drawn at the
# bottom edge.

P_FLOOR = 1e-6
jitter = weights * np.exp(np.random.default_rng(0).uniform(-0.08, 0.08, weights.size))


# sphinx_gallery_start_ignore
def draw_scatter(mode):
    p = style.palette(mode)
    fig, axes = plt.subplots(3, 3, figsize=(7.8, 7.4), sharex=True, sharey=True)
    for ax, name in zip(axes.flat, METHODS):
        pv = np.clip(pvals[name], P_FLOOR, 1.0)
        kept = pvals[name] < ALPHA
        ax.scatter(
            jitter[~kept],
            pv[~kept],
            s=14,
            facecolors="none",
            edgecolors=p.muted,
            linewidths=0.6,
            alpha=0.7,
        )
        ax.scatter(
            jitter[kept], pv[kept], s=18, c=p.kept, edgecolors=p.surface, linewidths=0.5
        )
        ax.axhline(ALPHA, color=p.ink, lw=0.75, ls=(0, (3, 2)))
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_title(name)
        ax.text(
            1.0,
            1.0,
            f"rho = {rho[name]:+.2f}",
            transform=ax.transAxes,
            ha="right",
            va="bottom",
            color=p.muted,
            fontsize=8.5,
        )
        ax.grid(True)
    for ax in axes.flat:
        ax.xaxis.set_minor_locator(NullLocator())
        ax.yaxis.set_minor_locator(NullLocator())
    axes[0, 0].set_ylim(P_FLOOR / 3, 3)
    axes[0, 0].set_yticks([1e-6, 1e-4, 1e-2, 1], ["≤1e-6", "1e-4", "0.01", "1"])
    axes[0, 0].set_xticks([1, 3, 10, 30], ["1", "3", "10", "30"])
    key = axes.flat[-1]
    key.set_axis_off()
    key.legend(
        handles=[
            Line2D(
                [],
                [],
                marker="o",
                ls="",
                color=p.kept,
                markeredgecolor=p.surface,
                label="Kept (p < 0.05)",
            ),
            Line2D(
                [],
                [],
                marker="o",
                ls="",
                markerfacecolor="none",
                markeredgecolor=p.muted,
                label="Removed",
            ),
            Line2D([], [], color=p.ink, lw=0.75, ls=(0, (3, 2)), label="alpha = 0.05"),
        ],
        loc="center left",
    )
    fig.supxlabel("Edge weight (co-appearances, log scale)", fontsize=9)
    fig.supylabel("p-value (log scale)", fontsize=9)
    fig.tight_layout()
    return fig


figures.show(
    draw_scatter,
    "nulls_pvalue_weight",
    alt=(
        f"{len(METHODS)} scatter plots, one per method, of edge p-value (log scale, "
        "vertical) against edge weight (log scale, horizontal), with a dashed "
        f"line at alpha = {ALPHA}. Kept edges are filled blue dots and removed "
        "edges hollow gray circles. Each panel states its Spearman correlation."
    ),
    caption=(
        "Each edge's p-value against its weight.  Filled dots are kept, hollow "
        "circles removed; rho is the Spearman rank correlation printed above."
    ),
)
# sphinx_gallery_end_ignore

# %%
# The disparity, Pólya and GloSS p-values follow the weight closely: on this
# network these methods behave much like a weight threshold, with the cut-off
# set by each node's share or by the global weight distribution.  The ECM and
# LANS p-values are only loosely related to the weight: those methods keep
# many light edges and drop some heavy ones, because they judge a weight
# against what the endpoints' degrees and strengths (or the node's other
# weights) lead one to expect.  The noise-corrected, marginal likelihood and
# hypergeometric p-values sit in between: they also judge a weight against
# its endpoints' strengths, yet the heaviest edges still tend to be the most
# significant.
#
# Yassin et al. (2025) report that, across their 27 networks, the Pólya
# filter's p-values are nearly uncorrelated with weight; on Les Misérables
# they are not, so check your own data.

# %%
# Overlap, and what each backbone preserves
# -----------------------------------------
#
# The methods may find *different* edges, or the same edges with a stricter
# or looser cut-off.  The **overlap** of backbone A with backbone B shows
# which: it is the share of A's edges that B also keeps.  It is 1 when A is
# nested inside B, and it is not symmetric: a small backbone can lie inside a
# large one but not the other way round.

order = sorted(METHODS, key=lambda name: backbones[name].number_of_edges())
edge_sets = {name: {frozenset(e) for e in backbones[name].edges()} for name in METHODS}
overlap = np.array(
    [
        [len(edge_sets[a] & edge_sets[b]) / max(len(edge_sets[a]), 1) for b in order]
        for a in order
    ]
)


# sphinx_gallery_start_ignore
def draw_overlap(mode):
    p = style.palette(mode)
    fig, ax = plt.subplots(figsize=(7.0, 5.6))
    im = ax.imshow(overlap, cmap=style.sequential_cmap(mode), vmin=0, vmax=1)
    for i in range(len(order)):
        for j in range(len(order)):
            value = overlap[i, j]
            ax.text(
                j,
                i,
                f"{value:.2f}",
                ha="center",
                va="center",
                fontsize=8.5,
                color=p.surface if value >= 0.5 else p.ink,
            )
    ax.set_xticks(range(len(order)), order, rotation=30, ha="right")
    ax.set_yticks(
        range(len(order)),
        [f"{name} ({len(edge_sets[name])})" for name in order],
    )
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_ylabel("Backbone A (edges kept)")
    ax.set_xlabel("Backbone B")
    ax.set_title("Share of A's edges that B also keeps")
    bar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    bar.outline.set_visible(False)
    bar.ax.tick_params(length=0)
    fig.tight_layout()
    return fig


figures.show(
    draw_overlap,
    "nulls_overlap",
    width="85%",
    alt=lambda mode: (
        f"A {len(order)} by {len(order)} heatmap. Rows and columns are the methods, "
        "ordered from the smallest backbone to the largest; each cell is "
        "labeled with the share of the row backbone's edges that the column "
        "backbone also keeps, "
        f"{'darker' if mode == 'light' else 'lighter'} for higher shares."
    ),
    caption=(
        "Overlap between backbones, smallest backbone first.  Read along a row: "
        "the share of that backbone's edges found in each other backbone."
    ),
)
# sphinx_gallery_end_ignore

# %%
# The three small backbones (GloSS, disparity and Pólya) lie entirely inside
# the noise-corrected and marginal likelihood backbones: on this network
# those methods agree on the strongest edges and differ in how many more
# they keep.
#
# Yassin et al. (2025) found a hierarchy of this kind across their networks
# without correction, "GloSS ⊂ NC ⊂ PF ⊂ LANS ⊂ MLF", with mean overlaps of
# 76%, 91%, 95% and 92% along the chain (their Fig 4).  Here is the same
# chain on Les Misérables:

PAPER_CHAIN = [  # Yassin et al. (2025), Fig 4 text, no correction
    ("GloSS", "Noise-corrected", 0.76),
    ("Noise-corrected", "Pólya", 0.91),
    ("Pólya", "LANS", 0.95),
    ("LANS", "MLF", 0.92),
]
table(
    ["A", "B", "Overlap of A in B here", "Mean in Yassin et al."],
    [
        [a, b, f"{overlap[order.index(a), order.index(b)]:.2f}", f"{paper:.2f}"]
        for a, b, paper in PAPER_CHAIN
    ],
)

# sphinx_gallery_start_ignore
for _small in ("GloSS", "Disparity", "Pólya"):
    for _big in ("Noise-corrected", "MLF"):
        assert edge_sets[_small] <= edge_sets[_big], (_small, _big)
assert overlap[order.index("Noise-corrected"), order.index("Pólya")] < 0.5
assert len(edge_sets["Noise-corrected"]) > 5 * len(edge_sets["Pólya"])
# sphinx_gallery_end_ignore

# %%
# The chain breaks at its second step: the noise-corrected backbone is far
# larger than the Pólya backbone here, so most of its edges cannot be in it.
# A mean over 27 networks says little about any one of them, so check a
# published hierarchy on your own network, which takes one line with Python
# sets.
#
# A backbone can also distort the original **weight distribution**, for
# example by keeping only its heavy tail, and the **degree distribution**,
# by keeping only the hubs.  The two-sample **Kolmogorov-Smirnov (KS)
# distance** measures each change: it is the largest gap between the two
# cumulative distributions, from 0 (identical) to 1 (no overlap).
# :func:`~nx_backbone.ks_weight` and :func:`~nx_backbone.ks_degree` compute
# them.  The degrees here are those of the nodes each backbone keeps, so
# dropped nodes do not count as degree 0.

preserved = {
    name: {
        "edges": nb.edge_fraction(G, bb),
        "weight": nb.weight_fraction(G, bb),
        "ks_weight": nb.ks_weight(G, bb),
        "ks_degree": nb.ks_degree(G, bb),
    }
    for name, bb in backbones.items()
}
table(
    ["Method", "Edge share", "Weight share", "KS weights", "KS degrees"],
    [
        [
            name,
            f"{m['edges']:.2f}",
            f"{m['weight']:.2f}",
            f"{m['ks_weight']:.2f}",
            f"{m['ks_degree']:.2f}",
        ]
        for name, m in ((n, preserved[n]) for n in order)
    ],
)

# sphinx_gallery_start_ignore
_ksw = {n: m["ks_weight"] for n, m in preserved.items()}
_ksd = {n: m["ks_degree"] for n, m in preserved.items()}
assert set(sorted(_ksd, key=_ksd.get)[:3]) == set(JOINT)
assert max(_ksw["LANS"], _ksw["ECM"]) < min(_ksw[n] for n in JOINT)
assert _ksd["ECM"] > _ksd["MLF"]
_ratio = {n: m["weight"] / m["edges"] for n, m in preserved.items()}
assert max(_ratio["LANS"], _ratio["ECM"]) < _ratio["MLF"]
assert all(_ksw[n] > 0.5 and _ksd[n] > 0.5 for n in ("GloSS", "Disparity", "Pólya"))
assert backbones["ECM"].number_of_nodes() < backbones["MLF"].number_of_nodes()
# sphinx_gallery_end_ignore

# %%
# Size explains part of this.  The small backbones keep only heavy edges
# between a few characters, so both of their distributions change a lot, and
# the three largest keep the degree distribution best.  But the ECM and
# LANS, with fewer edges, keep the weight distribution better than those
# three, because the edges they keep are lighter on average (their share of
# the weight is closer to their share of the edges).  On so small a network
# the KS distance is coarse: read it as a description of this graph, not as
# a ranking of methods.

# %%
# .. _sparse-networks:
#
# Sparse networks: most edges look significant
# --------------------------------------------
#
# Every backbone so far used p < 0.05.  For four of these null models that is not a
# strict test, and in a sparse network most edges pass it.
#
# To see this, simulate a network in which there is nothing to find: 150 people, some
# more active than others, make 150 calls, and each call picks its two ends at random
# in proportion to their activity.  This is the null model of the marginal likelihood
# filter, so a good test should keep almost nothing.


def random_calls(calls, n=150, seed=0, planted=0, extra=8):
    """Calls between random pairs; *planted* pairs get *extra* calls more."""
    rng = np.random.default_rng(seed)
    activity = rng.lognormal(0, 0.5, n)
    u, v = np.triu_indices(n, k=1)
    chance = activity[u] * activity[v]
    counts = rng.multinomial(calls, chance / chance.sum())
    called = np.flatnonzero(counts)
    special = rng.choice(called, planted, replace=False)
    counts[special] += extra
    H = nx.Graph()
    H.add_nodes_from(range(n))
    for k in called:
        H.add_edge(
            int(u[k]), int(v[k]), weight=int(counts[k]), planted=bool(k in special)
        )
    return H


quiet = random_calls(calls=150)
weight_one = sum(w == 1 for *_, w in quiet.edges(data="weight"))
pairs = quiet.number_of_nodes() * (quiet.number_of_nodes() - 1) // 2
print(
    f"{quiet.number_of_edges()} edges among {pairs} pairs; {weight_one} have weight 1"
)
rows = []
for name, (score, attr) in METHODS.items():
    p = [x for *_, x in score(quiet).edges(data=attr)]
    rows.append([name, sum(x < ALPHA for x in p), f"{np.mean(np.less(p, ALPHA)):.0%}"])
table(["Method", "Edges with p < 0.05", "Share"], rows)

# sphinx_gallery_start_ignore
_quiet = {row[0]: row[1] / quiet.number_of_edges() for row in rows}
PAIRWISE = [*JOINT, "ECM"]
assert min(_quiet[n] for n in PAIRWISE) > 0.6
assert max(_quiet[n] for n in ("Disparity", "Pólya", "GloSS")) == 0
assert _quiet["LANS"] > 0.9
assert weight_one > 0.95 * quiet.number_of_edges()
# sphinx_gallery_end_ignore

# %%
# Nearly every edge is a single call, yet the noise-corrected, marginal likelihood,
# hypergeometric and ECM filters give most of them p < 0.05.  The p-values are not
# wrong, but they answer a question that you did not ask.
#
# Think of a lottery.  The probability that your neighbor wins is tiny.  But if you
# visit only the winners, each of them had a tiny probability, and none of them is
# special, because somebody always wins.  Here the "winners" are the pairs with a
# call.  The p-values are probabilities over **all pairs of nodes**: each says how
# often *this pair* would have at least one call, which is rare for almost any two
# people.  But the network lists only the pairs that did have a call, and out of
# thousands of pairs, some always do.
#
# The disparity, Pólya and GloSS filters take the edges as given and test
# only whether a weight is large *for an edge that exists*, and they keep
# nothing here.  LANS keeps nearly everything for a different reason: it
# calls the heaviest edge of every node significant, and here nearly every
# edge is tied for heaviest.
#
# The problem shrinks as the network gets denser:

CALLS = [150, 300, 600, 1200, 2400, 4800, 9600]
SHOWN = ["MLF", "ECM", "Disparity"]
sweep = {name: [] for name in SHOWN}
mean_degree = []
for calls in CALLS:
    H = random_calls(calls)
    mean_degree.append(2 * H.number_of_edges() / H.number_of_nodes())
    for name in SHOWN:
        score, attr = METHODS[name]
        p = [x for *_, x in score(H).edges(data=attr)]
        sweep[name].append(np.mean(np.less(p, ALPHA)))
table(
    ["Mean degree", *SHOWN],
    [
        [f"{k:.1f}", *(f"{sweep[name][i]:.0%}" for name in SHOWN)]
        for i, k in enumerate(mean_degree)
    ],
)

# sphinx_gallery_start_ignore
assert all(a > b for n in ("MLF", "ECM") for a, b in pairwise(sweep[n]))
assert max(sweep["Disparity"]) < ALPHA
assert sweep["MLF"][-1] < 0.1


def draw_sparse(mode):
    pal = style.palette(mode)
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    for name, color, marker, ls in zip(
        SHOWN, style.categorical(3, mode), "os^", ["-", "--", "-"]
    ):
        ax.plot(mean_degree, sweep[name], color=color, marker=marker, ls=ls)
    ax.annotate(
        "Marginal likelihood",
        (mean_degree[1], sweep["MLF"][1]),
        xytext=(10, 6),
        textcoords="offset points",
        color=pal.ink,
    )
    ax.annotate(
        "ECM",
        (mean_degree[1], sweep["ECM"][1]),
        xytext=(-8, -12),
        textcoords="offset points",
        ha="right",
        color=pal.ink,
    )
    ax.annotate(
        "Disparity",
        (mean_degree[2], sweep["Disparity"][2]),
        xytext=(0, -7),
        textcoords="offset points",
        ha="center",
        va="top",
        color=pal.ink,
    )
    ax.axhline(ALPHA, color=pal.muted, lw=0.9, ls=":")
    ax.text(mean_degree[0], ALPHA + 0.012, f"{ALPHA:.0%} of the edges", color=pal.muted)
    ax.set_xscale("log")
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xticks([2, 5, 10, 20, 50], ["2", "5", "10", "20", "50"])
    ax.set_ylim(-0.08, 1)
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.set_xlabel("Mean degree (log scale)")
    ax.set_ylabel("Edges with p < 0.05")
    ax.set_title("Networks with nothing to find")
    ax.grid(True, axis="y")
    fig.tight_layout()
    return fig


figures.show(
    draw_sparse,
    "nulls_sparse",
    width="85%",
    alt=(
        "A line chart of the share of edges with p below 0.05 against mean "
        "degree, log scale, in simulated networks with nothing to find. The "
        f"marginal likelihood line falls from {sweep['MLF'][0]:.0%} at mean "
        f"degree {mean_degree[0]:.0f} to {sweep['MLF'][-1]:.0%} at "
        f"{mean_degree[-1]:.0f}, and the ECM line runs close to it. The "
        "disparity line stays near zero."
    ),
    caption=(
        "The share of edges called significant when none is, by mean degree "
        f"({quiet.number_of_nodes()} nodes, one network per point).  The "
        "noise-corrected and hypergeometric filters follow the marginal "
        "likelihood filter."
    ),
)
# sphinx_gallery_end_ignore

# %%
# .. _sn-count-pairs:
#
# Count every pair as a test
# ~~~~~~~~~~~~~~~~~~~~~~~~~~
#
# These p-values are about pairs, so the number of tests is the number of
# pairs.  A multiple-testing correction such as Benjamini-Hochberg
# (``mtc="bh"``), which limits the expected share of false edges in the
# backbone, counts only the edges unless you pass ``n_tests=`` to
# :func:`~nx_backbone.threshold_filter`.  To see whether true edges survive
# that, give 10 of the pairs 8 extra calls:

planted = random_calls(calls=150, planted=10)
CORRECTIONS = {
    "p < 0.05": {},
    'mtc="bh"': {"mtc": "bh"},
    "with n_tests=": {"mtc": "bh", "n_tests": pairs},
}


def found_and_false(name, H, **correction):
    """Planted edges and other edges in the backbone of *H*."""
    score, attr = METHODS[name]
    bb = nb.threshold_filter(score(H), attr, ALPHA, **correction)
    hits = sum(flag for *_, flag in bb.edges(data="planted"))
    return hits, bb.number_of_edges() - hits


recovery = {
    (name, label): found_and_false(name, planted, **kw)
    for name in METHODS
    for label, kw in CORRECTIONS.items()
}
table(
    ["Planted + other edges kept", *CORRECTIONS],
    [
        [name, *("{} + {}".format(*recovery[name, label]) for label in CORRECTIONS)]
        for name in METHODS
    ],
)

# sphinx_gallery_start_ignore
for _n in JOINT:
    assert recovery[_n, "with n_tests="] == (10, 0)
    assert recovery[_n, 'mtc="bh"'][1] > 50
assert recovery["ECM", "with n_tests="] == (0, 0) == recovery["ECM", 'mtc="bh"']
assert recovery["ECM", "p < 0.05"][0] == 10 and recovery["ECM", "p < 0.05"][1] > 50
assert 5 <= recovery["Disparity", "p < 0.05"][0] < 10
assert recovery["Disparity", "p < 0.05"][1] == 0
assert recovery["Disparity", 'mtc="bh"'] == (0, 0)
for _u, _v, _d in nb.disparity_filter(planted).edges(data=True):
    if _d["planted"] and _d["disparity_pvalue"] >= ALPHA:
        assert max(planted.degree(_u), planted.degree(_v)) <= 2
# sphinx_gallery_end_ignore

# %%
# - The correction that counts only the edges still lets dozens of chance
#   edges through the noise-corrected, marginal likelihood and
#   hypergeometric filters.  Counting all pairs removes every one, and all
#   ten planted edges stay.
# - The ECM loses the planted edges with the noise.  It is fitted to every
#   node's degree and strength, planted calls included, so the edges to be
#   found raise the weights it expects.
# - The disparity filter at 0.05 keeps no chance edge and most of the planted
#   ones.  It misses pairs of people with only one or two edges each, because
#   a large share of so few edges is nothing unusual.  With a correction it
#   finds nothing here.
#
# This example is an easy case, because the calls follow the marginal
# likelihood null model.  Where the counts vary more than that, ``n_tests=``
# is not enough: :ref:`the validation tutorial <cv-null>` shows a network
# where half of the kept edges are false after this correction.
#
# Les Misérables is sparse too.  Here are its backbones again, with every
# pair counted as a test for the methods whose p-values are about pairs:

pairs_lm = G.number_of_nodes() * (G.number_of_nodes() - 1) // 2
print(f"{G.number_of_edges()} edges among {pairs_lm} pairs")
corrected = {
    name: nb.threshold_filter(
        scored[name], METHODS[name][1], ALPHA, mtc="bh", n_tests=pairs_lm
    ).number_of_edges()
    for name in ["Noise-corrected", "MLF", "Hypergeometric", "ECM"]
}
table(
    ["Method", "p < 0.05", "BH over all pairs"],
    [[name, backbones[name].number_of_edges(), k] for name, k in corrected.items()],
)

# sphinx_gallery_start_ignore
assert corrected["ECM"] == 0
assert all(0 < corrected[n] < backbones[n].number_of_edges() / 4 for n in JOINT)
# sphinx_gallery_end_ignore

# %%
# Fewer than a quarter of the edges kept above survive.  The larger backbones
# serve to compare the methods; they are not lists of significant edges.

# %%
# Significantly weak edges
# ------------------------
#
# Two leading characters who hardly ever meet are as interesting as two who always do.
# The tests so far cannot find them, because they are one-sided: they test only
# whether an edge is *stronger* than expected.  With ``signed=True``, most of the
# scorers run a two-sided test, and an edge can also be **significantly weak**: two
# characters who appear together less often than their prominence predicts. Each
# scored edge gets a ``sign`` attribute, +1 for strong and -1 for weak. (The Pólya and
# GloSS filters define only the one-sided test.)

SIGNED = ["Disparity", "Noise-corrected", "MLF", "Hypergeometric", "ECM", "LANS"]
signed = {name: METHODS[name][0](G, signed=True) for name in SIGNED}
signed_backbones = {
    name: nb.threshold_filter(
        signed[name], METHODS[name][1], ALPHA, include_all_nodes=False
    )
    for name in SIGNED
}


def sign_counts(H):
    signs = [s for *_, s in H.edges(data="sign")]
    return signs.count(1), signs.count(-1)


table(
    ["Method", "Strong (+1)", "Weak (-1)"],
    [[name, *sign_counts(bb)] for name, bb in signed_backbones.items()],
)

# sphinx_gallery_start_ignore
_neg = {name: sign_counts(bb)[1] for name, bb in signed_backbones.items()}
assert _neg["LANS"] > sum(v for k, v in _neg.items() if k != "LANS")


def draw_signed(mode):
    p = style.palette(mode)
    pos = style.layout(G, "les_miserables")
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.9))
    for ax, name in zip(axes, ["MLF", "LANS"]):
        style.draw_backbone(
            ax,
            G,
            signed_backbones[name],
            pos,
            mode=mode,
            sign="sign",
            legend=False,
            title=f"{name}, signed",
        )
        plus, minus = sign_counts(signed_backbones[name])
        ax.text(
            0.0,
            -0.02,
            f"{plus} strong, {minus} weak",
            transform=ax.transAxes,
            va="top",
            color=p.muted,
            fontsize=8.5,
        )
    fig.legend(
        handles=style.legend_handles(mode, signed=True),
        loc="lower center",
        ncols=5,
        handlelength=2.4,
    )
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    return fig


figures.show(
    draw_signed,
    "nulls_signed",
    alt=(
        "Two network drawings of Les Misérables on the shared layout: the "
        "signed marginal likelihood backbone and the signed LANS backbone. "
        "Significantly strong edges are solid blue lines and significantly weak "
        "edges dashed red lines, over the faint gray original."
    ),
    caption=(
        f"Signed backbones at alpha = {ALPHA}: strong edges solid, weak edges "
        "dashed.  The counts are in the table above."
    ),
)
# sphinx_gallery_end_ignore

# %%
# The parametric models rarely call an edge weak on this network: an edge
# can only be weak if the model expected it to be heavy, which needs two
# prominent endpoints.  LANS calls many edges weak, because it is
# nonparametric: each node's lightest edge is as extreme, at the bottom, as
# its heaviest is at the top.
#
# Ties, and the R convention
# ~~~~~~~~~~~~~~~~~~~~~~~~~~
#
# Some edges are *both* a node's heaviest and its lightest.  Napoleon
# appears with one character only, Myriel, so that single edge is at once
# the top and the bottom of Napoleon's weights.  Under LANS its two tails
# are equal, and the test cannot say whether the edge is strong or weak.

print("Napoleon's degree:", G.degree("Napoleon"))
print("Signed LANS, Napoleon-Myriel:", signed["LANS"]["Napoleon"]["Myriel"])

# %%
# nx-backbone follows R ``backbone`` (Neal, 2022) here: an edge whose two
# tails are exactly equal is signed -1.  Neither choice is more correct;
# matching R makes signed backbones directly comparable across the two
# packages.  The tie convention matters only when the two tails can be
# equal, which for LANS happens often, at degree-1 nodes, at nodes whose
# edges all have the same weight, and on edges that are the heaviest of one
# endpoint and the lightest of the other.
#
# Ties can be counted with the public API alone.  The one-sided p-value is
# the upper tail, and the signed p-value is twice the smaller tail; so a
# weak edge whose one-sided p-value is half its signed p-value has equal
# tails.

one_sided = scored["LANS"]
weak = [
    (u, v) for u, v, d in signed_backbones["LANS"].edges(data=True) if d["sign"] == -1
]
ties = [
    (u, v)
    for u, v in weak
    if one_sided[u][v]["lans_pvalue"] == signed["LANS"][u][v]["lans_pvalue"] / 2
]
degree_one = [e for e in ties if min(G.degree(e[0]), G.degree(e[1])) == 1]
print(f"{len(weak)} weak LANS edges, {len(ties)} of them exact ties")
print(f"{len(degree_one)} of the ties have a degree-1 endpoint")

# sphinx_gallery_start_ignore
assert G.degree("Napoleon") == 1
assert signed["LANS"]["Napoleon"]["Myriel"]["sign"] == -1
assert signed["LANS"]["Napoleon"]["Myriel"]["lans_pvalue"] == 0
assert 0 < len(degree_one) < len(ties) < len(weak)
# sphinx_gallery_end_ignore

# %%
# If your analysis reads the weak edges as evidence of avoidance, decide
# what to do with the ties first: they say only that a node had too few, or
# too similar, edges to tell.  The full comparison with R ``backbone`` and
# ``netbone`` is in the design note on reference conventions in the
# repository (``docs/design/reference-conventions.md``).
#
# .. _sn-choose:
#
# Choosing a null model
# ---------------------
#
# - **Start from what a weight is.**  Counts of independent events suit the
#   marginal likelihood filter.  Shares of a node's activity suit the
#   disparity filter.  If only the order of a node's weights means anything,
#   use LANS, but not on a network of many tied weights.
# - **Then look at the density.**  In a sparse network, use the disparity
#   filter to find which of the existing edges are heavy for their nodes.
#   To find which pairs interact more than their activity explains, use the
#   marginal likelihood filter with ``mtc="bh"`` and ``n_tests=`` the number
#   of pairs.  Do not filter the p-values of a joint null model at 0.05
#   without this correction.
# - **Use the ECM** when each node's number of edges should be explained too,
#   and the network is dense enough for it to have power.
# - **Tell the null model what you know.**  Known groups go into
#   :func:`~nx_backbone.hypergeometric_filter`, distances and other facts
#   into :func:`~nx_backbone.covariate_filter`; see
#   :ref:`the second page <tutorial-adapting-nulls>`.  Without groups the
#   hypergeometric filter adds little to the marginal likelihood filter.
# - **Check the null model against the network** with
#   :func:`~nx_backbone.check_null`: no correction repairs a null model that
#   does not fit (:ref:`an example <cv-null>`).
# - **Report the null model and its settings**, the significance level, the
#   correction and the number of tests, with the backbone.
#
# Where next
# ----------
#
# - Tutorials: :ref:`tutorial-adapting-nulls`, :doc:`Comparing, validating,
#   and reporting backbones
#   </auto_examples/validation/plot_compare_validate_report>`,
#   :doc:`/tutorials/statistical_backbone` (the calls, method by method) and
#   :doc:`/auto_examples/directed_signed/plot_directed_signed`.
# - API pages: :doc:`/api/statistical` (every scorer's formulas and
#   options), :doc:`/api/filters` (:func:`~nx_backbone.threshold_filter`,
#   :func:`~nx_backbone.adjust_pvalues`) and :doc:`/api/measures`.
# - User guide: :doc:`/user_guide/choosing_method` and
#   :doc:`/user_guide/evaluation`.
#
# References
# ----------
#
# - Casiraghi, G., Nanumyan, V., Scholtes, I., & Schweitzer, F. (2017).
#   From relational data to graphs: Inferring significant links using
#   generalized hypergeometric ensembles. In *Social Informatics (SocInfo
#   2017)*, 111-120.
# - Coscia, M., & Neffke, F. M. (2017). Network backboning with noisy data.
#   *Proceedings of the IEEE International Conference on Data Engineering
#   (ICDE)*, 425-436. https://doi.org/10.1109/ICDE.2017.100
# - Dianati, N. (2016). Unwinding the hairball graph: Pruning algorithms for
#   weighted complex networks. *Physical Review E*, 93, 012304.
#   https://doi.org/10.1103/PhysRevE.93.012304
# - Foti, N. J., Hughes, J. M., & Rockmore, D. N. (2011). Nonparametric
#   sparsification of complex multiscale networks. *PLoS ONE*, 6(2), e16431.
#   https://doi.org/10.1371/journal.pone.0016431
# - Gemmetto, V., Cardillo, A., & Garlaschelli, D. (2017). Irreducible
#   network backbones: unbiased graph filtering via maximum entropy.
#   arXiv:1706.00230.
# - Marcaccioli, R., & Livan, G. (2019). A Pólya urn approach to information
#   filtering in complex networks. *Nature Communications*, 10, 745.
#   https://doi.org/10.1038/s41467-019-08667-3
# - Neal, Z. P. (2022). backbone: An R package to extract network
#   backbones. *PLoS ONE*, 17(5), e0269137.
#   https://doi.org/10.1371/journal.pone.0269137
# - Radicchi, F., Ramasco, J. J., & Fortunato, S. (2011). Information
#   filtering in complex weighted networks. *Physical Review E*, 83(4),
#   046101. https://doi.org/10.1103/PhysRevE.83.046101
# - Serrano, M. A., Boguñá, M., & Vespignani, A. (2009). Extracting the
#   multiscale backbone of complex weighted networks. *Proceedings of the
#   National Academy of Sciences*, 106(16), 6483-6488.
#   https://doi.org/10.1073/pnas.0808904106
# - Yassin, A., Cherifi, H., Seba, H., & Togni, O. (2025). Backbone
#   extraction through statistical edge filtering: A comparative study.
#   *PLoS ONE*, 20(1), e0316141.
#   https://doi.org/10.1371/journal.pone.0316141
