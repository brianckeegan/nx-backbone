"""
From a hairball to a backbone, end to end
=========================================

You collected data on who works with whom, and you draw the network. What you get is a
*hairball*: a tangle in which every node seems joined to every other, and no structure
stands out. The structure may be there all the same, buried under hundreds of weak and
accidental edges. A **backbone** is a subgraph that keeps the edges that carry the
network's structure and drops the rest, so that you can see the structure and
analyze it.

This page is a worked case study of the whole process, from the first plot to
the methods paragraph of a paper:

1. :ref:`why a single weight cut is not enough <hb-problem>`;
2. :ref:`how scoring an edge differs from filtering it <hb-scoring>`;
3. :ref:`how to choose a significance level and correct for running one test
   per edge <hb-alpha>`;
4. :ref:`how to compare backbones from different methods <hb-compare>`;
5. :ref:`how to check that a backbone is robust, and what it preserves
   <hb-validate>`;
6. :ref:`how to report it <hb-report>`.

It assumes that you have read the :doc:`/quickstart` and know what a p-value is. It is
long, so take a break between the sections. The how-to pages in
:doc:`/tutorials/index` cover each method in more detail, and this page links
to them along the way. Every number and figure below is computed when the
documentation is built.

.. admonition:: In short

   - **If the nodes differ a lot in strength, judge each edge by its own nodes.** On
     the simulated network the disparity filter leaves more people with an edge than a
     :ref:`weight cut of the same size <hb-same-size>`, and more of its edges lie
     inside a department.
   - **Do not use the disparity filter alone where most nodes have few edges.** On Les
     Misérables it keeps :ref:`fewer edges than chance would pass <hb-alpha>`, and
     none after a correction for multiple tests.
   - **If the backbone must be connected, use a structural method that guarantees
     it**, such as the maximum spanning tree. The disparity backbone :ref:`falls into pieces
     <hb-compare>`.
   - **Do not rely on one level or one method.** :ref:`Section 5 <hb-validate>` checks
     both.
   - For other data and other questions, see :doc:`/user_guide/choosing_method`.
"""

# sphinx_gallery_thumbnail_path = "_static/example_figures/start_here/thumbnail.png"

# %%
# Setup
# -----
#
# The figures on this page need Matplotlib; ``pip install "nx-backbone[viz]"``
# installs it with the package.
#
# Each figure is drawn in a light and a dark version, and the page shows
# the one that matches your theme. The plotting code is left out of the page
# and of the downloads to keep the analysis readable; it is in the
# `repository
# <https://github.com/brianckeegan/nx-backbone/tree/main/docs/examples>`__.

from collections import Counter

import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
from matplotlib.cm import ScalarMappable
from matplotlib.collections import LineCollection
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D

import nx_backbone as nb

# sphinx_gallery_start_ignore
# isort: split
from _figures import style
from _figures.tutorial import TutorialFigures

# Drawings of the larger network, with thousands of edges, are saved as PNG
# (``fmt="png"``) rather than SVG to keep the page light.
figures = TutorialFigures("start_here")
# sphinx_gallery_end_ignore


# %%
# Two networks
# ------------
#
# The case study follows two weighted networks. In both, an edge's **weight**
# counts how often two nodes were seen together.
#
# **Les Misérables** is the co-appearance network of the characters of Victor
# Hugo's novel (Knuth, 1993), bundled with NetworkX: two characters are linked
# when they appear in the same chapter, weighted by how often they do. It is
# small, and every node has a name, so single edges are easy to interpret.
#
# **A simulated collaboration network** stands in for the larger networks of real
# studies. Researchers belong to four departments and are more likely to work with
# colleagues in their own department. Each researcher also has an *activity level*,
# drawn from a heavy-tailed (lognormal) distribution, so a few are prolific and most
# are not. An edge's weight, the number of joint papers, grows with the activity of
# its two researchers, is larger within a department, and is noisy.
#
# A simulated network has one great advantage: you know the truth. The departments are
# the structure that a good backbone should reveal, so you can check whether it does.


def collaboration_network(
    n_departments=4, size=50, p_within=0.4, p_between=0.06, boost=8, seed=7
):
    """A seeded weighted network with planted departments (node attribute "block")."""
    rng = np.random.default_rng(seed)
    p = [
        [p_within if i == j else p_between for j in range(n_departments)]
        for i in range(n_departments)
    ]
    G = nx.stochastic_block_model([size] * n_departments, p, seed=seed)
    activity = rng.lognormal(0.0, 1.0, G.number_of_nodes())
    for u, v, data in G.edges(data=True):
        same = G.nodes[u]["block"] == G.nodes[v]["block"]
        rate = activity[u] * activity[v] * (boost if same else 1)
        data["weight"] = int(np.ceil(rate * rng.lognormal(0.0, 1.5)))
    return G


L = nx.les_miserables_graph()
S = collaboration_network()
DEPARTMENT = nx.get_node_attributes(S, "block")
NETWORKS = {"Les Misérables": L, "Collaborations": S}

print(f"{'network':<16} {'nodes':>5} {'edges':>5} {'weights':>9} {'degrees':>8}")
for name, G in NETWORKS.items():
    w = [w for _, _, w in G.edges(data="weight")]
    k = [k for _, k in G.degree()]
    print(
        f"{name:<16} {G.number_of_nodes():>5} {G.number_of_edges():>5} "
        f"{min(w):>4}-{max(w):<4} {min(k):>4}-{max(k):<3}"
    )

# %%
# .. _hb-problem:
#
# 1. The problem: a hairball
# --------------------------
#
# Drawn in full, the collaboration network is a solid tangle: you cannot see the
# departments or who works with whom.

# sphinx_gallery_start_ignore
pos_L = style.layout(L, "les_miserables")
pos_S = style.layout(S, "collaboration_network")
CENTERS = {
    d: np.mean([pos_S[n] for n in S if DEPARTMENT[n] == d], axis=0)
    for d in sorted(set(DEPARTMENT.values()))
}


def label_departments(ax, mode):
    """Name each department just outside its cluster of nodes."""
    pal = style.palette(mode)
    halo = [pe.withStroke(linewidth=3, foreground=pal.surface)]
    for d, center in CENTERS.items():
        r = np.linalg.norm(center)
        x, y = center * (r + 0.6) / r
        ax.text(
            x,
            y,
            f"Dept. {'ABCD'[d]}",
            ha="center",
            va="center",
            fontsize=8.5,
            fontweight="bold",
            color=pal.muted,
            path_effects=halo,
        )


def draw_hairballs(mode):
    fig, axes = plt.subplots(1, 2, figsize=(8, 4.2))
    panels = [(axes[0], L, pos_L, 30.0), (axes[1], S, pos_S, 14.0)]
    for (ax, G, pos, size), name in zip(panels, NETWORKS):
        style.draw_backbone(
            ax, G, G, pos, mode=mode, legend=False, node_size=size, kept_width=0.5
        )
        ax.set_title(f"{name}: {G.number_of_edges()} edges")
        ax.set_anchor("N")
    return fig


figures.show(
    draw_hairballs,
    "hairballs",
    fmt="png",
    dpi=120,
    width=None,
    alt=(
        "Two node-link drawings. Left, the Les Misérables network: a dense core "
        "of characters with many crossing edges and a fringe of characters "
        "with one or two edges. Right, the collaboration network: a solid tangle "
        "of edges in which no group of nodes stands out."
    ),
    caption=(
        "Both networks drawn in full, every edge in the same color. The edge "
        "counts are in the panel titles."
    ),
)
# sphinx_gallery_end_ignore

# %%
# The obvious fix is a **global weight cut**: keep the edges whose weight is at least
# some threshold *t* and drop the rest. To see why it fails, think of two researchers.
# One has 200 joint papers with 50 people, the other has 6 with two. A cut at 5 papers
# keeps many edges of the first and probably none of the second, although the second
# has two close colleagues.
#
# Panel (b) below shows that the network is full of such differences. It compares a
# node's **degree**, its number of edges, with its **strength**, the sum of its edges'
# weights.


def weights(G):
    return np.array([w for _, _, w in G.edges(data="weight")])


def global_cut_curve(G):
    """Share of edges kept, and of nodes left with an edge, at every weight cut."""
    w = weights(G)
    edges = list(G.edges())
    rows = []
    for t in np.unique(w):
        kept = [e for e, we in zip(edges, w) if we >= t]
        nodes = {n for e in kept for n in e}
        rows.append((len(kept) / len(edges), len(nodes) / G.number_of_nodes()))
    return np.array(rows)


# sphinx_gallery_start_ignore
def draw_distributions(mode):
    pal = style.palette(mode)
    colors = style.categorical(2, mode)
    marks = [("o", "-"), ("^", "--")]
    fig, axes = plt.subplots(1, 3, figsize=(9.5, 3.4), layout="constrained")
    for (name, G), color, (marker, ls) in zip(NETWORKS.items(), colors, marks):
        w = np.sort(weights(G))
        share = 1.0 - np.arange(len(w)) / len(w)
        axes[0].step(w, share, where="post", color=color, ls=ls, label=name)
        degree = [G.degree(n) for n in G]
        strength = [G.degree(n, weight="weight") for n in G]
        axes[1].scatter(
            degree,
            strength,
            s=16,
            marker=marker,
            color=color,
            edgecolors=pal.surface,
            linewidths=0.5,
        )
        curve = global_cut_curve(G)
        axes[2].plot(curve[:, 0], curve[:, 1], color=color, ls=ls)
    axes[0].set(
        xscale="log",
        yscale="log",
        xlabel="Edge weight w",
        ylabel="Share of edges with weight ≥ w",
        title="a. Weights span decades",
    )
    axes[1].set(
        xscale="log",
        yscale="log",
        xlabel="Degree (number of edges)",
        ylabel="Strength (total weight)",
        title="b. Same degree, unequal strength",
    )
    axes[2].set(
        xscale="log",
        xlabel="Share of edges kept by the cut",
        ylabel="Share of nodes left with an edge",
        ylim=(0, 1.04),
        title="c. A global cut drops nodes",
    )
    for ax in axes:
        ax.grid(True, which="major")
    handles = [
        Line2D([], [], color=c, ls=ls, marker=m, markersize=5, label=name)
        for name, c, (m, ls) in zip(NETWORKS, colors, marks)
    ]
    fig.legend(handles=handles, loc="outside upper center", ncols=2)
    return fig


figures.show(
    draw_distributions,
    "distributions",
    width=None,
    alt=(
        "Three charts comparing the two networks. a, the share of edges with at "
        "least a given weight, on log-log axes: the collaboration weights fall "
        "off slowly over several decades, the Les Misérables weights over one. "
        "b, node strength against degree on log-log axes: nodes of the same "
        "degree differ in strength many times over, most in the collaboration "
        "network. c, the share of nodes that keep at least one edge against the "
        "share of edges a global weight cut keeps: the share of nodes falls "
        "steadily as the cut gets stricter."
    ),
    caption=(
        "(a) Edge weights are heavy-tailed. (b) Nodes with the same number of "
        "edges differ greatly in total weight. (c) As a global weight cut gets "
        "stricter, whole nodes lose every edge. Solid lines and circles: Les "
        "Misérables; dashed lines and triangles: collaborations."
    ),
)
# sphinx_gallery_end_ignore

# %%
# An edge of a given weight can be most of the strength of a weak node and a
# negligible part of the strength of a strong one, so no single threshold suits both.
# A cut strict enough to thin out the busy nodes removes every edge of the quiet ones,
# and they vanish from the backbone (panel c). Serrano, Boguñá and Vespignani (2009)
# call networks like this *multiscale*: the important edges have different scales in
# different parts of the network.
#
# Here is the cut at the 90th percentile of the weights, scored with
# :func:`~nx_backbone.global_threshold_filter` and filtered with
# :func:`~nx_backbone.boolean_filter`:

for name, G in NETWORKS.items():
    t = np.quantile(weights(G), 0.9)
    cut = nb.boolean_filter(nb.global_threshold_filter(G, t), "global_threshold_keep")
    print(
        f"{name}: weight >= {t:g} keeps {nb.edge_fraction(G, cut):.0%} of the "
        f"edges but leaves only {nb.node_fraction(G, cut):.0%} of the nodes "
        "with an edge"
    )

# %%
# The alternative is a rule that judges each edge by what is normal *for its own
# endpoints*. For this you need a model of what "normal" means.
#
# .. _hb-scoring:
#
# 2. Scoring versus filtering
# ---------------------------
#
# Every method in ``nx_backbone`` works in two steps (see
# :doc:`/user_guide/workflow`):
#
# - a **scorer** returns a copy of the graph with a score on every edge,
#   here a p-value;
# - a **filter**, such as :func:`~nx_backbone.threshold_filter`, keeps
#   the edges whose score passes a rule.
#
# You score once and can then compare several rules without computing the scores
# again.
#
# The first scorer here is the **disparity filter** (Serrano et al., 2009). It starts
# from a picture of a node without favorites. Such a node, with degree *k* and
# strength *s*, splits its strength over its *k* edges at random, as if it broke a
# stick at *k* - 1 random points. This is the chance model, or **null model**. Some
# pieces of the stick will be longer than others even so. The probability that one
# given piece is at least a share :math:`x = w / s` of the stick is
#
# .. math::
#
#    p = (1 - x)^{k - 1}.
#
# Try it with numbers. A node has 5 edges, and one of them has 60% of the strength.
# Under the null model, this happens with probability :math:`0.4^4 = 0.026`. With only
# 2 edges, a share of 60% is nothing special: the probability is :math:`0.4^1 = 0.4`.
#
# That probability is the edge's **p-value** from this endpoint. A small p-value means
# that the edge is unusually strong *for this node*, whatever the node's own scale.
# Each edge is tested from both endpoints, and its p-value is the smaller of the two,
# so an edge is kept when it is unusually strong for either of the nodes it joins.

scored_L = nb.disparity_filter(L)
pvalues_L = {(u, v): p for u, v, p in scored_L.edges(data="disparity_pvalue")}
for (u, v), p in sorted(pvalues_L.items(), key=lambda item: item[1])[:5]:
    print(f"{u:>12} - {v:<12} weight {L[u][v]['weight']:>2}  p = {p:.4f}")

# %%
# The map below draws each edge by the strength of its evidence,
# :math:`-\log_{10} p`, so that an edge with :math:`p = 0.001` scores 3 and an
# edge with :math:`p = 1` scores 0. Stronger evidence has a thicker line and a
# stronger color.

evidence_L = {e: -np.log10(p) for e, p in pvalues_L.items()}
LABELED = ["Valjean", "Fauchelevent", "Cosette", "Myriel"]


# sphinx_gallery_start_ignore
def draw_pvalue_map(mode):
    pal = style.palette(mode)
    cmap = style.sequential_cmap(mode)
    norm = Normalize(0, max(evidence_L.values()))
    fig, ax = plt.subplots(figsize=(7.5, 5.2), layout="constrained")
    edges = sorted(evidence_L, key=evidence_L.get)  # strongest drawn on top
    ax.add_collection(
        LineCollection(
            [(pos_L[u], pos_L[v]) for u, v in edges],
            colors=[cmap(norm(evidence_L[e])) for e in edges],
            linewidths=[0.4 + 2.6 * norm(evidence_L[e]) for e in edges],
            capstyle="round",
        )
    )
    xy = np.array([pos_L[n] for n in L])
    ax.scatter(*xy.T, s=22, c=pal.node, edgecolors=pal.surface, linewidths=1, zorder=3)
    halo = [pe.withStroke(linewidth=3, foreground=pal.surface)]
    for name in LABELED:
        x, y = pos_L[name]
        ax.annotate(
            name,
            (x, y),
            xytext=(5, 5),
            textcoords="offset points",
            fontsize=8.5,
            color=pal.ink,
            path_effects=halo,
            zorder=4,
        )
    ax.set_aspect("equal")
    ax.autoscale_view()
    ax.set_axis_off()
    cbar = fig.colorbar(ScalarMappable(norm, cmap), ax=ax, shrink=0.7, pad=0.02)
    cbar.set_label("Evidence (p-value, log scale)")
    cbar.outline.set_visible(False)
    level = -np.log10(0.05)
    cbar.ax.axhline(level, color=pal.ink, lw=1.2)
    ticks = [0, level, 2, 3]
    cbar.set_ticks(ticks, labels=["p = 1", "p = 0.05", "p = 0.01", "p = 0.001"])
    ax.set_title("Disparity-filter evidence on Les Misérables")
    return fig


figures.show(
    draw_pvalue_map,
    "pvalue_map",
    width=None,
    # The ramp runs from the surface to the ink: pale to dark in the light
    # theme, faint to bright in the dark one.
    alt=lambda mode: (
        "The Les Misérables network with each edge colored and sized by its "
        "disparity-filter evidence. Almost every edge is "
        f"{'pale' if mode == 'light' else 'faint'} and thin; a handful of edges, "
        "most of them touching Valjean, are "
        f"{'dark' if mode == 'light' else 'bright'} and thick. A color bar marks "
        "the level of p = 0.05."
    ),
    caption=lambda mode: (
        "Disparity-filter evidence, :math:`-\\log_{10} p`, for every edge of "
        f"Les Misérables. {'Darker' if mode == 'light' else 'Brighter'} and "
        "thicker means stronger evidence; the mark on the color bar is "
        ":math:`p = 0.05`."
    ),
)
# sphinx_gallery_end_ignore

# %%
# Most edges carry little evidence. To see why, compare two characters: Valjean, the
# hero, who has the most edges in the network, and Fauchelevent, who has only a few,
# with most of his weight on the edge to Valjean.


def endpoint_tests(G, node):
    """Weight share and one-endpoint p-value of each of *node*'s edges."""
    k = G.degree(node)
    s = G.degree(node, weight="weight")
    return {
        nbr: (d["weight"] / s, (1 - d["weight"] / s) ** (k - 1))
        for nbr, d in G[node].items()
    }


FOCUS = ["Valjean", "Fauchelevent"]
tests = {node: endpoint_tests(L, node) for node in FOCUS}
for node in FOCUS:
    k = L.degree(node)
    needed = 1 - 0.05 ** (1 / (k - 1))
    nbr, (x, p) = max(tests[node].items(), key=lambda item: item[1][0])
    print(
        f"{node}: {k} edges. Largest share {x:.0%} (to {nbr}), p = {p:.4f}. "
        f"A share of at least {needed:.0%} is needed for p < 0.05."
    )
k_median = np.median([k for _, k in L.degree()])
print(
    f"Median degree in Les Misérables: {k_median:g}, so a typical character "
    f"needs a share of at least {1 - 0.05 ** (1 / (k_median - 1)):.0%} for p < 0.05."
)

# sphinx_gallery_start_ignore
# The text's claims, checked: the library's p-value is the smaller endpoint
# p-value, and the low-degree node's strongest tie is not significant.
for _u, _v in L.edges():
    _ends = [endpoint_tests(L, _u)[_v][1], endpoint_tests(L, _v)[_u][1]]
    assert np.isclose(min(_ends), pvalues_L[(_u, _v)])
assert min(p for _, p in tests["Fauchelevent"].values()) > 0.05
assert min(p for _, p in tests["Valjean"].values()) < 0.05
assert L.degree("Valjean") == max(k for _, k in L.degree())
assert 1 - 0.05 ** (1 / (k_median - 1)) > 0.3


def draw_null(mode):
    pal = style.palette(mode)
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.4), layout="constrained")
    x = np.linspace(0, 1, 400)[:-1]
    halo = [pe.withStroke(linewidth=3, foreground=pal.surface)]
    for ax, node in zip(axes, FOCUS):
        k = L.degree(node)
        ax.plot(x, (1 - x) ** (k - 1), color=pal.muted, lw=1.2)
        ax.axhline(0.05, color=pal.ink, lw=0.8)
        ax.text(
            0.99,
            0.05 * 1.25,
            "p = 0.05",
            ha="right",
            va="bottom",
            fontsize=8,
            color=pal.ink,
            transform=ax.get_yaxis_transform(),
        )
        shares = np.array(list(tests[node].values()))
        sig = shares[:, 1] < 0.05
        ax.scatter(
            *shares[~sig].T,
            s=30,
            facecolors="none",
            edgecolors=pal.muted,
            linewidths=1.2,
            zorder=3,
            label="Not significant",
        )
        ax.scatter(
            *shares[sig].T,
            s=34,
            color=pal.kept,
            edgecolors=pal.surface,
            linewidths=1,
            zorder=4,
            label="Significant from this end",
        )
        nbr, (xs, ps) = max(tests[node].items(), key=lambda item: item[1][0])
        ax.annotate(
            f"{nbr}, p = {ps:.2g}",
            (xs, ps),
            xytext=(8, 6),
            textcoords="offset points",
            fontsize=8.5,
            color=pal.ink,
            path_effects=halo,
        )
        ax.set(
            yscale="log",
            ylim=(2e-4, 1.6),
            xlim=(0, 1),
            xlabel=f"Share of {node}'s strength on one edge",
            ylabel="p-value under the null",
            title=f"{node}: {k} edges",
        )
        ax.grid(True)
    axes[0].legend(loc="upper right")
    return fig


figures.show(
    draw_null,
    "null_model",
    width=None,
    alt=(
        "Two charts of p-value, on a log scale, against an edge's share of a "
        "node's strength. A gray curve shows the null-model p-value for every "
        "share. Left, Valjean: the curve drops steeply, and his few largest "
        "edges, Cosette's among them, fall below the p = 0.05 line as filled "
        "blue points. Right, Fauchelevent: the curve drops slowly, and even his "
        "largest edge, to Valjean, stays above the line as a hollow point."
    ),
    caption=(
        "The disparity filter's test from one endpoint. The curve is the "
        "p-value the null model gives each possible weight share; the points "
        "are the node's edges, filled when they pass :math:`p < 0.05`. "
        "With many edges (left), a modest share is already surprising; with few "
        "edges (right), even a majority share is not."
    ),
)
# sphinx_gallery_end_ignore

# %%
# The disparity filter has a *local* null model: it judges each node on its own scale.
# The quiet nodes that a global cut drops can therefore keep edges. But a node with
# few edges offers little evidence either way, because a stick that is broken at only
# a few points often has one long piece. As the last line printed above shows, a
# typical Les Misérables character must give a single edge a large part of their
# weight before it is significant.
#
# The filtering step keeps the edges with :math:`p < 0.05`:

backbone_L = nb.threshold_filter(scored_L, "disparity_pvalue", 0.05)
print(f"Kept {backbone_L.number_of_edges()} of {L.number_of_edges()} edges.")

# %%
# Whether this small backbone is a finding depends on how many edges would pass
# by chance.
#
# .. _hb-alpha:
#
# 3. Choosing alpha and correcting for multiple tests
# ---------------------------------------------------
#
# The threshold 0.05 is the **significance level**, :math:`\alpha`: the probability of
# keeping an edge that is no stronger than the null model predicts. For a single test
# that is a fair risk. But a backbone needs one test *per edge*. If you buy one
# lottery ticket you will probably lose, and if you buy a thousand you will probably
# win something. In the same way, with *m* edges, about :math:`\alpha m` of them pass
# by chance even if none is truly strong.
#
# A **multiple-testing correction** adjusts the p-values for the number of
# tests before they are compared with :math:`\alpha`. The two common kinds are:
#
# - the **Bonferroni** correction multiplies each p-value by *m*. It controls
#   the **family-wise error rate**: the probability of keeping even one false
#   edge. Holm's (1979) step-down version is never less powerful;
# - the **Benjamini-Hochberg** (BH) procedure (Benjamini & Hochberg, 1995)
#   controls the **false discovery rate**: the expected *share* of false
#   edges among those kept. It keeps more edges, at the cost of a controlled
#   share of mistakes.
#
# :func:`~nx_backbone.threshold_filter` applies either with its ``mtc``
# argument; :func:`~nx_backbone.adjust_pvalues` returns the adjusted
# values. The table and the charts below give the number of edges each rule keeps
# over a range of :math:`\alpha`, for both networks.

scored_S = nb.disparity_filter(S)
CORRECTIONS = {"none": "No correction", "bonferroni": "Bonferroni", "bh": "BH"}
ALPHAS = np.logspace(-4, np.log10(0.5), 120)


def kept_by_alpha(scored, alphas=ALPHAS):
    """Edges kept at each alpha, for each correction: counts of adjusted p < alpha."""
    p = [p for _, _, p in scored.edges(data="disparity_pvalue")]
    return {
        mtc: np.searchsorted(
            np.sort(p if mtc == "none" else nb.adjust_pvalues(p, mtc)), alphas
        )
        for mtc in CORRECTIONS
    }


curves = {
    "Les Misérables": kept_by_alpha(scored_L),
    "Collaborations": kept_by_alpha(scored_S),
}
print(
    f"{'network':<16} {'alpha':>5} "
    + " ".join(f"{c:>13}" for c in CORRECTIONS.values())
)
for name, scored in [("Les Misérables", scored_L), ("Collaborations", scored_S)]:
    for alpha in (0.01, 0.05, 0.1):
        counts = [
            nb.threshold_filter(
                scored, "disparity_pvalue", alpha, mtc=mtc
            ).number_of_edges()
            for mtc in CORRECTIONS
        ]
        print(f"{name:<16} {alpha:>5} " + " ".join(f"{c:>13}" for c in counts))
    m = scored.number_of_edges()
    print(f"{'':<16} expected to pass by chance at alpha = 0.05: about {0.05 * m:.0f}")

# sphinx_gallery_start_ignore
for _name, _scored in [("Les Misérables", scored_L), ("Collaborations", scored_S)]:
    for _mtc in CORRECTIONS:
        _i = int(np.argmin(np.abs(ALPHAS - 0.05)))
        _bb = nb.threshold_filter(_scored, "disparity_pvalue", ALPHAS[_i], mtc=_mtc)
        assert _bb.number_of_edges() == curves[_name][_mtc][_i]
# Claims in the text below.
assert backbone_L.number_of_edges() <= 0.05 * L.number_of_edges()
assert (
    nb.threshold_filter(scored_L, "disparity_pvalue", 0.05, mtc="bh").number_of_edges()
    == 0
)
assert (
    nb.threshold_filter(scored_S, "disparity_pvalue", 0.05, mtc="bh").number_of_edges()
    > 0
)


def draw_alpha_curves(mode):
    pal = style.palette(mode)
    colors = style.categorical(3, mode)
    styles = ["-", "--", ":"]
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.5), layout="constrained")
    for ax, (name, curve) in zip(axes, curves.items()):
        for (mtc, label), color, ls in zip(CORRECTIONS.items(), colors, styles):
            ax.step(ALPHAS, curve[mtc], where="post", color=color, ls=ls, label=label)
        ax.axvline(0.05, color=pal.ink, lw=0.8)
        ax.text(
            0.05 * 1.1,
            0.97,
            "α = 0.05",
            transform=ax.get_xaxis_transform(),
            fontsize=8,
            color=pal.ink,
            va="top",
        )
        ax.set(
            xscale="log", xlabel="Significance level α", ylabel="Edges kept", title=name
        )
        ax.set_ylim(bottom=0)
        ax.grid(True)
    fig.legend(
        *axes[0].get_legend_handles_labels(), loc="outside upper center", ncols=3
    )
    return fig


figures.show(
    draw_alpha_curves,
    "alpha_curves",
    width=None,
    alt=(
        "Two step charts of the number of edges kept against the significance "
        "level alpha, on a log axis, for no correction (solid line), Bonferroni "
        "(dashed) and Benjamini-Hochberg (dotted). Left, Les Misérables: the "
        "uncorrected line rises slowly, and both corrected lines stay at or "
        "near zero across the range. Right, collaborations: all three lines "
        "rise, the uncorrected one highest, Bonferroni lowest and BH between "
        "them."
    ),
    caption=(
        "Edges kept as :math:`\\alpha` grows, with no correction (solid), "
        "Bonferroni (dashed) and Benjamini-Hochberg (dotted). The vertical line "
        "marks :math:`\\alpha = 0.05`; the table above gives the values at "
        "three levels."
    ),
)
# sphinx_gallery_end_ignore

# %%
# The two networks differ:
#
# - **Les Misérables.** The uncorrected backbone is no larger than the number
#   of edges expected to pass by chance, and no edge survives either
#   correction at :math:`\alpha = 0.05`. With so many low-degree nodes, the
#   disparity filter has too little *power* (ability to detect a truly strong
#   edge) here, and its backbone should not be reported as a set of
#   significant edges. :doc:`/tutorials/validating_backbones` shows that a
#   method with more power on this network, the marginal likelihood filter,
#   does keep edges after correction.
# - **Collaborations.** With more edges per node, the tests have power, and
#   the corrections trim the backbone but do not empty it.
#
# A detail matters if you need exact error rates. An edge has two chances to pass, one
# from each endpoint, so the disparity filter passes somewhat more than a share
# :math:`\alpha` of edges when the null model holds (see the Notes of
# :func:`~nx_backbone.disparity_filter`). A correction does not remove this excess.
#
# The rest of the page uses the collaboration network with **BH at**
# :math:`\alpha = 0.05`: the backbone is meant to describe the network's
# overall structure, where a small, controlled share of false edges is
# acceptable. Choose the correction and :math:`\alpha` *before* looking at
# the result, and report both.

backbone = nb.threshold_filter(scored_S, "disparity_pvalue", 0.05, mtc="bh")

# %%
# .. _hb-same-size:
#
# The same size, but other edges
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
#
# To compare the disparity backbone with a global cut of the same size, pick
# the weight threshold that keeps about as many edges (ties at the threshold
# can add a few more).

k = backbone.number_of_edges()
t = np.sort(weights(S))[::-1][k - 1]
global_cut = nb.boolean_filter(
    nb.global_threshold_filter(S, t), "global_threshold_keep"
)


def within_department(original, backbone):
    """Share of the backbone's edges that join two people in the same department."""
    edges = list(backbone.edges())
    return sum(DEPARTMENT[u] == DEPARTMENT[v] for u, v in edges) / len(edges)


for name, H in [("global cut", global_cut), ("disparity, BH", backbone)]:
    print(
        f"{name:<14} {H.number_of_edges():>4} edges, "
        f"{nb.node_fraction(S, H):.0%} of nodes with an edge, "
        f"{within_department(S, H):.0%} of edges within a department"
    )
print(f"(all edges: {within_department(S, S):.0%} within a department)")

# sphinx_gallery_start_ignore
assert nb.node_fraction(S, backbone) > nb.node_fraction(S, global_cut)
assert within_department(S, backbone) > within_department(S, S)
assert within_department(S, backbone) > within_department(S, global_cut)


def draw_global_vs_local(mode):
    fig, axes = plt.subplots(1, 2, figsize=(8, 4.6), layout="constrained")
    for ax, (title, H) in zip(
        axes, [("Global weight cut", global_cut), ("Disparity filter, BH", backbone)]
    ):
        counts = style.draw_backbone(
            ax, S, H, pos_S, mode=mode, legend=False, node_size=18
        )
        label_departments(ax, mode)
        ax.set_title(f"{title}\n{counts.short}")
    fig.legend(handles=style.legend_handles(mode), loc="outside lower center", ncols=4)
    return fig


figures.show(
    draw_global_vs_local,
    "global_vs_local",
    fmt="png",
    dpi=120,
    width=None,
    thumbnail=True,
    alt=lambda mode: (
        "Two drawings of the collaboration network on the same layout, kept "
        f"edges in blue over the removed edges in {mode} gray. Left, the global "
        "weight cut: its edges crowd among a few busy nodes, and many nodes, "
        "drawn small and gray, have no edge left. Right, the disparity "
        "backbone, about the same size: its edges reach nearly every node and "
        "mostly stay inside the four department clusters."
    ),
    caption=(
        "Two backbones of the collaboration network with about the same number "
        "of edges. Kept edges are blue over the removed edges in gray; nodes "
        "left without an edge are small and gray. The counts are in the panel "
        "titles."
    ),
)
# sphinx_gallery_end_ignore

# %%
# With about the same number of edges, the global cut keeps those among
# prolific researchers and leaves many people without an edge, while the
# disparity backbone keeps the dominant edges of quiet and busy researchers
# alike, and those edges are more often inside a department. Serrano et al.
# (2009) call this the *multiscale* backbone.
#
# .. _hb-compare:
#
# 4. Comparing methods
# --------------------
#
# The disparity filter calls an edge important if it is a large share of someone's
# strength. That is one definition, and there are others. A careful analysis tries
# more than one. This section compares four families:
#
# - **Local null models** judge each edge against its endpoints separately:
#   the disparity filter.
# - **Global null models** judge each edge against a model of the whole
#   network. The **marginal likelihood filter** (Dianati, 2016) asks how many
#   papers two researchers would write together if partners were picked at
#   random, busy researchers more often. Then it tests whether the
#   pair has more than that. Because it looks at the pair as a whole, a heavy
#   edge can be significant even when it is a small share of each
#   endpoint's strength.
#
# - **Structural methods** keep edges for the role they play in the network
#   rather than for a test. The **high-salience skeleton** (Grady, Thiemann &
#   Brockmann, 2012) treats :math:`1/w` as a length, builds the tree of
#   shortest paths from every node, and scores each edge by the share of
#   these trees that use it; the code below keeps edges used by at least half.
# - **Structural guarantees**: the **maximum spanning tree** keeps the
#   heaviest set of edges that connects every node without a cycle, so the
#   backbone is connected by construction, with one edge fewer than the number
#   of nodes.

ml_S = nb.marginal_likelihood_filter(S)
backbones = {
    "Disparity filter": backbone,
    "Marginal likelihood": nb.threshold_filter(ml_S, "ml_pvalue", 0.05, mtc="bh"),
    "High-salience skeleton": nb.threshold_filter(
        nb.high_salience_skeleton(S), "salience", 0.5, mode="above"
    ),
    "Maximum spanning tree": nb.boolean_filter(
        nb.maximum_spanning_tree_backbone(S), "mst_keep"
    ),
}


# sphinx_gallery_start_ignore
def draw_small_multiples(mode):
    fig, axes = plt.subplots(2, 2, figsize=(8, 8.4), layout="constrained")
    for ax, (name, H) in zip(axes.flat, backbones.items()):
        counts = style.draw_backbone(
            ax, S, H, pos_S, mode=mode, legend=False, node_size=16
        )
        label_departments(ax, mode)
        ax.set_title(f"{name}\n{counts.short}")
    fig.legend(handles=style.legend_handles(mode), loc="outside lower center", ncols=4)
    return fig


figures.show(
    draw_small_multiples,
    "small_multiples",
    fmt="png",
    dpi=120,
    width=None,
    alt=lambda mode: (
        "Four drawings of the collaboration network on the same layout, each "
        f"with one backbone's edges in blue over the removed edges in {mode} "
        "gray. The disparity filter, the high-salience skeleton and the maximum "
        "spanning tree each keep a sparse set of edges that mostly stay inside "
        "the department clusters; the marginal likelihood backbone keeps a "
        "much denser set."
    ),
    caption=(
        "Four backbones of the collaboration network on one layout. Each panel "
        "title gives the method and how many edges and nodes it keeps."
    ),
)
# sphinx_gallery_end_ignore

# %%
# It is easy to read too much into a drawing, so put numbers beside it.
# :func:`~nx_backbone.compare_backbones` evaluates every backbone with
# any measure that takes ``(original, backbone)``: the shares of nodes,
# edges and total weight kept, the share of node pairs still joined by a path
# (:func:`~nx_backbone.reachability`, wrapped to take two arguments),
# and the function defined above, the share of edges within a department.


def reachability(original, backbone):
    return nb.reachability(backbone)


measures = [
    nb.node_fraction,
    nb.edge_fraction,
    nb.weight_fraction,
    reachability,
    within_department,
]
results = nb.compare_backbones(S, backbones, measures=measures)
columns = ["nodes", "edges", "weight", "reach", "within"]
print(f"{'':<23}" + "".join(f"{c:>8}" for c in columns))
for name, row in results.items():
    print(f"{name:<23}" + "".join(f"{v:>8.2f}" for v in row.values()))


def within_edges(G):
    return {frozenset(e) for e in G.edges() if DEPARTMENT[e[0]] == DEPARTMENT[e[1]]}


ml_share = len(within_edges(backbones["Marginal likelihood"])) / len(within_edges(S))
print(
    f"The marginal likelihood backbone keeps {ml_share:.0%} of within-department ties."
)

# sphinx_gallery_start_ignore
_r = results
assert _r["Maximum spanning tree"]["reachability"] == 1.0
assert backbones["Maximum spanning tree"].number_of_edges() == S.number_of_nodes() - 1
assert _r["Marginal likelihood"]["edge_fraction"] == max(
    r["edge_fraction"] for r in _r.values()
)
assert (
    _r["Disparity filter"]["reachability"]
    < _r["High-salience skeleton"]["reachability"]
    < 1.0
)
_sparse = [
    r["edge_fraction"] for name, r in _r.items() if name != "Marginal likelihood"
]
assert max(_sparse) < 1.5 * min(_sparse)
assert _r["Marginal likelihood"]["edge_fraction"] > 3 * max(_sparse)
assert all(r["within_department"] > within_department(S, S) for r in _r.values())
# sphinx_gallery_end_ignore

# %%
# The backbones in the table differ in size, connectivity and structure:
#
# - **Sparsity and weight.** A good backbone keeps few edges but much of the
#   weight. Three of the four keep a similar small share of edges; the
#   marginal likelihood filter keeps far more, because in a network with
#   departments a large share of within-department edges *is* stronger than
#   the strengths alone predict (printed above). That does not make it a worse
#   method: its null model is a different one.
# - **Connectivity.** The spanning tree joins every pair of nodes by
#   construction. The disparity backbone, which has no structural
#   guarantee, falls into pieces; the reachability of the salience skeleton is
#   between the two.
# - **Structure.** Every backbone is more concentrated within departments
#   than the original network. Even the spanning tree, which must join the
#   departments to each other, keeps mostly within-department edges.
#
# No method is the best in every column; the choice depends on what you will
# do with the backbone. :doc:`/user_guide/choosing_method` and
# :doc:`/tutorials/comparing_methods` say more about it.
#
# .. _hb-validate:
#
# 5. Validating
# -------------
#
# You chose a level and a method, and someone else would have chosen others. So check
# two things about a backbone: whether it changes much when these choices change, and
# whether it keeps what your analysis needs.
#
# Robustness to alpha
# ~~~~~~~~~~~~~~~~~~~
#
# Backbones from one scorer at different levels of :math:`\alpha` are
# *nested*: a stricter level keeps a subset of the edges. It is therefore enough
# to check how much the *size* changes.

levels = {
    a: nb.threshold_filter(scored_S, "disparity_pvalue", a, mtc="bh")
    for a in (0.01, 0.05, 0.1)
}
for a, H in levels.items():
    print(
        f"alpha = {a:<5} {H.number_of_edges():>4} edges, "
        f"{nb.node_fraction(S, H):.0%} of nodes with an edge"
    )

# sphinx_gallery_start_ignore
_sets = [set(map(frozenset, H.edges())) for H in levels.values()]
assert _sets[0] <= _sets[1] <= _sets[2]
# sphinx_gallery_end_ignore

# %%
# Report the sizes at all three levels together with the backbone.
#
# Robustness to the method
# ~~~~~~~~~~~~~~~~~~~~~~~~
#
# An edge that methods built on different ideas all keep is unlikely to be an
# artifact of any one of them. :func:`~nx_backbone.consensus_backbone` keeps
# the edges present in every backbone it is given. Counting how many backbones
# keep each edge gives a graded answer.

core = nb.consensus_backbone(*backbones.values())
votes = Counter(frozenset(e) for H in backbones.values() for e in H.edges())
print(f"Kept by all {len(backbones)} methods: {core.number_of_edges()} edges")
for n_methods, n_edges in sorted(Counter(votes.values()).items()):
    print(f"  kept by {n_methods} of {len(backbones)} methods: {n_edges} edges")
singles = {e for e, v in votes.items() if v == 1}
for name, H in backbones.items():
    only = sum(frozenset(e) in singles for e in H.edges())
    print(f"  kept by {name} alone: {only} edges")

# sphinx_gallery_start_ignore
assert core.number_of_edges() == sum(1 for v in votes.values() if v == len(backbones))
_only = {
    name: sum(frozenset(e) in singles for e in H.edges())
    for name, H in backbones.items()
}
assert max(_only, key=_only.get) == "Marginal likelihood"
assert _only["Marginal likelihood"] > len(singles) / 2


def draw_votes(mode):
    pal = style.palette(mode)
    ramp = pal.sequential[1:]  # four steps, low to high
    widths = [0.6, 1.0, 1.6, 2.4]
    fig, ax = plt.subplots(figsize=(7, 6.4), layout="constrained")
    removed = [e for e in S.edges() if frozenset(e) not in votes]
    ax.add_collection(
        LineCollection(
            [(pos_S[u], pos_S[v]) for u, v in removed],
            colors=pal.removed,
            linewidths=0.4,
            zorder=1,
        )
    )
    handles = []
    for n in range(1, len(backbones) + 1):
        edges = [tuple(e) for e, v in votes.items() if v == n]
        ax.add_collection(
            LineCollection(
                [(pos_S[u], pos_S[v]) for u, v in edges],
                colors=ramp[n - 1],
                linewidths=widths[n - 1],
                capstyle="round",
                zorder=1 + n,
            )
        )
        handles.append(
            Line2D(
                [],
                [],
                color=ramp[n - 1],
                lw=widths[n - 1],
                label=f"Kept by {n} of {len(backbones)}",
            )
        )
    xy = np.array([pos_S[n] for n in S])
    ax.scatter(
        *xy.T, s=12, c=pal.node, edgecolors=pal.surface, linewidths=0.8, zorder=8
    )
    handles.append(Line2D([], [], color=pal.removed, lw=1.5, label="Kept by none"))
    ax.set_aspect("equal")
    ax.autoscale_view()
    ax.set_axis_off()
    label_departments(ax, mode)
    ax.set_title("How many of the four backbones keep each edge")
    fig.legend(handles=handles, loc="outside lower center", ncols=5)
    return fig


figures.show(
    draw_votes,
    "votes",
    fmt="png",
    dpi=120,
    width=None,
    # Darker in the light theme, brighter in the dark one.
    alt=lambda mode: (
        "The collaboration network with each edge drawn by how many of the four "
        "backbones keep it: edges kept by more methods are "
        f"{'darker' if mode == 'light' else 'brighter'} and thicker. The "
        f"{'darkest' if mode == 'light' else 'brightest'}, thickest edges sit "
        "inside the four department clusters; edges no method keeps form a "
        "faint gray background."
    ),
    caption=lambda mode: (
        "Agreement between the four backbones of section 4. "
        f"{'Darker' if mode == 'light' else 'Brighter'} and thicker edges are "
        "kept by more methods; the counts are printed above."
    ),
)
# sphinx_gallery_end_ignore

# %%
# The edges every method keeps are the safest to interpret; edges kept by a
# single method deserve less weight. Here most of those come from the
# densest backbone, the marginal likelihood filter's.
#
# What the backbone preserves
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~
#
# In the comparison table of section 4, the disparity backbone keeps a large
# share of the weight with few edges and concentrates on within-department
# edges, but it does not stay connected. Whether that is a problem depends on
# the analysis: for finding groups, a fragmented backbone that separates them
# is fine; for anything based on paths, such as distances or centralities,
# choose a method that keeps the network connected.
# :doc:`/user_guide/evaluation` describes more measures, among them
# Kolmogorov-Smirnov distances between the degree and weight distributions of
# the original and the backbone.
#
# A signed backbone
# ~~~~~~~~~~~~~~~~~
#
# Two researchers who both write many papers, sit in the same building, and never
# write one together: that is also a finding. The tests so far cannot see it, because
# they are *one-tailed*: they only detect edges that are stronger than the null model
# predicts. With ``signed=True``, a scorer runs a *two-tailed* test, and an edge can
# also be significantly *weaker* than predicted. Each edge then gets a ``sign``
# attribute: +1 for stronger, -1 for weaker. Only pairs with an edge are tested, so
# the weaker ones are pairs who work together, but less than their activity suggests.

signed = nb.marginal_likelihood_filter(S, signed=True)
signed_bb = nb.threshold_filter(signed, "ml_pvalue", 0.05, mtc="bh")
parts = {
    sign: signed_bb.edge_subgraph(
        (u, v) for u, v, s in signed_bb.edges(data="sign") if s == sign
    )
    for sign in (1, -1)
}
for sign, H in parts.items():
    label = "positive" if sign > 0 else "negative"
    print(
        f"{label}: {H.number_of_edges():>4} edges, "
        f"{within_department(S, H):.0%} within a department"
    )

# sphinx_gallery_start_ignore
assert within_department(S, parts[1]) > within_department(S, parts[-1])


def draw_signed(mode):
    fig, axes = plt.subplots(1, 2, figsize=(8, 4.7), layout="constrained")
    for ax, (sign, H) in zip(axes, parts.items()):
        style.draw_backbone(
            ax, S, H, pos_S, mode=mode, sign="sign", legend=False, node_size=16
        )
        label_departments(ax, mode)
        label = (
            "Positive: stronger than expected"
            if sign > 0
            else ("Negative: weaker than expected")
        )
        ax.set_title(f"{label}\n{H.number_of_edges()} edges")
    handles = style.legend_handles(mode, signed=True)[:3]
    fig.legend(handles=handles, loc="outside lower center", ncols=3)
    return fig


figures.show(
    draw_signed,
    "signed",
    fmt="png",
    dpi=120,
    width=None,
    alt=(
        "Two drawings of the collaboration network on the same layout. Left, "
        "the positive edges of a signed backbone as solid blue lines, dense "
        "inside each of the four department clusters. Right, the negative edges "
        "as dashed red lines, fewer, many of them running between clusters."
    ),
    caption=(
        "The signed marginal likelihood backbone (BH, :math:`\\alpha = 0.05`), "
        "split into its positive part (solid blue, left) and its negative part "
        "(dashed red, right). The counts are printed above."
    ),
)
# sphinx_gallery_end_ignore

# %%
# The positive part looks like the department structure; the negative part
# holds the collaborations that are rarer than the researchers' activity
# predicts. Analyze the two parts separately.
# :doc:`/tutorials/validating_backbones` shows a pitfall when splitting by
# sign (:func:`~nx_backbone.boolean_filter` treats -1 as true).
#
# .. _hb-report:
#
# 6. Reporting
# ------------
#
# A methods section should name the method and its null model, give
# :math:`\alpha` and the correction, say how much of the network was kept and
# cite both the method and the software.
# :func:`~nx_backbone.describe_backbone` writes that paragraph from the
# arguments you passed to the filter:

print(
    nb.describe_backbone(
        "disparity_filter", alpha=0.05, mtc="bh", original=S, backbone=backbone
    )
)

# %%
# ``style="bibtex"`` returns the same references as BibTeX entries for your
# reference manager:

print(nb.describe_backbone("disparity_filter", alpha=0.05, mtc="bh", style="bibtex"))

# %%
# Add the sensitivity analysis (the table of backbone sizes over
# :math:`\alpha`) and the comparison with other methods.
#
# Where next
# ----------
#
# - **The how-to pages.** :doc:`/tutorials/statistical_backbone` (every
#   statistical scorer), :doc:`/tutorials/structural_methods`,
#   :doc:`/tutorials/comparing_methods` and
#   :doc:`/tutorials/validating_backbones` (the validation steps, with a
#   checklist).
# - **The user guide.** :doc:`/user_guide/workflow` (scorers and filters),
#   :doc:`/user_guide/choosing_method`, :doc:`/user_guide/evaluation` and
#   :doc:`/user_guide/weight_transforms` (what the weights mean to each
#   null model).
# - **The API.** :func:`~nx_backbone.disparity_filter`,
#   :func:`~nx_backbone.marginal_likelihood_filter`,
#   :func:`~nx_backbone.high_salience_skeleton`,
#   :func:`~nx_backbone.maximum_spanning_tree_backbone`,
#   :func:`~nx_backbone.threshold_filter`,
#   :func:`~nx_backbone.adjust_pvalues`,
#   :func:`~nx_backbone.compare_backbones`,
#   :func:`~nx_backbone.consensus_backbone` and
#   :func:`~nx_backbone.describe_backbone`.
#
# References
# ----------
#
# - Benjamini, Y., & Hochberg, Y. (1995). Controlling the false discovery
#   rate: a practical and powerful approach to multiple testing. *Journal of
#   the Royal Statistical Society: Series B*, 57(1), 289-300.
# - Dianati, N. (2016). Unwinding the hairball graph: Pruning algorithms for
#   weighted complex networks. *Physical Review E*, 93, 012304.
#   https://doi.org/10.1103/PhysRevE.93.012304
# - Grady, D., Thiemann, C., & Brockmann, D. (2012). Robust classification
#   of salient links in complex networks. *Nature Communications*, 3, 864.
#   https://doi.org/10.1038/ncomms1847
# - Holm, S. (1979). A simple sequentially rejective multiple test
#   procedure. *Scandinavian Journal of Statistics*, 6(2), 65-70.
# - Knuth, D. E. (1993). *The Stanford GraphBase: A Platform for
#   Combinatorial Computing*, pp. 74-87. ACM Press.
# - Serrano, M. A., Boguñá, M., & Vespignani, A. (2009). Extracting the
#   multiscale backbone of complex weighted networks. *Proceedings of the
#   National Academy of Sciences*, 106(16), 6483-6488.
#   https://doi.org/10.1073/pnas.0808904106
