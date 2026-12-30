"""
.. _tutorial-correlation-networks:

Networks from correlations
==========================

Suppose that 40 gauges on four rivers record the water level every day, and you want to
know which gauges are connected.  You correlate every pair and get 780 numbers.  None
of them is exactly zero, so the network you draw has every possible edge.  The same
happens with stock returns, brain regions, sensors, or the activity of genes over many
samples.  This page is about which of those edges to keep.

A network of counts, such as messages between people, usually starts with many pairs
that have no edge.  A correlation matrix does not, and it has other problems too:

- **every pair has a value**, so the network is complete before you start;
- **noise** gives unrelated series a correlation that is not zero;
- a **common factor**, such as the market or the weather, correlates
  everything with everything;
- **indirect connections**: if A drives B and B drives C, then A and C are
  correlated too, although neither acts on the other.

The example uses simulated series, because only then is the right answer known.  It
goes from the raw data to a backbone and shows at each step what the step repairs, what
it does not, and why the significance filters for counts are the wrong tool here.  You
need to know what a correlation is, and no more linear algebra than that a matrix is a
table.  Every number below is computed when the documentation is built.

.. admonition:: In short

   - **Which series are linked directly?** Use
     :func:`~nx_backbone.partial_correlation_filter`, then a cutoff. Its strongest
     edges here are :ref:`exactly the direct links <cn-direct>`. Do not expect that
     with few observations per series.
   - **Which series form groups?** Use :func:`~nx_backbone.correlation_filter`. Do not
     use it to find who is linked to whom: it finds :ref:`fewer direct links
     <cn-groups>` than the raw correlations do.
   - **What does the whole matrix look like?** Use a spanning tree or a planar graph.
     Do not take it as evidence of a structure: unrelated series give a graph of
     :ref:`the same size <cn-fixed-size>`.
   - **Do not use the filters for counts and shares**, such as the disparity filter.
     Their p-values :ref:`have no meaning for correlations <cn-not-counts>`.
   - The :ref:`steps at the end <cn-steps>` are for your own data, and
     :doc:`/user_guide/choosing_method` covers other kinds of data.
"""

# sphinx_gallery_thumbnail_path = "_static/example_figures/correlation/thumbnail.png"

# %%
# Series with a known structure
# -----------------------------
#
# The example has 40 gauges on four rivers, ten along each, that record the
# daily change in water level.  Each gauge moves with:
#
# - the gauge just **upstream** of it, which is the only direct link;
# - the **weather**, which moves all 40 gauges, some much more than others;
# - its own local noise.
#
# So the right answer has 36 direct links, nine along each river.  Two gauges
# farther apart on one river are linked only indirectly, and gauges on
# different rivers only through the weather.

import warnings

import matplotlib.pyplot as plt
import numpy as np

import nx_backbone as nb

# sphinx_gallery_start_ignore
# isort: split
from _figures import style
from _figures.tutorial import TutorialFigures
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch

figures = TutorialFigures("correlation")
# sphinx_gallery_end_ignore

RIVERS, GAUGES = 4, 10
N = RIVERS * GAUGES
DAYS = 500


def simulate(seed, days=DAYS):
    """Daily changes, one row per gauge; gauges 0-9 are on the first river."""
    rng = np.random.default_rng(seed)
    weather = rng.normal(size=days)
    exposure = rng.uniform(0.2, 2, N)
    level = np.empty((N, days))
    for g in range(N):
        level[g] = rng.normal(size=days)
        if g % GAUGES:  # not the first gauge of a river
            share = rng.uniform(0.5, 0.8)
            level[g] = share * level[g - 1] + np.sqrt(1 - share**2) * level[g]
    return level + exposure[:, None] * weather


def kind(u, v):
    """How two gauges are related in the simulation."""
    if u // GAUGES != v // GAUGES:
        return "other river"
    return "direct" if abs(u - v) == 1 else "indirect"


KINDS = ["direct", "indirect", "other river"]


def count_kinds(G):
    """Number of edges of each kind."""
    found = [kind(u, v) for u, v in G.edges()]
    return [found.count(k) for k in KINDS]


X = simulate(seed=0)
C = np.corrcoef(X).round(9)  # rounding makes the matrix exactly symmetric
raw = nb.to_graph(C - np.eye(N))
print(f"{N} gauges, {raw.number_of_edges()} pairs: every pair has a correlation")
print("pairs by kind:", dict(zip(KINDS, count_kinds(raw))))
between = [w for u, v, w in raw.edges(data="weight") if kind(u, v) == "other river"]
print(f"correlations between rivers: {min(between):.2f} to {max(between):.2f}")

# sphinx_gallery_start_ignore
assert count_kinds(raw) == [36, 144, 600]
# sphinx_gallery_end_ignore

# %%
# The strongest correlations are not the direct links
# ---------------------------------------------------
#
# The usual shortcut is a cutoff: keep the strongest correlations and drop the rest.
# To give it the best possible chance, tell it how many to keep.  There are 36 direct
# links, so keep 36, and then 100, with :func:`~nx_backbone.global_sparsification`,
# which keeps a share of the edges, the heaviest first.


def strongest(G, k):
    """The *k* edges of *G* with the largest weight."""
    H = nb.global_sparsification(G, s=k / G.number_of_edges())
    return nb.boolean_filter(H, "global_sparsification_keep")


def report(label, G):
    direct, indirect, other = count_kinds(G)
    total = G.number_of_edges()
    print(f"{label:<28}{total:>6}{direct:>8}{indirect:>10}{other:>13}")


print(f"{'':<28}{'edges':>6}{'direct':>8}{'indirect':>10}{'other river':>13}")
report("raw, strongest 36", strongest(raw, 36))
report("raw, strongest 100", strongest(raw, 100))

# sphinx_gallery_start_ignore
_raw36, _raw100 = (count_kinds(strongest(raw, k)) for k in (36, 100))
assert 15 < _raw36[0] < 24
assert _raw100[2] > 40
# sphinx_gallery_end_ignore

# %%
# About half of the 36 strongest correlations are direct links.  Of the 100 strongest,
# nearly half join two different rivers.  The reason is the weather.  Two gauges that
# both follow it closely rise and fall together wherever they are, and outrank two
# neighbors on one river that follow it less.  A stricter cutoff does not help,
# because the wrong pairs are among the strongest.
#
# .. _cn-not-counts:
#
# Why not a significance filter?
# ------------------------------
#
# The statistical filters of this package, such as
# :func:`~nx_backbone.disparity_filter` and
# :func:`~nx_backbone.marginal_likelihood_filter`, test whether a weight is more than
# a node's fair share, or more events than the activity of two nodes explains.  A
# correlation is neither:
#
# - It is not a count.  Nothing says how many events a correlation of 0.6
#   is, and the count models need that number.
# - It is not a share.  A node has no budget of correlation to divide: being
#   close to one series does not take anything away from another.
# - Its reliability depends on the **number of observations**, which none of
#   these filters asks for.  Two unrelated series of 500 observations have a correlation
#   of about :math:`1/\sqrt{500} \approx 0.04` in size, and with 20 observations one of
#   about 0.22.  The same correlation of 0.2 is evidence in the first case and noise in
#   the second.
# - It can be negative, which they refuse.
#
# They do run when all correlations happen to be positive, as here, but the answer
# then depends on a unit that you make up:

positive = raw.copy()
assert min(w for *_, w in positive.edges(data="weight")) > 0
for unit in [1, 0.1, 0.01, 0.001]:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # "the weights are not integers"
        H = nb.marginal_likelihood_filter(positive, unit=unit)
    kept = nb.threshold_filter(H, "ml_pvalue", 0.05).number_of_edges()
    print(f"unit = {unit:<6} {kept:>4} 'significant' edges")
H = nb.disparity_filter(positive)
kept = nb.threshold_filter(H, "disparity_pvalue", 0.05).number_of_edges()
print(f"edges that the disparity filter keeps: {kept}")

# sphinx_gallery_start_ignore
assert kept < 10
# sphinx_gallery_end_ignore

# %%
# These p-values have no meaning.  The next two functions are made for
# correlation matrices.  They take the matrix, not a graph, and
# :func:`~nx_backbone.correlation_filter` needs to know how many
# observations it came from.
#
# .. _cn-groups:
#
# Remove the noise and the common factor
# --------------------------------------
#
# Think of the matrix as a sum of patterns.  In one pattern all gauges move together,
# in another the gauges of the first river move against the others, and so on, one
# pattern for each series.  These patterns are the matrix's **modes** (eigenvectors),
# and the **eigenvalue** of a mode says how much of the variation it carries.  The 40
# eigenvalues sum to 40, so an average mode has an eigenvalue of 1.
#
# Noise also gives modes, and some of them lie above 1 by chance.  Random matrix
# theory says how far.  For *N* unrelated series with *T* observations each, the
# largest eigenvalue that noise alone would give is about :math:`(1 + \sqrt{N/T})^2`,
# here :math:`(1 + \sqrt{40/500})^2 \approx 1.65`.
# :func:`~nx_backbone.correlation_filter` (MacMahon & Garlaschelli, 2015) drops every
# mode below that bound.  It also drops the largest mode, in which all series move
# together: here, the weather.

filtered = nb.correlation_filter(C, n_observations=DAYS)
bound = filtered.graph["lambda_plus"]
modes = filtered.graph["eigenvalues"]
print(f"noise bound: {bound:.2f}")
print("modes above it:", ", ".join(f"{x:.1f}" for x in modes))

# sphinx_gallery_start_ignore
eigenvalues = np.linalg.eigvalsh(C)[::-1]
assert len(modes) == 4


def draw_modes(mode):
    pal = style.palette(mode)
    fig, ax = plt.subplots(figsize=(6.4, 3.3))
    rank = np.arange(1, N + 1)
    k = len(modes)
    ax.scatter(
        rank[0],
        eigenvalues[0],
        marker="s",
        s=44,
        facecolors="none",
        edgecolors=pal.muted,
        linewidths=1.3,
    )
    ax.scatter(
        rank[1:k],
        eigenvalues[1:k],
        s=44,
        color=pal.kept,
        edgecolors=pal.surface,
        zorder=3,
    )
    ax.scatter(rank[k:], eigenvalues[k:], marker="x", s=18, color=pal.muted, lw=1.1)
    for at, dy, label in [
        (0, 0, "removed: all gauges move together"),
        (k - 1, 9, "kept: groups of gauges"),
        (17, 16, "removed: no larger than noise"),
    ]:
        ax.annotate(
            label,
            (rank[at], eigenvalues[at]),
            xytext=(9, dy),
            textcoords="offset points",
            va="center",
            color=pal.ink,
        )
    ax.axhline(bound, color=pal.ink, lw=0.8, ls=(0, (3, 2)))
    ax.text(
        N,
        bound * 1.08,
        f"noise bound {bound:.2f}",
        ha="right",
        va="bottom",
        color=pal.ink,
    )
    ax.set_yscale("log")
    ax.set_ylim(0.03, 50)
    ax.set_yticks([0.1, 0.3, 1, 3, 10, 30], ["0.1", "0.3", "1", "3", "10", "30"])
    ax.minorticks_off()
    ax.set_xlabel("Mode, largest first")
    ax.set_ylabel("Eigenvalue (log scale)")
    ax.set_title("What correlation_filter keeps")
    ax.grid(True, axis="y")
    fig.tight_layout()
    return fig


figures.show(
    draw_modes,
    "modes",
    width="85%",
    alt=(
        f"The {N} eigenvalues of the correlation matrix, largest first, on a "
        f"log scale. The largest, {eigenvalues[0]:.1f}, is a hollow square "
        f"marked as removed. The next {len(modes) - 1}, from "
        f"{modes[-1]:.1f} to {modes[1]:.1f}, are filled dots above the dashed "
        f"noise bound at {bound:.2f}. The rest are crosses below it."
    ),
    caption=(
        "The modes of the correlation matrix.  Only those between the noise "
        "bound and the largest one are kept."
    ),
)
# sphinx_gallery_end_ignore

# %%
# What is left is still a weight for every pair, now without the noise and the
# weather, so it needs a cutoff again:

print(f"{'':<28}{'edges':>6}{'direct':>8}{'indirect':>10}{'other river':>13}")
for k in (36, 100):
    report(f"raw, strongest {k}", strongest(raw, k))
    report(f"filtered, strongest {k}", strongest(filtered, k))

# sphinx_gallery_start_ignore
_filt36, _filt100 = (count_kinds(strongest(filtered, k)) for k in (36, 100))
assert _filt100[2] == 0 and _filt36[2] == 0
assert _filt36[0] < _raw36[0]
# sphinx_gallery_end_ignore

# %%
# The links between rivers are gone, but there are also *fewer* direct links than in
# the raw matrix.  Three modes are left, and three numbers for each gauge are enough
# to say which of four rivers it is on, but not where on the river.  To the filter,
# all gauges of a river look alike.  It finds **groups**, so its result is the right
# input for community detection and the wrong one for finding who is linked to whom.
#
# .. _cn-direct:
#
# Separate direct from indirect links
# -----------------------------------
#
# Gauges 1 and 3 on a river are correlated, but only because the water passes gauge 2
# on its way.  Once you know the level at gauge 2, gauge 1 adds nothing about gauge 3.
# The **partial correlation** of two series measures what is left of their correlation
# when all the other series are held fixed, in the way that a regression holds its
# other variables fixed.  For gauges 1 and 3 it is close to zero, and for neighbors it
# is not.
#
# :func:`~nx_backbone.partial_correlation_filter` computes it for every pair.  With
# few observations the calculation is unstable, so the function first shrinks the
# matrix, which means that it moves all correlations some way toward zero.  It chooses
# how far from the number of observations.

partial = nb.partial_correlation_filter(C, n_observations=DAYS)

print(f"{'':<28}{'edges':>6}{'direct':>8}{'indirect':>10}{'other river':>13}")
for k in (36, 100):
    report(f"partial, strongest {k}", strongest(partial, k))

# sphinx_gallery_start_ignore
_part36, _part100 = (count_kinds(strongest(partial, k)) for k in (36, 100))
assert _part36 == [36, 0, 0]
assert _part100[2] > 40
MATRICES = {
    "Raw": raw,
    "Noise and common\nfactor removed": filtered,
    "Partial": partial,
}


def draw_kinds(mode):
    pal = style.palette(mode)
    rng = np.random.default_rng(0)
    colors = [pal.kept, style.categorical(2, mode)[1], pal.muted]
    fig, axes = plt.subplots(1, 3, figsize=(8.0, 3.9), layout="constrained")
    for ax, (label, G) in zip(axes, MATRICES.items()):
        for row, (name, color, marker) in enumerate(zip(KINDS, colors, "osx")):
            y = np.array(
                [w for u, v, w in G.edges(data="weight") if kind(u, v) == name]
            )
            ax.scatter(
                row + rng.uniform(-0.28, 0.28, len(y)),
                y,
                s=13,
                marker=marker,
                color=color,
                alpha=0.75,
                linewidths=0.8 if marker == "x" else 0,
            )
        cutoff = min(w for *_, w in strongest(G, 36).edges(data="weight"))
        ax.axhline(cutoff, color=pal.ink, lw=0.8, ls=(0, (3, 2)))
        ax.set_title(label, fontsize=9.5)
        ax.set_xticks(range(3), ["direct", "indirect", "other\nriver"])
        ax.set_xlim(-0.5, 2.5)
        ax.tick_params(axis="x", length=0)
        ax.grid(True, axis="y")
    axes[0].set_ylabel("Weight of the pair")
    return fig


figures.show(
    draw_kinds,
    "kinds",
    width=None,
    alt=(
        "Three strip charts of the weight of every pair of gauges, split into "
        "direct links, indirect links and pairs on different rivers. In the raw "
        "matrix the three overlap. In the filtered one, pairs on different "
        "rivers lie near or below zero, and direct and indirect links overlap. "
        "In the partial correlations, every direct link is above the dashed "
        "line, and all other pairs are near zero."
    ),
    caption=(
        "Every pair of gauges in the three matrices, by its true kind.  The "
        "dashed line cuts off the 36 strongest pairs."
    ),
)
# sphinx_gallery_end_ignore

# %%
# The 36 strongest partial correlations are the 36 direct links, and the next
# 64 are noise.  Partial correlations give the *order* of the pairs, but no
# cutoff.  The gap in the right panel gives one here, but it is this clear
# because the simulation has 500 observations of 40 series, and strong links.
# With few observations per series, the function may do no better than plain
# correlations, or worse; its Notes have the measurements.
#
# A partial correlation is not a cause, and has no direction.  Only the
# series in your matrix are held fixed: a driver that you did not measure
# still links whatever it moves.
#
# .. _cn-fixed-size:
#
# A backbone of fixed size
# ------------------------
#
# A third approach avoids the cutoff.  The **planar maximally filtered graph**
# (Tumminello et al., 2005) adds the strongest links first and skips any that would
# make the graph impossible to draw without crossings.  The **triangulated** version
# (Massara et al., 2016) builds a similar graph from triangles, much faster.  On a
# complete network of *n* nodes both stop at 3(n - 2) edges, here 3 × 38 = 114, and a
# **maximum spanning tree** at n - 1, here 39.


def planar(G):
    H = nb.planar_maximally_filtered_graph(G)
    return nb.boolean_filter(H, "pmfg_keep")


def triangulated(G):
    H = nb.triangulated_maximally_filtered_graph(G)
    return nb.boolean_filter(H, "tmfg_keep")


def tree(G):
    return nb.boolean_filter(nb.maximum_spanning_tree_backbone(G), "mst_keep")


FIXED = {"spanning tree": tree, "triangulated": triangulated, "planar": planar}
INPUTS = {"raw": raw, "filtered": filtered, "partial": partial}
fixed = {
    (matrix, name): build(G)
    for matrix, G in INPUTS.items()
    for name, build in FIXED.items()
}
print(f"{'':<28}{'edges':>6}{'direct':>8}{'indirect':>10}{'other river':>13}")
for (matrix, name), H in fixed.items():
    report(f"{matrix}, {name}", H)

# sphinx_gallery_start_ignore
_fixed = {key: count_kinds(H) for key, H in fixed.items()}
assert all(
    H.number_of_edges() == 3 * (N - 2)
    for (_, n), H in fixed.items()
    if n != "spanning tree"
)
assert _fixed["raw", "triangulated"][0] >= 32 and _fixed["raw", "planar"][0] >= 34
assert _fixed["raw", "spanning tree"][0] > _raw36[0] + 5
assert _fixed["partial", "spanning tree"] == [36, 0, 3]
assert _fixed["filtered", "spanning tree"][0] < 15
# sphinx_gallery_end_ignore

# %%
# These graphs compare correlations *locally*, so the weather affects them
# much less.  On the raw matrix, the planar graphs hold nearly every direct
# link, and even the spanning tree finds more of them than the 36 strongest
# correlations do.  The result still depends on the input: the tree finds
# every direct link in the partial correlations, and loses most of them after
# :func:`~nx_backbone.correlation_filter`, which has blurred them.
#
# All of these graphs also hold links that are not direct, because their size
# is set by geometry and not by evidence.  Series that have nothing to do
# with one another give a graph of the same size:

unrelated = np.random.default_rng(1).normal(size=(N, DAYS))
C0 = np.corrcoef(unrelated).round(9)
noise_graph = triangulated(nb.to_graph(C0 - np.eye(N)))
checked = nb.correlation_filter(C0, n_observations=DAYS, remove_global_mode=False)
print(f"triangulated graph of unrelated series: {noise_graph.number_of_edges()} edges")
print(f"modes above the noise bound: {len(checked.graph['eigenvalues'])}")

# sphinx_gallery_start_ignore
assert noise_graph.number_of_edges() == fixed["raw", "triangulated"].number_of_edges()
assert not checked.graph["eigenvalues"]
SHOWN = {
    "36 strongest raw": strongest(raw, 36),
    "36 strongest partial": strongest(partial, 36),
    "Triangulated, raw": fixed["raw", "triangulated"],
    "Spanning tree, raw": fixed["raw", "spanning tree"],
}


def draw_rivers(mode):
    pal = style.palette(mode)
    orange = style.categorical(2, mode)[1]
    looks = {
        "other river": (pal.muted, ":", 1.0),
        "indirect": (orange, (0, (3, 2)), 1.1),
        "direct": (pal.kept, "-", 2.4),
    }
    pos = {g: (g % GAUGES, -2.2 * (g // GAUGES)) for g in range(N)}
    fig, axes = plt.subplots(2, 2, figsize=(8.0, 6.2), layout="constrained")
    for ax, (label, H) in zip(axes.flat, SHOWN.items()):
        for z, (name, (color, ls, lw)) in enumerate(looks.items()):
            pairs = [sorted(e) for e in H.edges() if kind(*e) == name]
            if name == "indirect":  # arcs, or they would hide behind the river
                for u, v in pairs:
                    ax.add_patch(
                        FancyArrowPatch(
                            pos[u],
                            pos[v],
                            connectionstyle=f"arc3,rad={-0.62 + 0.05 * (v - u):.2f}",
                            arrowstyle="-",
                            color=color,
                            ls=ls,
                            lw=lw,
                            shrinkA=0,
                            shrinkB=0,
                            zorder=1 + z,
                        )
                    )
            else:
                ax.add_collection(
                    LineCollection(
                        [(pos[u], pos[v]) for u, v in pairs],
                        colors=color,
                        linestyles=ls,
                        linewidths=lw,
                        zorder=1 + z,
                    )
                )
        ax.scatter(
            *np.array(list(pos.values())).T,
            s=30,
            color=pal.node,
            edgecolors=pal.surface,
            linewidths=1,
            zorder=5,
        )
        direct, indirect, other = count_kinds(H)
        ax.set_title(
            f"{label}\n{direct} direct, {indirect} indirect, {other} other",
            fontsize=9.5,
        )
        ax.set_xlim(-0.5, GAUGES - 0.5)
        ax.set_ylim(-2.2 * (RIVERS - 1) - 0.6, 1.9)
        ax.set_axis_off()
    fig.legend(
        handles=[
            Line2D([], [], color=c, ls=ls, lw=lw, label=text)
            for (c, ls, lw), text in zip(
                [looks[k] for k in KINDS],
                ["Direct link", "Indirect, same river", "Different rivers"],
            )
        ],
        loc="outside lower center",
        ncols=3,
        handlelength=2.6,
    )
    return fig


figures.show(
    draw_rivers,
    "rivers",
    width=None,
    thumbnail=True,
    alt=(
        "Four drawings of the gauges as four rows of ten, one row per river. "
        + " ".join(
            f"{label}: {a} direct links, {b} indirect and {c} between rivers."
            for label, (a, b, c) in ((k, count_kinds(H)) for k, H in SHOWN.items())
        )
        + " Direct links are solid lines along the rows, indirect ones dashed "
        "arcs, and links between rivers dotted lines across the rows."
    ),
    caption=(
        "Four backbones of the same series.  Each row is a river; a perfect "
        "backbone has every link along the rows and nothing else."
    ),
)
# sphinx_gallery_end_ignore

# %%
# So run the check on the last line above first.  With
# ``remove_global_mode=False``, :func:`~nx_backbone.correlation_filter` shows
# whether any mode is stronger than noise.  If none is, there is no network to
# draw.
#
# The same over 20 other simulations
# ----------------------------------
#
# The results above come from one simulation.  Here are the averages over 20
# others:

rows = []
for seed in range(1, 21):
    C_s = np.corrcoef(simulate(seed)).round(9)
    raw_s = nb.to_graph(C_s - np.eye(N))
    filtered_s = nb.correlation_filter(C_s, n_observations=DAYS)
    partial_s = nb.partial_correlation_filter(C_s, n_observations=DAYS)
    rows.append(
        [
            *(count_kinds(strongest(G, 36))[0] for G in (raw_s, filtered_s, partial_s)),
            count_kinds(tree(raw_s))[0],
            *(count_kinds(strongest(G, 100))[2] for G in (raw_s, filtered_s)),
            len(filtered_s.graph["eigenvalues"]) - 1,
        ]
    )
rows = np.array(rows)
mean = rows.mean(axis=0)
print("Direct links found, of 36:")
for label, value in zip(
    ["raw, strongest 36", "filtered, strongest 36", "partial, strongest 36"], mean
):
    print(f"  {label:<26}{value:>5.1f}")
print(f"  {'raw, spanning tree':<26}{mean[3]:>5.1f}")
print("Links between rivers among the strongest 100:")
print(f"  {'raw':<26}{mean[4]:>5.1f}\n  {'filtered':<26}{mean[5]:>5.1f}")
lost = rows[:, 6] < RIVERS - 1
print(f"Simulations in which the filter kept fewer than 3 modes: {lost.sum()} of 20")
print(
    f"  links between rivers in those: {rows[lost, 5].mean():.0f}, else "
    f"{rows[~lost, 5].mean():.0f}"
)

# sphinx_gallery_start_ignore
assert mean[1] < mean[0] < mean[3] < mean[2]
assert mean[2] > 35 and mean[4] > 35 > 10 > mean[5]
assert 2 <= lost.sum() <= 8 and rows[lost, 5].mean() > 5 > rows[~lost, 5].mean()
# sphinx_gallery_end_ignore

# %%
# The averages agree with the first simulation, but the filter can fail.  In
# some of the simulations the pattern of one river fell below the noise
# bound, and :func:`~nx_backbone.correlation_filter` removed it with the
# noise.  A strong common factor hides weak groups, so if you expect a group
# that the filter does not show, that is not evidence against it.
#
# .. _cn-steps:
#
# What to do with your own series
# -------------------------------
#
# 1. **Prepare the series.**  Use changes, not levels.  The noise bound
#    assumes that successive observations are independent, and even moderate
#    autocorrelation breaks it; the Notes of
#    :func:`~nx_backbone.correlation_filter` say how badly.
# 2. **Check that there is something to find**, with
#    ``correlation_filter(C, n_observations=T, remove_global_mode=False)``.
# 3. **Choose the tool by the question.**
#
#    - *Which series form groups?*  :func:`~nx_backbone.correlation_filter`,
#      then a cutoff or community detection.
#    - *Which series are linked directly?*
#      :func:`~nx_backbone.partial_correlation_filter`, then a cutoff, if you
#      have at least a few observations per series.
#    - *What does the whole matrix look like?*  A spanning tree, or
#      :func:`~nx_backbone.triangulated_maximally_filtered_graph` for more
#      detail, on the raw matrix.  Neither needs a cutoff, and neither shows
#      when there is nothing to find.
#
# 4. **Say how the size was chosen.**  A share kept, a number of edges or a
#    planar graph is a choice, not a significance level.  Nothing on this page
#    gives a p-value for a single link.
# 5. **Try another cutoff and another stretch of the data**, and report what
#    changes.
#
# Do not use the count-based filters on correlations, and do not threshold the
# matrix *before* the two correlation filters: they need every pair.
#
# Where next
# ----------
#
# - :doc:`/auto_examples/weight_meaning/plot_what_your_weights_mean`: which
#   methods fit counts, shares, distances and similarities.
# - :ref:`tutorial-statistical-nulls`: what the filters for counts assume.
# - API pages: :doc:`/api/index`.
#
# References
# ----------
#
# - MacMahon, M., & Garlaschelli, D. (2015). Community detection for
#   correlation matrices. *Physical Review X*, 5, 021006.
# - Massara, G. P., Di Matteo, T., & Aste, T. (2016). Network filtering for
#   big data: Triangulated maximally filtered graph. *Journal of Complex
#   Networks*, 5(2), 161-178. https://doi.org/10.1093/comnet/cnw015
# - Tumminello, M., Aste, T., Di Matteo, T., & Mantegna, R. N. (2005). A
#   tool for filtering information in complex systems. *Proceedings of the
#   National Academy of Sciences*, 102(30), 10421-10426.
