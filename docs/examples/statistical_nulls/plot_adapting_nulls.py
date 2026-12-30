"""
.. _tutorial-adapting-nulls:

Telling a null model what you know
==================================

You analyze the emails in a company, extract a backbone, and find that people in the same
department write to each other a lot.  You knew that before.  The result is correct, but it is
nothing new, because the **null model** did not know about departments and so could not
expect it.

A backbone method keeps the edges that its null model does not explain.  To find what
you do *not* know yet, put what you know into the null model.

This page continues :ref:`tutorial-statistical-nulls`, which compares the null
models as they are, and shows how to change them:

1. **known groups**, with ``hypergeometric_filter(groups=...)``;
2. **distances and other facts about pairs**, with ``covariate_filter``;
3. **what one event is**, with ``unit=``;
4. **how uneven a node's weights should be**, with ``disparity_filter(a=...)``;
5. what **transforming the weights** does to each method.

Every number below is computed when the documentation is built.

.. admonition:: In short

   - **You know the groups:** use ``hypergeometric_filter(groups=...)``. The backbone
     then shows :ref:`what the groups do not explain <an-groups>`. Do not use groups
     that you found in the same network.
   - **You know distances or other facts about pairs:** use ``covariate_filter``. In a
     simulated trade network it keeps :ref:`only true partners <an-pairs>`, though not
     all of them. Do not give it facts that depend on the weights.
   - **A weight is not one event:** set ``unit=``, which :ref:`changes the size of the
     backbone <an-event>`. Do not feed :ref:`transformed weights <an-transforms>` to a
     count model.
   - **The weights are more even, or more uneven, than the disparity filter assumes:**
     fit :ref:`a="ml" <an-evenness>` once. Do not change *a* until the backbone looks
     right.
   - :ref:`The last section <an-knobs>` sums up the choice. To choose the null model
     itself, see :doc:`/user_guide/choosing_method`.
"""

# sphinx_gallery_thumbnail_path = "_static/example_figures/adapting_nulls/thumbnail.png"

import math
import warnings
from itertools import pairwise

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np

import nx_backbone as nb

# sphinx_gallery_start_ignore
# isort: split
from _figures import style
from _figures.tutorial import TutorialFigures
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from matplotlib.ticker import NullLocator

figures = TutorialFigures("adapting_nulls")
# sphinx_gallery_end_ignore

ALPHA = 0.05


def table(header, rows):
    """Print rows as an aligned plain-text table."""
    rows = [[str(c) for c in row] for row in [header, *rows]]
    widths = [max(len(r[i]) for r in rows) for i in range(len(header))]
    for k, row in enumerate(rows):
        print("  ".join(c.ljust(w) for c, w in zip(row, widths)).rstrip())
        if k == 0:
            print("  ".join("-" * w for w in widths))


# %%
# .. _an-groups:
#
# Known groups
# ------------
#
# Zachary's karate club has 34 members, and the weight of an edge is the
# number of settings in which two of them met.  The club later split into
# two factions, and NetworkX stores the side each member took as the node
# attribute ``"club"``.
#
# :func:`~nx_backbone.hypergeometric_filter` compares each weight with what
# the activity of the two members explains.  With ``groups=``, it also holds
# the total weight within each group, and between every two groups, at its
# observed value.  The question changes from "do these two meet more than
# their activity explains?" to "do they meet more than their activity *and
# their factions* explain?"

K = nx.karate_club_graph()
club = nx.get_node_attributes(K, "club")


def between(H):
    """Edges of *H* that join the two factions."""
    return [(u, v) for u, v in H.edges() if club[u] != club[v]]


karate = {}
for label, groups in [("Activity only", None), ("Activity and factions", "club")]:
    H = nb.hypergeometric_filter(K, groups=groups)
    karate[label] = nb.threshold_filter(H, "hypergeometric_pvalue", ALPHA)
print(f"{K.number_of_edges()} edges, {len(between(K))} of them between the factions")
table(
    ["The null model knows", "Within", "Between"],
    [
        [label, bb.number_of_edges() - len(between(bb)), len(between(bb))]
        for label, bb in karate.items()
    ],
)

# sphinx_gallery_start_ignore
_plain, _told = karate.values()
assert len(between(_plain)) == 1 and _plain.number_of_edges() > 30
assert len(between(_told)) > len(between(K)) / 2
assert _told.number_of_edges() < _plain.number_of_edges()


def draw_karate(mode):
    pal = style.palette(mode)
    cross = style.categorical(2, mode)[1]
    pos = style.layout(K, "karate")
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 4.4), layout="constrained")
    for ax, (label, bb) in zip(axes, karate.items()):
        over = {frozenset(e) for e in between(bb)}
        kept = {frozenset(e) for e in bb.edges()}
        layers = [
            ([e for e in K.edges() if frozenset(e) not in kept], pal.removed, "-", 0.6),
            ([tuple(e) for e in kept - over], pal.kept, "-", 1.6),
            ([tuple(e) for e in over], cross, (0, (3.0, 2.0)), 1.8),
        ]
        for z, (edges, color, ls, lw) in enumerate(layers):
            ax.add_collection(
                LineCollection(
                    [(pos[u], pos[v]) for u, v in edges],
                    colors=color,
                    linestyles=ls,
                    linewidths=lw,
                    zorder=1 + z,
                )
            )
        for name, marker in zip(sorted(set(club.values())), "os"):
            xy = np.array([pos[v] for v in K if club[v] == name])
            ax.scatter(
                *xy.T,
                marker=marker,
                s=44,
                color=pal.node if marker == "o" else pal.surface,
                edgecolors=pal.surface if marker == "o" else pal.node,
                linewidths=1.4,
                zorder=5,
            )
        ax.set_aspect("equal", adjustable="datalim")
        ax.margins(0.05)
        ax.autoscale_view()
        ax.set_axis_off()
        ax.set_title(f"{label}\n{len(kept - over)} within, {len(over)} between")
    fig.legend(
        handles=[
            Line2D([], [], color=pal.kept, lw=1.6, label="Kept, within a faction"),
            Line2D(
                [],
                [],
                color=cross,
                lw=1.8,
                ls=(0, (3.0, 2.0)),
                label="Kept, between factions",
            ),
            Line2D([], [], color=pal.removed, lw=1.2, label="Removed"),
            *(
                Line2D(
                    [],
                    [],
                    ls="",
                    marker=marker,
                    markerfacecolor=pal.node if marker == "o" else pal.surface,
                    markeredgecolor=pal.node,
                    label=name,
                )
                for name, marker in zip(sorted(set(club.values())), "os")
            ),
        ],
        loc="outside lower center",
        ncols=3,
    )
    return fig


figures.show(
    draw_karate,
    "karate_groups",
    thumbnail=True,
    alt=(
        "Two drawings of the karate club, the factions as filled circles and "
        "hollow squares. Left, the null model knows only activity: "
        f"{_plain.number_of_edges() - len(between(_plain))} edges kept within "
        f"the factions and {len(between(_plain))} between them. Right, it also "
        f"knows the factions: {_told.number_of_edges() - len(between(_told))} "
        f"within and {len(between(_told))} between, drawn dashed."
    ),
    caption=(
        "Backbones of the karate club at p < 0.05, without and with the "
        "factions in the null model.  With them, fewer edges inside a faction "
        "stand out, and more of the edges that cross do."
    ),
)
# sphinx_gallery_end_ignore

# %%
# Without the factions, the backbone shows the split: people met inside their
# own faction.  With them, that is expected, and the filter keeps what the
# split does not explain, which includes most of the edges that cross it.
# Neither backbone is better: the first describes the club, the second its
# exceptions.
#
# - **The groups must come from outside the weights.**  Groups found by
#   community detection in the same network were chosen to have heavy edges
#   inside, and the p-values do not account for that choice.  (Even here this
#   is open to argument: the split was recorded later, but these contacts
#   shaped it.)
# - **This network is sparse**, so p < 0.05 is a weak test, for the reason
#   given in :ref:`sparse-networks`.  With every pair counted as a test,
#   little is left of either backbone:

n_pairs = K.number_of_nodes() * (K.number_of_nodes() - 1) // 2
for label, groups in [("Activity only", None), ("Activity and factions", "club")]:
    H = nb.hypergeometric_filter(K, groups=groups)
    strict = nb.threshold_filter(
        H, "hypergeometric_pvalue", ALPHA, mtc="bh", n_tests=n_pairs
    )
    print(
        f"{label}: {strict.number_of_edges()} edges, {len(between(strict))} "
        "between the factions"
    )

# sphinx_gallery_start_ignore
assert strict.number_of_edges() < 6
# sphinx_gallery_end_ignore

# %%
# .. _an-pairs:
#
# Distances and other facts about pairs
# -------------------------------------
#
# Distance is a number for each *pair* of nodes, and so are a shared language,
# a difference in age or the years two firms have been neighbors.
# :func:`~nx_backbone.covariate_filter` takes any number of them.  It fits how
# much each one raises or lowers the weights, together with the activity of
# the nodes, and tests which edges are heavier than all of that predicts.
#
# The example simulates 50 towns on a map, so that the right answer is known.
# Trade between two towns grows with their sizes and falls with their
# distance.  Twelve pairs, chosen at random, are **partners**: they trade
# five times as much as that.


def simulate_trade(n=50, partners=12, seed=0):
    """Trade counts between towns, and the towns' positions in km."""
    rng = np.random.default_rng(seed)
    place = 100 * rng.random((n, 2))
    size = rng.lognormal(0, 0.5, n)
    u, v = np.triu_indices(n, k=1)
    km = np.hypot(*(place[u] - place[v]).T)
    expected = size[u] * size[v] * np.exp(-km / 20)
    expected *= 100 * n / expected.sum()
    special = rng.choice(np.flatnonzero(expected > 0.5), partners, replace=False)
    expected[special] *= 5
    trade = rng.poisson(expected)
    G = nx.Graph()
    G.add_nodes_from(range(n))
    for k in np.flatnonzero(trade):
        G.add_edge(
            int(u[k]), int(v[k]), weight=int(trade[k]), partner=bool(k in special)
        )
    return G, place


T, place = simulate_trade()


def distance(u, v):
    return math.dist(place[u], place[v])


town_pairs = T.number_of_nodes() * (T.number_of_nodes() - 1) // 2
print(f"{T.number_of_edges()} of {town_pairs} pairs of towns trade")

trade_filters = {
    "Sizes only": (nb.marginal_likelihood_filter(T), "ml_pvalue"),
    "Sizes and distance": (
        nb.covariate_filter(T, {"distance": distance}),
        "covariate_pvalue",
    ),
}
trade_backbones = {
    label: nb.threshold_filter(H, attr, ALPHA, mtc="bh", n_tests=town_pairs)
    for label, (H, attr) in trade_filters.items()
}
rows = []
for label, bb in trade_backbones.items():
    partners = sum(flag for *_, flag in bb.edges(data="partner"))
    km = np.median([distance(u, v) for u, v in bb.edges()])
    rows.append([label, partners, bb.number_of_edges() - partners, f"{km:.0f} km"])
table(["The null model knows", "Partners", "Other edges", "Median distance"], rows)
coefficient = trade_filters["Sizes and distance"][0].graph["covariate_coefficients"]
print(f"fitted effect of distance: {coefficient['distance']:.3f} per km (true: -0.050)")

# sphinx_gallery_start_ignore
_sizes, _both = rows
assert _sizes[2] > 80 and _both[2] == 0 and _both[1] == 6
assert abs(coefficient["distance"] + 0.05) < 0.005
PARTNERS = {frozenset((u, v)) for u, v, f in T.edges(data="partner") if f}
assert len(PARTNERS) == 12


def draw_trade(mode):
    pal = style.palette(mode)
    other = style.categorical(2, mode)[1]
    volume = np.array([T.degree(v, weight="weight") for v in T])
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 4.8), layout="constrained")
    for ax, (label, bb) in zip(axes, trade_backbones.items()):
        kept = {frozenset(e) for e in bb.edges()}
        layers = [
            (kept - PARTNERS, other, (0, (3.0, 2.0)), 1.0),
            (PARTNERS - kept, pal.muted, ":", 1.3),
            (kept & PARTNERS, pal.kept, "-", 2.2),
        ]
        for z, (edges, color, ls, lw) in enumerate(layers):
            ax.add_collection(
                LineCollection(
                    [(place[u], place[v]) for u, v in map(tuple, edges)],
                    colors=color,
                    linestyles=ls,
                    linewidths=lw,
                    zorder=1 + z,
                )
            )
        ax.scatter(
            *place.T,
            s=8 + 60 * volume / volume.max(),
            color=pal.node,
            edgecolors=pal.surface,
            linewidths=0.8,
            zorder=5,
        )
        ax.set_aspect("equal")
        ax.set_axis_off()
        ax.set_title(
            f"{label}\n{len(kept & PARTNERS)} partners found, "
            f"{len(kept - PARTNERS)} other edges"
        )
    fig.legend(
        handles=[
            Line2D([], [], color=pal.kept, lw=2.2, label="Partners, kept"),
            Line2D(
                [],
                [],
                color=other,
                lw=1.2,
                ls=(0, (3.0, 2.0)),
                label="Other edges, kept",
            ),
            Line2D([], [], color=pal.muted, lw=1.3, ls=":", label="Partners, missed"),
        ],
        loc="outside lower center",
        ncols=3,
    )
    return fig


figures.show(
    draw_trade,
    "trade_map",
    alt=(
        "Two maps of the simulated towns, larger dots for towns that trade "
        f"more. Left, the null model knows only sizes: {_sizes[2]} ordinary "
        "edges are kept, dashed, nearly all of them short, between close towns, "
        f"and {_sizes[1]} partner edges. Right, it also knows distance: only "
        f"{_both[1]} partner edges are kept, drawn solid, and "
        f"{12 - _both[1]} are missed, drawn dotted."
    ),
    caption=(
        "Backbones of the simulated trade network (Benjamini-Hochberg over all "
        "pairs of towns).  Without distance in the null model, the backbone is "
        "a map of which towns are close."
    ),
)
# sphinx_gallery_end_ignore

# %%
# Given only the sizes of the towns, the backbone is a list of neighbors,
# which is correct but nothing new.  Given the distances too, every edge
# that is left is a partnership, though half of them are too small to be
# told from chance.
#
# This is a favorable case: the filter has the one fact that shapes the
# trade, in the right form, on a dense network of independent counts.  The
# docstring of :func:`~nx_backbone.covariate_filter` has measurements of
# harder ones: on sparse networks there is no gain over the strengths alone.
# When you use it:
#
# - **Give a value for every pair**, not only for those with an edge.  That
#   two close towns do *not* trade is evidence too.
# - **Use only facts that do not depend on the weights.**
# - **For groups, use** ``hypergeometric_filter(groups=...)``.  It holds the
#   weight between every two groups fixed, where a covariate such as "same
#   group" has one effect for all of them.
#
# .. _an-event:
#
# What is one event?
# ------------------
#
# The marginal likelihood, hypergeometric, noise-corrected, covariate and ECM filters
# treat a weight as a number of events.  More events are more evidence: a share that
# could be a fluke over 3 events is convincing over 300.  So their p-values depend on
# the unit in which the weights are counted.  The ``unit=`` argument sets it: the
# models use ``weight / unit`` events.  If your weights are minutes and a call takes
# about ten of them, ``unit=10`` turns 60 minutes into 6 calls.  If each co-appearance
# were really several events (several scenes, say), the unit would be smaller than 1.
#
# This and the next two sections use the co-appearance network of Les
# Misérables, whose weights are counts, and p < 0.05 without a correction,
# because only the change in the backbone matters here.

L = nx.les_miserables_graph()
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
EVENTS = [1, 2, 4, 10]  # events per unit of weight, so unit = 1 / events
COUNT_MODELS = ["MLF", "Hypergeometric", "ECM"]
unit_sweep = {
    name: [
        nb.threshold_filter(
            METHODS[name][0](L, unit=1 / k), METHODS[name][1], ALPHA
        ).number_of_edges()
        for k in EVENTS
    ]
    for name in COUNT_MODELS
}
table(
    ["Method", *(f"unit=1/{k}" if k > 1 else "unit=1" for k in EVENTS)],
    [[name, *counts] for name, counts in unit_sweep.items()],
)

# sphinx_gallery_start_ignore
for _counts in unit_sweep.values():
    assert all(x <= y for x, y in pairwise(_counts))


LINES = ["MLF", "ECM"]  # the hypergeometric line lies on the MLF line


def draw_units(mode):
    p = style.palette(mode)
    colors = style.categorical(len(LINES), mode)
    fig, ax = plt.subplots(figsize=(7.0, 3.4))
    # Direct labels at the line ends, nudged apart where the lines end close.
    label_y, floor = {}, -math.inf
    for name in sorted(LINES, key=lambda n: unit_sweep[n][-1]):
        floor = max(unit_sweep[name][-1], floor + 16)
        label_y[name] = floor
    for name, color, marker in zip(LINES, colors, ["o", "s"]):
        ax.plot(EVENTS, unit_sweep[name], color=color, marker=marker, label=name)
        ax.annotate(
            name,
            (EVENTS[-1], label_y[name]),
            xytext=(8, 0),
            textcoords="offset points",
            va="center",
            color=p.ink,
            fontsize=8.5,
        )
    ax.set_xscale("log")
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xticks(EVENTS, [str(k) for k in EVENTS])
    ax.set_xlim(0.85, 22)
    ax.set_ylim(0, L.number_of_edges())
    ax.set_xlabel("Events per unit of weight (1 / unit, log scale)")
    ax.set_ylabel(f"Edges kept at alpha = {ALPHA}")
    ax.set_title("Count models keep more edges when a weight is more events")
    ax.grid(True, axis="y")
    fig.tight_layout()
    return fig


figures.show(
    draw_units,
    "nulls_units",
    width="85%",
    alt=(
        "A line chart with two labeled lines, marginal likelihood filter "
        "(circles) and ECM (squares), "
        "showing the number of edges kept (vertical) against the number of "
        f"events per unit of weight ({', '.join(map(str, EVENTS))}; log scale). "
        "Every line rises "
        "or stays level."
    ),
    caption=(
        "Edges kept by two count models as each unit of weight counts as "
        "more events; the hypergeometric filter follows the MLF.  The values "
        "are in the table above."
    ),
)
# sphinx_gallery_end_ignore

# %%
# The unit is part of the model: if your weights are minutes, dollars or
# shares, decide what one event is before you trust these methods, and
# report it.  Events should also be independent.  If messages come in
# bursts, one event is a conversation and not a message, and no ``unit=``
# can turn one into the other; :ref:`the validation tutorial <cv-null>`
# shows what goes wrong.
#
# .. _an-evenness:
#
# How uneven should a node's weights be?
# --------------------------------------
#
# The disparity filter assumes that a node's weight shares are as uneven as
# random cut points make them.  Real shares may be more even than that, or
# more uneven.  ``disparity_filter(G, a=...)`` makes the evenness a
# parameter: ``a=1`` is the original filter, ``a > 1`` expects more uneven
# shares (so fewer edges stand out), ``a < 1`` more even ones.  ``a="ml"``
# fits *a* to the network by maximum likelihood.

A_GRID = np.geomspace(0.1, 10, 25)
sweep = [
    nb.threshold_filter(
        nb.disparity_filter(L, a=a), "disparity_pvalue", ALPHA
    ).number_of_edges()
    for a in A_GRID
]
fitted = nb.disparity_filter(L, a="ml")
a_hat = fitted.graph["disparity_a"]
kept_fitted = nb.threshold_filter(fitted, "disparity_pvalue", ALPHA).number_of_edges()
print(f"Fitted a = {a_hat:.3f}: {kept_fitted} edges kept")
plain = nb.threshold_filter(nb.disparity_filter(L), "disparity_pvalue", ALPHA)
print(f"a = 1 (Serrano et al.): {plain.number_of_edges()} edges kept")
a_polya = nb.polya_filter(L).graph["polya_a"]
print(f"Pólya filter's own fitted a: {a_polya:.3f}")

# sphinx_gallery_start_ignore
assert all(x >= y for x, y in pairwise(sweep))
assert a_hat < 1 and kept_fitted > plain.number_of_edges()


def draw_concentration(mode):
    p = style.palette(mode)
    fig, ax = plt.subplots(figsize=(7.0, 3.4))
    ax.plot(A_GRID, sweep, color=p.kept, marker="o", markersize=4)
    marks = [
        (1.0, plain.number_of_edges(), "a = 1, the original filter"),
        (a_hat, kept_fitted, f"fitted a = {a_hat:.2f}"),
    ]
    for a, kept, label in marks:
        ax.axvline(a, color=p.removed, lw=0.75)
        ax.scatter([a], [kept], s=60, c=p.node, edgecolors=p.surface, zorder=3)
        ax.annotate(
            f"{label}: {kept} edges",
            (a, kept),
            xytext=(8, 10),
            textcoords="offset points",
            color=p.ink,
            fontsize=8.5,
        )
    ax.set_xscale("log")
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xticks([0.1, 0.3, 1, 3, 10], ["0.1", "0.3", "1", "3", "10"])
    ax.set_xlabel("Heterogeneity parameter a (log scale)")
    ax.set_ylabel(f"Edges kept at alpha = {ALPHA}")
    ax.set_title("Disparity filter backbone size as the null model varies")
    ax.grid(True, axis="y")
    fig.tight_layout()
    return fig


figures.show(
    draw_concentration,
    "nulls_disparity_a",
    width="85%",
    alt=(
        "A line chart of the number of edges the disparity filter keeps "
        "(vertical) against the parameter a on a log scale (horizontal). The "
        "count falls steadily as a grows. Two labeled points mark a = 1, the "
        "original filter, and the fitted value of a."
    ),
    caption=(
        "Disparity backbone size against *a*.  The labeled points are the "
        "original filter (``a=1``) and the maximum-likelihood fit."
    ),
)
# sphinx_gallery_end_ignore

# %%
# The fitted *a* is below 1: Les Misérables' weight shares are more even
# than the original null model assumes, so an edge needs less of a node's
# strength to stand out, and the fitted filter keeps more edges.  The
# parameter means the same thing as the Pólya filter's reinforcement
# parameter, but the two fits use different likelihoods (shares here,
# integer counts there), so their estimates differ.  Whatever *a* you use,
# report it with the backbone.
#
# .. _an-transforms:
#
# Transforming the weights
# ------------------------
#
# :func:`~nx_backbone.transform_weights` returns a copy of the graph with
# transformed weights, for example ``log(1 + w)`` to shorten a heavy tail.
# Whether that changes a backbone depends on what the method reads from a
# weight: only the order of a node's weights (LANS), a node's shares
# (disparity), or counts of events (the count models).  The next cell
# compares the original weights, every weight times 4 (a change of scale),
# and ``log(1 + w)`` (an increasing but nonlinear transform).  The Pólya
# filter is given its fitted *a* from the original weights, because its fit
# needs integer weights.

VARIANTS = {
    "original": L,
    "4 w": nb.transform_weights(L, lambda w: 4 * w),
    "log(1 + w)": nb.transform_weights(L, math.log1p),
}


def backbone_of(name, H):
    score, attr = METHODS[name]
    scored_h = score(H, a=a_polya) if name == "Pólya" else score(H)
    return {frozenset(e) for e in nb.threshold_filter(scored_h, attr, ALPHA).edges()}


warned = set()
transformed = {}
for name in METHODS:
    for label, H in VARIANTS.items():
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            transformed[name, label] = backbone_of(name, H)
        if caught:
            warned.add(name)

rows = []
for name in METHODS:
    base = transformed[name, "original"]
    cells = [
        f"{len(transformed[name, label])}"
        + ("" if transformed[name, label] == base else " (changed)")
        for label in VARIANTS
    ]
    rows.append([name, *cells])
table(["Method", *(f"edges, {label}" for label in VARIANTS)], rows)
print("\nWarned that log(1 + w) weights are not counts:", ", ".join(sorted(warned)))

# sphinx_gallery_start_ignore
for _label in ("4 w", "log(1 + w)"):
    assert transformed["LANS", _label] == transformed["LANS", "original"]
assert transformed["Disparity", "4 w"] == transformed["Disparity", "original"]
assert transformed["Disparity", "log(1 + w)"] != transformed["Disparity", "original"]
for _name in COUNT_MODELS:
    assert transformed[_name, "4 w"] != transformed[_name, "original"]
    # Multiplying counts by 4 is the same as counting each unit as 4 events.
    assert len(transformed[_name, "4 w"]) == unit_sweep[_name][EVENTS.index(4)]
assert set(COUNT_MODELS) <= warned
assert transformed["Pólya", "4 w"] != transformed["Pólya", "original"]
assert transformed["GloSS", "4 w"] == transformed["GloSS", "original"]
# sphinx_gallery_end_ignore

# %%
# The results agree with the invariance table in
# :doc:`/user_guide/weight_transforms`:
#
# - **LANS** uses only the order of each node's weights, so neither
#   transform changes it.
# - The **disparity filter** uses shares, which a change of scale leaves
#   alone and ``log(1 + w)`` does not.  After the transform it tests
#   whether the *log*-weights are a random split of their sum: a different
#   hypothesis, which may be the one you want, but report it as such.
# - The **count models** change under both.  Multiplying every weight by 4
#   is exactly the same as ``unit=1/4`` above, and after ``log(1 + w)`` the
#   weights are no longer counts, so those methods warn.  Use ``unit=`` for
#   a change of unit, and do not feed them transformed weights.
# - The **Pólya filter** reads integer weights as urn draws, so it changes
#   under both, like the count models.  **GloSS** draws its null weights
#   from the network's own weights, so a change of scale moves the null
#   with them; ``log(1 + w)`` does not, because sums of log-weights behave
#   differently from sums of weights.

# %%
# .. _an-knobs:
#
# Choosing what to change
# -----------------------
#
# - **Something known makes some pairs heavy.**  Put it in the null model, and
#   report both backbones if the difference is of interest: groups in
#   :func:`~nx_backbone.hypergeometric_filter`, anything else in
#   :func:`~nx_backbone.covariate_filter`.
# - **The weights are counts of something larger or smaller than one event.**
#   Set ``unit=``.
# - **The disparity filter keeps too little or too much.**  Fit ``a="ml"``
#   once and report it.  Do not change *a* until the backbone looks right:
#   that is choosing the result.
# - **The weights have a heavy tail.**  Leave them alone for a count model,
#   and pick a method that suits them.  A transform changes the hypothesis.
#
# Whatever you change, check the result: :func:`~nx_backbone.check_null`
# simulates the null model you ended up with and compares it with your
# network (:ref:`cv-null`).
#
# Where next
# ----------
#
# - :ref:`tutorial-statistical-nulls`: the null models as they are, and why
#   sparse networks need a correction over all pairs.
# - :doc:`/user_guide/weight_transforms`: which methods a transform changes.
# - :doc:`/auto_examples/weight_meaning/plot_what_your_weights_mean`: counts,
#   shares, distances and similarities.
# - :doc:`/api/statistical`: every parameter.
#
# References
# ----------
#
# - Casiraghi, G., Nanumyan, V., Scholtes, I., & Schweitzer, F. (2017).
#   From relational data to graphs: Inferring significant links using
#   generalized hypergeometric ensembles. In *Social Informatics (SocInfo
#   2017)*, 111-120.
# - Marcaccioli, R., & Livan, G. (2019). A Pólya urn approach to information
#   filtering in complex networks. *Nature Communications*, 10, 745.
#   https://doi.org/10.1038/s41467-019-08667-3
# - Santos Silva, J. M. C., & Tenreyro, S. (2006). The log of gravity.
#   *Review of Economics and Statistics*, 88(4), 641-658.
# - Serrano, M. A., Boguñá, M., & Vespignani, A. (2009). Extracting the
#   multiscale backbone of complex weighted networks. *Proceedings of the
#   National Academy of Sciences*, 106(16), 6483-6488.
#   https://doi.org/10.1073/pnas.0808904106
# - Zachary, W. W. (1977). An information flow model for conflict and
#   fission in small groups. *Journal of Anthropological Research*, 33(4),
#   452-473.
