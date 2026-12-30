"""
.. _tutorial-temporal-backbones:

Temporal backbones, from snapshots to smoothing
===============================================

Two pairs of people each meet in 12 of 24 weeks.  The first pair works on a project
together, meets every week for three months, and then stops.  The second pair runs into
each other now and then, over the whole 24 weeks.  If you add up the meetings, the two pairs look
the same: 12 each.  To tell them apart, you need to know *when* they met.

A network observed over time is a series of networks: who emailed whom each week, which
stations exchanged passengers each hour, which proteins were seen together in each
experiment.  A **temporal backbone** keeps the edges that are important *over time*, and
that can mean several things.  You may want the edges that are seen often, the edges
that last, the edges that a static backbone keeps again and again, or the edges whose
weight stands out once the noise of single observations is averaged out.  Each of these
is a different score, and this page compares them.

This tutorial goes from the raw records to a backbone:

1. three ways to record time (snapshots, events and spans) and binning;
2. collapsing time into one static graph, and what that hides;
3. descriptive scores: how often, how steadily, and how often a static
   backbone keeps an edge;
4. testing an edge's weight around each step, by smoothing the evidence of
   neighboring steps with a Kalman filter, and the risks of that;
5. a hidden Markov model, which allows for missed and stray observations;
6. choosing among them.

The page assumes that you have extracted a static backbone before and know what a
p-value is (:doc:`/quickstart` covers both).  Every number and figure below is computed
when the documentation is built, from small synthetic networks with a fixed seed.
For the calls themselves,
score by score, see the short how-to tutorial
:doc:`/tutorials/temporal_backbones`; for every format conversion, see the
user guide :doc:`/user_guide/temporal`.
"""

# sphinx_gallery_thumbnail_path = "_static/example_figures/temporal/thumbnail.png"

# %%
# Setting up
# ----------
#
# The figures on this page need Matplotlib; the temporal functions need nothing
# beyond the package.

import math
import random
import warnings
from itertools import combinations

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
from matplotlib.collections import PatchCollection
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle

import nx_backbone as nb

# sphinx_gallery_start_ignore
# isort: split
from _figures import style
from _figures.tutorial import TutorialFigures

# Figures are saved as light and dark SVG pairs by the docs' tutorial figure
# helper (docs/_figures/tutorial.py), and the page shows the one that matches
# the reader's theme.
figures = TutorialFigures("temporal")
# sphinx_gallery_end_ignore


def table(header, rows):
    """Print rows as an aligned plain-text table."""
    rows = [[str(c) for c in row] for row in [header, *rows]]
    widths = [max(len(r[i]) for r in rows) for i in range(len(header))]
    for k, row in enumerate(rows):
        print("  ".join(c.ljust(w) for c, w in zip(row, widths)).rstrip())
        if k == 0:
            print("  ".join("-" * w for w in widths))


def key(u, v):
    """An undirected edge as a sorted tuple."""
    return (u, v) if u <= v else (v, u)


# %%
# Starting from your own data
# ---------------------------
#
# This page builds its own small networks, so you can run it as it is.  If you
# have a table with one row per contact and columns ``source``, ``target`` and
# ``time``, two calls turn it into snapshots, one graph per time step.  They
# need pandas:
#
# .. code-block:: python
#
#    import pandas as pd
#
#    df = pd.read_csv("contacts.csv", parse_dates=["time"])
#    events = nb.from_event_table(df)
#    snaps = nb.snapshots_from_events(events, freq="7D")  # one graph per 7 days
#
# - If your columns have other names, pass them to
#   :func:`~nx_backbone.from_event_table` as ``source=``, ``target=`` and
#   ``time=``, and the time column to
#   :func:`~nx_backbone.snapshots_from_events` as well.  For numeric times,
#   ``freq`` is a number.
# - An edge's ``weight`` is its number of rows in the step.  To add up a column
#   instead, name it ``weight`` and pass ``weight="weight"`` to
#   :func:`~nx_backbone.from_event_table`.
# - A node is in a snapshot only if it has a row in that step.  If your nodes
#   were there all the time, add them to every snapshot:
#   ``for G in snaps.values(): G.add_nodes_from(events)``.  This changes the
#   scores (see :ref:`temporal-eligibility`).
#
# Then replace one variable: ``snaps`` in the sections on flattening,
# descriptive scores and the hidden Markov model, and ``sbm`` in the section
# on the Kalman backbone.  The tables on this page compare groups of planted
# edges.  You have no such groups, so cut the scores with
# :func:`~nx_backbone.threshold_filter` instead.

# %%
# Three ways to record time
# -------------------------
#
# Suppose four people wear badges that notice when another badge is near, for an
# eight-hour day.  The badges log **spans**: contacts with a start and an end time.
# Other systems record time differently.  A message log has **events**: each message
# has a single time and no duration.  A survey that is repeated every hour has
# **snapshots**: one ordinary graph for each time **step**, with an edge for every
# contact reported in that hour.
#
# :mod:`nx_backbone.temporal` accepts all three, built from ordinary NetworkX graphs.
# Snapshots are a dict ``{time: graph}``.  Events are a :class:`~networkx.MultiGraph`,
# which can hold several edges between the same two nodes, with a ``time`` on every
# edge. Spans are a multigraph with ``start`` and ``end``.
#
# Here is the badge log, in hours.  Ann and Bob meet briefly and often,
# Bob and Cat once for most of the day, Cat and Dan twice for a while, and
# Ann and Dan once, briefly.

CONTACTS = {
    ("ann", "bob"): [
        (0.2, 0.5),
        (1.1, 1.4),
        (2.0, 2.2),
        (3.4, 3.7),
        (4.5, 4.8),
        (6.1, 6.3),
        (7.2, 7.5),
    ],
    ("bob", "cat"): [(1.0, 6.5)],
    ("cat", "dan"): [(0.5, 2.0), (5.0, 7.5)],
    ("ann", "dan"): [(3.0, 3.5)],
}
PAIRS = list(CONTACTS)

spans = nx.MultiGraph()
for (u, v), contacts in CONTACTS.items():
    for start, end in contacts:
        spans.add_edge(u, v, start=start, end=end)

# %%
# You can convert one form into another.  If you keep only the start of each contact,
# you get events.  If you cut the day into steps of a fixed length ``freq=``, you get
# snapshots, one per step, and a pair is present if any of its spans overlaps the
# step. This is called **binning**.  ``origin=0`` starts the first bin at hour 0.

events = nb.events_from_spans(spans)
hourly = nb.snapshots_from_spans(spans, freq=1, origin=0)
two_hourly = nb.snapshots_from_spans(spans, freq=2, origin=0)

print(
    "Forms:",
    nb.temporal_form(spans),
    nb.temporal_form(events),
    nb.temporal_form(hourly),
)
print(
    f"{events.number_of_edges()} events, {len(hourly)} hourly snapshots, "
    f"{len(two_hourly)} two-hourly snapshots"
)

# sphinx_gallery_start_ignore
assert nb.temporal_form(spans) == "spans"
assert nb.temporal_form(events) == "events"
assert nb.temporal_form(hourly) == "snapshots"
# sphinx_gallery_end_ignore

# %%
# Binning the events instead of the spans loses the durations: an event
# marks only the bin of its onset, so the day-long contact of Bob and Cat
# appears in one hourly snapshot rather than in every hour it covers.

from_events = nb.snapshots_from_events(events, freq=1, origin=0)
for name, snaps in (("spans", hourly), ("events", from_events)):
    steps = [t for t, G in snaps.items() if G.has_edge("bob", "cat")]
    print(f"Bob-Cat present in the hourly snapshots binned from {name}: {steps}")

# sphinx_gallery_start_ignore
_bc_spans = [t for t, G in hourly.items() if G.has_edge("bob", "cat")]
_bc_events = [t for t, G in from_events.items() if G.has_edge("bob", "cat")]
assert len(_bc_events) == 1 and len(_bc_spans) > 4
# sphinx_gallery_end_ignore

# %%
# The figure lays the four records side by side on one time axis.

T_END = 8


# sphinx_gallery_start_ignore
def draw_forms(mode):
    p = style.palette(mode)
    fig, axes = plt.subplots(
        4, 1, figsize=(7.2, 6.0), sharex=True, gridspec_kw={"hspace": 0.55}
    )
    rows = {pair: i for i, pair in enumerate(reversed(PAIRS))}
    labels = [f"{u}–{v}" for u, v in reversed(PAIRS)]
    ax = axes[0]
    for u, v, t in events.edges(data="time"):
        y = rows[(u, v)] if (u, v) in rows else rows[(v, u)]
        ax.plot([t, t], [y - 0.32, y + 0.32], color=p.kept, lw=1.8)
    ax.set_title("Events: one timestamp per contact (onsets)")
    ax = axes[1]
    for u, v, d in spans.edges(data=True):
        y = rows[(u, v)] if (u, v) in rows else rows[(v, u)]
        ax.add_patch(
            Rectangle(
                (d["start"], y - 0.3),
                d["end"] - d["start"],
                0.6,
                facecolor=p.kept,
                linewidth=0,
            )
        )
    ax.set_title("Spans: a start and an end per contact")
    for ax, snaps, width, title in (
        (axes[2], hourly, 1, "Snapshots: spans binned with freq=1 (hours)"),
        (axes[3], two_hourly, 2, "Snapshots: spans binned with freq=2"),
    ):
        for t, G in snaps.items():
            for u, v in G.edges():
                y = rows[(u, v)] if (u, v) in rows else rows[(v, u)]
                ax.add_patch(
                    Rectangle(
                        (t + 0.06, y - 0.3),
                        width - 0.12,
                        0.6,
                        facecolor=p.kept,
                        linewidth=0,
                    )
                )
        for t in snaps:
            ax.axvline(t, color=p.hairline, lw=0.75, zorder=0)
        ax.set_title(title)
    for ax in axes:
        ax.set_yticks(range(len(labels)), labels)
        ax.set_ylim(-0.6, len(labels) - 0.4)
        ax.set_xlim(0, T_END)
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
    axes[-1].set_xlabel("Time (hours)")
    axes[-1].set_xticks(range(T_END + 1))
    return fig


figures.show(
    draw_forms,
    "temporal_forms",
    alt=(
        f"Four timelines on one shared time axis from 0 to {T_END} hours, with "
        "one row per pair of people "
        f"({', '.join(f'{u}-{v}' for u, v in PAIRS)}). The first "
        "shows each contact as a vertical tick at its onset, the second as a "
        "bar from its start to its end, and the last two as filled cells in "
        "one-hour and two-hour bins."
    ),
    caption=(
        "The same badge log as events (onsets only), spans, and snapshots "
        "binned at one and two hours.  Wider bins merge contacts and make brief "
        "and long contacts look alike."
    ),
)
# sphinx_gallery_end_ignore

# %%
# Converting snapshots to events or spans, and back, loses nothing.  Binning events or
# spans does (see the table in :doc:`/user_guide/temporal`), because two contacts in
# the same bin become one edge.  The bin width is therefore a modeling choice: it sets
# what "at the same time" means.  With bins of two hours, a contact at 10:10 and one
# at 11:50 are at the same time; with bins of one hour they are not.

# %%
# Collapsing time
# ---------------
#
# The quickest way to a backbone is to ignore time.
# :func:`~nx_backbone.flatten_temporal` collapses any of the three forms into
# one static weighted graph, with one edge per pair, so every static backbone
# method applies.  The weight depends on ``aggregate=``: counting contacts
# and adding up their durations order the pairs of the same day differently.

by_count = nb.flatten_temporal(spans, aggregate="count")
by_duration = nb.flatten_temporal(spans, aggregate="duration")
table(
    ["Pair", "Contacts (count)", "Hours in contact (duration)"],
    [
        [
            f"{u}–{v}",
            by_count[u][v]["weight"],
            f"{by_duration[u][v]['weight']:.1f}",
        ]
        for u, v in PAIRS
    ],
)


def heaviest(H):
    return max(H.edges, key=lambda e: H.edges[e]["weight"])


print("Heaviest pair by count:", "–".join(heaviest(by_count)))
print("Heaviest pair by duration:", "–".join(heaviest(by_duration)))

# sphinx_gallery_start_ignore
assert key(*heaviest(by_count)) == ("ann", "bob")
assert key(*heaviest(by_duration)) == ("bob", "cat")


def draw_flatten(mode):
    p = style.palette(mode)
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.2), sharey=True)
    labels = [f"{u}–{v}" for u, v in PAIRS]
    ys = range(len(PAIRS))
    for ax, H, title, fmt in (
        (axes[0], by_count, "Weight = number of contacts", "{:.0f}"),
        (axes[1], by_duration, "Weight = hours in contact", "{:.1f}"),
    ):
        values = [H[u][v]["weight"] for u, v in PAIRS]
        ax.barh(ys, values, height=0.55, color=p.kept)
        for y, value in zip(ys, values):
            ax.text(
                value,
                y,
                " " + fmt.format(value),
                va="center",
                ha="left",
                color=p.ink,
                fontsize=8.5,
            )
        ax.set_title(title)
        ax.set_xlim(0, max(values) * 1.25)
        ax.set_xticks([])
        ax.spines["bottom"].set_visible(False)
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0)
    axes[0].set_yticks(list(ys), labels)
    axes[0].invert_yaxis()
    fig.tight_layout()
    return fig


figures.show(
    draw_flatten,
    "temporal_flatten",
    width="90%",
    alt=(
        "Two horizontal bar charts with one bar per pair of people. On the left "
        "the bar length is the number of contacts, on the right the hours in "
        "contact; each bar is labeled with its value. Ann-Bob has the longest "
        "bar on the left and Bob-Cat on the right."
    ),
    caption=(
        "The badge log flattened two ways.  The order of the pairs depends on "
        "whether a weight counts contacts or time in contact."
    ),
)
# sphinx_gallery_end_ignore

# %%
# Decide what a unit of weight should mean before choosing a static method.
# Many static methods compare the weights with a **null model**, a model of the
# weights you would see by chance, and several null models assume that weights
# are counts (see :ref:`tutorial-statistical-nulls`).
#
# What flattening hides
# ~~~~~~~~~~~~~~~~~~~~~
#
# Flattening keeps how much, but not *when*, like the 12 meetings at the top of this
# page. The effect shows in a longer record, so the rest of this tutorial uses two
# synthetic networks.  The first is a sequence of snapshots of 30 people, all present
# in every one of 24 steps, with three kinds of edges:
#
# - a **persistent block**: six heavy edges (weight 10), each active in
#   one run of 12 consecutive steps, starting at a random step.  One of
#   them misses a single step in the middle of its run;
# - **flicker**: six heavy edges, each active in 12 steps chosen at random;
# - **noise**: light edges (weight 1), each pair active with a small
#   probability in every step.

N_PEOPLE, N_STEPS, RUN = 30, 24, 12
P_NOISE = 0.08
rng = np.random.default_rng(1)

block = [(0, 1), (2, 3), (4, 5), (6, 7), (8, 9), (10, 11)]
flicker = [(12, 13), (14, 15), (16, 17), (18, 19), (20, 21), (22, 23)]
planted = set(block) | set(flicker)

snaps = {t: nx.Graph() for t in range(N_STEPS)}
for G in snaps.values():
    G.add_nodes_from(range(N_PEOPLE))
run_start = {}
for e in block:
    run_start[e] = int(rng.integers(0, N_STEPS - RUN + 1))
DROPOUT = (block[0], run_start[block[0]] + RUN // 2)
for e in block:
    for t in range(run_start[e], run_start[e] + RUN):
        if (e, t) != DROPOUT:
            snaps[t].add_edge(*e, weight=10)
for e in flicker:
    for t in rng.choice(N_STEPS, RUN, replace=False):
        snaps[int(t)].add_edge(*e, weight=10)
for G in snaps.values():
    for u, v in combinations(range(N_PEOPLE), 2):
        if (u, v) not in planted and rng.random() < P_NOISE:
            G.add_edge(u, v, weight=1)

flat = nb.flatten_temporal(snaps)
noise = sorted(key(u, v) for u, v in flat.edges if key(u, v) not in planted)
GROUPS = {"Block": block, "Flicker": flicker, "Noise": noise}
print(
    f"{flat.number_of_edges()} distinct edges over {len(snaps)} steps: "
    f"{len(block)} block, {len(flicker)} flicker, {len(noise)} noise"
)

# %%
# Flattened, every block edge and every flicker edge has the same weight
# (twelve observations of weight 10), up to the one missed step.
#
# For a static backbone of the flattened graph, use the **disparity filter**
# (Serrano et al., 2009).  It tests whether each edge takes a larger share
# of a node's total weight than chance would give it; its null model splits
# that total at random over the node's edges.  The result is a **p-value**: the
# probability, under the null model, of a share at least as large as the one
# observed.  Keeping the edges with a p-value below alpha = 0.05 keeps both
# groups alike:

flat_bb = nb.threshold_filter(
    nb.disparity_filter(flat), "disparity_pvalue", 0.05, include_all_nodes=False
)
flat_kept = {key(*e) for e in flat_bb.edges}
table(
    ["Group", "Mean flattened weight", "Kept by the static backbone"],
    [
        [
            name,
            f"{np.mean([flat.edges[e]['weight'] for e in edges]):.1f}",
            f"{len(flat_kept & set(edges))} of {len(edges)}",
        ]
        for name, edges in GROUPS.items()
    ],
)

# sphinx_gallery_start_ignore
assert set(block) | set(flicker) <= flat_kept
# sphinx_gallery_end_ignore

# %%
# The block edges stay on for a stretch, like the pair with the project, and the
# flicker edges come and go, like the pair who run into each other.  The flattened
# graph gives both the same weight, so no static method applied to it can tell them
# apart.

# %%
# Descriptive temporal scores
# ---------------------------
#
# The descriptive scores return the same kind of object as every other
# scorer: one static graph, the union of the observed edges, with a score
# on each edge, ready for :func:`~nx_backbone.threshold_filter`.
# They count over each edge's **eligible steps**, the steps in which both
# of its endpoints are present (here, all 24; see
# :ref:`temporal-eligibility`).
#
# How often, and how steadily
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~
#
# The **observation fraction** is the share of eligible steps in which an edge is
# observed. A pair that meets in 12 of 24 steps has 12/24 = 0.5, whichever steps they
# are.
#
# **Persistence** looks at the order.  Its ``persistence`` score is the share of an
# edge's observed steps whose next step is also observed, an empirical "stays on"
# probability, and ``max_run`` is the length of its longest run of consecutive steps.
# For a pair that meets in 12 steps in a row, 11 of the 12 are followed by another
# meeting, so its persistence is 11/12, or 0.92.  For a pair that meets in 12 steps at
# random, about half are, because the next step is a meeting about half of the time.

obs = nb.observation_fraction(snaps)
pers = nb.persistence(snaps)

# %%
# How often a backbone keeps an edge
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
#
# Another option is a static backbone of each snapshot.  On their own the
# per-step backbones are noisy: their sizes vary from step to step.

ALPHA = 0.05
per_step = {
    t: nb.threshold_filter(nb.disparity_filter(G), "disparity_pvalue", ALPHA)
    for t, G in snaps.items()
}
sizes = [bb.number_of_edges() for bb in per_step.values()]
print(f"Per-step backbones keep between {min(sizes)} and {max(sizes)} edges")

# %%
# **Backbone stability** (:func:`~nx_backbone.backbone_stability`)
# runs the same method on every snapshot with the same cut and scores
# each edge by the share of its eligible steps in which the backbone keeps
# it: a consensus over time, where
# :func:`~nx_backbone.consensus_backbone` is a consensus over
# methods.

stab = nb.backbone_stability(snaps, nb.disparity_filter, threshold=ALPHA)

# sphinx_gallery_start_ignore
for _e in flat.edges:
    _kept = sum(per_step[t].has_edge(*_e) for t in snaps) / len(snaps)
    assert math.isclose(stab.edges[_e]["stability"], _kept)
# sphinx_gallery_end_ignore


def group_mean(H, attr, edges):
    values = [H.edges[e][attr] for e in edges]
    values = [x for x in values if not math.isnan(x)]
    return float(np.mean(values))


SCORES = {
    "Observation fraction": (obs, "obs_fraction"),
    "Persistence": (pers, "persistence"),
    "Longest run (steps)": (pers, "max_run"),
    "Backbone stability": (stab, "stability"),
}
table(
    ["Score (group mean)", *GROUPS],
    [
        [label, *(f"{group_mean(H, attr, e):.2f}" for e in GROUPS.values())]
        for label, (H, attr) in SCORES.items()
    ],
)

# sphinx_gallery_start_ignore
_m = {
    (lab, g): group_mean(H, a, e)
    for lab, (H, a) in SCORES.items()
    for g, e in GROUPS.items()
}
assert (
    abs(_m["Observation fraction", "Block"] - _m["Observation fraction", "Flicker"])
    < 0.05
)
assert (
    abs(_m["Backbone stability", "Block"] - _m["Backbone stability", "Flicker"]) < 0.1
)
assert _m["Persistence", "Block"] > _m["Persistence", "Flicker"] + 0.25
assert _m["Backbone stability", "Noise"] < 0.01
# sphinx_gallery_end_ignore

# %%
# The observation fraction and stability both separate the heavy edges from the noise.
# But they *count* steps, so the block and the flicker score alike.  Persistence looks
# at the *order* of the steps, and separates them.  You can see the difference in the
# figure, where each row is one edge and each column one step.

rows_noise = sorted(
    random.Random(0).sample(noise, 8), key=lambda e: flat.edges[e]["first"]
)
ROWS = [
    ("Block", sorted(block, key=run_start.get)),
    ("Flicker", flicker),
    (f"Noise (8 of {len(noise)})", rows_noise),
]
row_edges = [e for _, edges in ROWS for e in edges]

# Row positions, top to bottom, with one empty row above each group for its
# label.
row_y, label_y = [], []
_y = len(row_edges) + len(ROWS) - 1
for _label, _edges in ROWS:
    label_y.append(_y)
    _y -= 1
    for _e in _edges:
        row_y.append(_y)
        _y -= 1


# sphinx_gallery_start_ignore
def draw_heatmap(mode):
    p = style.palette(mode)
    fig = plt.figure(figsize=(9.6, 6.0))
    grid = fig.add_gridspec(1, 5, width_ratios=[6.2, 1.1, 1.1, 1.1, 1.1], wspace=0.12)
    ax = fig.add_subplot(grid[0])
    strips = [fig.add_subplot(grid[k], sharey=ax) for k in range(1, 5)]
    kept_cells, seen_cells = [], []
    for y, e in zip(row_y, row_edges):
        for t in snaps:
            if per_step[t].has_edge(*e):
                kept_cells.append(Rectangle((t - 0.45, y - 0.42), 0.9, 0.84))
            elif snaps[t].has_edge(*e):
                seen_cells.append(Rectangle((t - 0.22, y - 0.22), 0.44, 0.44))
    ax.add_collection(
        PatchCollection(seen_cells, facecolor=p.node_removed, linewidth=0)
    )
    ax.add_collection(PatchCollection(kept_cells, facecolor=p.kept, linewidth=0))
    ax.set_xlim(-0.6, N_STEPS - 0.4)
    ax.set_ylim(-0.6, label_y[0] + 0.6)
    ax.set_xticks(range(0, N_STEPS, 4))
    ax.set_xlabel("Step")
    ax.set_yticks(row_y, [f"{u}–{v}" for u, v in row_edges], fontsize=7.5)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    for (label, _), y in zip(ROWS, label_y):
        ax.text(
            -0.6,
            y - 0.3,
            label,
            ha="left",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
            color=p.ink,
        )
        if y != label_y[0]:
            for a in (ax, *strips):
                a.axhline(y + 0.5, color=p.hairline, lw=0.75)
    ax.set_title("Edges by step")
    columns = [
        ("Flattened\nweight", flat, "weight", None),
        ("Observation\nfraction", obs, "obs_fraction", (0, 1)),
        ("Persistence", pers, "persistence", (0, 1)),
        ("Backbone\nstability", stab, "stability", (0, 1)),
    ]
    for sax, (title, H, attr, lim) in zip(strips, columns):
        values = [H.edges[e][attr] for e in row_edges]
        ys = row_y
        ok = [(v, y) for v, y in zip(values, ys) if not math.isnan(v)]
        sax.scatter(
            [v for v, _ in ok],
            [y for _, y in ok],
            s=22,
            color=p.kept,
            edgecolors=p.surface,
            linewidths=0.8,
            zorder=3,
        )
        for v, y in zip(values, ys):
            if math.isnan(v):
                sax.text(
                    0.5, y, "n/a", ha="center", va="center", color=p.muted, fontsize=7
                )
        if lim is None:
            top = max(values)
            lim = (-0.06 * top, 1.1 * top)
            sax.set_xticks([0, round(top, -1)])
        else:
            lim = (-0.08, 1.08)
            sax.set_xticks([0, 1])
        sax.set_xlim(*lim)
        sax.grid(True, axis="x")
        sax.set_title(title, fontsize=8.5)
        sax.tick_params(axis="y", left=False, labelleft=False)
        sax.spines["left"].set_visible(False)
    fig.legend(
        handles=[
            Patch(facecolor=p.kept, label="Present, kept by that step's backbone"),
            Line2D(
                [],
                [],
                marker="s",
                linestyle="",
                markersize=4,
                markerfacecolor=p.node_removed,
                markeredgewidth=0,
                label="Present, not kept",
            ),
            Patch(facecolor="none", edgecolor=p.muted, linewidth=0.75, label="Absent"),
        ],
        loc="lower center",
        bbox_to_anchor=(0.45, 0.0),
        ncols=3,
    )
    fig.subplots_adjust(bottom=0.15, top=0.9)
    return fig


figures.show(
    draw_heatmap,
    "temporal_heatmap",
    thumbnail=True,
    alt=(
        "A grid with one row per edge and one column per step, grouped into "
        "block, flicker and a sample of noise edges. Large blue squares mark "
        "steps in which the edge is present and kept by that step's disparity "
        "backbone, small gray squares steps in which it is present but not "
        "kept. Block rows show one solid run, flicker rows scattered squares, "
        "noise rows a few small gray squares. Four narrow dot columns on the "
        "right give each edge's flattened weight, observation fraction, "
        "persistence and backbone stability."
    ),
    caption=(
        "Edges by time.  Block and flicker edges have the same flattened "
        "weight, observation fraction and stability; only persistence, which "
        "reads the order of the steps, tells them apart."
    ),
)
# sphinx_gallery_end_ignore

# %%
# The per-step backbone keeps a heavy edge in some of its steps and drops it in
# others, although its weight is the same in all of them.  The disparity filter judges
# an edge against the other edges of its endpoints, and those change from step to
# step.  Stability averages these changes out.
#
# Persistence has a weakness of its own.  One of the block edges misses a single step,
# which could be a survey that somebody forgot to fill in.  The gap cuts its run in
# two, and its scores drop:

e, t_miss = DROPOUT
print(
    f"Edge {e[0]}–{e[1]} misses step {t_miss}: longest run "
    f"{pers.edges[e]['max_run']} steps, persistence {pers.edges[e]['persistence']:.2f}"
)

# %%
# The hidden Markov model below treats such a gap differently.

# %%
# Smoothing significance over time: the Kalman backbone
# -----------------------------------------------------
#
# The scores so far count observations.  They do not test whether an edge's *weight*
# is significant, and when weights are noisy, a single snapshot rarely shows it.
# There are two obvious ways out, and both have a cost.  You could test every snapshot
# separately and keep the edges that pass in some step.  But with 24 steps every edge
# gets 24 chances to pass, and many pass by accident.  Or you could flatten first and
# test once.  Then the timing is lost.
#
# :func:`~nx_backbone.kalman_backbone` is between the two: it tests every snapshot and
# then combines the evidence of neighboring steps.  Why this helps shows in a small
# calculation.  A p-value of 0.115 is not evidence of anything, and it corresponds to
# a z-score of 1.2.  Now suppose that the edge has the same p-value in two steps in a
# row. The sum of two independent z-scores has a standard deviation of
# :math:`\sqrt{2}`, so the combined z-score is :math:`(1.2 + 1.2) / \sqrt{2} \approx
# 1.70`, and its p-value is 0.045.  Two weak hints that agree are worth more than one.
#
# What goes in and what comes out
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
#
# - **You give** the snapshots, with a weight on each edge, and the name of a
#   static test that returns a p-value, here the disparity filter.  The test is
#   run on every snapshot.
# - **You get** one static graph in which every edge has a p-value for each
#   step (``kalman_pvalues``: is the edge heavy *around* this step?) and one for
#   the whole record (``kalman_pvalue``: is it heavy at any time?).
# - **You choose** ``half_life``, in steps: how fast the influence of a step
#   fades with distance.  The weight of a step halves every ``half_life`` steps
#   away.  A short half-life follows quick changes but averages out less noise;
#   a long one averages out more and blurs the timing.  If you leave it out, the
#   function estimates it from all edges together.  Most edges of a network carry
#   no signal, so that estimate often pools nearly all steps.
#
# By default the **smoother** runs, which uses the steps before and after each
# step.  With ``mode="filter"``, only the steps up to each step count.
#
# What it assumes
# ~~~~~~~~~~~~~~~
#
# The p-values are right only as far as the first three assumptions hold; the
# fourth decides what you can find.
#
# 1. **The static test is right in a single snapshot**: when nothing is going on,
#    its p-value is below 0.05 in 5% of the cases, below 0.1 in 10%, and so on.
#    Many backbone tests do not meet this; see `Which per-step test?`_.
# 2. **Without a signal, the steps are independent.**  Nothing outside the null
#    model makes the same pair look heavy again and again.
# 3. **"No signal" means none in any step.**  A small p-value at step *t* says
#    that there is a signal around *t*, not that it is at *t*.
# 4. **Significance changes slowly**, compared with the half-life.  A signal of a
#    single step is averaged with its quiet neighbors.
#
# See `Limits and risks`_ for the second and the third.
#
# .. note::
#
#    The Kalman filter and smoother are standard; using them to smooth
#    per-snapshot backbone significance is a **novel adaptation** proposed
#    in this library, not a published backbone method.  Read its results
#    with these assumptions and the limits below in mind.
#
# A rising block
# ~~~~~~~~~~~~~~
#
# The second synthetic network is a fixed stochastic block model: 30 nodes
# in three groups of 10, each pair joined with probability 0.3 inside a
# group and 0.05 across.  The edges stay the same in all 24 steps, but
# their weights are drawn afresh in every step, as counts with mean 3.
# Five planted edges inside the first group are **rising**: their mean
# weight is 3 up to step 11, and from step 12 on it grows by a fixed
# amount every step.

RISE, BASE, SLOPE = 12, 3.0, 0.6
rng = np.random.default_rng(11)
links = [
    (u, v)
    for u, v in combinations(range(30), 2)
    if rng.random() < (0.3 if u // 10 == v // 10 else 0.05)
]
rising = [(0, 1), (2, 3), (4, 5), (6, 7), (8, 9)]
links = sorted(set(links) | set(rising))
steady = [e for e in links if e not in rising]


def mean_weight(e, t):
    return BASE * (1 + SLOPE * max(0, t - RISE + 1)) if e in rising else BASE


sbm = {}
for t in range(N_STEPS):
    sbm[t] = nx.Graph()
    sbm[t].add_nodes_from(range(30))
    for e in links:
        sbm[t].add_edge(*e, weight=int(rng.geometric(1 / mean_weight(e, t))))
print(f"{len(links)} edges: {len(rising)} rising, {len(steady)} steady")
print(
    f"Mean weight of a rising edge at the last step: {mean_weight(rising[0], N_STEPS - 1):.1f}"
)


def found(edges):
    """(rising edges among *edges*, other edges among *edges*)."""
    edges = {key(*e) for e in edges}
    return len(edges & set(rising)), len(edges - set(rising))


# %%
# The disparity filter, run on each snapshot, finds some rising edges once
# their weight has grown, but not reliably, and it keeps a few steady
# edges by chance in most steps:

raw = {t: nb.disparity_filter(G) for t, G in sbm.items()}
raw_found = {
    t: found(nb.threshold_filter(raw[t], "disparity_pvalue", ALPHA).edges) for t in sbm
}

# %%
# Now run the Kalman backbone on the same snapshots, with the same filter and
# a half-life of 3 steps, once as the smoother and once as the filter, which
# uses only what you would have known at each step.
# :func:`~nx_backbone.kalman_snapshots` expands the per-step p-values into one
# graph per step, to be cut like any snapshot.

HALF_LIFE = 3
smoothed = nb.kalman_backbone(sbm, "disparity", half_life=HALF_LIFE, seed=0)
online = nb.kalman_backbone(
    sbm, "disparity", half_life=HALF_LIFE, mode="filter", seed=0
)
smooth_found, online_found = (
    {
        t: found(nb.threshold_filter(G, "kalman_pvalue", ALPHA).edges)
        for t, G in nb.kalman_snapshots(H).items()
    }
    for H in (smoothed, online)
)
SHOW = [
    RISE - 4,
    RISE - 2,
    RISE - 1,
    RISE,
    RISE + 1,
    RISE + 2,
    RISE + 4,
    RISE + 6,
    N_STEPS - 1,
]
print(
    f"Rising / other edges kept at p < {ALPHA}, by step (the rise starts at step {RISE}):"
)
table(
    ["Step", *map(str, SHOW)],
    [
        [name, *(f"{d[t][0]}/{d[t][1]}" for t in SHOW)]
        for name, d in (
            ("Per-step disparity", raw_found),
            ("Kalman smoother", smooth_found),
            ("Kalman filter", online_found),
        )
    ],
)

# sphinx_gallery_start_ignore
_late = range(RISE + 2, N_STEPS)
assert all(smooth_found[t][1] == 0 for t in sbm)
assert all(smooth_found[t][0] == len(rising) for t in _late)
assert sum(raw_found[t][1] > 0 for t in sbm) > len(sbm) / 2
assert sum(raw_found[t][0] for t in _late) < len(rising) * len(_late)
assert sum(online_found[t][0] for t in _late) < sum(smooth_found[t][0] for t in _late)
# The numbers in the text below.
assert max(raw_found[t][0] for t in sbm) < 5
assert max(raw_found[t][1] for t in sbm) == 5
assert all(smooth_found[t][0] == 5 for t in range(13, N_STEPS))
assert sum(smooth_found[t][0] for t in range(RISE)) > 0
assert max(online_found[t][0] for t in range(17)) == 2
assert min(online_found[t][0] for t in range(17, N_STEPS)) == 4
# sphinx_gallery_end_ignore

# %%
# Read the table column by column.  The per-step test never keeps all 5 rising edges
# in one step, and it adds up to 5 steady ones.  The smoother keeps all 5 from step 13
# on and never a steady edge, but it also keeps some rising edges *before* the rise,
# because it looks ahead.  The filter does not look ahead, and finds the rise later:
# it keeps at most 2 of the 5 up to step 16, and 4 or 5 of them from step 17 on.
#
# The figure shows every edge's significance over time, as
# ``-log10(p)``: higher is more significant.

P_FLOOR = 1e-4


def series(H, attr, e):
    return [
        -math.log10(
            max(
                H[t].edges[e][attr] if isinstance(H, dict) else H.edges[e][attr][t],
                P_FLOOR,
            )
        )
        for t in range(N_STEPS)
    ]


# sphinx_gallery_start_ignore
def draw_kalman(mode):
    p = style.palette(mode)
    fig, axes = plt.subplots(1, 3, figsize=(9.6, 3.4), sharey=True)
    panels = [
        ("Per-step disparity filter", lambda e: series(raw, "disparity_pvalue", e)),
        (
            f"Kalman smoother (half-life {HALF_LIFE})",
            lambda e: series(smoothed, "kalman_pvalues", e),
        ),
        (
            "Kalman filter (past steps only)",
            lambda e: series(online, "kalman_pvalues", e),
        ),
    ]
    steps = list(range(N_STEPS))
    for ax, (title, get) in zip(axes, panels):
        ax.axvspan(RISE - 0.5, N_STEPS - 0.5, color=p.hairline, lw=0, zorder=0)
        for e in steady:
            ax.plot(steps, get(e), color=p.removed, lw=0.6, zorder=1)
        for e in rising:
            ax.plot(steps, get(e), color=p.kept, lw=1.5, zorder=2)
        ax.axhline(-math.log10(ALPHA), color=p.ink, lw=0.75, ls=(0, (3, 2)), zorder=3)
        ax.set_title(title, fontsize=9)
        ax.set_xlim(0, N_STEPS - 1)
        ax.set_xticks([0, 6, RISE, 18, N_STEPS - 1])
        ax.set_xlabel("Step")
    axes[0].set_ylabel("−log10(p)")
    axes[0].set_ylim(0, -math.log10(P_FLOOR) * 1.05)
    axes[0].text(
        RISE,
        -math.log10(P_FLOOR),
        " weights rise",
        va="top",
        ha="left",
        color=p.muted,
        fontsize=8,
    )
    fig.legend(
        handles=[
            Line2D([], [], color=p.kept, lw=1.5, label=f"Rising edges ({len(rising)})"),
            Line2D(
                [], [], color=p.removed, lw=1.5, label=f"Steady edges ({len(steady)})"
            ),
            Line2D([], [], color=p.ink, lw=0.75, ls=(0, (3, 2)), label="alpha = 0.05"),
            Patch(facecolor=p.hairline, label="Rising period"),
        ],
        loc="lower center",
        bbox_to_anchor=(0.5, -0.06),
        ncols=4,
    )
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    return fig


figures.show(
    draw_kalman,
    "temporal_kalman",
    alt=(
        "Three line charts side by side, sharing a y-axis of minus log10 "
        "p-value against step. Each has one thin gray line per steady edge and "
        f"one blue line per rising edge, a dashed line at p = {ALPHA} and a "
        f"shaded rising period from step {RISE}. On the left the lines are "
        "jagged and some gray lines cross the dashed line. In the middle, the "
        "smoother, the gray lines stay low and smooth while the blue lines "
        f"climb from around step {RISE}, some already before it. On the right, "
        "the filter, the blue "
        "lines climb later."
    ),
    caption=(
        "Per-step significance before and after smoothing, for the rising edges "
        f"(blue) and the steady edges (gray).  P-values below 1e{round(math.log10(P_FLOOR))} are "
        "drawn at "
        "the top."
    ),
)
# sphinx_gallery_end_ignore

# %%
# After smoothing, the steady edges stay low, and the rising ones climb and
# stay up.  The filter, which does not use later steps, detects the rise later
# than the smoother.
#
# How the smoothing works
# ~~~~~~~~~~~~~~~~~~~~~~~
#
# You can skip this part if you only want to use the function.
#
# 1. **From p-value to score.**  Each step's p-value :math:`p_t` becomes a
#    **probit score**, the z-score with that upper-tail probability:
#    :math:`y_t = \Phi^{-1}(1 - p_t)`, where :math:`\Phi` is the standard normal
#    distribution function.  It is about 0 when nothing is going on, 1.64 at
#    p = 0.05, and large when the edge is significant.
# 2. **A slowly drifting level.**  A **local-level model** says that each edge
#    has an underlying level of significance :math:`x_t` that drifts, and that
#    each step's score is that level plus noise:
#
#    .. math::
#
#       x_t = x_{t-1} + \eta_t, \quad \eta_t \sim N(0, q)
#       \qquad\text{and}\qquad
#       y_t = x_t + \varepsilon_t, \quad \varepsilon_t \sim N(0, 1).
#
#    The drift variance :math:`q` is what ``half_life`` sets.
# 3. **Estimating the level.**  The Kalman filter (Kalman, 1960) estimates the
#    level from the steps up to each step; the Rauch-Tung-Striebel smoother
#    (Rauch et al., 1965) also uses the later steps.
# 4. **Back to a p-value.**  The smoothed level is a weighted sum of the scores.
#    If the assumptions hold and no step carries a signal, every score is
#    standard normal, so the spread of that sum is known exactly.  Dividing the
#    level by it gives a smoothed z-score, and the z-score a p-value for each
#    edge and step.
#
# For a fixed :math:`q` this is a weighted Stouffer combination, the usual way
# to add up z-scores of independent tests, localized in time.
#
# The edge-level test
# ~~~~~~~~~~~~~~~~~~~
#
# The per-step p-values are many tests, one per edge and step.  Each edge
# also gets one **edge-level** p-value, ``kalman_pvalue``, which tests its
# largest smoothed z-score over all steps (``kalman_score``) against a simulated
# null.  It is one test per edge, so a correction across edges (here
# Benjamini-Hochberg) is all it needs:

edge_bb = nb.threshold_filter(smoothed, "kalman_pvalue", ALPHA, mtc="bh")
n_rise, n_other = found(edge_bb.edges)
print(
    f"Edge-level backbone (BH at {ALPHA}): {n_rise} of {len(rising)} rising edges, "
    f"{n_other} of {len(steady)} steady edges"
)

# sphinx_gallery_start_ignore
assert n_other == 0 and n_rise >= 3
# sphinx_gallery_end_ignore

# %%
# Which per-step test?
# ~~~~~~~~~~~~~~~~~~~~
#
# The smoother can only be as well calibrated as the test it smooths: any bias
# in the per-step test is added up over neighboring steps.
#
# The disparity filter tests an edge from each of its two endpoints and reports the
# smaller p-value.  Someone who takes two tests and reports the better result passes
# more often than someone who takes one, and the same is true here: the smaller of two
# p-values is pulled toward 0 even when nothing is going on.  For this reason
# ``kalman_backbone`` by default replaces each per-step p-value ``p`` by ``1 − (1 −
# p)²``, the probability that at least one of two independent tests passes at ``p``
# (``sidak=True``, the Šidák correction).  A p-value of 0.05 becomes 0.0975.
#
# The two tests share the edge's weight, so they are not independent, and the
# correction does too much.  The smoothed tests are **conservative**: they pass less
# often than they should.
#
# One way to see the difference is to count, before the rise, how often the
# *steady* edges reach p < 0.05: a calibrated test does so in about 5% of
# edge-steps.

no_sidak = nb.kalman_backbone(
    sbm, "disparity", half_life=HALF_LIFE, sidak=False, seed=0
)


def null_rate(pvalue_at):
    hits = [pvalue_at(e, t) < ALPHA for e in steady for t in range(RISE)]
    return sum(hits) / len(hits)


rates = {
    "Per-step disparity": null_rate(lambda e, t: raw[t].edges[e]["disparity_pvalue"]),
    "Per-step disparity, Šidák-corrected": null_rate(
        lambda e, t: 1 - (1 - raw[t].edges[e]["disparity_pvalue"]) ** 2
    ),
    "Kalman smoother (sidak=True, default)": null_rate(
        lambda e, t: smoothed.edges[e]["kalman_pvalues"][t]
    ),
    "Kalman smoother (sidak=False)": null_rate(
        lambda e, t: no_sidak.edges[e]["kalman_pvalues"][t]
    ),
}
table(
    ["Steady edges, before the rise", "Share with p < 0.05"],
    [[name, f"{rate:.3f}"] for name, rate in rates.items()],
)

# sphinx_gallery_start_ignore
_r = list(rates.values())
assert _r[2] < ALPHA < _r[3]
assert _r[3] > 2 * _r[0]
# sphinx_gallery_end_ignore

# %%
# Without the correction, a small per-step bias becomes a large one after
# smoothing.  With it, the test is conservative: the smoothed backbone above
# keeps no steady edge in any step, at the cost of some power, which shows in
# how late the filter detects the rise.
#
# Tests of counts have another problem: their p-values are discrete.  None of the
# tests below judges each edge once, with p-values that are both continuous and
# reliable:
#
# - :func:`~nx_backbone.disparity_filter`, as here: works with the defaults, and
#   is conservative.
# - Tests of counts, such as :func:`~nx_backbone.noise_corrected_filter` (Coscia &
#   Neffke, 2017) or :func:`~nx_backbone.marginal_likelihood_filter`: their
#   p-values are discrete, so pass ``discrete="raw"``.  The result is valid but
#   conservative.
# - ``noise_corrected_filter`` with ``pvalue_method="delta"``: do not smooth it.
#   Its p-values are continuous but far too small on snapshots with low counts.
# - :func:`~nx_backbone.lans_filter`: refused.  It gives every node's heaviest edge
#   a p-value of exactly 0, signal or not.
#
# The Notes of :func:`~nx_backbone.kalman_backbone` go through the other tests.
#
# Limits and risks
# ~~~~~~~~~~~~~~~~
#
# **Temporal leakage.**  The smoothed p-values test the null of no signal
# at *any* step, not "no signal at this step".  A signal in
# some steps raises the smoothed level of nearby steps too, so the
# smoother can flag an edge *before* its weight changed.  The filter only
# looks back, so it cannot flag an edge early, but it is late:

early = {
    name: sum(d[t][0] for t in range(RISE - HALF_LIFE, RISE))
    for name, d in (
        ("Per-step disparity", raw_found),
        ("Kalman smoother", smooth_found),
        ("Kalman filter", online_found),
    )
}
print(f"Rising edges flagged in the {HALF_LIFE} steps before the rise:")
table(["Method", "Edge-steps flagged"], [[k, v] for k, v in early.items()])

# sphinx_gallery_start_ignore
assert early["Kalman smoother"] > early["Kalman filter"]
assert early["Kalman smoother"] == 6
# sphinx_gallery_end_ignore

# %%
# In these 3 steps the smoother flagged rising edges 6 times, although nothing had
# changed yet.  If you wrote "the group formed in week 9" from the smoothed backbone,
# you would be wrong by some weeks.  Read a smoothed backbone at step *t* as "this
# edge is significant around step *t*", not "at step *t*", and use ``mode="filter"``
# when you need the timing of an onset.  The Notes of
# :func:`~nx_backbone.kalman_backbone` say more on two other risks:
#
# - **Persistent confounders.**  Anything that makes a pair's scores
#   correlated over time under the null, such as a stable effect of the
#   pair that the static test does not model, makes the tests
#   anti-conservative: they pass too often.  Check that each edge's
#   ``kalman_innovations``, its standardized one-step prediction errors,
#   look like white noise.
# - **Many tests.**  The per-step p-values are E × T tests.  Correct them
#   within each step (for example with
#   :func:`~nx_backbone.kalman_snapshots` and
#   ``threshold_filter(..., mtc="bh")``), or use the edge-level
#   ``kalman_pvalue``.

# %%
# Persistent activity: a hidden Markov model
# ------------------------------------------
#
# This section uses the first network again.  Persistence takes every observation at
# face value: one missed step cuts a run in two, and one stray observation starts a
# run.  But records have gaps.  If two people met every week for three months, except
# for one week in the middle, you would probably assume that the project went on and
# the meeting was not written down.
#
# :func:`~nx_backbone.edge_persistence_hmm` makes that assumption explicit.  It
# separates what is true from what is seen.  In truth, each edge is either
# **inactive** or **active** in a step, and tends to stay as it was.  This state is
# hidden.  What you see is a noisy report of it, which is usually right.  Four rates
# describe the model, each a probability per step:
#
# - ``a01``: an inactive edge becomes active;
# - ``a10``: an active edge becomes inactive;
# - ``alpha``: an inactive edge is *seen* all the same (not the significance
#   level of the sections above);
# - ``beta``: an active edge is *missed*.
#
# Nobody tells you these rates, so the function estimates them.  It searches for the
# one set of rates, shared by all edges, that makes the observations most likely; the
# search is called expectation-maximization (EM).  Given the rates, each edge gets
# ``hmm_posterior``, its **posterior** probability of being active in each step given
# all of its observations, and ``hmm_n_active``, the number of steps that its most
# likely sequence of states marks active.  The model is a standard two-state hidden
# Markov model; using it for temporal backbones is a proposal of this library, not a
# published method.

hmm = nb.edge_persistence_hmm(snaps)
fit = hmm.graph["temporal"]["hmm"]
print(
    "Fitted: "
    + ", ".join(f"{k} = {fit[k]:.3f}" for k in ("a01", "a10", "alpha", "beta"))
)
table(
    ["hmm_n_active (group mean)", *GROUPS],
    [
        [
            "Fitted model",
            *(f"{group_mean(hmm, 'hmm_n_active', e):.1f}" for e in GROUPS.values()),
        ]
    ],
)

# %%
# The fit reads the noise as the inactive state, seen now and then (in 9% of the
# steps, ``alpha``), and it fills the block edge's missed step:

e, t_miss = DROPOUT
print(
    f"Posterior that {e[0]}–{e[1]} is active in its missed step {t_miss}: "
    f"{hmm.edges[e]['hmm_posterior'][t_miss]:.3f}"
)

# sphinx_gallery_start_ignore
assert hmm.edges[e]["hmm_posterior"][t_miss] > 0.9
assert group_mean(hmm, "hmm_n_active", noise) < 0.5
assert round(100 * fit["alpha"]) == 9
# sphinx_gallery_end_ignore

# %%
# But it also reads the flicker edges as *active*, for more steps than the block.  One
# set of rates is shared by every edge, so a gap in an edge's record has two
# explanations: the edge switched off (the switching rate ``a10``), or it stayed
# active and was missed (the miss rate ``beta``).  The block stays on, and the flicker
# comes and goes, so no single set of rates fits both.  On these data the most likely
# rates have many misses and slow switching. With those, an edge seen in half of the
# steps from start to end looks like one long active spell that was often missed.  A
# bad start of the search is not the cause: more starts (``n_init=``) find the same
# fit.
#
# What counts as "active" is therefore yours to decide.  If an active edge should be
# seen in nearly every step, fix the miss rate with ``params=``, and the model reads
# the gaps as inactivity instead.

BETA = 0.05
hmm_fixed = nb.edge_persistence_hmm(snaps, params={"beta": BETA})
table(
    ["hmm_n_active (group mean)", *GROUPS],
    [
        [name, *(f"{group_mean(H, 'hmm_n_active', e):.1f}" for e in GROUPS.values())]
        for name, H in (
            ("Fitted model", hmm),
            (f"Miss rate fixed at {BETA}", hmm_fixed),
        )
    ],
)

# sphinx_gallery_start_ignore
assert group_mean(hmm, "hmm_n_active", flicker) > group_mean(hmm, "hmm_n_active", block)
assert group_mean(hmm_fixed, "hmm_n_active", flicker) < group_mean(
    hmm_fixed, "hmm_n_active", block
)
_restarts = nb.edge_persistence_hmm(snaps, n_init=10, seed=0).graph["temporal"]["hmm"]
assert abs(_restarts["beta"] - fit["beta"]) < 1e-3
# sphinx_gallery_end_ignore

# %%
# You can spot this case without knowing the truth.  Next to the fitted
# parameters, ``H.graph["temporal"]["hmm"]`` records ``n_active_steps``,
# the number of steps the most likely paths mark active, and
# ``unobserved_active_share``, the share of them in which the edge was not
# seen.  A large share means that much of the "activity" is inferred
# rather than observed:

fit_fixed = hmm_fixed.graph["temporal"]["hmm"]
table(
    ["Model", "beta", "a10", "Active steps", "Share not observed"],
    [
        [
            name,
            f"{m['beta']:.2f}",
            f"{m['a10']:.3f}",
            f"{m['n_active_steps']}",
            f"{m['unobserved_active_share']:.2f}",
        ]
        for name, m in (
            ("Fitted model", fit),
            (f"Miss rate fixed at {BETA}", fit_fixed),
        )
    ],
)

# sphinx_gallery_start_ignore
assert fit["beta"] > 0.2 and fit["a10"] < fit_fixed["a10"]
assert fit["unobserved_active_share"] > 2 * fit_fixed["unobserved_active_share"]
# sphinx_gallery_end_ignore

# %%
# The data alone cannot always tell this case from a measurement process that
# does miss that many active steps, so the function does not warn; it records
# the numbers and leaves the decision to you.  When the share is large,
# compare ``hmm_n_active`` with the observation fraction and the longest run,
# and fix ``beta`` if you know how the edges were recorded.  Even then the
# switching rates are still shared, and when nearly every edge in the fit is
# persistent they come out so slow that a flickering edge can still read as
# active.
#
# The alternative is to stop sharing the switching rates.  With
# ``n_classes=2`` every edge belongs to one of two latent **classes**, each
# with its own rates, and the fit infers which:

hmm_classes = nb.edge_persistence_hmm(snaps, n_classes=2, n_init=3, seed=0)
classes = hmm_classes.graph["temporal"]["hmm"]["classes"]
table(
    ["Group mean", *GROUPS],
    [
        [attr, *(f"{group_mean(hmm_classes, attr, e):.1f}" for e in GROUPS.values())]
        for attr in ("hmm_class", "hmm_n_active", "hmm_max_run")
    ],
)

# sphinx_gallery_start_ignore
assert all(hmm_classes.edges[e]["hmm_class"] == 0 for e in block)
assert group_mean(hmm_classes, "hmm_class", flicker) > 0.8
assert min(hmm_classes.edges[e]["hmm_max_run"] for e in block) > max(
    hmm_classes.edges[e]["hmm_max_run"] for e in flicker
)
assert (
    abs(
        group_mean(hmm_classes, "hmm_n_active", block)
        - group_mean(hmm_classes, "hmm_n_active", flicker)
    )
    < 1.5
)
assert classes[0]["a10"] < 0.3 < classes[1]["a10"]
# sphinx_gallery_end_ignore

# %%
# Class 0 switches slowly and class 1 fast.  The flicker now reads as fast
# switching, not as misses.  The number of active steps still cannot separate
# the two groups, since both were seen equally often, but the longest active
# run (``hmm_max_run``) can.  A class is a switching rate, not a backbone: the
# noise shares the slow class with the block, because an edge that is almost
# never active does not switch either.

# %%
# The figure compares the raw presence of three edges with both models'
# posteriors: the block edge with the missed step, a flicker edge, and the
# noise edge seen most often.

noisiest = max(noise, key=lambda e: (flat.edges[e]["n_obs"], e))
EXAMPLES = [
    (f"Block edge {DROPOUT[0][0]}–{DROPOUT[0][1]} (one missed step)", DROPOUT[0]),
    (f"Flicker edge {flicker[0][0]}–{flicker[0][1]}", flicker[0]),
    (f"Noise edge {noisiest[0]}–{noisiest[1]} (seen most often)", noisiest),
]


# sphinx_gallery_start_ignore
def draw_hmm(mode):
    p = style.palette(mode)
    c_fit, c_fixed = style.categorical(2, mode)
    fig, axes = plt.subplots(3, 1, figsize=(7.2, 5.0), sharex=True)
    steps = list(range(N_STEPS))
    for ax, (title, e) in zip(axes, EXAMPLES):
        seen = [t for t in steps if snaps[t].has_edge(*e)]
        ax.bar(
            seen,
            [1] * len(seen),
            width=0.8,
            color=p.node_removed,
            linewidth=0,
            zorder=1,
        )
        fitted = [hmm.edges[e]["hmm_posterior"][t] for t in steps]
        fixed = [hmm_fixed.edges[e]["hmm_posterior"][t] for t in steps]
        ax.plot(steps, fitted, color=c_fit, lw=1.8, drawstyle="steps-mid", zorder=3)
        ax.plot(
            steps,
            fixed,
            color=c_fixed,
            lw=1.5,
            ls=(0, (3, 2)),
            drawstyle="steps-mid",
            zorder=4,
        )
        ax.set_ylim(0, 1.05)
        ax.set_yticks([0, 0.5, 1])
        ax.set_title(title, fontsize=9)
        ax.grid(True, axis="y")
    axes[1].set_ylabel("P(active)")
    axes[-1].set_xlabel("Step")
    axes[-1].set_xlim(-0.6, N_STEPS - 0.4)
    fig.legend(
        handles=[
            Patch(facecolor=p.node_removed, label="Observed in that step"),
            Line2D([], [], color=c_fit, lw=1.8, label="Posterior, fitted model"),
            Line2D(
                [],
                [],
                color=c_fixed,
                lw=1.5,
                ls=(0, (3, 2)),
                label=f"Posterior, miss rate fixed at {BETA}",
            ),
        ],
        loc="lower center",
        bbox_to_anchor=(0.5, -0.02),
        ncols=3,
    )
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    return fig


figures.show(
    draw_hmm,
    "temporal_hmm",
    alt=(
        "Three stacked charts against step, one per edge. Gray bars mark the "
        "steps in which the edge is observed. A solid blue line gives the "
        "fitted model's posterior probability that the edge is active, and a "
        "dashed orange line the posterior with the miss rate fixed. For the "
        "block edge both lines are near 1 through the whole run, including the "
        "missed step. For the flicker edge the solid line stays high across the "
        "whole sequence while the dashed line rises and falls with the "
        "observations. For the noise edge both lines stay near 0."
    ),
    caption=(
        "Raw presence (gray bars) against the posterior probability of being "
        "active, for the fitted model (solid) and with the miss rate fixed "
        "(dashed)."
    ),
)
# sphinx_gallery_end_ignore

# %%
# ``hmm_score`` (an edge's largest posterior) and ``hmm_active_fraction``
# (its mean posterior) are **membership scores, not p-values**: they are
# probabilities under a model fitted to the same data, which assumes that
# every edge follows one shared chain (or one of a few).  Cut them with
# :func:`~nx_backbone.threshold_filter`, or use ``hmm_keep``
# (``min_steps=``), but do not read the cut as a significance level.

# %%
# Choosing among them
# -------------------
#
# Each method answers a different question, so the right one depends on
# what "important over time" means for your data.  To compare them,
# score both synthetic networks with every method and take as many
# top-scored edges as there are planted ones (the block in the first
# network, the rising edges in the second).  The table gives the share of
# planted edges among them: 1 means the score ranks every planted edge
# first.  Ties are split evenly, so a score that cannot tell edges apart
# gets the share of planted edges among the tied ones.
#
# The table also has a score that was not used above.
# :func:`~nx_backbone.weight_trend` fits a straight line to each edge's
# weights over its eligible steps, with 0 where the edge is absent.  Its
# slope, ``weight_slope``, is positive when the weight grows.


def top_share(scores, targets):
    """Expected share of *targets* among the top len(targets) scores."""
    k = len(targets)
    values = {e: (-math.inf if math.isnan(s) else s) for e, s in scores.items()}
    cut = sorted(values.values(), reverse=True)[k - 1]
    above = [e for e, s in values.items() if s > cut]
    tied = [e for e, s in values.items() if s == cut]
    hits = sum(e in targets for e in above)
    hits += (k - len(above)) * sum(e in targets for e in tied) / len(tied)
    return hits / k


def scores_of(H, attr):
    return {key(u, v): d[attr] for u, v, d in H.edges(data=True)}


def all_scores(T):
    """Every method's edge score on the snapshots *T*."""
    with warnings.catch_warnings():
        # In the second network every edge is present in every step, so the
        # HMM's two states cannot be told apart and its fit warns.
        warnings.simplefilter("ignore", RuntimeWarning)
        hmm_fit = nb.edge_persistence_hmm(T)
        hmm_beta = nb.edge_persistence_hmm(T, params={"beta": BETA})
    return {
        "Flattened weight": scores_of(nb.flatten_temporal(T), "weight"),
        "Observation fraction": scores_of(nb.observation_fraction(T), "obs_fraction"),
        "Persistence (longest run)": scores_of(nb.persistence(T), "max_run"),
        "Backbone stability": scores_of(
            nb.backbone_stability(T, nb.disparity_filter, threshold=ALPHA), "stability"
        ),
        "Weight trend (slope)": scores_of(nb.weight_trend(T), "weight_slope"),
        "HMM, fitted (mean posterior)": scores_of(hmm_fit, "hmm_active_fraction"),
        f"HMM, beta = {BETA} (mean posterior)": scores_of(
            hmm_beta, "hmm_active_fraction"
        ),
        "Kalman (edge z-score)": scores_of(
            nb.kalman_backbone(T, "disparity", half_life=HALF_LIFE, seed=0),
            "kalman_score",
        ),
    }


compare = {"block": all_scores(snaps), "rising": all_scores(sbm)}
share = {
    (name, target): top_share(compare[target][name], set(edges))
    for target, edges in (("block", block), ("rising", rising))
    for name in compare[target]
}
table(
    ["Method", "Block (network 1)", "Rising (network 2)"],
    [
        [name, f"{share[name, 'block']:.2f}", f"{share[name, 'rising']:.2f}"]
        for name in compare["block"]
    ],
)

# sphinx_gallery_start_ignore
_b = {n: share[n, "block"] for n in compare["block"]}
_r = {n: share[n, "rising"] for n in compare["block"]}
_counting = ("Flattened weight", "Observation fraction", "Backbone stability")
assert _b["Persistence (longest run)"] > 0.9
assert all(_b[n] < 0.6 for n in _counting)
assert _b["HMM, fitted (mean posterior)"] < _b[f"HMM, beta = {BETA} (mean posterior)"]
assert _b["Kalman (edge z-score)"] > max(_b[n] for n in _counting)
for _n in ("Observation fraction", "Persistence (longest run)"):
    assert _r[_n] < 0.2
for _n in ("Weight trend (slope)", "Kalman (edge z-score)"):
    assert _r[_n] > 0.9
# sphinx_gallery_end_ignore

# %%
# Reading the table:
#
# - On the first network, the scores that **count** steps (flattened
#   weight, observation fraction, stability) cannot separate the block from
#   the flicker.  The longest run, which reads the **order** of the steps,
#   can.  The fitted HMM prefers the flicker, as above, until its miss
#   rate is fixed.  The Kalman backbone also favors the block: absent steps
#   count as observed zeros, and significance in consecutive steps adds up
#   where scattered significance does not.
# - On the second network every edge is present in every step, so the
#   presence-based scores tie and do no better than chance, while the
#   scores that read the **weights** find the rise (stability reads them
#   through the per-step backbones).  The weight trend
#   finds it because this rise is a straight line; it is a description,
#   not a test.  The flattened weight finds the rising edges because they
#   end up heavier in total, but it cannot say *when*.
#
# The table summarizes two toy networks; it is not a benchmark.
#
# .. list-table::
#    :header-rows: 1
#    :widths: 22 30 22 26
#
#    * - Method
#      - Question it answers
#      - Output
#      - Use it when
#    * - :func:`~nx_backbone.flatten_temporal`, then a static method
#      - Which pairs are important overall?
#      - A static graph; any static backbone
#      - Timing is not important, or the network is one aggregate by design.
#    * - :func:`~nx_backbone.observation_fraction`
#      - How often is the edge seen?
#      - A share of eligible steps
#      - You want the frequency of contact, or a quick first filter.
#    * - :func:`~nx_backbone.persistence`
#      - Does the edge stay on once it appears?
#      - Run lengths and a "stays on" share
#      - You want lasting edges rather than frequent but scattered ones.
#    * - :func:`~nx_backbone.backbone_stability`
#      - How often does a static backbone keep the edge?
#      - A share of eligible steps
#      - You trust a static method per step and want a consensus over time.
#    * - :func:`~nx_backbone.weight_trend`
#      - Is the edge's weight growing, fading or erratic?
#      - Mean, spread, coefficient of variation, slope
#      - Describing change; it is not a test.
#    * - :func:`~nx_backbone.edge_persistence_hmm`
#      - Is the edge in a persistently active state, allowing for missed and
#        stray observations?
#      - Posterior probabilities (membership scores, not p-values)
#      - Observations are noisy and you can say what an active edge looks
#        like (fix ``params=`` if the fit's idea differs from yours, or use
#        ``n_classes=`` if some edges switch much faster than others).
#    * - :func:`~nx_backbone.kalman_backbone`
#      - Is the edge's weight significant around each step, pooling
#        neighboring steps?
#      - Per-step and edge-level p-values
#      - Weights are noisy and you need a test; mind leakage, use a
#        calibrated per-step test, and correct for multiple tests.
#
# To choose:
#
# 1. **Decide what a step is** (the bin width) and what a weight means
#    before anything else; both change every score.
# 2. **If you need no timing**, flatten and use a static method.
# 3. **If presence is what you have**, start with the observation fraction
#    and persistence; move to the HMM when single missed or stray
#    observations should not count.
# 4. **If weights carry the signal and you need significance**, use
#    ``kalman_backbone`` with the edge-level ``kalman_pvalue``, corrected
#    across edges, and ``mode="filter"`` when onsets must not leak
#    backward.
# 5. **Report** the bin width, the method and its settings (``half_life``,
#    fixed HMM parameters, the per-step test and cut) with the backbone;
#    :func:`~nx_backbone.describe_backbone` writes that paragraph from
#    the scored graph's ``graph["temporal"]`` record.
#
# Where next
# ----------
#
# - API: :doc:`/api/temporal` (every function's parameters, Notes and
#   examples) and :doc:`/api/filters` for
#   :func:`~nx_backbone.threshold_filter` and
#   :func:`~nx_backbone.boolean_filter`.
# - User guide: :doc:`/user_guide/temporal` (the three forms and every
#   conversion) and :ref:`temporal-eligibility` (how absent edges and
#   absent nodes are counted).
# - Tutorials: :doc:`/tutorials/temporal_backbones` (the calls, score by
#   score), :ref:`tutorial-statistical-nulls` (the static tests the Kalman
#   backbone smooths) and :doc:`/tutorials/validating_backbones` (multiple
#   testing).
#
# References
# ----------
#
# - Coscia, M., & Neffke, F. M. (2017). Network backboning with noisy data.
#   *Proceedings of the IEEE International Conference on Data Engineering
#   (ICDE)*, 425-436. https://doi.org/10.1109/ICDE.2017.100
# - Kalman, R. E. (1960). A new approach to linear filtering and prediction
#   problems. *Journal of Basic Engineering*, 82(1), 35-45.
#   https://doi.org/10.1115/1.3662552
# - Rauch, H. E., Tung, F., & Striebel, C. T. (1965). Maximum likelihood
#   estimates of linear dynamic systems. *AIAA Journal*, 3(8), 1445-1450.
#   https://doi.org/10.2514/3.3166
# - Serrano, M. A., Boguñá, M., & Vespignani, A. (2009). Extracting the
#   multiscale backbone of complex weighted networks. *Proceedings of the
#   National Academy of Sciences*, 106(16), 6483-6488.
#   https://doi.org/10.1073/pnas.0808904106
