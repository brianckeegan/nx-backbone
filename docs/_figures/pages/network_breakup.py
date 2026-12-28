"""Figures of ``docs/user_guide/network_breakup.rst``.

They read the results that ``scripts/run_network_breakup.py`` stored in
``docs/_data``; nothing is computed here.
"""

from __future__ import annotations

import csv
import functools
import statistics
from collections import defaultdict

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

import nx_backbone as nb
from _figures import style
from _figures.pages import figure
from _figures.pages.network_benchmark import DATA, _shares
from benchmarks.benchmarks import networks as nw

NETWORKS = tuple(nb.dataset_info())
#: One color for each idea; the four tests and the three scores share theirs.
GROUPS = {
    "statistical tests": (
        "disparity_filter",
        "lans_filter",
        "noise_corrected_filter",
        "marginal_likelihood_filter",
    ),
    "largest weights": ("global_threshold_filter",),
    "shortest paths": ("high_salience_skeleton",),
    "shared neighbors": (
        "jaccard_backbone",
        "adamic_adar_index",
        "neighborhood_overlap",
    ),
    "bipartite or hypergraph tests": (
        "sdsm",
        "fixedrow",
        "fixedcol",
        "statistically_validated_hypergraph",
    ),
}
OWN_SIZE = {
    "maximum_spanning_tree_backbone": ("s", "spanning tree"),
    "metric_backbone": ("D", "metric backbone"),
    "mdl_hypergraph_backbone": ("^", "shortest description"),
}
LEVELS = (
    "disparity_filter",
    "lans_filter",
    "noise_corrected_filter",
    "marginal_likelihood_filter",
    "sdsm",
    "fixedrow",
    "fixedcol",
    "statistically_validated_hypergraph",
)
CUTOFFS = ("high_salience_skeleton", "jaccard_backbone")


@functools.cache
def rows(name):
    """The rows of one stored table, as dictionaries of strings."""
    with open(DATA / f"breakup_{name}.csv", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


@functools.cache
def curves():
    """``{(network, method): array of (edges, largest, others)}``."""
    found = defaultdict(list)
    for row in rows("curves"):
        point = [float(row[key]) for key in ("edges", "largest", "others")]
        found[row["network"], row["method"]].append(point)
    return {key: np.array(points) for key, points in found.items()}


def _full(network):
    """The share of nodes in the largest component of the full network."""
    return curves()[network, "random"][0, 1]


def summary(measure):
    """``{(method, network): value}`` of one column of the summary."""
    return {
        (row["method"], row["network"]): float(row[measure]) for row in rows("summary")
    }


def _median(measure, method):
    values = [v for (m, _), v in summary(measure).items() if m == method]
    return statistics.median(values)


def _strictness(ax):
    ax.set_xscale("log")
    ax.set_xlim(1, 0.002)
    ax.set_xticks([1, 0.1, 0.01], ["100%", "10%", "1%"])
    ax.minorticks_off()


def _edges_alt():
    each = "; ".join(
        f"{method} {_median('edges90', method):.0%}"
        for group in GROUPS.values()
        for method in group
    )
    return (
        f"{len(NETWORKS)} line charts, one per network: the share of the largest component that "
        "is left, against the share of edges kept, from all to 0.2%. The median share "
        f"of edges that keeps 90% of the largest component: {each}; random order "
        f"{_median('edges90', 'random'):.0%}."
    )


@figure(
    "edges",
    alt=_edges_alt,
    caption=(
        "How much of the largest component is left, as each method keeps fewer edges. "
        "100% is the largest component of the full network. Dashed: edges removed in "
        "random order, the average of 20 runs. Dotted: the number of edges that a "
        "spanning tree needs. Markers: methods that choose their own size."
    ),
)
def draw_edges(mode):
    pal = style.palette(mode)
    colors = dict(zip(GROUPS, style.categorical(len(GROUPS), mode), strict=True))
    fig, axes = plt.subplots(5, 3, figsize=(7.4, 9.8), sharex=True, sharey=True)
    fig.subplots_adjust(wspace=0.08, hspace=0.24)
    for ax in axes.flat[len(NETWORKS) :]:  # the legend goes there
        ax.set_axis_off()
    for ax in axes.flat[len(NETWORKS) - 3 : len(NETWORKS)]:
        ax.tick_params(labelbottom=True)
    for ax, network in zip(axes.flat, NETWORKS, strict=False):
        full = _full(network)
        tree = curves()[network, "maximum_spanning_tree_backbone"][0, 0]
        ax.axvline(tree, color=pal.muted, lw=0.9, ls=":", zorder=1)
        for group, methods in GROUPS.items():
            for method in methods:
                if (network, method) in curves():
                    x, y, _ = curves()[network, method].T
                    ax.plot(x, y / full, color=colors[group], lw=1.3, zorder=3)
        x, y, _ = curves()[network, "random"].T
        ax.plot(x, y / full, color=pal.ink, lw=1.3, ls=(0, (4, 2)), zorder=4)
        for method, (marker, _) in OWN_SIZE.items():
            if (network, method) in curves():
                [[x, y, _]] = curves()[network, method]
                look = {"mfc": pal.surface, "mec": pal.ink, "ms": 5, "zorder": 5}
                ax.plot(x, y / full, marker, clip_on=False, **look)
        ax.set_title(network, fontsize=8.5)
        ax.set_ylim(0, 1.03)
        ax.set_yticks([0, 0.5, 1], ["0%", "50%", "100%"])
        ax.grid(True)
        _strictness(ax)
    fig.supxlabel("edges kept (stricter to the right)", fontsize=9, y=0.06)
    fig.supylabel("largest component left", fontsize=9, x=0.03)
    handles = [Line2D([], [], color=c, lw=2, label=g) for g, c in colors.items()]
    handles.append(
        Line2D([], [], color=pal.ink, lw=1.5, ls=(0, (4, 2)), label="random order")
    )
    for marker, label in OWN_SIZE.values():
        look = {"mfc": pal.surface, "mec": pal.ink, "ms": 5, "ls": ""}
        handles.append(Line2D([], [], marker=marker, label=label, **look))
    fig.legend(
        handles=handles,
        loc="center",
        bbox_to_anchor=(0.66, 0.15),
        ncol=2,
        fontsize=8,
    )
    return fig


#: The methods in the columns of the breakdown, with their idea.
COLUMNS = {
    "global_threshold_filter": "largest weights",
    "disparity_filter": "disparity filter",
    "high_salience_skeleton": "shortest paths",
    "jaccard_backbone": "shared neighbors",
    "random": "random order",
}


def _parts_at(network, method, share):
    """Shares of nodes in the largest component, in others, and in none."""
    points = curves()[network, method]
    _, largest, others = points[np.abs(points[:, 0] - share).argmin()]
    return largest, others, max(0.0, 1 - largest - others)


def _parts_alt():
    each = "; ".join(
        f"{idea} "
        + ", ".join(
            f"{statistics.median(part):.0%}"
            for part in zip(
                *(_parts_at(network, method, 0.1) for network in NETWORKS),
                strict=True,
            )
        )
        for method, idea in COLUMNS.items()
    )
    return (
        "A grid of area charts with a row per network and a column per method. Each "
        "splits the nodes into those in the largest component, in smaller components, "
        "and without an edge, as fewer edges are kept. Medians over the networks at "
        f"10% of the edges, in that order: {each}."
    )


@figure(
    "parts",
    alt=_parts_alt,
    caption=(
        "Where the nodes go. Strong color: in the largest component. Faint color: in "
        "a smaller one. Empty: without an edge. Fewer edges are kept from left to right, "
        "from 100% to 0.2%."
    ),
)
def draw_parts(mode):
    pal = style.palette(mode)
    fig, axes = plt.subplots(
        len(NETWORKS), len(COLUMNS), figsize=(7.4, 9.6), sharex=True, sharey=True
    )
    fig.subplots_adjust(wspace=0.08, hspace=0.18)
    light = _shares(mode)(0.28)
    for network, line in zip(NETWORKS, axes, strict=True):
        for method, ax in zip(COLUMNS, line, strict=True):
            x, largest, others = curves()[network, method].T
            ax.fill_between(x, 0, largest, color=pal.kept, lw=0)
            ax.fill_between(x, largest, largest + others, color=light, lw=0)
            ax.set_ylim(0, 1)
            ax.set_yticks([0, 1], ["0%", "100%"], fontsize=6)
            _strictness(ax)
            ax.tick_params(axis="x", labelsize=6.5)
        line[0].set_ylabel(network, rotation=0, ha="right", va="center", fontsize=7.5)
        line[0].yaxis.set_label_coords(-0.42, 0.5)
    for idea, ax in zip(COLUMNS.values(), axes[0], strict=True):
        ax.set_title(idea, fontsize=8.5)
    fig.supxlabel("edges kept (stricter to the right)", fontsize=9, y=0.065)
    return fig


def _settings_of(method):
    """``{network: ([setting], [share left])}``."""
    found = defaultdict(lambda: ([], []))
    for row in rows("settings"):
        if row["method"] == method:
            found[row["network"]][0].append(float(row["setting"]))
            found[row["network"]][1].append(float(row["largest"]))
    return dict(found)


def left_at(method, setting):
    """The median share of the largest component left at one *setting*."""
    values = [
        left[settings.index(setting)]
        for settings, left in _settings_of(method).values()
    ]
    return statistics.median(values)


def _settings_alt():
    levels = "; ".join(
        f"{m} {left_at(m, 0.05):.0%} at 0.05 and {left_at(m, 1e-4):.0%} at 0.0001"
        for m in LEVELS
    )
    cutoffs = "; ".join(f"{m} {left_at(m, 0.5):.0%} at 0.5" for m in CUTOFFS)
    return (
        "Ten line charts, one per method: the share of the largest component that is "
        "left, against the significance level or the cutoff. Medians over the networks: "
        f"{levels}; {cutoffs}."
    )


@figure(
    "settings",
    alt=_settings_alt,
    caption=(
        "The same, against the setting that you choose. Thin lines: single networks. "
        "Thick line: their median. The dotted line marks the usual setting."
    ),
)
def draw_settings(mode):
    pal = style.palette(mode)
    fig, axes = plt.subplots(2, 5, figsize=(7.4, 3.9), sharey=True)
    fig.subplots_adjust(wspace=0.1, hspace=0.62)
    for ax, method in zip(axes.flat, (*LEVELS, *CUTOFFS), strict=True):
        found = list(_settings_of(method).values())
        for settings, left in found:
            ax.plot(settings, left, color=pal.removed, lw=0.9)
        middle = np.median([left for _, left in found], axis=0)
        ax.plot(found[0][0], middle, color=pal.kept, lw=2)
        if method in LEVELS:
            ax.set_xscale("log")
            ax.set_xlim(0.5, 1e-10)
            ax.set_xticks([1e-1, 1e-5, 1e-9])
            ax.minorticks_off()
            usual = 0.01 if method == "statistically_validated_hypergraph" else 0.05
            ax.set_xlabel("level", fontsize=7.5)
        else:
            ax.set_xlim(0, 1)
            ax.set_xticks([0, 0.5, 1], ["0", "0.5", "1"])
            usual = 0.5 if method == "high_salience_skeleton" else None
            ax.set_xlabel("cutoff", fontsize=7.5)
        if usual:
            ax.axvline(usual, color=pal.muted, lw=0.9, ls=":")
        title = method.replace("_validated_", "_\nvalidated_")
        for long in ("marginal_likelihood", "noise_corrected", "high_salience"):
            title = title.replace(f"{long}_", f"{long}_\n")
        ax.set_title(title, fontsize=7)
        ax.set_ylim(0, 1.03)
        ax.set_yticks([0, 0.5, 1], ["0%", "50%", "100%"])
        ax.tick_params(labelsize=7)
        ax.grid(True)
    fig.supylabel("largest component left", fontsize=8.5, x=0.03)
    return fig


def _needed_alt():
    each = "; ".join(
        f"{method} {min(values):.0%} to {max(values):.0%}"
        for method in dict.fromkeys(m for m, _ in summary("edges90"))
        for values in [[v for (m, _), v in summary("edges90").items() if m == method]]
    )
    return (
        "A table drawn as a heatmap: the share of edges that each method has to keep "
        f"so that 90% of the largest component is left. Ranges over the networks: {each}."
    )


@figure(
    "needed",
    alt=_needed_alt,
    caption=(
        "The share of edges, in percent, that keeps 90% of the largest component. Low "
        "numbers are networks that a method holds together with few edges."
    ),
)
def draw_needed(mode):
    pal = style.palette(mode)
    data = summary("edges90")
    methods = [m.name for m in nw.METHODS if m.order] + ["random"]
    grid = np.array([[data.get((m, n), np.nan) for n in NETWORKS] for m in methods])
    fig, ax = plt.subplots(figsize=(7.0, 4.6))
    cmap = _shares(mode)
    ax.pcolormesh(grid, cmap=cmap, vmin=0, vmax=1, ec=pal.surface, lw=1.5)
    for (y, x), value in np.ndenumerate(grid):
        if not np.isnan(value):
            r, g, b, _ = cmap(value)
            ink = "#ffffff" if 0.3 * r + 0.59 * g + 0.11 * b < 0.5 else "#1a1a1a"
            text = f"{100 * value:.0f}"
            ax.text(
                x + 0.5, y + 0.5, text, ha="center", va="center", fontsize=7, color=ink
            )
    names = [m if m != "random" else "random order" for m in methods]
    ax.set_yticks(np.arange(len(methods)) + 0.5, names, fontsize=7.5)
    ax.set_xticks(np.arange(len(NETWORKS)) + 0.5, NETWORKS, rotation=90, fontsize=7.5)
    ax.invert_yaxis()
    ax.tick_params(length=0)
    ax.spines[:].set_visible(False)
    return fig
