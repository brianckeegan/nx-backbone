"""Figures of ``docs/user_guide/network_benchmark.rst``.

They read the results that ``scripts/run_network_benchmark.py`` stored in
``docs/_data``; nothing is computed here.
"""

from __future__ import annotations

import csv
import functools
import statistics
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, to_rgb

from _figures import style
from _figures.pages import figure

DATA = Path(__file__).resolve().parents[2] / "_data"
MEASURES = {
    "nodes": "Nodes with an edge",
    "weight": "Total weight",
    "connections": "Connections",
    "clusters": "Clusters",
}


@functools.cache
def rows(name):
    """The rows of one stored table, as dictionaries of strings."""
    with open(DATA / f"network_{name}.csv", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def names(key, table="times"):
    """The networks or methods, in the order of the tables."""
    return list(dict.fromkeys(row[key] for row in rows(table)))


def values(size, measure):
    """``{(method, network): share}`` at the usual or at equal size."""
    return {
        (row["method"], row["network"]): float(row[measure])
        for row in rows("benchmark")
        if row["size"] == size
    }


def _shares(mode):
    """The house colors for shares, but with nearly the background for 0%."""
    pal, house = style.palette(mode), style.sequential_cmap(mode)
    surface, first = np.array(to_rgb(pal.surface)), np.array(house(0.0)[:3])
    pale = 0.82 * surface + 0.18 * first
    stops = [(0.0, pale), *((0.3 + 0.7 * t, house(t)) for t in (0.0, 0.33, 0.67, 1.0))]
    return LinearSegmentedColormap.from_list("shares", stops)


def _heatmaps(mode, size):
    """One panel per measure: methods by networks, darker keeps more."""
    pal = style.palette(mode)
    networks = names("network")
    methods = [m for m in names("method") if (m, networks[0]) in values(size, "nodes")]
    methods += [
        m
        for m in names("method")
        if m not in methods and any(key[0] == m for key in values(size, "nodes"))
    ]
    fig, axes = plt.subplots(
        2, 2, figsize=(7.4, 1.6 + 0.4 * len(methods)), sharex=True, sharey=True
    )
    fig.subplots_adjust(hspace=0.12, wspace=0.05)
    cmap = _shares(mode)
    for ax, (measure, title) in zip(axes.flat, MEASURES.items(), strict=True):
        data = values(size, measure)
        grid = np.array([[data.get((m, n), np.nan) for n in networks] for m in methods])
        image = ax.pcolormesh(grid, cmap=cmap, vmin=0, vmax=1, ec=pal.surface, lw=1.5)
        ax.set_title(title)
        ax.set_yticks(np.arange(len(methods)) + 0.5, methods, fontsize=7)
        ticks = np.arange(len(networks)) + 0.5
        ax.set_xticks(ticks, networks, rotation=90, fontsize=7)
        ax.tick_params(length=0)
        ax.spines[:].set_visible(False)
    axes[0, 0].invert_yaxis()
    bar = fig.colorbar(image, ax=axes, shrink=0.35, aspect=18, pad=0.02)
    bar.set_ticks([0, 0.5, 1], labels=["0%", "50%", "100%"])
    bar.outline.set_visible(False)
    return fig


def _median(size, measure, method):
    return statistics.median(
        v for (m, _), v in values(size, measure).items() if m == method
    )


def _survival_alt(size):
    methods = dict.fromkeys(m for m, _ in values(size, "nodes"))
    each = "; ".join(
        f"{m}: " + ", ".join(f"{k} {_median(size, k, m):.0%}" for k in MEASURES)
        for m in methods
    )
    return (
        "Four heatmaps, one per measure, with a row for each method and a column "
        f"for each network. Medians over the networks: {each}."
    )


@figure(
    "usual",
    alt=lambda: _survival_alt("usual"),
    caption=(
        "What is left with the usual settings. The stronger the color, the more is left. "
        "An empty cell means that the method does not take that kind of network."
    ),
)
def draw_usual(mode):
    return _heatmaps(mode, "usual")


@figure(
    "equal",
    alt=lambda: _survival_alt("equal"),
    caption=(
        "What is left when every method keeps 10% of the edges. Methods that choose "
        "their own size are left out."
    ),
)
def draw_equal(mode):
    return _heatmaps(mode, "equal")


@functools.cache
def overlaps():
    """``{(a, b): mean overlap over the networks}``, in both orders."""
    found = defaultdict(list)
    for row in rows("agreement"):
        found[row["a"], row["b"]].append(float(row["overlap"]))
        found[row["b"], row["a"]].append(float(row["overlap"]))
    return {pair: statistics.mean(v) for pair, v in found.items()}


def _agreement_alt():
    pairs = {tuple(sorted(p)): v for p, v in overlaps().items()}
    top = sorted(pairs.items(), key=lambda item: -item[1])[:5]
    low = min(pairs.items(), key=lambda item: item[1])
    each = "; ".join(f"{a} and {b} {v:.0%}" for (a, b), v in top)
    return (
        "A heatmap of the methods against each other. The pairs that agree most: "
        f"{each}. The pair that agrees least: {' and '.join(low[0])}, {low[1]:.0%}."
    )


@figure(
    "agreement",
    alt=_agreement_alt,
    caption=(
        "How much two methods agree when each keeps 10% of the edges: the edges that "
        "both keep, as a share of those that either keeps, averaged over the networks "
        "that both take. Two random choices would share about 5%."
    ),
)
def draw_agreement(mode):
    pal = style.palette(mode)
    methods = list(dict.fromkeys(a for a, _ in overlaps()))
    methods = [m for m in names("method") if m in methods]
    grid = np.array(
        [[overlaps().get((a, b), np.nan) for b in methods] for a in methods]
    )
    fig, ax = plt.subplots(figsize=(6.8, 5.4))
    cmap = _shares(mode)
    ax.pcolormesh(grid, cmap=cmap, vmin=0, vmax=1, ec=pal.surface, lw=1.5)
    for (y, x), value in np.ndenumerate(grid):
        if not np.isnan(value):
            r, g, b, _ = cmap(value)
            dark = 0.3 * r + 0.59 * g + 0.11 * b < 0.5
            ink = "#ffffff" if dark else "#1a1a1a"
            text = f"{value:.0%}".rstrip("%")
            ax.text(
                x + 0.5, y + 0.5, text, ha="center", va="center", fontsize=7, color=ink
            )
    ticks = np.arange(len(methods)) + 0.5
    ax.set_xticks(ticks, methods, rotation=90, fontsize=7)
    ax.set_yticks(ticks, methods, fontsize=7)
    ax.invert_yaxis()
    ax.tick_params(length=0)
    ax.spines[:].set_visible(False)
    return fig


@functools.cache
def seconds():
    """``{method: {network: seconds}}``."""
    found = defaultdict(dict)
    for row in rows("times"):
        found[row["method"]][row["network"]] = float(row["seconds"])
    return dict(found)


def _times_alt():
    each = "; ".join(
        f"{m} {min(t.values()):.2g} to {max(t.values()):.2g} seconds"
        for m, t in seconds().items()
    )
    return f"Dots for each method and network on a log scale of seconds. {each}."


@figure(
    "times",
    alt=_times_alt,
    caption=(
        "Seconds per method, one dot per network, on one core of a cloud server. "
        "Filled dots: the power grid, the network with the most nodes."
    ),
)
def draw_times(mode):
    pal = style.palette(mode)
    fig, ax = plt.subplots(figsize=(6.8, 4.2))
    for y, times in enumerate(seconds().values()):
        others = [t for n, t in times.items() if n != "power_grid"]
        ax.plot(
            [min(times.values()), max(times.values())], [y, y], color=pal.removed, lw=1
        )
        ax.plot(others, [y] * len(others), "o", ms=5, mfc=pal.surface, mec=pal.kept)
        if "power_grid" in times:
            ax.plot(times["power_grid"], y, "o", ms=7, color=pal.kept)
    ax.set_xscale("log")
    ax.set_yticks(range(len(seconds())), list(seconds()), fontsize=8)
    ax.set_xticks([0.01, 0.1, 1, 10, 100], ["0.01", "0.1", "1", "10", "100"])
    ax.invert_yaxis()
    ax.set_xlabel("seconds")
    ax.grid(True, axis="x")
    return fig
