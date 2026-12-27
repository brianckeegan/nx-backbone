"""Figures of ``docs/user_guide/datasets.rst``."""

from __future__ import annotations

import functools
import math

import matplotlib.pyplot as plt
import numpy as np

import nx_backbone as nb
from _figures import style
from _figures.pages import figure


@functools.cache
def _spreads():
    """Per network, the weights' 0, 5, 95 and 100% points over the median.

    The widest range comes first.  Networks with equal weights are left out.
    """
    rows = []
    for name, record in nb.dataset_info().items():
        if record["kind"] == "hypergraph":
            _, weights = nb.load_hypergraph(name)
        else:
            weights = [w for *_, w in nb.load_dataset(name).edges(data="weight")]
        points = np.percentile(weights, [0, 5, 50, 95, 100])
        if points[0] < points[-1]:
            rows.append((name, points / points[2]))
    return sorted(rows, key=lambda row: row[1][0] / row[1][-1])


def _orders(points) -> float:
    return math.log10(points[-1] / points[0])


def _alt() -> str:
    each = "; ".join(f"{name} {_orders(p):.1f}" for name, p in _spreads())
    return (
        "One horizontal line per network, from its smallest to its largest weight "
        "relative to the median weight, on a log scale; a thick part covers the "
        "middle 90% of the edges. Orders of magnitude between the smallest and "
        f"the largest weight: {each}."
    )


def _caption() -> str:
    rows = _spreads()
    return (
        "How uneven the weights are. Thin line: all edges. Thick line: the middle "
        f"90%. The weights span {_orders(rows[0][1]):.0f} orders of magnitude in "
        f"``{rows[0][0]}`` and {_orders(rows[-1][1]):.1f} in ``{rows[-1][0]}``. "
        "``us_senators`` is left out, because all its weights are 1."
    )


@figure("weights", alt=_alt, caption=_caption)
def draw_weights(mode):
    rows = _spreads()
    pal = style.palette(mode)
    fig, ax = plt.subplots(figsize=(6.6, 3.1))
    for y, (_, (low, p5, median, p95, high)) in enumerate(rows):
        ax.plot([low, high], [y, y], color=pal.removed, lw=1.5)
        ax.plot([p5, p95], [y, y], color=pal.kept, lw=6, solid_capstyle="butt")
        ax.plot([median], [y], "o", ms=7, mfc=pal.surface, mec=pal.kept, mew=1.5)
    ax.set_xscale("log")
    ax.set_yticks(range(len(rows)), [name for name, _ in rows])
    ax.invert_yaxis()
    ax.set_xlabel("weight ÷ median weight of the network")
    ax.grid(True, axis="x")
    return fig
