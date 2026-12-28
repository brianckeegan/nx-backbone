"""Figure of ``docs/user_guide/backends.rst``.

The timings are read from the table on the page, so that the chart and the
table cannot disagree.  Nothing is timed during the build.
"""

from __future__ import annotations

import functools
import re
from pathlib import Path

import matplotlib.pyplot as plt

from _figures import style
from _figures.pages import figure

PAGE = Path(__file__).resolve().parents[2] / "user_guide" / "backends.rst"
NAMES = ("version 0.5.0", "now", "now, with nx-parallel")


@functools.cache
def _measured():
    """``{method: (seconds in version 0.5.0, now, with nx-parallel)}``."""
    text = PAGE.read_text(encoding="utf-8")
    number = r"\s+(\d+\.\d+)"
    rows = re.findall(rf"^``(\w+)``{number * 3}\s*$", text, flags=re.M)
    assert len(rows) == 3, "the timing table moved: update this module"
    return {name: tuple(map(float, seconds)) for name, *seconds in rows}


def _alt() -> str:
    each = "; ".join(
        f"{method} {old:.2f}, {now:.2f} and {parallel:.2f}"
        for method, (old, now, parallel) in _measured().items()
    )
    return (
        "Dot plot of the seconds that three methods take in version 0.5.0, now, "
        f"and now with nx-parallel: {each}."
    )


def _caption() -> str:
    assert all(now < old for old, now, _ in _measured().values())
    assert all(now <= parallel for _, now, parallel in _measured().values())
    return (
        "The timings in the table. On this machine, searching with SciPy is faster "
        "than NetworkX was, and nx-parallel does not improve on it."
    )


@figure("timings", alt=_alt, caption=_caption)
def draw_timings(mode):
    p = style.palette(mode)
    colors = (p.muted, p.kept, style.categorical(2, mode)[1])
    fig, ax = plt.subplots(figsize=(6.6, 2.6), layout="constrained")
    rows = list(_measured().items())[::-1]
    for y, (_, seconds) in enumerate(rows):
        ax.plot([min(seconds), max(seconds)], [y, y], color=p.hairline, lw=2, zorder=1)
    for i, (name, color, marker) in enumerate(zip(NAMES, colors, "Dos", strict=True)):
        ax.scatter(
            [seconds[i] for _, seconds in rows],
            range(len(rows)),
            s=44,
            marker=marker,
            c=color,
            edgecolors=p.surface,
            label=name,
            zorder=3 + (i == 1),
        )
    ax.set_yticks(range(len(rows)), [method for method, _ in rows])
    ax.tick_params(axis="y", length=0, labelcolor=p.ink)
    ax.set_xlim(0)
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.set_xlabel("Seconds for a network with 1,000 nodes")
    ax.grid(True, axis="x")
    ax.spines["left"].set_visible(False)
    fig.legend(loc="outside upper center", ncols=3)
    return fig
