"""Figures of ``docs/user_guide/choosing_method.rst``.

The page's "Decision guide" as a diagram: what the reader has or wants, and the
one method to start with.  Every method the diagram names is checked against
the table row of the guide that it stands for, so the two cannot drift apart.
"""

from __future__ import annotations

import functools
import re
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from _figures import style
from _figures.pages import figure

PAGE = Path(__file__).resolve().parents[2] / "user_guide" / "choosing_method.rst"

#: heading -> [(what the reader says, method to start with, words that open the
#: guide's row)]
GUIDE = {
    "A weighted network: what do you want?": [
        ("Edges heavier than chance", "disparity_filter", "The edges that are heavier"),
        ("The same distances", "metric_backbone", "Every shortest-path"),
        ("The same diffusion", "adaptive_flow_backbone", "Diffusion and"),
        ("A readable picture", "spanner_backbone", "A picture that"),
        ("Edges that may be errors", "link_reliability", "The edges that may"),
        ("Edges inside groups", "jaccard_backbone", "The edges inside"),
    ],
    "Other data": [
        ("Two kinds of nodes", "sdsm", "Two kinds of nodes"),
        ("Groups that must stay groups", "mdl_hypergraph_backbone", "Groups of any"),
        ("A correlation matrix", "correlation_filter", "A correlation matrix"),
        ("Edges without weights", "lspar", "Edges without weights"),
    ],
}


@functools.cache
def _check() -> None:
    """Every method must be the first one its row of the guide names."""
    rows = {}
    for row in re.split(r"\n   \* - ", PAGE.read_text(encoding="utf-8"))[1:]:
        name, _, answer = " ".join(row.split()).partition(" - ")
        methods = re.findall(r":func:`~nx_backbone\.(\w+)`", answer)
        rows.setdefault(name, methods[0] if methods else None)
    for outcomes in GUIDE.values():
        for _, method, start in outcomes:
            found = [m for name, m in rows.items() if name.startswith(start)]
            assert found == [method], f"{start!r}: {found}, the diagram says {method}"


def _alt() -> str:
    _check()
    parts = [
        f"{heading.rstrip('?')}: "
        + "; ".join(f"{says}, {method}" for says, method, _ in outcomes)
        for heading, outcomes in GUIDE.items()
    ]
    return "Two lists of arrows, each from a situation to a method. " + ". ".join(parts)


def _caption() -> str:
    _check()
    return (
        "One method to start with for each situation. For a weighted network, pick "
        "the goal in the upper list. The lower list is for other data."
    )


@figure("decision", alt=_alt, caption=_caption)
def draw_decision(mode):
    _check()
    p = style.palette(mode)
    row, gap = 0.36, 0.5  # inches
    height = sum(len(rows) * row + gap for rows in GUIDE.values())
    # Narrow, so that the text stays readable on a phone.
    fig, ax = plt.subplots(figsize=(4.7, height))
    fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
    ax.set_xlim(0, 4.7)
    ax.set_ylim(height, 0)
    ax.set_axis_off()

    y = 0.0
    for heading, outcomes in GUIDE.items():
        ax.text(0.05, y + 0.3, heading, fontsize=10, fontweight="bold", color=p.ink)
        y += gap - 0.08
        for says, method, _ in outcomes:
            middle = y + row / 2
            ax.text(0.05, middle, says, fontsize=9, color=p.ink, va="center")
            ax.add_patch(
                FancyArrowPatch(
                    (2.13, middle),
                    (2.55, middle),
                    arrowstyle="-|>",
                    mutation_scale=9,
                    color=p.muted,
                    linewidth=0.9,
                    shrinkA=0,
                    shrinkB=0,
                )
            )
            ax.add_patch(
                FancyBboxPatch(
                    (2.6, y + 0.05),
                    2.03,
                    row - 0.1,
                    boxstyle="round,pad=0,rounding_size=0.06",
                    facecolor=p.hairline,
                    edgecolor="none",
                )
            )
            ax.text(2.7, middle, method, fontsize=9, color=p.ink, va="center")
            y += row
        y += 0.08
    return fig
