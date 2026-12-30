"""The flow charts from data to a reported backbone, as inline SVG and as text.

:data:`CHARTS` is the only definition.  The ``flow-chart`` directive
(``docs/_ext/flow_chart.py``) turns it into an SVG in the page, so that its boxes can
be links, and into a list with the same content.  The SVG takes its colors from the
theme (``docs/_static/nxbb-flow.css``), so one drawing works in light and dark.
:func:`static_svg` draws charts side by side in one file, for the README.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass
from html import escape

__all__ = ["CHARTS", "STAGES", "Answer", "Chart", "Question", "static_svg", "svg"]


@dataclass(frozen=True)
class Answer:
    """An answer to a question, and where it leads."""

    says: str  # a line break where the drawing needs one
    function: str | None = None  # links to the function
    text: str | None = None  # or a text that links to the label ``ref``
    ref: str | None = None
    back: bool = False  # a step back, dashed
    onward: bool = True  # joins the line to the next step


@dataclass(frozen=True)
class Question:
    number: str
    text: str
    answers: tuple[Answer, ...]
    otherwise: str | None = None  # the answer that leads to the next question


@dataclass(frozen=True)
class Chart:
    title: str
    start: str
    questions: tuple[Question, ...]
    end: str
    end_function: str | None = None


CHARTS = {
    "choose": Chart(
        title="From your data to a method",
        start="Your data",
        questions=(
            Question(
                "1",
                "Do you want fewer edges, or fewer nodes?",
                (
                    Answer(
                        "Fewer nodes: merge\nthem into groups",
                        text="The chart for\nmerging nodes",
                        ref="choosing-merge",
                        onward=False,
                    ),
                ),
                otherwise="Fewer edges: a backbone",
            ),
            Question(
                "2",
                "What is in your data?",
                (
                    Answer(
                        "Two kinds of nodes",
                        text="The chart for\ntwo kinds of nodes",
                        ref="choosing-two-mode",
                        onward=False,
                    ),
                    Answer(
                        "Groups that must\nstay groups",
                        "mdl_hypergraph_backbone",
                        onward=False,
                    ),
                    Answer("A correlation matrix", "correlation_filter"),
                    Answer("Edges without weights", "lspar"),
                ),
                otherwise="Edges with weights",
            ),
            Question(
                "3",
                "What should the backbone show?",
                (
                    Answer("The same distances", "metric_backbone"),
                    Answer(
                        "Connections, with\nthe fewest edges",
                        "maximum_spanning_tree_backbone",
                    ),
                    Answer("The same diffusion", "adaptive_flow_backbone"),
                    Answer("A readable picture", "spanner_backbone"),
                    Answer("Edges that may be\nerrors", "link_reliability"),
                    Answer("Edges inside groups", "jaccard_backbone"),
                ),
                otherwise="Edges heavier than chance",
            ),
            Question(
                "4",
                "Do the weights count independent events?",
                (
                    Answer("Yes, and check_null\nagrees", "marginal_likelihood_filter"),
                    Answer("No, or not sure", "disparity_filter"),
                ),
            ),
        ),
        end="A graph with scores: go to question 5",
    ),
    "two-mode": Chart(
        title="From two kinds of nodes to a method",
        start="Two kinds of nodes",
        questions=(
            Question(
                "2a",
                "What should the backbone have?",
                (
                    Answer("One kind, and who\nshares much", "sdsm"),
                    Answer(
                        "One kind, from general\nto specific", "hierarchical_backbone"
                    ),
                ),
                otherwise="Both kinds",
            ),
            Question(
                "2b",
                "Do the edges have weights?",
                (
                    Answer("No", "transitivity_filter"),
                    Answer(
                        "Yes, counts of\nindependent events",
                        "marginal_likelihood_filter",
                    ),
                    Answer("Yes, other weights", "disparity_filter"),
                ),
            ),
        ),
        end="A graph with scores: go to question 5",
    ),
    "merge": Chart(
        title="From a network to groups of nodes",
        start="Nodes to merge",
        questions=(
            Question(
                "1a",
                "What do you have?",
                (
                    Answer("Groups of nodes", "coarsen_graph"),
                    Answer("Two kinds of nodes", "bipartite_coarsening"),
                    Answer(
                        "Chosen nodes, and no\nuse for the others",
                        "kron_reduction",
                        onward=False,
                    ),
                ),
                otherwise="Only the network",
            ),
            Question(
                "1b",
                "Which nodes belong together?",
                (
                    Answer(
                        "Those in the same\ncommunity",
                        text="Find communities,\nthen merge them",
                        ref="coarsening-recipes",
                    ),
                    Answer(
                        "Neighbors, until few\nnodes are left", "matching_coarsening"
                    ),
                    Answer(
                        "Neighbors, with the\nsame diffusion", "spectral_coarsening"
                    ),
                    Answer(
                        "Similar edges to the\nsame nodes", "reconstruction_coarsening"
                    ),
                    Answer("Equal edges to the\nsame nodes", "structural_equivalence"),
                    Answer("The same place in\nthe pattern", "automorphic_equivalence"),
                    Answer("Edges to the same\nkinds of nodes", "regular_equivalence"),
                ),
            ),
        ),
        end="Check it:",
        end_function="coarsening_quality",
    ),
    "check": Chart(
        title="From scores to a report",
        start="A graph with scores",
        questions=(
            Question(
                "5",
                "What did the method add?",
                (
                    Answer("A p-value", "threshold_filter"),
                    Answer("A flag (…_keep)", "boolean_filter"),
                    Answer("Another score", "fraction_filter"),
                ),
            ),
            Question(
                "6",
                "How much is left?",
                (
                    Answer(
                        "Nothing, or almost",
                        text="Back to question 3:\nwhat must survive?",
                        ref="empty-or-full",
                        back=True,
                    ),
                    Answer(
                        "Nearly everything",
                        text="Back to question 4:\ncheck unit and tests",
                        ref="empty-or-full",
                        back=True,
                    ),
                ),
                otherwise="A useful part",
            ),
            Question(
                "7",
                "Must certain edges be in it?",
                (
                    Answer(
                        "Yes",
                        text="Check them, and add\nthe missing ones",
                        ref="workflow-required-edges",
                    ),
                ),
                otherwise="No",
            ),
            Question(
                "8",
                "Can you rely on it?",
                (
                    Answer("Compare it with\nanother method", "compare_backbones"),
                    Answer(
                        "If weights are counts,\ndraw them again", "bootstrap_support"
                    ),
                ),
            ),
        ),
        end="Report it:",
        end_function="describe_backbone",
    ),
}

#: The stages of the lifecycle tutorial, for the ``flow-stage`` directive.
STAGES = ("Data", "Question", "Score", "Filter", "Look", "Check", "Report")

# Sizes in SVG units; about one pixel on a phone.
WIDTH, RIGHT, RAIL = 420, 396, 409
SPINE, SAYS, ARROW, BOX = 14, 30, 170, 196
LINE, PAD, GAP = 15, 8, 26


def _name_lines(name: str) -> list[str]:
    """Break a long function name after an underscore."""
    if len(name) <= 26:
        return [name]
    cut = name.rindex("_", 0, 20) + 1
    return [name[:cut], name[cut:]]


def _text(x: float, middle: float, lines: list[str], css: str) -> str:
    first = middle - (len(lines) - 1) * LINE / 2
    spans = "".join(
        f'<tspan x="{x:g}" y="{first + i * LINE:g}">{escape(line)}</tspan>'
        for i, line in enumerate(lines)
    )
    return f'<text class="{css}" dominant-baseline="central">{spans}</text>'


def _rect(x: float, y: float, w: float, h: float, css: str, r: float = 6) -> str:
    return f'<rect class="{css}" x="{x:g}" y="{y:g}" width="{w:g}" height="{h:g}" rx="{r:g}"/>'


def _path(d: str, arrow: str = "") -> str:
    marker = f' marker-end="url(#{arrow})"' if arrow else ""
    return f'<path class="line" d="{d}"{marker}/>'


def svg(name: str, link: Callable[[Answer | str], str]) -> str:
    """The chart *name*; *link* gives the address of an answer or a function."""
    chart, arrow, title = CHARTS[name], f"flow-{name}-arrow", f"flow-{name}-title"
    lines, boxes = [], []  # lines are drawn first

    def box(answer: Answer, middle: float, height: float) -> None:
        words = _name_lines(answer.function) if answer.function else None
        text = words or (answer.text or "").split("\n")
        shape = _rect(
            BOX,
            middle - height / 2,
            RIGHT - BOX,
            height,
            "back" if answer.back else "to",
        )
        css = "function" if answer.function else "says"
        boxes.append(
            f'<a href="{escape(link(answer))}">{shape}{_text(BOX + 9, middle, text, css)}</a>'
        )

    y = 1.0
    height = 30
    boxes.append(_rect(0.75, y, 170, height, "end", height / 2))
    boxes.append(_text(16, y + height / 2, [chart.start], "ask"))
    y += height
    came_from: float | None = y  # where the line down the left side starts
    joins: list[float] = []  # answers whose line goes down the right side
    for question in chart.questions:
        y += GAP
        if came_from is not None:
            lines.append(_path(f"M{SPINE} {came_from:g}V{y - 1:g}", arrow))
        height = 34
        if joins and came_from is None:
            middle = y + height / 2
            lines.extend(_path(f"M{RIGHT} {j:g}H{RAIL}") for j in joins)
            lines.append(_path(f"M{RAIL} {joins[0]:g}V{middle:g}H{RIGHT + 2}", arrow))
            joins = []
        boxes.append(_rect(0.75, y, RIGHT - 0.75, height, "question"))
        boxes.append(
            _text(12, y + height / 2, [f"{question.number}. {question.text}"], "ask")
        )
        y += height
        spine = y
        y += 10
        for answer in question.answers:
            says = answer.says.split("\n")
            shown = _name_lines(answer.function) if answer.function else None
            n = max(len(says), len(shown or (answer.text or "").split("\n")))
            height = n * LINE + 2 * PAD
            middle = y + height / 2
            lines.append(_path(f"M{SPINE} {middle:g}H{SAYS - 5}"))
            boxes.append(_text(SAYS, middle, says, "says"))
            lines.append(_path(f"M{ARROW} {middle:g}H{BOX - 2}", arrow))
            box(answer, middle, height)
            if answer.onward and not answer.back:
                joins.append(middle)
            y += height + 6
            last = middle
        if question.otherwise:
            came_from = spine
            boxes.append(_text(SAYS, y + 12, [question.otherwise], "says"))
            y += 16
        else:
            lines.append(_path(f"M{SPINE} {spine:g}V{last:g}"))
            came_from = None
    y += GAP
    height = 32
    middle = y + height / 2
    lines.extend(_path(f"M{RIGHT} {j:g}H{RAIL}") for j in joins)
    lines.append(_path(f"M{RAIL} {joins[0]:g}V{middle:g}H{RIGHT + 2}", arrow))
    if chart.end_function:
        boxes.append(_rect(0.75, y, RIGHT - 0.75, height, "end", height / 2))
        boxes.append(_text(16, middle, [chart.end], "ask"))
        boxes.append(
            f'<a href="{escape(link(chart.end_function))}">'
            f"{_text(20 + 7.2 * len(chart.end), middle, [chart.end_function], 'function')}</a>"
        )
    else:
        boxes.append(_rect(0.75, y, RIGHT - 0.75, height, "end", height / 2))
        boxes.append(_text(16, middle, [chart.end], "ask"))
    y += height + 1
    return (
        f'<svg class="nxbb-flow" viewBox="0 0 {WIDTH} {y:g}" role="group" '
        f'aria-labelledby="{title}" xmlns="http://www.w3.org/2000/svg">'
        f'<title id="{title}">Flow chart: {escape(chart.title)}</title>'
        f'<defs><marker id="{arrow}" viewBox="0 0 8 8" refX="7" refY="4" '
        'markerWidth="8" markerHeight="8" markerUnits="userSpaceOnUse" orient="auto">'
        '<path class="head" d="M0 0L8 4L0 8z"/></marker></defs>'
        + "".join(lines)
        + "".join(boxes)
        + "</svg>"
    )


# Like nxbb-flow.css, for a file that no style sheet reaches.
_STATIC_CSS = """
text {{ fill: {ink}; font: 12.5px -apple-system, "Segoe UI", Helvetica, Arial, sans-serif; }}
text.title {{ font-size: 16px; font-weight: 600; }}
text.ask {{ font-size: 13.5px; font-weight: 600; }}
text.function {{ font: 11.5px ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; }}
rect {{ fill: {box}; stroke: {border}; stroke-width: 1.25; }}
rect.question {{ stroke: {accent}; stroke-width: 1.75; }}
rect.back {{ fill: none; stroke: {muted}; stroke-dasharray: 4 3; }}
rect.end {{ stroke: {muted}; }}
.line {{ fill: none; stroke: {muted}; stroke-width: 1.25; }}
.head {{ fill: {muted}; }}
"""


def static_svg(names: tuple[str, ...], colors: dict[str, str]) -> str:
    """The charts *names* side by side, without links, on a transparent background.

    *colors* has ``ink``, ``muted``, ``accent``, ``border`` and ``box``.
    """
    top, space, x, height, parts = 30, 24, 0, 0.0, []
    for name in names:
        # Links in an image do not work.
        chart = re.sub(r"</?a\b[^>]*>", "", svg(name, lambda _: ""))
        tall = float(chart.split('viewBox="')[1].split('"')[0].split()[3])
        size = f'<svg x="{x}" y="{top}" width="{WIDTH}" height="{tall:g}" '
        title = escape(CHARTS[name].title)
        parts += [
            f'<text class="title" x="{x}" y="16">{title}</text>',
            chart.replace("<svg ", size, 1),
        ]
        x += WIDTH + space
        height = max(height, top + tall)
    width = x - space
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height:g}" '
        f'width="{width}" height="{height:g}">'
        f"<style>{_STATIC_CSS.format(**colors)}</style>" + "\n".join(parts) + "</svg>\n"
    )
