"""Sphinx extension: the flow charts of ``docs/_figures/flow.py``.

``.. flow-chart:: choose`` puts a chart into the page as inline SVG, followed by the same
content as a list that readers can open.  Links in an image do not work, which is why this
is not a ``page-figure``.  Several names, as in ``.. flow-chart:: choose check``, put the
charts side by side where there is room.  ``.. flow-stage:: Filter`` shows the stages of the lifecycle
tutorial with one of them marked.
"""

from __future__ import annotations

from typing import Any

from docutils import nodes
from sphinx.application import Sphinx
from sphinx.util import logging
from sphinx.util.docutils import SphinxDirective
from targets import addresses

logger = logging.getLogger(__name__)


class flow_chart(nodes.General, nodes.Element):
    """Placeholder until the addresses of all functions are known."""


def _text_version(name: str) -> str:
    """The chart as reST: numbered questions with their answers."""
    from _figures.flow import CHARTS

    chart, out = CHARTS[name], []
    for i, question in enumerate(chart.questions, 1):
        out += [f"{question.number}. {question.text}", ""]
        for answer in question.answers:
            says = answer.says.replace("\n", " ")
            if answer.function:
                to = f":func:`~nx_backbone.{answer.function}`"
            else:
                words = (answer.text or "").replace("\n", " ")
                to = f":ref:`{words} <{answer.ref}>`"
            out.append(f"   - {says}: {to}")
        if question.otherwise:
            out.append(
                f"   - {question.otherwise}: go to question {chart.questions[i].number}"
            )
        out.append("")
    last = f" :func:`~nx_backbone.{chart.end_function}`" if chart.end_function else ""
    out.append(f"Then: {chart.end[0].lower()}{chart.end[1:]}{last}")
    return "\n".join(out)


class FlowChartDirective(SphinxDirective):
    required_arguments = 1
    optional_arguments = 2

    def run(self) -> list[nodes.Node]:
        from _figures import flow

        for name in self.arguments:
            if name not in flow.CHARTS:
                raise self.error(
                    f"flow-chart: {name!r} is not one of {sorted(flow.CHARTS)}"
                )
        self.env.note_dependency(flow.__file__)
        if len(self.arguments) == 1:
            return self._chart(self.arguments[0])
        out: list[nodes.Node] = [
            nodes.raw("", '<div class="nxbb-flows">', format="html")
        ]
        for name in self.arguments:
            title = f'<div><p class="nxbb-flow-title">{flow.CHARTS[name].title}</p>'
            out.append(nodes.raw("", title, format="html"))
            out += self._chart(name)
            out.append(nodes.raw("", "</div>", format="html"))
        out.append(nodes.raw("", "</div>", format="html"))
        return out

    def _chart(self, name: str) -> list[nodes.Node]:
        opening = (
            '<details class="nxbb-flow-text"><summary>This chart as text</summary>'
        )
        return [
            flow_chart(name=name),
            nodes.raw("", opening, format="html"),
            *self.parse_text_to_nodes(_text_version(name)),
            nodes.raw("", "</details>", format="html"),
        ]


class FlowStageDirective(SphinxDirective):
    required_arguments = 1

    def run(self) -> list[nodes.Node]:
        from _figures.flow import STAGES

        current = self.arguments[0]
        if current not in STAGES:
            raise self.error(f"flow-stage: {current!r} is not one of {STAGES}")
        items = "".join(
            f'<li aria-current="step">{s}</li>' if s == current else f"<li>{s}</li>"
            for s in STAGES
        )
        html = f'<ol class="nxbb-stages" aria-label="Stages">{items}</ol>'
        return [nodes.raw("", html, format="html")]


def _draw(app: Sphinx, doctree: nodes.document, docname: str) -> None:
    from _figures import flow

    def link(target: flow.Answer | str) -> str:
        function = target if isinstance(target, str) else target.function
        ref = None if function else target.ref
        found = addresses(app, docname, function=function, ref=ref)
        if len(found) != 1:
            logger.warning("flow-chart: %d targets for %r", len(found), target)
            return "#"
        return found[0]

    for node in list(doctree.findall(flow_chart)):
        if app.builder.format == "html":
            node.replace_self(
                nodes.raw("", flow.svg(node["name"], link), format="html")
            )
        else:
            node.parent.remove(node)


def setup(app: Sphinx) -> dict[str, Any]:
    app.add_node(flow_chart)
    app.add_directive("flow-chart", FlowChartDirective)
    app.add_directive("flow-stage", FlowStageDirective)
    app.connect("doctree-resolved", _draw)
    app.add_css_file("nxbb-flow.css")
    return {"parallel_read_safe": True, "parallel_write_safe": True}
