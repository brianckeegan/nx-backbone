"""Sphinx extension: the rule behind each method, in three small drawings.

::

    .. method-steps:: share

shows the figures ``method_ideas/share-1``, ``-2``, ... side by side, and on a phone below
each other.  On the API pages the extension puts the drawing below the summary of the
method that it shows, and a sentence with a link to it below that of each related method
(``docs/_figures/ideas.py``).
"""

from __future__ import annotations

from typing import Any

from docutils import nodes
from page_figures import PAGE_FIGURES, PageFigureDirective, read_manifest
from sphinx.application import Sphinx

PAGE = "method_ideas"


class MethodStepsDirective(PageFigureDirective):
    """``.. method-steps:: <idea>``."""

    def run(self) -> list[nodes.Node]:
        idea = self.arguments[0]
        manifest = read_manifest(self.env.srcdir / PAGE_FIGURES / "manifest.json")
        steps = [ref for ref in manifest if ref.rpartition("-")[0] == f"{PAGE}/{idea}"]
        if not steps:
            raise self.error(f"method-steps: no drawings for {idea!r}")
        group = nodes.container(classes=["nxbb-steps"])
        self.add_name(group)
        messages = []
        for ref in sorted(steps):
            figure, *more = self.show(ref)
            group += figure
            messages += more
        return [group, *messages]


def _add_steps(
    app: Sphinx, what: str, name: str, obj: Any, options: Any, lines: list[str]
) -> None:
    from _figures.ideas import IDEAS, find

    found = find(name.rpartition(".")[2]) if what == "function" else None
    if not found:
        return
    key, sentence = found
    if sentence is None:
        new = [f".. _method-steps-{key}:", "", f".. method-steps:: {key}", ""]
    else:
        shown = IDEAS[key].method
        new = [
            f"**The rule in short:** {sentence} See the related "
            f":ref:`drawings for {shown} <method-steps-{key}>`.",
            "",
        ]
    start = next((i for i, line in enumerate(lines) if line.strip()), 0)
    end = next(
        (i for i in range(start, len(lines)) if not lines[i].strip()), len(lines)
    )
    lines[end:end] = ["", *new]


def setup(app: Sphinx) -> dict[str, Any]:
    app.setup_extension("page_figures")
    app.add_directive("method-steps", MethodStepsDirective)
    # After numpydoc, which rewrites the docstring.
    app.connect("autodoc-process-docstring", _add_steps, priority=900)
    return {"parallel_read_safe": True, "parallel_write_safe": True}
