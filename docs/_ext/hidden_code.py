"""Sphinx extension: leave the hidden figure code out of pages and downloads.

Sphinx-Gallery removes ``# sphinx_gallery_start_ignore`` / ``end_ignore``
blocks and config comments (``# sphinx_gallery_thumbnail_path = ...``) from
the code it shows, with two gaps that this extension closes:

- It still writes a ``.. code-block:: Python`` for a code cell that has
  nothing left, which renders as an empty box.  A tutorial's figure cells hide
  their plotting code entirely ("Writing docs figures" in
  docs/contributing.rst), so such blocks are removed from the generated pages
  before Sphinx reads them; the cell's output (the figure) stays.
- The scripts, notebooks and zip files for download keep the hidden code, which
  imports ``docs/_figures`` and fails anywhere else.  They are rewritten without
  it, with a note that says where the figure code is.  The flow charts
  (``docs/_ext/flow_chart.py``) become a sentence, too.
"""

from __future__ import annotations

import json
import re
import zipfile
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from sphinx.application import Sphinx

GALLERY_DIR = "auto_examples/"

NOTE = (
    "The code that draws the figures of the web page is left out here. It is in "
    "https://github.com/brianckeegan/nx-backbone, under docs/examples."
)

# A code-block directive, its options, then only blank lines up to the next
# unindented line: the block has no content.
_EMPTY = re.compile(
    r"^\.\. code-block:: Python\n(?:   :[^\n]*\n)*(?:[ \t]*\n)+(?=\S)",
    re.MULTILINE,
)
_HIDDEN = re.compile(
    r"^[ \t]*# sphinx_gallery_start_ignore.*?# sphinx_gallery_end_ignore[ \t]*(?:\n|\Z)"
    r"|^[ \t]*# (?:sphinx_gallery_\w+ *=[^\n]*|isort: split[ \t]*)(?:\n|\Z)",
    re.MULTILINE | re.DOTALL,
)

_CHART = re.compile(r"^((?:# )?)\.\. flow-chart:: [\w -]+$", re.MULTILINE)
_STAGE = re.compile(r"^(?:# )?\.\. flow-stage:: \w+\n(?:#?\n)?", re.MULTILINE)


def replace_charts(text: str) -> str:
    """Text or comments with a sentence in place of each flow chart."""
    return _CHART.sub(r"\1(The flow chart is on the web page.)", _STAGE.sub("", text))


def strip_hidden_code(code: str) -> str:
    """*code* without the ignore blocks and the comments for the tools."""
    return re.sub(r"\n{4,}", "\n\n\n", _HIDDEN.sub("", code))


def clean_script(text: str) -> str:
    """A downloadable script without its hidden code."""
    start = text.index('"""')
    end = text.index('"""', start + 3) + 3
    if text[end:].lstrip().startswith(f"# {NOTE[:40]}"):
        return text
    words, lines = NOTE.split(), ["#"]
    for word in words:
        if len(lines[-1]) + len(word) > 78:
            lines.append("#")
        lines[-1] += f" {word}"
    body = replace_charts(strip_hidden_code(text[end:])).strip("\n")
    return f"{replace_charts(text[:end])}\n\n" + "\n".join(lines) + f"\n\n{body}\n"


def clean_notebook(text: str) -> str:
    """A downloadable notebook without its hidden code and emptied cells."""
    notebook = json.loads(text)
    cells = []
    for cell in notebook["cells"]:
        if cell["cell_type"] == "code":
            source = strip_hidden_code("".join(cell["source"])).strip("\n")
            if not source:
                continue
            cell["source"] = [source]
        else:
            cell["source"] = [replace_charts("".join(cell["source"]))]
        cells.append(cell)
    first = "".join(cells[0]["source"])
    if NOTE not in first:
        cells[0]["source"] = [f"{first.rstrip()}\n\n{NOTE}\n"]
    notebook["cells"] = cells
    return json.dumps(notebook, indent=2) + "\n"


_CLEAN = {".py": clean_script, ".ipynb": clean_notebook}


def clean_downloads(gallery: Path) -> None:
    """Rewrite the tutorials' downloads under *gallery*, zip files included."""
    for suffix, clean in _CLEAN.items():
        for path in gallery.rglob(f"plot_*{suffix}"):
            path.write_text(clean(path.read_text("utf-8")), "utf-8")
    for path in gallery.rglob("*.zip"):
        with zipfile.ZipFile(path) as archive:
            members = [(info, archive.read(info)) for info in archive.infolist()]
        with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive:
            for info, data in members:
                name = Path(info.filename)
                if name.name.startswith("plot_") and name.suffix in _CLEAN:
                    data = _CLEAN[name.suffix](data.decode("utf-8")).encode("utf-8")
                archive.writestr(info, data)


def _clean_downloads(app: Sphinx) -> None:
    clean_downloads(Path(app.srcdir) / GALLERY_DIR)


def _drop_empty_code_blocks(app: Sphinx, docname: str, source: list[str]) -> None:
    if docname.startswith(GALLERY_DIR):
        source[0] = _EMPTY.sub("", source[0])


def setup(app: Sphinx) -> dict[str, Any]:
    # After Sphinx-Gallery (priority 500) has written the files.  It copies the
    # scripts again in the next build, so this runs in every build.
    app.connect("builder-inited", _clean_downloads, priority=900)
    app.connect("source-read", _drop_empty_code_blocks)
    return {"parallel_read_safe": True, "parallel_write_safe": True}
