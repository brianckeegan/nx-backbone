"""Every ``print`` in the code on a documentation page is followed by its output.

The pages under ``docs/`` show the output of a code block in a ``code-block::
none`` right after it.  This runs the code of each page that prints and compares.
Only the blocks that a printing block needs are run.  ``...`` in an output stands
for any text.  The executed tutorials (``docs/examples/``) get their output from
the documentation build, and a block with ``>>>`` shows it itself.
"""

import ast
import contextlib
import doctest
import io
import re
import textwrap
from pathlib import Path
from typing import NamedTuple

import pytest

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
# The template of an executed tutorial, which runs in the documentation build.
SKIP = {"contributing.rst"}
# Scores thousands of nodes against simulated networks.
SLOW = {"tutorials/bipartite_backbone.rst"}

# The two tutorials on Sinkhorn-Knopp say that it does not converge here.
pytestmark = pytest.mark.filterwarnings("ignore:doubly_stochastic_filter")


class Block(NamedTuple):
    line: int  # of the first line of code
    indent: int  # of the text around the block
    code: str
    end: int  # the line after the block
    output: str | None


def _literal(lines, start, indent):
    """The lines of the indented block at or after *start*, and where it ends."""
    end = start
    while end < len(lines) and (
        not lines[end].strip() or len(lines[end]) - len(lines[end].lstrip()) > indent
    ):
        end += 1
    while end > start and not lines[end - 1].strip():
        end -= 1
    return textwrap.dedent("\n".join(lines[start:end])).strip("\n"), end


def code_blocks(text):
    """The Python code blocks of a reST page, each with the output stated after it."""
    lines = text.split("\n")
    blocks, i = [], 0
    while i < len(lines):
        line = lines[i]
        indent = len(line) - len(line.lstrip())
        directive = re.match(r"\s*\.\. code-block:: python$", line)
        i += 1
        if not (directive or (line.endswith("::") and ".. " not in line[: indent + 3])):
            continue
        code, end = _literal(lines, i, indent)
        code = re.sub(r"\A(:[\w-]+:.*\n)+\n", "", code)
        after = next((j for j in range(end, len(lines)) if lines[j].strip()), end)
        output = None
        if after < len(lines) and lines[after] == " " * indent + ".. code-block:: none":
            output, _ = _literal(lines, after + 1, indent)
        if ">>>" not in code:
            blocks.append(Block(i + 1, indent, code, end, output))
        i = end
    return blocks


def _names(code):
    """The names that *code* uses and sets, or None if it is not Python."""
    try:
        nodes = list(ast.walk(ast.parse(code)))
    except SyntaxError:
        return None
    used = {n.id for n in nodes if isinstance(n, ast.Name) and n.id != "print"}
    stored = {
        n.id for n in nodes if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)
    }
    stored |= {n.name for n in nodes if isinstance(n, ast.FunctionDef)}
    for node in nodes:
        if isinstance(node, ast.Import | ast.ImportFrom):
            stored |= {(a.asname or a.name).split(".")[0] for a in node.names}
    return used, stored


def printed(blocks):
    """Pairs of a block that prints and what it prints."""
    needed, run = set(), []
    for block in reversed(blocks):
        names = _names(block.code)
        if names and ("print(" in block.code or names[1] & needed):
            needed |= names[0]
            run.append(block)
    space = {}
    for block in reversed(run):
        out = io.StringIO()
        try:
            with contextlib.redirect_stdout(out):
                exec(block.code, space)
        except ModuleNotFoundError as error:
            # Matplotlib is optional, and absent in the conda build.
            if (error.name or "").partition(".")[0] != "matplotlib":
                raise
            pytest.skip("the page draws a figure, which needs matplotlib")
        if "print(" in block.code:
            yield block, out.getvalue().rstrip("\n")


def _pages():
    for path in sorted(DOCS.rglob("*.rst")):
        page = path.relative_to(DOCS).as_posix()
        if page in SKIP or page.startswith(("auto_examples/", "api/generated/")):
            continue
        if any("print(" in b.code for b in code_blocks(path.read_text("utf-8"))):
            marks = pytest.mark.slow if page in SLOW else ()
            yield pytest.param(page, marks=marks, id=page.removesuffix(".rst"))


@pytest.mark.parametrize("page", list(_pages()))
def test_page_shows_what_its_code_prints(page, monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(ROOT)  # one page imports from benchmarks/
    monkeypatch.chdir(tmp_path)
    same = doctest.OutputChecker().check_output
    for block, out in printed(code_blocks((DOCS / page).read_text("utf-8"))):
        where = f"docs/{page}, line {block.line}"
        assert block.output is not None, (
            f"{where}: no output after this code.  Add this below it:\n\n"
            ".. code-block:: none\n\n" + textwrap.indent(out, "    ")
        )
        flags = doctest.ELLIPSIS | doctest.NORMALIZE_WHITESPACE
        assert same(block.output + "\n", out + "\n", flags), (
            f"{where}\n  the page says:\n{block.output}\n  the code prints:\n{out}"
        )
