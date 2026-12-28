"""The tutorials that readers download run without the docs' figure code.

``docs/_ext/hidden_code.py`` removes the hidden blocks, which import
``docs/_figures``, from the scripts and notebooks for download.  Running every
tutorial takes too long here, so this checks the names: what is left must parse,
import nothing from the docs and use no name that only hidden code defines.
"""

import ast
import builtins
import importlib.util
import json
import symtable
import zipfile
from pathlib import Path

import pytest

DOCS = Path(__file__).resolve().parents[1] / "docs"
TUTORIALS = sorted((DOCS / "examples").rglob("plot_*.py"))

_spec = importlib.util.spec_from_file_location(
    "hidden_code", DOCS / "_ext" / "hidden_code.py"
)
hidden_code = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(hidden_code)


def _undefined(code):
    """Global names that *code* reads and never defines."""
    top = symtable.symtable(code, "tutorial", "exec")
    defined = {s.get_name() for s in top.get_symbols() if s.is_assigned()}
    defined |= {s.get_name() for s in top.get_symbols() if s.is_imported()}
    used, tables = set(), [top]
    while tables:
        table = tables.pop()
        tables += table.get_children()
        used |= {
            s.get_name()
            for s in table.get_symbols()
            # is_global() is also true for the locals of a function named "top".
            if s.is_referenced()
            and (table is top or (s.is_global() and not s.is_local()))
        }
    return used - defined - set(dir(builtins)) - {"__name__", "__file__"}


@pytest.mark.parametrize("path", TUTORIALS, ids=lambda p: p.stem)
def test_downloaded_tutorial_stands_alone(path):
    code = hidden_code.clean_script(path.read_text("utf-8"))
    for hidden in ("sphinx_gallery", "_figures", "isort"):
        assert hidden not in code
    assert _undefined(code) == set()
    assert ast.get_docstring(ast.parse(code)) and "docs/examples" in code
    assert hidden_code.clean_script(code) == code


def test_clean_downloads(tmp_path):
    script = (
        '"""\nTitle\n=====\n"""\n\n# sphinx_gallery_thumbnail_path = "a.png"\n'
        "import math\n\n# sphinx_gallery_start_ignore\nfrom _figures import style\n"
        "# sphinx_gallery_end_ignore\n\n# %%\n# Text.\n\nprint(math.pi)\n"
    )
    hidden = script[script.index("# sphinx_gallery_start") : script.index("\n# %%")]
    cells = [
        ("markdown", "Title"),
        ("code", hidden),
        ("code", "import math\n" + hidden),
    ]
    notebook = json.dumps(
        {"cells": [{"cell_type": kind, "source": [text]} for kind, text in cells]}
    )
    files = {"plot_a.py": script, "plot_a.ipynb": notebook, "other.py": "x = 1\n"}
    for name, text in files.items():
        (tmp_path / name).write_text(text, "utf-8")
    with zipfile.ZipFile(tmp_path / "plot_a.zip", "w") as archive:
        for name, text in files.items():
            archive.writestr(f"sub/{name}", text)

    hidden_code.clean_downloads(tmp_path)
    hidden_code.clean_downloads(tmp_path)  # every build does it again

    cleaned = {name: (tmp_path / name).read_text("utf-8") for name in files}
    assert cleaned["other.py"] == "x = 1\n"
    assert "math.pi" in cleaned["plot_a.py"] and "_figures" not in cleaned["plot_a.py"]
    left = [c["source"] for c in json.loads(cleaned["plot_a.ipynb"])["cells"]]
    assert left == [[f"Title\n\n{hidden_code.NOTE}\n"], ["import math"]]
    with zipfile.ZipFile(tmp_path / "plot_a.zip") as archive:
        for name, text in cleaned.items():
            assert archive.read(f"sub/{name}").decode("utf-8") == text
