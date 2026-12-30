"""The examples in the README run, and the text about the drawings is true."""

import contextlib
import doctest
import importlib.util
import io
import re
from itertools import pairwise
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
README = ROOT / "README.md"
SCRIPT = ROOT / "scripts" / "make_readme_figures.py"

if not README.exists() or not SCRIPT.exists():
    pytest.skip("README or scripts not available", allow_module_level=True)

TEXT = README.read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def results():
    spec = importlib.util.spec_from_file_location("make_readme_figures", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.run_blocks(TEXT)


def _alt(name):
    (alt,) = re.findall(rf'<img alt="([^"]*)" src="[^"]*readme/{name}-light.png"', TEXT)
    return alt


def test_alt_texts_state_the_counts(results):
    assert set(results) == {"quickstart", "senators", "groups", "edits"}
    together = [d for *_, d in results["senators"]["scored"].edges(data="weight") if d]
    for name, before in {
        "quickstart": results["quickstart"]["G"].size(),
        "senators": len(together),
        "edits": results["edits"]["H"].size(),
    }.items():
        after = results[name]["backbone"].size()
        assert re.findall(r"\d[\d,]*", _alt(name)) == [f"{before:,}", f"{after:,}"]


def test_the_groups_that_are_left(results):
    kept = {"-".join(map(str, sorted(e))) for e in results["groups"]["result"].backbone}
    assert set(re.findall(r"\d(?:-\d)+", _alt("groups"))) == kept


def test_readme_shows_what_its_code_prints():
    blocks = re.findall(r"^```(\w+)\n(.*?)^```$", TEXT, re.DOTALL | re.MULTILINE)
    flags = doctest.ELLIPSIS | doctest.NORMALIZE_WHITESPACE
    checked = 0
    for (language, code), (after, shown) in pairwise(blocks):
        if language != "python" or "print(" not in code:
            continue
        assert after == "text", f"no output in the README after:\n{code}"
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            exec(code, {"nb": __import__("nx_backbone")})
        out = out.getvalue()
        assert doctest.OutputChecker().check_output(shown, out, flags), out
        checked += 1
    assert checked


def test_drawings_exist():
    names = re.findall(r"main/(docs/_static/readme/[\w-]+\.png)", TEXT)
    assert len(names) == 8
    for name in names:
        assert (ROOT / name).stat().st_size < 500_000
