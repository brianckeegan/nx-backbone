"""What AGENTS.md says is true: its links, names, example and commands."""

import re
from pathlib import Path

import pytest

import nx_backbone as nb

ROOT = Path(__file__).resolve().parents[1]
FILE = ROOT / "AGENTS.md"

if not FILE.exists():
    pytest.skip("AGENTS.md not available", allow_module_level=True)

TEXT = FILE.read_text(encoding="utf-8")


def test_links_and_paths_exist():
    links = re.findall(r"\]\(([^)]+)\)", TEXT)
    local = {link for link in links if not link.startswith(("http", "#"))}
    assert len(local) >= 6
    paths = set(re.findall(r"`((?:tests|nx_backbone)/[\w./]+)`", TEXT))
    assert paths
    assert not [p for p in local | paths if not (ROOT / p).exists()]
    headings = {
        h.lower().replace(" ", "-") for h in re.findall(r"^## (.+)$", TEXT, re.M)
    }
    assert {link[1:] for link in links if link.startswith("#")} <= headings


def test_functions_exist():
    names = set(re.findall(r"\bnb\.(\w+)", TEXT))
    assert "check_null" in names
    assert not [name for name in names if name not in nb.__all__]


def test_example_runs(capsys):
    (code,) = re.findall(r"```python\n(.*?)```", TEXT, re.S)
    exec(code, {})
    printed = capsys.readouterr().out
    edges, total = re.search(r"# (\d+) of (\d+)", code).groups()
    assert printed.startswith(f"{edges}\n") and "Benjamini" in printed
    assert f"{edges} of {total} edges" in printed


def test_commands_are_those_of_ci():
    (commands,) = re.findall(r"```sh\n(.*?)```", TEXT, re.S)
    workflow = (ROOT / ".github/workflows/tests.yml").read_text(encoding="utf-8")
    for command in commands.splitlines():
        if not command.startswith("pytest"):  # CI has the tests in several jobs
            assert f"run: {command}\n" in workflow, command
    assert commands.count("\n") == 5
    guide = (ROOT / "docs/contributing.rst").read_text(encoding="utf-8")
    assert 'pytest -m "not slow" --doctest-modules nx_backbone tests' in guide
