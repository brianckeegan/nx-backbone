"""The logo is what the code says it is."""

import importlib.util
from pathlib import Path

import pytest

import nx_backbone as nb

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def logo():
    path = ROOT / "scripts" / "make_logo.py"
    if not path.exists():
        pytest.skip("scripts not available")
    spec = importlib.util.spec_from_file_location("make_logo", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_backbone_is_the_word(logo):
    G, letters = logo.random_graph()
    diff = nb.graph_difference(G, logo.backbone(G))
    assert {frozenset(edge) for edge in diff["kept_edges"]} == letters
    assert len(diff["removed_edges"]) > 5 * len(letters)


@pytest.mark.parametrize("mode", ["light", "dark"])
def test_files_are_up_to_date(logo, mode):
    stored = ROOT / "docs" / "_static" / f"logo-{mode}.svg"
    assert stored.read_text(encoding="utf-8") == logo.svg(mode)
