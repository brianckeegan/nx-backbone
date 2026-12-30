"""Every method has a drawing of its rule, or a sentence that points to one."""

import inspect
import re
import sys
from pathlib import Path

import pytest

import nx_backbone as nb
from nx_backbone import describe

DOCS = Path(__file__).resolve().parents[1] / "docs"
sys.path.insert(0, str(DOCS))

ideas = pytest.importorskip("_figures.ideas")
MORE = {"correlation_filter", "partial_correlation_filter"}  # these return no scores


def test_every_method_is_there_once():
    listed = [m for idea in ideas.IDEAS.values() for m in (idea.method, *idea.others)]
    assert len(listed) == len(set(listed))
    # The drawings show which edges a method keeps; a coarsening method merges nodes.
    keep_edges = {k for k, m in describe.METHODS.items() if m.kind != "coarsening"}
    assert set(listed) == keep_edges | MORE


def test_sentences_name_real_arguments():
    for idea in ideas.IDEAS.values():
        for method, text in idea.others.items():
            assert text.endswith("."), method
            arguments = inspect.signature(getattr(nb, method)).parameters
            assert set(re.findall(r"``(\w+)``", text)) <= set(arguments), method


def test_find():
    assert ideas.find("sdsm") == ("projection", None)
    key, sentence = ideas.find("fdsm")
    assert key == "projection" and sentence
    assert ideas.find("threshold_filter") is None


def test_drawings():
    """Three for each idea.  They check what they say about the methods."""
    pytest.importorskip("matplotlib").use("Agg")
    import matplotlib.pyplot as plt
    from _figures import pages, style

    figures = {
        figure.key: figure
        for figure in pages.discover().values()
        if figure.page == "method_ideas"
    }
    expected = {f"{idea}-{n}" for idea in ideas.IDEAS for n in (1, 2, 3)}
    assert {key for key in figures if not key.startswith("compare-")} == expected
    for figure in figures.values():
        with style.rc_context("light"):
            plt.close(figure.draw("light"))
        assert pages._text(figure.alt) and pages._text(figure.caption)


def test_pages_show_ideas_that_exist():
    shown = {
        idea
        for path in DOCS.glob("*/*.rst")
        for idea in re.findall(
            r"^\.\. method-steps:: (\S+)$", path.read_text("utf-8"), re.M
        )
    }
    assert "compare" in shown and shown <= {*ideas.IDEAS, "compare"}
