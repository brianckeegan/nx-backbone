"""Tests for the shared docs figure style (docs/_figures/style.py)."""

import io
import sys
from pathlib import Path

import networkx as nx
import pytest

DOCS = Path(__file__).resolve().parents[1] / "docs"


@pytest.fixture(scope="module")
def style():
    sys.path.insert(0, str(DOCS))
    try:
        from _figures import style

        yield style
    finally:
        sys.path.remove(str(DOCS))


def test_palettes_are_the_validated_values(style):
    # These are the values validate_palette.js passed (see the module
    # docstring for its output); change them only after re-running it.
    light, dark = style.palette("light"), style.palette("dark")
    assert (light.surface, dark.surface) == ("#ffffff", "#14181e")
    assert light.categorical == (
        "#2a78d6",
        "#eb6834",
        "#1baf7a",
        "#eda100",
        "#e87ba4",
        "#008300",
        "#6250d6",
        "#e34948",
    )
    assert dark.categorical == (
        "#3987e5",
        "#d95926",
        "#199e70",
        "#c98500",
        "#d55181",
        "#008300",
        "#9085e9",
        "#e66767",
    )
    assert light.sequential == ("#86b6ef", "#5598e7", "#2a78d6", "#1c5cab", "#104281")
    assert dark.sequential == ("#184f95", "#256abf", "#3987e5", "#6da7ec", "#9ec5f4")
    assert (light.kept, light.positive, light.negative) == (
        "#2a78d6",
        "#2a78d6",
        "#e34948",
    )
    assert (dark.kept, dark.positive, dark.negative) == (
        "#3987e5",
        "#3987e5",
        "#e66767",
    )
    with pytest.raises(ValueError, match="mode"):
        style.palette("sepia")


def test_layout_is_cached_per_dataset(style):
    G = nx.path_graph(5)
    pos = style.layout(G, "test-path")
    assert pos == style.layout(G, "test-path")
    with pytest.raises(ValueError, match="different nodes"):
        style.layout(nx.path_graph(6), "test-path")


def test_save_variants_writes_light_and_dark(style, tmp_path):
    pytest.importorskip("matplotlib")
    import matplotlib.pyplot as plt

    G = nx.path_graph(4)
    backbone = nx.Graph([(0, 1), (1, 2)])
    pos = style.layout(G, "test-save")
    counts = []

    def draw(mode):
        fig, ax = plt.subplots()
        counts.append(style.draw_backbone(ax, G, backbone, pos, mode=mode))
        return fig

    paths = style.save_variants(draw, tmp_path / "fig")
    assert sorted(p.name for p in paths.values()) == ["fig-dark.svg", "fig-light.svg"]
    assert all(p.stat().st_size > 0 for p in paths.values())
    assert counts[0].caption == "Kept 2 of 3 edges (67%) and 3 of 4 nodes."
    rst = "\n".join(style.figure_rst("/_static/fig", "Alt text."))
    assert ":class: only-light" in rst and "fig-dark.svg" in rst


@pytest.fixture(scope="module")
def tutorial(style):
    from _figures import tutorial

    return tutorial


def test_tutorial_figure_embeds_both_variants_outside_sphinx(tutorial, monkeypatch):
    pytest.importorskip("matplotlib")
    import matplotlib.pyplot as plt

    # Outside the docs build the images are inlined, so a downloaded
    # notebook stays self-contained.
    monkeypatch.delitem(sys.modules, "sphinx_gallery.gen_rst", raising=False)
    figures = tutorial.TutorialFigures("test-tutorial")

    def draw(mode):
        fig, ax = plt.subplots(figsize=(2, 1))
        ax.plot([0, 1], [0, 1])
        return fig

    shown = figures.show(
        draw,
        "line",
        alt=lambda mode: f"A {mode} line.",
        caption="A ``line``, *rising*, :math:`y = x`.",
        thumbnail=True,
    )
    html = shown._repr_html_()
    assert html.count("data:image/svg+xml;base64,") == 2
    assert 'class="only-light" alt="A light line."' in html
    assert 'class="only-dark" alt="A dark line."' in html
    assert 'loading="lazy"' in html and 'width="' in html
    # The caption follows a wrapper <div>, never an only-dark image (#116).
    assert "</div><figcaption><p>A <code" in html
    assert "<em>rising</em>" in html and r"\(y = x\)" in html
    # The repr names the figure, never the build machine's paths (#119).
    assert repr(shown) == "<ThemedFigure 'line'>"
    assert (figures.directory / "thumbnail.png").is_file()
    with pytest.raises(ValueError, match="already has a thumbnail"):
        figures.show(draw, "again", alt="a", caption="b", thumbnail=True)
    with pytest.raises(ValueError, match="alt text and a caption"):
        figures.show(draw, "empty", alt=" ", caption="b")


def test_render_caption_links_docs_only_in_the_build(tutorial):
    text = "See :doc:`Backends </user_guide/backends>` & more."
    assert tutorial.render_caption(text) == "See Backends &amp; more."
    assert (
        '<a class="reference internal" href="../../user_guide/backends.html">'
        "Backends</a>" in tutorial.render_caption(text, "../../")
    )
    with pytest.raises(ValueError, match="title </path>"):
        tutorial.render_caption(":doc:`/user_guide/backends`")


@pytest.mark.slow
def test_page_figure_registry_builds_and_caches(style, tmp_path):
    pytest.importorskip("matplotlib")
    from _figures import pages

    manifest = pages.build(tmp_path)
    entry = manifest["workflow/score-then-filter"]
    assert set(entry["files"]) == {"light", "dark"}
    assert entry["alt"] and entry["caption"]
    for uri in entry["files"].values():
        assert (tmp_path / uri.removeprefix("/_page_figures/")).is_file()
    # Unchanged code: the second build reuses the files and the text.
    stamp = {p: p.stat().st_mtime_ns for p in tmp_path.rglob("*.png")}
    assert pages.build(tmp_path) == manifest
    assert stamp == {p: p.stat().st_mtime_ns for p in tmp_path.rglob("*.png")}


def test_find_names_gives_the_place_of_a_name(style):
    pytest.importorskip("matplotlib")
    import matplotlib.pyplot as plt

    with style.rc_context("light"):
        fig = plt.figure(figsize=(4, 2))
        say = {"fontsize": 10, "va": "bottom"}
        fig.text(0.5, 0.5, "an idea\nlans_filter(alpha=1)", ha="left", **say)
        fig.text(0.0, 0.0, "sdsm", ha="left", **say)
        fig.text(1.0, 1.0, "sdsm in a sentence", ha="right", va="top")
        fig.text(0.9, 0.1, "lans_filter", rotation=90, **say)
        fig.text(0.2, 0.7, "lans_filter", rotation=35, **say)
        fig.savefig(io.BytesIO(), format="svg")
        found = style.find_names(fig, {"lans_filter", "sdsm"})
        plt.close(fig)
    assert [name for name, *_ in found] == ["lans_filter", "sdsm", "lans_filter"]
    (_, left, top, width, height), (_, x, y, _, h), (*_, wide, high) = found
    assert 45 < left < 55 and 40 < top < 55  # the second line of its text
    assert width < 25 and 5 < height < 12
    assert x < 3 and y + h > 95  # the lower left corner
    assert high > 2 * wide  # upright
