"""Pages in ``docs/_redirects`` must forward to a page and a section that exist."""

import re
from pathlib import Path

import pytest

DOCS = Path(__file__).resolve().parents[1] / "docs"
REDIRECTS = sorted((DOCS / "_redirects").glob("*.html")) if DOCS.is_dir() else []

pytestmark = pytest.mark.skipif(not DOCS.is_dir(), reason="needs the docs sources")


def _section_ids(page):
    """Ids of the sections of a page, including the files that it includes."""
    text = (DOCS / f"{page}.rst").read_text(encoding="utf-8")
    for name in re.findall(r"^\.\. include:: (\S+)$", text, flags=re.M):
        text += "\n" + (DOCS / name).read_text(encoding="utf-8")
    titles = re.findall(r"^(\S.*)\n([=\-#~^])\2{2,}$", text, flags=re.M)
    return {re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-") for title, _ in titles}


def test_the_moved_pages_forward():
    names = {path.stem for path in REDIRECTS}
    assert {"glossary", "compatibility", "contributing", "roadmap"} <= names


@pytest.mark.parametrize("path", REDIRECTS, ids=lambda path: path.stem)
def test_redirect_leads_to_a_section(path):
    html = path.read_text(encoding="utf-8")
    page, anchor = re.search(
        r'rel="canonical" href="([\w/]+)\.html#([\w-]+)"', html
    ).groups()
    assert anchor in _section_ids(page)
    # The script, the fallback without scripts, and the visible link agree.
    assert f'location.replace("{page}.html" + (location.hash || "#{anchor}"))' in html
    assert f"url={page}.html#{anchor}" in html
    assert f'<a href="{page}.html#{anchor}">' in html
