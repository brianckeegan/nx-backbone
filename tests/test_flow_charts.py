"""The flow charts (``docs/_figures/flow.py``) agree with the package and with the
tables of *Choosing a Method* (#346).
"""

import importlib.util
import itertools
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

import nx_backbone as nb

DOCS = Path(__file__).resolve().parents[1] / "docs"
if not DOCS.is_dir():
    pytest.skip("needs the docs sources", allow_module_level=True)


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = sys.modules[name] = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


flow = _load("_flow_charts", DOCS / "_figures" / "flow.py")
hidden_code = _load("_hidden_code", DOCS / "_ext" / "hidden_code.py")
QUESTIONS = [q for chart in flow.CHARTS.values() for q in chart.questions]

#: Function -> the words that open its row in a table of the page.
ROWS = {
    "mdl_hypergraph_backbone": "Groups of any",
    "correlation_filter": "A correlation matrix",
    "lspar": "Edges without weights",
    "metric_backbone": "Every shortest-path",
    "maximum_spanning_tree_backbone": "Connections, with",
    "adaptive_flow_backbone": "Diffusion and",
    "spanner_backbone": "A picture that",
    "link_reliability": "The edges that may",
    "jaccard_backbone": "The edges inside",
    "marginal_likelihood_filter": "Which pairs interact",
    "disparity_filter": "The edges that are heavier",
}
TWO_MODE_ROWS = {
    "sdsm": "One kind of node: who",
    "hierarchical_backbone": "One kind of node, from general",
    "transitivity_filter": "Both kinds, no weights",
    "marginal_likelihood_filter": "Both kinds, weights that count",
    "disparity_filter": "Both kinds, other weights",
}
MERGE_ROWS = {
    "coarsen_graph": "Groups that you already have",
    "bipartite_coarsening": "Two kinds of nodes, each",
    "kron_reduction": "Nodes that you choose",
    "matching_coarsening": "Neighbors, until",
    "spectral_coarsening": "Neighbors, with",
    "reconstruction_coarsening": "Nodes with similar edges",
    "structural_equivalence": "Nodes with equal edges",
    "automorphic_equivalence": "Nodes with the same position",
    "regular_equivalence": "Nodes with the same role",
}


def test_every_method_is_the_first_one_of_its_row():
    page = (DOCS / "user_guide" / "choosing_method.rst").read_text(encoding="utf-8")
    first = {}
    for row in re.split(r"\n   \* - ", page)[1:]:
        name, _, answer = " ".join(row.split()).partition(" - ")
        methods = re.findall(r":func:`~nx_backbone\.(\w+)`", answer)
        first[name] = methods[0] if methods else None
    charts = {"choose": ROWS, "two-mode": TWO_MODE_ROWS, "merge": MERGE_ROWS}
    for name, rows in charts.items():
        answers = [a for q in flow.CHARTS[name].questions for a in q.answers]
        assert {a.function for a in answers if a.function} == set(rows)
        for function, words in rows.items():
            found = [m for name, m in first.items() if name.startswith(words)]
            assert found == [function]


def test_functions_and_labels_exist():
    labels = "\n".join(
        p.read_text(encoding="utf-8") for p in DOCS.rglob("user_guide/*.rst")
    )
    for answer in (a for q in QUESTIONS for a in q.answers):
        if answer.function:
            assert callable(getattr(nb, answer.function))
        else:
            assert f".. _{answer.ref}:\n" in labels
    for name in ("check", "merge"):
        assert callable(getattr(nb, flow.CHARTS[name].end_function))
    numbers = [q.number for q in QUESTIONS]
    assert numbers == ["1", "2", "3", "4", "2a", "2b", "1a", "1b", *"5678"]


@pytest.mark.parametrize("name", flow.CHARTS)
def test_drawing_has_every_word_and_link(name):
    chart = flow.CHARTS[name]
    targets = []

    def link(target):
        targets.append(target)
        return f"page.html#{len(targets)}&x"

    root = ET.fromstring(flow.svg(name, link))
    words = re.sub(r"\s", "", "".join(root.itertext()))
    for question in chart.questions:
        assert re.sub(r"\s", "", question.text) in words
        for answer in question.answers:
            for part in (answer.says, answer.function or answer.text):
                assert re.sub(r"\s", "", part) in words
    links = root.findall(".//{http://www.w3.org/2000/svg}a")
    assert len(links) == len(targets) == len(re.findall("<a ", flow.svg(name, link)))
    # Boxes do not overlap, and stay inside the drawing.
    height = float(root.get("viewBox").split()[3])
    boxes = sorted(
        (float(r.get("y")), float(r.get("y")) + float(r.get("height")))
        for r in root.iter("{http://www.w3.org/2000/svg}rect")
    )
    assert all(a[1] < b[0] for a, b in itertools.pairwise(boxes))
    assert boxes[-1][1] <= height
    # The text fits: 0.6 em per letter in the code font, less in the other.
    for answer in (a for q in chart.questions for a in q.answers):
        assert max(map(len, answer.says.split("\n"))) <= 22
        if answer.function:
            longest = max(map(len, flow._name_lines(answer.function)))
            assert flow.BOX + 9 + 6.9 * longest < flow.RIGHT


def test_downloads_have_a_sentence_instead_of_the_chart():
    text = "# Look\n# ----\n#\n# .. flow-stage:: Look\n#\n# Text.\n\n.. flow-chart:: check\n"
    expected = "# Look\n# ----\n#\n# Text.\n\n(The flow chart is on the web page.)\n"
    assert hidden_code.replace_charts(text) == expected
    for names in ("two-mode", "choose check"):
        assert hidden_code.replace_charts(text.replace("check", names)) == expected


def test_the_entry_pages_show_the_charts():
    for page in ("quickstart.rst", "user_guide/workflow.rst"):
        text = (DOCS / page).read_text(encoding="utf-8")
        assert "\n.. flow-chart:: choose check\n" in text.split("::\n\n    import")[0]


def test_the_readme_has_the_current_charts():
    root = DOCS.parent
    if not (root / "README.md").exists():
        pytest.skip("README not available")
    text = (root / "README.md").read_text(encoding="utf-8")
    style = _load("_style", DOCS / "_figures" / "style.py")
    script = _load("_readme_figures", root / "scripts" / "make_readme_figures.py")
    for mode, chart in script.flow_charts(style, flow).items():
        name = f"docs/_static/readme/flow-{mode}.svg"
        assert text.index(name) < text.index("## Installation")
        # If this fails, run scripts/make_readme_figures.py.
        assert (root / name).read_text(encoding="utf-8") == chart
        assert not ET.fromstring(chart).findall(".//{http://www.w3.org/2000/svg}a")
