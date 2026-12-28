"""The stored results on how networks fall apart match the code and the page."""

import csv
import re
from pathlib import Path
from statistics import median

import networkx as nx
import pytest

import nx_backbone as nb
from benchmarks.benchmarks import networks as nw
from tests.slow import NETWORKS

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "docs" / "_data"
SCORED = [m.name for m in nw.METHODS if m.order]


def _rows(name):
    with open(DATA / f"breakup_{name}.csv", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _scores(network, method):
    if (network, method.name) == ("power_grid", "high_salience_skeleton"):
        return nw.stored_salience()
    return method.scores(network)


def test_pieces_counts_components():
    edges = [frozenset(e) for e in ("ab", "cd", "ef", "cf", "ab", "bc", "gh")]
    largest, others = nw.pieces(edges)
    assert largest == [2, 2, 2, 4, 4, 6, 6]
    assert others == [0, 2, 4, 2, 2, 0, 2]
    assert nw.pieces([]) == ([], [])


@pytest.mark.filterwarnings("ignore::UserWarning")
@pytest.mark.parametrize("network", NETWORKS)
def test_stored_results(network):
    G = nw.base_graph(network)
    n, m = len(G), G.number_of_edges()
    full = max(map(len, nx.connected_components(G)))
    curves, summary, levels = {}, {}, {}
    for row in _rows("curves"):
        if row["network"] == network:
            point = tuple(float(row[key]) for key in ("edges", "largest", "others"))
            curves.setdefault(row["method"], []).append(point)
    for row in _rows("summary"):
        if row["network"] == network:
            summary[row["method"]] = row
    for row in _rows("settings"):
        if row["network"] == network:
            key = row["method"], float(row["setting"])
            levels[key] = float(row["largest"])

    taken = {method.name for method in nw.METHODS if method.takes(network)}
    assert set(curves) == taken | {"random"}
    assert set(summary) == (taken & set(SCORED)) | {"random"}
    for name in summary:
        method = nw.BY_NAME.get(name)
        if method is None:  # random order
            continue
        scores = _scores(network, method)
        order = nw.ranking(network, method, scores)
        # The counts of networkx, at three sizes.
        assert len(curves[name]) == 46  # from 100% to 0.1%, evenly on a log scale
        for step in (5, 20, 35):
            share, largest, others = curves[name][step]
            assert share == pytest.approx(10 ** (-step / 15), abs=1e-4)
            share = 10 ** (-step / 15)
            kept = order[: max(1, round(share * m))]
            sizes = [
                len(c) for c in nx.connected_components(nx.Graph(map(tuple, kept)))
            ]
            assert largest == pytest.approx(max(sizes) / n, abs=1e-4)
            assert others == pytest.approx((sum(sizes) - max(sizes)) / n, abs=1e-4)
        sizes, _ = nw.pieces(order)
        assert sizes[-1] == full
        for key, part in (("edges90", 0.9), ("edges50", 0.5)):
            needed = 1 + sum(size < part * full for size in sizes)
            stored = float(summary[name][key])
            assert stored == pytest.approx(needed / m, abs=1e-4)
        area = sum(sizes) / m / full
        assert float(summary[name]["area"]) == pytest.approx(area, abs=1e-4)
        if name in ("high_salience_skeleton", "jaccard_backbone"):  # cutoffs
            kept = {x: [e for e in order if scores[e] >= x] for x in (0.05, 0.5)}
        elif method.family == "Hypergraph" or method.order < 0:
            continue
        else:
            kept = {x: [e for e in order if scores[e] < x] for x in (0.05, 1e-4)}
        for setting, edges in kept.items():
            left = nw.pieces(edges)[0][-1] / full if edges else 0
            assert levels[name, setting] == pytest.approx(left, abs=1e-4)


# -- the page --------------------------------------------------------------------
@pytest.fixture(scope="module")
def page():
    path = ROOT / "docs" / "user_guide" / "network_breakup.rst"
    if not path.exists():
        pytest.skip("docs not available")
    return path.read_text(encoding="utf-8")


def _middle(measure, method):
    return median(
        float(row[measure]) for row in _rows("summary") if row["method"] == method
    )


def test_table_shows_the_medians(page):
    pattern = (
        r"   \* - (?:``(\w+)``|random order)\n     - (.+)\n     - (.+)\n     - (.+)\n"
    )
    table = {name or "random": cells for name, *cells in re.findall(pattern, page)}
    assert set(table) == {*SCORED, "random"}
    for method, cells in table.items():
        edges90, edges50 = (_middle(key, method) for key in ("edges90", "edges50"))
        area = _middle("area", method)
        assert cells == [f"{edges90:.0%}", f"{edges50:.0%}", f"{area:.2f}"], method


def test_findings_follow_from_the_results(page):
    text = " ".join(page.split("By the number of edges\n---")[0].split())
    needed = {method: _middle("edges90", method) for method in (*SCORED, "random")}
    salience, lans = "high_salience_skeleton", "lans_filter"
    assert sorted(needed, key=needed.get)[:2] in ([salience, lans], [lans, salience])
    assert f"`~nx_backbone.{lans}` comes close with {needed[lans]:.0%}" in text
    in_pieces = ("drug_classes", "social_networks_journal")
    each = {
        (r["method"], r["network"]): f"{float(r['edges90']):.0%}"
        for r in _rows("summary")
    }
    a, b = (each[lans, network] for network in in_pieces)
    assert f"{a} in ``{in_pieces[0]}`` and {b} in ``{in_pieces[1]}``" in text
    a, b = (each[salience, network] for network in in_pieces)
    assert f"shortest paths need {a} and {b}." in text
    assert f"needs {needed[salience]:.0%} of the edges" in text
    assert f"At {_middle('edges50', salience):.0%}, half of it is gone" in text
    assert f"random order need {needed['random']:.0%}" in text
    assert f"disparity filter {needed['disparity_filter']:.0%}" in text
    assert f"largest weights {needed['global_threshold_filter']:.0%}" in text
    shared = [needed[m.name] for m in nw.METHODS if m.family == "Proximity"]
    assert f"shared neighbors {min(shared):.0%} or more" in text

    def at_a_tenth(method):
        found = {}
        for row in _rows("curves"):
            if row["method"] == method and row["edges"] == "0.1000":
                largest, others = float(row["largest"]), float(row["others"])
                found[row["network"]] = others, 1 - largest - others
        assert len(found) == len(nb.dataset_info())
        return found

    others, none = zip(*at_a_tenth("global_threshold_filter").values(), strict=True)
    assert f"{median(none):.0%} of the nodes in the median network have no edge" in text
    assert f"and {median(others):.0%} are in smaller pieces" in text
    others, none = at_a_tenth(salience)["cs_faculty_hiring"]
    assert f"{others:.0%} are in smaller pieces and {none:.0%} have no edge" in text

    def left(method, setting):
        rows = [row for row in _rows("settings") if row["method"] == method]
        values = [float(r["largest"]) for r in rows if float(r["setting"]) == setting]
        return f"{median(values):.0%}"

    disparity, noise = "disparity_filter", "noise_corrected_filter"
    assert f"leaves {left(disparity, 0.05)} of the largest component" in text
    assert f"and :func:`~nx_backbone.{noise}` {left(noise, 0.05)}." in text
    both = f"{left(disparity, 1e-4)} and {left(noise, 1e-4)}."
    assert f"At 0.0001 they leave {both}" in text


@pytest.mark.parametrize("network", nb.dataset_info())
def test_lans_stops_getting_stricter(network):
    scores = nw.BY_NAME["lans_filter"].scores(network).values()
    assert not any(0 < p < 0.001 for p in scores)
    assert any(p == 0 for p in scores)
