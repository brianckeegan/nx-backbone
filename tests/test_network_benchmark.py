"""The stored results of the network benchmark match the code."""

import csv
import re
import warnings
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

import networkx as nx
import pytest

import nx_backbone as nb
from benchmarks.benchmarks import networks as nw
from tests.slow import NETWORKS

DATA = Path(__file__).resolve().parents[1] / "docs" / "_data"


def _rows(name):
    with open(DATA / name, encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


@pytest.mark.filterwarnings("ignore::UserWarning")
@pytest.mark.parametrize("network", NETWORKS)
def test_stored_results(network):
    G = nw.base_graph(network)
    size = round(nw.SHARE * G.number_of_edges())
    stored = {
        (row["method"], row["size"]): row
        for row in _rows("network_benchmark.csv")
        if row["network"] == network and row["method"]
    }
    expected = set()
    for method in nw.METHODS:
        if not method.takes(network):
            continue
        sizes = ("usual", "equal") if method.order else ("usual",)
        expected |= {(method.name, s) for s in sizes}
        scores = method.scores(network)
        for s in sizes:
            if s == "usual":
                edges = nw.usual_backbone(network, method, scores)
            else:
                edges = nw.sized_backbone(network, method, scores, size)
                assert len(edges) == size
            H = nx.Graph(tuple(e) for e in edges)
            H = G.edge_subgraph(H.edges())
            row = stored[method.name, s]
            found = {
                "edges": len(edges) / G.number_of_edges(),
                "nodes": len(H) / len(G),
                "weight": nb.weight_fraction(G, H),
            }
            row = {**row, "edges": int(row["edges"]) / G.number_of_edges()}
            for key, value in found.items():
                assert float(row[key]) == pytest.approx(value, abs=0.005), (
                    f"{method.name}, {s}, {key}: run scripts/run_network_benchmark.py"
                )
    assert set(stored) == expected


def test_layouts_and_salience_fit_the_networks():
    layouts = _rows("network_layouts.csv")
    for network in nb.dataset_info():
        n = sum(row["network"] == network for row in layouts)
        placed = network in ("power_grid", "us_airports", "shakespeare_sonnets")
        assert n == (0 if placed else len(nw.base_graph(network)))
    trees = [int(row["trees"]) for row in _rows("power_grid_salience.csv")]
    H = nb.high_salience_skeleton(nw.base_graph("power_grid"))
    assert trees == [round(s * len(H)) for *_, s in H.edges(data="salience")]


def test_methods_are_unique_and_public():
    assert len(nw.BY_NAME) == len(nw.METHODS)
    assert set(nw.BY_NAME) <= set(nb.__all__)


def test_an_unknown_order_is_refused():
    method = nw.BY_NAME["metric_backbone"]
    with warnings.catch_warnings(), pytest.raises(ValueError, match="no score"):
        nw.sized_backbone("wikipedia_editors", method, {}, 5)


# -- the page --------------------------------------------------------------------
@pytest.fixture(scope="module")
def page():
    path = DATA.parent / "user_guide" / "network_benchmark.rst"
    if not path.exists():
        pytest.skip("docs not available")
    return path.read_text(encoding="utf-8")


def _shares(method, size, measure):
    found = {}
    for row in _rows("network_benchmark.csv"):
        if (row["method"], row["size"]) == (method, size):
            total = nw.base_graph(row["network"]).number_of_edges()
            found[row["network"]] = float(row[measure]) / (
                total if measure == "edges" else 1
            )
    return found


def test_tables_show_the_medians(page):
    measures = ("edges", "nodes", "weight", "connections", "clusters")
    usual, equal = page.split("With the same number of edges\n---")
    for size, text in (("usual", usual), ("equal", equal)):
        pattern = r"   \* - ``(\w+)``\n((?:     - \d+%\n)+)"
        table = {m: cells.split()[1::2] for m, cells in re.findall(pattern, text)}
        assert set(table) == {m.name for m in nw.METHODS if m.order or size == "usual"}
        for method, cells in table.items():
            # All methods have the same share of edges in the second table.
            shown = measures[size == "equal" :]
            medians = [median(_shares(method, size, key).values()) for key in shown]
            assert cells == [f"{x:.0%}" for x in medians], (method, size)


def test_methods_table_lists_every_method(page):
    for m in nw.METHODS:
        row = f"   * - {m.family}\n     - :func:`~nx_backbone.{m.name}`\n"
        assert f"{row}     - {m.setting}\n" in page


def test_two_runs_of_the_clusters_match_as_stated(page):
    match = {
        r["network"]: float(r["clusters"])
        for r in _rows("network_benchmark.csv")
        if r["size"] == "full"
    }
    first, second, third, *_ = sorted(match, key=match.get)
    text = " ".join(page.split())
    assert (
        f"at {match[first]:.2f} in ``{first}``, at {match[second]:.2f} in ``{second}``, "
        f"and between {match[third]:.2f} and {max(match.values()):g} in the others"
    ) in text


def test_findings_follow_from_the_results(page):
    text = " ".join(page.split("How it was done")[0].split())
    overlap = defaultdict(list)
    for row in _rows("network_agreement.csv"):
        overlap[frozenset((row["a"], row["b"]))].append(float(row["overlap"]))
    overlap = {pair: mean(values) for pair, values in overlap.items()}

    twins = overlap[frozenset(("noise_corrected_filter", "marginal_likelihood_filter"))]
    assert f"share {twins:.0%} of their edges" in text
    assert overlap[frozenset(("fixedcol", "global_threshold_filter"))] == 1
    family = {m.name: m.family for m in nw.METHODS}
    apart = max(
        value
        for pair, value in overlap.items()
        if {family[m] for m in pair} == {"Statistical", "Proximity"}
    )
    assert f"at most {apart:.0%} of their edges in common" in text

    joined = {
        m: median(_shares(m, "equal", "connections").values())
        for m in family
        if nw.BY_NAME[m].order
    }
    assert joined["high_salience_skeleton"] == max(joined.values())
    assert f"keeps {joined['high_salience_skeleton']:.0%} of the connections" in text
    assert f"weights keep {joined['global_threshold_filter']:.0%}" in text
    shared = [joined[m] for m in family if family[m] == "Proximity"]
    assert f"shared neighbors {min(shared):.0%} to {max(shared):.0%}." in text

    for m in ("lans_filter", "metric_backbone", "maximum_spanning_tree_backbone"):
        assert min(_shares(m, "usual", "nodes").values()) == 1
    nodes = _shares("disparity_filter", "usual", "nodes")
    assert f"kept {median(nodes.values()):.0%} of them in the median network" in text
    none = [network for network, share in nodes.items() if share == 0]
    assert none == ["shakespeare_sonnets", "sp500_boards", "southern_women"]
    assert (
        "none in ``shakespeare_sonnets``, ``sp500_boards`` and ``southern_women``"
        in text
    )
    assert sorted(nodes, key=nodes.get)[3] == "social_networks_journal"
    assert (
        f"{nodes['social_networks_journal']:.0%} in ``social_networks_journal``" in text
    )
    assert (
        _shares("high_salience_skeleton", "usual", "edges")["social_networks_journal"]
        == 0
    )

    sonnets = {
        m: _shares(m, "usual", "edges")["shakespeare_sonnets"]
        for m in family
        if family[m] in ("Statistical", "Structural")
    }
    assert sonnets["metric_backbone"] == 1 and sonnets["lans_filter"] > 0
    assert {m for m, share in sonnets.items() if share == 0} == {
        "disparity_filter",
        "noise_corrected_filter",
        "marginal_likelihood_filter",
        "high_salience_skeleton",
    }

    seconds = {
        (r["network"], r["method"]): float(r["seconds"])
        for r in _rows("network_times.csv")
    }
    slowest = ["high_salience_skeleton", "metric_backbone"]
    a, b = (f"{seconds['power_grid', m]:.0f} seconds" for m in slowest)
    assert f"{slowest[0]}` took {a} and :func:`~nx_backbone.{slowest[1]}` {b}" in text
    others = [s for (_, method), s in seconds.items() if method not in slowest]
    assert max(others) < 4
