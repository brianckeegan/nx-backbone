"""Tests for the networks that ship with the package."""

import csv
import math
import re
from collections import Counter
from importlib import resources
from pathlib import Path

import networkx as nx
import pytest

import nx_backbone as nb

ROOT = Path(__file__).resolve().parents[1]
INFO = nb.dataset_info()
GRAPHS = [name for name, r in INFO.items() if r["kind"] != "hypergraph"]
HYPERGRAPHS = [name for name, r in INFO.items() if r["kind"] == "hypergraph"]


def test_graphs_match_the_catalog():
    for name in GRAPHS:
        G, record = nb.load_dataset(name), INFO[name]
        assert len(G) == record["nodes"], name  # also: no two nodes share a name
        assert G.number_of_edges() == record["edges"] <= 12_000, name
        assert G.is_directed() == (record["kind"] == "directed graph"), name
        assert nx.number_of_selfloops(G) == 0, name
        weights = [w for *_, w in G.edges(data="weight")]
        assert all(0 < w < math.inf for w in weights), name
        assert G.graph == record, name
        if record["kind"] == "bipartite graph":
            side = dict(G.nodes(data="bipartite"))
            assert all({side[u], side[v]} == {0, 1} for u, v in G.edges()), name


def test_events_add_up_to_the_weights():
    M, B = nb.load_events("wikipedia_editors"), nb.load_dataset("wikipedia_editors")
    assert M.graph == B.graph and dict(M.nodes(data=True)) == dict(B.nodes(data=True))
    assert Counter(frozenset(e) for e in M.edges()) == {
        frozenset((u, v)): w for u, v, w in B.edges(data="weight")
    }
    created = {n: day for n, day in B.nodes(data="created") if day}
    assert len(created) == 236
    first = {n: min(d["time"] for *_, d in M.edges(n, data=True)) for n in created}
    # Someone without an account can have made the first edit.
    assert all(f"{first[n]:%Y-%m-%d}" >= day for n, day in created.items())
    assert not any(re.search(r"(?i)bot\b", str(n)) for n in B)
    for name in ("us_airports", "enron_emails"):
        with pytest.raises(ValueError, match=r"has no times.*wikipedia_editors"):
            nb.load_events(name)


def test_hypergraphs_match_the_catalog():
    for name in HYPERGRAPHS:
        hyperedges, weights = nb.load_hypergraph(name)
        assert len(hyperedges) == len(set(hyperedges)) == INFO[name]["edges"]
        assert len(weights) == len(hyperedges) and min(weights) >= 1
        assert len(frozenset().union(*hyperedges)) == INFO[name]["nodes"]
        assert min(map(len, hyperedges)) >= 2


def test_every_file_belongs_to_a_dataset():
    data = resources.files("nx_backbone") / "data"
    names = {p.name for p in data.iterdir()} - {
        "datasets.csv",
        "LICENSE-networkx.txt",
        "LICENSE-unicode.txt",
    }
    assert {re.sub(r"_(nodes|edges)\.csv$", "", n) for n in names} == set(INFO)


def test_catalog_has_a_citation_license_and_source_for_each_network():
    domains = {"biological", "social", "infrastructure", "information"}
    for name, record in INFO.items():
        assert all(record[k] for k in ("title", "weight", "citation", "changes")), name
        assert record["source"].startswith("http"), name
        assert bool(record["license_url"]) == (record["license"] != "none stated"), name
    assert {r["domain"] for r in INFO.values()} == domains


def test_known_values():
    G = nb.load_dataset("cs_faculty_hiring")
    assert G.nodes["Georgia Tech"] == {"ranked": 1}
    G = nb.load_dataset("c_elegans")
    pharynx = {n for n, kind in G.nodes(data="type") if kind == "pharynx"}
    outside = {n for edge in nx.edge_boundary(G.to_undirected(), pharynx) for n in edge}
    assert len(pharynx) == 50 and outside - pharynx == {"RIPL", "RIPR"}
    # Neurons send signals to muscles, and touch at the nose (ASH) starts a retreat (AVA).
    muscles = [n for n, kind in G.nodes(data="type") if kind == "bodywall muscles"]
    assert len(muscles) == 95 and not any(G.out_degree(n) for n in muscles)
    assert G.has_edge("ASHL", "AVAL") and not G.has_edge("AVAL", "ASHL")
    B = nb.load_dataset("social_networks_journal")
    side = nx.get_node_attributes(B, "bipartite")
    papers = nb.simple_projection(B, [n for n in B if side[n] == 0])
    assert papers["Martin G. Everett"]["Stephen P. Borgatti"]["weight"] == 24
    years = {d["year"] for _, d in B.nodes(data=True) if "year" in d}
    assert years == set(range(1978, 2026))
    G = nb.load_dataset("us_airports")
    assert next(iter(G)) == "ATL" and G["JFK"]["LAX"]["weight"] == 3_368_335
    assert G.nodes["HNL"]["state"] == "HI" and nx.degree(G, "DEN") == 194
    for name in ("us_airports", "power_grid"):
        for *_, d in nb.load_dataset(name).nodes(data=True):
            assert abs(d["latitude"]) < 90 and abs(d["longitude"]) < 180
    G = nb.load_dataset("shakespeare_sonnets")
    assert nx.density(G) == 1
    assert G.nodes["Sonnet 18"]["first_line"].startswith("Shall I compare thee")
    # The last two sonnets tell the same story: Cupid falls asleep, and his torch is
    # put out in a well.
    assert max(G["Sonnet 154"], key=lambda n: G["Sonnet 154"][n]["weight"]) == (
        "Sonnet 153"
    )
    B = nb.load_dataset("country_languages")
    assert B["Switzerland"]["German"]["weight"] == 76
    assert "Nauru" in B and "Nauru language" in B["Nauru"]
    assert "Abron" in B["Ghana"]  # a name that is not in the main source
    # "nan" is a language code (Min Nan), not a missing number.
    assert [n for n, d in B.nodes(data=True) if d["code"] == "nan"] == [
        "Min Nan Chinese"
    ]
    # Opioids are listed by their effect and by their established class.
    drugs, products = nb.load_hypergraph("drug_classes")
    opioids = frozenset({"Full Opioid Agonists [MoA]", "Opioid Agonist [EPC]"})
    assert products[drugs.index(opioids)] == 913
    # The source splits names at commas; the end of each has a kind in brackets.
    names = frozenset().union(*drugs)
    assert all(name.endswith("]") and name.count("[") == 1 for name in names)
    assert "Vaccines, Live, Unattenuated [CS]" in names
    assert names.isdisjoint({"Unattenuated [CS]", "Antisense [CS]"})
    B = nb.load_dataset("us_senators")
    assert B.nodes["Bernard Sanders"] == {
        "bipartite": 0,
        "party": "Independent",
        "state": "VT",
    }
    committees = [(n, d) for n, d in B.nodes(data=True) if d["bipartite"]]
    assert {d["congress"] for _, d in committees} == set(range(114, 120))
    finance = "Senate Committee on Finance (119th Congress)"
    assert "part_of" not in B.nodes[finance]
    assert B.nodes["Health Care (119th Congress)"]["part_of"] == finance
    assert all(d.get("part_of", n) in B for n, d in committees)
    B = nb.load_dataset("sp500_boards")
    boards = {n: set(B[n]) for n, d in B.nodes(data=True) if not d["bipartite"]}
    assert len(boards) == 500 and {len(b) for b in boards.values()} <= set(range(6, 20))
    assert B.nodes["Apple Inc"]["ticker"] == "AAPL"
    # Two people who filed no insider report for the company, one who left it in
    # December 2025 and one who joined in January 2026.
    assert {"Susan L. Decker", "Howard G. Buffett"} <= boards["Berkshire Hathaway Inc"]
    assert "Susan L. Decker" in boards["Costco Wholesale Corp"]
    assert not any("Rodriguez" in name for name in boards["Microsoft Corp"])
    assert not any("Raimondo" in name for name in boards["Costco Wholesale Corp"])


def test_karate_club_is_the_graph_in_networkx():
    G, K = nb.load_dataset("karate_club"), nx.karate_club_graph()
    assert list(G.nodes(data=True)) == list(K.nodes(data=True))
    assert nx.utils.edges_equal(G.edges(data=True), K.edges(data=True))
    # As the page says.
    club = nx.get_node_attributes(G, "club")
    assert sum(club[u] != club[v] for u, v in G.edges()) == 11
    pvalues = nb.disparity_filter(G).edges(data="disparity_pvalue")
    assert min(p for *_, p in pvalues) > 0.05


def test_southern_women_is_the_graph_in_networkx():
    B, D = nb.load_dataset("southern_women"), nx.davis_southern_women_graph()
    assert list(B.nodes(data=True)) == list(D.nodes(data=True))
    assert set(map(frozenset, B.edges())) == set(map(frozenset, D.edges()))
    women = [n for n, side in B.nodes(data="bipartite") if side == 0]
    pvalues = nb.sdsm(B, women).edges(data="sdsm_pvalue")
    assert min(p for *_, p in pvalues) > 0.05  # as the page says


def test_sides_name_both_kinds_of_nodes():
    for name, r in INFO.items():
        two = r["kind"] in ("bipartite graph", "hypergraph")
        assert len(r["sides"].split(", ")) == (2 if two else 1), name
        assert bool(r["sides"]) == two, name


def test_each_call_returns_a_new_object():
    G = nb.load_dataset("c_elegans")
    G.graph["title"] = "changed"
    G.clear()
    nb.dataset_info("c_elegans")["title"] = "changed"
    nb.dataset_info()["c_elegans"]["title"] = "changed"
    assert len(nb.load_dataset("c_elegans")) == 446
    assert nb.dataset_info("c_elegans")["title"].startswith("C. elegans")


def test_errors_say_what_to_use():
    for load in (nb.load_dataset, nb.load_events, nb.load_hypergraph, nb.dataset_info):
        with pytest.raises(ValueError, match=r"unknown dataset 'karate'.*'c_elegans'"):
            load("karate")
    with pytest.raises(ValueError, match="use load_hypergraph"):
        nb.load_dataset("enron_emails")
    with pytest.raises(ValueError, match="use load_dataset"):
        nb.load_hypergraph("c_elegans")


def _page():
    path = ROOT / "docs" / "user_guide" / "datasets.rst"
    if not path.exists():
        pytest.skip("docs not available")
    return path.read_text(encoding="utf-8")


def test_page_gives_the_facts_and_the_citation_of_each_network():
    page = _page()
    text = " ".join(page.split())
    for name, r in INFO.items():
        row = re.search(rf"\* - ``{name}``\n((?:     - .*\n){{4}})", page)[1]
        cells = [line[7:] for line in row.splitlines()]
        assert cells[0] == r["domain"]
        assert cells[1] == {"graph": "undirected"}.get(r["kind"], r["kind"].split()[0])
        assert cells[2:4] == [f"{r['nodes']:,}", f"{r['edges']:,}"], name
        entry = page.split(f"\n``{name}``: ")[1].split("\n- Citation:")[0]
        assert r["license"] in entry and r["license_url"] in entry, name
        for key in ("title", "citation", "source", "changes"):
            assert " ".join(r[key].split()) in text, (name, key)
        assert all(f"https://doi.org/{doi}" in text for doi in r["doi"].split()), name


def test_page_says_which_nodes_a_projection_keeps():
    table = _page().split(".. _dataset-sides:")[1].split("You can keep the other")[0]
    rows = re.findall(r"\* - ``(\w+)``\n     - (.*)\n     - (.*)\n     - (.*)\n", table)
    assert {name for name, *_ in rows} == {n for n, r in INFO.items() if r["sides"]}
    for name, kept, shared, left_out in rows:
        first, second = INFO[name]["sides"].split(", ")
        if INFO[name]["kind"] == "hypergraph":
            nodes = INFO[name]["nodes"]
            assert left_out.startswith(f"{INFO[name]['edges']:,} groups")
        else:
            side = [s for _, s in nb.load_dataset(name).nodes(data="bipartite")]
            nodes = side.count(0)
            assert left_out == f"{side.count(1):,} {second}"
        assert kept == f"{nodes:,} {first}"
        assert shared.split()[1] + "s" == second


def test_page_quotes_the_sizes_of_the_backbones():
    table = _page().split("What the methods keep\n---", 1)[1]
    pairs = re.findall(
        r"   \* - ``(\w+)``\n     - (.*)\n     - (.*)\n\n?(?!     -)", table
    )
    assert [name for name, *_ in pairs] == HYPERGRAPHS
    for name, short, validated in pairs:
        groups, weights = nb.load_hypergraph(name)
        mdl = nb.mdl_hypergraph_backbone(groups, weights=weights)
        svh = nb.statistically_validated_hypergraph(groups, weights=weights)
        assert short == f"{len(mdl.backbone):,}", name
        assert validated == f"{len(svh.validated):,}", name
    row = r"   \* - ``(\w+)``\n     -(.*)\n     -(.*)\n     -(.*)\n"
    quoted = {name: cells for name, *cells in re.findall(row, table)}
    assert set(quoted) == set(GRAPHS)

    def size(H, key):
        return f" {nb.threshold_filter(H, key, 0.05).number_of_edges():,}"

    for name, cells in quoted.items():
        G = nb.load_dataset(name)
        if INFO[name]["kind"] == "bipartite graph":
            side = [n for n, s in G.nodes(data="bipartite") if s == 0]
            kept = nb.backbone_from_projection(G, side, method="sdsm", mtc="bh")
            expected = ["", "", f" {kept.number_of_edges():,}"]
        else:
            expected = [
                size(nb.disparity_filter(G), "disparity_pvalue"),
                size(nb.lans_filter(G), "lans_pvalue"),
                "",
            ]
        assert cells == expected, name


def test_files_are_plain_csv():
    data = resources.files("nx_backbone") / "data"
    for name in INFO:
        header = (data / f"{name}_edges.csv").read_text(encoding="utf-8").split("\n")[0]
        members = INFO[name]["kind"] == "hypergraph"
        columns = "members,weight" if members else "source,target,weight"
        assert header == columns + ",times" * (name == "wikipedia_editors")
        nodes = data / f"{name}_nodes.csv"
        if nodes.is_file():
            with nodes.open(encoding="utf-8", newline="") as handle:
                ids = [int(row["id"]) for row in csv.DictReader(handle)]
            assert ids == list(range(INFO[name]["nodes"])), name


def test_captions_of_projected_networks_name_the_nodes(monkeypatch):
    if not (ROOT / "docs" / "_figures").exists():
        pytest.skip("docs not available")
    pytest.importorskip("matplotlib")
    for path in (ROOT, ROOT / "docs"):
        monkeypatch.syspath_prepend(str(path))
    from _figures.pages import network_drawings

    for name, r in INFO.items():
        shown, linked = network_drawings._shown(name)
        if r["sides"]:
            kept, shared = r["sides"].split(", ")
            assert shown.endswith(f" {kept}")
            assert linked.endswith(f" {shared.removesuffix('s')}")
        else:
            assert (shown.endswith(" nodes"), linked) == (True, "")
