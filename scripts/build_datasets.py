"""Rebuild the network data that ships in ``nx_backbone/data``.

Downloads each network from its source, applies the changes listed in the
``changes`` column of ``datasets.csv``, and writes plain CSV files:

- ``<name>_edges.csv``: ``source,target,weight`` (or ``members,weight`` for a
  hypergraph, with the members of a group separated by spaces);
- ``<name>_nodes.csv``, if anything is known about the nodes: ``id``,
  ``name`` and other columns.

``datasets.csv`` holds the citations and licenses.  It is edited by hand; this
script only updates its ``nodes`` and ``edges`` columns.

Run it from the repository root, with an empty directory for the downloads::

    python scripts/build_datasets.py /tmp/network-sources
"""

import csv
import io
import json
import re
import sys
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import networkx as nx

DATA = Path(__file__).resolve().parents[1] / "nx_backbone" / "data"
NETZSCHLEUDER = "https://networks.skewed.de/net/{}/files/{}.csv.zip"
XGI = "https://zenodo.org/records/{}/files/{}.json"
PLOS = "https://journals.plos.org/plosone/article/file?type=supplementary&id={}"
CLDR = "https://www.unicode.org/Public/cldr/27/core.zip"


def download(url, folder):
    path = folder / re.sub(r"\W+", "_", url)
    if not path.exists():
        with urllib.request.urlopen(url, timeout=120) as response:
            path.write_bytes(response.read())
    return path


def netzschleuder(folder, network, version=None):
    """Node and edge records of one network, as dictionaries of strings."""
    url = NETZSCHLEUDER.format(network, version or network)
    tables = []
    with zipfile.ZipFile(download(url, folder)) as archive:
        for table in ("nodes.csv", "edges.csv"):
            text = archive.read(table).decode("utf-8").lstrip("# ")
            rows = csv.reader(io.StringIO(text), skipinitialspace=True)
            header = [column.strip() for column in next(rows)]
            tables.append([dict(zip(header, row)) for row in rows])
    return tables


def number(value):
    return f"{float(value):.10g}"


def write(name, header, rows):
    with open(DATA / f"{name}.csv", "w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)


def write_edges(name, weights):
    rows = [(u, v, number(w)) for (u, v), w in sorted(weights.items())]
    write(f"{name}_edges", ("source", "target", "weight"), rows)
    return len(rows)


def total_weights(edges, weight, directed, label=int):
    """Sum parallel edges and drop self-loops."""
    total = Counter()
    for e in edges:
        u, v = label(e["source"]), label(e["target"])
        if u != v:
            pair = (u, v) if directed or u < v else (v, u)
            total[pair] += float(e[weight]) if isinstance(weight, str) else weight(e)
    return total


# ---------------------------------------------------------------------------
# One function per network; each returns the numbers of nodes and edges
# ---------------------------------------------------------------------------


def c_elegans(folder):
    nodes, edges = netzschleuder(folder, "celegansneural")
    labels = {n["index"]: int(n["label"]) for n in nodes}
    weights = total_weights(edges, "value", True, labels.get)
    return len(nodes), write_edges("c_elegans", weights)


def florida_bay(folder):
    nodes, edges = netzschleuder(folder, "foodweb_ulanowicz", "baydry")
    kinds = {"1": "living", "2": "detritus", "3": "input", "4": "output"}
    rows = [
        (n["index"], n["name"], kinds.get(n["type"], "respiration"), n["biomass"])
        for n in nodes
    ]
    write("florida_bay_nodes", ("id", "name", "kind", "biomass"), rows)
    return len(rows), write_edges("florida_bay", total_weights(edges, "weight", True))


def cs_faculty_hiring(folder):
    nodes, edges = netzschleuder(folder, "faculty_hiring_us", "field_computer_science")
    rows = [(n["index"], n["name"], n["ranked"]) for n in nodes]
    write("cs_faculty_hiring_nodes", ("id", "name", "ranked"), rows)
    weights = total_weights(edges, "total", True)
    return len(rows), write_edges("cs_faculty_hiring", weights)


def network_science(folder):
    nodes, edges = netzschleuder(folder, "netscience")
    rows = [(n["index"], n["label"]) for n in nodes]
    write("network_science_nodes", ("id", "name"), rows)
    weights = total_weights(edges, "value", False)
    return len(rows), write_edges("network_science", weights)


def us_airports(folder):
    nodes, edges = netzschleuder(folder, "us_airports", "top500_2002")
    return len(nodes), write_edges("us_airports", total_weights(edges, "weight", False))


def power_grid(folder):
    nodes, edges = netzschleuder(folder, "pypsa_eur_grid", "v0.7")
    header = ("id", "country", "voltage", "latitude", "longitude")
    rows = [
        (
            *(n[key] for key in ("index", "country", "voltage")),
            *(f"{float(n[key]):.4f}" for key in ("latitude", "longitude")),
        )
        for n in nodes
    ]
    write("power_grid_nodes", header, rows)

    def capacity(e):
        # MVA for lines and transformers, MW for direct current.
        direct = e["type"] in ("link", "converter")
        return float(e["p_nom" if direct else "s_nom"])

    weights = total_weights(edges, capacity, False)
    return len(rows), write_edges("power_grid", weights)


def japanese_plants(folder):
    nodes, edges = netzschleuder(folder, "plant_fungus_japan", "site8")
    header = ("id", "name", "bipartite", "category")
    rows = [(n["index"], n["name"], n["is_fungus"], n["category"]) for n in nodes]
    write("japanese_plants_nodes", header, rows)
    weights = total_weights(edges, "weight", False)
    return len(rows), write_edges("japanese_plants", weights)


def us_senators(folder):
    with open(download(XGI.format(21938419, "senate-committees"), folder)) as handle:
        hif = json.load(handle)
    people = {n["node"]: n["attrs"] for n in hif["nodes"]}
    parties, members = defaultdict(Counter), set()
    for i in hif["incidences"]:
        person = people[i["node"]]
        parties[person["name"]][person["affiliation"]] += 1
        members.add((person["name"], int(i["edge"])))
    names = sorted(parties)
    committees = sorted({c for _, c in members})
    ids = {key: i for i, key in enumerate([*names, *committees])}
    rows = [(ids[n], n, 0, parties[n].most_common(1)[0][0]) for n in names]
    rows += [(ids[c], f"Committee {c}", 1, "") for c in committees]
    write("us_senators_nodes", ("id", "name", "bipartite", "party"), rows)
    weights = {(ids[n], ids[c]): 1 for n, c in members}
    return len(rows), write_edges("us_senators", weights)


def country_languages(folder):
    with zipfile.ZipFile(download(CLDR, folder)) as archive:
        read = {n.rpartition("/")[2]: n for n in archive.namelist() if "common/" in n}
        data = ET.fromstring(archive.read(read["supplementalData.xml"]))
        display = ET.fromstring(archive.read("common/main/en.xml"))
    names = {
        kind: {e.get("type"): e.text for e in display.iter(kind) if not e.get("alt")}
        for kind in ("territory", "language", "script")
    }

    def language(code):
        if code in names["language"]:
            return names["language"][code]
        base, _, script = code.partition("_")
        if script and base in names["language"]:
            return f"{names['language'][base]} ({names['script'][script]})"
        return code

    shares = {}
    for territory in data.find("territoryInfo"):
        place = territory.get("type")
        for e in territory.iter("languagePopulation"):
            share = float(e.get("populationPercent"))
            if place != "ZZ" and e.get("type") != "und" and share > 0:
                shares[place, e.get("type")] = share
    places = sorted({p for p, _ in shares})
    languages = sorted({c for _, c in shares})
    ids = {key: i for i, key in enumerate([*places, *languages])}
    rows = [(ids[p], names["territory"][p], 0, p) for p in places]
    taken = {row[1] for row in rows}  # Tokelau is a country and a language
    for c in languages:
        name = language(c)
        rows.append((ids[c], f"{name} language" if name in taken else name, 1, c))
    write("country_languages_nodes", ("id", "name", "bipartite", "code"), rows)
    weights = {(ids[p], ids[c]): share for (p, c), share in shares.items()}
    return len(rows), write_edges("country_languages", weights)


def write_groups(name, groups):
    """Count how often each group of two or more nodes occurs."""
    counts = Counter(tuple(sorted(g)) for g in groups if len(g) > 1)
    rows = [(" ".join(map(str, g)), n) for g, n in sorted(counts.items())]
    write(f"{name}_edges", ("members", "weight"), rows)
    return len(set().union(*counts)), len(rows)


def xgi_groups(folder, record, dataset):
    """The groups of a hypergraph and the names of its nodes, if any."""
    with open(download(XGI.format(record, dataset), folder)) as handle:
        hif = json.load(handle)
    groups = defaultdict(set)
    for i in hif["incidences"]:
        groups[i["edge"]].add(int(i["node"]))
    names = {int(n["node"]): n["attrs"].get("name") for n in hif.get("nodes", ())}
    return groups.values(), names


def enron_emails(folder):
    groups, _ = xgi_groups(folder, 21909507, "email-enron")
    return write_groups("enron_emails", groups)


def drug_classes(folder):
    groups, names = xgi_groups(folder, 21937180, "ndc-classes")
    groups = [g for g in groups if len(g) > 1]
    used = sorted(set().union(*groups), key=names.get)
    ids = {node: i for i, node in enumerate(used)}
    rows = [(i, names[node]) for node, i in ids.items()]
    write("drug_classes_nodes", ("id", "name"), rows)
    return write_groups("drug_classes", [{ids[node] for node in g} for g in groups])


def high_school_contacts(folder):
    path = download(PLOS.format("10.1371/journal.pone.0136497.s002"), folder)
    contacts = defaultdict(nx.Graph)
    for line in path.read_text(encoding="utf-8").splitlines():
        time, u, v = line.split()[:3]
        contacts[time].add_edge(int(u), int(v))
    groups = [clique for G in contacts.values() for clique in nx.find_cliques(G)]
    return write_groups("high_school_contacts", groups)


def main():
    folder = Path(sys.argv[1])
    folder.mkdir(parents=True, exist_ok=True)
    with open(DATA / "datasets.csv", encoding="utf-8", newline="") as handle:
        catalog = list(csv.DictReader(handle))
    for record in catalog:
        record["nodes"], record["edges"] = globals()[record["name"]](folder)
        print(record["name"], record["nodes"], record["edges"])
    write("datasets", catalog[0].keys(), [r.values() for r in catalog])


if __name__ == "__main__":
    main()
