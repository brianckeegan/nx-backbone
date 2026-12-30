"""Rebuild the network data that ships in ``nx_backbone/data``.

Downloads each network from its source, applies the changes listed in the
``changes`` column of ``datasets.csv``, and writes plain CSV files:

- ``<name>_edges.csv``: ``source,target,weight`` (or ``members,weight`` for a
  hypergraph, with the members of a group separated by spaces), and ``times`` if they
  are known, one for each event, also separated by spaces;
- ``<name>_nodes.csv``, if anything is known about the nodes: ``id``,
  ``name`` and other columns.

``datasets.csv`` holds the citations and licenses.  It is edited by hand; this
script only updates its ``nodes`` and ``edges`` columns.

Run it from the repository root, with NetworkX and PyYAML installed and an empty directory for
the downloads.  Two networks need something in the environment, and without it their
files stay as they are: the similarities of the sonnets a key for the API of Voyage AI in
``VOYAGE_API_KEY``, and the boards of the S&P 500 (``sp500_boards.py``) a contact address
for the Securities and Exchange Commission in ``SEC_CONTACT``::

    python scripts/build_datasets.py /tmp/network-sources

The edits of Wikipedia are not downloaded either.  They come from a file in that
directory, ``network_theory.csv``, with a row for each revision of the articles in the
category Network theory and its direct subcategories, as the MediaWiki API lists them, and
the columns ``revid``, ``page``, ``user``, ``anon``, ``temp`` and ``timestamp``.  Without
the file, the stored edits stay as they are.
"""

import csv
import html
import io
import json
import os
import re
import sys
import unicodedata
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter, defaultdict
from itertools import combinations, count
from operator import itemgetter
from pathlib import Path

import networkx as nx
import numpy as np
from sp500_boards import boards

DATA = Path(__file__).resolve().parents[1] / "nx_backbone" / "data"
NETZSCHLEUDER = "https://networks.skewed.de/net/{}/files/{}.csv.zip"
XGI = "https://zenodo.org/records/{}/files/{}.json"
TRANSTATS = (
    "https://www.transtats.bts.gov/DL_SelectFields.aspx"
    "?gnoyr_VQ={}&QO_fu146_anzr=Nv4%20Pn44vr45"
)
OPENALEX = (  # the journal Social Networks by its ISSN
    "https://api.openalex.org/works?filter=primary_location.source.issn:0378-8733,"
    "type:article|review|letter,publication_year:1978-2025"
    "&sort=publication_date&select=id,doi,title,publication_year,authorships"
    "&per-page=100&page={}"
)
CONGRESS = (
    "https://raw.githubusercontent.com/unitedstates/congress-legislators/{}/{}.yaml"
)
# The files list only current assignments, and none between two Congresses.  These
# versions are of May or June in the second year, and of December for the 119th.
CONGRESSES = {
    114: "06111da8f0376fd3ba65a0553ac1a494ba88fa27",
    115: "fcf7859d6613b147e3ad2944c7bf417ebfa15a75",
    116: "d254b1a7f847a4e6387d2f25a6323c1cd31129be",
    117: "bde6163b1328b372bf7fde15e6ba8c3eb2c0e95b",
    118: "c22da268b57fe3a392a142674b78c5e7a21acb49",
    119: "c99ca9e0197ed43cf88c3ada287c90f607a239cc",
}
PYPSA = "https://zenodo.org/records/23896564/files/{}.csv"
SONNETS = (  # https://flgr.sh/txtfssSonxml leads here
    "https://folger-main-site-assets.s3.amazonaws.com/uploads/2022/11/"
    "shakespeares-sonnets_XML_FolgerShakespeare.zip"
)
BOTS = re.compile(  # also the bots whose names do not end in "bot"
    r"(?i)bot\b|bot\d| script$|^(pearle|d6|stbotd|ptbotgourou|roboto de ajvol)$"
)
NDC = "https://download.open.fda.gov/drug/ndc/drug-ndc-0001-of-0001.json.zip"
CLDR = "https://www.unicode.org/Public/cldr/49.1/core.zip"
LANGUAGES = (  # names of the languages that CLDR lists only by their code
    "https://www.iana.org/assignments/language-subtag-registry/language-subtag-registry"
)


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


def transtats(folder, table, columns, year="All"):
    """Records of a table of the Bureau of Transportation Statistics.

    The table comes from a form, which wants its own hidden fields back.
    """
    path = folder / f"transtats_{table}_{year}.zip"
    if not path.exists():
        url = TRANSTATS.format(table)
        opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor())
        with opener.open(url, timeout=120) as response:
            page = response.read().decode("utf-8")
        hidden = r'<input type="hidden" name="([^"]+)"[^>]*? value="([^"]*)"'
        form = {k: html.unescape(v) for k, v in re.findall(hidden, page)}
        form |= {"cboGeography": "All", "cboYear": year, "cboPeriod": "All"}
        form |= dict.fromkeys(columns, "on") | {"btnDownload": "Download"}
        with opener.open(url, urllib.parse.urlencode(form).encode(), 600) as response:
            path.write_bytes(response.read())
    with zipfile.ZipFile(path) as archive:
        text = archive.read(archive.namelist()[0]).decode("utf-8")
    return list(csv.DictReader(io.StringIO(text)))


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


def sizes(name):
    """The numbers of nodes and edges in the stored files."""
    paths = [DATA / f"{name}_{part}.csv" for part in ("nodes", "edges")]
    return tuple(
        len(path.read_text(encoding="utf-8").splitlines()) - 1 for path in paths
    )


def total_weights(edges, weight, directed, label=int):
    """Sum parallel edges and drop self-loops."""
    total = Counter()
    for e in edges:
        u, v = label(e["source"]), label(e["target"])
        if u != v:
            pair = (u, v) if directed or u < v else (v, u)
            total[pair] += float(e[weight])
    return total


# ---------------------------------------------------------------------------
# One function per network; each returns the numbers of nodes and edges
# ---------------------------------------------------------------------------


def c_elegans(folder):
    version = "hermaphrodite_chemical_corrected"
    nodes, edges = netzschleuder(folder, "celegans_2019", version)
    # The source has every edge the wrong way round: from the cell that receives a
    # signal to the cell that sends it, so that muscles send and never receive.
    weights = {
        (v, u): w for (u, v), w in total_weights(edges, "connectivity", True).items()
    }
    linked = {i for pair in weights for i in pair}
    nodes = [n for n in nodes if int(n["index"]) in linked]
    ids = {int(n["index"]): i for i, n in enumerate(nodes)}
    rows = []
    for i, n in enumerate(nodes):
        kind, part = n["node_type"].lower(), n["node_subtype"].lower()
        # The source repeats the last subtype for the muscles and organs below it.
        rows.append((i, n["name"], kind, part if kind == "motor neurons" else ""))
    write("c_elegans_nodes", ("id", "name", "type", "subtype"), rows)
    weights = {(ids[u], ids[v]): w for (u, v), w in weights.items()}
    return len(rows), write_edges("c_elegans", weights)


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


def us_airports(folder):
    columns = ("DEPARTURES_SCHEDULED", "DEPARTURES_PERFORMED", "SEATS", "CLASS")
    columns += ("ORIGIN_AIRPORT_ID", "DEST_AIRPORT_ID")
    seats, flights = Counter(), Counter()
    for r in transtats(folder, "FIM", columns, "2025"):
        # Class F: scheduled flights that carry passengers.
        if r["CLASS"] == "F" and float(r["DEPARTURES_SCHEDULED"]) > 0:
            pair = frozenset((r["ORIGIN_AIRPORT_ID"], r["DEST_AIRPORT_ID"]))
            seats[pair] += float(r["SEATS"])
            flights[pair] += float(r["DEPARTURES_PERFORMED"])
    routes = {p: n for p, n in seats.items() if len(p) == 2 and n and flights[p] >= 12}
    total = Counter()
    for pair, n in routes.items():
        total.update(dict.fromkeys(pair, n))
    busiest = sorted(total, key=lambda a: (-total[a], a))[:500]
    index = {airport: i for i, airport in enumerate(busiest)}

    columns = ("AIRPORT_ID", "AIRPORT", "DISPLAY_AIRPORT_NAME", "AIRPORT_STATE_CODE")
    columns += ("LATITUDE", "LONGITUDE", "AIRPORT_IS_LATEST")
    places = {
        r["AIRPORT_ID"]: r
        for r in transtats(folder, "FLL", columns)
        if r["AIRPORT_IS_LATEST"] == "1"
    }
    rows = [
        (
            index[a],
            *(places[a][key] for key in columns[1:4]),
            *(f"{float(places[a][key]):.4f}" for key in ("LATITUDE", "LONGITUDE")),
        )
        for a in busiest
    ]
    header = ("id", "name", "airport", "state", "latitude", "longitude")
    write("us_airports_nodes", header, rows)
    weights = {
        tuple(sorted(index[a] for a in pair)): n
        for pair, n in routes.items()
        if pair <= index.keys()
    }
    return len(rows), write_edges("us_airports", weights)


def power_grid(folder):
    def read(table):
        path = download(PYPSA.format(table), folder)
        with open(path, encoding="utf-8", newline="") as handle:
            return list(csv.DictReader(handle, quotechar="'"))

    buses = read("buses")
    ids = {bus["bus_id"]: i for i, bus in enumerate(buses)}
    rows = [
        (i, b["country"], b["voltage"], f"{float(b['y']):.4f}", f"{float(b['x']):.4f}")
        for i, b in enumerate(buses)
    ]
    write(
        "power_grid_nodes", ("id", "country", "voltage", "latitude", "longitude"), rows
    )
    # MVA for lines and transformers, MW for direct current.
    capacity = {
        "lines": "s_nom",
        "transformers": "s_nom",
        "links": "p_nom",
        "converters": "p_nom",
    }
    edges = [
        {"source": e["bus0"], "target": e["bus1"], "weight": e[column]}
        for table, column in capacity.items()
        for e in read(table)
    ]
    weights = total_weights(edges, "weight", False, ids.get)
    return len(rows), write_edges("power_grid", weights)


def embeddings(texts, folder):
    """One vector per text from Voyage AI, or None without a key."""
    path = folder / "voyage_embeddings.json"
    key = os.environ.get("VOYAGE_API_KEY")
    if not path.exists():
        if not key:
            return None
        body = {"input": texts, "model": "voyage-4", "output_dimension": 1024}
        request = urllib.request.Request(
            "https://api.voyageai.com/v1/embeddings",
            json.dumps(body).encode(),
            {"Content-Type": "application/json", "Authorization": f"Bearer {key}"},
        )
        with urllib.request.urlopen(request, timeout=120) as response:
            path.write_bytes(response.read())
    data = json.loads(path.read_bytes())["data"]
    return np.array([d["embedding"] for d in sorted(data, key=itemgetter("index"))])


def shakespeare_sonnets(folder):
    tei = "{http://www.tei-c.org/ns/1.0}"
    with zipfile.ZipFile(download(SONNETS, folder)) as archive:
        name = next(
            n for n in archive.namelist() if re.fullmatch(r"shake.*/Son.xml", n)
        )
        root = ET.fromstring(archive.read(name))
    poems = {}
    for poem in root.iter(f"{tei}div2"):
        if not poem.get("n").isdigit():  # early versions of 138 and 144
            continue
        text = ""
        for e in poem.iter():
            if e.tag == f"{tei}milestone" and e.get("unit") == "line":
                text += "\n"
            elif e.tag in (f"{tei}w", f"{tei}c", f"{tei}pc"):  # word, space, mark
                text += "".join(e.itertext())
        lines = [" ".join(line.split()) for line in text.strip().split("\n")]
        poems[int(poem.get("n"))] = lines
    rows = [(n - 1, f"Sonnet {n}", lines[0]) for n, lines in sorted(poems.items())]
    write("shakespeare_sonnets_nodes", ("id", "name", "first_line"), rows)
    vectors = embeddings(["\n".join(poems[n]) for n in sorted(poems)], folder)
    if vectors is None:
        print("no VOYAGE_API_KEY: shakespeare_sonnets keeps its edges")
        return len(rows), len(rows) * (len(rows) - 1) // 2
    vectors /= np.linalg.norm(vectors, axis=1)[:, None]
    similar = (vectors @ vectors.T).round(6)
    weights = {(u, v): similar[u, v] for u, v in combinations(range(len(rows)), 2)}
    return len(rows), write_edges("shakespeare_sonnets", weights)


def person(name):
    """A key for *name*: "Jose Garcia-Lopez" for "José García López", in any case."""
    plain = unicodedata.normalize("NFKD", name)
    plain = "".join(c for c in plain if not unicodedata.combining(c)).casefold()
    return " ".join(re.sub(r"[^\w ]", "", plain.replace("-", " ")).split())


def social_networks_journal(folder):
    works = {}
    for page in count(1):
        answer = json.loads(download(OPENALEX.format(page), folder).read_bytes())
        works |= {work["id"]: work for work in answer["results"]}
        if len(answer["results"]) < 100:
            break
    if len(works) != answer["meta"]["count"]:
        raise RuntimeError("OpenAlex changed between two pages; start again")
    papers, authors, members = {}, {}, set()
    for _, work in sorted(works.items()):
        title = " ".join((work["title"] or "").split())
        people = [a["author"]["display_name"] for a in work["authorships"]]
        if not people or title.startswith("Reprint of"):
            continue
        doi = (work["doi"] or "").removeprefix("https://doi.org/")
        papers[work["id"]] = title or doi, work["publication_year"], doi
        for name in people:
            authors.setdefault(person(name), name)
            members.add((person(name), work["id"]))
    titles = Counter(title for title, *_ in papers.values())
    people = sorted(authors, key=authors.get)
    ids = {key: i for i, key in enumerate([*people, *papers])}
    rows = [(ids[key], authors[key], 0, "", "") for key in people]
    for key, (title, year, doi) in papers.items():
        name = f"{title} ({doi})" if titles[title] > 1 else title
        rows.append((ids[key], name, 1, year, doi))
    header = ("id", "name", "bipartite", "year", "doi")
    write("social_networks_journal_nodes", header, rows)
    weights = {(ids[a], ids[w]): 1 for a, w in members}
    return len(rows), write_edges("social_networks_journal", weights)


def wikipedia_editors(folder):
    path = folder / "network_theory.csv"
    if not path.exists():
        print("no network_theory.csv: keeping the edits of Wikipedia")
        return sizes("wikipedia_editors")
    with open(path, encoding="utf-8", newline="") as handle:
        revisions = {r["revid"]: r for r in csv.DictReader(handle)}  # some occur twice
    created, days = {}, defaultdict(list)
    for r in sorted(revisions.values(), key=itemgetter("timestamp")):
        page, user, day = r["page"], r["user"], r["timestamp"][:10]
        created.setdefault(page, day)
        # Addresses and temporary accounts are not one person each.
        if "True" not in (r["anon"], r["temp"]) and not BOTS.search(user):
            days[page, user].append(day)
    pages = {page: i for i, page in enumerate(sorted(created))}
    # Not in one table with the pages: a user can have the name of an article.
    users = dict.fromkeys(user for _, user in sorted(days, key=days.get))
    users = {user: i for i, user in enumerate(users, len(pages))}
    rows = [(i, page, 0, created[page]) for page, i in pages.items()]
    rows += [(i, f"Editor {n}", 1, "") for n, i in enumerate(users.values(), 1)]
    write("wikipedia_editors_nodes", ("id", "name", "bipartite", "created"), rows)
    edges = [(pages[p], users[u], len(d), " ".join(d)) for (p, u), d in days.items()]
    header = ("source", "target", "weight", "times")
    write("wikipedia_editors_edges", header, sorted(edges))
    return len(rows), len(edges)


def us_senators(folder):
    import yaml

    names, terms, seats, committees = {}, defaultdict(Counter), set(), {}
    for congress, commit in CONGRESSES.items():

        def read(name, commit=commit):
            path = download(CONGRESS.format(commit, name), folder)
            return yaml.load(path.read_bytes(), Loader=yaml.CSafeLoader)

        label = f"({congress}th Congress)"
        titles = {}
        for c in read("committees-current"):
            if c["type"] == "senate":
                whole = f"{c['name']} {label}"
                titles[c["thomas_id"]] = whole, ""
                for part in c.get("subcommittees", ()):
                    name = part["name"][0].upper() + part["name"][1:]
                    code = c["thomas_id"] + part["thomas_id"]
                    titles[code] = f"{name} {label}", whole
        people = {p["id"]["bioguide"]: p for p in read("legislators-current")}
        for code, members in read("committee-membership-current").items():
            for member in members if code in titles else ():
                if member.get("title") == "Ex Officio":
                    continue
                person = member["bioguide"]
                term = people[person]["terms"][-1]
                names[person] = people[person]["name"]["official_full"]
                terms[person][term["party"], term["state"]] += 1
                seats.add((person, (congress, code)))
                committees[congress, code] = titles[code]
    people = sorted(names, key=names.get)
    ids = {key: i for i, key in enumerate([*people, *sorted(committees)])}
    rows = []
    for person in people:
        party, state = terms[person].most_common(1)[0][0]
        rows.append((ids[person], names[person], 0, party, state, "", "", ""))
    for congress, code in sorted(committees):
        name, whole = committees[congress, code]
        key = congress, code
        rows.append((ids[key], name, 1, "", "", congress, code, whole))
    header = ("id", "name", "bipartite", "party", "state", "congress", "code")
    write("us_senators_nodes", (*header, "part_of"), rows)
    weights = {(ids[person], ids[committee]): 1 for person, committee in seats}
    return len(rows), write_edges("us_senators", weights)


def sp500_boards(folder):
    contact = os.environ.get("SEC_CONTACT")
    if not contact:
        print("no SEC_CONTACT: keeping the boards of the S&P 500")
        lines = [
            (DATA / f"sp500_boards_{part}.csv").open() for part in ("nodes", "edges")
        ]
        return tuple(sum(1 for _ in handle) - 1 for handle in lines)
    companies, people, seats = boards(folder, contact)
    sides = sorted(companies, key=companies.get), sorted(people, key=people.get)
    ids = {key: i for i, key in enumerate([*sides[0], *sides[1]])}
    rows = []
    for cik in sides[0]:
        name, ticker, industry = companies[cik]
        rows.append((ids[cik], name, 0, ticker, industry, int(cik)))
    for person in sides[1]:  # without a number, the key is the name
        cik = int(person) if person.isdigit() else ""
        rows.append((ids[person], people[person], 1, "", "", cik))
    header = ("id", "name", "bipartite", "ticker", "industry", "cik")
    write("sp500_boards_nodes", header, rows)
    weights = {(ids[cik], ids[person]): 1 for cik, person in seats}
    return len(rows), write_edges("sp500_boards", weights)


def country_languages(folder):
    with zipfile.ZipFile(download(CLDR, folder)) as archive:
        read = {n.rpartition("/")[2]: n for n in archive.namelist() if "common/" in n}
        data = ET.fromstring(archive.read(read["supplementalData.xml"]))
        display = ET.fromstring(archive.read("common/main/en.xml"))
    names = {
        kind: {e.get("type"): e.text for e in display.iter(kind) if not e.get("alt")}
        for kind in ("territory", "language", "script")
    }

    registry = download(LANGUAGES, folder).read_text(encoding="utf-8")
    entry = r"Type: language\nSubtag: (\w+)\nDescription: (.+)"
    known = dict(re.findall(entry, registry)) | names["language"]

    def language(code):
        if code in known:
            return known[code]
        base, _, script = code.partition("_")
        return f"{known[base]} ({names['script'][script]})"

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


def southern_women(folder):
    B = nx.davis_southern_women_graph()
    ids = {name: i for i, name in enumerate(B)}
    side = nx.get_node_attributes(B, "bipartite")
    rows = [(i, name, side[name]) for name, i in ids.items()]
    write("southern_women_nodes", ("id", "name", "bipartite"), rows)
    ends = (sorted(edge, key=side.get) for edge in B.edges())
    weights = {(ids[woman], ids[event]): 1 for woman, event in ends}
    return len(ids), write_edges("southern_women", weights)


def karate_club(folder):
    G = nx.karate_club_graph()
    write("karate_club_nodes", ("id", "club"), G.nodes(data="club"))
    weights = {(u, v): w for u, v, w in G.edges(data="weight")}
    return len(G), write_edges("karate_club", weights)


def write_groups(name, groups):
    """Count how often each group of two or more nodes occurs."""
    counts = Counter(tuple(sorted(g)) for g in groups if len(g) > 1)
    rows = [(" ".join(map(str, g)), n) for g, n in sorted(counts.items())]
    write(f"{name}_edges", ("members", "weight"), rows)
    return len(set().union(*counts)), len(rows)


def enron_emails(folder):
    with open(download(XGI.format(21909507, "email-enron"), folder)) as handle:
        hif = json.load(handle)
    groups = defaultdict(set)
    for i in hif["incidences"]:
        groups[i["edge"]].add(int(i["node"]))
    return write_groups("enron_emails", groups.values())


def drug_classes(folder):
    with zipfile.ZipFile(download(NDC, folder)) as archive:
        products = json.loads(archive.read(archive.namelist()[0]))["results"]
    groups = []
    for product in products:
        # The source splits names at commas: "Vaccines", "Live", "Unattenuated [CS]".
        # Only the end of a name has a kind in brackets.
        names = re.findall(r".+?\](?=, |$)", ", ".join(product.get("pharm_class", ())))
        names = {name.removeprefix(", ") for name in names}
        if "Antisense [CS]" in names:  # two products lack the first word
            names.remove("Antisense [CS]")
            names.add("Oligonucleotides, Antisense [CS]")
        groups.append(names)
    groups = [g for g in groups if len(g) > 1]
    used = sorted(set().union(*groups))
    ids = {name: i for i, name in enumerate(used)}
    write("drug_classes_nodes", ("id", "name"), [(i, n) for n, i in ids.items()])
    return write_groups("drug_classes", [{ids[name] for name in g} for g in groups])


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
