"""Compare ``references.bib`` with OpenAlex and Semantic Scholar.

Looks up every entry by its DOI, or by its title if it has none, and prints where the title,
authors, year, volume, issue, first page or journal differ::

    python scripts/check_references.py            # all entries
    python scripts/check_references.py neal2014   # some entries

Entries that OpenAlex does not have are looked up in Semantic Scholar.  A difference is not
always a mistake in the file: databases have errors too, such as the year of the online version.
Look at the publisher's page before you change an entry.  If the file is right, or if neither
service has the paper, say what you checked in the field ``checked`` of the entry.  The script
then lists the entry with that text, and not as a problem.

It needs network access, so it does not run in continuous integration.  It sends DOIs and titles,
nothing else.  The exit status is 1 if there is a problem.
"""

from __future__ import annotations

import json
import re
import sys
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
from difflib import SequenceMatcher
from pathlib import Path

BIB = Path(__file__).resolve().parents[1] / "references.bib"
OPENALEX = "https://api.openalex.org/works"
SEMANTIC_SCHOLAR = "https://api.semanticscholar.org/graph/v1/paper"
FIELDS = "id,doi,title,publication_year,biblio,primary_location,authorships"


def read_bib(path=BIB):
    """``{key: {field: value}}``; ``"kind"`` is the type of the entry.

    Reads the layout of ``references.bib`` only: one field per line, in braces.
    """
    entries, key = {}, None
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if match := re.fullmatch(r"@(\w+)\{(\w+),", line):
            kind, key = match.groups()
            if key in entries:
                raise ValueError(f"line {number}: {key} is there twice")
            entries[key] = {"kind": kind}
        elif key and (match := re.fullmatch(r"  (\w+) = \{(.*)\},?", line)):
            entries[key][match[1]] = match[2].replace(r"\&", "&")
        elif line == "}":
            key = None
        elif line and not line.startswith("%"):
            raise ValueError(f"line {number}: cannot read {line!r}")
    return entries


def plain(text):
    """Lowercase letters and digits of *text*, without accents or markup."""
    text = unicodedata.normalize("NFKD", re.sub(r"<[^>]+>", "", text or ""))
    return re.sub(r"[^a-z0-9]", "", text.replace("ø", "o").replace("ı", "i").lower())


def fetch(url):
    """The JSON at *url*, or None if there is nothing; waits if asked to."""
    for _ in range(5):
        try:
            with urllib.request.urlopen(url, timeout=30) as answer:
                return json.load(answer)
        except urllib.error.HTTPError as error:
            if error.code == 404:
                return None
            if error.code != 429 and error.code < 500:
                raise
            time.sleep(min(int(error.headers.get("Retry-After") or 5), 60))
    raise RuntimeError(f"no answer from {url}")


def from_openalex(work):
    biblio = work.get("biblio") or {}
    source = (work.get("primary_location") or {}).get("source") or {}
    return {
        "title": work.get("title") or "",
        "authors": [a["author"]["display_name"] for a in work.get("authorships", [])],
        "year": str(work.get("publication_year") or ""),
        "volume": biblio.get("volume") or "",
        "number": biblio.get("issue") or "",
        "page": biblio.get("first_page") or "",
        "venue": source.get("display_name") or "",
        "doi": (work.get("doi") or "").removeprefix("https://doi.org/"),
    }


def from_semantic_scholar(paper):
    journal = paper.get("journal") or {}
    return {
        "title": paper.get("title") or "",
        "authors": [a["name"] for a in paper.get("authors", [])],
        "year": str(paper.get("year") or ""),
        "volume": journal.get("volume") or "",
        "number": "",
        "page": re.split(r"[-–]", (journal.get("pages") or "").strip())[0],
        "venue": journal.get("name") or paper.get("venue") or "",
        "doi": (paper.get("externalIds") or {}).get("DOI", ""),
    }


def look_up(entries):
    """``{key: (service, record)}`` for the entries that a service has."""
    found = {}
    by_doi = {e["doi"].lower(): key for key, e in entries.items() if e.get("doi")}
    dois = sorted(by_doi)
    for start in range(0, len(dois), 40):
        some = "|".join(dois[start : start + 40])
        query = {"filter": f"doi:{some}", "per-page": 200, "select": FIELDS}
        answer = fetch(f"{OPENALEX}?{urllib.parse.urlencode(query)}")
        for work in answer["results"]:
            record = from_openalex(work)
            if record["doi"].lower() in by_doi:
                found[by_doi[record["doi"].lower()]] = ("OpenAlex", record)
    for key, entry in entries.items():
        if key in found or entry.get("doi") or entry.get("url"):
            continue
        title = re.sub(r"[^\w\s-]", " ", entry["title"])
        query = {"filter": f"title.search:{title}", "per-page": 10, "select": FIELDS}
        records = map(
            from_openalex,
            fetch(f"{OPENALEX}?{urllib.parse.urlencode(query)}")["results"],
        )
        same = [r for r in records if plain(r["title"]) == plain(entry["title"])]
        if same:  # there can be a preprint too: take the closest record
            found[key] = ("OpenAlex", min(same, key=lambda r: len(compare(entry, r))))
        time.sleep(0.2)
    fields = "title,authors,year,journal,venue,externalIds"
    for key, entry in entries.items():
        if key in found or entry.get("url"):
            continue
        if entry.get("doi") or entry.get("eprint"):
            name = (
                f"DOI:{entry['doi']}"
                if entry.get("doi")
                else f"ARXIV:{entry['eprint']}"
            )
            address = f"{SEMANTIC_SCHOLAR}/{urllib.parse.quote(name)}?fields={fields}"
            paper = fetch(address)
        else:
            query = urllib.parse.urlencode({"query": entry["title"], "fields": fields})
            answer = fetch(f"{SEMANTIC_SCHOLAR}/search/match?{query}")
            paper = answer["data"][0] if answer else None
        if paper:
            found[key] = ("Semantic Scholar", from_semantic_scholar(paper))
        time.sleep(1.1)
    return found


def compare(entry, record):
    """The differences between an entry and a record, as text."""
    problems = []
    if plain(entry["title"]) != plain(record["title"]):
        problems.append(f"title: {entry['title']!r}, there {record['title']!r}")
    names = [name.split(",")[0] for name in entry["author"].split(" and ")]
    theirs = [plain(name) for name in record["authors"]]
    if len(names) != len(theirs) or any(
        plain(name) not in their for name, their in zip(names, theirs, strict=False)
    ):
        problems.append(f"authors: {names}, there {record['authors']}")
    venue = (
        entry.get("journal") or entry.get("booktitle") or entry.get("publisher") or ""
    )
    first_page = re.split("-+", entry.get("pages", ""))[0]
    for field, ours in (
        ("year", entry["year"]),
        ("volume", entry.get("volume", "")),
        ("number", entry.get("number", "")),
        ("page", first_page),
    ):
        their = record[field]
        if field == "number" and not ours:
            continue  # many journals number articles, and have an issue in name only
        if their and plain(ours) != plain(their):
            problems.append(f"{field}: {ours!r}, there {their!r}")
    ours, their = plain(venue), plain(record["venue"])
    # The services give the series of a proceedings volume, and libraries for books.
    if entry["kind"] == "article" and their and not their.startswith(ours):
        if SequenceMatcher(None, ours, their).ratio() < 0.6:
            problems.append(f"journal: {venue!r}, there {record['venue']!r}")
    if record["doi"] and not entry.get("doi") and not entry.get("eprint"):
        problems.append(f"doi: none, there {record['doi']}")
    return problems


def main(keys):
    entries = read_bib()
    if unknown := set(keys) - set(entries):
        raise SystemExit(f"not in {BIB.name}: {', '.join(sorted(unknown))}")
    entries = {key: entries[key] for key in keys or entries}
    found = look_up(entries)
    confirmed, by_hand, problems = 0, {}, {}
    for key, entry in entries.items():
        service, record = found.get(key, ("", None))
        differences = compare(entry, record) if record else ["neither service has it"]
        if not differences:
            confirmed += 1
        elif entry.get("checked"):
            by_hand[key] = entry["checked"]
        else:
            problems[key] = [f"{service}: {d}" if service else d for d in differences]
    for key, how in by_hand.items():
        print(f"{key}: checked by hand. {how}")
    for key, differences in problems.items():
        print(key, *differences, sep="\n    ")
    print(
        f"{len(entries)} entries: {confirmed} confirmed, {len(by_hand)} checked by hand, "
        f"{len(problems)} with differences"
    )
    return bool(problems)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
