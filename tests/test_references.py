"""``references.bib`` agrees with the package, and the README with ``CITATION.cff``."""

import importlib.util
import re
from pathlib import Path

import pytest

from nx_backbone import describe
from nx_backbone.describe import REFERENCES

ROOT = Path(__file__).resolve().parents[1]
BIB = ROOT / "references.bib"
SCRIPT = ROOT / "scripts" / "check_references.py"
if not BIB.exists() or not SCRIPT.exists():
    pytest.skip("references.bib or scripts not available", allow_module_level=True)

_spec = importlib.util.spec_from_file_location("check_references", SCRIPT)
script = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(script)
ENTRIES = script.read_bib()


def _fields(bibtex):
    """The fields of an entry that ``describe_backbone`` writes."""
    fields = dict(re.findall(r"^  (\w+) = \{(.*)\},?$", bibtex, re.M))
    return {name: value.replace(r"\&", "&") for name, value in fields.items()}


def test_every_paper_of_the_package_is_in_the_file():
    problems = {}
    for key, reference in REFERENCES.items():
        entry = ENTRIES.get(key)
        if entry is None:
            problems[key] = "not in references.bib"
            continue
        ours = {"kind": reference.kind} | _fields(reference.bibtex())
        # The file may say more, such as the number of a preprint.
        differ = {k: (v, entry.get(k)) for k, v in ours.items() if entry.get(k) != v}
        for field in {"doi", "pages", "volume", "number"} & entry.keys() - ours.keys():
            differ[field] = (None, entry[field])
        if differ:
            problems[key] = differ
    assert not problems, f"(describe.py, references.bib): {problems}"


def test_entries_are_complete_and_sorted():
    assert list(ENTRIES) == sorted(ENTRIES)
    for key, entry in ENTRIES.items():
        assert entry["author"] and entry["title"] and entry["year"], key
        assert key.endswith(entry["year"]) or key[:-1].endswith(entry["year"]), key
        venue = {
            "article": "journal",
            "inproceedings": "booktitle",
            "book": "publisher",
        }
        assert entry["kind"] == "misc" or entry[venue[entry["kind"]]], key
        # Something to look it up by, or a title that a service knows.
        assert "url" not in entry or "checked" in entry, key
    for field in ("doi", "eprint", "url", "title"):
        values = [e[field].lower() for e in ENTRIES.values() if field in e]
        assert len(values) == len(set(values)), field


def test_check_finds_wrong_entries():
    entry = ENTRIES["serrano2009"]
    record = {
        "title": "Extracting the Multiscale Backbone of Complex Weighted Networks",
        "authors": ["M. Ángeles Serrano", "Marián Boguñá", "Alessandro Vespignani"],
        "year": "2009",
        "volume": "106",
        "number": "16",
        "page": "6483",
        "venue": "Proceedings of the National Academy of Sciences",
        "doi": "10.1073/pnas.0808904106",
    }
    assert script.compare(entry, record) == []
    assert (
        script.compare(
            entry,
            record
            | {
                "venue": "Proceedings of the National Academy"
                " of Sciences of the United States"
            },
        )
        == []
    )
    for field, wrong in (
        ("title", "Another title"),
        ("authors", ["M. Ángeles Serrano", "Marián Boguñá"]),
        ("authors", ["Marián Boguñá", "M. Ángeles Serrano", "Alessandro Vespignani"]),
        ("year", "2010"),
        ("volume", "105"),
        ("number", "17"),
        ("page", "1"),
        ("venue", "Physica A"),
    ):
        assert len(script.compare(entry, record | {field: wrong})) == 1, field


def test_readme_says_how_to_cite_the_package():
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "## References" not in text and "#references" not in text
    citation = text.split("\n## Citation\n")[1]
    assert "\n## " not in citation  # the last section
    (bibtex,) = re.findall(r"```bibtex\n(.*?)```", citation, re.S)
    fields = _fields(bibtex)
    package = _fields(describe._package_bibtex("1.0"))
    assert fields["year"] == "2026"
    assert package.pop("version") and fields == package
    assert "(2026). " in describe._package_text("1.0", markdown=False)
    cff = (ROOT / "CITATION.cff").read_text(encoding="utf-8")
    assert f'title: "{fields["title"]}"' in cff and fields["url"] in cff
    assert f"(2026). *{fields['title']}*" in citation
