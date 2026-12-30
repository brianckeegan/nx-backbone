"""The changelog follows Keep a Changelog (https://keepachangelog.com/en/1.1.0/)."""

import re
from pathlib import Path

import pytest

CHANGELOG = Path(__file__).resolve().parents[1] / "docs" / "changelog.rst"
TYPES = ["Added", "Changed", "Deprecated", "Removed", "Fixed", "Security"]

pytestmark = pytest.mark.skipif(not CHANGELOG.exists(), reason="needs the docs sources")


def _headings(underline):
    text = CHANGELOG.read_text(encoding="utf-8")
    return re.findall(rf"^(\S.*)\n{underline}{{3,}}$", text, flags=re.M)


def test_versions_go_from_new_to_old_with_a_date():
    planned, unreleased, *versions = _headings("-")
    assert (planned, unreleased) == ("Planned", "Unreleased")
    assert versions.pop() == "0.1.0"  # its date is not known
    found = [
        re.fullmatch(r"(\d+)\.(\d+)\.(\d+) - (\d{4}-\d\d-\d\d)", v) for v in versions
    ]
    assert all(found), versions
    numbers = [tuple(map(int, m.groups()[:3])) for m in found]
    dates = [m.group(4) for m in found]
    assert numbers == sorted(numbers, reverse=True) and dates == sorted(
        dates, reverse=True
    )


def test_changes_are_sorted_into_the_standard_types():
    text = CHANGELOG.read_text(encoding="utf-8").split("\nUnreleased\n---", 1)[1]
    unreleased, *versions = [
        re.findall(r"^(\S.*)\n~{3,}$", version, flags=re.M)
        for version in re.split(r"^\S.*\n-{5,}$", text, flags=re.M)
    ]
    assert all(versions)  # only *Unreleased* can be empty, after a release
    for types in [unreleased, *versions]:
        assert types == [t for t in TYPES if t in types]
