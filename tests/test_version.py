"""The version attribute of the package."""

import importlib.metadata

import pytest

import nx_backbone as nb


def _installed(name):
    assert name == "nx-backbone"
    return "1.2.3"


def _missing(name):
    raise importlib.metadata.PackageNotFoundError(name)


def test_version_is_that_of_the_installed_package():
    try:
        expected = importlib.metadata.version("nx-backbone")
    except importlib.metadata.PackageNotFoundError:
        expected = "0.0.0"
    assert nb.__version__ == expected


@pytest.mark.parametrize(
    ("lookup", "expected"), [(_installed, "1.2.3"), (_missing, "0.0.0")]
)
def test_version_with_and_without_metadata(monkeypatch, lookup, expected):
    monkeypatch.setattr(importlib.metadata, "version", lookup)
    assert nb.__version__ == expected


def test_other_missing_names_still_raise():
    with pytest.raises(AttributeError, match="has no attribute 'disparity_filtre'"):
        nb.disparity_filtre
    assert "__version__" not in nb.__all__
