import importlib.metadata

import pytest

import nx_backbone


def test_version_matches_installed_metadata():
    try:
        expected = importlib.metadata.version("nx-backbone")
    except importlib.metadata.PackageNotFoundError:
        expected = "0.0.0"
    assert nx_backbone.__version__ == expected


def test_version_fallback_when_not_installed(monkeypatch):
    def _not_found(_name: str) -> str:
        raise importlib.metadata.PackageNotFoundError("nx-backbone")

    monkeypatch.setattr(importlib.metadata, "version", _not_found)
    assert nx_backbone.__version__ == "0.0.0"


def test_version_not_in_all_and_unknown_attr_raises():
    assert "__version__" not in nx_backbone.__all__
    with pytest.raises(AttributeError, match="no attribute"):
        _ = nx_backbone._nonexistent_attribute_xyz
