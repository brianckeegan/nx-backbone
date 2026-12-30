"""The names and arguments that each 1.x version promises to keep until 2.0.

``public_api_1.0.json`` lists every public function and class of version 1.0, and the
arguments of the functions (docs/compatibility.rst).  Each version with new names has a file
too.  Do not edit them for a change in 1.x: keep the old name or argument instead.  New
functions need no entry before the release, which stores them with::

    python tests/test_compatibility.py 1.1
"""

import inspect
import json
import sys
from pathlib import Path

import pytest

import nx_backbone as nb

VERSIONS = {
    path.stem.removeprefix("public_api_"): json.loads(path.read_text("utf-8"))
    for path in sorted(Path(__file__).parent.glob("public_api_1.*.json"))
}
every_version = pytest.mark.parametrize("promised", VERSIONS.values(), ids=VERSIONS)


def _parameters(function):
    """Its own arguments, without ``**kwargs`` and those that NetworkX adds."""
    return {
        name: p
        for name, p in inspect.signature(function).parameters.items()
        if name not in ("backend", "backend_kwargs")
        and p.kind not in (p.VAR_POSITIONAL, p.VAR_KEYWORD)
    }


def test_the_versions_are_there():
    assert {"1.0", "1.1"} <= set(VERSIONS)


@every_version
def test_every_name_is_still_there(promised):
    assert [name for name in promised if name not in nb.__all__] == []


@every_version
def test_arguments_still_work(promised):
    broken = []
    for name, arguments in promised.items():
        if arguments is None:  # a class, which only the package creates
            continue
        now = _parameters(getattr(nb, name))
        if list(now)[: len(arguments)] != arguments:
            broken.append(f"{name}: {arguments} became {list(now)}")
        broken += [
            f"{name}: the new argument {key!r} needs a default"
            for key, p in list(now.items())[len(arguments) :]
            if p.default is p.empty
        ]
    assert not broken, "\n".join(broken)


def _store(version):
    """Write what *version* promises.  An existing file stays as it is."""
    lines = [
        f"  {json.dumps(name)}: "
        + json.dumps(
            None
            if inspect.isclass(getattr(nb, name))
            else list(_parameters(getattr(nb, name)))
        )
        for name in sorted(nb.__all__)
    ]
    path = Path(__file__).with_name(f"public_api_{version}.json")
    with open(path, "x", encoding="utf-8") as handle:
        handle.write("{\n" + ",\n".join(lines) + "\n}\n")


if __name__ == "__main__":
    _store(sys.argv[1])
