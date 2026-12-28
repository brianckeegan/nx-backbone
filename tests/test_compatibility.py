"""The names and arguments that version 1.0 promises to keep until 2.0.

``public_api_1.0.json`` lists every public function and class of version 1.0, and the
arguments of the functions (docs/compatibility.rst).  Do not edit it for a change in 1.x: keep the old
name or argument instead.  New functions need no entry.
"""

import inspect
import json
from pathlib import Path

import nx_backbone as nb

PROMISED = json.loads(
    Path(__file__).with_name("public_api_1.0.json").read_text("utf-8")
)


def _parameters(function):
    """Its own arguments, without ``**kwargs`` and those that NetworkX adds."""
    return {
        name: p
        for name, p in inspect.signature(function).parameters.items()
        if name not in ("backend", "backend_kwargs")
        and p.kind not in (p.VAR_POSITIONAL, p.VAR_KEYWORD)
    }


def test_every_name_of_version_1_is_still_there():
    assert [name for name in PROMISED if name not in nb.__all__] == []


def test_arguments_of_version_1_still_work():
    broken = []
    for name, promised in PROMISED.items():
        if promised is None:  # a class, which only the package creates
            continue
        now = _parameters(getattr(nb, name))
        if list(now)[: len(promised)] != promised:
            broken.append(f"{name}: {promised} became {list(now)}")
        broken += [
            f"{name}: the new argument {key!r} needs a default"
            for key, p in list(now.items())[len(promised) :]
            if p.default is p.empty
        ]
    assert not broken, "\n".join(broken)
