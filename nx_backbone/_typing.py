"""Type aliases, typed decorator shims and seeds for the public API (private).

Everything here is cheap to import: numpy, scipy and pandas are imported only
under :data:`typing.TYPE_CHECKING`, and the aliases are :pep:`695` ``type``
statements, whose values are evaluated lazily, so ``import nx_backbone`` loads
none of them (``tests/test_minimal_deps.py``).

NetworkX's decorators (``not_implemented_for``, ``py_random_state`` and
``argmap`` from :mod:`networkx.utils`) are typed by ``types-networkx`` as
returning ``Callable[..., Any]``, which would erase the signature of every
function they decorate.  The ``not_implemented_for`` below is NetworkX's own
function at runtime; only the type checker sees the signature-preserving
:class:`IdentityDecorator` type.  (``bipartite.py`` casts its ``argmap``
instance to :class:`IdentityDecorator` the same way.)

Every public ``seed`` accepts the same types (:data:`Seed`) through one of the
three converters below: :func:`py_random_state` for functions that draw from a
:class:`random.Random`, :func:`as_generator` for those that draw from a
:class:`numpy.random.Generator`, and :func:`as_random_state` for a seed handed
to a NetworkX function that wants a :class:`numpy.random.RandomState`.
"""

from __future__ import annotations

import random
from collections.abc import Callable, Hashable, Iterable, Mapping, Sequence
from numbers import Integral
from typing import TYPE_CHECKING, Any, Protocol, cast, overload

import networkx as nx

if TYPE_CHECKING:
    import datetime

    import numpy as np
    import numpy.typing as npt
    import pandas as pd
    import scipy.sparse as sp

__all__ = [
    "Frequency",
    "GraphInput",
    "Hyperedge",
    "Hyperedges",
    "Dispatchable",
    "DispatchDecorator",
    "IdentityDecorator",
    "Seed",
    "Snapshots",
    "TemporalNetwork",
    "as_generator",
    "as_random_state",
    "not_implemented_for",
    "py_random_state",
    "seed_record",
]

#: A non-empty hyperedge as returned by the hypergraph functions.
type Hyperedge = frozenset[Hashable]

#: A hypergraph as accepted by the hypergraph functions: any iterable of
#: iterables of node labels, e.g. ``[(1, 2, 3), (2, 4)]``.
type Hyperedges = Iterable[Iterable[Hashable]]

#: Seeds accepted by every function with a ``seed`` parameter.
type Seed = (
    int
    | np.integer[Any]
    | random.Random
    | np.random.RandomState
    | np.random.Generator
    | None
)

#: A graph, or a matrix (NumPy array-like, SciPy sparse array or matrix, pandas
#: ``DataFrame``): an adjacency matrix or edge list (a ``DataFrame`` or a list of
#: tuples, which ``ArrayLike`` covers) for :func:`to_graph`, an
#: agents x artifacts incidence matrix for the bipartite methods.
type GraphInput = nx.Graph | npt.ArrayLike | sp.sparray | sp.spmatrix | pd.DataFrame


#: Snapshots of a temporal network: ``{time: graph}`` with mutually comparable
#: times, or a list of graphs read as times ``0, ..., T - 1``.
type Snapshots = Mapping[Any, nx.Graph] | Sequence[nx.Graph]

#: A temporal network in any of the three forms of
#: :mod:`nx_backbone.temporal`: snapshots, or a multigraph of events
#: (``time=``) or spans (``start=``/``end=``).
type TemporalNetwork = Snapshots | nx.MultiGraph

#: A time step (``freq=``, ``duration=``, ``gap=``): a number for numeric
#: times, a :class:`datetime.timedelta` for datetimes, or a pandas frequency
#: string or offset (pandas only).
type Frequency = float | datetime.timedelta | str | pd.DateOffset


class IdentityDecorator(Protocol):
    """A decorator that returns a function of the same type."""

    def __call__[F: Callable[..., Any]](self, func: F, /) -> F: ...


class Dispatchable[**P, R](Protocol):
    """A function made dispatchable to NetworkX backends.

    Called with its own arguments, or with ``backend="..."`` (plus any
    backend-specific keyword arguments), as ``nx._dispatchable`` allows.
    """

    @overload
    def __call__(self, *args: P.args, **kwargs: P.kwargs) -> R: ...
    @overload
    def __call__(self, *args: Any, backend: str, **backend_kwargs: Any) -> R: ...


class DispatchDecorator(Protocol):
    """The decorator ``_dispatchable(edge_attrs=...)`` returns."""

    def __call__[**P, R](self, func: Callable[P, R], /) -> Dispatchable[P, R]: ...


if TYPE_CHECKING:

    def not_implemented_for(*graph_types: str) -> IdentityDecorator: ...

else:
    from networkx.utils import not_implemented_for


def _python_int(seed):
    """*seed* as an ``int`` if it is an integer of another type (NumPy's)."""
    return int(seed) if isinstance(seed, Integral) else seed


def seed_record(seed: Any) -> int | str | None:
    """*seed* as it is stored with a result: an ``int``, ``None`` or a text."""
    seed = _python_int(seed)
    return seed if seed is None or isinstance(seed, int) else repr(seed)


def py_random_state(argument: str | int) -> IdentityDecorator:
    """NetworkX's ``py_random_state``, for NumPy integers too."""

    def convert(seed):
        return nx.utils.create_py_random_state(_python_int(seed))

    return cast("IdentityDecorator", nx.utils.argmap(convert, argument))


def as_generator(seed: Any) -> np.random.Generator:
    """The :class:`numpy.random.Generator` of any :data:`Seed`.

    A ``RandomState`` shares its stream with the result; a
    :class:`random.Random` gives a seed, so it moves on with every call.
    """
    import numpy as np

    if isinstance(seed, np.random.RandomState):
        return np.random.Generator(seed._bit_generator)
    if isinstance(seed, random.Random):
        seed = seed.getrandbits(128)
    return np.random.default_rng(seed)


def as_random_state(seed: Any) -> Any:
    """Any :data:`Seed` as one that NetworkX's layouts can draw from.

    They take an integer, a ``RandomState`` or ``None``, but fail on the methods
    that a ``Generator`` lacks.
    """
    import numpy as np

    if isinstance(seed, np.random.Generator):
        return np.random.RandomState(seed.bit_generator)
    if isinstance(seed, random.Random):
        return seed.getrandbits(32)
    return _python_int(seed)
