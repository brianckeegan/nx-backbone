"""Edge weights as plain Python numbers (private).

Weights stored as small NumPy integers (``uint8``, ``int16``, ...) keep their
type in ``+``, so a node's strength summed by ``G.degree(weight=...)`` wraps
around: four links of ``np.uint8(100)`` give 144, not 400.  Weights of type
``float16`` and ``float32`` lose precision the same way.  Python numbers do
neither.
"""

from __future__ import annotations

import math
from contextlib import contextmanager
from decimal import Decimal

import networkx as nx

__all__: list[str] = []


class NonNumericWeightError(nx.NetworkXError, TypeError):
    """A weight that is not a number.

    Also a ``TypeError``, which is what the statistical methods and
    ``glab_filter`` raised up to version 0.4.
    """


def _range_error(func_name, weight):
    return nx.NetworkXError(
        f"{func_name}: the {weight!r} values are too large, too small or too far "
        "apart to calculate with. Divide them by a common value, or remove the edges "
        "with negligible weights."
    )


@contextmanager
def weight_range(func_name, weight):
    """Say which weights are the problem if a calculation leaves the range of doubles.

    That range ends at about 1e308, and products of weights leave it much earlier.
    """
    try:
        yield
    except (OverflowError, ZeroDivisionError) as err:
        raise _range_error(func_name, weight) from err


def check_finite(values, func_name, weight):
    """Raise the error of :func:`weight_range` if one of the *values* is not finite."""
    if not all(map(math.isfinite, values)):
        raise _range_error(func_name, weight)


def python_number(w):
    """*w* as a Python number if it is a NumPy scalar or a Decimal, else unchanged."""
    if isinstance(w, Decimal):
        return float(w)  # a Decimal does not mix with floats
    item = getattr(w, "item", None)
    return item() if callable(item) else w


def edge_length(w):
    """The length of an edge of weight *w* in every method that uses paths: ``1 / w``.

    Strong edges are short.  The length is a double whatever the type of *w*: in
    lower precision, paths of equal length would get different sums.
    """
    return 1.0 / float(w)


def strengths(G, weight):
    """Node strengths ``(s_out, s_in)`` of a simple graph, summed safely.

    Equal to ``G.out_degree(weight=weight)`` and ``G.in_degree(weight=weight)``,
    or both to ``G.degree(weight=weight)`` if *G* is undirected (a self-loop
    counts twice), without overflow for NumPy integer weights.
    """

    def total(nbrs):
        return sum(python_number(d[weight]) for d in nbrs.values())

    if G.is_directed():
        s_out = {v: total(nbrs) for v, nbrs in G.succ.items()}
        return s_out, {v: total(nbrs) for v, nbrs in G.pred.items()}
    s = {
        v: total(nbrs) + (python_number(nbrs[v][weight]) if v in nbrs else 0)
        for v, nbrs in G.adj.items()
    }
    return s, s


def python_weights(G, weight):
    """*G* with Python-number weights, for NetworkX functions that sum them.

    Numbers stored as text are converted too.  Returns *G* itself if every weight is
    a Python number already.  Otherwise returns a copy with the same node, edge and
    neighbor order, so that algorithms that depend on the order (Louvain) behave as
    on *G*.  Edges without the weight stay without it.
    """
    from nx_backbone.filters import _copy_keep_order

    def number(w):
        return float(w) if isinstance(w, str | bytes) else python_number(w)

    values = (d.get(weight) for _, _, d in G.edges(data=True))
    if all(number(w) is w for w in values):
        return G
    H = _copy_keep_order(G)
    for _, _, d in H.edges(data=True):
        if weight in d:
            d[weight] = number(d[weight])
    return H
