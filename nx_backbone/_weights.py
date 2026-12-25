"""Edge weights as plain Python numbers (private).

Weights stored as small NumPy integers (``uint8``, ``int16``, ...) keep their
type in ``+``, so a node's strength summed by ``G.degree(weight=...)`` wraps
around: four links of ``np.uint8(100)`` give 144, not 400.  Weights of type
``float16`` and ``float32`` lose precision the same way.  Python numbers do
neither.
"""

from __future__ import annotations

__all__: list[str] = []


def python_number(w):
    """*w* as a Python number if it is a NumPy scalar, else unchanged."""
    item = getattr(w, "item", None)
    return item() if callable(item) else w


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
