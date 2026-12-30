"""Leave self-loops out of a method (private).

A self-loop joins no two nodes, so it cannot be a link of a backbone, and its weight
says nothing about the links of its node.
"""

from __future__ import annotations

import functools
import inspect
from typing import TYPE_CHECKING, Any

import networkx as nx

if TYPE_CHECKING:
    from collections.abc import Callable

__all__: list[str] = []


def ignore_self_loops[**P](
    **scores: Any,
) -> Callable[[Callable[P, nx.Graph]], Callable[P, nx.Graph]]:
    """Run a scorer without the self-loops of its graph and give them *scores*.

    With ``signed=True`` a self-loop also gets the sign -1, as every tie does.
    """

    def decorate(func: Callable[P, nx.Graph]) -> Callable[P, nx.Graph]:
        signature = inspect.signature(func)

        @functools.wraps(func)
        def wrapper(*args: P.args, **kwargs: P.kwargs) -> nx.Graph:
            bound = signature.bind(*args, **kwargs).arguments
            G = bound["G"]
            loops = list(nx.selfloop_edges(G))
            if not loops:
                return func(*args, **kwargs)
            bound["G"] = G.copy()
            bound["G"].remove_edges_from(loops)
            scored = func(**bound)  # type: ignore[call-arg]
            # The nodes and edges stay in the order of *G*.
            H = G.copy()
            H.graph.update(scored.graph)
            H.add_nodes_from(scored.nodes(data=True))
            H.add_edges_from(scored.edges(data=True))
            sign = {"sign": -1} if bound.get("signed") else {}
            H.add_edges_from((u, v, {**scores, **sign}) for u, v in loops)
            return H

        # NetworkX's decorators read the defaults here, not from the signature.
        wrapper.__defaults__ = func.__defaults__  # type: ignore[attr-defined]
        wrapper.__kwdefaults__ = func.__kwdefaults__  # type: ignore[attr-defined]
        return wrapper

    return decorate
