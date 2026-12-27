"""Checks of parameter values that several modules share (private)."""

from __future__ import annotations

import functools
import inspect
import warnings
from typing import TYPE_CHECKING

import networkx as nx

if TYPE_CHECKING:
    from collections.abc import Callable

__all__: list[str] = []


class SolverOptionError(ValueError, nx.NetworkXError):
    """Also a NetworkXError, which ``edge_persistence_hmm`` raised up to 0.4."""


def check_alpha(alpha, optional=False):
    if optional and alpha is None:
        return
    if not 0 <= alpha <= 1:  # also refuses NaN
        keep_all = " (alpha=None keeps every pair)" if optional else ""
        raise ValueError(f"alpha must be in [0, 1], got {alpha!r}{keep_all}")


def check_solver(max_iter, tol):
    if not max_iter >= 1:
        raise SolverOptionError(f"max_iter must be at least 1, got {max_iter!r}")
    if not tol >= 0:
        raise SolverOptionError(f"tol must be a non-negative number, got {tol!r}")


def check_exponent(s):
    if not s >= 0:  # also refuses NaN
        raise ValueError(f"the exponent s must not be negative, got {s!r}")


def no_effect[**P, R](*names: str) -> Callable[[Callable[P, R]], Callable[P, R]]:
    """Warn if a call sets one of the parameters *names*, which do nothing.

    Must be the outermost decorator: NetworkX's decorators fill in defaults.
    """

    def decorate(func):
        position = {p: i for i, p in enumerate(inspect.signature(func).parameters)}

        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            given = [p for p in names if p in kwargs or position[p] < len(args)]
            if given:
                from nx_backbone.statistical import _external_stacklevel

                message = (
                    f"{func.__name__}: {', '.join(given)} has no effect and is "
                    "deprecated; leave it out."
                )
                if "alpha" in given:
                    message += (
                        " To keep the significant pairs, cut the result with "
                        "threshold_filter or call backbone_from_projection."
                    )
                warnings.warn(
                    message, DeprecationWarning, stacklevel=_external_stacklevel()
                )
            return func(*args, **kwargs)

        return wrapper

    return decorate
