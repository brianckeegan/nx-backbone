"""
Conversion from NumPy, SciPy sparse and pandas data to NetworkX graphs.

Backbone methods score the edges of a NetworkX graph and return a graph.  Data
held as a weighted adjacency matrix or as an edge-list ``DataFrame`` can be
turned into a graph with :func:`~nx_backbone.to_graph`, which wraps
NetworkX's own converters
(:func:`~networkx.convert_matrix.from_numpy_array`,
:func:`~networkx.convert_matrix.from_scipy_sparse_array` and
:func:`~networkx.convert_matrix.from_pandas_edgelist`) and adds the checks a
backbone needs: an undirected graph must come from a symmetric matrix, and an
edge list must not list the same node pair twice.  The dispatch wrappers
:func:`~nx_backbone.backbone`,
:func:`~nx_backbone.backbone_from_weighted` and
:func:`~nx_backbone.backbone_from_unweighted` call it for you.  The
individual scorers keep graph-only signatures, as NetworkX functions do:
convert once with :func:`~nx_backbone.to_graph` and pass the graph to
as many scorers as you like.

A correlation matrix is not an adjacency matrix: every pair has an entry, and
most of it can be noise.  :func:`~nx_backbone.correlation_filter` removes
the part that random-matrix theory attributes to noise and returns a graph of
what is left, which a sparsifier then thins.
:func:`~nx_backbone.partial_correlation_filter` instead removes the part of
each correlation that other variables explain.

For the way back, :func:`~networkx.convert_matrix.to_pandas_edgelist` returns
a backbone, or a scored graph, as a tidy ``DataFrame`` with ``source`` and
``target`` columns and one column per edge attribute (weights and scores)::

    >>> import networkx as nx
    >>> import nx_backbone as nb
    >>> H = nb.disparity_filter(nx.les_miserables_graph())
    >>> df = nx.to_pandas_edgelist(H)  # doctest: +SKIP
    >>> list(df.columns)  # doctest: +SKIP
    ['source', 'target', 'weight', 'disparity_pvalue']

NumPy, SciPy and pandas are optional: they are only needed for the matching
input type and are never imported by :func:`~nx_backbone.to_graph` for
graph input.
"""

from __future__ import annotations

import math
import sys
import warnings
from typing import TYPE_CHECKING

import networkx as nx

from nx_backbone._docstrings import append_complexity_docstrings

if TYPE_CHECKING:
    from collections.abc import Hashable, Sequence
    from typing import TypeGuard

    import numpy.typing as npt
    import pandas as pd

    from nx_backbone._typing import GraphInput

__all__ = ["to_graph", "correlation_filter", "partial_correlation_filter"]


def _is_dataframe(data: object) -> TypeGuard[pd.DataFrame]:
    """Return True for a pandas ``DataFrame`` without importing pandas."""
    pd = sys.modules.get("pandas")
    return pd is not None and isinstance(data, pd.DataFrame)


def _is_sparse(data):
    """Return True for a SciPy sparse array or matrix without importing SciPy."""
    sp = sys.modules.get("scipy.sparse")
    return sp is not None and sp.issparse(data)


def _check_nodelist(nodelist, n):
    nodelist = list(nodelist)
    if len(nodelist) != n:
        raise ValueError(
            f"nodelist has {len(nodelist)} entries but the adjacency matrix has {n}."
        )
    try:
        unique = len(set(nodelist)) == n
    except TypeError as err:
        raise ValueError("nodelist must contain hashable nodes.") from err
    if not unique:
        raise ValueError("nodelist must not contain duplicates.")
    return nodelist


def _symmetric_but_for_rounding(A):
    """True if a float matrix (dense or sparse) equals its transpose up to rounding.

    ``numpy.corrcoef``, for one, returns halves that differ in the last digit.
    """
    import numpy as np

    if A.dtype.kind != "f":
        return False
    scale = abs(A).max()
    return bool(
        np.isfinite(scale) and abs(A - A.T).max() <= 16 * np.finfo(A.dtype).eps * scale
    )


def _from_adjacency(data, nodelist, directed, weight):
    """Graph from a square NumPy array (or array-like) or SciPy sparse matrix."""
    import numpy as np

    sparse = _is_sparse(data)
    if sparse:
        import scipy.sparse as sp

        A = sp.csr_array(data, copy=True)
        # Explicit zeros are not edges, as for a dense array.
        A.sum_duplicates()
        A.eliminate_zeros()
    else:
        A = np.asarray(data)
    if A.ndim != 2 or A.shape[0] != A.shape[1]:
        raise ValueError(
            f"An adjacency matrix must be square; got shape {tuple(A.shape)}."
        )
    if A.dtype.kind == "b":
        A = A.astype(np.int64)
    elif A.dtype.kind not in "iuf":
        raise ValueError(
            f"The adjacency matrix must be real-valued; got dtype {A.dtype}."
        )
    n = A.shape[0]
    if nodelist is not None:
        nodelist = _check_nodelist(nodelist, n)
    if A.dtype.kind == "f" and np.isnan(A.data if sparse else A).any():
        # NaN is not equal to itself, so the matrix would seem to be asymmetric.
        raise ValueError(
            "The adjacency matrix has NaN entries. Use 0 where there is no edge, "
            "for example with numpy.nan_to_num(A)."
        )
    if not directed:
        asymmetric = (A != A.T).nnz if sparse else not np.array_equal(A, A.T)
        if asymmetric:
            if not _symmetric_but_for_rounding(A):
                raise ValueError(
                    "The adjacency matrix is not symmetric. Pass directed=True to "
                    "read row i, column j as an edge from node i to node j, or "
                    "(A + A.T) / 2 to average the two directions."
                )
            A = (A + A.T) / 2
            if sparse:
                A = sp.csr_array(A)
                A.eliminate_zeros()

    create_using = nx.DiGraph if directed else nx.Graph
    attr = "weight" if weight is None else weight
    if sparse:
        G = nx.from_scipy_sparse_array(
            A, create_using=create_using, edge_attribute=attr
        )
    else:
        G = nx.from_numpy_array(A, create_using=create_using, edge_attr=attr)
    if weight is None:
        for _, _, d in G.edges(data=True):
            d.clear()
    if nodelist is not None:
        G = nx.relabel_nodes(G, dict(enumerate(nodelist)), copy=True)
    return G


def _is_edge_tuples(data):
    """True for a non-empty list of ``(u, v)`` or ``(u, v, weight)`` tuples."""
    return bool(data) and all(isinstance(e, tuple) and len(e) in (2, 3) for e in data)


def _from_edge_tuples(edges, directed, weight):
    """Graph from a list of ``(u, v)`` or ``(u, v, weight)`` tuples."""
    G = nx.DiGraph() if directed else nx.Graph()
    for u, v, *rest in edges:
        if rest and isinstance(rest[0], dict):
            raise ValueError(
                f"The third item of an edge must be its weight, but edge ({u!r}, "
                f"{v!r}) has a dict. Build the graph with G.add_edges_from(edges)."
            )
        if G.has_edge(u, v):
            pair = "edge" if directed else "node pair"
            raise ValueError(
                f"The edge list has the {pair} ({u!r}, {v!r}) more than once. "
                "Aggregate the weights first, or build a MultiGraph and collapse it "
                "with multigraph_to_weighted."
            )
        G.add_edge(u, v)
        if rest and weight is not None:
            G[u][v][weight] = rest[0]
    return G


def _from_edgelist(df, source, target, directed, weight):
    """Graph from a pandas edge-list ``DataFrame``."""
    missing = [c for c in (source, target) if c not in df.columns]
    if missing:
        raise ValueError(
            f"The edge-list DataFrame has no column(s) {missing}; name the "
            "node columns with source= and target=. For an adjacency-matrix "
            "DataFrame use nx.from_pandas_adjacency(df), or pass "
            "df.to_numpy() with nodelist=df.index."
        )
    edge_attr = weight if weight is not None and weight in df.columns else None
    G = nx.from_pandas_edgelist(
        df,
        source=source,
        target=target,
        edge_attr=edge_attr,
        create_using=nx.DiGraph if directed else nx.Graph,
    )
    duplicates = len(df) - G.number_of_edges()
    if duplicates:
        pair = "(source, target) pair" if directed else "node pair"
        raise ValueError(
            f"The edge list has {duplicates} duplicate row(s) for the same "
            f"{pair}. Aggregate them first, e.g. with "
            "df.groupby([source, target], as_index=False).sum() (and, for an "
            "undirected graph, after ordering each pair), or build a "
            "MultiGraph with nx.from_pandas_edgelist and collapse it with "
            "multigraph_to_weighted."
        )
    return G


def to_graph(
    data: GraphInput,
    *,
    nodelist: Sequence[Hashable] | None = None,
    directed: bool = False,
    source: str = "source",
    target: str = "target",
    weight: str | None = "weight",
) -> nx.Graph:
    """Return a NetworkX graph for a graph, adjacency matrix or edge list.

    Uses NetworkX's own converters:
    :func:`~networkx.convert_matrix.from_numpy_array` for a NumPy array,
    :func:`~networkx.convert_matrix.from_scipy_sparse_array` for a SciPy
    sparse array or matrix, and
    :func:`~networkx.convert_matrix.from_pandas_edgelist` for a pandas
    ``DataFrame``.  Unlike those converters, it refuses input that would
    silently lose edges: an asymmetric matrix for an undirected graph, or an
    edge list that lists a node pair more than once.

    Parameters
    ----------
    data : graph, array-like, sparse array, DataFrame or list of tuples
        A NetworkX graph (returned unchanged, and the other arguments are
        ignored); a square adjacency matrix (NumPy array or array-like, or
        SciPy sparse array or matrix) whose nonzero entry ``A[i, j]`` is an
        edge of weight ``A[i, j]``; a pandas edge-list ``DataFrame`` with
        one row per edge; or a list of tuples ``(source, target)`` or
        ``(source, target, weight)``.  A matrix as plain Python data is a list
        of lists.
    nodelist : sequence or None, optional (default=None)
        Node labels for the rows and columns of an adjacency matrix (default
        ``0, 1, ..., n - 1``).  Isolated nodes are kept.  Ignored with a
        warning for a list of edges.
    directed : bool, optional (default=False)
        Build a :class:`~networkx.DiGraph`, with ``A[i, j]`` (or a row) the
        edge from ``i`` (``source``) to ``j`` (``target``).  If ``False`` a
        :class:`~networkx.Graph` is built and an adjacency matrix must be
        symmetric.  Differences the size of floating-point rounding, as in
        ``numpy.corrcoef(X)``, are averaged out.  Remove the diagonal of a
        correlation matrix with ``numpy.fill_diagonal(C, 0)``: subtracting 1
        can leave self-loops with weights of about 1e-16.
    source, target : str, optional (default="source", "target")
        Edge-list columns holding the two endpoints of each edge.
    weight : str or None, optional (default="weight")
        Edge attribute that stores the matrix entries, and edge-list column
        copied to that attribute (when present).  If ``None`` no edge
        attributes are stored.

    Returns
    -------
    G : graph
        A :class:`~networkx.Graph` or :class:`~networkx.DiGraph`, or *data*
        itself if it is already a graph.

    Raises
    ------
    TypeError
        If *data* is not a graph, an array, a sparse array, a ``DataFrame``
        or a list.
    ValueError
        If an adjacency matrix is not square, not real-valued, has NaN entries,
        or (with ``directed=False``) is not symmetric; if *nodelist* does not match it;
        or if an edge list lacks the *source* / *target* columns or has
        duplicate node pairs.

    See Also
    --------
    networkx.convert.to_networkx_graph,
    networkx.convert_matrix.to_pandas_edgelist, backbone

    Examples
    --------
    A symmetric NumPy adjacency matrix with node labels:

    >>> import numpy as np
    >>> import nx_backbone as nb
    >>> A = np.array([[0, 3, 1], [3, 0, 2], [1, 2, 0]])
    >>> G = nb.to_graph(A, nodelist=["a", "b", "c"])
    >>> sorted(G.edges(data="weight"))
    [('a', 'b', 3), ('a', 'c', 1), ('b', 'c', 2)]

    The same network as a list of edges:

    >>> G = nb.to_graph([("a", "b", 3), ("a", "c", 1), ("b", "c", 2)])
    >>> sorted(G.edges(data="weight"))
    [('a', 'b', 3), ('a', 'c', 1), ('b', 'c', 2)]

    The same network as a pandas edge list with custom column names (pandas
    is optional, so this example is not run in the test suite):

    >>> import pandas as pd  # doctest: +SKIP
    >>> df = pd.DataFrame(
    ...     {"from": ["a", "a", "b"], "to": ["b", "c", "c"], "w": [3, 1, 2]}
    ... )  # doctest: +SKIP
    >>> G = nb.to_graph(df, source="from", target="to", weight="w")  # doctest: +SKIP
    >>> sorted(G.edges(data="w"))  # doctest: +SKIP
    [('a', 'b', 3), ('a', 'c', 1), ('b', 'c', 2)]

    A SciPy sparse adjacency matrix gives the same backbone as the graph it
    came from:

    >>> import networkx as nx
    >>> G = nx.les_miserables_graph()
    >>> nodes = list(G)
    >>> A = nx.to_scipy_sparse_array(G, nodelist=nodes)
    >>> H = nb.disparity_filter(nb.to_graph(A, nodelist=nodes))
    >>> dict(H.edges) == dict(nb.disparity_filter(G).edges)
    True
    """
    if isinstance(data, nx.Graph):
        return data
    from_edges = _is_dataframe(data) or (
        isinstance(data, list) and _is_edge_tuples(data)
    )
    if from_edges and nodelist is not None:
        warnings.warn(
            "to_graph: nodelist= names the rows of a matrix; it is ignored for a "
            "list of edges. Add nodes without edges with G.add_nodes_from(nodelist).",
            UserWarning,
            stacklevel=2,
        )
    if _is_dataframe(data):
        return _from_edgelist(data, source, target, directed, weight)
    if from_edges:
        return _from_edge_tuples(data, directed, weight)
    if (
        _is_sparse(data)
        or hasattr(data, "__array__")
        or isinstance(data, (list, tuple))
    ):
        return _from_adjacency(data, nodelist, directed, weight)
    raise TypeError(
        "Expected a NetworkX graph, a square adjacency matrix (NumPy array or "
        "SciPy sparse array), a pandas edge-list DataFrame or a list of (source, "
        "target, weight) tuples; got "
        f"{type(data).__name__}."
    )


# Rounding allowed in the symmetry, diagonal and range of a correlation matrix.
_CORRELATION_TOL = 1e-6
# A global mode rests on at least this share of the variables (the inverse
# participation ratio over N).  The smallest share was 0.7 or more in 95% of the
# simulations of a real one, with loadings between 0.2 and 1.5.
_GLOBAL_SHARE = 0.6


def _check_correlation(C):
    """*C* as an exactly symmetric float array, or ValueError."""
    import numpy as np

    A = np.asarray(C)
    if A.ndim != 2 or A.shape[0] != A.shape[1]:
        raise ValueError(
            f"A correlation matrix must be square; got shape {tuple(A.shape)}."
        )
    if A.dtype.kind not in "iuf":
        raise ValueError(
            f"The correlation matrix must be real-valued; got dtype {A.dtype}."
        )
    A = A.astype(float)
    if not np.isfinite(A).all():
        raise ValueError(
            "The correlation matrix has NaN or infinite entries; a series that "
            "never changes has no correlation, so remove it first."
        )
    if not np.allclose(A, A.T, rtol=0.0, atol=_CORRELATION_TOL):
        raise ValueError("The correlation matrix is not symmetric.")
    if not np.allclose(np.diagonal(A), 1.0, rtol=0.0, atol=_CORRELATION_TOL):
        raise ValueError(
            "The diagonal of a correlation matrix must be 1. Divide a covariance "
            "matrix by the standard deviations first, or use numpy.corrcoef."
        )
    if A.size and np.abs(A).max() > 1.0 + _CORRELATION_TOL:
        raise ValueError("The correlation matrix has entries outside [-1, 1].")
    return (A + A.T) / 2.0


def _correlation_parts(A, n_observations):
    """Split *A* into its random, group and global parts.

    Eqs. (12)-(17) of MacMahon & Garlaschelli (2015).  Returns the three
    matrices, which sum to *A*, the eigenvalue bound ``lambda_plus``, the
    eigenvalues above it in increasing order, and the eigenvector of the
    largest one (``None`` if no eigenvalue is above the bound).
    """
    import numpy as np

    values, vectors = np.linalg.eigh(A)
    bound = (1.0 + math.sqrt(len(A) / n_observations)) ** 2
    first = int(np.searchsorted(values, bound, side="right"))

    def part(modes):
        V = vectors[:, modes]
        return (V * values[modes]) @ V.T

    n = len(A)
    last = n - 1 if first < n else n  # the global mode is the largest one
    parts = part(slice(0, first)), part(slice(first, last)), part(slice(last, n))
    top = vectors[:, -1] if first < n else None
    return *parts, bound, values[first:], top


def correlation_filter(
    C: npt.ArrayLike | pd.DataFrame,
    n_observations: float,
    remove_global_mode: bool = True,
    nodelist: Sequence[Hashable] | None = None,
) -> nx.Graph:
    r"""Remove noise and the global mode from a correlation matrix.

    Correlations measured from *T* observations of *N* independent variables
    are not zero.  For large *N* and *T* the eigenvalues of their matrix stay
    below the Marchenko-Pastur bound

    .. math::

        \lambda_+ = \left(1 + \sqrt{N / T}\right)^2 .

    MacMahon and Garlaschelli [1]_ split a correlation matrix into three
    parts that sum to it: the *random* part, from the eigenvalues up to
    :math:`\lambda_+`; the *global* part, from the largest eigenvalue, if it
    is above :math:`\lambda_+`; and the *group* part, from those in between.
    This function returns the group part as a weighted graph, or with
    ``remove_global_mode=False`` the group and global parts together.

    **The graph is dense**: this step removes noise, not edges.  Follow it
    with a sparsifier that accepts negative weights, such as
    :func:`~nx_backbone.global_threshold_filter`,
    :func:`~nx_backbone.global_sparsification`,
    :func:`~nx_backbone.maximum_spanning_tree_backbone` or
    :func:`~nx_backbone.planar_maximally_filtered_graph`.

    Parameters
    ----------
    C : array-like or DataFrame
        The correlation matrix: square, symmetric, finite, with a unit
        diagonal, for example from ``numpy.corrcoef(X)`` (one row per
        variable) or ``df.corr()`` (one column per variable).
    n_observations : float
        Number of observations *T* the correlations were computed from.  Use
        a smaller, effective number if the observations are not independent
        (see Notes).
    remove_global_mode : bool, optional (default=True)
        Whether to remove the largest mode, the common factor that moves all
        variables together (the "market mode" of stock returns).  Pass
        ``False`` if you do not expect such a factor: the largest mode is
        then a group, which would be lost.
    nodelist : sequence or None, optional (default=None)
        Node labels for the rows and columns.  The default is the column
        labels of a ``DataFrame``, else ``0, 1, ..., N - 1``.

    Returns
    -------
    G : networkx.Graph
        A graph with a node for every variable.  The filtered correlations
        are the ``"weight"`` of its edges and can be negative.  All pairs of
        nodes have an edge, except those whose filtered correlation is exactly
        0; when no part is left, the graph has no edges.  ``G.graph["lambda_plus"]`` is the bound, and
        ``G.graph["eigenvalues"]`` lists the eigenvalues above it, largest
        first (the first is the removed one with ``remove_global_mode=True``).

    Raises
    ------
    TypeError
        If *C* is a graph.
    ValueError
        If *C* is not a correlation matrix, *n_observations* is not a finite
        number greater than 0, or *nodelist* does not match *C*.

    Warns
    -----
    UserWarning
        If ``n_observations`` is not larger than *N*, as [1]_ requires, or if
        the removed mode does not look global: variables move against each
        other in it, or it rests on less than 60% of them (see Notes).

    See Also
    --------
    partial_correlation_filter : Remove indirect correlations instead of noise.
    to_graph : Read a matrix as an adjacency matrix, without filtering.
    planar_maximally_filtered_graph : A sparsifier made for correlations.

    Notes
    -----
    **No significance for single edges.**  The bound separates eigenvalues.
    A filtered correlation is not an estimate with a known error, so its size
    says nothing about its significance, and the p-values of the count-based
    filters do not apply to correlations.  The filtered matrix is in general
    not a correlation matrix either: its diagonal, which is dropped, is not 1.

    **When it helps.**  A single cutoff on raw correlations favors the
    variables that follow the common factor most closely.  In twelve
    simulations of four groups of ten series (loading 0.7 on the group
    signal, 0.2 to 1.5 on a common factor, unit noise, *T* = 400), 74% of the
    100 largest raw correlations were within a group and 100% of the 100
    largest filtered ones.
    Spanning trees and planar graphs compare correlations locally: on the
    same data they were as good on the raw matrix.

    **A group instead of a global mode.**  Without a common factor, the
    largest mode is a group, and removing it removes the group.  The function
    warns if the mode rests on a small share of the variables,
    :math:`1 / (N \sum_i v_i^4)` for its eigenvector *v*: 1 if all take part
    equally, 1/2 if half of them do and the others do not.  In 3,200
    simulations with a common factor (6 to 100 series, loadings of 0.2 to 1.5
    or closer together) no share was below 0.6.  With two separate groups of
    different strength, 83% to 95% were.  Groups of equal strength can share
    the largest mode and are often missed.

    **Weak groups under a strong global mode** are lost.  A global mode with
    eigenvalue :math:`\lambda_m` leaves only :math:`1 - \lambda_m / N` of
    the variance to the noise, so the noise ends below :math:`\lambda_+`.
    [1]_ makes no correction for this, and neither does this function.  With
    300 observations of three groups of ten series, loadings of 1 on the
    common factor and 0.4 on the group, no edge was left in any of ten
    simulations, although the groups were visible in the raw matrix (92% of
    its spanning-tree edges were within a group).

    **Finite size.**  The largest eigenvalue of pure noise scatters around
    :math:`\lambda_+`.  In 1000 simulations for each of several sizes, *N*
    from 10 to 200 with *T* from *N* / 2 to 5 *N*, it was above the bound in
    3% to 9% of the matrices, and never more than one eigenvalue was.  Such a
    mode leaves a graph of weak edges with ``remove_global_mode=False`` and
    no edges with ``True``.

    **Independent observations.**  The bound assumes that successive
    observations are independent.  In 400 simulations of 100 unrelated series
    with 1000 observations each, an eigenvalue was above it in 9% of the
    matrices without autocorrelation, 47% with a lag-one autocorrelation of
    0.2, 99% with 0.3, and all with 0.5 (5.8 eigenvalues on average) and 0.9
    (19.5).  Filter prewhitened series, or changes instead of levels.  For a
    lag-one autocorrelation :math:`\phi`, the effective number
    :math:`T (1 - \phi^2) / (1 + \phi^2)` helps but does not repair this:
    with it the rates were 12% at 0.2, 24% at 0.3, 50% at 0.5 and 93% at 0.9.

    References
    ----------
    .. [1] MacMahon, M., & Garlaschelli, D. (2015). Community detection for
       correlation matrices. *Physical Review X*, 5, 021006.

    Examples
    --------
    Three groups of ten series each share a signal, and all follow a common
    factor to different degrees.  Of the 100 largest raw correlations, 16 join
    different groups; none of the 100 largest filtered ones does:

    >>> import numpy as np
    >>> import nx_backbone as nb
    >>> rng = np.random.default_rng(1)
    >>> common, signal = rng.normal(size=400), rng.normal(size=(3, 400))
    >>> loading = rng.uniform(0.2, 1.5, size=(30, 1))
    >>> X = loading * common + 0.7 * np.repeat(signal, 10, axis=0)
    >>> C = np.corrcoef(X + rng.normal(size=(30, 400))).round(6)
    >>> raw = nb.to_graph(C - np.eye(30))
    >>> filtered = nb.correlation_filter(C, n_observations=400)
    >>> for G in (raw, filtered):
    ...     H = nb.global_sparsification(G, s=100 / G.number_of_edges())
    ...     backbone = nb.boolean_filter(H, "global_sparsification_keep")
    ...     within = sum(u // 10 == v // 10 for u, v in backbone.edges)
    ...     print(G.number_of_edges(), backbone.number_of_edges(), within)
    435 100 84
    435 100 100
    """
    if isinstance(C, nx.Graph):
        raise TypeError("Expected a correlation matrix, got a graph.")
    if _is_dataframe(C):
        if not C.columns.equals(C.index):
            raise ValueError(
                "The rows and columns of a correlation DataFrame must have the "
                "same labels; compute it with df.corr()."
            )
        if nodelist is None:
            nodelist = C.columns.tolist()
    A = _check_correlation(C)
    n = len(A)
    try:
        ok = not isinstance(n_observations, bool) and 0 < n_observations < math.inf
    except TypeError:
        ok = False
    if not ok:
        raise ValueError(
            f"n_observations must be a finite number > 0, got {n_observations!r}."
        )
    if nodelist is not None:
        nodelist = _check_nodelist(nodelist, n)
    if n >= n_observations:
        warnings.warn(
            f"correlation_filter: {n_observations:g} observations of {n} "
            "variables; the method asks for more observations than variables.",
            UserWarning,
            stacklevel=2,
        )

    _, filtered, top_part, bound, above, top = _correlation_parts(A, n_observations)
    if not remove_global_mode:
        filtered = filtered + top_part
    elif top is not None:
        minority = int(min((top > 0).sum(), (top < 0).sum()))
        problem = None
        if minority:
            problem = f"{minority} of {n} variables move against the others in it"
        elif (share := 1.0 / float((top**4).sum()) / n) < _GLOBAL_SHARE:
            problem = f"it rests on about {share:.0%} of the {n} variables"
        if problem:
            warnings.warn(
                "correlation_filter: the largest mode is removed as the global "
                f"mode, but {problem}, so it may be a group. Pass "
                "remove_global_mode=False to keep it.",
                UserWarning,
                stacklevel=2,
            )
    # Exactly symmetric; the diagonal carries no information on pairs.
    filtered = (filtered + filtered.T) / 2.0
    filtered[range(n), range(n)] = 0.0
    G = _from_adjacency(filtered, nodelist, False, "weight")
    G.graph["lambda_plus"] = float(bound)
    G.graph["eigenvalues"] = above[::-1].tolist()
    return G


def _shrinkage_ridge(A, n_observations):
    """Ridge penalty equivalent to the shrinkage of Chen et al. (2010), eq. (23).

    Their estimate ``(1 - rho) S + rho F`` has the target *F* = I for a
    correlation matrix, so it is proportional to ``S + rho / (1 - rho) I``.
    Infinite if ``rho`` is 1: nothing is left of the correlations.
    """
    n = len(A)
    squares = float((A * A).sum())  # Tr(S^2); Tr(S) = n
    top = (1 - 2 / n) * squares + n * n
    bottom = (n_observations + 1 - 2 / n) * (squares - n)
    return top / (bottom - top) if bottom > top else math.inf


def _finite(x, zero):
    """Whether *x* is a finite number > 0, or >= 0 with *zero*."""
    try:
        return not isinstance(x, bool) and (0 < x or (zero and x == 0)) and x < math.inf
    except TypeError:
        return False


def partial_correlation_filter(
    C: npt.ArrayLike | pd.DataFrame,
    n_observations: float | None = None,
    ridge: float | None = None,
    nodelist: Sequence[Hashable] | None = None,
) -> nx.Graph:
    r"""Turn a correlation matrix into a graph of partial correlations.

    If A drives B and B drives C, then A and C are correlated although nothing
    links them directly.  The *partial* correlation of two variables is what
    is left of their correlation once all the other variables are held fixed;
    for A and C it is zero.  With a ridge penalty :math:`\lambda` on the
    correlation matrix *C*, it is

    .. math::

        \rho_{ij} = \frac{-Q_{ij}}{\sqrt{Q_{ii} Q_{jj}}}, \qquad
        Q = (C + \lambda I)^{-1} .

    ``ridge=0`` gives the ordinary partial correlations, which need many more
    observations than variables.  The penalty shrinks the correlations toward
    zero before the matrix is inverted, which makes the inverse exist, and
    less noisy, when observations are few.

    **The graph is dense**: this step removes indirect effects, not edges.
    Follow it with a sparsifier that accepts negative weights, such as
    :func:`~nx_backbone.global_threshold_filter` or
    :func:`~nx_backbone.global_sparsification`.

    Parameters
    ----------
    C : array-like or DataFrame
        The correlation matrix: square, symmetric, finite, with a unit
        diagonal, for example from ``numpy.corrcoef(X)`` (one row per
        variable) or ``df.corr()`` (one column per variable).
    n_observations : float, optional
        Number of observations *T* the correlations were computed from.  The
        penalty is then chosen from it and *C* (see Notes).  Use a smaller,
        effective number if the observations are not independent.
    ridge : float, optional
        The penalty :math:`\lambda \ge 0`, instead of *n_observations*.
        Exactly one of the two is needed: the matrix alone does not tell how
        noisy it is.
    nodelist : sequence or None, optional (default=None)
        Node labels for the rows and columns.  The default is the column
        labels of a ``DataFrame``, else ``0, 1, ..., N - 1``.

    Returns
    -------
    G : networkx.Graph
        A graph with a node for every variable.  The partial correlations are
        the ``"weight"`` of its edges, in [-1, 1].  Pairs whose partial
        correlation is exactly 0 have no edge.  ``G.graph["ridge"]`` is the
        penalty used.  It is infinite, and the graph has no edges, if the
        correlations are no larger than noise would make them.

    Raises
    ------
    TypeError
        If *C* is a graph, or if not exactly one of *n_observations* and
        *ridge* is given.
    ValueError
        If *C* is not a correlation matrix; if *n_observations* is not a
        finite number greater than 0, or *ridge* not one of at least 0; if
        *C* plus the penalty is not positive definite; or if *nodelist* does
        not match *C*.

    See Also
    --------
    correlation_filter : Remove noise and a common factor instead.
    to_graph : Read a matrix as an adjacency matrix, without filtering.

    Notes
    -----
    **A matrix, not a graph.**  Every partial correlation depends on all the
    entries of *C*, so every pair needs a value.  A pair without an edge in a
    graph has an unknown correlation, not a correlation of zero, so graphs
    raise.  Do not threshold the correlations first.  Counts, distances and
    other similarities are not correlations, and nothing here applies to them.

    **The penalty.**  With *n_observations*, it is the oracle approximating
    shrinkage of Chen et al. [1]_ (their eq. 23): the estimate
    :math:`(1 - \rho) C + \rho I` has the same partial correlations as
    :math:`\lambda = \rho / (1 - \rho)`.  They derive :math:`\rho` for the
    covariance matrix of independent Gaussian observations, to minimize the
    mean squared error of that matrix; it is applied here to the correlation
    matrix, and it is not optimal for finding edges.  For variables that are
    not related at all, it left no edges in 47% to 86% of simulated matrices
    (*N* from 10 to 200, *T* from *N* / 2 to 100 *N*), and a dense graph of
    weak edges in the rest.

    **When it helps.**  Simulated Gaussian data of *N* = 30 variables, where
    45 random pairs have a nonzero partial correlation: share of true pairs
    among the 45 strongest, averaged over 20 simulations.

    =====  ============  =============  ==============  ============
    *T*    Correlations  ``ridge=0.1``  With *T* given  Best penalty
    =====  ============  =============  ==============  ============
    15     0.36          0.20           0.33            0.38
    30     0.47          0.28           0.45            0.51
    90     0.63          0.64           0.72            0.77
    300    0.69          0.94           0.94            0.96
    3,000  0.71          1.00           1.00            1.00
    =====  ============  =============  ==============  ============

    Chains, trees, small-world and denser networks, and *N* = 100, gave the
    same picture: a gain from about three observations per variable on, and
    little or none with one or fewer.  For networks with hubs, partial
    correlations did worse than plain ones when observations were few (0.33
    against 0.44 at *T* = 30).

    The gain needs strong indirect correlations.  In a second simulation of
    the same size, the plain correlations of networks with weak ones already
    ranked 0.89 of the pairs correctly at *T* = 300, and the partial
    correlations 0.86; at *T* = 3,000 it was 0.98 and 1.00.

    The gain is for a cutoff on the weights, which would otherwise keep the
    indirect pairs around strong links.  A maximum spanning tree drops the
    weakest link of every cycle, and with it most indirect pairs.  If the
    variables share no common factor, that is enough: over the same six
    kinds of networks, the spanning tree of the partial correlations
    had at most 0.03 more true links than that of the plain ones, and up to
    0.19 fewer with few observations.

    A factor common to all variables changes this: it adds to every plain
    correlation, more for some variables than for others, and misleads the
    spanning tree too.  Share of the links of a spanning tree that could be
    true and were (*N* = 45, five kinds of networks, *T* = 300, 12
    simulations each; the factor's standard deviation in a variable is half to
    1.5 times its size, and that of everything else is 1):

    ==============  ============  ====================
    Size of factor  Correlations  Partial correlations
    ==============  ============  ====================
    0               1.00          0.98
    0.5             0.96          0.97
    1               0.81          0.96
    2               0.74          0.96
    ==============  ============  ====================

    With *T* = 60 the partial correlations did clearly better only for chains,
    and up to 0.15 worse for the other networks.

    **What a partial correlation is not.**  It is not a causal effect, and it
    has no direction.  A variable that is missing from the matrix is not held
    fixed.  Two causes of the same variable get a partial correlation even if
    they are independent.  The penalized values are shrunk and have no known
    null distribution, so their size is not a significance level.

    **Network deconvolution** [2]_ of a correlation matrix gives
    :math:`-m\, Q_{ij}` off the diagonal, with :math:`\lambda = m - 1` and
    *m* its scaling constant: the same quantity without the division by
    :math:`\sqrt{Q_{ii} Q_{jj}}`.

    References
    ----------
    .. [1] Chen, Y., Wiesel, A., Eldar, Y. C., & Hero, A. O. (2010). Shrinkage
       algorithms for MMSE covariance estimation. *IEEE Transactions on Signal
       Processing*, 58(10), 5016-5029.
    .. [2] Feizi, S., Marbach, D., Médard, M., & Kellis, M. (2013). Network
       deconvolution as a general method to distinguish direct dependencies in
       networks. *Nature Biotechnology*, 31(8), 726-733.

    Examples
    --------
    A chain of three variables.  The ends are correlated only through the
    middle:

    >>> import numpy as np
    >>> import nx_backbone as nb
    >>> C = [[1, 0.8, 0.64], [0.8, 1, 0.8], [0.64, 0.8, 1]]
    >>> G = nb.partial_correlation_filter(C, ridge=0, nodelist="abc")
    >>> for u, v, w in G.edges(data="weight"):
    ...     print(u, v, abs(round(w, 3)))
    a b 0.625
    a c 0.0
    b c 0.625

    A chain of 30 variables, estimated from 200 observations.  Of the 29
    strongest correlations, 15 join neighbors in the chain; of the 29
    strongest partial correlations, all 29 do:

    >>> rng = np.random.default_rng(1)
    >>> X = rng.normal(size=(30, 200))
    >>> for i in range(1, 30):
    ...     X[i] += rng.uniform(0.6, 1.4) * X[i - 1]
    >>> C = np.corrcoef(X).round(6)
    >>> raw = nb.to_graph(C - np.eye(30))
    >>> partial = nb.partial_correlation_filter(C, n_observations=200)
    >>> print(round(partial.graph["ridge"], 3))
    0.017
    >>> for G in (raw, partial):
    ...     H = nb.global_sparsification(G, s=29 / G.number_of_edges())
    ...     backbone = nb.boolean_filter(H, "global_sparsification_keep")
    ...     print(backbone.number_of_edges(), sum(v - u == 1 for u, v in backbone.edges))
    29 15
    29 29
    """
    if isinstance(C, nx.Graph):
        raise TypeError(
            "Expected a correlation matrix, got a graph. A pair without an edge "
            "has an unknown correlation, not a correlation of 0."
        )
    if (n_observations is None) == (ridge is None):
        raise TypeError("Pass exactly one of n_observations and ridge.")
    if n_observations is not None and not _finite(n_observations, zero=False):
        raise ValueError(
            f"n_observations must be a finite number > 0, got {n_observations!r}."
        )
    if ridge is not None and not _finite(ridge, zero=True):
        raise ValueError(f"ridge must be a finite number >= 0, got {ridge!r}.")
    if _is_dataframe(C):
        if not C.columns.equals(C.index):
            raise ValueError(
                "The rows and columns of a correlation DataFrame must have the "
                "same labels; compute it with df.corr()."
            )
        if nodelist is None:
            nodelist = C.columns.tolist()
    import numpy as np

    A = _check_correlation(C)
    n = len(A)
    if nodelist is not None:
        nodelist = _check_nodelist(nodelist, n)
    if ridge is None:
        ridge = _shrinkage_ridge(A, n_observations) if n > 1 else 0.0
    partial = np.zeros((n, n))
    if n > 1 and ridge < math.inf:
        values, vectors = np.linalg.eigh(A)
        values += ridge
        if values[0] <= 1e-10 * values[-1]:
            raise ValueError(
                f"The correlation matrix plus ridge={ridge:g} is not positive "
                f"definite (smallest eigenvalue {values[0]:.3g}), so it has no "
                "usable inverse. This happens with fewer observations than "
                "variables, with a variable that is a combination of others, "
                "and with correlations computed from different observations for "
                "different pairs. Pass a larger ridge."
            )
        Q = (vectors / values) @ vectors.T
        scale = np.sqrt(np.diagonal(Q))
        partial = -Q / np.outer(scale, scale)
        # Exactly symmetric and in range despite rounding.
        partial = np.clip((partial + partial.T) / 2.0, -1.0, 1.0)
        np.fill_diagonal(partial, 0.0)
    G = _from_adjacency(partial, nodelist, False, "weight")
    G.graph["ridge"] = float(ridge)
    return G


_COMPLEXITY = {
    "to_graph": {
        "time": "O(n + m)",
        "space": "O(n + m)",
        "notes": "Sparse input; a dense n x n array is O(n^2).",
    },
    "correlation_filter": {
        "time": "O(n^3)",
        "space": "O(n^2)",
        "notes": "Eigendecomposition; the graph has n(n - 1)/2 edges.",
    },
    "partial_correlation_filter": {
        "time": "O(n^3)",
        "space": "O(n^2)",
        "notes": "Eigendecomposition; the graph has up to n(n - 1)/2 edges.",
    },
}

append_complexity_docstrings(globals(), _COMPLEXITY)
