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

__all__ = ["to_graph", "correlation_filter"]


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
    if not directed:
        asymmetric = (A != A.T).nnz if sparse else not np.array_equal(A, A.T)
        if asymmetric:
            raise ValueError(
                "The adjacency matrix is not symmetric. Pass directed=True to "
                "read row i, column j as an edge from node i to node j."
            )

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
    data : graph, array-like, sparse array or DataFrame
        A NetworkX graph (returned unchanged, and the other arguments are
        ignored); a square adjacency matrix (NumPy array or array-like, or
        SciPy sparse array or matrix) whose nonzero entry ``A[i, j]`` is an
        edge of weight ``A[i, j]``; or a pandas edge-list ``DataFrame`` with
        one row per edge.
    nodelist : sequence or None, optional (default=None)
        Node labels for the rows and columns of an adjacency matrix (default
        ``0, 1, ..., n - 1``).  Isolated nodes are kept.
    directed : bool, optional (default=False)
        Build a :class:`~networkx.DiGraph`, with ``A[i, j]`` (or a row) the
        edge from ``i`` (``source``) to ``j`` (``target``).  If ``False`` a
        :class:`~networkx.Graph` is built and an adjacency matrix must be
        symmetric.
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
        If *data* is not a graph, an array, a sparse array or a ``DataFrame``.
    ValueError
        If an adjacency matrix is not square, not real-valued, or (with
        ``directed=False``) not symmetric; if *nodelist* does not match it;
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
    if _is_dataframe(data):
        return _from_edgelist(data, source, target, directed, weight)
    if (
        _is_sparse(data)
        or hasattr(data, "__array__")
        or isinstance(data, (list, tuple))
    ):
        return _from_adjacency(data, nodelist, directed, weight)
    raise TypeError(
        "Expected a NetworkX graph, a square adjacency matrix (NumPy array or "
        "SciPy sparse array) or a pandas edge-list DataFrame; got "
        f"{type(data).__name__}."
    )


# Rounding allowed in the symmetry, diagonal and range of a correlation matrix.
_CORRELATION_TOL = 1e-6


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
        nodes have an edge, except when no part is left, which gives a graph
        without edges.  ``G.graph["lambda_plus"]`` is the bound, and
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
        the removed mode is not global: its eigenvector should have entries
        of one sign.

    See Also
    --------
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
        if minority:
            warnings.warn(
                "correlation_filter: the largest mode is removed as the global "
                f"mode, but {minority} of {n} variables move against the others "
                "in it, so it may be a group. Pass remove_global_mode=False to "
                "keep it.",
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
}

append_complexity_docstrings(globals(), _COMPLEXITY)
