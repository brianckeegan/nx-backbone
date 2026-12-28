Convert
=======

Turn a NumPy or SciPy sparse adjacency matrix, or a pandas edge-list
``DataFrame``, into a NetworkX graph. The :doc:`functions for one call <wrappers>`
:func:`~nx_backbone.backbone`,
:func:`~nx_backbone.backbone_from_weighted` and
:func:`~nx_backbone.backbone_from_unweighted` accept these inputs
directly. Without a ``method``, :func:`~nx_backbone.backbone` reads a matrix as a
bipartite one, with a row per agent and a column per artifact. For a matrix of the edges
between nodes of one kind, name a method such as ``method="disparity"``. To go back to a ``DataFrame``, use
:func:`~networkx.convert_matrix.to_pandas_edgelist`.
A correlation matrix needs :func:`~nx_backbone.correlation_filter` instead,
which removes noise and the global mode before building the graph, or
:func:`~nx_backbone.partial_correlation_filter`, which removes indirect
correlations.
Bipartite incidence matrices are accepted by the
:doc:`bipartite functions <bipartite>` themselves.

.. automodule:: nx_backbone.convert
   :no-members:

.. currentmodule:: nx_backbone

.. autofunction:: to_graph

.. autofunction:: correlation_filter

.. autofunction:: partial_correlation_filter
