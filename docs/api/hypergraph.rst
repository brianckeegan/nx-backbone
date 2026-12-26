Hypergraph Methods
==================

Methods that operate directly on hypergraphs (collections of arbitrary-size
hyperedges) rather than on dyadic graphs. Inputs are plain iterables of
hyperedges (each hyperedge an iterable of node labels); the backbone is returned
as a list of :class:`frozenset` hyperedges inside a
:class:`~nx_backbone.HypergraphBackbone` result.

The :func:`~nx_backbone.mdl_hypergraph_backbone` method implements the
parameter-free, information-theoretic (minimum description length) backbone of
Kirkley, Felippe, Malizia & Battiston (2026), which prunes nested and redundant
hyperedges and naturally extends to weighted hypergraphs.
:func:`~nx_backbone.local_mdl_hypergraph_backbone` is its local variant
(Appendix E of the paper), which backbones each node's neighborhood separately.

For a narrative walk-through with figures, see
:doc:`/auto_examples/hypergraphs/plot_hypergraph_backbones`; for short code
recipes, see :doc:`/tutorials/hypergraph_backbone`.

.. automodule:: nx_backbone.hypergraph
   :no-members:

.. currentmodule:: nx_backbone

.. autofunction:: mdl_hypergraph_backbone

.. autofunction:: local_mdl_hypergraph_backbone

.. autofunction:: hypergraph_compression_ratio

.. autofunction:: intersection_graph

.. autoclass:: HypergraphBackbone
   :no-members:

.. rubric:: Structural methods

Purely structural hypergraph backbones and utilities with no dyadic analog.
These return plain hyperedge collections rather than a
:class:`~nx_backbone.HypergraphBackbone`.

.. autofunction:: maximal_hyperedges

.. autofunction:: order_filter

.. autofunction:: s_components

.. rubric:: Spectral sparsification

A random sample of reweighted hyperedges that preserves cuts and energies in
expectation (Lee, 2023), the hypergraph version of
:func:`~nx_backbone.effective_resistance_sparsifier`. It returns a
:class:`~nx_backbone.HypergraphSparsifier`.

.. autofunction:: hypergraph_resistance_sparsifier

.. autoclass:: HypergraphSparsifier
   :no-members:

.. rubric:: Statistical methods

Hypothesis-testing hypergraph backbones that validate hyperedges/groups
recurring more than expected under a null model (Musciotto, Battiston &
Mantegna, 2021).  These require ``scipy`` and return a
:class:`~nx_backbone.ValidatedHypergraph`.  The short names ``svh`` and ``svc``
are aliases for the two functions.

.. autofunction:: statistically_validated_hypergraph

.. autofunction:: statistically_validated_cores

.. autoclass:: ValidatedHypergraph
   :no-members:

.. rubric:: Method gallery

.. include:: ../_gallery/hypergraph.inc

.. rubric:: Interoperability and ingestion

Convert between the hyperedge-list representation and a NetworkX incidence
bipartite graph (enabling the bipartite projection backbones), the HIF
interchange format, and the ``xgi`` / ``HyperNetX`` / ``HypergraphX`` / HAT
hypergraph classes.  The third-party libraries are optional and imported lazily.

.. automodule:: nx_backbone.hypergraph_io
   :no-members:

.. currentmodule:: nx_backbone

.. autofunction:: hypergraph_to_bipartite

.. autofunction:: read_hif

.. autofunction:: write_hif

.. autofunction:: from_xgi

.. autofunction:: to_xgi

.. autofunction:: from_hypernetx

.. autofunction:: to_hypernetx

.. autofunction:: from_hypergraphx

.. autofunction:: to_hypergraphx

.. autofunction:: from_hat

.. autofunction:: to_hat
