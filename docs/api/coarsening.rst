Coarsening
==========

A backbone has all nodes and fewer edges. A coarse network has fewer nodes: each stands for a
group of nodes, and the weight between two groups is the sum of the weights between their
nodes. Use a backbone to see which edges matter, and a coarse network to see how groups
relate. The two also work together. A coarse network is often dense, so a method such as
:func:`~nx_backbone.hypergeometric_filter` can then show which of its edges are heavier than
chance.

.. automodule:: nx_backbone.coarsening
   :no-members:

.. currentmodule:: nx_backbone

.. autofunction:: bipartite_coarsening

.. autofunction:: coarsen_graph

.. autofunction:: coarsening_quality

.. autofunction:: reconstruction_coarsening
.. autofunction:: kron_reduction

.. autofunction:: matching_coarsening

.. autofunction:: spectral_coarsening

.. autofunction:: uncoarsen
