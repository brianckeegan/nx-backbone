Unweighted Sparsification
=========================

Each function returns the network with a flag, ``sparsify_keep``, and a score on every
edge. Keep the flagged edges with ``boolean_filter(H, "sparsify_keep")``.
:doc:`../user_guide/complexity` compares the running times.

.. automodule:: nx_backbone.unweighted
   :no-members:

.. currentmodule:: nx_backbone

.. autofunction:: sparsify

.. autofunction:: lspar

.. autofunction:: local_degree

.. minigallery::
   nx_backbone.sparsify
   nx_backbone.lspar
   nx_backbone.local_degree
   :add-heading: Gallery Examples

.. rubric:: Method gallery

.. include:: ../_gallery/unweighted.inc
