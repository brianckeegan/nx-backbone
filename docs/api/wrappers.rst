Backbones in One Call
=====================

These functions score the edges and filter them in one call. They also take data that are
not a graph yet: a matrix, or a table with one row per edge
(:doc:`../user_guide/your_data`). Pass the name of a method, a significance level and,
if you like, a correction for multiple tests::

    backbone = nb.backbone_from_weighted(G, "disparity", alpha=0.05)

The result is the backbone, without the edges that were dropped. To look at the scores
first, or to try several cutoffs, call the method itself and filter as a second step
(:doc:`../user_guide/workflow`).

.. list-table::
   :header-rows: 1
   :widths: 45 55

   * - Your data
     - Function
   * - Edges with weights
     - :func:`~nx_backbone.backbone_from_weighted`
   * - Edges without weights
     - :func:`~nx_backbone.backbone_from_unweighted`
   * - Two kinds of nodes
     - :func:`~nx_backbone.backbone_from_projection`
   * - Any of these
     - :func:`~nx_backbone.backbone`, which picks one of the three from the data and the
       method

.. currentmodule:: nx_backbone

.. autofunction:: backbone_from_weighted

.. autofunction:: backbone_from_unweighted

.. autofunction:: backbone_from_projection

.. autofunction:: backbone
