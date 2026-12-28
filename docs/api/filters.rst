Filters
=======

These functions cut a scored network, the second step after scoring.
:ref:`score-attributes` says which filter goes with which score, and
:doc:`../auto_examples/start_here/plot_hairball_to_backbone` shows how to choose the
threshold and the multiple-testing correction (``mtc``).

.. automodule:: nx_backbone.filters
   :no-members:

.. currentmodule:: nx_backbone

.. autofunction:: multigraph_to_weighted

.. autofunction:: threshold_filter

.. autofunction:: select_threshold

.. autofunction:: fraction_filter

.. autofunction:: boolean_filter

.. autofunction:: consensus_backbone

.. autofunction:: adjust_pvalues

.. autofunction:: transform_weights
