Statistical Methods
===================

Each function returns the network with a score on every edge; filter it as a second step.
:ref:`score-attributes` names the score of each method and the filter that goes with it,
and :doc:`../user_guide/complexity` compares their running times.
For a worked case study of scoring, choosing alpha and a correction,
and reporting, start with :doc:`../auto_examples/start_here/plot_hairball_to_backbone`.
The tutorial :ref:`tutorial-statistical-nulls` compares the null models on one
network, with figures.

.. automodule:: nx_backbone.statistical
   :no-members:

.. currentmodule:: nx_backbone

.. autofunction:: disparity_filter

.. autofunction:: noise_corrected_filter

.. autofunction:: marginal_likelihood_filter

.. autofunction:: hypergeometric_filter

.. autofunction:: covariate_filter

.. autofunction:: ecm_filter

.. autofunction:: direction_filter

.. autofunction:: lans_filter

.. autofunction:: multiple_linkage_analysis

.. autofunction:: mdl_backbone

.. autofunction:: polya_filter

.. autofunction:: gloss_filter

.. minigallery::
   nx_backbone.disparity_filter
   nx_backbone.noise_corrected_filter
   nx_backbone.marginal_likelihood_filter
   nx_backbone.hypergeometric_filter
   nx_backbone.covariate_filter
   nx_backbone.ecm_filter
   nx_backbone.direction_filter
   nx_backbone.lans_filter
   nx_backbone.multiple_linkage_analysis
   nx_backbone.mdl_backbone
   nx_backbone.polya_filter
   nx_backbone.gloss_filter
   :add-heading: Gallery Examples

.. rubric:: Method gallery

.. include:: ../_gallery/statistical.inc

.. rubric:: Alias Names

``disparity``, ``mlf`` and ``lans`` are short names of the same functions:
:func:`~nx_backbone.disparity_filter`,
:func:`~nx_backbone.marginal_likelihood_filter` and
:func:`~nx_backbone.lans_filter`.
