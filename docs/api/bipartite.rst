Bipartite Methods
=================

The tests (:func:`~nx_backbone.sdsm` to :func:`~nx_backbone.fixedcol`) link the agents
and give every pair a p-value, which you filter as a second step (:ref:`score-attributes`).
:func:`~nx_backbone.backbone_from_projection` does both steps in one call and keeps only
the significant pairs; it is on the page :doc:`wrappers`.

:func:`~nx_backbone.transitivity_filter` makes no projection. It tests the nodes on one
side and returns the bipartite graph itself. :func:`~nx_backbone.hierarchical_backbone`
returns directed edges between agents, from the general to the specific.

Every function accepts either a bipartite graph with its ``agent_nodes`` or an
agents x artifacts incidence matrix (NumPy array, SciPy sparse array or matrix,
or pandas ``DataFrame``) with optional ``agent_labels`` / ``artifact_labels``.
The incidence is kept sparse and agent pairs are scored in blocks of rows.

The simple, hyperbolic, ProbS and YCN weightings follow Coscia & Rossi (2019,
`doi:10.1145/3341161.3342862 <https://doi.org/10.1145/3341161.3342862>`_,
arXiv:1906.09081). The hyperbolic weight uses ``1/d(z)`` per shared artifact;
``hyper_projection(..., newman=True)`` (``method="newman"``) gives Newman's
(2001) ``1/(d(z) - 1)`` collaboration weight.

For a narrative walkthrough with figures (projection weights, the null models
side by side, the FDSM p-value floor, signed backbones, SDSM-EC, matching R
and sparse input), see
:doc:`/auto_examples/bipartite/plot_bipartite_projections`.

.. automodule:: nx_backbone.bipartite
   :no-members:

.. currentmodule:: nx_backbone

.. autofunction:: simple_projection

.. autofunction:: hyper_projection

.. autofunction:: probs_projection

.. autofunction:: ycn_projection

.. autofunction:: bipartite_projection

.. autofunction:: sdsm

.. autofunction:: fdsm

.. autofunction:: fixedfill

.. autofunction:: fixedrow

.. autofunction:: fixedcol

.. autofunction:: transitivity_filter

.. autofunction:: hierarchical_backbone

.. autofunction:: bicm

.. autofunction:: fastball

.. minigallery::
   nx_backbone.simple_projection
   nx_backbone.hyper_projection
   nx_backbone.probs_projection
   nx_backbone.ycn_projection
   nx_backbone.bipartite_projection
   nx_backbone.sdsm
   nx_backbone.fdsm
   nx_backbone.fixedfill
   nx_backbone.fixedrow
   nx_backbone.fixedcol
   nx_backbone.transitivity_filter
   nx_backbone.hierarchical_backbone
   :add-heading: Gallery Examples

.. rubric:: Method gallery

.. include:: ../_gallery/bipartite.inc
