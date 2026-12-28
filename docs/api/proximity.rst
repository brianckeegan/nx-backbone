Proximity Methods
=================

Each function returns the network with a score on every edge. High scores are strong, so
filter with ``fraction_filter(H, name, 0.2, ascending=False)``.
:ref:`score-attributes` names the score of each method,
and :doc:`../user_guide/complexity` compares their running times.

.. automodule:: nx_backbone.proximity
   :no-members:

.. currentmodule:: nx_backbone

.. autofunction:: neighborhood_overlap

.. autofunction:: jaccard_backbone

.. autofunction:: dice_backbone

.. autofunction:: cosine_backbone

.. autofunction:: hub_promoted_index

.. autofunction:: hub_depressed_index

.. autofunction:: lhn_local_index

.. autofunction:: preferential_attachment_score

.. autofunction:: adamic_adar_index

.. autofunction:: resource_allocation_index

.. autofunction:: graph_distance_proximity

.. autofunction:: local_path_index

.. autofunction:: ricci_curvature_backbone

.. autofunction:: link_reliability

.. minigallery::
   nx_backbone.neighborhood_overlap
   nx_backbone.jaccard_backbone
   nx_backbone.dice_backbone
   nx_backbone.cosine_backbone
   nx_backbone.hub_promoted_index
   nx_backbone.hub_depressed_index
   nx_backbone.lhn_local_index
   nx_backbone.preferential_attachment_score
   nx_backbone.adamic_adar_index
   nx_backbone.resource_allocation_index
   nx_backbone.graph_distance_proximity
   nx_backbone.local_path_index
   nx_backbone.ricci_curvature_backbone
   nx_backbone.link_reliability
   :add-heading: Gallery Examples

.. rubric:: Method gallery

.. include:: ../_gallery/proximity.inc
