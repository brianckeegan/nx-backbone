Proximity-Based Edge Scoring
============================

If two people have ten friends in common, they probably belong to the same circle. If they have
none, the friendship is either a bridge between two circles or an accident. You can tell the two cases
apart without knowing how close the two are, by looking only at the edges around them. This is what the
proximity methods do. A high score means that an edge lies inside a group. A low score means a bridge, or an
accidental edge.

The scores are not p-values. And because bridges get low scores, keeping the high scores **removes bridges**.
The backbone can fall into pieces, so do not study paths or diffusion on it.

.. seealso::

   :ref:`sphx_glr_auto_examples_structural_proximity_plot_structural_proximity_tutorial.py`,
   a narrative tutorial with figures comparing what Jaccard, Adamic-Adar and
   resource allocation reward, and how ``fraction_filter`` treats ties.

Start with Jaccard
------------------

The Jaccard score is the share of the two nodes' neighbors that they have in common. In *Les Misérables*, the
students Enjolras and Combeferre have 15 and 11 neighbors, 16 different ones together, and share 10 of them. Their edge
gets 10/16, or 0.63. Jean Valjean and Bishop Myriel have 36 and 10 neighbors but share only 2, so
their edge gets 2/44, or 0.05. It joins two parts of the story.

Start with this score. It is fast, easy to explain, and does not favor hubs. No score has a natural cutoff, so keep
a share of the edges, with ``ascending=False`` because high is good::

    import networkx as nx
    import nx_backbone as nb

    G = nx.les_miserables_graph()

    H = nb.jaccard_backbone(G)
    backbone = nb.fraction_filter(H, "jaccard", 0.3, ascending=False)
    print(f"Backbone: {backbone.number_of_edges()} edges")
    print(f"Edge fraction: {nb.edge_fraction(G, backbone):.1%}")

.. code-block:: none

    Backbone: 76 edges
    Edge fraction: 29.9%

How the method decides, on a small example:

.. method-steps:: neighbors

.. page-figure:: gallery:proximity/jaccard_backbone

When another score is better
----------------------------

**A shared hub should count for less.** That two people both know the mayor says little, because everyone knows the
mayor. :func:`~nx_backbone.resource_allocation_index` therefore divides each common neighbor by its degree, and
:func:`~nx_backbone.adamic_adar_index` by the logarithm of it. Both are sums, so they grow with the degrees of the two
ends::

    H = nb.resource_allocation_index(G)
    H = nb.adamic_adar_index(G)

**The weights show the groups.** The scores above count neighbors and ignore weights. In many networks, edges inside a
group are not only more common but also stronger. Then pass ``weight=`` to
:func:`~nx_backbone.cosine_backbone` or :func:`~nx_backbone.dice_backbone` (the idea is from
Opsahl & Panzarasa, 2009). Two nodes are now similar if they have the same *strong* neighbors::

    H = nb.cosine_backbone(G, weight="weight")
    backbone = nb.fraction_filter(H, "cosine", 0.3, ascending=False)

With and without weights, the two backbones of *Les Misérables* have 59 of 76 edges in common.
In simulations of dense groups the weights helped a lot when they were larger inside groups,
and hurt when they said nothing about the groups. So use them only if you know what they
mean.

**Few triangles.** In a sparse network many linked nodes share no neighbor at all. All their edges get 0, and the score
cannot tell them apart. :func:`~nx_backbone.ricci_curvature_backbone` (Ollivier, 2009; Ni et al., 2019) looks one step
further, at whether the neighbors of the one are linked to the neighbors of the other. It imagines that you move one node's
neighbors until they lie where the other's are, and measures how far they have to go. Inside a group the way is short. Across
a bridge it is long, and the score is often negative. It takes up to a few milliseconds per edge, much more than the scores
above, and gains little where triangles are plentiful::

    H = nb.ricci_curvature_backbone(G)
    bridges = nb.threshold_filter(H, "ricci_curvature", 0, mode="below")

**Edges that may be errors.** Suppose someone made mistakes when they recorded the network. An edge between two nodes from
groups that otherwise have nothing to do with each other is a likely one. :func:`~nx_backbone.link_reliability` divides the
nodes into groups in many ways and averages the probability that these models give each edge.
It also works where linked nodes share no neighbors, as in a two-mode network, and is the
slowest score here. For edges between nearby places, as on a map, Jaccard did better.
Look at the lowest scores before you delete them: the only bridge between two groups
also gets a low one::

    H = nb.link_reliability(G, seed=42)

    # Drop the least reliable tenth of the edges
    backbone = nb.fraction_filter(H, "link_reliability", 0.9, ascending=False)

**A share of every node's edges.** One cutoff for the whole network can leave whole
regions without edges. :func:`~nx_backbone.lspar` keeps each node's most similar
neighbors instead; see :doc:`unweighted_sparsification`.

The other scores
----------------

The remaining scores also count common neighbors, and differ from Jaccard mostly in how they correct for degree. Use them if
your field does, or to compare with published results.

- Without weights, :func:`~nx_backbone.dice_backbone` ranks edges exactly as Jaccard does.
- :func:`~nx_backbone.cosine_backbone` divides by the geometric mean of the two degrees;
  :func:`~nx_backbone.hub_promoted_index` by the smaller degree, which favors the edges
  of hubs; :func:`~nx_backbone.hub_depressed_index` by the larger one, which does the
  opposite; :func:`~nx_backbone.lhn_local_index` by their product, which favors small
  degrees even more.
- :func:`~nx_backbone.neighborhood_overlap` is the number of common neighbors, without a
  correction.
- :func:`~nx_backbone.local_path_index` adds paths of three steps to the common
  neighbors.
- :func:`~nx_backbone.preferential_attachment_score` is the product of the degrees. It
  ignores common neighbors, so it is a baseline and not a measure of similarity.
- :func:`~nx_backbone.graph_distance_proximity` is 1 for every linked pair, so it is
  only useful with ``all_pairs=True``, which also scores pairs without an edge.

What does a score reward?
-------------------------

Plot it against the product of the two degrees. Every score below keeps the same number
of edges, but not the same edges:

.. page-figure:: proximity_scoring/score-vs-degree
