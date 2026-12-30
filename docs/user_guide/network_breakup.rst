Benchmark: How Networks Fall Apart
==================================

Make a backbone stricter, and it loses edges. For a while the network holds together. Then parts of it
break off, and in the end only fragments are left. If you want to compute distances, find clusters or
follow a disease through the network, you need to know when that happens.

This page makes the methods of the :doc:`benchmark <network_benchmark>` stricter step by step, on the same
:doc:`fifteen networks <datasets>`. It follows the *largest component*: the largest set of
nodes that are all joined by paths. Where a network has two kinds of nodes, such as senators and
committees, only :ref:`one kind <dataset-sides>` is counted.

A method that holds a network together longer is not a better method. It is the better choice if you
need the network in one piece.

Main results
------------

- **Shortest paths hold a network together the longest, and then it breaks at once.**
  :func:`~nx_backbone.high_salience_skeleton` needs 12% of the edges, in the median network,
  to keep 90% of the largest component. At 8%, half of it is gone. It keeps the routes that many nodes
  share, so each edge that goes takes many connections with it.
  :func:`~nx_backbone.lans_filter` is next with 21%, but it does worse on networks in
  many pieces: 45% in ``drug_classes`` and 96% in ``social_networks_journal``, where shortest
  paths need 12% and 21%.
- **Many methods break a network sooner than chance does.** Edges in random order need 28%
  for the same, the disparity filter 49%, the largest weights 63%, and shared neighbors 87%
  or more. Random edges fall everywhere, but these methods prefer some parts of the network.
  That is a fault only if you need the network in one piece.
- **Networks break in two ways.** With the largest weights, a network *shrinks* and loses single nodes: at 10% of
  the edges, 58% of the nodes in the median network have no edge, and 8% are in smaller
  pieces. With shortest paths it can *split*: in ``cs_faculty_hiring``, 68% are in smaller
  pieces and 12% have no edge.
- **The same level is not equally strict.** At 0.05,
  :func:`~nx_backbone.disparity_filter` leaves 12% of the largest component in the median
  network, and :func:`~nx_backbone.noise_corrected_filter` 100%. At 0.0001 they leave 0% and
  6%.
- **One method stops getting stricter.** Below 0.001, :func:`~nx_backbone.lans_filter` keeps
  the same edges at every level. It gives the strongest edge of every node a p-value of 0, so these edges
  always pass.

By the number of edges
----------------------

Each method puts all edges in order, from best to worst. The figure keeps the best 50%, the best 20%, and
so on, and shows how large the largest component still is. Between edges with the same score, the one with
the larger weight comes first. All methods are compared at the same size.

.. page-figure:: network_breakup/edges

The dotted line is a limit that no method can escape. To join *n* nodes you need at least *n* - 1 edges,
the size of a spanning tree, so with fewer edges every method has to lose nodes. Where a network has more
than one component, as ``social_networks_journal`` and ``drug_classes`` do, the largest one alone needs
fewer. The spanning tree and the metric backbone always keep a component whole.

Where the nodes go
------------------

A node can leave the largest component in two ways: together with others, as part of a smaller piece, or
alone, when it loses its last edge. The difference matters. In the first case the network has split into
regions that you can still study one by one. In the second case the nodes are gone.

.. page-figure:: network_breakup/parts

``social_networks_journal`` and ``drug_classes`` are in many pieces from the start.

By the setting
--------------

In practice you choose a significance level or a cutoff, not a number of edges. Here are the same
backbones against that setting, stricter to the right.

.. page-figure:: network_breakup/settings

The levels are not corrected for the number of tests. The gray lines are single networks, and they show
how much networks differ. So do not take a level from this page. If your backbone has to stay in one piece,
try a few levels on your own network first; the code at the end of the page does that.

How many edges it takes
-----------------------

.. page-figure:: network_breakup/needed

The table has three medians over the networks that each method takes. The first two say how many edges a
method needs to keep 90% and 50% of the largest component, so low numbers mean that the network holds
together well. The last column is the area under the curves above, on a linear axis: 1 would mean that the
largest component never shrinks.

.. list-table::
   :header-rows: 1
   :widths: 40 16 16 16

   * - Method
     - Edges for 90%
     - Edges for 50%
     - Area
   * - ``disparity_filter``
     - 49%
     - 16%
     - 0.82
   * - ``lans_filter``
     - 21%
     - 11%
     - 0.89
   * - ``noise_corrected_filter``
     - 32%
     - 13%
     - 0.83
   * - ``marginal_likelihood_filter``
     - 32%
     - 13%
     - 0.83
   * - ``global_threshold_filter``
     - 63%
     - 22%
     - 0.78
   * - ``high_salience_skeleton``
     - 12%
     - 8%
     - 0.93
   * - ``jaccard_backbone``
     - 87%
     - 46%
     - 0.56
   * - ``adamic_adar_index``
     - 87%
     - 41%
     - 0.58
   * - ``neighborhood_overlap``
     - 90%
     - 41%
     - 0.58
   * - ``sdsm``
     - 25%
     - 6%
     - 0.91
   * - ``fixedrow``
     - 25%
     - 8%
     - 0.90
   * - ``fixedcol``
     - 50%
     - 14%
     - 0.83
   * - ``statistically_validated_hypergraph``
     - 50%
     - 19%
     - 0.75
   * - random order
     - 28%
     - 9%
     - 0.87

The area follows the robustness measure of `Schneider et al. (2011)
<https://doi.org/10.1073/pnas.1009440108>`__, who remove nodes instead of edges. The methods
for bipartite networks and hypergraphs run on six and two networks, so do not compare their
medians with those of the others.

Run it yourself
---------------

From a checkout of the source repository, this repeats everything in about a minute::

    PYTHONPATH=. python scripts/run_network_breakup.py

The results are in the ``breakup_*.csv`` files in `docs/_data
<https://github.com/brianckeegan/nx-backbone/tree/main/docs/_data>`_. For your own network::

    import networkx as nx
    import nx_backbone as nb

    G = nb.load_dataset("us_airports")
    scored = nb.disparity_filter(G)
    full = len(max(nx.connected_components(G), key=len))
    for alpha in (0.5, 0.2, 0.1, 0.05, 0.01):
        H = nb.threshold_filter(scored, "disparity_pvalue", alpha)
        left = max(map(len, nx.connected_components(H)), default=0)
        print(alpha, H.number_of_edges(), round(left / full, 2))

.. code-block:: none

    0.5 2348 0.81
    0.2 1223 0.64
    0.1 781 0.53
    0.05 493 0.44
    0.01 177 0.25

Each row has the cutoff, the number of edges kept, and the share of the airports that are
still in the largest component. At 0.05, 493 of the 4,140 edges are left, and they still join
44% of the airports. Nothing breaks at once here: each stricter cutoff costs some airports.
