Benchmark: Methods Across Networks
==================================

What do different kinds of methods keep, and do they agree? This page runs 16 methods
from five classes on the :doc:`twelve networks <datasets>` that ship with the package. It
describes; it does not rank. Which method is right depends on what the backbone is for, and
:doc:`choosing_method` starts from there. :doc:`network_breakup` makes the methods
stricter step by step, and :doc:`network_drawings` shows the same networks as pictures.

What we found
-------------

- **Two pairs of methods are nearly the same choice.**
  :func:`~nx_backbone.noise_corrected_filter` and
  :func:`~nx_backbone.marginal_likelihood_filter` share 98% of their edges at equal size.
  :func:`~nx_backbone.fixedcol` puts the pairs in the same order as the number of shared
  neighbors, so at equal size it keeps what a plain cutoff keeps.
- **Shared neighbors pick other edges than the tests.** The scores from shared neighbors
  (:func:`~nx_backbone.jaccard_backbone` and the like) have at most 20% of their edges in
  common with the statistical tests, on average.
- **Shortest paths hold a network together.** With 10% of the edges,
  :func:`~nx_backbone.high_salience_skeleton` keeps 82% of the connections in the median
  network, the largest weights keep 19%, and shared neighbors about 5%.
- **Some methods never lose a node.** :func:`~nx_backbone.lans_filter`,
  :func:`~nx_backbone.metric_backbone` and
  :func:`~nx_backbone.maximum_spanning_tree_backbone` kept every node of every network.
  :func:`~nx_backbone.disparity_filter` at 0.05 kept 51% of them in the median network, and
  5% in ``network_science``.
- **A cutoff can fail on a network in many pieces.** Salience is a share of *all* nodes, so
  in ``network_science``, where the largest piece has 379 of the 1,461 linked scientists, no
  edge reaches the usual 0.5.
- **Speed rarely matters at this size.** The two methods that search shortest paths from
  every node are the slowest: on the power grid, :func:`~nx_backbone.high_salience_skeleton`
  took 6 seconds and :func:`~nx_backbone.metric_backbone` 5 seconds. Every other method took
  less than 4 seconds on every network.

How it was done
---------------

All methods choose among the same edges, those of one undirected weighted graph per
network. In a directed network, the weights of the two directions are added up. A bipartite
network is projected, so that two nodes are linked by the number of neighbors they share. In a
hypergraph, two nodes are linked by the number of times they occur in a group together. The
methods for bipartite networks and hypergraphs get the original data, and we count the pairs
that they keep.

.. list-table::
   :header-rows: 1
   :widths: 20 48 32

   * - Class
     - Method
     - Usual settings
   * - Statistical
     - :func:`~nx_backbone.disparity_filter`
     - p < 0.05
   * - Statistical
     - :func:`~nx_backbone.lans_filter`
     - p < 0.05
   * - Statistical
     - :func:`~nx_backbone.noise_corrected_filter`
     - p < 0.05
   * - Statistical
     - :func:`~nx_backbone.marginal_likelihood_filter`
     - p < 0.05
   * - Structural
     - :func:`~nx_backbone.global_threshold_filter`
     - weight at least average
   * - Structural
     - :func:`~nx_backbone.high_salience_skeleton`
     - salience ≥ 0.5
   * - Structural
     - :func:`~nx_backbone.metric_backbone`
     - chooses its size
   * - Structural
     - :func:`~nx_backbone.maximum_spanning_tree_backbone`
     - chooses its size
   * - Proximity
     - :func:`~nx_backbone.jaccard_backbone`
     - top 30%
   * - Proximity
     - :func:`~nx_backbone.adamic_adar_index`
     - top 30%
   * - Proximity
     - :func:`~nx_backbone.neighborhood_overlap`
     - top 30%
   * - Bipartite
     - :func:`~nx_backbone.sdsm`
     - p < 0.05
   * - Bipartite
     - :func:`~nx_backbone.fixedrow`
     - p < 0.05
   * - Bipartite
     - :func:`~nx_backbone.fixedcol`
     - p < 0.05
   * - Hypergraph
     - :func:`~nx_backbone.statistically_validated_hypergraph`
     - false discovery rate 0.01
   * - Hypergraph
     - :func:`~nx_backbone.mdl_hypergraph_backbone`
     - chooses its size

The significance levels are not corrected for the number of tests, which is the default of the
filters but not what we advise for a report (see
:doc:`/auto_examples/statistical_nulls/plot_statistical_nulls`). Some networks have weights
that are not counts. The two methods that need counts run anyway, with a warning, and on
those networks their p-values mean little.

Four measures say what is left:

- **Nodes:** the share of nodes with at least one edge.
- **Weight:** the share of the total weight.
- **Connections:** the pairs of nodes that are still joined by a path, as a share of those
  that were joined before.
- **Clusters:** how well clusters found in the backbone match those found in the full network
  (Louvain method; adjusted Rand index, where 0 is chance and 1 is the same). Even two runs on
  the same full network differ: they match at 0.36 in ``cs_faculty_hiring`` and between 0.6
  and 1 in the others. Compare with that, not with 1.

With the usual settings
-----------------------

The methods keep very different numbers of edges, and those that keep more look better on
every measure.

.. page-figure:: network_benchmark/usual

The median over the networks that each method takes:

.. list-table::
   :header-rows: 1
   :widths: 40 12 12 12 12 12

   * - Method
     - Edges
     - Nodes
     - Weight
     - Connections
     - Clusters
   * - ``disparity_filter``
     - 6%
     - 51%
     - 26%
     - 14%
     - 11%
   * - ``lans_filter``
     - 17%
     - 100%
     - 64%
     - 100%
     - 46%
   * - ``noise_corrected_filter``
     - 32%
     - 100%
     - 81%
     - 97%
     - 62%
   * - ``marginal_likelihood_filter``
     - 32%
     - 100%
     - 81%
     - 97%
     - 62%
   * - ``global_threshold_filter``
     - 25%
     - 64%
     - 72%
     - 31%
     - 30%
   * - ``high_salience_skeleton``
     - 5%
     - 96%
     - 14%
     - 35%
     - 17%
   * - ``metric_backbone``
     - 31%
     - 100%
     - 73%
     - 100%
     - 65%
   * - ``maximum_spanning_tree_backbone``
     - 9%
     - 100%
     - 38%
     - 100%
     - 36%
   * - ``jaccard_backbone``
     - 30%
     - 63%
     - 47%
     - 12%
     - 20%
   * - ``adamic_adar_index``
     - 30%
     - 50%
     - 49%
     - 16%
     - 17%
   * - ``neighborhood_overlap``
     - 30%
     - 48%
     - 48%
     - 15%
     - 16%
   * - ``sdsm``
     - 13%
     - 80%
     - 22%
     - 64%
     - 11%
   * - ``fixedrow``
     - 77%
     - 100%
     - 81%
     - 100%
     - 69%
   * - ``fixedcol``
     - 27%
     - 65%
     - 59%
     - 42%
     - 27%
   * - ``statistically_validated_hypergraph``
     - 33%
     - 97%
     - 92%
     - 94%
     - 91%
   * - ``mdl_hypergraph_backbone``
     - 42%
     - 96%
     - 89%
     - 92%
     - 80%

With the same number of edges
-----------------------------

Here each method keeps its best 10% of the edges; between edges with the same score, the one
with the larger weight. Methods that choose their own size are left out.

In ``network_science``, ``power_grid`` and ``drug_classes``, 10% is fewer edges than it takes
to join all nodes, so hardly any connections are left, whatever the method.

.. page-figure:: network_benchmark/equal

.. list-table::
   :header-rows: 1
   :widths: 40 12 12 12 12

   * - Method
     - Nodes
     - Weight
     - Connections
     - Clusters
   * - ``disparity_filter``
     - 73%
     - 35%
     - 41%
     - 20%
   * - ``lans_filter``
     - 91%
     - 32%
     - 59%
     - 26%
   * - ``noise_corrected_filter``
     - 71%
     - 33%
     - 29%
     - 15%
   * - ``marginal_likelihood_filter``
     - 71%
     - 33%
     - 29%
     - 14%
   * - ``global_threshold_filter``
     - 49%
     - 40%
     - 19%
     - 10%
   * - ``high_salience_skeleton``
     - 95%
     - 27%
     - 82%
     - 28%
   * - ``jaccard_backbone``
     - 35%
     - 16%
     - 4%
     - 6%
   * - ``adamic_adar_index``
     - 31%
     - 22%
     - 5%
     - 5%
   * - ``neighborhood_overlap``
     - 29%
     - 21%
     - 5%
     - 5%
   * - ``sdsm``
     - 86%
     - 18%
     - 66%
     - 27%
   * - ``fixedrow``
     - 86%
     - 25%
     - 67%
     - 28%
   * - ``fixedcol``
     - 62%
     - 31%
     - 38%
     - 9%
   * - ``statistically_validated_hypergraph``
     - 64%
     - 70%
     - 34%
     - 22%

Which methods agree
-------------------

.. page-figure:: network_benchmark/agreement

A high number means that two methods can stand in for each other. A low one means that they
answer different questions, not that one of them is wrong.

Speed
-----

.. page-figure:: network_benchmark/times

The times are medians of three runs, or a single run if it took more than 5 seconds. They do
not include reading the data. Yours will differ, but the order should not.
:doc:`complexity` says how the time grows, and
:doc:`/auto_examples/r_and_scale/plot_scaling_up` what to do with larger networks.

Run it yourself
---------------

The methods and settings are in ``benchmarks/benchmarks/networks.py`` in the source
repository. From a checkout, this repeats everything in about three minutes::

    PYTHONPATH=. python scripts/run_network_benchmark.py

The results are in `docs/_data
<https://github.com/brianckeegan/nx-backbone/tree/main/docs/_data>`_, as CSV files with a row
for each network and method.
