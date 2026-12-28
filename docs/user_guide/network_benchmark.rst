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
  :func:`~nx_backbone.marginal_likelihood_filter` share 99% of their edges at equal size.
  :func:`~nx_backbone.fixedcol` puts the pairs in the same order as the number of shared
  neighbors, so at equal size it keeps what a plain cutoff keeps.
- **Shared neighbors pick other edges than the tests.** The scores from shared neighbors
  (:func:`~nx_backbone.jaccard_backbone` and the like) have at most 21% of their edges in
  common with the statistical tests, on average.
- **Shortest paths hold a network together.** With 10% of the edges,
  :func:`~nx_backbone.high_salience_skeleton` keeps 88% of the connections in the median
  network, the largest weights keep 18%, and shared neighbors about 5%.
- **Some methods never lose a node.** :func:`~nx_backbone.lans_filter`,
  :func:`~nx_backbone.metric_backbone` and
  :func:`~nx_backbone.maximum_spanning_tree_backbone` kept every node of every network.
  :func:`~nx_backbone.disparity_filter` at 0.05 kept 38% of them in the median network, and
  1% in ``social_networks_journal``.
- **A cutoff can fail on a network in many pieces.** Salience is a share of *all* nodes, so
  in ``social_networks_journal``, where the largest piece has 839 of the 2,232 linked authors,
  no edge reaches the usual 0.5.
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
     - 7%
     - 38%
     - 28%
     - 12%
     - 11%
   * - ``lans_filter``
     - 15%
     - 100%
     - 64%
     - 100%
     - 46%
   * - ``noise_corrected_filter``
     - 37%
     - 100%
     - 86%
     - 100%
     - 71%
   * - ``marginal_likelihood_filter``
     - 37%
     - 100%
     - 86%
     - 100%
     - 71%
   * - ``global_threshold_filter``
     - 22%
     - 55%
     - 77%
     - 29%
     - 18%
   * - ``high_salience_skeleton``
     - 5%
     - 96%
     - 14%
     - 32%
     - 13%
   * - ``metric_backbone``
     - 41%
     - 100%
     - 74%
     - 100%
     - 60%
   * - ``maximum_spanning_tree_backbone``
     - 8%
     - 100%
     - 37%
     - 100%
     - 32%
   * - ``jaccard_backbone``
     - 30%
     - 69%
     - 45%
     - 12%
     - 20%
   * - ``adamic_adar_index``
     - 30%
     - 50%
     - 43%
     - 16%
     - 17%
   * - ``neighborhood_overlap``
     - 30%
     - 48%
     - 44%
     - 15%
     - 15%
   * - ``sdsm``
     - 12%
     - 89%
     - 22%
     - 79%
     - 28%
   * - ``fixedrow``
     - 77%
     - 100%
     - 88%
     - 100%
     - 70%
   * - ``fixedcol``
     - 22%
     - 82%
     - 49%
     - 69%
     - 37%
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

In ``social_networks_journal``, ``power_grid`` and ``drug_classes``, 10% is fewer edges than it
takes to join all nodes, so hardly any connections are left, whatever the method.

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
     - 71%
     - 35%
     - 36%
     - 15%
   * - ``lans_filter``
     - 97%
     - 30%
     - 59%
     - 24%
   * - ``noise_corrected_filter``
     - 75%
     - 37%
     - 27%
     - 15%
   * - ``marginal_likelihood_filter``
     - 75%
     - 37%
     - 27%
     - 14%
   * - ``global_threshold_filter``
     - 49%
     - 40%
     - 18%
     - 10%
   * - ``high_salience_skeleton``
     - 97%
     - 23%
     - 88%
     - 19%
   * - ``jaccard_backbone``
     - 36%
     - 17%
     - 4%
     - 8%
   * - ``adamic_adar_index``
     - 32%
     - 17%
     - 5%
     - 5%
   * - ``neighborhood_overlap``
     - 31%
     - 18%
     - 5%
     - 4%
   * - ``sdsm``
     - 82%
     - 18%
     - 57%
     - 16%
   * - ``fixedrow``
     - 69%
     - 20%
     - 34%
     - 11%
   * - ``fixedcol``
     - 62%
     - 22%
     - 37%
     - 8%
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
