Benchmark: Methods Across Networks
==================================

Two students analyze the same network with two different methods. How much of their results will be the
same? This page answers such questions with numbers. It runs 16 methods from five classes on the
:doc:`fifteen networks <datasets>` that ship with the package, and compares what they keep and how far
they agree.

It does not rank the methods, because there is no best one. Which one is right depends on what the
backbone is for, and :doc:`choosing_method` starts from there. Two pages go with this one:
:doc:`network_breakup` makes the methods stricter step by step, and :doc:`network_drawings` shows the same
networks as pictures.

Many results below are *medians* over the networks: half of the networks have a higher number, and
half a lower one.

Main results
------------

- **Two pairs of methods are nearly the same choice.**
  At equal size, :func:`~nx_backbone.noise_corrected_filter` and
  :func:`~nx_backbone.marginal_likelihood_filter` share 93% of their edges, because both compare with
  the same null model. :func:`~nx_backbone.fixedcol` puts the pairs in the same order as the number of
  shared neighbors, so at equal size it keeps what a plain cutoff keeps. Running both methods of such
  a pair does not give you a second opinion.
- **Shared neighbors pick other edges than the tests.** The scores from shared neighbors
  (:func:`~nx_backbone.jaccard_backbone` and the like) have at most 25% of their edges in common with the
  statistical tests, on average. The two answer different questions: whether an edge lies inside a
  group, and whether it is heavier than chance.
- **Shortest paths hold a network together.** With 10% of the edges,
  :func:`~nx_backbone.high_salience_skeleton` keeps 69% of the connections in the median
  network, the largest weights keep 16%, and shared neighbors 5% to 7%. If you will compute distances on
  the backbone, this difference decides whether you can.
- **Some methods never lose a node.** :func:`~nx_backbone.lans_filter`,
  :func:`~nx_backbone.metric_backbone` and
  :func:`~nx_backbone.maximum_spanning_tree_backbone` kept every node of every network. Others lose most
  of them: :func:`~nx_backbone.disparity_filter` at 0.05 kept 26% of them in the median network,
  1% in ``social_networks_journal``, and none in ``shakespeare_sonnets``, ``sp500_boards``,
  ``southern_women`` and ``karate_club``.
- **A cutoff can fail on a network in many pieces.** The salience of an edge is the share of *all* nodes
  whose best routes use it. In ``social_networks_journal``, the largest piece has 839 of the 2,232 linked
  authors, so not even an edge that everyone in this piece uses can reach the usual 0.5.
- **Many methods need weights that differ more.** In ``shakespeare_sonnets``, every pair is linked, with
  a similarity between 0.46 and 0.92. No detour is shorter than the direct edge, so
  :func:`~nx_backbone.metric_backbone` keeps all edges and :func:`~nx_backbone.high_salience_skeleton`
  gives them all the same score. The disparity, noise-corrected and marginal likelihood filters keep none
  at 0.05. With such data you can still compare the edges of each node with each other
  (:func:`~nx_backbone.lans_filter`), or choose the number of edges yourself.
- **Speed rarely matters at this size.** The two methods that search shortest paths from every node are
  the slowest: on the power grid, :func:`~nx_backbone.high_salience_skeleton` took 6 seconds and
  :func:`~nx_backbone.metric_backbone` 5 seconds. Every other method took less than 4 seconds on every
  network.

How it was done
---------------

**One network for all methods.** To compare the methods, all of them have to choose among the same
edges. So each network was first turned into one undirected weighted graph:

- In a directed network, the weights of the two directions are added up.
- A bipartite network is projected onto one kind of node: the senators in ``us_senators``, the
  *articles* in ``wikipedia_editors`` (:ref:`dataset-sides` has them all). Two are linked by the number of
  neighbors they share, and the other kind is left out.
- In a hypergraph, two nodes are linked by the number of times they occur in a group together.

The methods for bipartite networks and hypergraphs get the original data, and the pairs that they keep are
counted.

**The usual settings.** Each method ran with the settings that most people would use:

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

The significance levels are not corrected for the number of tests, because that is the default of the
filters. In a report, correct them (see
:doc:`/auto_examples/statistical_nulls/plot_statistical_nulls`). Some networks have weights
that are not counts. The two methods that need counts run anyway, with a warning, and on
those networks their p-values mean little.

**Four measures** describe what is left:

- **Nodes:** the share of nodes with at least one edge.
- **Weight:** the share of the total weight.
- **Connections:** the pairs of nodes that are still joined by a path, as a share of those
  that were joined before.
- **Clusters:** whether you would find the same groups. The Louvain method looks for clusters in the full
  network and in the backbone, and the adjusted Rand index says how well the two match, where 0 is chance
  and 1 is the same.

Compare the last measure with what is possible, not with 1. The Louvain method has a random part, so even
two runs on the same full network differ: they match at 0.33 in ``sp500_boards``, at 0.36 in
``cs_faculty_hiring``, and between 0.67 and 1 in the others.

With the usual settings
-----------------------

The methods keep very different numbers of edges, from 3% to 71%. Those that keep more also keep more
nodes, weight and connections, so they look better. That comes from the size and says little about the
methods. The next section removes this difference.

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
     - 3%
     - 26%
     - 14%
     - 2%
     - 1%
   * - ``lans_filter``
     - 22%
     - 100%
     - 56%
     - 100%
     - 45%
   * - ``noise_corrected_filter``
     - 34%
     - 100%
     - 79%
     - 100%
     - 38%
   * - ``marginal_likelihood_filter``
     - 34%
     - 100%
     - 79%
     - 100%
     - 38%
   * - ``global_threshold_filter``
     - 28%
     - 69%
     - 65%
     - 43%
     - 15%
   * - ``high_salience_skeleton``
     - 5%
     - 86%
     - 13%
     - 11%
     - 10%
   * - ``metric_backbone``
     - 47%
     - 100%
     - 84%
     - 100%
     - 60%
   * - ``maximum_spanning_tree_backbone``
     - 11%
     - 100%
     - 33%
     - 100%
     - 30%
   * - ``jaccard_backbone``
     - 30%
     - 75%
     - 39%
     - 17%
     - 21%
   * - ``adamic_adar_index``
     - 30%
     - 47%
     - 39%
     - 17%
     - 17%
   * - ``neighborhood_overlap``
     - 30%
     - 41%
     - 39%
     - 16%
     - 16%
   * - ``sdsm``
     - 16%
     - 92%
     - 30%
     - 80%
     - 24%
   * - ``fixedrow``
     - 71%
     - 100%
     - 79%
     - 100%
     - 58%
   * - ``fixedcol``
     - 21%
     - 76%
     - 50%
     - 58%
     - 24%
   * - ``statistically_validated_hypergraph``
     - 52%
     - 95%
     - 93%
     - 92%
     - 70%
   * - ``mdl_hypergraph_backbone``
     - 48%
     - 86%
     - 90%
     - 61%
     - 61%

With the same number of edges
-----------------------------

Here each method keeps its best 10% of the edges, so what differs is only *which* edges it picks. Between
edges with the same score, the one with the larger weight comes first. Methods that choose their own size
are left out.

In ``social_networks_journal`` and ``power_grid``, 10% is far fewer edges than it takes to join
all nodes, so hardly any connections are left, whatever the method.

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
     - 56%
     - 28%
     - 16%
     - 18%
   * - ``lans_filter``
     - 85%
     - 23%
     - 21%
     - 23%
   * - ``noise_corrected_filter``
     - 72%
     - 21%
     - 20%
     - 14%
   * - ``marginal_likelihood_filter``
     - 72%
     - 21%
     - 18%
     - 13%
   * - ``global_threshold_filter``
     - 42%
     - 31%
     - 16%
     - 9%
   * - ``high_salience_skeleton``
     - 89%
     - 17%
     - 69%
     - 21%
   * - ``jaccard_backbone``
     - 39%
     - 13%
     - 5%
     - 6%
   * - ``adamic_adar_index``
     - 30%
     - 15%
     - 7%
     - 4%
   * - ``neighborhood_overlap``
     - 27%
     - 16%
     - 7%
     - 5%
   * - ``sdsm``
     - 88%
     - 17%
     - 48%
     - 19%
   * - ``fixedrow``
     - 83%
     - 19%
     - 27%
     - 17%
   * - ``fixedcol``
     - 60%
     - 22%
     - 29%
     - 12%
   * - ``statistically_validated_hypergraph``
     - 44%
     - 72%
     - 15%
     - 14%

Which methods agree
-------------------

.. page-figure:: network_benchmark/agreement

Read a cell like this. With 60, take all edges that at least one of the two methods keeps: 60 of
every 100 of them are kept by both. A high number means that two methods can stand in for each other. A
low one means that they answer different questions, not that one of them is wrong.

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
repository. From a checkout, this repeats everything in about four minutes::

    PYTHONPATH=. python scripts/run_network_benchmark.py

The results are in `docs/_data
<https://github.com/brianckeegan/nx-backbone/tree/main/docs/_data>`_, as CSV files with a row
for each network and method.
