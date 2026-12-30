Directed Graphs
===============

Germany sells goods to Norway, and Norway sells goods to Germany. In a directed network these are
two edges, *u* → *v* and *v* → *u*, each with its own weight. That allows questions that make no
sense without a direction. Is a flow returned? Do goods, orders or money run from the top to the
bottom of a hierarchy, or around in circles?

This page says which method answers which question, what the tests compare, and what to do when a
method takes undirected graphs only.

.. seealso:: :doc:`/auto_examples/directed_signed/plot_directed_signed`, a narrative tutorial that works through these questions on data, with figures.

Which method for which question
-------------------------------

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - The question
     - Start with
   * - Which edges are heavier than expected?
     - :func:`~nx_backbone.disparity_filter`, or another
       :ref:`significance test <choosing-statistical>`. All of them take directed
       graphs.
   * - Which flows are not returned?
     - :func:`~nx_backbone.direction_filter`
   * - Do flows follow a hierarchy, or go around in circles?
     - :func:`~nx_backbone.hodge_decomposition`
   * - Which edges keep directed distances short?
     - :func:`~nx_backbone.spanner_backbone`
   * - Which are each sender's strongest edges?
     - :func:`~nx_backbone.strongest_n_ties`; with ``rule="both"`` they must also be
       among the strongest that the receiver gets

What the tests compare
----------------------

Exports from a small country to a large one can be most of what the small country sells and almost
nothing of what the large one buys. So whether an edge is a large share depends on the end from
which you look: it can be a large share of what its source sends, or of what its target receives.

The tests that look at one node's edges (:func:`~nx_backbone.disparity_filter`,
:func:`~nx_backbone.lans_filter`, :func:`~nx_backbone.polya_filter`) test an edge from both ends and
keep the smaller p-value. An edge that stands out at either end is significant::

    import networkx as nx
    import nx_backbone as nb

    G = nx.DiGraph()
    G.add_weighted_edges_from([
        (0, 1, 20.0), (0, 2, 2.0), (0, 3, 1.0),
        (1, 0, 2.0), (1, 2, 4.0),
        (2, 3, 6.0),
    ])
    H = nb.disparity_filter(G)
    backbone = nb.threshold_filter(H, "disparity_pvalue", 0.05)
    list(backbone.edges)   # [(0, 1)]

Edge 0 → 1 is kept, because it carries 20 of the 23 units that node 0 sends.

.. page-figure:: directed_graphs/out-in-tests

Other methods handle the two ends in other ways:

- The marginal likelihood, noise-corrected, hypergeometric, covariate, ECM and GloSS filters need
  only one test per edge. Their null model uses how much the source sends and how much the target
  receives (and the degrees, where the model uses them) at the same time.
- :func:`~nx_backbone.multiple_linkage_analysis` and :func:`~nx_backbone.mdl_backbone` choose among
  each node's outgoing edges only.
- :func:`~nx_backbone.glab_filter` looks at shortest paths: those that leave the source through the
  edge, and those that reach the target through it. It keeps the smaller p-value (Zhang et al.,
  2014, Section 2.3).

Is a flow returned?
-------------------

Suppose 100 messages pass between two people, 80 of them in one direction. Is that lopsided? Not if
the first person writes to everyone and the second hardly ever answers anybody. Then 80 to 20 is what
their habits predict.

:func:`~nx_backbone.direction_filter` makes this comparison. It takes the total between two nodes as
given, and tests whether one direction has more of it than the two nodes' roles as senders and
receivers explain. It does not ask whether the edge is heavy. A heavy edge that is returned in
proportion does not pass, and a light edge can. If you want edges that are both heavy and not
returned, filter twice::

    H = nb.direction_filter(nb.disparity_filter(G))
    one_sided = nb.threshold_filter(H, "direction_pvalue", 0.05)
    heavy_and_one_sided = nb.threshold_filter(one_sided, "disparity_pvalue", 0.05)

Two limits. The test finds nothing in a network without directed cycles, such as citations, where a
paper cites only older ones. There the roles alone can explain everything, and every p-value is 1.
The test also assumes independent events, and rejects too often when they come in bursts.

Hierarchy or circulation?
-------------------------

This section is about directed edges. To find a hierarchy in a network of two kinds of
nodes, see :ref:`two-mode-hierarchy`.

Water in a river runs from high to low. Water in a fountain goes around. Many flows are a mixture of
both. :func:`~nx_backbone.hodge_decomposition` separates them. It gives every node a position, like
a height, so that as much of the flow as possible runs from lower to higher positions. That part
is the hierarchy. What is left goes around in cycles: the circulation.

The method uses the **net** flow of each pair, the difference between the two directions. It keeps
the edges on which the part that you choose is more than half of the net flow::

    H = nb.hodge_decomposition(G)                     # hierarchy
    hierarchy = nb.boolean_filter(H, "hodge_keep")    # has no directed cycle
    H = nb.hodge_decomposition(G, part="cyclic")      # circulation
    print(f"{H.graph['hodge_gradient_share']:.2f}")   # how hierarchical is G?

.. code-block:: none

    0.47

Three things to remember when you read the result:

- If two nodes send each other the same amount, there is no net flow, and the edge is never kept,
  however heavy it is.
- A large share of hierarchy may mean little. In a sparse network, few edges are on cycles, so even
  random directions look like a hierarchy. Compare the share with :math:`(n - c) / m`, for *n*
  nodes, *c* components and *m* linked pairs.
- This is a description, not a test. There are no p-values.

Methods that take directed graphs
---------------------------------

All statistical methods and :func:`~nx_backbone.glab_filter`, all filters and all
measures do. Of the structural methods, these do:

- :func:`~nx_backbone.global_threshold_filter`,
  :func:`~nx_backbone.global_sparsification` and
  :func:`~nx_backbone.edge_betweenness_filter`;
- :func:`~nx_backbone.strongest_n_ties` and
  :func:`~nx_backbone.primary_linkage_analysis`, which rank each node's outgoing edges;
- :func:`~nx_backbone.local_scaling_backbone`, which compares an edge with the source's
  outgoing and the target's incoming edges;
- :func:`~nx_backbone.node_degree_filter` and :func:`~nx_backbone.s_core_backbone`,
  which add up both directions;
- :func:`~nx_backbone.spanner_backbone`, whose limit on the number of edges holds for
  undirected graphs only;
- :func:`~nx_backbone.hodge_decomposition`.

``direction_filter`` and ``hodge_decomposition`` need a directed graph. The proximity
scores use the nodes that each node points to.

Undirected-only methods
-----------------------

These raise ``NetworkXNotImplemented`` for a directed graph:

- distances and connections: :func:`~nx_backbone.metric_backbone`,
  :func:`~nx_backbone.high_salience_skeleton`,
  :func:`~nx_backbone.ultrametric_backbone`,
  :func:`~nx_backbone.maximum_spanning_tree_backbone`,
  :func:`~nx_backbone.orthogonal_mst_backbone`,
  :func:`~nx_backbone.planar_maximally_filtered_graph`,
  :func:`~nx_backbone.triangulated_maximally_filtered_graph`;
- diffusion, cuts and shape: :func:`~nx_backbone.adaptive_flow_backbone`,
  :func:`~nx_backbone.effective_resistance_sparsifier`,
  :func:`~nx_backbone.spectral_sparsifier`,
  :func:`~nx_backbone.edge_collapse_backbone`;
- strength and communities: :func:`~nx_backbone.doubly_stochastic_filter`,
  :func:`~nx_backbone.h_backbone`, :func:`~nx_backbone.modularity_backbone`;
- edges alone: :func:`~nx_backbone.link_reliability`,
  :func:`~nx_backbone.ricci_curvature_backbone`, :func:`~nx_backbone.sparsify`,
  :func:`~nx_backbone.lspar`, :func:`~nx_backbone.local_degree`.

If direction does not matter for your question, add up the two directions first. Do not use
``G.to_undirected()`` for this. If a pair has edges both ways, it keeps the weight of only one of
them and does not tell you::

    both = nx.MultiGraph()
    both.add_nodes_from(G)
    both.add_edges_from(G.edges(data=True))
    U = nb.multigraph_to_weighted(both, aggregate="sum")
    backbone = nb.boolean_filter(nb.metric_backbone(U), "metric_keep")
