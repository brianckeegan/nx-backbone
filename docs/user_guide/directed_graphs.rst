Directed Graphs
===============

Not all backbone methods support directed graphs. This guide explains which
methods work with directed graphs and how their behavior differs.

.. seealso:: :doc:`/auto_examples/directed_signed/plot_directed_signed`, a narrative tutorial on source and target tests, signed tails and ties.

Supported methods
-----------------

The following methods support both directed and undirected graphs, except
where noted:

**Statistical methods** (all 10):
    :func:`~nx_backbone.disparity_filter`,
    :func:`~nx_backbone.noise_corrected_filter`,
    :func:`~nx_backbone.marginal_likelihood_filter`,
    :func:`~nx_backbone.hypergeometric_filter`,
    :func:`~nx_backbone.ecm_filter`,
    :func:`~nx_backbone.lans_filter`,
    :func:`~nx_backbone.multiple_linkage_analysis`,
    :func:`~nx_backbone.mdl_backbone`,
    :func:`~nx_backbone.polya_filter`,
    :func:`~nx_backbone.gloss_filter`

**Structural (9 of 21)**:
    :func:`~nx_backbone.global_threshold_filter`,
    :func:`~nx_backbone.strongest_n_ties`,
    :func:`~nx_backbone.global_sparsification`,
    :func:`~nx_backbone.primary_linkage_analysis`,
    :func:`~nx_backbone.edge_betweenness_filter`,
    :func:`~nx_backbone.node_degree_filter`,
    :func:`~nx_backbone.s_core_backbone`,
    :func:`~nx_backbone.spanner_backbone`,
    :func:`~nx_backbone.hodge_decomposition` (directed graphs only)

For directed graphs :func:`~nx_backbone.strongest_n_ties` ranks each node's
out-edges only; with ``rule="both"`` an edge must also be among the strongest
in-edges of its target.

**Hybrid methods**:
    :func:`~nx_backbone.glab_filter`

**Proximity methods** (all 12):
    All proximity scoring functions work with directed graphs.

**Filters** (all 5):
    :func:`~nx_backbone.threshold_filter`,
    :func:`~nx_backbone.select_threshold` (weakly connected components),
    :func:`~nx_backbone.fraction_filter`,
    :func:`~nx_backbone.boolean_filter`,
    :func:`~nx_backbone.consensus_backbone`

**Measures** (all 9):
    All evaluation functions work with directed graphs.

Undirected-only methods
-----------------------

The following methods raise ``NetworkXNotImplemented`` when given a directed
graph:

- :func:`~nx_backbone.high_salience_skeleton`
- :func:`~nx_backbone.metric_backbone`
- :func:`~nx_backbone.ultrametric_backbone`
- :func:`~nx_backbone.doubly_stochastic_filter`
- :func:`~nx_backbone.effective_resistance_sparsifier`
- :func:`~nx_backbone.edge_collapse_backbone`
- :func:`~nx_backbone.h_backbone`
- :func:`~nx_backbone.modularity_backbone`
- :func:`~nx_backbone.planar_maximally_filtered_graph`
- :func:`~nx_backbone.triangulated_maximally_filtered_graph`
- :func:`~nx_backbone.maximum_spanning_tree_backbone`
- :func:`~nx_backbone.orthogonal_mst_backbone`
- :func:`~nx_backbone.sparsify`
- :func:`~nx_backbone.lspar`
- :func:`~nx_backbone.local_degree`

Behavior differences
--------------------

The statistical methods test a directed edge *u* → *v* against the
source's out-links and the target's in-links. The local filters
(:func:`~nx_backbone.disparity_filter`, :func:`~nx_backbone.lans_filter`,
:func:`~nx_backbone.polya_filter`) run one test from each side and keep the
smaller p-value: an edge can be significant from either end.
:func:`~nx_backbone.noise_corrected_filter`,
:func:`~nx_backbone.marginal_likelihood_filter`,
:func:`~nx_backbone.hypergeometric_filter`,
:func:`~nx_backbone.ecm_filter` and :func:`~nx_backbone.gloss_filter`
build one null model from the source's out-strength (and out-degree) and the
target's in-strength (and in-degree).
:func:`~nx_backbone.multiple_linkage_analysis` and
:func:`~nx_backbone.mdl_backbone` (with ``scope="local"``) use each node's
out-links only. For proximity methods on directed graphs, neighborhoods are defined
using successors.

.. page-figure:: directed_graphs/out-in-tests

:func:`~nx_backbone.glab_filter` follows Section 2.3 of Zhang et al.
(2014): each link *(i, j)* gets an *out-importance* from the shortest paths
that leave *i* through it (null model on the out-degree of *i*) and an
*in-importance* from the shortest paths that reach *j* through it (null
model on the in-degree of *j*); ``glab_pvalue`` is the smaller of the two.
On a symmetric directed graph this equals the undirected p-value.

:func:`~nx_backbone.node_degree_filter` and
:func:`~nx_backbone.s_core_backbone` use a node's total degree and total
strength, in plus out.

:func:`~nx_backbone.spanner_backbone` measures distances along the direction of the
edges. No directed distance becomes more than ``stretch`` times longer, but the
bound on the number of edges holds for undirected graphs only.

:func:`~nx_backbone.hodge_decomposition` is about direction itself, so it raises
``NetworkXNotImplemented`` for undirected graphs. It looks only at the **net**
flow of each pair of nodes and splits it into a hierarchy (every node has a
potential, and flow runs toward higher potential) and circulation around
cycles. A reciprocal tie with equal weights has no net flow and is never kept::

    H = nb.hodge_decomposition(G)                     # hierarchy
    hierarchy = nb.boolean_filter(H, "hodge_keep")    # has no directed cycle
    H = nb.hodge_decomposition(G, part="cyclic")      # circulation
    print(H.graph["hodge_gradient_share"])            # how hierarchical is G?

Example
-------

::

    import networkx as nx
    import nx_backbone as nb

    # Create a weighted directed graph
    G = nx.DiGraph()
    G.add_weighted_edges_from([
        (0, 1, 5.0), (0, 2, 3.0), (0, 3, 1.0),
        (1, 0, 2.0), (1, 2, 4.0),
        (2, 3, 6.0),
    ])

    # Statistical methods work on directed graphs
    H = nb.disparity_filter(G)
    backbone = nb.threshold_filter(H, "disparity_pvalue", 0.05)
