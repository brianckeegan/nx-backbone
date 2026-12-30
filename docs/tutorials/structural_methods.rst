Structural Backbone Methods
===========================

A structural method keeps the edges that the network needs for something: short paths,
connections, strong cores. It has no null model and no p-value, so it does not claim
that an edge is more than noise; for that, see :doc:`statistical_backbone`. This page
groups the methods by what you want to keep and shows them on one network. For one
recommendation per case, see :ref:`choosing-survive`.

.. seealso::

   :ref:`sphx_glr_auto_examples_structural_proximity_plot_structural_proximity_tutorial.py`,
   a narrative tutorial with figures on what structural methods guarantee and when to
   prefer one to a significance test. :doc:`/auto_examples/what_survives/plot_what_survives`
   measures which methods preserve distances, diffusion, components and holes, or dense
   cores.

::

    import networkx as nx
    import nx_backbone as nb

    G = nx.les_miserables_graph()

    print(f"Original: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")

Keep distances
--------------

**Metric backbone** (Simas et al., 2021): Keeps the edges that are
themselves a shortest path, with the inverse of the weight as distance. All distances
stay the same, and so do the connected components::

    scored = nb.metric_backbone(G)
    backbone = nb.boolean_filter(scored, "metric_keep")
    print(f"Metric backbone: {backbone.number_of_edges()} edges")
    print(f"Connected: {nx.is_connected(backbone)}")

How the method decides, on a small example:

.. method-steps:: paths

.. page-figure:: gallery:structural/metric_backbone

**Greedy spanner** (Althöfer et al., 1993): Visits the edges from strongest to
weakest and drops an edge if the edges kept so far connect its endpoints by a
path of at most ``stretch`` times its length. No distance in the backbone is
more than ``stretch`` times the original one. A larger ``stretch`` gives a
smaller backbone::

    scored = nb.spanner_backbone(G, stretch=2)
    backbone = nb.boolean_filter(scored, "spanner_keep")
    print(f"Spanner: {backbone.number_of_edges()} edges")
    print(f"Connected: {nx.is_connected(backbone)}")

**High salience skeleton** (Grady et al., 2012): The score is the share of
shortest-path trees, one per node, that contain the edge. In many networks it is close
to 0 or 1, so the exact cutoff matters little::

    H = nb.high_salience_skeleton(G)

    # Filter to keep edges with salience above 0.5
    backbone = nb.threshold_filter(H, "salience", 0.5, mode="above")
    print(f"High salience (>0.5): {backbone.number_of_edges()} edges")

**Edge betweenness filter** (Girvan & Newman, 2002): Keep the edges on
the most shortest paths. These are often bridges, and dense groups lose their inside::

    scored = nb.edge_betweenness_filter(G, s=0.3)
    backbone = nb.boolean_filter(scored, "edge_betweenness_keep")
    print(f"Edge betweenness (30%): {backbone.number_of_edges()} edges")

Keep the network connected with few edges
-----------------------------------------

**Maximum spanning tree**: The fewest edges that keep a network connected, and the
strongest such set. It has no loops, so it says nothing about clustering::

    scored = nb.maximum_spanning_tree_backbone(G)
    backbone = nb.boolean_filter(scored, "mst_keep")
    print(f"MST: {backbone.number_of_edges()} edges")
    print(f"Connected: {nx.is_connected(backbone)}")

How the method decides, on a small example:

.. method-steps:: tree

**Ultrametric backbone** (Simas et al., 2021): The length of a path is that
of its longest step, not the sum. This keeps the edges of every maximum spanning tree,
so ties between weights are not broken at random::

    scored = nb.ultrametric_backbone(G)
    backbone = nb.boolean_filter(scored, "ultrametric_keep")
    print(f"Ultrametric backbone: {backbone.number_of_edges()} edges")

**Orthogonal minimum spanning trees** (Dimitriadis et al., 2017): Removes the
maximum spanning tree, takes the next one from the edges left over, and so on,
and keeps as many trees as maximize global efficiency minus the share of the
weight kept. It is meant for dense networks. Here one
tree is best, and the result is the maximum spanning tree::

    scored = nb.orthogonal_mst_backbone(G)
    backbone = nb.boolean_filter(scored, "omst_keep")
    print(f"OMST: {backbone.number_of_edges()} edges")

Keep flow, cuts or holes
------------------------

**Adaptive flow** (Katifori, Szöllősi & Magnasco, 2010): Keeps the edges of the
network that carries flow between all pairs of nodes at the least cost, a model
of leaf veins. It keeps every component connected, and has no random step. Use it if
you will study diffusion or random walks. A smaller
``gamma`` keeps fewer edges::

    scored = nb.adaptive_flow_backbone(G)
    transport = nb.boolean_filter(scored, "adaptive_flow_keep")
    print(f"Adaptive flow: {transport.number_of_edges()} edges")

**Effective-resistance sparsifier** (Spielman & Srivastava, 2011): Treats each
edge as a resistor and draws edges, with replacement, in proportion to weight
times effective resistance (the *leverage*: 1 for a bridge, small for an edge
with many parallel paths). Each drawn edge gets a new weight, so that cuts and
the graph Laplacian are preserved on average. Analyze the result with the new
weight, not the original one::

    scored = nb.effective_resistance_sparsifier(G, samples=150, seed=42)
    sparsifier = nb.boolean_filter(scored, "resistance_keep")
    print(f"Sparsifier: {sparsifier.number_of_edges()} edges")
    print(sparsifier.size(weight="resistance_weight"), G.size(weight="weight"))

The method is meant for dense graphs: the number of draws that a given accuracy
needs grows with the number of nodes, not of edges. A sparse graph like this
one has few edges to spare.

**Edge collapse** (Boissonnat & Pritam, 2020): Fills in every triangle and
larger clique, and removes edges as long as that changes neither the connected
components nor the *holes*, the cycles that no triangles fill. The weakest edge
that can go goes first::

    scored = nb.edge_collapse_backbone(G)
    backbone = nb.boolean_filter(scored, "edge_collapse_keep")
    print(f"Edge collapse: {backbone.number_of_edges()} edges")

Les Misérables has three holes, so 79 edges remain: a spanning tree of 76 and
one more for each hole. Dense groups shrink to almost a tree, so do not use this
backbone to study communities, clustering or path lengths. To keep the
components and holes at every weight threshold, pass ``persistent=True`` and
threshold the ``"edge_collapse_weight"`` score.

Keep the strongest edges
------------------------

One cutoff for the whole network favors its strongest nodes:

**Global threshold**: Keep edges whose weight meets a minimum. Weakly
connected regions disappear first, whatever their role::

    scored = nb.global_threshold_filter(G, threshold=3)
    backbone = nb.boolean_filter(scored, "global_threshold_keep")
    print(f"Global threshold: {backbone.number_of_edges()} edges")

**Global sparsification** (Satuluri et al., 2011): Keep the globally
strongest fraction of edges::

    scored = nb.global_sparsification(G, s=0.4)
    backbone = nb.boolean_filter(scored, "global_sparsification_keep")
    print(f"Global sparsification (40%): {backbone.number_of_edges()} edges")

**H-backbone** (Zhang et al., 2018): Keeps the strongest edges, with a cutoff
set like an h-index, and the edges with high bridging power::

    scored = nb.h_backbone(G)
    backbone = nb.boolean_filter(scored, "h_backbone_keep")
    print(f"H-backbone: {backbone.number_of_edges()} edges")

The next methods compare edges at each node, so that weak nodes keep edges too:

**Strongest N ties**: Keep each node's N strongest edges (edges tied with
the N-th strongest are kept too, so the result does not depend on edge
order)::

    scored = nb.strongest_n_ties(G, n=2)
    backbone = nb.boolean_filter(scored, "strongest_n_ties_keep")
    print(f"Strongest 2 edges: {backbone.number_of_edges()} edges")

**Primary linkage analysis** (Nystuen & Dacey, 1961): Keep each node's
strongest outgoing edge, for example the main destination of each city's calls::

    scored = nb.primary_linkage_analysis(G)
    backbone = nb.boolean_filter(scored, "primary_linkage_keep")
    print(f"Primary linkage: {backbone.number_of_edges()} edges")

**Locally scaled neighbors** (Berry & Sauer, 2019): Divides each weight by the
geometric mean of the *k*-th largest weights of both endpoints. A score of 1 or
more means that the edge is strong on the scale of its two endpoints. There is
nothing to converge, and the cost is that of finding each node's strongest
edges::

    H = nb.local_scaling_backbone(G, k=5)
    backbone = nb.boolean_filter(H, "local_scale_keep")
    print(f"Locally scaled: {backbone.number_of_edges()} edges")

**Doubly stochastic filter** (Slater, 2009): Rescales the weight matrix
until each row and column sums to 1, so that strong nodes no longer dominate. Slater's second stage adds edges in
descending ``ds_weight`` order until the backbone is connected and flags them
as ``ds_keep``::

    H = nb.doubly_stochastic_filter(G)

    # Filter: Slater's connectivity stage
    backbone = nb.boolean_filter(H, "ds_keep")
    print(f"Doubly stochastic (connected): {backbone.number_of_edges()} edges")

    # Or cut the doubly-stochastic weight yourself
    backbone = nb.threshold_filter(H, "ds_weight", 0.1, mode="above")
    print(f"Doubly stochastic (>0.1): {backbone.number_of_edges()} edges")

Sinkhorn-Knopp does not converge on many sparse graphs, including this one: a
graph with several leaves on one node has no doubly stochastic scaling, and
the filter warns.  ``smoothing`` adds a small pseudocount to every off-diagonal
cell first, which makes the iteration converge.  Keep it small relative to the
weights, since it spreads each row's unit sum over every node::

    H = nb.doubly_stochastic_filter(G, smoothing=1e-4)
    backbone = nb.boolean_filter(H, "ds_keep")
    print(f"Doubly stochastic (smoothed): {backbone.number_of_edges()} edges")

On Les Misérables this keeps 220 edges and connects every node. Without
smoothing the filter also keeps 220 edges, but only 211 of them are the same,
and the backbone falls into 5 components, because some scores shrink to 0.

Keep a part of the nodes
------------------------

**s-core** (Eidsaa & Almaas, 2013): Repeatedly remove every node whose strength
among the nodes still present is not above a threshold ``s``. This keeps only nodes that are strongly tied to each
other. The ``s_core`` score is the threshold at which a node or edge drops
out, so one call covers every threshold::

    scored = nb.s_core_backbone(G, s=20)
    backbone = nb.boolean_filter(scored, "s_core_keep")
    print(f"s-core (s=20): {backbone.number_of_edges()} edges")

Two nodes with one very heavy edge between them can form the innermost core alone. To
prevent this, let the number of edges count too, with ``weight_exponent=0.5`` (Opsahl et
al., 2010). The default of 1 uses only the weights, and 0 only the number of edges.
Here the innermost core grows from three characters to nine::

    for x in (1, 0.5):
        scored = nb.s_core_backbone(G, weight_exponent=x)
        scores = dict(scored.nodes(data="s_core"))
        innermost = [v for v in scores if scores[v] == max(scores.values())]
        print(x, len(innermost))

**Node degree filter**: Keep only nodes whose degree meets a threshold.
The filter makes one pass, so nodes that keep fewer edges afterward stay::

    scored = nb.node_degree_filter(G, min_degree=2)
    backbone = nb.boolean_filter(scored, "node_degree_keep")
    kept = [v for v, keep in scored.nodes(data="node_degree_keep") if keep]
    print(f"Node degree (>=2): {len(kept)} nodes, {backbone.number_of_edges()} edges")

Here 60 of the 77 characters have at least two edges, and 237 of the 254 edges are among
them. The other nodes stay in the backbone, but without edges.

How the method decides, on a small example:

.. method-steps:: cores

**Modularity backbone** (Rajeh et al., 2022): Computes a vitality score for
each node: how much the network's modularity changes when the node is removed
and the communities stay as they are. Hubs of a community have positive
vitality and nodes that bridge communities negative. The backbone is the given
``fraction`` of the nodes with the largest absolute vitality, and the edges
among them::

    scored = nb.modularity_backbone(G, seed=42, fraction=0.3)
    backbone = nb.boolean_filter(scored, "modularity_keep")
    print(f"Modularity backbone: {backbone.number_of_edges()} edges")

Keep a planar graph
-------------------

This is common for correlations between many series, where every pair has a value.

**Triangulated maximally filtered graph** (Massara et al., 2016): Starts from
the four nodes with the largest total weight and repeatedly inserts a node into
a triangular face. It needs no planarity tests, so it is much faster than the
PMFG on complete graphs such as correlation matrices. It never adds a pair
that is not an edge of the input::

    scored = nb.triangulated_maximally_filtered_graph(G)
    backbone = nb.boolean_filter(scored, "tmfg_keep")
    print(f"TMFG: {backbone.number_of_edges()} edges")

**Planar maximally filtered graph** (Tumminello et al., 2005): Adds edges from
heaviest to lightest and skips those that the graph could not be drawn with in the
plane without crossings. On a sparse network few are skipped::

    scored = nb.planar_maximally_filtered_graph(G)
    backbone = nb.boolean_filter(scored, "pmfg_keep")
    print(f"PMFG: {backbone.number_of_edges()} edges")

Separate hierarchy from circulation
-----------------------------------

**Hodge decomposition** (Jiang et al., 2011): For directed graphs only. Splits
the net flow of each pair of nodes into a *gradient*, the differences of one
potential per node, and circulation around cycles. The backbone keeps the edges
on which the chosen part exceeds half of the net flow. Here is a chain of command
with a shortcut, followed by a triangle in which flow goes around::

    D = nx.DiGraph()
    D.add_weighted_edges_from([
        ("a", "b", 1), ("b", "c", 1), ("a", "c", 2),   # hierarchy
        ("c", "d", 3), ("d", "e", 3), ("e", "c", 3),   # circulation
    ])
    scored = nb.hodge_decomposition(D)
    backbone = nb.boolean_filter(scored, "hodge_keep")
    print(f"Hierarchy: {sorted(backbone.edges)}")
    print(f"{scored.graph['hodge_gradient_share']:.0%} of the squared flow")

    scored = nb.hodge_decomposition(D, part="cyclic")
    backbone = nb.boolean_filter(scored, "hodge_keep")
    print(f"Circulation: {sorted(backbone.edges)}")

How different are the results?
------------------------------

::

    backbones = {
        "metric": nb.metric_backbone(G),
        "spanner": nb.spanner_backbone(G, stretch=2),
        "mst": nb.maximum_spanning_tree_backbone(G),
        "adaptive_flow": nb.adaptive_flow_backbone(G),
        "edge_collapse": nb.edge_collapse_backbone(G),
        "global_sparsification": nb.global_sparsification(G, s=0.4),
        "strongest_n_ties": nb.strongest_n_ties(G, n=2),
        "local_scale": nb.local_scaling_backbone(G, k=5),
        "s_core": nb.s_core_backbone(G, s=20),
        "tmfg": nb.triangulated_maximally_filtered_graph(G),
    }
    backbones = {
        name: nb.boolean_filter(scored, f"{name}_keep")
        for name, scored in backbones.items()
    }

    results = nb.compare_backbones(G, backbones)
    for name, metrics in results.items():
        ef = metrics["edge_fraction"]
        nf = metrics["node_fraction"]
        print(f"{name:21s}: edges={ef:.1%}, nodes={nf:.1%}")

.. page-figure:: structural_methods/compared

The size of a backbone is not a sign of its quality. Choose by what must survive, then
check on your network that it did (:doc:`/user_guide/evaluation`).
