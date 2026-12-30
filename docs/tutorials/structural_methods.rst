Structural Backbone Methods
===========================

Suppose you have to close half of the roads in a country, and people must still get everywhere. You would not
start with the quietest roads, because one of them may be the only way to a village. What matters is what the
network needs each road *for*.

A structural method works like this. It keeps the edges that the network needs for something: short paths,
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

.. code-block:: none

    Original: 77 nodes, 254 edges

Keep distances
--------------

To speak of distances, a method first has to turn weights into lengths. All methods here take the inverse of the
weight, so characters who meet often are close to each other. An edge with a weight of 1 has a length of 1, and an
edge with a weight of 4 a length of 1/4.

**Metric backbone** (Simas et al., 2021): Suppose A and C have met once, but both met B four times. The direct edge
has a length of 1, and the way over B only 1/4 + 1/4 = 1/2. No shortest path uses the direct edge, so you can
drop it and no distance changes. The metric backbone drops all such edges. All distances
stay the same, and so do the connected components::

    scored = nb.metric_backbone(G)
    backbone = nb.boolean_filter(scored, "metric_keep")
    print(f"Metric backbone: {backbone.number_of_edges()} edges")
    print(f"Connected: {nx.is_connected(backbone)}")

.. code-block:: none

    Metric backbone: 163 edges
    Connected: True

How the method decides, on a small example:

.. method-steps:: paths

.. page-figure:: gallery:structural/metric_backbone

**Greedy spanner** (Althöfer et al., 1993): Keeping every distance exactly takes many edges. If you accept detours,
you need fewer. With ``stretch=2``, no path in the backbone is more than twice as long as in the full network. The
method visits the edges from strongest to weakest and drops an edge if the edges kept so far already join its ends
by a path that is short enough. A larger ``stretch`` gives a smaller backbone::

    scored = nb.spanner_backbone(G, stretch=2)
    backbone = nb.boolean_filter(scored, "spanner_keep")
    print(f"Spanner: {backbone.number_of_edges()} edges")
    print(f"Connected: {nx.is_connected(backbone)}")

.. code-block:: none

    Spanner: 86 edges
    Connected: True

**High salience skeleton** (Grady et al., 2012): Stand on one node and mark the shortest paths to all others. They
form a tree. Do this from every node. The salience of an edge is the share of these trees that contain it. An edge with
a salience of 1 is on the routes of everyone. In many networks nearly all edges are close to 0 or 1, so the exact
cutoff matters little. Here 231 of the 254 edges are below 0.1 or above 0.9::

    H = nb.high_salience_skeleton(G)

    # Filter to keep edges with salience above 0.5
    backbone = nb.threshold_filter(H, "salience", 0.5, mode="above")
    print(f"High salience (>0.5): {backbone.number_of_edges()} edges")

.. code-block:: none

    High salience (>0.5): 76 edges

**Edge betweenness filter** (Girvan & Newman, 2002): This counts how many shortest paths run through an edge, and keeps
the busiest. These are often bridges between groups. Inside a dense group there are many equally good ways, so each
edge there carries little, and the groups lose their inside::

    scored = nb.edge_betweenness_filter(G, s=0.3)
    backbone = nb.boolean_filter(scored, "edge_betweenness_keep")
    print(f"Edge betweenness (30%): {backbone.number_of_edges()} edges")

.. code-block:: none

    Edge betweenness (30%): 77 edges

Keep the network connected with few edges
-----------------------------------------

**Maximum spanning tree**: A connected network of 77 nodes needs at least 76 edges to stay connected. Many sets of 76
edges would do. The maximum spanning tree is the one with the largest total weight. It has no loops, so it says nothing
about clustering::

    scored = nb.maximum_spanning_tree_backbone(G)
    backbone = nb.boolean_filter(scored, "mst_keep")
    print(f"MST: {backbone.number_of_edges()} edges")
    print(f"Connected: {nx.is_connected(backbone)}")

.. code-block:: none

    MST: 76 edges
    Connected: True

How the method decides, on a small example:

.. method-steps:: tree

**Ultrametric backbone** (Simas et al., 2021): If two edges have the same weight, a spanning tree has to pick one of
them, and the choice means nothing. The ultrametric backbone keeps both: it contains the edges of every maximum spanning
tree. The name comes from how it measures a path, by its longest step instead of the sum::

    scored = nb.ultrametric_backbone(G)
    backbone = nb.boolean_filter(scored, "ultrametric_keep")
    print(f"Ultrametric backbone: {backbone.number_of_edges()} edges")

.. code-block:: none

    Ultrametric backbone: 118 edges

**Orthogonal minimum spanning trees** (Dimitriadis et al., 2017): One tree can be too little for a dense network. This
method takes the maximum spanning tree, then the best tree among the edges left over, and so on. It keeps the number of trees for
which the global efficiency (the mean of one over the distance), minus the share of the weight kept, is largest. Here one
tree is best, and the result is the maximum spanning tree::

    scored = nb.orthogonal_mst_backbone(G)
    backbone = nb.boolean_filter(scored, "omst_keep")
    print(f"OMST: {backbone.number_of_edges()} edges")

.. code-block:: none

    OMST: 76 edges

Keep flow, cuts or holes
------------------------

**Adaptive flow** (Katifori, Szöllősi & Magnasco, 2010): The veins of a leaf carry water to every part of it, at a small
cost. This model does the same for a network: it looks for the cheapest set of edges that can carry flow between all
pairs of nodes. It keeps every component connected, and has no random step. Use it if you will study diffusion or random
walks. A smaller ``gamma`` keeps fewer edges::

    scored = nb.adaptive_flow_backbone(G)
    transport = nb.boolean_filter(scored, "adaptive_flow_keep")
    print(f"Adaptive flow: {transport.number_of_edges()} edges")

.. code-block:: none

    Adaptive flow: 138 edges

**Effective-resistance sparsifier** (Spielman & Srivastava, 2011): Think of each edge as an electrical resistor. If two nodes
are joined by one edge only, all current has to go through it. If there are many ways around, the edge hardly
matters. The method draws edges at random, in proportion to this importance (the *leverage*: 1 for a bridge, small for an
edge with many parallel paths). Each drawn edge gets a new weight that makes up for the edges that are gone, so that cuts
and the graph Laplacian are preserved on average. Analyze the result with the new
weight, not the original one::

    scored = nb.effective_resistance_sparsifier(G, samples=150, seed=42)
    sparsifier = nb.boolean_filter(scored, "resistance_keep")
    print(f"Sparsifier: {sparsifier.number_of_edges()} edges")
    new, old = sparsifier.size(weight="resistance_weight"), G.size(weight="weight")
    print(f"Total weight: {new:.0f}, originally {old:.0f}")

.. code-block:: none

    Sparsifier: 95 edges
    Total weight: 724, originally 820

The method is meant for dense graphs: the number of draws that a given accuracy
needs grows with the number of nodes, not of edges. A sparse graph like this
one has few edges to spare.

**Spectral sparsifier** (Batson, Spielman & Srivastava, 2009): The same goal without chance. Edges are added one at a time,
each with a weight that keeps all cuts in balance. The result says how far off any cut can be, and the network never
falls apart. It is slow: use it for up to about 500 nodes::

    scored = nb.spectral_sparsifier(G, edges_per_node=2)
    sparsifier = nb.boolean_filter(scored, "spectral_keep")
    print(f"Spectral sparsifier: {sparsifier.number_of_edges()} edges")
    print(f"No cut changes by more than {scored.graph['spectral_error']:.0%}")

.. code-block:: none

    Spectral sparsifier: 117 edges
    No cut changes by more than 61%

That is a wide range, but random draws need far more edges for the same range. More edges make it
narrower: with ``edges_per_node=4``, 161 edges remain and it is 39%.

**Edge collapse** (Boissonnat & Pritam, 2020): Fills in every triangle and
larger clique, and removes edges as long as that changes neither the connected
components nor the *holes*, the cycles that no triangles fill. The weakest edge
that can go goes first::

    scored = nb.edge_collapse_backbone(G)
    backbone = nb.boolean_filter(scored, "edge_collapse_keep")
    print(f"Edge collapse: {backbone.number_of_edges()} edges")

.. code-block:: none

    Edge collapse: 79 edges

Les Misérables has three holes, so 79 edges remain: a spanning tree of 76 and
one more for each hole. Dense groups shrink to almost a tree, so do not use this
backbone to study communities, clustering or path lengths. To keep the
components and holes at every weight threshold, pass ``persistent=True`` and
threshold the ``"edge_collapse_weight"`` score.

Keep the strongest edges
------------------------

The simplest rule is one cutoff for the whole network. It favors the nodes that are strong anyway.

**Global threshold**: Keep edges whose weight meets a minimum. Regions with small weights disappear first, whatever
their role::

    scored = nb.global_threshold_filter(G, threshold=3)
    backbone = nb.boolean_filter(scored, "global_threshold_keep")
    print(f"Global threshold: {backbone.number_of_edges()} edges")

.. code-block:: none

    Global threshold: 107 edges

**Global sparsification** (Satuluri et al., 2011): Keep the globally
strongest fraction of edges::

    scored = nb.global_sparsification(G, s=0.4)
    backbone = nb.boolean_filter(scored, "global_sparsification_keep")
    print(f"Global sparsification (40%): {backbone.number_of_edges()} edges")

.. code-block:: none

    Global sparsification (40%): 102 edges

**H-backbone** (Zhang et al., 2018): A researcher has an h-index of 10 with ten papers that were cited at least ten times
each. The same rule sets a cutoff for edges: the largest *h* for which *h* edges have a weight of at least *h*. The method
keeps these strongest edges, and also the edges with high bridging power::

    scored = nb.h_backbone(G)
    backbone = nb.boolean_filter(scored, "h_backbone_keep")
    print(f"H-backbone: {backbone.number_of_edges()} edges")

.. code-block:: none

    H-backbone: 18 edges

The next methods ask each node instead of the whole network, so that weak nodes keep edges too.

**Strongest N ties**: Keep each node's N strongest edges. Edges with the same weight as the N-th strongest are kept too,
so the result does not depend on the order of the edges::

    scored = nb.strongest_n_ties(G, n=2)
    backbone = nb.boolean_filter(scored, "strongest_n_ties_keep")
    print(f"Strongest 2 edges: {backbone.number_of_edges()} edges")

.. code-block:: none

    Strongest 2 edges: 146 edges

**Primary linkage analysis** (Nystuen & Dacey, 1961): Keep each node's
strongest outgoing edge, for example the main destination of each city's calls::

    scored = nb.primary_linkage_analysis(G)
    backbone = nb.boolean_filter(scored, "primary_linkage_keep")
    print(f"Primary linkage: {backbone.number_of_edges()} edges")

.. code-block:: none

    Primary linkage: 69 edges

**Locally scaled neighbors** (Berry & Sauer, 2019): A weight of 5 is nothing special for Valjean, but it can be the largest weight of a minor character. So this
method divides each weight by what is usual for its two ends: the geometric mean of their *k*-th largest weights. A score of
1 or more means that the edge is strong by the standard of its own endpoints. It is about as fast as finding each node's
strongest edges::

    H = nb.local_scaling_backbone(G, k=5)
    backbone = nb.boolean_filter(H, "local_scale_keep")
    print(f"Locally scaled: {backbone.number_of_edges()} edges")

.. code-block:: none

    Locally scaled: 131 edges

**Doubly stochastic filter** (Slater, 2009): Rescales the weight matrix until each row and column sums to 1, so that strong
nodes no longer dominate. Slater's second stage then adds edges, from the largest rescaled weight down, until the backbone is
connected, and flags them as ``ds_keep``::

    H = nb.doubly_stochastic_filter(G)

    # Filter: Slater's connectivity stage
    backbone = nb.boolean_filter(H, "ds_keep")
    print(f"Doubly stochastic (connected): {backbone.number_of_edges()} edges")

    # Or cut the doubly-stochastic weight yourself
    backbone = nb.threshold_filter(H, "ds_weight", 0.1, mode="above")
    print(f"Doubly stochastic (>0.1): {backbone.number_of_edges()} edges")

.. code-block:: none

    Doubly stochastic (connected): 220 edges
    Doubly stochastic (>0.1): 109 edges

This does not work on every network. Suppose a character has three neighbors who know nobody else. Each of the three edges is
the only one of its neighbor, so each must be rescaled to 1, and then the character's row sums to 3. Les Misérables has such
characters, so the rescaling (the Sinkhorn-Knopp algorithm) never settles, and the filter warns. ``smoothing`` adds a small
number to every cell outside the diagonal first, which solves the problem. Keep it small relative to the weights, because it
gives every pair of nodes a little weight::

    H = nb.doubly_stochastic_filter(G, smoothing=1e-4)
    backbone = nb.boolean_filter(H, "ds_keep")
    print(f"Doubly stochastic (smoothed): {backbone.number_of_edges()} edges")

.. code-block:: none

    Doubly stochastic (smoothed): 220 edges

On Les Misérables this keeps 220 edges and connects every node. Without
smoothing the filter also keeps 220 edges, but only 211 of them are the same,
and the backbone falls into 5 components, because some scores shrink to 0.

Keep a part of the nodes
------------------------

**s-core** (Eidsaa & Almaas, 2013): Remove every node whose strength is not above a threshold ``s``. Its neighbors have now
lost weight, so some of them may fall below the threshold too. Repeat until nobody else has to go. What is left is a set of
nodes that are strongly joined to each other. The ``s_core`` score is the threshold at which a node or edge drops
out, so one call covers every threshold::

    scored = nb.s_core_backbone(G, s=20)
    backbone = nb.boolean_filter(scored, "s_core_keep")
    print(f"s-core (s=20): {backbone.number_of_edges()} edges")

.. code-block:: none

    s-core (s=20): 89 edges

Two nodes with one very heavy edge between them can form the innermost core alone. To
prevent this, let the number of edges count too, with ``weight_exponent=0.5`` (Opsahl et
al., 2010). The default of 1 uses only the weights, and 0 only the number of edges.
Here the innermost core grows from three characters to nine::

    for x in (1, 0.5):
        scored = nb.s_core_backbone(G, weight_exponent=x)
        scores = dict(scored.nodes(data="s_core"))
        innermost = [v for v in scores if scores[v] == max(scores.values())]
        print(f"weight_exponent={x}: {len(innermost)} characters")

.. code-block:: none

    weight_exponent=1: 3 characters
    weight_exponent=0.5: 9 characters

**Node degree filter**: Keep only nodes whose degree meets a threshold.
The filter makes one pass, so nodes that keep fewer edges afterward stay::

    scored = nb.node_degree_filter(G, min_degree=2)
    backbone = nb.boolean_filter(scored, "node_degree_keep")
    kept = [v for v, keep in scored.nodes(data="node_degree_keep") if keep]
    print(f"Node degree (>=2): {len(kept)} nodes, {backbone.number_of_edges()} edges")

.. code-block:: none

    Node degree (>=2): 60 nodes, 237 edges

Here 60 of the 77 characters have at least two edges, and 237 of the 254 edges are among
them. The other nodes stay in the backbone, but without edges.

How the method decides, on a small example:

.. method-steps:: cores

**Modularity backbone** (Rajeh et al., 2022): Asks how much the network's modularity would change if a node were removed
and the communities stayed as they are. Removing the hub of a community lowers the modularity, so the hub has a positive
*vitality*. Removing a node that sits between communities raises it, so that node has a negative one. Both kinds matter, so the
backbone is the given ``fraction`` of the nodes with the largest absolute vitality, and the edges
among them::

    scored = nb.modularity_backbone(G, seed=42, fraction=0.3)
    backbone = nb.boolean_filter(scored, "modularity_keep")
    print(f"Modularity backbone: {backbone.number_of_edges()} edges")

.. code-block:: none

    Modularity backbone: 63 edges

Keep a planar graph
-------------------

If you compute correlations between the prices of 100 stocks, every pair has a value, and the network has 4,950 edges. A common
way to thin it out is to keep only what can be drawn on paper without crossing lines, a *planar* graph. A planar graph of *n*
nodes has at most 3\ *n* - 6 edges, here 294, but unlike a tree it can have triangles.

**Triangulated maximally filtered graph** (Massara et al., 2016): Starts from the four nodes with the largest total weight and
repeatedly puts another node into one of the triangles. The result is planar by construction, so nothing has to be tested, and
the method is much faster than the next one on complete graphs such as correlation matrices. It never adds a pair
that is not an edge of the input::

    scored = nb.triangulated_maximally_filtered_graph(G)
    backbone = nb.boolean_filter(scored, "tmfg_keep")
    print(f"TMFG: {backbone.number_of_edges()} edges")

.. code-block:: none

    TMFG: 159 edges

**Planar maximally filtered graph** (Tumminello et al., 2005): Adds edges from
heaviest to lightest and skips those that the graph could not be drawn with in the
plane without crossings. On a sparse network few are skipped::

    scored = nb.planar_maximally_filtered_graph(G)
    backbone = nb.boolean_filter(scored, "pmfg_keep")
    print(f"PMFG: {backbone.number_of_edges()} edges")

.. code-block:: none

    PMFG: 162 edges

Separate hierarchy from circulation
-----------------------------------

In an office, tasks go down from the manager to the staff, but they can also go around in a circle. Both kinds of flow are
usually mixed.

**Hodge decomposition** (Jiang et al., 2011): For directed graphs only. It gives every node a height, so that flow runs
downhill as far as possible. The part that the heights explain is the *gradient*, or hierarchy; the rest goes around in cycles. The
backbone keeps the edges on which the chosen part exceeds half of the net flow. Here is a chain of command with a shortcut,
followed by a triangle in which flow goes around::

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

.. code-block:: none

    Hierarchy: [('a', 'b'), ('a', 'c'), ('b', 'c')]
    18% of the squared flow
    Circulation: [('c', 'd'), ('d', 'e'), ('e', 'c')]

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

.. code-block:: none

    metric               : edges=64.2%, nodes=100.0%
    spanner              : edges=33.9%, nodes=100.0%
    mst                  : edges=29.9%, nodes=100.0%
    adaptive_flow        : edges=54.3%, nodes=100.0%
    edge_collapse        : edges=31.1%, nodes=100.0%
    global_sparsification: edges=40.2%, nodes=54.5%
    strongest_n_ties     : edges=57.5%, nodes=100.0%
    local_scale          : edges=51.6%, nodes=89.6%
    s_core               : edges=35.0%, nodes=28.6%
    tmfg                 : edges=62.6%, nodes=100.0%

.. page-figure:: structural_methods/compared

The size of a backbone is not a sign of its quality. Choose by what must survive, then
check on your network that it did (:doc:`/user_guide/evaluation`).
