Choosing a Method
=================

This page leads to one method to try first. If you have a network with positive weights,
start with the first table, which goes by what you want from the backbone. Correlations,
two kinds of nodes, edges without weights and other data are in the second. The sections
after that give the reasons, and say when to use something else.

Decision guide
--------------

The chart is a starting point, with one method for each case. The tables below have more,
and say when to use them. It ends with a graph with scores;
:doc:`/auto_examples/start_here/plot_backbone_lifecycle` shows how to go on.

.. flow-chart:: choose

A weighted network: what do you want?
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

One kind of node, and edges with a positive weight. If you have no goal in mind yet,
take the first row.

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - Your goal
     - Start with
   * - The edges that are heavier than chance
     - :func:`~nx_backbone.disparity_filter`. It works for any positive weights,
       but an edge between nodes with few edges can hardly pass.
       `Choosing a statistical method`_ says when another test is better.
   * - A smaller network that behaves like the whole one
     - Name what must not change: distances, diffusion, cuts, cores. Each has a
       method that preserves it; see `What must survive?`_
   * - A picture that people can read
     - :func:`~nx_backbone.spanner_backbone`. All connected nodes stay
       connected, and no path in the picture is more than twice as long as the
       real one (heavy edges are short). If it still has too many edges, raise
       ``stretch``. With ``stretch=math.inf`` a spanning tree is left.
   * - The edges that may be errors
     - :func:`~nx_backbone.link_reliability` ranks edges by how well models of
       groups in the whole network explain them; it is slow above a few
       thousand nodes. Check the lowest ones by hand: a real edge that is the
       only one between two groups also ranks low. If
       edges are mostly local (a map, contacts between neighbors), use
       :func:`~nx_backbone.jaccard_backbone`.
   * - The edges inside groups, or the bridges between them
     - :func:`~nx_backbone.jaccard_backbone`: high inside groups, low on
       bridges. In sparse networks and networks with hubs,
       :func:`~nx_backbone.ricci_curvature_backbone` tells them apart better,
       but takes milliseconds per edge.
   * - How a few chosen nodes are connected
     - No backbone method: use NetworkX's Steiner tree or shortest paths, as in
       :ref:`workflow-chosen-nodes`.

Other data
~~~~~~~~~~

These need a step or a method of their own first.

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - Your data
     - Start with
   * - Edges with a direction: trade, messages, citations
     - The same methods as above, if the tables below say *yes* under **Directed**. Keep
       the graph directed: the tests then separate what a node sends from what it
       receives. To find flows that are not returned, use
       :func:`~nx_backbone.direction_filter`. See :doc:`directed_graphs`.
   * - Two kinds of nodes: people and events, authors and papers (a
       :term:`two-mode network`)
     - :func:`~nx_backbone.sdsm` in most cases. It projects the network onto one kind
       of node and tests whether two of them share more than their degrees explain. To
       keep both kinds of nodes, or to find a hierarchy, see :ref:`choosing-two-mode`.
   * - Groups of any size that must stay groups: teams, complexes
     - :func:`~nx_backbone.mdl_hypergraph_backbone` to drop groups that others
       already contain or nearly contain;
       :func:`~nx_backbone.statistically_validated_hypergraph` if groups repeat
       and the question is which repeat more often than chance. See
       :doc:`../tutorials/hypergraph_backbone`.
   * - A correlation matrix
     - :func:`~nx_backbone.correlation_filter`, then keep the strongest edges.
       None of the significance tests below applies to correlations: they can be
       negative and do not add up at a node. See :ref:`workflow-correlations`.
       If the problem is indirect edges (A drives B, B drives C, so A and C
       are correlated too), use :func:`~nx_backbone.partial_correlation_filter`;
       it needs several observations per variable
       (:ref:`workflow-partial-correlations`). The tutorial
       :ref:`tutorial-correlation-networks` compares them on simulated series.
   * - Edges without weights
     - :func:`~nx_backbone.lspar`, which keeps the edges with the most shared
       neighbors at every node, and with them groups. To keep the hubs instead,
       use :func:`~nx_backbone.local_degree`. See
       :doc:`../tutorials/unweighted_sparsification`.
   * - A network over time, or several networks of the same nodes
     - If the weights have the same unit, add the networks and go on as below
       (:ref:`workflow-layers`). For questions about time itself, see
       :doc:`temporal`.

Five methods on one network
---------------------------

Each method answers a different question, so each keeps different edges of the same network:

.. method-steps:: compare

The page of each function in the :doc:`API reference <../api/index>` shows its rule in three
drawings, or says it in short.

.. _choosing-two-mode:

Two kinds of nodes
------------------

Decide first whether the backbone should have one kind of node or both.

.. flow-chart:: two-mode

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - The backbone has
     - Start with
   * - One kind of node: who shares more than expected
     - :func:`~nx_backbone.sdsm`. The edges are new: they join two people who go to the
       same events, for example. Which kind you choose matters (:ref:`dataset-sides`).
   * - One kind of node, from general to specific
     - :func:`~nx_backbone.hierarchical_backbone`. Its edges have a direction, such as from
       a committee to its subcommittees. The direction comes from the number of edges of
       each node, so check that it makes sense.
   * - Both kinds, no weights
     - :func:`~nx_backbone.transitivity_filter`. It tests the nodes of one kind and keeps
       those whose neighbors have more in common than chance explains, or with
       ``statistic="closure"`` those whose partners also meet each other. To keep connections
       or cuts instead, use :func:`~nx_backbone.effective_resistance_sparsifier`.
   * - Both kinds, weights that count independent events
     - :func:`~nx_backbone.marginal_likelihood_filter` with ``sides=``, so that its null
       model joins only nodes of different kinds.
   * - Both kinds, other weights
     - :func:`~nx_backbone.disparity_filter`, or a structural method such as
       :func:`~nx_backbone.maximum_spanning_tree_backbone`.

Scores that count shared neighbors, such as :func:`~nx_backbone.jaccard_backbone`, need
``sides=`` here, because a person and an event never share a neighbor. They then find the
edges inside groups (:ref:`two-mode-neighbor-scores`). The tutorial
:doc:`../tutorials/bipartite_backbone` has an example of each row, and
:ref:`a list of the methods that work <two-mode-which-methods>`.

.. _choosing-statistical:

Choosing a statistical method
-----------------------------

A significance test compares each weight with a :term:`null model`, a random version of
the network, so what its :term:`p-value` means depends on that model. Choose the question
first:

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - The question
     - The test
   * - Which edges take an unusually large share of a node's weight?
     - :func:`~nx_backbone.disparity_filter`, the default choice. Rescaling the
       weights changes nothing. It is cautious: on small networks a correction
       for multiple tests often leaves nothing, and then the backbone should
       not be called significant.
   * - Which pairs interact more than their overall activity explains?
     - :func:`~nx_backbone.marginal_likelihood_filter`, if weights count
       independent events. Run :func:`~nx_backbone.check_null` first: if the
       events come in bursts, most of what it keeps can be noise (see below).
   * - The same, but the nodes belong to **known groups** (departments, classes)
     - :func:`~nx_backbone.hypergeometric_filter` with ``groups=``, so that
       edges are not significant just for being inside a group. The groups must
       not come from community detection on the same weights.
   * - The same, but **distance** or another known fact explains part of it
     - :func:`~nx_backbone.covariate_filter`. It needs the value for every pair
       of nodes, and it helps only in dense networks: at a mean degree of 6 it
       was no better than the marginal likelihood filter.
   * - Which flows are **not returned**?
     - :func:`~nx_backbone.direction_filter`, for directed counts. A heavy edge
       that is returned in proportion does not pass.

.. _choosing-sparse:

Is the network sparse?
~~~~~~~~~~~~~~~~~~~~~~

In most networks, most pairs of nodes have no edge at all (they are
:term:`sparse <sparse network>`), and this decides which p-values you can use as they are.

The disparity filter looks only at the edges that exist. The marginal likelihood,
noise-corrected, hypergeometric, covariate and ECM filters give the probability of
a weight over **all pairs of nodes**. In a sparse network an edge is
rare in itself, so nearly every edge gets a small p-value, whatever its weight. In
simulated networks of 150 nodes with nothing to find, ``ecm_pvalue < 0.05`` kept
76% of the edges at a mean degree of 3, and still 19% at a mean degree of 30; the
disparity filter kept 5%.

With these methods, count every pair as a test::

    n = G.number_of_nodes()
    pairs = n * (n - 1) // 2                  # n * (n - 1) if directed
    H = nb.marginal_likelihood_filter(G)
    backbone = nb.threshold_filter(H, "ml_pvalue", 0.05, mtc="bh", n_tests=pairs)

In a dense network this makes little difference. In a sparse one it costs
:term:`power` and can leave nothing; then use the disparity filter instead. The
correction does not repair a null model that does not fit. The tutorial's
section on :ref:`sparse-networks` shows both sides in figures.

.. _choosing-null-fits:

Does the null model fit?
~~~~~~~~~~~~~~~~~~~~~~~~

The marginal likelihood filter assumes that weights count independent events. Few
real counts do: messages come in threads, and people repeat their trips. The table shows
what happens then, for simulated networks of 150 nodes in which 25 edges were made
six times as heavy, with the correction above at 10% (12 networks per number):

.. list-table::
   :header-rows: 1
   :widths: 46 27 27

   * - Weights
     - False edges among those kept, at mean degree 5 / 25
     - Edges kept when nothing was planted
   * - Independent events (Poisson): the null fits
     - 2% / 2%
     - 0% / 0%
   * - Events in bursts (negative binomial)
     - 7% / 67%
     - 0% / 2%
   * - Weights unrelated to how active the nodes are (geometric)
     - 85% / 94%
     - 39% / 22%

The disparity filter, corrected over the edges at the same 10%, kept 0% to 9%
false edges in all six settings, but found only 1% to 26% of the heavy ones. Check
the null with :func:`~nx_backbone.check_null` (:ref:`check-null`), and use the test with
more power only if the null fits.
:ref:`cv-null` works through an example where it does not, and shows that
``covariate_filter(G, {})``, which estimates how much the events come in bursts, then
keeps almost nothing: neither the noise nor the planted edges.

When another test is better
~~~~~~~~~~~~~~~~~~~~~~~~~~~

- **Only the order of the weights means something** (ratings, ranks):
  :func:`~nx_backbone.lans_filter`. The heaviest edge of every node has a p-value
  of 0, so it is always kept, signal or not.
- **Some nodes have few edges for their strength**, and the network as a whole is dense:
  :func:`~nx_backbone.ecm_filter`, whose null also keeps the degrees.
- **You want the size of the effect, not only a p-value**:
  :func:`~nx_backbone.noise_corrected_filter`, which adds a lift score with a
  standard deviation. Its p-value is that of the marginal likelihood null.
- **The disparity null is too strict or too lenient for your weights**:
  ``disparity_filter(a=...)`` for any weights or
  :func:`~nx_backbone.polya_filter` for counts; see :doc:`weight_transforms`.
- **You trust only extreme edges**: :func:`~nx_backbone.gloss_filter`, which kept
  the fewest edges in the comparison of Yassin et al. (2025).
- **Edges matter as steps of short paths**, not for their weight alone:
  :func:`~nx_backbone.glab_filter` tests each edge's share of its nodes' shortest
  paths.

The tutorial :ref:`tutorial-statistical-nulls` runs several of them on one network
and shows what each choice does. If you already know why some edges are heavy, such as
groups or distance, :ref:`tutorial-adapting-nulls` shows how to build that into the null
model.

.. _choosing-survive:

What must survive?
------------------

Every sparser network keeps some properties and loses others. Each of these methods is
made to keep a certain property. None of them tests significance or separates signal
from noise. :doc:`/auto_examples/what_survives/plot_what_survives` measures how well they
do it, compared with keeping the heaviest edges. If particular edges must stay, no method
does that for you: :ref:`workflow-required-edges` shows how to check and add them.

.. list-table::
   :header-rows: 1
   :widths: 27 73

   * - Must survive
     - Use
   * - Every shortest-path distance
     - :func:`~nx_backbone.metric_backbone`. Often it keeps many edges.
       :func:`~nx_backbone.spanner_backbone` keeps fewer and lets distances grow,
       by a factor of at most ``stretch``.
   * - Connections, with the fewest edges
     - :func:`~nx_backbone.maximum_spanning_tree_backbone`. If tied weights leave
       a choice between trees, :func:`~nx_backbone.ultrametric_backbone` keeps the
       edges of all of them. In a dense network,
       :func:`~nx_backbone.orthogonal_mst_backbone` adds further trees, and with
       them loops, as long as they shorten paths by more than they cost.
   * - Diffusion and random walks
     - :func:`~nx_backbone.adaptive_flow_backbone`, for up to about 1,000 nodes.
       It did better than the other methods tried at an equal number of edges.
   * - Cuts, in a dense network that is too large to compute with
     - :func:`~nx_backbone.effective_resistance_sparsifier`. **Use its new
       weights**, stored in ``"resistance_weight"``: with the old ones,
       cuts, totals and node strengths come out too small. It draws edges at random, so set ``seed``. A sparse
       network has too few edges to spare.
   * - Components, and the holes around empty regions
     - :func:`~nx_backbone.edge_collapse_backbone`. Every dense group shrinks to
       almost a tree, so do not use it before community detection.
   * - Dense, strong cores
     - :func:`~nx_backbone.s_core_backbone`, which drops the nodes outside them.
   * - Every node's strongest edges
     - :func:`~nx_backbone.strongest_n_ties`. ``rule="both"`` keeps only edges that
       are strong for both ends, and can leave nodes alone;
       :func:`~nx_backbone.local_scaling_backbone` is the version with a score
       that you can cut anywhere.
   * - A hierarchy, or the circulation, in a directed flow
     - :func:`~nx_backbone.hodge_decomposition`, which separates the two. Only the
       net flow of each pair counts.
   * - A planar graph, as is usual for correlations
     - :func:`~nx_backbone.triangulated_maximally_filtered_graph` for a full
       matrix; :func:`~nx_backbone.planar_maximally_filtered_graph` if many pairs
       have no edge, where it keeps more weight.

.. _choosing-size:

How many edges to keep
----------------------

The table lists what can set the size of a backbone. Say which one you used.
:doc:`/auto_examples/backbone_size/plot_backbone_size` tries them all on one
network, and on networks with nothing to find.

.. list-table::
   :header-rows: 1
   :widths: 27 73

   * - The size follows from
     - What you can say about the result
   * - A significance level
     - :func:`~nx_backbone.threshold_filter` with a level and a correction
       (``mtc=``) fixed before you look. Only this one is about error rates.
   * - Connectivity
     - :func:`~nx_backbone.select_threshold` finds the strictest cutoff that keeps
       the largest component together. It is **not** a significance level, even
       when it is applied to p-values.
   * - The weights themselves
     - :func:`~nx_backbone.mdl_backbone` keeps the split into strong and weak edges
       that describes the weights in the fewest bits, and nothing if the weights
       are too similar. It needs counts and more than a few edges per node.
       :func:`~nx_backbone.multiple_linkage_analysis` chooses the number of
       dominant edges of each node, and always keeps at least one.
   * - A share that you choose
     - :func:`~nx_backbone.fraction_filter`. Use it to compare methods at equal
       size, or when a later step can only handle so many edges.

To see which kept edges hang on a few events, use
:func:`~nx_backbone.bootstrap_support`.

.. _empty-or-full:

My backbone is empty, or keeps almost everything
------------------------------------------------

First print ``backbone.number_of_edges()``. Nodes without edges stay in the graph, so a
backbone can have many nodes and still be empty. The numbers below are for
*Les Misérables* (77 nodes, 254 edges).

It is empty, or almost
~~~~~~~~~~~~~~~~~~~~~~

- **The correction is stricter than your data allow.** The disparity filter keeps 9
  edges at 0.05, and none with ``mtc="bh"``, so no edge stands out
  enough to be called significant. You can report the backbone without a correction as a
  description, or use a method that makes no claim about significance, such as
  :func:`~nx_backbone.fraction_filter`.
- **The nodes have few edges.** For the disparity filter, an edge must carry 95% of the
  weight of a node with two edges to pass at 0.05, 78% with three edges, and 53% with
  five. A node with one edge says nothing. If most nodes have only a few edges, choose a
  method from `What must survive?`_ instead.
- **The weights are shares or have a large unit.** Tests for counts read a weight of 0.2
  as a fifth of an event, so nothing can stand out. Give them the counts, or use the
  disparity filter, which does not depend on the unit (:doc:`weight_transforms`).
- **There were too few simulations.** The p-values of :func:`~nx_backbone.fdsm` cannot be
  smaller than ``1 / (trials + 1)``. A warning says how many trials you need.

It keeps almost everything
~~~~~~~~~~~~~~~~~~~~~~~~~~

- **The weights are not counts, or their unit is small.** Seconds instead of minutes
  look like sixty times as many events. With all weights multiplied by 60, the marginal
  likelihood filter keeps 224 edges instead of 24. Pass ``unit=60``, and it is 24
  again.
- **Only the edges were counted as tests.** For the tests about all pairs of nodes, set
  ``n_tests`` to the number of pairs (:ref:`choosing-sparse`).
- **The null model does not fit,** for example because events come in bursts. Check it
  with :func:`~nx_backbone.check_null` (:ref:`choosing-null-fits`).
- **The method does not aim for a small network.** The metric backbone keeps
  every edge on a shortest path, here 163 of 254. :func:`~nx_backbone.spanner_backbone`
  keeps 86.
- **A score was cut on the wrong side.** Small p-values and distances are strong; for
  scores such as ``"jaccard"`` or ``"salience"``, high is strong. Use ``mode="above"``
  in :func:`~nx_backbone.threshold_filter`, or ``ascending=False`` in
  :func:`~nx_backbone.fraction_filter`. :ref:`score-attributes` lists every score.

It falls into pieces
~~~~~~~~~~~~~~~~~~~~

Significance tests do not promise a connected backbone. If you need one, add the edges
of a maximum spanning tree. They are there for the connection, not because they are
significant, so say so when you report the backbone::

    tree = nb.boolean_filter(nb.maximum_spanning_tree_backbone(G), "mst_keep")
    connected = nx.compose(tree, backbone)

The 24 edges of the marginal likelihood filter then become 81.

Method comparison table
-----------------------

The tables list all methods by what they keep. **Weights** says what a method
reads from them: *any* positive weights, where a change of unit leaves the order
of the edges as it is; *counts* of events, where it does not (see ``unit=`` in
:doc:`weight_transforms`); only their *order*; or *none*. **Connected** says whether nodes that are connected
in the network always stay connected. :doc:`workflow` names the attribute that
each method adds.

Most of these methods also work in a network with two kinds of nodes, such as people and
events, without a projection. Tests for counts and scores that count shared neighbors need
the argument ``sides=`` there. :ref:`two-mode-which-methods` goes through all of them.

.. csv-table:: Edges that stand out from a null model or from the other weights
   :header: Method, Keeps, Weights, Directed, Connected
   :widths: 34, 36, 10, 10, 10

   :func:`~nx_backbone.disparity_filter`, "large shares of a node's strength", any, yes, no
   :func:`~nx_backbone.polya_filter`, "the same, for counts that attract more of themselves", counts, yes, no
   :func:`~nx_backbone.lans_filter`, "edges near the top of a node's ranking", order, yes, no
   :func:`~nx_backbone.marginal_likelihood_filter`, "more events than activity explains", counts, yes, no
   :func:`~nx_backbone.noise_corrected_filter`, "the same, with a lift score", counts, yes, no
   :func:`~nx_backbone.hypergeometric_filter`, "the same, given known groups", counts, yes, no
   :func:`~nx_backbone.covariate_filter`, "the same, given distance or other covariates", counts, yes, no
   :func:`~nx_backbone.ecm_filter`, "the same, given the degrees too", counts, yes, no
   :func:`~nx_backbone.gloss_filter`, "weights that are extreme given all weights in the network", any, yes, no
   :func:`~nx_backbone.direction_filter`, "flows that are not returned", counts, only, no
   :func:`~nx_backbone.glab_filter`, "large shares of a node's shortest paths", any, yes, no
   :func:`~nx_backbone.multiple_linkage_analysis`, "each node's dominant edges", any, yes, no
   :func:`~nx_backbone.mdl_backbone`, "the heavy side of the shortest description", counts, yes, no

.. csv-table:: The strongest edges or nodes
   :header: Method, Keeps, Weights, Directed, Connected
   :widths: 34, 36, 10, 10, 10

   :func:`~nx_backbone.global_threshold_filter`, "weights above a cutoff", any, yes, no
   :func:`~nx_backbone.global_sparsification`, "a share of all edges", order, yes, no
   :func:`~nx_backbone.strongest_n_ties`, "each node's top edges", order, yes, no
   :func:`~nx_backbone.primary_linkage_analysis`, "each node's strongest edge", order, yes, no
   :func:`~nx_backbone.local_scaling_backbone`, "edges that are strong for both ends", any, yes, no
   :func:`~nx_backbone.doubly_stochastic_filter`, "edges that are strong once all nodes have equal strength", any, no, no
   :func:`~nx_backbone.h_backbone`, "the heaviest edges and the main bridges", counts, no, no
   :func:`~nx_backbone.s_core_backbone`, "nodes that hold together strongly", any, yes, no
   :func:`~nx_backbone.node_degree_filter`, "nodes with enough edges", none, yes, no
   :func:`~nx_backbone.modularity_backbone`, "nodes that shape the communities", any, no, no

.. csv-table:: Edges that preserve a property
   :header: Method, Keeps, Weights, Directed, Connected
   :widths: 34, 36, 10, 10, 10

   :func:`~nx_backbone.metric_backbone`, "all shortest-path distances", any, no, yes
   :func:`~nx_backbone.spanner_backbone`, "distances, up to a factor", any, yes, yes
   :func:`~nx_backbone.high_salience_skeleton`, "edges on the shortest paths of most nodes", any, no, no
   :func:`~nx_backbone.edge_betweenness_filter`, "edges on the most shortest paths", any, yes, no
   :func:`~nx_backbone.maximum_spanning_tree_backbone`, "one strongest tree", order, no, yes
   :func:`~nx_backbone.ultrametric_backbone`, "all strongest trees", order, no, yes
   :func:`~nx_backbone.orthogonal_mst_backbone`, "several trees that share no edge", any, no, yes
   :func:`~nx_backbone.planar_maximally_filtered_graph`, "strong edges, planar", order, no, yes
   :func:`~nx_backbone.triangulated_maximally_filtered_graph`, "strong triangles, planar", any, no, no
   :func:`~nx_backbone.adaptive_flow_backbone`, "transport between all pairs", any, no, yes
   :func:`~nx_backbone.effective_resistance_sparsifier`, "cuts, with new weights", any, no, no
   :func:`~nx_backbone.edge_collapse_backbone`, "components and holes", order, no, yes
   :func:`~nx_backbone.hodge_decomposition`, "hierarchy or circulation", any, only, no

.. csv-table:: Edges that the network around them supports
   :header: Method, Keeps, Weights, Directed, Connected
   :widths: 34, 36, 10, 10, 10

   :func:`~nx_backbone.jaccard_backbone`, "edges between nodes with the same neighbors; other scores vary this idea, see :doc:`../tutorials/proximity_scoring`", none, yes, no
   :func:`~nx_backbone.ricci_curvature_backbone`, "edges between neighborhoods that are close", none, no, no
   :func:`~nx_backbone.link_reliability`, "edges that a model of groups explains", none, no, no
   :func:`~nx_backbone.lspar`, "each node's edges with the most shared neighbors", none, no, no
   :func:`~nx_backbone.local_degree`, "each node's edges to hubs", none, no, no
   :func:`~nx_backbone.sparsify`, "the framework behind these two; ``umst=True`` keeps it connected, ``weight=`` ranks by weight", none or order, no, no

.. csv-table:: Two-mode networks and hypergraphs
   :header: Method, Keeps
   :widths: 40, 60

   :func:`~nx_backbone.sdsm`, "pairs that share more than both sets of degrees explain; no simulation, so start here"
   :func:`~nx_backbone.fdsm`, "the same with the degrees fixed exactly; simulated, so slower and with a floor under the p-values"
   :func:`~nx_backbone.fixedrow`, "the same, given only the degrees of the nodes you keep (:func:`~nx_backbone.fixedcol`: only the others; :func:`~nx_backbone.fixedfill`: only the number of edges)"
   :func:`~nx_backbone.transitivity_filter`, "nodes whose neighbors have more in common than their degrees explain, with their edges; no projection, so both kinds of nodes stay"
   :func:`~nx_backbone.hierarchical_backbone`, "directed edges from general to specific nodes of one kind, such as from a committee to its subcommittees"
   :func:`~nx_backbone.mdl_hypergraph_backbone`, "groups from which the rest can be described (:func:`~nx_backbone.local_mdl_hypergraph_backbone`: node by node, usually more of them)"
   :func:`~nx_backbone.maximal_hyperedges`, "groups that no other group contains"
   :func:`~nx_backbone.statistically_validated_hypergraph`, "groups that repeat more often than chance"
   :func:`~nx_backbone.hypergraph_resistance_sparsifier`, "cuts, in a hypergraph too large to compute with; use its new weights"
