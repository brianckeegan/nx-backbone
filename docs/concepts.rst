.. _concepts:

Concepts and Glossary
=====================

What a backbone is, how and why the methods differ, and what a p-value of an edge does
and does not say. The :ref:`glossary` at the end has the words in one or two sentences
each. To pick a method, go to :doc:`user_guide/choosing_method`.

What is backbone extraction?
----------------------------

Real networks are often too dense to read and too noisy to trust edge by edge. A
backbone is a sparser network that keeps the edges that matter for a purpose. Choose
the purpose first: the edges that are heavier than chance, the edges that keep
distances short, and the edges inside groups are three different sets.

.. _score-then-filter:

Score, then filter
------------------

Almost every method works in two steps:

1. **Score.** The method returns a copy of the graph in which every edge has a new
   attribute: a p-value, a similarity, or a flag that says whether to keep it.
2. **Filter.** A function from :mod:`~nx_backbone.filters` keeps the edges that pass.

::

    H = nb.disparity_filter(G)                                  # adds "disparity_pvalue"
    backbone = nb.threshold_filter(H, "disparity_pvalue", 0.05)

    H = nb.metric_backbone(G)                                   # adds "metric_keep"
    backbone = nb.boolean_filter(H, "metric_keep")

Because the scores stay on the graph, you can try another cutoff without computing
them again, and see how close a call each edge was. :doc:`user_guide/workflow` lists
the attribute of every method.

.. _reading-pvalues:

Reading the p-value of an edge
------------------------------

**It depends on the null model.** A :term:`null model` is a random
version of the network that keeps some of its features. The p-value says how often this
randomness alone gives a weight at least as large. An edge can be significant under one
null and not under another without contradiction.

**Hundreds of edges mean hundreds of tests.** At 0.05, one edge in twenty can pass by
chance. Correct with the ``mtc`` argument of :func:`~nx_backbone.threshold_filter` or
with :func:`~nx_backbone.adjust_pvalues`.

**In a sparse network, some p-values are small because the edge exists.** Most real
networks are :term:`sparse <sparse network>`. Tests that spread weight over all pairs of
nodes, such as the marginal likelihood filter, then need a stricter correction;
:ref:`choosing-sparse` says which tests, why, and how. The disparity filter looks only at
the edges that exist and does not need it.

**The null may not fit.** Many tests treat weights as counts of
independent events. Counts that come in bursts vary more, and then noise passes the
test (:ref:`choosing-null-fits`). :func:`~nx_backbone.check_null` compares the network
with simulations of the null.

**For counts, the unit changes the result.** The count models give different results for
hours and for minutes, or for trips and for passengers. Set the weight of one event with
``unit=``. The disparity filter depends only on shares.
:doc:`user_guide/weight_transforms` lists what rescaling and transforming weights does to
each method.

**Weak edges can be findings too.** With ``signed=True``, most of the tests also find edges
that are weaker than expected:
:doc:`/auto_examples/directed_signed/plot_directed_signed`.

**A cutoff that comes from somewhere else is not a level.** A share of edges to keep, or
the cutoff that :func:`~nx_backbone.select_threshold` finds from connectivity, says
nothing about error rates, even when it is applied to p-values.

The kinds of methods
--------------------

Is this weight more than chance?
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The :mod:`~nx_backbone.statistical` methods compare each weight with a
null model. An edge with a small p-value is hard to explain by the features that the null
keeps, so these features decide what the p-value means:

- **How one node divides its weight**, edge by edge.
  :func:`~nx_backbone.disparity_filter` (Serrano et al., 2009) assumes a random
  division, :func:`~nx_backbone.polya_filter` (Marcaccioli & Livan, 2019) one in
  which weight attracts weight, and :func:`~nx_backbone.lans_filter` (Foti et al.,
  2011) compares each edge with the node's other edges.
- **How active the two nodes are.** In
  :func:`~nx_backbone.marginal_likelihood_filter` (Dianati, 2016) and
  :func:`~nx_backbone.noise_corrected_filter` (Coscia & Neffke, 2017), events pick
  their nodes at random, in proportion to their :term:`strengths <strength>`.
  :func:`~nx_backbone.ecm_filter` (Gemmetto et al., 2017) also keeps the :term:`degrees <degree>`.
- **What else you know about the pair**: its groups, in
  :func:`~nx_backbone.hypergeometric_filter` (Casiraghi et al., 2017), or facts such
  as distance, in :func:`~nx_backbone.covariate_filter`, whose null is a construction
  of this package.
- **All edges and all weights**, in :func:`~nx_backbone.gloss_filter` (Radicchi et
  al., 2011), which keeps the edges and draws each weight from all the weights.
- **The total of a pair**, in :func:`~nx_backbone.direction_filter`, which tests how it
  is split between the two directions.

:func:`~nx_backbone.glab_filter` (Zhang et al., 2014), in
:mod:`~nx_backbone.hybrid`, tests an edge's share of the shortest paths instead of its
share of the weight.

Two methods in the module are not tests. They choose which edges of a node to keep
from its weights alone, without a significance level:
:func:`~nx_backbone.multiple_linkage_analysis` (Van Nuffel, 2007) compares them with
ideal profiles such as "two equal edges", and :func:`~nx_backbone.mdl_backbone`
(Kirkley, 2025) looks for the split into strong and weak edges that takes the fewest
bits to describe.

What must the smaller network preserve?
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The :mod:`~nx_backbone.structural` methods use no null model. Each keeps a property
of the network, whatever the noise in it:

- the strongest edges, of the network or of each node
  (:func:`~nx_backbone.global_threshold_filter`,
  :func:`~nx_backbone.global_sparsification`, :func:`~nx_backbone.strongest_n_ties`,
  :func:`~nx_backbone.primary_linkage_analysis`), or edges that are strong on the
  scale of their nodes (:func:`~nx_backbone.local_scaling_backbone`,
  :func:`~nx_backbone.doubly_stochastic_filter`);
- distances, exactly or up to a factor (:func:`~nx_backbone.metric_backbone`,
  :func:`~nx_backbone.spanner_backbone`), or the edges that short paths use most
  (:func:`~nx_backbone.high_salience_skeleton`,
  :func:`~nx_backbone.edge_betweenness_filter`);
- connections (:func:`~nx_backbone.maximum_spanning_tree_backbone`,
  :func:`~nx_backbone.ultrametric_backbone`,
  :func:`~nx_backbone.orthogonal_mst_backbone`), if wanted in a planar graph
  (:func:`~nx_backbone.planar_maximally_filtered_graph`,
  :func:`~nx_backbone.triangulated_maximally_filtered_graph`);
- diffusion (:func:`~nx_backbone.adaptive_flow_backbone`) or
  :term:`cuts <cut>` (:func:`~nx_backbone.effective_resistance_sparsifier`, which gives the kept edges
  new weights);
- components and holes (:func:`~nx_backbone.edge_collapse_backbone`);
- important nodes and the edges among them (:func:`~nx_backbone.s_core_backbone`,
  :func:`~nx_backbone.node_degree_filter`,
  :func:`~nx_backbone.modularity_backbone`), or heavy edges and bridges
  (:func:`~nx_backbone.h_backbone`);
- the hierarchy or the circulation in a directed flow
  (:func:`~nx_backbone.hodge_decomposition`).

Does the network around an edge support it?
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The :mod:`~nx_backbone.proximity` methods look at edges and, by default, not at weights. Most, such as
:func:`~nx_backbone.jaccard_backbone` and :func:`~nx_backbone.adamic_adar_index`, count
the neighbors that two linked nodes share: many inside a group, few on a :term:`bridge`.
:func:`~nx_backbone.ricci_curvature_backbone` also uses neighbors that are linked to
each other. :func:`~nx_backbone.link_reliability` (Guimerà & Sales-Pardo, 2009) estimates
how likely the edge is under models that divide the whole network into groups, so it also
works where linked nodes share no neighbors, as in two-mode networks.

For networks without weights, :mod:`~nx_backbone.unweighted` turns such scores into
backbones node by node: :func:`~nx_backbone.lspar` (Satuluri et al., 2011) favors edges
with many shared neighbors, :func:`~nx_backbone.local_degree` (Hamann et al., 2016)
edges to hubs, and :func:`~nx_backbone.sparsify` is the framework behind both.

Networks of people and events, and of groups
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

In a :term:`two-mode network`, people attend events or authors write papers. Projecting
it onto the people links everyone who shared an event, which makes a dense network
in which active people are linked to nearly all. The :mod:`~nx_backbone.bipartite`
methods test each pair against random two-mode networks.
:func:`~nx_backbone.sdsm` (Neal, 2014) keeps both sets of degrees on average and
needs no simulation; :func:`~nx_backbone.fdsm` (Neal et al., 2021) keeps them
exactly, by simulation; :func:`~nx_backbone.fixedrow`,
:func:`~nx_backbone.fixedcol` and :func:`~nx_backbone.fixedfill` keep less.

:func:`~nx_backbone.transitivity_filter` (Ramirez et al., 2026) needs no projection. It
tests one kind of node: do the neighbors of a node have more in common than in random
two-mode networks with the same degrees? The nodes that pass stay, with their edges, and
the result still has both kinds. With ``statistic="closure"`` the question is whether two
partners of a node also meet without it, in another place (Opsahl, 2013).

:func:`~nx_backbone.hierarchical_backbone` (Jo et al., 2020) finds an order. If nearly every
paper on optics is also on physics, but not the reverse, it draws an edge from physics to
optics. The result is a directed graph on one kind of node.

A **hypergraph** keeps the groups themselves instead of turning them into pairs. The
:mod:`~nx_backbone.hypergraph` methods return some of the groups:

- those from which the others can be described
  (:func:`~nx_backbone.mdl_hypergraph_backbone`, and node by node
  :func:`~nx_backbone.local_mdl_hypergraph_backbone`; Kirkley et al., 2026);
- those that repeat more often than chance
  (:func:`~nx_backbone.statistically_validated_hypergraph`,
  :func:`~nx_backbone.statistically_validated_cores`; Musciotto et al., 2021);
- a reweighted sample that preserves cuts
  (:func:`~nx_backbone.hypergraph_resistance_sparsifier`; Lee, 2023).

Their result is an object with the kept groups, not a graph, so the filters above do
not apply to it. :mod:`~nx_backbone.hypergraph_io` exchanges hypergraphs with other
libraries.

Networks over time
------------------

The :mod:`~nx_backbone.temporal` module takes snapshots, timestamped events, or spans with
a start and an end; :doc:`user_guide/temporal` shows each form and how to convert them.

.. _temporal-eligibility:

Presence and eligible steps
^^^^^^^^^^^^^^^^^^^^^^^^^^^

The temporal backbone scores (:func:`~nx_backbone.observation_fraction`,
:func:`~nx_backbone.persistence`,
:func:`~nx_backbone.backbone_stability`,
:func:`~nx_backbone.weight_trend`,
:func:`~nx_backbone.edge_persistence_hmm` and
:func:`~nx_backbone.kalman_backbone`) work on steps: the snapshots, or the
bins of width ``freq`` that events and spans fall into. A node is **present**
in a step if it is in that snapshot (isolated or not); after binning, only if
it has an event or span in that step. An edge that is missing from a step
means one of two things:

- both endpoints are present, so the edge could have been seen and was not:
  an **observed zero** (weight 0);
- an endpoint is absent, so nothing is known about the edge in that step.

An edge's **eligible steps** are the steps in which both of its endpoints are
present. The scores count only those, so a node that joins late is not
penalized for the steps before it existed. In this example ``"c"`` joins at
step 2:

.. code-block:: python

    >>> import networkx as nx
    >>> import nx_backbone as nb
    >>> S = [
    ...     nx.Graph([("a", "b")]),
    ...     nx.Graph([("a", "b")]),
    ...     nx.Graph([("b", "c")]),
    ...     nx.Graph([("a", "b"), ("b", "c")]),
    ... ]
    >>> S[2].add_node("a")  # present at step 2, without edges
    >>> H = nb.observation_fraction(S)
    >>> H["a"]["b"]["obs_fraction"], H["a"]["b"]["n_eligible"]
    (0.75, 4)
    >>> H["b"]["c"]["obs_fraction"], H["b"]["c"]["n_eligible"]
    (1.0, 2)

``("a", "b")`` is missing at step 2 while both endpoints are present, an
observed zero, so it is seen in 3 of 4 eligible steps. ``("b", "c")`` is
eligible only from step 2, when ``"c"`` joins, and is seen in both of those
steps. Counting all four steps would give it 0.5 and treat the steps before
``"c"`` existed as evidence against the edge. A node that leaves early is
handled the same way: its edges are unknown, not zero, after it leaves.

Each score returns one static graph, the union of the observed edges with
score attributes (and ``H.graph["temporal"]``, which records the steps and
parameters), so the score-then-filter pattern applies unchanged. See
the :doc:`tutorials/temporal_backbones` tutorial.

After the backbone
------------------

:mod:`~nx_backbone.measures` answers questions about a result:

- **What did it keep?** :func:`~nx_backbone.compare_backbones` puts the shares of nodes,
  edges and weight side by side, along with any measure you add, such as
  :func:`~nx_backbone.reachability` or the change in the degree distribution
  (:func:`~nx_backbone.ks_degree`).
- **Which edges hang on a few events?** :func:`~nx_backbone.bootstrap_support`.
- **Does the null model resemble the network?** :func:`~nx_backbone.check_null`.
- **Is the backbone related to another network?** :func:`~nx_backbone.qap_test`, for a
  network measured independently, never for two backbones of the same graph.

:doc:`user_guide/evaluation` explains them, and
:func:`~nx_backbone.describe_backbone` writes the methods paragraph.

.. _glossary:

Glossary
--------

The words that this and the other pages use.

.. glossary::
   :sorted:

   agent
   artifact
      The two kinds of nodes of a :term:`two-mode network`. The agents, for example
      people, are the ones you want to link; the artifacts, for example events, are what
      they share.

   backbone
      A network with fewer edges that keeps the ones that matter for a question. See
      `What is backbone extraction?`_

   bridge
      An edge between two groups that have few other edges between them.

   component
      A set of nodes that can all reach each other along edges, and no others.

   correction for multiple tests
      Many tests give some small :term:`p-values <p-value>` by chance. A correction makes
      the cutoff stricter to allow for that. It is the argument ``mtc``:
      ``"bh"`` limits the :term:`false discovery rate`; ``"bonferroni"`` and ``"holm"``
      are stricter, and limit the risk of even one false edge.

   cut
      The total weight of the edges between two parts of a network, for some division of
      its nodes into two.

   degree
      The number of edges of a node.

   eligible step
      In a network over time, a step in which an edge could have been seen. See
      :ref:`temporal-eligibility`.

   event
      In a network over time, one edge at one moment, such as a message. More generally,
      whatever a count counts: a trip, a meeting, a shared paper.

   false discovery rate
      The share of false edges to expect among the edges you keep. With ``mtc="bh"`` and
      a cutoff of 0.05 it is at most 5% on average, if the :term:`null model` fits.

   filter
      The second step of making a backbone: a function that keeps the edges whose
      :term:`score` passes. In the names of some methods, such as
      :func:`~nx_backbone.disparity_filter`, the word stands for the first step.

   flag
      A score with two values, ``True`` for the edges to keep. Its name ends in
      ``_keep``.

   hypergraph
      A network of groups of any size instead of pairs. Each group is a *hyperedge*.

   null model
      A random version of the network that keeps some of its features, such as how
      active each node is. See :ref:`reading-pvalues`.

   p-value
      The probability of a weight at least this large under the :term:`null model`. It is
      not the probability that the edge is real or false. See :ref:`reading-pvalues`.

   power
      The chance that a test finds an edge that does stand out.

   projection
      The network of one kind of node of a :term:`two-mode network`: two people are linked
      if they went to the same event.

   score
      The number that a method puts on every edge: a :term:`p-value`, a similarity, or a
      :term:`flag`. :ref:`score-attributes` lists the score of each method.

   signed backbone
      A backbone of edges that are stronger than expected (``+1``) and edges that are
      weaker (``-1``). See
      :doc:`/auto_examples/directed_signed/plot_directed_signed`.

   significance level
      The cutoff for a :term:`p-value`, also called alpha and often 0.05. It is chosen
      before looking at the result.

   snapshot
      In a network over time, the graph of one step, such as a day or a year.

   span
      In a network over time, an edge that lasts from a start to an end.

   spanning tree
      The fewest edges that keep a connected network connected. The *maximum* spanning
      tree has the heaviest such edges.

   sparse network
      A network in which most pairs of nodes have no edge. Most real networks are sparse.

   strength
      The sum of the weights of a node's edges.

   two-mode network
      A network with two kinds of nodes and edges only between the kinds, such as people
      and events. Also called *bipartite*.

   unit
      What a weight of 1 stands for: a trip or a passenger, a minute or an hour. Tests for
      counts depend on it. See :doc:`user_guide/weight_transforms`.
