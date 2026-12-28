Concepts
========

What a backbone is, how the methods differ, and what a p-value of an edge does and
does not say. To pick a method, go to :doc:`user_guide/choosing_method`.

What is backbone extraction?
----------------------------

Real networks are often too dense to read and too noisy to trust edge by edge. A
backbone is a sparser network that keeps the edges that matter for a purpose. The
purpose comes first: the edges that are heavier than chance, the edges that keep
distances short, and the edges inside groups are three different sets, and no
method finds "the" backbone.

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

The kinds of methods
--------------------

Is this weight more than chance?
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The :mod:`~nx_backbone.statistical` methods compare each weight with a
:term:`null model`: a random version of the network that keeps some of its features. An edge with a small
p-value is hard to explain by those features alone. What the null keeps decides what
the p-value means:

- **How one node divides its weight**, link by link.
  :func:`~nx_backbone.disparity_filter` (Serrano et al., 2009) assumes a random
  division, :func:`~nx_backbone.polya_filter` (Marcaccioli & Livan, 2019) one in
  which weight attracts weight, and :func:`~nx_backbone.lans_filter` (Foti et al.,
  2011) compares each link with the node's other links.
- **How active the two nodes are.** In
  :func:`~nx_backbone.marginal_likelihood_filter` (Dianati, 2016) and
  :func:`~nx_backbone.noise_corrected_filter` (Coscia & Neffke, 2017), events pick
  their nodes at random, in proportion to their :term:`strengths <strength>`.
  :func:`~nx_backbone.ecm_filter` (Gemmetto et al., 2017) also keeps the :term:`degrees <degree>`.
- **What else you know about the pair**: its groups, in
  :func:`~nx_backbone.hypergeometric_filter` (Casiraghi et al., 2017), or facts such
  as distance, in :func:`~nx_backbone.covariate_filter`, whose null is a construction
  of this package.
- **All links and all weights**, in :func:`~nx_backbone.gloss_filter` (Radicchi et
  al., 2011), which keeps the links and draws each weight from all the weights.
- **The total of a pair**, in :func:`~nx_backbone.direction_filter`: how is it split
  between the two directions?

:func:`~nx_backbone.glab_filter` (Zhang et al., 2014), in
:mod:`~nx_backbone.hybrid`, tests an edge's share of the shortest paths instead of its
share of the weight.

Two methods in the module are not tests. They choose which links of a node to keep
from its weights alone, without a significance level:
:func:`~nx_backbone.multiple_linkage_analysis` (Van Nuffel, 2007) compares them with
ideal profiles such as "two equal links", and :func:`~nx_backbone.mdl_backbone`
(Kirkley, 2025) looks for the split into strong and weak links that takes the fewest
bits to describe.

What must the smaller network preserve?
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The :mod:`~nx_backbone.structural` methods use no null model. Each keeps a property
of the network, whatever the noise in it:

- the strongest ties, of the network or of each node
  (:func:`~nx_backbone.global_threshold_filter`,
  :func:`~nx_backbone.global_sparsification`, :func:`~nx_backbone.strongest_n_ties`,
  :func:`~nx_backbone.primary_linkage_analysis`), or ties that are strong on the
  scale of their nodes (:func:`~nx_backbone.local_scaling_backbone`,
  :func:`~nx_backbone.doubly_stochastic_filter`);
- distances, exactly or up to a factor (:func:`~nx_backbone.metric_backbone`,
  :func:`~nx_backbone.spanner_backbone`), or the links that short paths use most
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
  :func:`~nx_backbone.modularity_backbone`), or heavy links and bridges
  (:func:`~nx_backbone.h_backbone`);
- the hierarchy or the circulation in a directed flow
  (:func:`~nx_backbone.hodge_decomposition`).

Does the network around an edge support it?
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The :mod:`~nx_backbone.proximity` methods look at links, not weights. Most, such as
:func:`~nx_backbone.jaccard_backbone` and :func:`~nx_backbone.adamic_adar_index`, count
the neighbors that two linked nodes share: many inside a group, few on a :term:`bridge`.
:func:`~nx_backbone.ricci_curvature_backbone` also sees neighbors that are linked to
each other. :func:`~nx_backbone.link_reliability` (Guimerà & Sales-Pardo, 2009) asks how
likely the link is under models that divide the whole network into groups, so it also
works where linked nodes share no neighbors, as in two-mode networks.

For networks without weights, :mod:`~nx_backbone.unweighted` turns such scores into
backbones node by node: :func:`~nx_backbone.lspar` (Satuluri et al., 2011) favors links
with many shared neighbors, :func:`~nx_backbone.local_degree` (Hamann et al., 2016)
links to hubs, and :func:`~nx_backbone.sparsify` is the framework behind both.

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

.. _reading-pvalues:

Reading the p-value of an edge
------------------------------

**It answers one question, that of the null model.** An edge can be significant under
one null and not under another without contradiction.

**Hundreds of edges mean hundreds of tests.** At 0.05, one edge in twenty can pass by
chance. Correct with the ``mtc`` argument of :func:`~nx_backbone.threshold_filter` or
with :func:`~nx_backbone.adjust_pvalues`.

**In a sparse network, some p-values are small because the edge exists.** Most real
networks are :term:`sparse <sparse network>`. The null
models of ``marginal_likelihood_filter``, ``noise_corrected_filter``,
``hypergeometric_filter``, ``covariate_filter`` and ``ecm_filter`` spread weight over
all pairs of nodes, most of which have no edge. Count every pair as a test with
``n_tests=``, or use the disparity filter, which looks only at the links that exist.
:ref:`choosing-sparse` has an example and the numbers.

**It is only as good as the null.** These filters treat weights as counts of
independent events. Counts that come in bursts vary more, and then noise passes the
test (:ref:`choosing-null-fits`). :func:`~nx_backbone.check_null` compares the network
with simulations of the null.

**The unit matters for counts.** Hours or minutes, trips or passengers: the count models
give different results. Set the weight of one event with ``unit=``. The disparity
filter depends only on shares. :doc:`user_guide/weight_transforms` lists what
rescaling and transforming weights does to each method.

**A small p-value is not the only finding.** With ``signed=True``, most of the tests are
two-tailed and give each edge a ``"sign"``: ``+1`` if it is stronger than expected, ``-1``
if it is weaker or if the two tails are equal. With ``missing_as_zero=True`` they also test the
pairs without an edge, as a weight of 0, so that a signed backbone can hold pairs that
interact less than expected. That gives one edge per pair of nodes, which takes
:math:`O(n^2)` memory.

**A cutoff that comes from somewhere else is not a level.** A share of edges to keep, or
the cutoff that :func:`~nx_backbone.select_threshold` finds from connectivity, says
nothing about error rates, even when it is applied to p-values.

Networks over time
------------------

The :mod:`~nx_backbone.temporal` module takes a network observed over
time in any of three forms: **snapshots** (a dict or list of graphs),
**events** (a multigraph with one timed edge per event), or **spans** (a
multigraph whose edges last from ``start`` to ``end``, read as the half-open
interval ``[start, end)``). :func:`~nx_backbone.temporal_form` tells them
apart and :func:`~nx_backbone.convert_temporal` converts between them.
Events and spans become snapshots by binning time into steps of width
``freq``. Converting snapshots to events or spans and back is lossless. See
:doc:`user_guide/temporal` for worked examples.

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
