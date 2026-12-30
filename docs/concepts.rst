.. _concepts:

Concepts and Glossary
=====================

This page explains the ideas behind the package: what a backbone is, why there are so many
methods for finding one, and how to read the p-value of an edge. It assumes that you have
met networks and p-values in a course before, and nothing beyond that. Words that
link to the :ref:`glossary` at the end, such as :term:`degree`, are defined there.

If you already know which question you want to ask of your network, go to
:doc:`user_guide/choosing_method`.

What is backbone extraction?
----------------------------

Suppose you have a network of 77 characters in *Les Misérables*, where the weight of an edge
is the number of chapters in which two characters appear together. It has 254 edges. Drawn
on a page, it is a tangle, and 97 of its edges record a single shared chapter.

A *backbone* is a smaller network: the same nodes, with only the edges that matter for a
purpose. The purpose has to come first, because different purposes keep different edges.
Here are three questions about the characters, and what each one keeps:

- Which edges are heavier than chance would make them? The disparity filter keeps 9.
- Which edges do you need so that every distance stays the same? The metric backbone keeps
  163.
- Which edges lie inside a close group? Take the fifth of the edges whose two characters
  share the most neighbors, by the Jaccard index. That is 50 edges.

None of the 9 edges in the first answer is among the 50 in the third. Neither answer is
wrong. The 9 edges mostly run between main characters such as Valjean, Cosette and Marius, who
meet people from many parts of the story and so share few of their neighbors. The 50 edges lie
inside groups that appear together, such as the students at the barricade or the witnesses at
a trial. So a network has a different backbone for each question.

.. _score-then-filter:

Score, then filter
------------------

Almost every method in the package works in two steps, and once you know them you can use
any of the methods.

1. **Score.** The method looks at every edge and gives it a number, for example a p-value or
   a similarity. You get back a copy of your graph in which each edge has that number as a
   new attribute. No edge is gone yet.
2. **Filter.** You decide which numbers are good enough. A function from
   :mod:`~nx_backbone.filters` then keeps the edges that pass.

In code::

    scored = nb.disparity_filter(G)  # adds "disparity_pvalue"
    backbone = nb.threshold_filter(scored, "disparity_pvalue", 0.05)

    scored = nb.metric_backbone(G)  # adds "metric_keep"
    backbone = nb.boolean_filter(scored, "metric_keep")

The second method gives each edge a yes or no instead of a number, so its filter needs no
cutoff.

Why two steps? Scoring can be slow, and filtering is fast. With the scores stored on the
graph, you can try a stricter cutoff without computing anything again. You can also see how
close each decision was: an edge with a p-value of 0.049 and one with 0.0005 both pass at
0.05, but you should not trust them equally. :doc:`user_guide/workflow` lists the attribute
that each method adds.

.. _reading-pvalues:

Reading the p-value of an edge
------------------------------

A p-value needs something to compare with. In a course on statistics, that is usually a
null hypothesis such as "the two groups have the same mean". For an edge, it is a
:term:`null model`: a random version of the network that keeps some of its features and
leaves the rest to chance. The p-value of an edge is the probability that this random
version gives it a weight at least as large as the one you observed.

An example by hand
^^^^^^^^^^^^^^^^^^

The disparity filter asks about one node at a time. It keeps the node's number of edges and
its total weight, and splits that total among the edges at random. If a node has :math:`k`
edges, the probability that a given edge gets at least a share :math:`x` of the total is

.. math::

   p = (1 - x)^{k - 1}

Valjean, the main character, has 36 edges with a total weight of 158. His edge to Cosette
has a weight of 31, a share of 31/158 = 0.196. So :math:`p = (1 - 0.196)^{35} = 0.0005`. If
Valjean's 158 shared appearances were divided at random, an edge this heavy would come up about once
in two thousand tries. Cosette has 11 edges and a total of 68, and from her side the same
edge gives :math:`p = (1 - 31/68)^{10} = 0.002`. The filter keeps the smaller of the two.

Now compare two other edges:

.. list-table::
   :header-rows: 1
   :widths: 28 12 32 15 13

   * - Edge
     - Weight
     - Largest share of a character's total
     - p-value
     - At 0.05
   * - Enjolras and Courfeyrac
     - 17
     - 17 of 91, among 15 edges
     - 0.055
     - removed
   * - Eponine and Marius
     - 5
     - 5 of 19, among 11 edges
     - 0.047
     - kept

The weaker edge stays and the stronger one goes. Enjolras has several heavy edges, and this
one does not stand out among them. Eponine appears less often, and 5 of her 19 shared
appearances are with Marius. That is what the test is for: it measures an edge
against its own nodes, so characters who appear rarely can have significant edges too.

What a p-value does not tell you
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

**It is not the probability that the edge is real.** It is a statement about the null model.
Another null model keeps other features, and can give another answer for the same edge. The
marginal likelihood filter, for example, asks whether two characters meet more often than two
characters this active would by chance. For Enjolras and Courfeyrac its p-value is 0.0000075.
The two tests do not contradict each other, because they ask different questions. When you
report a p-value, say which null model it comes from.

**One small p-value among hundreds means little.** Each of the 254 edges gets its own test. At
a cutoff of 0.05, at least one test in twenty passes on average even if nothing is there, which makes about 13
edges or more. The fix is a :term:`correction for multiple tests`. Pass ``mtc="bh"`` to
:func:`~nx_backbone.threshold_filter`, or use :func:`~nx_backbone.adjust_pvalues`. In this
network, none of the 9 edges of the disparity filter survives the correction.

**In a sparse network, a small p-value may only mean that the edge exists.** Most real networks
are :term:`sparse <sparse network>`: most pairs of nodes have no edge. Some tests, such as the
marginal likelihood filter, spread the weight over all pairs. Each pair then expects so
little that almost any edge looks surprising. These tests need a stricter correction, one that
counts every pair as a test, and :ref:`choosing-sparse` shows how. The disparity filter looks
only at edges that exist, so it does not need this.

**The null model may not fit your data.** Many tests assume that weights count independent
events. Real events often come in bursts: ten emails in one afternoon are one conversation,
not ten independent decisions to write. A test that treats them as ten will call noise
significant (:ref:`choosing-null-fits`). :func:`~nx_backbone.check_null` simulates the null
model and compares it with your network, so you can check this before you trust the result.

**The unit matters for counts.** Ten hours and 600 minutes are the same amount of time, but a
test for counts sees 10 events in one case and 600 in the other, and 600 events are much
stronger evidence. Tell the test what one event is with ``unit=``. The disparity filter uses
only shares, so units do not change it. :doc:`user_guide/weight_transforms` says what
rescaling does to each method.

**A cutoff from elsewhere is not a significance level.** You can also choose the share of edges
to keep, or let :func:`~nx_backbone.select_threshold` find the cutoff at which the network
stays connected. Both are reasonable ways to choose a size. But neither says anything about
error rates, even if you apply it to p-values.

Most tests can also look in the other direction. With ``signed=True`` they find edges that
are *weaker* than expected, such as two active characters who hardly ever meet. See
:doc:`/auto_examples/directed_signed/plot_directed_signed`.

The kinds of methods
--------------------

The package has dozens of methods, but they answer only a few kinds of questions. Each
module holds one kind, so the first choice you make is between modules.

Is this weight more than chance?
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The :mod:`~nx_backbone.statistical` methods test each weight against a null model, as
described above. What the null model keeps decides what "more than chance" means, so that is
the difference to look for between them.

*How one node divides its weight.* Think of one person who writes 100 emails to ten friends.
Is the friend who gets 40 of them special, or could that happen at random?
:func:`~nx_backbone.disparity_filter` (Serrano et al., 2009) compares with a random
division. In :func:`~nx_backbone.polya_filter` (Marcaccioli & Livan, 2019), weight attracts
weight: each email to a friend makes the next one more likely, so it takes a larger share to
stand out. :func:`~nx_backbone.lans_filter` (Foti et al., 2011) assumes no distribution and
compares the edge with the node's other edges.

*How active both nodes are.* Two people who each send thousands of emails will write to each
other sometimes, whether or not they are close. In
:func:`~nx_backbone.marginal_likelihood_filter` (Dianati, 2016) and
:func:`~nx_backbone.noise_corrected_filter` (Coscia & Neffke, 2017), every event picks its two
nodes at random, in proportion to their :term:`strengths <strength>`.
:func:`~nx_backbone.ecm_filter` (Gemmetto et al., 2017) also keeps their
:term:`degrees <degree>`.

*What else you know about the pair.* Perhaps two people write to each other because they work
in the same department. :func:`~nx_backbone.hypergeometric_filter` (Casiraghi et al., 2017)
takes such groups into account. :func:`~nx_backbone.covariate_filter` does the same for facts
such as the distance between two cities; its null model was made for this package and is not
from a published paper.

*Other comparisons.* :func:`~nx_backbone.gloss_filter` (Radicchi et al., 2011) keeps the
edges where they are and draws each weight from all the weights in the network.
:func:`~nx_backbone.direction_filter` looks at a pair with edges both ways and tests how the
total is split between the two directions. :func:`~nx_backbone.glab_filter` (Zhang et al.,
2014), in :mod:`~nx_backbone.hybrid`, tests an edge's share of the shortest paths instead of
its share of the weight.

Two methods in this module are not tests, and have no significance level. They only decide
which of a node's edges count as strong. :func:`~nx_backbone.multiple_linkage_analysis`
(Van Nuffel, 2007) compares the weights with ideal patterns such as "two equal edges and
nothing else". :func:`~nx_backbone.mdl_backbone` (Kirkley, 2025) borrows an idea from data
compression: it looks for the split into strong and weak edges that takes the fewest bits to
write down.

What must the smaller network preserve?
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

A road map leaves out most roads, but you can still get from any town to any other. The
:mod:`~nx_backbone.structural` methods work in this spirit. They have no null model and no
p-value. Each one keeps a property of the network and drops the edges that this property does
not need.

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - To preserve
     - Look at
   * - the strongest edges of the network
     - :func:`~nx_backbone.global_threshold_filter`,
       :func:`~nx_backbone.global_sparsification`
   * - the strongest edges of each node
     - :func:`~nx_backbone.strongest_n_ties`,
       :func:`~nx_backbone.primary_linkage_analysis`; or, measured on the scale of the two
       nodes, :func:`~nx_backbone.local_scaling_backbone` and
       :func:`~nx_backbone.doubly_stochastic_filter`
   * - distances
     - :func:`~nx_backbone.metric_backbone` exactly, and
       :func:`~nx_backbone.spanner_backbone` up to a factor that you set
   * - the edges that short paths use most
     - :func:`~nx_backbone.high_salience_skeleton`,
       :func:`~nx_backbone.edge_betweenness_filter`
   * - connections, so that nothing falls apart
     - :func:`~nx_backbone.maximum_spanning_tree_backbone`,
       :func:`~nx_backbone.ultrametric_backbone`,
       :func:`~nx_backbone.orthogonal_mst_backbone`
   * - connections, in a graph that can be drawn without crossings
     - :func:`~nx_backbone.planar_maximally_filtered_graph`,
       :func:`~nx_backbone.triangulated_maximally_filtered_graph`
   * - how something spreads, or the total weight between any two parts (a :term:`cut`)
     - :func:`~nx_backbone.adaptive_flow_backbone` for spreading,
       :func:`~nx_backbone.effective_resistance_sparsifier` or, for small networks,
       :func:`~nx_backbone.spectral_sparsifier` for cuts, which give the kept edges new weights
   * - components and holes
     - :func:`~nx_backbone.edge_collapse_backbone`
   * - important nodes and the edges among them
     - :func:`~nx_backbone.s_core_backbone`, :func:`~nx_backbone.node_degree_filter`,
       :func:`~nx_backbone.modularity_backbone`, or, with heavy edges and bridges,
       :func:`~nx_backbone.h_backbone`
   * - the hierarchy or the circulation in a directed flow
     - :func:`~nx_backbone.hodge_decomposition`

A structural backbone says nothing about noise. If an edge is on the shortest route between
two towns, it stays, even if its weight is an error in the data.

Does the network around an edge support it?
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

If two people have many friends in common, their own friendship probably lies inside a
group. If they have none, it may be a :term:`bridge` between two groups. The
:mod:`~nx_backbone.proximity` methods turn this idea into a score. By default they look at who is
linked to whom, not at weights.

Most of them, such as :func:`~nx_backbone.jaccard_backbone` and
:func:`~nx_backbone.adamic_adar_index`, count shared neighbors.
:func:`~nx_backbone.ricci_curvature_backbone` also gives credit when the neighbors of one node
are linked to those of the other. :func:`~nx_backbone.link_reliability` (Guimerà &
Sales-Pardo, 2009) goes further: it divides the whole network into groups in many plausible
ways and estimates how likely the edge is under them. It therefore also works where linked
nodes can never share a neighbor, as in a two-mode network.

If your network has no weights at all, start with :mod:`~nx_backbone.unweighted`, which turns
such scores into a backbone node by node. :func:`~nx_backbone.lspar` (Satuluri et al., 2011)
prefers edges with many shared neighbors, and :func:`~nx_backbone.local_degree` (Hamann et
al., 2016) prefers edges to hubs. Both are special cases of :func:`~nx_backbone.sparsify`.

Networks of people and events, and of groups
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Much data on people is about what they take part in: authors write papers, senators sit on
committees, editors work on articles. This is a :term:`two-mode network`. It has two kinds of
nodes, and edges only between the kinds.

A common way to study it is a :term:`projection`, which links two people if they share an
event. This creates a problem. A person who goes to every event is linked to everyone, and one
event with 100 guests makes 4,950 edges on its own. Most of these edges say only that someone
is active or that an event was large.

The :mod:`~nx_backbone.bipartite` methods ask whether two people share more events than they
would if everyone chose events at random. They differ in what "at random" keeps.
:func:`~nx_backbone.sdsm` (Neal, 2014) keeps how active each person is and how large each
event is, on average, and it is the usual place to start because it needs no simulation.
:func:`~nx_backbone.fdsm` (Neal et al., 2021) keeps both exactly, by simulation, and takes
longer. :func:`~nx_backbone.fixedrow`, :func:`~nx_backbone.fixedcol` and
:func:`~nx_backbone.fixedfill` keep less: only the activity of the people, only the size of
the events, or only the total number of edges.

You do not have to project. :func:`~nx_backbone.transitivity_filter` (Ramirez et al., 2026)
tests the nodes of one kind in the original network. For each event it asks whether its
guests have more in common than in random two-mode networks with the same degrees. The events
that pass stay, with their edges, and the result still has both kinds of nodes. With
``statistic="closure"`` it asks whether two guests of an event also meet somewhere else
(Opsahl, 2013).

:func:`~nx_backbone.hierarchical_backbone` (Jo et al., 2020) finds an order. If nearly every
paper on optics is also on physics, but not the other way around, it draws an edge from
physics to optics. The result is a directed graph on one kind of node.

A **hypergraph** keeps each group whole instead of splitting it into pairs. This matters when
"three people wrote a paper together" is not the same as "each two of them wrote one". The
:mod:`~nx_backbone.hypergraph` methods choose among the groups themselves:

- :func:`~nx_backbone.mdl_hypergraph_backbone`, and node by node
  :func:`~nx_backbone.local_mdl_hypergraph_backbone` (Kirkley et al., 2026), keep the groups
  from which the others can be described, and drop those that mostly repeat them;
- :func:`~nx_backbone.statistically_validated_hypergraph` and
  :func:`~nx_backbone.statistically_validated_cores` (Musciotto et al., 2021) keep the groups
  that meet more often than chance;
- :func:`~nx_backbone.hypergraph_resistance_sparsifier` (Lee, 2023) draws a random sample of
  groups and gives them new weights, so that cuts stay about the same.

These methods return an object with the kept groups, not a graph, so there is no second step
with a filter. :mod:`~nx_backbone.hypergraph_io` exchanges hypergraphs with other libraries.

Networks over time
------------------

If you know *when* each edge was seen, you can ask whether it lasts. The
:mod:`~nx_backbone.temporal` module takes three kinds of data: snapshots (one graph per day or
year), events (one edge at one moment), and spans (an edge with a start and an end).
:doc:`user_guide/temporal` shows each form and how to convert between them.

.. _temporal-eligibility:

Presence and eligible steps
^^^^^^^^^^^^^^^^^^^^^^^^^^^

Suppose two students are friends in the third and the fourth year of a study, but one of them
only joined the school in the third year. Should their friendship count as seen in two years
of four, or in two of two? The package says two of two, because in the first two years
nobody could have seen it.

To do so, it divides time into steps: the snapshots, or the bins of width ``freq`` that events
and spans fall into. A node is **present** in a step if it is in that snapshot, even without
edges. For events and spans, which have no list of nodes, it is present if it has an event or
span in that step. If an edge is missing from a step, there are now two cases:

- Both nodes are present. The edge could have been seen and was not, so this is an
  **observed zero**: it counts as a weight of 0.
- One of the nodes is absent. Nothing is known about the edge, and the step does not count.

The steps in which both nodes are present are the **eligible steps** of the edge. All of these
scores use only eligible steps: :func:`~nx_backbone.observation_fraction`,
:func:`~nx_backbone.persistence`, :func:`~nx_backbone.backbone_stability`,
:func:`~nx_backbone.weight_trend`, :func:`~nx_backbone.edge_persistence_hmm` and
:func:`~nx_backbone.kalman_backbone`. The exception is :func:`~nx_backbone.increase_filter`, which
counts 0 in every step without the edge.

In this example, ``"c"`` joins at step 2 (steps count from 0):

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

The edge ``("a", "b")`` is missing at step 2, although both nodes are there. That is an
observed zero, so the edge was seen in 3 of its 4 eligible steps. The edge ``("b", "c")`` has
only two eligible steps, 2 and 3, and was seen in both. If all four steps counted, it would get
0.5, as if the time before ``"c"`` existed were evidence against the edge. The same holds for
a node that leaves early: after it leaves, its edges are unknown, not zero.

Each score returns a single graph with all the edges that were ever seen, so you filter it as
before. ``H.graph["temporal"]`` records the steps and the settings. The tutorial
:doc:`tutorials/temporal_backbones` works through each score.

Fewer nodes instead of fewer edges
----------------------------------

A backbone keeps the nodes. The opposite way to make a network smaller is *coarsening*: merge nodes
into groups, so that each group becomes one node, and add up the weights between them. Take the airports
of the United States. In a backbone, all of them are still there, with fewer connections. In a coarse
network, the four airports of New York can be one node with the seats of all four.

Every coarse network needs a rule for what belongs together: something you know about the nodes, many
edges between them, or a similar position in the network. As with backbones, each rule keeps something
else, and :func:`~nx_backbone.coarsening_quality` measures what got lost. You can also combine the two.
Merge first, then take a backbone of the result. :doc:`user_guide/coarsening` explains the rules.

After the backbone
------------------

A backbone is a result, and you should check it like any other. The module
:mod:`~nx_backbone.measures` helps with four questions:

- **What did it keep?** :func:`~nx_backbone.compare_backbones` makes a table of the shares of
  nodes, edges and weight that each backbone keeps. You can add other measures, such as
  :func:`~nx_backbone.reachability` (how many pairs of nodes can still reach each other) or
  :func:`~nx_backbone.ks_degree` (how much the distribution of degrees changed).
- **Would it look the same with slightly different data?**
  :func:`~nx_backbone.bootstrap_support` draws the events again many times and counts how often
  each edge stays. Edges that hang on a few events show up at once.
- **Does the null model resemble the network?** :func:`~nx_backbone.check_null` compares them.
- **Is the backbone related to another network?** :func:`~nx_backbone.qap_test` tests this for a
  network that was measured independently. Do not use it on two backbones of the same graph:
  they are related because they come from the same data.

:doc:`user_guide/evaluation` explains these checks. When you write up your work,
:func:`~nx_backbone.describe_backbone` writes a paragraph for your methods section, with the
method, the settings and the references.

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

   coarse network
   coarsening
      A network whose nodes stand for groups of nodes of a larger network, and the step that makes it:
      merging every group into one node and adding up the weights. See :doc:`user_guide/coarsening`.

   community
      A group of nodes with many or heavy edges between them, and few to others.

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

   equivalent nodes
      Nodes with the same position in a network. *Structurally* equivalent nodes have edges to the same
      nodes, *automorphically* equivalent ones have the same place in the pattern, and *regularly*
      equivalent ones have edges to the same kinds of nodes.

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
