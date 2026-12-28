Glossary
========

The words that the other pages use, in one or two sentences each.

.. glossary::
   :sorted:

   agent
   artifact
      The two kinds of nodes of a :term:`two-mode network`. The agents, for example
      people, are the ones you want to link; the artifacts, for example events, are what
      they share.

   backbone
      A network with fewer edges that keeps the ones that matter for a question.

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
      In a network over time, a step in which both ends of an edge are present, so that
      the edge could have been seen. See :ref:`temporal-eligibility`.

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
      active each node is. A test computes how often this randomness alone gives a
      weight as large as the one you see.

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
