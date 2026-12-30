Quick Start
===========

Draw the characters of *Les Misérables* and join everyone who appears together, and you get
254 edges in one tangle. A backbone is a smaller version of a network, with only the edges
that matter for your question. This page extracts one in a few lines and shows what the
result does and does not tell you.

From your data to a backbone
----------------------------

Start at the top of the first chart, which leads from your data to a method. The second
leads from the scores of that method to a report. Every method and function in them is a link.

.. flow-chart:: choose check

The example below has edges with weights, and asks which are heavier than chance. If you are
not sure that the weights count independent events, question 4 leads to the disparity filter.

Your first backbone
-------------------

Most methods start from a weighted network. In this one, the weight of an edge is the number
of chapters in which two characters appear together::

    import networkx as nx
    import nx_backbone as nb

    G = nx.les_miserables_graph()

**1. Score every edge.** Five chapters together are a lot for a character with six
appearances, and little for one with a hundred. The disparity filter therefore looks at
shares: it tests whether an edge takes an unusually large share of a character's
appearances. It returns a copy of the graph with a :term:`p-value` on each edge, which says
how often a share this large would come up if each character's appearances were divided at
random::

    scored = nb.disparity_filter(G)

**2. Keep the edges that pass.** A small p-value means that chance is a poor explanation, so
keep the edges below a cutoff, here the usual 0.05::

    backbone = nb.threshold_filter(scored, "disparity_pvalue", 0.05)

**3. Look at what is left**::

    print(f"{backbone.number_of_edges()} of {G.number_of_edges()} edges")
    print(f"Edges kept: {nb.edge_fraction(G, backbone):.1%}")
    print(f"Nodes kept: {nb.node_fraction(G, backbone):.1%}")

.. code-block:: none

    9 of 254 edges
    Edges kept: 3.5%
    Nodes kept: 13.0%

The other nodes are still in the graph, but they have no edge anymore.

Is it significant?
------------------

Not yet. A test at 0.05 passes one time in twenty when there is nothing to find, and here
every edge got its own test. One in twenty of 254 edges is about 13, and you kept 9, so all
of them can be chance. The argument ``mtc`` (multiple-testing correction) makes the cutoff
stricter. With ``"bh"``, the method of Benjamini and Hochberg, on average at most 5% of the
edges you keep are there by chance::

    corrected = nb.threshold_filter(scored, "disparity_pvalue", 0.05, mtc="bh")
    print(corrected.number_of_edges())

.. code-block:: none

    0

No edge passes, which is common for the disparity filter on a small network. The 9 edges
describe the network, but do not call them significant.

**A test with more power.** These weights count events, chapters in which two characters
meet, and the marginal likelihood filter uses that. It tests whether two characters meet
more often than expected if every meeting picked its characters at random, in proportion
to how often they appear. The test is about every pair of characters, also those who
never meet, so set ``n_tests`` to the number of all pairs::

    scored = nb.marginal_likelihood_filter(G)
    pairs = len(G) * (len(G) - 1) // 2
    corrected = nb.threshold_filter(
        scored, "ml_pvalue", 0.05, mtc="bh", n_tests=pairs
    )
    print(corrected.number_of_edges())

.. code-block:: none

    24

The test assumes that the events are independent, like separate coin flips. Characters who
appear together do so chapter after chapter, so read these 24 edges as the strongest
candidates and not as proven, and see :doc:`user_guide/choosing_method` before you use the
test on your own data.

.. _own-network:

Your own network
----------------

Suppose ``edges.csv`` has a row for each pair of nodes, with the columns ``source``,
``target`` and ``weight``. To try this without a file of your own, write one first::

    nx.to_pandas_edgelist(G).to_csv("edges.csv", index=False)

Then read it, score, filter and save (this needs pandas)::

    import pandas as pd

    G = nb.to_graph(pd.read_csv("edges.csv"))
    scored = nb.disparity_filter(G)
    backbone = nb.threshold_filter(scored, "disparity_pvalue", 0.05)
    nx.to_pandas_edgelist(backbone).to_csv("backbone.csv", index=False)

``backbone.csv`` has a row for each edge that is left, with its weight and its p-value.

Weights must be positive, and a higher weight must mean a stronger edge. The disparity
filter takes any such weights; other tests are for counts only.
:doc:`user_guide/your_data` covers other column names, rows that repeat, matrices and
correlations. If the backbone comes out empty, or keeps almost everything, see
:ref:`empty-or-full`.

Other questions, other methods
------------------------------

Other methods follow the same two steps, score and then filter. The filter depends on
the score.

**What keeps all distances the same?** This has a yes-or-no answer, so filter by the
flag::

    scored = nb.metric_backbone(G)
    backbone = nb.boolean_filter(scored, "metric_keep")

**Which edges are inside groups?** Here high scores are good, and you choose the share
to keep::

    scored = nb.jaccard_backbone(G)
    backbone = nb.fraction_filter(scored, "jaccard", 0.2, ascending=False)

**Who shares more events than expected?** Start from a :term:`two-mode network`, here
United States senators and their committees. The result links the senators::

    B = nb.load_dataset("us_senators")
    senators = [n for n, side in B.nodes(data="bipartite") if side == 0]
    scored = nb.sdsm(B, agent_nodes=senators)
    backbone = nb.threshold_filter(scored, "sdsm_pvalue", 0.05, mtc="bh")

**Which groups are redundant?** Hypergraph methods take a list of groups and return
the backbone directly::

    H = [(1, 2, 3, 4), (1, 2, 3), (2, 3, 4), (8, 9)]
    result = nb.mdl_hypergraph_backbone(H)
    result.backbone   # [frozenset({1, 2, 3, 4}), frozenset({8, 9})]

Next steps
----------

Read these next:

1. :doc:`user_guide/choosing_method`: from your data and your question to one method
2. :doc:`auto_examples/start_here/plot_hairball_to_backbone`: a case study, with figures,
   that explains why each step is needed

When you need them:

- :doc:`concepts`: what the kinds of methods have in common, how to read a p-value, and
  the words in one or two sentences each
- :doc:`user_guide/evaluation`: how to check a backbone
- :doc:`tutorials/index`: each kind of method in depth
- :doc:`auto_examples/r_and_scale/plot_coming_from_r`: if you know R ``backbone`` or
  ``netbone``
