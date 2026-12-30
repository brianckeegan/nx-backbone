Evaluating Backbones
====================

Every method returns a backbone, whatever you give it. Even a network of pure noise has a maximum
spanning tree. Before you use a backbone, ask what it kept, whether the assumptions behind it
hold, and whether it would have come out the same with slightly different data. The package
has a function for each of these questions:

.. list-table::
   :header-rows: 1
   :widths: 50 50

   * - Question
     - Function
   * - How much of the network did it keep?
     - :func:`~nx_backbone.compare_backbones` and the measures below
   * - Does the null model behind the p-values resemble the network?
     - :func:`~nx_backbone.check_null`
   * - Which edges hang on a few events?
     - :func:`~nx_backbone.bootstrap_support`
   * - Is the backbone related to another network?
     - :func:`~nx_backbone.qap_test`

For a network whose nodes you merged, :func:`~nx_backbone.coarsening_quality` has the measures, and
:doc:`coarsening` explains them.

These checks can show that something is wrong with a backbone. They cannot show that it is *right*.
For that you would need a network whose true edges are known, as in the simulations of
:doc:`/auto_examples/validation/plot_compare_validate_report`. The tutorial
:doc:`../tutorials/validating_backbones` runs all the checks on one network, step by step.

How much did it keep?
---------------------

.. page-figure:: evaluation/measures

Start with three shares. :func:`~nx_backbone.node_fraction` is the share of the nodes that still
have at least one edge. :func:`~nx_backbone.edge_fraction` is the share of the edges, and
:func:`~nx_backbone.weight_fraction` the share of the total weight. A backbone usually aims for few
edges with much of the weight.

Whether that is enough depends on what you do next:

- If you will compute paths or distances, look at :func:`~nx_backbone.reachability`: the share of
  the node pairs that are still joined by a path. It is 1 for a connected backbone.
- If you will compare degrees or weights, look at :func:`~nx_backbone.ks_degree` and
  :func:`~nx_backbone.ks_weight`. They measure how much the distribution of the degrees, or of
  the weights, has changed. The number is the largest gap between the two (cumulative)
  distributions, from 0, when they are the same, to 1.

**Compare backbones of a similar size.** A backbone with more edges reaches more nodes and keeps
more weight, whatever the method. To compare methods and not sizes, give all of them the same
number of edges, for example with :func:`~nx_backbone.fraction_filter`. Two tutorials go further:
:doc:`/auto_examples/backbone_size/plot_backbone_size` on the size, and
:doc:`/auto_examples/what_survives/plot_what_survives` on what each method preserves at equal
size.

:func:`~nx_backbone.compare_backbones` puts several backbones of one graph side by side::

    import networkx as nx
    import nx_backbone as nb

    G = nx.les_miserables_graph()

    backbones = {
        "disparity": nb.threshold_filter(
            nb.disparity_filter(G), "disparity_pvalue", 0.05
        ),
        "metric": nb.boolean_filter(nb.metric_backbone(G), "metric_keep"),
        "mst": nb.boolean_filter(nb.maximum_spanning_tree_backbone(G), "mst_keep"),
    }

    results = nb.compare_backbones(G, backbones)

    results["mst"]
    # {'node_fraction': 1.0, 'edge_fraction': 0.299..., 'weight_fraction': 0.446...}

You get a dictionary with the measures of each backbone. The spanning tree,
for example, keeps 30% of the edges, and with them every character and 45% of the weight.

By default the measures are the three shares. You can pass others, as functions that take the
original graph and the backbone. :func:`~nx_backbone.reachability` takes only one graph, so put a
small function around it::

    def reachability(original, backbone):
        return nb.reachability(backbone)

    results = nb.compare_backbones(
        G,
        backbones,
        measures=[nb.edge_fraction, reachability, nb.ks_degree],
    )

.. _check-null:

Does the null model fit?
------------------------

A p-value compares your network with a null model, a random version of it. If the null model is
nothing like your network, a small p-value may only say so, and nothing about the edge.

You can look at this directly. :func:`~nx_backbone.check_null` draws many random networks from the
null model of a method and counts, for example, how many edges each has. Then it shows where your
network falls among them::

    result = nb.check_null(G, "marginal_likelihood_filter", seed=1)
    result["edges"]
    # {'observed': 254, 'median': 463.0, 'low': 435.0, 'high': 483.5, ...}

Half of the simulated networks have more edges than ``median`` and half have fewer; 95% lie
between ``low`` and ``high``. Here the null expects about 463 edges and the network has 254,
far outside that range. The reason is easy to see in a novel: the same characters meet again and
again, while the null model brings together new pairs at random. The other entries of ``result``
compare the largest weight, the hubs, the clustering and the distances in the same way.

Some difference is what you hope for, because a backbone exists only where the network is not
random. So do not ask whether the null fits perfectly. Ask *which* differences there are, and
whether they are the ones you mean to test. The table helps to read them:

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - The network has
     - What it can mean
   * - fewer edges and larger weights
     - The null spreads weight over too many pairs. Counts that come in
       bursts look the same, even with nothing to find, and make p-values too
       small.
       Try :func:`~nx_backbone.covariate_filter`, which estimates the bursts and
       needs no covariate for it (``covariate_filter(G, {})``), or
       :func:`~nx_backbone.ecm_filter`, which also keeps the degrees.
   * - a smaller or larger hub
     - The null misjudges the degrees or strengths, and with them the
       expected weights of the hub's edges.
   * - more clustering, longer distances
     - Structure beyond degrees and strengths. No null for weights or edges
       here reproduces it, except by keeping the edges
       (:func:`~nx_backbone.gloss_filter`). If known groups explain it, use
       ``hypergeometric_filter(groups=...)``; if distance or another covariate
       does, :func:`~nx_backbone.covariate_filter`.
   * - a statistic marked ``"constrained"``
     - Nothing: the null reproduces it by construction.

Some methods cannot be checked this way. The disparity and Pólya filters test the edges of one
node at a time and have no model of a whole network, and LANS has no model at all. For them,
:func:`~nx_backbone.check_null` raises an error. For worked examples, see
:doc:`../tutorials/validating_backbones` and, for a null that does not fit, :ref:`cv-null`.

Which edges hang on a few events?
---------------------------------

Suppose two characters share 3 chapters. Had the author split one chapter in two, it could have
been 4, or had one been cut, 2. Would the edge between them still be in the backbone?

:func:`~nx_backbone.bootstrap_support` tries this for all edges at once. It draws every weight
again from a Poisson distribution, a common model for counts, with the observed count as its
mean. A count of 3 may become 1 or 5, and a count of 30 stays near 30. It then extracts the
backbone again. After many such redraws, each edge has a *support*: the share of the redraws that
kept it::

    H = nb.bootstrap_support(G, "maximum_spanning_tree_backbone", seed=0)
    tree = nb.boolean_filter(H, "mst_keep")
    firm = nb.threshold_filter(tree, "bootstrap_support", 0.9, mode="above")

Of the 76 edges of the tree, only 5 are in it in at least 90% of the redraws. The other
places in the tree could have gone to another edge if a few events had gone differently. That does
not make the tree wrong, but do not draw conclusions from a single one of its edges.

Before you use it:

- The weights must count events. If one event has a weight other than 1, say so with ``unit=``.
- The support is not the probability that an edge is real. It also overstates how often a new
  sample would confirm the edges that were kept.
- It tells you most about methods that only give a yes or no. If a method gives p-values, they
  already rank the edges in almost the same order.
- To see how a backbone changes between the steps of a temporal network, use
  :func:`~nx_backbone.backbone_stability` instead.

Is it related to another network?
---------------------------------

.. warning::

   Do not use this test to compare two backbones of the same graph, or a
   backbone with the graph it came from. They share their edges by
   construction, so the test rejects even when the graph is pure noise.

Suppose you extracted a backbone from the messages in a school, and you also have a survey of who
is friends with whom. Do the two networks go together? You cannot use an ordinary correlation
test here, because the edges of a network are not independent: all edges of a popular student go
up and down together.

:func:`~nx_backbone.qap_test` solves this by shuffling the *names* of the nodes in one network.
The shape of the network stays, but who is who becomes random. It does this many times and
reports the share of the shuffles in which the correlation is at least as strong as the observed
one (this is the quadratic assignment procedure, QAP)::

    # friendship: a network of the same nodes, from another source
    result = nb.qap_test(backbone, friendship, seed=0)
    result.statistic, result.pvalue

Both networks must have the same nodes. If they do not, the function raises an error, because only
you know whether a missing node had no edges or was never observed. And read a small p-value
with care: it can mean only that the same nodes are hubs in both networks, because the test does
not control for how active each node is.

Reporting a backbone
--------------------

A reader of your paper or thesis should be able to repeat what you did. For that, they need the
method, the significance level, the correction, and how much was kept.
:func:`~nx_backbone.describe_backbone` writes this paragraph for you, with the citations::

    scored = nb.marginal_likelihood_filter(G)
    pairs = len(G) * (len(G) - 1) // 2     # see "Is the network sparse?"
    backbone = nb.threshold_filter(
        scored, "ml_pvalue", 0.05, mtc="bh", n_tests=pairs
    )
    print(nb.describe_backbone("marginal_likelihood_filter", alpha=0.05,
                               mtc="bh", n_tests=pairs, original=G,
                               backbone=backbone))

.. code-block:: none

    We extracted the backbone with the marginal likelihood filter (Dianati, 2016), which
    tests each edge's weight against a binomial null model in which unit edges choose
    their endpoints with probability proportional to node strength. Edges were kept if
    their p-value was below alpha = 0.05 after a Benjamini-Hochberg false discovery rate
    correction for multiple comparisons (Benjamini & Hochberg, 1995). Other parameters:
    n_tests=2926. The backbone retains 24 of 254 edges (9.4%) and 31 of 77 non-isolated
    nodes (40.3%), and 27.7% of the total edge weight. Backbones were computed with
    nx-backbone version ... (Keegan, 2026).

    References

    Benjamini, Y., & Hochberg, Y. (1995). Controlling the false discovery rate: a
    practical and powerful approach to multiple testing. Journal of the Royal
    Statistical Society: Series B, 57(1), 289-300.
    https://doi.org/10.1111/j.2517-6161.1995.tb02031.x
    Dianati, N. (2016). Unwinding the hairball graph: Pruning algorithms for weighted
    complex networks. Physical Review E, 93, 012304.
    https://doi.org/10.1103/PhysRevE.93.012304
    Keegan, B. C. (2026). nx-backbone: Backbone extraction algorithms for complex
    networks (Version ...) [Python package]. https://github.com/brianckeegan/nx-backbone

Your output has longer lines, and the version that you installed instead of the dots.
:ref:`choosing-sparse` explains ``n_tests``. The default is plain text. Pass
``style="markdown"`` for Markdown, or ``style="bibtex"`` for the BibTeX entries of the method, the
correction and this package.
