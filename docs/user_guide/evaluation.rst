Evaluating Backbones
====================

A backbone is a choice, and these are the questions to ask about it before you use it.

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

None of them says that a backbone is *right*. That takes a network where the truth is
known; see :doc:`/auto_examples/validation/plot_compare_validate_report`. The tutorial
:doc:`../tutorials/validating_backbones` runs all the steps on one network, with
multiple-testing corrections and consensus between methods.

How much did it keep?
---------------------

.. page-figure:: evaluation/measures

- :func:`~nx_backbone.node_fraction`, :func:`~nx_backbone.edge_fraction` and
  :func:`~nx_backbone.weight_fraction`: the shares of nodes with at least one edge, of
  edges, and of the total weight. Few edges with much of the weight is what a backbone
  is usually for.
- :func:`~nx_backbone.reachability`: the share of node pairs that are still joined by a
  path, 1 for a connected backbone. Needed if you will compute paths.
- :func:`~nx_backbone.ks_degree` and :func:`~nx_backbone.ks_weight`: the largest gap
  between the degree (or weight) distributions before and after, from 0 (the same)
  to 1.

These numbers depend mostly on the size of the backbone, so compare methods at a similar
number of edges, for example with :func:`~nx_backbone.fraction_filter`. Two tutorials go
further: :doc:`/auto_examples/backbone_size/plot_backbone_size` on the size, and
:doc:`/auto_examples/what_survives/plot_what_survives` on what is preserved at equal
size.

:func:`~nx_backbone.compare_backbones` puts several backbones of one graph side by
side::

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

The result maps each name to its measures. The spanning tree, for example, keeps 30% of the
edges, and with them every character and 45% of the weight. By default the measures are
the three shares; pass
your own as functions of the original graph and the backbone.
:func:`~nx_backbone.reachability` takes a single graph, so wrap it::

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

A p-value is only as good as the model behind it. :func:`~nx_backbone.check_null`
simulates networks from the null that a method fits, and shows where the observed
network falls among them::

    result = nb.check_null(G, "marginal_likelihood_filter", seed=1)
    result["edges"]
    # {'observed': 254, 'median': 463.0, 'low': 435.0, 'high': 483.5, ...}

Half of the simulated networks have more edges than ``median`` and half have fewer; 95% lie
between ``low`` and ``high``. Here the null expects about 463 edges and the network has 254,
far outside that range: the same characters meet again and again. The other entries of
``result`` compare the largest weight, the hubs, the clustering and the distances in the
same way.

It is not a test to pass. A null model is meant to miss what a backbone looks
for, so the question is which differences there are, and whether they are what
you mean to test:

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - The network has
     - What it can mean
   * - fewer edges and larger weights
     - The null spreads weight over too many pairs. Counts that come in
       bursts do this too, with nothing to find, and make p-values too small.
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

Only nulls for a whole network can be simulated. The disparity and Pólya
filters test one node's edges at a time, and LANS has no model; for them
:func:`~nx_backbone.check_null` raises an error. For worked examples, see
:doc:`../tutorials/validating_backbones` and, for a null that does not fit,
:ref:`cv-null`.

Which edges hang on a few events?
---------------------------------

:func:`~nx_backbone.bootstrap_support` redraws every weight from a Poisson distribution
with the observed count as its mean, extracts the backbone again, and reports for every
edge the share of redraws that keep it::

    H = nb.bootstrap_support(G, "maximum_spanning_tree_backbone", seed=0)
    tree = nb.boolean_filter(H, "mst_keep")
    firm = nb.threshold_filter(tree, "bootstrap_support", 0.9, mode="above")

Of the 76 edges of the tree, only 5 are in it in at least 90% of the redraws. The other
places in the tree could have gone to another edge if a few events had gone differently.

Use it for weights that count events; ``unit=`` sets the weight of one event.
The support is not the probability that an edge is real, and it overstates how
often a new sample would confirm the edges that were kept. It is most useful
for methods that give only a keep flag: for methods with p-values it ranks the
kept edges almost as the p-values do. For change between the time steps of a
temporal network use :func:`~nx_backbone.backbone_stability` instead.

Is it related to another network?
---------------------------------

.. warning::

   Do not use this test to compare two backbones of the same graph, or a
   backbone with the graph it came from. They share their edges by
   construction, so the test rejects even when the graph is pure noise.

:func:`~nx_backbone.qap_test` asks whether a backbone is related to a network
measured independently of it, such as friendship, geography or an earlier
period. It relabels the nodes of one network at random, many times, and
reports the share of relabelings with a correlation at least as strong as the
observed one::

    # friendship: a network of the same nodes, from another source
    result = nb.qap_test(backbone, friendship, seed=0)
    result.statistic, result.pvalue

Both networks must have the same nodes; otherwise it raises an error, because
only you know whether a missing node had no edges or was not observed. A small
p-value can mean only that the same nodes are hubs in both networks: the test
does not control for how active each node is.

Reporting a backbone
--------------------

:func:`~nx_backbone.describe_backbone` writes the methods paragraph, with
citations, from the method, the significance level, the correction and the two graphs::

    scored = nb.marginal_likelihood_filter(G)
    pairs = len(G) * (len(G) - 1) // 2     # see "Is the network sparse?"
    backbone = nb.threshold_filter(
        scored, "ml_pvalue", 0.05, mtc="bh", n_tests=pairs
    )
    print(nb.describe_backbone("marginal_likelihood_filter", alpha=0.05,
                               mtc="bh", n_tests=pairs, original=G,
                               backbone=backbone))

:ref:`choosing-sparse` explains ``n_tests``. Pass ``style="markdown"`` for Markdown or ``style="bibtex"`` for the BibTeX
entries of the method, the correction and this package.
