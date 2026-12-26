Evaluating Backbones
====================

The :mod:`~nx_backbone.measures` module provides metrics for evaluating
how well a backbone preserves the properties of the original network.

For an end-to-end walk-through -- multiple-testing correction, comparing
methods with these measures, consensus across methods, signed backbones and
generating methods text with :func:`~nx_backbone.describe_backbone` --
see the :doc:`../tutorials/validating_backbones` tutorial.

.. page-figure:: evaluation/measures

Basic fraction metrics
----------------------

These functions measure what fraction of the original graph is retained in
the backbone.

:func:`~nx_backbone.node_fraction`
    Fraction of nodes that have at least one edge in the backbone. Isolated
    nodes are excluded from the count in both the original and backbone::

        nb.node_fraction(G, backbone)  # e.g. 0.85

:func:`~nx_backbone.edge_fraction`
    Fraction of original edges retained in the backbone::

        nb.edge_fraction(G, backbone)  # e.g. 0.30

:func:`~nx_backbone.weight_fraction`
    Fraction of total edge weight retained::

        nb.weight_fraction(G, backbone)  # e.g. 0.65

Connectivity
------------

:func:`~nx_backbone.reachability`
    Fraction of node pairs that can communicate through the backbone.
    Returns 1.0 for a connected backbone, 0.0 for a completely disconnected
    one::

        nb.reachability(backbone)  # e.g. 1.0

Distribution preservation
-------------------------

These functions use the Kolmogorov-Smirnov statistic to compare distributions
between the original graph and the backbone. Lower values indicate better
preservation.

:func:`~nx_backbone.ks_degree`
    KS statistic between the degree distributions::

        nb.ks_degree(G, backbone)  # e.g. 0.12

:func:`~nx_backbone.ks_weight`
    KS statistic between the edge weight distributions::

        nb.ks_weight(G, backbone)  # e.g. 0.08

Comparing multiple backbones
----------------------------

:func:`~nx_backbone.compare_backbones` provides a systematic way to
evaluate multiple backbone methods on the same graph::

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

The ``results`` dictionary maps each backbone name to a dictionary of measure
names and their values.

You can also pass custom measures as callables of the original graph and the
backbone. :func:`~nx_backbone.reachability` takes a single graph, so wrap it::

    def reachability(original, backbone):
        return nb.reachability(backbone)

    results = nb.compare_backbones(
        G,
        backbones,
        measures=[nb.edge_fraction, reachability, nb.ks_degree],
    )

Sensitivity to chance in the counts
-----------------------------------

:func:`~nx_backbone.bootstrap_support` asks which edges of a backbone hang on
a few events. It redraws every weight from a Poisson distribution with the
observed count as its mean, extracts the backbone again, and reports for every
edge the share of redraws that keep it::

    H = nb.bootstrap_support(G, "maximum_spanning_tree_backbone", seed=0)
    tree = nb.boolean_filter(H, "mst_keep")
    firm = nb.threshold_filter(tree, "bootstrap_support", 0.9, mode="above")

Use it for weights that count events; ``unit=`` sets the weight of one event.
The support is not the probability that an edge is real, and it overstates how
often a new sample would confirm the edges that were kept. It is most useful
for methods that give only a keep flag: for methods with p-values it ranks the
kept edges almost as the p-values do. For change between the time steps of a
temporal network use :func:`~nx_backbone.backbone_stability` instead.

Association with another network
--------------------------------

.. warning::

   Do not use this test to compare two backbones of the same graph, or a
   backbone with the graph it came from. They share their edges by
   construction, so the test rejects even when the graph is pure noise.

:func:`~nx_backbone.qap_test` asks whether a backbone is related to a network
measured independently of it, such as friendship, geography or an earlier
period. It relabels the nodes of one network at random, many times, and
reports the share of relabelings with a correlation at least as strong as the
observed one::

    result = nb.qap_test(backbone, friendship, seed=0)
    result.statistic, result.pvalue

Both networks must have the same nodes; otherwise it raises an error, because
only you know whether a missing node had no ties or was not observed. A small
p-value can mean only that the same nodes are hubs in both networks: the test
does not control for how active each node is.

.. _check-null:

Comparing the network with a null model
---------------------------------------

The measures above look at a backbone. :func:`~nx_backbone.check_null` looks
at the model behind its p-values: it simulates networks from the null that a
method fits, and shows where the observed network falls among them::

    result = nb.check_null(G, "marginal_likelihood_filter", seed=1)
    result["edges"]
    # {'observed': 254, 'median': 463.0, 'low': 435.0, 'high': 483.5, ...}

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
       bursts do this too, with no special ties, and make p-values too small.
       Try :func:`~nx_backbone.ecm_filter`, which also keeps the degrees.
   * - a smaller or larger hub
     - The null misjudges the degrees or strengths, and with them the
       expected weights of the hub's edges.
   * - more clustering, longer distances
     - Structure beyond degrees and strengths. No null for weights or links
       here reproduces it, except by keeping the links
       (:func:`~nx_backbone.gloss_filter`). If known groups explain it, use
       ``hypergeometric_filter(groups=...)``; if distance or another covariate
       does, :func:`~nx_backbone.covariate_filter`.
   * - a statistic marked ``"constrained"``
     - Nothing: the null reproduces it by construction.

Only nulls for a whole network can be simulated. The disparity and Pólya
filters test one node's links at a time, and LANS has no model; for them
:func:`~nx_backbone.check_null` raises an error. For a worked example, see
:doc:`../tutorials/validating_backbones`.

Reporting a backbone
--------------------

:func:`~nx_backbone.describe_backbone` turns the method, significance
level, correction and the original and backbone graphs into a methods
paragraph with citations (the counterpart of the ``narrative`` option of
Backbone 3.0)::

    scored = nb.disparity_filter(G)
    bb = nb.threshold_filter(scored, "disparity_pvalue", 0.05, mtc="holm")
    print(nb.describe_backbone("disparity_filter", alpha=0.05, mtc="holm",
                               original=G, backbone=bb))

Pass ``style="markdown"`` for Markdown or ``style="bibtex"`` for the BibTeX
entries of the method, the correction and this package.
