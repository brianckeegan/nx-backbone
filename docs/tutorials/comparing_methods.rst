Comparing Multiple Methods
==========================

Sooner or later, someone will ask whether another method would have given a different backbone. The way to
find out is to try. This page builds several backbones of one network, compares what each keeps of the network, and then checks
whether they keep the same edges.

.. seealso::

   :ref:`Start here, section 4: comparing methods <hb-compare>` explains on one case why
   methods differ. :doc:`/auto_examples/validation/plot_compare_validate_report` goes
   deeper: why agreement is not correctness, robustness, consensus, and checking against
   a planted truth.

Several backbones of one network
--------------------------------

::

    import networkx as nx
    import nx_backbone as nb

    G = nx.les_miserables_graph()

    backbones = {
        "disparity": nb.threshold_filter(
            nb.disparity_filter(G), "disparity_pvalue", 0.05
        ),
        "noise_corrected": nb.threshold_filter(
            nb.noise_corrected_filter(G), "nc_pvalue", 0.05
        ),
        "metric": nb.boolean_filter(nb.metric_backbone(G), "metric_keep"),
        "mst": nb.boolean_filter(nb.maximum_spanning_tree_backbone(G), "mst_keep"),
        "strongest_3": nb.boolean_filter(nb.strongest_n_ties(G, n=3), "strongest_n_ties_keep"),
    }

The noise-corrected backbone is cut at a plain 0.05 only to have something to compare.
In a sparse network this keeps many edges by chance; see :ref:`sparse-networks` for the
correction to use.

What does each keep?
--------------------

Two backbones can have the same number of edges and be useful for different things, because one is in a single piece and the
other is not. So look at several measures at once. :func:`~nx_backbone.compare_backbones` computes the same measures for every
backbone. Any function of the original graph and the backbone can be a measure.
:func:`~nx_backbone.reachability` takes a single graph, so wrap it::

    def reachability(original, backbone):
        return nb.reachability(backbone)

    results = nb.compare_backbones(
        G,
        backbones,
        measures=[nb.edge_fraction, nb.node_fraction, nb.weight_fraction, reachability],
    )

    print(f"{'Method':16s} {'Edges':>8s} {'Nodes':>8s} {'Weight':>8s} {'Reach':>8s}")
    for name, row in results.items():
        print(f"{name:16s}", *(f"{value:8.1%}" for value in row.values()))

.. code-block:: none

    Method              Edges    Nodes   Weight    Reach
    disparity            3.5%    13.0%    17.1%     1.0%
    noise_corrected     49.6%    92.2%    72.9%    49.2%
    metric              64.2%   100.0%    82.8%   100.0%
    mst                 29.9%   100.0%    44.6%   100.0%
    strongest_3         65.0%   100.0%    79.1%   100.0%

Which measure to look at depends on what you do with the backbone next. Paths and
diffusion need a high **reachability**, the share of node pairs that are still joined. A
picture needs few **edges**. If every **node** must appear in the result, look at the
share of nodes. See :doc:`/user_guide/evaluation` for the other measures.

The backbones here differ in size, and most measures grow with size. A backbone with twice as many edges will usually keep more
nodes, whatever the method. To compare the *choice* of edges, give every method the same number of them. This works for
methods with a score::

    same_size = {
        "disparity": nb.fraction_filter(
            nb.disparity_filter(G), "disparity_pvalue", 0.3, ascending=True
        ),
        "noise_corrected": nb.fraction_filter(
            nb.noise_corrected_filter(G), "nc_pvalue", 0.3, ascending=True
        ),
        "salience": nb.fraction_filter(
            nb.high_salience_skeleton(G), "salience", 0.3, ascending=False
        ),
    }

A share of the edges is not a significance level, so do not call these backbones
significant.

Do they keep the same edges?
----------------------------

Similar measures do not mean the same edges. The Jaccard index of two backbones is the number of edges that both keep, divided
by the number that at least one keeps. It is 1 if they are the same, and 0 if they have no edge in common::

    edges = {name: {frozenset(e) for e in B.edges()} for name, B in backbones.items()}
    a, b = edges["metric"], edges["mst"]
    print(f"Jaccard(metric, mst) = {len(a & b) / len(a | b):.2f}")

.. code-block:: none

    Jaccard(metric, mst) = 0.47

.. page-figure:: comparing_methods/agreement

Edges that every method keeps
-----------------------------

:func:`~nx_backbone.consensus_backbone` keeps the edges that are in all the backbones::

    consensus = nb.consensus_backbone(
        backbones["disparity"], backbones["metric"], backbones["mst"]
    )
    print(f"Consensus backbone: {consensus.number_of_edges()} edges")

.. code-block:: none

    Consensus backbone: 8 edges

.. page-figure:: comparing_methods/consensus

A consensus is a cautious choice, because it cannot be larger than its smallest member.
It is not a proof: methods that share an assumption can agree on the same mistake.
Combine methods that test different things, and report which ones you used.
