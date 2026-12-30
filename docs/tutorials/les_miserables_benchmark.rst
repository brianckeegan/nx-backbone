Les Miserables Benchmark
========================

This page lists how many edges of the same network each method keeps. The network is
NetworkX's built-in ``nx.les_miserables_graph()``. Use it to check your installation, or to see roughly how strict a method
is with its usual settings. It treats every method in the same way:

1. Run a scoring method that returns the full graph with edge attributes.
2. Apply a filter (``threshold_filter``, ``fraction_filter``, or ``boolean_filter``).
3. Count the edges of the filtered graph.

If a filtered graph has as many edges as the original one, something is probably wrong with the settings, so the code
below then warns.

.. seealso::

   See the narrative tutorial: :ref:`Start here, section 4: comparing
   methods <hb-compare>`, on why methods keep such different backbones and
   how to compare them beyond edge counts. The benchmark itself is explained
   in :doc:`/auto_examples/validation/plot_compare_validate_report`.

Setup
-----

::

    import warnings
    import networkx as nx
    import nx_backbone as nb

    G = nx.les_miserables_graph()
    G_unweighted = nx.Graph()
    G_unweighted.add_nodes_from(G.nodes(data=True))
    G_unweighted.add_edges_from(G.edges())

    ORIGINAL_EDGES = G.number_of_edges()  # 254

    def warn_if_no_reduction(name, filtered):
        if filtered.number_of_edges() == ORIGINAL_EDGES:
            warnings.warn(
                f"{name}: filtered graph has the same number of edges as "
                f"the original ({ORIGINAL_EDGES}). Re-test and validate.",
                UserWarning,
            )

Filtered Edge Counts
--------------------

All counts below are after explicit filtering. They are computed when the documentation
is built, from the same method definitions whose counts the test suite pins
(``tests/test_les_miserables.py``), so the table matches the installed version of the
library. Methods marked *unweighted* run on ``G_unweighted``; every other method runs on
the weighted graph ``G``.

The counts show what the code does, not which backbone to use. The tests are cut at a
plain 0.05. In a sparse network like this one, the noise-corrected, marginal likelihood,
hypergeometric and ECM filters then keep many edges by chance (:ref:`sparse-networks`).

.. les-miserables-table::

The same counts as a chart, grouped by method family:

.. page-figure:: les_miserables_benchmark/edges-kept

Reproducibility Script
----------------------

The table is generated from the case list below, kept in
``benchmarks/benchmarks/les_miserables.py`` in the source repository. Each
case names a scorer, its keyword arguments, and the filter applied to its
scores:

.. literalinclude:: ../../benchmarks/benchmarks/les_miserables.py
   :language: python
   :start-after: # -- cases
   :end-before: # -- end cases

Each case expands to one score-then-filter call, for example::

    H = nb.threshold_filter(nb.disparity_filter(G), "disparity_pvalue", 0.05, mode="below")
    H = nb.threshold_filter(nb.noise_corrected_filter(G), "nc_pvalue", 0.05, mode="below")
    H = nb.boolean_filter(nb.multiple_linkage_analysis(G), "mla_keep")

From a checkout of the repository, the whole table can be reproduced with::

    import warnings

    from benchmarks.benchmarks.les_miserables import CASES, graph_for

    for case in CASES:
        G = graph_for(case)
        filtered = case.run(G)
        if filtered.number_of_edges() == G.number_of_edges():
            warnings.warn(f"{case.name}: no edge was removed", UserWarning)
        print(case.name, filtered.number_of_edges())

.. code-block:: none

    disparity_filter 9
    noise_corrected_filter 126
    noise_corrected_filter(pvalue_method='delta') 195
    noise_corrected_filter(method='zscore') 98
    marginal_likelihood_filter 126
    ...
