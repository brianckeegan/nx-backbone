Backends
========

This page is for people who already use a NetworkX backend, or who have a machine with many
processors. For everyone else, the package works without any of it.

A *backend* is a separate package that runs NetworkX algorithms in a faster way: `nx-parallel
<https://github.com/networkx/nx-parallel>`_ on several processor cores at once, or `nx-cugraph
<https://github.com/rapidsai/nx-cugraph>`_ on an NVIDIA graphics card. You keep calling the same
functions, and NetworkX hands the work to the backend. This is called *dispatching*. NetworkX's
`backends guide <https://networkx.org/documentation/stable/reference/backends.html>`_ explains how to
install and configure them.

What is dispatchable
--------------------

A function that NetworkX can hand over is called dispatchable. Here these are all functions that take
a graph and return a scored copy of it:

- statistical scorers (``disparity_filter``, ``noise_corrected_filter``,
  ``marginal_likelihood_filter``, ``hypergeometric_filter``,
  ``covariate_filter``, ``ecm_filter``,
  ``direction_filter``, ``lans_filter``, ``multiple_linkage_analysis``,
  ``mdl_backbone``, ``polya_filter``, ``gloss_filter``);
- every structural method (``global_threshold_filter``, ``metric_backbone``,
  ``h_backbone``, ``maximum_spanning_tree_backbone``, ...);
- proximity scores, ``glab_filter``, and the unweighted sparsifiers
  (``sparsify``, ``lspar``, ``local_degree``);
- ``multigraph_to_weighted``, ``threshold_filter``, ``fraction_filter``,
  ``boolean_filter``, and ``transform_weights``.

These functions accept the ``backend=`` keyword and follow
``nx.config.backend_priority``. They are registered under the dispatch name
``"backbone_" + name`` (``disparity_filter`` is ``"backbone_disparity_filter"``),
because NetworkX keeps one registry of names for all packages:
``adamic_adar_index`` and ``resource_allocation_index`` are already NetworkX
link-prediction functions, which nx-parallel implements.

The other functions are not dispatchable, because dispatching needs a graph as the input:

- the bipartite functions also accept incidence matrices, and ``to_graph``, ``correlation_filter``
  and ``partial_correlation_filter`` take matrices;
- the hypergraph functions take lists of hyperedges;
- the evaluation measures and ``select_threshold`` return numbers;
- ``bootstrap_support`` takes another method as an argument (backends can still run that method);
- ``consensus_backbone`` takes any number of graphs;
- the temporal functions take several graphs, or a multigraph of events or spans.

Using a backend
---------------

No backend implements a ``backbone_*`` function yet, so
``backend="parallel"`` raises ``NotImplementedError``. ``backend="networkx"``
(the default) always works:

.. code-block:: python

    import networkx as nx
    import nx_backbone as nb

    G = nx.les_miserables_graph()
    H = nb.metric_backbone(G, backend="networkx")

A backend can still run the NetworkX algorithms that the backbone methods call, such as
``edge_betweenness_centrality`` (``edge_betweenness_filter``, ``h_backbone``). Without a backend,
these two search with SciPy instead, which was faster on a machine with 4 CPUs (see below).
List the backend in ``nx.config.backend_priority``; the
backbone function runs its own code, and each NetworkX algorithm that
the backend implements runs on the backend:

.. code-block:: python

    # pip install nx-parallel
    with nx.config.backend_priority(algos=["parallel"]):
        H = nb.edge_betweenness_filter(G)

    # or for the whole session
    nx.config.backend_priority.algos = ["parallel"]

Setting the environment variable ``NETWORKX_BACKEND_PRIORITY=parallel``
before importing NetworkX does the same. nx-parallel's own settings, such as
the number of jobs, are under ``nx.config.backends.parallel``.

NetworkX caches the converted graph on the input graph
(``G.__networkx_cache__``), so a second call on the same graph skips the
conversion and warns that the cache is being used. The cache is only correct
if the graph has not been modified in place since; see
``nx.config.cache_converted_graphs`` and
``nx.config.warnings_to_ignore``.

Measured timings
----------------

On an ordinary computer, a backend is usually not worth the trouble. Since version 0.6.0, the methods that search
shortest paths from every node do it with SciPy on one processor, and this was as fast as
nx-parallel with four, or faster.

The table shows three methods on a random network with 1,000 nodes and 2,991 edges, in seconds. The
first column is the code of version 0.5.0, which searched with NetworkX. "Now" is the current code, and
the last column is the same with nx-parallel in ``backend_priority``:

===========================  =====  =====  ===========
Method                       0.5.0  Now    nx-parallel
===========================  =====  =====  ===========
``edge_betweenness_filter``  3.11   0.44   1.32
``h_backbone``               1.36   0.44   0.62
``glab_filter``              4.58   0.43   0.45
===========================  =====  =====  ===========

.. page-figure:: backends/timings

``scripts/benchmark_backends.py`` measured this on 2026-12-28: best of 3 runs, Python 3.13, NetworkX
3.7, 4 CPUs, nx-parallel 0.4 with its default ``n_jobs=-1``, on a Barabási-Albert graph with integer
weights (the seeded graph in ``benchmarks/benchmarks/_data.py``).

``glab_filter``, ``metric_backbone`` and ``high_salience_skeleton`` always use SciPy, so a
backend does not change them. The other two use a backend if you list one. With 3,000
nodes, nx-parallel took 15 instead of 4.4 seconds for ``edge_betweenness_filter`` and 7.3
instead of 4.4 for ``h_backbone``. A machine with many more processors, or a graphics card, may still
be faster with a backend. That has not been measured, so try both.

The scores of a backend can differ in the last bits, because it adds them up in a
different order.

Testing with a backend
----------------------

This section is for people who develop a backend or this package. The test suite can run through
NetworkX's dispatching, as NetworkX's own tests do. ``nx_loopback`` is a backend for tests that ships
with NetworkX. With it, every call converts its input graphs, runs, and checks that the result equals
the plain NetworkX result::

    NETWORKX_TEST_BACKEND=nx_loopback pytest --doctest-modules nx_backbone tests

Add ``NETWORKX_FALLBACK_TO_NX=1`` to run with NetworkX the functions a
backend does not implement, instead of marking their tests as expected
failures.

The narrative guide :doc:`/auto_examples/r_and_scale/plot_scaling_up` shows
run times measured at build time and the other ways to
handle large networks.
