API Reference
=============

Every public function, by module. To find the function you need, start with
:doc:`../user_guide/choosing_method`.

Each entry has a runnable example, on ``nx.les_miserables_graph()`` or, for
two-mode networks, ``nx.davis_southern_women_graph()``, and its time and space
complexity, which :doc:`../user_guide/complexity` puts side by side. Most module
pages end with a gallery of what each method keeps.

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - Module
     - Description
   * - :doc:`statistical`
     - Tests of edge weights against a null model, and rules that choose the size of the backbone from the weights
   * - :doc:`structural`
     - Backbones that preserve something: strong ties, distances, connectivity, planarity, cores, cuts, holes, or the hierarchy in a flow
   * - :doc:`proximity`
     - Scores of how well the network around an edge supports it, from shared neighbors to models of the whole network
   * - :doc:`hybrid`
     - A test of an edge's share of the shortest paths, adjusted for degree (GLAB)
   * - :doc:`bipartite`
     - Projections of two-mode networks, and their null models
   * - :doc:`hypergraph`
     - Backbones, sparsifiers and tests for hypergraphs, and conversion to and from other libraries (``hypergraph`` and ``hypergraph_io``)
   * - :doc:`unweighted`
     - Sparsification of graphs without weights
   * - :doc:`filters`
     - Cutting a scored graph: thresholds, fractions, flags, consensus, multiple-testing correction; preparing weights
   * - :doc:`wrappers`
     - Scoring and filtering in one call, from a graph, a matrix or a table
   * - :doc:`measures`
     - How much a backbone keeps, how stable it is, whether a null model fits, and association with another network
   * - :doc:`visualization`
     - Drawing a backbone over its graph
   * - :doc:`describe`
     - Methods-section text and citations for a backbone
   * - :doc:`coarsening`
     - Smaller networks whose nodes are groups of nodes
   * - :doc:`equivalence`
     - Groups of nodes with the same position in a network
   * - :doc:`convert`
     - Graphs from matrices and data frames, and from correlation matrices
   * - :doc:`datasets`
     - Networks that ship with the package, with their citations and licenses
   * - :doc:`temporal`
     - Networks over time: conversion between snapshots, events and spans, and scores across time steps (``temporal`` and ``temporal_io``)

.. toctree::
   :maxdepth: 1
   :hidden:

   statistical
   structural
   proximity
   hybrid
   bipartite
   hypergraph
   unweighted
   filters
   wrappers
   measures
   visualization
   describe
   coarsening
   equivalence
   convert
   datasets
   temporal
