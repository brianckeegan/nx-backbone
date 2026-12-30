nx-backbone
===========

.. image:: _static/logo-light.svg
   :class: only-light
   :width: 100%
   :alt: The name nx-backbone in blue edges, inside a network of thin gray edges.

.. image:: _static/logo-dark.svg
   :class: only-dark
   :width: 100%
   :alt: The name nx-backbone in blue edges, inside a network of thin gray edges.

**Backbone extraction algorithms for complex networks, built on NetworkX.**

A network of a few thousand people can have hundreds of thousands of edges, too many to draw
and too many to think about. A *backbone* is a smaller version of it, with only the edges
that matter for your question. ``nx-backbone`` finds it in two steps. First, a
method gives every edge of a NetworkX graph a score, such as how
often chance alone would give it so large a weight. Then a filter keeps the edges that pass. There are methods for
weighted, unweighted, directed, bipartite and temporal networks, and for hypergraphs, where
a method takes a list of groups and returns the ones to keep. Other functions make a network smaller
by *merging nodes* instead, such as the airports of one city, and measure what gets lost.

These pages assume some Python, the basics of networks (nodes, edges, degree), and for the
statistical methods a first course in statistics. They explain the rest as it comes up.

**New here?** Read these in order:

1. :doc:`install`
2. :doc:`quickstart`: a first backbone, and one from your own file
3. :doc:`user_guide/choosing_method`: which method fits your data and your question
4. :doc:`auto_examples/start_here/plot_backbone_lifecycle`: the whole way in flow
   charts, with one network that follows them
5. :doc:`auto_examples/start_here/plot_hairball_to_backbone`: a case study, from a tangled
   drawing to a reported backbone, with the reasons

After that, go by your question:

.. list-table::
   :header-rows: 1
   :widths: 45 55

   * - Your question
     - Where to look
   * - Which edges are heavier than chance?
     - :doc:`tutorials/statistical_backbone`, for example
       :func:`~nx_backbone.disparity_filter`
   * - What is the least that keeps distances, connections or flow?
     - :doc:`tutorials/structural_methods`, for example
       :func:`~nx_backbone.metric_backbone`
   * - Which edges are inside groups, and which are bridges?
     - :doc:`tutorials/proximity_scoring`, for example
       :func:`~nx_backbone.jaccard_backbone`
   * - Who shares more events, papers or votes than expected?
     - :doc:`tutorials/bipartite_backbone`, for example :func:`~nx_backbone.sdsm`; or
       :func:`~nx_backbone.transitivity_filter` to keep the events, papers or votes
   * - Which groups of any size matter?
     - :doc:`tutorials/hypergraph_backbone`, for example
       :func:`~nx_backbone.mdl_hypergraph_backbone`
   * - What if edges have no weights?
     - :doc:`tutorials/unweighted_sparsification`, for example
       :func:`~nx_backbone.lspar`
   * - What if the network changes over time?
     - :doc:`tutorials/temporal_backbones`, for example
       :func:`~nx_backbone.flatten_temporal`
   * - What if I have a table or a correlation matrix?
     - :doc:`user_guide/your_data`, for example :func:`~nx_backbone.to_graph` and
       :func:`~nx_backbone.correlation_filter`
   * - How do I get fewer nodes instead of fewer edges?
     - :doc:`user_guide/coarsening`, for example :func:`~nx_backbone.coarsen_graph` and
       :func:`~nx_backbone.matching_coarsening`
   * - Can I trust the backbone, and how do I report it?
     - :doc:`tutorials/validating_backbones`, for example
       :func:`~nx_backbone.check_null` and :func:`~nx_backbone.describe_backbone`

The :ref:`glossary` explains the words, such as :term:`p-value` and :term:`null model`, and
the :doc:`API reference <api/index>` lists every function by module. All functions have
type annotations, and those that take and return graphs can run on NetworkX backends
(:doc:`user_guide/backends`).

.. toctree::
   :maxdepth: 2
   :caption: Getting Started

   install
   quickstart

.. toctree::
   :maxdepth: 2
   :caption: User Guide

   user_guide/index

.. toctree::
   :maxdepth: 2
   :caption: Tutorials

   tutorials/index

.. toctree::
   :maxdepth: 2
   :caption: API Reference

   api/index

.. toctree::
   :maxdepth: 1
   :caption: Development

   development
