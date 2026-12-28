nx-backbone
===========

.. image:: _static/logo-light.svg
   :class: only-light
   :width: 100%
   :alt: The name nx-backbone in blue ties, inside a network of thin gray ties.

.. image:: _static/logo-dark.svg
   :class: only-dark
   :width: 100%
   :alt: The name nx-backbone in blue ties, inside a network of thin gray ties.

**Backbone extraction algorithms for complex networks, built on NetworkX.**

Many networks have too many links to see or to study. A *backbone* keeps the links that
matter for a question and drops the rest. ``nx-backbone`` has methods for weighted,
unweighted, directed, bipartite, temporal and higher-order (hypergraph) networks. They
work the same way: a method scores every link of a NetworkX graph, and a filter keeps
the links that pass.

.. tip::

   **New here?** After the :doc:`quickstart`, start with
   :doc:`auto_examples/start_here/plot_hairball_to_backbone`, a worked case study of the
   whole workflow: why a backbone, scoring and filtering, choosing alpha and
   corrections, comparing and validating backbones, and reporting them. If you know what
   you need, :doc:`user_guide/choosing_method` leads to one method. To start from a file
   of your own, see :ref:`own-network`.

.. list-table::
   :header-rows: 1
   :widths: 45 55

   * - Your question
     - Where to look
   * - Which links are heavier than chance?
     - :doc:`tutorials/statistical_backbone`, for example
       :func:`~nx_backbone.disparity_filter`
   * - What is the least that keeps distances, connections or flow?
     - :doc:`tutorials/structural_methods`, for example
       :func:`~nx_backbone.metric_backbone`
   * - Which links are inside groups, and which are bridges?
     - :doc:`tutorials/proximity_scoring`, for example
       :func:`~nx_backbone.jaccard_backbone`
   * - Who shares more events, papers or votes than expected?
     - :doc:`tutorials/bipartite_backbone`, for example :func:`~nx_backbone.sdsm`
   * - Which groups of any size matter?
     - :doc:`tutorials/hypergraph_backbone`, for example
       :func:`~nx_backbone.mdl_hypergraph_backbone`
   * - What if links have no weights?
     - :doc:`tutorials/unweighted_sparsification`, for example
       :func:`~nx_backbone.lspar`
   * - What if the network changes over time?
     - :doc:`tutorials/temporal_backbones`, for example
       :func:`~nx_backbone.flatten_temporal`
   * - What if I have a table or a correlation matrix?
     - :doc:`user_guide/your_data`, for example :func:`~nx_backbone.to_graph` and
       :func:`~nx_backbone.correlation_filter`
   * - Can I trust the backbone, and how do I report it?
     - :doc:`tutorials/validating_backbones`, for example
       :func:`~nx_backbone.check_null` and :func:`~nx_backbone.describe_backbone`

The :doc:`glossary` explains the words, such as :term:`p-value` and :term:`null model`, and
the :doc:`API reference <api/index>` lists every function by module. All functions have
type annotations, and those that take and return graphs can run on NetworkX backends
(:doc:`user_guide/backends`).

.. toctree::
   :maxdepth: 2
   :caption: Getting Started

   install
   quickstart
   concepts
   glossary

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

   changelog
   roadmap
   contributing
