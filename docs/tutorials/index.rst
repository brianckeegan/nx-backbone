Tutorials
=========

The *narrative tutorials* explain why a method behaves as it does, with figures. The
*how-to pages* show the calls, method by method. The figures and numbers of the
narrative ones are computed when the documentation is built.

Start here
----------

After the :doc:`../quickstart`, read these two in order. The first is short: two flow charts
of the whole way, and one network that follows them. The second is a case study that takes
two weighted networks from a tangled drawing to a reported backbone and explains why each
step is needed.

.. toctree::
   :maxdepth: 1

   /auto_examples/start_here/plot_backbone_lifecycle
   /auto_examples/start_here/plot_hairball_to_backbone

Which backbone?
---------------

Questions to settle before you choose a method:

.. toctree::
   :maxdepth: 1

   /auto_examples/backbone_size/plot_backbone_size
   /auto_examples/what_survives/plot_what_survives

By network type
---------------

Narrative tutorials for each kind of network:

.. toctree::
   :maxdepth: 1

   /auto_examples/bipartite/plot_bipartite_projections
   /auto_examples/hypergraphs/plot_hypergraph_backbones
   /auto_examples/temporal/plot_temporal_backbones
   /auto_examples/directed_signed/plot_directed_signed

Short how-to pages for each kind of network:

.. toctree::
   :maxdepth: 2

   statistical_backbone
   proximity_scoring
   structural_methods
   bipartite_backbone
   hypergraph_backbone
   unweighted_sparsification
   temporal_backbones

Going further
-------------

More narrative tutorials, and pages on comparing, validating and benchmarking backbones.

.. toctree::
   :maxdepth: 1

   /auto_examples/statistical_nulls/plot_statistical_nulls
   /auto_examples/statistical_nulls/plot_adapting_nulls
   /auto_examples/correlation/plot_correlation_networks
   /auto_examples/structural_proximity/plot_structural_proximity_tutorial
   /auto_examples/weight_meaning/plot_what_your_weights_mean
   /auto_examples/r_and_scale/plot_coming_from_r
   /auto_examples/r_and_scale/plot_scaling_up
   /auto_examples/validation/plot_compare_validate_report

.. toctree::
   :maxdepth: 2

   comparing_methods
   validating_backbones
   les_miserables_benchmark
   graph_gallery
