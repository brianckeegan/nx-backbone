Tutorials
=========

There are two kinds of tutorials. The *narrative tutorials* follow one network from a question to an
answer, with figures, and explain why a method behaves as it does. Read them to learn. The *how-to
pages* are shorter and show the calls, method by method. Use them when you know what you want
to do. All figures and numbers in the narrative tutorials are computed when the documentation is
built, so your own computer should give the same ones.

Start here
----------

After the :doc:`../quickstart`, read these two in order. The first is short: flow charts of the whole
way, and one network that follows them. The second takes two weighted networks from a tangled drawing
to a reported backbone, and explains why each step is needed.

.. toctree::
   :maxdepth: 1

   /auto_examples/start_here/plot_backbone_lifecycle
   /auto_examples/start_here/plot_hairball_to_backbone

Which backbone?
---------------

Two decisions come before the choice of a method: how many edges to keep, and which property of
the network has to survive.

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

Fewer nodes instead of fewer edges
----------------------------------

Merge airports into cities, and see which connections appear only then. The second tutorial merges the
left and right cells of a worm, and combines that with a backbone, for an analysis and for a drawing:

.. toctree::
   :maxdepth: 1

   /auto_examples/coarsening/plot_airports_to_cities
   /auto_examples/coarsening/plot_merge_and_backbone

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
