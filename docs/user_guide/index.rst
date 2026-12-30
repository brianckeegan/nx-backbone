User Guide
==========

The user guide explains how to get from your data to a backbone that you can defend. If you are new to
backbones, read :doc:`/concepts` first and then the four pages under *Make a backbone*, in order. If you
know what you are looking for, go straight to :doc:`choosing_method`. The other pages are for special
cases and for looking things up.

**Basics**

- :doc:`/concepts`: what a backbone is, the kinds of methods, how to read a p-value, and a
  glossary.

**Make a backbone**

- :doc:`your_data`: get a graph from a table, a matrix, correlations or several networks.
- :doc:`workflow`: the two steps, and the name of every method's score.
- :doc:`choosing_method`: from your data and your question to one method, and what to do if
  the result is empty or keeps almost everything.
- :doc:`evaluation`: check a backbone, compare several, and report one.

**Special cases**

- :doc:`directed_graphs`: what the tests compare when edges have a direction.
- :doc:`weight_transforms`: what units, shares and logarithms do to each method.
- :doc:`coarsening`: merge nodes instead of dropping edges, by groups that you have, communities,
  similar edges or roles.
- :doc:`temporal`: snapshots, events and spans, and how to convert between them.

**How the methods behave**

- :doc:`network_benchmark`: what methods keep on the example networks, and which agree.
- :doc:`network_breakup`: when a network falls apart as methods get stricter.
- :doc:`network_drawings`: the backbones of all example networks, drawn.
- :doc:`complexity`: which methods are fast enough for a large network.

**Reference**

- :doc:`datasets`: the example networks, with sources and licenses.
- :doc:`backends`: run functions on NetworkX backends.

.. toctree::
   :hidden:
   :maxdepth: 2

   /concepts
   your_data
   workflow
   choosing_method
   evaluation
   directed_graphs
   weight_transforms
   coarsening
   temporal
   network_benchmark
   network_breakup
   network_drawings
   complexity
   datasets
   backends
