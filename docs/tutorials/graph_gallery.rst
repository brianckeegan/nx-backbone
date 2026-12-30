Method Gallery
==============

If you want to know what a method does, look at a picture first. The gallery has one for every method in this package, and all are
drawn the same way: kept edges in blue, removed edges in faint gray. All figures of a network share one layout, so a node sits in
the same place in every figure and you can compare the methods. The figures are generated when the documentation is
built, so they show what the current code returns. Each caption gives the number of edges and nodes that the backbone keeps.

Side by side
------------

The executed example below runs the statistical and structural methods on
Les Misérables and draws them as small multiples, with a bar chart of the
edges each one keeps.

.. toctree::
   :maxdepth: 2

   /auto_examples/graph_comparison/index

One figure per method
---------------------

The grid below shows one backbone from each API page, drawn the same way, as
a map of what the gallery holds:

.. page-figure:: graph_gallery/overview

The full-size figure for each method is on its API page, next to the
function's documentation:

- :doc:`../api/statistical` (Les Misérables)
- :doc:`../api/structural` (Les Misérables)
- :doc:`../api/proximity` (Les Misérables)
- :doc:`../api/hybrid` (Les Misérables)
- :doc:`../api/unweighted` (unweighted Les Misérables)
- :doc:`../api/bipartite` (Davis Southern Women, including a signed backbone)
- :doc:`../api/hypergraph` (Davis Southern Women as a hypergraph)
- :doc:`../api/temporal` (the synthetic snapshots of
  :doc:`temporal_backbones`)

The figures are drawn by ``scripts/generate_visualizations.py`` with the
shared figure style in ``docs/_figures/style.py``.
