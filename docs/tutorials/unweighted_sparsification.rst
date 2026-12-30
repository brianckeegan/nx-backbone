Unweighted Graph Sparsification
================================

If your network has no weights, or you do not trust them, use the methods of
:mod:`~nx_backbone.unweighted`. They choose edges from the shape of the network alone.

.. seealso::

   :ref:`sphx_glr_auto_examples_structural_proximity_plot_structural_proximity_tutorial.py`,
   a narrative tutorial with figures comparing ``lspar`` (both conventions),
   ``local_degree`` and ``sparsify(umst=True)`` on one layout.

Setup
-----

::

    import networkx as nx
    import nx_backbone as nb

    G_full = nx.les_miserables_graph()
    G = nx.Graph()
    G.add_nodes_from(G_full.nodes(data=True))
    G.add_edges_from(G_full.edges())
    print(f"Original: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")

The sparsify pipeline
---------------------

The :func:`~nx_backbone.sparsify` function implements a four-step pipeline:

1. **Score**: Assign a score to each edge based on a chosen metric
2. **Normalize**: Optionally rank-transform scores within each node's neighborhood
3. **Filter**: Select edges based on the normalized scores
4. **Connect** (optional): Add the union of all minimum spanning trees of the
   edge-score graph (lower score = more important) to ensure connectivity

Edge scoring methods
^^^^^^^^^^^^^^^^^^^^

The ``escore`` parameter controls how edges are scored:

- ``"jaccard"``: Jaccard similarity of endpoint neighborhoods (default)
- ``"degree"``: Degree of the neighbor (each endpoint scores the edge by the
  degree of the *other* endpoint)
- ``"triangles"``: Number of triangles containing the edge
- ``"quadrangles"``: Number of quadrangles containing the edge
- ``"random"``: Random scores (baseline)

::

    # Jaccard scoring (default)
    scored_jaccard = nb.sparsify(G, escore="jaccard", s=0.5)
    backbone_jaccard = nb.boolean_filter(scored_jaccard, "sparsify_keep")
    print(f"Jaccard: {backbone_jaccard.number_of_edges()} edges")

    # Degree scoring
    scored_degree = nb.sparsify(G, escore="degree", s=0.5)
    backbone_degree = nb.boolean_filter(scored_degree, "sparsify_keep")
    print(f"Degree: {backbone_degree.number_of_edges()} edges")

    # Triangle scoring
    scored_tri = nb.sparsify(G, escore="triangles", s=0.5)
    backbone_tri = nb.boolean_filter(scored_tri, "sparsify_keep")
    print(f"Triangles: {backbone_tri.number_of_edges()} edges")

Any other score
^^^^^^^^^^^^^^^

``weight=`` ranks the edges by an edge attribute instead: the weights, or the score of
another function. Larger must mean more important. This keeps the ``ceil(d**0.5)`` heaviest
edges of each node with ``d`` neighbors, so nodes with many neighbors keep more edges than
with :func:`~nx_backbone.strongest_n_ties`::

    # Rank by the edge weights
    scored_weight = nb.sparsify(G_full, weight="weight", s=0.5)
    backbone_weight = nb.boolean_filter(scored_weight, "sparsify_keep")
    print(f"Weight: {backbone_weight.number_of_edges()} edges")

    # Rank by the score of another function
    scored_ra = nb.resource_allocation_index(G)
    scored_ra = nb.sparsify(scored_ra, weight="resource_allocation", s=0.5)
    backbone_ra = nb.boolean_filter(scored_ra, "sparsify_keep")
    print(f"Resource allocation: {backbone_ra.number_of_edges()} edges")

Normalization
^^^^^^^^^^^^^

The ``normalize`` parameter controls normalization:

- ``"rank"``: Rank-transform scores within each node's neighborhood (default)
- ``None``: Skip normalization

::

    scored_ranked = nb.sparsify(G, normalize="rank", s=0.5)
    backbone_ranked = nb.boolean_filter(scored_ranked, "sparsify_keep")
    scored_raw = nb.sparsify(G, normalize=None, filter="threshold", s=0.5)
    backbone_raw = nb.boolean_filter(scored_raw, "sparsify_keep")

Filtering
^^^^^^^^^

The ``filter`` parameter controls how edges are selected:

- ``"degree"``: Keep the top ``ceil(d^s)`` edges per node, where ``d`` is the
  node's degree and ``s`` controls sparsity (default)
- ``"threshold"``: Keep edges with score >= ``s``

The ``s`` parameter controls the level of sparsification. For degree filtering,
lower values produce sparser backbones::

    # More aggressive (sparser)
    sparse = nb.boolean_filter(nb.sparsify(G, s=0.3), "sparsify_keep")
    print(f"s=0.3: {sparse.number_of_edges()} edges")

    # Less aggressive (denser)
    dense = nb.boolean_filter(nb.sparsify(G, s=0.7), "sparsify_keep")
    print(f"s=0.7: {dense.number_of_edges()} edges")

Sweeping ``s`` from 0 to 1 shows the whole range each sparsifier covers,
including the wrappers and the UMST option described below:

.. page-figure:: unweighted_sparsification/edges-vs-s

UMST connectivity guarantee
^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Set ``umst=True`` to add the union of all minimum spanning trees of the edge
scores (every edge that belongs to *some* minimum spanning tree, so ties do
not make the result depend on node order), guaranteeing
that the backbone is connected (if the original graph is connected)::

    backbone = nb.boolean_filter(nb.sparsify(G, s=0.3, umst=True), "sparsify_keep")
    print(f"Connected: {nx.is_connected(backbone)}")

Convenience wrappers
--------------------

Two pre-configured wrappers are available:

**LSpar** (Satuluri et al., 2011): Uses Jaccard scoring, rank normalization,
and degree filtering::

    backbone = nb.boolean_filter(nb.lspar(G, s=0.5), "sparsify_keep")
    print(f"LSpar: {backbone.number_of_edges()} edges")

**Local degree** (Hamann et al., 2016): Uses degree scoring, rank
normalization, and degree filtering::

    backbone = nb.boolean_filter(nb.local_degree(G, s=0.3), "sparsify_keep")
    print(f"Local degree: {backbone.number_of_edges()} edges")

.. page-figure:: gallery:unweighted/local_degree

Comparing unweighted methods
-----------------------------

::

    backbones = {
        "lspar_0.3": nb.boolean_filter(nb.lspar(G, s=0.3), "sparsify_keep"),
        "lspar_0.5": nb.boolean_filter(nb.lspar(G, s=0.5), "sparsify_keep"),
        "local_degree_0.3": nb.boolean_filter(nb.local_degree(G, s=0.3), "sparsify_keep"),
        "local_degree_0.5": nb.boolean_filter(nb.local_degree(G, s=0.5), "sparsify_keep"),
    }

    for name, bb in backbones.items():
        ef = nb.edge_fraction(G, bb)
        reach = nb.reachability(bb)
        print(f"{name:20s}: {bb.number_of_edges()} edges ({ef:.1%}), reachability={reach:.1%}")
