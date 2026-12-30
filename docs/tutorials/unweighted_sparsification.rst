Unweighted Graph Sparsification
================================

Many networks only say *whether* two nodes are linked: friendships on a website, references between papers. There is no weight
to test, and a backbone has to come from the shape of the network alone. The methods of :mod:`~nx_backbone.unweighted` do
this. They are also useful if your network has weights that you do not trust.

Their main idea is simple. Give every edge a score, then let every node keep its best edges. This is more careful than one
cutoff for the whole network, which could leave whole regions without edges.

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

.. code-block:: none

    Original: 77 nodes, 254 edges

The sparsify pipeline
---------------------

:func:`~nx_backbone.sparsify` works in four steps, and has an argument for each:

1. **Score** (``escore``): Give each edge a score, for example how many neighbors its two ends share.
2. **Normalize** (``normalize``): Replace the scores by ranks among the edges of each node, so that a node with low
   scores everywhere still has a best edge.
3. **Filter** (``filter`` and ``s``): Keep the best-ranked edges of each node.
4. **Connect** (``umst``, optional): Add the edges that are needed to keep the network connected.

Edge scoring methods
^^^^^^^^^^^^^^^^^^^^

The score decides what the backbone shows. Shared neighbors (``"jaccard"``, ``"triangles"``) favor edges inside groups, and
``"degree"`` favors edges to hubs:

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

.. code-block:: none

    Jaccard: 174 edges
    Degree: 206 edges
    Triangles: 218 edges

Any other score
^^^^^^^^^^^^^^^

You are not limited to these scores. ``weight=`` ranks the edges by an edge attribute instead: the weights, or the score of
another function. Larger must mean more important. This keeps the ``ceil(d**0.5)`` heaviest
edges of each node with ``d`` neighbors: 2 of 4, 4 of 16, 6 of 36. Nodes with many neighbors keep more edges than
with :func:`~nx_backbone.strongest_n_ties`, but a smaller share of them::

    # Rank by the edge weights
    scored_weight = nb.sparsify(G_full, weight="weight", s=0.5)
    backbone_weight = nb.boolean_filter(scored_weight, "sparsify_keep")
    print(f"Weight: {backbone_weight.number_of_edges()} edges")

    # Rank by the score of another function
    scored_ra = nb.resource_allocation_index(G)
    scored_ra = nb.sparsify(scored_ra, weight="resource_allocation", s=0.5)
    backbone_ra = nb.boolean_filter(scored_ra, "sparsify_keep")
    print(f"Resource allocation: {backbone_ra.number_of_edges()} edges")

.. code-block:: none

    Weight: 168 edges
    Resource allocation: 178 edges

Normalization
^^^^^^^^^^^^^

Ranks make nodes comparable. In a dense group all scores are high, and in a sparse region all are low; a rank only says
how an edge compares with the others of the same node:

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

``s`` sets how strict the filter is. For ``"degree"``, a node with 16 neighbors keeps 3 of them at ``s=0.3``, 4 at 0.5, and 7 at
0.7. The number is an exponent and not a share, so it cuts nodes with many neighbors the most::

    # More aggressive (sparser)
    sparse = nb.boolean_filter(nb.sparsify(G, s=0.3), "sparsify_keep")
    print(f"s=0.3: {sparse.number_of_edges()} edges")

    # Less aggressive (denser)
    dense = nb.boolean_filter(nb.sparsify(G, s=0.7), "sparsify_keep")
    print(f"s=0.7: {dense.number_of_edges()} edges")

.. code-block:: none

    s=0.3: 154 edges
    s=0.7: 217 edges

Sweeping ``s`` from 0 to 1 shows the whole range each sparsifier covers,
including the wrappers and the UMST option described below:

.. page-figure:: unweighted_sparsification/edges-vs-s

UMST connectivity guarantee
^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Even if every node keeps an edge, the network can fall apart into groups that are not joined to each other. With
``umst=True``, the function also adds the edges of the spanning trees that prefer the highest scores, so a connected network
stays connected. It takes the union of *all* such trees (UMST stands for union of minimum spanning trees), so edges with equal
scores do not make the result depend on the order of the nodes::

    backbone = nb.boolean_filter(nb.sparsify(G, s=0.3, umst=True), "sparsify_keep")
    print(f"Connected: {nx.is_connected(backbone)}")

.. code-block:: none

    Connected: True

Convenience wrappers
--------------------

Two combinations are known from the literature under their own names, and have a function each:

**LSpar** (Satuluri et al., 2011): Uses Jaccard scoring, rank normalization,
and degree filtering::

    backbone = nb.boolean_filter(nb.lspar(G, s=0.5), "sparsify_keep")
    print(f"LSpar: {backbone.number_of_edges()} edges")

.. code-block:: none

    LSpar: 174 edges

**Local degree** (Hamann et al., 2016): Uses degree scoring, rank
normalization, and degree filtering::

    backbone = nb.boolean_filter(nb.local_degree(G, s=0.3), "sparsify_keep")
    print(f"Local degree: {backbone.number_of_edges()} edges")

.. code-block:: none

    Local degree: 91 edges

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

.. code-block:: none

    lspar_0.3           : 154 edges (60.6%), reachability=64.6%
    lspar_0.5           : 174 edges (68.5%), reachability=100.0%
    local_degree_0.3    : 91 edges (35.8%), reachability=100.0%
    local_degree_0.5    : 143 edges (56.3%), reachability=100.0%
