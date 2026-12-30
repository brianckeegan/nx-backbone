Hypergraph Backbones
====================

Five people have a meeting. In an ordinary network you would record this as ten pairs, and nobody could tell afterwards
whether the five met together or two at a time. In a **hypergraph** an edge (a *hyperedge*) joins any number of
nodes, so the meeting is one hyperedge.

Such data are often redundant. If the same people also meet in twos and threes, the small groups lie inside the larger one and
add little. The functions on this page keep a part of the hyperedges, and differ in what they look for:

.. list-table::
   :header-rows: 1
   :widths: 50 50

   * - You want
     - Use
   * - the hyperedges that describe the others
     - :func:`~nx_backbone.mdl_hypergraph_backbone`
   * - the same, but no node may lose its own interactions
     - :func:`~nx_backbone.local_mdl_hypergraph_backbone`
   * - groups that meet more often than chance
     - :func:`~nx_backbone.statistically_validated_hypergraph`
   * - only groups of some size, or not inside another
     - :func:`~nx_backbone.order_filter`, :func:`~nx_backbone.maximal_hyperedges`
   * - fewer hyperedges, but the same cuts, to compute faster
     - :func:`~nx_backbone.hypergraph_resistance_sparsifier`

If your question is about *pairs* (which two people meet more often than chance?), use
the projection methods of :doc:`bipartite_backbone` instead. For the methods below told
as one case study, with figures, see
:doc:`/auto_examples/hypergraphs/plot_hypergraph_backbones`.

A hypergraph is a plain list of hyperedges, each a collection of nodes::

    import nx_backbone as nb

    H = [
        (1, 2, 3, 4),   # a 4-node interaction
        (1, 2, 3),      # nested inside the first hyperedge (redundant)
        (2, 3, 4),      # also nested
        (8, 9),         # a separate pairwise interaction
    ]

Leave out what is redundant
---------------------------

Imagine that you have to describe the four hyperedges above to someone in as few words as possible. You would say "1, 2, 3 and 4,
and also without the 4, and also without the 1", instead of listing each group from scratch. The large group is worth keeping, and the
two small ones follow from it cheaply.

:func:`~nx_backbone.mdl_hypergraph_backbone` (Kirkley, Felippe, Malizia & Battiston, 2026) turns this into a rule. It keeps a small
set of "parent" hyperedges from which the other, "child", hyperedges can be described cheaply because they overlap. It looks for
the set that makes the whole description shortest (*minimum description length*, MDL), so there is no cutoff to
choose::

    result = nb.mdl_hypergraph_backbone(H)

    print(result.backbone)
    print(f"{result.compression_ratio:.2f}")  # inverse compression ratio eta in [0, 1]
    print(result.assignment)                  # parent -> [pruned child hyperedges]

.. code-block:: none

    [frozenset({1, 2, 3, 4}), frozenset({8, 9})]
    0.94
    {frozenset({1, 2, 3, 4}): [frozenset({1, 2, 3}), frozenset({2, 3, 4})]}

How the method decides, on a small example:

.. method-steps:: hypergraph

The result is a :class:`~nx_backbone.HypergraphBackbone`. Its inverse compression ratio ``eta`` (also available via
:func:`~nx_backbone.hypergraph_compression_ratio`) says how much was redundant: near 0, almost everything follows from a few
hyperedges, and at 1 nothing can be left out. If few hyperedges overlap, almost all of them stay.

The figure shows the MDL backbone of real data, the Davis Southern Women. Each event is
a hyperedge on the women who attended it.

.. page-figure:: gallery:hypergraph/mdl_hypergraph_backbone
   :width: 75%

Choosing the optimizer
~~~~~~~~~~~~~~~~~~~~~~~

To find the very best set, you would have to try all of them, and there are too many. So the search is greedy: it takes the best next step
until nothing improves. ``method="edge"`` adds parent--child links by decreasing gain, and ``method="node"`` adds parents by
decreasing total gain. The default, ``"auto"``, runs both and keeps the shorter description, as the paper does::

    edge = nb.mdl_hypergraph_backbone(H, method="edge")
    node = nb.mdl_hypergraph_backbone(H, method="node")
    auto = nb.mdl_hypergraph_backbone(H, method="auto")

    for name, result in {"edge": edge, "node": node, "auto": auto}.items():
        print(f"{name}: {result.description_length:.1f} bits")

.. code-block:: none

    edge: 21.3 bits
    node: 21.3 bits
    auto: 21.3 bits

On an example this small, both find the same backbone. Use ``"edge"`` if a large hypergraph takes too long.

Weighted hypergraphs
~~~~~~~~~~~~~~~~~~~~~

When hyperedges carry integer weights (interaction strengths), the backbone balances
topology against weight with one parameter, ``gamma``, in ``(0, 1]``. ``gamma=1``
ignores weights; ``gamma`` near 0 makes it costly to leave a high-weight hyperedge out
of the backbone::

    weights = [1, 1, 5, 1]   # the {2, 3, 4} interaction is strong
    result = nb.mdl_hypergraph_backbone(H, weights=weights, gamma=0.1)

Keep every node's important interactions
----------------------------------------

The MDL backbone is *global*: it drops a hyperedge whenever some overlapping hyperedge anywhere describes it cheaply. For
the whole hypergraph this is right, but a single node may lose the only group it was in. Appendix E of the paper
gives a **local** variant, which does for hyperedges what the disparity filter does for edges.
:func:`~nx_backbone.local_mdl_hypergraph_backbone` takes the hyperedges that contain a given node, its *neighborhood*, finds
their backbone on its own, and does so for every node. Then it combines the results.

In this example, a core interaction has two nested sub-interactions and two
"satellite" interactions, each joining part of the core to three nodes that
appear nowhere else::

    H2 = [
        (0, 1, 2, 3, 4, 5),        # a core interaction
        (0, 1, 2, 3, 4),           # nested inside the core
        (0, 1, 2, 3, 5),           # nested inside the core
        (0, 1, 2, 3, 6, 7, 8),     # the core's 0-3 plus nodes 6, 7, 8
        (2, 3, 4, 5, 9, 10, 11),   # the core's 2-5 plus nodes 9, 10, 11
    ]

    nb.mdl_hypergraph_backbone(H2).backbone
    # [frozenset({0, 1, 2, 3, 4, 5}), frozenset({2, 3, 4, 5, 9, 10, 11})]

    local = nb.local_mdl_hypergraph_backbone(H2)
    local.backbone
    # [frozenset({0, 1, 2, 3, 4, 5}), frozenset({0, 1, 2, 3, 6, 7, 8}),
    #  frozenset({2, 3, 4, 5, 9, 10, 11})]

.. page-figure:: hypergraph_backbone/hyperedges-vs-projection

The global backbone encodes the satellite ``{0, 1, 2, 3, 6, 7, 8}`` as a child
of another hyperedge. In the neighborhoods of nodes 6, 7, and 8 it is the only
hyperedge, so it is part of their local backbones, and the local backbone keeps
it. Both backbones drop the two nested sub-interactions. The result records
each node's neighborhood backbone and its description length::

    local.local_backbones[6]               # [frozenset({0, 1, 2, 3, 6, 7, 8})]
    local.local_backbones[0]               # the core and the first satellite
    local.local_description_lengths[0]     # L(G_0, B_0*) in bits

A hyperedge can be in the neighborhood backbones of some of its nodes and not
others. The ``aggregation`` argument sets how many must agree:

- ``"union"`` keeps a hyperedge if **any** of its nodes' neighborhood backbones
  contains it. Every node stays in the backbone, but the backbone is dense.
- ``"majority"`` (the default, used for Table II of the paper) keeps it if
  **at least half** of them do. For pairwise edges, this matches the disparity
  filter's rule of keeping an edge that either endpoint keeps.
- ``"all"`` keeps it only if **every** one of them does. This is the most
  conservative rule, and the backbone is often very sparse.

::

    for rule in ["union", "majority", "all"]:
        result = nb.local_mdl_hypergraph_backbone(H2, aggregation=rule)
        print(rule, len(result.backbone), round(result.compression_ratio, 2))

.. code-block:: none

    union 3 0.84
    majority 3 0.84
    all 2 0.85

The compression ratio of a local backbone is the paper's
:math:`\eta^{(\mathrm{local})}`. It sums the neighborhood description lengths
and divides by the cost of sending each neighborhood without compression. Local
backbones are usually denser than the global one and compress less (0.84 here
against 0.79 for the global backbone). Choose the local backbone when you care
more about keeping each node's important interactions than about overall
compression. ``weights``, ``gamma``, ``prior``, and ``method`` work as for
:func:`~nx_backbone.mdl_hypergraph_backbone` and apply within each
neighborhood.

Find groups that meet more often than chance
--------------------------------------------

The methods so far ask what is redundant. Another question is what is surprising. Three people who met five times may be a team, or
they may simply go to every meeting. :func:`~nx_backbone.statistically_validated_hypergraph` keeps hyperedges
that **recur** more often than expected if their nodes met at random, each as active
as it is (Musciotto, Battiston & Mantegna, 2021). The data must therefore contain
repeated interactions, or integer ``weights`` that count them. If each group appears only
once, there is little to test::

    # Nodes 1 and 2 meet only each other; 3 to 6 meet whoever sits next to them.
    events = [(1, 2)] * 5 + [(3, 4), (4, 5), (5, 6), (6, 3)] * 25
    result = nb.statistically_validated_hypergraph(events, alpha=0.05)
    print(result.validated)
    print(f"{result.pvalues[frozenset({1, 2})]:.1e}")

.. code-block:: none

    [frozenset({1, 2})]
    1.0e-08

:func:`~nx_backbone.statistically_validated_cores` also finds *parts* of hyperedges:
three people who are always together, in meetings that others join. Its p-values are an
approximation; ``pvalue_method="exact"`` computes them exactly, which matters when some
people are in a large share of the meetings.

Select by size or nesting
-------------------------

- :func:`~nx_backbone.maximal_hyperedges` -- drop every hyperedge
  contained in another, however large the difference::

    nb.maximal_hyperedges(H)        # [frozenset({1, 2, 3, 4}), frozenset({8, 9})]

- :func:`~nx_backbone.order_filter` -- keep hyperedges by order (size)::

    nb.order_filter(H, min_order=3)  # interactions of three or more nodes

- :func:`~nx_backbone.s_components` -- group hyperedges into s-connected
  components (those sharing at least ``s`` nodes)::

    nb.s_components(H, s=2)

Make a large hypergraph cheaper to compute with
-----------------------------------------------

:func:`~nx_backbone.hypergraph_resistance_sparsifier` does not pick out the
important hyperedges. It draws hyperedges at random and gives them new weights, so that
the weight of every cut is the same on average. Hyperedges that hold parts of the
hypergraph together are drawn more often, however light they are::

    import itertools

    dense = list(itertools.combinations(range(20), 3))   # 1,140 hyperedges
    result = nb.hypergraph_resistance_sparsifier(dense, samples=300, seed=1)
    print(len(result), "hyperedges kept")
    new_weights = result.weights             # use these, not the original ones

.. code-block:: none

    272 hyperedges kept

Use it only for hypergraphs with many more hyperedges than nodes, and never with the
original weights. If no weak link holds the hypergraph together, keeping the heaviest
hyperedges works about as well.

Other formats and libraries
---------------------------

A hypergraph is also a two-mode network: people on one side, meetings on the other. Convert it to use the projection
backbones of :doc:`bipartite_backbone`, such as SDSM and FDSM::

    B, nodes = nb.hypergraph_to_bipartite(H)
    scored = nb.sdsm(B, agent_nodes=nodes)
    projection_backbone = nb.threshold_filter(scored, "sdsm_pvalue", 0.05, mode="below")

Exchange hypergraphs with other libraries through the HIF interchange format (standard
library only) or the optional ``xgi``, ``HyperNetX``, ``HypergraphX``, and HAT adapters
(imported lazily)::

    nb.write_hif(H, "hypergraph.hif")
    edges = nb.read_hif("hypergraph.hif")

    # With the relevant library installed:
    # hg = nb.to_xgi(H);  edges = nb.from_hypernetx(hnx_hypergraph)

References
----------

- Kirkley, A., Felippe, H., Malizia, F., & Battiston, F. (2026). *Hypergraph
  backboning*. arXiv:2606.00893.
- Lee, J. R. (2023). *Spectral hypergraph sparsification via chaining*.
  Proceedings of the 55th Annual ACM Symposium on Theory of Computing, 207-218.
- Musciotto, F., Battiston, F., & Mantegna, R. N. (2021). *Detecting informative
  higher-order interactions in statistically validated hypergraphs*.
  Communications Physics, 4, 218.
