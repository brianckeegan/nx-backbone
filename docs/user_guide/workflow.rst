Workflow
========

Almost every backbone is made in two steps: score the edges, then filter them. This page
shows the two steps and the attribute each method adds. To get a graph from your data,
see :doc:`your_data`. To choose the method, see :doc:`choosing_method`.

Score, then filter
------------------

::

    import networkx as nx
    import nx_backbone as nb

    G = nx.les_miserables_graph()

    # Step 1: every edge gets a score
    H = nb.disparity_filter(G)

    # Step 2: keep the edges that pass
    backbone = nb.threshold_filter(H, "disparity_pvalue", 0.05)

.. page-figure:: workflow/score-then-filter

.. _score-attributes:

Which attribute to filter
-------------------------

The kind of score that a method adds decides the second step.

.. csv-table:: P-values: keep the low ones, ``threshold_filter(H, name, 0.05)``
   :header: Method, Attribute, It also adds
   :widths: 36, 28, 36

   :func:`~nx_backbone.disparity_filter`, "``disparity_pvalue``", 
   :func:`~nx_backbone.polya_filter`, "``polya_pvalue``", "graph attribute ``polya_a``, the value of *a* used"
   :func:`~nx_backbone.lans_filter`, "``lans_pvalue``", 
   :func:`~nx_backbone.marginal_likelihood_filter`, "``ml_pvalue``", 
   :func:`~nx_backbone.noise_corrected_filter`, "``nc_pvalue``", "``nc_score``, the lift, in (-1, 1), and its standard deviation ``nc_sdev``"
   :func:`~nx_backbone.hypergeometric_filter`, "``hypergeometric_pvalue``", 
   :func:`~nx_backbone.covariate_filter`, "``covariate_pvalue``", "``covariate_expected``, the weight that the null expects; graph attributes ``covariate_coefficients`` and ``covariate_dispersion``"
   :func:`~nx_backbone.ecm_filter`, "``ecm_pvalue``", 
   :func:`~nx_backbone.gloss_filter`, "``gloss_pvalue``", 
   :func:`~nx_backbone.direction_filter`, "``direction_pvalue``", "``direction_expected``"
   :func:`~nx_backbone.glab_filter`, "``glab_pvalue``", 
   :func:`~nx_backbone.sdsm`, "``sdsm_pvalue``", 
   :func:`~nx_backbone.fdsm`, "``fdsm_pvalue``", "``fdsm_pvalue_se`` and ``fdsm_pvalue_upper``, the standard error of the p-value and an upper limit; graph attributes ``fdsm_trials`` and ``fdsm_pvalue_floor``, the smallest possible p-value"
   :func:`~nx_backbone.fixedfill`, "``fixedfill_pvalue``", 
   :func:`~nx_backbone.fixedrow`, "``fixedrow_pvalue``", 
   :func:`~nx_backbone.fixedcol`, "``fixedcol_pvalue``", 
   :func:`~nx_backbone.transitivity_filter`, "``transitivity_pvalue``", "the same on the tested nodes, and their ``bipartite_clustering``, or ``triadic_closure`` with ``statistic=""closure""``; graph attribute ``transitivity_pvalue_floor``, the smallest possible p-value"

.. csv-table:: Flags: keep the edges that have one, ``boolean_filter(H, name)``
   :header: Method, Attribute, It also adds
   :widths: 36, 28, 36

   :func:`~nx_backbone.global_threshold_filter`, "``global_threshold_keep``", 
   :func:`~nx_backbone.global_sparsification`, "``global_sparsification_keep``", 
   :func:`~nx_backbone.strongest_n_ties`, "``strongest_n_ties_keep``", 
   :func:`~nx_backbone.primary_linkage_analysis`, "``primary_linkage_keep``", 
   :func:`~nx_backbone.local_scaling_backbone`, "``local_scale_keep``", "``local_scale``: the flag means a score of at least 1"
   :func:`~nx_backbone.doubly_stochastic_filter`, "``ds_keep``", "``ds_weight``, the normalized weight"
   :func:`~nx_backbone.multiple_linkage_analysis`, "``mla_keep``", "node attribute ``mla_rank``, the number of dominant edges"
   :func:`~nx_backbone.mdl_backbone`, "``mdl_keep``", "graph attributes ``mdl_compression_ratio`` and ``mdl_description_length``, in bits"
   :func:`~nx_backbone.node_degree_filter`, "``node_degree_keep``", "the same flag on nodes"
   :func:`~nx_backbone.s_core_backbone`, "``s_core_keep``, if ``s=`` is given", "``s_core`` on nodes and edges, the threshold at which each drops out"
   :func:`~nx_backbone.modularity_backbone`, "``modularity_keep``", "node attribute ``vitality``"
   :func:`~nx_backbone.h_backbone`, "``h_backbone_keep``", "``h_bridge``, the edge betweenness divided by the number of nodes"
   :func:`~nx_backbone.metric_backbone`, "``metric_keep``", 
   :func:`~nx_backbone.ultrametric_backbone`, "``ultrametric_keep``", 
   :func:`~nx_backbone.spanner_backbone`, "``spanner_keep``", 
   :func:`~nx_backbone.edge_betweenness_filter`, "``edge_betweenness_keep``", "``edge_betweenness``"
   :func:`~nx_backbone.maximum_spanning_tree_backbone`, "``mst_keep``", 
   :func:`~nx_backbone.orthogonal_mst_backbone`, "``omst_keep``", "``omst_round``, the tree the edge is in"
   :func:`~nx_backbone.planar_maximally_filtered_graph`, "``pmfg_keep``", 
   :func:`~nx_backbone.triangulated_maximally_filtered_graph`, "``tmfg_keep``", 
   :func:`~nx_backbone.adaptive_flow_backbone`, "``adaptive_flow_keep``", "``flow_conductivity``, higher if the edge carries more flow"
   :func:`~nx_backbone.effective_resistance_sparsifier`, "``resistance_keep``", "``resistance_weight``, the **new weight to use from here on**; ``effective_resistance``, ``resistance_leverage``"
   :func:`~nx_backbone.edge_collapse_backbone`, "``edge_collapse_keep``", "``edge_collapse_weight`` with ``persistent=True``: the largest weight threshold at which the edge is needed"
   :func:`~nx_backbone.hodge_decomposition`, "``hodge_keep``", "``hodge_share`` of the chosen part; the flows ``hodge_flow``, ``hodge_gradient``, ``hodge_curl``, ``hodge_harmonic``; node attribute ``hodge_potential``, the position in the hierarchy; graph attributes ``hodge_gradient_share``, ``hodge_curl_share`` and ``hodge_harmonic_share``"
   :func:`~nx_backbone.lspar`, "``sparsify_keep``", "``sparsify_score``, lower if more important; the same for :func:`~nx_backbone.local_degree` and :func:`~nx_backbone.sparsify`"

.. csv-table:: Scores: keep the high ones, ``threshold_filter(H, name, cutoff, mode="above")`` or ``fraction_filter(H, name, 0.2, ascending=False)``
   :header: Method, Attribute, Range or meaning
   :widths: 36, 28, 36

   :func:`~nx_backbone.high_salience_skeleton`, "``salience``", "share of shortest-path trees that use the edge, in [0, 1]"
   :func:`~nx_backbone.jaccard_backbone`, "``jaccard``", "in [0, 1]"
   :func:`~nx_backbone.dice_backbone`, "``dice``", "in [0, 1]"
   :func:`~nx_backbone.cosine_backbone`, "``cosine``", "in [0, 1]"
   :func:`~nx_backbone.hub_promoted_index`, "``hpi``", 
   :func:`~nx_backbone.hub_depressed_index`, "``hdi``", 
   :func:`~nx_backbone.lhn_local_index`, "``lhn_local``", 
   :func:`~nx_backbone.neighborhood_overlap`, "``overlap``", "a count"
   :func:`~nx_backbone.adamic_adar_index`, "``adamic_adar``", 
   :func:`~nx_backbone.resource_allocation_index`, "``resource_allocation``", 
   :func:`~nx_backbone.local_path_index`, "``lp``", 
   :func:`~nx_backbone.graph_distance_proximity`, "``dist``", "inverse distance"
   :func:`~nx_backbone.preferential_attachment_score`, "``pa``", "high for edges between hubs, not for embedded ones"
   :func:`~nx_backbone.ricci_curvature_backbone`, "``ricci_curvature``", "in [-2, 1], negative on bridges"
   :func:`~nx_backbone.link_reliability`, "``link_reliability``", "a probability; read it as a ranking"
   :func:`~nx_backbone.hierarchical_backbone`, "``hierarchy``", "on new, directed edges; in (0, 1). It also adds ``fixedrow_pvalue``"

Hypergraph methods return an object with the kept groups instead of a graph; see
:doc:`../tutorials/hypergraph_backbone`.

Filtering functions
-------------------

:func:`~nx_backbone.threshold_filter`
    Keeps the edges on one side of a cutoff: ``mode="below"``, the default, for
    p-values and ``mode="above"`` for scores. ``mtc=`` corrects p-values for the
    number of tests. All nodes stay; pass ``include_all_nodes=False`` to drop those
    without an edge::

        backbone = nb.threshold_filter(H, "disparity_pvalue", 0.05)
        backbone = nb.threshold_filter(H, "disparity_pvalue", 0.05, mtc="bh")

        S = nb.high_salience_skeleton(G)
        backbone = nb.threshold_filter(S, "salience", 0.5, mode="above")

:func:`~nx_backbone.boolean_filter`
    Keeps the edges whose flag is true::

        M = nb.global_sparsification(G, s=0.4)
        backbone = nb.boolean_filter(M, "global_sparsification_keep")

:func:`~nx_backbone.fraction_filter`
    Keeps a share of the edges (rounded down), so that backbones of different
    methods can be compared at the same size. ``ascending=True``, the default, keeps
    the lowest scores, as for p-values::

        backbone = nb.fraction_filter(H, "disparity_pvalue", 0.2)
        backbone = nb.fraction_filter(S, "salience", 0.2, ascending=False)

:func:`~nx_backbone.select_threshold`
    Finds a cutoff from connectivity: the strictest one at which the largest
    component keeps a given share of its nodes, by default all of them::

        # Weights: the highest cutoff that keeps the largest component whole
        t = nb.select_threshold(G, "weight", mode="above")
        backbone = nb.threshold_filter(G, "weight", t, mode="above")

        # P-values: let the largest component lose up to 10% of its nodes
        t = nb.select_threshold(H, "disparity_pvalue", min_component=0.9)
        backbone = nb.threshold_filter(H, "disparity_pvalue", t)

    Such a cutoff is **not a significance level**. It is computed from the
    p-values themselves, so the edges below it carry no error-rate guarantee,
    however small it is.

:func:`~nx_backbone.consensus_backbone`
    Keeps the edges that several backbones share. They must be all directed or all
    undirected::

        b1 = nb.threshold_filter(H, "disparity_pvalue", 0.05)
        b2 = nb.boolean_filter(nb.metric_backbone(G), "metric_keep")
        consensus = nb.consensus_backbone(b1, b2)

Seeing the result
-----------------

:func:`~nx_backbone.compare_graphs` draws a backbone over its graph and returns what
was dropped::

    backbone = nb.threshold_filter(
        nb.disparity_filter(G), "disparity_pvalue", 0.05, include_all_nodes=False
    )
    fig, ax, diff = nb.compare_graphs(G, backbone, return_diff=True)
    print(f"Removed nodes: {len(diff['removed_nodes'])}")

:doc:`../tutorials/graph_gallery` shows every method this way. To put numbers on the
difference, see :doc:`evaluation`.

.. _workflow-chosen-nodes:

A backbone around chosen nodes
------------------------------

The methods of this package treat all nodes alike. If you start from particular
nodes (genes, organizations, characters) and ask how they are connected,
use NetworkX. **Path methods read a weight as a length, so invert
strengths first**; otherwise they route through the weakest edges::

    chosen = ["Valjean", "Marius", "Fantine", "Gavroche", "Napoleon"]

    H = G.copy()
    for u, v, data in H.edges(data=True):
        data["length"] = 1 / data["weight"]  # strong edges are short

**The fewest strong edges that connect them** form a Steiner tree, which adds
other nodes only to connect them. :func:`~networkx.algorithms.approximation.steinertree.steiner_tree`
raises an error when a component holds none of the chosen nodes, so go through
the components::

    from networkx.algorithms.approximation import steiner_tree

    edges = []
    for component in nx.connected_components(H):
        inside = [v for v in chosen if v in component]
        if len(inside) > 1:
            edges += steiner_tree(H.subgraph(component), inside, weight="length").edges
    tree = G.edge_subgraph(edges)

A chosen node that is alone in its component has nothing to connect to and is
left out. The tree is an approximation, at most twice as long as the shortest
one. NetworkX 3.4 and 3.5 return longer trees than later releases (by 15% in the
simulations below); ``method="kou"`` avoids that, but is slow there.

**All shortest routes between them** include the alternatives that a tree leaves out::

    routes = nx.edge_betweenness_centrality_subset(H, chosen, chosen, weight="length")
    nx.set_edge_attributes(H, {e: x > 0 for e, x in routes.items()}, "on_route")
    paths = nb.boolean_filter(H, "on_route")

**Other nodes close to them**, whether or not they lie on a route, are ranked by
random walks that restart at the chosen nodes. Here the weights stay
strengths::

    closeness = nx.pagerank(G, personalization=dict.fromkeys(chosen, 1))

The table shows simulated networks of 200 nodes in eight groups that hide a
connected set of 20 nodes, whose edges are three times as heavy as the others.
Eight of the 20 are chosen. It gives the percentage of the kept edges that belong
to the hidden set, and the percentage of the set's edges that are kept (means of
20 simulations):

.. list-table::
   :header-rows: 1
   :widths: 50 25 25

   * - Method
     - Kept edges in the set
     - Set's edges kept
   * - Steiner tree
     - 89
     - 29
   * - All shortest routes
     - 77
     - 43
   * - Steiner tree with strengths used as lengths
     - 8
     - 4

The result is not a test: it always connects the chosen nodes, whether or not
anything special links them. When the hidden edges are no heavier than the others,
only 49% of the tree's edges belong to the set. To keep noise out of the routes,
score and filter the network first, and check that the chosen nodes are still
connected.

.. _workflow-required-edges:

Edges that must be in the backbone
----------------------------------

You may know that some edges must stay: a dependency that a system cannot do without, or a
border crossing that your question is about. **No method knows which edges these are**, and
a backbone that keeps the whole network connected can still drop them. In 64 random
networks with 6 required edges each, the maximum spanning tree kept about a quarter of
them.

**Check** which required edges are not in the network, and which the method dropped::

    required = [("Javert", "Fantine"), ("Marius", "Valjean"), ("Myriel", "Fantine")]

    H = nb.disparity_filter(G)
    backbone = nb.threshold_filter(H, "disparity_pvalue", 0.05)

    not_in_network = [e for e in required if not G.has_edge(*e)]
    dropped = [e for e in required if G.has_edge(*e) and not backbone.has_edge(*e)]

Here Myriel and Fantine have no edge in the network, and the method dropped the edge
between Javert and Fantine. Look into the first kind before you go on: the data may be
incomplete, or the edge may have another name.

**Add the dropped edges** to the backbone of any method. They keep their scores::

    complete = nx.compose(H.edge_subgraph(dropped), backbone)

Say in the report which edges you added. They did not pass the test: the edge between
Javert and Fantine has a p-value of 0.17.

**Keep a spanning tree a tree.** Adding edges to a tree makes loops. If the number of edges
matters, make the required edges the heaviest ones in a copy, so that the tree takes them
first::

    present = [e for e in required if G.has_edge(*e)]
    if present and not nx.is_forest(nx.Graph(present)):
        raise ValueError("The required edges form a loop, so no tree has them all.")

    raised = G.copy()
    top = max(w for _, _, w in G.edges(data="weight"))
    for u, v in present:
        raised[u][v]["weight"] += top
    marked = nb.maximum_spanning_tree_backbone(raised)
    kept = nb.boolean_filter(marked, "mst_keep").edges
    tree = G.edge_subgraph(kept)  # with the original weights

**What this does not show.** The check is as good as your list. If the list is incomplete,
neither a connected backbone nor a stable one shows that nothing important is missing. An
edge that is not in the backbone, or not in the data, can still exist. Keep the original
network, and answer questions about single edges with it.
