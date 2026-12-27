Workflow
========

Every backbone is made in two steps: score the edges, then filter them. This page
shows the two steps, the attribute each method adds, and how to start from data that
are not a single weighted graph. To choose the method, see :doc:`choosing_method`.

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

A method's name for its score decides the second step.

.. csv-table:: P-values: keep the low ones, ``threshold_filter(H, name, 0.05)``
   :header: Method, Attribute, It also adds
   :widths: 36, 28, 36

   :func:`~nx_backbone.disparity_filter`, "``disparity_pvalue``", 
   :func:`~nx_backbone.polya_filter`, "``polya_pvalue``", 
   :func:`~nx_backbone.lans_filter`, "``lans_pvalue``", 
   :func:`~nx_backbone.marginal_likelihood_filter`, "``ml_pvalue``", 
   :func:`~nx_backbone.noise_corrected_filter`, "``nc_pvalue``", "``nc_score``, the lift, in (-1, 1), and its standard deviation ``nc_sdev``"
   :func:`~nx_backbone.hypergeometric_filter`, "``hypergeometric_pvalue``", 
   :func:`~nx_backbone.covariate_filter`, "``covariate_pvalue``", "``covariate_expected``, the weight that the null expects"
   :func:`~nx_backbone.ecm_filter`, "``ecm_pvalue``", 
   :func:`~nx_backbone.gloss_filter`, "``gloss_pvalue``", 
   :func:`~nx_backbone.direction_filter`, "``direction_pvalue``", "``direction_expected``"
   :func:`~nx_backbone.glab_filter`, "``glab_pvalue``", 
   :func:`~nx_backbone.sdsm`, "``sdsm_pvalue``", 
   :func:`~nx_backbone.fdsm`, "``fdsm_pvalue``", 
   :func:`~nx_backbone.fixedfill`, "``fixedfill_pvalue``", 
   :func:`~nx_backbone.fixedrow`, "``fixedrow_pvalue``", 
   :func:`~nx_backbone.fixedcol`, "``fixedcol_pvalue``", 

.. csv-table:: Flags: keep the edges that have one, ``boolean_filter(H, name)``
   :header: Method, Attribute, It also adds
   :widths: 36, 28, 36

   :func:`~nx_backbone.global_threshold_filter`, "``global_threshold_keep``", 
   :func:`~nx_backbone.global_sparsification`, "``global_sparsification_keep``", 
   :func:`~nx_backbone.strongest_n_ties`, "``strongest_n_ties_keep``", 
   :func:`~nx_backbone.primary_linkage_analysis`, "``primary_linkage_keep``", 
   :func:`~nx_backbone.local_scaling_backbone`, "``local_scale_keep``", "``local_scale``: the flag means a score of at least 1"
   :func:`~nx_backbone.doubly_stochastic_filter`, "``ds_keep``", "``ds_weight``, the normalized weight"
   :func:`~nx_backbone.multiple_linkage_analysis`, "``mla_keep``", "node attribute ``mla_rank``, the number of dominant links"
   :func:`~nx_backbone.mdl_backbone`, "``mdl_keep``", "graph attribute ``mdl_compression_ratio``"
   :func:`~nx_backbone.node_degree_filter`, "``node_degree_keep``", "the same flag on nodes"
   :func:`~nx_backbone.s_core_backbone`, "``s_core_keep``, if ``s=`` is given", "``s_core`` on nodes and edges, the threshold at which each drops out"
   :func:`~nx_backbone.modularity_backbone`, "``modularity_keep``", "node attribute ``vitality``"
   :func:`~nx_backbone.h_backbone`, "``h_backbone_keep``", 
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
   :func:`~nx_backbone.hodge_decomposition`, "``hodge_keep``", "``hodge_share`` of the chosen part; the flows ``hodge_flow``, ``hodge_gradient``, ``hodge_curl``, ``hodge_harmonic``; node attribute ``hodge_potential``, the position in the hierarchy"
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
   :func:`~nx_backbone.preferential_attachment_score`, "``pa``", "high for links between hubs, not for embedded ones"
   :func:`~nx_backbone.ricci_curvature_backbone`, "``ricci_curvature``", "in [-2, 1], negative on bridges"
   :func:`~nx_backbone.link_reliability`, "``link_reliability``", "a probability; read it as a ranking"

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

Starting from a matrix or a data frame
--------------------------------------

Networks held as a NumPy or SciPy sparse adjacency matrix, or as a pandas
edge-list ``DataFrame``, can be passed straight to
:func:`~nx_backbone.backbone`,
:func:`~nx_backbone.backbone_from_weighted` and
:func:`~nx_backbone.backbone_from_unweighted`. They are converted with
:func:`~nx_backbone.to_graph`, which uses NetworkX's own converters and
takes ``nodelist`` (matrix row and column labels), ``directed``, and
``source`` / ``target`` / ``weight`` (edge-list column names). An undirected
graph must come from a symmetric matrix, and an edge list must not repeat a
node pair. :func:`~networkx.convert_matrix.to_pandas_edgelist` turns the
backbone back into a tidy ``DataFrame`` with one column per weight and
score::

    import networkx as nx
    import pandas as pd
    import nx_backbone as nb

    edges = pd.DataFrame(
        {"from": ["a", "a", "b", "c"], "to": ["b", "c", "c", "d"],
         "trips": [12, 1, 7, 3]}
    )
    backbone = nb.backbone_from_weighted(
        edges, source="from", target="to", weight="trips", alpha=0.3
    )
    nx.to_pandas_edgelist(backbone, source="from", target="to")

The individual scorers such as :func:`~nx_backbone.disparity_filter`
keep graph-only signatures, as NetworkX functions do: convert once with
:func:`~nx_backbone.to_graph` and pass the graph to as many scorers and
filters as you like. Bipartite functions are the exception; they take an
agents x artifacts incidence matrix directly (see :doc:`../api/bipartite`).

When no ``method`` is given, :func:`~nx_backbone.backbone` treats a
``DataFrame`` with the ``source`` and ``target`` columns as an edge list and
any other matrix as a bipartite incidence matrix. Name a weighted or
unweighted method to read a matrix as an adjacency matrix.

A ``MultiGraph`` with parallel edges becomes a weighted graph with
:func:`~nx_backbone.multigraph_to_weighted`, which counts the edges of each pair, adds
their weights (``aggregate="sum"``), or counts distinct kinds of tie
(``edge_type_attr=``). :func:`~nx_backbone.backbone_from_weighted` does this by itself::

    weighted = nb.multigraph_to_weighted(MG, edge_type_attr="edge_type")

.. _workflow-correlations:

Starting from a correlation matrix
----------------------------------

.. seealso:: :ref:`tutorial-correlation-networks`, a narrative tutorial that tests each step on series with a known answer.

A correlation matrix links every pair of variables, and entries measured from
few observations are partly noise.
:func:`~nx_backbone.correlation_filter` (MacMahon & Garlaschelli, 2015)
removes the noise that random-matrix theory predicts for the number of
observations, and by default the global mode that moves all variables together.
It returns a dense graph whose weights are the filtered correlations, positive
or negative. They are not significance scores, so continue with a sparsifier
rather than a p-value cut::

    import numpy as np

    X = ...                              # one row per variable, one column per time
    C = np.corrcoef(X)                   # or df.corr(), one column per variable
    G = nb.correlation_filter(C, n_observations=X.shape[1])

    # The strongest positive links, for example 5% of all pairs:
    H = nb.global_sparsification(G, s=0.05)
    backbone = nb.boolean_filter(H, "global_sparsification_keep")

    # Or a planar graph, which gives every variable a place:
    H = nb.triangulated_maximally_filtered_graph(G)
    backbone = nb.boolean_filter(H, "tmfg_keep")

The noise bound assumes independent observations and more observations than
variables. Autocorrelated series produce spurious structure; the function's
Notes measure how much. If you do not expect a factor common to all variables,
pass ``remove_global_mode=False``; otherwise the largest group is removed in its
place. Under a very strong global mode, weak groups can disappear, so compare
with the same sparsifier on the raw matrix.

.. _workflow-partial-correlations:

Partial correlations
--------------------

Two variables can be correlated only because others link them. The edges
around a strong link in a correlation network are often of this kind.
:func:`~nx_backbone.partial_correlation_filter` replaces each correlation by
what is left of it with all other variables held fixed. It returns a dense
graph whose weights are partial correlations, positive or negative. They are
not significance scores, so continue with a sparsifier as above::

    G = nb.partial_correlation_filter(C, n_observations=X.shape[1])

The number of observations sets a ridge penalty, which keeps the result stable
when observations are few; pass ``ridge=`` to choose it yourself. Pass the full
matrix, not a graph or a thresholded matrix: a missing correlation is unknown,
not zero. With fewer than about three observations per variable, expect little
or no gain over the plain correlations, and compare the two.

.. _workflow-layers:

Several networks of the same nodes
----------------------------------

You may have one network per year, place or kind of tie, and want one backbone
from all of them. **If the weights are in the same unit, add the networks and
test once.** This finds more than testing each network and combining the
p-values, because an edge that is slightly too heavy in every layer is clearly
too heavy in the sum::

    # layers: a dict of graphs, one per layer, for example {2023: G1, 2024: G2}
    total = nb.flatten_temporal(layers)      # adds the weights of each pair
    scored = nb.marginal_likelihood_filter(total)

For the parallel edges of a multigraph, use
``nb.multigraph_to_weighted(MG, aggregate="sum")``. Convert the weights to one
unit first (hours and minutes, for example): in a raw sum, the layer with the
largest numbers decides everything.

If there is no common unit (calls and euros), score each layer with the method
and the ``unit=`` that suit it, and combine the p-values of each pair with
SciPy's :func:`~scipy.stats.combine_pvalues`::

    from scipy.stats import combine_pvalues

    scored = [nb.disparity_filter(G) for G in layers.values()]
    score = "disparity_pvalue"               # may differ from layer to layer

    combined = nx.compose_all(scored)        # every pair with an edge in some layer
    for u, v, data in combined.edges(data=True):
        # A pair without an edge in a layer is no evidence there: p = 1.
        ps = [H.edges[u, v][score] if H.has_edge(u, v) else 1.0 for H in scored]
        data["combined_pvalue"] = combine_pvalues(ps, method="fisher").pvalue

    n = combined.number_of_nodes()
    pairs = n * (n - 1) // (1 if combined.is_directed() else 2)
    backbone = nb.threshold_filter(
        combined, "combined_pvalue", 0.05, mtc="bh", n_tests=pairs
    )

The table shows simulated networks of 100 nodes with four layers and 50 pairs
that are five times as heavy as expected in every layer. The filter is
:func:`~nx_backbone.marginal_likelihood_filter`, with the Benjamini-Hochberg
correction over all pairs at 10%. Each cell gives the percentage of the planted
pairs found, and in parentheses the percentage of the kept edges that are false
(means of 20 simulations):

.. list-table::
   :header-rows: 1
   :widths: 40 15 15 15 15

   * - Layers
     - Add, test once
     - Fisher
     - Tippett
     - First layer only
   * - Same unit
     - 41 (3)
     - 29 (1)
     - 8 (3)
     - 3 (3)
   * - Units of 1, 10, 100 and 1000, not converted
     - 80 (**97**)
     - 29 (1)
     - 8 (3)
     - 3 (3)
   * - Other nodes active in each layer
     - 37 (12)
     - 20 (0)
     - 15 (2)
     - 5 (4)
   * - Each pair heavy (15 times) in one layer only
     - 34 (4)
     - 34 (0)
     - 53 (3)
     - 12 (3)
   * - Layers that share 70% of their events
     - 55 (**90**)
     - 35 (**72**)
     - 3 (0)
     - 4 (4)

- **Fisher's method** rewards evidence spread over layers. Use
  ``method="tippett"``, which looks only at the smallest p-value, to find pairs
  that stand out in a single layer. Heard and Rubin-Delanchy (`2018
  <https://doi.org/10.1093/biomet/asx076>`__) show which method is best for
  which kind of evidence.
- **Do not use** ``method="stouffer"`` **when pairs are absent from some
  layers**: one p-value of 1 makes the combined p-value 1, however strong the
  other layers are.
- **The layers must be independent observations.** If they record the same
  events (a call log and the billing data made from it), neither adding nor
  Fisher's method is valid, as the last row shows: use one of the layers.
- P-values of counts are discrete, and combining them is stricter than the level
  you choose. That is part of what it loses against adding.

To ask instead which edges are in the backbone of *every* layer, use
:func:`~nx_backbone.consensus_backbone`; for layers in time order, see
:doc:`temporal`.

.. _workflow-chosen-nodes:

A backbone around chosen nodes
------------------------------

The methods of this package treat all nodes alike. If you start from particular
nodes (genes, organizations, characters) and ask how they are connected,
NetworkX has what you need. **Path methods read a weight as a length, so invert
strengths first**; otherwise they route through the weakest ties::

    chosen = ["Valjean", "Marius", "Fantine", "Gavroche", "Napoleon"]

    H = G.copy()
    for u, v, data in H.edges(data=True):
        data["length"] = 1 / data["weight"]  # strong ties are short

**The fewest strong ties that connect them** form a Steiner tree, which adds
other nodes only as links. :func:`~networkx.algorithms.approximation.steinertree.steiner_tree`
raises an error when a component holds none of the chosen nodes, so go through
the components::

    from networkx.algorithms.approximation import steiner_tree

    ties = []
    for component in nx.connected_components(H):
        inside = [v for v in chosen if v in component]
        if len(inside) > 1:
            ties += steiner_tree(H.subgraph(component), inside, weight="length").edges
    tree = G.edge_subgraph(ties)

A chosen node that is alone in its component has nothing to connect to and is
left out. The tree is an approximation, at most twice as long as the shortest
one. NetworkX 3.4 and 3.5 return longer trees than later releases (by 15% in the
simulations below); ``method="kou"`` avoids that, but is slow there.

**All shortest routes between them** show the alternatives that a tree hides::

    routes = nx.edge_betweenness_centrality_subset(H, chosen, chosen, weight="length")
    nx.set_edge_attributes(H, {e: x > 0 for e, x in routes.items()}, "on_route")
    paths = nb.boolean_filter(H, "on_route")

**Other nodes close to them**, whether or not they lie on a route, are ranked by
random walks that restart at the chosen nodes. Here the weights stay
strengths::

    closeness = nx.pagerank(G, personalization=dict.fromkeys(chosen, 1))

The table shows simulated networks of 200 nodes in eight groups that hide a
connected set of 20 nodes, whose ties are three times as heavy as the others.
Eight of the 20 are chosen. It gives the percentage of the kept ties that belong
to the hidden set, and the percentage of the set's ties that are kept (means of
20 simulations):

.. list-table::
   :header-rows: 1
   :widths: 50 25 25

   * - Method
     - Kept ties in the set
     - Set's ties kept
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
anything special links them. When the hidden ties are no heavier than the others,
only 49% of the tree's ties belong to the set. To keep noise out of the routes,
score and filter the network first, and check that the chosen nodes are still
connected.
