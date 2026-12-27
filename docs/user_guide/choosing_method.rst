Choosing a Method
=================

With so many functions available, selecting the right backbone method depends on
the properties of your network and the goals of your analysis.

Decision guide
--------------

.. page-figure:: choosing_method/decision

**Is your graph bipartite?**
    Use :func:`~nx_backbone.sdsm` (analytical) or
    :func:`~nx_backbone.fdsm` (Monte Carlo) to score edges in a
    bipartite projection and then filter by p-value. Fixed null-model variants are also
    available via :func:`~nx_backbone.fixedfill`,
    :func:`~nx_backbone.fixedrow`, and
    :func:`~nx_backbone.fixedcol`. Projection weighting can be selected
    with ``projection="simple"|"hyper"|"probs"|"ycn"``.

**Do you have a correlation matrix?**
    Correlations can be negative and do not add up at a node, so the null
    models of the statistical methods do not apply to them. Turn the matrix
    into a graph with :func:`~nx_backbone.correlation_filter`, which removes
    noise and the global mode, then sparsify it; see
    :ref:`workflow-correlations`. If the problem is indirect links instead (A
    drives B, B drives C, so A and C are correlated too), use
    :func:`~nx_backbone.partial_correlation_filter`; see
    :ref:`workflow-partial-correlations`. It needs several observations per
    variable to be better than the plain correlations.

**Do you have several networks of the same nodes?**
    Years, places or kinds of tie: if the weights are in the same unit, add the
    networks and test once; otherwise test each and combine the p-values. See
    :ref:`workflow-layers`.

**Do you want to know how particular nodes are connected?**
    Use NetworkX's Steiner tree or shortest paths, with the strengths turned
    into lengths. See :ref:`workflow-chosen-nodes`.

**Is your graph unweighted?**
    Use the :mod:`~nx_backbone.unweighted` module:
    :func:`~nx_backbone.sparsify` (generic framework),
    :func:`~nx_backbone.lspar` (local sparsification), or
    :func:`~nx_backbone.local_degree` (degree-based), then apply
    :func:`~nx_backbone.boolean_filter` with ``"sparsify_keep"``.

**Is your graph weighted?**
    Choose based on your analysis goals:

    - **Statistical significance**: Use methods from
      :mod:`~nx_backbone.statistical` to test whether edge weights are
      significant under a null model. These produce p-values that can be
      filtered at a chosen significance level.

    - **Topological structure**: Use methods from
      :mod:`~nx_backbone.structural` to extract edges that are important
      for the network's topology (shortest paths, spanning trees, planarity).
      To make a dense graph cheaper for cuts, diffusion or random walks
      rather than to pick out its important edges, use
      :func:`~nx_backbone.effective_resistance_sparsifier`, which reweights
      the edges it keeps
      (:func:`~nx_backbone.hypergraph_resistance_sparsifier` for hypergraphs),
      or, to keep few edges and no random choices,
      :func:`~nx_backbone.adaptive_flow_backbone`.
      To keep the network's components and the holes around its sparse
      regions, and nothing else, use :func:`~nx_backbone.edge_collapse_backbone`;
      it reduces every dense group to almost a tree, so do not use it before
      community detection.

    - **Hierarchy or circulation** (directed graphs): Use
      :func:`~nx_backbone.hodge_decomposition` to separate flows that follow a
      ranking of the nodes from flows that go around in cycles.

    - **Neighborhood similarity**: Use methods from
      :mod:`~nx_backbone.proximity` to score edges based on how
      similar the neighborhoods of their endpoints are.

    - **Links that may be errors**: Use
      :func:`~nx_backbone.link_reliability` to rank the edges by how well
      models of groups in the whole network explain them, and check or drop
      the lowest. It also ranks real links that bridge groups low. If links
      are mostly local (a map, contacts between neighbors), use
      :func:`~nx_backbone.jaccard_backbone` instead.

    - **Combined approach**: Use :func:`~nx_backbone.glab_filter` from
      :mod:`~nx_backbone.hybrid` to combine betweenness and degree
      information.

Method comparison table
-----------------------

.. list-table::
   :header-rows: 1
   :widths: 30 10 10 15 15 20

   * - Method
     - Weighted
     - Directed
     - Output Type
     - Connectivity
     - Approach
   * - :func:`~nx_backbone.disparity_filter`
     - Yes
     - Yes
     - p-value
     - No guarantee
     - Statistical
   * - :func:`~nx_backbone.noise_corrected_filter`
     - Yes
     - Yes
     - Score + p-value
     - No guarantee
     - Statistical
   * - :func:`~nx_backbone.marginal_likelihood_filter`
     - Yes
     - Yes
     - p-value
     - No guarantee
     - Statistical
   * - :func:`~nx_backbone.hypergeometric_filter`
     - Yes
     - Yes
     - p-value
     - No guarantee
     - Statistical
   * - :func:`~nx_backbone.covariate_filter`
     - Yes
     - Yes
     - p-value
     - No guarantee
     - Statistical
   * - :func:`~nx_backbone.ecm_filter`
     - Yes
     - Yes
     - p-value
     - No guarantee
     - Statistical
   * - :func:`~nx_backbone.direction_filter`
     - Yes
     - Only
     - p-value
     - No guarantee
     - Statistical
   * - :func:`~nx_backbone.lans_filter`
     - Yes
     - Yes
     - p-value
     - No guarantee
     - Statistical
   * - :func:`~nx_backbone.polya_filter`
     - Yes
     - Yes
     - p-value
     - No guarantee
     - Statistical
   * - :func:`~nx_backbone.gloss_filter`
     - Yes
     - Yes
     - p-value
     - No guarantee
     - Statistical
   * - :func:`~nx_backbone.multiple_linkage_analysis`
     - Yes
     - Yes
     - Keep flag
     - No guarantee
     - Statistical
   * - :func:`~nx_backbone.mdl_backbone`
     - Yes
     - Yes
     - Keep flag
     - No guarantee
     - Statistical
   * - :func:`~nx_backbone.global_threshold_filter`
     - Yes
     - Yes
     - Scored graph
     - No guarantee
     - Structural
   * - :func:`~nx_backbone.strongest_n_ties`
     - Yes
     - Yes
     - Scored graph
     - No guarantee
     - Structural
   * - :func:`~nx_backbone.global_sparsification`
     - Yes
     - Yes
     - Scored graph
     - No guarantee
     - Structural
   * - :func:`~nx_backbone.primary_linkage_analysis`
     - Yes
     - Yes
     - Scored graph
     - No guarantee
     - Structural
   * - :func:`~nx_backbone.edge_betweenness_filter`
     - Yes
     - Yes
     - Scored graph
     - No guarantee
     - Structural
   * - :func:`~nx_backbone.node_degree_filter`
     - No
     - Yes
     - Scored graph
     - No guarantee
     - Structural
   * - :func:`~nx_backbone.s_core_backbone`
     - Yes
     - Yes
     - Node + edge score
     - No guarantee
     - Structural
   * - :func:`~nx_backbone.high_salience_skeleton`
     - Yes
     - No
     - Score
     - No guarantee
     - Structural
   * - :func:`~nx_backbone.metric_backbone`
     - Yes
     - No
     - Scored graph
     - Depends on filter
     - Structural
   * - :func:`~nx_backbone.ultrametric_backbone`
     - Yes
     - No
     - Scored graph
     - Depends on filter
     - Structural
   * - :func:`~nx_backbone.spanner_backbone`
     - Yes
     - Yes
     - Scored graph
     - Keeps each component connected
     - Structural
   * - :func:`~nx_backbone.doubly_stochastic_filter`
     - Yes
     - No
     - Score + keep flag
     - Spans each component (``ds_keep``)
     - Structural
   * - :func:`~nx_backbone.local_scaling_backbone`
     - Yes
     - Yes
     - Score + keep flag
     - No guarantee
     - Structural
   * - :func:`~nx_backbone.effective_resistance_sparsifier`
     - Yes
     - No
     - Scored graph + new weights
     - No guarantee
     - Structural
   * - :func:`~nx_backbone.adaptive_flow_backbone`
     - Yes
     - No
     - Scored graph
     - Spans each component (``adaptive_flow_keep``)
     - Structural
   * - :func:`~nx_backbone.edge_collapse_backbone`
     - Yes
     - No
     - Scored graph
     - Keeps every component connected
     - Structural
   * - :func:`~nx_backbone.hodge_decomposition`
     - Yes
     - Only
     - Score + keep flag
     - No guarantee
     - Structural
   * - :func:`~nx_backbone.h_backbone`
     - Yes
     - No
     - Scored graph
     - No guarantee
     - Structural
   * - :func:`~nx_backbone.modularity_backbone`
     - Yes
     - No
     - Node score
     - No guarantee
     - Structural
   * - :func:`~nx_backbone.planar_maximally_filtered_graph`
     - Yes
     - No
     - Scored graph
     - Depends on filter
     - Structural
   * - :func:`~nx_backbone.triangulated_maximally_filtered_graph`
     - Yes
     - No
     - Scored graph
     - No guarantee
     - Structural
   * - :func:`~nx_backbone.maximum_spanning_tree_backbone`
     - Yes
     - No
     - Scored graph
     - Depends on filter
     - Structural
   * - :func:`~nx_backbone.orthogonal_mst_backbone`
     - Yes
     - No
     - Scored graph
     - Spans each component
     - Structural
   * - :func:`~nx_backbone.glab_filter`
     - Yes
     - No
     - p-value
     - No guarantee
     - Hybrid
   * - Neighborhood similarity methods (12)
     - No
     - Yes
     - Score
     - No guarantee
     - Proximity
   * - :func:`~nx_backbone.ricci_curvature_backbone`
     - Optional
     - No
     - Score
     - No guarantee
     - Proximity
   * - :func:`~nx_backbone.link_reliability`
     - No
     - No
     - Score
     - No guarantee
     - Proximity
   * - :func:`~nx_backbone.sdsm`
     - Optional
     - No
     - Scored graph
     - No guarantee
     - Bipartite
   * - :func:`~nx_backbone.fdsm`
     - Optional
     - No
     - Scored graph
     - No guarantee
     - Bipartite
   * - :func:`~nx_backbone.sparsify`
     - No
     - No
     - Scored graph
     - Optional (UMST)
     - Unweighted
   * - :func:`~nx_backbone.lspar`
     - No
     - No
     - Scored graph
     - No guarantee
     - Unweighted
   * - :func:`~nx_backbone.local_degree`
     - No
     - No
     - Scored graph
     - No guarantee
     - Unweighted

Choosing a statistical method
-----------------------------

A p-value answers the question its null model asks. To see how a network
differs from the null of one of these methods, simulate it with
:func:`~nx_backbone.check_null` (see :ref:`check-null`).

Most of the twelve statistical methods test edge significance, but they differ in
their null models (the tutorial :ref:`tutorial-statistical-nulls` runs seven of
them on one network and shows what each choice does); the last two choose how
many edges to keep instead:

- :func:`~nx_backbone.disparity_filter`: Assumes each node's total
  strength is uniformly distributed across its edges. Works well for
  heterogeneous networks with broad degree distributions. ``a=...`` tolerates
  more (``a > 1``) or less (``a < 1``) heterogeneity, and ``a="ml"`` fits it;
  see :doc:`weight_transforms`.

- :func:`~nx_backbone.noise_corrected_filter`: Scores each edge by its
  lift over the weight expected from its endpoints' strengths, and estimates
  the score's standard deviation with a Bayesian model of noisy counts.
  ``nc_pvalue`` is the exact binomial p-value of its null model, which is the
  marginal likelihood filter's null counted on a symmetric weight matrix. The
  paper's rule ``nc_score > 1.64 * nc_sdev`` (``pvalue_method="delta"``) is
  not calibrated: it keeps most edges of low-count graphs, even pure noise.

- :func:`~nx_backbone.marginal_likelihood_filter`: Considers both
  endpoints of each edge in a binomial null model. Treats weights as integer
  counts; ``unit=`` sets the weight of one count (also on
  ``hypergeometric_filter``, ``covariate_filter``, ``ecm_filter`` and
  ``noise_corrected_filter``).

- :func:`~nx_backbone.hypergeometric_filter`: The marginal likelihood
  filter's null drawn without replacement, which changes little by itself,
  and without self-pairs if the graph has no self-loops. Choose it for ``groups=``: when the nodes have known groups (departments,
  classes, regions), an edge must be heavier than the strengths *and* the
  total weight between the two groups explain, so edges are not significant
  merely for being within a group. The groups must not come from community
  detection on the same weights.

- :func:`~nx_backbone.covariate_filter`: Adjusts for facts about node
  pairs that you know and that are not groups, such as distance: an edge must be
  heavier than the strengths *and* the covariates explain.  Needs the covariate
  for every pair, with or without an edge.  Allows for counts that vary more
  than independent events do.  Useful in dense networks; in a simulated one of
  mean degree 6 it was no better than the marginal likelihood filter.

- :func:`~nx_backbone.ecm_filter`: Uses a maximum-entropy null model that
  preserves both degree and strength sequences. Most computationally expensive
  but most principled.  On sparse graphs
  its p-values are small for most edges, whatever their weight; see its notes.

- :func:`~nx_backbone.direction_filter`: For directed graphs. Asks not
  whether an edge is heavy but whether it outweighs its reverse by more than
  the two nodes' overall roles explain. Treats weights as integer counts.

- :func:`~nx_backbone.lans_filter`: Nonparametric method using empirical
  CDFs. Makes no distributional assumptions but relies on sufficient data at
  each node.

- :func:`~nx_backbone.polya_filter`: Lets each node hand out its
  strength through a self-reinforcing Pólya urn. The reinforcement parameter
  ``a`` sets how much heterogeneity the null tolerates; ``a=None`` fits it to
  the data by maximum likelihood. Treats weights as integer counts. Yassin et
  al. (2025) found it best preserves the weight distribution.

- :func:`~nx_backbone.gloss_filter`: A global null that keeps the
  topology and draws every edge weight from the observed weight
  distribution, conditioned on the endpoints' degrees and strengths. Keeps
  the fewest edges of these methods in the Yassin et al. (2025) comparison.

- :func:`~nx_backbone.multiple_linkage_analysis`: For each node, compares
  the sorted shares of its link weights with ideal "k equally dominant links"
  distributions and keeps the links of the best fit (``mla_keep``, with the
  number per node in ``mla_rank``). There is no significance level, and every
  node keeps at least its strongest link. ``method="lans"`` thresholds LANS
  p-values instead, as version 0.2 did.

- :func:`~nx_backbone.mdl_backbone`: Splits each node's edges (or, with
  ``scope="global"``, all edges) into a backbone and the rest so that the
  weights take the fewest bits to describe (``mdl_keep``). There is no
  significance level, and the backbone is empty when the weights are too
  similar. Needs count weights (``unit=``) and nodes with more than a few
  links: a node of degree 1 never keeps its edge.
