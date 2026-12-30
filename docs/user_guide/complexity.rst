How Long It Takes
=================

Most methods finish in seconds on networks with thousands of nodes, so you can usually ignore this
page. Read it if your network is large, or if a call does not come back. The first table lists the slow
methods and what makes them slow. The long tables after it are for reference.

Which methods are slow
----------------------

.. list-table::
   :header-rows: 1
   :widths: 50 50

   * - If the network is large, expect a wait from
     - Because
   * - :func:`~nx_backbone.covariate_filter`,
       :func:`~nx_backbone.adaptive_flow_backbone`,
       :func:`~nx_backbone.correlation_filter`,
       :func:`~nx_backbone.partial_correlation_filter`,
       :func:`~nx_backbone.effective_resistance_sparsifier`
     - They work with a full matrix of all pairs of nodes: ten times the nodes take a
       thousand times as long and a hundred times the memory. Adaptive flow repeats
       this hundreds of times; it took 50 seconds for 1,000 nodes.
   * - :func:`~nx_backbone.spectral_sparsifier`
     - It solves a full matrix for every edge that it adds: twice the nodes take 16 times as
       long. 500 nodes took 42 seconds.
   * - :func:`~nx_backbone.metric_backbone`,
       :func:`~nx_backbone.high_salience_skeleton`,
       :func:`~nx_backbone.edge_betweenness_filter`,
       :func:`~nx_backbone.h_backbone`, :func:`~nx_backbone.glab_filter`,
       :func:`~nx_backbone.orthogonal_mst_backbone`
     - They search shortest paths from every node, with SciPy: about 5 seconds for each of the
       first two and 14 to 20 for the next three, with 7,000 nodes and 9,000 edges.
       :func:`~nx_backbone.spanner_backbone` stops its searches early: 20 seconds for
       20,000 nodes and 100,000 edges.
   * - :func:`~nx_backbone.ricci_curvature_backbone`,
       :func:`~nx_backbone.planar_maximally_filtered_graph`
     - They solve one problem per edge, about 4 ms each for the curvature. For a full
       matrix, :func:`~nx_backbone.triangulated_maximally_filtered_graph` replaces the
       planar graph in a fraction of the time.
   * - :func:`~nx_backbone.link_reliability`, :func:`~nx_backbone.fdsm`,
       :func:`~nx_backbone.transitivity_filter`,
       :func:`~nx_backbone.bootstrap_support`, :func:`~nx_backbone.check_null`,
       :func:`~nx_backbone.qap_test`
     - They repeat a random step many times. Fewer repetitions are faster and less
       precise. Link reliability took 100 seconds for 2,000 nodes.

The times are single measurements from the functions' documentation, and yours will differ. For
measured times on growing networks, and what to do when a method is too slow, see
:doc:`/auto_examples/r_and_scale/plot_scaling_up`. For running some methods in parallel, see
:doc:`backends`.

.. page-figure:: complexity/growth

How to read the tables below
----------------------------

The tables say how the time and the memory of every function grow with the size of the network, in *big
O* notation. ``O(n + m)`` means that the time grows in proportion to the number of nodes and edges:
twice the network, twice the time. ``O(n^2)`` means that twice the nodes take four times as long, and
``O(n^3)`` eight times. The notation leaves out constant factors, so it tells you how one method
grows, not which of two methods is faster on your network.

The letters mean: n = number of nodes, m = number of edges, n_a = agents, n_f = artifacts,
e_b = bipartite edges, I = iterations, T = trials; for temporal networks,
S = snapshots, B = bins. Where a row uses other letters, its notes explain them.

Statistical
-----------

.. list-table::
   :header-rows: 1
   :widths: 32 24 24 20

   * - Function
     - Time
     - Space
     - Notes
   * - ``covariate_filter``
     - ``O(I * (n + k)^3)``
     - ``O(k * n^2)``
     - k=covariates, I=Newton iterations; twice as many node effects for directed graphs.
   * - ``direction_filter``
     - ``O(I * (n + m))``
     - ``O(n + m)``
     - n=\|V\|, m=\|E\|, I=conjugate-gradient iterations, summed over the Newton steps.
   * - ``disparity``
     - ``O(n + m)``
     - ``O(n + m)``
     - Alias for disparity_filter. missing_as_zero=True adds O(n^2) time and space.
   * - ``disparity_filter``
     - ``O(n + m)``
     - ``O(n + m)``
     - n=\|V\|, m=\|E\|. a != 1 adds one incomplete beta function per distinct endpoint test; a='ml' adds O(n) per likelihood evaluation. missing_as_zero=True adds O(n^2) time and space.
   * - ``ecm_filter``
     - ``O(I * C^2 + n log n + m)``
     - ``O(C^2 + n + m)``
     - C=distinct (degree, strength) classes (directed: (k_out, s_out, k_in, s_in)), I=Newton iterations; a dense O(C^3) Newton solve is used up to 4000 parameters, Newton-CG above. missing_as_zero=True adds O(n^2) time and space.
   * - ``gloss_filter``
     - ``O(k_max^2 * L^2 + m * u)``
     - ``O(k_max * L + n * u + m)``
     - k_max=max degree, L=lattice steps spanned by the weights, u=distinct weights.
   * - ``hypergeometric_filter``
     - ``O(I * (n + B) + m * T)``
     - ``O(n + m + B)``
     - n=\|V\|, m=\|E\|, B=group pairs with edges, I=iterations of the strength fit (none with self_loops=True), T=terms of a tail sum, at most about 2e4. missing_as_zero=True adds O(n^2) time and space.
   * - ``lans``
     - ``O(m log n)``
     - ``O(n + m)``
     - Alias for lans_filter. missing_as_zero=True adds O(n^2) time and space.
   * - ``lans_filter``
     - ``O(m log n)``
     - ``O(n + m)``
     - Worst-case over node-local sorted edge-weight lookups. missing_as_zero=True adds O(n^2) time and space.
   * - ``marginal_likelihood_filter``
     - ``O(n + m)``
     - ``O(n + m)``
     - n=\|V\|, m=\|E\|. missing_as_zero=True adds O(n^2) time and space.
   * - ``mdl_backbone``
     - ``O(m log m)``
     - ``O(n + m)``
     - Dominated by sorting the weights.
   * - ``mlf``
     - ``O(n + m)``
     - ``O(n + m)``
     - Alias for marginal_likelihood_filter. missing_as_zero=True adds O(n^2) time and space.
   * - ``multiple_linkage_analysis``
     - ``O(m log n)``
     - ``O(n + m)``
     - Dominated by sorting each node's link weights (or lans_filter).
   * - ``noise_corrected_filter``
     - ``O(n + m)``
     - ``O(n + m)``
     - n=\|V\|, m=\|E\|. missing_as_zero=True adds O(n^2) time and space.
   * - ``polya_filter``
     - ``O(n + m + S)``
     - ``O(n + m + s_max)``
     - S=sum of distinct node strengths (exact tails); a=None adds O(m) per likelihood evaluation.

Structural
----------

.. list-table::
   :header-rows: 1
   :widths: 32 24 24 20

   * - Function
     - Time
     - Space
     - Notes
   * - ``adaptive_flow_backbone``
     - ``O(I * n^3)``
     - ``O(n^2 + m)``
     - I=iterations (typically hundreds); n and m per connected component, each iteration inverts a dense matrix.
   * - ``doubly_stochastic_filter``
     - ``O(I * (n + m) + m log m)``
     - ``O(n + m)``
     - I=max_iter for Sinkhorn-Knopp normalization; the connectivity stage sorts the edges once. smoothing > 0 fills the matrix: O(I * n^2 + m log m) time, O(n^2) space.
   * - ``edge_betweenness_filter``
     - ``O(nm + n^2 log n)``
     - ``O(n + m)``
     - Dominated by weighted Brandes edge-betweenness.
   * - ``edge_collapse_backbone``
     - ``O(m log m + m k^3)``
     - ``O(n + m)``
     - k=maximum degree. persistent=True: O(m p k^2 log m), p=edges not dominated when they enter. Worst cases; fast when neighborhoods are small.
   * - ``effective_resistance_sparsifier``
     - ``O(b^3 + m log m + q log m)``
     - ``O(b^2 + m)``
     - b=nodes of the largest biconnected component (exact resistances by dense Cholesky), q=samples.
   * - ``global_sparsification``
     - ``O(m log m)``
     - ``O(n + m)``
     -
   * - ``global_threshold_filter``
     - ``O(m)``
     - ``O(n + m)``
     - n=\|V\|, m=\|E\|.
   * - ``h_backbone``
     - ``O(nm + m log m)``
     - ``O(n + m)``
     - Dominated by unweighted edge betweenness (Brandes).
   * - ``high_salience_skeleton``
     - ``O(nm + n^2 log n)``
     - ``O(n + m)``
     - Runs a shortest-path tree from each root.
   * - ``hodge_decomposition``
     - ``O(sum_v deg(v)^2 + k (m + t))``
     - ``O(n + m + t)``
     - t=triangles, k=LSMR iterations, which grow with the condition number.
   * - ``local_scaling_backbone``
     - ``O(m log k)``
     - ``O(n + m)``
     - Finds each node's k-th largest weight with a heap.
   * - ``maximum_spanning_tree_backbone``
     - ``O(m log n)``
     - ``O(n + m)``
     -
   * - ``metric_backbone``
     - ``O(nm + n^2 log n)``
     - ``O(n + m)``
     - Shortest paths from every node, in blocks.
   * - ``modularity_backbone``
     - ``O(n log n + m)``
     - ``O(n + m)``
     - Plus one Louvain run, near-linear in m in practice.
   * - ``node_degree_filter``
     - ``O(n + m)``
     - ``O(n + m)``
     -
   * - ``orthogonal_mst_backbone``
     - ``O(T * nm log n)``
     - ``O(n^2 + m)``
     - T=trees tried (at most max_trees), each with one all-pairs shortest path computation.
   * - ``planar_maximally_filtered_graph``
     - ``O(mn + m log m)``
     - ``O(n + m)``
     -
   * - ``primary_linkage_analysis``
     - ``O(m)``
     - ``O(n + m)``
     -
   * - ``s_core_backbone``
     - ``O(m log m)``
     - ``O(n + m)``
     - Peels the nodes with a heap; one pass scores every threshold.
   * - ``spanner_backbone``
     - ``O(m^2 + mn log n)``
     - ``O(n + m)``
     - Worst case; the length-limited searches usually end after a few nodes.
   * - ``spectral_sparsifier``
     - ``O(d b^4 + m log m)``
     - ``O(b^2 + m)``
     - b=nodes of the largest biconnected component, d=edges_per_node (one eigendecomposition for each of the d b steps).
   * - ``strongest_n_ties``
     - ``O(m log n)``
     - ``O(n + m)``
     - Worst-case across per-node strongest-edge selection.
   * - ``triangulated_maximally_filtered_graph``
     - ``O(n^2 log^2 n)``
     - ``O(n^2)``
     - Plus an exact search for the first four nodes, O(m^2 + mn log n) at worst.
   * - ``ultrametric_backbone``
     - ``O(m log m)``
     - ``O(n + m)``
     - One pass over the edges, sorted by length (Kruskal).

Proximity
---------

.. list-table::
   :header-rows: 1
   :widths: 32 24 24 20

   * - Function
     - Time
     - Space
     - Notes
   * - ``adamic_adar_index``
     - ``O(mn)``
     - ``O(n + m)``
     -
   * - ``cosine_backbone``
     - ``O(mn)``
     - ``O(n + m)``
     -
   * - ``dice_backbone``
     - ``O(mn)``
     - ``O(n + m)``
     -
   * - ``graph_distance_proximity``
     - ``O(n(n + m))``
     - ``O(n^2 + m)``
     - With all_pairs=True.  Otherwise nothing is searched: O(n + m) time and space.
   * - ``hub_depressed_index``
     - ``O(mn)``
     - ``O(n + m)``
     -
   * - ``hub_promoted_index``
     - ``O(mn)``
     - ``O(n + m)``
     -
   * - ``jaccard_backbone``
     - ``O(mn)``
     - ``O(n + m)``
     -
   * - ``lhn_local_index``
     - ``O(mn)``
     - ``O(n + m)``
     -
   * - ``link_reliability``
     - ``O(t(n k^2 + m))``
     - ``O(n^2 + m)``
     - t sweeps in all, chains * (burn_in + samples); k groups.
   * - ``local_path_index``
     - ``O(n^3)``
     - ``O(n^2)``
     - Worst case; sparse matrix products are much cheaper on sparse graphs.
   * - ``neighborhood_overlap``
     - ``O(mn)``
     - ``O(n + m)``
     - Worst-case over per-edge neighbor-set intersections.
   * - ``preferential_attachment_score``
     - ``O(n + m)``
     - ``O(n + m)``
     -
   * - ``resource_allocation_index``
     - ``O(mn)``
     - ``O(n + m)``
     -
   * - ``ricci_curvature_backbone``
     - ``O(m n + m F)``
     - ``O(n sqrt(m) + m)``
     - F=maximum flow on deg(u) + deg(v) nodes and up to deg(u) deg(v) arcs, in up to 3 rounds in our tests.

Hybrid
------

.. list-table::
   :header-rows: 1
   :widths: 32 24 24 20

   * - Function
     - Time
     - Space
     - Notes
   * - ``glab_filter``
     - ``O(n m + n^2 log n)``
     - ``O(n k_max + m)``
     - One single-source shortest-path search per node.

Bipartite
---------

.. list-table::
   :header-rows: 1
   :widths: 32 24 24 20

   * - Function
     - Time
     - Space
     - Notes
   * - ``backbone``
     - ``O(n + m) dispatch checks + selected method cost``
     - ``O(1) additional beyond selected method``
     -
   * - ``backbone_from_projection``
     - ``Cost of the selected model``
     - ``O(e_b + B + kept edges); O(n_a^2) floats with mtc``
     - Pairs are thresholded block by block; only significant ones become edges.
   * - ``backbone_from_unweighted``
     - ``O(mn)``
     - ``O(n + m)``
     - Worst-case over {sparsify, lspar, local_degree}.
   * - ``backbone_from_weighted``
     - ``O(m) + cost of the selected method``
     - ``O(n + m) + space of the selected method``
     - O(m log n) time for disparity, mlf, lans, global, strongest_n_ties.
   * - ``bicm``
     - ``O(I c_a c_f + n_a n_f + e_b)``
     - ``O(n_a n_f)``
     - I=fixed-point iterations, c_a/c_f=distinct degrees; output is dense.
   * - ``bipartite_projection``
     - ``O(e_b + n_a^2 + sum_z d(z)^2)``
     - ``O(e_b + B)``
     - Worst-case over supported projection methods.
   * - ``fastball``
     - ``O(r c + S c)``
     - ``O(r c)``
     - r=rows, c=cols, S=n_swaps.
   * - ``fdsm``
     - ``O(T (S d + sum_z d(z)^2) + n_a^2)``
     - ``O(e_b + nnz(R R^T) + B) plus the n_a^2 output edges``
     - T=trials, S=curveball trades per sample, d=max agent degree.  refine="splitting" adds O(K N L (M + n_a) d) for K refined pairs, N particles, L levels (about log(1/p) / log(1/rho)) and M moves per particle and level, plus O(N e_b) memory for the particles.
   * - ``fixedcol``
     - ``O(n_f^2 + n_a^2 + sum_z d(z)^2)``
     - ``O(e_b + n_f + B)``
     -
   * - ``fixedfill``
     - ``O(n_f^2 + n_a^2 + sum_z d(z)^2)``
     - ``O(e_b + n_f + B)``
     -
   * - ``fixedrow``
     - ``O(n_a^2 + sum_z d(z)^2)``
     - ``O(e_b + B)``
     -
   * - ``hierarchical_backbone``
     - ``O(n_a^2 + sum_z d(z)^2)``
     - ``O(e_b + B + kept edges); O(n_a^2) floats with mtc``
     -
   * - ``hyper_projection``
     - ``O(e_b + n_a^2 + sum_z d(z)^2)``
     - ``O(e_b + B)``
     -
   * - ``probs_projection``
     - ``O(e_b + n_a^2 + sum_z d(z)^2)``
     - ``O(e_b + B)``
     -
   * - ``sdsm``
     - ``O(I (n_a + n_f) + c^2 n_f^2 + n_a^2 + sum_z d(z)^2)``
     - ``O(e_b + c^2 n_f + B) plus the n_a^2 output edges``
     - c=distinct agent degrees, I=BiCM iterations; the c^2 n_f^2 term is the exact Poisson-binomial path (RNA: c^2 n_f).  Edge constraints use a dense n_a x n_f probability matrix.
   * - ``simple_projection``
     - ``O(e_b + n_a^2 + sum_z d(z)^2)``
     - ``O(e_b + B)``
     - n_a=agents, n_f=artifacts, e_b=bipartite edges, d(z)=artifact degree; sparse products over blocks of B = 2^20 agent-pair cells.
   * - ``transitivity_filter``
     - ``O(T (S d + sum_i sum_a c(a)))``
     - ``O(e_b + nnz(R^T R))``
     - T=trials, S=curveball trades per random graph, d=max degree; the sum runs over the agents i and their artifacts a, and c(a) is the number of artifacts that share an agent with a.  statistic='closure' takes O(n_a^3) at most, less if few agents share artifacts.
   * - ``ycn_projection``
     - ``O(e_b + n_a^2 + sum_z d(z)^2)``
     - ``O(e_b + B)``
     - The stationary flow has a closed form per connected component.

Hypergraph
----------

Here m is the number of hyperedges and G_i the set of hyperedges containing
node i.

.. list-table::
   :header-rows: 1
   :widths: 32 24 24 20

   * - Function
     - Time
     - Space
     - Notes
   * - ``hypergraph_compression_ratio``
     - ``O(sum_i |G_i|^2 + P log P)``
     - ``O(m + P)``
     -
   * - ``hypergraph_resistance_sparsifier``
     - ``O(b^3 + sum_e |e|^2 + m log m + q log m)``
     - ``O(b^2 + m + P)``
     - b=nodes of the largest biconnected component of the graph that joins the nodes of every hyperedge, q=samples, P=pairs of nodes that share a hyperedge.
   * - ``intersection_graph``
     - ``O(sum_i |G_i|^2)``
     - ``O(m + P)``
     - G_i=hyperedges incident to node i, m=hyperedges, P=overlapping pairs.
   * - ``local_mdl_hypergraph_backbone``
     - ``O(sum_i k |G_i|^2 log |G_i|)``
     - ``O(sum_i |G_i|^2)``
     - G_i=hyperedges containing node i (all pairs overlap), k=mean hyperedge size. method='node'/'auto' run a facility-location greedy per neighborhood, up to O(sum_i \|G_i\|^3).
   * - ``maximal_hyperedges``
     - ``O(m^2 * k)``
     - ``O(m)``
     - m=hyperedges, k=mean hyperedge size.
   * - ``mdl_hypergraph_backbone``
     - ``O(sum_i |G_i|^2 + P log P)``
     - ``O(m + P)``
     - P=overlapping pairs. method='edge' sorts candidates; method='node'/'auto' run a facility-location greedy up to O(m\*(m+P)).
   * - ``order_filter``
     - ``O(m)``
     - ``O(m)``
     -
   * - ``s_components``
     - ``O(sum_i |G_i|^2)``
     - ``O(m + P)``
     - P=overlapping pairs in the s-line graph.
   * - ``statistically_validated_cores``
     - ``O(sum_e 2^|e|)``
     - ``O(G)``
     - Enumerates sub-groups per order; G=number of distinct sub-groups.
   * - ``statistically_validated_hypergraph``
     - ``O(sum_e |e| + m log m)``
     - ``O(m + n)``
     - m=hyperedges, n=nodes; per-order hypergeometric tests with FDR.

Unweighted
----------

.. list-table::
   :header-rows: 1
   :widths: 32 24 24 20

   * - Function
     - Time
     - Space
     - Notes
   * - ``local_degree``
     - ``O(m log n)``
     - ``O(n + m)``
     - Per-node sorting of neighbor degrees.
   * - ``lspar``
     - ``O(mn)``
     - ``O(n + m)``
     - Jaccard scoring plus per-node sorting.
   * - ``sparsify``
     - ``O(mn)``
     - ``O(n + m)``
     - Worst-case; depends on escore/filter choices.

Filters
-------

.. list-table::
   :header-rows: 1
   :widths: 32 24 24 20

   * - Function
     - Time
     - Space
     - Notes
   * - ``boolean_filter``
     - ``O(n + m)``
     - ``O(n + m)``
     -
   * - ``consensus_backbone``
     - ``O(km)``
     - ``O(m)``
     - k=number of input backbones, m=edges per backbone.
   * - ``fraction_filter``
     - ``O(m log m)``
     - ``O(n + m)``
     - Edge mode; node mode is O(n log n).
   * - ``multigraph_to_weighted``
     - ``O(m)``
     - ``O(n + m)``
     - m counts input edge instances for multigraphs.
   * - ``select_threshold``
     - ``O(n + m log m)``
     - ``O(n + m)``
     - One sort of the edges and one union-find pass.
   * - ``threshold_filter``
     - ``O(n + m)``
     - ``O(n + m)``
     -
   * - ``transform_weights``
     - ``O(n + m log m)``
     - ``O(n + m)``
     - Plus the transformer's own cost; the sort checks the order.

Measures
--------

.. list-table::
   :header-rows: 1
   :widths: 32 24 24 20

   * - Function
     - Time
     - Space
     - Notes
   * - ``bootstrap_support``
     - ``O(r C)``
     - ``O(n + m)``
     - r=n_resamples, C=cost of the backbone method; plus the method's own space.
   * - ``check_null``
     - ``O(b * (S + n * m))``
     - ``O(S + n + m)``
     - b=simulations, m=edges of a simulated network, S=cost of one draw from the null: O(T) or O(n^2), whichever is smaller, for T unit edges; O(n^2) time and space for the ECM, whose fit is extra. n \* m is for mean_distance.
   * - ``compare_backbones``
     - ``O(b * C)``
     - ``O(b * q)``
     - b=backbones, q=measures, C=cost per measure evaluation.
   * - ``edge_fraction``
     - ``O(m)``
     - ``O(m)``
     -
   * - ``ks_degree``
     - ``O(n)``
     - ``O(n)``
     -
   * - ``ks_weight``
     - ``O(m)``
     - ``O(m)``
     -
   * - ``node_fraction``
     - ``O(n)``
     - ``O(n)``
     -
   * - ``qap_test``
     - ``O(p * (n + m log m))``
     - ``O(n + m + p)``
     - p=permutations; m is the larger of the two edge counts.
   * - ``reachability``
     - ``O(n (n + m))``
     - ``O(n)``
     - n=\|V\|, m=\|E\|. O(n + m) time for undirected graphs.
   * - ``weight_fraction``
     - ``O(m)``
     - ``O(m)``
     -

Visualization
-------------

.. list-table::
   :header-rows: 1
   :widths: 32 24 24 20

   * - Function
     - Time
     - Space
     - Notes
   * - ``compare_graphs``
     - ``O(n + m) without layout; plus layout cost if pos is None``
     - ``O(n + m)``
     - Spring layout adds iterative graph-drawing overhead.
   * - ``graph_difference``
     - ``O(n + m)``
     - ``O(n + m)``
     -
   * - ``save_graph_comparison``
     - ``O(n + m) without layout; plus rendering/write cost``
     - ``O(n + m)``
     -

Coarsening
----------

.. list-table::
   :header-rows: 1
   :widths: 32 24 24 20

   * - Function
     - Time
     - Space
     - Notes
   * - ``bipartite_coarsening``
     - ``O(sum(d^2))``
     - ``O(sum(d^2))``
     - For each round, over the degrees *d* of the other kind of node, whose neighbors are compared in pairs.
   * - ``coarsen_graph``
     - ``O(n + m)``
     - ``O(n + m)``
     -
   * - ``coarsening_quality``
     - ``O(n^3)``
     - ``O(n^2)``
     - For the eigenvalues of up to 1,000 nodes; larger networks use a sparse solver. Everything else takes O(n + m).
   * - ``reconstruction_coarsening``
     - ``O(n^3)``
     - ``O(n^2)``
     - Faster if groups have edges to few others.
   * - ``kron_reduction``
     - ``O(r^3 + r^2 k + r k^2)``
     - ``O(r^2 + k^2)``
     - For r connected removed nodes with k kept neighbors. A sparse factorization is much faster for sparse networks. k^2 is the size of a complete result.
   * - ``matching_coarsening``
     - ``O(L m log m)``
     - ``O(n + m)``
     - L is the number of passes, about log2(n / n_nodes), and more with large hubs.
   * - ``spectral_coarsening``
     - ``O(L (k^2 n + k m + m log m)), and k eigenvectors``
     - ``O(k n + k m)``
     - L is the number of levels, about 20 ln(n / n_nodes). k is the argument.
   * - ``uncoarsen``
     - ``O(n)``
     - ``O(n)``
     -

Equivalence
-----------

.. list-table::
   :header-rows: 1
   :widths: 32 24 24 20

   * - Function
     - Time
     - Space
     - Notes
   * - ``automorphic_equivalence``
     - ``O((n + m) r)``
     - ``O(n + m)``
     - For r rounds of color refinement and small symmetries; other networks need a search, which stops after a limit. With n_groups = k: O((n + m) k + n k^2) time and O(n k) space.
   * - ``regular_equivalence``
     - ``O(r m log m)``
     - ``O(n + m)``
     - For r rounds. With n_groups = k: O(n m) time without weights, O(m^2) with weights, and O(n^2) space; method='shares' takes O((n + m) k + n k^2) time and O(n k) space.
   * - ``structural_equivalence``
     - ``O(n + m log m)``
     - ``O(n + m)``
     - With n_groups = k: O((n + m) k) for each round of k-means and O(n k) space; the other two methods take O(n^2 + n m) time and O(n^2) space.

Convert
-------

.. list-table::
   :header-rows: 1
   :widths: 32 24 24 20

   * - Function
     - Time
     - Space
     - Notes
   * - ``correlation_filter``
     - ``O(n^3)``
     - ``O(n^2)``
     - Eigendecomposition; the graph has n(n - 1)/2 edges.
   * - ``partial_correlation_filter``
     - ``O(n^3)``
     - ``O(n^2)``
     - Eigendecomposition; the graph has up to n(n - 1)/2 edges.
   * - ``to_graph``
     - ``O(n + m)``
     - ``O(n + m)``
     - Sparse input; a dense n x n array is O(n^2).

Datasets
--------

.. list-table::
   :header-rows: 1
   :widths: 32 24 24 20

   * - Function
     - Time
     - Space
     - Notes
   * - ``dataset_info``
     - ``O(1)``
     - ``O(1)``
     -
   * - ``load_dataset``
     - ``O(n + m)``
     - ``O(n + m)``
     - Reads two small files from disk; the largest dataset takes under a tenth of a second.
   * - ``load_events``
     - ``O(n + m)``
     - ``O(n + m)``
     - m counts the events.
   * - ``load_hypergraph``
     - ``O(Σ_e d(e))``
     - ``O(Σ_e d(e))``
     -

Temporal
--------

.. list-table::
   :header-rows: 1
   :widths: 32 24 24 20

   * - Function
     - Time
     - Space
     - Notes
   * - ``backbone_stability``
     - ``O(n_S + m_S + m T) plus T runs of the method``
     - ``O(n T + m T)``
     - T steps, m distinct edges; plus binning for events and spans.
   * - ``convert_temporal``
     - ``that of the converter``
     - ``that of the converter``
     -
   * - ``edge_persistence_hmm``
     - ``O(n_S + m_S + n_init I m T) plus T runs of the method``
     - ``O(n T + m T)``
     - T steps, m distinct edges, I EM iterations (at most max_iter); times n_classes; plus binning for events and spans.  The method runs only with observe="keep" or "pvalue".
   * - ``events_from_snapshots``
     - ``O(S log S + n_S + m_S)``
     - ``O(n_S + m_S)``
     - n_S, m_S nodes and edges summed over snapshots.
   * - ``events_from_spans``
     - ``O(n + m log B + m_B)``
     - ``O(n + m_B)``
     - m_B span-bin overlaps (m with freq=None).
   * - ``flatten_temporal``
     - ``O(n + m + S log S)``
     - ``O(n + m)``
     - m observations (snapshot edges, events or spans), S snapshots.
   * - ``from_dynetx``
     - ``O(n + m log m + p)``
     - ``O(n + m + p)``
     - m interactions; p (interaction, snapshot) pairs, events only.
   * - ``from_event_table``
     - ``O(r)``
     - ``O(r)``
     - r rows.
   * - ``from_pathpy``
     - ``O(n + m)``
     - ``O(n + m)``
     - m time-stamped edges.
   * - ``from_teneto``
     - ``O(n + m)``
     - ``O(n + m)``
     - m contacts; O(n^2 T) for a network stored as an array.
   * - ``increase_filter``
     - ``O(n_S + m_S + R I C (n + m))``
     - ``O(n b + m b)``
     - b = baseline + 1 steps with m distinct edges; R <= 12 fits of I Newton steps, each with C conjugate gradient steps; plus binning for events and spans.
   * - ``kalman_backbone``
     - ``O(n_S + m_S + I m T + P n_sim T) plus T runs of the method``
     - ``O(n T + m T + n_sim T)``
     - T steps, m distinct edges, P distinct missingness patterns, I likelihood evaluations when q is estimated; with missing_as_zero the method also tests the O(n^2) absent pairs of each snapshot.
   * - ``kalman_snapshots``
     - ``O(m T)``
     - ``O(m T)``
     -
   * - ``observation_fraction``
     - ``O(n_S + m_S + m T)``
     - ``O(n T + m T)``
     - T steps, m distinct edges; plus binning for events and spans.  With null=, plus O(T I c^3) to fit the steps (c distinct degrees in a step, I Newton iterations) and O(T sum of n_obs) for the tails.
   * - ``persistence``
     - ``O(n_S + m_S + m T)``
     - ``O(n T + m T)``
     - T steps, m distinct edges; plus binning for events and spans.
   * - ``snapshots_from_events``
     - ``O(n + m log m + B)``
     - ``O(n + m + B)``
     - B bins.
   * - ``snapshots_from_spans``
     - ``O(n + m log m + m_B + B)``
     - ``O(n + m_B + B)``
     - m_B span-bin overlaps.
   * - ``spans_from_events``
     - ``O(n + m log m)``
     - ``O(n + m)``
     -
   * - ``spans_from_snapshots``
     - ``O(S log S + n_S + m_S)``
     - ``O(n_S + m_S)``
     - n_S, m_S nodes and edges summed over snapshots.
   * - ``temporal_form``
     - ``O(m + S log S)``
     - ``O(S)``
     - m multigraph edges, S snapshots.
   * - ``to_dynetx``
     - ``O(n + m log m + p)``
     - ``O(n + m)``
     - m contacts; p (contact, snapshot) pairs, which DyNetX counts.
   * - ``to_event_table``
     - ``O(m log m)``
     - ``O(m)``
     - Snapshots are first converted to events.
   * - ``to_pathpy``
     - ``O(n + w)``
     - ``O(n + w)``
     - w the summed weight, plus pathpy's own indexing.
   * - ``to_teneto``
     - ``O(n log n + m)``
     - ``O(n + m)``
     - m events or snapshot edges, plus teneto's own set-up.
   * - ``weight_trend``
     - ``O(n_S + m_S + m T)``
     - ``O(n T + m T)``
     - T steps, m distinct edges; plus binning for events and spans.
