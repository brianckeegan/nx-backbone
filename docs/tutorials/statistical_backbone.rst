Statistical Backbone Extraction
================================

This tutorial demonstrates 11 statistical backbone extraction methods.
Each method tests whether an edge's weight is statistically significant under
a null model.

.. seealso::

   See the narrative tutorials:
   :ref:`tutorial-statistical-nulls`, with figures on what each null model
   holds fixed and why their backbones differ; and the "Start here" case
   study, :doc:`/auto_examples/start_here/plot_hairball_to_backbone`, whose
   section on :ref:`choosing alpha and correcting for multiple tests
   <hb-alpha>` explains the threshold and the ``mtc`` argument used below.

Setup
-----

We use a weighted graph for this tutorial::

    import math

    import networkx as nx
    import nx_backbone as nb

    # Create a weighted graph
    G = nx.les_miserables_graph()

    print(f"Original: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")

Disparity filter
----------------

The disparity filter (Serrano et al., 2009) tests each edge against a null
model where a node's total strength is uniformly distributed across its edges.
Edges with unexpectedly large weight receive low p-values::

    H = nb.disparity_filter(G)

    # Each edge now has a "disparity_pvalue" attribute
    u, v = list(H.edges())[0]
    print(f"Edge ({u}, {v}): p-value = {H[u][v]['disparity_pvalue']:.4f}")

    # Filter at alpha = 0.05
    backbone = nb.threshold_filter(H, "disparity_pvalue", 0.05)
    print(f"Disparity backbone: {backbone.number_of_edges()} edges")

The filter keeps the edges whose p-value falls below the threshold, so the
whole distribution of p-values shows how much a threshold matters:

.. page-figure:: statistical_backbone/pvalues

Noise-corrected filter
----------------------

The noise-corrected backbone (Coscia & Neffke, 2017) compares each edge's
weight with the weight expected from its endpoints' strengths.  The score
``nc_score`` is the *lift* (observed over expected weight) mapped to
``(-1, 1)``: 0 means exactly as expected, positive means stronger.  Because
weights are noisy counts, the method also estimates the score's standard
deviation ``nc_sdev`` from a Bayesian (beta-binomial) model, and keeps an edge
when ``nc_score > delta * nc_sdev``, with ``delta = 1.64``.  The paper calls
this roughly a one-tailed test at the 5% level, but it is not calibrated: on
low-count graphs it keeps most edges even when the weights are pure noise.
``nc_pvalue`` is therefore, by default, the exact p-value of the model's null,
:math:`P(X \ge n_{ij})` for a binomial count with the expected weight as its
mean (the alternative the paper itself gives), so it works with
:func:`~nx_backbone.threshold_filter` and multiple-testing corrections.
``pvalue_method="delta"`` gives the normal-approximation p-value of the
``delta`` rule instead::

    H = nb.noise_corrected_filter(G)

    u, v = list(H.edges())[0]
    d = H[u][v]
    print(f"Edge ({u}, {v}): score = {d['nc_score']:.3f} +/- {d['nc_sdev']:.3f}")

    # Exact binomial p-values (the default)
    backbone = nb.threshold_filter(H, "nc_pvalue", 0.05)
    print(f"Noise-corrected backbone: {backbone.number_of_edges()} edges")

    # The paper's rule, delta = 1.64, and its p-value reading
    kept = [(u, v) for u, v, d in H.edges(data=True)
            if d["nc_score"] > 1.64 * d["nc_sdev"]]
    print(f"Noise-corrected backbone (delta=1.64): {len(kept)} edges")
    D = nb.noise_corrected_filter(G, pvalue_method="delta")
    print(nb.threshold_filter(D, "nc_pvalue", 0.05).number_of_edges())

An undirected graph is treated as a symmetric weight matrix, so each edge is
counted in both directions, as in the authors' reference implementation.  On
Les Misérables the default keeps 126 of 254 edges at 0.05, the same edges as
the marginal likelihood filter below, whose null is the same binomial model;
the ``delta`` rule keeps 195.  The Notes of
:func:`~nx_backbone.noise_corrected_filter` show why the ``delta`` rule
over-rejects, with simulations from the model's null.  The binomial z-score of
networkx-backbone 0.2 and earlier is still available as ``method="zscore"``.

Marginal likelihood filter
--------------------------

The marginal likelihood filter (Dianati, 2016) considers both endpoints in a
binomial null model and treats weights as integer counts::

    H = nb.marginal_likelihood_filter(G)
    backbone = nb.threshold_filter(H, "ml_pvalue", 0.05)
    print(f"Marginal likelihood backbone: {backbone.number_of_edges()} edges")

Hypergeometric filter
---------------------

The hypergeometric filter (Casiraghi et al., 2017) is close to the marginal
likelihood filter, but it can take known node groups into account.  With
``groups=`` an edge is significant only if it is heavier than its endpoints'
strengths *and* the total weight between their groups explain::

    K = nx.karate_club_graph()
    H = nb.hypergeometric_filter(K, groups="club")
    backbone = nb.threshold_filter(H, "hypergeometric_pvalue", 0.05)
    print(f"Hypergeometric (karate club): {backbone.number_of_edges()} edges")

Covariate filter
----------------

Ties can also be expected for reasons that you can measure: two towns trade
because they are close.  :func:`~nx_backbone.covariate_filter` adds such
covariates to the null model.  Each needs a value for **every** pair of nodes,
not only for the edges, so pass a function of two nodes or a complete table::

    towns = nx.random_geometric_graph(30, radius=2, seed=1)  # every pair
    pos = nx.get_node_attributes(towns, "pos")
    distance = lambda u, v: math.dist(pos[u], pos[v])
    towns.add_weighted_edges_from(
        (u, v, 1 + round(50 * math.exp(-4 * distance(u, v)))) for u, v in towns.edges
    )
    towns[0][1]["weight"] += 40  # more trade than the distance explains

    H = nb.covariate_filter(towns, {"distance": distance})
    backbone = nb.threshold_filter(H, "covariate_pvalue", 0.05)
    H.graph["covariate_coefficients"]  # change of log weight per unit of distance

The p-values are over all pairs of nodes.  In a sparse network, count every
pair as a test (``n_tests=`` of :func:`~nx_backbone.threshold_filter`).

ECM filter
----------

The Enhanced Configuration Model (Gemmetto et al., 2017) uses a maximum-entropy
null model that preserves both degree and strength sequences. This is the most
principled null model but also the most computationally expensive::

    H = nb.ecm_filter(G)
    backbone = nb.threshold_filter(H, "ecm_pvalue", 0.05)
    print(f"ECM backbone: {backbone.number_of_edges()} edges")

LANS filter
-----------

Locally Adaptive Network Sparsification (Foti et al., 2011) uses nonparametric
empirical CDFs instead of parametric distributions. This makes no distributional
assumptions::

    H = nb.lans_filter(G)
    backbone = nb.threshold_filter(H, "lans_pvalue", 0.05)
    print(f"LANS backbone: {backbone.number_of_edges()} edges")

Pólya filter
------------

The Pólya filter (Marcaccioli & Livan, 2019) lets each node hand out its
strength over its links through a Pólya urn: every unit of weight placed on a
link makes the next unit more likely to land there too.  The reinforcement
parameter ``a`` sets how much heterogeneity the null model tolerates.  With
the default ``a=None`` it is fitted by maximum likelihood and stored in
``H.graph["polya_a"]``::

    H = nb.polya_filter(G)
    backbone = nb.threshold_filter(H, "polya_pvalue", 0.05)
    print(f"Pólya backbone: {backbone.number_of_edges()} edges")
    print(f"Fitted a = {H.graph['polya_a']:.3f}")

On Les Misérables the fit gives :math:`a \approx 0.34` and the backbone keeps
12 edges.  ``a=1`` is close to the disparity filter, and larger values give
sparser backbones.

GloSS filter
------------

The GloSS filter (Radicchi, Ramasco & Fortunato, 2011) uses a *global* null
model.  It keeps the topology as it is and draws every edge weight from the
observed weight distribution, conditioned on the degrees and strengths of the
edge's endpoints::

    H = nb.gloss_filter(G)
    backbone = nb.threshold_filter(H, "gloss_pvalue", 0.05)
    print(f"GloSS backbone: {backbone.number_of_edges()} edges")

It is the most conservative method here: on Les Misérables it keeps 3 edges.

Multiple linkage analysis
-------------------------

Multiple linkage analysis (Van Nuffel, 2007) decides how many of each
node's links are *dominant*.  It sorts the node's link weights in decreasing
order, normalizes them to shares, and compares that profile with ideal
distributions: one link with all the weight, two equal links, three equal
links, and so on.  The fit is the coefficient of determination (the squared
correlation), with zero shares for the nodes it has no link to, as in Van
Nuffel, Derudder & Witlox (2010).  The node keeps the links of the
best-fitting ideal distribution, and ``mla_rank`` records how many that is.  A
node with one overwhelming link keeps one; a node whose weight is spread
evenly keeps all of them::

    H = nb.multiple_linkage_analysis(G)
    backbone = nb.boolean_filter(H, "mla_keep")
    print(f"MLA backbone: {backbone.number_of_edges()} edges")
    print("Dominant links of Valjean:", H.nodes["Valjean"]["mla_rank"])

Directed graphs use each node's out-links.  In an undirected graph an edge is
kept when it is dominant for *either* endpoint, so every node keeps at least
its strongest link.  ``deviation="profile"`` (squared deviation over the whole
profile) and ``deviation="weaver"`` (Weaver's variance over the candidate
links) are alternative fit measures; on this graph Weaver's keeps the most
links::

    H = nb.multiple_linkage_analysis(G, deviation="weaver")

This differs from LANS: LANS gives each link a p-value from the empirical
distribution of its node's weights, while the dominance fit chooses a number
of links per node and has no significance level.  ``method="lans"`` keeps
links whose LANS p-value is at most ``alpha`` instead (the behavior of
networkx-backbone 0.2 and earlier)::

    H = nb.multiple_linkage_analysis(G, alpha=0.05, method="lans")

MDL backbone
------------

The minimum description length (MDL) backbone (Kirkley, 2025) also has no
significance level.  It splits each node's links into a backbone and the rest,
describes the weights of the two parts by separate geometric distributions,
and keeps the split that takes the fewest bits to write down::

    H = nb.mdl_backbone(G)
    backbone = nb.boolean_filter(H, "mdl_keep")
    print(f"MDL backbone: {backbone.number_of_edges()} edges")
    print(f"Compression ratio: {H.graph['mdl_compression_ratio']:.3f}")

A node whose link weights look like draws from one distribution keeps nothing.
On this graph the backbone has 16 edges and the description is only 1.4%
shorter than without a backbone, so the weights hold little evidence of two
kinds of links.  ``scope="global"`` splits all edges at once.  The paper's own
experiments use ``model="microcanonical"``, which keeps an edge at most nodes
even when the weights are random; see the Notes of
:func:`~nx_backbone.mdl_backbone`.

Comparing all statistical methods
----------------------------------

Use :func:`~nx_backbone.compare_backbones` to compare the results::

    backbones = {
        "disparity": nb.threshold_filter(
            nb.disparity_filter(G), "disparity_pvalue", 0.05
        ),
        "noise_corrected": nb.threshold_filter(
            nb.noise_corrected_filter(G), "nc_pvalue", 0.05
        ),
        "marginal_likelihood": nb.threshold_filter(
            nb.marginal_likelihood_filter(G), "ml_pvalue", 0.05
        ),
        "ecm": nb.threshold_filter(
            nb.ecm_filter(G), "ecm_pvalue", 0.05
        ),
        "lans": nb.threshold_filter(
            nb.lans_filter(G), "lans_pvalue", 0.05
        ),
        "polya": nb.threshold_filter(
            nb.polya_filter(G), "polya_pvalue", 0.05
        ),
        "gloss": nb.threshold_filter(
            nb.gloss_filter(G), "gloss_pvalue", 0.05
        ),
        "mla": nb.boolean_filter(
            nb.multiple_linkage_analysis(G), "mla_keep"
        ),
        "mdl": nb.boolean_filter(nb.mdl_backbone(G), "mdl_keep"),
    }

    results = nb.compare_backbones(G, backbones)
    for name, metrics in results.items():
        ef = metrics["edge_fraction"]
        nf = metrics["node_fraction"]
        print(f"{name:25s}: edges={ef:.1%}, nodes={nf:.1%}")

.. page-figure:: statistical_backbone/methods

Multiple-testing correction
---------------------------

Because a statistical backbone tests every edge, correcting for multiple
comparisons avoids retaining edges by chance. Pass ``mtc`` to
:func:`~nx_backbone.threshold_filter` (or use
:func:`~nx_backbone.adjust_pvalues` directly). Supported corrections match
R's ``p.adjust``: ``"bonferroni"``, ``"holm"``, ``"hochberg"``, ``"bh"``/``"fdr"``
(Benjamini-Hochberg), and ``"by"`` (Benjamini-Yekutieli)::

    scored = nb.disparity_filter(G)

    raw = nb.threshold_filter(scored, "disparity_pvalue", 0.05)
    fdr = nb.threshold_filter(scored, "disparity_pvalue", 0.05, mtc="bh")
    bonf = nb.threshold_filter(scored, "disparity_pvalue", 0.05, mtc="bonferroni")

    print(f"raw={raw.number_of_edges()}, BH={fdr.number_of_edges()}, "
          f"Bonferroni={bonf.number_of_edges()}")

Signed backbones
----------------

By default the statistical filters run a one-tailed test that keeps only
*significantly strong* edges. With ``signed=True``, the
``disparity_filter``, ``noise_corrected_filter``, ``marginal_likelihood_filter``,
``ecm_filter``, and ``lans_filter`` run a **two-tailed** test: the stored
p-value becomes two-sided, and each edge gains a ``"sign"`` attribute that is
``+1`` for a significantly strong edge and ``-1`` for a significantly weak one.
For the ECM the lower tail is :math:`P(w_{ij} \le w) = 1 - p_{ij} (y_i y_j)^w`
under the fitted model; for the noise-corrected backbone both tails come from
its binomial null (or, with ``pvalue_method="delta"``, from the normal
approximation to ``nc_score / nc_sdev``)::

    signed = nb.disparity_filter(G, signed=True)
    backbone = nb.threshold_filter(signed, "disparity_pvalue", 0.05, mtc="bh")

    positive = [(u, v) for u, v, d in backbone.edges(data=True) if d["sign"] == 1]
    negative = [(u, v) for u, v, d in backbone.edges(data=True) if d["sign"] == -1]
    print(f"strong (+): {len(positive)}, weak (-): {len(negative)}")

References
----------

- Serrano, M. A., Boguna, M., & Vespignani, A. (2009). *Extracting the multiscale
  backbone of complex weighted networks*. PNAS, 106(16), 6483-6488.
- Coscia, M., & Neffke, F. M. (2017). *Network backboning with noisy data*.
  Proc. IEEE ICDE, 425-436.
- Dianati, N. (2016). *Unwinding the hairball graph: Pruning algorithms for
  weighted complex networks*. Physical Review E, 93, 012304.
- Gemmetto, V., Cardillo, A., & Garlaschelli, D. (2017). *Irreducible network
  backbones: unbiased graph filtering via maximum entropy*. arXiv:1706.00230.
- Foti, N. J., Hughes, J. M., & Rockmore, D. N. (2011). *Nonparametric
  sparsification of complex multiscale networks*. PLOS ONE, 6(2), e16431.
- Kirkley, A. (2025). *Fast nonparametric inference of network backbones for
  weighted graph sparsification*. Physical Review X, 15, 031013.
- Marcaccioli, R., & Livan, G. (2019). *A Pólya urn approach to information
  filtering in complex networks*. Nature Communications, 10, 745.
- Radicchi, F., Ramasco, J. J., & Fortunato, S. (2011). *Information filtering
  in complex weighted networks*. Physical Review E, 83, 046101.
- Van Nuffel, N. (2007). *Determination of the number of significant flows in
  origin-destination specific analysis: the case of commuting in Flanders*.
  Regional Studies, 41(4), 509-524.
- Van Nuffel, N., Derudder, B., & Witlox, F. (2010). *Even important
  connections are not always meaningful: on the use of a polarisation measure
  in a typology of European cities in air transport networks*. Tijdschrift
  voor Economische en Sociale Geografie, 101(3), 333-348.
- Weaver, J. C. (1954). *Crop-combination regions in the Middle West*.
  Geographical Review, 44(2), 175-200.
- Benjamini, Y., & Hochberg, Y. (1995). *Controlling the false discovery rate*.
  J. Royal Statistical Society B, 57(1), 289-300.
- Benjamini, Y., & Yekutieli, D. (2001). *The control of the false discovery rate
  in multiple testing under dependency*. Annals of Statistics, 29(4), 1165-1188.
