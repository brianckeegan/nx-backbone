Statistical Backbone Extraction
===============================

This page shows the calls for each statistical method, grouped by the question
the method answers. Which one to use is the topic of
:ref:`Choosing a statistical method <choosing-statistical>`: start with the
disparity filter unless a section there says otherwise.

.. seealso::

   Three narrative tutorials: :ref:`tutorial-statistical-nulls` shows with figures
   what each null model holds fixed and why their backbones differ,
   :ref:`tutorial-adapting-nulls` adds known groups and distances to them, and
   :doc:`/auto_examples/start_here/plot_hairball_to_backbone` explains the
   threshold and the ``mtc`` argument used below (:ref:`choosing alpha and
   correcting for multiple tests <hb-alpha>`).

Setup
-----

::

    import math

    import networkx as nx
    import nx_backbone as nb

    G = nx.les_miserables_graph()

    print(f"Original: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")

Is an edge a large share of a node's weight?
--------------------------------------------

These tests look at the edges of one node at a time, so they work on sparse
networks as they are. Each edge is tested from both ends, and the smaller p-value
counts.

Disparity filter
~~~~~~~~~~~~~~~~

How the method decides, on a small example:

.. method-steps:: share

The disparity filter (Serrano et al., 2009) tests whether an edge takes a larger share
of a node's strength than a random split of that strength would give it::

    H = nb.disparity_filter(G)

    # Each edge now has a "disparity_pvalue" attribute
    u, v = list(H.edges())[0]
    print(f"Edge ({u}, {v}): p-value = {H[u][v]['disparity_pvalue']:.4f}")

    # Filter at alpha = 0.05
    backbone = nb.threshold_filter(H, "disparity_pvalue", 0.05)
    print(f"Disparity backbone: {backbone.number_of_edges()} edges")

The distribution of all p-values shows how many edges another threshold would keep:

.. page-figure:: statistical_backbone/pvalues

Pólya filter
~~~~~~~~~~~~

The Pólya filter (Marcaccioli & Livan, 2019) is the version for counts. Every unit
of weight placed on an edge makes the next unit more likely to land there too, and
the parameter ``a`` sets how strongly, so how uneven the weights may be before an
edge stands out. With the default ``a=None`` it is fitted to the network and
stored in ``H.graph["polya_a"]``::

    H = nb.polya_filter(G)
    backbone = nb.threshold_filter(H, "polya_pvalue", 0.05)
    print(f"Pólya backbone: {backbone.number_of_edges()} edges")
    print(f"Fitted a = {H.graph['polya_a']:.3f}")

On Les Misérables the fit gives :math:`a \approx 0.34` and the backbone keeps
12 edges.  ``a=1`` is close to the disparity filter, and larger values give
sparser backbones.

LANS filter
~~~~~~~~~~~

Locally Adaptive Network Sparsification (Foti et al., 2011) uses only the order of each
node's weights, so it assumes no distribution. But every node's heaviest edge has a
p-value of 0 and is kept, whether or not it means anything::

    H = nb.lans_filter(G)
    backbone = nb.threshold_filter(H, "lans_pvalue", 0.05)
    print(f"LANS backbone: {backbone.number_of_edges()} edges")

Do two nodes interact more than their activity explains?
--------------------------------------------------------

These tests read weights as counts of events and give the probability of a weight over
all pairs of nodes, so the correction must count every pair as a test, not only the
edges (:ref:`choosing-sparse` explains why)::

    n = G.number_of_nodes()
    pairs = n * (n - 1) // 2

The calls below do so. If that leaves nothing, use a test of one node's edges instead.

Marginal likelihood filter
~~~~~~~~~~~~~~~~~~~~~~~~~~

How the method decides, on a small example:

.. method-steps:: activity

The marginal likelihood filter (Dianati, 2016) lets every event pick its two nodes
at random, in proportion to their strengths::

    H = nb.marginal_likelihood_filter(G)
    backbone = nb.threshold_filter(H, "ml_pvalue", 0.05, mtc="bh", n_tests=pairs)
    print(f"Marginal likelihood backbone: {backbone.number_of_edges()} edges")

.. warning::

   Events that come in bursts break this null model, and then the filter keeps
   noise, even after a correction over all pairs. In simulated networks with
   bursts, 7% of the edges it kept were false at a mean degree of 5, and 67% at
   25. In simulated networks whose weights had nothing to do with their nodes, it
   kept a fifth or more of the edges with nothing to find
   (:ref:`choosing-null-fits`). Compare the network
   with the null first (:ref:`check-null`)::

       check = nb.check_null(G, "marginal_likelihood_filter", seed=1)
       print(check["edges"]["observed"], check["edges"]["median"])

   The sign of bursts is far fewer edges and larger weights than the null expects.

Noise-corrected filter
~~~~~~~~~~~~~~~~~~~~~~

The noise-corrected backbone (Coscia & Neffke, 2017) adds the size of the effect.
``nc_score`` is the *lift* (observed over expected weight) mapped to ``(-1, 1)``: 0
means exactly as expected, positive means stronger. ``nc_sdev`` is its standard
deviation under a Bayesian model of noisy counts. ``nc_pvalue`` is the exact
binomial p-value of the null model::

    H = nb.noise_corrected_filter(G)

    u, v = list(H.edges())[0]
    d = H[u][v]
    print(f"Edge ({u}, {v}): score = {d['nc_score']:.3f} +/- {d['nc_sdev']:.3f}")

    backbone = nb.threshold_filter(H, "nc_pvalue", 0.05, mtc="bh", n_tests=pairs)
    print(f"Noise-corrected backbone: {backbone.number_of_edges()} edges")

On Les Misérables the default keeps 126 of 254 edges at 0.05, the same edges as
the marginal likelihood filter, whose null is the same binomial model. Corrected over all
pairs, 24 are left.

The paper keeps an edge when ``nc_score > 1.64 * nc_sdev``. That is not a
calibrated test: on graphs with low counts it keeps most edges even when the
weights are pure noise. Here the ``delta`` rule keeps 195. To reproduce it, compare
the two attributes yourself, or use its p-value::

    D = nb.noise_corrected_filter(G, pvalue_method="delta")
    print(nb.threshold_filter(D, "nc_pvalue", 0.05).number_of_edges())

Hypergeometric filter
~~~~~~~~~~~~~~~~~~~~~

The hypergeometric filter (Casiraghi et al., 2017) takes **known groups** of nodes
into account. With ``groups=`` an edge is significant only if it is heavier than
its endpoints' strengths *and* the total weight between their groups explain::

    K = nx.karate_club_graph()
    H = nb.hypergeometric_filter(K, groups="club")
    k = K.number_of_nodes()
    backbone = nb.threshold_filter(
        H, "hypergeometric_pvalue", 0.05, mtc="bh", n_tests=k * (k - 1) // 2
    )
    print(f"Hypergeometric (karate club): {backbone.number_of_edges()} edges")

Only 3 of the 78 edges pass: strength and the two clubs explain the rest well enough.
Without groups the filter is close to the marginal likelihood filter, and there is no
reason to prefer it.

Covariate filter
~~~~~~~~~~~~~~~~

Edges can also be expected for reasons that you can measure: two towns trade
because they are close.  :func:`~nx_backbone.covariate_filter` adds such
covariates to the null model.  Each needs a value for **every** pair of nodes,
not only for the edges, so pass a function of two nodes or a complete table. In this
example every pair is linked, so correcting over the edges corrects over all pairs::

    towns = nx.random_geometric_graph(30, radius=2, seed=1)  # every pair
    pos = nx.get_node_attributes(towns, "pos")
    distance = lambda u, v: math.dist(pos[u], pos[v])
    towns.add_weighted_edges_from(
        (u, v, 1 + round(50 * math.exp(-4 * distance(u, v)))) for u, v in towns.edges
    )
    towns[0][1]["weight"] += 40  # more trade than the distance explains

    H = nb.covariate_filter(towns, {"distance": distance})
    backbone = nb.threshold_filter(H, "covariate_pvalue", 0.05, mtc="bh")
    H.graph["covariate_coefficients"]  # change of log weight per unit of distance

It helps in dense networks. In a simulated one of mean degree 6 it was no better than
the marginal likelihood filter.

ECM filter
~~~~~~~~~~

The Enhanced Configuration Model (Gemmetto et al., 2017) keeps the degrees as well
as the strengths, so it does not mistake few but heavy edges for an effect. It
takes longer to compute than the filters without covariates, and its p-values suffer most from sparsity::

    H = nb.ecm_filter(G)
    backbone = nb.threshold_filter(H, "ecm_pvalue", 0.05, mtc="bh", n_tests=pairs)
    print(f"ECM backbone: {backbone.number_of_edges()} edges")

This keeps nothing. A plain 0.05 keeps 72 edges, 28% of them, but that is no finding,
because about 23% pass in networks simulated from the model itself, with nothing to
find.

Is a weight extreme for this network?
-------------------------------------

The GloSS filter (Radicchi, Ramasco & Fortunato, 2011) keeps the edges as they are
and draws every weight from all the weights in the network, given the degrees and
strengths of the two nodes::

    H = nb.gloss_filter(G)
    backbone = nb.threshold_filter(H, "gloss_pvalue", 0.05)
    print(f"GloSS backbone: {backbone.number_of_edges()} edges")

It is the most conservative method here: on Les Misérables it keeps 3 edges.

Is a flow returned?
-------------------

:func:`~nx_backbone.direction_filter` is for directed counts. It takes the total weight
of a pair as given and tests whether one direction has more of it than the two nodes'
overall roles, as senders and receivers, explain::

    # Everyone sends 20 letters to everyone, except between a and b.
    D = nx.DiGraph((u, v, {"weight": 20}) for u in "abcd" for v in "abcd" if u != v)
    D["a"]["b"]["weight"], D["b"]["a"]["weight"] = 36, 4

    H = nb.direction_filter(D)
    backbone = nb.threshold_filter(H, "direction_pvalue", 0.05)
    print(sorted(backbone.edges))    # [('a', 'b')]

A heavy flow that is returned in proportion does not pass. The narrative tutorial
:doc:`/auto_examples/directed_signed/plot_directed_signed` applies it to the messages
of a small group.

How many edges does each node need?
-----------------------------------

The next two methods have no significance level. They choose the number of edges
from the weights. :doc:`/auto_examples/backbone_size/plot_backbone_size` compares
this with a significance level, a fixed share and a connectivity cutoff.

Multiple linkage analysis
~~~~~~~~~~~~~~~~~~~~~~~~~

Multiple linkage analysis (Van Nuffel, 2007) decides how many of each
node's edges are *dominant*.  It sorts the node's edge weights in decreasing
order, normalizes them to shares, and compares that profile with ideal
distributions: one edge with all the weight, two equal edges, three equal
edges, and so on.  The fit is the coefficient of determination (the squared
correlation), with zero shares for the nodes it has no edge to, as in Van
Nuffel, Derudder & Witlox (2010).  The node keeps the edges of the
best-fitting ideal distribution, and ``mla_rank`` records how many that is.  A
node with one overwhelming edge keeps one; a node whose weight is spread
evenly keeps all of them::

    H = nb.multiple_linkage_analysis(G)
    backbone = nb.boolean_filter(H, "mla_keep")
    print(f"MLA backbone: {backbone.number_of_edges()} edges")
    print("Dominant edges of Valjean:", H.nodes["Valjean"]["mla_rank"])

Directed graphs use each node's out-links.  In an undirected graph an edge is
kept when it is dominant for *either* endpoint, so every node keeps at least
its strongest edge.  ``deviation="profile"`` (squared deviation over the whole
profile) and ``deviation="weaver"`` (Weaver's variance over the candidate
edges) are alternative fit measures; on this graph Weaver's keeps the most
edges::

    H = nb.multiple_linkage_analysis(G, deviation="weaver")

``method="lans"`` keeps the edges whose LANS p-value is at most ``alpha`` instead,
as networkx-backbone 0.2 and earlier did.

MDL backbone
~~~~~~~~~~~~

How the method decides, on a small example:

.. method-steps:: description

The minimum description length (MDL) backbone (Kirkley, 2025) splits
each node's edges into a backbone and the rest, describes the weights of the two
parts by separate geometric distributions, and keeps the split that takes the
fewest bits to write down::

    H = nb.mdl_backbone(G)
    backbone = nb.boolean_filter(H, "mdl_keep")
    print(f"MDL backbone: {backbone.number_of_edges()} edges")
    print(f"Compression ratio: {H.graph['mdl_compression_ratio']:.3f}")

A node whose edge weights look like draws from one distribution keeps nothing.
On this graph the backbone has 16 edges and the description is only 1.4%
shorter than without a backbone, so the weights hold little evidence of two
kinds of edges.  ``scope="global"`` splits all edges at once.  The paper's own
experiments use ``model="microcanonical"``, which keeps an edge at most nodes
even when the weights are random; see the Notes of
:func:`~nx_backbone.mdl_backbone`.

Comparing the methods
---------------------

:func:`~nx_backbone.compare_backbones` puts the backbones side by side. The sizes differ
because the methods test different things.

.. warning::

   This comparison uses a plain 0.05 for every test, to show how the methods differ.
   Do not copy it for an analysis. The noise-corrected, marginal likelihood and ECM
   filters then keep many edges by chance (:ref:`sparse-networks`).

::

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

A statistical backbone tests every edge, so some pass by chance. Pass ``mtc`` to
:func:`~nx_backbone.threshold_filter`: ``"bonferroni"``, ``"holm"``,
``"hochberg"``, ``"bh"``/``"fdr"`` (Benjamini-Hochberg) or ``"by"``
(Benjamini-Yekutieli), as in R's ``p.adjust``
(:func:`~nx_backbone.adjust_pvalues` gives the corrected values)::

    scored = nb.disparity_filter(G)

    raw = nb.threshold_filter(scored, "disparity_pvalue", 0.05)
    fdr = nb.threshold_filter(scored, "disparity_pvalue", 0.05, mtc="bh")
    bonf = nb.threshold_filter(scored, "disparity_pvalue", 0.05, mtc="bonferroni")

    print(f"raw={raw.number_of_edges()}, BH={fdr.number_of_edges()}, "
          f"Bonferroni={bonf.number_of_edges()}")

Signed backbones
----------------

Pass ``signed=True`` to find the edges that are weaker than expected as well, marked ``-1``
in the attribute ``"sign"``. :doc:`/auto_examples/directed_signed/plot_directed_signed` says which methods take it and what
"weaker" means for each::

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
- Casiraghi, G., Nanumyan, V., Scholtes, I., & Schweitzer, F. (2017). *From
  relational data to graphs: Inferring significant links using generalized
  hypergeometric ensembles*. Social Informatics, 111-120.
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
