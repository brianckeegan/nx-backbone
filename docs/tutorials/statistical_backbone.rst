Statistical Backbone Extraction
===============================

In *Les Misérables*, Jean Valjean and Cosette appear together 31 times, and many other pairs of
characters only once. Whether 31 is a lot depends on what you compare it with. Valjean appears
everywhere, so perhaps he appears often with everyone.

A statistical method makes the comparison explicit. It describes a network in which nothing
interesting happens, the :term:`null model`, and asks how often chance alone would give an edge as heavy
as the one you see. The answer is a :term:`p-value`, and the backbone consists of the edges
whose p-value is small. The methods on this page differ in what "nothing interesting" means, so they
are grouped by the question that each answers.

This page shows the calls. Which method to use is the topic of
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

.. code-block:: none

    Original: 77 nodes, 254 edges

Is an edge a large share of a node's weight?
--------------------------------------------

These tests look at the edges of one node at a time, so they work on sparse networks as they are. An
edge has two ends, and may be important for one of them only: a village needs its road to
the city more than the city needs the road to the village. So each edge is tested from both ends, and
the smaller p-value counts.

Disparity filter
~~~~~~~~~~~~~~~~

How the method decides, on a small example:

.. method-steps:: share

The disparity filter (Serrano et al., 2009) tests whether an edge takes a larger share
of a node's strength than a random split of that strength would give it.

Take Valjean and Cosette. Valjean has 36 edges with a total weight of 158, so a typical edge of his has a
weight of about 4.4. The edge to Cosette has 31, a share of 31/158, or 20%. If you broke a stick at
random into 36 pieces, the probability that a given piece is at least 20% of the stick would be
(1 - 31/158)\ :sup:`35`, or about 0.0005. From Cosette's end, with 11 edges and a total of 68, the same
calculation gives 0.0023. The smaller of the two counts, so the p-value of the edge is 0.0005::

    H = nb.disparity_filter(G)

    # Each edge now has a "disparity_pvalue" attribute
    p = H["Valjean"]["Cosette"]["disparity_pvalue"]
    print(f"Valjean and Cosette: p-value = {p:.4f}")

    # Filter at alpha = 0.05
    backbone = nb.threshold_filter(H, "disparity_pvalue", 0.05)
    print(f"Disparity backbone: {backbone.number_of_edges()} edges")

.. code-block:: none

    Valjean and Cosette: p-value = 0.0005
    Disparity backbone: 9 edges

The figure shows the p-values of all edges. Move the threshold along the horizontal axis to see how many
edges another choice would keep:

.. page-figure:: statistical_backbone/pvalues

Pólya filter
~~~~~~~~~~~~

In many networks, weight attracts weight: two characters who have met three times are likely to meet
again. The Pólya filter (Marcaccioli & Livan, 2019) builds this into the null model for counts. Think of an
urn with one ball for each edge of a node. Whenever you draw a ball, you put it back together with more of
the same kind, so an edge that was drawn once is more likely to be drawn again. The parameter ``a`` says
how many you add. The larger it is, the more uneven the weights may be before an edge stands out. With the
default ``a=None`` it is fitted to the network and stored in ``H.graph["polya_a"]``::

    H = nb.polya_filter(G)
    backbone = nb.threshold_filter(H, "polya_pvalue", 0.05)
    print(f"Pólya backbone: {backbone.number_of_edges()} edges")
    print(f"Fitted a = {H.graph['polya_a']:.3f}")

.. code-block:: none

    Pólya backbone: 12 edges
    Fitted a = 0.340

On Les Misérables the fit gives :math:`a \approx 0.34` and the backbone keeps
12 edges.  ``a=1`` is close to the disparity filter, and larger values give
sparser backbones.

LANS filter
~~~~~~~~~~~

Both filters above assume a shape for the distribution of the weights. Locally Adaptive Network
Sparsification (Foti et al., 2011) assumes none, because it uses only the order of each node's weights: an edge
passes if few other edges of the node are as heavy. This has a price. Every node has a heaviest edge, and
that edge always gets a p-value of 0 and is kept, whether or not it means anything::

    H = nb.lans_filter(G)
    backbone = nb.threshold_filter(H, "lans_pvalue", 0.05)
    print(f"LANS backbone: {backbone.number_of_edges()} edges")

.. code-block:: none

    LANS backbone: 109 edges

Do two nodes interact more than their activity explains?
--------------------------------------------------------

The tests so far looked at one node at a time. These look at both ends together. Valjean's strength is 158
and Cosette's is 68, of a total weight of 820. If every meeting picked its two characters at random, busy
characters more often, the two would meet about 158 × 68 / (2 × 820) = 6.6 times. They met 31 times.

Such a test reads weights as counts of events. It also gives a probability for every pair of nodes, including
those that never met, so the correction must count every pair as a test, not only the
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

.. code-block:: none

    Marginal likelihood backbone: 24 edges

.. warning::

   Events that come in bursts break this null model, and then the filter keeps
   noise, even after a correction over all pairs. In simulated networks with
   bursts, 7% of the edges it kept were false at a mean degree of 5, and 67% at
   25. In simulated networks whose weights had nothing to do with their nodes, it
   kept a fifth or more of the edges with nothing to find
   (:ref:`choosing-null-fits`). Compare the network
   with the null first (:ref:`check-null`)::

       check = nb.check_null(G, "marginal_likelihood_filter", seed=1)
       print(f"{check['edges']['observed']} edges, {check['edges']['median']:.0f} expected")

   .. code-block:: none

       254 edges, 463 expected

   The sign of bursts is far fewer edges and larger weights than the null expects.

Noise-corrected filter
~~~~~~~~~~~~~~~~~~~~~~

A small p-value says that an edge is unusual, but not how strong it is. The noise-corrected backbone
(Coscia & Neffke, 2017) adds the size of the effect. ``nc_score`` is the *lift*, the observed weight divided
by the expected one, mapped to ``(-1, 1)``: 0 means exactly as expected, and positive means stronger. For
Valjean and Cosette, 31 instead of 6.6 gives a score of 0.65. ``nc_sdev`` is the standard deviation of the
score under a Bayesian model of noisy counts, and ``nc_pvalue`` is the exact binomial p-value of the null
model::

    H = nb.noise_corrected_filter(G)

    d = H["Valjean"]["Cosette"]
    print(f"Valjean and Cosette: score = {d['nc_score']:.3f} +/- {d['nc_sdev']:.3f}")

    backbone = nb.threshold_filter(H, "nc_pvalue", 0.05, mtc="bh", n_tests=pairs)
    print(f"Noise-corrected backbone: {backbone.number_of_edges()} edges")

.. code-block:: none

    Valjean and Cosette: score = 0.651 +/- 0.014
    Noise-corrected backbone: 24 edges

On Les Misérables the default keeps 126 of 254 edges at 0.05, the same edges as
the marginal likelihood filter, whose null is the same binomial model. Corrected over all
pairs, 24 are left.

The paper keeps an edge when ``nc_score > 1.64 * nc_sdev``. That is not a
calibrated test: on graphs with low counts it keeps most edges even when the
weights are pure noise. Here the ``delta`` rule keeps 195. To reproduce it, compare
the two attributes yourself, or use its p-value::

    D = nb.noise_corrected_filter(G, pvalue_method="delta")
    print(nb.threshold_filter(D, "nc_pvalue", 0.05).number_of_edges())

.. code-block:: none

    195

Hypergeometric filter
~~~~~~~~~~~~~~~~~~~~~

People in the same club meet more often than people in different clubs. If you already know the clubs, an edge
inside one of them is no discovery. The hypergeometric filter (Casiraghi et al., 2017) takes such **known
groups** into account. With ``groups=``, an edge is significant only if it is heavier than its endpoints'
strengths *and* the total weight between their groups explain::

    K = nx.karate_club_graph()
    H = nb.hypergeometric_filter(K, groups="club")
    k = K.number_of_nodes()
    backbone = nb.threshold_filter(
        H, "hypergeometric_pvalue", 0.05, mtc="bh", n_tests=k * (k - 1) // 2
    )
    print(f"Hypergeometric (karate club): {backbone.number_of_edges()} edges")

.. code-block:: none

    Hypergeometric (karate club): 3 edges

Only 3 of the 78 edges pass: strength and the two clubs explain the rest well enough.
Without groups the filter is close to the marginal likelihood filter, and there is no
reason to prefer it.

Covariate filter
~~~~~~~~~~~~~~~~

Edges can also be expected for reasons that you can measure: two towns trade because they are close.
:func:`~nx_backbone.covariate_filter` adds such covariates to the null model, so that what is left is the trade
that the distance does *not* explain. A covariate needs a value for **every** pair of nodes, not only for the
edges, so pass a function of two nodes or a complete table. In this example every pair is linked, so
correcting over the edges corrects over all pairs::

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

A character with 20 co-appearances can have spread them over 20 others or over two. In the second case both
edges are heavy, but only because there are so few of them. The Enhanced Configuration Model (Gemmetto et al.,
2017) keeps the degrees as well as the strengths, so it does not mistake few but heavy edges for an effect.
It takes longer to compute than the filters without covariates, and its p-values suffer most from sparsity::

    H = nb.ecm_filter(G)
    backbone = nb.threshold_filter(H, "ecm_pvalue", 0.05, mtc="bh", n_tests=pairs)
    print(f"ECM backbone: {backbone.number_of_edges()} edges")

.. code-block:: none

    ECM backbone: 0 edges

This keeps nothing. A plain 0.05 keeps 72 edges, 28% of them, but that is no finding,
because about 23% pass in networks simulated from the model itself, with nothing to
find.

Is a weight extreme for this network?
-------------------------------------

The tests above also move edges around. The GloSS filter (Radicchi, Ramasco & Fortunato, 2011) leaves every
edge where it is and only shuffles the weights: it draws each one from all the weights in the network, given
the degrees and strengths of the two nodes::

    H = nb.gloss_filter(G)
    backbone = nb.threshold_filter(H, "gloss_pvalue", 0.05)
    print(f"GloSS backbone: {backbone.number_of_edges()} edges")

.. code-block:: none

    GloSS backbone: 3 edges

It is the most conservative method here: on Les Misérables it keeps 3 edges.

Is a flow returned?
-------------------

Ann writes 36 letters to Ben and gets 4 back. That may be lopsided, or Ann may simply write a lot of letters.
:func:`~nx_backbone.direction_filter` tells the two cases apart, for directed counts. It takes the total weight
of a pair as given and tests whether one direction has more of it than the two nodes'
overall roles, as senders and receivers, explain::

    # Everyone sends 20 letters to everyone, except between a and b.
    D = nx.DiGraph((u, v, {"weight": 20}) for u in "abcd" for v in "abcd" if u != v)
    D["a"]["b"]["weight"], D["b"]["a"]["weight"] = 36, 4

    H = nb.direction_filter(D)
    backbone = nb.threshold_filter(H, "direction_pvalue", 0.05)
    print(sorted(backbone.edges))

.. code-block:: none

    [('a', 'b')]

A heavy flow that is returned in proportion does not pass. The narrative tutorial
:doc:`/auto_examples/directed_signed/plot_directed_signed` applies it to the messages
of a small group.

How many edges does each node need?
-----------------------------------

All methods so far need a significance level, and you have to defend the one that you picked. The next two
need none. They choose the number of edges from the weights themselves.
:doc:`/auto_examples/backbone_size/plot_backbone_size` compares this with a significance level, a fixed
share and a connectivity cutoff.

Multiple linkage analysis
~~~~~~~~~~~~~~~~~~~~~~~~~

A commuter town may depend on one city, another one on three. Multiple linkage analysis (Van Nuffel, 2007)
decides for each node how many of its edges are *dominant*. It sorts the weights of the node's edges, turns
them into shares, and compares them with a series of ideal nodes: one with all its weight on one edge, one with
two equal edges, one with three equal edges, and so on. The node keeps as many edges as the ideal node that it
resembles most, and ``mla_rank`` records how many that is. So a node with one overwhelming edge keeps one, and
a node whose weight is spread evenly keeps all of them::

    H = nb.multiple_linkage_analysis(G)
    backbone = nb.boolean_filter(H, "mla_keep")
    print(f"MLA backbone: {backbone.number_of_edges()} edges")
    print("Dominant edges of Valjean:", H.nodes["Valjean"]["mla_rank"])

.. code-block:: none

    MLA backbone: 205 edges
    Dominant edges of Valjean: 4

Directed graphs use the edges that leave a node. In an undirected graph an edge is kept when it is dominant for
*either* endpoint, so every node keeps at least its strongest edge.

The resemblance is measured by the squared correlation of the two series of shares, with zeros for the
nodes to which there is no edge, as in Van Nuffel, Derudder & Witlox (2010). ``deviation="profile"`` (squared
deviation over the whole series) and ``deviation="weaver"`` (Weaver's variance over the candidate
edges) are alternative fit measures; on this graph Weaver's keeps the most
edges::

    H = nb.multiple_linkage_analysis(G, deviation="weaver")

``method="lans"`` keeps the edges whose LANS p-value is at most ``alpha`` instead,
as networkx-backbone 0.2 and earlier did.

MDL backbone
~~~~~~~~~~~~

How the method decides, on a small example:

.. method-steps:: description

Suppose you had to send the weights of a node's edges to someone in as few bits as possible. If a few edges are
heavy and the rest are light, it is cheaper to say which ones are heavy and then describe the two groups
separately. If all weights look alike, the split does not pay. The minimum description length (MDL) backbone
(Kirkley, 2025) uses this as its rule: for each node it finds the split that takes the fewest bits, with a
geometric distribution for each group, and keeps the heavy group::

    H = nb.mdl_backbone(G)
    backbone = nb.boolean_filter(H, "mdl_keep")
    print(f"MDL backbone: {backbone.number_of_edges()} edges")
    print(f"Compression ratio: {H.graph['mdl_compression_ratio']:.3f}")

.. code-block:: none

    MDL backbone: 16 edges
    Compression ratio: 0.986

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

.. code-block:: none

    disparity                : edges=3.5%, nodes=13.0%
    noise_corrected          : edges=49.6%, nodes=92.2%
    marginal_likelihood      : edges=49.6%, nodes=92.2%
    ecm                      : edges=28.3%, nodes=81.8%
    lans                     : edges=42.9%, nodes=100.0%
    polya                    : edges=4.7%, nodes=18.2%
    gloss                    : edges=1.2%, nodes=7.8%
    mla                      : edges=80.7%, nodes=100.0%
    mdl                      : edges=6.3%, nodes=15.6%

.. page-figure:: statistical_backbone/methods

Multiple-testing correction
---------------------------

Test 254 edges at 0.05, and about 13 will pass even if there is nothing to find. A correction for multiple
tests takes this into account. Pass ``mtc`` to
:func:`~nx_backbone.threshold_filter`: ``"bonferroni"``, ``"holm"``,
``"hochberg"``, ``"bh"``/``"fdr"`` (Benjamini-Hochberg) or ``"by"``
(Benjamini-Yekutieli), as in R's ``p.adjust``
(:func:`~nx_backbone.adjust_pvalues` gives the corrected values).
:doc:`validating_backbones` explains how to choose between them::

    scored = nb.disparity_filter(G)

    raw = nb.threshold_filter(scored, "disparity_pvalue", 0.05)
    fdr = nb.threshold_filter(scored, "disparity_pvalue", 0.05, mtc="bh")
    bonf = nb.threshold_filter(scored, "disparity_pvalue", 0.05, mtc="bonferroni")

    print(f"raw={raw.number_of_edges()}, BH={fdr.number_of_edges()}, "
          f"Bonferroni={bonf.number_of_edges()}")

.. code-block:: none

    raw=9, BH=0, Bonferroni=0

Signed backbones
----------------

Pass ``signed=True`` to find the edges that are weaker than expected as well, marked ``-1``
in the attribute ``"sign"``. :doc:`/auto_examples/directed_signed/plot_directed_signed` says which methods take it and what
"weaker" means for each. The marginal likelihood filter does, and finds a weak edge here. To show it, this
example leaves out the correction for multiple tests, which removes it::

    signed = nb.marginal_likelihood_filter(G, signed=True)
    backbone = nb.threshold_filter(signed, "ml_pvalue", 0.05)

    positive = [(u, v) for u, v, d in backbone.edges(data=True) if d["sign"] == 1]
    negative = [(u, v) for u, v, d in backbone.edges(data=True) if d["sign"] == -1]
    print(f"strong (+): {len(positive)}, weak (-): {len(negative)}")
    print("weak:", negative)

.. code-block:: none

    strong (+): 105, weak (-): 1
    weak: [('Valjean', 'Bossuet')]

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
