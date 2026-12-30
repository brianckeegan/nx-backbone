Validating a Backbone
=====================

Any filter gives you a backbone, whether the network has one or not. Before you use yours, check three things: whether it
is more than what chance gives in hundreds of tests, whether the null model fits, and whether another method would have kept the
same edges. This tutorial takes the Les Misérables co-appearance network (77 characters,
254 weighted edges) through these checks, and ends with the paragraph for your methods
section. Two of the checks will turn out badly, which is common with real data, and the page says what to do then.

.. seealso::

   :doc:`/auto_examples/validation/plot_compare_validate_report` goes further, and tests
   methods against a planted truth. :ref:`Validating <hb-validate>` tells the same steps
   as part of one case study. :doc:`/user_guide/evaluation` lists the functions.

Every code block on this page is tested, so the printed output is what you will see.

>>> import networkx as nx
>>> import nx_backbone as nb
>>> G = nx.les_miserables_graph()
>>> G.number_of_nodes(), G.number_of_edges()
(77, 254)

1. Why per-edge tests need correcting
-------------------------------------

Throw 254 dice with twenty sides each. About 13 of them will show a 1, and nobody would call those dice special. A statistical
backbone is in the same position, because it runs one hypothesis test per edge. At
:math:`\alpha = 0.05`, at least 5% of edges are expected to pass even if
*no* edge is truly significant: here, :math:`0.05 \times 254 \approx 13` false
positives or more. (The disparity filter takes the smaller of two p-values for each
edge, so more than 5% pass.)

A multiple-testing correction makes each test stricter to make up for their number.
:func:`~nx_backbone.threshold_filter` applies one with
its ``mtc`` argument (the corrections of R's ``p.adjust``, see
:func:`~nx_backbone.adjust_pvalues`). There are two kinds:

- ``"bonferroni"`` and ``"holm"`` control the *family-wise error rate*, the
  chance of keeping even one false edge;
- ``"bh"`` (Benjamini-Hochberg) and ``"by"`` control the *false discovery
  rate*, the expected share of false edges among those kept.

Score the edges with the disparity filter, then filter at the same
:math:`\alpha` with each correction:

>>> scored = nb.disparity_filter(G)
>>> for mtc in ["none", "bonferroni", "holm", "bh"]:
...     bb = nb.threshold_filter(scored, "disparity_pvalue", 0.05, mtc=mtc)
...     print(f"{mtc:>10}: {bb.number_of_edges()} edges")
      none: 9 edges
bonferroni: 0 edges
      holm: 0 edges
        bh: 0 edges

The uncorrected backbone keeps 9 edges, fewer than the 13 or more that chance
alone would produce, and no correction keeps any. The smallest p-values show why:

>>> pvalues = sorted(d["disparity_pvalue"] for _, _, d in scored.edges(data=True))
>>> [round(p, 4) for p in pvalues[:5]]
[0.0005, 0.0008, 0.0081, 0.0113, 0.0173]
>>> [round(p, 3) for p in sorted(nb.adjust_pvalues(pvalues, "bh"))[:5]]
[0.096, 0.096, 0.684, 0.717, 0.72]

The smallest p-value is 0.0005, which sounds convincing. But among 254 tests you expect to see one that small about once in every
eight networks (254 × 0.0005 = 0.12), or more often with two chances per edge. Even the smallest p-value does not survive 254
tests. On this small network, the disparity filter's null model leaves too little power for any edge to be significant, so
the 9-edge backbone should not be reported as a set of significant edges. You can still use it as a description, for example to
draw the network.

Correction matters less for a method with more power. The marginal
likelihood filter tests each edge against both endpoints' strengths at
once:

>>> ml = nb.marginal_likelihood_filter(G)
>>> for mtc in ["none", "holm", "bh"]:
...     bb = nb.threshold_filter(ml, "ml_pvalue", 0.05, mtc=mtc)
...     print(f"{mtc:>4}: {bb.number_of_edges()} edges")
none: 126 edges
holm: 21 edges
  bh: 100 edges

This counts 254 tests, one per edge. But this filter gives probabilities over all pairs
of characters, so the correction must count every pair (:ref:`choosing-sparse`):

>>> pairs = 77 * 76 // 2
>>> strict = nb.threshold_filter(ml, "ml_pvalue", 0.05, mtc="bh", n_tests=pairs)
>>> strict.number_of_edges()
24

Use this one for an analysis. The rest of this page keeps the larger backbone, because
it has more to compare.

The two filters behave differently over a range of :math:`\alpha`:

.. page-figure:: validating_backbones/edges-vs-alpha

Choose the correction, and :math:`\alpha`, before looking at the result,
and report both. Holm is the right choice when every retained edge must be
trustworthy; BH keeps more edges at the cost of a controlled share of false
ones, which is usually acceptable when the backbone is used to describe the
overall structure.

2. Does the null model resemble the network?
--------------------------------------------

A p-value answers the question "how likely is this edge *if the null model is true*?". If the model is far from your network in ways that
have nothing to do with single edges, many edges get small p-values for that reason alone. To see how far it is from Les
Misérables, use :func:`~nx_backbone.check_null`. It draws networks from the null model and
computes the same statistics on each:

>>> check = nb.check_null(G, "marginal_likelihood_filter", seed=1)
>>> for name, r in check.items():
...     print(f"{name:16}{r['observed']:8.2f}{r['low']:9.2f} -{r['high']:7.2f}")
edges             254.00   435.00 - 483.52
max_weight         31.00     9.00 -  17.05
max_degree         36.00    39.00 -  49.00
max_strength      158.00   118.95 - 167.00
transitivity        0.50     0.43 -   0.48
shared_partners     5.52     8.61 -  10.36
mean_distance       2.64     1.96 -   2.13

The first column is the network and the range holds 95% of 100 simulations.
The null spreads the 820 co-appearances over far more pairs than
ever meet, and none of its pairs meets as often as the closest one here.

Some misfit is expected: the null assumes that characters meet in proportion to how
often they appear, and a backbone is a search for exceptions to that. Here the misfit
remains when the backbone is removed (:ref:`cv-null`), and it changes how to read a
p-value: a small one is evidence that two characters meet more often than if
everyone mixed, which is true of many pairs in a story with scenes and families. The
enhanced configuration model also takes into account how *many* others each character
meets:

>>> ecm = nb.check_null(G, "ecm_filter", seed=1)
>>> for name in ["edges", "max_weight", "transitivity"]:
...     r = ecm[name]
...     print(f"{name:16}{r['observed']:8.2f}{r['low']:9.2f} -{r['high']:7.2f}")
edges             254.00   230.95 - 278.52
max_weight         31.00    19.48 -  70.35
transitivity        0.50     0.20 -   0.28
>>> [name for name, r in ecm.items() if r["constrained"]]
['edges']

The number of edges agrees by construction, so that says nothing
(``"constrained"``). The largest weight is new information: with the degrees
known, a weight of 31 is unremarkable. The clustering is not explained by
either null.

.. page-figure:: validating_backbones/check-null

A statistic can be any function of a graph. This one counts the edges that the marginal
likelihood filter would keep at 0.05 in networks from each null, where there is nothing
to find:

>>> def kept(H):
...     scored = nb.marginal_likelihood_filter(H)
...     return sum(p < 0.05 for _, _, p in scored.edges(data="ml_pvalue"))
>>> for method in ["marginal_likelihood_filter", "ecm_filter"]:
...     r = nb.check_null(G, method, statistics=[kept], seed=1)["kept"]
...     print(f"{method}: {r['median']:.0f}, observed {r['observed']:.0f}")
marginal_likelihood_filter: 41, observed 126
ecm_filter: 102, observed 126

If the filter's own null held, about 41 edges would pass. In networks that only share
the degrees and strengths of this one, 102 do: most of the 126 edges show that
characters have few and strong edges, not that these edges are special.

3. Comparing methods
--------------------

You had reasons to choose a method, but other people would have chosen another one. Compare a few before
settling on one, to know which of your results depend on the choice. Build several backbones of the same graph:

>>> la = nb.lans_filter(G)
>>> backbones = {
...     "disparity": nb.threshold_filter(scored, "disparity_pvalue", 0.05),
...     "mlf (BH)": nb.threshold_filter(ml, "ml_pvalue", 0.05, mtc="bh"),
...     "lans (BH)": nb.threshold_filter(la, "lans_pvalue", 0.05, mtc="bh"),
...     "metric": nb.boolean_filter(nb.metric_backbone(G), "metric_keep"),
...     "salience": nb.threshold_filter(
...         nb.high_salience_skeleton(G), "salience", 0.5, mode="above"
...     ),
... }

:func:`~nx_backbone.compare_backbones` evaluates each backbone with
any measures that take ``(original, backbone)``.
:func:`~nx_backbone.reachability` takes a single graph, so wrap it:

>>> def backbone_reachability(original, backbone):
...     return nb.reachability(backbone)
>>> measures = [
...     nb.node_fraction,
...     nb.edge_fraction,
...     nb.weight_fraction,
...     backbone_reachability,
...     nb.ks_degree,
...     nb.ks_weight,
... ]
>>> results = nb.compare_backbones(G, backbones, measures=measures)
>>> columns = ["nodes", "edges", "weight", "reach", "KS deg", "KS w"]
>>> print(f"{'method':10}", " ".join(f"{c:>6}" for c in columns))
method      nodes  edges weight  reach KS deg   KS w
>>> for name, row in results.items():
...     print(f"{name:10}", " ".join(f"{v:6.3f}" for v in row.values()))
disparity   0.130  0.035  0.171  0.010  0.870  0.838
mlf (BH)    0.844  0.394  0.605  0.203  0.403  0.292
lans (BH)   1.000  0.425  0.523  0.461  0.429  0.113
metric      1.000  0.642  0.828  1.000  0.208  0.173
salience    1.000  0.299  0.404  1.000  0.571  0.132

How to read the columns:

- **nodes, edges, weight** -- the share of non-isolated nodes, edges and
  total weight kept (:func:`~nx_backbone.node_fraction`,
  :func:`~nx_backbone.edge_fraction`,
  :func:`~nx_backbone.weight_fraction`). Few edges with
  much of the weight is usually the aim.
- **reach** -- the share of node pairs still joined by a path
  (:func:`~nx_backbone.reachability`); the original network is
  connected, so it scores 1. The metric backbone and the salience skeleton
  keep the network connected; the statistical backbones break it apart.
- **KS deg, KS w** -- Kolmogorov-Smirnov distances between the degree and
  weight distributions of the original and the backbone
  (:func:`~nx_backbone.ks_degree`, :func:`~nx_backbone.ks_weight`);
  lower means the distribution is better preserved.

The metric backbone preserves connectivity and the degree distribution but keeps almost
two-thirds of the edges; the statistical backbones are sparser but fragment the network.
See :doc:`../user_guide/evaluation` for more on each measure.

4. Robustness: the edges every method keeps
-------------------------------------------

An edge that several methods with different assumptions keep does not depend on any one
null model. That does not make it real: methods can share a mistake.
:func:`~nx_backbone.consensus_backbone` keeps the edges present in
every backbone it is given:

>>> core = nb.consensus_backbone(
...     backbones["mlf (BH)"], backbones["lans (BH)"], backbones["metric"]
... )
>>> core.number_of_edges(), core.number_of_nodes()
(73, 65)

Counting how many backbones contain each edge shows how stable the result is:

>>> from collections import Counter
>>> votes = Counter()
>>> for name in ["mlf (BH)", "lans (BH)", "metric", "salience"]:
...     votes.update(frozenset(e) for e in backbones[name].edges())
>>> sorted(Counter(votes.values()).items())
[(1, 19), (2, 41), (3, 70), (4, 34)]

Thirty-four edges are kept by all four methods; nineteen are kept by only
one and deserve less weight in any interpretation.

.. page-figure:: validating_backbones/vote-counts
   :width: 70%

For a consensus, vary the null model, as above. The backbones of a single method at
several values of :math:`\alpha`, or with and without a correction, are nested, so their
consensus is the strictest one. For those choices, compare the sizes:

>>> for alpha in [0.01, 0.05, 0.1]:
...     sizes = [
...         nb.threshold_filter(ml, "ml_pvalue", alpha, mtc=mtc).number_of_edges()
...         for mtc in ["none", "bh"]
...     ]
...     print(f"alpha={alpha}: {sizes[0]} uncorrected, {sizes[1]} with BH")
alpha=0.01: 80 uncorrected, 37 with BH
alpha=0.05: 126 uncorrected, 100 with BH
alpha=0.1: 155 uncorrected, 126 with BH

A backbone whose size changes this much with :math:`\alpha` should be
reported with its sensitivity, not as a single number.

These votes compare methods. To see which edges depend on a few co-appearances, redraw
the counts with :func:`~nx_backbone.bootstrap_support`; see
:doc:`../user_guide/evaluation`.

5. Signed backbones
-------------------

The tests above keep edges that are *stronger* than the null model expects. With
``signed=True`` they also find edges that are *weaker*, and give each edge a ``sign``, ``+1``
or ``-1``. :doc:`/auto_examples/directed_signed/plot_directed_signed` explains signed backbones; here is
what to watch when you report one.

>>> signed = nb.marginal_likelihood_filter(G, signed=True)
>>> signed_bb = nb.threshold_filter(signed, "ml_pvalue", 0.05)
>>> sorted(Counter(d["sign"] for _, _, d in signed_bb.edges(data=True)).items())
[(-1, 1), (1, 105)]
>>> [(u, v, d["weight"]) for u, v, d in signed_bb.edges(data=True) if d["sign"] < 0]
[('Valjean', 'Bossuet', 1)]

Valjean has the largest strength in the network (158) and Bossuet one of the larger ones
(66), so the null model, which pairs endpoints in proportion to their strengths, expects
them to co-appear about six times. They co-appear once, so the edge is significantly
weak.

Keep the sign when analyzing the backbone, and compare it explicitly
(:func:`~nx_backbone.boolean_filter` would keep both signs, because ``-1`` counts as
true):

>>> positive = signed_bb.edge_subgraph(
...     (u, v) for u, v, d in signed_bb.edges(data=True) if d["sign"] > 0
... )
>>> positive.number_of_edges()
105

The two-tailed p-value is twice the smaller one-tailed p-value, so a
signed test keeps fewer strong edges than the one-tailed test at the same
:math:`\alpha` (105 rather than 126 here) and should be corrected in the
same way.

6. Reporting the backbone
-------------------------

Someone who reads your paper should be able to get the same backbone. For this, a methods section names the method and its null
model, gives :math:`\alpha` and the correction, says how much of the network was kept, and cites the method and the software.
:func:`~nx_backbone.describe_backbone` writes that paragraph from the
arguments you passed to the filter (its version number comes from the
installed package). This example describes the larger backbone of this page. For the one
that counts every pair, pass ``backbone=strict`` and ``n_tests=pairs``:

>>> bb = backbones["mlf (BH)"]
>>> print(nb.describe_backbone(
...     "marginal_likelihood_filter", alpha=0.05, mtc="bh", original=G, backbone=bb
... ))  # doctest: +ELLIPSIS
We extracted the backbone with the marginal likelihood filter (Dianati, 2016), which tests each edge's weight against a binomial null model in which unit edges choose their endpoints with probability proportional to node strength. Edges were kept if their p-value was below alpha = 0.05 after a Benjamini-Hochberg false discovery rate correction for multiple comparisons (Benjamini & Hochberg, 1995). The backbone retains 100 of 254 edges (39.4%) and 65 of 77 non-isolated nodes (84.4%), and 60.5% of the total edge weight. Backbones were computed with nx-backbone version ... (Keegan, 2026).
<BLANKLINE>
References
<BLANKLINE>
Benjamini, Y., & Hochberg, Y. (1995). Controlling the false discovery rate: a practical and powerful approach to multiple testing. Journal of the Royal Statistical Society: Series B, 57(1), 289-300. https://doi.org/10.1111/j.2517-6161.1995.tb02031.x
Dianati, N. (2016). Unwinding the hairball graph: Pruning algorithms for weighted complex networks. Physical Review E, 93, 012304. https://doi.org/10.1103/PhysRevE.93.012304
Keegan, B. C. (2026). nx-backbone: Backbone extraction algorithms for complex networks (Version ...) [Python package]. https://github.com/brianckeegan/nx-backbone

``style="markdown"`` returns the same text formatted for Markdown, and
``style="bibtex"`` returns the BibTeX entries for your reference manager:

>>> print(nb.describe_backbone(
...     "marginal_likelihood_filter", alpha=0.05, mtc="bh", style="bibtex"
... ))  # doctest: +ELLIPSIS
@article{dianati2016,
  author = {Dianati, N.},
  title = {Unwinding the hairball graph: Pruning algorithms for weighted complex networks},
  journal = {Physical Review E},
  volume = {93},
  pages = {012304},
  year = {2016},
  doi = {10.1103/PhysRevE.93.012304}
}
<BLANKLINE>
@article{benjamini1995,
...
@misc{keegan_nx_backbone,
...
}

For a signed backbone, pass ``signed=True`` and the paragraph also reports
how many retained edges are positive and negative. Pass any other
parameters you set (such as ``s`` for :func:`~nx_backbone.lspar`) as
keyword arguments and they are listed too. The ``CITATION.cff`` file in
the repository holds the same citation metadata for the package.

Checklist
---------

Before reporting a backbone:

#. Fix :math:`\alpha` and the correction in advance; report both.
#. Check that the backbone is not empty, or close to what chance alone
   would produce, after correction.
#. Look at how the network differs from the method's null model
   (:func:`~nx_backbone.check_null`), and whether that is what you mean to
   test.
#. Compare it with at least one method based on a different idea, using
   the fraction, reachability and KS measures.
#. Report which edges are robust across methods (consensus or vote
   counts).
#. For a signed backbone, analyze the positive and negative edges
   separately.
#. Generate the methods text and citations with
   :func:`~nx_backbone.describe_backbone`.
