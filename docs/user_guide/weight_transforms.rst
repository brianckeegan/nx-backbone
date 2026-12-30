Weights, Units, and Transforms
==============================

A weight of 12 can mean twelve phone calls, twelve kilometers, or a rating of 12 out of 20. A computer
sees only the number, and each method silently assumes one of these meanings. If the assumption is
wrong, you get no error, only a wrong backbone.

This page says what to do with each kind of weight, which methods give another result when you
rescale or transform the weights, and how to tell a method what one event is.

.. seealso:: :ref:`tutorial-weight-meaning`, a narrative tutorial that works through these choices on data, with figures, and :ref:`tutorial-adapting-nulls`, on what ``unit=``, ``a=`` and known groups do to a null model.

What are your weights?
----------------------

Find your kind of data in this list:

- **Counts of events**, such as messages, trips or meetings. Every method applies. The tests for
  counts also need to know the weight of one event: see `Count units`_.
- **Strengths, times or amounts**, where the unit is arbitrary. You could write the same data in hours
  or in minutes, and the backbone should not depend on that. Use a method that does not change when
  weights are rescaled, such as :func:`~nx_backbone.disparity_filter`. The first column of the
  table below says which ones do not.
- **Ratings or ranks**, where only the order means something: a 4 is better than a 2, but not twice as
  good. Use methods with "yes" in both columns, such as :func:`~nx_backbone.lans_filter`.
- **Distances or costs**, where a small number is a strong edge. Every method here reads a large
  weight as a strong edge, so turn the numbers around first, for example with
  ``nb.transform_weights(G, lambda d: 1 / d)``. (The methods that search for short paths turn
  weights back into lengths as :math:`1/w`.)
- **Correlations.** They can be negative, and the sum of a node's correlations has no meaning. No
  significance test here applies. See :ref:`workflow-correlations`.
- **No weights.** Use the methods for edges alone (:doc:`choosing_method`). If an edge has no weight, a
  method that needs one raises an error. A few of them, such as
  :func:`~nx_backbone.edge_collapse_backbone`, take ``weight=None`` and count every edge as 1.

Which methods a change of weights affects
-----------------------------------------

Would the backbone be the same if you had recorded minutes instead of hours? And if you take the
logarithm of every weight, as people often do when a few weights are huge? The table answers both
questions for every method:

- **Rescaling** means that every weight is multiplied by the same number :math:`c > 0`, as in a change
  of unit.
- An **increasing transform** replaces every weight :math:`w` by :math:`f(w)`, where a larger weight
  always stays larger. Logarithms and powers are examples.

"Yes" means that the scores and the backbone stay the same. The table starts with the methods that use
only the order of the weights, so nothing that keeps the order can change them. Then come the
methods that use shares or ratios: 2 of 10 hours is the same share as 120 of 600 minutes, but
not after a logarithm. The last methods depend on the unit. A test checks every entry
(``tests/test_weight_transforms.py``).

.. list-table::
   :header-rows: 1
   :widths: 34 12 12 42

   * - Method
     - Rescaling
     - Increasing transform
     - Why
   * - :func:`~nx_backbone.lans_filter`
     - yes
     - yes
     - Uses only the order of each node's weights.
   * - :func:`~nx_backbone.strongest_n_ties`
     - yes
     - yes
     - Keeps each node's heaviest edges.
   * - :func:`~nx_backbone.sparsify` (``weight=...``)
     - yes
     - yes
     - Ranks each node's edges by weight. With ``filter="threshold"`` and
       ``normalize=None``, the weights themselves count.
   * - :func:`~nx_backbone.global_sparsification`
     - yes
     - yes
     - Keeps the heaviest fraction of all edges.
   * - :func:`~nx_backbone.primary_linkage_analysis`
     - yes
     - yes
     - Keeps each node's heaviest edge.
   * - :func:`~nx_backbone.maximum_spanning_tree_backbone`
     - yes
     - yes
     - A maximum spanning tree depends only on the order of the weights.
   * - :func:`~nx_backbone.planar_maximally_filtered_graph`
     - yes
     - yes
     - Adds edges in weight order.
   * - :func:`~nx_backbone.ultrametric_backbone`
     - yes
     - yes
     - Minimax paths depend only on the order of the weights.
   * - :func:`~nx_backbone.edge_collapse_backbone`
     - yes
     - yes
     - Removes edges in weight order.
   * - :func:`~nx_backbone.disparity_filter` (any ``a``)
     - yes
     - no
     - Tests the shares :math:`w/s`.
   * - :func:`~nx_backbone.multiple_linkage_analysis`
     - yes
     - no
     - Fits each node's weight shares.
   * - :func:`~nx_backbone.polya_filter` (``approximate=True``)
     - yes
     - no
     - The large-strength approximation depends on :math:`w/s` only.
   * - :func:`~nx_backbone.gloss_filter`
     - yes
     - no
     - With the default ``resolution``, the weight lattice and the strengths
       rescale together.
   * - :func:`~nx_backbone.doubly_stochastic_filter`
     - yes
     - no
     - Row and column scaling absorbs a constant factor.
   * - :func:`~nx_backbone.local_scaling_backbone`
     - yes
     - no
     - Divides weights by each other. A power :math:`w^p` changes the scores
       but not their order or the kept edges; other transforms can change both.
   * - :func:`~nx_backbone.triangulated_maximally_filtered_graph`
     - yes
     - no
     - Compares sums of three weights.
   * - :func:`~nx_backbone.metric_backbone`
     - yes
     - no
     - Shortest paths on distances :math:`1/w`: a factor rescales every path
       alike, a nonlinear transform does not.
   * - :func:`~nx_backbone.spanner_backbone`
     - yes
     - no
     - Compares sums of distances :math:`1/w`.
   * - :func:`~nx_backbone.orthogonal_mst_backbone`
     - yes
     - no
     - The trees depend only on the order of the weights, but the number of
       trees kept depends on their shares and on sums of :math:`1/w`.
   * - :func:`~nx_backbone.adaptive_flow_backbone`
     - yes
     - no
     - Weights are inverse lengths: a factor divides all lengths alike.
   * - :func:`~nx_backbone.high_salience_skeleton`
     - yes
     - no
     - Shortest-path trees on distances :math:`1/w`.
   * - :func:`~nx_backbone.edge_betweenness_filter`
     - yes
     - no
     - Shortest paths on distances :math:`1/w`.
   * - :func:`~nx_backbone.glab_filter`
     - yes
     - no
     - Shortest-path involvement on distances :math:`1/w`.
   * - :func:`~nx_backbone.modularity_backbone`
     - yes
     - no
     - Weighted modularity uses weights relative to the total weight.
   * - :func:`~nx_backbone.ricci_curvature_backbone` (``weight=...``)
     - yes
     - no
     - Weights set each neighbor's share of the mass.
   * - :func:`~nx_backbone.dice_backbone` (``weight=...``)
     - yes
     - no
     - Scores are shares of the nodes' strengths.
   * - :func:`~nx_backbone.cosine_backbone` (``weight=...``)
     - yes
     - no
     - Scores are angles between lists of weights.
   * - :func:`~nx_backbone.marginal_likelihood_filter`
     - no
     - no
     - Weights are counts of unit edges; set ``unit=`` instead.
   * - :func:`~nx_backbone.hypergeometric_filter`
     - no
     - no
     - Weights are counts of unit edges; set ``unit=`` instead.
   * - :func:`~nx_backbone.covariate_filter`
     - no
     - no
     - Weights are counts of events; set ``unit=`` instead.
   * - :func:`~nx_backbone.ecm_filter`
     - no
     - no
     - Weights are integer counts; set ``unit=`` instead.
   * - :func:`~nx_backbone.direction_filter`
     - no
     - no
     - Weights are counts of unit edges; set ``unit=`` instead.
   * - :func:`~nx_backbone.noise_corrected_filter`
     - no
     - no
     - Weights are counts of interactions; set ``unit=`` instead.
   * - :func:`~nx_backbone.mdl_backbone`
     - no
     - no
     - Weights are integer counts; set ``unit=`` instead.
   * - :func:`~nx_backbone.polya_filter` (exact p-values)
     - no
     - no
     - Weights are counts of urn draws.
   * - :func:`~nx_backbone.s_core_backbone`
     - no
     - no
     - Scores are strengths: a factor :math:`c` multiplies them by :math:`c`,
       and the core at :math:`c s` is the old core at :math:`s`. With
       ``weight_exponent=x`` the factor is :math:`c^x`.
   * - :func:`~nx_backbone.effective_resistance_sparsifier`
     - no
     - no
     - Weights are conductances: a factor :math:`c` divides the resistances
       and multiplies the new weights by :math:`c`.  The leverages and, for a
       given seed, the kept edges stay the same.
   * - :func:`~nx_backbone.spectral_sparsifier`
     - no
     - no
     - Weights are conductances: a factor :math:`c` multiplies the new weights
       by :math:`c`.  The kept edges and the error stay the same.
   * - :func:`~nx_backbone.hodge_decomposition`
     - no
     - no
     - The parts and potentials are flows: a factor :math:`c` multiplies them
       by :math:`c`.  The shares and the kept edges stay the same.
   * - :func:`~nx_backbone.h_backbone`
     - no
     - no
     - The h-index compares weights with counts of edges.
   * - :func:`~nx_backbone.local_path_index` (``weight=...``)
     - no
     - no
     - Mixes :math:`A^2` and :math:`\varepsilon A^3`, whose ratio changes
       with scale.

Some methods are not in the table because they ignore weights, so no change can affect them. These are
:func:`~nx_backbone.node_degree_filter`, the proximity indices without ``weight=``,
:func:`~nx_backbone.link_reliability`, :func:`~nx_backbone.sparsify` without ``weight=``,
:func:`~nx_backbone.lspar`, and :func:`~nx_backbone.local_degree`.
:func:`~nx_backbone.global_threshold_filter` is a special case. It keeps the same edges if you change
its cutoff in the same way as the weights: a cutoff of 2 hours becomes 120 minutes.

.. page-figure:: weight_transforms/shares

Count units
-----------

Flip a coin 10 times and get 7 heads: that happens often. Flip it 1,000 times and get 700 heads, and
you can be sure that something is wrong with the coin. The share is the same, but more events are
stronger evidence.

For this reason, tests for counts need to know how many events a weight stands for. If two people
spend an evening together, you can write 2 (hours) or 120 (minutes). A test that reads
these as 2 or 120 independent events gives very different p-values, although it is the same evening.

This applies to :func:`~nx_backbone.marginal_likelihood_filter`,
:func:`~nx_backbone.hypergeometric_filter`, :func:`~nx_backbone.ecm_filter`,
:func:`~nx_backbone.covariate_filter`, :func:`~nx_backbone.direction_filter`, and
:func:`~nx_backbone.noise_corrected_filter`. Their argument ``unit=`` is the weight of one event, and
they use the counts ``weight / unit``. All but the noise-corrected filter round these to whole
numbers.
The default, ``unit=1``, uses the weights themselves.  On Les
Misérables, ``unit=0.1`` (each co-appearance counted as ten events) keeps 215
instead of 126 edges for MLF at ``alpha = 0.05``, 89 instead of 72 for the ECM,
and 215 instead of 126 for the noise-corrected filter.

You get a warning if ``weight / unit`` is not a whole number. Then rounding can change your data. The
marginal likelihood, hypergeometric, covariate and direction filters round a count below 0.5 to
0. Such an edge gets a p-value of 1; with ``signed=True`` it is tested as a weight of 0. The ECM
raises a count below 1.5 to 1. :func:`~nx_backbone.mdl_backbone` also takes ``unit=``, rounds as the
ECM does, and gives the same warning.

.. page-figure:: weight_transforms/edge-counts

In code, for durations in hours, where one event is a quarter of an hour:

.. code-block:: python

    H = nb.marginal_likelihood_filter(G, unit=0.25)

What should one event be? Choose the smallest piece that could have happened, or not, independently
of the others. Two people who sit together for two hours did not decide anew every minute to
stay, so a minute is too small. If you cannot name such a piece, use a method that does not
depend on the unit.

The disparity filter's null model
---------------------------------

This section goes deeper into one method, and needs some probability theory. You can skip it if you use
the disparity filter with its default settings.

The filter (Serrano et al., 2009) needs a model of how a node divides its weight if nothing is
special. Imagine a stick whose length is the node's strength. For a node of degree :math:`k`, break
the stick at :math:`k - 1` points, chosen uniformly at random. The pieces are the weights. The share
:math:`x = w/s` of a single piece then follows a Beta(1, :math:`k - 1`) distribution, and this gives
the p-value.

The model is exact when the node's weights are independent exponential variables. Otherwise it is
wrong to some degree. If real weights are more uneven than exponential ones, the filter rejects too
often. If they are more even, it rejects too rarely (``tests/test_calibration.py`` checks both).

With ``disparity_filter(G, a=...)`` you can tell the filter how uneven you expect weights to be.
``a=1`` is the original filter, and with ``a > 1`` it tolerates more unevenness before it calls an
edge significant. ``a="ml"`` estimates *a* from your network by maximum likelihood and stores it in
``H.graph["disparity_a"]``. In formulas, the shares follow a symmetric Dirichlet distribution with
concentration :math:`1/a`, so a single share is Beta(:math:`1/a`, :math:`(k-1)/a`). This is exact for
independent Gamma(:math:`1/a`) weights of any scale:

.. code-block:: python

    H = nb.disparity_filter(G, a="ml")
    H.graph["disparity_a"]                                       # 0.525
    nb.threshold_filter(H, "disparity_pvalue", 0.05).number_of_edges()   # 19

In Les Misérables, the shares are more even than the original model expects (:math:`\hat a < 1`), so
the fitted filter keeps 19 edges where the original keeps 9.

**Do not fit** *a* **just to get more edges.** An *a* below 1 makes the filter less cautious, and it can call
ordinary variation significant. In simulated networks of 150 nodes with nothing to
find and weights that were counts, the fitted filter still kept 3% to 7% of the
edges after a Benjamini-Hochberg correction at 10%; the original kept almost none. Use
``a="ml"`` for weights that are *more* uneven than the original model expects, and report the
estimate.

If you know :func:`~nx_backbone.polya_filter`: its parameter *a* has the same meaning. With the shares
held fixed, the null model of the Pólya filter approaches this Beta distribution as the strength of
the node grows. Only this symmetric family is offered. Under the null model, no edge of a node is
special, so every share must have the same mean, :math:`1/k`.

One more thing about the p-values. Each edge is tested from both ends, and the filter reports the
*smaller* of the two p-values. If you get two chances to be below 0.05, you are below it more often
than 5% of the time. On networks in which every node has 8 edges, with independent exponential
weights, so that the model holds, about 8% of the edges fall below 0.05. This is true of the other
filters that test both ends, too. The p-value of a single end is uniform when the null model holds, as
it should be; ``tests/test_calibration.py`` checks this for each null model.

Transforming weights
--------------------

:func:`~nx_backbone.transform_weights` changes the weights and returns a copy of the graph. The
simplest way is to give it a function, which it applies to each weight. It also takes any object with a
``fit_transform`` method, as in scikit-learn, and calls it once with all weights as a column. You
do not need scikit-learn to use this function:

.. code-block:: python

    import math

    import networkx as nx
    import nx_backbone as nb

    G = nx.les_miserables_graph()
    H = nb.transform_weights(G, math.log1p)          # replaces "weight"
    H = nb.transform_weights(G, math.sqrt, out="w")  # keeps "weight", adds "w"

    # Any object with fit_transform, for example from scikit-learn:
    from sklearn.preprocessing import PowerTransformer

    boxcox = PowerTransformer(method="box-cox", standardize=False)
    H = nb.transform_weights(G, boxcox)

The transform is recorded in ``H.graph["weight_transforms"]``, so
:func:`~nx_backbone.describe_backbone` can report it. The order of the nodes and edges stays the
same, which matters for methods that break ties by that order.

Not every transform makes sense for weights, and the function catches some mistakes:

- It raises an error if the output is not finite, or if all edges get the same weight although
  they had different ones. (scikit-learn's ``Normalizer`` does this, because it scales each *row*
  and a column of weights has one number per row.)
- It warns if the order of the weights changes, or if two different weights become the same.
- It does **not** check that the new weights are positive. Transforms that center or
  standardize, such as ``StandardScaler``, ``PowerTransformer`` with its default
  ``standardize=True``, or ``QuantileTransformer`` with a normal output, produce negative weights.
  The statistical methods then refuse them.

**A transform changes the hypothesis.** Suppose you take logarithms and then use the disparity filter.
It now tests whether the *logarithms* of the weights are divided at random, and no longer the weights.
A flow of 1,000 is ten times a flow of 100, but its logarithm is only 1.5 times as large, so edges
that stood out may not stand out anymore. That can be what you want, for example for trade or
migration, where flows are often modeled by their logarithms. But it is a different test, so report
it.

Avoid these transforms:

- **Before the count models** (MLF, hypergeometric, covariate, ECM, noise-corrected, Pólya
  with integer weights): a continuous transform destroys the meaning of a
  weight as a number of events, and binning (``KBinsDiscretizer``) gives
  ordinal bin labels, not counts.  Use ``unit=`` for a change of unit.
- **Rank transforms before share-based methods**: after a uniform
  ``QuantileTransformer`` the disparity filter tests the shares of ranks.
  :func:`~nx_backbone.lans_filter` is the method for ranks.

Not offered
-----------

Two things that you may look for are missing on purpose.

- **Fitting a distribution to all weights and testing each weight against it.** This sounds natural,
  but look at what it does. With one distribution for the whole network, a larger weight always has a
  smaller p-value. The backbone is then the edges above some weight, which is what
  :func:`~nx_backbone.global_threshold_filter` does, and it ignores the nodes. With a separate
  distribution for each node, there are only a few weights to fit it to, and the weight being
  tested is one of them.
- **Arbitrary distributions of the shares in the disparity filter**, such as a
  Beta(:math:`c`, :math:`d`) with :math:`d \neq (k-1)c`. The shares of a node's *k* edges add up to
  1, so if no edge is special, each must have a mean of :math:`1/k`.
