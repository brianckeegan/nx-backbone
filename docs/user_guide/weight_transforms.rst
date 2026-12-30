Weights, Units, and Transforms
==============================

The same numbers can be a count, a strength or a distance, and each method assumes
one of these. This page says what to do with each kind of weight, which methods
give another result when weights are rescaled or transformed, and how to set the
unit of a count.

.. seealso:: :ref:`tutorial-weight-meaning`, a narrative tutorial that works through these choices on data, with figures, and :ref:`tutorial-adapting-nulls`, on what ``unit=``, ``a=`` and known groups do to a null model.

What are your weights?
----------------------

- **Counts of events** (messages, trips, meetings). Every method applies. The count
  models also need the weight of one event: see `Count units`_.
- **Strengths, times or amounts**, with no natural unit. Use methods that do not change
  when weights are rescaled, such as :func:`~nx_backbone.disparity_filter`; the first
  column of the table below says which. The p-values of count models would depend on
  whether you wrote hours or minutes.
- **Ratings or ranks**, where only the order means something. Use methods with "yes" in
  both columns, such as :func:`~nx_backbone.lans_filter`.
- **Distances or costs**, where a small number is a strong edge. Every method here reads
  a large weight as a strong edge, so invert them first, for example with
  ``nb.transform_weights(G, lambda d: 1 / d)``. The path methods turn weights back into
  lengths as :math:`1/w`.
- **Correlations.** They can be negative and do not add up at a node, so no
  significance test here applies. See :ref:`workflow-correlations`.
- **No weights.** Use the methods for edges alone (:doc:`choosing_method`). A few weighted
  functions, such as :func:`~nx_backbone.edge_collapse_backbone`, take
  ``weight=None`` and count every edge as 1; otherwise an edge without a weight raises
  an error.

Which methods a change of weights affects
-----------------------------------------

The table says whether the scores and the backbone stay the same when every weight is
multiplied by a constant :math:`c > 0` (rescaling), and when every weight :math:`w`
becomes :math:`f(w)`, for a strictly increasing function such as a power or a logarithm
(increasing transform). The first rows use only the order of the weights, the next ones
use shares or ratios, and the last ones depend on the unit. A test checks every entry (``tests/test_weight_transforms.py``).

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

Methods that ignore weights, such as
:func:`~nx_backbone.node_degree_filter`, the proximity indices without
``weight=``, :func:`~nx_backbone.link_reliability`,
:func:`~nx_backbone.sparsify` without ``weight=``,
:func:`~nx_backbone.lspar`, and :func:`~nx_backbone.local_degree`,
are unaffected by any transform.
:func:`~nx_backbone.global_threshold_filter` changes with the weights
but in step with them: thresholding :math:`f(w)` at :math:`f(t)` keeps the
same edges as thresholding :math:`w` at :math:`t`.

.. page-figure:: weight_transforms/shares

Count units
-----------

:func:`~nx_backbone.marginal_likelihood_filter`,
:func:`~nx_backbone.hypergeometric_filter`,
:func:`~nx_backbone.ecm_filter`,
:func:`~nx_backbone.covariate_filter`,
:func:`~nx_backbone.direction_filter`, and
:func:`~nx_backbone.noise_corrected_filter` treat each weight as a
number of events, so their p-values depend on the unit the weights are
recorded in: the same evening is 2 (hours) or 120 (minutes), and 120 independent
events are far stronger evidence.  Their ``unit=`` argument sets the weight of one event: the
models use the counts ``weight / unit`` (rounded to integers by all but the
noise-corrected filter).
The default, ``unit=1``, uses the weights themselves.  On Les
Misérables, ``unit=0.1`` (each co-appearance counted as ten events) keeps 215
instead of 126 edges for MLF at ``alpha = 0.05``, 89 instead of 72 for the ECM,
and 215 instead of 126 for the noise-corrected filter.

These scorers warn when ``weight / unit`` is not an integer count.  MLF,
the hypergeometric filter and the direction filter round a count below 0.5 to 0 (the edge then gets an
upper-tail p-value of 1; with ``signed=True`` it is tested as a weight of
0), and the ECM raises a count below 1.5 to 1.
:func:`~nx_backbone.mdl_backbone` takes the same ``unit=`` and rounds as the
ECM does, with the same warning.

.. page-figure:: weight_transforms/edge-counts

.. code-block:: python

    # Durations in hours, where one event is a quarter of an hour:
    H = nb.marginal_likelihood_filter(G, unit=0.25)

The disparity filter's null model
---------------------------------

The disparity filter (Serrano et al., 2009) assumes that a node of degree
:math:`k` splits its strength at :math:`k - 1` uniformly random points, so
that a single weight share :math:`x = w/s` is Beta(1, :math:`k - 1`)
distributed.  This is exact when the node's weights are independent
exponential variables, and wrong otherwise: weights that are more
heterogeneous than exponential make the filter reject too often, and more even
weights too rarely (``tests/test_calibration.py`` checks both).

``disparity_filter(G, a=...)`` relaxes the assumption to a one-parameter
family.  The shares are symmetric Dirichlet with concentration :math:`1/a`, so
a single share is Beta(:math:`1/a`, :math:`(k-1)/a`); this is exact for
independent Gamma(:math:`1/a`) weights of any scale.  ``a=1`` is the original
filter, ``a > 1`` tolerates more
heterogeneity, and ``a="ml"`` fits *a* by maximum likelihood and stores it in
``H.graph["disparity_a"]``:

.. code-block:: python

    H = nb.disparity_filter(G, a="ml")
    H.graph["disparity_a"]                                       # 0.525
    nb.threshold_filter(H, "disparity_pvalue", 0.05).number_of_edges()   # 19

Les Misérables' shares are more even than the uniform null expects
(:math:`\hat a < 1`), so the fitted filter keeps 19 edges where the original
keeps 9.

Where weights are more even than the uniform null expects, a fitted *a* below 1 makes the filter less cautious, and it can call
ordinary variation significant.  In simulated networks of 150 nodes with nothing to
find and weights that were counts, the fitted filter still kept 3% to 7% of the
edges after a Benjamini-Hochberg correction at 10%; the original kept almost none.  Use
``a="ml"`` for weights that are *more* uneven, and report the estimate.

The parameter has the same meaning as the reinforcement parameter of
:func:`~nx_backbone.polya_filter`: with the shares held fixed, the
Pólya filter's beta-binomial null converges to this Beta distribution as the
node strength grows.  Only this symmetric family is offered, because the edges
of a node are exchangeable under the null, so every share has mean
:math:`1/k`.

The calibration tests (``tests/test_calibration.py``) simulate weights from
each null model and check that the p-value of a single endpoint is uniform.
The edge p-value of the disparity filter, and of the other two-endpoint
filters, is the *smaller* of its two endpoint p-values, which is not
calibrated even when the null model holds: on 8-regular graphs with
independent exponential weights, about 8% of the edges fall below 0.05.

Transforming weights
--------------------

:func:`~nx_backbone.transform_weights` returns a copy of a graph with
transformed edge weights.  It takes a plain function, applied to each weight,
or any object with a scikit-learn style ``fit_transform`` method, which is
called once with the weights as a column.  scikit-learn is not a dependency:
any object with that method works, and a plain function needs neither NumPy
nor scikit-learn.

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

The returned graph keeps every node's neighbor order, so methods that break
weight ties by neighbor order give the same result on an identity transform.
The transform is recorded in ``H.graph["weight_transforms"]``, and
:func:`~nx_backbone.describe_backbone` reports it in the methods text.

The function raises an error when the output is not finite or is the same for
every edge although the weights differ (scikit-learn's ``Normalizer`` scales
each *row*, so it maps a column of weights to all ones).  It warns when the
transform does not preserve the order of the weights, or when it maps
different weights to the same value: both change the methods that only use
ranks.  It does not check that the new weights are positive; the statistical
scorers reject non-positive weights themselves.  Centering or standardizing
transforms (``StandardScaler``, ``PowerTransformer`` with its default
``standardize=True``, ``QuantileTransformer`` with a normal output) produce
negative weights.

**A transform changes the hypothesis.**  The disparity filter applied to
``log1p(w)`` tests whether the shares of the *log*-weights are uniform, not
whether the shares of the weights are.  That can be a deliberate modeling
choice, for example log-flows in gravity-type data, but report it as a
different test.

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

- **Fitting an arbitrary distribution to the weights and testing each weight
  against it.**  With one distribution fitted to all weights, the p-value
  decreases with the weight, so the backbone is a global weight threshold
  (:func:`~nx_backbone.global_threshold_filter`) that ignores degrees
  and strengths.  With a distribution fitted to each node's few weights, the
  fit reuses the weight being tested.
- **Arbitrary share distributions in the disparity filter**, such as a
  Beta(:math:`c`, :math:`d`) with :math:`d \neq (k-1)c`: shares of
  exchangeable edges must have mean :math:`1/k`.

Still open (issue `#55 <https://github.com/brianckeegan/nx-backbone/issues/55>`_):
a continuous-weight ECM, an overdispersed (beta-binomial) marginal likelihood
filter, and user-supplied weight distributions for GloSS.
