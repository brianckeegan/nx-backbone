.. _roadmap:

Roadmap
=======

This page tracks where ``nx-backbone`` is headed: what was finished
recently, known gaps against the cited methods, and planned features. It
consolidates the design notes in ``docs/design/`` (the
`Backbone 3.0 coverage evaluation
<https://github.com/brianckeegan/nx-backbone/blob/main/docs/design/backbone-3.0-coverage.md>`_,
the `Yassin et al. (2025) coverage evaluation
<https://github.com/brianckeegan/nx-backbone/blob/main/docs/design/yassin-2025-coverage.md>`_,
the `hypergraph backboning proposal
<https://github.com/brianckeegan/nx-backbone/blob/main/docs/design/hypergraph-backboning.md>`_,
the `generalized null distributions report
<https://github.com/brianckeegan/nx-backbone/blob/main/docs/design/generalized-nulls.md>`_,
and the `temporal backbones proposal
<https://github.com/brianckeegan/nx-backbone/blob/main/docs/design/temporal-backbones.md>`_).
Each open item links to its GitHub issue; the `open issues
<https://github.com/brianckeegan/nx-backbone/issues>`_ are the complete list.
Contributions are welcome. Please comment on an issue before starting one
of the larger items.

Status key: **done**, **next** (planned for the next release), **planned**,
**idea** (open for discussion).

Roadmap at a glance
-------------------

The figure and the table below are generated from this page every time the
documentation is built, so they always match the lists that follow.

.. figure:: _static/roadmap/status_by_section-light.svg
   :figclass: only-light
   :class: only-light
   :width: 100%
   :alt: Horizontal stacked bar chart of roadmap items per section, split by
         status (idea, planned, next, done).

   Roadmap items per section, by status.

.. figure:: _static/roadmap/status_by_section-dark.svg
   :figclass: only-dark
   :class: only-dark
   :width: 100%
   :alt: Horizontal stacked bar chart of roadmap items per section, split by
         status (idea, planned, next, done).

   Roadmap items per section, by status.

.. include:: _static/roadmap/status_table.inc

Recently completed
------------------

Method coverage
~~~~~~~~~~~~~~~

- **done**: Every backbone *model* in Neal's Backbone 3.0 R package, plus its
  cross-cutting features: multiple-testing correction (``mtc``), signed
  backbones, and SDSM-EC edge constraints.
- **done**: Hypergraph backbones: the MDL backbone (Kirkley et al., 2026),
  statistically validated hypergraphs and cores (SVH/SVC), structural
  reductions, and HIF/xgi/HyperNetX/HypergraphX/HAT interoperability.

Correctness review (2026-11)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A full code review checked each method against its paper. The fixes below
change numerical results, so they are listed in the :doc:`changelog` as
breaking changes:

- ``ecm_filter``: the solver did not converge and every p-value was about 0.
  It is now a maximum-likelihood fit with a Newton polish, using the geometric
  tail :math:`p_{ij}(y_iy_j)^{w-1}`.
- ``marginal_likelihood_filter``: now Dianati's null model
  :math:`B(T, s_is_j/2T^2)`. The old one was asymmetric and depended on the
  order nodes were added.
- ``glab_filter``: now uses per-node shortest-path involvement and
  :math:`(1-I_{ij})^{(k_i-1)^c}` (Zhang et al., 2014) instead of global edge
  betweenness.
- ``disparity_filter`` on directed graphs: now also tests the target's
  incoming links (Serrano et al., 2009).
- Bipartite: the FDSM null now preserves degrees (a curveball chain with
  burn-in, and p-values of ``(count + 1) / (trials + 1)``). The BiCM is fitted
  exactly, with exact or RNA Poisson-binomial tails. SDSM-EC refits on the
  free cells. ``fixedfill`` and ``fixedcol`` use their exact null
  distributions. ``backbone_from_projection`` thresholds every method at
  ``alpha``.
- See the :doc:`changelog` for the full bipartite, hypergraph, and structural
  lists.
- Shared conventions: every scorer rejects multigraphs, rejects NaN or
  infinite weights, works with node labels of mixed types, and preserves
  graph, node, and edge attributes through the filters.
- CI now runs tests on every push and pull request (Python 3.12-3.14 and a
  NetworkX-only job), along with ruff lint and format checks and doctests.

Released in 1.0.0
-----------------

Released 2026-12-28: a promise that function names and arguments stay until 2.0
(:ref:`compatibility`), corrections from a review of the whole package, and documentation
for readers new to backbones. The :doc:`changelog` says which results change.

Stability
~~~~~~~~~

- **done**: Names and arguments of all public functions are fixed until 2.0, and a test
  checks them.

Review of the package
~~~~~~~~~~~~~~~~~~~~~

- **done** (`#289 <https://github.com/brianckeegan/nx-backbone/pull/289>`_): Exact test for validated hypergraphs of any size.
- **done** (`#342 <https://github.com/brianckeegan/nx-backbone/pull/342>`_): The same exact test as an option for validated cores.
- **done**: Corrections of wrong results, crashes and unclear errors.

Documentation
~~~~~~~~~~~~~

- **done** (`#316 <https://github.com/brianckeegan/nx-backbone/pull/316>`_, `#319 <https://github.com/brianckeegan/nx-backbone/pull/319>`_, `#323 <https://github.com/brianckeegan/nx-backbone/pull/323>`_, `#327 <https://github.com/brianckeegan/nx-backbone/pull/327>`_): Pages on reading your own data and on backbones
  that are empty or nearly full, and a glossary.
- **done** (`#343 <https://github.com/brianckeegan/nx-backbone/pull/343>`_): Tutorials that run after download.

Released in 0.6.0
-----------------

Released 2026-12-28: example networks with recent data, and faster methods. The
:doc:`changelog` says which networks changed and how to keep the old ones.

Example networks
~~~~~~~~~~~~~~~~

- **done** (`#264 <https://github.com/brianckeegan/nx-backbone/issues/264>`_): Recent data for the example networks, from flights of 2025 to
  the committees of six Congresses.
- **done** (`#276 <https://github.com/brianckeegan/nx-backbone/pull/276>`_): Wikipedia articles and their editors, the first network with
  the time of each event, and ``load_events`` to load it.
- **done** (`#274 <https://github.com/brianckeegan/nx-backbone/issues/274>`_): The boards of the S&P 500, from filings with the SEC.
- **done** (`#272 <https://github.com/brianckeegan/nx-backbone/issues/272>`_): The similarity of Shakespeare's sonnets, from text embeddings.

Speed
~~~~~

- **done** (`#246 <https://github.com/brianckeegan/nx-backbone/issues/246>`_, `#255 <https://github.com/brianckeegan/nx-backbone/issues/255>`_): SciPy searches the shortest paths in five structural methods.
- **done** (`#256 <https://github.com/brianckeegan/nx-backbone/issues/256>`_, `#257 <https://github.com/brianckeegan/nx-backbone/issues/257>`_, `#258 <https://github.com/brianckeegan/nx-backbone/issues/258>`_): ``doubly_stochastic_filter``,
  ``graph_distance_proximity`` and ``marginal_likelihood_filter`` no longer do work that the
  result does not need.

Released in 0.5.0
-----------------

Released 2026-12-27: new methods for questions that the package could not answer before. Most were first
tested on simulated networks with a known answer; what we measured, and when not
to use a method, is in its documentation. The :doc:`changelog` has the changes that can
affect existing code.

New tests
~~~~~~~~~

- **done** (`#175 <https://github.com/brianckeegan/nx-backbone/issues/175>`_): ``hypergeometric_filter``: known groups as part of the null model.
- **done** (`#187 <https://github.com/brianckeegan/nx-backbone/issues/187>`_): ``covariate_filter``: distance and other values of a pair as part of
  the null model.
- **done** (`#189 <https://github.com/brianckeegan/nx-backbone/issues/189>`_): ``direction_filter``: flows that are not returned.
- **done** (`#192 <https://github.com/brianckeegan/nx-backbone/issues/192>`_): ``ecm_filter`` keeps mostly noise on sparse networks: documented, with
  ``n_tests=`` to correct over all pairs.

New structural methods
~~~~~~~~~~~~~~~~~~~~~~

- **done** (`#168 <https://github.com/brianckeegan/nx-backbone/issues/168>`_): ``strongest_n_ties(rule="both")``: mutual strongest ties.
- **done** (`#171 <https://github.com/brianckeegan/nx-backbone/issues/171>`_): ``effective_resistance_sparsifier``: cuts of dense networks.
- **done** (`#172 <https://github.com/brianckeegan/nx-backbone/issues/172>`_): ``triangulated_maximally_filtered_graph``: fast planar backbones.
- **done** (`#173 <https://github.com/brianckeegan/nx-backbone/issues/173>`_): ``orthogonal_mst_backbone``: several spanning trees.
- **done** (`#176 <https://github.com/brianckeegan/nx-backbone/issues/176>`_): ``s_core_backbone``: strongly tied cores.
- **done** (`#179 <https://github.com/brianckeegan/nx-backbone/issues/179>`_): ``edge_collapse_backbone``: components and holes.
- **done** (`#181 <https://github.com/brianckeegan/nx-backbone/issues/181>`_): ``adaptive_flow_backbone``: diffusion with few edges.
- **done** (`#183 <https://github.com/brianckeegan/nx-backbone/issues/183>`_): ``hodge_decomposition``: hierarchy and circulation.
- **done** (`#194 <https://github.com/brianckeegan/nx-backbone/issues/194>`_): ``hypergraph_resistance_sparsifier``: cuts of large hypergraphs.
- **done** (`#206 <https://github.com/brianckeegan/nx-backbone/issues/206>`_): ``spanner_backbone``: distances within a chosen factor.
- **done** (`#208 <https://github.com/brianckeegan/nx-backbone/issues/208>`_): ``local_scaling_backbone``: strongest ties on the scale of both ends.

Groups, bridges and errors
~~~~~~~~~~~~~~~~~~~~~~~~~~

- **done** (`#180 <https://github.com/brianckeegan/nx-backbone/issues/180>`_): ``ricci_curvature_backbone``: groups and bridges where triangles are
  few.
- **done** (`#207 <https://github.com/brianckeegan/nx-backbone/issues/207>`_): ``link_reliability``: links that may be errors.

Size, correlations and checks
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

- **done** (`#169 <https://github.com/brianckeegan/nx-backbone/issues/169>`_): ``select_threshold``: a cutoff from connectivity.
- **done** (`#170 <https://github.com/brianckeegan/nx-backbone/issues/170>`_): ``mdl_backbone``: a size chosen by description length.
- **done** (`#174 <https://github.com/brianckeegan/nx-backbone/issues/174>`_): ``correlation_filter``: correlation matrices without noise and global
  mode.
- **done** (`#184 <https://github.com/brianckeegan/nx-backbone/issues/184>`_): ``partial_correlation_filter``: direct links, also with few
  observations.
- **done** (`#188 <https://github.com/brianckeegan/nx-backbone/issues/188>`_): ``check_null``: does the null model resemble the network?
- **done** (`#190 <https://github.com/brianckeegan/nx-backbone/issues/190>`_): ``qap_test``: association with another network.
- **done** (`#205 <https://github.com/brianckeegan/nx-backbone/issues/205>`_): ``bootstrap_support``: edges that hang on a few events.

Consistency and guides
~~~~~~~~~~~~~~~~~~~~~~

- **done** (`#202 <https://github.com/brianckeegan/nx-backbone/issues/202>`_): One treatment of names, missing weights, seeds and impossible values in
  all functions, with clear errors.
- **done** (`#209 <https://github.com/brianckeegan/nx-backbone/issues/209>`_): Guide: several networks of the same nodes. No new function was needed.
- **done** (`#211 <https://github.com/brianckeegan/nx-backbone/issues/211>`_): Guide: how chosen nodes are connected, with NetworkX's own functions.
- **done** (`#239 <https://github.com/brianckeegan/nx-backbone/pull/239>`_): NumPy and SciPy are requirements, so that every method runs
  after a plain install.
- **done** (`#241 <https://github.com/brianckeegan/nx-backbone/pull/241>`_, `#242 <https://github.com/brianckeegan/nx-backbone/pull/242>`_): Twelve networks ship with the package, with citations and
  licenses: ``load_dataset``, ``load_hypergraph`` and ``dataset_info``.
- **done** (`#243 <https://github.com/brianckeegan/nx-backbone/pull/243>`_): A benchmark and drawings of the methods on those networks, which the
  tests also use.
- **done** (`#214 <https://github.com/brianckeegan/nx-backbone/issues/214>`_): Installation from PyPI, conda and GitHub.
- **done** (`#201 <https://github.com/brianckeegan/nx-backbone/issues/201>`_): Guides and tutorials ordered by question, covering all the new methods.

Tried and dropped
~~~~~~~~~~~~~~~~~

These ideas did not pass the tests. The issues have the measurements.

- A null model for continuous weights (`#177 <https://github.com/brianckeegan/nx-backbone/issues/177>`_). On sparse networks it either kept noise
  or found nothing; ``disparity_filter`` did better.
- A backbone of the most persistent holes, the *homological scaffold* (`#182 <https://github.com/brianckeegan/nx-backbone/issues/182>`_). Its scores
  depend on the software that computes them, and the stable version is slow.
  ``edge_collapse_backbone`` keeps the holes instead.
- *b*-matching, which gives every node the same number of links (`#210 <https://github.com/brianckeegan/nx-backbone/issues/210>`_). On real contact
  networks it found no more true ties than mutual strongest ties at 5 links per node,
  and it has no good rule for tied weights.
- A cutoff from decoy edges (`#204 <https://github.com/brianckeegan/nx-backbone/issues/204>`_). It missed its target of 10% false edges in at least
  half of the simulated settings, and few real networks come close to the null that
  it needs.
- Weighted trusses (`#212 <https://github.com/brianckeegan/nx-backbone/issues/212>`_). They ranked edges no better than ``jaccard_backbone``, and
  for dense cores NetworkX's ``k_truss`` did better.

Released in 0.4.0
-----------------

Released 2026-12-25: fixes from a full review of 0.3.0, new temporal features,
release hygiene, and the ``fdsm`` Monte Carlo diagnostics and refinement. It
also published the second round of documentation (figures on every how-to and
user guide page and three new narrative tutorials, #126). There is no 0.3.1
release: its changes are part of this one.

Temporal networks
~~~~~~~~~~~~~~~~~

The design and the method proposals are in the `temporal backbones proposal
<https://github.com/brianckeegan/nx-backbone/blob/main/docs/design/temporal-backbones.md>`_;
`#78 <https://github.com/brianckeegan/nx-backbone/issues/78>`_ tracks the work.

- **done** (`#70 <https://github.com/brianckeegan/nx-backbone/issues/70>`_): Interop with pandas event tables (released in
  0.3.0), DyNetX, teneto, and pathpy (``from_dynetx``, ``to_dynetx``,
  ``from_teneto``, ``to_teneto``, ``from_pathpy``, ``to_pathpy``), tested
  against the real libraries by the Interop workflow. Supported versions are
  listed in :doc:`install`.
- **done** (`#71 <https://github.com/brianckeegan/nx-backbone/issues/71>`_): Null-model significance tests for the simple
  filters: ``observation_fraction(null="configuration")`` tests how often an
  edge is observed given its endpoints' degrees in every step, and
  ``persistence(null="permutation")`` is an exact runs test of how its
  observations cluster in time.
- **done** (`#112 <https://github.com/brianckeegan/nx-backbone/issues/112>`_): Latent edge classes for
  ``edge_persistence_hmm`` (``n_classes=``), so that persistent and
  flickering edges need not share one chain. The number of active steps still
  cannot separate them; the longest active run usually can, given 20 steps
  or more.
  Classes given by an edge attribute were evaluated and not adopted, as was,
  for 0.3.0, a Beta prior on the error rates (MAP-EM).
- **done** (`#163 <https://github.com/brianckeegan/nx-backbone/issues/163>`_): ``edge_persistence_hmm`` reaches the maximum likelihood
  with its default settings.
- ``wavelet_denoise`` (`#74 <https://github.com/brianckeegan/nx-backbone/issues/74>`_), wavelet shrinkage of
  edge-weight time series, was closed: in six conditions it gained at most
  0.01 in average precision over ``kalman_backbone`` and
  ``edge_persistence_hmm``, and lost up to 0.25.

Found in the full review of 0.3.0
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

- **done** (`#149 <https://github.com/brianckeegan/nx-backbone/issues/149>`_): Temporal conversions and binning: events whose edge has an attribute
  named ``key`` were overwritten, and a float ``freq`` could put the latest
  events one bin early.
- **done** (`#150 <https://github.com/brianckeegan/nx-backbone/issues/150>`_): ``kalman_backbone`` refuses LANS p-values and corrects the raw
  Pólya filter's.
- **done** (`#151 <https://github.com/brianckeegan/nx-backbone/issues/151>`_): ``edge_persistence_hmm`` underflowed on long chains that never
  switch.
- **done** (`#152 <https://github.com/brianckeegan/nx-backbone/issues/152>`_): Bipartite methods: splitting reaches levels far rarer than one in
  ``refine_particles``, ``ycn_projection`` uses its closed form, and the
  weighted wrapper rejects unknown arguments.
- **done** (`#153 <https://github.com/brianckeegan/nx-backbone/issues/153>`_): Statistical and hybrid methods: ``ecm_filter`` on large weights,
  overflow of small integer weights, ties in ``glab_filter``, exact cutoffs.
- **done** (`#154 <https://github.com/brianckeegan/nx-backbone/issues/154>`_): Structural scorers: mixed label types, self-loops, infinite weights,
  rounding in the number of edges to keep.
- **done** (`#155 <https://github.com/brianckeegan/nx-backbone/issues/155>`_): ``modularity_backbone`` follows Rajeh et al. (2022).

Fixes and release hygiene
~~~~~~~~~~~~~~~~~~~~~~~~~

- **done** (`#16 <https://github.com/brianckeegan/nx-backbone/issues/16>`_): A working conda workflow. The release's
  conda build failed (``conda-verify`` has no Python 3.12 build). The
  workflow now drops it, and a manual run of ``publish-to-conda.yml`` with
  ``tag`` set builds and uploads an existing tag, since a re-run uses the
  workflow file as it was at the tag; the recipe builds and passes its tests
  locally for ``v0.3.0``. The 0.4.0 release run failed as well, because
  ``conda-build`` was not in the base environment; that is fixed, and the
  0.4.0 and 0.3.0 packages are manual runs with ``tag`` set.
- **done** (`#135 <https://github.com/brianckeegan/nx-backbone/issues/135>`_): ``ecm_filter`` did not converge on a small
  directed graph with a heavy hub. The solution exists; the solver treated
  the hub's own self-pair as a pair. The fit now also leaves out pairs that
  the degrees never allow to be linked, and ``ecm_filter`` raises by default
  when a fit does not converge.
- **done** (`#137 <https://github.com/brianckeegan/nx-backbone/issues/137>`_): Test and docs hygiene: the noise-corrected
  calibration null keeps self-loops as the model does, and a test checks the
  numbers quoted on the how-to pages against the code.
- **done** (`#138 <https://github.com/brianckeegan/nx-backbone/issues/138>`_): Redirect the old documentation address
  ``/networkx_backbone/`` to ``/nx-backbone/``, keeping the query and the
  anchor (static per-page redirects and a 404 fallback on the site that
  serves www.brianckeegan.com).

Bipartite
~~~~~~~~~

- **done** (`#76 <https://github.com/brianckeegan/nx-backbone/issues/76>`_): ``fdsm`` Monte Carlo resolution
  diagnostics: each p-value's standard error and upper confidence bound,
  the floor ``1/(trials+1)`` on the graph, and a warning, with the trials
  needed, when the floor makes significance unreachable at ``alpha`` and
  ``mtc``.
- **done** (`#77 <https://github.com/brianckeegan/nx-backbone/issues/77>`_): ``fdsm(refine="splitting")``: adaptive multilevel
  splitting for p-values below the Monte Carlo floor, validated against
  exact p-values down to 1e-9 (upper-tail tests; ``signed=True`` is not
  refined).

Released in 0.3.0
-----------------

Correctness gaps found in review
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

- **done** (`#9 <https://github.com/brianckeegan/nx-backbone/issues/9>`_): ``noise_corrected_filter`` is a binomial z-score. Implement the
  full Bayesian noise-corrected backbone of Coscia & Neffke (2017): the
  posterior variance from the beta prior plus the delta method, and the
  transformed lift score. Keep the current score as an option for backward
  compatibility.
- **done** (`#10 <https://github.com/brianckeegan/nx-backbone/issues/10>`_): The dominance-fitting multiple
  linkage analysis is implemented (``method="dominance"``). Its fit is the
  coefficient of determination, checked against Table 1 of Van Nuffel,
  Derudder & Witlox (2010); the whole-profile sum of squares and Weaver's
  variance are available through ``deviation=``. The 2007 paper itself is
  paywalled and was not read.
- **done** (`#11 <https://github.com/brianckeegan/nx-backbone/issues/11>`_, contributed in
  `#34 <https://github.com/brianckeegan/nx-backbone/pull/34>`_): Directed ``lans_filter`` now also tests the
  target's in-links.
- **done** (`#12 <https://github.com/brianckeegan/nx-backbone/issues/12>`_): A directed GLAB variant, using the out- and in-involvement of
  Zhang et al. (2014), Section 2.3.
- **done** (`#13 <https://github.com/brianckeegan/nx-backbone/issues/13>`_): Check ``hyper_projection``'s weighting (:math:`1/d(z)` versus
  Newman's :math:`1/(d(z)-1)`) and the arXiv identifier cited for the
  projection methods against Coscia & Neffke (2017).
- **done** (`#58 <https://github.com/brianckeegan/nx-backbone/issues/58>`_): The signed ``lans_filter`` lower tail is now
  ``#{weights < w} / k``, the mirror image of the upper tail, as in R. Its
  two-sided p-values equal R's, and since #59 so do the signs of exact ties.
  Les Misérables: 0 -> 126 negative links, as in R (40 of them ties).
- **done** (`#60 <https://github.com/brianckeegan/nx-backbone/issues/60>`_): ``strongest_n_ties`` keeps edges tied at each node's
  cutoff together, so ``G``, ``G.copy()``, and any reordering of the same
  graph give the same backbone. ``global_sparsification`` and
  ``edge_betweenness_filter`` no longer depend on edge orientation.
  ``planar_maximally_filtered_graph`` and ``maximum_spanning_tree_backbone``
  (ties in weight), ``fraction_filter`` (ties in score, documented), and
  ``modularity_backbone`` (Louvain visiting order, even with a fixed seed)
  still depend on input order.
- **done** (`#59 <https://github.com/brianckeegan/nx-backbone/issues/59>`_): Decide, for each convention difference from
  R ``backbone`` and ``netbone`` that the reference tests document, whether
  to keep it, match the reference, or add an option. The
  `decision note
  <https://github.com/brianckeegan/nx-backbone/blob/main/docs/design/reference-conventions.md>`__
  measures each difference on the reference datasets and records the
  decisions: every difference is kept and documented, except the sign of an
  exact tie between the two tails, which now matches R (``-1``), so every
  signed weighted backbone equals R's on the fixtures. R-compatible options
  are available without changing any default:
  ``backbone_from_projection(missing_as_zero=False)`` and
  ``lspar(convention="r")``.
- **done** (`#105 <https://github.com/brianckeegan/nx-backbone/issues/105>`_): ``noise_corrected_filter``'s p-values were
  far too small on low-count graphs (pure-noise edges at p ≈ 1e-66),
  because the paper's ``delta`` rule is not a calibrated test. ``nc_pvalue``
  is now the exact binomial tail of the method's null model (the paper's
  footnote 2), checked by simulation; the ``delta`` rule's p-value is
  ``pvalue_method="delta"``. Les Misérables: 195 -> 126 edges.
- **done** (`#108 <https://github.com/brianckeegan/nx-backbone/issues/108>`_): ``sdsm(pvalue_method="auto")`` computes
  exact Poisson-binomial tails whenever that is affordable, instead of the
  refined normal approximation above 200 artifacts, whose far upper tail
  let pure-noise pairs pass a BH correction on sparse data. Truncated
  convolutions make the exact tails 8-60x cheaper; over budget, the pairs
  with the smallest expected co-occurrence keep exact tails and a warning
  names the rest. ``pvalue_method="rna"`` still matches R ``backbone``.

Validation
~~~~~~~~~~

- **done** (`#14 <https://github.com/brianckeegan/nx-backbone/issues/14>`_): Cross-implementation reference tests. P-values and backbones
  on Les Misérables, Davis Southern Women, and karate are pinned against R
  ``backbone`` 3.0.4 and ``netbone`` 0.2.3 in JSON fixtures, so the test suite
  needs neither R nor netbone.
- **done** (`#15 <https://github.com/brianckeegan/nx-backbone/issues/15>`_): An optional "Interop" CI workflow that installs xgi, HyperNetX,
  HypergraphX, and HAT (the ``[interop]`` extra) and runs the adapter and HIF
  round-trip tests against the real libraries on pull requests and weekly.
  Supported versions are listed in :doc:`install`.
- **done** (`#17 <https://github.com/brianckeegan/nx-backbone/issues/17>`_): Turn on numpydoc validation (``numpydoc_validation_checks``)
  in the docs build so missing Parameters, Returns, or Examples sections fail
  CI.

Documentation, tutorials, and figures
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Longer, narrative documentation with figures, tracked in
`#96 <https://github.com/brianckeegan/nx-backbone/issues/96>`_. Each tutorial is executed when the docs are built, so its
numbers and figures cannot drift from the code, and uses one colorblind-safe
figure style.

- **done** (`#88 <https://github.com/brianckeegan/nx-backbone/issues/88>`_): Regenerate and redesign the per-method gallery
  on the API pages, whose images dated from 0.2.0 and showed pre-fix results,
  and generate it at build time so it cannot go stale. Every figure uses the
  shared figure style (``docs/_figures/style.py``) that the examples and
  tutorials also use.
- **done** (`#89 <https://github.com/brianckeegan/nx-backbone/issues/89>`_): Narrative tutorial: from a hairball to a
  backbone, end to end (why a backbone, scoring vs filtering, choosing alpha
  and corrections, comparing, validating, reporting), the "Start here" entry
  point of the tutorials.
- **done** (`#90 <https://github.com/brianckeegan/nx-backbone/issues/90>`_): Narrative tutorial: the statistical null models
  side by side, including generalized nulls and signed backbones.
- **done** (`#91 <https://github.com/brianckeegan/nx-backbone/issues/91>`_): Narrative tutorial: structural and proximity
  backbones, and when topology-based guarantees beat significance tests.
- **done** (`#92 <https://github.com/brianckeegan/nx-backbone/issues/92>`_): Narrative tutorial: bipartite projections and
  their backbones.
- **done** (`#93 <https://github.com/brianckeegan/nx-backbone/issues/93>`_): Narrative tutorial: hypergraph backbones
  (groups versus pairs, the MDL and local MDL backbones, SVH and SVC, the
  structural helpers, and HIF interchange), executed with six figures.
- **done** (`#94 <https://github.com/brianckeegan/nx-backbone/issues/94>`_): Narrative tutorial: temporal backbones, from
  snapshots to smoothing.
- **done** (`#95 <https://github.com/brianckeegan/nx-backbone/issues/95>`_): Narrative guides: coming from R ``backbone`` or
  ``netbone``, and scaling up to large networks.

Release engineering
~~~~~~~~~~~~~~~~~~~

- **done** (`#16 <https://github.com/brianckeegan/nx-backbone/issues/16>`_): Release ``v0.3.0``, the first
  release with this sprint's correctness fixes, new methods, and changes in
  results, and the first as ``nx-backbone`` (#119). Released 2026-11-02 to
  PyPI from the tag-checked workflow (``v0.2.0`` never reached PyPI: its tag
  still had a static ``version = "0.1.0"``). The anaconda.org package is
  still to come: the conda build failed before building (``conda-verify``
  has no Python 3.12 build).
- **done** (`#18 <https://github.com/brianckeegan/nx-backbone/issues/18>`_): Add ``py.typed`` and type annotations for the public API,
  checked by a non-strict mypy CI job.

Temporal backbones
~~~~~~~~~~~~~~~~~~

- **done** (`#67 <https://github.com/brianckeegan/nx-backbone/issues/67>`_): Foundation: the three input forms, binning
  with ``freq=``, the node-presence rule (an absent edge is zero only when both
  endpoints are present), and the scored-static-graph output: ``temporal_form``,
  lossless conversions between the forms, ``flatten_temporal``, the shared
  presence and eligibility masks, and the API-contract ``kind="temporal"``.
- **done** (`#68 <https://github.com/brianckeegan/nx-backbone/issues/68>`_): ``observation_fraction`` and ``persistence``
  (runs of consecutive observed steps).
- **done** (`#69 <https://github.com/brianckeegan/nx-backbone/issues/69>`_): ``backbone_stability`` (how often any static
  scorer keeps an edge across steps) and ``weight_trend``.
- **done** (`#72 <https://github.com/brianckeegan/nx-backbone/issues/72>`_): ``kalman_backbone``: Kalman smoothing of
  per-step edge significance, tested against an exact null, with an
  edge-level test across steps and ``kalman_snapshots`` for per-step graphs.
- **done** (`#73 <https://github.com/brianckeegan/nx-backbone/issues/73>`_): ``edge_persistence_hmm``: a two-state hidden
  Markov model for persistent edge activity, observing presence, per-step
  keep flags, or p-values.

Planned features
----------------

API and ecosystem compatibility
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

- **done** (`#19 <https://github.com/brianckeegan/nx-backbone/issues/19>`_): NetworkX backend dispatching (``@nx._dispatchable``) so
  backends such as ``nx-cugraph`` and ``nx-parallel`` can accelerate the
  shortest-path-heavy methods (salience, metric backbone, GLAB). The
  graph-in, graph-out functions dispatch as ``backbone_*``, the tests pass
  under ``NETWORKX_TEST_BACKEND=nx_loopback``, and :doc:`user_guide/backends`
  records nx-parallel timings.
- **done** (`#20 <https://github.com/brianckeegan/nx-backbone/issues/20>`_): Accept SciPy sparse arrays and pandas edge lists as input:
  bipartite functions take incidence matrices, and ``backbone``,
  ``backbone_from_weighted`` and ``backbone_from_unweighted`` take adjacency
  matrices and edge lists via :func:`~nx_backbone.to_graph`, matching
  how NetworkX interoperates with the NumPy/SciPy/pandas stack.
- **done** (`#30 <https://github.com/brianckeegan/nx-backbone/issues/30>`_): Make the bipartite and projection code fully sparse
  (no dense agent-by-artifact matrices). The per-pair loops are already
  vectorized.
- **done** (`#21 <https://github.com/brianckeegan/nx-backbone/issues/21>`_): A sparse or blockwise ECM solver for graphs with more than
  about 2,000 nodes. The fit now runs over degree-strength classes with
  chunked pair sums and Newton or Newton-CG steps.
- **done** (`#22 <https://github.com/brianckeegan/nx-backbone/issues/22>`_): An ``asv`` benchmark suite, so performance regressions show up in
  review.

Methods
~~~~~~~

- **done** (`#23 <https://github.com/brianckeegan/nx-backbone/issues/23>`_): ``describe_backbone`` (Backbone 3.0's ``narrative``): methods
  text and citations for a chosen backbone and its parameters.
- **done** (`#32 <https://github.com/brianckeegan/nx-backbone/issues/32>`_): ``sparsify(umst=True)`` should add the union of
  all minimum spanning trees (Hamann et al., 2016), not a single spanning
  forest.
- **done** (`#24 <https://github.com/brianckeegan/nx-backbone/issues/24>`_): The local (per-node-neighborhood) MDL hypergraph backbone
  (Kirkley et al., 2026, Appendix E): ``local_mdl_hypergraph_backbone``.
- **done** (`#25 <https://github.com/brianckeegan/nx-backbone/issues/25>`_): Signed variants of ``ecm_filter`` and the noise-corrected
  filter, for parity with the other scorers' ``signed=True``.
- **done** (`#26 <https://github.com/brianckeegan/nx-backbone/issues/26>`_): A ``missing_as_zero`` toggle for weighted inputs (Backbone 3.0),
  for testing absent dyads.
- **done** (`#29 <https://github.com/brianckeegan/nx-backbone/issues/29>`_): Survey the methods in the Yassin et al. (2025)
  statistical and structural comparisons. With #42-#44 the package covers
  all 15 methods; see the `coverage table
  <https://github.com/brianckeegan/nx-backbone/blob/main/docs/design/yassin-2025-coverage.md>`__.
- **done** (`#42 <https://github.com/brianckeegan/nx-backbone/issues/42>`_): The Pólya urn filter (Marcaccioli & Livan, 2019),
  missing per the #29 survey, as :func:`~nx_backbone.polya_filter`.
  Its null model is unlike any method here, and Yassin et al. (2025) found
  it best preserves the weight distribution.
- **done** (`#43 <https://github.com/brianckeegan/nx-backbone/issues/43>`_): The GloSS filter (Radicchi et al., 2011), missing per the #29
  survey: :func:`~nx_backbone.gloss_filter`, a global null with
  weights drawn from the observed weight distribution over the fixed
  topology.
- **done** (`#44 <https://github.com/brianckeegan/nx-backbone/issues/44>`_): The connectivity stage of Slater's (2009) doubly stochastic
  backbone (add edges by ``ds_weight`` until the backbone is connected), the
  variant Yassin et al. (2025) evaluate. ``doubly_stochastic_filter`` now
  flags it as ``ds_keep``.
- **done** (`#54 <https://github.com/brianckeegan/nx-backbone/pull/54>`_): ``doubly_stochastic_filter(smoothing=...)`` adds
  a pseudocount so Sinkhorn-Knopp converges on sparse graphs, and
  ``ds_weight`` no longer depends on node insertion order when it does not
  converge.
- **done** (`#55 <https://github.com/brianckeegan/nx-backbone/issues/55>`_): Relax the distributional assumptions of the
  statistical nulls: a ``transform_weights`` preprocessing helper with an
  invariance table, a generalized ``disparity_filter(a=...)`` share null with
  a calibration test harness, and an explicit count ``unit=`` for MLF, ECM,
  and the noise-corrected filter.  Not scheduled: a continuous-weight ECM,
  an overdispersed MLF, and user-supplied weight distributions for GloSS.
- **idea** (`#75 <https://github.com/brianckeegan/nx-backbone/issues/75>`_): ``poisson_lift_filter``: a Gamma-Poisson
  state-space filter for count weights. It ranks bursts better than anything
  in the library, but its p-values fail when a node's heavy tie stops (false
  bursts at 3 to 12 times the nominal rate) or counts are overdispersed. It
  waits for an exposure that avoids this.

Documentation
~~~~~~~~~~~~~

- **done** (`#27 <https://github.com/brianckeegan/nx-backbone/issues/27>`_): A "validating a backbone" tutorial showing the
  ``compare_backbones``, ``consensus_backbone``, and ``mtc`` workflow end to
  end.
- **done** (`#28 <https://github.com/brianckeegan/nx-backbone/issues/28>`_): Turn the Les Misérables benchmark table into an executed
  Sphinx-Gallery example, so its edge counts cannot go stale.
- **done** (`#56 <https://github.com/brianckeegan/nx-backbone/pull/56>`_): Generate the "Roadmap at a glance" figures and
  table on this page from the roadmap itself on every docs build.
- **done** (`#126 <https://github.com/brianckeegan/nx-backbone/issues/126>`_): Documentation revision, round 2
  (tracking): figures for the pages that still have none and narrative
  tutorials for the topics 0.3.0 did not cover, built the same way as the
  0.3.0 tutorials (executed at build time, shared figure style, light and
  dark variants). The shared figure infrastructure is in place: one figure
  helper for the executed tutorials, the ``page-figure`` directive for reST
  pages, and a figure-coverage test.
- **done** (`#121 <https://github.com/brianckeegan/nx-backbone/issues/121>`_): Figures for every how-to tutorial. None of
  the eleven pages under "Tutorials" has a figure yet; each gets one or two
  executed figures and a link to its narrative tutorial.
- **done** (`#122 <https://github.com/brianckeegan/nx-backbone/issues/122>`_): Figures for the user guide: the
  score-then-filter workflow, a method decision diagram, weight transforms,
  the three temporal input forms, evaluation measures, directed tests, the
  cost classes, and the nx-parallel timings.
- **done** (`#123 <https://github.com/brianckeegan/nx-backbone/issues/123>`_): Narrative tutorial: comparing, validating,
  and reporting backbones (robustness to alpha, correction and input order;
  consensus; the Les Misérables benchmark explained; methods-section text).
- **done** (`#124 <https://github.com/brianckeegan/nx-backbone/issues/124>`_): Narrative tutorial: directed and signed
  networks (out- and in-tests, signed tails and ties, signed projections, R
  conventions).
- **done** (`#125 <https://github.com/brianckeegan/nx-backbone/issues/125>`_): Narrative tutorial: what your weights mean
  (counts, strengths or distances; transforms; ``unit=``; generalized nulls;
  checking calibration on structureless data).
