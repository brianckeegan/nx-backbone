Changelog
=========

This page lists what changed in each version, and what is planned. It follows `Keep a Changelog
<https://keepachangelog.com/en/1.1.0/>`_: the newest version comes first, and the entries are
sorted into *Added*, *Changed*, *Deprecated*, *Removed*, *Fixed* and *Security*. Version numbers
follow `Semantic Versioning <https://semver.org/spec/v2.0.0.html>`_, as :ref:`compatibility`
explains. If you update the package, read the entries under *Changes that can affect existing
code* first; each says what to do.

.. _roadmap:

Planned
-------

What is likely to come next. The `open issues
<https://github.com/brianckeegan/nx-backbone/issues>`_ are the complete list, and
contributions are welcome. Please comment on an issue before you start one of the larger items.

For version 1.2:

- **Edges that became stronger** (`#490 <https://github.com/brianckeegan/nx-backbone/issues/490>`_):
  :func:`~nx_backbone.increase_filter` compares every edge with its own past. It is done, see
  *Unreleased* below.

Without a version yet:

- **A faster exact test** (`#448 <https://github.com/brianckeegan/nx-backbone/issues/448>`_), for
  :func:`~nx_backbone.statistically_validated_hypergraph` on large data.
- **Extreme settings** (`#449 <https://github.com/brianckeegan/nx-backbone/issues/449>`_): :func:`~nx_backbone.mdl_hypergraph_backbone` with
  weights at ``gamma=1`` and at very small ``gamma``.

One idea waits for a solution: ``poisson_lift_filter`` (`#75 <https://github.com/brianckeegan/nx-backbone/issues/75>`_), a filter for counts
over time that come in bursts, such as messages. It ranks bursts better than the methods it was compared
with, but its p-values fail when a node's heavy edge stops, or when counts vary more than a Poisson
distribution allows. ``increase_filter`` solves the first problem, not the second.

Tried and dropped
~~~~~~~~~~~~~~~~~

These ideas did not pass the tests. The issues have the measurements.

- A null model for continuous weights (`#177 <https://github.com/brianckeegan/nx-backbone/issues/177>`_). On sparse networks it either kept noise
  or found nothing; ``disparity_filter`` did better.
- A backbone of the most persistent holes, the *homological scaffold* (`#182 <https://github.com/brianckeegan/nx-backbone/issues/182>`_). Its scores
  depend on the software that computes them, and the stable version is slow.
  ``edge_collapse_backbone`` keeps the holes instead.
- *b*-matching, which gives every node the same number of edges (`#210 <https://github.com/brianckeegan/nx-backbone/issues/210>`_). On real contact
  networks it found no more true ties than mutual strongest ties at 5 edges per node,
  and it has no good rule for tied weights.
- A cutoff from decoy edges (`#204 <https://github.com/brianckeegan/nx-backbone/issues/204>`_). It missed its target of 10% false edges in at least
  half of the simulated settings, and few real networks come close to the null that
  it needs.
- Weighted trusses (`#212 <https://github.com/brianckeegan/nx-backbone/issues/212>`_). They ranked edges no better than ``jaccard_backbone``, and
  for dense cores NetworkX's ``k_truss`` did better.
- Wavelet shrinkage of edge weights over time (`#74 <https://github.com/brianckeegan/nx-backbone/issues/74>`_). In six conditions it gained at
  most 0.01 in average precision over ``kalman_backbone`` and ``edge_persistence_hmm``, and
  lost up to 0.25.

Unreleased
----------

`Every commit since 1.1.0 <https://github.com/brianckeegan/nx-backbone/compare/v1.1.0...main>`__

Added
~~~~~

- :func:`~nx_backbone.increase_filter` tests which edges became stronger than in the steps before. If a
  node becomes more popular, all its edges grow, so the test allows every node its own growth and
  finds the edges that grew more. It needs counts of independent things, such as shared members,
  and warns if the counts come in bursts (#490).

.. _version-1-1-0-2026-12-30:

1.1.0 - 2026-12-30
------------------

`Every commit since 1.0.0 <https://github.com/brianckeegan/nx-backbone/compare/v1.0.0...v1.1.0>`__

This version adds *coarsening*, which makes a network smaller by merging nodes instead of
dropping edges, and methods for networks with two kinds of nodes that need no projection. No
function or argument was removed or renamed. Most results stay the same; the entries under
*Changes that can affect existing code* say where they do not.

Added
~~~~~

- :func:`~nx_backbone.coarsen_graph` makes a smaller network by merging groups of nodes: a node
  attribute, communities, or any other grouping. The weight between two groups is the sum of the
  weights between their nodes. :func:`~nx_backbone.uncoarsen` gives results for the groups back
  to the original nodes (#462).
- :func:`~nx_backbone.coarsening_quality` measures what a coarse network has lost: weight inside
  groups, how well the groups predict single weights, and the change of the smallest eigenvalues
  (#464).
- :func:`~nx_backbone.matching_coarsening` makes a network smaller by merging neighbors, pair by
  pair, until it has the number of nodes that you ask for. Three scores decide which neighbors
  come first, and a limit on the size of groups keeps one of them from absorbing the rest (#463).
- :func:`~nx_backbone.spectral_coarsening` merges neighbors so that the smallest eigenvalues of the
  Laplacian, and with them slow processes such as diffusion, change least (#467).
- :func:`~nx_backbone.reconstruction_coarsening` merges nodes with similar edges until a given
  number of nodes is left. It finds roles, such as suppliers and customers, whose nodes need no
  edges to each other (#468).
- :func:`~nx_backbone.kron_reduction` keeps the nodes that you choose and removes the rest. The
  paths through removed nodes become edges, so that the effective resistance between the chosen
  nodes stays the same (#465).
- :func:`~nx_backbone.bipartite_coarsening` makes a network with two kinds of nodes smaller, such
  as people and events. It merges nodes of the same kind with similar neighbors, and needs no
  projection (#466).
- :func:`~nx_backbone.structural_equivalence` finds nodes with the same edges to the same other
  nodes. Merging them loses nothing. With ``n_groups=``, it also puts nodes with similar edges
  together, by k-means or by correlations or distances (#471).
- :func:`~nx_backbone.automorphic_equivalence` finds nodes with the same position in the pattern of
  a network, such as managers with equally many workers. It checks every class, and warns if it
  cannot finish. With ``n_groups=``, it puts nodes with similar positions together by
  quasi-stable coloring (#472).
- :func:`~nx_backbone.regular_equivalence` finds nodes with the same role: edges to the same kinds
  of nodes, whatever their number. It suits directed networks. With ``n_groups=``, it puts nodes
  with similar roles together by the REGE algorithm, or by a faster rule for large networks
  (#473).
- A guide and a tutorial about merging nodes, and a flow chart that leads to a method. The guide has
  recipes for communities from NetworkX, igraph, Infomap and graph-tool. The tutorial merges the
  airports of each city and finds connections that a backbone of the airports misses. Drawings show
  the rules, and a comparison on seven networks shows which method keeps what (#470).
- A tutorial on merging nodes *and* taking a backbone,
  :doc:`auto_examples/coarsening/plot_merge_and_backbone`: which step comes first, when a
  p-value is wrong after merging, and how to draw the result (#489).
- :func:`~nx_backbone.spectral_sparsifier` chooses a few edges and gives them new weights, so that
  every cut stays within a known factor. It needs far fewer edges than the random draws of
  :func:`~nx_backbone.effective_resistance_sparsifier`, but is slow: 42 seconds for 500 nodes
  (#469).
- :func:`~nx_backbone.transitivity_filter` (Ramirez et al., 2026), a backbone of a two-mode
  network that is not a projection. It keeps the nodes of one kind whose neighbors have more
  in common than chance explains, together with their edges (#355).
- ``statistic="closure"`` in :func:`~nx_backbone.transitivity_filter`: keep the nodes whose
  partners also meet each other elsewhere (Opsahl, 2013), instead of those who meet the same
  partners repeatedly (#355).
- :func:`~nx_backbone.hierarchical_backbone` (Jo et al., 2020), which finds a hierarchy among
  the nodes of one kind in a two-mode network: directed edges from general to specific nodes
  (#355).
- ``sides=`` in :func:`~nx_backbone.marginal_likelihood_filter`,
  :func:`~nx_backbone.noise_corrected_filter`, :func:`~nx_backbone.ecm_filter` and
  :func:`~nx_backbone.covariate_filter`, for undirected graphs with two kinds of
  nodes: the null joins only nodes of different kinds.
  :ref:`two-mode-without-projection` explains how to keep both kinds of nodes (#355, #360).
- ``only=`` in :func:`~nx_backbone.strongest_n_ties`, :func:`~nx_backbone.disparity_filter` and
  :func:`~nx_backbone.node_degree_filter`: in a network with two kinds of nodes, the rule then
  applies to one kind, as in "the three main editors of each article" (#360).
- ``sides=`` in :func:`~nx_backbone.modularity_backbone`, for undirected graphs with two kinds
  of nodes: the modularity of Barber (2007), which expects edges only between the kinds
  (#360).
- ``sides=`` in :func:`~nx_backbone.jaccard_backbone`, the other eight scores that count
  shared neighbors, and :func:`~nx_backbone.lspar`: in a network with two kinds of nodes, each
  end of an edge is compared with the other neighbors of the other end (Zhang et al., 2008).
  :ref:`two-mode-neighbor-scores` has an example (#355).
- ``weight=`` in :func:`~nx_backbone.dice_backbone` and :func:`~nx_backbone.cosine_backbone`:
  compare the weights to the neighbors, not only the neighbors (after Opsahl & Panzarasa,
  2009). It helps if the weights are larger inside groups, and hurts if they are not (#372).
- ``weight=`` in :func:`~nx_backbone.sparsify`: rank each node's edges by their weight, or by the
  score of any other function, instead of one of the five built-in scores (#386).
- ``weight_exponent=`` in :func:`~nx_backbone.s_core_backbone`: cores in which the number of edges
  counts as well as their weight (Opsahl et al., 2010), so that one very heavy edge does not
  make a core of its own (#371).
- A fifteenth example network, ``karate_club``: the 34 members of Zachary's (1977) karate club,
  with the weights of NetworkX. It is small enough to compare methods with and without weights.
- A fourteenth example network, ``southern_women``: the 18 women and 14 social events of Davis
  et al. (1941), as in NetworkX. The :doc:`benchmarks <user_guide/network_benchmark>` and
  :doc:`drawings <user_guide/network_drawings>` include it.
- ``references.bib`` in the repository has every paper behind the package, checked against
  OpenAlex, Semantic Scholar and Crossref. It replaces the list in the README, which now says how
  to cite the package. :func:`~nx_backbone.describe_backbone` gives 22 more DOIs, and the year
  of Neal & Neal (2024) is corrected; it was 2023 (#370).
- :func:`~nx_backbone.describe_backbone` cites the package with the year 2026, as the README
  does, instead of "n.d."

Changed
~~~~~~~

**Changes that can affect existing code**

- :func:`~nx_backbone.marginal_likelihood_filter`,
  :func:`~nx_backbone.noise_corrected_filter`, :func:`~nx_backbone.hypergeometric_filter`,
  :func:`~nx_backbone.ecm_filter` and :func:`~nx_backbone.covariate_filter` warn if an
  undirected graph has two kinds of nodes, marked with the attribute ``"bipartite"``, and
  edges only between them (#355, #360). Their null models also join nodes of the same kind, so
  nearly every p-value is too small. Most of the edges that the first three keep can be false.
  Results do not change. *What to do:* pass ``sides="bipartite"``, or ``groups="bipartite"``
  to the hypergeometric filter.
- :func:`~nx_backbone.jaccard_backbone` and the other eight scores that count shared neighbors,
  :func:`~nx_backbone.lspar`, and :func:`~nx_backbone.sparsify` with ``escore="jaccard"`` or
  ``"triangles"`` warn for the same graphs, because every edge then gets the same score (#360).
  Results do not change. *What to do:* pass ``sides="bipartite"``, or score a projection onto
  one kind of node. For :func:`~nx_backbone.sparsify`, use ``escore="quadrangles"``.
- :func:`~nx_backbone.high_salience_skeleton`, :func:`~nx_backbone.metric_backbone` and
  :func:`~nx_backbone.ultrametric_backbone` compute lengths in double precision even if the
  weights are stored as ``numpy.float32`` or ``float16`` (#388). Rounding broke ties between
  equally short paths, so whole numbers stored that way could get another salience than the
  same numbers as ``float``. *What to do:* nothing, unless you need the earlier scores of such
  weights; other weights give the same results as before.
- :func:`~nx_backbone.polya_filter` gives other p-values for weights that are not whole
  numbers, and with ``approximate=True``, unless ``a=1`` (#398). For ``a`` below 1 it kept
  some of the lightest edges. On *Les Misérables* with ``a=0.34`` and ``approximate=True`` it
  now keeps 25 edges instead of 32; the exact test for the same counts times 100 also keeps
  25. *What to do:* run such an analysis again.
- :func:`~nx_backbone.edge_betweenness_filter` treats paths as equally short if their lengths
  differ only by rounding, and is right for weights that are more than 16 orders of magnitude
  apart (#392). *What to do:* expect small changes of the scores. Of nine example
  networks compared, ``cs_faculty_hiring`` and ``karate_club`` keep other edges, a few each.
- Self-loops are left out of the calculation, and never kept, in ten more methods (#417):
  :func:`~nx_backbone.disparity_filter`, :func:`~nx_backbone.lans_filter`,
  :func:`~nx_backbone.polya_filter`, :func:`~nx_backbone.mdl_backbone`,
  :func:`~nx_backbone.global_threshold_filter`, :func:`~nx_backbone.global_sparsification`,
  :func:`~nx_backbone.edge_betweenness_filter`, :func:`~nx_backbone.node_degree_filter`,
  :func:`~nx_backbone.doubly_stochastic_filter` and :func:`~nx_backbone.modularity_backbone`.
  Three filters still count them, because a node can have an edge to itself in their null
  models: :func:`~nx_backbone.noise_corrected_filter`,
  :func:`~nx_backbone.marginal_likelihood_filter` and
  :func:`~nx_backbone.hypergeometric_filter`. *What to do:* nothing for a network without
  self-loops; otherwise expect other scores.
- For times with a time zone, a step of whole days goes from midnight to midnight, and other
  steps and durations count the time that really passed, also when the clocks change (#403).
  Two times that the clock repeats in autumn give an error. *What to do:* nothing for times
  without a time zone or in UTC; convert the times to UTC if you get the error.
- :func:`~nx_backbone.backbone_from_projection` with ``missing_as_zero=False`` and
  ``alpha=None`` returns only pairs that share an artifact, as documented (#418). *What to
  do:* nothing, unless you need the other pairs; then use ``missing_as_zero=True``, the
  default.
- Projections of a matrix without labels keep the order of its rows (#421). Before, row 10
  came before row 2. *What to do:* if your code put the nodes back in order, remove that step.
- :func:`~nx_backbone.adaptive_flow_backbone` lowers its border if the backbone would
  otherwise fall apart (#395). With equal weights, complete networks of more than about 1,400
  nodes lost every edge. *What to do:* nothing, unless the backbone was in pieces; then expect
  more edges.
- :func:`~nx_backbone.glab_filter` no longer counts paths as tied that only look alike because
  both cross a very light edge (#440). Scores change if the weights span about six orders of
  magnitude or more. None of nine example networks changes. *What to do:* run the analysis of such
  a network again.
- With ``missing_as_zero=True``, :func:`~nx_backbone.hypergeometric_filter` leaves out pairs of
  groups without any weight between them, such as two nodes of the same kind, and
  :func:`~nx_backbone.disparity_filter` with ``only=`` adds the pairs whose other node has no
  edges (#443). The number of pairs matters for ``mtc=``. *What to do:* nothing, but a corrected
  backbone can keep a few more edges.
- Input that gave wrong numbers before now gives an error: a missing or ``NaN`` weight in
  :func:`~nx_backbone.local_path_index` (#393); ``NaN`` as a cutoff in
  :func:`~nx_backbone.threshold_filter`, :func:`~nx_backbone.global_threshold_filter`,
  :func:`~nx_backbone.sparsify` and :func:`~nx_backbone.glab_filter` (#400); a directed graph
  compared with an undirected one in :func:`~nx_backbone.edge_fraction`,
  :func:`~nx_backbone.weight_fraction`, :func:`~nx_backbone.graph_difference`,
  :func:`~nx_backbone.compare_graphs` and :func:`~nx_backbone.describe_backbone` (#409);
  directed and temporal hypergraphs in :func:`~nx_backbone.from_xgi` and
  :func:`~nx_backbone.from_hypergraphx` (#406); ``NaN`` as a node name in
  :func:`~nx_backbone.write_hif` (#408); ``NaN`` in a directed matrix in
  :func:`~nx_backbone.to_graph` (#411); and two measures with the same name in
  :func:`~nx_backbone.compare_backbones` (#445).
- New warnings, without a change of results: if the side to project is guessed, because there
  is neither ``agent_nodes`` nor the node attribute ``"bipartite"`` (#422); if nodes without
  edges are not among the agents (#413); if times are stored as text and their order as text
  is wrong, as for ``"9"`` and ``"10"`` (#423); if
  :func:`~nx_backbone.transitivity_filter` had too few trials for any p-value to pass a
  correction (#419); if the global mode that :func:`~nx_backbone.correlation_filter` removes
  rests on fewer than 60% of the variables, and so may be a group (#441); if
  :func:`~nx_backbone.spans_from_events` replaces attributes called ``start`` or ``end``
  (#442); and if :func:`~nx_backbone.to_graph` ignores ``nodelist=`` for a list of edges (#445).

**Documentation**

- This page includes the roadmap, and sorts the changes as `Keep a Changelog
  <https://keepachangelog.com/en/1.1.0/>`_ recommends. The old address of the roadmap
  leads here.
- The lines that spell the name in the logo are wider and have more contrast.
- The user guide, the tutorials, the concepts page and the entry pages are written for advanced
  undergraduates and master's students. They start from a concrete case, work the central
  numbers out by hand, and explain terms where they first appear (#430 to #438).
- Code in the documentation that prints something is followed by what it prints, and a test
  compares the two (#439).
- The top bar shows all six parts of the documentation, and no longer hides the tutorials
  and the API reference under *More*. :doc:`concepts` includes the glossary, and
  :doc:`development` has the versions, contributing and roadmap pages in one. Links to the
  old pages still work (#347).
- The pages with drawings and benchmarks say which nodes a projected network shows:
  senators, not committees, and Wikipedia articles, not editors. :ref:`dataset-sides` has
  the list, and :func:`~nx_backbone.dataset_info` a new entry, ``"sides"`` (#354).
- Names of functions and example networks in the figures are links (#353).
- Three small drawings show the rule behind a method: what it looks at, what it compares
  that with, and what stays. There are 17 sets of them, on the API pages and in the
  tutorials. Every other method says its rule in a sentence, with a link to the drawings of a
  related one. :doc:`user_guide/choosing_method` compares five methods on one network (#352).
- :doc:`tutorials/bipartite_backbone` and the flow charts also cover backbones that keep both
  kinds of nodes, and hierarchies (#355). The advice to use a projection if the edges have no
  weights was too strict.
- :ref:`workflow-required-edges` shows how to check that edges you cannot do without are in
  a backbone, and how to add them (#348).
- New tutorial, :doc:`auto_examples/start_here/plot_backbone_lifecycle`: flow charts from
  data to a report, whose boxes link to the functions, and one network that follows them
  (#346).
- The README, the :doc:`quickstart` and :doc:`user_guide/workflow` start with the flow charts,
  from your data to a method and from its scores to a report.
- Corrections of wrong links, numbers and names, and new text on directed networks for
  :func:`~nx_backbone.adamic_adar_index` and :func:`~nx_backbone.resource_allocation_index`,
  and on time zones and durations in :doc:`user_guide/temporal` (#426). The pages of
  :func:`~nx_backbone.sparsify`, :func:`~nx_backbone.edge_persistence_hmm` and
  :func:`~nx_backbone.spanner_backbone` say more about edge order, uneven times and size (#446).

Fixed
~~~~~

**Wrong results**

- The edges of the example network ``c_elegans`` lead from the cell that sends a signal to the
  cell that receives it (#488). They were the other way round in versions 0.6.0 and 1.0.0, as in
  the file that they come from, so muscles sent signals to neurons. *What to do:* if you used
  the direction, run the analysis again, or turn the edges around with ``G.reverse()``.
- :func:`~nx_backbone.fraction_filter` with ``ascending=False`` kept the wrong edges for
  scores stored as text, and failed for unsigned integers such as ``numpy.uint8`` (#399).
- :func:`~nx_backbone.multigraph_to_weighted` with ``aggregate="max"`` or ``"min"`` compared
  weights stored as text letter by letter (#401). If some weights of a temporal network were
  text, the scores counted every weight as 1; now only the text does (#412).
- With ``weight="edge_count"``, :func:`~nx_backbone.flatten_temporal` and the scores for
  temporal networks gave a wrong ``n_obs`` and lost the weight (#402).
- :func:`~nx_backbone.h_backbone` dropped edges whose weight was below the h-strength only by
  rounding (#396).
- :func:`~nx_backbone.describe_backbone` made wrong statements about
  :func:`~nx_backbone.hyper_projection`, :func:`~nx_backbone.weight_trend` and
  :func:`~nx_backbone.kalman_backbone` (#420). For a function with an option called
  ``method``, pass a ``functools.partial`` (#416).

**Crashes and errors**

- :func:`~nx_backbone.polya_filter` needs little memory for very large weights (#405), and
  :func:`~nx_backbone.local_mdl_hypergraph_backbone` optimizes each neighborhood once: 0.26
  instead of 4.9 seconds in one example (#407).
- Weights near the limits of floating-point numbers give an error that says what to do (#415).
- :func:`~nx_backbone.ricci_curvature_backbone` accepts weights stored as text (#394),
  :func:`~nx_backbone.convert_temporal` accepts ``time=None`` and ``start=None`` (#404), and
  :func:`~nx_backbone.spans_from_snapshots` accepts steps such as 0.1 (#403).
- :func:`~nx_backbone.write_hif` leaves no half-written file after an error (#408).
- There is no false warning about counts for amounts such as 1234567.89 with ``unit=0.01``
  (#410).
- The errors for a wrong ``method`` or option of the ``backbone_from_*`` functions name the
  function that you called (#414).
- :func:`~nx_backbone.save_graph_comparison` works for axes in a subfigure, and
  :func:`~nx_backbone.transform_weights` accepts ``Decimal`` weights.
  :func:`~nx_backbone.covariate_filter` sets its graph attributes for a network without edges
  too, and :func:`~nx_backbone.fastball` says that it needs a dense array (#445).
- Clear messages for spans without an end and ``freq=``, and for the options ``n_init`` and
  ``params={"a": ...}`` of :func:`~nx_backbone.edge_persistence_hmm` (#444).

.. _version-1-0-0-2026-12-28:

1.0.0 - 2026-12-28
------------------

`Every commit since 0.6.0 <https://github.com/brianckeegan/nx-backbone/compare/v0.6.0...v1.0.0>`__

From this version on, function names and arguments stay until 2.0; :ref:`compatibility` says
what can still change. No function or argument was removed or renamed since 0.6.0.

The other changes are corrections from a review of the whole package, and documentation. For
ordinary weights and options, most results stay the same; the first six entries under
*Changed* say where they do not.

Added
~~~~~

- :func:`~nx_backbone.to_graph`, the ``backbone_from_*`` functions for weighted and
  unweighted networks, and :func:`~nx_backbone.backbone` accept a list of ``(source,
  target, weight)`` tuples (#337).
- ``pvalue_method="exact"`` in :func:`~nx_backbone.statistically_validated_cores` uses the
  exact test instead of the binomial approximation (#342). It can find groups that the
  approximation misses, and is slower. The default is unchanged.

Changed
~~~~~~~

**Changes that can affect existing code**

- :func:`~nx_backbone.statistically_validated_hypergraph` now uses the exact test of
  Musciotto, Battiston & Mantegna (2021) for groups of any size, instead of a binomial
  approximation (#289). It finds groups that the approximation missed: in the example
  network ``enron_emails`` it validates 342 instead of 335 groups, and loses none. It is
  slower: 0.7 instead of 0.006 seconds for the 1,797 groups of ``drug_classes``. *What to
  do:* expect other p-values, and report the version you used.
- :func:`~nx_backbone.h_backbone` ignores self-loops, as other methods do (#290). Their
  weights counted toward the h-strength before, and they could be kept. *What to do:*
  nothing for a network without self-loops; otherwise expect another cutoff.
- :func:`~nx_backbone.bicm` keeps the order of a matrix (#291) or table (#339) without
  labels. It sorted the rows as text before, so that row 10 came before row 2. *What to
  do:* if your code put the rows of a matrix with more than 10 rows or columns back in
  order, remove that step.
- Self-loops get the score 0 in the neighborhood scores, such as
  :func:`~nx_backbone.jaccard_backbone`, and in
  :func:`~nx_backbone.preferential_attachment_score` and
  :func:`~nx_backbone.local_path_index` (#340). They had the highest scores before, because
  a node shares all its neighbors with itself, and passed every cut. *What to do:* nothing
  for a network without self-loops; otherwise expect
  :func:`~nx_backbone.fraction_filter` to keep other edges instead.
- :func:`~nx_backbone.to_graph` reads a list of tuples with two or three items as edges
  (#337). It read three such tuples of numbers as a matrix before. *What to do:* write a
  matrix as a list of lists or as an array.
- :func:`~nx_backbone.node_fraction`, :func:`~nx_backbone.edge_fraction` and
  :func:`~nx_backbone.weight_fraction` count only the nodes and edges that are in both
  networks (#292). *What to do:* nothing for a backbone of the network; if the second
  network has other nodes or edges, expect a smaller share.
- Input that was wrong before, but was accepted or ignored, now gives an error: ``NaN`` as
  a cutoff (#287); negative and ``NaN`` durations, gaps and frequencies in the temporal
  functions (#283); an attribute that would overwrite a column in
  :func:`~nx_backbone.to_event_table` (#282); a ``method`` of
  :func:`~nx_backbone.backbone` that is not text (#293); options of
  :func:`~nx_backbone.edge_persistence_hmm` that have no effect (#296); a fractional
  ``n_sim`` in :func:`~nx_backbone.kalman_backbone` (#297); a negative exponent in
  :func:`~nx_backbone.lspar` with ``convention="r"`` (#298); a negative ``n_swaps`` in
  :func:`~nx_backbone.fastball` (#301); weights that JSON cannot hold in
  :func:`~nx_backbone.write_hif` (#302); and a graph instead of hyperedges in
  :func:`~nx_backbone.describe_backbone` (#306).
- Two new warnings: ``weight=`` in :func:`~nx_backbone.backbone_from_projection` has no
  effect on the null models (#294), and :func:`~nx_backbone.fastball` reads entries other
  than 0 and 1 as 0 or 1 (#301).

**Documentation**

- Statements in seven docstrings were corrected (#308), and the complexity of each
  function is shown once (#307).
- The downloaded tutorials run. Their scripts and notebooks contained figure code that
  works only inside the repository (#343).
- The README shows the network and the backbone of its examples. Two examples are new: the
  bipartite one kept no pair, and the temporal one used data that it did not define
  (#311).
- A review by readers new to the package led to these changes:

  - **New:** :doc:`user_guide/your_data`, from a table, a matrix or correlations to a
    graph (#316); :ref:`own-network`, from a CSV file to a saved backbone (#319);
    :ref:`empty-or-full`, for a backbone that has no edges or nearly all (#323); and a
    :ref:`glossary` (#327).
  - **Start here:** all pages name the same four to read first (#329). The Quickstart shows
    what it prints (#317), :doc:`user_guide/choosing_method` starts with an ordinary
    weighted network (#321), :doc:`concepts` puts reading a p-value first (#333), and the
    README is shorter (#332).
  - **Tutorials:** the example of the disparity filter needs no helper code (#315), the
    temporal tutorial goes in steps (#318), the guide for R users starts with code (#320),
    the bipartite page starts with a result (#334), and the long tutorials start with a
    summary (#324) and no longer contain checks of the library itself (#322). Printed
    results are explained (#330).
  - **Said once:** the scores of all methods (#325), why every pair can count as a test
    (#328), and signed backbones (#335) are explained in one place, with links to it. The
    functions that score and filter in one call have an API page,
    :doc:`api/wrappers`.
  - The pages say *edge* throughout (#331), and the contributing guide has a section on
    style (:ref:`docs-style`, #314).
  - Corrected: the page on two-mode networks called :func:`~nx_backbone.fdsm` more
    conservative than :func:`~nx_backbone.sdsm`, but in its example it is the other way
    round (#334). The notes of :func:`~nx_backbone.noise_corrected_filter` now say how it
    differs from :func:`~nx_backbone.marginal_likelihood_filter` for self-loops (#326).

- The text of the pages, docstrings and design notes is plainer (#336). Statements that
  other pages or the results contradicted were corrected: a correction for multiple tests
  does not remove the excess of edges that :func:`~nx_backbone.disparity_filter` passes by
  testing both ends; that filter finds little where most nodes have few edges; and with
  bursts in the counts, ``covariate_filter(G, {})`` keeps neither the noise nor the
  planted edges.

Fixed
~~~~~

**Wrong results**

- :func:`~nx_backbone.ricci_curvature_backbone` could return impossible scores for whole
  weights in the millions (#280).
- :func:`~nx_backbone.strongest_n_ties`, :func:`~nx_backbone.global_sparsification` and
  :func:`~nx_backbone.primary_linkage_analysis` compared weights stored as text letter by
  letter, so that ``"2"`` beat ``"10"`` (#281).
- :func:`~nx_backbone.doubly_stochastic_filter` and
  :func:`~nx_backbone.triangulated_maximally_filtered_graph` were wrong for weights near
  the largest float. They and three other functions now handle very large and very small
  weights (#309).
- :func:`~nx_backbone.fraction_filter` could keep an edge whose score was a 32-bit ``NaN``
  (#288).
- With ``missing_as_zero=True``, four filters returned no pairs for a network without
  edges, and :func:`~nx_backbone.fixedfill`, :func:`~nx_backbone.fixedrow` and
  :func:`~nx_backbone.fixedcol` returned none for data without artifacts. Every pair now
  gets the p-value 1 (#299, #300).
- :func:`~nx_backbone.describe_backbone` made wrong statements about
  :func:`~nx_backbone.statistically_validated_cores`,
  :func:`~nx_backbone.kalman_backbone` and :func:`~nx_backbone.sdsm` (#306).

**Crashes and errors**

- :func:`~nx_backbone.polya_filter` failed for a small ``a`` and for very unequal weights
  (#284), :func:`~nx_backbone.gloss_filter` ran out of memory for a few very different
  whole weights (#285), and the validated hypergraphs failed for groups of about 1,000
  members (#286).
- Eight methods accept ``Decimal`` weights, which used to give a ``TypeError`` (#310).
  :func:`~nx_backbone.global_threshold_filter`,
  :func:`~nx_backbone.maximum_spanning_tree_backbone` and
  :func:`~nx_backbone.modularity_backbone` accept numbers stored as text (#341).
- The temporal scores ignore weights that they do not use, also if they are text (#304).
- :func:`~nx_backbone.backbone_from_weighted` passes on ``backend=`` (#295).
- :func:`~nx_backbone.edge_persistence_hmm` accepts NumPy integers (#296), and
  :func:`~nx_backbone.read_hif` any mapping (#302).
- Whole weights beyond the range of a float give an error that names the edge (#303).
- Building the package from source needs setuptools 77 or later (#305).

.. _version-0-6-0-2026-12-28:

0.6.0 - 2026-12-28
------------------

`Every commit since 0.5.0 <https://github.com/brianckeegan/nx-backbone/compare/v0.5.0...v0.6.0>`__

Example networks with recent data, a first one with the time of each event, and eight
methods that are at least 5 times as fast on large networks. There was no version 0.5.1.

Added
~~~~~

- The new function :func:`~nx_backbone.load_events` gives the date of each edit in
  ``wikipedia_editors``, for the temporal functions (#276). The :ref:`temporal guide
  <temporal-wikipedia>` finds the articles that share editors year after year.
- The new example network ``shakespeare_sonnets`` has the similarity of each pair of
  Shakespeare's 154 sonnets, from text embeddings (#272). It is the only one in which
  every pair of nodes is linked, and the first with more than 10,000 edges.
- ``nx_backbone.__version__`` gives the installed version (#248).

Changed
~~~~~~~

**Changes that can affect existing code**

Nine example networks changed. The methods give the same results as before, up to rounding,
except that :func:`~nx_backbone.edge_betweenness_filter` can keep other edges among tied
ones (see *Faster*).

Three networks are gone, and loading them raises a ``ValueError``:

- The new example network ``social_networks_journal`` has the authors and papers of the
  journal *Social Networks* from 1978 to 2025, from OpenAlex (#264). It is bipartite and
  replaces ``network_science``, a coauthorship network of 2006. *What to do:* if your code
  loads ``network_science``, use the new network, stay on version 0.5.0, or read the old
  one from https://networks.skewed.de/net/netscience.
- The new example network ``wikipedia_editors`` has 236 Wikipedia articles on network
  theory and the 6,391 people who edited them from 2001 to 2026 (#276). It is bipartite
  and replaces ``japanese_plants``. *What to do:* if your code loads ``japanese_plants``,
  stay on version 0.5.0, or read the old network from
  https://networks.skewed.de/net/plant_fungus_japan.
- The new example network ``sp500_boards`` has the 500 companies of the S&P 500 and their
  4,536 directors on December 31, 2025, from filings with the U.S. Securities and Exchange
  Commission (#274). It is bipartite and replaces ``high_school_contacts``, the hypergraph
  of contacts between students. *What to do:* if your code loads ``high_school_contacts``,
  stay on version 0.5.0, or build the hypergraph from
  https://doi.org/10.1371/journal.pone.0136497.s002.

These have the same names, but other data:

- The example network ``us_airports`` now has the flights of 2025, from the Bureau of
  Transportation Statistics, with 4,140 routes between the 500 busiest airports. Its nodes
  are airport codes such as ``"ATL"`` and have a name, a state and coordinates, and the
  drawings show it on a map. The network of 2002 that it replaces did not say which
  airport is which. *What to do:* if your code uses it, expect other results, and codes
  instead of numbers as nodes. To keep the old network, stay on version 0.5.0 or read it
  from https://networks.skewed.de/net/us_airports.
- The example network ``us_senators`` now has the committees and subcommittees of six
  Congresses, 2015-2026, with their names (#264, #271). The network of 1993 to 2017 that
  it replaces did not name them. *What to do:* if your code uses it, expect other senators
  and results. To keep the old network, stay on version 0.5.0 or read it from
  https://zenodo.org/records/21938419.
- The example network ``c_elegans`` is now the complete map of Cook et al. (2019), with
  446 cells and 4,841 connections, corrected in 2020 (#264). Its nodes have names and
  types, and include muscles and other organs. It replaces the map of 1986, which had 297
  neurons without names. *What to do:* if your code uses it, expect other results, and
  names instead of numbers as nodes. To keep the old network, stay on version 0.5.0 or
  read it from https://networks.skewed.de/net/celegansneural.
- The example network ``country_languages`` now comes from version 49.1 of the Unicode
  CLDR (2026) instead of version 27 (2015), with 254 places, 771 languages and 1,579 links
  (#264). Languages that used to appear as a bare code now have a name, and some places
  have new names, such as Türkiye. *What to do:* if your code uses it, expect other
  results and look up nodes by their ``code``. To keep the old network, stay on version
  0.5.0.
- The example hypergraph ``drug_classes`` now comes straight from the National Drug Code
  Directory of the FDA, as of December 25, 2026, with 1,370 classes in 1,797 groups
  (#264). The names of the classes keep their capital letters. *What to do:* if your code
  uses it, expect other results, and names such as ``"Opioid Agonist [EPC]"`` instead of
  ``"opioid agonist [epc]"``. To keep the old hypergraph, stay on version 0.5.0 or read it
  from https://zenodo.org/records/21937180.
- The example network ``power_grid`` is version 0.8 of its source (November 2026) instead
  of 0.7, with 7,017 nodes and 9,011 edges (#264). *What to do:* if your code uses it,
  expect slightly different results. To keep the old network, stay on version 0.5.0 or
  read it from https://networks.skewed.de/net/pypsa_eur_grid.

**Faster**

- :func:`~nx_backbone.doubly_stochastic_filter` works on the edges instead of a full
  matrix of all pairs of nodes, with the same results up to rounding (#256). On the power
  grid it takes half a second instead of about 6 minutes. With ``smoothing``, which fills
  the matrix, nothing changes.
- :func:`~nx_backbone.high_salience_skeleton` and :func:`~nx_backbone.metric_backbone`
  search shortest paths with SciPy, with the same results (#246). On a power grid of 6,863
  nodes they take 6 and 5 seconds instead of 120 and 49, and the metric backbone no longer
  needs memory for all pairs of nodes. A NetworkX backend no longer changes how they
  search.
- :func:`~nx_backbone.graph_distance_proximity` no longer searches all pairs of nodes for
  the edges of a graph, which are always 1 step long (#257). On the power grid it takes
  0.02 seconds instead of 15, with the same result. With ``all_pairs=True`` it no longer
  keeps all distances in memory.
- :func:`~nx_backbone.edge_betweenness_filter`, :func:`~nx_backbone.h_backbone` and
  :func:`~nx_backbone.glab_filter` count shortest paths with SciPy, too (#255). On the
  power grid they take 14 to 20 seconds instead of 100 to 190, with the same scores up to
  rounding. The first two still use a NetworkX backend if you set one up. In
  ``edge_betweenness_filter``, rounding errors no longer decide which of several tied
  edges is kept, so it can keep other ones among them, and a self-loop always scores 0.
- :func:`~nx_backbone.marginal_likelihood_filter` computes all p-values together, about 15
  times as fast, with the same results (#258).

.. _version-0-5-0-2026-12-27:

0.5.0 - 2026-12-27
------------------

`Every commit since 0.4.0 <https://github.com/brianckeegan/nx-backbone/compare/v0.4.0...v0.5.0>`__

New methods for questions that the package could not answer before, checks of a
backbone, and one way for all functions to treat names, weights and seeds. Each
function's documentation gives the reference, what we measured, and when not to use it;
:doc:`user_guide/choosing_method` says which method to try first.

Added
~~~~~

**New tests of significance**

- :func:`~nx_backbone.hypergeometric_filter`: is a link heavier than the strengths of
  its ends explain, given known groups (``groups=``)? (#175)
- :func:`~nx_backbone.covariate_filter`: the same, given distance or any other value of
  a pair of nodes. For dense networks (#187).
- :func:`~nx_backbone.direction_filter`: is a flow returned less than the roles of the
  two nodes explain? For directed graphs (#189).
- :func:`~nx_backbone.threshold_filter` and :func:`~nx_backbone.adjust_pvalues` take
  ``n_tests=``, the number of tests to correct for. Use the number of node pairs for
  p-values that are probabilities over all pairs, such as those of ``ecm_filter`` (#192).

**New methods for what must survive in a smaller network**

- :func:`~nx_backbone.spanner_backbone`: no distance grows by more than a factor that
  you choose (#206).
- :func:`~nx_backbone.orthogonal_mst_backbone`: several spanning trees, so that loops
  stay, without a cutoff to choose. For dense networks (#173).
- :func:`~nx_backbone.adaptive_flow_backbone`: diffusion, with few edges (#181).
- :func:`~nx_backbone.effective_resistance_sparsifier`: cuts of a large, dense network,
  with new weights for the edges drawn (#171).
- :func:`~nx_backbone.hypergraph_resistance_sparsifier`: the same for hypergraphs (#194).
- :func:`~nx_backbone.edge_collapse_backbone`: connected components, and the holes that
  no triangles fill. Not for studying communities (#179).
- :func:`~nx_backbone.s_core_backbone`: cores of strongly tied nodes, for every
  threshold at once (#176).
- :func:`~nx_backbone.triangulated_maximally_filtered_graph`: a planar graph, much
  faster than the existing planar filter on full matrices (#172).
- :func:`~nx_backbone.local_scaling_backbone`: each node's strongest ties, with a score
  that can be cut anywhere (#208).
- :func:`~nx_backbone.strongest_n_ties` takes ``rule="both"``: ties that are among the
  strongest of both ends. The default is unchanged. ``backbone_from_weighted`` and
  ``backbone`` now offer the method too, with ``n`` and ``rule`` (#168).
- :func:`~nx_backbone.hodge_decomposition`: the hierarchy in a directed flow, or the
  part that goes around in circles (#183).

**New scores for groups, bridges and errors**

- :func:`~nx_backbone.ricci_curvature_backbone`: links inside groups against bridges, in
  networks with few triangles or with hubs. Slow (#180).
- :func:`~nx_backbone.link_reliability`: links that may be errors, because models of the
  whole network do not expect them (#207).

**Choosing the size of a backbone**

- :func:`~nx_backbone.mdl_backbone`: the size that describes the weights in the fewest
  bits (#170).
- :func:`~nx_backbone.select_threshold`: the strictest cutoff that keeps the network, or a
  given share of it, connected. Not a significance level (#169).

**Networks from correlations**

- :func:`~nx_backbone.correlation_filter`: removes the noise that random-matrix theory
  predicts, and the trend that all variables share (#174).
- :func:`~nx_backbone.partial_correlation_filter`: removes links that only go through
  other variables, also with few observations (#184).
- Both give a dense graph; make it sparser next.

**Checking a backbone**

- :func:`~nx_backbone.check_null`: does the null model behind the p-values resemble the
  network? It simulates the null and compares (#188). The method can be a name, a
  function or a ``functools.partial`` (#202).
- :func:`~nx_backbone.bootstrap_support`: which edges hang on a few events? (#205)
- :func:`~nx_backbone.qap_test`: is the backbone related to another network of the same
  nodes? Not for two backbones of one graph (#190).

**Networks to try the methods on**

- :func:`~nx_backbone.load_dataset` and :func:`~nx_backbone.load_hypergraph` load twelve
  networks that ship with the package, and :func:`~nx_backbone.dataset_info` gives their
  citations and licenses (#241, #242). They cover biology, society, infrastructure and
  language, and include directed and bipartite graphs and three hypergraphs. See
  :doc:`user_guide/datasets`.
- :doc:`user_guide/network_benchmark` compares 16 methods on these networks: what survives,
  which methods agree, and how long they take. :doc:`user_guide/network_drawings` shows the
  edges that five methods keep (#243). :doc:`user_guide/network_breakup` shows how much of
  each network stays in one piece as a method gets stricter (#244).
- The test suite runs every scoring function on these networks too (#243).

Changed
~~~~~~~

**Changes that can affect existing code**

Version 0.4.0 gave no warning of the new errors. Calls that none of these points describe
give the same results as before.

- NumPy (2.2 or later) and SciPy (1.15 or later) are now required, and installed with
  the package (#239). They were optional, and many functions failed without them.
  *What to do:* usually nothing; ``pip install "nx-backbone[full]"`` still works. An
  environment that pins older versions of them has to move to newer ones.
- :func:`~nx_backbone.threshold_filter`, :func:`~nx_backbone.fraction_filter`
  and :func:`~nx_backbone.boolean_filter` raise
  :class:`~networkx.NetworkXError` if the graph has edges (or nodes, with
  ``filter_on="nodes"``) and none of them has the score. A misspelled name
  returned an empty backbone before (#202). *What to do:* use one of the names
  that the message lists.
- Seven functions raise :class:`~networkx.NetworkXError` if an edge has no
  weight, as the other weighted methods do (#202): ``global_threshold_filter``,
  ``strongest_n_ties``, ``global_sparsification`` and
  ``primary_linkage_analysis``, which counted it as 0, and
  ``maximum_spanning_tree_backbone``, ``modularity_backbone`` and
  ``edge_betweenness_filter``, which counted it as 1. *What to do:* pass the
  name of your weight attribute as ``weight``. For an unweighted graph, pass
  ``weight=None``, or set the weights with
  ``nx.set_edge_attributes(G, 1, "weight")``. If only some weights are missing,
  that call would overwrite the others; to get the results of version 0.4, use
  ``for *_, d in G.edges(data=True): d.setdefault("weight", 0)`` (or 1).
- :func:`~nx_backbone.weight_fraction` and :func:`~nx_backbone.ks_weight` raise
  :class:`~networkx.NetworkXError` too if an edge has no weight, which they
  counted as 0 (#202). So does :func:`~nx_backbone.compare_backbones` with its
  default measures. *What to do:* pass the name of your weight attribute, or
  ``weight=None`` for an unweighted graph, which now counts every edge as 1.
- Impossible values raise a :class:`ValueError` instead of giving an empty,
  complete or unconverged result (#202): ``alpha`` outside [0, 1] or NaN,
  ``max_iter`` below 1, a negative or NaN ``tol``, and a negative exponent ``s``
  in ``lspar``, ``local_degree`` and ``sparsify(filter="degree")``. *What to
  do:* correct the value. If you passed an ``alpha`` above 1 to ``fixedfill``,
  ``fixedrow``, ``fixedcol`` or ``backbone_from_projection`` to get every pair
  with its p-value, pass ``alpha=None``, which gives the same result and also
  works in version 0.4.

**Smaller changes in behavior**

- ``None`` and ``"none"`` both mean no correction wherever there is an ``mtc``,
  and as the ``method`` of :func:`~nx_backbone.adjust_pvalues` (#202). ``None``
  raised ``AttributeError`` in some functions.
- The statistical methods and ``glab_filter`` raise
  :class:`~networkx.NetworkXError` for a weight that is not a number, as the
  other methods do (#202). It is also a ``TypeError``, which they raised before.
- :func:`~nx_backbone.to_graph`, and every function that takes a matrix,
  accept a matrix whose two halves differ only by floating-point rounding, and
  average them (#237). Correlation matrices from ``numpy.corrcoef`` were refused
  as "not symmetric".
- :func:`~nx_backbone.backbone_from_projection` with ``alpha=None`` and a
  correction raises a ``ValueError`` that says why (#202).
- The short names ``disparity``, ``mlf`` and ``lans`` are now the same functions
  as ``disparity_filter``, ``marginal_likelihood_filter`` and ``lans_filter``,
  as ``svh`` and ``svc`` already were, so ``help()`` shows their parameters
  (#202).

**One way to do things**

- :func:`~nx_backbone.backbone_from_weighted` and :func:`~nx_backbone.backbone` take
  every weighted method with p-values that needs no other input, by function name:
  ``"noise_corrected_filter"``, ``"hypergeometric_filter"``, ``"ecm_filter"``,
  ``"polya_filter"``, ``"gloss_filter"``, ``"glab_filter"`` and ``"direction_filter"``.
  The method's own options pass through, which now includes ``a`` for ``"disparity"`` and
  ``unit`` for ``"mlf"``. ``signed=True`` or ``missing_as_zero=True`` raises
  ``ValueError`` for a method without it (#202).
- Every ``seed`` takes an integer, a NumPy integer, ``random.Random``, a NumPy
  ``RandomState`` or ``Generator``, or ``None``. Each function used to refuse at least one
  of them. Results for the seeds that worked are the same (#202).

**Documentation**

- :doc:`user_guide/choosing_method` leads from your data and your goal to one method.
  The guides, the tutorials, the README and the quick start are ordered by question and
  cover the new methods; lists of functions and numbers on them are tested (#201).
- Two new tutorials: *How large should the backbone be?* compares a significance level, a
  fixed share, a connectivity cutoff and methods that choose their own size, and *What
  should survive?* measures which methods preserve distances, diffusion, components and
  holes, or dense cores (#201).
- New tutorials *Networks from correlations* and *Telling a null model what you know*
  (known groups, covariates, count units); the statistical nulls tutorial now covers
  sparse networks and ``n_tests=``, and the validation tutorial shows with ``check_null``
  when a null model does not fit (#201).
- The tutorials on
  :doc:`directed networks </auto_examples/directed_signed/plot_directed_signed>` and
  :doc:`hypergraphs </auto_examples/hypergraphs/plot_hypergraph_backbones>` have new
  sections: returned flows, hierarchy, and smaller hypergraphs with the same cuts. The
  :doc:`comparison gallery </auto_examples/graph_comparison/plot_graph_comparison_gallery>`
  shows the new methods (#201).
- ``marginal_likelihood_filter`` warns that counts that come in bursts make most of its
  findings false, with the measured rates, and points to ``check_null`` (#201).
- ``partial_correlation_filter`` says when a spanning tree gains from partial
  correlations: with a factor common to all variables, and enough observations (#201).
- ``ecm_filter`` says that ``ecm_pvalue < 0.05`` keeps mostly noise on sparse graphs (54%
  to 90% of the edges of simulated networks with nothing to find), what a correction
  over all pairs costs in power, and that ``disparity_filter`` is the better choice
  there (#192).
- :doc:`user_guide/workflow` covers several networks of the same nodes: add them and
  test once if their weights share a unit, otherwise combine the p-values with SciPy
  (#209). It also covers how chosen nodes are connected, with NetworkX's Steiner tree,
  shortest paths and PageRank, and the mistake to avoid: strengths must become lengths
  first (#211).
- The README and the installation page cover PyPI, conda and GitHub, with the extras in
  quotes so that the commands work in zsh (#214).
- Every function has a "See Also" section with real alternatives, and shared parameters
  are described in the same words (#202).

**Infrastructure**

- The conda workflow installs ``conda-build`` into the base environment (#16).
  ``conda build`` is a subcommand that recent versions of conda look for only
  there, so the 0.4.0 release run stopped before building. The build half of
  the workflow now also runs on pull requests that change it or the recipe.

Deprecated
~~~~~~~~~~

- Parameters without effect give a :class:`DeprecationWarning` when they are
  set (#202): ``alpha`` in ``sdsm`` and ``fdsm``, ``weight`` in ``sdsm``,
  ``max_iter`` and ``tol`` in ``ycn_projection`` and ``bipartite_projection``,
  and ``projection_max_iter`` and ``projection_tol`` in the projection models
  and ``backbone_from_projection``. *What to do:* leave them out. To cut the
  scores of ``sdsm`` or ``fdsm``, use ``threshold_filter`` or
  ``backbone_from_projection``, whose ``alpha`` does have an effect.

.. _version-0-4-0-2026-12-25:

0.4.0 - 2026-12-25
------------------

`Every commit since 0.3.0 <https://github.com/brianckeegan/nx-backbone/compare/v0.3.0...v0.4.0>`__

Fixes from a full review of 0.3.0, new temporal features (significance tests,
latent edge classes, and adapters for three temporal network libraries), Monte
Carlo resolution diagnostics and splitting refinement for ``fdsm``, a working
conda workflow, and the second round of documentation (figures on every how-to
and user guide page and three new narrative tutorials). **Several methods
return different results or raise where they returned a wrong one**; see
*Changed* and *Fixed*. There is no 0.3.1 release: its changes are part of this one.

Added
~~~~~

*Temporal networks*

- New adapters in ``nx_backbone.temporal_io`` convert snapshots, events, and
  spans to and from three temporal network libraries (#70):
  :func:`~nx_backbone.from_dynetx` and :func:`~nx_backbone.to_dynetx`
  (DyNetX 0.3.2), :func:`~nx_backbone.from_teneto` and
  :func:`~nx_backbone.to_teneto` (teneto 0.5.3), and
  :func:`~nx_backbone.from_pathpy` and :func:`~nx_backbone.to_pathpy`
  (pathpy 2.2). Node labels, times, and weights survive a round trip, and so
  do ends with DyNetX; input a library cannot hold raises an error instead of
  losing data. The libraries are optional and imported lazily, with extras
  ``[dynetx]``, ``[teneto]``, and ``[pathpy]``, or all three with
  ``[temporal-interop]``. The "Interop" workflow tests them in a job of their
  own. See :ref:`temporal-interop` for versions, limits, and pathpy's AGPL
  license.
- Significance tests for two temporal scores, on request (#71). Without
  ``null=`` nothing changes.

  - ``observation_fraction(T, null="configuration")`` adds ``obs_pvalue``: is
    an edge observed in more steps than its endpoints' activity explains?
    Every step is an independent draw from the binary configuration model with
    that step's degrees, so ``n_obs`` is Poisson-binomial and its tail is
    exact. The p-value is conditional on the edge being observed at all,
    because only observed edges are listed: on 10 random networks of 1,000
    nodes and 250 edges, the unconditional tail with ``mtc="bh"`` keeps more
    than 90% of the edges, and ``obs_pvalue`` keeps none. Needs numpy.
  - ``persistence(T, null="permutation")`` adds ``persistence_pvalue``: do an
    edge's observations cluster in time? An exact one-sided runs test given
    ``n_obs`` and ``n_eligible``. Works with NetworkX alone.

  Both p-values work with ``threshold_filter(mtc=...)``, and
  :func:`~nx_backbone.describe_backbone` reports the null model. The
  docstrings give the assumptions and simulated error rates, including where
  the tests fail: contacts that last several steps make ``obs_pvalue``
  anti-conservative, and nodes active in bursts give their edges small
  ``persistence_pvalue``\ s. See :ref:`temporal-null-tests`.
- :func:`~nx_backbone.edge_persistence_hmm` has ``n_classes=`` (#112). With
  more than one class the model is a mixture over the edges: each edge belongs
  to one latent class, each class has its own switching rates, and the
  emission rates are shared. Persistent and flickering edges then need not
  share one chain. Edges get ``hmm_class``, ``hmm_class_posterior`` and
  ``hmm_max_run`` (their longest decoded active run), and
  ``H.graph["temporal"]["hmm"]`` the parameters of each class, ``bic``, and
  the log-likelihood and BIC of the one-class model on the same data.

  In simulations (10 networks per setting, 20 persistent and 20 flickering
  edges, flicker rate 0.5, 20 steps, 5% misses), 97% of the 20 edges with the
  longest active run were persistent ones with two classes, against 42% with
  one. ``hmm_n_active`` does **not** separate the two kinds even with classes
  (45%). The model-free :func:`~nx_backbone.persistence` score did as well at
  5% misses (96%), worse at 15% (84% against 93%) and 25% (75% against 84%),
  and better with 10 steps (87% against 81%). The Notes list the cases in
  which two classes fail.

  :func:`~nx_backbone.describe_backbone` reports the classes, and now cites
  Rabiner (1989) for the hidden Markov model.

  The default, ``n_classes=1``, fits the same model as before (its fitted
  values change through the fix of #163 below). Classes
  given by an edge attribute were tried and not added: a coarse attribute did
  not help, and groups known in advance can be fitted separately already.

*Bipartite methods*

- :func:`~nx_backbone.fdsm` reports its Monte Carlo resolution (#76). Each
  pair also gets ``fdsm_pvalue_se``, the p-value's Monte Carlo standard
  error, and ``fdsm_pvalue_upper``, a one-sided 95% Clopper-Pearson upper
  bound on the exact FDSM p-value; the graph records ``fdsm_trials`` and
  ``fdsm_pvalue_floor``, the smallest possible p-value ``1/(trials + 1)``
  (``2/(trials + 1)`` with ``signed=True``).
  :func:`~nx_backbone.backbone_from_projection` and
  :func:`~nx_backbone.backbone` with ``method="fdsm"``, and
  :func:`~nx_backbone.threshold_filter` on a scored ``fdsm`` graph, emit a
  ``RuntimeWarning`` that gives the number of trials needed when the floor
  makes significance unreachable at ``alpha`` and ``mtc`` (Bonferroni,
  Holm, BH, Hochberg, BY or none), and stay silent when it is reachable.
  On the bipartite tutorial's 48-agent planted-block matrix (1,128 pairs),
  Holm at alpha = 0.05 needs at least 22,560 trials. The ``fdsm`` Notes and
  the bipartite how-to page explain the trade-off and the trials to use.
  P-values, kept edges and signs are unchanged.
- ``fdsm(refine="splitting")`` resolves p-values below the Monte Carlo floor
  (#77). Every co-occurring pair with at most ``refine_max_count`` (default
  2) of the ``trials`` samples at or above its observed co-occurrence is
  re-estimated by adaptive multilevel splitting: ``refine_particles``
  (default 1,000) particles follow the curveball chain through increasing
  co-occurrence levels, each holding about ``refine_level_frac`` (default
  0.1) of them, moving by curveball trades conditioned on the level, with a
  standard error from the particles' genealogy. The probability of the next
  level is averaged over one trade of every particle, so levels far rarer
  than one in ``refine_particles`` are reached too (#152): on 40 agents of
  degree 3, two of them with the same three artifacts, the exact p-value is
  1.2e-10 and eight seeds give 5.5e-11 to 2.0e-10. Refined pairs get
  ``fdsm_refined=True``, the estimate as ``fdsm_pvalue``, and its standard
  error and a one-sided 95% upper bound as ``fdsm_pvalue_se`` and
  ``fdsm_pvalue_upper``; the graph records ``fdsm_refine`` and
  ``fdsm_refined_pairs`` instead of ``fdsm_pvalue_floor``, and the floor
  warning does not fire. A pair that no particle could reach (possible with
  very few particles) keeps its Monte Carlo p-value with
  ``fdsm_refined=False``; the graph then keeps its floor, and a
  ``RuntimeWarning`` counts such pairs (#152). On seven small matrices with
  exact p-values from 7e-3 to 1e-9 (100 runs each), the mean estimate was
  within -1% to +3% of the exact p-value, the relative standard error 0.07 to
  0.19, the upper bound covered the exact p-value in 89% to 97% of runs, and
  no run was unresolved. On the
  bipartite tutorial's planted-block matrix (640 trials), the 28 pairs of
  the planted block are refined from the floor 1.6e-3 to p-values between
  8e-13 and 2e-4, and Holm at alpha = 0.05 keeps 27 of them instead of
  none.
  ``refine`` needs ``signed=False``; without it, results are unchanged.

Changed
~~~~~~~

**Changes that can affect existing code**

- ``ecm_filter`` raises :class:`~networkx.ExceededMaxIterations` when its fit
  does not reproduce the degrees and strengths to within ``tol``, instead of
  returning the p-values with a :class:`RuntimeWarning` (#135). Those
  p-values could be far off: on the graph of #135, 21 edges below 0.05 where
  the converged fit has 1. The message names a node whose degree or strength
  is furthest off. Pass ``nonconvergence="warn"`` for the old behavior.
- :func:`~nx_backbone.backbone_from_weighted` (and
  :func:`~nx_backbone.backbone` with a weighted method) raises ``TypeError``
  for a keyword argument that the method does not take, as the other
  ``backbone_from_*`` wrappers do (#152). It used to ignore it: a misspelled
  ``alhpa=1e-9``, or ``a="ml"`` for the disparity filter, returned the
  default backbone.
- ``consensus_backbone`` raises :class:`~networkx.NetworkXError` when directed
  and undirected graphs are mixed; it returned an empty graph (#153).
- ``multiple_linkage_analysis`` leaves self-loops out of each node's profile
  and never keeps them: they are not links to another node. A heavy self-loop
  used to take the place of the node's strongest link (#153).
- ``gloss_filter`` raises :class:`ValueError`, suggesting a coarser
  ``resolution=``, when its weight lattice is too fine to compute with (#153).
- ``modularity_backbone`` now follows Rajeh et al. (2022) (#155). It ran
  Louvain again on every node-deleted graph, so a node's vitality mixed in
  the noise of the optimizer, and it kept the edges between nodes of
  *positive* vitality, which drops every node that bridges communities. Now
  Louvain runs once, the vitality is computed with that partition held fixed
  (Magelinski et al., 2021), and the nodes with the largest *absolute*
  vitality are kept. The new ``fraction`` argument sets their share; the
  default, 0.3, is the size used in the paper. ``"vitality"`` is still
  signed. Negative weights now raise :class:`~networkx.NetworkXError`. On Les
  Misérables with ``seed=42`` the backbone goes from 72 to 63 edges, and
  over ten shuffled rebuilds from between 26 and 93 edges to 63 in nine and
  73 in one; on the karate club it goes from 3 to 9.
- The structural scorers that ranked or filtered NaN and infinite weights
  without complaint (``global_threshold_filter``, ``strongest_n_ties``,
  ``global_sparsification``, ``primary_linkage_analysis`` and
  ``edge_betweenness_filter``) now raise :class:`~networkx.NetworkXError`
  for any weight that is not a finite number, and
  ``maximum_spanning_tree_backbone`` raises it instead of ``ValueError``.
  Their siblings now reject infinite weights as well as NaN, and the MDL
  hypergraph backbones raise ``ValueError`` for both (#154).
- :func:`~nx_backbone.kalman_backbone` refuses LANS p-values
  (``lans_filter``, or ``multiple_linkage_analysis(method="lans")``) with a
  ``ValueError``, also with ``discrete="raw"`` (#150). The heaviest link of
  every node has a LANS p-value of exactly 0, signal or not. On random graphs
  whose weights carry no signal (60 nodes, 260 edges, 20 steps,
  ``half_life=3``, 4 runs), 97% of the edges had ``kalman_pvalue < 0.05``, and
  no correction repairs that. Use :func:`~nx_backbone.backbone_stability` to
  follow LANS over time.

**Other changes**

*Documentation*

- :doc:`tutorials/bipartite_backbone` said that ``sdsm`` approximates its
  tail by a normal distribution; it is exact by default. The complexity notes
  give the right block size (2^20 agent pairs, not 2^22), and
  :func:`~nx_backbone.backbone` says that the weighted and unweighted methods
  read a ``DataFrame`` as an edge list only. The BiCM convergence warning now
  points at the caller's line (#152).
- One way to put light and dark figures on every kind of docs page (#126).
  The executed tutorials use a shared figure helper
  (``docs/_figures/tutorial.py``) that links the two image files lazily,
  with computed alt text and captions and a gallery thumbnail; all eight
  tutorials now use it instead of four different mechanisms, with no change
  to their narrative. Plain reST pages get build-time figures from a registry
  with one module per page (``docs/_figures/pages/``) and the new
  ``page-figure`` directive, which can also reuse a method-gallery figure;
  the first one is on :doc:`user_guide/workflow`. A new test requires a
  figure on every how-to and user-guide page, with the pages still to do
  listed explicitly. :ref:`contributing` explains how to write figures.
- Figures on six how-to tutorials (#121): the disparity p-value distribution
  and the eight statistical backbones' sizes
  (:doc:`tutorials/statistical_backbone`), the structural backbones' edges,
  nodes and connectivity (:doc:`tutorials/structural_methods`), proximity
  scores against endpoint degrees (:doc:`tutorials/proximity_scoring`), edges
  kept as ``s`` varies (:doc:`tutorials/unweighted_sparsification`), an
  agreement matrix and the consensus backbone
  (:doc:`tutorials/comparing_methods`), and the benchmark table as a chart
  (:doc:`tutorials/les_miserables_benchmark`). The statistical, comparing and
  benchmark pages now link their narrative tutorials, and the comparing page
  shows how to measure two backbones' agreement.
- A narrative tutorial on comparing, validating, and reporting backbones
  (#123): what :func:`~nx_backbone.compare_backbones` measures and why
  agreement between methods is not correctness; precision and recall
  against a planted ground truth; robustness to alpha, the correction and
  input order; consensus and vote counts; the Les Misérables benchmark
  explained; and a methods-section checklist built around
  :func:`~nx_backbone.describe_backbone`.
- Every user guide page now has a figure, drawn at build time in light and
  dark (#122): the method decision diagram on :doc:`user_guide/choosing_method`,
  out- and in-tests on :doc:`user_guide/directed_graphs`, weight shares and
  backbone sizes under transforms and ``unit=`` on
  :doc:`user_guide/weight_transforms`, the three temporal forms and binning on
  :doc:`user_guide/temporal`, every evaluation measure on one backbone on
  :doc:`user_guide/evaluation`, what the cost classes predict on
  :doc:`user_guide/complexity`, and the measured nx-parallel speed-ups (read
  from the page's table) on :doc:`user_guide/backends`. The figures check the
  pages' numbers and claims as they are drawn. :doc:`user_guide/directed_graphs`
  now lists all eight statistical and six structural methods that accept
  directed graphs, and says which test both endpoints;
  :doc:`user_guide/backends` gives the date of its timings.
- Figures on five how-to tutorials (#121): the Davis incidence matrix
  beside its projection (:doc:`tutorials/bipartite_backbone`), hyperedges and
  their MDL backbones beside the pairwise projection
  (:doc:`tutorials/hypergraph_backbone`), edge activity over the time steps
  with observation fraction and persistence
  (:doc:`tutorials/temporal_backbones`), edges kept against alpha for each
  multiple-testing correction and the consensus vote counts
  (:doc:`tutorials/validating_backbones`), and an overview of one backbone
  per API module (:doc:`tutorials/graph_gallery`), plus method-gallery
  figures where they fit. The temporal and validating pages now link their
  narrative tutorials.
- A narrative tutorial, :ref:`tutorial-weight-meaning` (#125): telling counts,
  strengths and distances apart and which methods assume which; how the
  metric backbone, the disparity filter and LANS move under power transforms
  of the weights; ``unit=`` for weights recorded in hours or minutes; when the
  disparity filter's uniform null is wrong; and checking a test's calibration
  on data with no structure, with the 0.3.0 noise-corrected and SDSM fixes as
  examples. Six figures.
- New narrative tutorial, *Directed and signed backbones* (#124): on a
  seeded directed network with planted asymmetries, what the source and the
  target tests of ``disparity_filter`` and ``lans_filter`` each see, the
  upper and lower tails and what "significantly weak" means under a local
  and a joint null, a signed backbone read edge by edge, and how each scorer
  signs an edge, with exact ties signed -1 and the signed LANS lower tail.
  Linked from :doc:`user_guide/directed_graphs`.
- Corrections (#153): :doc:`user_guide/workflow` lists the scores of
  ``polya_filter`` and ``gloss_filter``; ``transform_weights`` no longer says
  that ``polya_filter`` takes ``unit=``; the netbone comparison of
  ``multiple_linkage_analysis`` cites the right paper; and a marginal
  likelihood count below 0.5 is said to get an *upper-tail* p-value of 1.
- Two numbers on the how-to pages were wrong and are fixed (#137):
  :doc:`tutorials/validating_backbones` said a signed test keeps 106 strong
  edges where the one-tailed test keeps 126 (it keeps 105; the 106th is the
  weak edge), and :doc:`user_guide/choosing_method` counted 65 functions,
  which no longer holds and is no longer stated. The simulated share of
  ``nc_pvalue < 0.05`` in the Notes of
  :func:`~nx_backbone.noise_corrected_filter` was computed without
  self-loops; with them, as in the model, it is 0.336 (was 0.342) and
  0.050 (was 0.051) on directed graphs, 0.242 and 0.043 (were 0.243 and
  0.047) on undirected ones, and 0.767 (was 0.790) with the ``"delta"``
  rule on the sparse graphs (0.080, was 0.081, over all pairs). The
  library's results do not change.
- A design note (``docs/design/temporal-feasibility.md``) studies two proposed
  temporal methods by simulation: wavelet denoising (#74, closed) and a
  Gamma-Poisson lift filter (#75, kept as an idea).
- The README links the method gallery instead of a missing image and lists
  ``edge_persistence_hmm``, which shipped in 0.3.0, instead of calling it
  planned.
- :doc:`user_guide/complexity` again matches the docstrings it summarizes, and
  now lists the hypergraph functions, ``polya_filter``, ``gloss_filter`` and
  ``transform_weights``; a test compares the two. The examples on
  :doc:`user_guide/evaluation` and :doc:`tutorials/comparing_methods` wrap
  ``reachability``, which takes one graph; as written they raised
  ``TypeError`` (#154).

*Testing*

- A new test, ``tests/test_docs_numbers.py``, recomputes the numbers and
  comparisons stated in the prose of the how-to and user guide pages
  (Les Misérables counts, fitted parameters, hypergraph backbones, the
  doctested pages' summaries, and the method counts on
  :doc:`user_guide/directed_graphs`) and fails with the page, the text it
  found and the value the library now gives (#137).
- The noise-corrected calibration test now simulates the model's null with
  its self-loops: a unit interaction can join a node to itself, and the
  margins count those interactions. Dropping them, as before, inflated a
  busy pair beyond what the margins predict (p = 4e-6 in one of its four
  graphs); the test now also checks that no edge survives a Bonferroni
  correction on pure noise (#137).
- The interop test compares xgi hypergraphs by their members, since from
  xgi 1.0 a bare ``H.edges.members()`` lists edge IDs (#141). The library
  reads ``members(dtype=dict)`` and is unaffected.

*Infrastructure*

- The conda workflow works again (#16). The 0.3.0 release run failed before
  building, because it installed ``conda-verify``, an optional conda-build
  linter with no build for Python 3.12 or later. ``publish-to-conda.yml`` now
  installs only ``conda-build`` and ``anaconda-client``, from conda-forge
  alone with strict channel priority on Miniforge. It no longer installs the
  package into the environment that runs ``conda-build``; the recipe's own
  test section runs the test suite against the built package. A manual run
  takes an optional ``tag`` input that builds, tests and uploads an existing
  release tag, after checking its setuptools-scm version, so a failed release
  run can be finished from a fixed workflow (a re-run uses the workflow file
  as it was at the tag). A manual run without ``tag`` stays a dry run.
  :ref:`contributing` explains how.
- The old documentation address, ``/networkx_backbone/``, redirects to the
  same pages under ``/nx-backbone/`` after the rename in 0.3.0, keeping the
  query and the anchor (#138).
- :ref:`contributing` explains the ``v*`` tag rule that the ``github-pages``
  environment needs so a release run can deploy the docs (#120); without it
  the 0.3.0 docs deploy was refused and was run by hand.
- The workflows pin every GitHub Action to a commit, with Dependabot to update
  the pins, and run with the least permissions they need: the docs build no
  longer holds the Pages and OIDC permissions that only its deploy job uses,
  and checkouts do not keep the repository token. A new ``SECURITY.md`` says
  how to report a vulnerability.

Fixed
~~~~~

- ``ecm_filter`` converges on graphs with a heavy hub (#135). A node's own
  out- and in-multipliers can have :math:`y_i y_j > 1` at the optimum, since
  no node is linked to itself, but the solver treated that self-pair as a
  pair and its line search stopped there. On the 18-node directed graph of
  #135 the largest relative error goes from 1.37 to below 1e-15, and the edges at
  ``ecm_pvalue < 0.05`` from 21 to 1 (below 0.01, from 1 to 0); on its
  undirected version (weights of both directions summed), from 1.33 and 16
  edges to converged and 1 edge (below 0.01, 14 -> 1). The converged p-values
  agree with an independent fit of the same likelihood to 1e-15. Graphs on
  which the solver converged before keep their p-values to within the solver's
  tolerance (Les Misérables: 72 edges, unchanged; largest change 2e-14).
- ``ecm_filter`` converges on large weights (#153). Its starting point put
  every link probability near 1 when the mean link weight was large, and its
  Newton system mixed curvatures that differ by the squared mean weight.
  Les Misérables with weights × 1,000 failed with a relative error of 25; it
  now converges at every factor tried, up to 10\ :sup:`12` (90 edges at 0.05,
  as at × 100). On twelve graphs with mean link
  weights from 3 to 3.7 million, the p-values agree with an independent SciPy fit to 3e-10. A graph whose only
  edges are self-loops gets p-values of 1 instead of a :class:`ValueError`.
- ``ecm_filter`` now handles degree sequences that never allow some pairs to
  be linked, such as the two ends of a path on four nodes (#135). The
  maximum-likelihood multipliers are then infinite, and the solver stalled;
  those pairs are now found from the observed graph and left out of the fit,
  which is the limit of the ECM. Across every graph of up to 7 nodes (the
  NetworkX graph atlas, with three weightings) and 2,853 random digraphs of up
  to 8 nodes, the fits that do not converge go from 1,055 to 0 (both fixes).
  With ``missing_as_zero=True``, such pairs get both tails 1.
- ``ycn_projection`` (and ``projection="ycn"``) is exact on every graph
  (#152). It uses the closed form of the walk's stationary distribution in
  each connected component instead of a power iteration, which stopped after
  1,000 steps without a warning where the walk mixes slowly: on a path of 401
  nodes with 20 leaves at one end, the weight at that end was 0.000882 and is
  now 0.001190. Against a dense eigendecomposition on 300 random graphs,
  connected or not, directed or not, the largest difference is 2e-16.
  ``max_iter`` and ``tol`` (``projection_max_iter`` and ``projection_tol`` in
  the scorers) are still accepted and have no effect.
- ``sdsm`` on an incidence matrix without edges returns every agent pair with
  p-value 1, as ``fdsm`` does, instead of no pairs (#152).
- Agents and artifacts whose labels have the same ``str`` (``4`` and
  ``"4"``) keep the graph's node order, so seeded ``fdsm`` p-values no longer
  depend on ``PYTHONHASHSEED`` (#152).
- ``glab_filter`` counts paths as equally short when their lengths agree to a
  relative 1e-9 (#153). Rounding in the sums of ``1 / weight`` hid ties: on the
  karate club 5 of 78 p-values change, by up to 0.034 (9 edges at 0.05 before
  and after); Les Misérables is unchanged. Self-loops no longer count in the
  degree, which could take a leaf's edge from 0.679 to 0, and get p-value 1.
  Weights that differ by a factor above about 1e16 no longer raise
  :class:`KeyError`.
- Small NumPy weights (``uint8``, ``int8``, ``int16``, ``float16``, ...) no
  longer overflow or lose digits when node strengths are summed, in the
  statistical filters, ``glab_filter``, ``modularity_backbone``,
  ``weight_fraction`` and ``multigraph_to_weighted`` (#153). Four links of
  ``uint8(100)`` got ``disparity_pvalue`` 0.029, not 0.422.
- ``lans_filter`` p-values are the floats nearest to their fractions (#153).
  1/20 was 0.050000000000000044, so ``multiple_linkage_analysis(method="lans",
  alpha=0.05)`` dropped such a link, and 1/10 was below 0.1, so
  ``threshold_filter`` at 0.1 kept it.
- ``fraction_filter`` no longer loses an element to rounding: ``fraction=0.29``
  of 100 edges keeps 29, not 28 (#153). ``global_sparsification`` and
  ``edge_betweenness_filter`` no longer gain one: ``s=0.07`` keeps 7, not 8.
- ``multiple_linkage_analysis`` compares fits with a relative tolerance and
  without cancellation (#153). For nearly equal weights it took different fits
  for ties: eleven links of weight 1,000,000 to 1,000,010 now keep 5 links (1
  before), the first of the two best fits.
- ``gloss_filter`` treats weights within a relative 1e-9 as equal, so 0.3 and
  ``0.1 + 0.2`` no longer ask for a 76.8 PiB lattice (#153).
- ``polya_filter`` is accurate for ``a`` near 0 (#153). On Les Misérables,
  ``a=1e-15`` kept 112 edges at 0.05; it now keeps 24, as ``a=0`` does.
- ``marginal_likelihood_filter`` accepts integer weights beyond 64 bits
  (:class:`TypeError` before). For binomial variances of 1e13 or more, it and
  ``noise_corrected_filter`` use a normal approximation: SciPy returns NaN
  there or, in older releases, wrong tails (0.84 instead of 0.5) (#153).
- ``threshold_filter``, ``fraction_filter``, ``boolean_filter`` and
  ``consensus_backbone`` accept attributes named ``key`` and attribute names
  that are not strings (:class:`TypeError` before) (#153).
- The structural scorers no longer lose edges when a graph mixes Python and
  NumPy integer labels, as after ``add_nodes_from(range(n))`` and edges from a
  NumPy array (#154). On the karate club built that way, ``strongest_n_ties``
  keeps 45 edges instead of 25, ``primary_linkage_analysis`` 30 instead of 19,
  and ``high_salience_skeleton`` no longer raises ``KeyError``.
- Self-loops no longer take a place in a backbone (#154):
  ``planar_maximally_filtered_graph`` kept them and counted them toward its
  edge limit (a complete graph on 6 nodes with loops: 12 edges between
  different nodes instead of 6), and in ``strongest_n_ties`` and
  ``primary_linkage_analysis`` a heavy loop displaced a node's strongest link
  to another node.
- ``edge_betweenness_filter`` leaves edges of non-positive weight out of the
  shortest paths and scores them 0. They were given infinite length, which
  produced scores above 1 (#154).
- ``doubly_stochastic_filter`` no longer underflows where both scaled entries
  are representable (#154). This matters only when Sinkhorn-Knopp does not
  converge: ``ds_keep`` has 220 edges instead of 187 on Les Misérables and 58
  instead of 45 on the karate club.
- ``local_path_index(weight=...)`` computes in floating point. Products of
  integer weights overflowed: 4.5e16 instead of 1.9e18 on a complete graph of
  4 nodes with weights of 3,000,000 (#154).
- ``sparsify``, ``lspar`` and ``local_degree`` keep exactly the documented
  number of edges per node when ``d**s`` is an integer, such as
  ``32**0.4 = 4``, where rounding could keep one rank too many or too few
  (#154).
- ``high_salience_skeleton`` stays within [0, 1] when weights differ by a
  factor of 1e16 or more (#154).
- Smaller fixes (#154): ``compare_backbones`` accepts a generator of measures
  (it returned empty results); ``graph_difference`` and ``compare_graphs``
  match edges between frozenset labels; ``graph_distance_proximity(all_pairs=True)``
  keeps the graph's attributes; ``mdl_hypergraph_backbone(method="node")``
  breaks ties toward the larger hyperedge, as the paper does, instead of by
  input order; ``describe_backbone`` states the rule that
  ``lspar(convention="r")`` and ``sparsify(filter="threshold")`` apply, and
  reports the weight share for NumPy integer weights.
- Temporal conversions keep every event and span whose edge has an attribute
  named ``key`` (#149). NetworkX read it as the multigraph edge key, so later
  events of a pair overwrote earlier ones: two snapshots of an edge with
  ``key="x"`` gave 1 event and now give 2, and a three-row event table with a
  ``key`` column gave 1 edge and now gives 3. The attribute itself is kept
  too. This affected :func:`~nx_backbone.events_from_snapshots`,
  :func:`~nx_backbone.spans_from_snapshots`,
  :func:`~nx_backbone.events_from_spans`,
  :func:`~nx_backbone.spans_from_events`,
  :func:`~nx_backbone.from_event_table` and
  :func:`~nx_backbone.to_event_table`. Attribute names that are not strings
  (numbered table columns) no longer raise ``TypeError``.
- Binning with a float ``freq`` no longer loses the last bin (#149). Floor
  division can round down (``1.0 // 0.1`` is 9.0), so the latest events landed
  one bin early: events at 0.1 and 4.1 with ``freq=1`` gave four steps and now
  give five. With a first event at 0 and a last one on a bin boundary
  (``k * freq`` for k from 1 to 200 and ten values of ``freq``), 582 of 2,000
  last events were in the wrong bin and now none is. Step counts, eligible
  steps and every temporal score follow. Integer and datetime steps were never
  affected.
- :func:`~nx_backbone.snapshots_from_events` and
  :func:`~nx_backbone.snapshots_from_spans` no longer bring back nodes that
  were relabeled or removed after the snapshots were converted (#149). A
  record whose nodes were relabeled is ignored with a ``UserWarning``; before,
  the old labels came back as isolated nodes. Removed nodes are left out of
  the restored snapshots, and the rest is still restored exactly.
- ``kalman_backbone(..., "polya_filter", discrete="raw")`` now applies the
  Šidák correction (``sidak=True``) that the disparity filter and GLAB already
  got (#150). The Pólya filter also gives an edge the smaller of its two
  endpoints' p-values, so the smoothed tests were not valid, although the
  docstring said so. On the same random graphs, with integer weights of mean
  20, 100 or 1000 and ``a=1`` or fitted, the share of edges with
  ``kalman_pvalue < 0.05`` goes from 0.14-0.18 to about 0.004. The
  noise-corrected, marginal likelihood, ECM and GloSS filters test each edge
  once and were at most 0.03 under their own null models.
- Keywords bound with :func:`functools.partial` now count in
  :func:`~nx_backbone.kalman_backbone` (#150):
  ``partial(disparity_filter, missing_as_zero=False)`` was overridden with
  ``True``, and ``partial(noise_corrected_filter, pvalue_method="delta")`` was
  refused as discrete. There and in :func:`~nx_backbone.backbone_stability`
  and :func:`~nx_backbone.edge_persistence_hmm`, a bound ``weight=`` now also
  names the attribute that binning combines.
- A ``half_life`` too short to use (below about 0.001 steps) raises
  ``ValueError`` in ``kalman_backbone``, not ``ZeroDivisionError``. The
  docstring now says that ``kalman_pvalue`` can go below ``1 / (n_sim + 1)``
  (a Bonferroni bound refines p-values at that floor), that ``signed=True``
  works only with ``noise_corrected_filter(pvalue_method="delta")``, and that
  smoothed GLAB p-values are anti-conservative on sparse networks (#150).
- :func:`~nx_backbone.edge_persistence_hmm` gives finite, correct posteriors
  on long chains that never switch (``a01 = a10 = 0``) (#151). After several
  hundred steps one state's probability underflowed, which gave NaN scores and
  a wrong log-likelihood, and one such edge stopped a fit at its starting
  values, reported as converged. An edge absent for 400 steps and present for
  450 (``alpha = beta = 0.1``) goes from ``hmm_score`` NaN and log-likelihood
  -1079.0 to 1.0 and -969.1; a fit on 20 edges and 850 steps, one of them like
  this, goes from ``alpha`` = ``beta`` = 0.1 after 1 iteration to 0.020 and
  0.314. Only edges for which the usual recursions fail are recomputed, in log
  space; the other results are bit-for-bit unchanged.
- :func:`~nx_backbone.edge_persistence_hmm` reaches the maximum of its
  likelihood with the default ``initial="stationary"`` (#163). There the
  probability of being active in the first step, ``a01 / (a01 + a10)``,
  depends on the switching rates, but the EM update of the rates ignored it
  and stopped short. **Fitted values change, most on short series**: on 15
  steady and 15 flickering edges over 20 steps, ``a10`` goes from 0.079 to
  0.129, ``beta`` from 0.346 to 0.293 and the log-likelihood from -378.3 to
  -376.5. EM can take more iterations than before on short series, so the
  default ``max_iter`` goes from 500 to 2,000. Fits with ``initial="fit"``, a
  fixed ``pi1``, or both ``a01`` and ``a10`` fixed do not change.
- The same function recomputes an edge in log space also when only its expected
  transition counts overflow, which needs error rates of about 1e-300. It
  could stop such a fit with an error.
- :func:`~nx_backbone.write_hif` and :func:`~nx_backbone.read_hif` open files
  as UTF-8, as JSON requires, instead of in the platform's default encoding.
  On Windows, labels such as "Müller" in files from other tools were misread.

.. _version-0-3-0-2026-11-02:

0.3.0 - 2026-11-02
------------------

`Every commit since 0.2.0 <https://github.com/brianckeegan/nx-backbone/compare/v0.2.0...v0.3.0>`__

This release adds hypergraph backbones, the remaining Backbone 3.0 features,
the Pólya and GloSS filters, generalized null models and weight transforms,
and a new ``temporal`` module for networks observed over time (conversions
between snapshots, events, and spans, and collapsing them to a static
weighted graph). The public API is now type-annotated and dispatches to
NetworkX backends. It also fixes many correctness problems found in a full
code review that checked every method against its paper, and checks p-values
and backbones against R ``backbone`` 3.0.4 and netbone, which they now match
(signed backbones included) except where the documented conventions differ.
**Several methods now return different results**; see *Fixed* below.

Added
~~~~~

*Statistical and structural methods*

- New :func:`~nx_backbone.gloss_filter`, the GloSS filter of Radicchi,
  Ramasco & Fortunato (2011). It tests each edge weight against a global null
  model that keeps the topology and draws weights from the network's own
  weight distribution, conditioning on both endpoints' degrees and strengths,
  and adds ``gloss_pvalue``. The p-values of the paper's Eq. (4) are computed
  exactly (integer weights) by direct convolution, stable at any degree;
  directed graphs use out- and in-degrees and strengths. Les Misérables: 3
  edges at alpha = 0.05 (#43).
- New :func:`~nx_backbone.polya_filter`: the Pólya urn filter of
  Marcaccioli & Livan (2019), adding ``polya_pvalue``. The null model is the
  beta-binomial urn of Eqs. (1)-(2), tested from both endpoints (out- and
  in-links for directed graphs). By default the reinforcement parameter ``a``
  is the maximum-likelihood estimate of the paper's Supplementary Note 5,
  stored in ``H.graph["polya_a"]``; non-integer weights use the paper's
  large-strength approximation, Eq. (6). Les Misérables: ``a`` = 0.340 and
  12 edges at ``polya_pvalue < 0.05`` (#42).
- ``disparity_filter(a=...)`` generalizes the uniform share null to a
  symmetric Dirichlet null with concentration ``1/a``, so a share is
  Beta(1/a, (k-1)/a) and the p-value is a regularized incomplete beta
  function. ``a=1`` (the default) is the original filter, bit for bit and
  without SciPy; ``a="ml"`` fits ``a`` by maximum likelihood and stores it in
  ``H.graph["disparity_a"]``. With the shares fixed, it is the
  large-strength limit of ``polya_filter``'s beta-binomial null. Les
  Misérables: ``a`` = 0.525 and 19 edges at alpha = 0.05 (9 at ``a=1``)
  (#55).
- New :func:`~nx_backbone.transform_weights` returns a copy of a graph
  with transformed weights, from a plain callable or any object with a
  scikit-learn style ``fit_transform`` (scikit-learn is not a dependency). It
  keeps each node's neighbor order, rejects non-finite or constant output,
  warns when a transform reorders weights or creates ties, and records the
  transform for ``describe_backbone``. The new user guide page
  :doc:`user_guide/weight_transforms` has a table of which methods are
  invariant to rescaling and to increasing transforms, each entry checked by
  a test (#55).
- ``unit=`` on ``marginal_likelihood_filter``, ``ecm_filter``, and
  ``noise_corrected_filter`` sets the weight of one count; the models use
  ``weight / unit``. The default ``unit=1`` leaves results unchanged. The
  three scorers now warn (``UserWarning``) when ``weight / unit`` is not an
  integer count, naming how they coerce it: MLF rounds counts below 0.5 to 0,
  the ECM raises counts below 1.5 to 1 (#55).
- ``describe_backbone`` reports ``a`` of the disparity filter (with the
  fitted value for ``a="ml"``), ``unit``, and transforms recorded by
  ``transform_weights`` (#55).
- A calibration test harness (``tests/test_calibration.py``) simulates
  weights from the disparity filter's null models and checks that endpoint
  p-values are uniform (#55).
- ``ecm_filter`` and ``noise_corrected_filter`` accept ``signed=True`` (#25).
- ``missing_as_zero=True`` on ``disparity_filter``, ``lans_filter``,
  ``marginal_likelihood_filter``, ``ecm_filter``, ``noise_corrected_filter``
  and ``backbone_from_weighted`` (Backbone 3.0). Node pairs without an edge
  are tested as weight-0 edges and returned with ``weight`` 0, so a signed
  backbone can keep pairs that interact significantly less than expected.
  Degrees, strengths, and fitted multipliers still come from the existing
  edges only, as in the R package; each scorer's Notes say how it scores a
  weight of 0. A ``RuntimeWarning`` is raised above one million added pairs
  (#26).
- ``glab_filter`` now supports directed graphs using the out- and
  in-involvement of Zhang et al. (2014), Section 2.3 (#12). On a symmetric
  ``DiGraph`` it gives the undirected p-values.
- ``doubly_stochastic_filter`` now also runs the second stage of Slater's
  two-stage algorithm: a boolean ``ds_keep`` edge attribute flags the edges
  added, in descending ``ds_weight`` order, until each connected component is
  connected (tie levels added together, so the result does not depend on
  insertion order). Extract it with ``boolean_filter(H, "ds_keep")``.
  ``ds_weight`` is unchanged by this stage (#44).
- ``doubly_stochastic_filter(smoothing=...)`` adds a pseudocount to every
  off-diagonal cell before Sinkhorn-Knopp, so the scaling converges on trees
  and sparse networks (``netbone`` uses ``1e-4``). The default ``0`` leaves the
  matrix unchanged (#54).
- ``local_path_index(weight=...)``; a ``h_bridge`` attribute from
  ``h_backbone``; ``statistically_validated_cores(max_groups=...)``.
- ``seed=`` on ``modularity_backbone``, ``sparsify``, and ``compare_graphs``.
- ``lspar(convention="r")`` reproduces R ``backbone``'s ``lspar``. R
  excludes the endpoints from the Jaccard denominator, uses dense ranks,
  ignores edges with Jaccard 0, and keeps ``floor(d**s)`` edges per node
  with no minimum of one. The reference tests show that it matches R exactly
  on the karate club and Les Misérables at s = 0.3, 0.5 and 0.7 (karate at
  s = 0.3: 30 edges, against 54 with the default). The default,
  ``convention="satuluri"``, is unchanged (#59).

*Bipartite and hypergraph methods*

- Hypergraph module: the parameter-free MDL hypergraph backbone (Kirkley et
  al., 2026) with ``"edge"``, ``"node"``, and ``"auto"`` optimizers;
  statistically validated hypergraphs and cores (SVH/SVC); maximal
  hyperedges, order filtering, s-components, and intersection graphs.
- New :func:`~nx_backbone.local_mdl_hypergraph_backbone`: the local
  MDL hypergraph backbone of Kirkley et al. (2026, Appendix E). It finds the
  MDL backbone of each node's neighborhood separately and combines them with
  the ``"union"``, ``"majority"`` (default), or ``"all"`` rule.
  :class:`~nx_backbone.HypergraphBackbone` gains ``n_hyperedges``,
  ``aggregation``, ``local_backbones``, and ``local_description_lengths``
  (#24).
- Backbone 3.0 parity: multiple-testing correction
  (:func:`~nx_backbone.adjust_pvalues`, ``threshold_filter(mtc=...)``),
  signed backbones (``signed=True``), and SDSM-EC edge constraints.
- ``backbone_from_projection(mtc=...)``; ``sdsm(pvalue_method=...)``;
  ``fdsm(burn_in=..., thin=...)``; ``bicm(tol=..., max_iter=...)``.
- ``backbone_from_projection(missing_as_zero=False)`` tests only the agent
  pairs that co-occur, as R ``backbone`` does by default. Pairs that never
  co-occur are not counted by ``mtc`` and are never retained, even as
  significantly weak with ``signed=True``. The default, ``True``, is unchanged
  and tests every pair, like R's ``missing_as_zero = TRUE``. The reference
  tests check both settings against R on Davis Southern Women, where they
  give different backbones in 13 of 48 settings at alpha = 0.06, 0.6 and
  0.8; at 0.05 none differs (#59).
- ``hyper_projection(newman=True)`` / ``projection="newman"`` gives Newman's
  :math:`1/(d(z)-1)` weighting, equal to
  ``nx.bipartite.collaboration_weighted_projected_graph``. The default
  hyperbolic weight, :math:`1/d(z)`, is unchanged and follows Coscia & Rossi
  (2019). Projection citations are corrected to Coscia & Rossi (2019,
  arXiv:1906.09081) (#13).

*Inputs and interoperability*

- New :func:`~nx_backbone.to_graph` converts a NumPy or SciPy sparse
  adjacency matrix (with ``nodelist`` and ``directed``) or a pandas edge-list
  ``DataFrame`` (``source``/``target``/``weight`` columns) to a graph with
  NetworkX's own converters, refusing an asymmetric matrix for an undirected
  graph and duplicate edge-list rows. ``backbone``, ``backbone_from_weighted``
  and ``backbone_from_unweighted`` accept these inputs directly and give the
  same backbone as the graph path; ``nx.to_pandas_edgelist`` returns the
  scored edges as a ``DataFrame``. The individual scorers keep graph-only
  signatures (#20).
- Bipartite functions accept NumPy, SciPy sparse, or pandas incidence
  matrices with ``agent_labels``/``artifact_labels``, and ``agent_nodes`` is
  optional (#20, bipartite part).
- ``hypergraph_io``: ``hypergraph_to_bipartite``, the HIF interchange format,
  and adapters for xgi, HyperNetX, HypergraphX, and HAT.
- The hypergraph adapters carry weights: ``to_xgi``, ``to_hypernetx``,
  ``to_hypergraphx``, and ``to_hat`` take ``weights=``, and the ``from_*``
  functions take ``return_weights=``. New extras ``[xgi]``, ``[hypernetx]``,
  ``[hypergraphx]``, ``[hat]``, and ``[interop]`` (all four) install the
  libraries; supported versions are in :doc:`install` (#15). Testing against
  the real libraries found and fixed these adapter bugs:

  - ``to_xgi`` failed on tuple node labels (xgi read a two-node hyperedge
    as a ``(members, edge_id)`` pair).
  - ``to_hat`` silently dropped repeated hyperedges (HAT's default
    ``compress=True``), and ``from_hat`` returned row indices instead of node
    labels. Labels now round-trip through ``H.nodes["Names"]``.
  - ``to_hypergraphx`` silently merged repeated hyperedges. It still merges
    them, since HypergraphX has no multi-edges, but now sums their weights,
    and it explains the ``TypeError`` raised for mixed-type node labels.
  - The HAT and HypergraphX HIF readers raised ``KeyError`` on
    ``write_hif`` output, which omitted the ``nodes`` and ``edges`` lists.
    ``write_hif`` now always writes both.
- ``multigraph_to_weighted(aggregate=...)``, which can sum, average, or take
  the max/min of parallel-edge weights.
- New module ``nx_backbone.temporal`` (first part of #67): temporal
  networks as snapshots (a dict or list of graphs), events (a multigraph
  with a ``time`` per edge), or spans (``start``/``end``, read as the
  half-open interval ``[start, end)``). :func:`~nx_backbone.temporal_form`
  detects the form; :func:`~nx_backbone.snapshots_from_events`,
  :func:`~nx_backbone.snapshots_from_spans`,
  :func:`~nx_backbone.events_from_snapshots`,
  :func:`~nx_backbone.spans_from_snapshots`,
  :func:`~nx_backbone.events_from_spans`,
  :func:`~nx_backbone.spans_from_events` and
  :func:`~nx_backbone.convert_temporal` convert between them, binning
  with ``freq=``/``origin=`` and combining weights with
  ``multigraph_to_weighted(aggregate=...)``. Snapshots to events or spans and
  back is lossless (empty snapshots, isolated nodes, and node, edge and graph
  attributes are kept in ``M.graph["temporal"]``). Numeric times and
  ``datetime`` times with ``timedelta`` steps need only NetworkX; frequency
  strings such as ``"1D"`` import pandas lazily. See
  :doc:`user_guide/temporal`.
- :func:`~nx_backbone.flatten_temporal` collapses snapshots, events or
  spans into one static weighted graph for the static backbone methods: one
  edge per node pair with the combined ``weight`` (``aggregate=`` sum, count,
  mean, max or min, or ``"duration"`` for spans, the length of the union of a
  pair's spans), ``n_obs``, ``first`` and ``last`` (and ``active_time`` for
  spans), optionally restricted to a half-open ``window=(t0, t1)``.
- :func:`~nx_backbone.from_event_table` and
  :func:`~nx_backbone.to_event_table` read and write pandas event (or
  span) tables, keeping duplicate rows as separate events (#70, pandas part).
- Temporal backbone scores, descriptive (no p-values), for any of the three
  forms (events and spans are binned with ``freq=``). Each returns one static
  graph, the union of the observed edges with score attributes and
  ``H.graph["temporal"]`` (method, input form, step times, ``n_steps``,
  ``freq``, ``origin``, parameters), so ``threshold_filter`` and the other
  filters apply. They count only an edge's *eligible* steps, those in which
  both endpoints are present: an absent edge is an observed zero there and
  unknown elsewhere, so a node that joins late is not penalized (#67).

  - :func:`~nx_backbone.observation_fraction`: ``obs_fraction``,
    ``n_obs``, ``n_eligible``, ``first_obs``, ``last_obs``; ``weight=`` and
    ``min_weight=`` count only heavier observations (#68).
  - :func:`~nx_backbone.persistence`: ``max_run``, ``mean_run``,
    ``n_runs`` and ``persistence``, the share of observed steps whose next
    eligible step is also observed; ``ineligible="break"`` lets unknown steps
    end a run (#68).
  - :func:`~nx_backbone.backbone_stability`: runs any static method
    (``disparity_filter``, ``lans_filter``, ...) on every step with the same
    cut and adds ``stability`` (``n_kept / n_eligible``), ``n_kept``,
    ``n_eligible``, ``first_kept``, ``last_kept``. The cut's attribute comes
    from the new ``describe.SCORE_KEYS`` registry (#69).
  - :func:`~nx_backbone.weight_trend` (needs numpy): ``weight_mean``,
    ``weight_std``, ``weight_cv``, ``weight_slope`` per step (and
    ``weight_slope_time`` per unit of numeric time), with an optional,
    descriptive slope p-value (SciPy) (#69).

  All but ``weight_trend`` work with NetworkX alone. ``describe_backbone``
  describes them, including the number of steps and the binning. New tutorial:
  :doc:`tutorials/temporal_backbones`; :ref:`temporal-eligibility` explains
  the eligible steps.
- New :func:`~nx_backbone.edge_persistence_hmm` (needs numpy): a
  two-state hidden Markov model of edge activity. Each edge switches between
  an inactive and an active state (transition probabilities ``a01`` and
  ``a10``) and is observed with a false-positive rate ``alpha`` and a miss
  rate ``beta``, all shared by the edges and fitted by Baum-Welch (EM) pooled
  over the edges, or fixed with ``params=``. The observations are, in each
  eligible step, the edge's presence (``observe="presence"``), whether a
  static method keeps it with ``backbone_stability``'s per-step cut
  (``observe="keep"``), or its p-value (``observe="pvalue"``: uniform when
  inactive, Beta(``a``, 1) when active, a modeling choice); ineligible steps
  carry no evidence. Exact forward-backward and Viterbi give per-edge
  ``hmm_posterior`` (a dict over the eligible steps), ``hmm_active_fraction``,
  ``hmm_score``, ``hmm_n_active`` and ``hmm_keep`` (active in at least
  ``min_steps`` steps); the fitted model is in ``H.graph["temporal"]["hmm"]``.
  ``alpha < 1 - beta`` is imposed by relabeling the states. ``hmm_score`` is
  a persistence-smoothed membership score, not a p-value. The temporal
  tutorial compares it with ``persistence`` (#73).
- ``edge_persistence_hmm`` records two diagnostics in
  ``H.graph["temporal"]["hmm"]``: ``n_active_steps``, the number of eligible
  steps the most likely state paths mark active, and
  ``unobserved_active_share``, the share of them in which the edge was not
  observed. Because the parameters are pooled over the edges, a mix of
  persistent and randomly flickering edges can be fitted with a large miss
  rate and slow switching, which gives the flickering edges more active
  steps than the persistent ones. A large share flags this. The Notes
  explain the trade-off and when to fix ``beta`` with ``params=``. A Beta
  prior on ``alpha`` and ``beta`` (MAP-EM) was evaluated on planted-truth
  simulations and not adopted. No fitted values change (#112).
- New :func:`~nx_backbone.kalman_backbone` (needs numpy and SciPy), a
  novel adaptation of the Kalman filter and Rauch-Tung-Striebel smoother to
  backboning (#72). It runs a static significance test (``disparity_filter``
  or ``glab_filter``; discrete tests such as ``noise_corrected_filter`` with
  ``discrete="raw"``) on every step, scoring
  eligible absent edges as weight 0 with ``missing_as_zero=True``, turns the
  p-values into probit scores, and smooths each edge's series with a
  local-level model (``mode="smoother"`` or the online ``"filter"``; unknown
  steps and unequal spacing are handled exactly). Per-step p-values use the
  exact null distribution of the smoothed level; the edge-level
  ``kalman_pvalue`` tests the largest smoothed z-score over the steps against
  a null simulated once per missingness pattern (``n_sim=``, ``seed=``). The
  process variance comes from ``q=``, ``half_life=`` (in steps) or a pooled
  maximum likelihood fit, recorded in ``H.graph["temporal"]["kalman"]``. Each
  edge also gets ``kalman_score``, ``kalman_n_obs`` and the per-step dicts
  ``kalman_pvalues``, ``kalman_levels`` and ``kalman_innovations``;
  :func:`~nx_backbone.kalman_snapshots` expands them into per-step
  graphs. Methods with discrete p-values (LANS, ECM, the marginal likelihood
  filter, Pólya, GloSS) raise unless ``discrete="raw"`` (valid but
  conservative), because none reports the ``P(X > x)`` that a mid-p transform
  needs. The disparity filter and GLAB give an edge the smaller of two
  endpoint p-values, which smoothing would turn into many false positives;
  the default ``sidak=True`` corrects for that, which keeps their smoothed
  tests valid but conservative. The docstring documents the risks: temporal
  leakage, autocorrelated confounders, and multiple testing over edges and
  steps.

*Reporting and documentation*

- New :func:`~nx_backbone.describe_backbone`: methods-section text and
  citations for a backbone, in text, Markdown, or BibTeX; the counterpart of
  Backbone 3.0's ``narrative`` (#23). It is backed by one method-to-BibTeX
  registry that covers every public scorer, and a test enforces that coverage.
- New tutorial, "Validating a backbone": multiple-testing correction,
  ``compare_backbones``, consensus, signed backbones, and reporting (#27).
- New narrative tutorial, "From a hairball to a backbone, end to end", the
  "Start here" entry point linked from the home page, the quick start, the
  tutorials index, and the statistical, filters, measures and describe API
  pages. A worked case study on Les Misérables and a seeded, simulated
  collaboration network with planted departments: why a global weight cut
  fails, scoring versus filtering and the disparity filter's null model for
  one node, choosing alpha with Bonferroni and Benjamini-Hochberg
  corrections, four backbones compared in small multiples with
  ``compare_backbones``, robustness to alpha and to the method
  (``consensus_backbone``), a signed backbone, and ``describe_backbone``
  output. It is a Sphinx-Gallery example, so its nine figures (light and dark
  variants, in the shared figure style) and every number are computed when
  the docs are built, and hidden checks fail the build if a claim in the
  text stops holding. The tutorials index is reorganized into "Start here",
  "By network type", and "Going further" (#89, #96).
- New narrative tutorial, "Structural and proximity backbones", executed in
  the example gallery with eight figures: what spanning trees, the PMFG, the
  metric and ultrametric backbones, salience, the h-backbone and the doubly
  stochastic filter guarantee (checked at build time) against the disparity
  filter; weights as strengths or distances; ties and which methods still
  depend on input order; proximity scores and sparsifiers for unweighted
  graphs, including ``lspar(convention="r")``; and Sinkhorn-Knopp convergence
  with ``smoothing=`` (#91).
- Added ``CITATION.cff``.

Changed
~~~~~~~

**Renamed (breaking)**

- The package is now **nx-backbone**: install it with
  ``pip install nx-backbone`` and import it as ``import nx_backbone``. The
  repository moved to `brianckeegan/nx-backbone
  <https://github.com/brianckeegan/nx-backbone>`_, and the documentation to
  https://www.brianckeegan.com/nx-backbone/. This is a clean break: there is
  no ``networkx_backbone`` alias, so ``import networkx_backbone`` fails once
  the old package is uninstalled. The old ``networkx-backbone`` project on
  PyPI is not updated.
- To migrate, replace the distribution and the imports::

      pip uninstall networkx-backbone
      pip install nx-backbone
      # then, in your code:
      #   import networkx_backbone as nb  ->  import nx_backbone as nb
      #   from networkx_backbone import ...  ->  from nx_backbone import ...

  Function names, arguments and edge attributes are unchanged by the rename.
  The BibTeX key that :func:`~nx_backbone.describe_backbone` writes is now
  ``keegan_nx_backbone``.

**Supported versions (breaking)**

- Requires **Python 3.12 or newer** and **NetworkX 3.4 or newer**, matching
  NetworkX's own support window. The optional dependency minimums now match
  NetworkX's too: NumPy 2.2, SciPy 1.15, Matplotlib 3.10. A CI job tests
  these minimums exactly.

**API conventions (NetworkX compatibility)**

- Every scorer raises ``NetworkXNotImplemented`` for multigraphs (use
  :func:`~nx_backbone.multigraph_to_weighted` first), and
  ``NetworkXError`` for missing, non-positive, NaN, or infinite weights.
- Bipartite functions accept generators for ``agent_nodes``, reject agent sets
  that are not one side of the bipartition, and raise ``AmbiguousSolution``
  when the partition cannot be inferred.
- Filters keep graph, node, and edge attributes and multigraph keys.
  ``fraction_filter`` ignores unscored elements, and ``consensus_backbone``
  works with node labels of mixed types and returns edges in a deterministic
  order.
- Functions that used a hardcoded ``seed=42`` now default to ``seed=None``,
  following NetworkX. Pass a seed for reproducible results.
- The graph-in, graph-out functions (statistical, structural, proximity,
  hybrid, and unweighted methods, ``multigraph_to_weighted``, and the
  threshold, fraction, and boolean filters) are dispatchable through
  ``nx._dispatchable``: they accept ``backend=`` and follow
  ``nx.config.backend_priority``, under dispatch names prefixed with
  ``backbone_`` so they cannot clash with NetworkX's own (two would have:
  ``adamic_adar_index`` and ``resource_allocation_index``). A new
  :doc:`user_guide/backends` guide shows how to use backends and records
  nx-parallel timings for the shortest-path methods. Bipartite, hypergraph,
  measure, and conversion functions are not dispatchable, since they take
  matrices or hyperedge lists or return numbers. The ``RuntimeWarning`` of
  ``ecm_filter`` and ``polya_filter`` now points at the caller's line (#19).
- SDSM-EC constraints that contradict the data (a ``required`` pair that is
  not an edge of ``B``, a ``prohibited`` pair that is) are now ignored with one
  ``RuntimeWarning`` per call, pointing at the caller's line, that counts and
  lists them, instead of raising ``NetworkXError``. This applies to ``sdsm``,
  ``backbone_from_projection`` and ``backbone``. Pairs naming nodes that are
  not an ``(agent, artifact)`` pair of ``B`` still raise, and so does a pair
  listed as both required and prohibited. When no constraint remains (all
  ignored, or empty lists), the p-values equal those of the unconstrained
  SDSM exactly. R ``backbone`` 3.0.4 codes constraints as cell values of the
  incidence matrix, so a constraint there replaces the observed value instead.

**Performance**

- Bipartite projections and null models use sparse incidence matrices and
  score agent pairs in row blocks, and ``backbone_from_projection`` builds
  edges only for significant pairs. On a 3000x800 projection this cuts run
  time from 40-76 s to under 2 s and peak memory from 2.2 GB to 0.23 GB;
  results are unchanged (#30).
- Exact SDSM tails truncate each Poisson-binomial convolution at the
  largest co-occurrence that can be observed (the smaller agent degree, or
  the observed count with edge constraints), which keeps every probability
  exact: the mass above the cut is accumulated as it crosses it. Building
  the tail tables is 8-60x faster (2000 x 2000 at density 0.01: 5.3 s ->
  0.18 s; 5000 x 5000 at 0.002: 19.7 s -> 0.35 s) (#108).
- Vectorized ``sdsm``/``fixed*``/``fdsm`` (``sdsm`` on 400x300: 6.4 s ->
  0.36 s); MDL ``"node"`` optimizer with a lazy heap (m = 2000: 8.3 s ->
  0.47 s); vectorized SVC p-values.
- ``ecm_filter`` fits the ECM over classes of nodes with the same degree and
  strength (out- and in-degree and strength for directed graphs), which is
  exact. Pair sums are computed in chunks, and the dense Newton polish is
  replaced by damped Newton steps (Newton-CG for large problems). On a
  2,000-node Barabási-Albert graph the fit drops from about 90 s and 600 MB
  to under 2 s and 50 MB; 20,000 nodes take about 16 s and 300 MB (about
  90 s for a directed version, which has 10,660 classes). The fit
  now also converges on directed graphs where the old solver stopped short,
  and nodes whose links all have weight 1 get the exact :math:`y_i = 0`.
  P-values on Les Misérables agree with the old solver to about 1e-8
  (#21).

**Infrastructure and documentation**

- New narrative tutorial, "Hypergraph backbones: keeping the groups that
  matter", a Sphinx-Gallery example executed at build time on the Davis
  Southern Women events and a synthetic meeting log. It covers what the
  pairwise projection loses, the MDL backbone's description-length
  trade-off and its optimizers, the local MDL aggregation rules, the
  statistically validated hypergraphs and cores, the structural helpers, and
  a HIF round trip, with six figures in light and dark variants. It is
  listed under "By network type" in the tutorials index and linked from the
  hypergraph API page and the how-to tutorial (#93, #96).
- A shared figure style for the docs, ``docs/_figures/style.py`` (docs only,
  not library API): color tokens checked with a palette validator against the
  docs theme's light and dark backgrounds (kept and removed edges, positive
  and negative edges, a one-hue ramp for scores, eight categorical colors in a
  fixed order), matplotlib defaults, a cached layout per dataset, a helper
  that draws a backbone over its original graph with a legend and the counts,
  and helpers that save light and dark variants and write the reST that shows
  the one matching the reader's theme. Sphinx-Gallery examples start from
  this style (#88, #96).
- Two narrative guides, executed when the docs are built (#95): *Coming from
  R backbone or netbone* maps each R ``backbone`` 3.0 and netbone function to
  nx-backbone, checks the four convention switches against the R
  fixtures, and reproduces R's fixed row backbone of the Davis Southern Women
  p-value by p-value; *Scaling up to large networks* covers sparse inputs,
  cost classes with run times measured at build time, the ECM solver's
  degree-strength classes, and the committed nx-parallel timings.
- The method gallery on the API pages is regenerated and redesigned. The
  images committed for 0.2.0 showed pre-fix results (the ECM image kept
  nearly every edge, where the fixed ECM keeps 72 of 254). The gallery is now
  generated on every docs build by ``scripts/generate_visualizations.py`` into
  the gitignored ``docs/_gallery/``; no gallery image is committed any more,
  and the build fails when a public method has no figure. Each figure draws the
  backbone over its original graph (kept edges in blue, removed edges faint),
  in one layout per dataset, under the method's own name, with a legend, light
  and dark variants, and the edges and nodes kept in the caption and alt text.
  New figures cover ``polya_filter``, ``gloss_filter``, a signed backbone
  (``fixedrow(signed=True)``, negative edges dashed), the MDL hypergraph
  backbones on Davis Southern Women as a hypergraph, and the temporal scores
  (including ``edge_persistence_hmm``) on the temporal tutorial's snapshots. The graph comparison example
  now draws the statistical and structural methods as small multiples, with a
  bar chart of the edges each keeps. The "Generate Visualization Gallery"
  workflow became a strict docs build on pull requests, and the deploy
  workflow no longer runs a separate gallery step. Generating the gallery
  takes about 15 s; with the lighter comparison example, a full docs build
  takes about 35 s instead of about 27 s (#88).
- New narrative tutorial, *Statistical null models side by side*: the seven
  statistical scorers on Les Misérables, with figures of p-value against
  weight, backbone overlap (checked against the hierarchy reported by Yassin
  et al., 2025), the KS distances of each backbone, the disparity filter's
  ``a=``, the count models' ``unit=``, ``transform_weights``, and signed
  backbones with the R tie convention. It is executed at build time (#90,
  #96).
- A narrative tutorial, *Bipartite projections and their backbones*, executed
  when the docs are built: two-mode data and why the raw projection
  overstates ties, the five projection weights, the five null models compared
  against the FDSM, the FDSM p-value floor and multiple testing, signed
  backbones, SDSM-EC constraints (including contradictory ones), a check
  against R ``backbone`` with ``missing_as_zero``, and sparse incidence
  input, with seven figures in light and dark variants. It is listed under
  "By network type" in the tutorials index (#92, #96).
- New narrative tutorial, *Temporal backbones, from snapshots to
  smoothing*: snapshots, events and spans and binning with ``freq=``;
  ``flatten_temporal`` by count and by duration, and what a static backbone
  of the flattened graph misses; observation fraction, persistence and
  backbone stability on a persistent block among random flicker; the Kalman
  backbone on a planted rising block (smoother against filter, the
  edge-level test, the Šidák correction and temporal leakage); the
  persistence HMM's posterior against raw presence; and a table for choosing
  among them. Five figures, executed at build time; it is listed under "By
  network type" in the tutorials index (#94, #96).
- The structural and proximity and the hypergraph tutorials no longer embed
  their figures in the page as base64 data: the figures are written at build
  time to the gitignored ``docs/_static/example_figures/`` and linked, and
  load lazily, so a reader fetches only the variant (light or dark) on
  screen. The three dense network drawings of the structural tutorial are
  PNG; the charts stay SVG. The pages shrink from 3.9 MB and 1.5 MB of HTML
  to 0.4 MB and 0.2 MB, both tutorials get a real gallery thumbnail, and the
  structural tutorial's captions, which the theme hid in light mode, show
  again (#96).
- The public API and the ``HypergraphBackbone``/``ValidatedHypergraph``
  result classes have type annotations, and the package ships a ``py.typed``
  marker (PEP 561), so mypy and pyright check calls into it. Functions whose
  return type depends on a flag (``bicm(return_labels=...)``,
  ``read_hif``/``from_*`` with ``return_weights=...``,
  ``compare_graphs(return_diff=...)``) have overloads. The decorators
  (``not_implemented_for``, ``py_random_state``, the backend dispatcher) are
  typed so they keep each signature, and dispatchable functions also accept
  ``backend=...``. NumPy, SciPy, pandas,
  and Matplotlib types are imported only for type checking, so the core
  package still needs only NetworkX at runtime. A new CI job runs
  non-strict mypy with the ``types-networkx`` stubs; the new ``typing`` extra
  pins both. The API pages keep plain signatures
  (``autodoc_typehints = "none"``); the docstrings still give the types. No
  behavior changes (#18).
- The roadmap page opens with a "Roadmap at a glance" section: a stacked bar
  chart of item status per section, a network map of sections and their items
  colored by status, and the same counts as a table. ``scripts/roadmap_figures.py``
  generates them from ``docs/roadmap.rst`` on every docs build, in light and dark
  variants, so they always match the page (#56).
- Docstrings are validated by the Sphinx build and by a new ``numpydoc lint``
  CI step. The checks are GL06, GL08, SS01, PR01, PR02, PR03, RT01, and EX01,
  configured in ``[tool.numpydoc_validation]``. numpydoc alone now renders
  docstrings; ``sphinx.ext.napoleon`` was removed (#17).
- The Les Misérables benchmark table is computed at docs build time from
  ``benchmarks/benchmarks/les_miserables.py``, the same definitions whose
  counts the tests pin (#28).
- An asv benchmark suite in ``benchmarks/`` covers the statistical, bipartite,
  MDL and SVH/SVC hypergraph, and shortest-path methods. It comes with a
  ``benchmark`` extra and a manually triggered Benchmarks workflow (#22).
- Cross-implementation reference tests (``tests/test_reference_implementations.py``)
  compare p-values and backbones with R ``backbone`` 3.0.4 and netbone 0.2.3
  on Les Misérables, the karate club, and Davis Southern Women, using JSON
  fixtures written by ``scripts/make_reference_fixtures.R`` and
  ``scripts/make_netbone_fixtures.py`` (no R or netbone needed to run them).
  Disparity, MLF, LANS (one-tailed), BiCM, SDSM (RNA), fixed fill, fixed row,
  ``p.adjust``, local degree, metric and ultrametric backbones match exactly.
  SDSM on Davis finds no significant pair at alpha = 0.05 in R either
  (smallest p-value 0.097 in R, 0.088 here with the exact tail), and FDSM finds
  the same 5 pairs. Documented differences: signed disparity and LANS lower
  tails, ``lspar`` conventions, ``global`` threshold strictness, ``mtc``
  counting non-co-occurring pairs, R's logistic-regression SDSM-EC fit, and
  netbone's noise-corrected total, GLAB
  and salience tie handling, h-bridge, and MLA. R's ``fdsm`` default draws
  samples with too few curveball trades on Davis, which biases its p-values
  upward by up to about 0.03 (#14).
- The ``multiple_linkage_analysis`` documentation no longer says
  ``method="lans"`` reproduces netbone: netbone 0.2.3's ``mlam`` is a
  correlation-based fit that neither method reproduces (#14).
- A decision note (``docs/design/reference-conventions.md``) covers the 14
  documented convention differences from R ``backbone`` and netbone. It
  measures each on Les Misérables, the karate club, and Davis Southern Women
  and recommends whether to keep ours, match the reference, or add an option.
  The R fixture gains ``lspar`` backbones for Les Misérables and Davis
  backbones at alphas where the ``mtc`` scope matters; every existing fixture
  value is unchanged. The ``multiple_linkage_analysis`` Notes now compare
  netbone's 134 Les Misérables links with the default's 205 (223 was the
  ``deviation="profile"`` count), and the ``global_threshold_filter`` Notes
  show how to reproduce R's strict threshold (#59).
- CI on every push and pull request: ruff lint and format checks, tests and
  doctests on Python 3.12-3.14, a job pinned to the oldest supported
  versions, and a NetworkX-only job that checks the optional dependencies
  stay optional. Test coverage is 97%.
- A CI job (and a step in the oldest-versions job) runs the dispatch tests
  (``tests/test_dispatch.py`` and ``tests/test_api_contract.py``, which call
  every dispatchable function) under NetworkX's dispatch test harness,
  ``NETWORKX_TEST_BACKEND=nx_loopback``, which checks that every dispatchable
  call gives the same result through a backend as without one (#19). The
  whole suite also passes under the harness.
- The test suite was condensed from 1,732 to 804 collected tests (with
  doctests) at unchanged line and branch coverage: sweeps over a registry
  (every method, style, scorer or dispatchable function) are one test per
  axis whose failure message names every failing case, and duplicated tests
  were merged. Doctests and coverage run on one Python version in CI.
- An "Interop" workflow (pull requests, weekly, and on demand) installs
  ``.[interop,test]`` and runs ``pytest -m interop``: round trips of
  hyperedges, weights, and node labels through the real xgi, HyperNetX,
  HypergraphX, and HAT, and HIF exchange with each library's own reader and
  writer. It is a separate, non-required workflow, so an upstream release
  cannot block unrelated pull requests (#15).
- A coverage evaluation of the 15 methods compared by Yassin et al. (2025)
  (``docs/design/yassin-2025-coverage.md``). The package covered 13 of them;
  the two it lacked, the Pólya urn and GloSS filters, were then added (#42,
  #43). The evaluation also notes where the covered methods behave
  differently from ``netbone`` (#29).
- The PyPI workflow builds from the release tag with its full history and
  fails unless the wheel and sdist carry the tag's version; manual runs no
  longer upload (they had published ``0.2.0.post1.dev9``). The conda recipe
  takes its version from the tag instead of a hardcoded 0.1.0. The
  ``Development Status`` classifier is now ``4 - Beta`` (#16).
- New :ref:`roadmap`; full numpydoc sections for the bipartite, hypergraph,
  and structural APIs; corrected citations (Van Nuffel, 2007; Lü et
  al., 2009; Lindner et al., 2015); the docs version is taken from the package
  metadata.

Fixed
~~~~~

The Les Misérables counts below are edges kept at the documented threshold.
Davis counts are significant woman-woman pairs at alpha = 0.05.

- ``doubly_stochastic_filter``: when Sinkhorn-Knopp does not converge,
  ``ds_weight`` depended on the orientation in which each edge was stored,
  and so on node insertion order (by up to 0.86 on Les Misérables). It is now
  the symmetric scaling :math:`\sqrt{D_{uv} D_{vu}}`, which equals the doubly
  stochastic limit whenever the iteration converges. On Les Misérables (no
  convergence) ``ds_keep`` now keeps 187 of 254 edges instead of 220 (#54).
- ``strongest_n_ties`` keeps ties together: each node selects every edge
  whose weight is at least its *n*-th largest weight, so a node can select
  more than *n* edges. Before, ties at the cutoff were broken by adjacency
  order, so ``G`` and ``G.copy()`` could give different backbones (on Les
  Misérables at ``n=2`` they differed in 23 edges). The result now depends only
  on the weights, as for ``lspar``/``local_degree``; on an unweighted graph
  every edge is kept. Les Misérables: 69 -> 108 edges (``n=1``), 113 -> 146
  (``n=2``), 146 -> 165 (``n=3``) (#60).
- ``global_sparsification`` and ``edge_betweenness_filter`` break ties by the
  sorted string form of an undirected edge's endpoints, so the result no
  longer depends on how each edge is stored (which follows node insertion
  order). Edge counts are unchanged; on Les Misérables at ``s=0.5``, 5
  (global sparsification) and 6 (edge betweenness) of the 127 kept edges
  swap for other edges tied with them (#60).
- ``noise_corrected_filter`` now implements the published Bayesian
  noise-corrected backbone (Coscia & Neffke, 2017). Its scores and standard
  deviations match the authors' reference code exactly. ``nc_score`` is the
  transformed lift, in (-1, 1), with new ``nc_sdev`` and ``nc_pvalue``
  attributes. Keep edges with ``nc_score > 1.64 * nc_sdev`` or
  ``nc_pvalue < 0.05``; thresholding ``nc_score`` at 2.0 now keeps nothing.
  The old z-score is available as ``method="zscore"``. Les Misérables: 98 ->
  195 edges (#9); see the next entry for the p-value.
- ``noise_corrected_filter``: ``nc_pvalue`` is now, by default, the exact
  binomial tail :math:`P(X \geq n_{ij})` of the method's null model,
  :math:`X \sim B(n_{..}, n_{i.} n_{.j} / n_{..}^2)` (the p-value of the
  paper's footnote 2), computed with the regularized incomplete beta
  function so that non-integer counts are not rounded. The previous
  ``nc_pvalue``, the normal tail of ``nc_score / nc_sdev`` (the paper's
  ``delta`` rule read as a z-test), is ``pvalue_method="delta"``. The
  ``delta`` rule divides the score by a standard deviation evaluated at the
  observed weight through a transform that flattens as the lift grows, so
  the ratio has no bound: on ``gnm_random_graph(30, 40, seed=1)`` with unit
  weights all 40 edges had p ≈ 1e-65 (median) and 4 are now below 0.05
  (median 0.12). On simulated graphs from the model's own null (2,000 unit
  interactions among 50 nodes, 20 seeds), the share of ``nc_pvalue < 0.05``
  was 0.24 (undirected) and 0.34 (directed) before and is 0.047 and 0.051
  now. ``nc_score`` and ``nc_sdev`` are unchanged. On a directed graph with
  integer weights the default p-values equal ``marginal_likelihood_filter``'s;
  on Les Misérables and the karate club the two keep the same edges.
  ``kalman_backbone`` now treats the default noise-corrected p-values as
  discrete (``discrete="raw"`` is needed). Les Misérables: 195 -> 126 edges
  (``unit=0.1``: 222 -> 215); karate club: 68 -> 39 (#105).
- ``multiple_linkage_analysis`` now fits each node's sorted weights to ideal
  dominance distributions by default (``method="dominance"``; Van Nuffel,
  2007, after Weaver, 1954) and adds ``mla_rank``. The previous LANS
  threshold is ``method="lans"``. The fit is the
  coefficient of determination over the zero-padded profile, as restated by
  Van Nuffel, Derudder & Witlox (2010), whose Table 1 the tests reproduce; a
  new ``deviation=`` keyword also offers ``"profile"`` (whole-profile squared
  deviation, the measure used earlier in this development cycle) and
  ``"weaver"`` (Weaver's variance over the candidate links). Les Misérables:
  109 -> 205 edges (``"profile"``: 223, ``"weaver"``: 253) (#10).
- ``sparsify(umst=True)`` now adds the union of all minimum spanning trees
  (Hamann et al., 2016) instead of one arbitrary spanning forest, so tied
  scores no longer make the result depend on node order (#32). The union is
  added whenever ``umst=True``, not only when filtering split a component.
- ``ecm_filter``: the solver never converged and every p-value was about 0,
  so every edge was kept (254 of 254). It now fits the ECM by maximum
  likelihood and uses the correct geometric tail; it keeps 72 edges and warns
  if the fit does not converge.
- ``marginal_likelihood_filter``: now uses Dianati's null,
  :math:`B(T, s_is_j/2T^2)`. The old formula depended on the order nodes were
  added. Les Misérables: 70 -> 126 edges.
- ``glab_filter``: now uses per-node shortest-path involvement and
  :math:`(1-I_{ij})^{(k_i-1)^c}` (Zhang et al., 2014) instead of global edge
  betweenness. Les Misérables: 5 -> 56 edges.
- ``disparity_filter``: the p-value is now :math:`(1 - p_{ij})^{k_i - 1}`
  (Serrano et al., 2009). Versions 0.1.0 and 0.2.0 computed
  :math:`1 - (k_i - 1)(1 - p_{ij})^{k_i - 2}`, the integrand of the paper's
  formula in place of its integral, so almost every edge looked significant.
  Les Misérables: 247 -> 9 edges. On directed graphs it also tests the
  target's incoming links.
- ``lans_filter`` on directed graphs also tests the target's incoming links
  (#11, contributed by @bfs2021 in #34).
- ``lans_filter(signed=True)``: the lower tail is now ``#{weights < w} / k``,
  the mirror image of the upper tail ``#{weights > w} / k``, as in R
  ``backbone`` 3.0.4. It was the empirical CDF ``#{weights <= w} / k``, which
  counts the link itself and is never below ``1 / k``, so a link could be
  significantly weak only at a node of degree above 40 (at alpha = 0.05). The
  two-sided p-values now equal R's. The one-tailed ``lans_pvalue`` is
  unchanged. Les Misérables signed backbone at alpha = 0.05: 108 positive / 0
  negative -> 108 positive / 86 negative (R: 68 / 126, the difference being
  40 ties, whose sign the next entry matches); karate: 45 / 0 -> 45 / 25
  (#58).
- Signed backbones sign an edge whose upper and lower tail p-values are
  exactly equal ``-1``, as R ``backbone`` 3.0.4 does (its ``.retain`` takes
  ``upper < lower`` as positive, in both its weighted and bipartite models);
  it was ``+1``. The rule is the same for every signed scorer
  (``disparity_filter``, ``marginal_likelihood_filter``, ``lans_filter``,
  ``ecm_filter``, ``noise_corrected_filter``, ``sdsm``, ``fdsm``,
  ``fixedfill``, ``fixedrow``, ``fixedcol`` and the ``backbone_from_*``
  wrappers). Two-sided p-values do not change. Only LANS ties are
  significant on the reference data, so only LANS backbones change, and its
  signed backbones now equal R's for every ``mtc``: Les Misérables at
  alpha = 0.05, 108 positive / 86 negative -> 68 / 126; karate, 45 / 25 ->
  30 / 40. In every other model a tie needs both tails of at least 0.5
  (two-sided p-value 1), so only the ``sign`` attribute of untestable or
  non-significant edges changes, for example ECM self-loops and, under the
  disparity filter, edges between two degree-1 nodes. Ties are now equal by
  construction rather than by floating-point rounding:
  ``noise_corrected_filter`` signs by the statistic, so only a score of
  exactly 0 is a tie, and ``fixedrow`` makes the two tails of a symmetric
  hypergeometric null observed at its mean exactly equal and no longer
  depends on the order of the two agents. Davis ``fixedrow``: all 7 such
  pairs are now ``-1`` (6 were ``+1``) (#59).
- ``bicm``/``sdsm``: the BiCM is now actually fitted rather than
  approximated with Chung-Lu, and p-values use exact Poisson-binomial tails
  (or RNA). SDSM-EC refits on the free cells. Davis: 3 -> 0 pairs.
- ``sdsm`` (and ``backbone_from_projection(method="sdsm")``):
  ``pvalue_method="auto"`` now computes exact Poisson-binomial tails whenever
  that is affordable, instead of switching to the refined normal
  approximation (RNA) above 200 artifacts. The RNA's far upper tail is
  anti-conservative when a pair's expected co-occurrence is small, as on
  sparse data. On a 2000 x 500 pure-noise matrix of density 0.01, the
  smallest p-value goes from 5.7e-37 to 3.9e-05 and Benjamini-Hochberg at
  0.05 keeps 1,498 -> 0 pairs. Under SDSM's own null (600 x 300, density
  0.01) the share of p-values below 1e-4 goes from 7.2e-04 to 1.1e-06. When
  exact tails would be too costly, ``"auto"`` keeps them for the pairs of
  degree classes with the smallest expected co-occurrence, uses the RNA for
  the rest and warns. ``pvalue_method="rna"`` is unchanged and still matches
  R ``backbone``. Davis and other inputs with at most 200 artifacts were
  already exact; their p-values change only in the last bits (#108).
- ``fdsm``: the null now preserves degrees (a curveball chain; previously
  197 of 200 samples broke the margins), and p-values are
  ``(count + 1) / (trials + 1)``. Davis: about 10 -> 5 pairs.
- ``fixedfill`` and ``fixedcol`` use their exact null distributions.
- ``backbone_from_projection`` and ``backbone()`` now threshold ``sdsm`` and
  ``fdsm`` at ``alpha``, as they already did for the other models.
- ``lspar``/``sparsify`` and ``local_degree``: each node ranks its own edges
  (Satuluri et al., 2011; Lindner et al., 2015), and ties are kept together.
  Les Misérables: 136 -> 174 (LSpar) and 135 -> 91 (local degree).
- ``h_backbone`` follows Zhang et al. (2018): unweighted betweenness on the
  full graph, normalized by N. When h = 0 no edges are kept. Les Misérables:
  22 -> 18.
- ``high_salience_skeleton`` splits credit among tied shortest paths, so
  saliences sum to n - 1.
- ``metric_backbone`` uses a relative tolerance; ``ultrametric_backbone`` no
  longer crashes on self-loops.
- Proximity indices exclude self-loops from neighborhoods and use out-degree
  for directed graphs.
- ``doubly_stochastic_filter`` warns when Sinkhorn-Knopp does not converge and
  no longer accepts a loose convergence check.
- ``reachability`` counts directed reachability correctly;
  ``compare_backbones`` forwards ``weight`` to every measure that accepts it.
- ``adjust_pvalues`` keeps NaN as NaN and excludes it from the number of tests
  (as R's ``p.adjust`` does), instead of making it significant.

.. _version-0-2-0-2026-02-14:

0.2.0 - 2026-02-14
------------------

Tagged ``v0.2.0`` in git. PyPI has 0.1.0 and a development build
(``0.2.0.post1.dev9``), but no 0.2.0 release: ``pyproject.toml`` at the tag
still set ``version = "0.1.0"``, so the release workflow built 0.1.0 again,
and the development build came from a later manual run on ``main``.

Added
~~~~~

- New :mod:`~nx_backbone.visualization` module:
  :func:`~nx_backbone.graph_difference`,
  :func:`~nx_backbone.compare_graphs`, and
  :func:`~nx_backbone.save_graph_comparison` draw an original graph
  and its backbone side by side.
- A Sphinx-Gallery visual comparison gallery and score-then-filter examples
  in the documentation.

.. _version-0-1-0-initial-release:

0.1.0
-----

First public release of ``networkx-backbone``.

Added
~~~~~

- 47 backbone extraction functions across 8 modules
- Statistical methods: disparity filter, noise-corrected filter, marginal
  likelihood filter, ECM filter, LANS filter
- Structural methods: global threshold, strongest N ties, high salience
  skeleton, metric backbone, ultrametric backbone, doubly stochastic filter,
  h-backbone, modularity backbone, planar maximally filtered graph, maximum
  spanning tree backbone
- Proximity methods: neighborhood overlap, Jaccard, Dice, cosine, hub
  promoted/depressed indices, LHN local index, preferential attachment,
  Adamic-Adar, resource allocation, graph distance proximity, local path index
- Hybrid methods: GLAB filter
- Bipartite methods: SDSM, FDSM
- Unweighted sparsification: sparsify, LSpar, local degree
- Filtering utilities: threshold, fraction, boolean, consensus backbone
- Evaluation measures: node/edge/weight fractions, reachability, KS degree,
  KS weight, compare backbones
