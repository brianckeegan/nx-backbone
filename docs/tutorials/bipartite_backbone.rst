Backbones of Two-Mode (Bipartite) Networks
==========================================

Two senators sit on the same committee. That says something about them, but not much, if the committee has
twenty-five members and each of the two sits on ten committees. To find the pairs that share *more* than their
schedules explain is the main topic of this page.

Senators who sit on committees, or people who attend events, form a network with two
kinds of nodes (a :term:`two-mode network`). Decide first which nodes the backbone should
have:

.. flow-chart:: two-mode

Most of this page is about the first case. It links the nodes of one kind, the :term:`agents <agent>`, when they
share more of the other kind, the *artifacts*, than chance would give. Senators are agents here, and committees
artifacts. The narrative tutorial :doc:`/auto_examples/bipartite/plot_bipartite_projections` explains the reasons
behind the choices, with figures. The other cases are at the end: :ref:`two-mode-hierarchy` and
:ref:`two-mode-without-projection`.

The short way
-------------

This finds the pairs of United States senators who shared more committees than chance explains, from 2015 to 2026::

    import nx_backbone as nb

    B = nb.load_dataset("us_senators")
    senators = [n for n, side in B.nodes(data="bipartite") if side == 0]

    backbone = nb.backbone_from_projection(
        B, senators, method="sdsm", alpha=0.05, mtc="holm"
    )
    print(backbone.number_of_edges())

.. code-block:: none

    198

Of the 6,963 pairs of senators who shared a committee, 198 are left. For the others there is no
clear evidence that they share more than expected, given how many committees each senator
sat on and how large the committees were. ``mtc="holm"`` corrects for the number of pairs and makes even one false
edge unlikely (at most 5%).

The backbone links senators to senators. To link committees that share senators instead, pass the
committees: ``n for n, side in B.nodes(data="bipartite") if side == 1``. That is a different
network with other results; :ref:`dataset-sides` compares the two.

This is all that most analyses need, and ``"sdsm"`` is the method to start with. The rest of the page explains the
steps, the other null models, and what to do with large data. It uses a network that is small enough to check by
hand: 18 women in a town in the American South, and the 14 social events that they went to in the 1930s::

    import networkx as nx

    B = nx.davis_southern_women_graph()

    # The women are the agents, the events the artifacts
    women_nodes = [n for n, d in B.nodes(data=True) if d["bipartite"] == 0]
    event_nodes = [n for n, d in B.nodes(data=True) if d["bipartite"] == 1]

Weighted projections
--------------------

A projection links two women who went to the same event. Its weight should say how close they are, and there is more than
one way to count. If two women meet at a party with three guests, that says more than if they both go to one with
fourteen.

Coscia & Rossi (2019) compare four ways to weight a projection. All are built from the artifacts ``z`` that
two agents ``u`` and ``v`` share (``d`` is a degree):

- **simple**: the number of shared artifacts, ``|Γ(u) ∩ Γ(v)|`` (equal to
  ``nx.bipartite.weighted_projected_graph``);
- **hyper** (hyperbolic): ``Σ 1/d(z)``, so a small shared event counts for more
  than a large one;
- **ProbS**: the probability that a two-step random walk from ``u`` (to an
  artifact, then to an agent) ends at ``v``, ``(1/d(u)) Σ 1/d(z)``, averaged
  over the two directions;
- **YCN** (Yildirim & Coscia, 2014): the stationary flow ``π_u T_uv`` of that
  random walk. On a connected graph it equals the hyperbolic weight divided by
  the number of bipartite edges.

::

    G_simple = nb.simple_projection(B, women_nodes)
    G_hyper = nb.hyper_projection(B, women_nodes)
    G_probs = nb.probs_projection(B, women_nodes)  # symmetrized ProbS
    G_ycn = nb.ycn_projection(B, women_nodes)      # symmetrized YCN

    print("Simple edges:", G_simple.number_of_edges())
    print("Hyper edges:", G_hyper.number_of_edges())
    print("ProbS edges:", G_probs.number_of_edges())
    print("YCN edges:", G_ycn.number_of_edges())

.. code-block:: none

    Simple edges: 139
    Hyper edges: 139
    ProbS edges: 139
    YCN edges: 139

All four have the same edges, because two women are linked when they went to at least one event together. Here that is
nearly every pair. Only the weights differ.

.. page-figure:: bipartite_backbone/incidence-projection

Coscia & Rossi's hyperbolic weight discounts each artifact by ``d(z)``. Newman's
(2001) original collaboration weight discounts by ``d(z) - 1``, the number of
*other* co-authors, and is what NetworkX's
``nx.bipartite.collaboration_weighted_projected_graph`` computes. The two
differ on every Davis pair (Olivia and Sylvia: 1/12 versus 1/11), so pick one
deliberately::

    G_newman = nb.hyper_projection(B, women_nodes, newman=True)

You can also dispatch by name (``"simple"``, ``"hyper"``, ``"newman"``,
``"probs"``, ``"ycn"``), and pass ``directed=True`` for the asymmetric ProbS and
YCN scores::

    G = nb.bipartite_projection(B, women_nodes, method="probs")
    D = nb.bipartite_projection(B, women_nodes, method="probs", directed=True)

SDSM: Stochastic Degree Sequence Model
----------------------------------------

How the method decides, on a small example:

.. method-steps:: projection

Evelyn and Theresa went to eight events each, and seven of them were the same. To judge whether that is much, you need to know
how many they would share if nothing drew them together. The SDSM (Neal, 2014) imagines that every woman chooses her events at
random, but that active women still go to more events and popular events still get more guests. Under this null model it
computes the probability of sharing seven or more, exactly and without simulation (the number of shared events
has a Poisson-binomial distribution).

The function returns the full projection with ``"sdsm_pvalue"`` on each edge. With ``projection=`` you choose which
weights the edges get::

    H = nb.sdsm(B, agent_nodes=women_nodes, projection="hyper")
    backbone = nb.threshold_filter(H, "sdsm_pvalue", 0.05)
    print(backbone.number_of_edges())

.. code-block:: none

    0

No pair passes. The network is small and nearly all women met, so even sharing many events is no surprise: for Evelyn and
Theresa, the p-value is 0.19.

FDSM: Fixed Degree Sequence Model
-----------------------------------

In the SDSM, Evelyn goes to eight events *on average*, sometimes to more and sometimes to fewer. The FDSM (Neal et al., 2021) is
stricter: in every random network she goes to exactly eight. There is no formula for this, so the FDSM draws many such
networks and counts in how many of them the two women share as much as in the data. It also returns the full projection::

    H = nb.fdsm(B, agent_nodes=women_nodes, trials=1000, seed=42, projection="ycn")
    backbone = nb.threshold_filter(H, "fdsm_pvalue", 0.05)
    print(backbone.number_of_edges())

.. code-block:: none

    5

Five of the 153 pairs pass, without a correction for multiple tests. With one, for example
``mtc="bh"``, none does.

Additional null models
----------------------

Both models above respect how active each woman is *and* how popular each event is. Three simpler ones respect less.
The fixed-row model keeps only the degrees of the agents (here the women), the fixed-column model only those of the
artifacts (the events), and the fixed-fill model only the number of edges. Use them to compare with published results, or if you
have a reason to ignore one of the two::

    bb_fill = nb.fixedfill(B, women_nodes, alpha=0.05)
    bb_row = nb.fixedrow(B, women_nodes, alpha=0.05)
    bb_col = nb.fixedcol(B, women_nodes, alpha=0.05)

One function covers all of them, so you can change the null model without changing the rest of your code::

    bb = nb.backbone_from_projection(
        B,
        women_nodes,
        method="fixedrow",
        alpha=0.05,
        projection="probs",
    )

The wrapper scores every agent pair and returns only the edges significant at
``alpha``, for every ``method`` (including ``"sdsm"`` and ``"fdsm"``). Pass
``mtc`` to correct for the number of pairs tested, and ``signed=True`` to keep
significantly weak pairs too::

    bb = nb.backbone_from_projection(B, women_nodes, method="sdsm", alpha=0.05, mtc="bh")

Calling :func:`~nx_backbone.sdsm` or :func:`~nx_backbone.fdsm`
directly instead returns the full scored projection, so you can choose the
threshold yourself.

Comparing SDSM and FDSM
-------------------------

- **SDSM** needs no simulation, so it is fast and works well for large networks. It fits
  the bipartite configuration model (BiCM), in which the degrees hold on average rather than exactly, and then
  computes the exact probability of each number of shared artifacts.

  ``pvalue_method="rna"`` uses an approximation instead (the refined normal approximation, RNA), as R ``backbone``
  does. It matches R's p-values, but it is too small far out in the tail for pairs that should share very little, so on
  sparse data noise pairs can pass even a corrected test. The default ``"auto"`` uses it, with a warning, only for
  pairs whose exact probability would take too long.

- **FDSM** keeps the degrees exactly. It takes more time, because it has to draw networks: it starts from the
  data and swaps edges again and again (a *curveball* Markov chain, tuned with ``burn_in`` and ``thin``). P-values are
  ``(count + 1) / (trials + 1)``, so they are never exactly 0. Increase ``trials`` for more precise p-values (see
  *Monte Carlo resolution* below).

On the women, SDSM keeps no pair at 0.05 and FDSM keeps five, as shown above. The five have
SDSM p-values from 0.09 to 0.19. Degrees that hold only on average leave more to chance, so
on a network this small SDSM is the more cautious of the two.

Monte Carlo resolution
----------------------

If you draw 1,000 random networks and none of them reaches the observed value, you know that the p-value is small, but not
how small. No FDSM p-value can be below the **floor** ``1 / (trials + 1)`` (``2 / (trials + 1)`` with ``signed=True``).
:func:`~nx_backbone.fdsm` stores the floor and the number of trials on the graph. It also gives each pair its Monte Carlo
standard error and a 95% upper confidence bound on the exact p-value::

    H = nb.fdsm(B, agent_nodes=women_nodes, trials=1000, seed=42)
    print(f"floor with {H.graph['fdsm_trials']} trials: {H.graph['fdsm_pvalue_floor']:.4f}")
    u, v, d = min(H.edges(data=True), key=lambda e: e[2]["fdsm_pvalue"])
    print(f"smallest p-value: {d['fdsm_pvalue']:.4f}")
    print(f"error {d['fdsm_pvalue_se']:.4f}, upper bound {d['fdsm_pvalue_upper']:.4f}")

.. code-block:: none

    floor with 1000 trials: 0.0010
    smallest p-value: 0.0100
    error 0.0031, upper bound 0.0157

The floor matters once you correct for multiple tests. The 18 women form 153 pairs. Bonferroni multiplies each p-value by 153, so the
smallest possible one, 1/1,001, becomes 0.15, and no pair can pass at 0.05, whatever the data. In general, with ``m`` pairs:

- Bonferroni and Holm need about ``m / alpha`` trials before any pair can pass.
- Benjamini-Yekutieli needs about ``(ln m + 0.58) / alpha`` trials.
- Benjamini-Hochberg needs only ``1 / alpha``, but then the pairs at the floor pass or fail together.

:func:`~nx_backbone.backbone_from_projection`, :func:`~nx_backbone.backbone`
and :func:`~nx_backbone.threshold_filter` emit a ``RuntimeWarning`` when the
floor makes significance unreachable at your ``alpha`` and ``mtc``, and the
message gives the number of trials needed::

    nb.backbone_from_projection(
        B, women_nodes, method="fdsm", trials=1000, seed=42, alpha=0.05, mtc="holm"
    )
    # RuntimeWarning: fdsm: no pair can be significant, whatever the data: ...
    # Use at least trials=... for the floor to allow significance, ...

That number only makes it possible for a pair to pass. To decide reliably about the pairs close to the corrected threshold ``p*``
(``alpha / m`` for Bonferroni), use about ``100 / p*`` trials, which gives those p-values an error of about 10%, and trust a pair
if its ``fdsm_pvalue_upper`` passes as well. When that is too many, refine the
pairs at the floor (below), or use :func:`~nx_backbone.sdsm`, whose p-values have no floor. The narrative tutorial
:doc:`/auto_examples/bipartite/plot_bipartite_projections` shows the floor
on a planted-block matrix.

Refining p-values below the floor
---------------------------------

To measure a probability of one in a million by plain simulation, you would need many millions of networks. There is a shorter way.
Go there in steps: find networks in which the pair shares one event more than usual, start from those to find some with two more, and
so on, and multiply the probabilities of the steps. This is *adaptive multilevel splitting*, and ``refine="splitting"`` uses it to
estimate again the pairs whose Monte Carlo count is at most ``refine_max_count`` (default 2), which includes every pair at the floor.
It follows ``refine_particles`` networks at a time (default 1,000). The cost grows with ``log(1 / p)`` rather than ``1 / p``.
With 1,000 trials no pair of women is that close to the floor, so this example draws only 100::

    H = nb.fdsm(B, agent_nodes=women_nodes, trials=100, seed=42, refine="splitting")
    print("pairs refined:", H.graph["fdsm_refined_pairs"])
    for u, v, d in H.edges(data=True):
        if d["fdsm_refined"]:
            print(f"{u}, {v}: {d['fdsm_pvalue']:.4f} +/- {d['fdsm_pvalue_se']:.4f}")

.. code-block:: none

    pairs refined: 2
    Brenda Rogers, Laura Mandeville: 0.0362 +/- 0.0015
    Katherina Rogers, Sylvia Avondale: 0.0073 +/- 0.0004

The second p-value is below 1/101, or 0.0099, the floor of 100 trials.

Refined pairs have ``fdsm_refined=True``, the splitting estimate as
``fdsm_pvalue``, its estimated standard error as ``fdsm_pvalue_se`` (a
relative error that grows slowly as the p-value shrinks) and a one-sided 95%
upper bound as ``fdsm_pvalue_upper``. The graph then records no floor, and
the floor warning no longer fires. If the particles could not reach a pair's
observed co-occurrence (only likely with very few particles), a
``RuntimeWarning`` says so, and the pair keeps its Monte Carlo p-value and the
graph its floor. ``refine`` passes through
:func:`~nx_backbone.backbone_from_projection` and
:func:`~nx_backbone.backbone` like ``trials``. Every refined pair runs its
own particle system, so refining suits tens to hundreds of pairs, not all of
them. It needs ``signed=False``. The ``fdsm`` Notes describe the method and
its accuracy against exact p-values.

Partition selection note
------------------------

The functions have to know which nodes you want to link. ``nx.davis_southern_women_graph()`` marks the two kinds with the node
attribute ``"bipartite"``, 0 for women and 1 for events. In general, pass the nodes that you want to link as
``agent_nodes``. If you leave it out, it is taken from the ``"bipartite"`` attribute (value 0), or, in a connected graph without
that attribute, from a two-coloring.

Incidence matrices and large data
---------------------------------

Your data may come as a table, with one row per person and one column per event. You do not have to build a graph from it.
Every function in this tutorial also accepts such an incidence matrix, as R ``backbone`` does: a NumPy array, a SciPy
sparse array or matrix, or a pandas ``DataFrame`` (whose index and columns
become the labels). Rows are the agents; name them with ``agent_labels`` (and
the columns with ``artifact_labels``, which ``prohibited``/``required`` refer
to). The results are the same as with a graph::

    women = sorted(women_nodes, key=str)
    events = sorted(event_nodes, key=str)
    M = nx.bipartite.biadjacency_matrix(B, row_order=women, column_order=events)
    bb = nb.backbone_from_projection(
        M, method="sdsm", alpha=0.05, agent_labels=women, artifact_labels=events
    )

This is also the way to handle large data. With 20,000 agents there are 200 million pairs, too many to store as edges.
``backbone_from_projection`` works through the pairs in blocks and turns only the significant ones into edges, so the memory
stays small for tens of thousands of agents (with ``mtc`` it also keeps one number per pair for the correction).
:func:`~nx_backbone.sdsm` and :func:`~nx_backbone.fdsm` return *every* pair as an edge, which is only practical for a few
thousand agents::

    import scipy.sparse as sp

    M = sp.random_array((20_000, 5_000), density=0.01, format="csr")
    M.data[:] = 1
    bb = nb.backbone_from_projection(M, method="sdsm", alpha=0.01)  # ~0.5 min

Signed backbones
----------------

Pass ``signed=True`` to ``sdsm``, ``fdsm``, ``fixedfill``, ``fixedrow`` or ``fixedcol`` to
find the pairs that share *fewer* artifacts than expected as well, marked ``-1`` in the
attribute ``"sign"``. :doc:`/auto_examples/directed_signed/plot_directed_signed` explains
signed backbones.

The method gallery draws a signed backbone of the same projection, from
:func:`~nx_backbone.fixedrow` with ``signed=True``; the dashed edges are the
significantly weak pairs:

.. page-figure:: gallery:bipartite/fixedrow_signed
   :width: 75%

Edge constraints (SDSM-EC)
--------------------------

Some edges could never have occurred, and others had to. A woman who moved to the town in June could not go to an event in
March, and the host of an event could not miss it. A null model that ignores this compares with networks that are impossible.
The Stochastic Degree Sequence Model with Edge Constraints (Neal & Neal, 2024)
lets you fix such cells: ``prohibited`` edges get a probability of 0 and ``required`` edges one of 1.
Pass them to ``sdsm`` as iterables of ``(agent, artifact)`` pairs::

    H = nb.sdsm(
        B,
        agent_nodes=women_nodes,
        prohibited=[(women_nodes[0], event_nodes[13])],
        required=[(women_nodes[1], event_nodes[1])],
    )

A constraint must agree with the data: a ``prohibited`` pair must not be an
edge of ``B`` and a ``required`` pair must be one. Pairs that contradict the
data are ignored with a ``RuntimeWarning`` that lists them; pairs naming nodes
that are not an ``(agent, artifact)`` pair of ``B``, or listed as both
required and prohibited, raise ``NetworkXError``.

.. _two-mode-hierarchy:

From general to specific: a hierarchy
-------------------------------------

A projection says that two nodes belong together, but not that one is a part of the other.
:func:`~nx_backbone.hierarchical_backbone` (Jo et al., 2020) looks for that. If nearly every
member of one committee is also in another, but not the reverse, it draws an edge from the
larger one to the smaller one.

How the method decides, on a small example:

.. method-steps:: hierarchy

The Senate's committees have subcommittees, so here the right answer is known. The method
sees only who sits where in 2025 and 2026::

    B = nb.load_dataset("us_senators")
    committees = [
        n for n, d in B.nodes(data=True) if d["bipartite"] == 1 and d["congress"] == 119
    ]
    members = {senator for c in committees for senator in B[c]}

    H = nb.hierarchical_backbone(B.subgraph([*committees, *members]), committees, mtc="bh")
    backbone = nb.threshold_filter(H, "hierarchy", 0.1, mode="above")
    print(backbone.number_of_edges())

.. code-block:: none

    68

.. page-figure:: bipartite_backbone/committee-hierarchy

47 of the 68 edges run from a committee to one of its subcommittees. The others are all
between subcommittees of the same committee, which often share members. If you take only
the strongest edge into each subcommittee, it comes from the right committee for 68 of 70.

**Choose the cutoff by looking.** The score depends on the network, so there is no usual
value. A lower one gives more edges, and more shortcuts: if A leads to B and B to C, there
is often also an edge from A to C. To leave these out::

    import networkx as nx

    shorter = backbone.edge_subgraph(nx.transitive_reduction(backbone).edges)

**The direction is not proof.** It always runs from the node with more edges to the one
with fewer. Among committees that is a hierarchy. Among people it may only mean that one
of them went to more events.

.. _two-mode-without-projection:

Without a projection: keep both kinds of nodes
----------------------------------------------

Edges with weights
~~~~~~~~~~~~~~~~~~

A projection throws away one kind of node. If you need both, do not project. Take editors and the Wikipedia
articles that they edit, where the weight counts the edits, and suppose you want to know which articles an editor works on most.
Weighted edges like these can be filtered directly, and the result still has both kinds of nodes:

::

    B = nb.load_dataset("wikipedia_editors")  # the weight counts edits

    H = nb.disparity_filter(B)
    backbone = nb.threshold_filter(H, "disparity_pvalue", 0.05, mtc="bh")
    print(backbone.number_of_edges())

.. code-block:: none

    170

These are 170 of the 10,764 pairs of an editor and an article. The disparity filter looks at
one node at a time, so it does not matter that there are two kinds. The same is true for
the structural methods, such as :func:`~nx_backbone.metric_backbone`,
:func:`~nx_backbone.maximum_spanning_tree_backbone` and
:func:`~nx_backbone.strongest_n_ties`.

**Choose whose view counts.** Most of the 6,391 editors have one edge, and every article has
several. If every node selects its three strongest edges, nearly all edges stay (9,334),
because the editors select theirs too. With ``only=``, one kind of node selects. In this
network the attribute ``"bipartite"`` is 0 for articles, so this gives the three main
editors of each article, and all that are tied for third place::

    H = nb.strongest_n_ties(B, n=3, only=0)
    backbone = nb.boolean_filter(H, "strongest_n_ties_keep")
    print(backbone.number_of_edges())

.. code-block:: none

    1043

``only=`` works the same way in :func:`~nx_backbone.disparity_filter`, where an edge is then
tested only as a share of the article's edits, and in
:func:`~nx_backbone.node_degree_filter`, for example for editors of at least three articles.
If another attribute tells the kinds apart, name it with ``sides=``.

**The methods keep different nodes.** Compare how many nodes of each kind still have an
edge::

    from collections import Counter

    trees = nb.maximum_spanning_tree_backbone(B)
    backbones = {
        "ten or more edits": nb.threshold_filter(B, "weight", 10, mode="above"),
        "disparity filter": nb.threshold_filter(
            nb.disparity_filter(B), "disparity_pvalue", 0.05, mtc="bh"
        ),
        "three main editors": nb.boolean_filter(H, "strongest_n_ties_keep"),
        "spanning tree": nb.boolean_filter(trees, "mst_keep"),
    }
    print(f"{'rule':20s}{'edges':>6s}{'articles':>10s}{'editors':>9s}")
    for name, backbone in backbones.items():
        kinds = Counter(B.nodes[n]["bipartite"] for n, k in backbone.degree() if k)
        edges = backbone.number_of_edges()
        print(f"{name:20s}{edges:6,d}{kinds[0]:10,d}{kinds[1]:9,d}")

.. code-block:: none

    rule                 edges  articles  editors
    ten or more edits      327       142      227
    disparity filter       170       114      125
    three main editors   1,043       236      655
    spanning tree        6,626       236    6,391

The first two drop articles that few people edit much. The third keeps every article, and the
spanning tree keeps every node, so most of its edges belong to editors with one article.

**Tell the modularity about the two kinds.** With ``sides="bipartite"``,
:func:`~nx_backbone.modularity_backbone` uses the modularity of Barber (2007), which expects
edges only between the kinds. This matters most in small networks. In the Southern Women
network it finds five groups of women and events instead of three (with ``seed=1``). In this
network of editors and articles, the groups are about as good without it.

**Tests for counts must know the two kinds.** Otherwise their null model also joins two
people or two events, which cannot happen in the data, and most of the edges that they keep
can be false. Pass ``sides=``, and count the possible pairs for the correction::

    editors = [n for n, side in B.nodes(data="bipartite") if side == 1]
    pairs = len(editors) * (len(B) - len(editors))

    H = nb.marginal_likelihood_filter(B, sides="bipartite")
    backbone = nb.threshold_filter(H, "ml_pvalue", 0.05, mtc="bh", n_tests=pairs)
    print(backbone.number_of_edges())

.. code-block:: none

    1342

``sides=`` takes the node attribute that tells the kinds apart, or a list of the nodes of
one kind. It works the same way in :func:`~nx_backbone.noise_corrected_filter`,
:func:`~nx_backbone.covariate_filter` and :func:`~nx_backbone.ecm_filter`. For
:func:`~nx_backbone.hypergeometric_filter`, pass ``groups="bipartite"``. All of this is for
undirected graphs.

**Check that the null fits.** For these data it does not. An editor saves many small edits
in a row, so the edits are not independent. The largest weight is 308, but no more than
about 72 in half of the simulated networks. Use the 170 edges of the disparity filter
instead::

    fit = nb.check_null(B, sides="bipartite", statistics=["max_weight"], seed=1)

.. _two-mode-which-methods:

Which methods work
~~~~~~~~~~~~~~~~~~

**These work as they are,** because their rule looks at one node or one path at a time, or at
all weights together:

- **Tests:** :func:`~nx_backbone.disparity_filter`, :func:`~nx_backbone.polya_filter`,
  :func:`~nx_backbone.lans_filter`, :func:`~nx_backbone.gloss_filter`,
  :func:`~nx_backbone.glab_filter`, :func:`~nx_backbone.multiple_linkage_analysis`,
  :func:`~nx_backbone.mdl_backbone`
- **Strong edges and nodes:** :func:`~nx_backbone.global_threshold_filter`,
  :func:`~nx_backbone.global_sparsification`, :func:`~nx_backbone.strongest_n_ties`,
  :func:`~nx_backbone.primary_linkage_analysis`,
  :func:`~nx_backbone.local_scaling_backbone`, :func:`~nx_backbone.h_backbone`,
  :func:`~nx_backbone.s_core_backbone`, :func:`~nx_backbone.node_degree_filter`
- **Paths and connections:** :func:`~nx_backbone.maximum_spanning_tree_backbone`,
  :func:`~nx_backbone.orthogonal_mst_backbone`, :func:`~nx_backbone.ultrametric_backbone`,
  :func:`~nx_backbone.metric_backbone`, :func:`~nx_backbone.spanner_backbone`,
  :func:`~nx_backbone.high_salience_skeleton`, :func:`~nx_backbone.edge_betweenness_filter`,
  :func:`~nx_backbone.effective_resistance_sparsifier`,
  :func:`~nx_backbone.spectral_sparsifier`,
  :func:`~nx_backbone.adaptive_flow_backbone`,
  :func:`~nx_backbone.planar_maximally_filtered_graph`
- **The network around an edge:** :func:`~nx_backbone.local_degree`,
  :func:`~nx_backbone.preferential_attachment_score`, :func:`~nx_backbone.local_path_index`,
  :func:`~nx_backbone.ricci_curvature_backbone`, :func:`~nx_backbone.link_reliability`

**These need to know the two kinds.** Pass ``sides=``, or ``groups=`` to the hypergeometric
filter. Without it they warn if the nodes are marked with the attribute ``"bipartite"``:

- **Tests for counts, and modularity:** :func:`~nx_backbone.marginal_likelihood_filter`,
  :func:`~nx_backbone.noise_corrected_filter`, :func:`~nx_backbone.covariate_filter`,
  :func:`~nx_backbone.ecm_filter`, :func:`~nx_backbone.modularity_backbone`,
  :func:`~nx_backbone.hypergeometric_filter`
- **Scores that count shared neighbors:** :func:`~nx_backbone.jaccard_backbone`,
  :func:`~nx_backbone.neighborhood_overlap`, :func:`~nx_backbone.dice_backbone`,
  :func:`~nx_backbone.cosine_backbone`, :func:`~nx_backbone.hub_promoted_index`,
  :func:`~nx_backbone.hub_depressed_index`, :func:`~nx_backbone.lhn_local_index`,
  :func:`~nx_backbone.adamic_adar_index`, :func:`~nx_backbone.resource_allocation_index`,
  :func:`~nx_backbone.lspar`. Without ``sides=`` every edge gets the same score, because an
  editor and an article never share a neighbor.

**These do not work without a projection:**

- **Shared neighbors as a building block:** :func:`~nx_backbone.sparsify` with its default
  score. Use ``escore="quadrangles"``, or ``lspar`` with ``sides=``, which ranks edges the same
  way.
- **Triangles:** :func:`~nx_backbone.edge_collapse_backbone` and
  :func:`~nx_backbone.triangulated_maximally_filtered_graph`. There are no triangles here, and
  the first keeps every edge.
- **Equal strengths:** :func:`~nx_backbone.doubly_stochastic_filter` gives every node the same
  strength. That is impossible unless there are as many nodes of one kind as of the other.
- **Directions:** :func:`~nx_backbone.direction_filter` and
  :func:`~nx_backbone.hodge_decomposition` need directed edges.
- **Distance:** :func:`~nx_backbone.graph_distance_proximity` gives every edge a distance of 1
  with its default settings, in any network.

Marotta et al. (2016) filter a network of banks and firms this way, with a test like the
disparity filter. Bruno et al. (2023) describe a null model that fixes the total weight of
every node on both sides; it is not in this package.

Edges without weights
~~~~~~~~~~~~~~~~~~~~~

German is spoken in several countries, and these countries also share other languages. English is spoken in many more, which
have little else in common. So German marks a group of countries, and English does not. You can see such a difference without
any weights if you ask about the nodes instead of the edges. :func:`~nx_backbone.transitivity_filter` (Ramirez et
al., 2026) tests the nodes of one kind: do the neighbors of a node have more in common than
in random networks in which every node keeps its number of edges?

How the method decides, on a small example:

.. method-steps:: clustering

This example looks for
languages that belong to a group of countries, and are not just spoken in many places::

    B = nb.load_dataset("country_languages")
    languages = [n for n, side in B.nodes(data="bipartite") if side == 1]

    H = nb.transitivity_filter(B, languages, seed=1)
    backbone = nb.threshold_filter(H, "transitivity_pvalue", 0.05)
    print(backbone.number_of_edges())

    passed = [n for n in languages if backbone.degree(n)]
    print(len(passed))

.. code-block:: none

    229
    52

.. page-figure:: bipartite_backbone/transitivity-languages

German and Italian pass, because the countries that share them also share other
languages. English, French, Spanish and Arabic do not: they are spoken in many countries that
have little else in common. Only 184 of the 771 languages are in two or more countries, and
the others cannot pass.

**Read it as a group, not name by name.** About nine of the 184 would pass by chance, so
most of the 52 are real, but the test does not say which. With a correction no single
language is certain. The correction has to count languages, not edges::

    passed = nb.threshold_filter(
        H, "transitivity_pvalue", 0.05, filter_on="nodes", mtc="bh"
    )
    print(len(passed))
    backbone = H.edge_subgraph(H.edges(passed))

.. code-block:: none

    0

**Same partners, or partners who know each other?** The filter as used above looks for
nodes whose neighbors share the *same* other nodes. In a network of authors and papers, that
finds authors who write with the same people again and again. Opsahl (2013) asks another
question. If Ann wrote one paper with Bob and one with Cem, did Bob and Cem also write one,
without needing the first two? ``statistic="closure"`` tests this::

    papers = nb.load_dataset("social_networks_journal")
    authors = [n for n, side in papers.nodes(data="bipartite") if side == 0]

    H = nb.transitivity_filter(papers, authors, trials=100, seed=1)
    print(sum(H.nodes[n]["transitivity_pvalue"] < 0.05 for n in authors))

    H = nb.transitivity_filter(papers, authors, trials=100, seed=1, statistic="closure")
    print(sum(H.nodes[n]["transitivity_pvalue"] < 0.05 for n in authors))

.. code-block:: none

    288
    126

Use the default to find stable groups, and closure to find groups that hold together
through different events or papers. A projection cannot answer the second question, because
one paper with three authors already makes a triangle.

**Choose the side.** The filter drops languages, and a country only if none of its languages
is left. Pass the countries to test them instead.

.. _two-mode-neighbor-scores:

Edges inside a group
^^^^^^^^^^^^^^^^^^^^

To choose edges, not nodes, ask how similar the nodes around an edge are. A woman and an
event never share a neighbor, but a woman can be compared with the other guests of the event, by the events that
they went to, and the event with the other events she went to, by their guests. The mean of these similarities is the score
of the edge (Zhang et al., 2008). It is high inside a group and low between groups.
:func:`~nx_backbone.jaccard_backbone` and the other scores that count shared neighbors
compute it with ``sides=``::

    B = nb.load_dataset("southern_women")
    H = nb.jaccard_backbone(B, sides="bipartite")
    backbone = nb.fraction_filter(H, "jaccard", 0.5, ascending=False)
    print(backbone.number_of_edges())

    groups = [c for c in nx.connected_components(backbone) if len(c) > 1]
    print(sorted(len(c) for c in groups))

.. code-block:: none

    44
    [10, 13]

.. page-figure:: bipartite_backbone/similar-neighbors

The better half of the edges falls into two separate groups of women, each with its own
events. The events that nearly everybody went to, such as E8 and E9, lose all their edges,
because their guests have little else in common.

To keep some edges of every node, use :func:`~nx_backbone.lspar`, also with ``sides=``. It
ranks the edges of each node by the same score.

Methods that look at paths or connections also work without weights and keep both kinds:
:func:`~nx_backbone.effective_resistance_sparsifier`,
:func:`~nx_backbone.edge_betweenness_filter` and :func:`~nx_backbone.local_degree`.

References
----------

- Coscia, M., & Rossi, L. (2019). *The impact of projection and backboning on
  network topologies*. Proc. IEEE/ACM ASONAM.
  https://doi.org/10.1145/3341161.3342862 (arXiv:1906.09081)
- Newman, M. E. J. (2001). *Scientific collaboration networks. II. Shortest
  paths, weighted networks, and centrality*. Physical Review E, 64, 016132.
- Zhang, P., Wang, J., Li, X., Li, M., Di, Z., & Fan, Y. (2008). *Clustering coefficient and
  community structure of bipartite networks*. Physica A, 387(27), 6869-6875.
  https://doi.org/10.1016/j.physa.2008.09.006
- Yildirim, M. A., & Coscia, M. (2014). *Using random walks to generate
  associations between objects*. PLoS ONE, 9(8), e104813.
- Zhou, T., Ren, J., Medo, M., & Zhang, Y.-C. (2007). *Bipartite network
  projection and personal recommendation*. Physical Review E, 76, 046115.
- Neal, Z. P. (2014). *The backbone of bipartite projections*. Social Networks,
  39, 84-97.
- Neal, Z. P., Domagalski, R., & Sagan, B. (2021). *Comparing alternatives to the
  fixed degree sequence model for extracting the backbone of bipartite
  projections*. Scientific Reports, 11, 23929.
- Saracco, F., Di Clemente, R., Gabrielli, A., & Squartini, T. (2015).
  *Randomizing bipartite networks: the case of the World Trade Web*. Scientific
  Reports, 5, 10595.
- Godard, K., & Neal, Z. P. (2022). *fastball: a fast algorithm to randomly sample
  bipartite graphs with fixed degree sequences*. J. Complex Networks, 10(6),
  cnac049.
- Neal, Z. P., & Neal, J. W. (2024). *Stochastic Degree Sequence Model with Edge
  Constraints (SDSM-EC) for Backbone Extraction*. Complex Networks & Their Applications XII, 127-136.
- Jo, W. S., Park, J., Luhur, A., Kim, B. J., & Ahn, Y.-Y. (2020). *Extracting
  hierarchical backbones from bipartite networks*. arXiv:2002.07239.
- Opsahl, T. (2013). *Triadic closure in two-mode networks: Redefining the global and local
  clustering coefficients*. Social Networks, 35(2), 159-167.
  https://doi.org/10.1016/j.socnet.2011.07.001
- Ramirez, L. S., Aliakbarisani, R., Serrano, M. Á., & Boguñá, M. (2026). *Extracting the
  transitivity backbone of bipartite networks*. Nature Communications, 17, 8111.
  https://doi.org/10.1038/s41467-026-74723-4
- Marotta, L., Miccichè, S., Fujiwara, Y., Iyetomi, H., Aoyama, H., Gallegati, M., &
  Mantegna, R. N. (2016). *Backbone of credit relationships in the Japanese credit
  market*. EPJ Data Science, 5, 10. https://doi.org/10.1140/epjds/s13688-016-0071-7
- Bruno, M., Mazzilli, D., Patelli, A., Squartini, T., & Saracco, F. (2023). *Inferring
  comparative advantage via entropy maximization*. Journal of Physics: Complexity, 4,
  045011. https://doi.org/10.1088/2632-072x/ad1411
