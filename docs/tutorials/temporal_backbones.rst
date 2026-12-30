Temporal Backbones
==================

Two colleagues write to each other on ten days of a month. If the ten days are in a row, they may have worked on
something together. If they are scattered, it may just be a habit. A network that adds everything up cannot tell the
two apart, because the total is the same.

This tutorial goes through the functions of :mod:`nx_backbone.temporal` that can. They start from a simple count and become
more careful:

- :func:`~nx_backbone.observation_fraction` counts how often an edge occurs,
- :func:`~nx_backbone.persistence` looks at whether the occurrences follow each other,
- :func:`~nx_backbone.backbone_stability` asks how often a backbone keeps the edge,
- :func:`~nx_backbone.edge_persistence_hmm` allows for occurrences that were missed or recorded by mistake,
- :func:`~nx_backbone.weight_trend` describes how the weight changes,
- :func:`~nx_backbone.increase_filter` finds edges that suddenly became stronger,
- :func:`~nx_backbone.kalman_backbone` adds up weak evidence from neighboring steps.

Each returns one static graph with all edges that ever occurred and their scores, so the usual filters such
as :func:`~nx_backbone.threshold_filter` pick the backbone. See :doc:`../user_guide/temporal` for the three input forms
(snapshots, events and spans) and the conversions between them, and :ref:`temporal-eligibility` for how absent edges
are counted. The narrative tutorial, :ref:`tutorial-temporal-backbones`, tells when to use each score and what each one
misses, as one case study with figures.

.. contents:: On this page
   :local:
   :depth: 1

Synthetic snapshots
-------------------

To see whether a method works, you need data in which you know the answer. So this page makes its own: twenty snapshots of a
network with 30 nodes and three kinds of edges.

- a **persistent block**: five heavy edges, each active in one block of 10
  consecutive steps;
- **flicker**: five heavy edges, each active in 10 steps chosen at random;
- **noise**: light edges (weight 1), each pair active with probability 0.1 in
  every step.

All 30 nodes are present in every step, so every edge is eligible in all 20
steps.

>>> import random
>>> from itertools import combinations
>>> import networkx as nx
>>> import nx_backbone as nb
>>> rng = random.Random(42)
>>> block = [(0, 1), (2, 3), (4, 5), (6, 7), (8, 9)]
>>> flicker = [(10, 11), (12, 13), (14, 15), (16, 17), (18, 19)]
>>> snaps = {t: nx.Graph() for t in range(20)}
>>> for G in snaps.values():
...     G.add_nodes_from(range(30))
>>> for u, v in block:
...     first = rng.randrange(11)
...     for t in range(first, first + 10):
...         snaps[t].add_edge(u, v, weight=10)
>>> for u, v in flicker:
...     for t in rng.sample(range(20), 10):
...         snaps[t].add_edge(u, v, weight=10)
>>> for G in snaps.values():
...     for u, v in combinations(range(30), 2):
...         if (u, v) not in block + flicker and rng.random() < 0.1:
...             G.add_edge(u, v, weight=1)

A small helper averages a score over a group of edges, skipping NaN:

>>> def mean(H, edges, score):
...     values = [H.edges[e][score] for e in edges]
...     values = [x for x in values if x == x]
...     return round(sum(values) / len(values), 2)

How often: observation fraction
-------------------------------

:func:`~nx_backbone.observation_fraction` divides the number of steps in
which an edge is observed by its number of eligible steps:

>>> H = nb.observation_fraction(snaps)
>>> H.number_of_edges()
382
>>> noise = [e for e in H.edges if e not in block + flicker]
>>> mean(H, block, "obs_fraction"), mean(H, flicker, "obs_fraction")
(0.5, 0.5)
>>> mean(H, noise, "obs_fraction")
0.11

Both heavy groups are observed in half of the steps, so the observation
fraction separates them from the noise but not from each other.

How steadily: persistence
-------------------------

:func:`~nx_backbone.persistence` looks at runs of consecutive observed
steps, that is, at whether an edge that you see today is still there tomorrow. The ``persistence`` score is the share of an edge's
observed steps whose next step is also observed.

How the method decides, on a small example:

.. method-steps:: time

In the synthetic network, the block edges score high, and the flicker edges about half as
high:

>>> P = nb.persistence(snaps)
>>> mean(P, block, "persistence"), mean(P, flicker, "persistence")
(0.92, 0.49)
>>> mean(P, block, "max_run"), mean(P, flicker, "max_run")
(10.0, 3.8)

The block edges stay on once they appear; the flicker edges switch on and
off about as often as a coin. Filtering on ``persistence`` keeps the block:

>>> B = nb.threshold_filter(P, "persistence", 0.8, mode="above",
...                         include_all_nodes=False)
>>> sorted(tuple(sorted(e)) for e in B.edges)
[(0, 1), (2, 3), (4, 5), (6, 7), (8, 9)]

The two scores side by side, for every heavy edge and the noise edges
observed most often:

.. page-figure:: temporal_backbones/edge-activity

.. _temporal-null-tests:

More often, or more steadily, than chance
-----------------------------------------

The cutoff of 0.8 above was a choice, and another one would have given another backbone. With ``null=``, both functions also test
their score against chance and add a p-value, so the cutoff becomes a significance level, and you can correct for the number of
edges.

``observation_fraction(null="configuration")`` tests whether an edge is observed in more
steps than the activity of its endpoints explains. Every step is compared with random
networks that have that step's degrees:

>>> H = nb.observation_fraction(snaps, null="configuration")
>>> B = nb.threshold_filter(H, "obs_pvalue", 0.05, mtc="bh",
...                         include_all_nodes=False)
>>> sorted(tuple(sorted(e)) for e in B.edges) == sorted(block + flicker)
True

``persistence(null="permutation")`` tests whether an edge's observations cluster in time
more than they would in a random order of its steps. It is a runs test, and does not
depend on how often the edge is observed, so it finds the block edges and not the
flicker:

>>> P = nb.persistence(snaps, null="permutation")
>>> B = nb.threshold_filter(P, "persistence_pvalue", 0.05, mtc="bh",
...                         include_all_nodes=False)
>>> sorted(tuple(sorted(e)) for e in B.edges)
[(0, 1), (2, 3), (4, 5), (6, 7), (8, 9)]

The two tests have different limits:

- **Contacts that last several steps** break the first test: one long contact
  counts as many observations. Use bins (``freq=``) several times longer than
  a typical contact.
- **Nodes that are active in bursts** do not affect the first test, which
  looks at every step given its own degrees, but they make the edges of those
  nodes cluster in time, which the second test reports.
- **An edge observed once** has p-value 1 in both tests. Both tests are
  conservative, more so in short series.

The Notes of :func:`~nx_backbone.observation_fraction` and
:func:`~nx_backbone.persistence` give the null models, the formulas and
measured error rates.

How often a backbone keeps an edge: backbone stability
------------------------------------------------------

You could also extract a backbone from every snapshot. But one snapshot has little data, so each of these backbones is noisy. The disparity filter at
``alpha = 0.05`` keeps between 2 and 8 edges per step:

>>> per_step = [
...     nb.threshold_filter(nb.disparity_filter(G), "disparity_pvalue", 0.05)
...     for G in snaps.values()
... ]
>>> sizes = [bb.number_of_edges() for bb in per_step]
>>> min(sizes), max(sizes)
(2, 8)

:func:`~nx_backbone.backbone_stability` runs the same method on every
snapshot with the same cut and scores each edge by the share of its eligible
steps in which the backbone keeps it:

>>> S = nb.backbone_stability(snaps, nb.disparity_filter, threshold=0.05)
>>> mean(S, block, "stability"), mean(S, flicker, "stability")
(0.47, 0.48)
>>> max(S.edges[e]["stability"] for e in noise)
0.0

Keeping the edges that are in the backbone in at least 30% of their steps
recovers all ten heavy edges and no noise:

>>> B = nb.threshold_filter(S, "stability", 0.3, mode="above",
...                         include_all_nodes=False)
>>> sorted(tuple(sorted(e)) for e in B.edges) == sorted(block + flicker)
True

This is the backbone the method gallery draws for
:func:`~nx_backbone.backbone_stability`, over the union of the 20 snapshots:

.. page-figure:: gallery:temporal/backbone_stability
   :width: 75%

Like ``obs_fraction``, stability counts steps, so it does not tell the block
from the flicker; combine it with ``persistence`` for that. Where
:func:`~nx_backbone.consensus_backbone` intersects the backbones of
several methods, ``backbone_stability`` aggregates one method over time.

Persistent activity: a hidden Markov model
------------------------------------------

``persistence`` takes every observation at face value. If two people talk every day for ten days, but a recording is lost on the
fifth, it sees two short runs instead of one long one. And if two strangers bump into each other once, it sees the start of
a run.

:func:`~nx_backbone.edge_persistence_hmm` allows for such mistakes. It assumes that each edge is in one of two states that you cannot
see, active or inactive, and that what you do see is an imperfect record: an active edge can be missed (rate ``beta``) and an
inactive one seen (rate ``alpha``). This is a *hidden Markov model*. The function finds the rates that fit the data best, the
same ones for all edges, by expectation-maximization (EM):

>>> M = nb.edge_persistence_hmm(snaps)
>>> model = M.graph["temporal"]["hmm"]
>>> {k: round(model[k], 3) for k in ("a01", "a10", "alpha", "beta")}
{'a01': 0.001, 'a10': 0.165, 'alpha': 0.112, 'beta': 0.0}

The fit reads the noise as the inactive state, seen in 11% of its steps, and
active spells as lasting about six steps (``1 / a10``). Each edge gets
``hmm_posterior``, its probability of being active in each step, and
``hmm_n_active``, the number of steps in which the most likely state path has
it active:

>>> mean(M, block, "hmm_n_active"), mean(M, flicker, "hmm_n_active")
(10.0, 1.8)
>>> mean(M, noise, "hmm_n_active")
0.0

Most scattered observations of the flicker edges look like blips of an
inactive edge, so the model separates the block from the flicker more sharply
than ``persistence`` (0.92 against 0.49). Requiring at least eight active
steps keeps the block:

>>> M8 = nb.edge_persistence_hmm(snaps, min_steps=8)
>>> sorted(tuple(sorted(e)) for e, keep in M8.edges.items() if keep["hmm_keep"])
[(0, 1), (2, 3), (4, 5), (6, 7), (8, 9)]

A dropout in the middle of a spell shows the difference. Remove the fifth
step of edge ``(0, 1)``'s block:

>>> noisy = {t: G.copy() for t, G in snaps.items()}
>>> spell = [t for t in noisy if noisy[t].has_edge(0, 1)]
>>> noisy[spell[4]].remove_edge(0, 1)
>>> nb.persistence(noisy)[0][1]["max_run"]
5
>>> M2 = nb.edge_persistence_hmm(noisy)
>>> round(M2[0][1]["hmm_posterior"][spell[4]], 2), M2[0][1]["hmm_n_active"]
(1.0, 10)

The run is cut in half, but the model fills the gap: an edge seen on both
sides of a one-step gap was most likely active and missed.

The states are relative to the edges the model is fitted on. Counting only
heavy observations (``weight`` above 1) removes the noise, and the fit then
reads the flicker edges as always active and missed in about a third of their
steps:

>>> MH = nb.edge_persistence_hmm(snaps, weight="weight", min_weight=1)
>>> round(MH.graph["temporal"]["hmm"]["beta"], 2), mean(MH, flicker, "hmm_n_active")
(0.36, 20.0)

With one set of parameters for all edges, the fit can explain a gap either as
a switch to the inactive state or as a miss, and here a large miss rate wins.
The record shows how much of the decoded activity was never seen: the share
of the steps that the most likely paths mark active in which the edge was
absent.

>>> round(MH.graph["temporal"]["hmm"]["unobserved_active_share"], 2)
0.35

If you know that an active edge is recorded in nearly every step, fix the miss rate with
``params={"beta": ...}``. That is not enough here, because the switching rates are still
fitted and shared, and with no noise left, the block makes them so slow that even a 1%
miss rate leaves the flicker with more active steps than the block:

>>> for beta in (0.05, 0.01):
...     MB = nb.edge_persistence_hmm(
...         snaps, weight="weight", min_weight=1, params={"beta": beta}
...     )
...     print(beta, mean(MB, flicker, "hmm_n_active"), mean(MB, block, "hmm_n_active"))
0.05 17.2 10.0
0.01 11.4 10.0

The cause is that every edge follows one chain. With ``n_classes=2`` each
edge belongs to one of two latent classes that switch at different rates, and
which class it belongs to is inferred along with the rest:

>>> MC = nb.edge_persistence_hmm(
...     snaps, weight="weight", min_weight=1, n_classes=2, n_init=3, seed=0
... )
>>> mixed = MC.graph["temporal"]["hmm"]
>>> round(mixed["beta"], 2)
0.0
>>> [(round(c["a10"], 2), c["n_edges"]) for c in mixed["classes"]]
[(0.1, 377), (0.49, 5)]
>>> {MC.edges[e]["hmm_class"] for e in block}, {MC.edges[e]["hmm_class"] for e in flicker}
({0}, {1})

The flicker edges are now explained by fast switching (spells of about two steps)
instead of misses. ``hmm_n_active`` still cannot tell them from the block, because both
were seen in ten steps; the longest active run, ``hmm_max_run``, can:

>>> mean(MC, block, "hmm_n_active"), mean(MC, flicker, "hmm_n_active")
(10.0, 10.0)
>>> mean(MC, block, "hmm_max_run"), mean(MC, flicker, "hmm_max_run")
(10.0, 3.8)

Class 0, the slow one, also holds the 372 noise edges, which the model never
sees active: a class is a switching rate, not a backbone, so use it together with
the runs. The record compares the fit with the one-class model by the Bayesian
information criterion (lower is better):

>>> round(mixed["bic"]), round(mixed["bic_pooled"])
(344, 367)

Treat that as a guide to the number of classes, not a test.
``persistence`` separates the block from the flicker without a model, so start
with it. In simulations it did as well as two classes when few steps were
missed, and better with only 10 steps, where half of the flicker edges landed
in the block's class. With 20 steps and 15% to 25% of the active steps missed,
the classes usually did better, but not always (see the Notes of
:func:`~nx_backbone.edge_persistence_hmm`).

The model can also smooth the per-step backbones. With ``observe="keep"`` it
observes whether the disparity filter keeps each edge in each step (with the
same cut as ``backbone_stability``). Taking the edges whose posterior is
above 0.5 in each step gives backbones that change far less from one step to
the next, measured by the Jaccard index of consecutive backbones:

>>> K = nb.edge_persistence_hmm(snaps, observe="keep", method="disparity_filter")
>>> smooth = [
...     {e for e, d in K.edges.items() if d["hmm_posterior"][t] > 0.5}
...     for t in snaps
... ]
>>> raw = [set(bb.edges) for bb in per_step]
>>> def jaccard(seq):
...     pairs = list(zip(seq, seq[1:]))
...     return round(sum(len(a & b) / len(a | b) for a, b in pairs) / len(pairs), 2)
>>> jaccard(raw), jaccard(smooth)
(0.48, 0.96)

``hmm_score`` (an edge's largest posterior) and ``hmm_active_fraction`` (its
mean posterior) are persistence-smoothed membership scores, **not**
p-values: they come from a model fitted to the same data, which assumes that
every edge follows one chain. Applied to keep flags, ``alpha`` and ``beta``
are the rates at which the per-step backbone disagrees with the smoothed
state, not measurement errors.

Weight trends
-------------

So far only the presence of an edge counted. :func:`~nx_backbone.weight_trend` describes how its weight develops over its
eligible steps, with weight 0 where the edge is absent. The block edges switch on and off once, the flicker edges many times,
but both have the same mean and spread:

>>> W = nb.weight_trend(snaps)
>>> W.edges[0, 1]["weight_mean"], W.edges[0, 1]["weight_std"]
(5.0, 5.0)
>>> W.edges[10, 11]["weight_mean"], W.edges[10, 11]["weight_std"]
(5.0, 5.0)

``weight_slope``, the least-squares slope against the step number, tells an
edge that fades out from one that builds up; ``weight_cv`` is the coefficient
of variation.

Edges that became stronger
--------------------------

Eight clubs share members with each other. This month, club A is twice as popular as before, so it shares more members
with every other club. Clubs C and D also share more members, although neither of them grew otherwise. Only the second change says
something about two clubs:

>>> months = [nx.Graph(), nx.Graph(), nx.Graph()]
>>> for u, v in combinations("ABCDEFGH", 2):
...     months[0].add_edge(u, v, weight=10)
...     months[1].add_edge(u, v, weight=10)
...     months[2].add_edge(u, v, weight=20 if u == "A" else 10)
>>> months[2].edges["C", "D"]["weight"] = 35

If you only look for edges that are heavier than before, you find both changes. Eight edges are at least twice as heavy as in
the first month:

>>> sum(d["weight"] >= 2 * months[0].edges[u, v]["weight"]
...     for u, v, d in months[2].edges(data=True))
8

:func:`~nx_backbone.increase_filter` compares the last step with the two before it (``baseline=2``). It first estimates how much
every node grew, and then tests which edges grew more than that:

>>> I = nb.increase_filter(months)
>>> for u, v in [("A", "B"), ("C", "D")]:
...     d = I.edges[u, v]
...     print(u, v, round(d["increase_expected"]), d["increase_weight"])
A B 20 20.0
C D 18 35.0
>>> list(nb.threshold_filter(I, "increase_pvalue", 0.05, mtc="bh").edges)
[('C', 'D')]

The growth of A explains why its edges doubled, so they are not in the result. For C and D, the test expects 18 shared
members, and there are 35.

Two things to know before you use it:

- The weights must count independent things, such as people. Messages come in bursts, so even without any change, some months have
  many more than others. The p-values are then too small, and the function warns.
- It compares one step with a few steps before. To test another step than the last, pass its time as ``at=``. For edges that
  are strong for a longer time, use :func:`~nx_backbone.kalman_backbone`.

If you start with people and the clubs they belong to, project every month first, for example with
:func:`~nx_backbone.simple_projection`.

Smoothing significance over time: Kalman backbone
-------------------------------------------------

Flip a coin ten times and get seven heads, and you have learned little. If the same coin gives seven heads in ten flips day after day,
the evidence adds up. Edges are the same: an edge can be a little too heavy in every step, but never enough to pass a test on its own.
:func:`~nx_backbone.kalman_backbone` tests every edge in every step with a static significance test and then pools the evidence
over neighboring steps, with a method called a *Kalman smoother*. It finds edges that are moderately
significant in several consecutive steps, where each step alone is too noisy.

For a new example, take a fixed stochastic block model with three blocks of 10 nodes
(each pair linked with probability 0.3 within a block and 0.05 across), whose edge
weights are drawn afresh in every one of 20 steps from an exponential distribution with
mean 1. Five planted edges inside the first block are **rising**: their mean weight is 1
up to step 9 and then grows by 1 per step, to 11 at step 19.

>>> rng = random.Random(7)
>>> pairs = [
...     (u, v)
...     for u, v in combinations(range(30), 2)
...     if rng.random() < (0.3 if u // 10 == v // 10 else 0.05)
... ]
>>> rising = [(0, 1), (2, 3), (4, 5), (6, 7), (8, 9)]
>>> pairs = sorted(set(pairs) | set(rising))
>>> sbm = {}
>>> for t in range(20):
...     sbm[t] = nx.Graph()
...     for u, v in pairs:
...         mean = 1 + max(0, t - 9) if (u, v) in rising else 1
...         sbm[t].add_edge(u, v, weight=rng.expovariate(1 / mean))
>>> len(pairs)
66

A helper counts the rising edges a backbone finds, and the other edges it
keeps:

>>> def found(edges):
...     edges = {tuple(sorted(e)) for e in edges}
...     return len(edges & set(rising)), len(edges - set(rising))

The disparity filter on single snapshots finds some of the rising edges in
the late steps, together with several other edges:

>>> for t in (11, 15, 19):
...     D = nb.disparity_filter(sbm[t])
...     print(t, found(nb.threshold_filter(D, "disparity_pvalue", 0.05).edges))
11 (2, 5)
15 (4, 2)
19 (2, 7)

:func:`~nx_backbone.kalman_backbone` runs the same filter on every
step, turns each p-value into a probit score, and smooths each edge's series.
``half_life=3`` sets how far the smoother reaches: a step's weight halves
every three steps away. ``kalman_snapshots`` expands the per-step p-values
into one graph per step, to be cut like a single snapshot:

>>> K = nb.kalman_backbone(sbm, "disparity", half_life=3, seed=0)
>>> steps = nb.kalman_snapshots(K)
>>> for t in (11, 15, 19):
...     print(t, found(nb.threshold_filter(steps[t], "kalman_pvalue", 0.05).edges))
11 (4, 0)
15 (5, 1)
19 (5, 2)

It finds four rising edges by step 11 and all five from step 15, and keeps
no more of the other 61 edges than a 5% test should (about three per step).
Each edge also gets one p-value across all steps, ``kalman_pvalue``, which
tests its largest smoothed score. It is one test per edge, so a correction
across the 66 edges is enough, and it keeps exactly the rising edges:

>>> KB = nb.threshold_filter(K, "kalman_pvalue", 0.05, mtc="bh")
>>> found(KB.edges)
(5, 0)

The disparity filter gives an edge the smaller of its two endpoints'
p-values. ``kalman_backbone`` corrects that by default (``sidak=True``), which
makes its tests on top of the disparity filter somewhat conservative.
:func:`~nx_backbone.noise_corrected_filter` tests each edge once, but its
exact binomial p-values are discrete, so it needs ``discrete="raw"``, which is
also conservative.

The p-values are exact when no step carries signal, but a signal in some steps also
raises the smoothed score in nearby steps (temporal leakage; ``mode="filter"`` uses only
past steps). Confounders that persist over time make the tests anti-conservative, so
check that each edge's ``kalman_innovations`` look like noise. The per-step p-values are
many tests, one per edge and step: correct them within each step, or use the edge-level
``kalman_pvalue``. The Notes of :func:`~nx_backbone.kalman_backbone` describe these
limits.

Describing the result
---------------------

The scored graph records the steps and parameters in ``H.graph["temporal"]``,
which :func:`~nx_backbone.describe_backbone` reads:

>>> S.graph["temporal"]["n_steps"], S.graph["temporal"]["input_form"]
(20, 'snapshots')
>>> print(nb.describe_backbone("backbone_stability", original=S, backbone=B))
... # doctest: +ELLIPSIS
We scored the edges of the temporal network with backbone stability, ...
The network was observed in 20 time steps, given as snapshots. ... In every
step the edges were scored with the disparity filter (Serrano et al., 2009),
and the same cut was applied in each step. The backbone retains 10 of 382
edges (2.6%) and 20 of 30 non-isolated nodes (66.7%). ...
