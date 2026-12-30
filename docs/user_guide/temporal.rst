Temporal networks: formats and conversions
==========================================

Data on a network over time can look very different. A phone company has a list of calls, each with
the minute it began. A school may ask its students once a year who their friends are. A hospital
knows when each patient moved into a room and when they left. All three are networks over time,
in three different forms.

:mod:`nx_backbone.temporal` accepts all three, built from ordinary NetworkX graphs. This page
shows each form, how to convert one into another, and what a conversion loses. To score edges by
how they behave over time, see :doc:`../tutorials/temporal_backbones` afterwards.

.. contents:: On this page
   :local:
   :depth: 1

The three forms
---------------

**Snapshots** are one graph per point in time, like the yearly survey. Write them as a dict
``{time: graph}``, or as a list, whose times are then ``0, 1, ...``. A node is present at a time if
it is in that snapshot, even when it has no edges:

>>> import networkx as nx
>>> import nx_backbone as nb
>>> S = {
...     0: nx.Graph([("ann", "bob")]),
...     1: nx.Graph([("ann", "bob"), ("bob", "cat")]),
...     2: nx.Graph(),
...     3: nx.Graph([("bob", "cat")]),
... }
>>> S[2].add_node("dan")  # present at time 2, but with no contacts

**Events** happen at one moment, like the calls. Put all of them into one
:class:`~networkx.MultiGraph` (or :class:`~networkx.MultiDiGraph`, if they have a direction), a kind
of graph in which two nodes can have several edges. Each event is one edge, with its time in the
``time`` attribute:

>>> E = nx.MultiGraph()
>>> E.add_edges_from([
...     ("ann", "bob", {"time": 0.5}),
...     ("ann", "bob", {"time": 1.2, "weight": 3}),
...     ("bob", "cat", {"time": 3.7}),
... ])
[0, 1, 0]

**Spans** last from a ``start`` to an ``end``, like the stays in a room. They also go into one
multigraph. A span includes its start and excludes its end, which is written ``[start, end)``. So
a stay that ends at 2 and another that starts at 2 do not overlap:

>>> P = nx.MultiGraph()
>>> P.add_edges_from([
...     ("ann", "bob", {"start": 0, "end": 2}),
...     ("bob", "cat", {"start": 1, "end": 4}),
... ])
[0, 0]

:func:`~nx_backbone.temporal_form` says which form you have, so you can check that the package reads
your data as you meant it. If your attributes have other names, pass them as ``time=``, ``start=`` or
``end=``:

>>> nb.temporal_form(S), nb.temporal_form(E), nb.temporal_form(P)
('snapshots', 'events', 'spans')

.. page-figure:: temporal/forms

Snapshots to events, and back
-----------------------------

:func:`~nx_backbone.events_from_snapshots` writes one event for each edge of each snapshot. Its time
is the key of the snapshot:

>>> M = nb.events_from_snapshots(S)
>>> sorted((u, v, t) for u, v, t in M.edges(data="time"))
[('ann', 'bob', 0), ('ann', 'bob', 1), ('bob', 'cat', 1), ('bob', 'cat', 3)]

A list of events has no place for the empty snapshot at time 2, or for ``dan``, who had no contacts.
Yet both are information: we know that nobody met at time 2, which is not the same as having no
data. So the converter writes them down in ``M.graph["temporal"]``.
:func:`~nx_backbone.snapshots_from_events` uses that record to give the snapshots back exactly:

>>> R = nb.snapshots_from_events(M)
>>> list(R), list(R[2])
([0, 1, 2, 3], ['dan'])
>>> all(nx.utils.graphs_equal(R[t], S[t]) for t in S)
True

If you want to rename nodes with
:func:`networkx.relabel_nodes <networkx.relabel.relabel_nodes>`, do so before you convert. The record
keeps the old names, so after a renaming it no longer fits, and it is ignored with a warning.

Snapshots to spans, and back
----------------------------

If an edge is in several snapshots in a row, :func:`~nx_backbone.spans_from_snapshots` merges them
into one span. The span ends at the time of the next snapshot. For the last snapshot there is no next
one. The times here are evenly spaced, so it gets the length of one step. If yours are not,
pass ``freq=`` or ``end_time=``:

>>> M = nb.spans_from_snapshots(S)
>>> sorted((u, v, d["start"], d["end"]) for u, v, d in M.edges(data=True))
[('ann', 'bob', 0, 2), ('bob', 'cat', 1, 2), ('bob', 'cat', 3, 4)]
>>> R = nb.snapshots_from_spans(M)
>>> all(nx.utils.graphs_equal(R[t], S[t]) for t in S)
True

Events to snapshots: binning
----------------------------

Most methods need steps, not single moments: you want to know in how many *weeks* two people
called each other. Putting events into such steps is called binning. You choose the width of
a bin with ``freq=``. The first bin starts at ``origin``, by default at the earliest event, and every
bin includes its start and excludes its end.

Several events of the same pair in one bin become one edge. Its ``weight`` is the sum of their
weights, where a missing weight counts as 1, and its ``edge_count`` is their number:

>>> B = nb.snapshots_from_events(E, freq=1, origin=0)
>>> {t: sorted(G.edges(data="weight")) for t, G in B.items()}
{0: [('ann', 'bob', 1)], 1: [('ann', 'bob', 3)], 2: [], 3: [('bob', 'cat', 1)]}
>>> B = nb.snapshots_from_events(E, freq=2, origin=0)
>>> B[0]["ann"]["bob"]
{'edge_count': 2, 'weight': 4}

Two details matter later. Empty bins between the first and the last event are kept, as time 2
above. And a node is present in a bin only if it has an event there, so ``cat`` is absent from bin
0.

To combine the weights in another way, pass ``aggregate="count"``, ``"max"``, ``"min"`` or
``"mean"``, as in :func:`~nx_backbone.multigraph_to_weighted`. Without ``freq``, every distinct time
becomes its own snapshot.

The width of the bins is your decision, and it changes the results. Narrow bins are mostly empty,
and wide ones hide when things happened. Choose the width that fits your question, and try another
one to see whether your conclusions stay.

.. page-figure:: temporal/binning

Spans to snapshots
------------------

A span counts in every bin that it overlaps, even if only for a moment:

>>> B = nb.snapshots_from_spans(P, freq=1)
>>> {t: sorted(G.edges) for t, G in B.items()}
{0: [('ann', 'bob')], 1: [('ann', 'bob'), ('bob', 'cat')], 2: [('bob', 'cat')], 3: [('bob', 'cat')]}

Without ``freq``, a new snapshot starts whenever a span starts or ends, so each snapshot is a
period in which nothing changes:

>>> {t: sorted(G.edges) for t, G in nb.snapshots_from_spans(P).items()}
{0: [('ann', 'bob')], 1: [('ann', 'bob'), ('bob', 'cat')], 2: [('bob', 'cat')]}

Events to spans
---------------

Sometimes several events are really one contact, such as the messages of one conversation.
:func:`~nx_backbone.spans_from_events` gives each event a length, its ``duration``. It then merges the
events of a pair that overlap or touch, or that are at most ``gap`` apart:

>>> M = nb.spans_from_events(E, duration=1)
>>> sorted((u, v, d["start"], d["end"]) for u, v, d in M.edges(data=True))
[('ann', 'bob', 0.5, 2.2), ('bob', 'cat', 3.7, 4.7)]

Spans to events
---------------

:func:`~nx_backbone.events_from_spans` keeps the start of each span by default. With ``freq``, it
writes one event for each bin that the span overlaps. If you then bin the events, you get the
same snapshots as from the spans:

>>> sorted(t for *_, t in nb.events_from_spans(P).edges(data="time"))
[0, 1]
>>> sorted(t for *_, t in nb.events_from_spans(P, freq=1).edges(data="time"))
[0, 1, 1, 2, 3]

One function for all directions
-------------------------------

You do not have to remember all these names. :func:`~nx_backbone.convert_temporal` finds out which
form you have and calls the right converter with your arguments:

>>> B = nb.convert_temporal(E, to="snapshots", freq=2, origin=0)
>>> list(B)
[0, 2]

Collapsing to a static weighted graph
-------------------------------------

If time is not part of your question, you can add everything up.
:func:`~nx_backbone.flatten_temporal` turns any of the three forms into one ordinary graph with one
edge per pair, and then every method for weighted networks applies.

The ``weight`` of an edge combines the weights of all observations of the pair, where a missing
weight counts as 1. ``n_obs`` is the number of observations, and ``first`` and ``last`` say when the
pair was first and last seen. Nodes without edges in the snapshots are kept:

>>> H = nb.flatten_temporal(S)
>>> sorted(H.edges(data=True))
[('ann', 'bob', {'weight': 2, 'n_obs': 2, 'first': 0, 'last': 1}), ('bob', 'cat', {'weight': 2, 'n_obs': 2, 'first': 1, 'last': 3})]
>>> sorted(H)
['ann', 'bob', 'cat', 'dan']

You choose how to combine the weights with ``aggregate=``: ``"sum"``, ``"count"``, ``"mean"``,
``"max"`` or ``"min"``. Ann and Bob had two events, one with a weight of 3, so the sum is 4 and the
count is 2:

>>> sorted(nb.flatten_temporal(E).edges(data="weight"))
[('ann', 'bob', 4), ('bob', 'cat', 1)]
>>> sorted(nb.flatten_temporal(E, aggregate="count").edges(data="weight"))
[('ann', 'bob', 2), ('bob', 'cat', 1)]

For spans, ``aggregate="duration"`` uses the time that each pair was in contact. Where two spans
overlap, that time counts once. Every edge also gets this time as ``active_time``. To look at one
period only, pass ``window=(t0, t1)``. It includes ``t0``, excludes ``t1``, and cuts spans off at both
ends:

>>> sorted(nb.flatten_temporal(P, aggregate="duration").edges(data="weight"))
[('ann', 'bob', 2), ('bob', 'cat', 3)]
>>> sorted(nb.flatten_temporal(P, aggregate="duration", window=(1, 3)).edges(data="weight"))
[('ann', 'bob', 1), ('bob', 'cat', 2)]

Twenty messages in one evening and one message on each of twenty evenings have the same count, but
only the second pair is in touch regularly. To count the evenings instead of the messages, bin
first and then flatten:

>>> sorted(nb.flatten_temporal(nb.snapshots_from_events(E, freq=1, origin=0)).edges(data="n_obs"))
[('ann', 'bob', 2), ('bob', 'cat', 1)]

After this step, the order of the observations is gone, except for ``first``, ``last`` and
``active_time``. If you want to know whether an edge lasts, or grows, do not flatten. The temporal
backbone scores, such as :func:`~nx_backbone.observation_fraction` and
:func:`~nx_backbone.persistence`, look at how each edge behaves over time. With ``null=``, these two
also test their score (:ref:`temporal-null-tests`).

Datetimes and pandas
--------------------

So far, times were plain numbers. Real data have dates. You can use Python's
:class:`datetime.datetime`, with a :class:`datetime.timedelta` as the width of a bin, and need no
other library. With pandas, you can also write the width as text, such as ``freq="1D"`` for a day or
``"MS"`` for calendar months.

If your data are a table with a row per event, :func:`~nx_backbone.from_event_table` reads it from a
``DataFrame`` (or a row per span, if you pass ``end=``). :func:`~nx_backbone.to_event_table` writes
one back:

>>> import pandas as pd
>>> df = pd.DataFrame({
...     "source": ["ann", "ann", "bob"],
...     "target": ["bob", "bob", "cat"],
...     "time": pd.to_datetime(["2024-01-01 09:00", "2024-01-01 17:00", "2024-01-03 08:00"]),
... })
>>> M = nb.from_event_table(df)
>>> daily = nb.snapshots_from_events(M, freq="1D", origin=pd.Timestamp("2024-01-01"))
>>> {str(t.date()): G.number_of_edges() for t, G in daily.items()}
{'2024-01-01': 1, '2024-01-02': 0, '2024-01-03': 1}
>>> nb.to_event_table(M).equals(df)
True

Look at ``origin`` here. Without it, the bins would start at the earliest event, so a "day" would
run from 9:00 to 9:00. If the same row occurs twice in the table, it counts as two events.

Three things go wrong easily with real times:

- **Text.** Times read from a file may still be text, and in alphabetical order ``"10"`` comes
  before ``"9"``. Convert them first, for example with ``pd.to_datetime``.
- **Time zones.** If your times have a time zone, a step of whole days goes from midnight to
  midnight, even on the days when the clocks change. In autumn, one hour occurs twice on the
  clock. If two events cannot be told apart for that reason, you get an error. Convert the times to
  UTC to avoid this.
- **Durations.** For datetimes, ``aggregate="duration"`` gives each pair a ``timedelta`` as
  its weight. The backbone methods need numbers, so convert it, for example to hours::

      from datetime import timedelta

      for u, v, d in H.edges(data=True):
          d["weight"] = d["weight"] / timedelta(hours=1)

.. _temporal-wikipedia:

A real example: 25 years of Wikipedia
-------------------------------------

This example uses most of the page. :func:`~nx_backbone.load_events` has the 24,744 edits that
registered people made to 236 Wikipedia articles on network theory. Which articles share editors
year after year? First cut the edits into calendar years:

>>> edits = nb.load_events("wikipedia_editors")
>>> years = nb.snapshots_from_events(edits, freq="YS", origin=pd.Timestamp("2001-01-01"))
>>> len(years)
26

Then link two articles in each year in which someone edited both. An article that did not exist yet
cannot share an editor, so it should not count against a pair that one article was missing. An
article is therefore present from the year in which it was created, even in years without an edit:

>>> created = {a: pd.Timestamp(day) for a, day in edits.nodes(data="created") if day}
>>> shared = {}
>>> for year, B in years.items():
...     shared[year] = nb.simple_projection(B, [a for a in created if a in B])
...     shared[year].add_nodes_from(a for a, day in created.items() if day.year <= year.year)

:func:`~nx_backbone.observation_fraction` counts in how many of these years each pair shared an
editor. Popular articles do so often, with almost any other article. With
``null="configuration"``, the function tests for that. It compares each pair with random years in
which every article shares editors with as many others as in reality, but not with the same ones:

>>> H = nb.observation_fraction(shared, null="configuration")
>>> lasting = nb.threshold_filter(H, "obs_pvalue", 0.05, mtc="bh")
>>> H.number_of_edges(), lasting.number_of_edges()
(8144, 50)
>>> best = sorted(lasting.edges(data=True), key=lambda e: e[2]["obs_pvalue"])
>>> for u, v, d in best[:2]:
...     print(f"{u} - {v}: {d['n_obs']} of {d['n_eligible']} years")
Critical path method - Program evaluation and review technique: 15 of 24 years
Metcalfe's law - Reed's law: 11 of 25 years

If you ignore time and test all years at once, only 6 pairs share more editors than chance explains
(:doc:`datasets`), and neither of these two is among them. They stand out because of their
regularity. But be careful with the conclusion: the test counts years, not people. One person who
edits both articles every year is enough.

Other temporal network libraries
--------------------------------

If you already work with DyNetX, teneto, or pathpy, you can exchange networks with them.
:func:`~nx_backbone.from_dynetx`, :func:`~nx_backbone.from_teneto`, and
:func:`~nx_backbone.from_pathpy` return events (or spans, for DyNetX interactions with an end). The
matching ``to_*`` functions take any form that the library can hold. These libraries need integer
times, except that teneto takes snapshots with any keys, so bin and number the steps first::

    M = nb.from_dynetx(DG)                            # events or spans
    daily = nb.snapshots_from_events(events, freq="1D")
    tnet = nb.to_teneto(daily)                        # days as time labels
    tn = nb.to_pathpy(list(daily.values()))           # days numbered 0, 1, ...

:ref:`temporal-interop` lists the extras and supported versions.

What each conversion keeps
--------------------------

Use this table to look up what you may lose before you convert.

.. list-table::
   :header-rows: 1
   :widths: 30 35 35

   * - Conversion
     - Keeps
     - Loses
   * - ``events_from_snapshots``, then ``snapshots_from_events``
     - Everything: times (empty snapshots too), nodes (isolated too), and
       node, edge and graph attributes, through ``M.graph["temporal"]``
     - Nothing (a list comes back as a dict; edge order may change)
   * - ``spans_from_snapshots``, then ``snapshots_from_spans``
     - Everything, as above; runs split where an edge's attributes change
     - Nothing (as above)
   * - ``snapshots_from_events`` / ``snapshots_from_spans`` (binning)
     - Which pairs interact in each bin, the combined ``weight``, the
       ``edge_count``, attributes shared within the bin, and node attributes
     - Times within a bin, unshared attributes, nodes with no event in a
       bin
   * - ``spans_from_events``
     - Each merged span's extent, combined ``weight``, ``edge_count`` and
       shared attributes; nodes and graph attributes
     - Event times inside a merged span (none merge with ``gap=None``)
   * - ``events_from_spans``
     - Onsets (default), or the bins each span overlaps (``freq=``); other
       attributes, nodes and graph attributes
     - Durations (default) or times within a bin (``freq=``)
   * - ``flatten_temporal``
     - One edge per pair: combined ``weight``, ``n_obs``, ``first``,
       ``last`` (and ``active_time`` for spans), shared attributes; nodes
       (isolated too, without a window) and graph attributes
     - The order and timing of observations, unshared attributes
   * - ``from_event_table`` / ``to_event_table``
     - Endpoints, times, ends, weights and edge attributes
     - Node and graph attributes, isolated nodes, the
       ``graph["temporal"]`` record
   * - ``to_dynetx``, then ``from_dynetx``
     - Nodes, times, ends, weights, node and graph attributes, the
       ``graph["temporal"]`` record
     - Other edge attributes; the boundary between touching unweighted spans
   * - ``to_teneto``, then ``from_teneto``
     - Nodes, times and weights
     - Node, graph and other edge attributes, empty snapshots
   * - ``to_pathpy``, then ``from_pathpy``
     - Nodes, times and whole weights (as repeated edges)
     - Node, graph and other edge attributes, empty snapshots
