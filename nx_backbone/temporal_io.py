"""
Temporal network interoperability adapters.

:mod:`nx_backbone.temporal` represents a network observed over time as
snapshots, or as a multigraph of events or spans.  This module converts those
forms to and from three temporal network libraries:

- **DyNetX** ``DynGraph`` and ``DynDiGraph`` (interactions with a time and an
  optional end): :func:`~nx_backbone.from_dynetx`,
  :func:`~nx_backbone.to_dynetx`;
- **teneto** ``TemporalNetwork`` (contacts at numbered time points):
  :func:`~nx_backbone.from_teneto`, :func:`~nx_backbone.to_teneto`;
- **pathpy** 2 ``TemporalNetwork`` (directed time-stamped edges):
  :func:`~nx_backbone.from_pathpy`, :func:`~nx_backbone.to_pathpy`.

The libraries are imported lazily, and only by the ``to_*`` functions; none is
a required dependency.  For pandas tables see
:func:`~nx_backbone.from_event_table`.

**What survives.** ``from_X(to_X(T))`` keeps node labels, isolated nodes,
directedness, times and weights, and with DyNetX also ends, node attributes and
graph attributes.  Edge attributes other than the weight are never written.
Each library holds less than a multigraph does, and the functions raise rather
than drop what does not fit:

=====================  =================  =====================  ==================
What                   DyNetX             teneto                 pathpy
=====================  =================  =====================  ==================
Spans (ends)           yes                no                     no
Times                  integers           integers, or any       integers
                                          snapshot keys
Weights                yes                yes                    whole numbers
Parallel edges at one  no                 no                     yes
time
=====================  =================  =====================  ==================

Bin the input first to fit it: :func:`~nx_backbone.snapshots_from_events` and
:func:`~nx_backbone.snapshots_from_spans` turn any times into steps and
combine parallel edges, and ``list(snapshots.values())`` numbers the steps
``0, 1, 2, ...`` for the libraries that need integer times.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
from itertools import pairwise
from numbers import Integral
from typing import TYPE_CHECKING, Any, Literal

import networkx as nx

from nx_backbone._docstrings import append_complexity_docstrings
from nx_backbone.hypergraph import _sorted_labels
from nx_backbone.hypergraph_io import _require
from nx_backbone.temporal import (
    RECORD,
    _add_edge,
    _missing,
    _pair,
    _pandas,
    _read_edges,
    _snapshots,
    events_from_snapshots,
    temporal_form,
)

if TYPE_CHECKING:
    from nx_backbone._typing import TemporalNetwork

__all__ = [
    "from_dynetx",
    "to_dynetx",
    "from_teneto",
    "to_teneto",
    "from_pathpy",
    "to_pathpy",
]


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------


def _multigraph(directed):
    return nx.MultiDiGraph() if directed else nx.MultiGraph()


def _integer(t, library):
    if isinstance(t, Integral) and not isinstance(t, bool):
        return int(t)
    raise TypeError(
        f"{library} needs integer times; got {t!r}. Bin the events or spans with "
        "snapshots_from_events or snapshots_from_spans, or number the snapshots "
        "0, 1, 2, ... with list(snapshots.values())."
    )


def _no_spans(T, library, time):
    """Reject span input for a library whose contacts have no duration."""
    if isinstance(T, nx.MultiGraph) and T.number_of_edges():
        if not any(_missing(d.get(time)) for *_, d in T.edges(data=True)):
            return  # events, whatever other attributes they have
    if temporal_form(T, time=time) == "spans":
        raise nx.NetworkXNotImplemented(
            f"{library} contacts have a time but no end, so spans cannot be "
            "converted; use events_from_spans or snapshots_from_spans first."
        )


def _weight_of(d, weight):
    """The weight of an edge, or None when it has none."""
    w = None if weight is None else d.get(weight)
    return None if _missing(w) else w


def _parallel(u, v, t, library):
    return ValueError(
        f"{library} records at most one contact of a node pair at a time, but "
        f"({u!r}, {v!r}) has more than one at time {t!r}. Combine them first, for "
        "example with snapshots_from_events or snapshots_from_spans."
    )


# ---------------------------------------------------------------------------
# DyNetX
# ---------------------------------------------------------------------------


def from_dynetx(
    DG: Any,
    form: Literal["events", "spans"] | None = None,
    time: str = "time",
    start: str = "start",
    end: str = "end",
    weight: str = "weight",
) -> nx.MultiGraph:
    """Convert a DyNetX dynamic graph to events or spans.

    Parameters
    ----------
    DG : dynetx.DynGraph or dynetx.DynDiGraph
        The dynamic graph.
    form : {"events", "spans"} or None, optional (default=None)
        ``"events"`` returns one event per interaction per snapshot;
        ``"spans"`` one span per period in which an interaction is present.
        ``None`` returns the form :func:`to_dynetx` was given, or, for any
        other graph, spans if *DG* records that some interaction vanishes and
        events otherwise.
    time : str, optional (default="time")
        Edge attribute that stores each event's time.
    start, end : str, optional (default="start", "end")
        Edge attributes that store each span's start and end.
    weight : str, optional (default="weight")
        Edge attribute that stores each contact's weight, if *DG* has weights
        (see Notes).

    Returns
    -------
    M : MultiGraph or MultiDiGraph
        Events or spans, directed if *DG* is, with every node of *DG* and its
        node and graph attributes.

    Raises
    ------
    TypeError
        If *DG* is not a DyNetX graph.
    ValueError
        If *form* is not a known form.

    See Also
    --------
    to_dynetx : The inverse conversion.
    snapshots_from_events, snapshots_from_spans

    Notes
    -----
    DyNetX stores the snapshots in which an interaction is present as closed
    integer intervals: ``add_interaction(u, v, t=1, e=5)`` is present in
    snapshots 1 to 4.  The span is the half-open ``[1, 5)``.  An interaction
    added without an end is present in one snapshot and becomes an
    instantaneous span (``start == end``).  In a graph made with
    ``edge_removal=False`` nothing vanishes, so an interaction lasts from its
    first snapshot through the last snapshot of the graph.

    DyNetX merges interactions of a node pair that follow one another without
    a gap, and records the end of three or more consecutive ones even if none
    was given, so ``form=None`` reads such events as spans; pass
    ``form="events"`` for them.

    DyNetX has no weights of its own.  A ``"weight"`` in the data of a node
    pair (``DG[u][v]["weight"]``) applies to all its contacts, unless it is a
    dict ``{start: weight}`` as :func:`to_dynetx` writes, which gives the
    weight of the contact that starts at each time.

    Interactions are read from ``DG.edges``, because the
    ``DynDiGraph.interactions`` of DyNetX 0.3.2 reverses them.

    Examples
    --------
    >>> import dynetx as dn  # doctest: +SKIP
    >>> import nx_backbone as nb
    >>> DG = dn.DynGraph()  # doctest: +SKIP
    >>> DG.add_interaction("a", "b", t=1, e=5)  # doctest: +SKIP
    >>> list(nb.from_dynetx(DG).edges(data=True))  # doctest: +SKIP
    [('a', 'b', {'start': 1, 'end': 5})]
    >>> [t for *_, t in nb.from_dynetx(DG, form="events").edges(data="time")]  # doctest: +SKIP
    [1, 2, 3, 4]
    """
    if not (hasattr(DG, "stream_interactions") and hasattr(DG, "edge_removal")):
        raise TypeError(
            f"Expected a dynetx DynGraph or DynDiGraph; got {type(DG).__name__}."
        )
    if form not in (None, "events", "spans"):
        raise ValueError(f"form must be 'events', 'spans' or None; got {form!r}.")
    directed = DG.is_directed()
    vanished = {
        (_pair(u, v, directed), t)
        for u, v, op, t in DG.stream_interactions()
        if op == "-"
    }
    record = DG.graph.get(RECORD)
    recorded = record.get("form") if isinstance(record, Mapping) else None
    if form is None:
        if recorded in ("events", "spans"):
            form = recorded
        else:
            form = "spans" if vanished or not DG.edge_removal else "events"

    M = _multigraph(directed)
    M.graph.update(DG.graph)
    M.add_nodes_from(DG.nodes(data=True))
    last = None if DG.edge_removal else max(DG.temporal_snapshots_ids(), default=None)
    for u, v, d in DG.edges(data=True):
        w = d.get("weight")
        by_start = w if isinstance(w, Mapping) else None
        intervals = d["t"] if DG.edge_removal else [(d["t"][0][0], last)]
        for a, b in _disjoint(intervals):
            cuts = [k for k in by_start or () if isinstance(k, Integral) and a < k <= b]
            ends = not DG.edge_removal or (_pair(u, v, directed), b + 1) in vanished
            for s, e in pairwise([a, *sorted(cuts), b + 1]):
                x = w if by_start is None else by_start.get(s)
                data = {} if _missing(x) else {weight: x}
                if form == "events":
                    for t in range(s, e):
                        _add_edge(M, u, v, data, {time: t})
                elif ends:
                    _add_edge(M, u, v, data, {start: s, end: e})
                else:
                    for t in range(s, e):
                        _add_edge(M, u, v, data, {start: t, end: t})
    # Keep the record of the snapshots the graph was made from, but not one of
    # another form, nor the bare form marker unless M has no edge to show it.
    if recorded != form or (set(record) == {"form"} and M.number_of_edges()):
        M.graph.pop(RECORD, None)
    return M


def _disjoint(intervals):
    """Non-empty, non-overlapping parts of closed intervals sorted by start."""
    # DyNetX keeps repeated and nested interactions as extra intervals, and one
    # that vanishes when it appears as [t, t - 1]; none adds any presence.
    covered = None
    for a, b in intervals:
        if covered is not None:
            a = max(a, covered + 1)
        if b >= a:
            yield a, b
            covered = b


def to_dynetx(
    T: TemporalNetwork,
    time: str = "time",
    start: str = "start",
    end: str = "end",
    weight: str | None = "weight",
) -> Any:
    """Convert a temporal network to a DyNetX dynamic graph.

    Parameters
    ----------
    T : dict, list, MultiGraph or MultiDiGraph
        Events, spans, or snapshots (written as the events of
        :func:`events_from_snapshots`).  Times must be integers, and the
        contacts of a node pair must not overlap.
    time : str, optional (default="time")
        Edge attribute holding an event's time.
    start, end : str, optional (default="start", "end")
        Edge attributes holding a span's start and end.
    weight : str or None, optional (default="weight")
        Edge attribute holding the weight.  ``None`` writes no weights.

    Returns
    -------
    DG : dynetx.DynGraph or dynetx.DynDiGraph
        Directed if *T* is.  An event is an interaction at its time; a span
        is an interaction with ``t=start`` and ``e=end``.  Nodes (isolated
        ones too), node attributes and graph attributes are kept.

    Raises
    ------
    ImportError
        If ``dynetx`` is not installed.
    TypeError
        If a time is not an integer, or *T* is not a temporal network.
    ValueError
        If a node pair has overlapping spans, or two events at one time.
    NetworkXError
        If the form of *T* cannot be determined (see :func:`temporal_form`).

    See Also
    --------
    from_dynetx : The inverse conversion.
    events_from_snapshots, spans_from_snapshots

    Notes
    -----
    ``from_dynetx(to_dynetx(T))`` keeps the nodes, times, ends, weights and
    attributes of nodes and graph.  For snapshots it returns their events with
    the ``graph["temporal"]`` record, so
    ``snapshots_from_events(from_dynetx(to_dynetx(S)))`` gives back *S*, empty
    snapshots and isolated nodes included.  Not kept:

    - edge attributes other than the weight;
    - where one unweighted contact ends and the next of the same pair begins,
      if they touch: DyNetX stores spans ``[0, 2)`` and ``[2, 5)`` as one
      interaction, which comes back as ``[0, 5)``.

    DyNetX has one data dict per node pair, not per interaction, so weights go
    in ``DG[u][v]["weight"]`` as a dict ``{start: weight}``.  DyNetX's own
    functions ignore it.  In a pair where only some contacts have a weight, the
    others get 1.

    Examples
    --------
    >>> import networkx as nx
    >>> import nx_backbone as nb
    >>> M = nx.MultiGraph([("a", "b", {"start": 1, "end": 5, "weight": 2.5})])
    >>> DG = nb.to_dynetx(M)  # doctest: +SKIP
    >>> DG.has_interaction("a", "b", t=4), DG.has_interaction("a", "b", t=5)  # doctest: +SKIP
    (True, False)
    >>> list(nb.from_dynetx(DG).edges(data=True))  # doctest: +SKIP
    [('a', 'b', {'weight': 2.5, 'start': 1, 'end': 5})]
    """
    dn = _require("dynetx")
    form = temporal_form(T, time=time, start=start, end=end)
    if isinstance(T, nx.Graph):
        M = T
    else:
        M, form = events_from_snapshots(T, time=time), "events"
    names = [(start, "start"), (end, "end")] if form == "spans" else [(time, "time")]
    # Per pair: its orientation in the first contact, and (start, end, weight)
    # contacts, with end None for an event or instantaneous span.  DyNetX keys
    # its stream by orientation, so a pair is always written the same way.
    pairs: dict[Any, Any] = {}
    for u, v, d, *when in _read_edges(M, names, form):
        when = [_integer(t, "DyNetX") for t in when]
        s, e = when[0], when[-1]
        contact = (s, e if e > s else None, _weight_of(d, weight))
        pairs.setdefault(_pair(u, v, M.is_directed()), (u, v, []))[2].append(contact)

    DG = dn.DynDiGraph() if M.is_directed() else dn.DynGraph()
    DG.graph.update(M.graph)
    record = M.graph.get(RECORD)
    if not (isinstance(record, Mapping) and record.get("form") == form):
        DG.graph[RECORD] = {"form": form}
    DG.add_nodes_from(M.nodes(data=True))
    for u, v, contacts in pairs.values():
        contacts.sort(key=lambda c: c[0])
        for (s, e, _), (nxt, *_) in pairwise(contacts):
            if nxt < (s + 1 if e is None else e):
                raise _parallel(u, v, nxt, "DyNetX")
        # Join touching spans here: DyNetX joins them too, but leaves the first
        # one's end in its interaction stream.
        merged: list[Any] = []
        for s, e, _ in contacts:
            if merged and merged[-1][1] == s:
                merged[-1][1] = s + 1 if e is None else e
            else:
                merged.append([s, e])
        for s, e in merged:
            DG.add_interaction(u, v, t=s, e=e)
        if any(w is not None for *_, w in contacts):
            DG[u][v]["weight"] = {s: 1 if w is None else w for s, _, w in contacts}
    return DG


# ---------------------------------------------------------------------------
# teneto
# ---------------------------------------------------------------------------


def _teneto_contacts(tnet):
    """``(i, j, t, weight or None)`` rows of a teneto network in any storage."""
    network = tnet.network
    if getattr(tnet, "hdf5", False):
        network = _pandas("teneto networks stored as HDF5").read_hdf(network)
    elif not tnet.sparse:  # a node x node x time array
        i, j, t = (x.tolist() for x in network.nonzero())
        w = network[network.nonzero()].tolist()
        weighted, directed = tnet.nettype[0] == "w", tnet.nettype[1] == "d"
        return [
            (a, b, c, x if weighted else None)
            for a, b, c, x in zip(i, j, t, w)
            if directed or a <= b
        ]
    columns = [network[c].tolist() for c in ("i", "j", "t")]
    if "weight" in network.columns:
        columns.append(network["weight"].tolist())
    else:
        columns.append([None] * len(columns[0]))
    return list(zip(*columns))


def from_teneto(tnet: Any, time: str = "time", weight: str = "weight") -> nx.MultiGraph:
    """Convert a teneto temporal network to timestamped events.

    Parameters
    ----------
    tnet : teneto.TemporalNetwork
        The temporal network, in any of teneto's storage formats (contact
        table, array, or HDF5 file).
    time : str, optional (default="time")
        Edge attribute that stores each event's time.
    weight : str, optional (default="weight")
        Edge attribute that stores each event's weight, if *tnet* is weighted.

    Returns
    -------
    M : MultiGraph or MultiDiGraph
        One event per contact, directed if ``tnet.nettype`` is ``"bd"`` or
        ``"wd"``, with all ``tnet.N`` nodes.  Nodes are ``tnet.nodelabels``
        if set, else teneto's node numbers.  An event's time is its entry of
        ``tnet.timelabels`` if set (counting from ``tnet.starttime``), else
        teneto's time value.

    Raises
    ------
    TypeError
        If *tnet* is not a teneto ``TemporalNetwork``.
    ValueError
        If ``nodelabels`` or ``timelabels`` do not cover the nodes or times.
    ImportError
        If *tnet* is stored as HDF5 and pandas or PyTables is not installed.

    See Also
    --------
    to_teneto : The inverse conversion.
    snapshots_from_events

    Notes
    -----
    Time points without a contact leave no event;
    ``snapshots_from_events(M, freq=1)`` restores those between the first and
    the last contact when times are integers.

    Examples
    --------
    >>> from teneto import TemporalNetwork  # doctest: +SKIP
    >>> import nx_backbone as nb
    >>> tnet = TemporalNetwork(
    ...     from_edgelist=[[0, 1, 0, 2.0], [1, 2, 3, 0.5]],
    ...     nettype="wu",
    ...     nodelabels=["a", "b", "c"],
    ... )  # doctest: +SKIP
    >>> list(nb.from_teneto(tnet).edges(data=True))  # doctest: +SKIP
    [('a', 'b', {'time': 0, 'weight': 2.0}), ('b', 'c', {'time': 3, 'weight': 0.5})]
    """
    if not (hasattr(tnet, "network") and hasattr(tnet, "netshape")):
        raise TypeError(
            f"Expected a teneto TemporalNetwork; got {type(tnet).__name__}."
        )
    contacts = _teneto_contacts(tnet)
    n = max(int(tnet.N), int(tnet.netshape[0]))
    labels = range(n) if tnet.nodelabels is None else list(tnet.nodelabels)
    if len(labels) != n:
        raise ValueError(f"tnet has {n} nodes but {len(labels)} nodelabels.")
    times, first = tnet.timelabels, tnet.starttime or 0
    # An empty teneto network may have no nettype; teneto's default is undirected.
    M = _multigraph(getattr(tnet, "nettype", "wu")[1] == "d")
    M.add_nodes_from(labels)
    for i, j, t, w in contacts:
        if isinstance(t, float) and t.is_integer():
            t = int(t)  # teneto stores whole columns as floats after some edits
        if times is not None:
            k = t - first
            if not (isinstance(k, Integral) and 0 <= int(k) < len(times)):
                raise ValueError(
                    f"tnet.timelabels has {len(times)} labels and does not cover "
                    f"time {t!r} (counting from starttime={first!r})."
                )
            t = times[k]
        data = {time: t} if _missing(w) else {time: t, weight: w}
        _add_edge(M, labels[int(i)], labels[int(j)], data)
    return M


def to_teneto(
    T: TemporalNetwork, time: str = "time", weight: str | None = "weight"
) -> Any:
    """Convert events or snapshots to a teneto temporal network.

    Parameters
    ----------
    T : dict, list, MultiGraph or MultiDiGraph
        Snapshots with any times, or events with integer times.
    time : str, optional (default="time")
        Edge attribute holding an event's time.
    weight : str or None, optional (default="weight")
        Edge attribute holding the weight.  If no edge has one, or with
        ``None``, the network is binary; otherwise a missing weight is 1.

    Returns
    -------
    tnet : teneto.TemporalNetwork
        A network of type ``"bu"``, ``"bd"``, ``"wu"`` or ``"wd"``.  teneto
        numbers nodes and time points from 0; the labels are kept in
        ``tnet.nodelabels`` (natural order when they are mutually comparable,
        otherwise by ``repr``) and ``tnet.timelabels``, where
        :func:`from_teneto` finds them.

    Raises
    ------
    ImportError
        If ``teneto`` cannot be imported.
    TypeError
        If an event's time is not an integer, or *T* is not a temporal
        network.
    ValueError
        If a node pair has two events at one time.
    NetworkXNotImplemented
        If *T* is spans: teneto contacts have no duration.
    NetworkXError
        If the form of *T* cannot be determined (see :func:`temporal_form`).

    See Also
    --------
    from_teneto : The inverse conversion.
    snapshots_from_events, snapshots_from_spans

    Notes
    -----
    teneto networks are sequences of evenly spaced time points.  Each snapshot
    is one time point, whatever the gap to the next.  Events get one time point
    per integer from the first time to the last, so teneto's durations and
    inter-contact times are in the units of *time*; bin sparse times such as
    Unix seconds with :func:`snapshots_from_events` first.

    ``from_teneto(to_teneto(T))`` keeps nodes, times and weights.  Node, graph
    and other edge attributes are not written, and neither is which nodes are
    in which snapshot: in teneto every node is present throughout.

    teneto 0.5.3, the latest release (2021), needs ``nilearn<0.14`` and
    Matplotlib to be importable; ``pip install "nx-backbone[teneto]"`` installs
    both.

    Examples
    --------
    >>> import networkx as nx
    >>> import nx_backbone as nb
    >>> S = {2020: nx.Graph([("a", "b")]), 2025: nx.Graph([("b", "c")])}
    >>> tnet = nb.to_teneto(S)  # doctest: +SKIP
    >>> tnet.netshape, tnet.nodelabels, tnet.timelabels  # doctest: +SKIP
    ((3, 2), ['a', 'b', 'c'], [2020, 2025])
    >>> list(nb.from_teneto(tnet).edges(data="time"))  # doctest: +SKIP
    [('a', 'b', 2020), ('b', 'c', 2025)]
    """
    teneto = _require("teneto", pip_name='"nx-backbone[teneto]"')
    _no_spans(T, "teneto", time)
    times: Any
    if isinstance(T, nx.Graph):
        M = T
        rows = [
            (u, v, _integer(t, "teneto"), _weight_of(d, weight))
            for u, v, d, t in _read_edges(M, [(time, "time")], "events")
        ]
        stamps = [t for _, _, t, _ in rows]
        # A range, so that sparse times do not cost a list entry per step.
        times = range(min(stamps), max(stamps) + 1) if stamps else range(0)
        rows = [(u, v, t - times[0], w) for u, v, t, w in rows]
    else:
        items, is_list = _snapshots(T)
        M = events_from_snapshots(T, time=time)
        times = range(len(items)) if is_list else [t for t, _ in items]
        rows = [
            (u, v, k, _weight_of(d, weight))
            for k, (_, G) in enumerate(items)
            for u, v, d in G.edges(data=True)
        ]
    directed = M.is_directed()
    seen = set()
    for u, v, k, _ in rows:
        key = (_pair(u, v, directed), k)
        if key in seen:
            raise _parallel(u, v, times[k], "teneto")
        seen.add(key)

    nodes = _sorted_labels(M.nodes)
    index = {v: i for i, v in enumerate(nodes)}
    weighted = any(w is not None for *_, w in rows)
    edgelist = [
        [index[u], index[v], k, *([1 if w is None else w] if weighted else [])]
        for u, v, k, w in rows
    ]
    return teneto.TemporalNetwork(
        N=len(nodes),
        T=len(times),
        nettype=("w" if weighted else "b") + ("d" if directed else "u"),
        from_edgelist=edgelist or None,  # teneto cannot read an empty list
        diagonal=any(u == v for u, v, *_ in rows),  # else it drops self-loops
        nodelabels=nodes,
        timelabels=times,
    )


# ---------------------------------------------------------------------------
# pathpy
# ---------------------------------------------------------------------------


def from_pathpy(
    tn: Any, directed: bool = True, time: str = "time", weight: str | None = None
) -> nx.MultiGraph:
    """Convert a pathpy temporal network to timestamped events.

    Parameters
    ----------
    tn : pathpy.TemporalNetwork
        A temporal network of pathpy 2.
    directed : bool, optional (default=True)
        pathpy edges are always directed.  ``False`` reads each edge
        ``(u, v; t)`` and its reverse ``(v, u; t)`` as one undirected event,
        the way pathpy (and :func:`to_pathpy`) writes undirected data.
    time : str, optional (default="time")
        Edge attribute that stores each event's time.
    weight : str or None, optional (default=None)
        If given, repeated edges become one event with the number of
        repetitions in this attribute.  ``None`` keeps them as parallel
        events.

    Returns
    -------
    M : MultiDiGraph or MultiGraph
        One event per time-stamped edge, with every node of ``tn.nodes``.

    Raises
    ------
    TypeError
        If *tn* is not a pathpy 2 ``TemporalNetwork``.
    ValueError
        If *directed* is ``False`` and an edge has no reverse.

    See Also
    --------
    to_pathpy : The inverse conversion.
    snapshots_from_events

    Notes
    -----
    pathpy 2 is licensed under the GNU AGPL, version 3 or later.  It is
    optional and not bundled with nx-backbone, and this function does not
    import it.

    Examples
    --------
    >>> import pathpy  # doctest: +SKIP
    >>> import nx_backbone as nb
    >>> tn = pathpy.TemporalNetwork([("a", "b", 1), ("b", "c", 4)])  # doctest: +SKIP
    >>> list(nb.from_pathpy(tn).edges(data=True))  # doctest: +SKIP
    [('a', 'b', {'time': 1}), ('b', 'c', {'time': 4})]
    """
    if not (hasattr(tn, "tedges") and hasattr(tn, "ordered_times")):
        raise TypeError(
            f"Expected a pathpy 2 TemporalNetwork; got {type(tn).__name__}."
        )
    counts = Counter((u, v, t) for u, v, t in tn.tedges)
    if not directed:
        undirected = {}
        for (u, v, t), n in counts.items():
            if (v, u, t) in undirected and u != v:
                continue
            if counts[v, u, t] != n or (u == v and n % 2):
                raise ValueError(
                    f"The edge ({u!r}, {v!r}; {t!r}) has no matching reverse edge, "
                    "so tn is not undirected; pass directed=True."
                )
            undirected[u, v, t] = n // 2 if u == v else n
        counts = Counter(undirected)
    M = _multigraph(directed)
    M.add_nodes_from(tn.nodes)
    for (u, v, t), n in counts.items():
        if weight is not None:
            _add_edge(M, u, v, {time: t, weight: n})
        else:
            M.add_edges_from((u, v, {time: t}) for _ in range(n))
    return M


def to_pathpy(
    T: TemporalNetwork, time: str = "time", weight: str | None = "weight"
) -> Any:
    """Convert events or snapshots to a pathpy temporal network.

    Parameters
    ----------
    T : dict, list, MultiGraph or MultiDiGraph
        Events, or snapshots (written as the events of
        :func:`events_from_snapshots`), with integer times.
    time : str, optional (default="time")
        Edge attribute holding an event's time.
    weight : str or None, optional (default="weight")
        Edge attribute holding the weight.  pathpy counts repeated edges
        instead of storing weights, so an event of weight 3 is written three
        times; a missing weight is 1.  ``None`` writes every event once.

    Returns
    -------
    tn : pathpy.TemporalNetwork
        The time-stamped edges.  Undirected events are written in both
        directions, as pathpy's own readers do.

    Raises
    ------
    ImportError
        If pathpy 2 is not installed.
    TypeError
        If a time is not an integer, or *T* is not a temporal network.
    ValueError
        If a weight is not a positive whole number.
    NetworkXNotImplemented
        If *T* is spans: pathpy edges have no duration.
    NetworkXError
        If the form of *T* cannot be determined (see :func:`temporal_form`).

    See Also
    --------
    from_pathpy : The inverse conversion.
    events_from_spans

    Notes
    -----
    ``from_pathpy(to_pathpy(M), directed=M.is_directed())`` keeps nodes and
    times; add ``weight="weight"`` to read repetitions back as weights.  Node,
    graph and other edge attributes are not written.

    This supports pathpy 2, the latest stable version, published on PyPI both
    as ``pathpy`` and as ``pathpy2`` (2.2.0, the same code).  The pathpy 3
    alpha (``pathpy3``) and its successor pathpyG have different classes and
    are not supported.

    pathpy 2 is licensed under the GNU AGPL, version 3 or later, unlike
    nx-backbone (BSD-3-Clause).  It is optional and not bundled: you install
    it yourself, and only this function imports it.

    Examples
    --------
    >>> import networkx as nx
    >>> import nx_backbone as nb
    >>> M = nx.MultiDiGraph([("a", "b", {"time": 1}), ("b", "c", {"time": 4})])
    >>> nb.to_pathpy(M).tedges  # doctest: +SKIP
    [('a', 'b', 1), ('b', 'c', 4)]
    """
    pathpy = _require("pathpy")
    version = str(getattr(pathpy, "__version__", ""))
    if version.split(".")[0] != "2":
        raise ImportError(
            f"to_pathpy supports pathpy 2, but version {version!r} is installed "
            "(pathpy3 installs under the same import name); install it with "
            "`pip install pathpy`"
        )
    _no_spans(T, "pathpy", time)
    M = T if isinstance(T, nx.Graph) else events_from_snapshots(T, time=time)
    tedges = []
    for u, v, d, when in _read_edges(M, [(time, "time")], "events"):
        t = _integer(when, "pathpy")
        w = _weight_of(d, weight)
        w = 1 if w is None else w
        try:
            whole = w >= 1 and w % 1 == 0
        except TypeError:  # not a number
            whole = False
        if not whole:
            raise ValueError(
                f"Edge ({u!r}, {v!r}) has {weight}={w!r}, but pathpy counts "
                "repeated edges and needs positive whole weights. Pass weight=None "
                "to write every event once."
            )
        edges = [(u, v, t)] if M.is_directed() else [(u, v, t), (v, u, t)]
        tedges.extend(edges * int(w))
    tn = pathpy.TemporalNetwork(tedges)
    known = set(tn.nodes)
    tn.nodes.extend(v for v in M.nodes if v not in known)
    return tn


_COMPLEXITY = {
    "from_dynetx": {
        "time": "O(n + m log m + p)",
        "space": "O(n + m + p)",
        "notes": "m interactions; p (interaction, snapshot) pairs, events only.",
    },
    "to_dynetx": {
        "time": "O(n + m log m + p)",
        "space": "O(n + m)",
        "notes": "m contacts; p (contact, snapshot) pairs, which DyNetX counts.",
    },
    "from_teneto": {
        "time": "O(n + m)",
        "space": "O(n + m)",
        "notes": "m contacts; O(n^2 T) for a network stored as an array.",
    },
    "to_teneto": {
        "time": "O(n log n + m)",
        "space": "O(n + m)",
        "notes": "m events or snapshot edges, plus teneto's own set-up.",
    },
    "from_pathpy": {
        "time": "O(n + m)",
        "space": "O(n + m)",
        "notes": "m time-stamped edges.",
    },
    "to_pathpy": {
        "time": "O(n + w)",
        "space": "O(n + w)",
        "notes": "w the summed weight, plus pathpy's own indexing.",
    },
}

append_complexity_docstrings(globals(), _COMPLEXITY)
