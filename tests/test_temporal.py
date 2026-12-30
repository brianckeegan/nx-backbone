"""Tests for nx_backbone.temporal: input forms and conversions."""

import copy
import doctest
import math
import warnings
from collections import Counter
from datetime import UTC, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import networkx as nx
import pytest

import nx_backbone as nb
from tests.test_minimal_deps import _run

ROOT = Path(__file__).resolve().parents[1]


def _edges(G):
    """Edges with data, keyed so undirected orientation does not matter."""
    if G.is_directed():
        return {(u, v): d for u, v, d in G.edges(data=True)}
    return {frozenset((u, v)): d for u, v, d in G.edges(data=True)}


def _canon(S):
    """Everything a snapshot dict holds, in comparable form."""
    return {
        t: (
            type(G),
            dict(G.graph),
            list(G.nodes(data=True)),
            _edges(G),
        )
        for t, G in dict(S).items()
    }


def _multiset(M, *drop):
    """The edges of a multigraph as a multiset, ignoring attributes *drop*."""
    return Counter(
        (
            (u, v) if M.is_directed() else frozenset((u, v)),
            tuple(sorted((k, x) for k, x in d.items() if k not in drop)),
        )
        for u, v, d in M.edges(data=True)
    )


def _rich_snapshots(directed):
    """Empty snapshots (first and inside), isolated nodes and attributes."""
    cls = nx.DiGraph if directed else nx.Graph
    S = {t: cls(day=t) for t in (10, 20, 30, 40, 50)}
    S[20].add_edge("a", "b", weight=2, kind="call")
    S[20].add_node("iso", role="lurker")
    S[20].add_node("a", age=1)
    S[30].add_edge("a", "b", weight=2, kind="call")
    S[30].add_edge(("t", 1), 3, weight=0.5)
    S[30].add_node("a", age=2)
    S[50].add_edge("b", "a", weight=7)  # same pair, new attributes
    S[50].add_edge("a", "a")  # self-loop, no attributes
    return S


# ---------------------------------------------------------------------------
# Forms
# ---------------------------------------------------------------------------


def test_temporal_form_detects_each_form():
    G = nx.path_graph(3)
    assert nb.temporal_form([G, G]) == "snapshots"
    assert nb.temporal_form({"2020": G}) == "snapshots"
    ev = nx.MultiDiGraph([(0, 1, {"time": 1})])
    assert nb.temporal_form(ev) == "events"
    sp = nx.MultiGraph([(0, 1, {"s": 1, "e": 2})])
    assert nb.temporal_form(sp, start="s", end="e") == "spans"
    both = nx.MultiGraph([(0, 1, {"time": 1, "start": 1, "end": 2})])
    assert nb.temporal_form(both, time=None) == "spans"
    assert nb.temporal_form(both, start=None) == "events"
    # An edgeless multigraph is read from its record.
    empty = nb.events_from_snapshots({0: nx.Graph()})
    assert nb.temporal_form(empty) == "events"


def test_temporal_form_rejects_invalid_input():
    G = nx.path_graph(3)
    cases = [
        (G, nx.NetworkXError, "simple graph"),
        (nx.MultiGraph([(0, 1, {"time": 1, "start": 1, "end": 2})]), nx.NetworkXError, "time=None"),
        (nx.MultiGraph([(0, 1, {"time": 1}), (1, 2)]), nx.NetworkXError, "1 of 2"),
        (nx.MultiGraph([(0, 1)]), nx.NetworkXError, "Name the"),
        (nx.MultiGraph(), nx.NetworkXError, "no edges"),
        ([], ValueError, "no snapshots"),
        ([G, "x"], TypeError, "not a NetworkX graph"),
        ("abc", TypeError, "Expected snapshots"),
        ({0: G, "a": G}, TypeError, "comparable"),
        ({None: G}, ValueError, "missing"),
        ([nx.MultiGraph()], nx.NetworkXNotImplemented, "multigraph"),
        ([G, nx.DiGraph()], nx.NetworkXError, "all directed or all undirected"),
    ]  # fmt: skip
    for T, exc, match in cases:
        with pytest.raises(exc, match=match):
            nb.temporal_form(T)


# ---------------------------------------------------------------------------
# Lossless round trips
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("directed", [False, True])
def test_snapshots_events_snapshots_is_lossless(directed):
    S = _rich_snapshots(directed)
    before = copy.deepcopy(_canon(S))
    M = nb.events_from_snapshots(S)
    assert _canon(S) == before  # input untouched
    assert M.is_directed() is directed and M.is_multigraph()
    assert M.number_of_edges() == sum(G.number_of_edges() for G in S.values())
    # Node attributes from the latest snapshot holding the node.
    assert M.nodes["iso"] == {"role": "lurker"} and M.nodes["a"] == {}
    assert M.graph["temporal"]["times"] == [10, 20, 30, 40, 50]
    R = nb.snapshots_from_events(M)
    assert list(R) == list(S)
    assert _canon(R) == before
    R[20].nodes["a"]["age"] = 99  # the result shares no dicts with M
    assert nb.snapshots_from_events(M)[20].nodes["a"] == {"age": 1}
    # A list comes back as a dict keyed 0..T-1.
    L = list(S.values())
    assert _canon(nb.snapshots_from_events(nb.events_from_snapshots(L))) == _canon(
        dict(enumerate(L))
    )


@pytest.mark.parametrize("directed", [False, True])
def test_snapshots_spans_snapshots_is_lossless(directed):
    S = _rich_snapshots(directed)
    before = copy.deepcopy(_canon(S))
    M = nb.spans_from_snapshots(S)  # evenly spaced: the last one lasts 10
    assert _canon(S) == before
    spans = sorted(
        ("-".join(sorted(map(str, (u, v)))), d["start"], d["end"])
        for u, v, d in M.edges(data=True)
    )
    # a-b runs 20-40 with one set of attributes, then 50-60 with another.
    assert spans == [
        ("('t', 1)-3", 30, 40),
        ("a-a", 50, 60),
        ("a-b", 20, 40),
        ("a-b", 50, 60),
    ]
    assert M.graph["temporal"]["end_time"] == 60
    R = nb.snapshots_from_spans(M)
    assert list(R) == list(S)
    assert _canon(R) == before


def test_record_is_ignored_when_the_events_no_longer_fit():
    S = {0: nx.Graph([(0, 1)]), 1: nx.Graph([(1, 2)])}
    M = nb.events_from_snapshots(S)
    M.add_edge(0, 1, time=0.5)  # not a snapshot time
    R = nb.snapshots_from_events(M)
    assert list(R) == [0, 0.5, 1]
    assert R[0][0][1] == {"weight": 1, "edge_count": 1}
    M = nb.events_from_snapshots(S)
    M.add_edge(0, 1, time=0)  # a second event of a pair in one snapshot
    assert nb.snapshots_from_events(M)[0][0][1]["edge_count"] == 2
    # freq= always bins.
    M = nb.events_from_snapshots(S)
    assert list(nb.snapshots_from_events(M, freq=2)) == [0]


def test_record_survives_removed_nodes_but_not_relabeling():
    S = {
        0: nx.Graph([("a", "b"), ("b", "c")]),
        1: nx.Graph([("a", "c")]),
        2: nx.Graph(),
        3: nx.Graph([("a", "b")]),
    }
    S[1].add_node("b")
    S[2].add_node("d")
    converters = (
        (nb.events_from_snapshots, nb.snapshots_from_events),
        (nb.spans_from_snapshots, nb.snapshots_from_spans),
    )
    for there, back in converters:
        M = there(S)
        # Removed nodes stay removed; everything else is restored, silently.
        M.remove_nodes_from(["c", "d"])
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            R = back(M)
            sub = back(there(S).subgraph(["a", "b"]).copy())
        expected = {t: G.subgraph(["a", "b"]) for t, G in S.items()}
        assert _canon(R) == _canon(sub) == _canon(expected)
        # A new node on an added edge keeps the record too.
        M = nb.events_from_snapshots(S)
        M.add_edge("a", "new", time=2)
        R = nb.snapshots_from_events(M)
        assert set(R[2]) == {"a", "d", "new"} and set(R[1]) == {"a", "b", "c"}
        # Relabeling copies the record with the old labels: it is ignored,
        # so the old names do not come back.
        M = there(S)
        for mapping in ({n: n.upper() for n in "abcd"}, {"a": "A"}):
            relabeled = nx.relabel_nodes(M, mapping)
            with pytest.warns(UserWarning, match="relabeled") as caught:
                R = back(relabeled)
            assert caught[0].filename == __file__
            assert {n for G in R.values() for n in G} <= set(relabeled)
            assert R[0].has_edge(mapping["a"], mapping.get("b", "b"))
        # With freq= the record is not read, so there is nothing to warn about.
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            back(relabeled, freq=1)


@pytest.mark.parametrize("directed", [False, True])
def test_edge_attribute_named_key_is_an_ordinary_attribute(directed):
    # MultiGraph.add_edge(u, v, **attrs) reads "key" as the edge key, which
    # overwrote earlier events and spans of the pair (#149).
    cls = nx.DiGraph if directed else nx.Graph
    S = {
        t: cls([("a", "b", {"key": "x", "weight": w})]) for t, w in enumerate([1, 1, 2])
    }
    M = nb.events_from_snapshots(S)
    assert sorted(M.edges(data="time"), key=str) == [("a", "b", t) for t in range(3)]
    assert all(d["key"] == "x" for *_, d in M.edges(data=True))
    assert _canon(nb.snapshots_from_events(M)) == _canon(S)
    P = nb.spans_from_snapshots(S)
    spans = [(d["key"], d["start"], d["end"]) for *_, d in P.edges(data=True)]
    assert spans == [("x", 0, 2), ("x", 2, 3)]
    assert _canon(nb.snapshots_from_spans(P)) == _canon(S)
    onsets = nb.events_from_spans(P)
    assert [d["time"] for *_, d in onsets.edges(data=True)] == [0, 2]
    binned = nb.events_from_spans(P, freq=1)
    assert [d["time"] for *_, d in binned.edges(data=True)] == [0, 1, 2]
    assert nb.spans_from_events(M, duration=0.5).number_of_edges() == 3
    H = nb.flatten_temporal(M)
    assert H["a"]["b"]["n_obs"] == 3 and H["a"]["b"]["key"] == "x"


def test_attribute_names_need_not_be_strings():
    S = [nx.Graph(), nx.Graph()]
    for G in S:
        G.add_edge(0, 1)
        G[0][1][7] = "x"
        G.nodes[0][8] = "y"
    M = nb.events_from_snapshots(S)
    assert all(d[7] == "x" for *_, d in M.edges(data=True))
    assert _canon(nb.snapshots_from_events(M)) == _canon(dict(enumerate(S)))
    assert nb.snapshots_from_events(M, freq=2)[0][0][1][7] == "x"


# ---------------------------------------------------------------------------
# Binning
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("freq", [0.01, 0.1, 0.2, 0.25, 0.3, 1 / 3, 0.7, 1.1, 1])
@pytest.mark.parametrize("origin", [None, 0.0, 0.1, -0.3])
def test_float_bins_hold_their_times(freq, origin):
    # Floor division alone lost the last bin: 1.0 // 0.1 is 9.0 (#149).
    base = 0.1 if origin is None else origin
    for k in range(1, 60):
        for hi in {base + k * freq, round(base + k * freq, 10)}:
            lo = base if hi > base else hi
            M = nx.MultiGraph([(0, 1, {"time": lo}), (2, 3, {"time": hi})])
            bins = nb.snapshots_from_events(M, freq=freq, origin=origin)
            starts = [t for t, G in bins.items() if G.has_edge(2, 3)]
            j = next(i for i in (k - 1, k) if base + i * freq == starts[0])
            assert starts[0] <= hi < base + (j + 1) * freq
            assert list(bins)[-1] == starts[0]  # no empty bin after the last
            # A later event does not move the earlier one.
            M.add_edge(4, 5, time=hi + freq)
            later = nb.snapshots_from_events(M, freq=freq, origin=origin)
            assert [t for t, G in later.items() if G.has_edge(2, 3)] == starts
            # A contact at hi, and a span that ends at hi without covering it.
            P = nx.MultiGraph([(0, 1, {"start": lo, "end": hi})])
            half_open = nb.snapshots_from_spans(P, freq=freq, origin=origin)
            assert list(half_open)[-1] < hi
            P.add_edge(2, 3, start=hi, end=hi)
            spans = nb.snapshots_from_spans(P, freq=freq, origin=origin)
            assert list(spans)[-1] == starts[0]


def test_events_from_spans_bins_like_the_spans_with_float_steps():
    M = nx.MultiGraph([("a", "b", {"start": 0.1, "end": 4.5})])
    expected = nb.snapshots_from_spans(M, freq=1)
    assert list(expected) == [0.1, 1.1, 2.1, 3.1, 4.1]
    events = nb.events_from_spans(M, freq=1)
    assert _canon(nb.snapshots_from_events(events, freq=1)) == _canon(expected)
    E = nx.MultiGraph([(0, 1, {"time": 0.1}), (0, 1, {"time": 4.1})])
    H = nb.observation_fraction(E, freq=1)
    assert H.graph["temporal"]["times"] == [0.1, 1.1, 2.1, 3.1, 4.1]


def test_snapshots_from_events_bins_and_aggregates():
    M = nx.MultiDiGraph(name="calls")
    M.add_node("z", color="blue")
    M.add_edges_from(
        [
            ("a", "b", {"time": 1, "weight": 2, "kind": "call"}),
            ("a", "b", {"time": 2, "weight": 3, "kind": "call"}),
            ("b", "a", {"time": 2, "weight": 4, "kind": "sms"}),
            ("a", "z", {"time": 9, "kind": "call"}),
        ]
    )
    S = nb.snapshots_from_events(M, freq=3, origin=0)
    assert list(S) == [0, 3, 6, 9]  # empty bins between are kept
    assert all(G.is_directed() and G.graph == {"name": "calls"} for G in S.values())
    assert S[0]["a"]["b"] == {"kind": "call", "weight": 5, "edge_count": 2}
    assert S[0]["b"]["a"] == {"kind": "sms", "weight": 4, "edge_count": 1}
    # Presence: only nodes with an event in the bin.
    assert set(S[0]) == {"a", "b"} and len(S[3]) == 0 and set(S[9]) == {"a", "z"}
    assert S[9].nodes["z"] == {"color": "blue"}
    assert S[9]["a"]["z"]["weight"] == 1  # a missing weight counts as 1
    for aggregate, expected in [("count", 2), ("max", 3), ("mean", 2.5)]:
        G = nb.snapshots_from_events(M, freq=3, origin=0, aggregate=aggregate)[0]
        assert G["a"]["b"]["weight"] == expected
    # Default origin is the earliest time; freq=None is one snapshot per time.
    assert list(nb.snapshots_from_events(M, freq=3)) == [1, 4, 7]
    assert list(nb.snapshots_from_events(M)) == [1, 2, 9]
    assert nb.snapshots_from_events(nx.MultiGraph()) == {}
    # Floats, and an origin later than some events.
    F = nx.MultiGraph([(0, 1, {"time": 0.25}), (0, 1, {"time": 0.75})])
    assert list(nb.snapshots_from_events(F, freq=0.5)) == [0.25, 0.75]
    assert list(nb.snapshots_from_events(F, freq=0.5, origin=0.5)) == [0.0, 0.5]


def test_snapshots_from_spans_uses_half_open_overlap():
    M = nx.MultiGraph()
    M.add_edges_from(
        [
            ("a", "b", {"start": 0, "end": 4, "weight": 3}),
            ("b", "c", {"start": 4, "end": 6}),  # touches a-b, no overlap
            ("c", "d", {"start": 5, "end": 5}),  # instantaneous
        ]
    )
    S = nb.snapshots_from_spans(M, freq=2)
    assert {t: sorted(map(sorted, G.edges)) for t, G in S.items()} == {
        0: [["a", "b"]],
        2: [["a", "b"]],
        4: [["b", "c"], ["c", "d"]],
    }
    assert S[2]["a"]["b"]["weight"] == 3  # not split across bins
    # freq=None: elementary intervals between the distinct boundaries.
    S = nb.snapshots_from_spans(M)
    assert {t: G.number_of_edges() for t, G in S.items()} == {0: 1, 4: 1, 5: 2}
    assert nb.snapshots_from_spans(nx.MultiGraph()) == {}


def test_three_forms_give_the_same_snapshots():
    S = {0: nx.Graph([(0, 1), (1, 2)]), 1: nx.Graph([(0, 1)]), 2: nx.Graph([(1, 2)])}
    events = nb.events_from_snapshots(S)
    spans = nb.spans_from_snapshots(S)
    del events.graph["temporal"], spans.graph["temporal"]
    expected = {t: set(map(frozenset, G.edges)) for t, G in S.items()}
    for R in (
        nb.snapshots_from_events(events, freq=1),
        nb.snapshots_from_events(events),
        nb.snapshots_from_spans(spans, freq=1),
    ):
        assert {t: set(map(frozenset, G.edges)) for t, G in R.items()} == expected


# ---------------------------------------------------------------------------
# Snapshots to spans, spans to events, events to spans
# ---------------------------------------------------------------------------


def test_spans_from_snapshots_end_of_last_snapshot():
    def last_end(S, **kw):
        M = nb.spans_from_snapshots(S, **kw)
        return max(d["end"] for *_, d in M.edges(data=True))

    G = nx.Graph([(0, 1)])
    assert last_end([G, G]) == 2  # a list steps by 1
    assert last_end([G]) == 1
    assert last_end({0: G, 5: G}) == 10  # evenly spaced
    assert last_end({0: G, 5: G, 6: G}, freq=2) == 8
    assert last_end({0: G, 5: G, 6: G}, end_time=7.5) == 7.5
    t0 = datetime(2024, 1, 1)
    assert last_end({t0: G, t0 + timedelta(days=1): G}) == t0 + timedelta(days=2)
    for S, kw, match in [
        ({0: G, 5: G, 6: G}, {}, "not evenly spaced"),
        ({0: G}, {}, "only one snapshot"),
        ({0: G}, {"freq": 1, "end_time": 3}, "not both"),
        ({0: G}, {"end_time": 0}, "later than"),
    ]:
        with pytest.raises(ValueError, match=match):
            nb.spans_from_snapshots(S, **kw)


def test_events_from_spans_onsets_and_bins():
    M = nx.MultiGraph(name="m")
    M.add_node("iso")
    M.add_edges_from(
        [
            ("a", "b", {"start": 1, "end": 6, "weight": 2}),
            ("b", "c", {"start": 4, "end": 4}),
            ("a", "b", {"start": 6, "end": 7}),
        ]
    )
    E = nb.events_from_spans(M)
    assert _multiset(E) == _multiset(
        nx.MultiGraph(
            [
                ("a", "b", {"time": 1, "weight": 2}),
                ("b", "c", {"time": 4}),
                ("a", "b", {"time": 6}),
            ]
        )
    )
    assert "iso" in E and E.graph == {"name": "m"}
    E = nb.events_from_spans(M, freq=2, origin=0)
    assert sorted(t for *_, t in E.edges(data="time")) == [0, 2, 4, 4, 6]
    # Binning the events gives the snapshots of binning the spans.
    for freq, origin in [(2, 0), (3, None), (1, None)]:
        E = nb.events_from_spans(M, freq=freq, origin=origin)
        assert _canon(nb.snapshots_from_events(E, freq=freq, origin=origin)) == _canon(
            nb.snapshots_from_spans(M, freq=freq, origin=origin)
        )


def test_spans_from_events_duration_and_gap():
    M = nx.MultiGraph()
    M.add_edges_from(
        [
            ("a", "b", {"time": 0, "weight": 1, "kind": "x"}),
            ("b", "a", {"time": 2, "weight": 2, "kind": "x"}),
            ("a", "b", {"time": 5, "weight": 4, "kind": "y"}),
            ("c", "d", {"time": 1}),
        ]
    )

    def spans(**kw):
        H = nb.spans_from_events(M, **kw)
        return sorted(
            (min(map(str, (u, v))), d["start"], d["end"], d["weight"], d["edge_count"])
            for u, v, d in H.edges(data=True)
        )

    assert spans(duration=2) == [
        ("a", 0, 4, 3, 2),
        ("a", 5, 7, 4, 1),
        ("c", 1, 3, 1, 1),
    ]
    assert spans(duration=2, gap=1) == [("a", 0, 7, 7, 3), ("c", 1, 3, 1, 1)]
    assert spans(duration=1, gap=None) == [
        ("a", 0, 1, 1, 1), ("a", 2, 3, 2, 1), ("a", 5, 6, 4, 1), ("c", 1, 2, 1, 1),
    ]  # fmt: skip
    assert spans(duration=0)[0][1:3] == (0, 0)
    H = nb.spans_from_events(M, duration=2)
    kinds = {d["start"]: d.get("kind") for *_, d in H.edges(data=True)}
    assert kinds == {0: "x", 5: "y", 1: None}  # only shared attributes kept
    # Datetimes with a timedelta need no pandas.
    t0 = datetime(2024, 1, 1)
    D = nx.MultiGraph([(0, 1, {"time": t0}), (0, 1, {"time": t0 + timedelta(hours=3)})])
    (d,) = [d for *_, d in nb.spans_from_events(D, duration=timedelta(hours=1), gap=timedelta(hours=2)).edges(data=True)]  # fmt: skip
    assert (d["start"], d["end"]) == (t0, t0 + timedelta(hours=4))


def test_lossy_directions():
    # events -> snapshots -> events: per-bin aggregation adds weight and
    # edge_count and merges parallel events at one time.
    M = nx.MultiGraph(
        [(0, 1, {"time": 0}), (0, 1, {"time": 0}), (1, 2, {"time": 1, "c": 5})]
    )
    back = nb.events_from_snapshots(nb.snapshots_from_events(M))
    assert _multiset(back) == Counter(
        {
            (frozenset((0, 1)), (("edge_count", 2), ("time", 0), ("weight", 2))): 1,
            (frozenset((1, 2)), (("c", 5), ("edge_count", 1), ("time", 1), ("weight", 1))): 1,
        }
    )  # fmt: skip
    # spans -> events -> spans: onsets lose durations.
    sp = nx.MultiGraph([(0, 1, {"start": 0, "end": 5})])
    again = nb.spans_from_events(nb.events_from_spans(sp), duration=1)
    assert [(d["start"], d["end"]) for *_, d in again.edges(data=True)] == [(0, 1)]


# ---------------------------------------------------------------------------
# convert_temporal and validation
# ---------------------------------------------------------------------------


def test_convert_temporal_routes_every_direction():
    S = {0: nx.Graph([(0, 1)]), 2: nx.Graph([(1, 2)])}
    ev = nb.events_from_snapshots(S)
    sp = nb.spans_from_snapshots(S)
    routes = [
        (S, "events", {}, nb.events_from_snapshots(S)),
        (S, "spans", {"freq": 2}, nb.spans_from_snapshots(S, freq=2)),
        (ev, "snapshots", {"freq": 1}, nb.snapshots_from_events(ev, freq=1)),
        (sp, "snapshots", {}, nb.snapshots_from_spans(sp)),
        (ev, "spans", {"duration": 1}, nb.spans_from_events(ev, duration=1)),
        (sp, "events", {}, nb.events_from_spans(sp)),
    ]
    for T, to, kw, expected in routes:
        got = nb.convert_temporal(T, to=to, **kw)
        if to == "snapshots":
            assert _canon(got) == _canon(expected)
        else:
            assert _multiset(got) == _multiset(expected)
    # Already in the requested form: a copy.
    copied = nb.convert_temporal([nx.Graph([(0, 1)])], to="snapshots")
    assert list(copied) == [0] and list(copied[0].edges) == [(0, 1)]
    assert nb.convert_temporal(ev, to="events") is not ev
    with pytest.raises(TypeError, match="already"):
        nb.convert_temporal(ev, to="events", freq=1)
    with pytest.raises(ValueError, match="to must be"):
        nb.convert_temporal(ev, to="graph")


def test_conversion_errors():
    ev = nx.MultiGraph([(0, 1, {"time": 1})])
    sp = nx.MultiGraph([(0, 1, {"start": 3, "end": 1})])
    cases = [
        (nb.snapshots_from_events, (nx.Graph([(0, 1)]),), {}, nx.NetworkXNotImplemented),
        (nb.snapshots_from_events, ([],), {}, TypeError),
        (nb.snapshots_from_events, (nx.MultiGraph([(0, 1)]),), {}, ValueError),
        (nb.snapshots_from_events, (ev,), {"freq": 0}, ValueError),
        (nb.snapshots_from_events, (ev,), {"freq": True}, TypeError),
        (nb.snapshots_from_events, (ev,), {"origin": 0}, ValueError),
        (nb.snapshots_from_events, (ev,), {"aggregate": "median"}, ValueError),
        (nb.snapshots_from_events, (ev,), {"freq": timedelta(1)}, TypeError),
        (nb.snapshots_from_spans, (sp,), {}, ValueError),
        (nb.events_from_spans, (sp,), {}, ValueError),
        (nb.spans_from_events, (ev,), {"duration": -1}, ValueError),
        (nb.events_from_snapshots, ([nx.Graph([(0, 1, {"time": 1})])],), {}, ValueError),
        (nb.spans_from_snapshots, ([nx.Graph([(0, 1, {"end": 1})])],), {}, ValueError),
    ]  # fmt: skip
    for func, args, kw, exc in cases:
        with pytest.raises(exc):
            func(*args, **kw)


def test_flatten_temporal_snapshots_and_events_agree():
    for directed in (False, True):
        S = _rich_snapshots(directed)
        H = nb.flatten_temporal(S)
        assert H.is_directed() is directed
        # Isolated nodes are kept, with each node's latest attributes.
        assert "iso" in H and H.nodes["iso"] == {"role": "lurker"}
        # "a" is last seen at time 50, without attributes.
        assert H.nodes["a"] == {}
        assert nb.flatten_temporal(S, window=(None, 40)).nodes["a"] == {"age": 2}
        assert H.graph["day"] == 50
        assert H.graph["temporal"] == {
            "flattened_from": "snapshots",
            "aggregate": "sum",
            "window": None,
            "first": 20,
            "last": 50,
        }
        ab = H["b"]["a"] if directed else H["a"]["b"]
        if directed:
            assert H["a"]["b"] == {
                "weight": 4,
                "n_obs": 2,
                "first": 20,
                "last": 30,
                "kind": "call",
            }
            assert ab == {"weight": 7, "n_obs": 1, "first": 50, "last": 50}
        else:
            # The pair's observations disagree on "kind", so it is dropped.
            assert ab == {"weight": 11, "n_obs": 3, "first": 20, "last": 50}
        assert H["a"]["a"]["weight"] == 1  # a missing weight counts as 1
        # Events made from the snapshots flatten to the same edges.
        E = nb.flatten_temporal(nb.events_from_snapshots(S))
        assert _edges(E) == _edges(H)
        # Every aggregate matches multigraph_to_weighted on the events.
        for agg in ("sum", "count", "max", "min", "mean"):
            W = nb.multigraph_to_weighted(nb.events_from_snapshots(S), aggregate=agg)
            F = nb.flatten_temporal(S, aggregate=agg)
            assert {k: d["weight"] for k, d in _edges(F).items()} == {
                k: d["weight"] for k, d in _edges(W).items()
            }


def test_flatten_temporal_spans_window_and_errors():
    M = nx.MultiDiGraph()
    M.add_node("iso")
    M.add_edges_from(
        [
            ("a", "b", {"start": 0, "end": 4}),
            ("a", "b", {"start": 2, "end": 6, "weight": 3}),  # overlaps the first
            ("a", "b", {"start": 9, "end": 9}),  # instantaneous
            ("b", "a", {"start": 1, "end": 2}),
        ]
    )
    H = nb.flatten_temporal(M, aggregate="duration")
    # Union of [0, 4) and [2, 6) is 6 long, not 8; the instant adds 0.
    assert H["a"]["b"] == {
        "weight": 6,
        "n_obs": 3,
        "first": 0,
        "last": 9,
        "active_time": 6,
    }
    assert H["b"]["a"]["weight"] == 1 and "iso" in H
    S = nb.flatten_temporal(M)  # default sum of weights
    assert S["a"]["b"]["weight"] == 5 and S["a"]["b"]["active_time"] == 6
    # A window clips spans, keeps an instant whose start is inside, and keeps
    # only the nodes present in it.
    W = nb.flatten_temporal(M, aggregate="duration", window=(3, 10))
    assert W["a"]["b"] == {
        "weight": 3,
        "n_obs": 3,
        "first": 3,
        "last": 9,
        "active_time": 3,
    }
    assert set(W) == {"a", "b"} and not W.has_edge("b", "a")
    assert W.graph["temporal"]["window"] == (3, 10)
    # Open-ended windows, on events and snapshots.
    snaps = {t: nx.Graph([(0, 1)]) for t in range(5)}
    assert nb.flatten_temporal(snaps, window=(2, None))[0][1]["n_obs"] == 3
    E = nb.events_from_snapshots(snaps)
    assert nb.flatten_temporal(E, window=(None, 2))[0][1]["n_obs"] == 2
    assert nb.flatten_temporal(snaps, window=(7, 9)).number_of_nodes() == 0
    # Datetime spans give timedelta durations.
    D = nx.MultiGraph(
        [("x", "y", {"start": datetime(2024, 1, 1), "end": datetime(2024, 1, 3)})]
    )
    assert nb.flatten_temporal(D, aggregate="duration")["x"]["y"]["weight"] == (
        timedelta(days=2)
    )
    with pytest.raises(ValueError, match="aggregate must be one of"):
        nb.flatten_temporal(M, aggregate="median")
    with pytest.raises(ValueError, match="needs spans"):
        nb.flatten_temporal(snaps, aggregate="duration")
    with pytest.raises(ValueError, match="empty"):
        nb.flatten_temporal(snaps, window=(3, 3))
    with pytest.raises(TypeError, match="pair"):
        nb.flatten_temporal(snaps, window=3)
    with pytest.raises(nx.NetworkXError):
        nb.flatten_temporal(nx.Graph([(0, 1)]))


def test_numeric_and_datetime_paths_need_no_pandas():
    _run(
        """
        from datetime import datetime, timedelta
        import networkx as nx
        import nx_backbone as nb
        S = [nx.Graph([(0, 1)]), nx.Graph(), nx.Graph([(0, 1)])]
        for to in ("events", "spans"):
            back = nb.convert_temporal(nb.convert_temporal(S, to=to), to="snapshots")
            assert [G.number_of_edges() for G in back.values()] == [1, 0, 1]
        t0 = datetime(2024, 1, 1)
        M = nx.MultiGraph([(0, 1, {"time": t0}), (0, 1, {"time": t0 + timedelta(hours=30)})])
        assert len(nb.snapshots_from_events(M, freq=timedelta(days=1))) == 2
        for call in (lambda: nb.snapshots_from_events(M, freq="1D"),
                     lambda: nb.to_event_table(M)):
            try:
                call()
            except ImportError as exc:
                assert "pandas" in str(exc)
            else:
                raise AssertionError("expected ImportError")
        """
    )


# ---------------------------------------------------------------------------
# pandas: frequency strings and event tables
# ---------------------------------------------------------------------------


def test_pandas_frequencies():
    pd = pytest.importorskip("pandas")
    ts = pd.Timestamp
    M = nx.MultiGraph(
        [
            ("a", "b", {"time": ts("2024-01-01 05:00")}),
            ("a", "b", {"time": ts("2024-01-03 01:00"), "weight": 3}),
            ("b", "c", {"time": ts("2024-02-10")}),
        ]
    )
    days = nb.snapshots_from_events(M, freq="1D", origin=ts("2024-01-01"))
    same = nb.snapshots_from_events(M, freq=timedelta(days=1), origin=ts("2024-01-01"))
    assert _canon(days) == _canon(same)
    assert list(days)[:3] == [ts("2024-01-01"), ts("2024-01-02"), ts("2024-01-03")]
    months = nb.snapshots_from_events(M, freq="MS", origin=ts("2024-01-01"))
    assert list(months) == [ts("2024-01-01"), ts("2024-02-01")]
    assert months[ts("2024-01-01")]["a"]["b"]["weight"] == 4
    with pytest.raises(ValueError, match="origin"):
        nb.snapshots_from_events(M, freq="MS", origin=ts("2024-01-02"))
    with pytest.raises(ValueError, match="not a pandas frequency"):
        nb.snapshots_from_events(M, freq="fortnightly")
    sp = nb.spans_from_events(M, duration="1D", gap="2D")
    assert sorted(d["edge_count"] for *_, d in sp.edges(data=True)) == [1, 2]
    S = {ts("2024-01-01"): nx.Graph([(0, 1)]), ts("2024-03-01"): nx.Graph([(0, 1)])}
    ends = nb.spans_from_snapshots(S, freq="MS").edges(data="end")
    assert [e for *_, e in ends] == [ts("2024-04-01")]


def test_negative_and_nan_steps_raise():
    M = nx.MultiGraph([("a", "b", {"time": 1})])
    for bad in (
        {"duration": -1},
        {"duration": math.nan},
        {"duration": 1, "gap": math.nan},
    ):
        with pytest.raises(ValueError, match="must be positive"):
            nb.spans_from_events(M, **bad)
    with pytest.raises(ValueError, match="must be positive"):
        nb.snapshots_from_events(M, freq=math.nan)
    pd = pytest.importorskip("pandas")
    M = nx.MultiGraph([("a", "b", {"time": pd.Timestamp("2024-03-15")})])
    for back in ("-1MS", "-1D", pd.DateOffset(months=-1)):
        with pytest.raises(ValueError, match="must be positive"):
            nb.spans_from_events(M, duration=back)
    (span,) = nb.spans_from_events(M, duration="1MS").edges(data="end")
    assert span[2] == pd.Timestamp("2024-04-01")


def test_event_table_round_trips():
    pd = pytest.importorskip("pandas")
    M = nx.MultiDiGraph()
    M.add_edges_from(
        [
            ("b", "c", {"time": pd.Timestamp("2024-01-02"), "weight": 2, "kind": "x"}),
            ("a", "b", {"time": pd.Timestamp("2024-01-01"), "weight": 1}),
            ("a", "b", {"time": pd.Timestamp("2024-01-01"), "weight": 1}),
        ]
    )
    df = nb.to_event_table(M)
    assert list(df.columns) == ["source", "target", "time", "weight", "kind"]
    assert df["time"].is_monotonic_increasing and len(df) == 3
    back = nb.from_event_table(df, weight="weight", directed=True, edge_attrs=True)
    assert back.is_directed() and _multiset(back) == _multiset(M)  # duplicates kept
    assert _multiset(nb.from_event_table(df, directed=True, edge_attrs=["kind"]), "weight") == _multiset(M, "weight")  # fmt: skip
    # Spans: start=time, end=end.
    sp = nx.MultiGraph([(0, 1, {"start": 0, "end": 2}), (1, 2, {"start": 1, "end": 1})])
    df = nb.to_event_table(sp)
    assert list(df.columns) == ["source", "target", "start", "end"]
    assert _multiset(nb.from_event_table(df, time="start", end="end")) == _multiset(sp)
    # Snapshots are written as their events.
    df = nb.to_event_table({5: nx.Graph([(0, 1)])}, edge_attrs=False)
    assert df.to_dict("list") == {"source": [0], "target": [1], "time": [5]}


def test_event_table_columns_named_key_or_by_number():
    pd = pytest.importorskip("pandas")
    df = pd.DataFrame({"source": "a", "target": "b", "time": [0, 1, 2], "key": 7})
    M = nb.from_event_table(df, edge_attrs=True)
    assert [d for *_, d in M.edges(data=True)] == [
        {"time": t, "key": 7} for t in range(3)
    ]
    assert nb.to_event_table(M).equals(df)
    numbered = df.set_axis([0, 1, 2, 3], axis=1)
    M = nb.from_event_table(numbered, source=0, target=1, time=2, edge_attrs=True)
    assert [d for *_, d in M.edges(data=True)] == [{2: t, 3: 7} for t in range(3)]


def test_event_table_names():
    pytest.importorskip("pandas")
    M = nx.MultiGraph([("a", "b", {"time": 0, "w": 5, "weight": 7})])
    for clash in ({"time": "source"}, {"source": "time"}, {"target": "source"}):
        M.edges["a", "b", 0]["source"] = 1
        with pytest.raises(ValueError, match="Two columns would be named"):
            nb.to_event_table(M, edge_attrs=False, **clash)
    df = nb.to_event_table(M, edge_attrs="weight")
    assert list(df.columns) == ["source", "target", "time", "weight"]
    back = nb.from_event_table(df, edge_attrs="weight")
    assert list(back.edges(data=True)) == [("a", "b", {"time": 0, "weight": 7})]


def test_event_table_validation():
    pd = pytest.importorskip("pandas")
    df = pd.DataFrame({"u": [0, 1], "v": [1, 2], "time": [0, None], "end": [1, 0]})
    with pytest.raises(TypeError, match="DataFrame"):
        nb.from_event_table(df.to_dict())
    with pytest.raises(ValueError, match="no column"):
        nb.from_event_table(df)
    with pytest.raises(ValueError, match="no value in column 'time'"):
        nb.from_event_table(df, source="u", target="v")
    with pytest.raises(ValueError, match="before it starts"):
        nb.from_event_table(df.fillna(5), source="u", target="v", end="end")
    with pytest.raises(ValueError, match="clashes"):
        nb.to_event_table(nx.MultiGraph([(0, 1, {"time": 0, "source": 1})]))


def test_user_guide_examples_run():
    pytest.importorskip("pandas")
    path = ROOT / "docs" / "user_guide" / "temporal.rst"
    if not path.exists():
        pytest.skip("docs not available")
    result = doctest.testfile(
        str(path),
        module_relative=False,
        optionflags=doctest.ELLIPSIS | doctest.NORMALIZE_WHITESPACE,
        encoding="utf-8",
    )
    assert result.attempted > 0
    assert result.failed == 0


def test_convert_temporal_follows_the_advice_for_an_unclear_form():
    """Edges with a time, a start and an end can be events or spans."""
    M = nx.MultiGraph([("a", "b", {"time": 0, "start": 1, "end": 3})])
    with pytest.raises(nx.NetworkXError, match=r"time=None.*start=None"):
        nb.convert_temporal(M, to="snapshots")
    assert list(nb.convert_temporal(M, to="snapshots", time=None)) == [1]
    assert list(nb.convert_temporal(M, to="snapshots", start=None)) == [0]


# New York sets the clock back from 02:00 to 01:00 on November 3, 2024, and forward
# from 02:00 to 03:00 on March 10.
_NEW_YORK = ZoneInfo("America/New_York")


def _new_york(kind, *when, **kwargs):
    t = datetime(*when, tzinfo=_NEW_YORK, **kwargs)
    if kind == "pandas":
        return pytest.importorskip("pandas").Timestamp(t)
    return t


def _events(times):
    return nx.MultiGraph([("a", "b", {"time": t}) for t in times])


@pytest.mark.parametrize("kind", ["datetime", "pandas"])
@pytest.mark.parametrize("month", [3, 11])
def test_a_step_of_a_day_starts_at_midnight(kind, month):
    first = {3: 8, 11: 1}[month]
    days = range(first, first + 6)
    events = _events([_new_york(kind, 2024, month, day, 23, 30) for day in days])
    midnight = _new_york(kind, 2024, month, first)
    S = nb.snapshots_from_events(events, freq=timedelta(days=1), origin=midnight)
    assert list(S) == [_new_york(kind, 2024, month, day) for day in days]
    assert [G.number_of_edges() for G in S.values()] == [1] * 6
    spans = nb.spans_from_snapshots(S)  # evenly spaced by the clock
    (data,) = (d for *_, d in spans.edges(data=True))
    assert data["end"] == _new_york(kind, 2024, month, first + 6)
    if kind == "pandas":
        T = nb.snapshots_from_events(events, freq="1D", origin=midnight)
        assert list(T) == list(S)


@pytest.mark.parametrize("kind", ["datetime", "pandas"])
def test_steps_of_hours_count_the_time_that_passes(kind):
    start, end = (_new_york(kind, 2024, 3, 10, hour) for hour in (1, 3))
    span = nx.MultiGraph([("a", "b", {"start": start, "end": end})])
    H = nb.flatten_temporal(span, aggregate="duration")
    assert H["a"]["b"]["weight"] == timedelta(hours=1)  # there is no 02:00
    times = [_new_york(kind, 2024, 3, 10, hour) for hour in (0, 1, 3, 4)]
    S = nb.snapshots_from_events(_events(times), freq=timedelta(hours=1))
    assert list(S) == times
    M = nb.spans_from_events(_events([start]), duration=timedelta(hours=1))
    assert next(iter(M.edges(data="end")))[2] == end


def test_the_repeated_hour_is_refused_and_works_in_utc():
    once = datetime(2024, 11, 3, 1, 30, tzinfo=_NEW_YORK)
    again = once.replace(fold=1)
    assert once == again  # what Python thinks
    with pytest.raises(ValueError, match=r"clock repeats.*UTC"):
        nb.snapshots_from_events(_events([once, again]))
    with pytest.raises(ValueError, match="clock repeats"):  # as the start of a bin
        nb.snapshots_from_events(
            _events([once, once.replace(hour=4)]), freq=timedelta(hours=1)
        )
    utc = [t.astimezone(UTC) for t in (once, again)]
    assert len(nb.snapshots_from_events(_events(utc))) == 2
    assert len(nb.snapshots_from_events(_events([once]))) == 1
    # A fold that means nothing, as some libraries set it.
    noon = datetime(2024, 11, 3, 12, tzinfo=_NEW_YORK, fold=1)
    assert len(nb.snapshots_from_events(_events([noon]))) == 1


def test_bins_of_a_decimal_width_are_evenly_spaced():
    events = _events([k / 10 + 0.05 for k in range(8)])
    S = nb.snapshots_from_events(events, freq=0.1, origin=0.0)
    assert list(S)[3] != 0.3  # 0.30000000000000004
    ((*_, end),) = nb.spans_from_snapshots(S).edges(data="end")
    assert end == pytest.approx(0.8)
    with pytest.raises(ValueError, match="not evenly spaced"):
        nb.spans_from_snapshots(dict.fromkeys((0.0, 0.1, 0.21), S[0.0]))


@pytest.mark.parametrize(
    ("times", "warns"),
    [
        (["8", "9", "10", "11"], True),  # 10 and 11 sort first
        (["wave 2", "wave 10"], True),
        (["12/31/2023", "1/1/2024"], True),
        (["2024-9-1", "2024-10-1"], True),
        (["1", "2", "3"], False),
        (["0.25", "0.5"], False),
        (["2024-09-01", "2024-10-01"], False),
        (["2024-09-01T10:00:00.5", "2024-09-01T10:00:00.25"], False),
        (["2023-12", "2024-01"], False),
        (["12/31/2023"], False),
        (["after", "before"], False),
    ],
)
def test_warns_if_times_as_text_have_another_order(times, warns):
    """``persistence`` counted two runs for the steps "8", "9", "10" and "11"."""
    M = _events(times)
    if warns:
        with pytest.warns(UserWarning, match="event times are text") as record:
            nb.snapshots_from_events(M)
        assert record[0].filename == __file__
    else:
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            nb.snapshots_from_events(M)


def test_open_spans_cannot_be_binned():
    M = nx.MultiGraph()
    M.add_edge(0, 1, start=0, end=math.inf)
    M.add_edge(0, 2, start=0, end=2)
    assert len(nb.snapshots_from_spans(M)) == 2
    with pytest.raises(ValueError, match="starts or ends at infinity"):
        nb.snapshots_from_spans(M, freq=1)


def test_spans_from_events_warns_before_it_replaces_attributes():
    M = nx.MultiGraph()
    M.add_edge("a", "b", time=0, start="Paris", end="Rome")
    with pytest.warns(UserWarning, match=r"'start' and 'end'\. Pass start= and end="):
        S = nb.spans_from_events(M, duration=2)
    assert [(d["start"], d["end"]) for *_, d in S.edges(data=True)] == [(0, 2)]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        S = nb.spans_from_events(M, duration=2, start="t0", end="t1")
    ((*_, d),) = S.edges(data=True)
    assert (d["t0"], d["t1"], d["start"], d["end"]) == (0, 2, "Paris", "Rome")
