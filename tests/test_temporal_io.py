"""Tests for the DyNetX, teneto and pathpy adapters, with stand-in libraries.

``tests/test_temporal_interop.py`` runs the ``check_*`` functions below against
the real libraries (``pytest -m interop``), so the stand-ins only need to store
data the way the real classes do.
"""

import datetime
import sys
import types

import networkx as nx
import numpy as np
import pytest

import nx_backbone as nb

# ---------------------------------------------------------------------------
# Stand-ins
# ---------------------------------------------------------------------------


class _Dynamic:
    """The parts of dynetx 0.3.2's graphs the adapters use."""

    def __init__(self, edge_removal=True):
        super().__init__()
        self.edge_removal = edge_removal
        self._stream = []
        self._ids = set()

    def add_interaction(self, u, v, t=None, e=None):
        self.add_nodes_from([u, v])
        d = self._adj[u].get(v, {"t": []})
        self._adj[u][v] = d
        (self._pred if self.is_directed() else self._adj)[v][u] = d
        b = t if e is None else e - 1
        self._ids.update(range(t, b + 1))
        self._stream.append((u, v, "+", t))
        if d["t"] and d["t"][-1][1] == t - 1:  # extends the previous one
            d["t"][-1][1] = b
            # dynetx records an end from the third consecutive event on.
            if e is None and d["t"][-1][0] < t - 1:
                self._stream.append((u, v, "-", t + 1))
        else:
            d["t"].append([t, b])
        if e is not None:
            self._stream.append((u, v, "-", e))

    def stream_interactions(self):
        return iter(self._stream)

    def temporal_snapshots_ids(self):
        return sorted(self._ids)


class DynGraph(_Dynamic, nx.Graph):
    pass


class DynDiGraph(_Dynamic, nx.DiGraph):
    pass


class TemporalNetwork:
    """teneto 0.5.3's class, reduced to what the adapters use."""

    def __init__(self, N=None, T=None, nettype=None, from_edgelist=None,
                 diagonal=False, nodelabels=None, timelabels=None):  # fmt: skip
        self.N, self.T, self.nettype = N or 0, T or 0, nettype
        self.netshape = (self.N, self.T) if from_edgelist else (0, 0)
        self.nodelabels, self.timelabels = nodelabels or None, timelabels or None
        self.starttime, self.sparse, self.hdf5 = 0, True, False
        columns = ["i", "j", "t", "weight"][: 4 if nettype[0] == "w" else 3]
        pd = pytest.importorskip("pandas")
        self.network = pd.DataFrame(from_edgelist, columns=columns)
        if not diagonal:
            self.network = self.network[self.network["i"] != self.network["j"]]


class PathpyNetwork:
    """pathpy 2.2.0's TemporalNetwork, reduced to what the adapters use."""

    def __init__(self, tedges=None):
        self.tedges = list(tedges or [])
        self.nodes = list(dict.fromkeys(v for e in self.tedges for v in e[:2]))
        self.ordered_times = sorted({t for *_, t in self.tedges})


@pytest.fixture(autouse=True)
def libraries(monkeypatch):
    for name, attrs in {
        "dynetx": {"DynGraph": DynGraph, "DynDiGraph": DynDiGraph},
        "teneto": {"TemporalNetwork": TemporalNetwork},
        "pathpy": {"TemporalNetwork": PathpyNetwork, "__version__": "2.2.0"},
    }.items():
        module = types.ModuleType(name)
        module.__dict__.update(attrs)
        monkeypatch.setitem(sys.modules, name, module)


# ---------------------------------------------------------------------------
# Round trips, shared with the interop tests
# ---------------------------------------------------------------------------


def contacts(M):
    """Multiset of a multigraph's edges with their attributes, sorted."""
    key = tuple if M.is_directed() else frozenset
    rows = [(key((u, v)), sorted(d.items())) for u, v, d in M.edges(data=True)]
    return sorted(rows, key=lambda r: (sorted(map(repr, r[0])), repr(r[0]), repr(r[1])))


def assert_same(got, want):
    assert type(got) is type(want)
    assert set(got.nodes) == set(want.nodes)
    assert contacts(got) == contacts(want)


def events(directed, *rows, isolated=()):
    M = nx.MultiDiGraph() if directed else nx.MultiGraph()
    M.add_nodes_from(isolated)
    for u, v, t, *w in rows:
        M.add_edge(u, v, time=t, **({"weight": w[0]} if w else {}))
    return M


def spans(directed, *rows, isolated=()):
    M = nx.MultiDiGraph() if directed else nx.MultiGraph()
    M.add_nodes_from(isolated)
    for u, v, s, e, *w in rows:
        M.add_edge(u, v, start=s, end=e, **({"weight": w[0]} if w else {}))
    return M


#: Events with string, integer, tuple and mixed labels; isolated nodes;
#: self-loops; reciprocal pairs; consecutive, repeated and negative times.
EVENTS = [
    events(d, *rows, isolated=isolated)
    for d in (False, True)
    for rows, isolated in [
        ([("a", "b", 0, 2.5), ("b", "c", 3, 1), ("a", "b", 7, 4)], ["z"]),
        ([(1, 0, 5), (1, 2, 5), (1, 0, 6), (1, 0, 7), (1, 0, 8)], [9]),
        ([((0, 1), (0, 2), -4, 1.5), ((0, 2), (0, 2), 3, 2)], [(5, 5)]),
        ([("x", 1, 0), (2, "x", 1)], []),
    ]
] + [events(True, ("a", "b", 1, 2), ("b", "a", 1, 3), ("b", "a", 2, 5))]

#: Whole weights only, for pathpy.
COUNTS = [
    events(d, ("a", "b", 0, 3), ("b", "c", 3, 1), ("c", "c", 4, 2), isolated=["z"])
    for d in (False, True)
]

SPANS = [
    spans(d, *rows, isolated=isolated)
    for d in (False, True)
    for rows, isolated in [
        ([("a", "b", 0, 3, 2.5), ("b", "c", 5, 6, 1), ("a", "b", 4, 9, 4)], ["z"]),
        ([(1, 0, -5, 5), (1, 2, 5, 7), (1, 0, 8, 9)], [9]),
        # Touching spans are told apart by their weights.
        ([(1, 2, 0, 2, 1), (1, 2, 2, 5, 1), (1, 2, 5, 6, 7)], []),
        ([((0, 1), (0, 2), 3, 3), ((0, 1), (0, 2), 5, 8), ((0, 2), (0, 2), 0, 2)], []),
    ]
] + [spans(True, ("a", "b", 0, 4, 2), ("b", "a", 1, 3, 3), ("b", "a", 3, 5, 5))]


def snapshots():
    """Snapshots with an empty one, isolated nodes and all kinds of attributes."""
    G = nx.Graph([("a", "b", {"weight": 2}), ("b", "c", {"weight": 1})], name="G0")
    G.add_node("lonely", kind="x")
    H = nx.Graph([("b", "a", {"weight": 5})])
    return {3: G, 4: nx.Graph(), 6: H}


def check_dynetx_round_trips():
    for M in EVENTS + SPANS:
        M = M.copy()
        M.graph["name"] = "test"
        M.add_node("extra", color="red")
        back = nb.from_dynetx(nb.to_dynetx(M))
        assert_same(back, M)
        assert dict(back.nodes(data=True)) == dict(M.nodes(data=True))
        assert back.graph == M.graph
        # And once more from the library's object.
        assert_same(nb.from_dynetx(nb.to_dynetx(back)), M)


def check_dynetx_snapshots():
    S = snapshots()
    back = nb.snapshots_from_events(nb.from_dynetx(nb.to_dynetx(S)))
    assert list(back) == list(S)
    assert all(nx.utils.graphs_equal(back[t], S[t]) for t in S)
    M = nb.spans_from_snapshots(S, end_time=7)
    back = nb.snapshots_from_spans(nb.from_dynetx(nb.to_dynetx(M)))
    assert all(nx.utils.graphs_equal(back[t], S[t]) for t in S)


def check_dynetx_presence():
    """The dynamic graph has each contact in exactly the right snapshots."""
    for directed in (False, True):
        M = spans(directed, ("a", "b", 1, 5, 2.0), ("b", "c", 4, 4), ("b", "a", 8, 9))
        DG = nb.to_dynetx(M)
        assert DG.is_directed() is directed
        # One event per interaction and snapshot, with the contact's weight.
        E = nb.from_dynetx(DG, form="events")
        want = [("a", "b", t, 2.0) for t in (1, 2, 3, 4)]
        # Undirected, the later b-a contact has the pair's default weight, 1.
        want += [("b", "c", 4), ("b", "a", 8) if directed else ("b", "a", 8, 1)]
        assert_same(E, events(directed, *want))


def check_teneto_round_trips():
    for M in EVENTS:
        assert_same(nb.from_teneto(nb.to_teneto(M)), M)
    S = snapshots()
    want = nb.events_from_snapshots(S)
    assert_same(nb.from_teneto(nb.to_teneto(S)), want)
    # Any times: the snapshot keys become time labels.
    days = [datetime.datetime(2026, 1, d) for d in (1, 2, 9)]
    S = dict(zip(days, S.values()))
    tnet = nb.to_teneto(S)
    assert (tnet.N, tnet.T, tnet.nettype) == (4, 3, "wu")
    assert list(tnet.timelabels) == days
    assert_same(nb.from_teneto(tnet), nb.events_from_snapshots(S))


def check_pathpy_round_trips():
    for M in EVENTS + COUNTS:
        directed = M.is_directed()
        plain = M.copy()
        for *_, d in plain.edges(data=True):
            d.pop("weight", None)
        back = nb.from_pathpy(nb.to_pathpy(M, weight=None), directed=directed)
        assert_same(back, plain)
    for M in COUNTS:
        back = nb.from_pathpy(
            nb.to_pathpy(M), directed=M.is_directed(), weight="weight"
        )
        assert_same(back, M)
    # Repeated events stay apart.
    M = events(True, ("a", "b", 1), ("a", "b", 1), ("b", "a", 1))
    assert_same(nb.from_pathpy(nb.to_pathpy(M)), M)
    S = snapshots()
    want = nb.events_from_snapshots(S)
    back = nb.from_pathpy(nb.to_pathpy(S), directed=False, weight="weight")
    assert_same(back, want)


ADAPTERS = {
    "dynetx": (nb.to_dynetx, nb.from_dynetx),
    "teneto": (nb.to_teneto, nb.from_teneto),
    "pathpy": (
        nb.to_pathpy,
        lambda tn, **names: nb.from_pathpy(tn, directed=False, **names),
    ),
}


def check_attribute_names(library):
    """Any attribute names work, also "key", which add_edge(**d) would misread."""
    to_fn, from_fn = ADAPTERS[library]
    for names in [
        {"time": "when", "weight": "w"},
        {"time": "time", "weight": "key"},
        {"time": "key", "weight": "weight"},
    ]:
        M = nx.MultiGraph()
        for t in (3, 5, 9):  # one pair and weight, so equal "key" values
            M.add_edges_from([("a", "b", {names["time"]: t, names["weight"]: 2})])
        assert M.number_of_edges() == 3
        assert_same(from_fn(to_fn(M, **names), **names), M)
    if library == "dynetx":
        for names in ({"start": "key"}, {"end": "key"}, {"weight": "key"}):
            s, e = names.get("start", "start"), names.get("end", "end")
            data = {names.get("weight", "weight"): 2}
            M = nx.MultiGraph()
            M.add_edges_from([("a", "b", {s: t, e: t + 1, **data}) for t in (1, 4)])
            assert M.number_of_edges() == 2
            assert_same(from_fn(to_fn(M, **names), **names), M)
    # An ordinary attribute named "key" is not written, but loses no contact.
    G = nx.Graph([("a", "b", {"key": "x", "weight": 2})])
    back = from_fn(to_fn([G, G.copy()]), weight="weight")
    assert_same(back, events(False, ("a", "b", 0, 2), ("a", "b", 1, 2)))


ROUND_TRIPS = {
    "dynetx": (check_dynetx_round_trips, check_dynetx_snapshots, check_dynetx_presence),
    "teneto": (check_teneto_round_trips,),
    "pathpy": (check_pathpy_round_trips,),
}


@pytest.mark.parametrize("library", ROUND_TRIPS)
def test_round_trips_with_stand_ins(library):
    for check in ROUND_TRIPS[library]:
        check()
    check_attribute_names(library)


# ---------------------------------------------------------------------------
# DyNetX
# ---------------------------------------------------------------------------


def test_from_dynetx_form():
    DG = DynGraph()
    DG.add_interaction(0, 1, t=2)
    DG.add_interaction(1, 2, t=4)
    assert_same(nb.from_dynetx(DG), events(False, (0, 1, 2), (1, 2, 4)))
    # Interactions without an end are instantaneous spans; one with an end
    # makes the whole graph spans.
    assert_same(
        nb.from_dynetx(DG, form="spans"), spans(False, (0, 1, 2, 2), (1, 2, 4, 4))
    )
    DG.add_interaction(0, 1, t=6, e=9)
    want = spans(False, (0, 1, 2, 2), (1, 2, 4, 4), (0, 1, 6, 9))
    assert_same(nb.from_dynetx(DG), want)
    M = nb.from_dynetx(DG, start="t0", end="t1")
    assert {tuple(d) for *_, d in M.edges(data=True)} == {("t0", "t1")}
    with pytest.raises(ValueError, match="form must be"):
        nb.from_dynetx(DG, form="snapshots")
    with pytest.raises(TypeError, match="DynGraph"):
        nb.from_dynetx(nx.Graph())


def test_from_dynetx_scalar_weight_and_repeats():
    DG = DynGraph()
    DG.add_interaction(0, 1, t=2)
    DG.add_interaction(0, 1, t=5)
    DG[0][1]["weight"] = 3
    # dynetx keeps a repeated interaction as a second interval, and one that
    # vanishes at once as an empty interval.
    DG[0][1]["t"] = [[2, 2], [2, 2], [4, 3], [5, 7], [6, 6]]
    want = events(False, *[(0, 1, t, 3) for t in (2, 5, 6, 7)])
    assert_same(nb.from_dynetx(DG), want)


def test_from_dynetx_without_edge_removal():
    DG = DynGraph(edge_removal=False)
    DG.add_interaction(0, 1, t=1)
    DG.add_interaction(1, 2, t=4)
    assert_same(nb.from_dynetx(DG), spans(False, (0, 1, 1, 5), (1, 2, 4, 5)))


def test_dynetx_temporal_record():
    # The record of another form is dropped, and an edgeless graph keeps its
    # form marker, without which nothing says whether it is events or spans.
    DG = nb.to_dynetx(snapshots())
    assert "snapshots" in nb.from_dynetx(DG).graph["temporal"]
    assert "temporal" not in nb.from_dynetx(DG, form="spans").graph
    E = nb.events_from_snapshots([nx.empty_graph(3)])
    del E.graph["temporal"]["snapshots"]
    assert nb.temporal_form(nb.from_dynetx(nb.to_dynetx(E))) == "events"


def test_to_dynetx_merges_touching_unweighted_spans():
    DG = nb.to_dynetx(spans(False, ("a", "b", 0, 2), ("b", "a", 2, 5)))
    assert DG["a"]["b"] == {"t": [[0, 4]]}
    assert [e for e in DG.stream_interactions() if e[2] == "-"] == [("a", "b", "-", 5)]
    assert_same(nb.from_dynetx(DG), spans(False, ("a", "b", 0, 5)))


def test_to_dynetx_weights():
    M = events(False, ("a", "b", 0, 2.5), ("a", "b", 4), ("b", "c", 1))
    DG = nb.to_dynetx(M)
    assert DG["a"]["b"]["weight"] == {0: 2.5, 4: 1}
    assert "weight" not in DG["b"]["c"]
    assert "weight" not in nb.to_dynetx(M, weight=None)["a"]["b"]


def test_to_dynetx_rejects_overlaps():
    for M in [
        events(False, ("a", "b", 1), ("b", "a", 1)),
        spans(False, ("a", "b", 0, 5), ("a", "b", 4, 6)),
        spans(True, ("a", "b", 2, 2), ("a", "b", 2, 3)),
    ]:
        with pytest.raises(ValueError, match="more than one at time"):
            nb.to_dynetx(M)
    nb.to_dynetx(events(True, ("a", "b", 1), ("b", "a", 1)))  # two pairs


# ---------------------------------------------------------------------------
# teneto
# ---------------------------------------------------------------------------


def test_to_teneto_layout():
    M = events(True, ("b", "a", 5, 2), ("b", "c", 8), ("c", "c", 6))
    tnet = nb.to_teneto(M)
    # Time points count from 0: teneto's measures index them by position.
    assert tnet.network.values.tolist() == [[1, 0, 0, 2], [1, 2, 3, 1], [2, 2, 1, 1]]
    assert (tnet.N, tnet.T, tnet.nettype) == (3, 4, "wd")
    assert tnet.nodelabels == ["a", "b", "c"]
    assert list(tnet.timelabels) == [5, 6, 7, 8]
    assert nb.to_teneto(M, weight=None).nettype == "bd"
    # Sparse integer times cost no memory.
    far = nb.to_teneto(events(False, (0, 1, 0), (0, 1, 10**12)))
    assert far.T == 10**12 + 1
    # No contact at all.
    empty = nb.to_teneto([nx.empty_graph(3)] * 2)
    assert (empty.N, empty.T, empty.nettype) == (3, 2, "bu")
    assert_same(nb.from_teneto(empty), events(False, isolated=[0, 1, 2]))


def test_to_teneto_rejects_repeats():
    with pytest.raises(ValueError, match="more than one at time 7"):
        nb.to_teneto(events(False, ("a", "b", 7), ("b", "a", 7)))


def _tnet(network, nettype, N, T, **attrs):
    attrs = {"nodelabels": None, "timelabels": None, "starttime": 0, "sparse": True,
             **attrs}  # fmt: skip
    return types.SimpleNamespace(
        network=network, nettype=nettype, N=N, netshape=(N, T), **attrs
    )


def test_from_teneto_storage_formats(monkeypatch):
    A = np.zeros((3, 3, 2))
    A[0, 1, 0] = A[1, 0, 0] = 2.5
    A[1, 2, 1] = A[2, 1, 1] = 1
    dense = _tnet(A, "wu", 3, 2, sparse=False)
    want = events(False, (0, 1, 0, 2.5), (1, 2, 1, 1.0))
    assert_same(nb.from_teneto(dense), want)
    dense = _tnet((A > 0).astype(float), "bd", 3, 2, sparse=False)
    want = events(True, (0, 1, 0), (1, 0, 0), (1, 2, 1), (2, 1, 1))
    assert_same(nb.from_teneto(dense), want)

    pd = pytest.importorskip("pandas")
    table = pd.DataFrame({"i": [0.0], "j": [1.0], "t": [4.0]})  # as teneto leaves it
    want = events(False, (0, 1, 4), isolated=[2])
    M = nb.from_teneto(_tnet(table, "bu", 3, 5))
    assert_same(M, want)
    assert [type(x) for u, v, t in M.edges(data="time") for x in (u, v, t)] == [int] * 3
    monkeypatch.setattr(pd, "read_hdf", {"net.h5": table}.__getitem__)
    assert_same(nb.from_teneto(_tnet("net.h5", "bu", 3, 5, hdf5=True)), want)


def test_from_teneto_labels():
    pd = pytest.importorskip("pandas")
    table = pd.DataFrame({"i": [0], "j": [1], "t": [6]})
    kwargs = {"nodelabels": ["a", "b"], "starttime": np.int64(5)}
    tnet = _tnet(table, "bu", 2, 2, timelabels=["Mon", "Tue"], **kwargs)
    assert_same(nb.from_teneto(tnet), events(False, ("a", "b", "Tue")))
    assert_same(
        nb.from_teneto(_tnet(table, "bu", 2, 2, **kwargs)), events(False, ("a", "b", 6))
    )
    with pytest.raises(ValueError, match="timelabels has 1"):
        nb.from_teneto(_tnet(table, "bu", 2, 2, timelabels=["Mon"], **kwargs))
    with pytest.raises(ValueError, match="1 nodelabels"):
        nb.from_teneto(_tnet(table, "bu", 2, 2, nodelabels=["a"]))
    with pytest.raises(TypeError, match="teneto TemporalNetwork"):
        nb.from_teneto(table)


# ---------------------------------------------------------------------------
# pathpy
# ---------------------------------------------------------------------------


def test_to_pathpy_layout():
    M = events(False, ("a", "b", 1, 2), ("b", "c", 4), isolated=["z"])
    tn = nb.to_pathpy(M)
    assert sorted(tn.tedges) == [
        *[("a", "b", 1)] * 2, ("b", "a", 1), ("b", "a", 1), ("b", "c", 4), ("c", "b", 4)
    ]  # fmt: skip
    assert set(tn.nodes) == {"a", "b", "c", "z"}
    assert len(nb.to_pathpy(M, weight=None).tedges) == 4


def test_to_pathpy_weights_must_be_counts():
    for w in (0.5, 0, -1, float("inf"), "3"):
        with pytest.raises(ValueError, match="positive whole"):
            nb.to_pathpy(events(True, ("a", "b", 1, w)))
    assert len(nb.to_pathpy(events(True, ("a", "b", 1, 2.0))).tedges) == 2


def test_from_pathpy_undirected():
    tn = PathpyNetwork([("a", "b", 1), ("b", "a", 1), ("a", "b", 2)])
    with pytest.raises(ValueError, match="no matching reverse"):
        nb.from_pathpy(tn, directed=False)
    assert nb.from_pathpy(tn).number_of_edges() == 3
    with pytest.raises(ValueError, match="no matching reverse"):
        nb.from_pathpy(PathpyNetwork([("a", "a", 1)]), directed=False)
    with pytest.raises(TypeError, match="pathpy 2"):
        nb.from_pathpy(nx.MultiDiGraph())


def test_to_pathpy_needs_version_2(monkeypatch):
    monkeypatch.setattr(sys.modules["pathpy"], "__version__", "3.0.0a2")
    with pytest.raises(ImportError, match="supports pathpy 2"):
        nb.to_pathpy(events(True, ("a", "b", 1)))


# ---------------------------------------------------------------------------
# All libraries
# ---------------------------------------------------------------------------

TO = {name: to_fn for name, (to_fn, _) in ADAPTERS.items()}


def test_times_must_be_integers():
    day = datetime.date(2026, 1, 1)
    for name, to_fn in TO.items():
        for t in (0.5, day, True):
            with pytest.raises(TypeError, match="integer times"):
                to_fn(events(False, ("a", "b", t)))
        if name != "teneto":
            with pytest.raises(TypeError, match="integer times"):
                to_fn({day: nx.path_graph(2)})
        to_fn(events(False, ("a", "b", np.int64(3))))


def test_spans_need_dynetx():
    M = spans(False, ("a", "b", 0, 5))
    for to_fn in (nb.to_teneto, nb.to_pathpy):
        with pytest.raises(nx.NetworkXNotImplemented, match="events_from_spans"):
            to_fn(M)
        with pytest.raises(nx.NetworkXError, match="Neither"):
            to_fn(events(False, ("a", "b", 0)), time="when")
    # Events may carry a start and an end as ordinary attributes.
    M.add_edge("b", "c", start=1, end=2)
    for t, (*_, d) in enumerate(M.edges(data=True)):
        d["time"] = t
    assert nb.to_teneto(M).N == 3 and len(nb.to_pathpy(M).tedges) == 4


def test_missing_library(monkeypatch):
    M = events(False, ("a", "b", 0))
    for name, to_fn in TO.items():
        monkeypatch.setitem(sys.modules, name, None)  # forces ImportError
        with pytest.raises(ImportError, match=f"pip install .*{name}"):
            to_fn(M)
