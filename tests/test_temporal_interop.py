"""Round-trip tests of the temporal adapters against the real libraries.

Each test needs DyNetX, teneto, or pathpy and is skipped when it is missing.
Install them with ``pip install -e ".[temporal-interop,test]"`` and run just
these tests with ``pytest -m interop tests/test_temporal_interop.py`` (the
"Interop" CI workflow does this in a job of its own, on pull requests and
weekly).  ``tests/test_temporal_io.py`` covers the adapter logic with stand-in
modules, so it runs without the libraries.

Set ``NX_BACKBONE_REQUIRE_INTEROP=1`` (as CI does) to make a library
that fails to import an error instead of a skip.
"""

from itertools import permutations

import numpy as np
import pytest

import nx_backbone as nb
from tests.test_hypergraph_interop import _import
from tests.test_temporal_io import (
    ROUND_TRIPS,
    assert_same,
    check_attribute_names,
    events,
    spans,
)

pytestmark = [
    pytest.mark.interop,
    # The libraries' own deprecation and future warnings are not ours to fix.
    pytest.mark.filterwarnings("ignore::DeprecationWarning"),
    pytest.mark.filterwarnings("ignore::FutureWarning"),
]


@pytest.mark.parametrize("library", ROUND_TRIPS)
def test_round_trips(library):
    _import(library)
    for check in ROUND_TRIPS[library]:
        check()
    check_attribute_names(library)


# ---------------------------------------------------------------------------
# DyNetX
# ---------------------------------------------------------------------------


def _dynetx_state(DG):
    return (
        {(u, v): d["t"] for u, v, d in DG.edges(data=True)},
        sorted(DG.stream_interactions(), key=repr),
        DG.temporal_snapshots_ids(),
        dict(DG.nodes(data=True)),
    )


def test_dynetx_native_round_trip():
    dn = _import("dynetx")
    for cls, directed in [(dn.DynGraph, False), (dn.DynDiGraph, True)]:
        DG = cls()
        DG.add_node("z", kind="isolated")
        DG.add_interaction("a", "b", t=0, e=3)
        DG.add_interaction("b", "c", t=5, e=6)
        DG.add_interaction("a", "b", t=7)  # no end
        DG.add_interaction("a", "c", t=2, e=4)
        if directed:
            DG.add_interaction("b", "a", t=1, e=2)
        M = nb.from_dynetx(DG)
        want = [("a", "b", 0, 3), ("b", "c", 5, 6), ("a", "b", 7, 7), ("a", "c", 2, 4)]
        want += [("b", "a", 1, 2)] if directed else []
        assert_same(M, spans(directed, *want, isolated=["z"]))
        assert _dynetx_state(nb.to_dynetx(M)) == _dynetx_state(DG)
        # Events agree with DyNetX's own presence test.
        E = nb.from_dynetx(DG, form="events")
        for t in range(-1, 9):
            for u, v in permutations("abc", 2):
                at_t = {d["time"] for d in (E.get_edge_data(u, v) or {}).values()}
                assert (t in at_t) == DG.has_interaction(u, v, t), (u, v, t)


def test_dynetx_events_without_ends():
    dn = _import("dynetx")
    DG = dn.DynGraph()
    DG.add_interactions_from([(0, 1), (1, 2)], t=0)
    DG.add_interaction(0, 1, t=1)
    assert_same(nb.from_dynetx(DG), events(False, (0, 1, 0), (1, 2, 0), (0, 1, 1)))
    # From the third consecutive event on, DyNetX records an end.
    DG.add_interaction(0, 1, t=2)
    assert nb.temporal_form(nb.from_dynetx(DG)) == "spans"
    want = events(False, (0, 1, 0), (1, 2, 0), (0, 1, 1), (0, 1, 2))
    assert_same(nb.from_dynetx(DG, form="events"), want)


def test_dynetx_without_edge_removal():
    dn = _import("dynetx")
    DG = dn.DynGraph(edge_removal=False)
    DG.add_interaction(0, 1, t=1)
    DG.add_interaction(1, 2, t=4)
    assert_same(nb.from_dynetx(DG), spans(False, (0, 1, 1, 5), (1, 2, 4, 5)))
    assert DG.has_interaction(0, 1, 4) and not DG.has_interaction(1, 2, 3)


def test_dynetx_touching_spans_leave_a_clean_stream():
    _import("dynetx")
    M = spans(False, ("a", "b", 0, 1), ("b", "a", 1, 2), ("a", "b", 2, 5))
    DG = nb.to_dynetx(M)
    assert list(DG.stream_interactions()) == [("a", "b", "+", 0), ("a", "b", "-", 5)]
    assert_same(nb.from_dynetx(DG), spans(False, ("a", "b", 0, 5)))


# ---------------------------------------------------------------------------
# teneto
# ---------------------------------------------------------------------------


def test_teneto_native_round_trip():
    teneto = _import("teneto")
    edges = [[0, 1, 0, 2.0], [1, 2, 1, 1.5], [0, 1, 3, 1.0]]
    for nettype in ("wu", "wd", "bu", "bd"):
        rows = edges if nettype[0] == "w" else [e[:3] for e in edges]
        tnet = teneto.TemporalNetwork(
            from_edgelist=rows, nettype=nettype, N=5, nodelabels=list("abcde")
        )
        M = nb.from_teneto(tnet)
        want = [("abcde"[i], "abcde"[j], *rest) for i, j, *rest in rows]
        assert_same(M, events(nettype[1] == "d", *want, isolated="abcde"))
        back = nb.to_teneto(M)
        assert (back.netshape, back.nettype) == (tnet.netshape, nettype)
        assert back.nodelabels == tnet.nodelabels
        assert np.array_equal(back.df_to_array(), tnet.df_to_array())


def test_teneto_arrays():
    teneto = _import("teneto")
    rng = np.random.default_rng(0)
    for density, sparse in [(0.1, True), (0.9, False)]:
        A = rng.random((6, 6, 5)) * (rng.random((6, 6, 5)) < density)
        for i in range(6):
            A[i, i] = 0
        tnet = teneto.TemporalNetwork(from_array=A, nettype="wd")
        assert tnet.sparse is sparse
        M = nb.from_teneto(tnet)
        got = np.zeros_like(A)
        for u, v, d in M.edges(data=True):
            got[u, v, d["time"]] = d["weight"]
        assert np.array_equal(got, A)
    # An undirected array lists each contact once.
    A = ((A + A.transpose(1, 0, 2)) > 0).astype(float)
    M = nb.from_teneto(teneto.TemporalNetwork(from_array=A))
    assert not M.is_directed()
    assert M.number_of_edges() == A.sum() / 2


def test_teneto_measures_run_on_the_result():
    teneto = _import("teneto")
    # Degree per time point; the times 5..8 must not shift teneto's indices.
    tnet = nb.to_teneto(events(False, ("a", "b", 5), ("b", "c", 5), ("a", "b", 8)))
    degree = teneto.networkmeasures.temporal_degree_centrality(tnet, calc="pertime")
    assert degree.tolist() == [[1, 0, 0, 1], [2, 0, 0, 1], [1, 0, 0, 0]]


def test_teneto_hdf5(tmp_path):
    teneto = _import("teneto")
    pytest.importorskip("tables")
    tnet = teneto.TemporalNetwork(
        from_edgelist=[[0, 1, 0, 2.0], [1, 2, 1, 1.5]],
        nettype="wu",
        hdf5=True,
        hdf5path=str(tmp_path / "net.h5"),
    )
    want = events(False, (0, 1, 0, 2.0), (1, 2, 1, 1.5))
    assert_same(nb.from_teneto(tnet), want)


# ---------------------------------------------------------------------------
# pathpy
# ---------------------------------------------------------------------------


def test_pathpy_native_round_trip():
    pathpy = _import("pathpy")
    tn = pathpy.TemporalNetwork()
    for u, v, t in [("a", "b", 1), ("b", "c", 2), ("b", "c", 5), ("b", "c", 5)]:
        tn.add_edge(u, v, t)
    M = nb.from_pathpy(tn)
    want = [("a", "b", 1), ("b", "c", 2), ("b", "c", 5), ("b", "c", 5)]
    assert_same(M, events(True, *want))
    back = nb.to_pathpy(M)
    assert sorted(back.tedges) == sorted(tn.tedges)
    assert back.nodes == tn.nodes
    assert back.ordered_times == tn.ordered_times

    tn = pathpy.TemporalNetwork()
    tn.add_edge("a", "b", 1, directed=False)
    tn.add_edge("c", "c", 3, directed=False)
    M = nb.from_pathpy(tn, directed=False)
    assert_same(M, events(False, ("a", "b", 1), ("c", "c", 3)))
    assert sorted(nb.to_pathpy(M).tedges) == sorted(tn.tedges)


def test_pathpy_methods_run_on_the_result():
    pathpy = _import("pathpy")
    M = events(True, ("a", "b", 1, 2), ("b", "c", 2), ("c", "a", 9), isolated=["z"])
    tn = nb.to_pathpy(M)
    assert (tn.vcount(), tn.ecount()) == (4, 4)
    # pathpy's time-aggregated weights are the summed event weights.
    G = pathpy.Network.from_temporal_network(tn)
    assert {e: d["weight"] for e, d in G.edges.items()} == {
        ("a", "b"): 2, ("b", "c"): 1, ("c", "a"): 1
    }  # fmt: skip
    paths = pathpy.path_extraction.temporal_paths.paths_from_temporal_network_dag(
        tn, delta=1
    )
    assert ("a", "b", "c") in paths.paths[2]
