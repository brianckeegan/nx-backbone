"""The package must work with only its required dependencies.

NetworkX, NumPy and SciPy are required; Matplotlib, pandas and the hypergraph
and temporal network libraries are optional.  These tests run in a subprocess in
which importing Matplotlib or pandas raises :class:`ImportError`, so they check
this even when the optional libraries are installed.
"""

import subprocess
import sys
import textwrap

_BLOCKER = textwrap.dedent(
    """
    import sys

    class _Blocker:
        BLOCKED = {"matplotlib", "pandas"}

        def find_spec(self, name, path, target=None):
            if name.split(".")[0] in self.BLOCKED:
                raise ImportError(f"{name} is blocked for this test")
            return None

    sys.meta_path.insert(0, _Blocker())
    """
)


def _run(code):
    proc = subprocess.run(
        [sys.executable, "-c", _BLOCKER + textwrap.dedent(code)],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout
    return proc.stdout


def test_import_is_light():
    # NumPy and SciPy are required, but only imported by the functions that use
    # them, so that ``import nx_backbone`` stays fast.
    _run(
        """
        import networkx
        before = set(sys.modules)
        import nx_backbone as nb
        assert "disparity_filter" in nb.__all__
        assert not {"numpy", "scipy"} & (set(sys.modules) - before)
        """
    )


# How to call each public function on a small input.
# A module's functions share one call; the functions that need other arguments
# are listed by name.  The functions of ``hypergraph_io`` and ``temporal_io``
# (other libraries) and ``visualization`` (Matplotlib) have extras of their own.
_CALL_EVERY_FUNCTION = """
import inspect
import warnings

import networkx as nx
import nx_backbone as nb

warnings.simplefilter("ignore")
G = nx.Graph()
G.add_weighted_edges_from(
    [(0, 1, 3), (1, 2, 2), (0, 2, 5), (2, 3, 1), (3, 4, 4), (2, 4, 2), (4, 5, 1)]
)
D = G.to_directed()
B = nx.Graph([(a, f"x{i}") for a in range(4) for i in (a, a + 1)])
K = B.copy()
nx.set_node_attributes(K, {v: int(isinstance(v, str)) for v in K}, "bipartite")
C = [[1.0, 0.5, 0.1], [0.5, 1.0, 0.2], [0.1, 0.2, 1.0]]
M = [[1, 0, 1], [0, 1, 1]]
H = [(1, 2, 3), (1, 2), (2, 3, 4)]
S = [G, G, G]
E = nb.events_from_snapshots(S)
scored = nb.disparity_filter(G)
kept = nb.boolean_filter(nb.metric_backbone(G), "metric_keep")
projected = ("sdsm", "fdsm", "fixedfill", "fixedrow", "fixedcol")

MODULES = {
    "statistical": (G,), "structural": (G,), "proximity": (G,), "hybrid": (G,),
    "unweighted": (G,), "bipartite": (B, range(4)), "hypergraph": (H,),
    "measures": (G, kept), "temporal": (S,), "convert": (G,), "coarsening": (G,),
    "equivalence": (G,),
    "describe": ("disparity_filter",), "datasets": (),
}
CALLS = {
    "bipartite_coarsening": lambda f: f(K, {0: 2}, weight=None),
    "coarsen_graph": lambda f: f(G, {v: v % 2 for v in G}),
    "coarsening_quality": lambda f: f(G, nb.coarsen_graph(G, {v: v for v in G})),
    "reconstruction_coarsening": lambda f: f(G, 3),
    "kron_reduction": lambda f: f(G, [0, 1, 2]),
    "matching_coarsening": lambda f: f(G, 3),
    "spectral_coarsening": lambda f: f(G, 3),
    "uncoarsen": lambda f: f(nb.coarsen_graph(G, {v: v % 2 for v in G}), "n_members"),
    "regular_equivalence": lambda f: f(D, 2),
    "covariate_filter": lambda f: f(G, {"one": lambda u, v: abs(u - v)}),
    "direction_filter": lambda f: f(D),
    "hodge_decomposition": lambda f: f(D),
    "global_threshold_filter": lambda f: f(G, 1),
    "correlation_filter": lambda f: f(C, 10),
    "partial_correlation_filter": lambda f: f(C, 10),
    "load_dataset": lambda f: f("c_elegans"),
    "load_events": lambda f: f("wikipedia_editors"),
    "load_hypergraph": lambda f: f("enron_emails"),
    "bicm": lambda f: f(M),
    "fastball": lambda f: f(M),
    "backbone": lambda f: f(G),
    "backbone_from_weighted": lambda f: f(G),
    "backbone_from_unweighted": lambda f: f(G),
    "reachability": lambda f: f(kept),
    "compare_backbones": lambda f: f(G, {"kept": kept}),
    "bootstrap_support": lambda f: f(G, "metric_backbone"),
    "check_null": lambda f: f(G),
    "adjust_pvalues": lambda f: f([0.1, 0.2]),
    "boolean_filter": lambda f: f(nb.metric_backbone(G), "metric_keep"),
    "consensus_backbone": lambda f: f(G, kept),
    "fraction_filter": lambda f: f(scored, "disparity_pvalue", 0.5),
    "multigraph_to_weighted": lambda f: f(nx.MultiGraph(G)),
    "select_threshold": lambda f: f(scored, "disparity_pvalue"),
    "threshold_filter": lambda f: f(scored, "disparity_pvalue", 0.5),
    "transform_weights": lambda f: f(G, float),
    "convert_temporal": lambda f: f(S, "events"),
    "snapshots_from_events": lambda f: f(E),
    "spans_from_events": lambda f: f(E, duration=1),
    "snapshots_from_spans": lambda f: f(nb.spans_from_snapshots(S)),
    "events_from_spans": lambda f: f(nb.spans_from_snapshots(S)),
    "kalman_backbone": lambda f: f(S, "disparity_filter"),
    "backbone_stability": lambda f: f(S, "disparity_filter"),
}
# Event tables are pandas data frames; kalman_snapshots takes the output of
# kalman_backbone.
SKIP = {"from_event_table", "to_event_table", "kalman_snapshots"}

needed, broken = [], []
for name in nb.__all__:
    func = getattr(nb, name)
    module = getattr(func, "__module__", "").rpartition(".")[2]
    if not callable(func) or inspect.isclass(func) or func.__name__ != name:
        continue
    if module in ("hypergraph_io", "temporal_io", "visualization") or name in SKIP:
        continue
    try:
        if name in CALLS:
            CALLS[name](func)
        else:
            func(*MODULES[module])
    except ImportError:
        needed.append(name)
    except Exception as err:
        broken.append(f"{name}: {type(err).__name__}: {err}")
if broken:
    raise SystemExit("add a call for these functions:\\n" + "\\n".join(broken))
print(" ".join(sorted(needed)))
"""


def test_every_function_runs_without_optional_libraries():
    assert _run(_CALL_EVERY_FUNCTION).split() == []
