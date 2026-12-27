"""The core package must work with only NetworkX installed.

numpy, scipy and matplotlib are optional extras.  These tests run the
pure-Python methods in a subprocess in which importing those packages raises
:class:`ImportError`, so they check the optional-dependency contract even when
the extras are installed.
"""

import re
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

_BLOCKER = textwrap.dedent(
    """
    import sys

    class _Blocker:
        BLOCKED = {"numpy", "scipy", "matplotlib", "pandas"}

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


def test_import_without_optional_dependencies():
    _run(
        """
        import nx_backbone as nb
        assert "disparity_filter" in nb.__all__
        """
    )


PURE_PYTHON_WEIGHTED = [
    "disparity_filter",
    "noise_corrected_filter",
    "hypergeometric_filter",
    "lans_filter",
    "multiple_linkage_analysis",
    "mdl_backbone",
    "strongest_n_ties",
    "local_scaling_backbone",
    "global_sparsification",
    "primary_linkage_analysis",
    "edge_betweenness_filter",
    "node_degree_filter",
    "s_core_backbone",
    "high_salience_skeleton",
    "metric_backbone",
    "ultrametric_backbone",
    "spanner_backbone",
    "edge_collapse_backbone",
    "h_backbone",
    "modularity_backbone",
    "planar_maximally_filtered_graph",
    "triangulated_maximally_filtered_graph",
    "maximum_spanning_tree_backbone",
    "orthogonal_mst_backbone",
    "jaccard_backbone",
    "dice_backbone",
    "cosine_backbone",
    "adamic_adar_index",
    "resource_allocation_index",
    "glab_filter",
    "local_degree",
    "lspar",
]


def test_pure_python_methods():
    # One subprocess for every method; report all failures at once.
    _run(
        f"""
        import traceback
        import networkx as nx
        import nx_backbone as nb
        G = nx.les_miserables_graph()
        failures = []
        for name in {PURE_PYTHON_WEIGHTED!r}:
            try:
                H = getattr(nb, name)(G)
                assert H.number_of_nodes() == G.number_of_nodes(), "lost nodes"
            except Exception:
                failures.append(name + ":\\n" + traceback.format_exc())
        if failures:
            raise SystemExit("methods failed without numpy/scipy:\\n" + "\\n".join(failures))
        """
    )


def test_pure_python_pipeline():
    _run(
        """
        import networkx as nx
        import nx_backbone as nb
        G = nx.les_miserables_graph()
        scored = nb.disparity_filter(G)
        bb = nb.threshold_filter(scored, "disparity_pvalue", 0.05)
        assert 0 < bb.number_of_edges() < G.number_of_edges()
        bh = nb.threshold_filter(scored, "disparity_pvalue", 0.05, mtc="bh")
        assert bh.number_of_edges() <= bb.number_of_edges()
        t = nb.select_threshold(scored, "disparity_pvalue", min_component=0.5)
        assert 0 < t < 1
        assert 0 < nb.edge_fraction(G, bb) < 1
        # Graph input never needs the numpy/scipy/pandas converters.
        assert nb.to_graph(G) is G
        assert 0 < nb.backbone_from_weighted(G).number_of_edges() < G.number_of_edges()
        assert nb.backbone(G, method="lspar").number_of_nodes() == G.number_of_nodes()
        H = [(1, 2, 3, 4), (1, 2, 3), (2, 3, 4), (8, 9)]
        assert nb.maximal_hyperedges(H) == [frozenset({1, 2, 3, 4}), frozenset({8, 9})]
        """
    )


def test_default_disparity_and_callable_transform_need_no_scipy():
    # disparity_filter(a=1) keeps the closed form; transform_weights with a
    # plain callable runs per edge in pure Python.  a != 1 needs SciPy.
    _run(
        """
        import math
        import networkx as nx
        import nx_backbone as nb
        G = nx.les_miserables_graph()
        H = nb.transform_weights(G, math.log1p)
        assert H.graph["weight_transforms"][0]["transform"] == "math.log1p"
        for a in (1, 1.0):
            bb = nb.threshold_filter(nb.disparity_filter(G, a=a), "disparity_pvalue", 0.05)
            assert bb.number_of_edges() == 9
        nb.disparity_filter(H)
        try:
            nb.disparity_filter(G, a=2.0)
        except ImportError:
            pass
        else:
            raise AssertionError("expected ImportError for a != 1")
        """
    )


def test_missing_optional_dependency_raises_importerror():
    _run(
        """
        import networkx as nx
        import nx_backbone as nb
        try:
            nb.ecm_filter(nx.les_miserables_graph())
        except ImportError as exc:
            assert "numpy" in str(exc) or "scipy" in str(exc)
        else:
            raise AssertionError("expected ImportError")
        """
    )


# How to call each public function on a small input without optional libraries.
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
    "measures": (G, kept), "temporal": (S,), "convert": (G,),
    "describe": ("disparity_filter",),
}
CALLS = {
    "covariate_filter": lambda f: f(G, {"one": lambda u, v: abs(u - v)}),
    "direction_filter": lambda f: f(D),
    "hodge_decomposition": lambda f: f(D),
    "global_threshold_filter": lambda f: f(G, 1),
    "correlation_filter": lambda f: f(C, 10),
    "partial_correlation_filter": lambda f: f(C, 10),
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


def test_install_page_lists_the_functions_that_need_numpy_or_scipy():
    page = Path(__file__).resolve().parents[1] / "docs" / "install.rst"
    if not page.exists():
        pytest.skip("docs not available")
    needed = set(_run(_CALL_EVERY_FUNCTION).split())
    text = page.read_text(encoding="utf-8")
    listed = text.split("**Functions that need NumPy and SciPy**", 1)[1]
    listed = listed.split("**Options that need them**", 1)[0]
    listed = set(re.findall(r":func:`~nx_backbone\.(\w+)`", listed))
    assert listed == needed, (
        f"docs/install.rst leaves out {sorted(needed - listed)} "
        f"and should not list {sorted(listed - needed)}"
    )
