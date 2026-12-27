"""The advice in ``docs/user_guide/workflow.rst`` on several networks of the
same nodes: the code runs and is right, and the table is what it computes (#209).
"""

import functools
import re
import textwrap
from pathlib import Path

import networkx as nx
import pytest

import nx_backbone as nb

np = pytest.importorskip("numpy")
stats = pytest.importorskip("scipy.stats")

PAGE = Path(__file__).resolve().parents[1] / "docs" / "user_guide" / "workflow.rst"
N, LAYERS, PLANTED, NETWORKS = 100, 4, 50, 20
I, J = np.triu_indices(N, 1)


def _section():
    if not PAGE.exists():
        pytest.skip("docs not available")
    text = PAGE.read_text(encoding="utf-8")
    start = text.index(".. _workflow-layers:")
    return text[start : text.index("\n.. _workflow-chosen-nodes:", start)]


def _code_blocks():
    blocks = re.findall(r"::\n\n((?:    .*\n|\n)+)", _section())
    return [textwrap.dedent(b) for b in blocks]


# ---------------------------------------------------------------------------
# The code on the page
# ---------------------------------------------------------------------------


def _layers(cls=nx.Graph, seed=0):
    rng = np.random.default_rng(seed)
    nodes = [*range(8), "a", "b", (1, 2)]  # labels that cannot be sorted
    layers = {}
    for name in ("x", "y", "z"):
        G = cls()
        for k in rng.permutation(len(nodes)):
            G.add_node(nodes[k])
        for u in nodes:
            for v in nodes:
                if u != v and rng.random() < 0.3:
                    G.add_edge(u, v, weight=int(rng.integers(1, 9)))
        layers[name] = G
    return layers


@pytest.mark.parametrize("cls", [nx.Graph, nx.DiGraph])
def test_page_code_adds_layers(cls):
    layers = _layers(cls)
    space = {"nx": nx, "nb": nb, "layers": layers}
    exec(_code_blocks()[0], space)
    total = space["total"]
    assert total.is_directed() == (cls is nx.DiGraph)
    for u in total:
        for v in total:
            weights = [G.edges[u, v]["weight"] for G in layers.values() if v in G[u]]
            assert total.has_edge(u, v) == bool(weights)
            if weights:
                assert total.edges[u, v]["weight"] == sum(weights)


@pytest.mark.parametrize("cls", [nx.Graph, nx.DiGraph])
def test_page_code_combines_pvalues(cls):
    layers = _layers(cls)
    space = {"nx": nx, "nb": nb, "layers": layers}
    exec(_code_blocks()[1], space)
    H = space["combined"]
    scored = [nb.disparity_filter(G) for G in layers.values()]
    assert H.number_of_edges() == len(
        {
            (u, v) if H.is_directed() else frozenset((u, v))
            for S in scored
            for u, v in S.edges
        }
    )
    for u, v, p in H.edges(data="combined_pvalue"):
        # Fisher's method written out; an absent pair has p = 1 and adds 0.
        logs = [np.log(S.edges[u, v]["disparity_pvalue"]) for S in scored if v in S[u]]
        assert p == pytest.approx(stats.chi2.sf(-2 * sum(logs), 2 * len(layers)))
    n = len(H)
    assert space["pairs"] == n * (n - 1) / (1 if H.is_directed() else 2)


def test_one_absent_pair_decides_stouffer():
    # The page warns against method="stouffer" when pairs are absent.
    assert stats.combine_pvalues([1e-30, 1e-30, 1.0], method="stouffer").pvalue == 1
    assert stats.combine_pvalues([1e-30, 1e-30, 1.0], method="fisher").pvalue < 1e-50


# ---------------------------------------------------------------------------
# The table on the page
# ---------------------------------------------------------------------------


def _pvalues(w):
    """``marginal_likelihood_filter`` on all pairs at once (1 for absent pairs)."""
    A = np.zeros((N, N))
    A[I, J] = w
    s = (A + A.T).sum(1)
    T = s.sum() / 2
    return stats.binom.sf(w - 1, T, s[I] * s[J] / (2 * T * T))


def _simulate(case, seed):
    """Count layers, the unit each is recorded in, and the planted pairs."""
    rng = np.random.default_rng(seed)
    f = rng.lognormal(0, 0.5, N)
    planted = np.zeros(len(I), bool)
    planted[rng.choice(len(I), PLANTED, replace=False)] = True
    activity = [f] * LAYERS
    if case == "activity":
        activity = [f * np.where(rng.random(N) < 0.5, 8, 1) for _ in range(LAYERS)]
    boost = np.where(planted, 5, 1)
    copies = 0
    layers = []
    for k, g in enumerate(activity):
        p = g[I] * g[J]
        rate = 2000 * p / p.sum()
        if case == "one layer":
            boost = np.where(planted & (np.arange(len(I)) % LAYERS == k), 15, 1)
        if case == "same events":
            if k == 0:
                copies = rng.poisson(0.7 * rate * boost)
            layers.append(copies + rng.poisson(0.3 * rate * boost))
        else:
            layers.append(rng.poisson(rate * boost))
    unit = 10 ** np.arange(LAYERS) if case == "units" else np.ones(LAYERS, int)
    return np.array(layers), unit, planted


def _kept(p, q=0.1):
    """Benjamini-Hochberg over all pairs."""
    return stats.false_discovery_control(p) <= q


@functools.cache
def _table(case):
    """Rounded percentages (false among the kept edges, planted pairs found)."""
    results = {}
    for seed in range(NETWORKS):
        counts, unit, planted = _simulate(case, seed)
        ps = np.array([_pvalues(w) for w in counts])
        tests = {
            "add": _pvalues((counts * unit[:, None]).sum(0)),
            "fisher": stats.combine_pvalues(ps, axis=0).pvalue,
            "tippett": stats.combine_pvalues(ps, method="tippett", axis=0).pvalue,
            "one": ps[0],
        }
        for name, p in tests.items():
            keep = _kept(p)
            results.setdefault(name, []).append(
                (
                    (keep & ~planted).sum() / max(keep.sum(), 1),
                    (keep & planted).sum() / PLANTED,
                )
            )
    return {k: tuple(np.mean(v, 0)) for k, v in results.items()}


def test_vectorized_pvalues_match_the_library():
    counts, _, _ = _simulate("same", 0)
    G = nx.Graph()
    for u, v, w in zip(I.tolist(), J.tolist(), counts[0].tolist(), strict=True):
        if w:
            G.add_edge(u, v, weight=w)
    H = nb.marginal_likelihood_filter(G)
    p = dict(
        zip(zip(I.tolist(), J.tolist(), strict=True), _pvalues(counts[0]), strict=True)
    )
    for u, v, value in H.edges(data="ml_pvalue"):
        assert value == pytest.approx(p[min(u, v), max(u, v)], rel=1e-9)


def test_table_states_the_computed_percentages():
    rows = re.findall(r"   \* - (.+)\n((?:     - .+\n?)+)", _section())
    page = {
        label: [
            tuple(map(int, re.findall(r"\d+", cell)))
            for cell in re.findall(r"- (.+)", cells)
        ]
        for label, cells in rows[1:]
    }
    cases = ["same", "units", "activity", "one layer", "same events"]
    assert len(page) == len(cases)
    wrong = {}
    for (label, cells), case in zip(page.items(), cases, strict=True):
        found = [
            (100 * _table(case)[k][1], 100 * _table(case)[k][0])
            for k in ("add", "fisher", "tippett", "one")
        ]
        # One point of slack: random streams may differ between NumPy versions.
        if not np.allclose(cells, found, rtol=0, atol=1.5):
            wrong[label] = (cells, np.round(found, 1).tolist())
    assert not wrong, f"(page, computed): {wrong}"
