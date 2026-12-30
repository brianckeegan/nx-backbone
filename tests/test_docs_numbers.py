"""The numbers quoted in the prose of the how-to and user guide pages.

The narrative tutorials (``docs/examples/``) compute every number when the
documentation is built, but the reST pages under ``docs/tutorials/`` and
``docs/user_guide/`` state results as plain text, which nothing else would
catch going stale after a change in results (#137).  Each entry below names a
page, a passage of its text with ``{}`` where a computed value goes (``{*}``
for a value that contains spaces), and a function that computes the values
with the library.  The test fails when the page no longer says what the
library computes, and names the page, the text it found and the text it
expects.  ``FACTS`` does the same for comparisons stated in words.

Pages whose code runs as doctests (``validating_backbones`` and
``temporal_backbones``) are run once here, and their values come from the
doctest namespace, so the prose is checked against the output it describes.

Not checked: dates, timings labeled as measured (the table on
``user_guide/backends``), the inputs of examples (sizes, probabilities and
parameters of synthetic data), values marked "e.g.", and results quoted from
the literature.  Printed output in doctests is checked by the doctests.
"""

import csv
import doctest
import functools
import importlib
import inspect
import math
import pkgutil
import re
import warnings
from fractions import Fraction
from pathlib import Path

import networkx as nx
import pytest

import nx_backbone as nb

DOCS = Path(__file__).resolve().parents[1] / "docs"
ALPHA = 0.05

# structural_methods quotes doubly_stochastic_filter's count without smoothing,
# where Sinkhorn-Knopp does not converge and the filter warns (the page says so).
pytestmark = pytest.mark.filterwarnings("ignore:doubly_stochastic_filter")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


@functools.cache
def _text(page):
    example = page.startswith("examples/")
    path = DOCS / f"{page}.{'py' if example else 'rst'}"
    if not path.exists():
        pytest.skip("docs not available")
    text = path.read_text(encoding="utf-8")
    if example:
        text = re.sub(r"^# ?", "", text, flags=re.M)
    return " ".join(text.split())


def _pattern(template):
    parts = re.split(r"(\{\*?\})", template)
    return "".join(
        "(.+?)" if p == "{*}" else r"(\S+)" if p == "{}" else re.escape(p)
        for p in parts
    )


def _fill(template, values):
    return re.sub(r"\{\*?\}", "{}", template).format(*values)


_ONES = (
    "zero one two three four five six seven eight nine ten eleven twelve "
    "thirteen fourteen fifteen sixteen seventeen eighteen nineteen"
).split()
_TENS = "twenty thirty forty fifty sixty seventy eighty ninety".split()


def _words(n, capitalize=False):
    """``34`` as ``"thirty-four"``, for numbers from 0 to 99."""
    tens, ones = divmod(n, 10)
    word = _ONES[n] if n < 20 else _TENS[tens - 2] + (f"-{_ONES[ones]}" * bool(ones))
    return word.capitalize() if capitalize else word


@functools.cache
def _namespace(page):
    """The globals of a page's doctests after running all of them."""
    text = (DOCS / f"{page}.rst").read_text(encoding="utf-8")
    test = doctest.DocTestParser().get_doctest(text, {}, page, page, 0)
    runner = doctest.DocTestRunner(
        optionflags=doctest.ELLIPSIS | doctest.NORMALIZE_WHITESPACE
    )
    result = runner.run(test, clear_globs=False)
    assert result.failed == 0, f"docs/{page}.rst: {result.failed} doctests fail"
    return test.globs


def _mean(H, edges, score):
    # The pages' own helper: the mean over edges, NaN skipped, to 2 decimals.
    values = [x for x in (H.edges[e][score] for e in edges) if x == x]
    return round(sum(values) / len(values), 2)


# ---------------------------------------------------------------------------
# Les Misérables and Davis
# ---------------------------------------------------------------------------


@functools.cache
def _lm():
    return nx.les_miserables_graph()


@functools.cache
def _scored(method, **kw):
    return getattr(nb, method)(_lm(), **kw)


def _all_pairs(method, attr):
    """Edges kept at 0.05, Benjamini-Hochberg over all pairs of nodes."""
    n = _lm().number_of_nodes()
    pairs = n * (n - 1) // 2
    H = nb.threshold_filter(_scored(method), attr, ALPHA, mtc="bh", n_tests=pairs)
    return H.number_of_edges()


def _karate_groups():
    G = nx.karate_club_graph()
    n = G.number_of_nodes()
    scored = nb.hypergeometric_filter(G, groups="club")
    return nb.threshold_filter(
        scored, "hypergeometric_pvalue", ALPHA, mtc="bh", n_tests=n * (n - 1) // 2
    ).number_of_edges()


def _ecm_plain():
    """ecm_pvalue < 0.05: edges kept, their share, and the share under the null."""
    assert _all_pairs("ecm_filter", "ecm_pvalue") == 0  # "This keeps nothing."

    def share(G):
        p = [p for *_, p in nb.ecm_filter(G).edges(data="ecm_pvalue")]
        return sum(x < ALPHA for x in p) / len(p)

    null = nb.check_null(_lm(), "ecm_filter", statistics=[share], seed=1)["share"]
    kept = _kept("ecm_filter", "ecm_pvalue")
    return kept, round(100 * share(_lm())), round(100 * null["median"])


def _bh(method, attr):
    """Edges kept at 0.05 with the Benjamini-Hochberg correction."""
    scored = _scored(method)
    return nb.threshold_filter(scored, attr, ALPHA, mtc="bh").number_of_edges()


@functools.cache
def _backbone(method, attr, **kw):
    return nb.threshold_filter(_scored(method, **kw), attr, ALPHA)


def _kept(method, attr, **kw):
    return _backbone(method, attr, **kw).number_of_edges()


def _first_backbone():
    G, H = _lm(), _backbone("disparity_filter", "disparity_pvalue")
    shares = (nb.edge_fraction(G, H), nb.node_fraction(G, H))
    return (H.size(), G.size(), *(f"{100 * s:.1f}" for s in shares))


def _shares_that_pass():
    """The share of a node's weight that passes at ``ALPHA``, by number of edges."""

    def smallest(k):
        for percent in range(1, 100):
            star = nx.star_graph(k)
            nx.set_edge_attributes(star, (100 - percent) / (k - 1), "weight")
            star[0][1]["weight"] = percent
            p = nb.disparity_filter(star)[0][1]["disparity_pvalue"]
            if p < ALPHA + 1e-9:
                return percent

    return smallest(2), smallest(3), smallest(5)


def _in_seconds():
    """Edges kept with weights 60 times as large, without and with ``unit=60``."""
    G = _lm().copy()
    pairs = len(G) * (len(G) - 1) // 2
    for *_, d in G.edges(data=True):
        d["weight"] *= 60
    kept = [
        nb.threshold_filter(
            nb.marginal_likelihood_filter(G, unit=unit),
            "ml_pvalue",
            ALPHA,
            mtc="bh",
            n_tests=pairs,
        ).size()
        for unit in (1, 60)
    ]
    assert kept[1] == _all_pairs("marginal_likelihood_filter", "ml_pvalue")
    return kept


def _with_a_tree():
    G = _lm()
    H = nb.threshold_filter(
        nb.marginal_likelihood_filter(G),
        "ml_pvalue",
        ALPHA,
        mtc="bh",
        n_tests=len(G) * (len(G) - 1) // 2,
    )
    tree = nb.boolean_filter(nb.maximum_spanning_tree_backbone(G), "mst_keep")
    both = nx.compose(tree, H)
    assert nx.is_connected(both)
    return H.size(), both.size()


def _tree_shares():
    G = _lm()
    tree = nb.boolean_filter(nb.maximum_spanning_tree_backbone(G), "mst_keep")
    assert nb.node_fraction(G, tree) == 1
    shares = (nb.edge_fraction(G, tree), nb.weight_fraction(G, tree))
    return [f"{100 * s:.0f}" for s in shares]


def _null_edges():
    r = nb.check_null(_lm(), "marginal_likelihood_filter", seed=1)["edges"]
    assert r["observed"] < r["low"]
    return round(r["median"]), r["observed"]


def _firm_edges():
    H = nb.bootstrap_support(_lm(), "maximum_spanning_tree_backbone", seed=0)
    tree = nb.boolean_filter(H, "mst_keep")
    firm = nb.threshold_filter(tree, "bootstrap_support", 0.9, mode="above")
    return tree.size(), firm.size()


def _airports_break_up():
    G = nb.load_dataset("us_airports")
    H = nb.disparity_filter(G)
    full = len(max(nx.connected_components(G), key=len))
    values = []
    for alpha in (0.5, 0.2, 0.1, 0.05, 0.01):
        B = nb.threshold_filter(H, "disparity_pvalue", alpha)
        largest = max(map(len, nx.connected_components(B)))
        values += [B.size(), round(largest / full, 2)]
    return values


def _senators():
    B = nb.load_dataset("us_senators")
    side = [n for n, s in B.nodes(data="bipartite") if s == 0]
    kept = nb.backbone_from_projection(B, side, method="sdsm", mtc="holm")
    return f"{nb.simple_projection(B, side).size():,}", kept.size()


def _davis_fdsm():
    B = nx.davis_southern_women_graph()
    women = [n for n, s in B.nodes(data="bipartite") if s == 0]
    S = nb.sdsm(B, agent_nodes=women)
    assert nb.threshold_filter(S, "sdsm_pvalue", ALPHA).size() == 0
    H = nb.fdsm(B, agent_nodes=women, trials=1000, seed=42)
    kept = nb.threshold_filter(H, "fdsm_pvalue", ALPHA)
    assert nb.threshold_filter(H, "fdsm_pvalue", ALPHA, mtc="bh").size() == 0
    p = [S.edges[e]["sdsm_pvalue"] for e in kept.edges]
    return _words(kept.size(), True), H.size(), f"{min(p):.2f}", f"{max(p):.2f}"


def _flagged(method, flag="mla_keep", **kw):
    return nb.boolean_filter(_scored(method, **kw), flag).number_of_edges()


def _ds_smoothing_numbers():
    smoothed, plain = (
        nb.boolean_filter(nb.doubly_stochastic_filter(_lm(), **kw), "ds_keep")
        for kw in ({"smoothing": 1e-4}, {})
    )
    assert nx.is_connected(smoothed)
    return (
        smoothed.size(),
        plain.size(),
        len(_edge_set(smoothed) & _edge_set(plain)),
        nx.number_connected_components(plain),
    )


def _edge_set(G):
    return {frozenset(e) for e in G.edges()}


def _statistical_counts():
    # The methods the page compares, as it filters them.
    return {
        "disparity": _kept("disparity_filter", "disparity_pvalue"),
        "noise_corrected": _kept("noise_corrected_filter", "nc_pvalue"),
        "marginal_likelihood": _kept("marginal_likelihood_filter", "ml_pvalue"),
        "ecm": _kept("ecm_filter", "ecm_pvalue"),
        "lans": _kept("lans_filter", "lans_pvalue"),
        "polya": _kept("polya_filter", "polya_pvalue"),
        "gloss": _kept("gloss_filter", "gloss_pvalue"),
        "mla": _flagged("multiple_linkage_analysis"),
        "mdl": _flagged("mdl_backbone", "mdl_keep"),
    }


def _evelyn_theresa():
    B = nx.davis_southern_women_graph()
    women = [n for n, d in B.nodes(data=True) if d["bipartite"] == 0]
    u, v = "Evelyn Jefferson", "Theresa Anderson"
    assert B.degree(u) == B.degree(v)
    p = nb.sdsm(B, agent_nodes=women)[u][v]["sdsm_pvalue"]
    return _words(B.degree(u)), _words(len(set(B[u]) & set(B[v]))), f"{p:.2f}"


def _smallest_disparity():
    scored = _scored("disparity_filter")
    return min(p for *_, p in scored.edges(data="disparity_pvalue"))


def _stick():
    """The disparity test of the edge between Valjean and Cosette, by hand."""
    G = _lm()
    w = G["Valjean"]["Cosette"]["weight"]
    (k, s), (j, t) = (
        (G.degree(v), G.degree(v, weight="weight")) for v in ("Valjean", "Cosette")
    )
    p, q = (1 - w / s) ** (k - 1), (1 - w / t) ** (j - 1)
    scored = _scored("disparity_filter")["Valjean"]["Cosette"]["disparity_pvalue"]
    assert math.isclose(min(p, q), scored)
    return k, s, f"{s / k:.1f}", w, round(100 * w / s), f"{p:.4f}", j, t, f"{q:.4f}"


def _expected_cosette():
    s = dict(_lm().degree(weight="weight"))
    return s["Valjean"] * s["Cosette"] / (2 * _lm().size(weight="weight"))


def _jaccard_pair(u, v):
    G = _lm()
    both, either = len(set(G[u]) & set(G[v])), len(set(G[u]) | set(G[v]))
    assert math.isclose(both / either, nb.jaccard_backbone(G)[u][v]["jaccard"])
    share = math.floor(100 * both / either + 0.5) / 100  # round half up
    return G.degree(u), G.degree(v), either, both, f"{share:.2f}"


def _delta_rule_kept():
    H = _scored("noise_corrected_filter")
    return sum(d["nc_score"] > 1.64 * d["nc_sdev"] for *_, d in H.edges(data=True))


def _unit_counts():
    values = []
    for method, attr in [
        ("marginal_likelihood_filter", "ml_pvalue"),
        ("ecm_filter", "ecm_pvalue"),
        ("noise_corrected_filter", "nc_pvalue"),
    ]:
        values += [_kept(method, attr, unit=0.1), _kept(method, attr)]
    return values


@functools.cache
def _davis_projections():
    B = nx.davis_southern_women_graph()
    women = [n for n, d in B.nodes(data=True) if d["bipartite"] == 0]
    return nb.hyper_projection(B, women), nb.hyper_projection(B, women, newman=True)


def _fraction(x):
    return str(Fraction(x).limit_denominator(1000))


def _or_rule_rate():
    # The simulation of tests/test_calibration.py::test_or_rule_is_anti_conservative.
    import numpy as np

    rng = np.random.default_rng(7)
    rates = []
    for seed in range(5):
        G = nx.random_regular_graph(8, 400, seed=seed)
        for u, v in G.edges():
            G[u][v]["weight"] = float(rng.exponential())
        H = nb.disparity_filter(G)
        rates.append(np.mean([p < ALPHA for *_, p in H.edges(data="disparity_pvalue")]))
    return round(100 * float(np.mean(rates)))


# ---------------------------------------------------------------------------
# Hypergraphs
# ---------------------------------------------------------------------------

_H = [(1, 2, 3, 4), (1, 2, 3), (2, 3, 4), (8, 9)]
_H2 = [
    (0, 1, 2, 3, 4, 5),
    (0, 1, 2, 3, 4),
    (0, 1, 2, 3, 5),
    (0, 1, 2, 3, 6, 7, 8),
    (2, 3, 4, 5, 9, 10, 11),
]


@functools.cache
def _local(aggregation="majority"):
    return nb.local_mdl_hypergraph_backbone(_H2, aggregation=aggregation)


@functools.cache
def _global():
    return nb.mdl_hypergraph_backbone(_H2)


def _aggregation_lines():
    values = []
    for rule in ["union", "majority", "all"]:
        result = _local(rule)
        values += [len(result.backbone), round(result.compression_ratio, 2)]
    return values


# ---------------------------------------------------------------------------
# API counts
# ---------------------------------------------------------------------------

_DIRECTED = nx.DiGraph()
_DIRECTED.add_weighted_edges_from(
    [(0, 1, 5.0), (0, 2, 3.0), (1, 0, 2.0), (1, 2, 4.0), (2, 3, 6.0), (3, 0, 2.0)]
)
_REQUIRED = {
    "covariate_filter": {"covariates": {}},
    "global_threshold_filter": {"threshold": 1.0},
}


def _methods(module):
    """The public functions of a module, without the short aliases."""
    module = getattr(nb, module)
    return [n for n in module.__all__ if getattr(module, n).__name__ == n]


def _accepts_directed(module, name):
    func = getattr(getattr(nb, module), name)
    D = _DIRECTED
    args = {
        "compare_backbones": (D, {"D": D}),
        "reachability": (D,),
        "bootstrap_support": (D, "disparity_filter"),
        "check_null": (D,),
    }
    try:
        if module == "measures":
            func(*args.get(name, (D, D)))
        else:
            func(D, **_REQUIRED.get(name, {}))
    except nx.NetworkXNotImplemented:
        return False
    return True


# ---------------------------------------------------------------------------
# Doctested pages
# ---------------------------------------------------------------------------

_VB = "tutorials/validating_backbones"
_TB = "tutorials/temporal_backbones"


def _vb():
    return _namespace(_VB)


def _vb_votes():
    from collections import Counter

    counts = Counter(_vb()["votes"].values())
    return _words(counts[4], capitalize=True), _words(counts[1])


def _vb_strengths():
    s = dict(_lm().degree(weight="weight"))
    return s["Valjean"], s["Bossuet"]


def _vb_expected_weight():
    # The marginal likelihood null: s_u s_v / (2 T), T the total weight.
    s = dict(_lm().degree(weight="weight"))
    total = _lm().size(weight="weight")
    return (_words(round(s["Valjean"] * s["Bossuet"] / (2 * total))),)


def _tb():
    return _namespace(_TB)


def _tb_kalman_kept(t):
    """(rising, other) edges kept by the smoothed backbone in step *t*."""
    ns = _tb()
    return ns["found"](
        nb.threshold_filter(ns["steps"][t], "kalman_pvalue", ALPHA).edges
    )


def _tb_rising():
    n_rising = len(_tb()["rising"])
    late = all(_tb_kalman_kept(t)[0] == n_rising for t in range(15, 20))
    return _words(_tb_kalman_kept(11)[0]), _words(n_rising) if late else "not all"


def _tb_others():
    ns = _tb()
    others = len(ns["pairs"]) - len(ns["rising"])
    return others, _words(round(ALPHA * others))


def _tb_beta_one_percent():
    ns = _tb()
    MB = nb.edge_persistence_hmm(
        ns["snaps"], weight="weight", min_weight=1, params={"beta": 0.01}
    )
    return _mean(MB, ns["flicker"], "hmm_n_active") > _mean(
        MB, ns["block"], "hmm_n_active"
    )


# ---------------------------------------------------------------------------
# The claims
# ---------------------------------------------------------------------------

_SB = "tutorials/statistical_backbone"
_HB = "tutorials/hypergraph_backbone"
_WT = "user_guide/weight_transforms"


def _first_event_in_bits():
    """The bits for event E1 in full, and as an edit of E3."""
    B = nx.davis_southern_women_graph()
    women = [n for n, d in B.nodes(data=True) if d["bipartite"] == 0]
    events = [e for e in B if e not in women]
    child, parent = set(B["E1"]), set(B["E3"])
    assert child < parent
    size = math.log2(len({B.degree(e) for e in events}))
    ways = math.comb(len(women), len(child))
    full = size + math.log2(ways)
    overlap = math.log2(len(child))
    which = math.log2(math.comb(len(parent), len(child)))
    edit = size + overlap + which
    values = (math.log2(ways), full, overlap, which, edit, full - edit)
    first, *rest = (f"{v:.1f}" for v in values)
    return ways, len(women), ways, first, rest


def _crowded_event():
    B = nx.davis_southern_women_graph()
    guests = max(B.degree(f"E{i}") for i in range(1, 15))
    return guests, guests - 1, math.comb(guests, 2), math.comb(18, 2)


NUMBERS = [
    # Calculations by hand in the executed tutorials.
    (
        "examples/structural_proximity/plot_structural_proximity_tutorial",
        "keeps {} edges, and {} of the {} characters have no edge left",
        lambda: (
            _kept("disparity_filter", "disparity_pvalue"),
            nx.number_of_isolates(_backbone("disparity_filter", "disparity_pvalue")),
            len(_lm()),
        ),
    ),
    (
        "examples/bipartite/plot_bipartite_projections",
        "{} × {} / 2 = {} pairs, of the {} pairs",
        _crowded_event,
    ),
    (
        "examples/hypergraphs/plot_hypergraph_backbones",
        r"There are {} ways to choose 3 of {} women, so the names take "
        r":math:`\log_2 {} = {}` bits, and E1 as a parent costs {} bits.",
        lambda: (*_first_event_in_bits()[:4], _first_event_in_bits()[4][0]),
    ),
    (
        "examples/hypergraphs/plot_hypergraph_backbones",
        "{} bits in all. Sending it as an edit saves {} bits",
        lambda: _first_event_in_bits()[4][3:],
    ),
    # Statistical backbones on Les Misérables.
    (
        _SB,
        "Valjean has {} edges with a total weight of {}, so a typical edge of his has a "
        "weight of about {}. The edge to Cosette has {}, a share of 31/158, or {}%.",
        lambda: _stick()[:5],
    ),
    (
        _SB,
        r"(1 - 31/158)\ :sup:`35`, or about {}. From Cosette's end, with {} edges and a "
        "total of {}, the same calculation gives {}.",
        lambda: _stick()[5:],
    ),
    (
        _SB,
        "158 × 68 / (2 × {}) = {} times",
        lambda: (round(_lm().size(weight="weight")), f"{_expected_cosette():.1f}"),
    ),
    (
        _SB,
        "{} instead of 6.6 gives a score of {}.",
        lambda: (
            _lm()["Valjean"]["Cosette"]["weight"],
            f"{_scored('noise_corrected_filter')['Valjean']['Cosette']['nc_score']:.2f}",
        ),
    ),
    (
        "tutorials/structural_methods",
        "Here {} of the {} edges are below 0.1 or above 0.9",
        lambda: (
            sum(
                not 0.1 <= x <= 0.9
                for *_, x in _scored("high_salience_skeleton").edges(data="salience")
            ),
            _lm().size(),
        ),
    ),
    (
        "tutorials/proximity_scoring",
        "Enjolras and Combeferre have {} and {} neighbors, {} different ones together, "
        "and share {} of them. Their edge gets 10/16, or {}.",
        lambda: _jaccard_pair("Enjolras", "Combeferre"),
    ),
    (
        "tutorials/proximity_scoring",
        "Jean Valjean and Bishop Myriel have {} and {} neighbors but share only {}, so "
        "their edge gets 2/{}, or {}.",
        lambda: tuple(_jaccard_pair("Valjean", "Myriel")[i] for i in (0, 1, 3, 2, 4)),
    ),
    (
        _SB,
        "the default keeps {} of {} edges at 0.05",
        lambda: (_kept("noise_corrected_filter", "nc_pvalue"), _lm().size()),
    ),
    (_SB, "Here the ``delta`` rule keeps {}.", lambda: (_delta_rule_kept(),)),
    (
        _SB,
        r"the fit gives :math:`a \approx {}` and the backbone keeps {} edges",
        lambda: (
            f"{_scored('polya_filter').graph['polya_a']:.2f}",
            _kept("polya_filter", "polya_pvalue"),
        ),
    ),
    (
        _SB,
        "on Les Misérables it keeps {} edges.",
        lambda: (_kept("gloss_filter", "gloss_pvalue"),),
    ),
    (
        _SB,
        "the backbone has {} edges and the description is only {} shorter",
        lambda: (
            _flagged("mdl_backbone", "mdl_keep"),
            f"{1 - _scored('mdl_backbone').graph['mdl_compression_ratio']:.1%}",
        ),
    ),
    (
        "tutorials/structural_methods",
        "On Les Misérables this keeps {} edges and connects every node. Without "
        "smoothing the filter also keeps {} edges, but only {} of them are the "
        "same, and the backbone falls into {} components",
        lambda: _ds_smoothing_numbers(),
    ),
    (
        "tutorials/structural_methods",
        "Here {} of the 77 characters have at least two edges, and {} of the 254 "
        "edges are among them.",
        lambda: (
            sum(k > 1 for _, k in _lm().degree()),
            _flagged("node_degree_filter", "node_degree_keep", min_degree=2),
        ),
    ),
    (
        "tutorials/les_miserables_benchmark",
        "ORIGINAL_EDGES = G.number_of_edges() # {}",
        lambda: (_lm().size(),),
    ),
    (
        "tutorials/bipartite_backbone",
        "(Olivia and Sylvia: {} versus {})",
        lambda: tuple(
            _fraction(P["Olivia Carleton"]["Sylvia Avondale"]["weight"])
            for P in _davis_projections()
        ),
    ),
    (
        _WT,
        "keeps {} instead of {} edges for MLF at ``alpha = 0.05``, {} instead of "
        "{} for the ECM, and {} instead of {} for the noise-corrected filter.",
        _unit_counts,
    ),
    (
        _WT,
        'H.graph["disparity_a"] # {} nb.threshold_filter(H, "disparity_pvalue", '
        "0.05).number_of_edges() # {}",
        lambda: (
            f"{_scored('disparity_filter', a='ml').graph['disparity_a']:.3f}",
            _kept("disparity_filter", "disparity_pvalue", a="ml"),
        ),
    ),
    (
        _WT,
        "the fitted filter keeps {} edges where the original keeps {}.",
        lambda: (
            _kept("disparity_filter", "disparity_pvalue", a="ml"),
            _kept("disparity_filter", "disparity_pvalue"),
        ),
    ),
    (
        _WT,
        "about {}% of the edges fall below 0.05",
        lambda: (_or_rule_rate(),),
    ),
    (
        "tutorials/statistical_backbone",
        "Corrected over all pairs, {} are left.",
        lambda: (_all_pairs("noise_corrected_filter", "nc_pvalue"),),
    ),
    (
        "tutorials/statistical_backbone",
        "Only {} of the {} edges pass",
        lambda: (_karate_groups(), nx.karate_club_graph().number_of_edges()),
    ),
    (
        "tutorials/statistical_backbone",
        "A plain 0.05 keeps {} edges, {}% of them, but that is no finding, because "
        "about {}% pass in networks simulated from the model itself, with nothing to "
        "find.",
        lambda: _ecm_plain(),
    ),
    (
        "quickstart",
        "{} of {} edges Edges kept: {}% Nodes kept: {}%",
        lambda: _first_backbone(),
    ),
    (
        "quickstart",
        "print(corrected.number_of_edges()) .. code-block:: none {} No edge passes,",
        lambda: (_bh("disparity_filter", "disparity_pvalue"),),
    ),
    (
        "quickstart",
        "print(corrected.number_of_edges()) .. code-block:: none {} The test assumes",
        lambda: (_all_pairs("marginal_likelihood_filter", "ml_pvalue"),),
    ),
    (
        "user_guide/choosing_method",
        "The disparity filter keeps {} edges at 0.05, and none with",
        lambda: (_kept("disparity_filter", "disparity_pvalue"),),
    ),
    (
        "user_guide/choosing_method",
        "must carry {}% of the weight of a node with two edges to pass at 0.05, "
        "{}% with three edges, and {}% with five.",
        lambda: _shares_that_pass(),
    ),
    (
        "user_guide/choosing_method",
        "the marginal likelihood filter keeps {} edges instead of {}. Pass",
        lambda: _in_seconds(),
    ),
    (
        "user_guide/choosing_method",
        "every edge on a shortest path, here {} of {}. "
        ":func:`~nx_backbone.spanner_backbone` keeps {}.",
        lambda: (
            _flagged("metric_backbone", "metric_keep"),
            _lm().size(),
            _flagged("spanner_backbone", "spanner_keep"),
        ),
    ),
    (
        "user_guide/choosing_method",
        "The {} edges of the marginal likelihood filter then become {}.",
        lambda: _with_a_tree(),
    ),
    (
        "user_guide/evaluation",
        "for example, keeps {}% of the edges, and with them every character and {}% "
        "of the weight.",
        lambda: _tree_shares(),
    ),
    (
        "user_guide/evaluation",
        "the null expects about {} edges and the network has {}, far outside",
        lambda: _null_edges(),
    ),
    (
        "user_guide/evaluation",
        "Of the {} edges of the tree, only {} are in it in at least 90%",
        lambda: _firm_edges(),
    ),
    (
        "user_guide/network_breakup",
        "none 0.5 {} {} 0.2 {} {} 0.1 {} {} 0.05 {} {} 0.01 {} {} Each row",
        lambda: _airports_break_up(),
    ),
    (
        "tutorials/bipartite_backbone",
        "Of the {} pairs of senators who shared a committee, {} are left.",
        lambda: _senators(),
    ),
    (
        "tutorials/bipartite_backbone",
        "Evelyn and Theresa went to {} events each, and {} of them were the same.",
        lambda: _evelyn_theresa()[:2],
    ),
    (
        "tutorials/bipartite_backbone",
        "for Evelyn and Theresa, the p-value is {}.",
        lambda: _evelyn_theresa()[2:],
    ),
    (
        "tutorials/bipartite_backbone",
        "The 18 women form {} pairs. Bonferroni multiplies each p-value by {}, so the "
        "smallest possible one, 1/1,001, becomes {}, and",
        lambda: (18 * 17 // 2, 18 * 17 // 2, f"{18 * 17 / 2 / 1001:.2f}"),
    ),
    (
        "tutorials/bipartite_backbone",
        "{} of the {} pairs pass, without a correction",
        lambda: _davis_fdsm()[:2],
    ),
    (
        "tutorials/bipartite_backbone",
        "The five have SDSM p-values from {} to {}. Degrees",
        lambda: _davis_fdsm()[2:],
    ),
    # Hypergraphs (code comments that give the output).
    (
        _HB,
        "print(result.backbone) # {*} print(",
        lambda: (nb.mdl_hypergraph_backbone(_H).backbone,),
    ),
    (
        _HB,
        "nb.mdl_hypergraph_backbone(H2).backbone # {*} local =",
        lambda: (_global().backbone,),
    ),
    (_HB, "local.backbone # [{*}, {*}, # {*}] ..", lambda: tuple(_local().backbone)),
    (
        _HB,
        "local.local_backbones[6] # {*} local.",
        lambda: (_local().local_backbones[6],),
    ),
    (_HB, "# union {} {} # majority {} {} # all {} {} The", _aggregation_lines),
    (
        _HB,
        "compress less ({} here against {} for the global backbone)",
        lambda: (
            round(_local().compression_ratio, 2),
            round(_global().compression_ratio, 2),
        ),
    ),
    (_HB, "nb.maximal_hyperedges(H) # {*} -", lambda: (nb.maximal_hyperedges(_H),)),
    (
        _HB,
        "print(result.validated) # {*} print(",
        lambda: (
            nb.statistically_validated_hypergraph(
                [(1, 2)] * 5 + [(3, 4), (4, 5), (5, 6), (6, 3)] * 25, alpha=ALPHA
            ).validated,
        ),
    ),
    # Validating backbones (doctested).
    (
        _VB,
        "({} characters, {} weighted edges)",
        lambda: (_lm().number_of_nodes(), _lm().size()),
    ),
    (
        _VB,
        r"here, :math:`0.05 \times {} \approx {}` false positives or more",
        lambda: (_lm().size(), round(ALPHA * _lm().size())),
    ),
    (
        _VB,
        "The uncorrected backbone keeps {} edges, fewer than the {} or more that chance",
        lambda: (
            _kept("disparity_filter", "disparity_pvalue"),
            round(ALPHA * _lm().size()),
        ),
    ),
    (_VB, "does not survive {} tests", lambda: (_lm().size(),)),
    (
        _VB,
        "The smallest p-value is {}, which",
        lambda: (f"{_smallest_disparity():.4f}",),
    ),
    (
        _VB,
        "about once in every {} networks (254 × 0.0005 = {})",
        lambda: (
            _words(round(1 / (_lm().size() * _smallest_disparity()))),
            f"{_lm().size() * _smallest_disparity():.2f}",
        ),
    ),
    (
        _VB,
        "so the {}-edge backbone should not",
        lambda: (_kept("disparity_filter", "disparity_pvalue"),),
    ),
    (_VB, "{} edges are kept by all four methods; {} are kept by only one", _vb_votes),
    (
        _VB,
        "Valjean has the largest strength in the network ({}) and Bossuet one of "
        "the larger ones ({})",
        _vb_strengths,
    ),
    (_VB, "expects them to co-appear about {} times", _vb_expected_weight),
    (
        _VB,
        r"the same :math:`\alpha` ({} rather than {} here)",
        lambda: (
            sum(d["sign"] > 0 for *_, d in _vb()["signed_bb"].edges(data=True)),
            _kept("marginal_likelihood_filter", "ml_pvalue"),
        ),
    ),
    # Temporal backbones (doctested).
    (
        _TB,
        "keeps between {} and {} edges per step",
        lambda: (min(_tb()["sizes"]), max(_tb()["sizes"])),
    ),
    (
        _TB,
        "seen in {}% of its steps",
        lambda: (round(100 * _tb()["model"]["alpha"]),),
    ),
    (
        _TB,
        "lasting about {} steps (``1 / a10``)",
        lambda: (_words(round(1 / _tb()["model"]["a10"])),),
    ),
    (
        _TB,
        "than ``persistence`` ({} against {})",
        lambda: tuple(
            _mean(_tb()["P"], _tb()[group], "persistence")
            for group in ("block", "flicker")
        ),
    ),
    (_TB, "It finds {} rising edges by step 11 and all {} from step 15", _tb_rising),
    (
        _TB,
        "no more of the other {} edges than a 5% test should (about {} per step)",
        _tb_others,
    ),
    (_TB, "a correction across the {} edges", lambda: (len(_tb()["pairs"]),)),
]


@functools.cache
def _nothing_planted(mean_degree, n=150):
    """Shares of links kept in a network whose weights do not depend on the nodes.

    The marginal likelihood and disparity filters, with the correction that
    ``choosing_method`` recommends for each, at 10%.
    """
    import numpy as np

    rng = np.random.default_rng(1)
    G = nx.gnp_random_graph(n, mean_degree / (n - 1), seed=1)
    for u, v in G.edges():
        G[u][v]["weight"] = int(rng.geometric(0.35))
    kept = []
    for method, score, tests in [
        (nb.marginal_likelihood_filter, "ml_pvalue", n * (n - 1) // 2),
        (nb.disparity_filter, "disparity_pvalue", None),
    ]:
        H = nb.threshold_filter(method(G), score, 0.1, mtc="bh", n_tests=tests)
        kept.append(H.number_of_edges() / G.number_of_edges())
    return kept


FACTS = [
    (
        _SB,
        "it kept a fifth or more of the edges with nothing to find",
        lambda: all(
            _nothing_planted(k)[0] >= 0.2 and _nothing_planted(k)[1] < 0.01
            for k in (5, 25)
        ),
    ),
    (
        _SB,
        "the same edges as the marginal likelihood filter, whose null",
        lambda: (
            _edge_set(_backbone("noise_corrected_filter", "nc_pvalue"))
            == _edge_set(_backbone("marginal_likelihood_filter", "ml_pvalue"))
        ),
    ),
    (
        _SB,
        "It is the most conservative method here",
        lambda: min(_statistical_counts(), key=_statistical_counts().get) == "gloss",
    ),
    (
        _SB,
        "on this graph Weaver's keeps the most edges",
        lambda: (
            _flagged("multiple_linkage_analysis", deviation="weaver")
            > max(
                _flagged("multiple_linkage_analysis", deviation=d)
                for d in ("cod", "profile")
            )
        ),
    ),
    (
        "tutorials/bipartite_backbone",
        "The two differ on every Davis pair",
        lambda: all(
            d["weight"] != _davis_projections()[1].edges[e]["weight"]
            for e, d in _davis_projections()[0].edges.items()
        ),
    ),
    (
        _HB,
        "Local backbones are usually denser than the global one and compress less",
        lambda: (
            len(_local().backbone) > len(_global().backbone)
            and _local().compression_ratio > _global().compression_ratio
        ),
    ),
    (
        _VB,
        "keeps almost two-thirds of the edges",
        lambda: 0.6 < _vb()["results"]["metric"]["edge_fraction"] < 2 / 3,
    ),
    (
        _VB,
        "Valjean has the largest strength in the network",
        lambda: max(_lm().degree(weight="weight"), key=lambda x: x[1])[0] == "Valjean",
    ),
    (
        _TB,
        "Both heavy groups are observed in half of the steps",
        lambda: (
            {
                _mean(_tb()["H"], _tb()[group], "obs_fraction")
                for group in ("block", "flicker")
            }
            == {0.5}
        ),
    ),
    (
        _TB,
        "missed in about a third of their steps",
        lambda: round(3 * _tb()["MH"].graph["temporal"]["hmm"]["beta"]) == 1,
    ),
    (
        _TB,
        "even a 1% miss rate leaves the flicker with more active steps than the block",
        _tb_beta_one_percent,
    ),
    (
        _TB,
        "edges than a 5% test should",
        lambda: (
            max(_tb_kalman_kept(t)[1] for t in (11, 15, 19))
            <= round(ALPHA * _tb_others()[0])
        ),
    ),
]


def _id(claim):
    page, text, _ = claim
    words = re.sub(r"[^\w ]", "", text).split()
    return f"{page.split('/')[-1]}:{'_'.join(words[:5])}"


@pytest.mark.parametrize("claim", NUMBERS, ids=_id)
def test_page_states_the_computed_number(claim):
    page, template, compute = claim
    text = _text(page)
    found = [m.group(0) for m in re.finditer(_pattern(template), text)]
    assert found, (
        f"docs/{page}.rst: passage not found: {template!r}.  If the text was "
        "reworded, update its entry in tests/test_docs_numbers.py."
    )
    expected = _fill(template, compute())
    assert expected in found, (
        f"docs/{page}.rst no longer matches the library:\n"
        f"  the page says:          {found[0]!r}\n"
        f"  the library computes:   {expected!r}\n"
        "Update the page with the new value."
    )


@pytest.mark.parametrize("claim", FACTS, ids=_id)
def test_page_states_a_true_comparison(claim):
    page, passage, holds = claim
    assert passage in _text(page), (
        f"docs/{page}.rst: passage not found: {passage!r}.  If the text was "
        "reworded, update its entry in tests/test_docs_numbers.py."
    )
    assert holds(), (
        f"docs/{page}.rst says {passage!r}, which the library no longer bears "
        "out.  Update the page."
    )


_SCORERS = ("statistical", "structural", "proximity", "hybrid", "unweighted")


def _method_rows():
    """``{method: [other cells]}`` of the tables of ``choosing_method``."""
    path = DOCS / "user_guide" / "choosing_method.rst"
    if not path.exists():
        pytest.skip("docs not available")
    section = path.read_text(encoding="utf-8").split("Method comparison table\n---", 1)
    rows = {}
    for line in section[1].splitlines():
        if line.startswith("   :func:`"):
            first, *cells = next(csv.reader([line], skipinitialspace=True))
            rows[re.search(r"~nx_backbone\.(\w+)", first)[1]] = cells
    return rows


def test_comparison_table_has_every_method():
    # The neighborhood scores share a row, and the page links to their tutorial.
    shared = set(_methods("proximity")) - {
        "link_reliability",
        "ricci_curvature_backbone",
    }
    listed = _method_rows().keys() | shared
    assert not {n for m in _SCORERS for n in _methods(m)} - listed


def test_comparison_table_says_which_methods_take_directed_graphs():
    undirected = nx.Graph([(0, 1, {"weight": 2}), (1, 2, {"weight": 1})])
    wrong = {}
    for module in _SCORERS:
        for name in _methods(module):
            row = _method_rows().get(name)
            if row is None:
                continue
            directed = "yes" if _accepts_directed(module, name) else "no"
            try:
                getattr(nb, name)(undirected, **_REQUIRED.get(name, {}))
            except nx.NetworkXNotImplemented:
                directed = "only"
            except nx.NetworkXError:
                pass  # a required argument that does not fit this graph
            if row[2] != directed:
                wrong[name] = (row[2], directed)
    assert not wrong, f"(table, library): {wrong}"


def _two_mode_lists():
    """``{method: "yes", "option" or "no"}`` from the page on two-mode networks."""
    path = DOCS / "tutorials" / "bipartite_backbone.rst"
    if not path.exists():
        pytest.skip("docs not available")
    text = path.read_text(encoding="utf-8").split("\nWhich methods work\n~~~", 1)[1]
    rest, no = text.split("\nEdges without weights\n~~~")[0].split(
        "**These do not work without a projection:**"
    )
    yes, option = rest.split("**These need to know the two kinds.**")
    listed = {}
    for answer, part in (("yes", yes), ("option", option), ("no", no)):
        for name in re.findall(r"~nx_backbone\.(\w+)", part.split("\nMarotta")[0]):
            assert name not in listed, name
            listed[name] = answer
    return listed


def test_page_says_which_methods_work_with_two_kinds_of_nodes():
    B = nx.Graph()  # three groups of people with their events, and a few bridges
    for g in range(3):
        people = [f"p{g}{i}" for i in range(4)]
        events = [f"e{g}{i}" for i in range(3 + g)]
        B.add_nodes_from(people, bipartite=0)
        B.add_nodes_from(events, bipartite=1)
        for i, p in enumerate(people):
            for j, e in enumerate(events):
                if (i + j) % 4:
                    B.add_edge(p, e, weight=1 + (3 * i + 5 * j + g) ** 2 % 11)
    B.add_weighted_edges_from([("p00", "e11", 1), ("p10", "e21", 2), ("p20", "e01", 1)])
    settings = _REQUIRED | {  # settings that drop something here
        "global_threshold_filter": {"threshold": 5},
        "node_degree_filter": {"min_degree": 4},
    }
    wrong = {}
    listed = _two_mode_lists()
    assert listed.keys() == {n for m in _SCORERS for n in _methods(m)}
    for name, answer in listed.items():
        method = getattr(nb, name)
        arguments = inspect.signature(method).parameters
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            try:
                H = method(B, **settings.get(name, {}))
            except nx.NetworkXNotImplemented:
                works = "no"
            else:
                new = {k for *_, d in H.edges(data=True) for k in d} - {"weight"}
                same = H.size() == B.size() and all(
                    len(set(nx.get_edge_attributes(H, k).values())) == 1 for k in new
                )
                works = "no" if same or caught else "yes"
        for option in ("sides", "groups"):
            if option in arguments and "only" not in arguments:
                works = "option"
        if name == "triangulated_maximally_filtered_graph":
            works = "no"  # it runs, but there are no triangles to build with
        if answer != works:
            wrong[name] = (answer, works, [str(w.message) for w in caught])
    assert not wrong, f"(page, library): {wrong}"


def test_comparison_table_says_which_methods_keep_a_network_connected():
    G = nx.barabasi_albert_graph(30, 3, seed=1)
    for i, (u, v) in enumerate(sorted(G.edges())):
        G[u][v]["weight"] = 1 + i % 7
    for name in [n for n, row in _method_rows().items() if row[-1] == "yes"]:
        H = getattr(nb, name)(G)
        (flag,) = {k for *_, d in H.edges(data=True) for k in d if k.endswith("_keep")}
        assert nx.is_connected(nb.boolean_filter(H, flag)), name


def test_concepts_page_quotes_les_miserables():
    if not DOCS.exists():
        pytest.skip("docs not available")
    text = " ".join((DOCS / "concepts.rst").read_text(encoding="utf-8").split())
    G = nx.les_miserables_graph()
    n, m = G.number_of_nodes(), G.number_of_edges()
    single = sum(w == 1 for *_, w in G.edges(data="weight"))
    assert f"{n} characters" in text and f"It has {m} edges" in text
    assert f"{single} of its edges record a single shared chapter" in text

    scored = nb.disparity_filter(G)
    kept = nb.threshold_filter(scored, "disparity_pvalue", 0.05)
    metric = nb.boolean_filter(nb.metric_backbone(G), "metric_keep")
    groups = nb.jaccard_backbone(G)
    groups = nb.fraction_filter(groups, "jaccard", 0.2, ascending=False)
    assert f"disparity filter keeps {kept.number_of_edges()}." in text
    assert f"metric backbone keeps {metric.number_of_edges()}." in text
    assert f"That is {groups.number_of_edges()} edges." in text
    assert not _edge_set(kept) & _edge_set(groups)
    corrected = nb.threshold_filter(scored, "disparity_pvalue", 0.05, mtc="bh")
    assert corrected.number_of_edges() == 0
    assert f"about {m * 0.05:.0f} edges or more" in text

    def side(u, v):  # the weight, the total and the number of edges of u, and p
        w, s, k = G[u][v]["weight"], G.degree(u, weight="weight"), G.degree(u)
        return w, s, k, (1 - w / s) ** (k - 1)

    w, s, k, p = side("Valjean", "Cosette")
    assert f"has {k} edges with a total weight of {s}" in text
    assert f"a share of {w}/{s} = {w / s:.3f}" in text
    assert f"p = (1 - {w / s:.3f})^{{{k - 1}}} = {p:.4f}`" in text
    assert p == pytest.approx(scored["Valjean"]["Cosette"]["disparity_pvalue"])
    w, s, k, p = side("Cosette", "Valjean")
    assert f"has {k} edges and a total of {s}" in text
    assert f"p = (1 - {w}/{s})^{{{k - 1}}} = {p:.3f}`" in text
    for u, v, end in (
        ("Enjolras", "Courfeyrac", "removed"),
        ("Eponine", "Marius", "kept"),
    ):
        w, s, k, p = side(u, v)
        assert p == pytest.approx(scored[u][v]["disparity_pvalue"])
        assert (p < 0.05) == (end == "kept")
        row = f"{u} and {v} - {w} - {w} of {s}, among {k} edges - {p:.3f} - {end}"
        assert row in text
    p = nb.marginal_likelihood_filter(G)["Enjolras"]["Courfeyrac"]["ml_pvalue"]
    assert f"its p-value is {p:.7f}." in text


def test_every_public_function_is_on_a_page_beyond_the_api():
    if not DOCS.exists():
        pytest.skip("docs not available")
    pages = [DOCS / "concepts.rst", DOCS / "quickstart.rst"]
    pages += sorted((DOCS / "tutorials").glob("*.rst"))
    pages += sorted((DOCS / "user_guide").glob("*.rst"))
    text = "\n".join(p.read_text(encoding="utf-8") for p in pages)
    functions = {}  # an alias is documented by the function that it stands for
    for name in nb.__all__:
        value = getattr(nb, name)
        if inspect.isfunction(value) or hasattr(value, "orig_func"):
            functions.setdefault(value, []).append(name)
    converters = re.compile(r"(from|to)_(xgi|hypernetx|hypergraphx|hat)$")
    missing = [
        names
        for names in functions.values()
        if not any(re.search(rf"\b{n}\b", text) for n in names)
        and not converters.match(names[0])  # named by library on one page
    ]
    assert not missing


def test_directed_page_lists_the_methods_that_take_directed_graphs():
    path = DOCS / "user_guide" / "directed_graphs.rst"
    if not path.exists():
        pytest.skip("docs not available")
    text = path.read_text(encoding="utf-8")
    takes = text.split("Methods that take directed graphs\n---", 1)[1]
    takes, refuses = takes.split("Undirected-only methods\n---", 1)
    refuses = refuses.split("If direction does not matter", 1)[0]
    takes, refuses = (
        set(re.findall(r":func:`~nx_backbone\.(\w+)`", part))
        for part in (takes, refuses)
    )
    accepts = {
        module: {n for n in _methods(module) if _accepts_directed(module, n)}
        for module in (*_SCORERS, "measures")
    }
    assert takes == accepts["structural"] | {"glab_filter"}
    assert refuses == {n for m in _SCORERS for n in _methods(m)} - set().union(
        *accepts.values()
    )
    for module in ("statistical", "hybrid", "measures"):  # "all"
        assert accepts[module] == set(_methods(module)), module


def test_workflow_lists_the_attribute_of_every_method():
    path = DOCS / "user_guide" / "workflow.rst"
    if not path.exists():
        pytest.skip("docs not available")
    K = nx.karate_club_graph()
    B = nx.davis_southern_women_graph()
    women = [n for n, d in B.nodes(data=True) if d["bipartite"] == 0]
    options = _REQUIRED | {
        "s_core_backbone": {"s": 1},
        "edge_collapse_backbone": {"persistent": True},
        "fdsm": {"trials": 20, "seed": 1},
    }
    also = {"transitivity_filter": {"statistic": "closure"}}  # other attributes
    listed, problems = {"sparsify", "local_degree"}, {}  # these two: row of lspar
    unnamed = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.startswith("   :func:`~nx_backbone."):
            continue
        method, attribute, more = next(csv.reader([line], skipinitialspace=True))
        name = re.search(r"~nx_backbone\.(\w+)", method)[1]
        listed.add(name)
        args = (B, women) if name in _methods("bipartite") else (K,)
        given = {"weight", "bipartite", "name", "club", "top", "bottom"}
        try:
            H = getattr(nb, name)(*args, **options.get(name, {}))
        except nx.NetworkXNotImplemented:  # directed graphs only
            H = getattr(nb, name)(_DIRECTED)
        added = set(H.graph).union(*(d for *_, d in H.edges(data=True)))
        added = added.union(*(d for _, d in H.nodes(data=True)))
        if name in also:
            H = getattr(nb, name)(*args, **options.get(name, {}), **also[name])
            added = added.union(*(d for _, d in H.nodes(data=True)))
        named = set(re.findall(r"``([a-z][a-z_]*)``", attribute + more))
        if not named <= added:
            problems[name] = sorted(named - added)
        if added - given - named:
            unnamed[name] = sorted(added - given - named)
    assert not problems, f"attributes that the method does not add: {problems}"
    assert not unnamed, f"attributes that the table does not name: {unnamed}"
    assert not {n for m in _SCORERS for n in _methods(m)} - listed


def test_words():
    assert [_words(n) for n in (0, 6, 19, 20, 34)] == [
        "zero",
        "six",
        "nineteen",
        "twenty",
        "thirty-four",
    ]
    assert _words(34, capitalize=True) == "Thirty-four"


def test_complexity_page_matches_the_docstrings():
    """``user_guide/complexity`` lists every ``_COMPLEXITY`` entry verbatim."""
    path = DOCS / "user_guide" / "complexity.rst"
    if not path.exists():
        pytest.skip("docs not available")
    row = r"   \* - ``(\w+)``\n     - ``(.*)``\n     - ``(.*)``\n     -(.*)\n"
    page = {}
    for name, time, space, notes in re.findall(row, path.read_text(encoding="utf-8")):
        assert name not in page, f"{name} is listed twice"
        page[name] = (time, space, notes.replace("\\", "").strip())

    registry = {}
    for info in pkgutil.iter_modules(nb.__path__):
        module = importlib.import_module(f"nx_backbone.{info.name}")
        for name, spec in getattr(module, "_COMPLEXITY", {}).items():
            registry[name] = (spec["time"], spec["space"], spec.get("notes", ""))
    changed = {
        name: (page.get(name), registry.get(name))
        for name in page.keys() | registry.keys()
        if page.get(name) != registry.get(name)
    }
    assert not changed, f"(page, registry): {changed}"


def test_docstrings_state_the_complexity_at_most_once():
    twice = [
        name
        for name in nb.__all__
        if (getattr(nb, name).__doc__ or "").count("complexity estimate is") > 1
    ]
    assert not twice


def test_proximity_page_states_the_overlap_with_weights():
    path = DOCS / "tutorials" / "proximity_scoring.rst"
    if not path.exists():
        pytest.skip("docs not available")
    G = nx.les_miserables_graph()
    plain, weighted = (
        nb.fraction_filter(
            nb.cosine_backbone(G, weight=weight), "cosine", 0.3, ascending=False
        )
        for weight in (None, "weight")
    )
    same = sum(plain.has_edge(u, v) for u, v in weighted.edges())
    stated = f"have {same} of {plain.number_of_edges()} edges in common"
    assert weighted.number_of_edges() == plain.number_of_edges()
    assert stated in " ".join(path.read_text(encoding="utf-8").split())
