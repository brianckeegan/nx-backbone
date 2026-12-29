"""Significance tests on undirected graphs with two kinds of nodes (#355, #360).

With ``sides=`` (or ``groups=``) the null joins only nodes of different kinds, so the
results equal those of the graph whose edges all go from one kind to the other.
"""

import re
import textwrap
import warnings
from pathlib import Path

import networkx as nx
import pytest

import nx_backbone as nb

np = pytest.importorskip("numpy")
pytest.importorskip("scipy")

METHODS = {
    "marginal_likelihood_filter": ("ml_pvalue", "sides"),
    "noise_corrected_filter": ("nc_pvalue", "sides"),
    "hypergeometric_filter": ("hypergeometric_pvalue", "groups"),
}
SIZES = (60, 40)


def _network(seed, planted=0, events=6000):
    """People and events, directed, and the edges that were made heavier."""
    rng = np.random.default_rng([seed, planted])
    a, b = (rng.lognormal(0, 0.8, n) for n in SIZES)
    p = np.outer(a / a.sum(), b / b.sum())
    counts = rng.multinomial(events, p.ravel()).reshape(SIZES)
    heavier = set()
    for k in rng.choice(p.size, planted, replace=False):
        i, j = divmod(int(k), SIZES[1])
        counts[i, j] += int(np.ceil(3 * np.sqrt(p[i, j] * events) + 5))
        heavier.add((f"p{i}", f"e{j}"))
    D = nx.DiGraph()
    D.add_nodes_from((f"p{i}" for i in range(SIZES[0])), bipartite=0)
    D.add_nodes_from((f"e{j}" for j in range(SIZES[1])), bipartite=1)
    for i, j in zip(*np.nonzero(counts), strict=True):
        D.add_edge(f"p{i}", f"e{j}", weight=int(counts[i, j]))
    return D, heavier


def _ordered(G):
    return {(u, v) if u[0] == "p" else (v, u) for u, v in G.edges}


@pytest.mark.parametrize("signed", [False, True])
@pytest.mark.parametrize("missing", [False, True])
@pytest.mark.parametrize("name", METHODS)
def test_equals_the_graph_with_directed_edges(name, missing, signed):
    _, argument = METHODS[name]
    D, _ = _network(0, planted=5, events=800)
    kwargs = {"signed": signed}
    if name == "hypergeometric_filter":
        kwargs["self_loops"] = True
    H = getattr(nb, name)(
        D.to_undirected(), missing_as_zero=missing, **{argument: "bipartite"}, **kwargs
    )
    expected = getattr(nb, name)(D, **kwargs)
    # The hypergeometric urn of an undirected graph holds every pair in both orders,
    # which is a slightly larger population to draw from. The difference shrinks with
    # the number of events: at most 1e-4 with 800, and 2e-5 with 6,000.
    rel = 0.06 if name == "hypergeometric_filter" else 1e-9
    # Only pairs of different kinds are tested.
    if name != "hypergeometric_filter":
        assert H.number_of_edges() == (SIZES[0] * SIZES[1] if missing else D.size())
    for u, v, data in expected.edges(data=True):
        for k, value in data.items():
            assert H.edges[u, v][k] == pytest.approx(value, rel=rel, abs=1e-300), k


@pytest.mark.parametrize("name", METHODS)
def test_false_edges(name):
    key, argument = METHODS[name]
    wrong = {False: [], True: []}
    found = []
    pairs = SIZES[0] * SIZES[1]
    for seed in range(8):
        D, heavier = _network(seed, planted=40)
        G = D.to_undirected()
        for right in (False, True):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                H = getattr(nb, name)(G, **({argument: "bipartite"} if right else {}))
            kept = _ordered(nb.threshold_filter(H, key, 0.05, mtc="bh", n_tests=pairs))
            wrong[right].append(len(kept - heavier) / len(kept))
        found.append(len(kept & heavier) / len(heavier))
    # The docstring says 65%, 1% and 88%.
    assert np.mean(wrong[False]) > 0.6
    assert np.mean(wrong[True]) < 0.03
    assert np.mean(found) == pytest.approx(0.88, abs=0.03)


@pytest.mark.parametrize("name", METHODS)
def test_warns_if_the_kinds_are_marked(name):
    _, argument = METHODS[name]
    method = getattr(nb, name)
    G = nx.Graph()
    G.add_nodes_from("ab", bipartite=0)
    G.add_nodes_from("xy", bipartite=1)
    G.add_weighted_edges_from([("a", "x", 3), ("a", "y", 1), ("b", "x", 2)])
    with pytest.warns(UserWarning, match=f"{argument}='bipartite'"):
        method(G)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        method(G, **{argument: "bipartite"})
        method(nx.DiGraph([("a", "x", {"weight": 3})]))
        H = G.copy()
        H.add_edge("a", "b", weight=1)  # not two-mode
        method(H)
        H = G.copy()
        del H.nodes["a"]["bipartite"]  # not marked
        method(H)


@pytest.mark.parametrize("name", list(METHODS)[:2])
def test_sides_as_nodes_and_errors(name):
    method = getattr(nb, name)
    D, _ = _network(1, events=200)
    G = D.to_undirected()
    people = [v for v in G if v[0] == "p"]
    by_name = method(G, sides="bipartite")
    for nodes in (people, set(G) - set(people)):
        assert dict(method(G, sides=nodes).edges) == dict(by_name.edges)
    with pytest.raises(nx.NetworkXError, match="undirected"):
        method(D, sides="bipartite")
    with pytest.raises(nx.NetworkXError, match="same kind"):
        method(G, sides=people[1:])
    with pytest.raises(nx.NetworkXError, match="no 'kind' attribute"):
        method(G, sides="kind")
    with pytest.raises(ValueError, match="not a node"):
        method(G, sides=["nobody"])
    G.nodes[people[0]]["bipartite"] = 2
    with pytest.raises(ValueError, match="two values"):
        method(G, sides="bipartite")


def _distance(u, v):
    """A covariate that has no value for two nodes of the same kind."""
    assert u[0] != v[0]
    person, event = sorted((u, v), reverse=True)
    return (int(person[1:]) * 7 + int(event[1:]) * 3) % 11 / 10


#: Filters whose fit has to know the two kinds, and their arguments.
FITTED = {
    "ecm_filter": ("ecm_pvalue", {}),
    "covariate_filter": ("covariate_pvalue", {"covariates": {"d": _distance}}),
}


@pytest.mark.parametrize("signed", [False, True])
@pytest.mark.parametrize("name", FITTED)
def test_fitted_nulls_equal_the_graph_with_directed_edges(name, signed):
    _, kwargs = FITTED[name]
    D, _ = _network(0, planted=5, events=800)
    # Edges stored in both orders: which node comes first must not matter.
    G = nx.Graph()
    G.add_nodes_from(reversed(list(D.nodes(data=True))))
    G.add_edges_from((v, u, d) for u, v, d in D.edges(data=True))
    method = getattr(nb, name)
    H = method(G, sides="bipartite", signed=signed, missing_as_zero=True, **kwargs)
    assert H.number_of_edges() == SIZES[0] * SIZES[1]
    if kwargs:
        kwargs = {
            "covariates": {"d": lambda u, v: 0 if u[0] == v[0] else _distance(u, v)}
        }
    expected = method(D, signed=signed, missing_as_zero=True, **kwargs)
    for u, v in ((f"p{i}", f"e{j}") for i in range(SIZES[0]) for j in range(SIZES[1])):
        for k, value in expected.edges[u, v].items():
            assert H.edges[u, v][k] == pytest.approx(value, rel=1e-5, abs=1e-9), k


def test_false_and_found_edges_of_fitted_nulls():
    false = {False: [], True: []}
    found = {False: [], True: []}
    for seed in range(8):
        quiet = _network(seed, events=800)[0].to_undirected()
        D, heavier = _network(seed, planted=40)
        for right in (False, True):
            sides = {"sides": "bipartite"} if right else {}
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                H = nb.ecm_filter(quiet, **sides)
                K = nb.covariate_filter(D.to_undirected(), {}, **sides)
            false[right].append(
                np.mean([p < 0.05 for *_, p in H.edges(data="ecm_pvalue")])
            )
            kept = nb.threshold_filter(
                K, "covariate_pvalue", 0.05, mtc="bh", n_tests=SIZES[0] * SIZES[1]
            )
            assert _ordered(kept) <= heavier
            found[right].append(len(_ordered(kept)) / len(heavier))
    # The docstrings say 14% and 6%, and 10% and 65%.
    assert np.mean(false[False]) == pytest.approx(0.14, abs=0.02)
    assert np.mean(false[True]) == pytest.approx(0.06, abs=0.02)
    assert np.mean(found[False]) == pytest.approx(0.10, abs=0.03)
    assert np.mean(found[True]) == pytest.approx(0.65, abs=0.03)


@pytest.mark.parametrize("name", FITTED)
def test_fitted_nulls_warn_and_check(name):
    _, kwargs = FITTED[name]
    G = _network(2, events=800)[0].to_undirected()
    if kwargs:
        kwargs = {"covariates": {}}
    with pytest.warns(UserWarning, match="sides='bipartite'"):
        getattr(nb, name)(G, **kwargs)
    with pytest.raises(nx.NetworkXError, match="same kind"):
        getattr(nb, name)(G, sides=["p0"], **kwargs)

    def same_kind(H):
        return sum(u[0] == v[0] for u, v in H.edges)

    options = {"statistics": ["edges", same_kind], "n_simulations": 19, "seed": 1}
    kwargs = FITTED[name][1]
    fit = nb.check_null(G, name, sides="bipartite", **kwargs, **options)
    assert fit["same_kind"]["high"] == 0
    assert fit["edges"]["low"] <= fit["edges"]["observed"] <= fit["edges"]["high"]
    text = nb.describe_backbone(name, alpha=0.05, sides="bipartite")
    assert "two kinds of nodes" in text and "sides" not in text


def test_covariates_of_two_kinds_as_mapping_and_table():
    G = _network(1, events=800)[0].to_undirected()
    nodes = list(G)
    cross = {(u, v): _distance(u, v) for u in nodes for v in nodes if u[0] > v[0]}
    table = np.full((len(nodes),) * 2, np.nan)
    for (u, v), x in cross.items():
        i, j = nodes.index(u), nodes.index(v)
        table[i, j] = table[j, i] = x
    first, *others = (
        dict(nb.covariate_filter(G, {"d": x}, sides="bipartite").edges)
        for x in (_distance, cross, table)
    )
    assert all(other == first for other in others)
    del cross["p0", "e0"]
    with pytest.raises(ValueError, match="no value for 1 pairs"):
        nb.covariate_filter(G, {"d": cross}, sides="bipartite")


def test_edges_without_weight_left():
    G = nx.Graph()
    G.add_nodes_from("ab", bipartite=0)
    G.add_nodes_from("xyz", bipartite=1)
    H = nb.marginal_likelihood_filter(G, sides="bipartite", missing_as_zero=True)
    assert H.number_of_edges() == 6


def test_check_null_joins_different_kinds():
    D, _ = _network(2)
    G = D.to_undirected()

    def same_kind(H):
        return sum(u[0] == v[0] for u, v in H.edges)

    kwargs = {"statistics": ["edges", same_kind], "n_simulations": 39, "seed": 1}
    right = nb.check_null(G, sides="bipartite", **kwargs)
    assert right["same_kind"]["high"] == 0
    assert right["edges"]["pvalue"] > 0.05
    with pytest.warns(UserWarning, match="two kinds"):
        wrong = nb.check_null(G, **kwargs)
    assert wrong["same_kind"]["low"] > 0
    assert wrong["edges"]["pvalue"] <= 0.05


def test_report_says_so():
    text = nb.describe_backbone(
        "marginal_likelihood_filter", alpha=0.05, sides="bipartite"
    )
    assert "two kinds of nodes" in text
    assert "sides" not in text


def _page_blocks(start, end):
    """The code on the page about two-mode networks between two headings."""
    page = Path(__file__).resolve().parents[1] / "docs/tutorials/bipartite_backbone.rst"
    if not page.exists():
        pytest.skip("docs not available")
    text = page.read_text(encoding="utf-8").split(f"\n{start}\n")[1]
    text = text.split(f"\n{end}\n")[0]
    return re.findall(r"::\n\n((?:    .*\n|\n)+)", text)


def _table():
    """The page's table of how many nodes of each kind stay."""
    page = Path(__file__).resolve().parents[1] / "docs/tutorials/bipartite_backbone.rst"
    text = page.read_text(encoding="utf-8").split("**The methods keep different")[1]
    return text.split("The first two drop")[0]


@pytest.mark.parametrize(
    ("start", "end", "printed"),
    [
        ("From general to specific: a hierarchy", "Edges with weights", 1),
        ("Edges without weights", "References", 7),
    ],
)
def test_page_prints_what_it_says(start, end, printed, capsys):
    code = textwrap.dedent("".join(_page_blocks(start, end)))
    exec(code, {"nb": nb, "nx": nx})
    stated = re.findall(r"^print\(.*\)   # (.*)$", code, re.MULTILINE)
    assert capsys.readouterr().out.split("\n")[:-1] == stated
    assert len(stated) == printed


def test_page_example(capsys):
    first, view, compare, second, check = _page_blocks(
        "Edges with weights", "Edges without weights"
    )
    space = {"nb": nb}
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for block in (first, view, compare, second):
            code = textwrap.dedent(block)
            if block is compare:
                capsys.readouterr()  # what the blocks before it printed
                exec(code, space)
                printed = capsys.readouterr().out.replace(" ", "\n").split("\n")
                numbers = [int(x) for x in printed if x.isdigit()]
                assert numbers == [
                    int(x.replace(",", ""))
                    for x in re.findall(r"^     - ([\d,]+)$", _table(), re.MULTILINE)
                ]
                continue
            exec(code, space)
            stated = int(re.search(r"\)   # (\d+)$", code, re.MULTILINE)[1])
            assert space["backbone"].number_of_edges() == stated
            assert nx.is_bipartite(space["backbone"])
        exec(
            textwrap.dedent(check).replace("seed=1", "seed=1, n_simulations=19"), space
        )
    fit = space["fit"]["max_weight"]
    assert fit["observed"] == 308
    assert fit["median"] == pytest.approx(72, abs=4)


def test_zscore_is_right_without_sides():
    D, _ = _network(3, events=300)
    G = D.to_undirected()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        H = nb.noise_corrected_filter(G, method="zscore")
        right = nb.noise_corrected_filter(G, method="zscore", sides="bipartite")
    assert dict(H.edges) == dict(right.edges)
