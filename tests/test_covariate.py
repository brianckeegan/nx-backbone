"""Tests for ``covariate_filter``.

The oracle for the fit is a Poisson regression written independently of the
implementation: an explicit design matrix with a dummy variable per node and
one row per pair, solved by iteratively reweighted least squares.  The
dispersion is checked on a grid of SciPy's negative binomial likelihood.
"""

import math
import warnings
from functools import partial

import networkx as nx
import numpy as np
import pytest
from scipy import stats

import nx_backbone as nb

ATTR = "covariate_pvalue"


def _pairs(n, directed):
    return [
        (u, v) for u in range(n) for v in range(n) if (u != v if directed else u < v)
    ]


def _spatial(rng, n, strength, *, phi=0.0, directed=False, special=0.0):
    """Counts that decay with distance; returns the graph, distances, special pairs.

    *strength* is the mean (out-)strength; a share *special* of the pairs has 4
    times its expected weight, and counts have variance ``mu + phi * mu**2``.
    """
    position = rng.random((n, 2))
    distance = np.hypot(*(position[:, None] - position[None]).transpose(2, 0, 1))
    out = rng.lognormal(0.0, 0.7, n)
    into = rng.lognormal(0.0, 0.7, n) if directed else out
    pairs = _pairs(n, directed)
    mean = np.array(
        [out[u] * into[v] * math.exp(-4 * distance[u, v]) for u, v in pairs]
    )
    mean *= strength * n / (1 if directed else 2) / mean.sum()
    chosen = rng.permutation(len(pairs)) < round(special * len(pairs))
    mean = np.where(chosen, 4 * mean, mean)
    if phi:
        mean = mean * rng.gamma(1 / phi, phi, len(mean))
    G = nx.empty_graph(n, create_using=nx.DiGraph if directed else nx.Graph)
    counts = rng.poisson(mean).tolist()
    G.add_weighted_edges_from(
        (u, v, w) for (u, v), w in zip(pairs, counts, strict=True) if w
    )
    return G, distance, {p for p, c in zip(pairs, chosen, strict=True) if c}


def _regression(G, tables):
    """Independent fit: ``({pair: mean}, coefficients)``."""
    n, directed = len(G), G.is_directed()
    pairs = _pairs(n, directed)
    y = np.array([G[u][v]["weight"] if G.has_edge(u, v) else 0.0 for u, v in pairs])
    X = np.zeros((len(pairs), n + (n if directed else 0) + len(tables)))
    for row, (u, v) in enumerate(pairs):
        X[row, u] += 1
        X[row, v + (n if directed else 0)] += 1
        X[row, X.shape[1] - len(tables) :] = [x[u, v] for x in tables]
    mu = y + 0.5
    eta = np.log(mu)
    for _ in range(60):
        z = eta + (y - mu) / mu
        root = np.sqrt(mu)
        beta = np.linalg.lstsq(X * root[:, None], z * root, rcond=1e-10)[0]
        eta = X @ beta
        mu = np.exp(eta)
    return dict(zip(pairs, mu, strict=True)), beta[-len(tables) :] if tables else []


@pytest.mark.parametrize("directed", [False, True])
def test_fit_is_the_poisson_regression(directed):
    rng = np.random.default_rng(1)
    G, distance, _ = _spatial(rng, 14, 40, phi=0.8, directed=directed)
    other = rng.random((14, 14))
    other = other if directed else other + other.T
    for tables in ([], [distance], [distance, other]):
        names = ["distance", "other"][: len(tables)]
        covariates = dict(zip(names, tables, strict=True))
        H = nb.covariate_filter(G, covariates, missing_as_zero=True)
        means, beta = _regression(G, tables)
        got = {(u, v): e for u, v, e in H.edges(data="covariate_expected")}
        assert got == pytest.approx(means, rel=1e-5)
        fitted = H.graph["covariate_coefficients"]
        assert list(fitted) == names
        assert list(fitted.values()) == pytest.approx(list(beta), rel=1e-5)

        # What the fit holds in place: strengths and covariate totals.
        views = ["in_degree", "out_degree"] if directed else ["degree"]
        for view in views:
            expected = dict(getattr(H, view)(weight="covariate_expected"))
            assert expected == pytest.approx(dict(getattr(G, view)(weight="weight")))
        for x in tables:
            total = sum(x[u, v] * e for (u, v), e in got.items())
            seen = sum(x[u, v] * w for u, v, w in G.edges(data="weight"))
            assert total == pytest.approx(seen)

        # Dispersion: the best point of a fine grid; then the tails.
        y = [d["weight"] for *_, d in H.edges(data=True)]
        mu = [d["covariate_expected"] for *_, d in H.edges(data=True)]
        grid = np.geomspace(1e-3, 10, 2000)
        likelihood = [
            stats.nbinom.logpmf(y, 1 / phi, 1 / (1 + phi * np.array(mu))).sum()
            for phi in grid
        ]
        phi = H.graph["covariate_dispersion"]
        assert phi == pytest.approx(grid[int(np.argmax(likelihood))], rel=0.01)
        law = stats.nbinom(1 / phi, 1 / (1 + phi * np.array(mu)))
        got_p = [d[ATTR] for *_, d in H.edges(data=True)]
        assert got_p == pytest.approx(law.sf(np.array(y) - 1), rel=1e-6)

    with pytest.warns(UserWarning, match="vary more than Poisson"):
        P = nb.covariate_filter(G, covariates, family="poisson", signed=True)
    assert P.graph["covariate_dispersion"] == 0.0
    for *_, d in P.edges(data=True):
        mu, w = d["covariate_expected"], d["weight"]
        hi, lo = stats.poisson.sf(w - 1, mu), stats.poisson.cdf(w, mu)
        assert d[ATTR] == pytest.approx(min(1, 2 * min(hi, lo)), rel=1e-9)
        assert d["sign"] == (1 if hi < lo else -1)


def test_without_covariates_it_is_the_null_of_the_strengths():
    # The hypergeometric filter fits the same means without self-pairs.
    for G in (nx.les_miserables_graph(), nx.karate_club_graph()):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            H = nb.covariate_filter(G, {}, family="poisson")
        K = nb.hypergeometric_filter(G)
        gap = [
            abs(H[u][v][ATTR] - K[u][v]["hypergeometric_pvalue"]) for u, v in G.edges
        ]
        assert max(gap) < 0.003
    # One "same group" covariate and two groups: the block totals are margins.
    club = G.nodes(data="club")
    with pytest.warns(UserWarning, match="vary more"):
        H = nb.covariate_filter(
            G, {"same": lambda u, v: club[u] == club[v]}, family="poisson"
        )
    K = nb.hypergeometric_filter(G, groups="club")
    gap = [abs(H[u][v][ATTR] - K[u][v]["hypergeometric_pvalue"]) for u, v in G.edges]
    assert max(gap) < 0.01


def test_every_form_of_a_covariate_agrees():
    pd = pytest.importorskip("pandas")
    rng = np.random.default_rng(3)
    for directed in (False, True):
        A, x, _ = _spatial(rng, 9, 20, directed=directed)
        if directed:
            x = x + rng.random((9, 9)) * 0.3
        labels = ["b", 3, ("t", 1), "a", 0, 2.5, "z", "10", 10]  # mixed types
        G = nx.relabel_nodes(A, dict(enumerate(labels)))
        at = {v: i for i, v in enumerate(labels)}
        order = [at[v] for v in G]
        frame = pd.DataFrame(x, labels, labels).iloc[::-1, ::-1]
        table = {
            (u, v): x[at[u], at[v]]
            for u in labels
            for v in labels
            if (at[u] != at[v] if directed else at[u] > at[v])
        }
        forms = {
            "function": lambda u, v, at=at, x=x: x[at[u], at[v]],
            "mapping": table,
            "DataFrame": frame,
            "array": x[np.ix_(order, order)],
        }
        first, *rest = (
            nx.get_edge_attributes(nb.covariate_filter(G, {"x": f}), ATTR)
            for f in forms.values()
        )
        for other in rest:
            assert other == first
        # check_null sorts the nodes, so it must reorder an array too.
        checks = [
            nb.check_null(G, "covariate_filter", 3, seed=1, covariates={"x": f})
            for f in forms.values()
        ]
        assert checks.count(checks[0]) == len(checks)


def test_incomplete_covariates_raise():
    G = nx.karate_club_graph()
    n = len(G)
    x = np.add.outer(np.arange(n), np.arange(n)) % 7.0
    on_edges = dict.fromkeys(G.edges, 1.0)
    holes = np.where(nx.to_numpy_array(G) > 0, x, np.nan)
    for value, error, match in [
        ("distance", TypeError, "no value for the pairs without an edge"),
        (on_edges, ValueError, "no value for 483 pairs of nodes"),
        (holes, ValueError, "not finite for 966 ordered pairs"),
        (x[:-1], ValueError, "shape"),
        (np.triu(x), ValueError, "differs between"),
        (lambda u, v: 3.0, ValueError, "cannot be told apart"),
        (lambda u, v: u**2 + v**2, ValueError, "cannot be told apart"),
    ]:
        for graph in (G, nx.empty_graph(n)):
            if match == "cannot be told apart" and not graph.size():
                continue
            with pytest.raises(error, match=match):
                nb.covariate_filter(graph, {"x": value})
    pd = pytest.importorskip("pandas")
    with pytest.raises(ValueError, match="no row or no column for node 33"):
        nb.covariate_filter(G, {"x": pd.DataFrame(x).iloc[:-1, :-1]})
    with pytest.raises(ValueError, match="'twice' cannot be told apart"):
        nb.covariate_filter(G, {"x": x, "twice": 2 * x + 1})
    with pytest.raises(TypeError, match="covariates must be a mapping"):
        nb.covariate_filter(G, x)
    with pytest.raises(ValueError, match="family must be"):
        nb.covariate_filter(G, {}, family="normal")


def test_awkward_graphs():
    distance = {"d": lambda u, v: abs(len(str(u)) - len(str(v)))}
    # Nothing to fit, stars (whose fit is a limit), two components, isolates,
    # and self-loops, which are ignored.
    assert nb.covariate_filter(nx.Graph(), distance).size() == 0
    loop = nx.Graph([(0, 0, {"weight": 4})])
    assert nb.covariate_filter(loop, {})[0][0][ATTR] == 1.0
    star = nx.star_graph(6)
    nx.set_edge_attributes(star, 5, "weight")
    H = nb.covariate_filter(star, {}, family="poisson")
    assert [e for *_, e in H.edges(data="covariate_expected")] == pytest.approx([5] * 6)
    G = nx.Graph()
    G.add_weighted_edges_from([(0, 1, 9), (1, 2, 2), (0, 2, 4), ("x", "y", 3)])
    G.add_node("alone")
    plain = nb.covariate_filter(G, {}, signed=True, missing_as_zero=True)
    assert plain["alone"][0][ATTR] == 1.0
    assert plain["alone"][0]["covariate_expected"] == 0.0
    G.add_edge(0, 0, weight=50)
    looped = nb.covariate_filter(G, {}, signed=True, missing_as_zero=True)
    assert looped[0][0][ATTR] == 1.0
    looped.remove_edge(0, 0)
    assert nx.utils.graphs_equal(plain, looped)
    # A covariate that separates linked from unlinked pairs perfectly.
    apart = {"apart": lambda u, v: isinstance(u, str) != isinstance(v, str)}
    H = nb.covariate_filter(G, apart, missing_as_zero=True)
    assert H.graph["covariate_coefficients"]["apart"] < -5
    assert H[0]["x"]["covariate_expected"] < 1e-3


def test_calibration_over_all_pairs_and_over_edges():
    # Nothing to find, refitted, with an irrelevant covariate.  The rates over
    # all pairs hold.  Over the edges of a sparse graph they cannot: see the
    # Notes, which quote these numbers from larger runs.
    rng = np.random.default_rng(4)
    for n, strength, phi, directed in [
        (60, 200, 0.0, False),
        (60, 200, 0.5, False),
        (60, 200, 0.5, True),
        (150, 5, 0.0, False),
    ]:
        rows = []
        for _ in range(4):
            G, distance, _ = _spatial(rng, n, strength, phi=phi, directed=directed)
            noise = rng.random((n, n))
            covariates = {"distance": distance, "noise": noise + noise.T}
            tests = len(_pairs(n, directed))
            H = nb.covariate_filter(G, covariates)
            hits = sum(p <= 0.05 for *_, p in H.edges(data=ATTR))
            kept = nb.threshold_filter(H, ATTR, 0.05, mtc="bh", n_tests=tests)
            strong = nb.disparity_filter(G).edges(data="disparity_pvalue")
            rows.append(
                [
                    hits / tests,
                    hits / G.size(),
                    kept.size(),
                    sum(p <= 0.05 for *_, p in strong) / G.size(),
                    H.graph["covariate_coefficients"]["distance"],
                ]
            )
        over_pairs, over_edges, corrected, disparity, slope = np.mean(rows, axis=0)
        case = (n, strength, phi, directed)
        assert 0.005 < over_pairs < 0.05, case
        assert corrected <= 0.25, case
        assert slope == pytest.approx(-4, abs=0.4), case
        if strength == 5:
            assert over_edges == pytest.approx(0.34, abs=0.05)
            assert disparity < 0.01


def test_poisson_family_is_anti_conservative_for_bursty_counts():
    # Negative control, and what check_null shows about it.
    G, distance, _ = _spatial(np.random.default_rng(5), 80, 200, phi=0.5)
    covariates = {"distance": distance}
    rates, edges = {}, {}
    for family in ("negative_binomial", "poisson"):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            H = nb.covariate_filter(G, covariates, family=family)
        rates[family] = sum(p <= 0.05 for *_, p in H.edges(data=ATTR)) / math.comb(
            80, 2
        )
        edges[family] = nb.check_null(
            G,
            "covariate_filter",
            40,
            ["edges"],
            seed=0,
            covariates=covariates,
            family=family,
        )["edges"]
    assert rates["negative_binomial"] < 0.05 < 0.06 < rates["poisson"]
    assert edges["negative_binomial"]["low"] < edges["negative_binomial"]["observed"]
    assert edges["poisson"]["observed"] < edges["poisson"]["low"]
    # Poisson counts do not warn.
    G, distance, _ = _spatial(np.random.default_rng(6), 80, 200)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        nb.covariate_filter(G, {"distance": distance}, family="poisson")


def test_table_of_the_docstring():
    # Edges at or below 0.05, among ordinary pairs and among special ones.
    quoted = {
        "disparity_filter": (0.07, 0.32),
        "marginal_likelihood_filter": (0.14, 0.51),
        "covariate_filter": (0.03, 0.61),
    }
    rng = np.random.default_rng(7)
    rows = {name: [] for name in quoted}
    for _ in range(4):
        G, distance, special = _spatial(rng, 100, 200, special=0.03)
        for name in quoted:
            args = ({"distance": distance},) if name == "covariate_filter" else ()
            H = getattr(nb, name)(G, *args)
            (score,) = {k for *_, d in H.edges(data=True) for k in d if "pvalue" in k}
            hits = [(p <= 0.05, (u, v) in special) for u, v, p in H.edges(data=score)]
            rows[name].append(
                [
                    np.mean([hit for hit, s in hits if s is side])
                    for side in (False, True)
                ]
            )
    for name, (noise, found) in quoted.items():
        got = np.mean(rows[name], axis=0)
        assert got[0] == pytest.approx(noise, abs=0.015), name
        assert got[1] == pytest.approx(found, abs=0.08), name


def test_temporal_functions_refuse_unlabeled_arrays():
    # Two identical snapshots that list their nodes in opposite orders.
    G, *_ = _spatial(np.random.default_rng(4), 14, 6.0)
    R = nx.Graph()
    R.add_nodes_from(reversed(list(G)))
    R.add_edges_from(G.edges(data=True))
    S, nodes = {0: G, 1: R}, list(G)
    array = {"far": np.array([[abs(u - v) for v in nodes] for u in nodes])}
    for func, kwargs in (
        (nb.backbone_stability, {"threshold": 0.05}),
        (nb.kalman_backbone, {"discrete": "raw"}),
        (nb.edge_persistence_hmm, {"observe": "keep", "threshold": 0.05}),
    ):
        for method, extra in (
            ("covariate_filter", {"covariates": array}),
            (partial(nb.covariate_filter, covariates=array), {}),
        ):
            with pytest.raises(TypeError, match="without node labels"):
                func(S, method=method, **kwargs, **extra)
    # A function names its nodes, so both snapshots keep the same edges.
    H = nb.backbone_stability(
        S,
        "covariate_filter",
        threshold=0.05,
        covariates={"far": lambda u, v: abs(u - v)},
    )
    assert {d["stability"] for *_, d in H.edges(data=True)} <= {0.0, 1.0}


def test_description():
    G = nx.karate_club_graph()
    covariates = {"same club": lambda u, v: G.nodes[u]["club"] == G.nodes[v]["club"]}
    H = nb.covariate_filter(G, covariates)
    B = nb.threshold_filter(H, ATTR, 0.05)
    text = nb.describe_backbone(
        "covariate_filter", alpha=0.05, original=G, backbone=B, covariates=covariates
    )
    assert "The model had the covariate same club." in text
    assert "one dispersion estimated from all pairs of nodes (phi = 2.06)" in text
    assert "Santos Silva & Tenreyro, 2006" in text
    assert "Other parameters" not in text
    text = nb.describe_backbone("covariate_filter", covariates={}, family="poisson")
    assert "Poisson distributed" in text
    assert "The model had" not in text


def test_graph_without_edges_has_the_documented_attributes():
    H = nb.covariate_filter(nx.empty_graph(3), {"distance": lambda u, v: abs(u - v)})
    assert H.graph["covariate_coefficients"] == {"distance": 0.0}
    assert H.graph["covariate_dispersion"] == 0.0
