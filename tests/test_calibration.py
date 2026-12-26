"""Calibration of null models: under its own null, a p-value is uniform.

A statistical scorer is calibrated when, for weights drawn from the null model
it assumes, its p-values are uniform on [0, 1], so that a threshold *alpha*
rejects a fraction *alpha* of tests.  Each test here simulates weights from a
scorer's null model, collects p-values of **independent endpoint tests**, and
checks them with a Kolmogorov-Smirnov test and the rejection rates at
``alpha = 0.01`` and ``0.05``.

The simulated graphs are disjoint stars: every leaf has degree 1, so it cannot
reject the null and each edge's p-value is the test from its star's center
(see the degree-1 rule in ``disparity_filter``).  Taking one edge per star
makes the samples independent, which the Kolmogorov-Smirnov test assumes.
Seeds are fixed, so the tests are deterministic; the sizes keep each test well
under a second.

Negative controls check that the harness has the power to detect a wrong null
model, and :func:`test_or_rule_is_anti_conservative` documents that combining
two calibrated endpoint tests by their minimum is not calibrated.
"""

import math

import networkx as nx
import pytest

import nx_backbone as nb
from nx_backbone.statistical import _disparity_beta_tails

pytest.importorskip("numpy")
pytest.importorskip("scipy")
import numpy as np
from scipy import stats

ALPHAS = (0.01, 0.05)


def _stars(rng, draw, n_stars=4000, k_range=(2, 12), directed=False):
    """Disjoint stars with weights ``draw(k)``; returns the graph and test edges.

    Star *i* has center ``("c", i)`` and ``k`` leaves ``("l", i, j)``, with
    ``k`` uniform on *k_range*.  The test edge of each star is the one to its
    first leaf.
    """
    G = nx.DiGraph() if directed else nx.Graph()
    tests = []
    for i in range(n_stars):
        k = int(rng.integers(k_range[0], k_range[1] + 1))
        for j, w in enumerate(draw(k)):
            G.add_edge(("c", i), ("l", i, j), weight=float(w))
        tests.append((("c", i), ("l", i, 0)))
    return G, tests


def _pvalues(H, tests, attr="disparity_pvalue"):
    return np.array([H.edges[e][attr] for e in tests])


def _assert_uniform(p, what):
    """KS test and rejection rates of i.i.d. p-values against Uniform(0, 1)."""
    p = np.asarray(p)
    n = len(p)
    ks = stats.kstest(p, "uniform")
    assert ks.pvalue > 0.01, f"{what}: KS D = {ks.statistic:.4f} (p = {ks.pvalue:.2g})"
    for alpha in ALPHAS:
        rate = float(np.mean(p <= alpha))
        se = math.sqrt(alpha * (1 - alpha) / n)
        assert abs(rate - alpha) < 4 * se, (
            f"{what}: P(p <= {alpha}) = {rate:.4f}, expected {alpha} +/- {4 * se:.4f}"
        )


def _gamma(rng, shape, heterogeneous_scale=True):
    """Gamma(shape) weights, with a random scale per star when requested."""

    def draw(k):
        scale = rng.lognormal(0.0, 1.0) if heterogeneous_scale else 1.0
        return rng.gamma(shape, scale, size=k)

    return draw


# ---------------------------------------------------------------------------
# disparity_filter, a = 1: the uniform share null of Serrano et al. (2009)
# ---------------------------------------------------------------------------


def test_disparity_uniform_null_is_calibrated():
    # Exponential weights conditioned on the node strength have uniform
    # spacings as shares: exactly the null of the disparity filter.
    rng = np.random.default_rng(1)
    G, tests = _stars(rng, _gamma(rng, 1.0))
    _assert_uniform(_pvalues(nb.disparity_filter(G), tests), "disparity a=1")


def test_disparity_uniform_null_is_miscalibrated_otherwise():
    # Negative control: Gamma(0.3) weights are more heterogeneous than the
    # uniform null allows, so it rejects too often; Gamma(3) weights are more
    # even, so it rejects too rarely.  The harness must see both.
    for shape, direction in [(0.3, "liberal"), (3.0, "strict")]:
        rng = np.random.default_rng(2)  # each case draws the same as on its own
        G, tests = _stars(rng, _gamma(rng, shape))
        p = _pvalues(nb.disparity_filter(G), tests)
        assert stats.kstest(p, "uniform").pvalue < 1e-6, shape
        rate = np.mean(p <= 0.05)
        assert rate > 0.08 if direction == "liberal" else rate < 0.02, shape


# ---------------------------------------------------------------------------
# disparity_filter, a != 1: symmetric Dirichlet shares, Beta(1/a, (k-1)/a)
# ---------------------------------------------------------------------------


def test_disparity_concentration_null_is_calibrated():
    # i.i.d. Gamma(c) weights (any scale) give symmetric Dirichlet(c) shares,
    # the null of disparity_filter(a=1/c).
    for shape in (0.3, 3.0):
        rng = np.random.default_rng(3)  # each case draws the same as on its own
        G, tests = _stars(rng, _gamma(rng, shape))
        H = nb.disparity_filter(G, a=1 / shape)
        _assert_uniform(_pvalues(H, tests), f"disparity a={1 / shape:g}")


def test_disparity_concentration_null_is_calibrated_directed():
    # Out-stars: each edge is tested from the center's out-links (the leaf
    # has in-degree 1).
    rng = np.random.default_rng(4)
    G, tests = _stars(rng, _gamma(rng, 0.5), directed=True)
    H = nb.disparity_filter(G, a=2.0)
    _assert_uniform(_pvalues(H, tests), "directed disparity a=2")


def test_disparity_fitted_a_is_calibrated():
    # a="ml" fits one parameter to all stars and then tests the same weights;
    # with thousands of profiles the reuse of the data is negligible.
    for shape in (0.3, 1.0, 3.0):
        rng = np.random.default_rng(5)  # each case draws the same as on its own
        G, tests = _stars(rng, _gamma(rng, shape))
        H = nb.disparity_filter(G, a="ml")
        assert H.graph["disparity_a"] == pytest.approx(1 / shape, rel=0.05), shape
        what = f"disparity a='ml' (true a={1 / shape:g})"
        _assert_uniform(_pvalues(H, tests), what)


def test_disparity_fitted_a_is_calibrated_on_random_graphs():
    # Beyond stars: on a G(n, m) graph with i.i.d. Gamma(0.5) weights every
    # node's share profile is symmetric Dirichlet(0.5).  The test from one
    # endpoint of each edge is uniform; the p-values within a node are
    # dependent, hence the looser KS threshold.
    rng = np.random.default_rng(6)
    G = nx.gnm_random_graph(1500, 9000, seed=6)
    G.remove_nodes_from([u for u in list(G) if G.degree(u) < 2])
    for u, v in G.edges():
        G[u][v]["weight"] = float(rng.gamma(0.5))
    a_hat = nb.disparity_filter(G, a="ml").graph["disparity_a"]
    assert a_hat == pytest.approx(2.0, rel=0.05)
    s, k = dict(G.degree(weight="weight")), dict(G.degree())
    tests = [(d["weight"], s[u], k[u]) for u, v, d in G.edges(data=True)]
    table = _disparity_beta_tails(set(tests), 1 / a_hat)
    p = np.array([table[t][0] for t in tests])
    assert stats.kstest(p, "uniform").statistic < 0.02
    for alpha in ALPHAS:
        assert np.mean(p <= alpha) == pytest.approx(alpha, rel=0.2)


# ---------------------------------------------------------------------------
# The edge p-value is the minimum over the two endpoints
# ---------------------------------------------------------------------------


def test_or_rule_is_anti_conservative():
    # Each endpoint test is calibrated, but disparity_pvalue is the smaller
    # of the two, so more than alpha of the edges fall below alpha even when
    # the null model holds (documented in the Notes of disparity_filter).
    rng = np.random.default_rng(7)
    rates = []
    for seed in range(5):
        G = nx.random_regular_graph(8, 400, seed=seed)
        for u, v in G.edges():
            G[u][v]["weight"] = float(rng.exponential())
        p = np.array(
            [d["disparity_pvalue"] for *_, d in nb.disparity_filter(G).edges(data=True)]
        )
        rates.append(np.mean(p <= 0.05))
    assert 0.07 < np.mean(rates) < 0.09


# ---------------------------------------------------------------------------
# SDSM: discrete p-values are valid (P(p <= alpha) <= alpha) under the null
# ---------------------------------------------------------------------------


def _sdsm_null_pvalues(method, reps=3, shape=(300, 250), density=0.01):
    """SDSM p-values of every agent pair, for incidences drawn from the null.

    Every cell is an independent Bernoulli(*density*) draw, which is the
    BiCM with equal degrees; SDSM refits the BiCM on each draw, as in use.
    """
    rng = np.random.default_rng(108)
    out = []
    for _ in range(reps):
        R = (rng.random(shape) < density).astype(int)
        H = nb.sdsm(R, pvalue_method=method)
        out.append([p for *_, p in H.edges(data="sdsm_pvalue")])
    return np.concatenate(out)


@pytest.mark.parametrize("method", ["auto", "exact"])
def test_sdsm_sparse_null_is_valid(method):
    # Issue #108: the counts are discrete, so P(p <= alpha) is at most alpha
    # (well below it at alpha = 0.05, where most pairs never co-occur).
    p = _sdsm_null_pvalues(method)
    for alpha in (0.05, 0.01, 1e-3, 1e-4):
        se = math.sqrt(alpha / len(p))
        assert np.mean(p <= alpha) <= alpha + 4 * se, alpha


def test_sdsm_rna_sparse_null_is_anti_conservative():
    # The refined normal approximation's far upper tail is too light when a
    # pair's expected co-occurrence is small (here about 0.025).
    p = _sdsm_null_pvalues("rna")
    assert np.mean(p <= 1e-4) > 3e-4


# ---------------------------------------------------------------------------
# Noise-corrected filter: exact binomial versus the delta rule (#105)
# ---------------------------------------------------------------------------


def _interaction_null(seed, n=40, interactions=800):
    """Directed graph from the noise-corrected null model.

    Each unit interaction draws its source and target independently, with
    probabilities proportional to lognormal node propensities.  A node can
    draw itself: the model's cells include the diagonal, and a self-loop
    counts once in :math:`n_{i.}`, :math:`n_{.i}` and :math:`n_{..}`, so the
    self-loops are kept.  Dropping them would inflate the busiest pairs
    beyond what the margins predict (#137).
    """
    rng = np.random.default_rng(seed)
    pi = rng.lognormal(0.0, 1.0, n)
    pi /= pi.sum()
    G = nx.DiGraph()
    for u, v in rng.choice(n, size=(interactions, 2), p=pi).tolist():
        w = G[u][v]["weight"] + 1 if G.has_edge(u, v) else 1
        G.add_edge(u, v, weight=w)
    return G


@pytest.mark.parametrize(
    ("pvalue_method", "low", "high"), [("binomial", 0.02, 0.07), ("delta", 0.2, 0.6)]
)
def test_noise_corrected_calibration_under_its_null(pvalue_method, low, high):
    # The default exact p-values hold their level on the model's own null;
    # the p-value reading of the paper's delta rule rejects several times
    # too often (the edges are dependent, so only loose bounds are checked).
    scored = [
        nb.noise_corrected_filter(_interaction_null(seed), pvalue_method=pvalue_method)
        for seed in range(4)
    ]
    p = np.concatenate([[d for *_, d in H.edges(data="nc_pvalue")] for H in scored])
    assert low < np.mean(p < 0.05) < high
    if pvalue_method == "binomial":
        # Pure noise has no backbone: with the family-wise error rate held at
        # 0.05 in each graph, no edge survives.  Without self-loops in the
        # simulation, a pair of busy nodes in seed 3 did (p = 4e-6).
        for seed, H in enumerate(scored):
            B = nb.threshold_filter(H, "nc_pvalue", 0.05, mtc="bonferroni")
            assert B.number_of_edges() == 0, seed


def test_ecm_pvalues_are_over_all_pairs():
    """On a sparse ECM graph, tests of the edges alone keep mostly noise (#192)."""
    n, rng = 150, np.random.default_rng(0)
    i, j = np.triu_indices(n, 1)
    y = rng.uniform(0.6, 0.95, n)
    linked = rng.random(len(i)) < 4 / n
    weights = rng.geometric(1 - y[i] * y[j])
    G = nx.empty_graph(n)
    G.add_weighted_edges_from(
        (int(u), int(v), int(w))
        for u, v, w in zip(i[linked], j[linked], weights[linked], strict=True)
    )

    def kept(H, score, **kwargs):
        B = nb.threshold_filter(H, score, 0.05, **kwargs)
        return B.number_of_edges() / G.number_of_edges()

    H = nb.ecm_filter(G)
    assert kept(H, "ecm_pvalue") > 0.5
    assert kept(H, "ecm_pvalue", mtc="bh", n_tests=len(i)) == 0
    # Counting absent pairs as tests is what ``missing_as_zero`` does.
    absent = nb.ecm_filter(G, missing_as_zero=True)
    for mtc in ("holm", "bh"):
        a = nb.threshold_filter(H, "ecm_pvalue", 0.9, mtc=mtc, n_tests=len(i))
        b = nb.threshold_filter(absent, "ecm_pvalue", 0.9, mtc=mtc)
        assert nx.utils.edges_equal(a.edges(), b.edges())
    assert kept(nb.disparity_filter(G), "disparity_pvalue") < 0.1


# ---------------------------------------------------------------------------
# Hypergeometric filter with known groups (#175)
# ---------------------------------------------------------------------------


def _planted_partition(rng, sizes, units, between=0.1, self_loops=False):
    """Weights with groups and heterogeneous nodes, and nothing else.

    *units* unit edges fall on the node pairs independently, in proportion to
    the product of two lognormal propensities, times *between* for a pair in
    different groups.  Nothing but the graph is passed on to the filter: it
    sees the realized strengths and block totals, as in use.
    """
    group = np.repeat(np.arange(len(sizes)), sizes)
    u, v = np.triu_indices(len(group), 0 if self_loops else 1)
    theta = rng.lognormal(0.0, 0.7, len(group))
    p = theta[u] * theta[v] * np.where(group[u] == group[v], 1.0, between)
    p[u != v] *= 2
    w = rng.multinomial(units, p / p.sum())
    G = nx.Graph()
    G.add_nodes_from((i, {"group": g}) for i, g in enumerate(group.tolist()))
    G.add_weighted_edges_from(
        (a, b, x)
        for a, b, x in zip(u.tolist(), v.tolist(), w.tolist(), strict=True)
        if x
    )
    return G


def _by_block(H):
    """p-values of the pairs within groups and of those between groups."""
    side = {True: [], False: []}
    for u, v, p in H.edges(data="hypergeometric_pvalue"):
        if u != v:
            side[H.nodes[u]["group"] == H.nodes[v]["group"]].append(p)
    return side[True], side[False]


@pytest.mark.parametrize("self_loops", [True, False])
def test_hypergeometric_groups_are_calibrated(self_loops):
    # Many units per pair, so that the p-values are nearly continuous.
    rng = np.random.default_rng(175)
    G = _planted_partition(rng, (40, 40), 5 * 10**6, self_loops=self_loops)
    within, between = _by_block(nb.hypergeometric_filter(G, groups="group"))
    _assert_uniform(within, "within groups")
    _assert_uniform(between, "between groups")
    # Negative control: the strengths alone do not explain the groups.
    within, between = _by_block(nb.hypergeometric_filter(G))
    assert np.mean(np.array(within) < 0.05) > 0.7
    assert np.mean(np.array(between) < 0.05) < 0.05


def test_hypergeometric_small_groups_without_self_loops():
    # The rates quoted in the docstring.  The strengths of a small group are
    # largely set by the tested pairs, so the default stays below alpha; a
    # null with self-pairs that cannot occur, or without the groups, does not.
    size, n_groups, reps = 8, 4, 25
    quoted = {30: (0.02, 0.08, 0.55), 3000: (0.03, 0.57, 1.00)}
    for per_node, expected in quoted.items():
        rates = []
        for kw in ({"groups": "group"}, {"groups": "group", "self_loops": True}, {}):
            rng = np.random.default_rng(0)
            rejected = 0
            for _ in range(reps):
                units = per_node * size * n_groups
                G = _planted_partition(rng, (size,) * n_groups, units)
                within, _ = _by_block(nb.hypergeometric_filter(G, **kw))
                rejected += sum(p <= 0.05 for p in within)
            rates.append(rejected / (reps * n_groups * math.comb(size, 2)))
        assert rates == pytest.approx(expected, abs=0.02), per_node


# ---------------------------------------------------------------------------
# direction_filter: binomial splits with fitted Bradley-Terry odds
# ---------------------------------------------------------------------------


def _split_network(rng, n, m, mean, wobble=0.0):
    """Geometric pair totals, split at random with odds set by node roles.

    With *wobble*, each pair's log-odds also vary with that standard deviation.
    """
    role = rng.normal(0, 1, n)
    G = nx.DiGraph()
    for i, j in nx.gnm_random_graph(n, m, seed=int(rng.integers(2**31))).edges:
        total = int(rng.geometric(1 / mean))
        x = role[i] - role[j] + rng.normal(0, wobble)
        w = int(rng.binomial(total, 1 / (1 + math.exp(-x))))
        G.add_weighted_edges_from(
            (u, v, k) for u, v, k in ((i, j, w), (j, i, total - w)) if k
        )
    return G


def test_direction_filter_is_calibrated():
    # Many neighbors and many units per pair: the fit absorbs little of each
    # deviation and the p-values are nearly continuous.  One edge per pair,
    # because the tails of an edge and of its reverse are complementary.
    rng = np.random.default_rng(189)
    G = _split_network(rng, 100, 4950, mean=10**5)
    H = nb.direction_filter(G)
    p = [d["direction_pvalue"] for u, v, d in H.edges(data=True) if u < v]
    _assert_uniform(p, "direction")


def test_direction_filter_on_sparse_graphs():
    # Refitted to every simulated graph, the test stays below its level, and
    # the more so the fewer neighbors a node has.
    for neighbors, low, high in ((3, 0.0, 0.01), (8, 0.005, 0.03), (30, 0.01, 0.04)):
        rng = np.random.default_rng(neighbors)
        p = []
        for _ in range(8):
            G = _split_network(rng, 120, 60 * neighbors, mean=40)
            H = nb.direction_filter(G)
            p += [x for *_, x in H.edges(data="direction_pvalue")]
        assert low <= np.mean(np.array(p) <= 0.05) <= high, neighbors
    # Negative control: units that do not choose their direction independently.
    rng = np.random.default_rng(1)
    H = nb.direction_filter(_split_network(rng, 120, 1800, mean=40, wobble=1.0))
    assert np.mean([x <= 0.05 for *_, x in H.edges(data="direction_pvalue")]) > 0.1
