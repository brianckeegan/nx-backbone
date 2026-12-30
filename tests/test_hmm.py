"""Tests for the two-state edge-activity HMM (#73).

The engine (``nx_backbone._hmm``): the exact algorithms are checked
against brute-force enumeration of all 2^T state paths; EM by parameter
recovery on simulated data with fixed seeds.  The public
:func:`~nx_backbone.edge_persistence_hmm` is checked against the engine
on hand-built and perturbed snapshots.
"""

import itertools
import math
import warnings

import networkx as nx
import numpy as np
import pytest

import nx_backbone as nb
from nx_backbone import _hmm

TRUE_BINARY = {"a01": 0.1, "a10": 0.2, "alpha": 0.05, "beta": 0.15}
TRUE_PVALUE = {"a01": 0.1, "a10": 0.2, "a": 0.2}


def _emission(o, known, s, p, observation):
    if not known:
        return 1.0
    if observation == "binary":
        on = p["alpha"] if s == 0 else 1.0 - p["beta"]
        return on if o == 1 else 1.0 - on
    return 1.0 if s == 0 else p["a"] * o ** (p["a"] - 1.0)


def _brute_force(o, m, p, observation="binary"):
    """Posterior, likelihood and MAP path of one edge by enumerating paths."""
    T = len(o)
    pi1 = p["pi1"] if "pi1" in p else p["a01"] / (p["a01"] + p["a10"])
    A = [[1 - p["a01"], p["a01"]], [p["a10"], 1 - p["a10"]]]
    total = 0.0
    post = np.zeros(T)
    best, best_path = -1.0, None
    for path in itertools.product((0, 1), repeat=T):
        prob = pi1 if path[0] else 1 - pi1
        for t in range(T):
            if t:
                prob *= A[path[t - 1]][path[t]]
            prob *= _emission(o[t], m[t], path[t], p, observation)
        total += prob
        post += prob * np.array(path)
        if prob > best:
            best, best_path = prob, path
    return post / total, math.log(total), np.array(best_path)


def _random_params(rng, observation):
    p = {"a01": rng.uniform(0.05, 0.6), "a10": rng.uniform(0.05, 0.6)}
    if observation == "binary":
        p["alpha"] = rng.uniform(0.0, 0.4)
        p["beta"] = rng.uniform(0.0, 0.4)
    else:
        p["a"] = rng.uniform(0.1, 0.9)
    return p


def _simulate(params, E, T, seed, observation="binary"):
    rng = np.random.default_rng(seed)
    pi1 = params["a01"] / (params["a01"] + params["a10"])
    s = np.zeros((E, T), dtype=int)
    s[:, 0] = rng.random(E) < pi1
    for t in range(1, T):
        u = rng.random(E)
        s[:, t] = np.where(s[:, t - 1] == 1, u >= params["a10"], u < params["a01"])
    if observation == "binary":
        on = np.where(s == 1, 1 - params["beta"], params["alpha"])
        return (rng.random((E, T)) < on).astype(float), s
    pv = rng.random((E, T))
    return np.where(s == 1, pv ** (1.0 / params["a"]), pv), s


@pytest.mark.parametrize("observation", ["binary", "pvalue"])
def test_matches_brute_force(observation):
    rng = np.random.default_rng(1)
    for case in range(12):
        T = [1, 2, 3, 5, 8, 10][case % 6]
        E = 4
        p = _random_params(rng, observation)
        if case % 3 == 0:
            p["pi1"] = rng.uniform(0.05, 0.95)
        if observation == "binary":
            o = (rng.random((E, T)) < 0.5).astype(float)
        else:
            o = rng.random((E, T))
        m = rng.random((E, T)) < 0.8
        post, ll = _hmm.forward_backward(o, m, p, observation=observation)
        path = _hmm.viterbi(o, m, p, observation=observation)
        for e in range(E):
            bpost, bll, bpath = _brute_force(o[e], m[e], p, observation)
            np.testing.assert_allclose(post[e], bpost, rtol=1e-10, atol=1e-12)
            assert ll[e] == pytest.approx(bll, rel=1e-10, abs=1e-12)
            np.testing.assert_array_equal(path[e], bpath)


def _frozen_posterior(o, p):
    """Posterior and log-likelihood when the chain never switches, by hand."""
    n1, n0 = o.sum(), (1 - o).sum()
    with np.errstate(divide="ignore", over="ignore"):
        off = n1 * np.log(p["alpha"]) + n0 * np.log1p(-p["alpha"])
        on = n1 * np.log1p(-p["beta"]) + n0 * np.log(p["beta"])
        return 1 / (1 + np.exp(off - on)), np.logaddexp(off, on) + math.log(0.5)


def test_long_frozen_chains_do_not_underflow():
    # The evidence of hundreds of steps for one state underflows the other's
    # forward probability, although later steps can still favor it (#151).
    p = {"a01": 0.0, "a10": 0.0, "alpha": 0.1, "beta": 0.1}
    rows = []
    for first, n_first, n_then in (
        (0, 400, 450),  # ends up active: gave NaN and the wrong likelihood
        (1, 400, 450),
        (0, 450, 400),
        (0, 425, 425),  # exactly undecided
        (0, 424, 426),
        (0, 850, 0),
    ):
        rows.append([first] * n_first + [1 - first] * n_then)
    o = np.array(rows, dtype=float)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        post, ll = _hmm.forward_backward(o, None, p)
    for e in range(len(o)):
        expected, loglik = _frozen_posterior(o[e], p)
        np.testing.assert_allclose(post[e], expected, rtol=1e-9)
        assert ll[e] == pytest.approx(loglik, rel=1e-12)
    np.testing.assert_allclose(post[3], 0.5)
    # Underflow must not pass for impossibility: with beta = 0 the zeros rule
    # out the active state, with alpha = 0 the ones rule out the inactive one.
    rare = {"a01": 0.0, "a10": 0.0, "alpha": 0.0, "beta": 0.1}
    post, ll = _hmm.forward_backward(o[:1], None, rare)
    np.testing.assert_allclose(post, 1.0)
    assert ll[0] == pytest.approx(_frozen_posterior(o[0], rare)[1], rel=1e-12)
    post, ll = _hmm.forward_backward(o[:1], None, {**rare, "beta": 0.0})
    assert np.isnan(post).all() and ll[0] == -math.inf
    # P-value observations overflow sooner.
    pv = np.concatenate([np.ones(400), np.full(5, 1e-300)])[None]
    q = {"a01": 0.0, "a10": 0.0, "a": 0.05}
    post, ll = _hmm.forward_backward(pv, None, q, observation="pvalue")
    log_on = 405 * math.log(0.05) + 5 * 0.95 * 300 * math.log(10)
    expected = 1 / (1 + math.exp(-log_on))
    np.testing.assert_allclose(post, expected, rtol=1e-9)
    # The same through the public function.
    S = [nx.empty_graph(2) for _ in range(850)]
    for G in S[400:]:
        G.add_edge(0, 1)
    H = nb.edge_persistence_hmm(S, params=p)
    assert H[0][1]["hmm_score"] == pytest.approx(1.0)
    assert H[0][1]["hmm_active_fraction"] == pytest.approx(1.0)
    loglik = _frozen_posterior(o[0], p)[1]
    assert H.graph["temporal"]["hmm"]["loglik"] == pytest.approx(loglik)


def test_fit_with_a_switching_edge_on_a_frozen_chain():
    # One such edge turned the pooled counts into NaN, and EM returned the
    # starting values as converged after one iteration (#151).
    rng = np.random.default_rng(0)
    o = np.zeros((20, 850))
    o[:10] = rng.random((10, 850)) < 0.7
    o[10:] = rng.random((10, 850)) < 0.02
    o[0] = 0.0
    o[0, 400:] = 1.0
    fit = _hmm.fit_hmm(o, fixed={"a01": 0.0, "a10": 0.0})
    # Every edge is clearly on or off throughout, so the rates are shares.
    assert fit["converged"] and fit["n_iter"] > 1
    assert fit["params"]["alpha"] == pytest.approx(o[10:].mean(), abs=1e-9)
    assert fit["params"]["beta"] == pytest.approx(1 - o[:10].mean(), abs=1e-9)
    assert (np.diff(fit["loglik_history"]) >= -1e-9).all()


@pytest.mark.parametrize("observation", ["binary", "pvalue"])
def test_log_space_agrees_with_scaling(observation):
    rng = np.random.default_rng(5)
    for T in (1, 2, 40):
        p = _random_params(rng, observation)
        o = rng.random((30, T))
        if observation == "binary":
            o = (o < 0.4).astype(float)
        m = rng.random((30, T)) < 0.8
        B = _hmm._emissions(np.where(m, o, 0.0), m, p, observation)
        args = (B, _hmm._transition_matrix(p), np.array([0.3, 0.7]))
        scaled = _hmm._forward_backward(*args, want_xi=True)
        logs = _hmm._log_forward_backward(*args, want_xi=True)
        for x, y in zip(scaled, logs):
            np.testing.assert_allclose(x, y, rtol=1e-9, atol=1e-12)


def test_viterbi_ties_go_to_inactive():
    p = {"a01": 0.5, "a10": 0.5, "alpha": 0.1, "beta": 0.1}
    # All steps unknown: every path is equally likely.
    path = _hmm.viterbi(np.zeros((2, 6)), np.zeros((2, 6), dtype=bool), p)
    np.testing.assert_array_equal(path, 0)
    # Symmetric evidence (one 1 and one 0 per step under a symmetric model)
    # with the last step unknown: the last state is a tie and goes to 0.
    o = np.array([[1.0, 0.0, 0.0]])
    m = np.array([[True, True, False]])
    np.testing.assert_array_equal(_hmm.viterbi(o, m, p), [[1, 0, 0]])


def test_noise_free_emissions_reproduce_observations():
    rng = np.random.default_rng(2)
    o = (rng.random((20, 15)) < 0.4).astype(float)
    m = rng.random((20, 15)) < 0.7
    p = {"a01": 0.2, "a10": 0.3, "alpha": 0.0, "beta": 0.0}
    post, ll = _hmm.forward_backward(o, m, p)
    path = _hmm.viterbi(o, m, p)
    np.testing.assert_allclose(post[m], o[m], atol=1e-12)
    np.testing.assert_array_equal(path[m], o[m])
    assert np.all(np.isfinite(ll))


def test_memoryless_chain_gives_per_step_posteriors():
    rng = np.random.default_rng(3)
    o = (rng.random((10, 12)) < 0.5).astype(float)
    m = rng.random((10, 12)) < 0.8
    # Identical transition rows (a01 = 1 - a10): steps are independent with
    # prior a01, so each posterior uses only its own observation.
    for a01, alpha, beta in [(0.5, 0.2, 0.3), (0.3, 0.1, 0.25)]:
        p = {"a01": a01, "a10": 1 - a01, "alpha": alpha, "beta": beta}
        post, _ = _hmm.forward_backward(o, m, p)
        lik1 = np.where(o == 1, 1 - beta, beta)
        lik0 = np.where(o == 1, alpha, 1 - alpha)
        expected = a01 * lik1 / (a01 * lik1 + (1 - a01) * lik0)
        expected[~m] = a01
        np.testing.assert_allclose(post, expected, rtol=1e-12)


def test_unknown_steps_carry_no_evidence():
    rng = np.random.default_rng(4)
    o = (rng.random((6, 9)) < 0.5).astype(float)
    m = rng.random((6, 9)) < 0.6
    m[0] = False
    p = dict(TRUE_BINARY)
    post, ll = _hmm.forward_backward(o, m, p)
    path = _hmm.viterbi(o, m, p)
    # Values at unknown steps are ignored, including NaN.
    o2 = np.where(m, o, np.nan)
    post2, ll2 = _hmm.forward_backward(o2, None, p)
    np.testing.assert_array_equal(post, post2)
    np.testing.assert_array_equal(ll, ll2)
    np.testing.assert_array_equal(path, _hmm.viterbi(o2, None, p))
    # An edge with no known step keeps the stationary prior and likelihood 1.
    pi1 = p["a01"] / (p["a01"] + p["a10"])
    np.testing.assert_allclose(post[0], pi1, rtol=1e-12)
    assert ll[0] == 0.0
    # Impossible observations: -inf likelihood and NaN posteriors.
    q = {"a01": 0.0, "a10": 0.0, "alpha": 0.0, "beta": 0.0}
    post, ll = _hmm.forward_backward([[1.0, 0.0], [1.0, 1.0]], None, q)
    assert ll[0] == -math.inf and np.isnan(post[0]).all()
    np.testing.assert_allclose(post[1], 1.0)


def test_parameter_recovery_binary():
    o, s = _simulate(TRUE_BINARY, E=800, T=40, seed=10)
    m = np.random.default_rng(11).random(o.shape) < 0.9
    res = _hmm.fit_hmm(o, m)
    assert res["converged"]
    for name, value in TRUE_BINARY.items():
        assert res["params"][name] == pytest.approx(value, abs=0.015), name
    # Posterior accuracy with fitted parameters is close to the Bayes rate
    # (the accuracy with the true parameters).
    true_post, _ = _hmm.forward_backward(o, m, TRUE_BINARY)
    bayes = np.mean((true_post > 0.5) == s)
    fitted = np.mean((res["posterior"] > 0.5) == s)
    assert bayes > 0.9
    assert fitted == pytest.approx(bayes, abs=0.003)
    assert res["path"].shape == o.shape
    assert np.mean(res["path"] == s) > 0.9


def test_parameter_recovery_pvalue():
    o, s = _simulate(TRUE_PVALUE, E=800, T=40, seed=12, observation="pvalue")
    res = _hmm.fit_hmm(o, observation="pvalue")
    assert res["converged"]
    for name, value in TRUE_PVALUE.items():
        assert res["params"][name] == pytest.approx(value, abs=0.015), name
    true_post, _ = _hmm.forward_backward(o, None, TRUE_PVALUE, observation="pvalue")
    bayes = np.mean((true_post > 0.5) == s)
    assert np.mean((res["posterior"] > 0.5) == s) == pytest.approx(bayes, abs=0.003)


def test_fixed_parameters_and_fitted_initial():
    o, _ = _simulate(TRUE_BINARY, E=800, T=30, seed=13)
    res = _hmm.fit_hmm(o, fixed={"alpha": 0.05, "a01": 0.1})
    assert res["params"]["alpha"] == 0.05 and res["params"]["a01"] == 0.1
    assert res["params"]["a10"] == pytest.approx(0.2, abs=0.015)
    assert res["params"]["beta"] == pytest.approx(0.15, abs=0.015)
    # A free pi1 (exact M-step): EM never decreases the likelihood.
    res = _hmm.fit_hmm(o, initial="fit")
    hist = np.array(res["loglik_history"])
    assert np.all(np.diff(hist) >= -1e-8 * abs(hist[-1]))
    assert res["params"]["pi1"] == pytest.approx(1 / 3, abs=0.04)
    res = _hmm.fit_hmm(o[:100], fixed={"pi1": 0.25})
    assert res["params"]["pi1"] == 0.25


def test_label_switching_is_resolved():
    o, _ = _simulate(TRUE_BINARY, E=500, T=30, seed=14)
    ref = _hmm.fit_hmm(o)
    # Start EM in the mirrored labeling (alpha > 1 - beta).
    mirrored = {"a01": 0.2, "a10": 0.1, "alpha": 0.85, "beta": 0.95}
    res = _hmm.fit_hmm(o, init=mirrored)
    assert res["label_swapped"]
    assert res["params"]["alpha"] < 1 - res["params"]["beta"]
    for name in TRUE_BINARY:
        assert res["params"][name] == pytest.approx(ref["params"][name], abs=1e-4)
    np.testing.assert_allclose(res["posterior"], ref["posterior"], atol=1e-3)
    # With some parameters fixed, no relabeling: the free emission parameter
    # is clipped to the constraint, with a warning.
    with pytest.warns(RuntimeWarning, match="identifiability"):
        res = _hmm.fit_hmm(np.zeros((5, 6)), fixed={"alpha": 0.5})
    assert res["constrained"] and not res["label_swapped"]
    assert res["params"]["alpha"] + res["params"]["beta"] < 1
    # p-values denser near 1 than uniform (Beta(2, 1)): a is held below 1.
    pv = np.sqrt(np.random.default_rng(0).random((50, 10)))
    with pytest.warns(RuntimeWarning, match="near 0"):
        res = _hmm.fit_hmm(pv, observation="pvalue")
    assert res["constrained"] and res["params"]["a"] < 1


def test_restarts_nonconvergence_and_empty_input():
    o, _ = _simulate(TRUE_BINARY, E=100, T=20, seed=15)
    with pytest.warns(RuntimeWarning, match="did not converge"):
        res = _hmm.fit_hmm(o, max_iter=1)
    assert not res["converged"] and res["n_iter"] == 1
    one = _hmm.fit_hmm(o)
    a = _hmm.fit_hmm(o, n_init=3, seed=7)
    b = _hmm.fit_hmm(o, n_init=3, seed=7)
    assert a["params"] == b["params"]
    assert a["loglik"] >= one["loglik"] - 1e-9
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        empty = _hmm.fit_hmm(np.zeros((0, 5)))
    assert empty["converged"] and empty["posterior"].shape == (0, 5)


def test_invalid_input_raises():
    p = dict(TRUE_BINARY)
    bad_calls = [
        lambda: _hmm.forward_backward([1, 0], None, p),  # 1-D
        lambda: _hmm.forward_backward([[1, 0]], [[True]], p),  # mask shape
        lambda: _hmm.forward_backward([[2.0, 0.0]], None, p),  # not 0/1
        lambda: _hmm.forward_backward(
            [[1.5]], None, {**TRUE_PVALUE}, observation="pvalue"
        ),
        lambda: _hmm.forward_backward([[1, 0]], None, p, observation="gauss"),
        lambda: _hmm.forward_backward([[1, 0]], None, {"a01": 0.1}),  # missing
        lambda: _hmm.forward_backward([[1, 0]], None, {**p, "alpha": 1.2}),
        lambda: _hmm.forward_backward([[1, 0]], None, {**p, "gamma": 0.1}),
        lambda: _hmm.viterbi([[1, 0]], None, {**p, "alpha": 0.9, "beta": 0.2}),
        lambda: _hmm.fit_hmm([[1, 0]], fixed={"alpha": 0.6, "beta": 0.5}),
        lambda: _hmm.fit_hmm([[1, 0]], initial="uniform"),
        lambda: _hmm.fit_hmm([[1, 0]], max_iter=0),
        lambda: _hmm.fit_hmm([[1, 0]], n_init=0),
        lambda: _hmm.fit_hmm([[0.5]], observation="pvalue", init={"a": 1.5}),
        lambda: _hmm.fit_hmm(
            [[1.0, 0.0]], fixed={"a01": 0, "a10": 0, "alpha": 0, "beta": 0}
        ),  # impossible data
    ]
    for call in bad_calls:
        with pytest.raises(nx.NetworkXError):
            call()


# ---------------------------------------------------------------------------
# Public function: edge_persistence_hmm
# ---------------------------------------------------------------------------

FIXED = {"a01": 0.2, "a10": 0.3, "alpha": 0.1, "beta": 0.2}


def _brute_force_mixture(o, m, classes, weights, observation="binary"):
    """Class posterior, activity posterior and likelihood by enumeration."""
    posts, liks = [], []
    for p in classes:
        post, loglik, _ = _brute_force(o, m, p, observation)
        posts.append(post)
        liks.append(math.exp(loglik))
    joint = np.array(weights) * np.array(liks)
    resp = joint / joint.sum()
    return resp, resp @ np.array(posts), math.log(joint.sum())


@pytest.mark.parametrize("observation", ["binary", "pvalue"])
def test_mixture_e_step_matches_brute_force(observation):
    rng = np.random.default_rng(11)
    shared = {"alpha": 0.1, "beta": 0.2} if observation == "binary" else {"a": 0.3}
    classes = [
        {"a01": a01, "a10": a10, **shared}
        for a01, a10 in ((0.1, 0.05), (0.5, 0.6), (0.02, 0.9))
    ]
    weights = np.array([0.5, 0.3, 0.2])
    o = rng.random((6, 7))
    if observation == "binary":
        o = (o < 0.5).astype(float)
    m = rng.random(o.shape) < 0.8
    resp, gammas, _, loglik = _hmm._mixture_e_step(
        np.where(m, o, 0.0), m, classes, weights, observation, want_xi=True
    )
    post = sum(resp[:, k, None] * gammas[k][..., 1] for k in range(3))
    for e in range(len(o)):
        r, p, ll = _brute_force_mixture(o[e], m[e], classes, weights, observation)
        np.testing.assert_allclose(resp[e], r, rtol=1e-9)
        np.testing.assert_allclose(post[e], p, rtol=1e-9)
        assert loglik[e] == pytest.approx(ll, rel=1e-10)


def _simulate_classes(classes, sizes, T, seed):
    blocks = [
        _simulate(p, n, T, seed + k)[0] for k, (p, n) in enumerate(zip(classes, sizes))
    ]
    return np.concatenate(blocks), np.repeat(np.arange(len(sizes)), sizes)


def test_mixture_recovers_classes_and_parameters():
    shared = {"alpha": 0.05, "beta": 0.1}
    classes = [{"a01": 0.05, "a10": 0.05, **shared}, {"a01": 0.5, "a10": 0.6, **shared}]
    o, truth = _simulate_classes(classes, (150, 100), 40, seed=2)
    order = np.random.default_rng(0).permutation(len(o))
    fit = _hmm.fit_hmm_classes(o[order], n_classes=2, n_init=3, seed=0)
    assert fit["converged"] and not fit["constrained"]
    assert fit["n_params"] == 2 * 2 + 1 + 2
    assert fit["params"] == pytest.approx(shared, abs=0.03)
    for got, true, weight in zip(fit["classes"], classes, (0.6, 0.4)):
        assert got["a01"] == pytest.approx(true["a01"], abs=0.05)
        assert got["a10"] == pytest.approx(true["a10"], abs=0.05)
        assert got["weight"] == pytest.approx(weight, abs=0.05)
        assert got["pi1"] == pytest.approx(got["a01"] / (got["a01"] + got["a10"]))
    assert np.mean(fit["label"] == truth[order]) > 0.97
    np.testing.assert_allclose(fit["class_posterior"].sum(axis=1), 1.0)
    # Classes are ordered by a10 whatever order EM found them in, and the
    # result does not depend on the order of the edges.
    again = _hmm.fit_hmm_classes(o, n_classes=2, n_init=3, seed=5)
    assert again["loglik"] == pytest.approx(fit["loglik"], abs=1e-3)
    np.testing.assert_array_equal(again["label"][order], fit["label"])
    # The richer model fits better, and a third class adds next to nothing.
    pooled = _hmm.fit_hmm(o)["loglik"]
    assert fit["loglik"] > pooled + 50


def test_mixture_of_one_class_is_the_pooled_model():
    o, _ = _simulate(TRUE_BINARY, 200, 12, seed=8)
    for options in ({}, {"initial": "fit"}, {"fixed": {"beta": 0.1}}):
        one = _hmm.fit_hmm_classes(o, n_classes=1, tol=1e-9, max_iter=5000, **options)
        ref = _hmm.fit_hmm(o, tol=1e-9, max_iter=5000, **options)
        assert one["loglik"] == pytest.approx(ref["loglik"], abs=1e-6)
        got = {**one["params"], **one["classes"][0]}
        assert got.pop("weight") == 1.0
        assert got == pytest.approx(ref["params"], abs=1e-4)
        np.testing.assert_array_equal(one["path"], ref["path"])


def test_mixture_loglik_increases_and_handles_unknown_steps():
    classes = [
        {"a01": 0.1, "a10": 0.1, "alpha": 0.1, "beta": 0.1},
        {"a01": 0.5, "a10": 0.5, "alpha": 0.1, "beta": 0.1},
    ]
    o, _ = _simulate_classes(classes, (40, 40), 15, seed=4)
    m = np.random.default_rng(1).random(o.shape) < 0.7
    # With a fitted pi1 the M-step is exact, so EM never loses likelihood.
    fit = _hmm.fit_hmm_classes(o, m, n_classes=2, initial="fit", max_iter=3000)
    assert (np.diff(fit["loglik_history"]) >= -1e-8).all()
    garbage = np.where(m, o, np.nan)
    same = _hmm.fit_hmm_classes(garbage, m, n_classes=2, initial="fit", max_iter=3000)
    assert same["loglik"] == fit["loglik"]


def _short_series(observation, seed=0):
    """12 steady and 12 flickering edges over 12 steps, some steps unknown."""
    rng = np.random.default_rng(seed)
    active = rng.random((24, 12)) < 0.5
    for row in active[:12]:
        start = rng.integers(0, 7)
        row[:] = False
        row[start : start + 6] = True
    if observation == "binary":
        o = np.where(rng.random(active.shape) < 0.1, ~active, active).astype(float)
    else:
        o = rng.random(active.shape) ** np.where(active, 5.0, 1.0)
    return o, rng.random(o.shape) < 0.9


def _fit_k(o, m, n_classes, **options):
    if n_classes == 1:
        return _hmm.fit_hmm(o, m, **options)
    return _hmm.fit_hmm_classes(o, m, n_classes=n_classes, **options)


@pytest.mark.parametrize("fixed", [{}, {"a01": 0.15}, {"a10": 0.3}])
@pytest.mark.parametrize("n_classes", [1, 2])
@pytest.mark.parametrize("observation", ["binary", "pvalue"])
def test_stationary_fit_climbs_to_the_maximum(observation, n_classes, fixed):
    # The first step's probability a01 / (a01 + a10) is part of the M-step
    # (#163): EM never loses likelihood, and a direct maximization from its
    # solution gains nothing.
    from scipy import optimize

    o, m = _short_series(observation)
    fit = _fit_k(
        o, m, n_classes, observation=observation, fixed=fixed, max_iter=20000, tol=1e-9
    )
    assert fit["converged"] and not fit["constrained"]
    assert (np.diff([*fit["loglik_history"], fit["loglik"]]) >= -1e-9).all()

    emissions = ["alpha", "beta"] if observation == "binary" else ["a"]
    free = [n for n in ("a01", "a10") if n not in fixed]
    if n_classes == 1:
        classes, weights = [fit["params"]], [1.0]
    else:
        classes, weights = fit["classes"], [c["weight"] for c in fit["classes"]]
    x0 = [fit["params"][n] for n in emissions]
    x0 += [c[n] for c in classes for n in free] + weights[1:]

    def loss(x):
        x = list(x)
        shared = {n: x.pop(0) for n in emissions}
        new = [{**fixed, **shared, **{n: x.pop(0) for n in free}} for _ in classes]
        w = np.array([1.0 - sum(x), *x])
        if (w < 0.0).any():
            return 1e10
        lik = 0.0
        for p, share in zip(new, w):
            _, ll = _hmm.forward_backward(o, m, p, observation=observation)
            lik = lik + share * np.exp(ll)
        return -np.log(lik).sum()

    assert -loss(x0) == pytest.approx(fit["loglik"], abs=1e-8)
    best = optimize.minimize(
        loss, x0, method="L-BFGS-B", bounds=[(1e-9, 1 - 1e-6)] * len(x0)
    )
    assert -best.fun <= fit["loglik"] + 1e-4


def test_stationary_m_step_maximizes_the_expected_log_likelihood():
    rng = np.random.default_rng(3)
    grid = np.concatenate([np.linspace(0, 1, 201), np.logspace(-9, -2.5, 60)])
    a, b = np.meshgrid(grid, grid, indexing="ij")

    def objective(trans, first, a01, a10):
        def term(count, x):
            with np.errstate(divide="ignore"):
                return count * np.log(x) if count > 0.0 else 0.0

        with np.errstate(divide="ignore", invalid="ignore"):
            pi1 = np.where(a01 + a10 > 0.0, a01 / (a01 + a10), 0.5)
        return (
            term(trans[0, 0], 1 - a01)
            + term(trans[0, 1], a01)
            + term(trans[1, 0], a10)
            + term(trans[1, 1], 1 - a10)
            + term(first[0], 1 - pi1)
            + term(first[1], pi1)
        )

    old = {"a01": 0.2, "a10": 0.4}
    for _ in range(60):
        # Counts over many magnitudes, some of them zero.
        trans = 10.0 ** rng.uniform(-6, 2, (2, 2)) * (rng.random((2, 2)) > 0.15)
        first = rng.choice([0.0, 1.0, 5.0], 2)
        if not first.any():
            continue
        gamma = np.zeros((1, 1, 2))
        gamma[0, 0] = first
        for fixed in ({}, {"a01": 0.2}, {"a10": 0.4}):
            a01, a10 = _hmm._transition_step(gamma, trans[None], old, fixed, True)
            assert 0.0 <= a01 <= 1.0 and 0.0 <= a10 <= 1.0
            assert all({"a01": a01, "a10": a10}[n] == v for n, v in fixed.items())
            on = (a == fixed.get("a01", a)) & (b == fixed.get("a10", b))
            assert on.any()
            best = np.max(objective(trans, first, a, b)[on])
            assert objective(trans, first, a01, a10) >= best - 1e-9


def test_stationary_m_step_edge_cases():
    def step(o, start, fixed=None, **options):
        o = np.asarray(o, dtype=float)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            fit = _hmm.fit_hmm(o, init=start, fixed=fixed, **options)
        assert (np.diff([*fit["loglik_history"], fit["loglik"]]) >= -1e-9).all()
        assert np.isfinite(fit["posterior"]).all()
        return fit

    # One step: only the ratio of a01 to a10 is identified.
    clean = {"alpha": 0.0, "beta": 0.0}
    one = step([[1], [1], [1], [0]], {"a01": 0.3, "a10": 0.3}, clean)["params"]
    assert (one["a01"], one["a10"]) == pytest.approx((0.45, 0.15))
    # Edges that never switch: a01 and a10 shrink but keep the share of edges
    # that start active, which a01 = a10 = 0 would lose.
    o = [[1] * 5] * 3 + [[0] * 5]
    still = step(o, {"a01": 0.3, "a10": 0.3}, clean)
    a01, a10 = still["params"]["a01"], still["params"]["a10"]
    assert 0.0 < a01 + a10 < 1e-11
    assert a01 / (a01 + a10) == pytest.approx(0.75)
    assert still["loglik"] == pytest.approx(3 * math.log(0.75) + math.log(0.25))
    # A chain that starts frozen leaves that state for the same solution.
    thawed = step(o, {"a01": 0.0, "a10": 0.0}, clean)
    assert thawed["loglik"] == pytest.approx(still["loglik"])
    # Every step switches: both probabilities reach 1.
    flip = step([[0, 1, 0, 1], [1, 0, 1, 0]], {"a01": 0.5, "a10": 0.5}, clean)
    assert (flip["params"]["a01"], flip["params"]["a10"]) == pytest.approx((1, 1))
    # The active state is never left, so every edge starts in it (pi1 = 1) and
    # nothing is known about leaving the inactive one: a01 stays put.
    noisy = {"alpha": 0.1, "beta": 0.1, "a10": 0.0}
    kept = step([[0, 1, 1, 1], [1, 1, 1, 1]], {"a01": 0.3}, noisy)
    assert kept["params"]["a01"] == 0.3
    np.testing.assert_allclose(kept["posterior"], 1.0)


def test_stationary_term_leaves_other_fits_alone():
    # With pi1 fitted or fixed the update is the ratio of expected counts.
    rng = np.random.default_rng(0)
    gamma, xi = rng.random((5, 4, 2)), rng.random((5, 2, 2))
    trans = xi.sum(axis=0)
    ratios = (trans[0, 1] / trans[0].sum(), trans[1, 0] / trans[1].sum())
    p = {"a01": 0.1, "a10": 0.2, "pi1": 0.3}
    assert _hmm._transition_step(gamma, xi, p, {}, False) == ratios
    fixed = {"a01": 0.1}
    assert _hmm._transition_step(gamma, xi, p, fixed, False) == (0.1, ratios[1])
    # Counts at the smallest float do not divide by zero.
    tiny = np.array([[[5e-324, 1.0], [1.0, 5e-324]]])
    got = _hmm._transition_step(gamma[:1], tiny, p, {}, True)
    assert 0.0 < got[0] <= 1.0 and 0.0 < got[1] <= 1.0
    # An empty class keeps its transitions.
    for scale in (0.0, 1e-310):
        got = _hmm._transition_step(gamma * scale, xi * scale, p, {}, True)
        assert got == (0.1, 0.2)


def test_overflowing_transition_counts_are_recomputed():
    # alpha is so small that the scaled counts of a 1-to-0 switch overflow
    # while the posteriors look fine (found by a stress test for #163).
    p = {"a01": 0.1, "a10": 1.0, "alpha": 6e-310, "beta": 8.6e-161}
    o = np.array([[0.0, 0, 0], [1, 1, 1], [0, 1, 1], [1, 1, 0], [0, 0, 1]])
    B = _hmm._emissions(o, np.ones(o.shape, bool), p, "binary")
    A = _hmm._transition_matrix(p)
    pi1 = _hmm._initial_pi1(p)
    _, _, xi = _hmm._forward_backward(B, A, np.array([1 - pi1, pi1]), want_xi=True)
    np.testing.assert_allclose(xi.sum(axis=(1, 2)), 2.0)


def _late_joiner():
    """Six steps; "c" joins at step 2 and "d" is present only at step 1."""
    S = {t: nx.Graph() for t in range(6)}
    for t, G in S.items():
        G.add_nodes_from("ab" if t < 2 else "abc")
    for t in (0, 1, 2, 4, 5):
        S[t].add_edge("a", "b")
    for t in (2, 3, 5):
        S[t].add_edge("b", "c")
    S[1].add_edge("a", "d")
    return S


def _expected(obs, mask, params, observation="binary"):
    """Posterior and Viterbi path of one edge from the engine."""
    mask = np.array([mask], dtype=bool)
    post, _ = _hmm.forward_backward([obs], mask, params, observation=observation)
    path = _hmm.viterbi([obs], mask, params, observation=observation)
    return post[0], path[0]


# Fitting three edges reaches the identifiability boundary (with a warning).
@pytest.mark.filterwarnings("ignore:HMM identifiability:RuntimeWarning")
def test_edge_persistence_hmm_presence():
    S = _late_joiner()
    H = nb.edge_persistence_hmm(S, params=FIXED, min_steps=3)
    cases = {  # edge: (observations, eligible steps)
        ("a", "b"): ([1, 1, 1, 0, 1, 1], [1] * 6),
        ("b", "c"): ([0, 0, 1, 1, 0, 1], [0, 0, 1, 1, 1, 1]),
        ("a", "d"): ([0, 1, 0, 0, 0, 0], [0, 1, 0, 0, 0, 0]),
    }
    for (u, v), (obs, elig) in cases.items():
        d = H[u][v]
        post, path = _expected(obs, elig, FIXED)
        steps = [t for t in range(6) if elig[t]]
        assert d["hmm_posterior"] == pytest.approx({t: post[t] for t in steps})
        assert d["hmm_score"] == pytest.approx(max(post[steps]))
        assert d["hmm_active_fraction"] == pytest.approx(np.mean(post[steps]))
        assert d["hmm_n_active"] == int(path[steps].sum())
        assert d["hmm_keep"] is (d["hmm_n_active"] >= 3)
    assert H["a"]["b"]["hmm_keep"] and not H["a"]["d"]["hmm_keep"]
    meta = H.graph["temporal"]
    assert meta["method"] == "edge_persistence_hmm" and meta["n_steps"] == 6
    assert meta["parameters"]["observe"] == "presence"
    assert meta["hmm"]["fixed"] == sorted(FIXED)
    assert meta["hmm"]["pi1"] == pytest.approx(0.4)
    # The three input forms agree, with fixed and with fitted parameters.
    for params in (FIXED, None):
        ref = nb.edge_persistence_hmm(S, params=params)
        model = dict(ref.graph["temporal"]["hmm"])
        fixed = model.pop("fixed")
        for M in (nb.events_from_snapshots(S), nb.spans_from_snapshots(S)):
            got = nb.edge_persistence_hmm(M, params=params)
            fit = dict(got.graph["temporal"]["hmm"])
            assert fit.pop("fixed") == fixed and fit == pytest.approx(model)
            for u, v, d in ref.edges(data=True):
                assert got[u][v]["hmm_posterior"] == pytest.approx(d["hmm_posterior"])
    # With weight and min_weight, a light edge counts as unobserved (a missing
    # weight counts as 1).
    W = {t: G.copy() for t, G in S.items()}
    W[1]["a"]["b"]["weight"] = 0.5
    HW = nb.edge_persistence_hmm(W, params=FIXED, weight="weight", min_weight=0.75)
    post, _ = _expected([1, 0, 1, 0, 1, 1], [1] * 6, FIXED)
    assert HW["a"]["b"]["hmm_posterior"][1] == pytest.approx(post[1])


def _perturbed_les_mis():
    """Four perturbed Les Misérables snapshots; Marius and Gavroche join late."""
    G = nx.les_miserables_graph()
    S = {}
    for t in range(4):
        H = G.copy()
        for i, (u, v, d) in enumerate(list(H.edges(data=True))):
            d["weight"] += (i * (t + 1)) % 4
            if (i + t) % 5 == 0:
                H.remove_edge(u, v)
        if t < 2:
            H.remove_nodes_from(["Marius", "Gavroche"])
        S[t] = H
    return S


def test_edge_persistence_hmm_keep_and_pvalue_observations():
    S = _perturbed_les_mis()
    scored = {t: nb.disparity_filter(G) for t, G in S.items()}
    kept = {
        t: nb.threshold_filter(H, "disparity_pvalue", 0.05) for t, H in scored.items()
    }
    for observe, observation in (("keep", "binary"), ("pvalue", "pvalue")):
        H = nb.edge_persistence_hmm(S, observe=observe, method="disparity_filter")
        model = H.graph["temporal"]["hmm"]
        assert model["observation"] == observation and model["converged"]
        names = ("a01", "a10", "alpha", "beta", "a", "pi1")
        params = {k: model[k] for k in names if k in model}
        for u, v, d in H.edges(data=True):
            elig = [u in G and v in G for G in S.values()]
            if observe == "keep":
                obs = [float(kept[t].has_edge(u, v)) for t in S]
            else:
                obs = [
                    scored[t][u][v]["disparity_pvalue"] if S[t].has_edge(u, v) else 1
                    for t in S
                ]
            post, _ = _expected(obs, elig, params, observation)
            steps = [t for t in S if elig[t]]
            assert d["hmm_posterior"] == pytest.approx({t: post[t] for t in steps})
    B = nb.boolean_filter(H, "hmm_keep")
    text = nb.describe_backbone("edge_persistence_hmm", original=H, backbone=B)
    assert "hidden Markov model" in text
    assert "scored with the disparity filter" in text
    assert "p-values were the observations" in text
    assert "estimated by expectation-maximization pooled over all edges" in text
    H = nb.edge_persistence_hmm(_late_joiner(), params=FIXED)
    text = nb.describe_backbone("edge_persistence_hmm", backbone=H)
    assert "were fixed at a01 = 0.2, a10 = 0.3, alpha = 0.1, beta = 0.2" in text
    assert "whether the edge was present" in text


def _block_and_flicker(seed=0, n_nodes=20, T=20, run=10, p_noise=0.08):
    """Snapshots with a persistent block, random flicker and light noise.

    Four block edges are present in one run of *run* consecutive steps, four
    flicker edges in *run* steps drawn at random; every other pair appears
    with probability *p_noise* in each step (#112).
    """
    rng = np.random.default_rng(seed)
    block = [(0, 1), (2, 3), (4, 5), (6, 7)]
    flicker = [(8, 9), (10, 11), (12, 13), (14, 15)]
    S = [nx.Graph() for _ in range(T)]
    for G in S:
        G.add_nodes_from(range(n_nodes))
    for e in block:
        start = int(rng.integers(0, T - run + 1))
        for t in range(start, start + run):
            S[t].add_edge(*e)
    for e in flicker:
        for t in rng.choice(T, run, replace=False):
            S[int(t)].add_edge(*e)
    planted = set(block) | set(flicker)
    for G in S:
        for u, v in itertools.combinations(range(n_nodes), 2):
            if (u, v) not in planted and rng.random() < p_noise:
                G.add_edge(u, v)
    return S, block, flicker


def test_edge_persistence_hmm_unobserved_active_diagnostic():
    # The diagnostic counts the decoded active steps and the share of them
    # in which the edge was not observed.
    S = _late_joiner()
    meta = nb.edge_persistence_hmm(S, params=FIXED).graph["temporal"]["hmm"]
    n_active = unobserved = 0
    for obs, elig in (
        ([1, 1, 1, 0, 1, 1], [1] * 6),
        ([0, 0, 1, 1, 0, 1], [0, 0, 1, 1, 1, 1]),
        ([0, 1, 0, 0, 0, 0], [0, 1, 0, 0, 0, 0]),
    ):
        _, path = _expected(obs, elig, FIXED)
        active = (path == 1) & np.array(elig, dtype=bool)
        n_active += int(active.sum())
        unobserved += int((active & (np.array(obs) == 0)).sum())
    assert n_active > unobserved > 0
    assert meta["n_active_steps"] == n_active
    assert meta["unobserved_active_share"] == pytest.approx(unobserved / n_active)
    # No active step: the share is undefined.
    quiet = nb.edge_persistence_hmm(S, params={**FIXED, "a01": 0.0, "pi1": 0.0})
    assert quiet.graph["temporal"]["hmm"]["n_active_steps"] == 0
    assert quiet.graph["temporal"]["hmm"]["unobserved_active_share"] is None
    # p-values have no "unobserved" flag.
    H = nb.edge_persistence_hmm(
        _perturbed_les_mis(), observe="pvalue", method="disparity_filter"
    )
    assert H.graph["temporal"]["hmm"]["unobserved_active_share"] is None
    assert H.graph["temporal"]["hmm"]["n_active_steps"] == sum(
        d["hmm_n_active"] for _, _, d in H.edges(data=True)
    )


@pytest.mark.parametrize(
    ("params", "flicker_wins", "share_range"),
    [
        # Fitted: a large miss rate with slow switching (#112), so the
        # flicker gets more decoded active steps than the block, and the
        # record's share of unobserved active steps is large.
        (None, True, (0.25, 1.0)),
        # A fixed small miss rate reads the gaps as inactivity instead.
        ({"beta": 0.05}, False, (0.0, 0.1)),
    ],
)
def test_edge_persistence_hmm_pooled_miss_rate_tradeoff(
    params, flicker_wins, share_range
):
    S, block, flicker = _block_and_flicker(seed=0)
    H = nb.edge_persistence_hmm(S, params=params)
    meta = H.graph["temporal"]["hmm"]
    assert share_range[0] < meta["unobserved_active_share"] < share_range[1]
    assert bool(meta["beta"] > 0.25) is flicker_wins
    assert meta["n_active_steps"] == sum(
        d["hmm_n_active"] for _, _, d in H.edges(data=True)
    )

    def n_active(edges):
        return np.mean([H.edges[e]["hmm_n_active"] for e in edges])

    assert bool(n_active(flicker) > n_active(block)) is flicker_wins


def test_edge_persistence_hmm_classes_separate_flicker_from_the_block():
    S, block, flicker = _block_and_flicker(seed=0)
    pooled = nb.edge_persistence_hmm(S)
    H = nb.edge_persistence_hmm(S, n_classes=2, n_init=3, seed=0)
    meta = H.graph["temporal"]
    model = meta["hmm"]
    assert meta["parameters"]["n_classes"] == 2
    assert "a01" not in model and model["beta"] < 0.05
    slow, fast = model["classes"]
    assert slow["a10"] < 0.3 < fast["a10"]
    assert {H.edges[e]["hmm_class"] for e in block} == {0}
    assert {H.edges[e]["hmm_class"] for e in flicker} == {1}
    assert slow["n_edges"] + fast["n_edges"] == H.number_of_edges()
    # hmm_max_run tells the groups apart; hmm_n_active cannot, since both were
    # active in 10 steps.
    runs = {
        n: [H.edges[e]["hmm_max_run"] for e in g]
        for n, g in (("block", block), ("flicker", flicker))
    }
    assert min(runs["block"]) == 10 and max(runs["flicker"]) <= 5
    assert {H.edges[e]["hmm_n_active"] for e in block + flicker} == {10}
    for _, _, d in H.edges(data=True):
        probs = d["hmm_class_posterior"]
        assert set(probs) == {0, 1}
        assert sum(probs.values()) == pytest.approx(1.0)
        assert d["hmm_class"] == max(probs, key=probs.get)
        assert d["hmm_max_run"] <= d["hmm_n_active"]
    # The record compares the fit with the one-class model.
    one = pooled.graph["temporal"]["hmm"]
    log_m = math.log(H.number_of_edges())
    assert model["loglik_pooled"] == pytest.approx(one["loglik"])
    assert model["bic_pooled"] == pytest.approx(4 * log_m - 2 * one["loglik"])
    assert model["bic"] == pytest.approx(7 * log_m - 2 * model["loglik"])
    assert model["bic"] < model["bic_pooled"]
    assert max(model["start_logliks"]) == model["loglik"]
    assert len(model["start_logliks"]) == 3
    text = nb.describe_backbone("edge_persistence_hmm", backbone=H)
    assert "2 latent classes" in text and "with one class" in text
    assert "van de Pol & Langeheine, 1990" in text
    text = nb.describe_backbone("edge_persistence_hmm", backbone=pooled)
    assert "Rabiner, 1989" in text and "Langeheine" not in text
    # The default is untouched: no class attributes, no class record.
    assert one["fixed"] == [] and "classes" not in one and "bic" not in one
    assert "n_classes" not in pooled.graph["temporal"]["parameters"]
    assert not any(
        "class" in a or "run" in a for *_, d in pooled.edges(data=True) for a in d
    )
    explicit = nb.edge_persistence_hmm(S, n_classes=1)
    assert dict(explicit.edges) == dict(pooled.edges)
    assert explicit.graph == pooled.graph


@pytest.mark.filterwarnings("ignore:HMM:RuntimeWarning")
def test_edge_persistence_hmm_classes_options_and_degenerate_fits():
    S = _late_joiner()
    # A fixed parameter holds in every class.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        H = nb.edge_persistence_hmm(
            S, n_classes=2, params={"alpha": 0.1, "beta": 0.2, "pi1": 0.5}
        )
    model = H.graph["temporal"]["hmm"]
    assert (model["alpha"], model["beta"]) == (0.1, 0.2)
    assert [c["pi1"] for c in model["classes"]] == [0.5, 0.5]
    assert model["n_params"] == 2 * 2 + 1  # a01 and a10 per class, one weight
    assert model["bic_pooled"] == pytest.approx(
        2 * math.log(3) - 2 * model["loglik_pooled"]
    )
    # b-c is unknown in steps 0 and 1; runs pass over unknown steps.
    assert set(H["b"]["c"]["hmm_posterior"]) == {2, 3, 4, 5}
    # Edges that are always present carry no information on classes.
    G = nx.path_graph(5)
    with pytest.warns(RuntimeWarning, match="most probable class of no edge"):
        H = nb.edge_persistence_hmm([G] * 6, n_classes=2)
    assert 0 in [c["n_edges"] for c in H.graph["temporal"]["hmm"]["classes"]]
    assert all(np.isfinite(d["hmm_score"]) for *_, d in H.edges(data=True))
    # EM can stop at a local optimum below the one-class model it contains.
    with pytest.warns(RuntimeWarning, match="lower likelihood than the one-class"):
        nb.edge_persistence_hmm(
            _perturbed_les_mis(), n_classes=2, observe="pvalue", method="disparity"
        )
    for kwargs, match in (
        ({"n_classes": 0}, "n_classes must be"),
        ({"n_classes": 2.0}, "n_classes must be"),
        ({"n_classes": True}, "n_classes must be"),
        ({"n_classes": 4}, "exceeds the number of edges"),
        ({"n_classes": 2, "params": {"a01": 0.1, "a10": 0.1}}, "cannot fix both"),
    ):
        with pytest.raises(ValueError, match=match):
            nb.edge_persistence_hmm(_late_joiner(), **kwargs)


def test_edge_persistence_hmm_errors():
    S = _late_joiner()
    call = nb.edge_persistence_hmm
    bad = [
        (ValueError, lambda: call(S, observe="flags")),
        (ValueError, lambda: call(S, observe="keep")),
        (ValueError, lambda: call(S, method="disparity_filter")),
        (ValueError, lambda: call(S, threshold=0.1)),
        (ValueError, lambda: call(S, alpha=0.1)),
        (ValueError, lambda: call(S, min_steps=0)),
        (ValueError, lambda: call(S, sign=0)),
        (ValueError, lambda: call(S, observe="keep", method="mst", min_weight=1)),
        (ValueError, lambda: call(S, observe="pvalue", method="mst")),
        (ValueError, lambda: call(S, observe="pvalue", method="disparity", mtc="bh")),
        (ValueError, lambda: call(S, freq=1)),
        (nx.NetworkXError, lambda: call(S, params={"alpha": 2})),
        (nx.NetworkXError, lambda: call(S, params={"gamma": 0.1})),
        (nx.NetworkXNotImplemented, lambda: call([nx.MultiGraph([(0, 1)])])),
    ]
    for err, f in bad:
        with pytest.raises(err):
            f()


@pytest.mark.filterwarnings("ignore:HMM identifiability")
def test_edge_persistence_hmm_checks_options():
    S = [nx.Graph([("a", "b"), ("b", "c")]), nx.Graph([("a", "b")])] * 4
    hmm = nb.edge_persistence_hmm
    with pytest.raises(ValueError, match="sign only apply with observe='keep'"):
        hmm(S, sign=-1)
    with pytest.raises(ValueError, match="min_weight only applies with weight="):
        hmm(S, min_weight=2)
    with pytest.raises(ValueError, match="edge_persistence_hmm runs a static"):
        hmm(S, method="sdsm", observe="keep")
    for bad in (True, 1.5, np.bool_(True), 0):
        with pytest.raises(ValueError, match="min_steps must be a positive"):
            hmm(S, min_steps=bad)
    expected = dict(hmm(S, min_steps=2).edges)
    assert dict(hmm(S, min_steps=np.int64(2), n_classes=np.int8(1)).edges) == expected
    assert dict(hmm(S, min_steps=2, params={"pi1": None}).edges) == expected


def test_messages_name_the_option_that_is_wrong():
    G = nx.star_graph(4)
    nx.set_edge_attributes(G, 1.0, "weight")
    G[0][1]["weight"] = 9.0
    T = [G] * 4
    with pytest.raises(TypeError, match="n_init must be an integer"):
        nb.edge_persistence_hmm(T, n_init=2.5)
    options = {"observe": "pvalue", "method": "disparity_filter"}
    with pytest.warns(RuntimeWarning, match="a=0.99999999 is too close to 1"):
        H = nb.edge_persistence_hmm(T, params={"a": 1 - 1e-8}, **options)
    assert H.graph["temporal"]["hmm"]["a"] == 1 - 1e-6
