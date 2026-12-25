"""Feasibility simulations for ``wavelet_denoise`` (#74) and ``poisson_lift_filter`` (#75).

Neither method is part of the package.  This script holds small prototypes of
both, written from the recipes in the issues, and measures them against the
temporal methods that ``nx_backbone`` already has, on simulated count networks
whose true lifts are known.  ``docs/design/temporal-feasibility.md`` quotes its
output and gives the verdicts.

Tables W1 to W3 are about the wavelet step, tables P1 to P4 about the lift
filter.  All scores that come from the package are called through its public
functions, except that W1 smooths single series with the local-level smoother
in ``nx_backbone._kalman``.

Usage::

    PYTHONPATH=. python scripts/temporal_feasibility.py
    PYTHONPATH=. python scripts/temporal_feasibility.py --reps 20

The default run takes one to two minutes of CPU time and only checks that the
script works: its averages over two networks are noisy.  The note quotes
``--reps 20``, which takes about ten times as long.
"""

from __future__ import annotations

import argparse
import time
import warnings

import networkx as nx
import numpy as np
from scipy import optimize, stats

import nx_backbone as nb
from nx_backbone import _kalman

T = 32  # steps; a power of two, the best case for the Haar transform
BURN = 5  # steps dropped before the lift filter is scored


# --------------------------------------------------------------------------
# Prototype 1: Haar wavelet shrinkage (#74)
# --------------------------------------------------------------------------


def haar(Y):
    """Orthonormal Haar transform of each row: (scaling, [finest, ..., coarsest])."""
    details = []
    while Y.shape[1] > 1:
        details.append((Y[:, 0::2] - Y[:, 1::2]) / np.sqrt(2))
        Y = (Y[:, 0::2] + Y[:, 1::2]) / np.sqrt(2)
    return Y, details


def inverse_haar(s, details):
    for d in reversed(details):
        out = np.empty((s.shape[0], 2 * s.shape[1]))
        out[:, 0::2] = (s + d) / np.sqrt(2)
        out[:, 1::2] = (s - d) / np.sqrt(2)
        s = out
    return s


def anscombe(w):
    return 2 * np.sqrt(w + 3 / 8)


def inverse_anscombe(y):
    return np.maximum(np.maximum(y, 0) ** 2 / 4 - 3 / 8, 0)


def hard_threshold(Y, n):
    """Zero the detail coefficients below sigma * sqrt(2 log n), with sigma = 1."""
    s, details = haar(Y)
    cut = np.sqrt(2 * np.log(n))
    return inverse_haar(s, [np.where(np.abs(d) > cut, d, 0) for d in details])


def wavelet_denoise(W, n=None, spins=1):
    """Anscombe, Haar, universal threshold sqrt(2 log n), inverse (#74).

    The default ``n = E * T`` is the issue's recipe.  ``n = T`` is the usual
    threshold for one series, which keeps more signal and more noise.
    ``spins=T`` averages over all circular shifts, which removes the
    dependence on where a jump falls relative to the dyadic blocks.
    """
    Y = anscombe(W)
    n = Y.size if n is None else n
    out = np.zeros_like(Y)
    for k in range(spins):
        out += np.roll(hard_threshold(np.roll(Y, k, axis=1), n), -k, axis=1)
    return inverse_anscombe(out / spins)


def local_level(W):
    """Linear alternative: local-level smoother of the same Anscombe scores."""
    Y = anscombe(W)
    q, _ = _kalman.estimate_q(Y)
    return inverse_anscombe(_kalman.kalman_scores(Y, q).level)


def moving_average(W):
    """Centered three-step mean (two steps at the ends)."""
    P = np.pad(W.astype(float), ((0, 0), (1, 1)), constant_values=np.nan)
    return np.nanmean(np.stack([P[:, :-2], P[:, 1:-1], P[:, 2:]]), axis=0)


def rolling_sum(W, width, trailing=False):
    """Counts summed over *width* steps, centered or ending at each step.

    The same as ``flatten_temporal(..., window=...)`` at every step, so it
    needs nothing new.  Sums of independent counts are still Poisson counts,
    unlike smoothed weights.
    """
    C = np.concatenate([np.zeros((len(W), 1)), np.cumsum(W, axis=1)], axis=1)
    end = np.arange(1, W.shape[1] + 1) + (0 if trailing else width // 2)
    lo, hi = np.maximum(end - width, 0), np.minimum(end, W.shape[1])
    return C[:, hi] - C[:, lo]


# --------------------------------------------------------------------------
# Prototype 2: Gamma-Poisson lift filter (#75)
# --------------------------------------------------------------------------


def lift_filter(Y, E, delta, a0=1.0, b0=1.0):
    """The recursions of #75; returns lift, predictive (size, prob) and loglik."""
    a, b = np.full(len(Y), float(a0)), np.full(len(Y), float(b0))
    size, prob, level = (np.empty(Y.shape) for _ in range(3))
    for t in range(Y.shape[1]):
        a, b = delta * a, delta * b
        size[:, t], prob[:, t] = a, b / (b + E[:, t])
        a, b = a + Y[:, t], b + E[:, t]
        level[:, t] = a / b
    return level, size, prob


def fit_delta(Y, E, **prior):
    """Discount factor by pooled one-step predictive likelihood."""

    def loss(delta):
        _, size, prob = lift_filter(Y, E, delta, **prior)
        return -stats.nbinom.logpmf(Y, size, prob).sum()

    return optimize.minimize_scalar(
        loss, bounds=(0.01, 0.9999), method="bounded", options={"xatol": 1e-4}
    ).x


def tails(Y, size, prob, rng):
    """Upper-tail ordinary, mid and randomized p-values of the predictive."""
    strict = stats.nbinom.sf(Y, size, prob)
    pmf = stats.nbinom.pmf(Y, size, prob)
    return strict + pmf, strict + pmf / 2, strict + rng.random(Y.shape) * pmf


def lift_pvalues(Y, E, rng, delta=None, **prior):
    """(delta, ordinary, mid, randomized) with delta fitted unless given."""
    if delta is None:
        delta = fit_delta(Y, E, **prior)
    _, size, prob = lift_filter(Y, E, delta, **prior)
    return (delta, *tails(Y, size, prob, rng))


def window_test(Y, E, width=5):
    """Exact conditional test of a constant rate against the last *width* steps.

    Given the sum over the window and the current step, the current count is
    binomial with probability (current exposure) / (total exposure).  The
    simple alternative to the filter: no discount factor and no prior.
    """
    P = np.full(Y.shape, np.nan)
    for t in range(1, Y.shape[1]):
        lo = max(0, t - width)
        n = Y[:, lo : t + 1].sum(axis=1)
        share = E[:, t] / np.maximum(E[:, lo : t + 1].sum(axis=1), 1e-300)
        y = Y[:, t]
        P[:, t] = stats.binom.sf(y, n, share) + stats.binom.pmf(y, n, share) / 2
    return P


# --------------------------------------------------------------------------
# Simulated networks with known lifts
# --------------------------------------------------------------------------


class Network:
    """Counts y ~ Poisson(lift * mu) on every pair; mu is a gravity model.

    Node activity is log-normal (sd 0.7) and fluctuates from step to step
    (sd 0.2).  ``rate`` is the mean of mu.  4% of the pairs have the
    lift ``high`` at every step and 8% have it for
    one run of 4 to 8 steps (with *regime*, from a random step to the end);
    every other lift is 1.
    """

    def __init__(self, rng, n, rate, high=1.0, regime=False, spread=0.7):
        self.n = n
        self.i, self.j = np.triu_indices(n, 1)
        m = len(self.i)
        act = np.exp(rng.normal(0, spread, (n, 1)) + rng.normal(0, 0.2, (n, T)))
        mu = act[self.i] * act[self.j]
        self.mu = mu * rate / mu.mean()
        self.lift = np.ones((m, T))
        self.onset = np.zeros((m, T), dtype=bool)
        kind = rng.permutation(m)
        n_pers, n_burst = round(0.04 * m), round(0.08 * m)
        self.lift[kind[:n_pers]] = high
        for e in kind[n_pers : n_pers + n_burst]:
            a = rng.integers(BURN + 1, T - 8)
            self.lift[e, a : None if regime else a + rng.integers(4, 9)] = high
            self.onset[e, a] = True
        self.changing = np.zeros(m, dtype=bool)
        self.changing[kind[n_pers : n_pers + n_burst]] = True
        self.Y = rng.poisson(self.lift * self.mu)

    def exposure(self, leave_one_out=False, Y=None):
        """s_i s_j / 2W per step, from the counts of the same step (#75).

        With *leave_one_out* the pair's own count is taken out: the strengths
        are to third nodes and W is the total among third nodes.
        """
        Y = self.Y if Y is None else Y
        S = np.zeros((self.n, T))
        np.add.at(S, self.i, Y)
        np.add.at(S, self.j, Y)
        W = Y.sum(axis=0)
        si, sj = S[self.i], S[self.j]
        if leave_one_out:
            rest = np.maximum(W - si - sj + Y, 1)
            return np.maximum((si - Y) * (sj - Y) / (2 * rest), 1e-9)
        return np.maximum(si * sj / (2 * W), 1e-9)

    def snapshots(self, W=None):
        """Weights as a list of graphs with every node present; 0 = no edge."""
        W = self.Y if W is None else W
        out = []
        for t in range(T):
            G = nx.empty_graph(self.n)
            on = np.flatnonzero(W[:, t] > 0)
            G.add_weighted_edges_from(
                zip(self.i[on].tolist(), self.j[on].tolist(), W[on, t].tolist())
            )
            out.append(G)
        return out

    def panel(self, H, attr, fill):
        """An edge attribute {step: value} of *H* as a (pairs, steps) array."""
        out = np.full(self.Y.shape, fill, dtype=float)
        for e, (u, v) in enumerate(zip(self.i.tolist(), self.j.tolist())):
            if H.has_edge(u, v):
                for t, x in H[u][v][attr].items():
                    out[e, t] = x
        return out

    def static_pvalues(self, W=None, key="nc_pvalue", absent=1.0):
        """noise_corrected_filter on each step; an absent pair gets *absent*."""
        out = np.empty(self.Y.shape)
        for t, G in enumerate(self.snapshots(W)):
            H = nb.noise_corrected_filter(G)
            p = nx.to_numpy_array(H, range(self.n), weight=key, nonedge=absent)
            out[:, t] = p[self.i, self.j]
        return out


def average_precision(truth, score):
    """Area under the precision-recall curve; tied scores enter together."""
    truth, score = np.ravel(truth), np.ravel(score)
    order = np.argsort(-score, kind="stable")
    hit, s = truth[order], score[order]
    last = np.r_[np.flatnonzero(np.diff(s)), len(s) - 1]
    tp = np.cumsum(hit)[last]
    return float(np.sum(np.diff(np.r_[0, tp]) * tp / (last + 1)) / truth.sum())


def high_lift(rate, sds=2):
    """The planted lift: *sds* Poisson standard deviations above 1 per step."""
    return 1 + sds / np.sqrt(rate)


def show(title, header, rows):
    print(f"\n{title}\n  " + "  ".join(header))
    for row in rows:
        cells = [x if isinstance(x, str) else f"{x:.3f}" for x in row]
        print("  " + "  ".join(c.rjust(len(h)) for c, h in zip(cells, header)))


# --------------------------------------------------------------------------
# #74: wavelet shrinkage
# --------------------------------------------------------------------------


def series_error(rng, m=2000):
    """W1: error of the denoised level of single series, relative to the raw counts."""
    steps = np.arange(T)
    a = rng.integers(4, T - 8, (m, 1))
    shapes = {
        "constant": np.ones((m, T)),
        "jump, dyadic": np.tile(np.where(steps < 16, 1.0, 3.0), (m, 1)),
        "jump, anywhere": np.where(steps < a, 1.0, 3.0),
        "burst, 5 steps": np.where((steps >= a) & (steps < a + 5), 3.0, 1.0),
        "linear drift": np.tile(1 + 2 * steps / (T - 1), (m, 1)),
    }
    rows = []
    for name, shape in shapes.items():
        for rate in (1, 5, 20):
            truth = rate * shape
            W = rng.poisson(truth).astype(float)
            raw = np.sqrt(np.mean((W - truth) ** 2))
            fits = (
                wavelet_denoise(W),
                wavelet_denoise(W, T, T),
                local_level(W),
                moving_average(W),
            )
            errors = [np.sqrt(np.mean((f - truth) ** 2)) / raw for f in fits]
            rows.append([name, str(rate), *errors])
    header = ["series        ", "rate", "Haar", "Haar N=T, all shifts"]
    show(
        "W1. RMSE of the denoised level / RMSE of the raw counts",
        [*header, "local level", "moving average"],
        rows,
    )


def per_step_methods():
    """The per-step scores compared in W2 and W3 (larger = stronger evidence)."""
    nc = "noise_corrected_filter"

    def denoised(f):
        return lambda net: -net.static_pvalues(f(net.Y))

    def kalman(**kwargs):
        def score(net):
            H = nb.kalman_backbone(
                net.snapshots(), nc, discrete="raw", n_sim=1, seed=0, **kwargs
            )
            return -net.panel(H, "kalman_pvalues", 1.0)

        return score

    def hmm(net):
        H = nb.edge_persistence_hmm(net.snapshots(), observe="pvalue", method=nc)
        return net.panel(H, "hmm_posterior", 0.0)

    return {
        "per-step test, raw counts": denoised(lambda W: W),
        "Haar, then test": denoised(wavelet_denoise),
        "Haar N=T, all shifts, then test": denoised(lambda W: wavelet_denoise(W, T, T)),
        "local level, then test": denoised(local_level),
        "3-step sums, then test": denoised(lambda W: rolling_sum(W, 3)),
        "5-step sums, then test": denoised(lambda W: rolling_sum(W, 5)),
        "9-step sums, then test": denoised(lambda W: rolling_sum(W, 9)),
        "kalman_backbone, half_life=2": kalman(half_life=2),
        "kalman_backbone, fitted q": kalman(),
        "edge_persistence_hmm": hmm,
    }


RATES = (1, 5, 20)


def tabulate(title, first, cells):
    """Print means of ``{(row, column): [values]}`` and the largest standard error."""
    columns = list(dict.fromkeys(c for _, c in cells))
    rows = [
        [r, *(np.mean(cells[r, c]) if (r, c) in cells else "-" for c in columns)]
        for r in dict.fromkeys(r for r, _ in cells)
    ]
    show(title, [first.ljust(max(len(r[0]) for r in rows)), *columns], rows)
    se = max(np.std(v, ddof=1) / np.sqrt(len(v)) for v in cells.values() if len(v) > 1)
    print(f"  largest standard error {se:.3f}")


def denoised_backbones(rng, reps):
    """W2 and W3: denoise then test, against the existing temporal methods."""
    step, size, edge = {}, {}, {}
    methods = per_step_methods()
    base = []
    for rate in RATES:
        for regime in (False, True):
            column = f"{'regime' if regime else 'burst'}, {rate}"
            for _ in range(reps):
                net = Network(rng, 30, rate, high_lift(rate), regime)
                truth = net.lift > 1
                base.append(truth.mean())
                scores = {k: f(net) for k, f in methods.items()}
                for k, score in scores.items():
                    ap = average_precision(truth, score)
                    step.setdefault((k, column), []).append(ap)
                if regime:
                    continue
                whole = {
                    k: scores[k].max(axis=1)
                    for k in list(methods)
                    if k.startswith(("Haar", "local", "5-step"))
                }
                whole.update(edge_scores(net))
                for k, score in whole.items():
                    ap = average_precision(truth.any(axis=1), score)
                    edge.setdefault((k, f"rate {rate}"), []).append(ap)
        for _ in range(max(2, reps // 4)):
            null = Network(rng, 30, rate)
            for k, f in methods.items():
                if k != "edge_persistence_hmm":  # a posterior, not a p-value
                    p = -f(null)
                    size.setdefault((k, f"rate {rate}"), []).append(np.mean(p < 0.05))
    tabulate("W2a. Average precision for 'lift > 1 at this step'", "method", step)
    print(f"  a random ranking has {np.mean(base):.3f}")
    tabulate("W2b. Share of p < 0.05 when every lift is 1", "method", size)
    tabulate(
        "W3. Average precision for 'lift > 1 at any step' (bursts)", "method", edge
    )


def edge_scores(net):
    """Edge-level scores of the existing methods, one value per pair."""
    snaps = net.snapshots()
    nc = "noise_corrected_filter"
    total = nb.noise_corrected_filter(nb.flatten_temporal(snaps))
    graphs = {
        "test on the summed network": (total, "nc_pvalue"),
        "backbone_stability": (
            nb.backbone_stability(snaps, nc, key="nc_pvalue", threshold=0.05),
            "stability",
        ),
        "kalman_backbone, edge test": (
            nb.kalman_backbone(snaps, nc, discrete="raw", half_life=2, n_sim=1, seed=0),
            "kalman_score",
        ),
        "weight_trend, variability": (nb.weight_trend(snaps), "weight_cv"),
    }
    out = {}
    for name, (H, attr) in graphs.items():
        out[name] = np.array(
            [
                (-H[u][v][attr] if attr == "nc_pvalue" else H[u][v][attr])
                if H.has_edge(u, v)
                else -10.0
                for u, v in zip(net.i.tolist(), net.j.tolist())
            ]
        )
    return out


# --------------------------------------------------------------------------
# #75: lift filter
# --------------------------------------------------------------------------


def simulate_model(rng, m, rate, delta, a0=5.0):
    """Counts from the model itself (Harvey-Fernandes transition), exposure *rate*."""
    delta = np.broadcast_to(delta, m)
    a, b = np.full(m, a0), np.full(m, a0)
    lam = rng.gamma(a, 1 / b)
    Y = np.empty((m, T), dtype=int)
    for t in range(T):
        static = delta >= 1
        eta = rng.beta(delta * a, np.where(static, 1, (1 - delta) * a))
        lam = lam * np.where(static, 1, eta / delta)
        Y[:, t] = rng.poisson(lam * rate)
        a, b = delta * a + Y[:, t], delta * b + rate
    return Y


def rejection_row(P, keep=slice(None)):
    """Shares below 0.05 and 0.01, from step BURN on."""
    P = P[keep, BURN:]
    return [np.mean(P < 0.05), np.mean(P < 0.01)]


def model_calibration(rng, m=4000):
    """P1: predictive p-values when the exposure is known exactly."""
    rows = []
    prior = {"a0": 5.0, "b0": 5.0}
    flat = np.ones((m, 1))
    walk = np.exp(
        np.cumsum(rng.normal(0, 0.15, (m, T)), axis=1) + rng.normal(0, 0.4, (m, 1))
    )
    level = rng.gamma(5, 1 / 5, (m, 1))
    for rate in (0.5, 5, 50):
        E = np.full((m, T), float(rate))
        cases = [
            ("model, true delta 0.9", simulate_model(rng, m, rate, 0.9), 0.9),
            ("model, fitted delta", simulate_model(rng, m, rate, 0.9), None),
            (
                "half delta 0.7, half 1",
                simulate_model(rng, m, rate, np.where(np.arange(m) % 2, 0.7, 1.0)),
                None,
            ),
            ("constant lift", rng.poisson(flat * level * E), None),
            ("log-normal walk, sd 0.15", rng.poisson(walk * E), None),
            (
                "constant, overdispersed",
                rng.poisson(level * E * rng.gamma(4, 1 / 4, (m, T))),
                None,
            ),
        ]
        for name, Y, delta in cases:
            d, plain, mid, rand = lift_pvalues(Y, E, rng, delta, **prior)
            ks = stats.kstest(rand[:, BURN:].ravel(), "uniform").statistic
            row = [name, f"{rate:g}", f"{d:.3f}", *rejection_row(plain)]
            rows.append([*row, *rejection_row(mid), *rejection_row(rand), ks])
            if name.startswith("half"):
                for part, label in (
                    (1, "  the delta 0.7 half"),
                    (0, "  the constant half"),
                ):
                    keep = np.arange(m) % 2 == part
                    row = [label, f"{rate:g}", "", *rejection_row(plain, keep)]
                    row += [*rejection_row(mid, keep), *rejection_row(rand, keep)]
                    ks = stats.kstest(rand[keep, BURN:].ravel(), "uniform").statistic
                    rows.append([*row, ks])
    header = ["data                    ", "rate", "delta", "p<.05", "p<.01"]
    header += ["mid<.05", "mid<.01", "rand<.05", "rand<.01", "KS rand"]
    show("P1. Predictive p-values with the exposure known", header, rows)


def exposure_calibration(rng, reps):
    """P2: constant lift 1, but the exposure is estimated from the same counts."""
    rows = []
    for n, rate, spread in (
        (10, 5, 0.7),
        (40, 0.5, 0.7),
        (40, 5, 0.7),
        (40, 50, 0.7),
        (40, 5, 1.2),
    ):
        nets = [
            Network(rng, n, rate, spread=spread)
            for _ in range(reps * (400 // n**2 + 1))
        ]
        for name, make in (
            ("true mean", lambda net: net.mu),
            ("same step", Network.exposure),
            ("leave one out", lambda net: net.exposure(leave_one_out=True)),
        ):
            Y = np.concatenate([net.Y for net in nets])
            E = np.concatenate([make(net) for net in nets])
            d, _, mid, rand = lift_pvalues(Y, E, rng)
            top = np.concatenate([net.mu.mean(axis=1) for net in nets])
            hubs = top >= np.quantile(top, 0.95)
            row = [f"{n}, {rate:g}, {spread:g}", name, f"{d:.3f}", *rejection_row(mid)]
            rows.append([*row, *rejection_row(rand), *rejection_row(rand, hubs)])
    header = ["nodes, rate, spread", "exposure     ", "delta", "mid<.05", "mid<.01"]
    header += ["rand<.05", "rand<.01", "top 5% <.05", "top 5% <.01"]
    show("P2. All lifts constant at 1, exposure estimated", header, rows)


def spillover(rng, reps):
    """P3: one heavy pair starts or stops; the other lifts stay at 1."""
    rows = []
    step = 16
    for label, before, after in (("starts", 1.0, None), ("stops", None, 1.0)):
        for share in (0.05, 0.2):
            out = {k: [] for k in ("same step", "leave one out", "true mean")}
            for _ in range(5 * reps):
                net = Network(rng, 40, 5)
                hub = int(np.argmax(net.mu.mean(axis=1)))
                big = share * net.mu[:, step].sum() / net.mu[hub, step]
                lift = np.full(T, big)
                if before is not None:
                    lift[:step] = before
                if after is not None:
                    lift[step:] = after
                net.Y[hub] = rng.poisson(lift * net.mu[hub])
                ends = (net.i[hub], net.j[hub])
                near = np.isin(net.i, ends) | np.isin(net.j, ends)
                near[hub] = False
                far = ~near
                far[hub] = False
                for k, E in (
                    ("same step", net.exposure()),
                    ("leave one out", net.exposure(leave_one_out=True)),
                    ("true mean", net.mu),
                ):
                    _, _, mid, _ = lift_pvalues(net.Y, E, rng)
                    p = mid[:, step]
                    out[k].append([np.mean(p[near] < 0.05), np.mean(p[far] < 0.05)])
            for k, x in out.items():
                near, far = np.mean(x, axis=0)
                rows.append([label, f"{share:.0%}", k, near, far])
    header = ["heavy pair", "share of W", "exposure     "]
    header += ["its nodes' other pairs", "all other pairs"]
    show(
        "P3. False bursts (mid-p < 0.05) at the step where one heavy pair changes",
        header,
        rows,
    )


def burst_detection(rng, reps):
    """P4: which pair-steps are burst onsets, and which have lift > 1 now."""
    nc = "noise_corrected_filter"
    onset, level = {}, {}
    for rate, sds in ((r, s) for s in (2, 4) for r in RATES):
        for _ in range(reps):
            net = Network(rng, 30, rate, high_lift(rate, sds))
            snaps = net.snapshots()
            keep = np.s_[:, BURN:]
            # Later burst steps are neither onsets nor false alarms.
            judged = net.onset | (net.lift == 1) | ~net.changing[:, None]
            judged[:, :BURN] = False
            same = net.exposure()
            loo = net.exposure(leave_one_out=True)
            H = nb.kalman_backbone(snaps, nc, discrete="raw", n_sim=1, seed=0)
            static = -net.static_pvalues()
            bursts = {
                "lift filter, same-step exposure": -lift_pvalues(net.Y, same, rng)[2],
                "lift filter, leave one out": -lift_pvalues(net.Y, loo, rng)[2],
                "lift filter, true mean": -lift_pvalues(net.Y, net.mu, rng)[2],
                "window test, same-step exposure": -window_test(net.Y, same),
                "kalman_innovations": net.panel(H, "kalman_innovations", -10.0),
                "per-step test": static,
            }
            for k, s in bursts.items():
                ap = average_precision(net.onset[judged], s[judged])
                onset.setdefault((k, f"{sds} sd, rate {rate}"), []).append(ap)
            if sds > 2:
                continue
            H = nb.kalman_backbone(
                snaps, nc, discrete="raw", half_life=2, mode="filter", n_sim=1, seed=0
            )
            a, b = lift_posterior(net.Y, same, fit_delta(net.Y, same))
            last = rolling_sum(net.Y, 9, trailing=True)
            now = {
                "plift_level (a / b)": a / b,
                "posterior P(lift > 1)": -stats.gamma.logcdf(1, a, scale=1 / b),
                "last 9 steps summed, p-value": -net.static_pvalues(last),
                "last 9 steps summed, nc_score": net.static_pvalues(
                    last, "nc_score", -1.0
                ),
                "last 9 steps, (sum y + 1) / (sum e + 1)": (last + 1)
                / (rolling_sum(same, 9, trailing=True) + 1),
                "kalman_backbone, mode='filter'": -net.panel(H, "kalman_pvalues", 1.0),
                "per-step test": static,
            }
            for k, s in now.items():
                ap = average_precision(net.lift[keep] > 1, np.minimum(s, 1e300)[keep])
                level.setdefault((k, f"rate {rate}"), []).append(ap)
    tabulate("P4a. Average precision for burst onsets", "score", onset)
    tabulate(
        "P4b. Average precision for 'lift > 1 now', from past and present counts",
        "score",
        level,
    )


def lift_posterior(Y, E, delta, a0=1.0, b0=1.0):
    """Gamma parameters of the filtered lift."""
    _, size, prob = lift_filter(Y, E, delta, a0, b0)
    b_prior = E * prob / (1 - prob)
    return size + Y, b_prior + E


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--reps", type=int, default=2)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    # noise_corrected_filter warns that denoised weights are not counts.
    warnings.filterwarnings("ignore", message=".*not integer counts.*")
    start = time.perf_counter()
    streams = np.random.default_rng(args.seed).spawn(6)
    series_error(streams[0])
    denoised_backbones(streams[1], args.reps)
    model_calibration(streams[2])
    exposure_calibration(streams[3], args.reps)
    spillover(streams[4], args.reps)
    burst_detection(streams[5], args.reps)
    print(f"\n{args.reps} networks per cell, {time.perf_counter() - start:.0f} s")


if __name__ == "__main__":
    main()
