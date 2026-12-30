"""Two-state hidden Markov model for edge activity (array-only engine).

This private module is the numerical core of ``edge_persistence_hmm``
(issue #73).  It works on arrays only and knows nothing about graphs: the
public function in :mod:`nx_backbone.temporal` turns a temporal network
into an ``(E, T)`` observation array plus a mask and calls these functions.
numpy is imported lazily inside each function.

Model
-----
Each of ``E`` edges has a hidden state ``s_t`` in {0 (inactive), 1 (active)}
at each of ``T`` steps.  All edges share one set of parameters:

* **Transitions.** ``a01 = P(s_t = 1 | s_{t-1} = 0)`` and
  ``a10 = P(s_t = 0 | s_{t-1} = 1)``.
* **Initial distribution.** ``pi1 = P(s_1 = 1)``.  By default it is the
  stationary probability of the chain, ``pi1 = a01 / (a01 + a10)``, which
  treats the chain as having run long before the first step; when
  ``a01 = a10 = 0`` the chain is frozen, has no unique stationary
  distribution, and ``pi1 = 1/2`` is used.  ``fit_hmm(initial="fit")``
  estimates ``pi1`` as a free parameter instead, and a ``"pi1"`` entry in the
  parameters fixes it.
* **Emissions, ``observation="binary"``.**  A flag ``o_t`` in {0, 1} with
  ``P(o = 1 | s = 0) = alpha`` (false-positive rate) and
  ``P(o = 1 | s = 1) = 1 - beta`` (``beta`` is the miss rate).
* **Emissions, ``observation="pvalue"``.**  A p-value ``o_t`` in [0, 1] that
  is Uniform(0, 1) under ``s = 0`` and Beta(``a``, 1), with density
  ``a * p**(a - 1)``, under ``s = 1``.  With ``0 < a < 1`` the active state
  concentrates p-values near 0.  This beta-uniform emission is a modeling
  choice of this library; no source for it was checked, so none is cited.
* **Unknown steps.**  Where ``mask`` is False (the edge is not eligible at
  that step), the emission is 1 for both states: the hidden chain still runs
  through the step, but the step carries no evidence.  Observation values at
  unknown steps are ignored; they may be NaN.

Identifiability
---------------
Swapping the labels of the two states gives the same likelihood, so the
binary model imposes ``alpha < 1 - beta`` (an active edge is observed more
often than an inactive one).  When every swap-affected parameter (``a01``,
``a10``, ``alpha``, ``beta`` and a fitted ``pi1``) is free, an iterate that
violates the constraint is relabeled: ``(a01, a10, alpha, beta, pi1)``
becomes ``(a10, a01, 1 - beta, 1 - alpha, 1 - pi1)``.  When some of them are
fixed, relabeling would change a fixed value, so the free emission
parameters are instead pulled back inside the constraint, and the result
records ``constrained=True`` with a :class:`RuntimeWarning`.  The p-value
model has no label symmetry (state 0 is exactly uniform); there ``a`` is
kept in ``(0, 1)``.

Algorithms
----------
* :func:`forward_backward`: scaled forward-backward recursions, vectorized
  over edges (a Python loop over the ``T`` steps only).  It returns the
  posterior ``P(s_t = 1 | o_{1:T})`` and each edge's log-likelihood.  When the
  chain switches rarely or never, hundreds of steps of evidence for one state
  can push the other state's forward probability below the smallest float
  although later steps make it the likely one.  Such edges are found by an
  identity that then fails (see :func:`_forward_backward`) and are computed
  in log space, which has no such limit.  An edge
  whose observations have probability zero under the parameters gets a
  log-likelihood of ``-inf`` and NaN posteriors.
* :func:`viterbi`: the most likely state path, in log space and vectorized
  over edges.  Ties are broken deterministically toward the inactive state:
  among equally likely final states, and among equally likely predecessors
  in the backtrace, state 0 wins.  The returned path is therefore the most
  likely path that is smallest when paths are compared from the last step
  backward (0 before 1).
* :func:`fit_hmm`: Baum-Welch (EM) with the expected counts pooled over all
  edges, so every edge shares one parameter set.  Any subset of parameters
  can be fixed.  Convergence is declared when no free parameter moves by
  more than ``tol`` in one iteration; otherwise a :class:`RuntimeWarning` is
  emitted after ``max_iter`` iterations.  The M-step is exact, so the
  log-likelihood never decreases (unless a free emission parameter is
  clipped to the identifiability constraint).  With ``initial="fit"`` or a
  fixed ``pi1`` the transition update is the usual Baum-Welch ratio of
  expected counts.  With the default stationary initial distribution
  ``pi1`` depends on ``(a01, a10)``, so the first step's state is evidence
  on them too and the ratio is not the maximum;
  :func:`_transition_step` maximizes the expected log-likelihood with that
  term (issue #163).
* :func:`fit_hmm_classes`: EM for a mixture of K chains over the edges, whose
  classes have their own transitions and share the emissions (issue #112).
"""

import math
import warnings

import networkx as nx

from nx_backbone._params import check_solver
from nx_backbone._typing import as_generator

__all__: list[str] = []

OBSERVATIONS = ("binary", "pvalue")
_TRANSITION_NAMES = ("a01", "a10")
_EMISSION_NAMES = {"binary": ("alpha", "beta"), "pvalue": ("a",)}
_INITIALS = ("stationary", "fit")

# Distance kept from the identifiability boundary (alpha + beta = 1, a = 1)
# when a free parameter has to be pulled back inside it.
_MARGIN = 1e-6

# Starting values of free parameters when the caller gives none.
_DEFAULT_START = {
    "a01": 0.1,
    "a10": 0.1,
    "alpha": 0.1,
    "beta": 0.1,
    "a": 0.2,
    "pi1": 0.5,
}
# Ranges of the random starting values of the extra EM starts.
_START_RANGES = {
    "a01": (0.01, 0.5),
    "a10": (0.01, 0.5),
    "alpha": (0.01, 0.3),
    "beta": (0.01, 0.3),
    "a": (0.05, 0.8),
    "pi1": (0.1, 0.9),
}


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


def _check_observation(observation):
    if observation not in OBSERVATIONS:
        raise nx.NetworkXError(
            f"observation must be one of {OBSERVATIONS}, not {observation!r}."
        )


def _param_names(observation):
    return _TRANSITION_NAMES + _EMISSION_NAMES[observation]


def _check_values(params, observation):
    """Raise unless every given parameter is a finite number in range."""
    allowed = (*_param_names(observation), "pi1")
    for name, value in params.items():
        if name not in allowed:
            raise nx.NetworkXError(
                f"Unknown HMM parameter {name!r} for observation="
                f"{observation!r}; expected some of {allowed}."
            )
        if name == "pi1" and value is None:
            continue
        try:
            value = float(value)
        except (TypeError, ValueError):
            raise nx.NetworkXError(
                f"HMM parameter {name!r} must be a number, not {value!r}."
            ) from None
        if name == "a":
            if not 0.0 < value < 1.0:
                raise nx.NetworkXError(
                    f"HMM parameter 'a' must be in (0, 1), not {value}."
                )
        elif not 0.0 <= value <= 1.0:
            raise nx.NetworkXError(
                f"HMM parameter {name!r} must be in [0, 1], not {value}."
            )


def _check_complete(params, observation):
    """Return a float copy of *params*, which must name every parameter."""
    _check_values(params, observation)
    missing = [n for n in _param_names(observation) if n not in params]
    if missing:
        raise nx.NetworkXError(f"Missing HMM parameters: {missing}.")
    out = {n: float(params[n]) for n in _param_names(observation)}
    if params.get("pi1") is not None:
        out["pi1"] = float(params["pi1"])
    if observation == "binary" and not out["alpha"] < 1.0 - out["beta"]:
        raise nx.NetworkXError(
            "HMM parameters must satisfy alpha < 1 - beta (an active edge is "
            f"observed more often than an inactive one); got alpha="
            f"{out['alpha']}, beta={out['beta']}."
        )
    return out


def _prepare(obs, mask, observation):
    """Validate and return ``(obs, mask)`` as float and bool ``(E, T)`` arrays.

    Unknown steps (``mask`` False, or a non-finite value) get value 0 so that
    arithmetic on them is harmless; their emissions are set to 1 later.
    """
    import numpy as np

    _check_observation(observation)
    o = np.array(obs, dtype=float)
    if o.ndim != 2:
        raise nx.NetworkXError(
            f"obs must be a 2-D (edges, steps) array, not {o.ndim}-D."
        )
    if mask is None:
        m = np.ones(o.shape, dtype=bool)
    else:
        m = np.array(mask, dtype=bool)
        if m.shape != o.shape:
            raise nx.NetworkXError(
                f"mask has shape {m.shape}, but obs has shape {o.shape}."
            )
    m &= np.isfinite(o)
    o[~m] = 0.0
    known = o[m]
    if observation == "binary":
        if not np.all((known == 0.0) | (known == 1.0)):
            raise nx.NetworkXError(
                "observation='binary' needs 0/1 values at known steps."
            )
    elif not np.all((known >= 0.0) & (known <= 1.0)):
        raise nx.NetworkXError("observation='pvalue' needs values in [0, 1].")
    return o, m


# ---------------------------------------------------------------------------
# Model pieces
# ---------------------------------------------------------------------------


def _initial_pi1(p):
    if p.get("pi1") is not None:
        return p["pi1"]
    total = p["a01"] + p["a10"]
    return 0.5 if total == 0.0 else p["a01"] / total


def _transition_matrix(p):
    import numpy as np

    return np.array([[1.0 - p["a01"], p["a01"]], [p["a10"], 1.0 - p["a10"]]])


def _log_p(o, m):
    """``log(o)`` at known steps (0 elsewhere), with p = 0 clipped to tiny."""
    import numpy as np

    return np.where(m, np.log(np.clip(o, np.finfo(float).tiny, 1.0)), 0.0)


def _emissions(o, m, p, observation):
    """Return the ``(E, T, 2)`` emission likelihoods ``P(o_t | s_t = k)``."""
    import numpy as np

    B = np.ones((*o.shape, 2))
    if observation == "binary":
        B[..., 0] = np.where(o == 1.0, p["alpha"], 1.0 - p["alpha"])
        B[..., 1] = np.where(o == 1.0, 1.0 - p["beta"], p["beta"])
    else:
        a = p["a"]
        B[..., 1] = a * np.exp((a - 1.0) * _log_p(o, m))
    B[~m] = 1.0
    return B


def _forward_backward(B, A, pi, *, want_xi=False):
    """Scaled forward-backward on emission array *B* of shape ``(E, T, 2)``.

    Returns ``(gamma, loglik, xi)``: posterior state probabilities
    ``(E, T, 2)``, per-edge log-likelihoods ``(E,)`` and, if requested, the
    expected transition counts summed over steps ``(E, 2, 2)`` (else None).

    With this scaling ``fwd[t] @ bwd[t] = 1`` at every step.  If a forward
    probability underflows to 0, either it does not matter (its backward
    factor is a finite float, so the lost product is below 1e-15) or that
    factor overflows and the identity fails.  Rows in which it fails (or in
    which the transition counts do not sum to ``T - 1``), and rows that look
    impossible (which an underflow can also cause), are recomputed in log
    space.  Normalizing the backward vectors separately
    would not do: then both factors can underflow, and 0 / 0 remains.
    """
    import numpy as np

    E, T, _ = B.shape
    fwd = np.empty((E, T, 2))
    c = np.ones((E, T))
    bad = np.zeros(E, dtype=bool)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        for t in range(T):
            a = pi[None, :] * B[:, 0] if t == 0 else (fwd[:, t - 1] @ A) * B[:, t]
            ct = a.sum(axis=1)
            zero = ct <= 0.0
            bad |= zero
            ct[zero] = 1.0
            c[:, t] = ct
            fwd[:, t] = a / ct[:, None]
        bwd = np.ones((E, T, 2))
        for t in range(T - 2, -1, -1):
            bwd[:, t] = ((B[:, t + 1] * bwd[:, t + 1]) @ A.T) / c[:, t + 1, None]
        gamma = fwd * bwd
        total = gamma.sum(axis=2, keepdims=True)
        redo = bad | ~(np.abs(total[..., 0] - 1.0) <= 1e-8).all(axis=1)
        # Guard against rounding: rows are probability vectors.
        gamma /= total
        loglik = np.log(c).sum(axis=1)
        xi = None
        if want_xi:
            if T > 1:
                nxt = (B[:, 1:] * bwd[:, 1:]) / c[:, 1:, None]
                xi = np.einsum("eti,ij,etj->eij", fwd[:, :-1], A, nxt)
            else:
                xi = np.zeros((E, 2, 2))
            # An overflow here can miss gamma; the counts sum to T - 1.
            off = np.abs(xi.sum(axis=(1, 2)) - max(T - 1, 0))
            redo |= ~(off <= 1e-8 * T)
    if redo.any():
        gamma[redo], loglik[redo], xi_redo = _log_forward_backward(
            B[redo], A, pi, want_xi=want_xi
        )
        if xi is not None:
            xi[redo] = xi_redo
    return gamma, loglik, xi


def _log_forward_backward(B, A, pi, *, want_xi=False):
    """:func:`_forward_backward` in log space: slower, but it cannot underflow.

    Rows whose observations are impossible get ``-inf`` and NaN.
    """
    import numpy as np

    E, T, _ = B.shape
    with np.errstate(divide="ignore", invalid="ignore"):
        lB, lA = np.log(B), np.log(A)
        fwd = np.empty((E, T, 2))
        fwd[:, 0] = np.log(pi) + lB[:, 0]
        for t in range(1, T):
            prev = fwd[:, t - 1, :, None] + lA  # (edge, from, to)
            fwd[:, t] = np.logaddexp(prev[:, 0], prev[:, 1]) + lB[:, t]
        ahead = np.zeros((E, T, 2))  # log P(o_t, o_{t+1}, ... | s_t)
        bwd = np.zeros((E, T, 2))
        for t in range(T - 1, -1, -1):
            if t < T - 1:
                nxt = lA + ahead[:, t + 1, None, :]  # (edge, from, to)
                bwd[:, t] = np.logaddexp(nxt[..., 0], nxt[..., 1])
            ahead[:, t] = lB[:, t] + bwd[:, t]
        loglik = np.logaddexp(fwd[:, -1, 0], fwd[:, -1, 1])
        ll = loglik[:, None, None]
        gamma = np.exp(fwd + bwd - ll)
        gamma /= gamma.sum(axis=2, keepdims=True)
        xi = None
        if want_xi:
            xi = np.empty((E, 2, 2))
            for i in range(2):
                for j in range(2):
                    x = fwd[:, :-1, i] + lA[i, j] + ahead[:, 1:, j]
                    xi[:, i, j] = np.exp(x - loglik[:, None]).sum(axis=1)
    bad = np.isneginf(loglik)
    gamma[bad] = math.nan
    if xi is not None:
        xi[bad] = math.nan
    return gamma, loglik, xi


# ---------------------------------------------------------------------------
# Public (within the package) entry points
# ---------------------------------------------------------------------------


def forward_backward(obs, mask, params, *, observation="binary"):
    """Posterior activity probabilities and log-likelihoods.

    Parameters
    ----------
    obs : array_like, shape (E, T)
        Observations: 0/1 flags (``observation="binary"``) or p-values.
    mask : array_like of bool, shape (E, T), or None
        True where the step is known (eligible).  None means all known.
        Non-finite observations are treated as unknown as well.
    params : dict
        ``a01``, ``a10`` and the emission parameters (``alpha`` and ``beta``,
        or ``a``); optionally ``pi1`` (default: stationary).
    observation : {"binary", "pvalue"}
        Emission model.

    Returns
    -------
    posterior : ndarray, shape (E, T)
        ``P(s_t = 1 | o_{1:T})``.  NaN for an edge whose observations are
        impossible under *params*.
    loglik : ndarray, shape (E,)
        ``log P(o_{1:T})`` per edge (``-inf`` if impossible).
    """
    import numpy as np

    o, m = _prepare(obs, mask, observation)
    p = _check_complete(params, observation)
    pi1 = _initial_pi1(p)
    gamma, loglik, _ = _forward_backward(
        _emissions(o, m, p, observation),
        _transition_matrix(p),
        np.array([1.0 - pi1, pi1]),
    )
    return gamma[..., 1], loglik


def viterbi(obs, mask, params, *, observation="binary"):
    """Most likely hidden state path for every edge.

    Parameters
    ----------
    obs, mask, params, observation
        As in :func:`forward_backward`.

    Returns
    -------
    path : ndarray of int8, shape (E, T)
        The maximum a posteriori state sequence (1 = active).  Ties go to
        the inactive state (see the module docstring).
    """
    import numpy as np

    o, m = _prepare(obs, mask, observation)
    p = _check_complete(params, observation)
    pi1 = _initial_pi1(p)
    E, T = o.shape
    path = np.zeros((E, T), dtype=np.int8)
    if T == 0 or E == 0:
        return path
    with np.errstate(divide="ignore"):
        logB = np.log(_emissions(o, m, p, observation))
        logA = np.log(_transition_matrix(p))
        delta = np.log(np.array([1.0 - pi1, pi1]))[None, :] + logB[:, 0]
    psi = np.zeros((E, T, 2), dtype=np.int8)
    for t in range(1, T):
        cand = delta[:, :, None] + logA[None, :, :]  # (edge, from, to)
        # np.argmax returns the first maximum: ties go to state 0.
        psi[:, t] = np.argmax(cand, axis=1)
        delta = cand.max(axis=1) + logB[:, t]
    path[:, T - 1] = np.argmax(delta, axis=1)
    rows = np.arange(E)
    for t in range(T - 1, 0, -1):
        path[:, t - 1] = psi[rows, t, path[:, t]]
    return path


def _canonicalize(p, observation, fixed, swappable):
    """Impose identifiability on *p* in place; return (swapped, constrained)."""
    if observation == "pvalue":
        if p["a"] >= 1.0 - _MARGIN:
            p["a"] = 1.0 - _MARGIN
            return False, True
        return False, False
    if p["alpha"] + p["beta"] <= 1.0 - _MARGIN:
        return False, False
    if swappable and p["alpha"] + p["beta"] > 1.0:
        p["a01"], p["a10"] = p["a10"], p["a01"]
        p["alpha"], p["beta"] = 1.0 - p["beta"], 1.0 - p["alpha"]
        if p.get("pi1") is not None:
            p["pi1"] = 1.0 - p["pi1"]
        if p["alpha"] + p["beta"] <= 1.0 - _MARGIN:
            return True, False
        swapped = True
    else:
        swapped = False
    # Pull the free emission parameters back inside alpha + beta < 1.
    limit = 1.0 - _MARGIN
    free = [n for n in ("alpha", "beta") if n not in fixed]
    if not free:
        # Both fixed by the caller (validated to satisfy alpha < 1 - beta).
        return swapped, False
    if len(free) == 2:
        scale = limit / (p["alpha"] + p["beta"])
        p["alpha"] *= scale
        p["beta"] *= scale
    else:
        (name,) = free
        other = "beta" if name == "alpha" else "alpha"
        p[name] = max(0.0, limit - p[other])
    return swapped, True


# Smallest value of a01 + a10 that a stationary fit returns.  At exactly 0 the
# chain is frozen and pi1 is no longer defined by the two probabilities.
_MIN_SWITCHING = 1e-12
# Below this expected number of edges a class of a mixture is empty and keeps its
# transitions: counts this small lose their precision, then overflow as ratios.
_EMPTY = 1e-290


def _one_transition(up, stay, other):
    """Maximize ``up log(x) + stay log(1 - x) - log(other + x)`` on [0, 1].

    The M-step for one of ``(a01, a10)`` when the *other* is fixed and above
    0.  The derivative is zero at the roots of a quadratic, of which exactly
    one is the maximum.
    """
    q2 = 1.0 - up - stay
    q1 = up * (1.0 - other) - stay * other - 1.0
    q0 = up * other
    root = math.sqrt(max(q1 * q1 - 4.0 * q2 * q0, 0.0))
    # Two forms of the same root; each avoids cancellation for its sign of q1.
    x = 2.0 * q0 / (root - q1) if q1 < 0.0 else (-q1 - root) / (2.0 * q2)
    return min(max(x, 0.0), 1.0)


def _one_free(up, stay, switches, other, old):
    """The free one of ``(a01, a10)`` when the *other* is fixed."""
    if other > 0.0:
        return _one_transition(up, stay, other)
    # The other state is never left.  Either the chain is frozen (pi1 = 1/2),
    # and any switching would make the first state impossible for some edges,
    # or every edge starts in the other state and the first step says nothing.
    if old == 0.0:
        return old
    if switches + stay <= 0.0:
        return old
    return max(switches / (switches + stay), _MIN_SWITCHING)


def _two_transitions(up0, stay0, up1, stay1, switches, old):
    """Maximize the M-step objective over both ``a01`` and ``a10``.

    The objective is ``up0 log(a01) + stay0 log(1 - a01) + up1 log(a10) +
    stay1 log(1 - a10) - log(a01 + a10)``, with counts per edge, where ``up0 +
    up1`` is 1 plus the expected number of *switches*.  With ``lam = 1 / (a01 +
    a10)`` held fixed, each probability solves its own quadratic; ``lam`` is
    then the root of a monotone function, found by bisection from the *old*
    value of ``a01 + a10``.
    """

    def solve(up, stay, lam):
        """The probability x at *lam*, and ``up - lam x``, without rounding."""
        if up == 0.0:
            return 0.0, 0.0
        if stay == 0.0:
            return min(1.0, up / lam), max(up - lam, 0.0)
        q = up + stay - lam
        root = math.sqrt(q * q + 4.0 * lam * stay)
        x = min(2.0 * up / (up + stay + lam + root), 1.0)
        # up - lam x = stay x / (1 - x), from the form that does not cancel.
        if q > 0.0:
            return x, 0.5 * x * (q + root)
        return x, 2.0 * lam * stay * x / (root - q) if root > q else 0.0

    def excess(lam):
        return solve(up0, stay0, lam)[1] + solve(up1, stay1, lam)[1] - switches

    lo, hi = 0.5, 1.0 / _MIN_SWITCHING
    lam = min(max(1.0 / old, lo), hi)
    gap = excess(lam)
    if gap > 0.0:
        lo, step = lam, 2.0
        while lo * step < hi and excess(lo * step) > 0.0:
            lo, step = lo * step, step * step
        hi = min(lo * step, hi)
    elif gap < 0.0:
        hi, step = lam, 2.0
        while hi / step > lo and excess(hi / step) < 0.0:
            hi, step = hi / step, step * step
        lo = max(hi / step, lo)
    if gap != 0.0:
        while True:
            lam = 0.5 * (lo + hi) if hi < 4.0 * lo else math.sqrt(lo * hi)
            if not lo < lam < hi:
                lam = hi
                break
            if excess(lam) > 0.0:
                lo = lam
            else:
                hi = lam
    return solve(up0, stay0, lam)[0], solve(up1, stay1, lam)[0]


def _transition_step(gamma, xi, p, fixed, stationary):
    """Maximize the expected log-likelihood over the free transitions.

    If ``pi1`` is a parameter of its own, the maximum is the ratio of expected
    counts.  If it is *stationary*, ``a01 / (a01 + a10)``, the first step's
    state is evidence on the transitions too.
    """
    a01, a10 = p["a01"], p["a10"]
    free01, free10 = "a01" not in fixed, "a10" not in fixed
    trans = xi.sum(axis=0)
    if not stationary:
        out0, out1 = trans[0].sum(), trans[1].sum()
        if free01 and out0 > 0.0:
            a01 = float(trans[0, 1] / out0)
        if free10 and out1 > 0.0:
            a10 = float(trans[1, 0] / out1)
        return a01, a10
    first = gamma[:, 0].sum(axis=0) if gamma.shape[1] else gamma.sum(axis=(0, 1))
    n = float(first.sum())
    if n < _EMPTY or not (free01 or free10):
        return a01, a10
    # Counts per edge: the first state adds to the switches into it.
    (stay0, up0), (up1, stay1) = (trans / n).tolist()
    switches = up0 + up1
    up0 += float(first[1]) / n
    up1 += float(first[0]) / n
    if free01 and free10:
        if a01 + a10 == 0.0:
            a01 = a10 = 0.5 * _MIN_SWITCHING
        return _two_transitions(up0, stay0, up1, stay1, switches, a01 + a10)
    if free01:
        a01 = _one_free(up0, stay0, switches, a10, a01)
    else:
        a10 = _one_free(up1, stay1, switches, a01, a10)
    return a01, a10


def _emission_step(o, m, gamma, p, observation):
    """Pooled maximization step for the emission parameters."""
    new = {n: p[n] for n in _EMISSION_NAMES[observation]}
    g0 = gamma[..., 0] * m
    g1 = gamma[..., 1] * m
    if observation == "binary":
        n0 = g0.sum()
        if n0 > 0.0:
            new["alpha"] = float((g0 * o).sum() / n0)
        n1 = g1.sum()
        if n1 > 0.0:
            new["beta"] = float((g1 * (1.0 - o)).sum() / n1)
    else:
        n1 = g1.sum()
        s = -(g1 * _log_p(o, m)).sum()
        if n1 > 0.0:
            new["a"] = float(n1 / s) if s > 0.0 else 1.0
    return new


def _m_step(o, m, gamma, xi, p, observation, fixed, fit_pi1):
    """Pooled maximization step; returns the updated parameter dict."""
    new = dict(p)
    stationary = p.get("pi1") is None
    new["a01"], new["a10"] = _transition_step(gamma, xi, p, fixed, stationary)
    new.update(_emission_step(o, m, gamma, p, observation))
    if fit_pi1 and gamma.shape[0] and gamma.shape[1]:
        new["pi1"] = float(gamma[:, 0, 1].mean())
    new.update(fixed)
    return new


def _em(o, m, start, fixed, observation, fit_pi1, max_iter, tol):
    """Run EM from *start*; return the final parameters and diagnostics."""
    import numpy as np

    names = list(_param_names(observation)) + (["pi1"] if fit_pi1 else [])
    swappable = not (set(fixed) & {"a01", "a10", "alpha", "beta", "pi1"})
    p = dict(start)
    swapped, constrained = _canonicalize(p, observation, fixed, swappable)
    converged = False
    n_iter = 0
    history = []
    for n_iter in range(1, max_iter + 1):  # noqa: B007 - used after the loop
        pi1 = _initial_pi1(p)
        gamma, loglik, xi = _forward_backward(
            _emissions(o, m, p, observation),
            _transition_matrix(p),
            np.array([1.0 - pi1, pi1]),
            want_xi=True,
        )
        total = float(loglik.sum())
        if not math.isfinite(total):
            raise nx.NetworkXError(
                "Some observations have probability zero under the HMM "
                f"parameters {p}; free or change the fixed parameters."
            )
        if not (np.isfinite(gamma).all() and np.isfinite(xi).all()):
            # NaN counts would leave the parameters where they are, which
            # looks like convergence (#151).
            raise nx.NetworkXError(
                f"The HMM posteriors are not finite under the parameters {p}."
            )
        history.append(total)
        new = _m_step(o, m, gamma, xi, p, observation, fixed, fit_pi1)
        s, c = _canonicalize(new, observation, fixed, swappable)
        swapped |= s
        constrained = c  # whether the final parameters sit on the constraint
        change = max(abs(new[n] - p[n]) for n in names) if names else 0.0
        p = new
        if change <= tol:
            converged = True
            break
    return {
        "params": p,
        "n_iter": n_iter,
        "converged": converged,
        "label_swapped": swapped,
        "constrained": constrained,
        "loglik_history": history,
    }


def _check_fit_options(fixed, observation, initial, max_iter, tol, n_init):
    """Validate the options of a fit and return *fixed* as a dict of floats."""
    if initial not in _INITIALS:
        raise nx.NetworkXError(f"initial must be one of {_INITIALS}, not {initial!r}.")
    check_solver(max_iter, tol)
    if n_init < 1:
        raise nx.NetworkXError(f"n_init must be at least 1, not {n_init}.")
    fixed = {} if fixed is None else dict(fixed)
    _check_values(fixed, observation)
    fixed = {k: float(v) for k, v in fixed.items() if v is not None}
    if (
        observation == "binary"
        and {"alpha", "beta"} <= set(fixed)
        and not fixed["alpha"] < 1.0 - fixed["beta"]
    ):
        raise nx.NetworkXError(
            "Fixed HMM parameters must satisfy alpha < 1 - beta; got "
            f"alpha={fixed['alpha']}, beta={fixed['beta']}."
        )
    for name in ("alpha", "beta"):
        if name in fixed and fixed[name] >= 1.0 - _MARGIN:
            raise nx.NetworkXError(f"Fixed {name!r} must be below 1.")
    return fixed


def _warn_fit(best, observation, max_iter, tol, fixed):
    """Warn if a fit did not converge or sits on the identifiability boundary."""
    if not best["converged"]:
        warnings.warn(
            f"HMM EM did not converge in {max_iter} iterations "
            f"(tol={tol:g}); the fitted parameters may be inaccurate.",
            RuntimeWarning,
            stacklevel=4,
        )
    if best["constrained"]:
        if "a" in fixed:
            message = (
                f"The fixed HMM parameter a={fixed['a']!r} is too close to 1, where "
                f"both states look the same; a={1.0 - _MARGIN!r} was used."
            )
        elif observation == "pvalue":
            message = (
                "HMM identifiability constraint a < 1 was enforced by clipping: "
                "the fitted active state does not concentrate p-values near 0, "
                "so the two states are nearly indistinguishable; try n_init > 1 "
                "or fix some parameters."
            )
        else:
            message = (
                "HMM identifiability constraint alpha < 1 - beta was enforced "
                "by clipping a free parameter: the two states are nearly "
                "indistinguishable, or fixed parameters push the fit onto the "
                "boundary; try n_init > 1 or other fixed parameters."
            )
        warnings.warn(message, RuntimeWarning, stacklevel=4)


def fit_hmm(
    obs,
    mask=None,
    *,
    observation="binary",
    init=None,
    fixed=None,
    initial="stationary",
    max_iter=2000,
    tol=1e-6,
    n_init=1,
    seed=None,
):
    """Fit the shared HMM parameters by pooled Baum-Welch (EM).

    Parameters
    ----------
    obs, mask, observation
        As in :func:`forward_backward`.
    init : dict or None
        Starting values for free parameters (defaults: ``a01 = a10 = 0.1``,
        ``alpha = beta = 0.1``, ``a = 0.2``, ``pi1 = 0.5``).
    fixed : dict or None
        Parameters held at the given values.  Any subset of ``a01``, ``a10``,
        the emission parameters and ``pi1`` may be fixed; fixing ``pi1``
        overrides *initial*.
    initial : {"stationary", "fit"}
        Initial distribution: the chain's stationary distribution (default)
        or a free parameter ``pi1`` estimated by EM.
    max_iter : int
        Maximum number of EM iterations per start.
    tol : float
        Convergence tolerance on the largest change of a free parameter.
    n_init : int
        Number of starts.  The first uses *init* (or the defaults); the
        others draw random starting values with *seed*.  The start with the
        highest final log-likelihood wins.
    seed : integer, random_state, or None
        Random number generation state for the extra starts.

    Returns
    -------
    result : dict
        ``params`` (fitted values, with ``pi1`` the initial probability
        actually used), ``loglik`` (total, at ``params``), ``n_iter``,
        ``converged``, ``label_swapped``, ``constrained``,
        ``loglik_history``, ``posterior`` ``(E, T)``, ``loglik_edges``
        ``(E,)`` and ``path`` ``(E, T)`` (Viterbi, int8).

    Warns
    -----
    RuntimeWarning
        If EM does not converge within *max_iter* iterations, or if the
        identifiability constraint had to be enforced by clipping.
    """
    import numpy as np

    o, m = _prepare(obs, mask, observation)
    fixed = _check_fit_options(fixed, observation, initial, max_iter, tol, n_init)
    init = {} if init is None else dict(init)
    _check_values(init, observation)
    fit_pi1 = initial == "fit" and "pi1" not in fixed
    names = list(_param_names(observation)) + (["pi1"] if fit_pi1 else [])

    def start_from(values):
        p = {n: float(values.get(n, _DEFAULT_START[n])) for n in names}
        p.update(fixed)
        if "pi1" not in fixed and not fit_pi1:
            p.pop("pi1", None)
        return p

    starts = [start_from(init)]
    if n_init > 1:
        rng = as_generator(seed)
        for _ in range(n_init - 1):
            starts.append(
                start_from({n: rng.uniform(*_START_RANGES[n]) for n in names})
            )

    best = None
    for start in starts:
        run = _em(o, m, start, fixed, observation, fit_pi1, max_iter, tol)
        p = run["params"]
        pi1 = _initial_pi1(p)
        gamma, loglik, _ = _forward_backward(
            _emissions(o, m, p, observation),
            _transition_matrix(p),
            np.array([1.0 - pi1, pi1]),
        )
        run["loglik"] = float(loglik.sum())
        run["posterior"] = gamma[..., 1]
        run["loglik_edges"] = loglik
        if best is None or run["loglik"] > best["loglik"]:
            best = run

    _warn_fit(best, observation, max_iter, tol, fixed)
    params = dict(best["params"])
    params["pi1"] = _initial_pi1(params)
    best["params"] = params
    best["path"] = viterbi(o, m, params, observation=observation)
    return best


# ---------------------------------------------------------------------------
# Mixture of chains: edge classes
# ---------------------------------------------------------------------------

# Range of a10 over the classes in the first EM start: from spells of about 20
# steps to spells of about 2.
_CLASS_A10 = (0.05, 0.6)


def _class_starts(K, names, fixed, fit_pi1, observation, rng):
    """One EM start: a list of K parameter dicts that share the emissions.

    Without *rng* the classes get equally spaced (in log a10) switching rates,
    from slow to fast; with it, random values from the single-chain ranges.
    """
    import numpy as np

    emissions = _EMISSION_NAMES[observation]
    if rng is None:
        a10 = np.geomspace(*_CLASS_A10, K)
        shared = {n: _DEFAULT_START[n] for n in emissions}
        classes = [{"a01": min(x, 0.5), "a10": x} for x in a10]
    else:
        shared = {n: rng.uniform(*_START_RANGES[n]) for n in emissions}
        classes = [
            {n: rng.uniform(*_START_RANGES[n]) for n in _TRANSITION_NAMES}
            for _ in range(K)
        ]
    out = []
    for c in classes:
        p = {n: float(x) for n, x in {**c, **shared}.items()}
        if fit_pi1:
            p["pi1"] = _DEFAULT_START["pi1"]
        p.update(fixed)
        out.append(p)
    return out


def _canonicalize_classes(classes, observation, fixed, swappable):
    """:func:`_canonicalize` for classes that share their emissions."""
    flags = [_canonicalize(p, observation, fixed, swappable) for p in classes]
    # The emissions are equal, so every class is treated alike.
    return flags[0]


def _mixture_e_step(o, m, classes, weights, observation, *, want_xi):
    """Responsibilities, per-class posteriors and counts, and log-likelihoods."""
    import numpy as np

    B = _emissions(o, m, classes[0], observation)  # shared by the classes
    gammas, xis, logliks = [], [], []
    for p in classes:
        pi1 = _initial_pi1(p)
        gamma, loglik, xi = _forward_backward(
            B, _transition_matrix(p), np.array([1.0 - pi1, pi1]), want_xi=want_xi
        )
        gammas.append(gamma)
        xis.append(xi)
        logliks.append(loglik)
    with np.errstate(divide="ignore"):
        joint = np.stack(logliks, axis=1) + np.log(weights)
    top = joint.max(axis=1, initial=-np.inf, keepdims=True)
    possible = np.isfinite(top)
    rel = np.exp(np.where(possible, joint - np.where(possible, top, 0.0), -np.inf))
    norm = rel.sum(axis=1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        resp = rel / norm
        loglik = np.where(possible, top + np.log(norm), -np.inf)[:, 0]
    # A class that cannot produce an edge's observations has NaN posteriors
    # and no responsibility for it.
    for k in range(len(classes)):
        none = resp[:, k] == 0.0
        gammas[k][none] = 0.0
        if want_xi:
            xis[k][none] = 0.0
    return resp, gammas, xis, loglik


def _em_classes(o, m, start, fixed, observation, fit_pi1, max_iter, tol):
    """EM for a mixture of chains with shared emissions, from one start."""
    import numpy as np

    K = len(start)
    names = list(_param_names(observation)) + (["pi1"] if fit_pi1 else [])
    swappable = not (set(fixed) & {"a01", "a10", "alpha", "beta", "pi1"})
    classes = [dict(p) for p in start]
    weights = np.full(K, 1.0 / K)
    swapped, constrained = _canonicalize_classes(classes, observation, fixed, swappable)
    converged = False
    n_iter = 0
    history = []
    for n_iter in range(1, max_iter + 1):  # noqa: B007 - used after the loop
        resp, gammas, xis, loglik = _mixture_e_step(
            o, m, classes, weights, observation, want_xi=True
        )
        total = float(loglik.sum())
        if not math.isfinite(total):
            raise nx.NetworkXError(
                "Some observations have probability zero under every class of "
                f"the HMM ({classes}); free or change the fixed parameters."
            )
        history.append(total)
        size = resp.sum(axis=0)
        gammas = [g * resp[:, k, None, None] for k, g in enumerate(gammas)]
        # Emissions from the counts of all classes; transitions per class.
        emissions = _emission_step(o, m, sum(gammas), classes[0], observation)
        new = []
        for k, p in enumerate(classes):
            q = {**p, **emissions}
            q["a01"], q["a10"] = _transition_step(
                gammas[k],
                xis[k] * resp[:, k, None, None],
                p,
                fixed,
                p.get("pi1") is None,
            )
            if fit_pi1 and size[k] > 0.0:
                q["pi1"] = float(gammas[k][:, 0, 1].sum() / size[k])
            q.update(fixed)
            new.append(q)
        s, constrained = _canonicalize_classes(new, observation, fixed, swappable)
        swapped |= s
        new_weights = size / size.sum()
        change = max(
            float(np.abs(new_weights - weights).max()),
            *(abs(q[n] - p[n]) for p, q in zip(classes, new) for n in names),
        )
        classes, weights = new, new_weights
        if change <= tol:
            converged = True
            break
    return {
        "classes": classes,
        "weights": weights,
        "n_iter": n_iter,
        "converged": converged,
        "label_swapped": swapped,
        "constrained": constrained,
        "loglik_history": history,
    }


def fit_hmm_classes(
    obs,
    mask=None,
    *,
    n_classes=2,
    observation="binary",
    fixed=None,
    initial="stationary",
    max_iter=2000,
    tol=1e-6,
    n_init=1,
    seed=None,
):
    """Fit a mixture of *n_classes* chains over the edges by EM.

    Every edge belongs to one of K latent classes for all of its steps (a
    mixed Markov model).  A class has its own transition probabilities (and
    ``pi1``) and a share ``weight`` of the edges; the emission parameters are
    shared, so that "active" means the same thing in every class.  EM
    alternates the posterior probabilities of the classes given each edge's
    observations (its *responsibilities*) with the weighted updates of
    :func:`fit_hmm`.

    Parameters
    ----------
    obs, mask, observation, initial, max_iter, tol
        As in :func:`fit_hmm`; *tol* also applies to the class weights.
    n_classes : int
        Number of classes K.
    fixed : dict or None
        As in :func:`fit_hmm`; a fixed value holds in every class.
    n_init : int
        Number of starts.  In the first, the classes' switching rates are
        spread from slow to fast; the others are random.
    seed : integer, random_state, or None
        Random number generation state for the extra starts.

    Returns
    -------
    result : dict
        As :func:`fit_hmm`, with ``params`` holding only the shared emission
        parameters and ``classes`` a list of dicts (``a01``, ``a10``,
        ``pi1``, ``weight``) in order of increasing ``a10`` (longest active
        spells first).  Also ``class_posterior`` ``(E, K)``, ``label``
        ``(E,)`` (the most probable class, the first of tied ones),
        ``n_params`` and ``start_logliks`` (the final log-likelihood of each
        start).  ``posterior`` averages over the classes; ``path`` is the
        Viterbi path of each edge's most probable class.
    """
    import numpy as np

    o, m = _prepare(obs, mask, observation)
    K = int(n_classes)
    fixed = _check_fit_options(fixed, observation, initial, max_iter, tol, n_init)
    fit_pi1 = initial == "fit" and "pi1" not in fixed
    names = list(_param_names(observation)) + (["pi1"] if fit_pi1 else [])
    rng = None
    if n_init > 1:
        rng = as_generator(seed)

    best = None
    start_logliks = []
    for i in range(n_init):
        start = _class_starts(K, names, fixed, fit_pi1, observation, rng if i else None)
        run = _em_classes(o, m, start, fixed, observation, fit_pi1, max_iter, tol)
        resp, gammas, _, loglik = _mixture_e_step(
            o, m, run["classes"], run["weights"], observation, want_xi=False
        )
        run["loglik"] = float(loglik.sum())
        start_logliks.append(run["loglik"])
        if best is None or run["loglik"] > best["loglik"]:
            best = run
            best.update(resp=resp, gammas=gammas, loglik_edges=loglik)
    _warn_fit(best, observation, max_iter, tol, fixed)

    # Class labels are arbitrary: put the longest active spells first.
    order = sorted(range(K), key=lambda k: (best["classes"][k]["a10"], k))
    resp = best["resp"][:, order]
    posterior = sum(best["resp"][:, k, None] * best["gammas"][k][..., 1] for k in order)
    label = resp.argmax(axis=1)
    path = np.zeros(o.shape, dtype=np.int8)
    classes = []
    for j, k in enumerate(order):
        p = dict(best["classes"][k])
        p["pi1"] = _initial_pi1(p)
        rows = label == j
        if rows.any():
            path[rows] = viterbi(o[rows], m[rows], p, observation=observation)
        classes.append(
            {
                "a01": p["a01"],
                "a10": p["a10"],
                "pi1": p["pi1"],
                "weight": float(best["weights"][k]),
            }
        )
    emissions = _EMISSION_NAMES[observation]
    per_class = len(set(names) - set(emissions) - set(fixed))
    return {
        "params": {n: best["classes"][0][n] for n in emissions},
        "classes": classes,
        "class_posterior": resp,
        "label": label,
        "posterior": posterior,
        "path": path,
        "loglik": best["loglik"],
        "loglik_edges": best["loglik_edges"],
        "loglik_history": best["loglik_history"],
        "start_logliks": start_logliks,
        "n_params": K * per_class + (K - 1) + len(set(emissions) - set(fixed)),
        "n_iter": best["n_iter"],
        "converged": best["converged"],
        "label_swapped": best["label_swapped"],
        "constrained": best["constrained"],
    }
