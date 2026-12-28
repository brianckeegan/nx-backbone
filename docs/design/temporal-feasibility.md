# Feasibility study: wavelet denoising and a Poisson lift filter

- **Status:** Study complete. Verdicts: **close** #74, **keep #75 as an idea** (do not build it as
  specified).
- **Issues:** #74 (P5, `wavelet_denoise`), #75 (P6, `poisson_lift_filter`); tracking #78. Proposals:
  [temporal-backbones.md](temporal-backbones.md).
- **Scope:** Research note. No library code was changed. The prototypes and simulations are in
  `scripts/temporal_feasibility.py`.

| | #74 `wavelet_denoise` | #75 `poisson_lift_filter` |
|---|---|---|
| Method as described in the issue | Correct | Recursions correct; the exposure breaks an assumption |
| Beats the existing temporal methods? | No: 0 of 6 conditions | Yes, for ranking bursts and current lift |
| Valid p-values? | No: the static test after it almost never rejects | Only with a known exposure and Poisson noise |
| Cost (estimate) | 1 to 2 days | 3 to 5 days, plus an open exposure question |
| **Verdict** | **Close** | **Keep as an idea** |

**Criteria, fixed before the simulations were written.**

- **#74: build** if denoise-then-test raises the per-step average precision (AP) by at least 0.05 over
  the best existing method in at least half of the conditions, without breaking the size of the static
  test.
- **#75: build** if (a) the mid-p rejection rate stays within 0.5 to 1.5 times nominal for pairs whose
  lift is constant, with δ estimated and the exposure taken from the same counts, **and** (b) burst
  onsets are ranked better than the best existing score by at least 0.05 AP.

After a first small run, rows and conditions were added (the gentler wavelet threshold, regime changes,
larger bursts, rolling sums, the window test). The criteria did not change.

## 1. Sources: what was and was not read

| Source | Read | Used for |
|---|---|---|
| Schneider & Vasilyev (2010), *Annu. Rev. Fluid Mech.* 42:473–503 | **Abstract only.** The publisher refused access and the HAL copy was behind a bot check. Section references in #74 come from the earlier report and were not re-checked. | Origin of the proposal |
| Donoho & Johnstone (1994), *Biometrika* 81:425–455 | Relevant parts of the authors' 1993 preprint, not the journal version | Universal threshold |
| Harvey & Fernandes (1989), *JBES* 7:407–417 | **Abstract only** (paywalled) | Model of #75 |
| Ahn, Jeong & Lu (2021), arXiv:2110.09657, Lemma 2 | Yes; it restates Harvey & Fernandes | Recursions of #75 |
| Chen, Irie, Banks, Haslinger, Thomas & West (2018), *JASA*, arXiv:1607.02655 | §3 and Appendix A | Recursions; prior art |
| Heard, Weston, Platanioti & Hand (2010), *Ann. Appl. Stat.* 4:645–662, arXiv:1011.1788 | §3 | Prior art |
| Zhang, Fadili & Starck, Poisson denoising by a multiscale transform (author manuscript); Fryzlewicz, arXiv:1701.07263 | Introductions | Low-count limits |
| Romero, De Bie, Heard & Modell (2025), ANIE, arXiv:2506.01208 | Abstract and §4 in part | Prior art |

The prior-art search was short (web and OpenAlex keyword searches). It found no paper that denoises edge
weights with wavelets before backbone extraction, which is weak evidence of absence.

**#74 against the sources.** The recipe is sound: Donoho & Johnstone show that the largest of *n*
standard normal coefficients exceeds √(2 log n) with probability tending to 0. They warn that the
threshold costs mean squared error in small samples. Two limits matter here:

- **Low counts.** Zhang et al. consider the Anscombe transform stabilized only for means of about 10 or
  more, and the Fisz alternative from about 1. Many edges of a real network are below both.
- **Large N.** The issue pools N = E·T coefficients. With 435 pairs and 32 steps the threshold is 4.4
  standard deviations.

ANIE already does multiresolution Haar analysis with statistical thresholding on dynamic networks. It
tests for changes between latent factors of the network instead of smoothing single edges.

**#75 against the sources.** The recursions are confirmed by two independent restatements (Ahn et al.,
Lemma 2; Chen et al., Eqs 4–7): a_t = δa_{t−1} + y_t and b_t = δb_{t−1} + e_t, with a negative binomial
predictive. Three findings change the case for it:

- **The exposure must be given, not computed from y_t** (Chen et al.: "a scaling factor known at time
  t"). s_i s_j / 2W from step *t* contains y_t itself. Chen et al. use lagged node totals instead.
- **It is not new.** Chen et al. fit this filter to every node pair of a flow network, with model
  monitoring for anomalies. Heard et al. flag anomalous pairs by Poisson–gamma predictive p-values,
  without discounting. Only the configuration-model exposure would be new, and that is the part that
  fails.
- **Quiet pairs decay.** With a run of zeros, a_t shrinks toward 0 and the next single event looks
  surprising. Chen et al. patch this with a time-varying δ.

## 2. Simulation design

- **Networks.** 30 nodes, 32 steps (a power of two, the best case for Haar). Counts are Poisson(λ·μ). μ
  is a gravity model with log-normal node activity that fluctuates over time. "Rate" is the mean of μ.
- **Truth.** 4% of pairs have a high lift throughout and 8% for one run of 4 to 8 steps ("burst") or from
  a random step to the end ("regime"). All others have λ = 1. The high lift is 1 + 2/√rate, about two
  Poisson standard deviations per step, or four where noted.
- **Static test.** `noise_corrected_filter` in every pipeline, because it accepts non-integer weights.
  `kalman_backbone` uses it with `discrete="raw"`.
- **Metric.** AP over all pair-steps; random ranking gives 0.07. Means of 20 networks; no standard error
  of an AP exceeds 0.05. Sizes come from 5 networks. The exposure tables in Section 4 use 40 nodes.
- **Reproduce** with `PYTHONPATH=. python scripts/temporal_feasibility.py --reps 20` (seed 0).

## 3. #74: wavelet denoising

**Error of the denoised level**, relative to the raw counts (1 = no gain). "Haar" is the issue's recipe.
"Haar, N = T" uses the lower per-series threshold and averages over all shifts. "Local level" is a linear
Kalman smoother of the same transformed counts.

| Series | Rate | Haar | Haar, N = T | Local level | 3-step mean |
|---|---|---|---|---|---|
| Constant | 5 | 0.21 | 0.29 | 0.21 | 0.59 |
| Jump at a dyadic step | 20 | **0.26** | 0.52 | 0.72 | 0.79 |
| Jump anywhere | 5 | 0.85 | 0.56 | **0.53** | 0.64 |
| Jump anywhere | 20 | 0.80 | **0.49** | 0.71 | 0.77 |
| 5-step burst | 5 | 1.33 | **0.71** | **0.71** | 0.74 |
| 5-step burst | 20 | 1.33 | **0.57** | 0.86 | 1.09 |
| Linear drift | 5 | 0.78 | 0.54 | **0.34** | 0.59 |

The motivation in #74 holds, but narrowly: shrinkage keeps jumps sharper than linear smoothing at high
counts. The recipe as written is worse than no denoising for short bursts, because the threshold removes
them.

**Finding the pair-steps with λ > 1** (AP), and the share of p < 0.05 when every λ is 1 ("size", nominal
0.05):

| Method | Burst, rate 1 | 5 | 20 | Regime, rate 1 | 5 | 20 | Size, rate 1 | 5 | 20 |
|---|---|---|---|---|---|---|---|---|---|
| Per-step test, raw counts | 0.33 | 0.37 | 0.34 | 0.38 | 0.44 | 0.45 | 0.021 | 0.034 | 0.054 |
| Haar, then test | 0.69 | 0.61 | 0.35 | 0.74 | 0.74 | 0.49 | 0.000 | 0.002 | 0.021 |
| Haar, N = T, then test | 0.69 | 0.53 | 0.35 | 0.74 | 0.66 | 0.48 | 0.001 | 0.006 | 0.029 |
| Local level, then test | 0.69 | 0.68 | 0.52 | 0.74 | 0.83 | 0.65 | 0.000 | 0.000 | 0.011 |
| 9-step sums, then test | 0.75 | 0.71 | 0.59 | 0.82 | 0.83 | 0.76 | 0.039 | 0.070 | 0.125 |
| `kalman_backbone`, half-life 2 | 0.45 | 0.60 | 0.57 | 0.52 | 0.72 | 0.74 | 0.006 | 0.032 | 0.095 |
| `edge_persistence_hmm` | 0.69 | 0.67 | 0.57 | 0.76 | 0.82 | 0.75 | n/a | n/a | n/a |

- **No gain over what exists.** The better Haar variant minus the better of `kalman_backbone` and the HMM
  ranges from +0.01 to −0.25. It never reaches +0.05.
- **The p-values lose their meaning.** The static test still charges the full Poisson variance to weights
  whose noise has been removed, so it rejects almost nothing at rates 1 and 5.
- **Nonlinearity does not help.** The linear smoother is within 0.01 AP or better in every condition.
- **Summing counts works better.** Rolling sums are already available as `flatten_temporal(T,
  window=...)` plus any count test. Their size drifts up at high counts because pooling exposes a misfit
  of the static null, which allows self-loops. In a one-off check (one network each, not in the script)
  the 9-step size at rate 20 was 0.124 with 30 nodes and 0.070 with 80. The drift of `kalman_backbone`
  probably has the same cause.
- **For the edge-level question** ("λ > 1 at any step", bursts) Haar scores 0.59, 0.40 and 0.27 at rates
  1, 5 and 20. `backbone_stability` scores 0.62, 0.57 and 0.49. `weight_trend`'s variability scores 0.10
  to 0.13: it tracks low counts, not lift.

**Cost.** The transform is about 40 lines of numpy. The work is around it: series lengths that are not
powers of two, steps with an absent endpoint, and an output type (denoised snapshots) that no other
temporal method has. Estimate: 1 to 2 days with tests and docs.

**Verdict: close.** The AP criterion decided it: 0 of 6 conditions. Point users who want denoising at
`flatten_temporal` windows or `kalman_backbone`. Reopen only for long series (hundreds of steps) with
means well above 10, which were not tested here.

## 4. #75: Poisson lift filter

**Exposure known, δ estimated** (4000 series; nominal 0.05 and 0.01):

| Data | Rate | δ̂ | Ordinary p | Mid-p | Randomized p |
|---|---|---|---|---|---|
| The model itself, δ = 0.9 | 0.5 | 0.90 | 0.024, 0.004 | 0.042, 0.008 | 0.050, 0.010 |
| The model itself, δ = 0.9 | 5 | 0.90 | 0.035, 0.006 | 0.048, 0.009 | 0.050, 0.010 |
| Half δ = 0.7: that half | 50 | 0.78 | 0.053, 0.012 | 0.059, 0.014 | 0.060, 0.014 |
| Log-normal random walk | 5 | 0.70 | 0.048, 0.011 | 0.060, 0.014 | 0.062, 0.015 |
| Constant lift, overdispersed counts | 5 | 0.62 | 0.086, 0.032 | **0.101, 0.038** | **0.103, 0.039** |

The prototype is correct: randomized p-values are uniform under the model, and estimating δ costs nothing
measurable. Mid-p is slightly conservative at low counts. A shared δ̂ and smooth misspecification are
tolerable. Overdispersion is not: the filter reads it as movement of the lift.

**Exposure estimated, every lift 1** (40 nodes unless noted; mid-p < 0.05 and < 0.01):

| Exposure | Rate 0.5 | Rate 5 | Rate 50 | 10 nodes, rate 5 |
|---|---|---|---|---|
| True mean | 0.045, 0.008 | 0.048, 0.010 | 0.050, 0.010 | 0.050, 0.010 |
| Same step, s_i s_j / 2W | 0.040, 0.006 | 0.044, 0.008 | 0.046, 0.009 | 0.030, 0.004 |
| Leave the pair out | 0.054, 0.012 | 0.054, 0.012 | 0.055, 0.012 | 0.080, 0.026 |

With nothing happening, the same-step exposure is mildly conservative, down to 0.4 times nominal in the
smallest network. **When one heavy pair changes, it fails.** The table gives the share of false bursts
(mid-p < 0.05, δ estimated, 100 networks) at that step among pairs whose own lift stays at 1:

| Heavy pair | Share of W | Its nodes' other pairs, same-step | True mean | All other pairs, same-step | True mean |
|---|---|---|---|---|---|
| Stops | 5% | **0.154** | 0.051 | 0.037 | 0.046 |
| Stops | 20% | **0.576** | 0.041 | 0.019 | 0.042 |

When a heavy tie ends, its nodes' strengths fall and their other ties seem to burst. When it starts,
bursts on those ties are hidden (rates 0.007 and 0.000). Leaving the pair out makes this worse (0.212 and
0.688), because the error comes from other pairs.

**Ranking.** AP for burst onsets, and for "λ > 1 now" from past and present counts (δ estimated,
same-step exposure):

| Onset score | 2 sd, rate 1 | 5 | 20 | 4 sd, rate 1 | 5 | 20 |
|---|---|---|---|---|---|---|
| Lift filter | 0.06 | 0.09 | 0.10 | **0.28** | **0.38** | **0.41** |
| Window test (below) | 0.05 | 0.07 | 0.08 | 0.23 | 0.34 | 0.37 |
| `kalman_innovations` | 0.02 | 0.01 | 0.03 | 0.09 | 0.03 | 0.09 |
| Per-step test | 0.03 | 0.04 | 0.05 | 0.06 | 0.07 | 0.06 |

| Current-lift score | Rate 1 | 5 | 20 |
|---|---|---|---|
| `plift_level` (a/b) | **0.70** | **0.72** | **0.72** |
| Last 9 steps, (Σy + 1)/(Σe + 1) | 0.63 | 0.63 | 0.65 |
| Last 9 steps summed, then test | 0.65 | 0.63 | 0.51 |
| `kalman_backbone(mode="filter")` | 0.46 | 0.58 | 0.53 |
| Per-step test | 0.35 | 0.37 | 0.35 |

The "window test" is the exact binomial test of y_t against the pair's previous five counts, given their
exposures. It needs no δ and no prior.

- **There is a real gap.** For onsets of large bursts nothing in the library is close (+0.22 to +0.35
  AP). For two-standard-deviation bursts the gain is 0.035, 0.049 and 0.056, so it reaches 0.05 only at
  rate 20, and every method is poor.
- **`plift_level` ranks current lift best.** One caveat: all planted lifts are equal, which favors
  ranking by effect size over ranking by p-value.
- **Simpler methods get most of the way.** The window test reaches 80% to 91% of the filter's onset AP,
  but it inherits the same exposure problem.

**Cost.** The filter is about 30 lines. A scorer would follow the `kalman_backbone` pattern (0.3.0: 700
lines of numerics and 440 of tests). Estimate: 3 to 5 days, plus the time to settle the exposure.

**Verdict: keep as an idea.** Criterion (b) is met clearly for large bursts and only at the highest rate
for small ones. Criterion (a) decided it: pairs whose own lift is constant are flagged at 3 to 12 times
the nominal rate when a heavy neighbor stops, and at 2 to 4 times under overdispersion (rate 5). Neither
is an exotic case. The proposed `plift_pvalue` should not ship.

**What would change the verdict.** A user who needs burst ranking, and an exposure that passes the
heavy-pair table above, such as lagged or smoothed node activity (not tested here). A first version
should then report `plift_level` and an uncalibrated burst score without `plift_pvalue`, and cite Chen et
al. (2018) and Heard et al. (2010) as its source. A p-value would also need negative binomial noise with
a fitted dispersion.
