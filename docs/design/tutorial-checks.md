# Checks behind the tutorials

- **Status:** Reference. This note holds the checks of the library itself that
  used to be part of the tutorials in `docs/examples/`. The tutorials keep the
  conclusions and link here.
- **Tests:** each section names the tests that cover the behavior, so nothing
  here has to be run to keep the library correct.

> **How the numbers were produced.** Every output block was printed by the code
> above it. The blocks run in order, as one script, from the root of the
> repository, in under a minute. The random numbers are seeded.

```python
import json
import math
import random
import warnings
from fractions import Fraction
from pathlib import Path

import networkx as nx
import numpy as np

import nx_backbone as nb

ALPHA = 0.05
L = nx.les_miserables_graph()
```

---

## 1. Calibration under the null

A test is *calibrated* when, on data drawn from its own null model, a share *t*
of its p-values falls below *t*, for every *t*. If the share is larger, the test
is *anti-conservative*: it finds structure in noise. For discrete data a valid
test may stay below *t*.

Two scorers have an optional p-value that fails this check. Earlier versions used
both by default, the second one only above 200 artifacts; the changelog entries
for #105 and #108 describe the change.

### Noise-corrected filter: the exact tail and the delta rule

The null model sends each unit of interaction from a node chosen in proportion to
its activity to a node chosen the same way, independently. A node can be chosen
twice, which gives a self-loop. The default p-value is the exact binomial tail of
that model. The rule of the paper (Coscia and Neffke, 2017),
`nc_score > 1.64 * nc_sdev`, read as a z-test, is `pvalue_method="delta"`.

The simulation draws 800 unit interactions among 40 nodes with lognormal
activity, in six seeded replicates.

```python
THRESHOLDS = [0.05, 1e-2, 1e-3, 1e-4, 1e-5]


def shares(p):
    return "".join(f"{np.mean(np.asarray(p) < t):>11.2g}" for t in THRESHOLDS)


def interaction_null(seed, n=40, interactions=800):
    """Directed counts from the noise-corrected null model."""
    rng = np.random.default_rng(seed)
    activity = rng.lognormal(0.0, 1.0, n)
    activity /= activity.sum()
    pairs = rng.choice(n, size=(interactions, 2), p=activity)
    N = nx.DiGraph()
    for u, v in pairs.tolist():
        w = N[u][v]["weight"] + 1 if N.has_edge(u, v) else 1
        N.add_edge(u, v, weight=w)
    return N


null_graphs = [interaction_null(seed) for seed in range(6)]
print(f"{'pvalue_method':<14}" + "".join(f"{f'p < {t:g}':>11}" for t in THRESHOLDS))
for method in ("binomial", "delta"):
    p = [
        x
        for N in null_graphs
        for *_, x in nb.noise_corrected_filter(N, pvalue_method=method).edges(
            data="nc_pvalue"
        )
    ]
    print(f"{method:<14}{shares(p)}")
print(f"\n{len(p)} edges in all")
```

```text
pvalue_method    p < 0.05   p < 0.01  p < 0.001 p < 0.0001  p < 1e-05
binomial            0.057      0.009    0.00038          0          0
delta                0.43       0.34       0.26       0.23       0.19

2657 edges in all
```

The exact tail rejects close to 5% of the noise. The edges of one graph are not
independent tests, so expect some scatter around it. The delta rule rejects
several times that, and the ratio grows as the threshold shrinks. Its standard
deviation is evaluated at the observed weight, through a transform that flattens
as the weight grows, so the ratio of score to standard deviation is not bounded,
and its normal tail is far too small on graphs with low counts.

Test: `test_noise_corrected_calibration_under_its_null` in
`tests/test_calibration.py`.

### SDSM on sparse data: the exact tail and the normal approximation

The stochastic degree sequence model (SDSM; Neal, 2014) scores the number of
artifacts that two agents share. Its p-value is the tail of a sum of independent
Bernoulli draws. `pvalue_method="rna"` approximates that tail with a refined
normal approximation, as R `backbone` does (Neal, 2022). The default, `"auto"`,
computes it exactly whenever that is affordable.

The null data are incidence matrices of 300 agents and 250 artifacts in which
every cell is an independent coin flip with probability 0.01, in three seeded
replicates. That is the null model of the SDSM with equal degrees, and it is
sparse: two agents are expected to share far less than one artifact. The last
column counts the pairs that survive a Benjamini-Hochberg (BH) correction at
0.05. All of them are false.

```python
rng = np.random.default_rng(108)
null_matrices = [(rng.random((300, 250)) < 0.01).astype(int) for _ in range(3)]
print(
    f"{'pvalue_method':<14}"
    + "".join(f"{f'p < {t:g}':>11}" for t in THRESHOLDS)
    + f"{'kept (BH)':>11}"
)
for method in ("auto", "rna"):
    scored = [nb.sdsm(M, pvalue_method=method) for M in null_matrices]
    p = [x for H in scored for *_, x in H.edges(data="sdsm_pvalue")]
    kept = sum(
        nb.threshold_filter(H, "sdsm_pvalue", ALPHA, mtc="bh").number_of_edges()
        for H in scored
    )
    print(f"{method:<14}{shares(p)}{kept:>11}")
print(f"\n{len(p)} agent pairs in all")
```

```text
pvalue_method    p < 0.05   p < 0.01  p < 0.001 p < 0.0001  p < 1e-05  kept (BH)
auto                0.012    0.00041    2.2e-05          0          0          0
rna                0.0045      0.002     0.0012     0.0003    0.00027         37

134550 agent pairs in all
```

At 0.05 both look fine, even conservative: most pairs share no artifact at all,
so their p-value is 1. The trouble is in the far tail. There the approximation
puts many times more pairs than a calibrated test would, and those are exactly
the p-values that survive a correction for testing every pair. On data with
nothing in it, the approximation reports a backbone and the exact tail reports
none. The share below 0.05 alone would have missed this.

Tests: `test_sdsm_sparse_null_is_valid` and
`test_sdsm_rna_sparse_null_is_anti_conservative` in `tests/test_calibration.py`,
and `test_auto_keeps_no_pure_noise_pairs` in `tests/test_bipartite.py`.

---

## 2. Order dependence of `strongest_n_ties`

A method depends on order if building the same graph with its nodes and edges
added in another order can change the backbone. `strongest_n_ties` used to break
ties at each node's cutoff by the order of its neighbors (changelog, #60). Now a
node selects every edge tied with its *n*-th strongest. The code below repeats
the earlier rule and counts, for each of five shuffled rebuilds of Les
Misérables, the edges that differ from the backbone of the original.

```python
def rebuild(H, seed):
    """The same graph, built in a shuffled order."""
    rng = random.Random(seed)
    nodes, edges = list(H.nodes(data=True)), list(H.edges(data=True))
    rng.shuffle(nodes)
    rng.shuffle(edges)
    R = H.__class__()
    R.add_nodes_from(nodes)
    for u, v, d in edges:
        R.add_edge(*((v, u) if rng.random() < 0.5 else (u, v)), **d)
    return R


def earlier_rule(H, n=2):
    """Per node, the n heaviest edges, with ties in the order of the neighbors."""
    kept = set()
    for u in H:
        heaviest = sorted(H[u].items(), key=lambda x: -x[1]["weight"])[:n]
        kept |= {frozenset((u, v)) for v, _ in heaviest}
    return kept


def current_rule(H, n=2):
    B = nb.boolean_filter(nb.strongest_n_ties(H, n=n), "strongest_n_ties_keep")
    return {frozenset(e) for e in B.edges()}


for name, rule in [("earlier rule", earlier_rule), ("current rule", current_rule)]:
    base = rule(L)
    changed = [len(base ^ rule(rebuild(L, seed))) for seed in range(5)]
    print(f"{name}: {len(base)} edges; edges that differ: {changed}")
```

```text
earlier rule: 113 edges; edges that differ: [28, 31, 25, 30, 22]
current rule: 146 edges; edges that differ: [0, 0, 0, 0, 0]
```

Test: `test_contract` in `tests/test_api_contract.py`, which compares every method on a copy of
the network with another order of nodes and edges.

---

## 3. The tails of the signed LANS test

At one end of an edge of weight *w*, among the *k* edges of that node, the upper
tail is `#{weights > w} / k` and the lower tail `#{weights < w} / k`. Neither
counts the edge itself. The edge takes the smaller upper tail and the smaller
lower tail of its two ends; the p-value is twice the smaller of the two, and the
sign is +1 only if the upper tail is strictly smaller.

The lower tail used to be `#{weights <= w} / k`, which counts the edge (changelog,
#58). It is never below `1 / k`, so at a level of 0.05 an edge could be
significantly weak only at a node with more than 40 edges.

The code computes the tails from these definitions, with exact fractions, and
compares them with the library.

```python
def lans_tails(G, u, v):
    """Upper tail, lower tail, and the earlier lower tail of the edge (u, v)."""
    w = G[u][v]["weight"]
    ends = [[x for *_, x in G.edges(node, data="weight")] for node in (u, v)]
    return (
        min(Fraction(sum(x > w for x in ws), len(ws)) for ws in ends),
        min(Fraction(sum(x < w for x in ws), len(ws)) for ws in ends),
        min(Fraction(sum(x <= w for x in ws), len(ws)) for ws in ends),
    )


H = nb.lans_filter(L, signed=True)
differ = weak = earlier_weak = 0
for u, v, d in H.edges(data=True):
    up, low, earlier = lans_tails(L, u, v)
    p, sign = float(min(1, 2 * min(up, low))), 1 if up < low else -1
    differ += not (
        math.isclose(d["lans_pvalue"], p, abs_tol=1e-12) and d["sign"] == sign
    )
    weak += p < ALPHA and sign == -1
    earlier_weak += earlier < up and 2 * earlier < ALPHA
print(f"edges where the library and the definition differ: {differ}")
print(
    f"weak edges: {weak} with the current lower tail, {earlier_weak} with the earlier one"
)
print(f"largest degree: {max(k for _, k in L.degree())}")
```

```text
edges where the library and the definition differ: 0
weak edges: 126 with the current lower tail, 0 with the earlier one
largest degree: 36
```

Tests: `test_disparity_and_lans_hand_values`, `test_directed_disparity_and_lans`
and `test_signed_degree_one_tie_is_negative` in `tests/test_statistical.py`, and
`test_r_lans_signed` in `tests/test_reference_implementations.py`. The tutorial on
directed and signed backbones repeats the comparison on a directed network when
it is built.

---

## 4. Convergence of Sinkhorn-Knopp

`doubly_stochastic_filter` divides each row of the weight matrix by its sum, then
each column by its sum, and repeats. The code below repeats that iteration and
records the largest deviation of a row or column sum from 1. It then compares its
last matrix with the `ds_weight` of the library, whose defaults are 1,000
iterations and a tolerance of 1e-8.

```python
MAX_ITER, TOL = 1000, 1e-8
nodes = list(L)
index = {v: i for i, v in enumerate(nodes)}
A = nx.to_numpy_array(L, nodelist=nodes)


def sinkhorn_trace(smoothing):
    D = A + smoothing * (1 - np.eye(len(A)))
    trace = []
    while len(trace) < MAX_ITER and (not trace or trace[-1] > TOL):
        D = D / D.sum(axis=1, keepdims=True)
        D = D / D.sum(axis=0, keepdims=True)
        trace.append(max(abs(D.sum(axis=k) - 1).max() for k in (0, 1)))
    return trace, np.sqrt(D * D.T)


steps = [1, 10, 100, 300, 1000]
print(
    f"{'smoothing':<10}{'iterations':>11}"
    + "".join(f"{f'step {k}':>10}" for k in steps)
    + f"{'library':>9}{'warns':>7}"
)
for smoothing in (0.0, 1e-6, 1e-5, 1e-4):
    trace, D = sinkhorn_trace(smoothing)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        H = nb.doubly_stochastic_filter(L, smoothing=smoothing)
    same = all(
        math.isclose(d, D[index[u], index[v]], rel_tol=1e-9, abs_tol=1e-150)
        for u, v, d in H.edges(data="ds_weight")
    )
    row = "".join(
        f"{trace[k - 1]:>10.1e}" if k <= len(trace) else f"{'-':>10}" for k in steps
    )
    print(
        f"{smoothing:<10g}{len(trace):>11}{row}"
        f"{'same' if same else 'DIFFERS':>9}{'yes' if caught else 'no':>7}"
    )
```

```text
smoothing  iterations    step 1   step 10  step 100  step 300 step 1000  library  warns
0                1000   6.9e+00   6.0e+00   6.0e+00   6.0e+00   6.0e+00     same    yes
1e-06            1000   6.9e+00   1.6e-01   4.9e-04   1.2e-04   1.0e-06     same    yes
1e-05             715   6.9e+00   6.9e-02   4.5e-04   1.4e-05         -     same     no
0.0001            290   6.5e+00   4.2e-02   7.3e-05         -         -     same     no
```

The columns after the number of iterations show the deviation at that step.
Without smoothing it stalls far above the tolerance, because Les Misérables has
nodes with two or more leaves and so no doubly stochastic scaling. A pseudocount
makes every matrix scalable, and the smaller it is, the more iterations are
needed.

Tests: `test_row_and_column_sums`, `test_warns_when_not_scalable` and
`test_ds_weight_unchanged` in `tests/test_structural.py`.

---

## 5. Two filters with one p-value on directed counts

On a directed graph with integer weights, the default p-value of the
noise-corrected filter equals that of the marginal likelihood filter for every
edge between two different nodes. Self-loops differ, because the marginal
likelihood filter does not test them and gives them p = 1. On the simulated
graphs of section 1:

```python
gaps = {True: [], False: []}
for N in null_graphs:
    M, C = nb.marginal_likelihood_filter(N), nb.noise_corrected_filter(N)
    for u, v in N.edges:
        gaps[u == v].append(abs(M[u][v]["ml_pvalue"] - C[u][v]["nc_pvalue"]))
print(
    f"largest difference, {len(gaps[False])} edges between two nodes: {max(gaps[False]):.1e}"
)
print(f"largest difference, {len(gaps[True])} self-loops: {max(gaps[True]):.2f}")
```

```text
largest difference, 2582 edges between two nodes: 0.0e+00
largest difference, 75 self-loops: 0.97
```

Test: `test_pvalue_is_exact_binomial_tail` in `tests/test_statistical.py`.

---

## 6. Agreement with R on the Davis data

`tests/fixtures/r_backbone.json` holds the p-values and backbones that R
`backbone` computed on the Davis Southern Women data (18 women, 153 pairs). The
first comparison is of p-values. R does not test the pairs that never attend an
event together by default, so the SDSM rows leave them out.

```python
fixture = json.loads(Path("tests/fixtures/r_backbone.json").read_text("utf-8"))
davis = fixture["davis"]
B, women = nx.davis_southern_women_graph(), davis["agents"]
pairs = [tuple(ij) for ij in davis["pairs"]]
together = np.array(davis["cooccurrence"]) > 0


def pvalues(H, attr):
    """P-values in the order of ``pairs``; pairs not returned have p = 1."""
    return np.array(
        [H.get_edge_data(women[i], women[j], {attr: 1.0})[attr] for i, j in pairs]
    )


ours = {
    "SDSM, normal approximation": pvalues(
        nb.sdsm(B, women, pvalue_method="rna"), "sdsm_pvalue"
    ),
    "SDSM, exact tail (default)": pvalues(nb.sdsm(B, women), "sdsm_pvalue"),
    "Fixed fill": pvalues(nb.fixedfill(B, women, alpha=1.0), "fixedfill_pvalue"),
}
print(f"R backbone {fixture['meta']['backbone']} (R {fixture['meta']['R']})")
for name, p in ours.items():
    model, tested = (
        ("sdsm", together) if "SDSM" in name else ("fixedfill", together | True)
    )
    gap = np.abs(p - np.array(davis[model]["upper"], dtype=float))[tested].max()
    print(f"{name:<28} largest difference {gap:.1e}")
```

```text
R backbone 3.0.4 (R 4.3.3)
SDSM, normal approximation   largest difference 2.4e-09
SDSM, exact tail (default)   largest difference 1.7e-02
Fixed fill                   largest difference 2.4e-14
```

With the normal approximation the SDSM agrees with R up to the precision of the
fitted model. The default differs because it is exact and R is not. The fixed fill
model is exact in both.

The second comparison is of backbones, for both settings of `missing_as_zero`. By
default R tests only the pairs that attend at least one event together, and
`nx-backbone` tests every pair.

```python
def our_backbone(H):
    return {(frozenset(e), H.edges[e].get("sign", 1)) for e in H.edges}


def r_backbone(entries):
    return {(frozenset((women[i], women[j])), s) for i, j, s in entries}


maz = davis["missing_as_zero"]
alpha = maz["alphas"][0]
print(f"alpha = {alpha}")
print(f"{'model':<10} {'mtc':<11} {'all pairs':>9} {'co-occurring':>13} {'= R':>4}")
for model in ("fixedfill", "fixedrow"):
    for mtc in ("none", "bonferroni", "holm", "BH"):
        counts, same = [], True
        for flag in (True, False):
            H = nb.backbone_from_projection(
                B, women, method=model, alpha=alpha, mtc=mtc, missing_as_zero=flag
            )
            counts.append(H.number_of_edges())
            theirs = maz[model][str(flag).lower()][str(alpha)][mtc]
            same &= our_backbone(H) == r_backbone(theirs)
        print(
            f"{model:<10} {mtc:<11} {counts[0]:>9} {counts[1]:>13}"
            f" {'yes' if same else 'NO':>4}"
        )
```

```text
alpha = 0.06
model      mtc         all pairs  co-occurring  = R
fixedfill  none                9             9  yes
fixedfill  bonferroni          0             1  yes
fixedfill  holm                0             1  yes
fixedfill  BH                  0             8  yes
fixedrow   none               22            22  yes
fixedrow   bonferroni          0             0  yes
fixedrow   holm                0             0  yes
fixedrow   BH                  0             0  yes
```

Tests: `test_r_sdsm_rna`, `test_r_sdsm_exact_vs_rna`, `test_r_fixed_models_exact`
and `test_r_projection_missing_as_zero` in
`tests/test_reference_implementations.py`. The reasons for each difference are in
[reference-conventions.md](reference-conventions.md).

---

## References

- Coscia, M., & Neffke, F. M. (2017). Network backboning with noisy data.
  *Proceedings of the IEEE International Conference on Data Engineering (ICDE)*,
  425-436. https://doi.org/10.1109/ICDE.2017.100
- Neal, Z. P. (2014). The backbone of bipartite projections: Inferring
  relationships from co-authorship, co-sponsorship, co-attendance and other
  co-behaviors. *Social Networks*, 39, 84-97.
  https://doi.org/10.1016/j.socnet.2014.06.001
- Neal, Z. P. (2022). backbone: An R package to extract network backbones. *PLoS
  ONE*, 17(5), e0269137. https://doi.org/10.1371/journal.pone.0269137
