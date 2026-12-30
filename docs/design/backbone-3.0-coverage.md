# Coverage evaluation: Neal's *Backbone 3.0* (PLOS ONE, 2026)

- **Status:** complete. All four options that Backbone 3.0 adds to its methods are available
  here (section 4).
- **Tracking:** open items are in `docs/changelog.rst` (*Planned*) and the
  [GitHub issues](https://github.com/brianckeegan/nx-backbone/issues).
- **Paper:** Neal, Z. P. (2026), "Backbone 3.0: An R package for extracting network
  backbones," *PLOS ONE*, https://doi.org/10.1371/journal.pone.0349258.
- **Source used:** the code of the R package `zpneal/backbone` v3.0.4 (DESCRIPTION,
  NAMESPACE, `NEWS.md` and the `R/backbone_from_*` files), not the text of the article.

## 1. Summary

`nx-backbone` has every backbone model that Backbone 3.0 exports, including the projection of
a hypergraph; section 3 lists them one by one. It also has methods that Backbone 3.0 lacks,
such as the noise-corrected filter, the ECM, and the structural, proximity and hypergraph
methods.

Backbone 3.0 adds four options that apply to several models:

| Option | What it does | In `nx-backbone` |
|---------|-----------|--------|
| `mtc` | Adjusts edge p-values for many tests (Bonferroni, Holm, Hochberg, BH, BY) | `adjust_pvalues`, `threshold_filter(mtc=...)` |
| `signed` | Tests both tails: keeps significantly strong (+) and significantly weak (−) edges, with a `sign` attribute | `signed=` on the filters that test edge weights, such as disparity, MLF and LANS, and on `sdsm`, `fdsm` and `fixed*` |
| SDSM-EC | `sdsm` with prohibited or required edges (Neal & Neal 2024) | `sdsm(prohibited=, required=)` |
| `narrative` | Writes a methods text with citations | `describe_backbone` |

## 2. What Backbone 3.0 provides

Backbone 3.0 is organized by input type, with a model chosen per input
(as in this library's own `backbone_from_weighted` / `_from_projection` /
`_from_unweighted` wrappers):

- **Weighted networks** (`backbone_from_weighted`): models `disparity`, `lans`,
  `mlf`, and `global` (with a length-2 parameter giving a *signed* global
  threshold). Controlled by `alpha`, `signed`, `mtc`, `missing_as_zero`.
- **Bipartite projections and hypergraphs** (`backbone_from_projection`): the
  input `B` is a bipartite network or a hypergraph, as an incidence matrix;
  models `sdsm` (SDSM-EC when structural 0s/1s are present), `fdsm`,
  `fixedfill`, `fixedrow`, `fixedcol`. Controlled by `alpha`, `signed`, `mtc`,
  `missing_as_zero`, `trials`.
- **Unweighted networks** (`backbone_from_unweighted`): `sparsify`-family.
- A unified `backbone()` wrapper dispatching on input class, plus `bicm`,
  `fastball`, and `print`/`summary`/`plot` for backbone objects.

New since 2.x (from `NEWS.md`): modular rewrite organized by input type; the
`backbone()` wrapper; hypergraph projection input; SDSM-EC structural
constraints; backbone objects with `narrative`; removal of edgelist input and the
ordinal SDSM.

## 3. Coverage matrix (models)

| Backbone 3.0 export / model | `nx-backbone` equivalent | Status |
|-----------------------------|-------------------------------|--------|
| `disparity` | `disparity_filter` / `disparity` | yes |
| `lans` | `lans_filter` / `lans` | yes |
| `mlf` | `marginal_likelihood_filter` / `mlf` | yes |
| `global` (threshold) | `global_threshold_filter` | yes, one cutoff only; the form with two cutoffs is not available |
| `sdsm` | `sdsm` | yes (edge constraints: section 4.3) |
| `fdsm` | `fdsm` | yes |
| `fixedfill` / `fixedrow` / `fixedcol` | `fixedfill` / `fixedrow` / `fixedcol` | yes |
| `bicm` | `bicm` | yes |
| `fastball` | `fastball` | yes |
| `sparsify` (unweighted) | `sparsify` / `lspar` / `local_degree` | yes |
| `backbone_from_weighted/_projection/_unweighted`, `backbone` | same names | yes |
| hypergraph projection input | `hypergraph_to_bipartite` → `sdsm`/`fdsm`/`fixed*` | yes |

Methods that Backbone 3.0 lacks: `noise_corrected_filter`, `ecm_filter`,
`multiple_linkage_analysis`; the entire `structural` and `proximity` families;
and the `hypergraph` module (`mdl_hypergraph_backbone`,
`statistically_validated_hypergraph`/`_cores`, `maximal_hyperedges`,
`order_filter`, `s_components`) with HIF/xgi/HyperNetX/HypergraphX/HAT interop.

## 4. The four options

### 4.1 Multiple-testing correction (`mtc`)

Backbone 3.0 adjusts the matrix of edge p-values with R's `p.adjust()` before
thresholding at `alpha`. `nx-backbone` provides `adjust_pvalues()`
(reproducing R's `p.adjust` for `bonferroni`, `holm`, `hochberg`, `bh`/`fdr`,
`by`; verified against `scipy.stats.false_discovery_control`) and an `mtc`
parameter on `threshold_filter`, so one shared path serves every method with p-values.

### 4.2 Signed backbones (`signed`)

With `signed=TRUE`, Backbone 3.0 runs a two-tailed test. It keeps the edges that
are significantly strong (`sign` `+1`) and those that are significantly weak (`−1`).

`nx-backbone` has `signed=False` on the weighted scorers
(`disparity_filter`/`mlf`/`lans_filter`) and the projection null models
(`sdsm`/`fdsm`/`fixedfill`/`fixedrow`/`fixedcol`). Each adds the lower-tail
p-value, stores a two-sided p-value (`2·min(p_hi, p_lo)`, clipped to 1) and a
`"sign"` edge attribute (`+1` strong, `−1` weak). The `sign` flows through
`threshold_filter`/`boolean_filter` automatically (edge data is copied).
`backbone_from_weighted` and `backbone_from_projection` forward `signed`.

### 4.3 SDSM with edge constraints (SDSM-EC)

Backbone 3.0's `sdsm` switches to SDSM-EC (Neal & Neal 2024) when the
incidence matrix carries structural values: `10` = prohibited edge, `11` =
required edge.

`nx-backbone`'s `sdsm` accepts `prohibited`/`required` as iterables of
`(agent, artifact)` pairs and fixes those cells' null probability to 0/1 before
the Poisson-binomial test. Defaults (`None`) leave behavior unchanged; unknown
nodes raise `NetworkXError`; pairs that contradict the data (required
non-edges, prohibited edges) are ignored with a `RuntimeWarning`; constraints
compose with `signed` and are forwarded by `backbone_from_projection`.

### 4.4 Methods text (`narrative`)

Backbone 3.0 can write a methods text with citations for a backbone.
`describe_backbone(method, alpha=..., mtc=...)` does the same here.

### 4.5 Smaller differences

- `missing_as_zero`: the projection models test all pairs of agents, including those that
  never meet. The weighted models have the parameter `missing_as_zero=`.
- `print`, `summary` and `plot`: this library returns NetworkX graphs and has its own
  `visualization` module and measures (`compare_backbones`).

## 5. References

- Neal, Z. P. (2026). *Backbone 3.0: An R package for extracting network
  backbones.* PLOS ONE. https://doi.org/10.1371/journal.pone.0349258
- Neal, Z. P. (2022). *backbone: An R package to extract network backbones.* PLOS
  ONE, 17(5), e0269137. https://doi.org/10.1371/journal.pone.0269137
- Neal, Z. P., & Neal, J. W. (2024). *Stochastic Degree Sequence Model with Edge
  Constraints (SDSM-EC) for Backbone Extraction.* Complex Networks & Their Applications XII, 127-136.
  https://doi.org/10.1007/978-3-031-53468-3_11
