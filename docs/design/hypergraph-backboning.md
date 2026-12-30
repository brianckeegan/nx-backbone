# Design proposal: hypergraph network backboning

- **Status:** proposal; phases 0 to 2 are implemented (section 9).
- **Tracking:** open items are in `docs/changelog.rst` (*Planned*) and the
  [GitHub issues](https://github.com/brianckeegan/nx-backbone/issues).
- **Question:** should `nx-backbone` include backbones of hypergraphs, in particular the method
  of Kirkley, Felippe, Malizia & Battiston, "Hypergraph backboning," arXiv:2606.00893 (2026)?
  Which such methods differ from the ones for graphs, and how should the package work with
  `xgi`, `hypergraphx`, `HyperNetX` and the `Hypergraph-Analysis-Toolbox`?

## 1. Summary and recommendation

Add the paper's MDL hypergraph backbone, optional converters for the main hypergraph
libraries (centered on the HIF interchange format), and a few other methods for hypergraphs.
The MDL method has no parameters for unweighted input, handles weights (no earlier hypergraph
filter did), needs only `networkx` with `numpy` and `scipy`, and runs in minutes on real data.

There are three families of methods:

| Family | What it does | Output | Status before this proposal |
|----------|--------------|--------|----------------|
| A: projection | Turn the hypergraph into a weighted graph of node pairs, then test its edges against a null model | a graph | worked already (section 5) |
| B1: statistical hyperedge filter | Keep hyperedges that occur more often than a null model expects, at a significance level α | a sub-hypergraph | not available (section 6) |
| B2: compression (MDL), this paper | Compress nested and redundant hyperedges; keep the smallest set of "parents" | a sub-hypergraph | not available (sections 2 and 9) |

1. Family A works with the existing `bipartite` module (section 5).
2. Most backbones of weighted hypergraphs generalize methods for graphs. They need no new
   method once a hypergraph can enter the package (section 6.1).
3. The MDL method has no counterpart for graphs. It uses the overlap and nesting of hyperedges,
   optimizes one global objective, and needs no significance level (sections 2 and 6.2).
4. Converters cost little, because all four libraries share the incidence (two-mode) form and
   the HIF JSON format. None of them becomes a required dependency (section 7).

Phase 0 reads hypergraphs in (HIF and one adapter per library) and documents family A. Phase 1
adds the MDL backbone, unweighted and weighted. Phase 2 adds the statistical (SVH and SVC) and
structural (toplex, s-line) methods. Hypergraph neural networks are out of scope.

## 2. The source paper (arXiv:2606.00893)

*A. Kirkley, H. Felippe, F. Malizia, F. Battiston, "Hypergraph backboning" (2026).*

**Idea.** Given a hypergraph `G` on `N` nodes (undirected hyperedges, no repeated
nodes within an edge, no multi-edges) with `L` distinct hyperedge sizes (orders),
find a backbone `B ⊆ G`: a subset of hyperedges ("parents") such that every
non-backbone hyperedge ("child") can be cheaply reconstructed from a parent it
overlaps. The best backbone minimizes a two-part description length (MDL), which is the
same as explaining as much of the overlap and nestedness as possible. For unweighted
hypergraphs the method has no parameters.

**Unweighted objective.** With `log ≡ log2` and `C(n,k)` the binomial:

- Transmit each parent `p ∈ B`:  `H(p) = log L + log C(N, |p|)`;  `L(B) = Σ_p H(p)`.
- Transmit each child `c` from its parent `p` (with `|p ∩ c| ≥ 1`):
  `H(c|p) = log L + log min(|p|,|c|) + log C(|p|, |p∩c|) + log C(N−|p|, |c|−|p∩c|)`.
- Total: `L(G,B) = L(B) + Σ_{p∈B} Σ_{c∈∂p} H(c|p)`, where `∂p` are the children of
  `p`.  The optimum is `B* = argmin_B L(G,B)`.
- Equivalent reduced-mutual-information form: `L(G,B) = L(G,G) − Σ_c R(c, p(c))`,
  so minimizing description length = **maximizing parent–child overlap/nestedness**.
- **Inverse compression ratio** `η = L(G,B*) / L(G,G) ∈ [0,1]` measures how
  compressible (redundant) the hypergraph is (`η→0` very compressible, `η=1` none).

**Weighted extension.** `Lw(G,B) = L(G,B) + Σ_e L(w(e), b_e)`, where `b_e∈{0,1}` is
backbone membership and weights follow a role-dependent **Poisson or Geometric**
prior under an empirical-Bayes mean constraint. A single hyperparameter
`γ ∈ (0,1]` trades off weight vs. topology: `γ=1` recovers the unweighted
objective (weights ignored); `γ→0` makes it infinitely costly to leave a
high-weight edge out of the backbone. The backbone-inclusion reward is **linear in
the weight** `w(e)`, with a closed-form weight threshold `w*` below which weight no
longer favors inclusion. (Integer weights `≥1`; continuous weights need a
resolution parameter.) No earlier hypergraph filter handled weights.

**Optimization (Appendix D).** Exact minimization is combinatorial; the paper uses
greedy approximations on the **intersection graph** `Int(G)` (one node per
hyperedge; link two hyperedges that share ≥1 node). Parent–child assignments form a
**partition of `Int(G)` into disjoint stars** (each child has exactly one parent;
parents/children don't nest further). Two greedy schemes are run, "node" addition and
"edge" addition (the latter usually better), and the lower description length is kept.
On small samples, greedy compression gave the same result as exact minimization.

**Complexity / cost.** Bottleneck is building `Int(G)`: `O(Σ_i |G_i|²)` over node
neighborhoods `G_i = {e : i ∈ e}` (best case `O(N)`, worst `O(N|G|²)`); optional
random pair sampling gives `O(N s²)`. Empirically ~`N^1.17`, **≤6 minutes** on the
empirical corpus with a plain Python implementation. A **local variant**
(Appendix E) backbones each node neighborhood separately.

**Inputs / outputs.** Input: a hyperedge list over `N` nodes (+ optional integer
weights). Output: the backbone sub-hypergraph `B`, the parent→children assignment
(star forest), and `η`.

**Dependencies implied.** Only a hyperedge list and arithmetic; `Int(G)` is an
ordinary graph (build with NetworkX), and the log-binomials use
`scipy.special.gammaln`. No hypergraph library is needed. No public reference code is cited (the authors describe a "simple
Python implementation"; datasets come from the Hypergraphx-data repository).

## 3. Background: three families

- **A: projection.** Represent `G` as an incidence (node × hyperedge)
  structure, project to a node–node weighted graph, apply a degree-preserving null
  model. Output is a graph. Lineage: Neal's `backbone` (Backbone 3.0, 2026),
  Coscia & Neffke (2017).
- **B1: statistical hyperedge filter.** Keep hyperedges over-expressed vs a
  configuration null, *given a significance level α*. Output is a sub-hypergraph.
  Reference: Musciotto, Battiston & Mantegna (2021); impl in HGX (`get_svh`/`get_svc`).
- **B2: compression (MDL), this paper.** Compress nested and
  redundant hyperedges; keep the minimal parent set. Output is a sub-hypergraph.
  No parameter for unweighted input, one (`γ`) for weighted input. Unlike B1, it does not
  test each hyperedge but optimizes one objective, and needs no α.

B1 and B2 return a sub-hypergraph, which the filters for graphs cannot represent.

## 4. Current library capabilities relevant to this

- **Two idioms already in use:** *score-then-filter* (e.g. `disparity_filter` →
  `threshold_filter`) and *direct boolean flag* (e.g.
  `maximum_spanning_tree_backbone` → `boolean_filter` on `mst_keep`). The MDL
  method is a global optimizer, so it maps onto the **boolean-flag idiom** (annotate
  each hyperedge with an `mdl_keep` role), not onto per-edge p-value thresholding.
- **Dependency policy:** at the time of this note, `numpy` and `scipy` were the optional
  `[full]` extra. They are required since 0.5.0.
- **The `bipartite` module is already an incidence engine** (`_bipartite_projection_matrix`,
  `sdsm`/`fdsm`/`fixed*`, `fastball`, `bicm`), so Family A is essentially built.

## 5. Family A works already

```python
import networkx as nx
import nx_backbone as nb

hyperedges = {"H1": [1, 2, 3], "H2": [1, 2, 3], "H3": [3, 4, 5, 6], "H4": [5, 6]}
nodes = sorted({v for members in hyperedges.values() for v in members})

B = nx.Graph()                                 # incidence bipartite graph
B.add_nodes_from(nodes, bipartite=0)           # nodes
B.add_nodes_from(hyperedges, bipartite=1)      # hyperedges as "artifacts"
for h, members in hyperedges.items():
    for v in members:
        B.add_edge(v, h)

scored   = nb.sdsm(B, agent_nodes=nodes, projection="hyper")
backbone = nb.threshold_filter(scored, "sdsm_pvalue", 0.30, mode="below")
# backbone.edges() -> [(1, 2), (4, 5), (4, 6), (5, 6)]   (verified)
```

The projection family was available before this proposal, but not documented. The paper's
method returns a sub-hypergraph and is the new work.

## 6. Which methods are new

### 6.1 Generalizations (reachable once a hypergraph enters the pipeline)

| Hypergraph method | Reduces to | Notes |
|-------------------|-----------|-------|
| Hyperedge global-weight threshold | `global_threshold_filter` | trivial |
| Degree-preserving projection null (SDSM/FDSM/fixed*) | `sdsm`/`fdsm`/`fixed*` on incidence | **already works** (§5) |
| Disparity / MLF / LANS / NC / ECM on the projection | matching statistical filter | applied to the projected graph |
| Clique- or line-graph expansion + any graph backbone | existing graph methods | transform, then any current method |

### 6.2 Methods without a counterpart for graphs

| Method | Paradigm | Reference / impl | Distinctness |
|--------|----------|------------------|--------------|
| **MDL hypergraph backbone (this paper)** | B2 (compression) | Kirkley+ 2026 | Global MDL optimum over parent/child overlap & nestedness; parameter-free; weighted via γ; sub-hypergraph output. Naive toplex/maximal-face reduction is a degenerate special case. |
| Statistically Validated Hypergraph / Cores (SVH/SVC) | B1 (statistical) | Musciotto+ 2021; HGX `get_svh`/`get_svc` | Needs α; group-level null-model test. |
| Toplex / inclusion (encapsulation) reduction | structural | HNX `toplexes()`, XGI `encapsulation_dag` | Cheap heuristic; subsumed by the MDL objective. |
| s-connectivity / s-line-graph backbone | structural | HNX `s_components` | Parameterized by shared-node threshold `s`; no dyadic analog. |
| Order-resolved hyperedge filtering | utility | building block | Meaningful only with variable arity. |

Most hypergraph backbones generalize existing methods (section 6.1). The MDL method cannot be
built from them, because its objective uses the overlap of more than two nodes and its output
is a sub-hypergraph. It comes first; SVH, SVC and the structural methods come after it.

## 7. Optional interoperability with hypergraph libraries

All four libraries share the incidence (two-mode) form and support the HIF JSON format, so
converters are short and add no required dependency.

| Library | Hypergraph type(s) | → incidence / bipartite (in) | ← construct (from our output) | HIF |
|---------|--------------------|------------------------------|-------------------------------|-----|
| **XGI** (`xgi`) | `Hypergraph`, `DiHypergraph`, `SimplicialComplex` | `xgi.to_bipartite_graph`, `xgi.to_incidence_matrix` | `xgi.from_bipartite_graph`, `xgi.from_incidence_matrix` | `xgi.read_hif`/`write_hif` |
| **HyperNetX** (`hypernetx`) | `Hypergraph` | `.bipartite()`, `.incidence_matrix()`, `.incidence_dict` | `Hypergraph.from_bipartite`, `.restrict_to_edges(keep)` | supported |
| **HypergraphX** (`hypergraphx`) | `Hypergraph`, Temporal/Directed/Multiplex | `.binary_incidence_matrix(return_mapping=True)` | `Hypergraph(edge_list=...)` | supported |
| **HAT** (`HAT`) | `Hypergraph` (tensor/incidence) | `.incidence_matrix` | `Hypergraph(incidence_matrix=...)` | import/export |

- **`restrict_to_edges`** (HNX) is the natural way to return the MDL backbone as a
  native object in each library; HGX/HNX also give SVH/toplex references.
- Design: (1) **HIF** as a stdlib-only hub (`read_hif`/`write_hif` into our
  hyperedge-list form); (2) thin lazy `from_*`/`to_*` adapters (~10–20 lines each,
  since the converters above already exist); (3) optional extras
  `nx-backbone[xgi|hypernetx|hypergraphx|hat]`. Core install unchanged; each
  adapter imports its library lazily and errors with an install hint if absent.

## 8. Gap analysis and challenges

1. **No native hypergraph type in NetworkX.** Use a hyperedge-list / incidence
   representation internally (§9.1); the MDL optimizer's `Int(G)` is itself a
   NetworkX graph.
2. **Sub-hypergraph output.** Doesn't flow through `threshold_filter`. Mirror the
   boolean-flag idiom: annotate hyperedges with an `mdl_keep` role + a
   `hyperedge_filter`, and optionally return a native library object.
3. **Global optimizer, not a per-edge score.** The MDL backbone is a combinatorial
   optimum (greedy), unlike independent per-edge p-values. Document it as a
   "direct" method like the spanning-tree/metric backbones.
4. **One parameter for weights (γ).** It applies to weighted input only; the default is
   `γ=1`.
5. **Dependency policy preserved.** `networkx` + `numpy`/`scipy`
   (`scipy.special.gammaln`); the four libraries stay optional; HIF is stdlib-only.

## 9. Proposed design and re-scoped plan

### 9.1 Representation

Internal: a hyperedge list (tuples or `frozenset`s) and a node order, with the
incidence matrix or two-mode graph built on demand. This needs no new dependency and
is the form that HIF and the four libraries share.

### 9.2 Phase 0: reading hypergraphs in, and family A (implemented)

`nx_backbone.hypergraph_io` provides `hypergraph_to_bipartite` (enabling the
existing SDSM/FDSM/fixed projection backbones on hypergraphs), `read_hif`/`write_hif`
(stdlib-only HIF interchange, cross-checked against xgi in tests), and lazy
`from_*`/`to_*` adapters for xgi, HyperNetX, HypergraphX, and HAT. No required
dependency is added.

### 9.3 Phase 1: the MDL hypergraph backbone (implemented)

A `hypergraph` module implementing Kirkley+ 2026. This is the original sketch. The final
function has no `sample_pairs`, and returns an object with the backbone, so
`hyperedge_filter` was not needed; see its page in the API reference.

```python
# nx_backbone/hypergraph.py
def mdl_hypergraph_backbone(
    hyperedges, weights=None, gamma=1.0, prior="poisson",
    method="auto",          # "node" | "edge" | "auto" (run both, keep lower L)
    sample_pairs=None, seed=None,
):
    """Return the MDL-optimal backbone (Kirkley et al. 2026).

    Returns a result with: backbone hyperedges, parent->children assignment,
    description_length, and compression_ratio eta. Also annotates each hyperedge
    with an `mdl_keep` boolean role.
    """

def hyperedge_filter(scored, role="mdl_keep"):
    """Boolean-flag filter -> the backbone sub-hypergraph."""

def hypergraph_compression_ratio(hyperedges, backbone=None, weights=None, gamma=1.0):
    """Inverse compression ratio eta (Eq. 8) as an evaluation measure."""
```

Building blocks: `intersection_graph(hyperedges)` (NetworkX), the parent/child MDL
terms (`gammaln`-based), greedy "node"/"edge" optimizers over the star partition,
and optional pair-sampling for very large/dense inputs.

**Local variant (Appendix E), implemented in #24.** A separate function,
`local_mdl_hypergraph_backbone(hyperedges, weights=None, gamma=1.0,
prior="poisson", aggregation="majority", method="auto")`, rather than a
`method="local"` option: the local variant has its own choice (the aggregation
rule), and it still needs a greedy optimizer for each neighborhood, so putting
it in `method` would mix two separate choices. It returns the same
`HypergraphBackbone`. The equations, as in the paper:

- Neighborhood `G_i = {e ∈ G : i ∈ e}`; `B_i* = argmin_{B_i ⊆ G_i} L(G_i, B_i)`
  with `G_i` "considered in isolation" (Eq. E1); `Lw` (Eq. 13) replaces `L` for
  weighted input.
- Aggregation: `"union"` keeps `e` if any of its nodes keeps it (Eq. E2);
  `"majority"` (default; used for Table II) if a majority do; `"all"` if every
  node does.
- `L^(local)(G, B^(local)) = Σ_i L(G_i, B_i* ∩ B^(local))` (Eq. E3) and
  `η^(local) = L^(local)(G, B^(local)) / L^(local)(G, G)` (Eq. E4).

The appendix leaves some details open. These are the choices made, each
documented in the function's Notes:
(1) "in isolation" means `N`, `L` and the empirical-Bayes mean weight are those
of `G_i`. (2) "Majority" means at least half of the hyperedge's nodes. Only that
reading gives the paper's stated consistency with the disparity filter's
"either endpoint" rule for pairwise edges. (3) In E3, each remaining hyperedge
of `G_i` is assigned to the parent in `B_i* ∩ B^(local)` that encodes it most
cheaply. If that set is empty (possible only under majority/all), the
neighborhood is charged `L(G_i, G_i)`. (4) The E4 denominator is
`Σ_i L(G_i, G_i)`. Read literally, `B_i* ∩ G = B_i*` would make `η^(local) ≡ 1`
under union. `η^(local) ≤ 1` holds under union, but it can exceed 1 under
majority/all. The result records `aggregation`, each node's `B_i*`
(`local_backbones`) and `L(G_i, B_i*)` (`local_description_lengths`).

The appendix has no synthetic benchmark; its Fig. 7 shows only the output of
the union rule on a toy hypergraph whose input is not given. Table II needs
the empirical datasets. The tests therefore use a planted construction of
our own: cores with nested sub-hyperedges plus "satellite" hyperedges whose
peripheral nodes appear nowhere else. The global backbone drops every
satellite, and the local (majority) backbone keeps every one of them while
still pruning the nested sub-hyperedges. The tests also check the
aggregation definitions, the union rule's node coverage, E1 against the global
backbone of each `G_i`, E3/E4, γ = 1 against the unweighted result, and
determinism.

### 9.4 Phase 2: other methods (implemented)

Structural methods: `maximal_hyperedges`
(inclusion/toplex reduction), `order_filter` (order-resolved filtering), and
`intersection_graph(..., s=...)` + `s_components` (s-line graph / s-connectivity).
These are stdlib + networkx only and return plain hyperedge collections.

Statistical methods: `statistically_validated_hypergraph`
(SVH) and `statistically_validated_cores` (SVC), the null-model validation of Musciotto,
Battiston & Mantegna (2021), re-implemented from HGX
`get_svh`/`get_svc` with a lazy `scipy` dependency (exact hypergeometric tail for SVH, binomial for SVC, + Benjamini-Hochberg
FDR). P-values verified exactly against `scipy.stats.binom`.

### 9.5 Testing strategy

- Phase 0: round-trip converter tests per library + HIF; equivalence of
  `hypergraph_to_bipartite + sdsm` with the manual recipe.
- Phase 1: reproduce the paper's controlled synthetic experiments, planted
  fully-nested simplices and parent/child-with-noise hypergraphs (Figs. 1–3):
  backbone recovers planted top faces; `η` behaves as reported; greedy ≈ exact on
  tiny inputs; `γ=1` ≡ unweighted; `γ→0` forces high-weight edges in; determinism
  via `seed`.
- Cross-validate against HGX/HNX where installed (skipped otherwise).

## 10. Decisions made during implementation

1. Both greedy schemes are implemented (`method="edge"` and `"node"`). The default,
   `method="auto"`, runs both and keeps the lower description length, as in the paper.
2. The default weight prior is `poisson` and the default `γ` is `1.0`.
3. The result is a `HypergraphBackbone` dataclass (backbone, assignment, `η`, description
   lengths).
4. The local variant is `local_mdl_hypergraph_backbone` with `aggregation="majority"`
   (default), `"union"` or `"all"`; section 9.3 lists how it reads the paper (#24).

## 11. References

- **Kirkley, Felippe, Malizia & Battiston. Hypergraph backboning. arXiv:2606.00893 (2026).**
- Musciotto, Battiston & Mantegna. Detecting informative higher-order interactions
  in statistically validated hypergraphs. *Communications Physics* (2021),
  arXiv:2103.16484. https://www.nature.com/articles/s42005-021-00710-4
- Backbone 3.0: An R package for extracting network backbones. *PLOS One* (2026).
  https://journals.plos.org/plosone/article?id=10.1371%2Fjournal.pone.0349258
- Coscia & Neffke. Network backboning with noisy data. arXiv:1701.07336.
- HIF: The hypergraph interchange format. arXiv:2507.11520;
  standard: https://github.com/HIF-org/HIF-standard
- Hypergraphx (HGX). arXiv:2303.15356. https://github.com/HGX-Team/hypergraphx
- HyperNetX (HNX). arXiv:2310.11626. https://github.com/pnnl/HyperNetX
- XGI. https://github.com/xgi-org/xgi
- Hypergraph Analysis Toolbox (HAT). https://github.com/Jpickard1/Hypergraph-Analysis-Toolbox
