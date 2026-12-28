<h1>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/brianckeegan/nx-backbone/main/docs/_static/logo-dark.svg">
    <img alt="nx-backbone" src="https://raw.githubusercontent.com/brianckeegan/nx-backbone/main/docs/_static/logo-light.svg" width="100%">
  </picture>
</h1>

[![PyPI version](https://img.shields.io/pypi/v/nx-backbone)](https://pypi.org/project/nx-backbone/)
[![Conda version](https://img.shields.io/conda/vn/brianckeegan/nx-backbone?label=conda)](https://anaconda.org/brianckeegan/nx-backbone)
[![Python versions](https://img.shields.io/pypi/pyversions/nx-backbone)](https://pypi.org/project/nx-backbone/)
[![Test status](https://img.shields.io/github/actions/workflow/status/brianckeegan/nx-backbone/tests.yml?branch=main&label=tests)](https://github.com/brianckeegan/nx-backbone/actions/workflows/tests.yml)
[![Documentation status](https://img.shields.io/github/actions/workflow/status/brianckeegan/nx-backbone/deploy-docs.yml?label=docs)](https://www.brianckeegan.com/nx-backbone/)
[![License](https://img.shields.io/pypi/l/nx-backbone)](https://github.com/brianckeegan/nx-backbone/blob/main/LICENSE)

Backbone extraction algorithms for complex networks, built on [NetworkX](https://networkx.org/).

A backbone keeps the links of a network that matter for a question and drops the rest.
This library has methods for weighted, unweighted, directed, bipartite, temporal and
higher-order (hypergraph) networks. A method scores every link of a NetworkX graph, and a
filter keeps the links that pass. The public API has type annotations (`py.typed`), and
the functions that take and return graphs can run on NetworkX backends such as
`nx-parallel`.

Full documentation: https://www.brianckeegan.com/nx-backbone/

## Installation

nx-backbone needs Python 3.12 or later. NetworkX, NumPy and SciPy are installed with it.

**From PyPI**

```bash
pip install nx-backbone
pip install "nx-backbone[viz]"    # with Matplotlib, for the plotting functions
```

**With conda**, from the [`brianckeegan` channel](https://anaconda.org/brianckeegan/nx-backbone) (the package is not on conda-forge)

```bash
conda install -c brianckeegan -c conda-forge nx-backbone
```

**From source on GitHub**

```bash
# The latest development version
pip install "nx-backbone @ git+https://github.com/brianckeegan/nx-backbone.git"

# An editable copy, to change the code and run the tests
git clone https://github.com/brianckeegan/nx-backbone.git
cd nx-backbone
pip install -e ".[test]"
```

The [installation guide](https://www.brianckeegan.com/nx-backbone/install.html) covers plotting, the hypergraph and temporal network libraries, installing a particular version, and upgrading from `networkx-backbone`.

## Quick start

```python
import networkx as nx
import nx_backbone as nb

G = nx.les_miserables_graph()

# 1) Score every edge
scored = nb.marginal_likelihood_filter(G)

# 2) Keep the edges that pass, corrected for testing every pair of nodes
pairs = len(G) * (len(G) - 1) // 2
backbone = nb.threshold_filter(scored, "ml_pvalue", 0.05, mtc="bh", n_tests=pairs)

# 3) Look at what is left
print(f"Edges kept: {nb.edge_fraction(G, backbone):.1%}")
print(f"Nodes kept: {nb.node_fraction(G, backbone):.1%}")

# 4) A paragraph for the methods section, with citations
print(
    nb.describe_backbone(
        "marginal_likelihood_filter",
        alpha=0.05,
        mtc="bh",
        n_tests=pairs,
        original=G,
        backbone=backbone,
    )
)
```

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/brianckeegan/nx-backbone/main/docs/_static/readme/quickstart-dark.png">
  <img alt="Two drawings of Les Misérables with the characters in the same places: all 254 links, and the 24 links of the backbone" src="https://raw.githubusercontent.com/brianckeegan/nx-backbone/main/docs/_static/readme/quickstart-light.png" width="100%">
</picture>

To use your own network, read it with pandas: `G = nb.to_graph(pd.read_csv("edges.csv"))`, with the
columns `source`, `target` and `weight`
([more](https://www.brianckeegan.com/nx-backbone/quickstart.html#your-own-network)).

This test is for weights that count independent events. [Choosing a method](https://www.brianckeegan.com/nx-backbone/user_guide/choosing_method.html)
leads from your data and your question to one method, and says when not to use it. The
[method gallery](https://www.brianckeegan.com/nx-backbone/tutorials/graph_gallery.html) draws every
method's backbone beside the original graph. To cite the package, use
[`CITATION.cff`](CITATION.cff).

## What is in it

The [API reference](https://www.brianckeegan.com/nx-backbone/api/index.html) lists every function.

### Which links are heavier than chance?
| Your question | Functions |
|---------------|-----------|
| One node's links compared with each other | `disparity_filter`, `lans_filter`, `polya_filter`, `multiple_linkage_analysis` |
| Links compared with the strength (or degree) of both ends | `marginal_likelihood_filter`, `noise_corrected_filter`, `hypergeometric_filter`, `ecm_filter`, `gloss_filter` |
| Given distance, size or groups | `covariate_filter`, `hypergeometric_filter(groups=...)` |
| Flows that are not returned | `direction_filter` |
| A cutoff chosen by the data, without p-values | `mdl_backbone`, `select_threshold` |

### What must survive in a smaller network?
| Your question | Functions |
|---------------|-----------|
| Distances | `metric_backbone`, `spanner_backbone`, `high_salience_skeleton`, `edge_betweenness_filter`, `glab_filter` |
| Connections | `maximum_spanning_tree_backbone`, `ultrametric_backbone`, `orthogonal_mst_backbone` |
| Diffusion, cuts, holes | `adaptive_flow_backbone`, `effective_resistance_sparsifier`, `edge_collapse_backbone` |
| Every node's strongest links | `strongest_n_ties`, `primary_linkage_analysis`, `local_scaling_backbone`, `doubly_stochastic_filter` |
| The strongest links or cores of the network | `global_threshold_filter`, `global_sparsification`, `h_backbone`, `s_core_backbone`, `node_degree_filter`, `modularity_backbone` |
| A planar graph | `triangulated_maximally_filtered_graph`, `planar_maximally_filtered_graph` |
| Hierarchy or circulation in a directed flow | `hodge_decomposition` |

### Which links are inside groups, bridges, or errors?
| Your question | Functions |
|---------------|-----------|
| Shared neighbors | `jaccard_backbone`, `adamic_adar_index`, `resource_allocation_index` and other scores |
| Sparse networks; links that may be errors | `ricci_curvature_backbone`, `link_reliability` |
| Links without weights | `sparsify`, `lspar`, `local_degree` |

### What if my data are not an ordinary network?
| Your question | Functions |
|---------------|-----------|
| Matrices, tables, correlations | `to_graph`, `correlation_filter`, `partial_correlation_filter`, `multigraph_to_weighted`, `transform_weights` |
| Two kinds of nodes | `sdsm`, `fdsm`, `fixedfill`, `fixedrow`, `fixedcol`, `backbone_from_projection` |
| Groups of any size (hypergraphs) | `mdl_hypergraph_backbone`, `local_mdl_hypergraph_backbone`, `statistically_validated_hypergraph`, `hypergraph_resistance_sparsifier` |
| Networks over time | `flatten_temporal`, `snapshots_from_events`, `persistence`, `backbone_stability`, `weight_trend`, `kalman_backbone`, `edge_persistence_hmm` |

### Which edges do I keep, and can I trust them?
| Your question | Functions |
|---------------|-----------|
| Filter the scores | `threshold_filter`, `fraction_filter`, `boolean_filter`, `consensus_backbone` |
| Check and compare | `compare_backbones`, `check_null`, `bootstrap_support`, `qap_test` |
| Draw and report | `compare_graphs`, `graph_difference`, `describe_backbone` |

### Coming from netbone or R backbone

The methods of [netbone](https://gitlab.liris.cnrs.fr/coregraphie/netbone) (Yassin et
al., 2023) are here; [docs/design/yassin-2025-coverage.md](docs/design/yassin-2025-coverage.md)
checks the package method by method against the two comparative studies by Yassin et al.
(2025). So is every model of Neal's
[Backbone 3.0](https://doi.org/10.1371/journal.pone.0349258), with its corrections for
multiple testing (`mtc=`), signed backbones (`signed=True`), edge constraints
(`sdsm(prohibited=, required=)`) and its `narrative` option (`describe_backbone`); see
[docs/design/backbone-3.0-coverage.md](docs/design/backbone-3.0-coverage.md) and the
[guide for R users](https://www.brianckeegan.com/nx-backbone/auto_examples/r_and_scale/plot_coming_from_r.html).

## More examples

### Bipartite backbone

```python
B = nb.load_dataset("us_senators")  # senators and their committees, 2015-2026
senators = [n for n, side in B.nodes(data="bipartite") if side == 0]

# Which senators share more committees than chance? Holm's correction makes even
# one false link unlikely (at most 5%).
scored = nb.sdsm(B, agent_nodes=senators)
backbone = nb.threshold_filter(scored, "sdsm_pvalue", 0.05, mtc="holm")
```

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/brianckeegan/nx-backbone/main/docs/_static/readme/senators-dark.png">
  <img alt="Two drawings of United States senators in the same places: all 6,963 pairs that share a committee, and the 198 links of the backbone" src="https://raw.githubusercontent.com/brianckeegan/nx-backbone/main/docs/_static/readme/senators-light.png" width="100%">
</picture>

Projection weights follow the simple/hyper/ProbS/YCN formulations compared by
[Coscia & Rossi (2019)](https://doi.org/10.1145/3341161.3342862)
([arXiv:1906.09081](https://arxiv.org/abs/1906.09081)). Their "hyperbolic"
weight is `1/d(z)` per shared artifact; pass `hyper_projection(..., newman=True)`
(or `projection="newman"`) for Newman's (2001) `1/(d(z) - 1)` collaboration
weight, which matches `nx.bipartite.collaboration_weighted_projected_graph`.

Every bipartite function also takes an agents x artifacts incidence matrix
(NumPy, SciPy sparse or pandas) instead of a graph, as R `backbone` does.
The incidence stays sparse and pairs are scored in blocks of agent rows:

```python
import scipy.sparse as sp

M = sp.random_array((20_000, 5_000), density=0.01, format="csr")
M.data[:] = 1
backbone = nb.backbone_from_projection(M, method="sdsm", alpha=0.01)
```

### Hypergraph backbones

Backbone a hypergraph (a collection of arbitrary-size hyperedges) directly:

```python
# Drop hyperedges that others describe
# (Kirkley, Felippe, Malizia & Battiston, 2026)
H = [(1, 2, 3, 4), (1, 2, 3), (2, 3, 4), (8, 9)]
result = nb.mdl_hypergraph_backbone(H)
print(result.backbone)  # [frozenset({1, 2, 3, 4}), frozenset({8, 9})]
```

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/brianckeegan/nx-backbone/main/docs/_static/readme/groups-dark.png">
  <img alt="The four groups of the example as outlines around their members; in the backbone, the groups 1-2-3-4 and 8-9 are left" src="https://raw.githubusercontent.com/brianckeegan/nx-backbone/main/docs/_static/readme/groups-light.png" width="100%">
</picture>

```python
# Keep hyperedges that recur more than chance (Musciotto, Battiston & Mantegna, 2021)
# Nodes 1 and 2 meet only each other; 3 to 6 meet whoever sits next to them.
events = [(1, 2)] * 5 + [(3, 4), (4, 5), (5, 6), (6, 3)] * 25
svh = nb.statistically_validated_hypergraph(events, alpha=0.05)
```

Interoperate with the higher-order ecosystem (all optional, lazily imported), or
reuse the bipartite projection backbones via the incidence graph:

```python
B, nodes = nb.hypergraph_to_bipartite(H)  # -> NetworkX bipartite graph
scored = nb.sdsm(B, agent_nodes=nodes)  # projection backbone of a hypergraph

nb.write_hif(H, "graph.hif")  # HIF interchange (xgi/HNX/HGX/HAT)
edges = nb.from_xgi(xgi_hypergraph)  # xgi / hypernetx / hypergraphx / hat
```

### Temporal networks

A network observed over time can be a dict of snapshots, a `MultiGraph` of
timestamped events, or a `MultiGraph` of spans with `start`/`end`. The temporal
module converts between the three forms and collapses any of them into one
static weighted graph for the methods above:

```python
from datetime import timedelta

# Who edited which Wikipedia article about networks, and when. With your own
# pandas table of sources, targets and times: M = nb.from_event_table(df)
M = nb.load_events("wikipedia_editors")
years = nb.snapshots_from_events(M, freq=timedelta(days=365))  # one graph per year
H = nb.flatten_temporal(years)  # one edge per pair; "n_obs" counts its years

# Which editors came back to an article in at least three years?
backbone = nb.threshold_filter(H, "n_obs", 3, mode="above")
```

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/brianckeegan/nx-backbone/main/docs/_static/readme/edits-dark.png">
  <img alt="Two drawings of Wikipedia editors and articles in the same places: all 10,764 links, and the 297 links of the backbone" src="https://raw.githubusercontent.com/brianckeegan/nx-backbone/main/docs/_static/readme/edits-light.png" width="100%">
</picture>

`from_dynetx`, `from_teneto` and `from_pathpy` read the networks of those libraries.

Other functions score how lasting a link is, over the whole period or step by step; see
the [temporal networks guide](https://www.brianckeegan.com/nx-backbone/user_guide/temporal.html).

## Example networks

Thirteen networks ship with the package: biological, social, infrastructural and information
networks; directed and bipartite graphs and two hypergraphs; none with more than 12,000 edges.

```python
G = nb.load_dataset("us_airports")  # seats on flights between 500 airports
emails, counts = nb.load_hypergraph("enron_emails")
nb.dataset_info("us_airports")["citation"]
```

The [datasets page](https://www.brianckeegan.com/nx-backbone/user_guide/datasets.html)
lists them. Each has its own source, citation and license, which the package's license
does not replace. A [benchmark](https://www.brianckeegan.com/nx-backbone/user_guide/network_benchmark.html)
compares 16 methods on them,
[another](https://www.brianckeegan.com/nx-backbone/user_guide/network_breakup.html) shows how the
networks fall apart as methods get stricter, and
[drawings](https://www.brianckeegan.com/nx-backbone/user_guide/network_drawings.html) show what the
methods keep.

## Dependencies

- **Required**: Python >= 3.12, `networkx >= 3.4`, `numpy >= 2.2`, `scipy >= 1.15` (version floors match NetworkX's own)
- **Matplotlib (optional)**: `matplotlib >= 3.10` (`[viz]`) draws the comparisons. Calling a function without the optional package it needs raises `ImportError`.
- **pandas (optional, lazily imported)**: data-frame input (`to_graph`, bipartite incidence tables), pandas event tables (`from_event_table`, `to_event_table`), and frequency strings such as `freq="1D"` in the temporal module. Install it separately (`pip install pandas`). `transform_weights` accepts scikit-learn transformers by duck typing, so scikit-learn is never required.
- **Backends (optional)**: install a NetworkX backend such as `nx-parallel` and list it in `nx.config.backend_priority` (see the backends user-guide page).
- **Hypergraph interop (optional, lazily imported)**: `xgi >= 0.9.1`, `hypernetx >= 2.3.10`, `hypergraphx >= 1.7.7`, `HypergraphAnalysisToolbox >= 1.1.18` (extras `[xgi]`, `[hypernetx]`, `[hypergraphx]`, `[hat]`, or all four with `[interop]`)
- **Temporal interop (optional, lazily imported)**: `dynetx >= 0.3.2`, `teneto >= 0.5.3`, `pathpy >= 2.2.0` (extras `[dynetx]`, `[teneto]`, `[pathpy]`, or all three with `[temporal-interop]`; use the `[teneto]` extra, because teneto alone does not import with current nilearn; pathpy 2 is AGPL-3.0-or-later and not bundled)

## Testing

```bash
pip install -e ".[dev]"
pytest --doctest-modules nx_backbone tests   # tests + docstring examples
ruff check nx_backbone tests && ruff format --check nx_backbone tests   # CI lints more; see docs/contributing.rst
```

## Roadmap

Planned work, open gaps, and recently completed milestones are tracked in the
[roadmap](https://www.brianckeegan.com/nx-backbone/roadmap.html)
([source](docs/roadmap.rst)).

## Visualization gallery

Backbone visualizations in the docs are generated with **Sphinx Gallery** from
example scripts under `docs/examples/`.

Build docs (including the graph comparison gallery and function-linked
visualizations):

```bash
pip install -e ".[docs]"
sphinx-build -b html docs docs/_build/html
```

## References

Key papers behind the implemented methods:

- Althöfer, I., Das, G., Dobkin, D., Joseph, D., & Soares, J. (1993). [On sparse spanners of weighted graphs](https://doi.org/10.1007/BF02189308). *Discrete & Computational Geometry*, 9, 81-100.
- Berry, T., & Sauer, T. (2019). [Consistent manifold representation for topological data analysis](https://doi.org/10.3934/fods.2019001). *Foundations of Data Science*, 1(1), 1-38.
- Boissonnat, J.-D., & Pritam, S. (2020). [Edge collapse and persistence of flag complexes](https://doi.org/10.4230/LIPIcs.SoCG.2020.19). *SoCG 2020*, LIPIcs 164, 19:1-19:15.
- Bordier, C., Nicolini, C., & Bifone, A. (2017). [Graph analysis and modularity of brain functional connectivity networks: Searching for the optimal threshold](https://doi.org/10.3389/fnins.2017.00441). *Frontiers in Neuroscience*, 11, 441.
- Brito, M. R., Chávez, E. L., Quiroz, A. J., & Yukich, J. E. (1997). [Connectivity of the mutual k-nearest-neighbor graph in clustering and outlier detection](https://doi.org/10.1016/S0167-7152(96)00213-1). *Statistics & Probability Letters*, 35(1), 33-42.
- Casiraghi, G., & Nanumyan, V. (2021). [Configuration models as an urn problem](https://doi.org/10.1038/s41598-021-92519-y). *Scientific Reports*, 11, 13416.
- Casiraghi, G., Nanumyan, V., Scholtes, I., & Schweitzer, F. (2017). [From relational data to graphs: Inferring significant links using generalized hypergeometric ensembles](https://doi.org/10.1007/978-3-319-67256-4_11). *Social Informatics (SocInfo 2017)*, 111-120.
- Chen, Y., Wiesel, A., Eldar, Y. C., & Hero, A. O. (2010). [Shrinkage algorithms for MMSE covariance estimation](https://doi.org/10.1109/TSP.2010.2053029). *IEEE Transactions on Signal Processing*, 58(10), 5016-5029.
- Coscia, M. & Neffke, F. M. (2017). [Network backboning with noisy data](https://doi.ieeecomputersociety.org/10.1109/ICDE.2017.100). *Proc. IEEE ICDE*, 425-436.
- Coscia, M. & Rossi, L. (2019). [The impact of projection and backboning on network topologies](https://doi.org/10.1145/3341161.3342862). *Proc. IEEE/ACM ASONAM*. [arXiv:1906.09081](https://arxiv.org/abs/1906.09081).
- Cranmer, S. J., Leifeld, P., McClurg, S. D., & Rolfe, M. (2017). [Navigating the range of statistical tools for inferential network analysis](https://doi.org/10.1111/ajps.12263). *American Journal of Political Science*, 61(1), 237-251.
- Dekker, D., Krackhardt, D., & Snijders, T. A. B. (2007). [Sensitivity of MRQAP tests to collinearity and autocorrelation conditions](https://doi.org/10.1007/s11336-007-9016-1). *Psychometrika*, 72(4), 563-581.
- Dianati, N. (2016). [Unwinding the hairball graph: Pruning algorithms for weighted complex networks](https://doi.org/10.1103/PhysRevE.93.012304). *Physical Review E*, 93, 012304.
- Dimitriadis, S. I., Salis, C., Tarnanas, I., & Linden, D. E. (2017). [Topological filtering of dynamic functional brain networks unfolds informative chronnectomics: A novel data-driven thresholding scheme based on orthogonal minimal spanning trees (OMSTs)](https://doi.org/10.3389/fninf.2017.00028). *Frontiers in Neuroinformatics*, 11, 28.
- Eidsaa, M., & Almaas, E. (2013). [s-core network decomposition: A generalization of k-core analysis to weighted networks](https://doi.org/10.1103/PhysRevE.88.062819). *Physical Review E*, 88(6), 062819.
- Feizi, S., Marbach, D., Médard, M., & Kellis, M. (2013). [Network deconvolution as a general method to distinguish direct dependencies in networks](https://doi.org/10.1038/nbt.2635). *Nature Biotechnology*, 31(8), 726-733.
- Foti, N. J., Hughes, J. M., & Rockmore, D. N. (2011). [Nonparametric sparsification of complex multiscale networks](https://doi.org/10.1371/journal.pone.0016431). *PLoS One*, 6(2), e16431.
- Gemmetto, V., Cardillo, A., & Garlaschelli, D. (2017). [Irreducible network backbones: unbiased graph filtering via maximum entropy](https://arxiv.org/abs/1706.00230). arXiv:1706.00230.
- Ghosh, A., Boyd, S., & Saberi, A. (2008). [Minimizing effective resistance of a graph](https://doi.org/10.1137/050645452). *SIAM Review*, 50(1), 37-66.
- Girvan, M., & Newman, M. E. J. (2002). [Community structure in social and biological networks](https://doi.org/10.1073/pnas.122653799). *PNAS*, 99(12), 7821-7826.
- Godard, K., & Neal, Z. P. (2022). [fastball: a fast algorithm to randomly sample bipartite graphs with fixed degree sequences](https://doi.org/10.1093/comnet/cnac049). *J. Complex Networks*, 10(6), cnac049.
- Grady, D., Thiemann, C., & Brockmann, D. (2012). [Robust classification of salient links in complex networks](https://doi.org/10.1038/ncomms1847). *Nature Communications*, 3, 864.
- Guimerà, R., & Sales-Pardo, M. (2009). [Missing and spurious interactions and the reconstruction of complex networks](https://doi.org/10.1073/pnas.0908366106). *PNAS*, 106(52), 22073-22078. [arXiv:1004.4791](https://arxiv.org/abs/1004.4791).
- Hamann, M., Lindner, G., Meyerhenke, H., Staudt, C. L., and Wagner, D. (2016). [Structure-Preserving Sparsification Methods for Social Networks](https://doi.org/10.1007/s13278-016-0332-2). Social Network Analysis and Mining, 6, 22.
- Hunter, D. R., Goodreau, S. M., & Handcock, M. S. (2008). [Goodness of fit of social network models](https://doi.org/10.1198/016214507000000446). *Journal of the American Statistical Association*, 103(481), 248-258.
- Jambulapati, A., Liu, Y. P., & Sidford, A. (2023). [Chaining, group leverage score overestimates, and fast spectral hypergraph sparsification](https://doi.org/10.1145/3564246.3585136). *Proceedings of the 55th Annual ACM Symposium on Theory of Computing (STOC 2023)*, 196-206.
- Jiang, X., Lim, L.-H., Yao, Y., & Ye, Y. (2011). [Statistical ranking and combinatorial Hodge theory](https://doi.org/10.1007/s10107-010-0419-x). *Mathematical Programming*, 127(1), 203-244. [arXiv:0811.1067](https://arxiv.org/abs/0811.1067).
- Kalman, R. E. (1960). [A new approach to linear filtering and prediction problems](https://doi.org/10.1115/1.3662552). *Journal of Basic Engineering*, 82(1), 35-45.
- Katifori, E., Szöllősi, G. J., & Magnasco, M. O. (2010). [Damage and fluctuations induce loops in optimal transport networks](https://doi.org/10.1103/PhysRevLett.104.048704). *Physical Review Letters*, 104, 048704. [arXiv:0906.0006](https://arxiv.org/abs/0906.0006).
- Kirkley, A. (2025). [Fast nonparametric inference of network backbones for weighted graph sparsification](https://doi.org/10.1103/4pg6-mtmt). *Physical Review X*, 15, 031013.
- Kobayashi, T., Takaguchi, T., & Barrat, A. (2019). [The structured backbone of temporal social ties](https://doi.org/10.1038/s41467-018-08160-3). *Nature Communications*, 10, 220.
- Krivitsky, P. N. (2012). [Exponential-family random graph models for valued networks](https://doi.org/10.1214/12-EJS696). *Electronic Journal of Statistics*, 6, 1100-1128.
- Lee, J. R. (2023). [Spectral hypergraph sparsification via chaining](https://doi.org/10.1145/3564246.3585165). *Proceedings of the 55th Annual ACM Symposium on Theory of Computing (STOC 2023)*, 207-218. [arXiv:2209.04539](https://arxiv.org/abs/2209.04539).
- MacMahon, M., & Garlaschelli, D. (2015). [Community detection for correlation matrices](https://doi.org/10.1103/PhysRevX.5.021006). *Physical Review X*, 5, 021006.
- Magelinski, T., Bartulovic, M., & Carley, K. M. (2021). [Measuring node contribution to community structure with modularity vitality](https://doi.org/10.1109/TNSE.2020.3049068). *IEEE Transactions on Network Science and Engineering*, 8(1), 707-723. [arXiv:2003.00056](https://arxiv.org/abs/2003.00056).
- Marcaccioli, R., & Livan, G. (2019). [A Pólya urn approach to information filtering in complex networks](https://doi.org/10.1038/s41467-019-08667-3). *Nature Communications*, 10, 745.
- Massara, G. P., Di Matteo, T., & Aste, T. (2016). [Network filtering for big data: Triangulated maximally filtered graph](https://doi.org/10.1093/comnet/cnw015). *Journal of Complex Networks*, 5(2), 161-178. [arXiv:1505.02445](https://arxiv.org/abs/1505.02445).
- Nadini, M., Bongiorno, C., Rizzo, A., & Porfiri, M. (2020). [Detecting network backbones against time variations in node properties](https://doi.org/10.1007/s11071-019-05134-y). *Nonlinear Dynamics*, 99(1), 855-878.
- Neal, Z. P. (2014). [The backbone of bipartite projections](https://doi.org/10.1016/j.socnet.2014.06.001). *Social Networks*, 39, 84-97.
- Neal, Z. P. (2022). [backbone: An R package to extract network backbones](https://doi.org/10.1371/journal.pone.0269137). *PLoS One*, 17(5), e0269137.
- Neal, Z. P. (2026). [Backbone 3.0: An R package for extracting network backbones](https://doi.org/10.1371/journal.pone.0349258). *PLoS One*, 21, e0349258.
- Neal, Z. P., & Neal, J. W. (2023). [Stochastic Degree Sequence Model with Edge Constraints (SDSM-EC) for Backbone Extraction](https://doi.org/10.1007/978-3-031-53468-3_11). *Complex Networks 12*, 127-136.
- Neal, Z. P., Domagalski, R., & Sagan, B. (2021). [Comparing alternatives to the fixed degree sequence model for extracting the backbone of bipartite projections](https://doi.org/10.1038/s41598-021-03238-3). *Scientific Reports*, 11, 23929.
- Newman, M. E. J. (2001). [Scientific collaboration networks. II. Shortest paths, weighted networks, and centrality](https://doi.org/10.1103/PhysRevE.64.016132). *Physical Review E*, 64, 016132.
- Newman, M. E. J. (2023). [Efficient computation of rankings from pairwise comparisons](https://arxiv.org/abs/2207.00076). *Journal of Machine Learning Research*, 24(238), 1-25.
- Ni, C.-C., Lin, Y.-Y., Luo, F., & Gao, J. (2019). [Community detection on networks with Ricci flow](https://doi.org/10.1038/s41598-019-46380-9). *Scientific Reports*, 9, 9984. [arXiv:1907.03993](https://arxiv.org/abs/1907.03993).
- Ollivier, Y. (2009). [Ricci curvature of Markov chains on metric spaces](https://doi.org/10.1016/j.jfa.2008.11.001). *Journal of Functional Analysis*, 256(3), 810-864. [arXiv:math/0701886](https://arxiv.org/abs/math/0701886).
- Rabiner, L. R. (1989). [A tutorial on hidden Markov models and selected applications in speech recognition](https://doi.org/10.1109/5.18626). *Proceedings of the IEEE*, 77(2), 257-286.
- Radicchi, F., Ramasco, J. J., & Fortunato, S. (2011). [Information filtering in complex weighted networks](https://doi.org/10.1103/PhysRevE.83.046101). *Physical Review E*, 83(4), 046101.
- Rajeh, S., Savonnet, M., Leclercq, E., & Cherifi, H. (2022). [Modularity-based backbone extraction in weighted complex networks](https://arxiv.org/abs/2201.12905). *NetSci-X 2022*, 67-79.
- Rauch, H. E., Tung, F., & Striebel, C. T. (1965). [Maximum likelihood estimates of linear dynamic systems](https://doi.org/10.2514/3.3166). *AIAA Journal*, 3(8), 1445-1450.
- Rosvall, M., & Bergstrom, C. T. (2010). [Mapping change in large networks](https://doi.org/10.1371/journal.pone.0008694). *PLoS ONE*, 5(1), e8694.
- Santos Silva, J. M. C., & Tenreyro, S. (2006). [The log of gravity](https://doi.org/10.1162/rest.88.4.641). *Review of Economics and Statistics*, 88(4), 641-658.
- Saracco, F., Di Clemente, R., Gabrielli, A., & Squartini, T. (2015). [Randomizing bipartite networks: the case of the World Trade Web](https://doi.org/10.1038/srep10595). *Scientific Reports*, 5, 10595.
- Satuluri, V., Parthasarathy, S., & Ruan, Y. (2011). [Local graph sparsification for scalable clustering](https://doi.org/10.1145/1989323.1989399). *SIGMOD*, 721-732.
- Serrano, M. A., Boguna, M., & Vespignani, A. (2009). [Extracting the multiscale backbone of complex weighted networks](https://doi.org/10.1073/pnas.0808904106). *PNAS*, 106(16), 6483-6488.
- Simas, T., Correia, R. B., & Rocha, L. M. (2021). [The distance backbone of complex networks](https://doi.org/10.1093/comnet/cnab021). *J. Complex Networks*, 9(6), cnab021.
- Spielman, D. A., & Srivastava, N. (2011). [Graph sparsification by effective resistances](https://doi.org/10.1137/080734029). *SIAM Journal on Computing*, 40(6), 1913-1926. [arXiv:0803.0929](https://arxiv.org/abs/0803.0929).
- Squartini, T., & Garlaschelli, D. (2011). [Analytical maximum-likelihood method to detect patterns in real networks](https://doi.org/10.1088/1367-2630/13/8/083001). *New Journal of Physics*, 13, 083001.
- Squartini, T., Picciolo, F., Ruzzenenti, F., & Garlaschelli, D. (2013). [Reciprocity of weighted networks](https://doi.org/10.1038/srep02729). *Scientific Reports*, 3, 2729.
- van de Pol, F., & Langeheine, R. (1990). [Mixed Markov latent class models](https://doi.org/10.2307/271087). *Sociological Methodology*, 20, 213.
- Van Nuffel, N. (2007). [Determination of the number of significant flows in origin-destination specific analysis: the case of commuting in Flanders](https://doi.org/10.1080/00343400701281808). *Regional Studies*, 41(4), 509-524.
- Van Nuffel, N., Derudder, B., & Witlox, F. (2010). [Even important connections are not always meaningful: on the use of a polarisation measure in a typology of European cities in air transport networks](https://doi.org/10.1111/j.1467-9663.2009.00547.x). *Tijdschrift voor Economische en Sociale Geografie*, 101(3), 333-348.
- Wald, A., & Wolfowitz, J. (1940). [On a test whether two samples are from the same population](https://doi.org/10.1214/aoms/1177731909). *The Annals of Mathematical Statistics*, 11(2), 147-162.
- Weaver, J. C. (1954). [Crop-combination regions in the Middle West](https://doi.org/10.2307/212355). *Geographical Review*, 44(2), 175-200.
- Yassin A., Cherifi, H., Seba, H., & Togni, O. (2025). [Backbone extraction through statistical edge filtering: A comparative study](https://doi.org/10.1371/journal.pone.0316141). *PLoS One*, 20(1): e0316141.
- Yassin A., Cherifi, H., Seba, H., & Togni, O. (2025). [Exploring weighted network backbone extraction: A comparative analysis of structural techniques](https://doi.org/10.1371/journal.pone.0322298). *PLoS One*, 20(5): e0322298.
- Yassin, A., Haidar, A., Cherifi, H., Seba, H., & Togni, O. (2023). [An evaluation tool for backbone extraction techniques in weighted complex networks](https://doi.org/10.1038/s41598-023-42076-3). *Scientific Reports*, 13, 17000.
- Yildirim, M. A., & Coscia, M. (2014). [Using random walks to generate associations between objects](https://doi.org/10.1371/journal.pone.0104813). *PLoS One*, 9(8), e104813.
- Zhang, X., Zhang, Z., Zhao, H., Wang, Q., & Zhu, J. (2014). [Extracting the globally and locally adaptive backbone of complex networks](https://doi.org/10.1371/journal.pone.0100428). *PLoS One*, 9(6), e100428.
- Zhou, T., Ren, J., Medo, M., & Zhang, Y.-C. (2007). [Bipartite network projection and personal recommendation](https://doi.org/10.1103/PhysRevE.76.046115). *Physical Review E*, 76, 046115.

Other libraries and datasets:

- Yassin, A., Haidar, A., Cherifi, H., Seba, H., & Togni, O. (2023). [netbone](https://gitlab.liris.cnrs.fr/coregraphie/netbone).
- Yassin, A., et al. (2025). [structural-backbone-methods-comparison](https://github.com/al1yass2n/structural-backbone-methods-comparison).
- Neal, Z. (2022). [backbone](https://rbackbone.net/).
- Chrol, B. & Bojanowski, M. (2018). [Proximity-based Methods for Link Prediction](https://cran.r-project.org/web/packages/linkprediction/vignettes/proxfun.html).

## License

BSD 3-Clause License. See [LICENSE](LICENSE) for details.
