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

A network of a few thousand people can have hundreds of thousands of edges, too many to draw
and too many to think about. A *backbone* is a smaller version of it, with only the edges
that matter for your question. nx-backbone finds it in two steps. First, a method
gives every edge of a NetworkX graph a score, such as how often chance alone would give it so
large a weight. Then a filter keeps the edges that pass. There are methods for weighted,
unweighted, directed, bipartite and temporal networks, and for hypergraphs, where a method
returns the groups to keep. Other functions make a network smaller by *merging nodes* instead,
such as the airports of one city, and measure what gets lost.

The documentation is written for students and researchers who know some Python and the basics
of networks and statistics.

**[Documentation](https://www.brianckeegan.com/nx-backbone/)** · [Quickstart](https://www.brianckeegan.com/nx-backbone/quickstart.html) ·
[Choosing a method](https://www.brianckeegan.com/nx-backbone/user_guide/choosing_method.html) ·
[Gallery](https://www.brianckeegan.com/nx-backbone/tutorials/graph_gallery.html)

## From your data to a backbone

Start at the top left. The first chart ends at a method, and the second leads from its scores
to a report.

<a href="https://www.brianckeegan.com/nx-backbone/user_guide/workflow.html">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/brianckeegan/nx-backbone/main/docs/_static/readme/flow-dark.svg">
    <img alt="Two flow charts. The first asks whether you want fewer edges or fewer nodes, what is in your data, what the backbone should show, and whether the weights count independent events, and names a method for each answer. The second asks what the method added, how much is left, whether certain edges must be in it, and whether you can rely on it." src="https://raw.githubusercontent.com/brianckeegan/nx-backbone/main/docs/_static/readme/flow-light.svg" width="100%">
  </picture>
</a>

In the documentation, [every box is a link, and there is a text version](https://www.brianckeegan.com/nx-backbone/user_guide/workflow.html).
Networks with two kinds of nodes have [a chart of their own](https://www.brianckeegan.com/nx-backbone/user_guide/choosing_method.html#choosing-two-mode),
and so has [merging nodes into groups](https://www.brianckeegan.com/nx-backbone/user_guide/choosing_method.html#choosing-merge).

## Installation

From PyPI:

```bash
pip install nx-backbone
```

With conda:

```bash
conda install -c brianckeegan -c conda-forge nx-backbone
```

The development version, from GitHub:

```bash
pip install "nx-backbone @ git+https://github.com/brianckeegan/nx-backbone.git"
```

It needs Python 3.12 or later. Plotting needs Matplotlib: `pip install "nx-backbone[viz]"`.
The [installation guide](https://www.brianckeegan.com/nx-backbone/install.html) covers the optional libraries (pathpy 2, for
temporal networks, is AGPL-3.0-or-later and not bundled), an editable copy, and upgrading from `networkx-backbone`.
Function names and arguments stay the same until version 2.0; defaults and results can change
([compatibility](https://www.brianckeegan.com/nx-backbone/compatibility.html)).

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
  <img alt="Two drawings of Les Misérables with the characters in the same places: all 254 edges, and the 24 edges of the backbone" src="https://raw.githubusercontent.com/brianckeegan/nx-backbone/main/docs/_static/readme/quickstart-light.png" width="100%">
</picture>

The code prints:

```text
Edges kept: 9.4%
Nodes kept: 40.3%
We extracted the backbone with the marginal likelihood filter (Dianati, 2016), which tests each
edge's weight against a binomial null model in which unit edges choose their endpoints with
probability proportional to node strength. Edges were kept if their p-value was below alpha = 0.05
after a Benjamini-Hochberg false discovery rate correction for multiple comparisons ...

References
...
```

To use your own network, read it with pandas: `G = nb.to_graph(pd.read_csv("edges.csv"))`, with the
columns `source`, `target` and `weight`
([more](https://www.brianckeegan.com/nx-backbone/quickstart.html#your-own-network)).

The marginal likelihood filter is for weights that count independent events.
[Choosing a method](https://www.brianckeegan.com/nx-backbone/user_guide/choosing_method.html) leads from your data and your
question to one method, and says when not to use it.

## What is in it

| Your question | Start with |
|---------------|------------|
| [Which edges are heavier than chance?](https://www.brianckeegan.com/nx-backbone/tutorials/statistical_backbone.html) | `disparity_filter`, `marginal_likelihood_filter` |
| [What must survive: distances, connections, diffusion?](https://www.brianckeegan.com/nx-backbone/tutorials/structural_methods.html) | `metric_backbone`, `spanner_backbone`, `maximum_spanning_tree_backbone`, `adaptive_flow_backbone` |
| [Which edges are inside groups, bridges, or errors?](https://www.brianckeegan.com/nx-backbone/tutorials/proximity_scoring.html) | `jaccard_backbone`, `link_reliability`; without weights, `lspar` |
| [Who shares more events, papers or votes than expected?](https://www.brianckeegan.com/nx-backbone/tutorials/bipartite_backbone.html) | `sdsm`, `fdsm` |
| [How do I keep both kinds of nodes, such as people and events, or find a hierarchy?](https://www.brianckeegan.com/nx-backbone/tutorials/bipartite_backbone.html) | `transitivity_filter`, `hierarchical_backbone` |
| [Which groups of any size matter?](https://www.brianckeegan.com/nx-backbone/tutorials/hypergraph_backbone.html) | `mdl_hypergraph_backbone`, `statistically_validated_hypergraph` |
| [What lasts in a network over time, and what is new?](https://www.brianckeegan.com/nx-backbone/tutorials/temporal_backbones.html) | `flatten_temporal`, `persistence`, `increase_filter` |
| [How do I get fewer nodes instead of fewer edges?](https://www.brianckeegan.com/nx-backbone/user_guide/coarsening.html) | `coarsen_graph`, `matching_coarsening`, `structural_equivalence` |

The [API reference](https://www.brianckeegan.com/nx-backbone/api/index.html) lists every function. The methods of
[netbone](https://gitlab.liris.cnrs.fr/coregraphie/netbone) and of R's
[backbone](https://doi.org/10.1371/journal.pone.0349258) are here too: see the
[guide for R users](https://www.brianckeegan.com/nx-backbone/auto_examples/r_and_scale/plot_coming_from_r.html), and the method
by method lists for [netbone](docs/design/yassin-2025-coverage.md) and
[backbone 3.0](docs/design/backbone-3.0-coverage.md).

## More examples

**Two kinds of nodes.** Two senators on the same large committee did not choose each other. This
backbone keeps the pairs who share more committees than chance would give. It connects senators to
senators; the committees are the evidence, and are not in it.

```python
B = nb.load_dataset("us_senators")  # senators and their committees, 2015-2026
senators = [n for n, side in B.nodes(data="bipartite") if side == 0]

# Holm's correction makes even one false edge unlikely (at most 5%).
scored = nb.sdsm(B, agent_nodes=senators)
backbone = nb.threshold_filter(scored, "sdsm_pvalue", 0.05, mtc="holm")
```

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/brianckeegan/nx-backbone/main/docs/_static/readme/senators-dark.png">
  <img alt="Two drawings of United States senators in the same places: all 6,963 pairs of senators who share a committee, and the 198 edges of the backbone" src="https://raw.githubusercontent.com/brianckeegan/nx-backbone/main/docs/_static/readme/senators-light.png" width="100%">
</picture>

**Groups of any size.** The groups 1-2-3 and 2-3-4 are both inside 1-2-3-4, so the large group
already describes them, and the backbone leaves them out.

```python
H = [(1, 2, 3, 4), (1, 2, 3), (2, 3, 4), (8, 9)]
result = nb.mdl_hypergraph_backbone(H)
print(result.backbone)
```

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/brianckeegan/nx-backbone/main/docs/_static/readme/groups-dark.png">
  <img alt="The four groups of the example as outlines around their members; in the backbone, the groups 1-2-3-4 and 8-9 are left" src="https://raw.githubusercontent.com/brianckeegan/nx-backbone/main/docs/_static/readme/groups-light.png" width="100%">
</picture>

```text
[frozenset({1, 2, 3, 4}), frozenset({8, 9})]
```

**Networks over time.** Most people who edit a Wikipedia article do it once. This backbone keeps the
editors who came back to the same article in at least three years, and both kinds of nodes, editors and
articles.

```python
from datetime import timedelta

M = nb.load_events("wikipedia_editors")  # who edited which article, and when
years = nb.snapshots_from_events(M, freq=timedelta(days=365))  # one graph per year
H = nb.flatten_temporal(years)  # one edge per pair; "n_obs" counts its years
backbone = nb.threshold_filter(H, "n_obs", 3, mode="above")
```

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/brianckeegan/nx-backbone/main/docs/_static/readme/edits-dark.png">
  <img alt="Two drawings of Wikipedia editors and articles in the same places: all 10,764 edges, and the 297 edges of the backbone" src="https://raw.githubusercontent.com/brianckeegan/nx-backbone/main/docs/_static/readme/edits-light.png" width="100%">
</picture>

**Fewer nodes instead of fewer edges.** Flights from New York to Miami use several airports. Merge them,
and many small edges become one large edge.

```python
airports = nb.load_dataset("us_airports")  # seats on flights in 2025
city = dict.fromkeys(["EWR", "JFK", "LGA"], "New York") | dict.fromkeys(["FLL", "MIA"], "Miami")
cities = nb.coarsen_graph(airports, {v: city.get(v, v) for v in airports})
print(f"{airports.edges['LGA', 'MIA']['weight'] / 1e6:.1f} million seats from LGA to MIA")
print(f"{cities.edges['New York', 'Miami']['weight'] / 1e6:.1f} million from New York to Miami")
```

```text
2.1 million seats from LGA to MIA
9.8 million from New York to Miami
```

The [tutorial](https://www.brianckeegan.com/nx-backbone/auto_examples/coarsening/plot_airports_to_cities.html) finds connections that a
backbone of single airports misses. The [guide](https://www.brianckeegan.com/nx-backbone/user_guide/coarsening.html) has other ways to
choose groups, also with Louvain, Leiden and Infomap from other packages.

The senators, the editors and the airports are three of the
[fifteen example networks](https://www.brianckeegan.com/nx-backbone/user_guide/datasets.html) in the package. Each has its own
source, citation and license, which the package's license does not replace.

## Contributing

The [contributing guide](https://www.brianckeegan.com/nx-backbone/contributing.html) says how to run the tests and build the
documentation, and the [changelog](https://www.brianckeegan.com/nx-backbone/changelog.html) lists what changed and what is planned.

## License

BSD 3-Clause License. See [LICENSE](LICENSE) for details.

## Citation

If you use nx-backbone in published work, please cite the package and the papers of the methods you used.

Keegan, B. C. (2026). *nx-backbone: Backbone extraction algorithms for complex networks* [Python package]. https://github.com/brianckeegan/nx-backbone

```bibtex
@misc{keegan_nx_backbone,
  author = {Keegan, Brian C.},
  title = {nx-backbone: Backbone extraction algorithms for complex networks},
  year = {2026},
  url = {https://github.com/brianckeegan/nx-backbone},
  note = {Python package}
}
```

Add the version you used, because results can change between versions. `nx_backbone.__version__` prints it.

For the methods, `nb.describe_backbone("disparity_filter", style="bibtex")` prints the papers of one method.
[`references.bib`](https://github.com/brianckeegan/nx-backbone/blob/main/references.bib) has all of them.
