# Instructions for coding agents

nx-backbone removes edges from a NetworkX graph and keeps those that matter for a question. It can
also merge nodes into groups. This
file has the rules that are easy to miss. The linked pages have the rest. They are also on the
[website](https://www.brianckeegan.com/nx-backbone/).

- **Your task uses the package:** read [Using the package](#using-the-package).
- **Your task changes this repository:** read both parts.

## Using the package

Most methods work in two steps. The method writes a score on every edge of a copy of the graph.
A filter then makes the backbone.

```python
import networkx as nx
import nx_backbone as nb

G = nx.les_miserables_graph()
scored = nb.marginal_likelihood_filter(G)
backbone = nb.threshold_filter(scored, "ml_pvalue", 0.05, mtc="bh")
print(backbone.number_of_edges())  # 100 of 254

print(
    nb.describe_backbone(
        "marginal_likelihood_filter", alpha=0.05, mtc="bh", original=G, backbone=backbone
    )
)
```

- **Do not analyze the scored graph.** It still has every edge. Which attribute each method writes,
  and which filter fits it, is in [workflow.rst](docs/user_guide/workflow.rst).
- **Choose the method for the question.** Do not default to one method.
  [choosing_method.rst](docs/user_guide/choosing_method.rst) starts from what should survive. Say
  which method you chose and why.
- **Check the direction of a score.** Small p-values are good, but for most other scores large
  is good: `nb.threshold_filter(..., mode="above")`, or `nb.fraction_filter(..., ascending=False)`.
- **A larger weight means a stronger connection.** Convert distances first. Tests for counts need
  weights that count independent events, see `unit=` in
  [weight_transforms.rst](docs/user_guide/weight_transforms.rst).
- **Look at the kinds of nodes.** If edges only join people to events, pass `sides=` or `groups=`
  where a method has it, or make a projection and say which kind of node it keeps.
  [bipartite_backbone.rst](docs/tutorials/bipartite_backbone.rst) lists what works.
- **Fewer nodes is another task than fewer edges.** To merge nodes, use `nb.coarsen_graph` with groups
  that you have or found, for example with NetworkX's community functions. nx-backbone has none of its
  own. Merge before you take a backbone, keep as many groups as the question allows, and report
  `nb.coarsening_quality`. [coarsening.rst](docs/user_guide/coarsening.rst) says which measure fits
  which groups.
- **Test many edges with care.** Pass `mtc=` to correct the p-values, and use `nb.check_null` to see
  if the null model fits the network at all.
- **Do not silence warnings.** Most say that the result is not what it looks like, for example that
  the filter kept every edge.
- **Set `seed=`** where a function has it, and name the package version with the results. Defaults
  can change between versions.
- **Do not write citations from memory.** `nb.describe_backbone` writes the methods text and the
  references, also with `style="bibtex"`.

## Changing this repository

Set up with `pip install -e ".[dev,docs]"`. Run these before you push:

```sh
ruff check nx_backbone tests scripts benchmarks docs/conf.py docs/_figures docs/_ext docs/examples
ruff format --check nx_backbone tests scripts docs/conf.py docs/_figures docs/_ext docs/examples
mypy nx_backbone
python -m numpydoc lint nx_backbone/*.py
pytest -n auto -m "not slow" --doctest-modules nx_backbone tests
```

[contributing.rst](docs/contributing.rst) explains the tests, the figures, the style of the
documentation and how to build it.

- **Names are a promise until 2.0.** Do not rename or remove a function, an argument or an accepted
  value. A new argument goes last and has a default that keeps the results the same. Never edit
  the files `tests/public_api_1.*.json` to make a test pass. See
  [compatibility.rst](docs/compatibility.rst).
- **Do not weaken a test** to make it pass, and do not skip it. Find the cause.
- **A new method or option** needs a docstring with its source and an example, a test against the
  definition or the numbers in the paper, an entry in `nx_backbone/describe.py`, a line in
  [changelog.rst](docs/changelog.rst), and its place in the guides. Tests name what is missing.
- **Check each paper and DOI you cite** at the publisher, Crossref or OpenAlex, and add it to
  [references.bib](references.bib). `python scripts/check_references.py` compares the file with
  OpenAlex and Semantic Scholar.
- **Import NumPy, SciPy, Matplotlib and pandas inside functions**, not at the top of a module.
- **Do not run `ruff format` on all of `docs`.** Use the paths above.
- **Write plain American English** and follow the style section of
  [contributing.rst](docs/contributing.rst). A number in the documentation needs a test or a
  calculation behind it. Examples of coarsening keep at least half of the nodes.
- **One pull request for one change.** Add the label `full-ci` only if you change scores, example
  networks, stored results or required versions.
- **Ask a maintainer first** before anything that breaks code written for a released version.
- **Never tag, release, or start the workflows** that publish the package or the website.
