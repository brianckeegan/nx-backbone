Your Data
=========

Most methods take a NetworkX graph whose edges have a positive ``"weight"``. This page
makes one from a table, a matrix, repeated events, correlations, or several networks of
the same nodes. For two kinds of nodes, see :doc:`../tutorials/bipartite_backbone`; for
networks over time, :doc:`temporal`.

What a weight must be
---------------------

- **Higher means stronger.** Turn a distance or a cost into a strength first, for
  example with :func:`~nx_backbone.transform_weights`.
- **Positive.** Leave out pairs that never met instead of giving them a weight of 0.
  Most methods refuse negative weights.
- **A count of events, for some tests.** Trips, messages and shared papers are counts.
  :doc:`choosing_method` says which tests are made for counts only, and
  :doc:`weight_transforms` what the unit does.

A table of edges
----------------

:func:`~nx_backbone.to_graph` reads a pandas ``DataFrame`` with a row for each pair of
nodes. Name the columns::

    import networkx as nx
    import nx_backbone as nb
    import pandas as pd

    edges = pd.DataFrame(
        {"from": ["a", "a", "b", "c"], "to": ["b", "c", "c", "d"],
         "trips": [12, 1, 7, 3]}
    )                                    # or pd.read_csv("trips.csv")
    G = nb.to_graph(edges, source="from", target="to", weight="trips")

The edges keep the name of the column, so tell each method which attribute to read::

    scored = nb.disparity_filter(G, weight="trips")
    backbone = nb.threshold_filter(scored, "disparity_pvalue", 0.3)
    nx.to_pandas_edgelist(backbone, source="from", target="to")

:func:`~networkx.convert_matrix.to_pandas_edgelist` returns a table again, with a column
for the weight and one for each score. For a directed graph, pass ``directed=True``.

**Each pair may appear only once.** If your table has a row per event, add the rows
first. In an undirected graph, a–b and b–a are the same pair, so put the two names in
order before that::

    log = pd.DataFrame({"from": ["a", "b", "a"], "to": ["b", "a", "c"]})
    log["trips"] = 1
    log[["from", "to"]] = [sorted(pair) for pair in log[["from", "to"]].values]
    counts = log.groupby(["from", "to"], as_index=False).sum()  # a-b: 2, a-c: 1

.. page-figure:: your_data/log-to-graph

Edges in a Python list work without pandas, as tuples of the two ends and the weight::

    G = nb.to_graph([("a", "b", 2), ("a", "c", 1)])

An adjacency matrix
-------------------

:func:`~nx_backbone.to_graph` also reads a NumPy array or a SciPy sparse matrix. Name
the rows and columns with ``nodelist``. A matrix as plain Python data is a list of lists,
not of tuples. An undirected graph needs a symmetric matrix.

In one call
-----------

:func:`~nx_backbone.backbone_from_weighted` and
:func:`~nx_backbone.backbone_from_unweighted` take a table or a matrix, score it and
filter it::

    backbone = nb.backbone_from_weighted(
        edges, source="from", target="to", weight="trips", alpha=0.3
    )

:func:`~nx_backbone.backbone` does the same for all kinds of data. When no ``method`` is
given, it treats a ``DataFrame`` with the ``source`` and ``target`` columns, or a list of
tuples, as a table of edges, and any other matrix as a bipartite incidence matrix, with agents as rows. Name a
weighted or unweighted method to read a matrix as an adjacency matrix.

Single methods such as :func:`~nx_backbone.disparity_filter` take graphs only, as
NetworkX functions do: convert once, and use the graph with as many methods as you like.
Bipartite functions are the exception (see :doc:`../api/bipartite`).

Repeated edges in a multigraph
------------------------------

A ``MultiGraph`` with parallel edges becomes a weighted graph with
:func:`~nx_backbone.multigraph_to_weighted`, which counts the edges of each pair, adds
their weights (``aggregate="sum"``), or counts distinct kinds of edges
(``edge_type_attr=``). :func:`~nx_backbone.backbone_from_weighted` does this by itself::

    weighted = nb.multigraph_to_weighted(MG, edge_type_attr="edge_type")

.. _workflow-correlations:

A correlation matrix
--------------------

.. seealso:: :ref:`tutorial-correlation-networks`, a narrative tutorial that tests each step on series with a known answer.

A correlation matrix links every pair of variables, and entries measured from
few observations are partly noise.
:func:`~nx_backbone.correlation_filter` (MacMahon & Garlaschelli, 2015)
removes the noise that random-matrix theory predicts for the number of
observations, and by default the global mode that moves all variables together.

How the method decides, on a small example:

.. method-steps:: correlations

It returns a dense graph whose weights are the filtered correlations, positive
or negative. They are not significance scores, so continue with a sparsifier
rather than a p-value cut::

    import numpy as np

    X = ...                              # one row per variable, one column per time
    C = np.corrcoef(X)                   # or df.corr(), one column per variable
    G = nb.correlation_filter(C, n_observations=X.shape[1])

    # The strongest positive edges, for example 5% of all pairs:
    H = nb.global_sparsification(G, s=0.05)
    backbone = nb.boolean_filter(H, "global_sparsification_keep")

    # Or a planar graph, which gives every variable a place:
    H = nb.triangulated_maximally_filtered_graph(G)
    backbone = nb.boolean_filter(H, "tmfg_keep")

The noise bound assumes independent observations and more observations than
variables. Autocorrelated series produce spurious structure; the function's
Notes measure how much. If you do not expect a factor common to all variables,
pass ``remove_global_mode=False``; otherwise the largest group is removed in its
place. Under a very strong global mode, weak groups can disappear, so compare
with the same sparsifier on the raw matrix.

.. _workflow-partial-correlations:

Partial correlations
--------------------

Two variables can be correlated only because others link them. The edges
around a strong edge in a correlation network are often of this kind.
:func:`~nx_backbone.partial_correlation_filter` replaces each correlation by
what is left of it with all other variables held fixed. It returns a dense
graph whose weights are partial correlations, positive or negative. They are
not significance scores, so continue with a sparsifier as above::

    G = nb.partial_correlation_filter(C, n_observations=X.shape[1])

The number of observations sets a ridge penalty, which keeps the result stable
when observations are few; pass ``ridge=`` to choose it yourself. Pass the full
matrix, not a graph or a thresholded matrix: a missing correlation is unknown,
not zero. With fewer than about three observations per variable, expect little
or no gain over the plain correlations, and compare the two.

.. _workflow-layers:

Several networks of the same nodes
----------------------------------

You may have one network per year, place or kind of tie, and want one backbone
from all of them. **If the weights are in the same unit, add the networks and
test once.** This finds more than testing each network and combining the
p-values, because an edge that is slightly too heavy in every layer is clearly
too heavy in the sum::

    # layers: a dict of graphs, one per layer, for example {2023: G1, 2024: G2}
    total = nb.flatten_temporal(layers)      # adds the weights of each pair
    scored = nb.marginal_likelihood_filter(total)

For the parallel edges of a multigraph, use
``nb.multigraph_to_weighted(MG, aggregate="sum")``. Convert the weights to one
unit first (hours and minutes, for example): in a raw sum, the layer with the
largest numbers dominates.

If there is no common unit (calls and euros), score each layer with the method
and the ``unit=`` that suit it, and combine the p-values of each pair with
SciPy's :func:`~scipy.stats.combine_pvalues`::

    from scipy.stats import combine_pvalues

    scored = [nb.disparity_filter(G) for G in layers.values()]
    score = "disparity_pvalue"               # may differ from layer to layer

    combined = nx.compose_all(scored)        # every pair with an edge in some layer
    for u, v, data in combined.edges(data=True):
        # A pair without an edge in a layer is no evidence there: p = 1.
        ps = [H.edges[u, v][score] if H.has_edge(u, v) else 1.0 for H in scored]
        data["combined_pvalue"] = combine_pvalues(ps, method="fisher").pvalue

    n = combined.number_of_nodes()
    pairs = n * (n - 1) // (1 if combined.is_directed() else 2)
    backbone = nb.threshold_filter(
        combined, "combined_pvalue", 0.05, mtc="bh", n_tests=pairs
    )

The table shows simulated networks of 100 nodes with four layers and 50 pairs
that are five times as heavy as expected in every layer. The filter is
:func:`~nx_backbone.marginal_likelihood_filter`, with the Benjamini-Hochberg
correction over all pairs at 10%. Each cell gives the percentage of the planted
pairs found, and in parentheses the percentage of the kept edges that are false
(means of 20 simulations):

.. list-table::
   :header-rows: 1
   :widths: 40 15 15 15 15

   * - Layers
     - Add, test once
     - Fisher
     - Tippett
     - First layer only
   * - Same unit
     - 41 (3)
     - 29 (1)
     - 8 (3)
     - 3 (3)
   * - Units of 1, 10, 100 and 1000, not converted
     - 80 (**97**)
     - 29 (1)
     - 8 (3)
     - 3 (3)
   * - Other nodes active in each layer
     - 37 (12)
     - 20 (0)
     - 15 (2)
     - 5 (4)
   * - Each pair heavy (15 times) in one layer only
     - 34 (4)
     - 34 (0)
     - 53 (3)
     - 12 (3)
   * - Layers that share 70% of their events
     - 55 (**90**)
     - 35 (**72**)
     - 3 (0)
     - 4 (4)

- **Fisher's method** rewards evidence spread over layers. Use
  ``method="tippett"``, which looks only at the smallest p-value, to find pairs
  that stand out in a single layer. Heard and Rubin-Delanchy (`2018
  <https://doi.org/10.1093/biomet/asx076>`__) show which method is best for
  which kind of evidence.
- **Do not use** ``method="stouffer"`` **when pairs are absent from some
  layers**: one p-value of 1 makes the combined p-value 1, however strong the
  other layers are.
- **The layers must be independent observations.** If they record the same
  events (a call log and the billing data made from it), neither adding nor
  Fisher's method is valid, as the last row shows: use one of the layers.
- P-values of counts are discrete, and combining them is stricter than the level
  you choose. That is part of the reason why it finds less than adding does.

To ask instead which edges are in the backbone of *every* layer, use
:func:`~nx_backbone.consensus_backbone`; for layers in time order, see
:doc:`temporal`.
