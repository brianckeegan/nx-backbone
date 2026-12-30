Your Data
=========

Before you can extract a backbone, your data have to become a network. Most methods in this
package take a NetworkX graph in which every edge has a positive number called ``"weight"``.
This page shows how to get there from the forms that data usually come in: a table, a matrix,
a log of events, correlations, or several networks of the same nodes.

Two kinds of data have pages of their own. If you have two kinds of nodes, such as people and
the events they went to, see :doc:`../tutorials/bipartite_backbone`. If you know when each
edge was seen, see :doc:`temporal`. If several nodes stand for one thing, such as two spellings of a
name or two airports of a city, merge them first with :func:`~nx_backbone.coarsen_graph`
(:doc:`coarsening`).

What a weight must be
---------------------

A weight says how strong an edge is. The methods rely on three things, and a mistake in any
of them gives you a backbone that looks fine and is wrong.

- **Higher means stronger.** Trips, calls and hours together work as they are. Distances and
  costs do not, because there a *low* number means a close pair. Turn them into strengths
  first, for example with :func:`~nx_backbone.transform_weights`.
- **Weights are positive.** If two people never met, leave their edge out. An edge with a
  weight of 0 is still an edge, so the two would count as neighbors. Most methods also refuse
  negative weights.
- **Some tests need counts.** The number of trips, messages or shared papers is a count: you
  could list the events one by one. A price or a similarity is not. :doc:`choosing_method` says
  which tests are made for counts only, and :doc:`weight_transforms` explains why it matters
  whether you count minutes or hours.

A table of edges
----------------

This is the most common case: a file with a row for each pair of nodes and a column for the
weight. :func:`~nx_backbone.to_graph` reads it from a pandas ``DataFrame``. Tell it which
columns hold what::

    import networkx as nx
    import nx_backbone as nb
    import pandas as pd

    edges = pd.DataFrame(
        {"from": ["a", "a", "b", "c"], "to": ["b", "c", "c", "d"],
         "trips": [12, 1, 7, 3]}
    )                                    # or pd.read_csv("trips.csv")
    G = nb.to_graph(edges, source="from", target="to", weight="trips")

The edges keep the name of your column, here ``"trips"``, so tell each method to read that one::

    scored = nb.disparity_filter(G, weight="trips")
    backbone = nb.threshold_filter(scored, "disparity_pvalue", 0.3)
    nx.to_pandas_edgelist(backbone, source="from", target="to")

The last line turns the backbone into a table again, with a column for the weight and one for
each score, which you can save as a file. (The cutoff of 0.3 is only there because this example
has four edges. With real data, start at 0.05.) If the order matters, as in flights *from* one
city *to* another, pass ``directed=True`` to :func:`~nx_backbone.to_graph`.

**Each pair may appear only once.** Raw data often have a row per event instead: one row for
each trip. Then you have to count the rows of each pair first. In an undirected network there
is a trap here, because "a to b" and "b to a" are the same pair but look like two. Put the two
names of each row in alphabetical order before you count::

    log = pd.DataFrame({"from": ["a", "b", "a"], "to": ["b", "a", "c"]})
    log["trips"] = 1
    log[["from", "to"]] = [sorted(pair) for pair in log[["from", "to"]].values]
    counts = log.groupby(["from", "to"], as_index=False).sum()  # a-b: 2, a-c: 1

.. page-figure:: your_data/log-to-graph

If you do not use pandas, a Python list works too. Write each edge as a tuple of its two ends
and the weight::

    G = nb.to_graph([("a", "b", 2), ("a", "c", 1)])

An adjacency matrix
-------------------

In an adjacency matrix, the number in row *i* and column *j* is the weight of the edge between
nodes *i* and *j*. :func:`~nx_backbone.to_graph` reads one from a NumPy array or a SciPy sparse
matrix. A matrix has no names in it, so pass them as ``nodelist``, in the order of the rows::

    import numpy as np

    matrix = np.array([[0, 2, 1],
                       [2, 0, 0],
                       [1, 0, 0]])
    A = nb.to_graph(matrix, nodelist=["a", "b", "c"])  # a-b: 2, a-c: 1

An undirected graph needs a symmetric matrix, as here: the weight from a to b is also the
weight from b to a. You can also pass plain Python data, but then write the matrix as a list of
lists. A list of tuples is read as a list of edges.

In one call
-----------

Once you know which method and cutoff you want, you do not have to write out every step.
:func:`~nx_backbone.backbone_from_weighted` takes the table or the matrix, scores the edges and
filters them. :func:`~nx_backbone.backbone_from_unweighted` does the same for networks without
weights::

    backbone = nb.backbone_from_weighted(
        edges, source="from", target="to", weight="trips", alpha=0.3
    )

:func:`~nx_backbone.backbone` goes one step further and accepts every kind of data. Without a
``method``, it has to guess what you gave it. It reads a list of tuples, or a ``DataFrame`` with
the ``source`` and ``target`` columns, as a table of edges. It reads any other matrix as a
bipartite incidence matrix, in which the rows are people and the columns are events, for
example. If yours is an adjacency matrix, name a weighted or unweighted method.

Single methods such as :func:`~nx_backbone.disparity_filter` take graphs only, as the functions
of NetworkX do. Convert your data once, and use the graph with as many methods as you like.
Only the correlation filters below and the bipartite functions (:doc:`../api/bipartite`) take a
matrix directly.

Repeated edges in a multigraph
------------------------------

In a NetworkX ``MultiGraph``, two nodes can have several edges, for example one for each email
between them. The methods need one edge with one weight.
:func:`~nx_backbone.multigraph_to_weighted` combines them, and you choose how: it counts the
edges of each pair, adds up their weights (``aggregate="sum"``), or counts how many different
kinds of edges there are (``edge_type_attr=``), so that a pair who email, call and meet gets a
weight of 3::

    weighted = nb.multigraph_to_weighted(MG, edge_type_attr="edge_type")

.. _workflow-correlations:

A correlation matrix
--------------------

.. seealso:: :ref:`tutorial-correlation-networks`, a narrative tutorial that tests each step on series with a known answer.

If you compute the correlation between every two stocks, brain regions or survey questions, you
get a network in which every pair is linked. Many of these correlations are small and come from
noise: with few observations, two series that have nothing to do with each other still
correlate a little.

:func:`~nx_backbone.correlation_filter` (MacMahon & Garlaschelli, 2015) takes this noise out. It
uses a result from random-matrix theory, which predicts how large the correlations of pure noise
get for your number of observations. By default it also removes the *global mode*, the part of
the movement that all variables share, such as the whole stock market going up on the same day.

How the method decides, on a small example:

.. method-steps:: correlations

The result still has an edge for almost every pair, with a weight that can be positive or
negative. These weights are not p-values, so do not cut them at 0.05. Continue with a method that
keeps the strongest edges::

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

Three things to know before you rely on it:

- The prediction of the noise assumes that the observations are independent, and that you have
  more observations than variables. In a time series, today's value often resembles
  yesterday's. Such series look correlated when they are not, and the Notes of the function
  measure how much.
- Removing the global mode makes sense only if something moves all variables. If nothing does,
  pass ``remove_global_mode=False``. Otherwise the function removes the largest group in its
  place.
- If the common movement is very strong, it can hide weak groups. Run the same steps on the raw
  matrix as well and compare.


.. _workflow-partial-correlations:

Partial correlations
--------------------

Ice cream sales and swimming accidents are correlated because both go up on hot days, not
because one leads to the other. In a correlation network, many edges are of this kind: A and C
are linked only because each of them is linked to B.

A partial correlation is what is left of a correlation when all other variables are held fixed.
:func:`~nx_backbone.partial_correlation_filter` computes it for every pair. As above, the result
is a dense graph with positive and negative weights that are not p-values, so continue by
keeping the strongest edges::

    G = nb.partial_correlation_filter(C, n_observations=X.shape[1])

Pass the full matrix, not a graph or a matrix from which you already dropped small values. The
method needs every correlation, and a missing one is unknown, not zero.

Partial correlations need more data than plain ones. The method adds a penalty (a *ridge*
penalty) that keeps the result stable when there are few observations, and sets its size from
``n_observations``; pass ``ridge=`` to choose it yourself. With fewer than about three
observations per variable, expect little or no gain, and compare with the plain correlations.


.. _workflow-layers:

Several networks of the same nodes
----------------------------------

You may have one network per year, per place, or per kind of relation, and want a single
backbone from all of them. These networks are called *layers*.

**If the weights are in the same unit, add the layers and test once.** Suppose two people talk
slightly more than expected in each of four years. No single year is convincing, but the sum of
all four can be. Adding the layers therefore finds more than testing each one::

    # layers: a dict of graphs, one per layer, for example {2023: G1, 2024: G2}
    total = nb.flatten_temporal(layers)      # adds the weights of each pair
    scored = nb.marginal_likelihood_filter(total)

Convert the weights to one unit first. If one layer counts hours and another minutes, the
minutes are sixty times as large and decide the sum. (For the parallel edges of a multigraph,
use ``nb.multigraph_to_weighted(MG, aggregate="sum")``.)

**If there is no common unit, combine the p-values.** You cannot add calls and euros. Score each
layer with the method and the ``unit=`` that suit it, which gives each pair one p-value per
layer. SciPy's :func:`~scipy.stats.combine_pvalues` then turns them into one::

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

How well does this work? The table comes from simulated networks, in which the right answer is
known. Each has 100 nodes, four layers, and 50 pairs that were made five times as heavy as
expected in every layer. The filter is :func:`~nx_backbone.marginal_likelihood_filter`, with the
Benjamini-Hochberg correction over all pairs at 10%. In each cell, the first number is the
percentage of the 50 pairs that were found. The number in parentheses is the percentage of the
kept edges that are false. Both are means of 20 simulations:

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

Read the first row across: adding the layers finds 41% of the pairs, Fisher's method 29%, and a
single layer 3%. The second and the last row show what goes wrong when the advice is ignored,
because there most of the kept edges are false. Four conclusions:

- **Fisher's method** suits evidence that is spread over the layers. If you look for pairs that
  stand out in a single layer, use ``method="tippett"``, which looks only at the smallest
  p-value. Heard and Rubin-Delanchy (`2018 <https://doi.org/10.1093/biomet/asx076>`__) show
  which method is best for which kind of evidence.
- **Do not use** ``method="stouffer"`` **when pairs are absent from some layers.** One p-value of
  1 makes the combined p-value 1, however strong the other layers are.
- **The layers must be independent observations.** A call log and the bill made from it record
  the same calls. Counting them twice makes the evidence look twice as strong, so neither
  adding nor Fisher's method is valid. Use one of the layers.
- P-values of counts can take only certain values, and combining them is stricter than the
  level you choose. That is part of the reason why it finds less than adding does.

To ask instead which edges are in the backbone of *every* layer, use
:func:`~nx_backbone.consensus_backbone`; for layers in time order, see
:doc:`temporal`.
