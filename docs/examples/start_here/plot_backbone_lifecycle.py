"""
The lifecycle of a backbone
===========================

Extracting a backbone takes two lines of code. The work is in the decisions around them:
what your data are, what you want to show, and whether you can trust the result. This page
goes through all of them once, with one network, in seven short steps.

Two flow charts show the way. The first leads from your data to a method, and the last from
scores to a report. Dashed boxes are steps back. Going back is normal, and one of
them is taken here on purpose.

It takes about five minutes. The next tutorial, :ref:`from a hairball to a backbone
<hb-problem>`, explains the reasons behind each step.

.. _lifecycle-choose:

From your data to a method
--------------------------

.. flow-chart:: choose

The chart is a starting point: it names one method for each case.
:doc:`/user_guide/choosing_method` has the others, and says when they are better. The
methods for groups of any size return the groups to keep, so they skip the last chart.

If your data have two kinds of nodes, such as people and events, go on here:

.. flow-chart:: two-mode

.. _lifecycle-check:

From scores to a report
-----------------------

.. flow-chart:: check
"""

# sphinx_gallery_thumbnail_path = "_static/example_figures/lifecycle/thumbnail.png"

# %%
# Data
# ----
#
# .. flow-stage:: Data
#
# **Question 1: do you want fewer edges, or fewer nodes?** This page keeps the
# characters and drops edges. To merge characters into groups instead, such as the
# people around the bishop, see :doc:`/user_guide/coarsening`.
#
# **Question 2: what is in your data?** In *Les Misérables*, two characters have an
# edge if they appear in the same chapter. The weight counts the chapters, so a pair
# that shares ten chapters has a weight of 10. These are edges with weights, so go on
# to question 3. To make a graph from your own table, see
# :doc:`/user_guide/your_data`.

import networkx as nx

import nx_backbone as nb

# sphinx_gallery_start_ignore
# isort: split
import matplotlib.pyplot as plt
from _figures import style
from _figures.tutorial import TutorialFigures

figures = TutorialFigures("lifecycle")
# sphinx_gallery_end_ignore

G = nx.les_miserables_graph()
print(G)

# %%

# sphinx_gallery_start_ignore
POS = style.layout(G, "les_miserables")
# Name -> where its label goes, in points from the node.
NAMED = {
    "Valjean": (-50, -14),
    "Javert": (7, -13),
    "Fantine": (-46, 5),
    "Myriel": (-14, 11),
}


def draw(kept, mode, added=()):
    fig, ax = plt.subplots(figsize=(6, 4.6))
    style.draw_backbone(ax, G, kept, POS, mode=mode, legend=kept is not G)
    p = style.palette(mode)
    for u, v in added:
        ax.plot(*zip(POS[u], POS[v], strict=True), color=p.negative, lw=2.2, ls="--")
    for name, offset in NAMED.items():
        ax.annotate(
            name,
            POS[name],
            xytext=offset,
            textcoords="offset points",
            fontsize=8.5,
            color=p.ink,
            zorder=10,
            bbox={"facecolor": p.surface, "edgecolor": "none", "alpha": 0.75, "pad": 1},
        )
    return fig


figures.show(
    lambda mode: draw(G, mode),
    "network",
    alt=f"Network drawing of all {G.size()} edges between {len(G)} characters. The middle is a tangle.",
    caption=f"The whole network: {len(G)} characters and {G.size()} edges.",
    fmt="png",
)
# sphinx_gallery_end_ignore

# %%
# Question
# --------
#
# .. flow-stage:: Question
#
# **Question 3: what should the backbone show?** Many answers are possible, and each
# leads to another method. Say you want the edges that are heavier than chance.
#
# **Question 4: do the weights count independent events?** Ten rolls of a die are
# independent, because no roll knows about the others. Chapters are not. Characters
# who meet in one chapter often meet in the next, because the scene goes on. The
# answer is *no, or not sure*, which leads to the disparity filter.

# %%
# Score
# -----
#
# .. flow-stage:: Score
#
# The method gives every edge a score and removes nothing. The edge between Valjean and
# Cosette has a very small p-value: their 31 chapters are a large share of all her
# appearances.

H = nb.disparity_filter(G)
print(H.edges["Valjean", "Cosette"])

# %%
# Filter
# ------
#
# .. flow-stage:: Filter
#
# **Question 5: what did the method add?** A p-value, so use
# :func:`~nx_backbone.threshold_filter`. Each of the 254 edges is a test, and with so
# many tests some pass by chance. ``mtc="bh"`` corrects for that.

backbone = nb.threshold_filter(H, "disparity_pvalue", 0.05, mtc="bh")
print(backbone.number_of_edges(), "edges")

# %%
# Look
# ----
#
# .. flow-stage:: Look
#
# **Question 6: how much is left?** Nothing. This is a result, not an error: after the
# correction, no edge stands out enough to be called significant. It is tempting to
# raise the level until something passes. Do not do this, because the level would then
# no longer mean anything. Follow the dashed arrow **back to question 3** and choose
# another goal: a picture that people can read. It makes no claim about significance.
#
# The chart now leads to :func:`~nx_backbone.spanner_backbone`, which adds a flag, and from
# there to :func:`~nx_backbone.boolean_filter`:

backbone = nb.boolean_filter(nb.spanner_backbone(G), "spanner_keep")
print(backbone.number_of_edges(), "edges, connected:", nx.is_connected(backbone))

# %%
# A third of the edges is left, and no character is cut off. That is a useful part, so go on
# to question 7.
#
# Check
# -----
#
# .. flow-stage:: Check
#
# **Question 7: must certain edges be in it?** The story turns on Javert, who arrests
# Fantine. If your text is about the two, look for their edge:

required = [("Javert", "Fantine")]
dropped = [e for e in required if G.has_edge(*e) and not backbone.has_edge(*e)]
print("dropped:", dropped)

complete = nx.compose(G.edge_subgraph(dropped), backbone)
print(complete.number_of_edges(), "edges")

# %%
# The method dropped it, because both have stronger edges to Valjean, and the way through
# him is short enough. :ref:`workflow-required-edges` has more on this step.

# sphinx_gallery_start_ignore
figures.show(
    lambda mode: draw(backbone, mode, dropped),
    "backbone",
    alt=(
        f"The same drawing with {backbone.size()} of {G.size()} edges in the backbone and "
        "one added edge, dashed, between Javert and Fantine. Valjean is the center of a "
        "star, and smaller stars hang on it."
    ),
    caption=(
        f"The backbone: {backbone.size()} of {G.size()} edges, and the edge that was "
        "added (dashed)."
    ),
    fmt="png",
    thumbnail=True,
)
# sphinx_gallery_end_ignore

# %%
# **Question 8: can you rely on it?** Compare the backbone with another one of the same
# size, here the heaviest edges:

heaviest = nb.fraction_filter(G, "weight", backbone.size() / G.size(), ascending=False)
table = nb.compare_backbones(G, {"spanner": backbone, "heaviest": heaviest})
for name, row in table.items():
    print(f"{name:<9}", {measure: round(value, 2) for measure, value in row.items()})

# %%
# The heaviest edges have more of the weight, but leave half of the characters without any
# edge. For a picture of the whole cast, the spanner is the better choice.
#
# The weights are counts, so you can also draw them again at random and see which edges come
# back:

H = nb.bootstrap_support(G, "spanner_backbone", seed=1)
support = [H.edges[e]["bootstrap_support"] for e in backbone.edges]
print(sum(s >= 0.9 for s in support), "of", len(support), "edges in 90% of the draws")

# %%
# Very few do. Many characters meet others in a single chapter, and which of these equal
# edges stays is arbitrary. So the picture shows how the cast hangs together, but **the
# presence of one edge in it is not a finding**.
#
# Report
# ------
#
# .. flow-stage:: Report
#
# :func:`~nx_backbone.describe_backbone` writes the methods paragraph with the references:

print(nb.describe_backbone("spanner_backbone", original=G, backbone=backbone))

# %%
# Add what only you know: that you tried the disparity filter first and nothing passed, that
# you added one edge and why, and that single edges depend on chance.
#
# Other ways through the chart
# ----------------------------
#
# Only the first steps differ:
#
# - **Two kinds of nodes**, such as people and events:
#   :doc:`/auto_examples/bipartite/plot_bipartite_projections`
# - **Groups of any size**: :doc:`/auto_examples/hypergraphs/plot_hypergraph_backbones`
# - **Correlations**: :doc:`/auto_examples/correlation/plot_correlation_networks`
# - **Edges without weights**: :doc:`/tutorials/unweighted_sparsification`
# - **Edges heavier than chance, in a network where some pass**:
#   :doc:`/auto_examples/statistical_nulls/plot_statistical_nulls`
