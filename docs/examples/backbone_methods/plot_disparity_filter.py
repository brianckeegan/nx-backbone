"""
Extract and draw a disparity backbone
=====================================

You have a weighted network that is too dense to read, and you want to see
which edges stand out for their nodes. This example scores the edges of a small
network with the disparity filter, keeps the ones below a cutoff and draws them
over the rest. To use it on your own network, replace ``G``.

The disparity filter (Serrano et al., 2009) asks of each edge: does it take a
larger share of a node's **strength**, the sum of the weights of the node's
edges, than chance would give it? "Chance" here is a random split of the
strength over the node's edges. The answer is a **p-value**, the probability of
a share at least this large under that random split. An edge has two ends and so
two p-values, and the filter reports the smaller one.
"""

import matplotlib.pyplot as plt
import networkx as nx

import nx_backbone as nb

# %%
# Score, then filter
# ------------------
#
# The network joins characters of *Les Misérables* who appear in the same
# chapters; a weight counts how often they do. :func:`~nx_backbone.disparity_filter`
# returns a copy of the graph with a ``disparity_pvalue`` on every edge, and
# :func:`~nx_backbone.threshold_filter` keeps the edges below 0.05.

G = nx.les_miserables_graph()
scored = nb.disparity_filter(G)
SCORE = "disparity_pvalue"
backbone = nb.threshold_filter(scored, SCORE, 0.05, include_all_nodes=False)
corrected = nb.threshold_filter(scored, SCORE, 0.05, mtc="bh")

n = G.number_of_edges()
print(f"Edges in the network:                 {n}")
print(f"Edges with p < 0.05:                  {backbone.number_of_edges()}")
print(f"... after correcting for {n} tests:   {corrected.number_of_edges()}")

strength = G.degree(weight="weight")
print("\np-value  weight  edge (share of each node's strength)")
for u, v, d in sorted(backbone.edges(data=True), key=lambda e: e[2][SCORE]):
    p, w = d[SCORE], d["weight"]
    share_u, share_v = w / strength[u], w / strength[v]
    print(f"{p:.4f}   {w:5}   {u} ({share_u:.0%}) - {v} ({share_v:.0%})")

# sphinx_gallery_start_ignore
# The numbers quoted in the text below.
assert G.number_of_edges() == 254
assert backbone.number_of_edges() == 9
assert corrected.number_of_edges() == 0
assert G["Enjolras"]["Courfeyrac"]["weight"] == 17
assert G["Valjean"]["Javert"]["weight"] == 17
assert not backbone.has_edge("Enjolras", "Courfeyrac")
assert backbone["Marius"]["Eponine"]["weight"] == 5
assert round(100 * 5 / strength["Eponine"]) == 26
assert round(0.05 * G.number_of_edges()) == 13
# sphinx_gallery_end_ignore

# %%
# The 9 edges are the backbone. The last count repeats the filter with
# ``mtc="bh"``, the Benjamini-Hochberg correction for running many tests at once,
# and keeps nothing. `What this backbone tells you`_ comes back to that.
#
# Draw the backbone over the network
# ----------------------------------
#
# :func:`~nx_backbone.compare_graphs` draws all edges as thin gray lines and the
# backbone in blue on top of them. Compute the positions once and use them for the
# names too.

pos = nx.spring_layout(G, weight=None, k=0.5, iterations=200, seed=32)
_, ax = plt.subplots(figsize=(8, 6))
nb.compare_graphs(
    G,
    backbone,
    pos=pos,
    ax=ax,
    node_size=40,
    kept_node_color="tab:blue",
    removed_node_color="lightgray",
    kept_edge_color="tab:blue",
    kept_edge_width=1.8,
    title="Les Misérables: the edges with a disparity p-value below 0.05, in blue",
)
style = {"horizontalalignment": "left", "verticalalignment": "bottom"}
labels = nx.draw_networkx_labels(backbone, pos, ax=ax, font_size=9, **style)

# %%
# What this backbone tells you
# ----------------------------
#
# **It is not a list of the heaviest edges.** Marius - Eponine has a weight of only
# 5 and passes, because those 5 are 26% of Eponine's strength. Enjolras -
# Courfeyrac has a weight of 17, as much as Valjean - Javert, and does not pass: 17
# is about a fifth of the strength of each of the two, but over a third of Javert's.
#
# **It describes the network; it is not a set of significant edges.** Only 9 of 254
# edges have a p-value below 0.05. With one test per edge, about 13 (5% of 254) would
# do so by chance alone, and after the correction for many tests 0 are left. So you
# can say that these edges take the largest shares of their nodes' strength, compared
# with a random split. You cannot say that any of them is more than chance.
#
# Where next
# ----------
#
# - :doc:`/auto_examples/start_here/plot_hairball_to_backbone` works through the
#   choice of the cutoff, the corrections and the checks, on this network and on a
#   larger one where edges do pass the correction.
# - :ref:`reading-pvalues` says what the p-value of an edge does and does not mean.
# - :func:`~nx_backbone.disparity_filter` has the formula and the options, such as
#   directed graphs.
#
# Reference
# ---------
#
# Serrano, M. A., Boguñá, M., & Vespignani, A. (2009). Extracting the multiscale
# backbone of complex weighted networks. *Proceedings of the National Academy of
# Sciences*, 106(16), 6483-6488. https://doi.org/10.1073/pnas.0808904106
