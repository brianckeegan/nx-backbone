"""
Comparing backbone methods side by side
=======================================

A backbone method is easier to understand once you have seen what it leaves.  This page draws the
backbones of *Les Misérables* (77 characters, joined by the chapters they share) as small panels,
grouped by the question that the methods answer.  A character sits at the same place in every
panel, so all differences are differences in the edges kept.  When you compare two panels, look at
the characters at the margin first: some methods keep an edge for each of them, and others leave
them with none.

Use it to see what a kind of method does. To choose a method, start from your
question: :doc:`/user_guide/choosing_method`.
"""

# sphinx_gallery_thumbnail_path = "_static/example_figures/graph_comparison/thumbnail.png"

import warnings

import networkx as nx

import nx_backbone as nb

# sphinx_gallery_start_ignore
# isort: split
import matplotlib.pyplot as plt
from _figures import style
from _figures.tutorial import TutorialFigures

figures = TutorialFigures("graph_comparison")
# sphinx_gallery_end_ignore

G = nx.les_miserables_graph()


def significant(scored, pvalue):
    """Keep the edges with p < 0.05, without a correction."""
    return nb.threshold_filter(scored, pvalue, 0.05)


def flagged(scored, flag):
    """Keep the edges that the method itself marks."""
    return nb.boolean_filter(scored, flag)


def top(scored, score):
    """Keep the 30% of the edges with the highest scores."""
    return nb.fraction_filter(scored, score, 0.3, ascending=False)


# sphinx_gallery_start_ignore
pos = style.layout(G, "les_miserables")


def show_panels(family, backbones, thumbnail=False):
    """Draw one panel per backbone, three to a row."""
    counts = {n: style.backbone_counts(G, bb) for n, bb in backbones.items()}

    def draw(mode):
        p = style.palette(mode)
        nrows = -(-len(backbones) // 3)
        fig, axes = plt.subplots(
            nrows, 3, figsize=(6.4, 1.8 * nrows + 0.6), layout="constrained"
        )
        for ax in axes.flat[len(backbones) :]:
            ax.set_axis_off()
        for ax, (name, backbone) in zip(axes.flat, backbones.items()):
            style.draw_backbone(
                ax,
                G,
                backbone,
                pos,
                mode=mode,
                legend=False,
                node_size=9,
                kept_width=1.1,
                removed_width=0.4,
            )
            c = counts[name]
            ax.set_title(
                f"{name}\n{c.edges_kept} edges, {c.nodes_kept} nodes",
                fontsize=10,
                fontweight="normal",
                color=p.ink,
            )
        fig.legend(
            handles=style.legend_handles(mode),
            loc="outside lower center",
            ncols=4,
            handlelength=1.4,
            columnspacing=1.2,
            fontsize=9.5,
        )
        return fig

    listed = "; ".join(
        f"{n} {c.edges_kept} edges, {c.nodes_kept} nodes" for n, c in counts.items()
    )
    return figures.show(
        draw,
        family,
        alt=(
            f"{len(backbones)} drawings of the same network, one per method, with the "
            f"kept edges in blue over the others in faint gray. {listed}."
        ),
        caption=(
            f"Kept edges are blue, out of {G.number_of_edges()} edges and "
            f"{G.number_of_nodes()} nodes."
        ),
        fmt="png",
        thumbnail=thumbnail,
    )


# sphinx_gallery_end_ignore

# %%
# Which edges are heavier than chance?
# ------------------------------------
#
# All these methods compare the weights with a model of chance, and most are cut at
# the same p < 0.05. They still keep very different numbers of edges, because "chance"
# means something else to each of them. The methods in the top row take one node at a
# time and ask how its weight would be divided at random. Those in the second row use
# the strengths of both ends; the ECM and GloSS also use the degrees. Those in the
# last row choose without a cutoff, or use paths.
#
# The cutoff is for the comparison only. In a sparse network like this one, the
# marginal likelihood and ECM filters keep many edges by chance at a plain 0.05:
# see :ref:`sparse-networks` for the correction to use.

tests = {
    "disparity": significant(nb.disparity_filter(G), "disparity_pvalue"),
    "lans": significant(nb.lans_filter(G), "lans_pvalue"),
    "polya": significant(nb.polya_filter(G), "polya_pvalue"),
    "marginal_likelihood": significant(nb.marginal_likelihood_filter(G), "ml_pvalue"),
    "ecm": significant(nb.ecm_filter(G), "ecm_pvalue"),
    "gloss": significant(nb.gloss_filter(G), "gloss_pvalue"),
    "multiple_linkage": flagged(nb.multiple_linkage_analysis(G), "mla_keep"),
    "mdl": flagged(nb.mdl_backbone(G), "mdl_keep"),
    "glab": significant(nb.glab_filter(G), "glab_pvalue"),
}

# sphinx_gallery_start_ignore
show_panels("tests", tests, thumbnail=True)
# sphinx_gallery_end_ignore

# %%
# The noise-corrected and hypergeometric filters are missing because their
# panels would look almost like the one of the marginal likelihood filter:

likelihood = {frozenset(e) for e in tests["marginal_likelihood"].edges}
for name, scored, pvalue in [
    ("noise-corrected", nb.noise_corrected_filter(G), "nc_pvalue"),
    ("hypergeometric", nb.hypergeometric_filter(G), "hypergeometric_pvalue"),
]:
    kept = {frozenset(e) for e in significant(scored, pvalue).edges}
    print(f"{name}: {len(kept)} edges, {len(kept & likelihood)} of them the same")

# %%
# What keeps the network in one piece?
# ------------------------------------
#
# These methods keep paths, not heavy edges. A weak edge stays if it is the only way
# to reach somebody, so all of them keep all 77 characters. They differ in what they
# protect. The metric backbone keeps every distance, and needs the most edges for it.
# A spanner lets distances double, and a spanning tree keeps only the connections.
# Edge collapse also keeps the holes, of which this network has few. (Orthogonal
# spanning trees give the same tree here.)

connected = {
    "metric": flagged(nb.metric_backbone(G), "metric_keep"),
    "spanner": flagged(nb.spanner_backbone(G, stretch=2), "spanner_keep"),
    "maximum_spanning_tree": flagged(nb.maximum_spanning_tree_backbone(G), "mst_keep"),
    "ultrametric": flagged(nb.ultrametric_backbone(G), "ultrametric_keep"),
    "adaptive_flow": flagged(nb.adaptive_flow_backbone(G), "adaptive_flow_keep"),
    "edge_collapse": flagged(nb.edge_collapse_backbone(G), "edge_collapse_keep"),
}

# sphinx_gallery_start_ignore
assert all(nx.is_connected(bb) for bb in connected.values())
assert all(bb.number_of_nodes() == len(G) for bb in connected.values())
_trees = nb.boolean_filter(nb.orthogonal_mst_backbone(G), "omst_keep")
assert {frozenset(e) for e in _trees.edges} == {
    frozenset(e) for e in connected["maximum_spanning_tree"].edges
}
assert max(connected, key=lambda n: connected[n].number_of_edges()) == "metric"
show_panels("connected", connected)
# sphinx_gallery_end_ignore

# %%
# Which are the strongest edges?
# ------------------------------
#
# The methods in the top row apply one rule to the whole network: one cutoff for
# every edge, an h-index, and the s-core, the characters who stay strongly
# connected to each other. The outskirts disappear. Those in the second row compare
# the edges at each node, so weakly connected characters keep edges too. Those in
# the last row rescale the weights so that all characters have the same total, keep
# the characters that contribute most to the division into communities, or add strong
# edges as long as the network can be drawn without crossings.

with warnings.catch_warnings():
    # The doubly stochastic scaling does not converge on this network.
    warnings.simplefilter("ignore")
    rescaled = nb.doubly_stochastic_filter(G)

strongest = {
    "global_threshold": flagged(
        nb.global_threshold_filter(G, threshold=3), "global_threshold_keep"
    ),
    "h_backbone": flagged(nb.h_backbone(G), "h_backbone_keep"),
    "s_core": flagged(nb.s_core_backbone(G, s=20), "s_core_keep"),
    "strongest_n_ties": flagged(nb.strongest_n_ties(G, n=2), "strongest_n_ties_keep"),
    "primary_linkage": flagged(nb.primary_linkage_analysis(G), "primary_linkage_keep"),
    "local_scaling": flagged(nb.local_scaling_backbone(G, k=5), "local_scale_keep"),
    "doubly_stochastic": nb.threshold_filter(rescaled, "ds_weight", 0.1, mode="above"),
    "modularity": flagged(nb.modularity_backbone(G, seed=42), "modularity_keep"),
    "tmfg (planar)": flagged(nb.triangulated_maximally_filtered_graph(G), "tmfg_keep"),
}

# sphinx_gallery_start_ignore
show_panels("strongest", strongest)
# sphinx_gallery_end_ignore

# %%
# Which edges are inside groups?
# ------------------------------
#
# These methods ignore the weights and use the edges around an edge. The
# first four are cut at the same share, 30% of the edges. They keep the
# tight groups at the margin of the network and drop the bridges, the
# opposite of the connected backbones above. ``lspar`` keeps a share of every
# node's edges, so every character keeps an edge. ``local_degree`` prefers the
# edges to hubs and ignores groups.

groups = {
    "jaccard": top(nb.jaccard_backbone(G), "jaccard"),
    "resource_allocation": top(nb.resource_allocation_index(G), "resource_allocation"),
    "ricci_curvature": top(nb.ricci_curvature_backbone(G), "ricci_curvature"),
    "link_reliability": top(nb.link_reliability(G, seed=42), "link_reliability"),
    "lspar": flagged(nb.lspar(G, s=0.3), "sparsify_keep"),
    "local_degree": flagged(nb.local_degree(G, s=0.3), "sparsify_keep"),
}

# sphinx_gallery_start_ignore
show_panels("groups", groups)
# sphinx_gallery_end_ignore

# %%
# What is not here
# ----------------
#
# - Methods for directed networks: see
#   :doc:`/auto_examples/directed_signed/plot_directed_signed`.
# - :func:`~nx_backbone.effective_resistance_sparsifier`, which gives its
#   edges new weights, and these would not show in a drawing.
# - :func:`~nx_backbone.covariate_filter`, which needs a second variable, such
#   as distance.
#
# The :doc:`method gallery </tutorials/graph_gallery>` has one figure for every
# method. To draw a comparison of your own, use
# :func:`~nx_backbone.compare_graphs`.
