"""Which idea each method belongs to, and how it differs from the drawn one.

``docs/_figures/pages/method_ideas.py`` draws each idea in three steps.  On the API pages
(``docs/_ext/method_steps.py``) the drawing stands with one method, and every other method
of the idea says in a sentence or two what it does, with a link to the drawing.
``tests/test_method_steps.py`` checks that no method is left out.
"""

from __future__ import annotations

from typing import NamedTuple

__all__ = ["IDEAS", "Idea", "find"]


class Idea(NamedTuple):
    """An idea, the method that the drawing shows, and the related ones."""

    method: str
    others: dict[str, str]


IDEAS: dict[str, Idea] = {
    "share": Idea(
        "disparity_filter",
        {
            "polya_filter": "The random split favors edges that already have weight, so "
            "it takes a larger share to pass. ``a`` sets by how much.",
            "lans_filter": "An edge passes if few other edges of one of its nodes are as "
            "heavy. Only the order of the weights at a node counts.",
            "multiple_linkage_analysis": "By default, each node compares its shares with "
            "ideal cases, in which one, two, three or more edges have equal shares, and "
            "keeps as many edges as the most similar case.",
            "doubly_stochastic_filter": "The weights are rescaled until every node has a "
            "total of 1. Then the largest are added one by one until the network is "
            "connected.",
        },
    ),
    "activity": Idea(
        "marginal_likelihood_filter",
        {
            "noise_corrected_filter": "The score is how far an edge is above what the "
            "activity of its nodes explains. To stay, it must be further above than the "
            "score is uncertain.",
            "ecm_filter": "The random networks keep two things on average for each node: "
            "its total weight and its number of edges.",
            "covariate_filter": "What is expected also depends on facts about the pair, "
            "such as distance or a common language.",
            "hypergeometric_filter": "With ``groups``, what is expected also depends on "
            "the total weight between the groups of the two nodes.",
            "direction_filter": "The total weight between two nodes is taken as given. "
            "The test is how it is split between the two directions.",
            "gloss_filter": "All edges stay where they are, and each draws its weight "
            "from all weights in the network. The totals of its two nodes are taken "
            "into account.",
        },
    ),
    "paths": Idea(
        "metric_backbone",
        {
            "ultrametric_backbone": "A path is as long as its longest edge, not as the "
            "sum. An edge goes if all edges on some other way are shorter.",
            "spanner_backbone": "An edge goes if the edges kept so far already connect "
            "its ends by a path of at most ``stretch`` times its length.",
            "high_salience_skeleton": "The score of an edge is the share of nodes whose "
            "shortest paths to the others use it.",
            "edge_betweenness_filter": "The score of an edge is the share of all "
            "shortest paths that use it. The highest scores stay.",
            "graph_distance_proximity": "The score of two nodes is 1 divided by the "
            "length of the shortest path between them.",
            "glab_filter": "For each node, the test is whether more of its shortest "
            "paths start with this edge than its number of edges explains.",
        },
    ),
    "tree": Idea(
        "maximum_spanning_tree_backbone",
        {
            "orthogonal_mst_backbone": "The tree is taken out, and the next one is found "
            "in what is left. The backbone is as many of these trees as give the best "
            "balance between short paths and little weight.",
            "edge_collapse_backbone": "An edge goes if a third node is connected to both "
            "of its ends and to everyone they have in common. Loops that triangles do "
            "not fill stay.",
        },
    ),
    "strongest": Idea(
        "strongest_n_ties",
        {
            "primary_linkage_analysis": "Each node picks only one edge, its strongest. In "
            "a directed network, it is the strongest that leaves the node.",
            "local_scaling_backbone": "The weight is divided by what is strong at the two "
            "ends, the *k*-th largest weight of each. A score of 1 or more is strong.",
            "global_threshold_filter": "One limit for all nodes: an edge stays if its "
            "weight reaches it. Nodes with only light edges lose them all.",
            "global_sparsification": "The strongest edges of the whole network stay, not "
            "those of each node.",
            "local_degree": "Each node picks the neighbors that have the most edges, "
            "because there are no weights.",
            "h_backbone": "Two kinds of edges stay: the heaviest, and those that many "
            "shortest paths use. The data set both limits.",
        },
    ),
    "neighbors": Idea(
        "jaccard_backbone",
        {
            "neighborhood_overlap": "The score is the number of shared neighbors, "
            "without dividing it by anything.",
            "dice_backbone": "The shared neighbors are divided by the average number of "
            "neighbors of the two ends.",
            "cosine_backbone": "The shared neighbors are divided by the geometric mean "
            "of the numbers of neighbors of the two ends.",
            "hub_promoted_index": "The shared neighbors are divided by the smaller "
            "number of neighbors, so edges to hubs can score high.",
            "hub_depressed_index": "The shared neighbors are divided by the larger "
            "number of neighbors, so edges to hubs score low.",
            "lhn_local_index": "The shared neighbors are divided by the product of the "
            "numbers of neighbors, so edges to hubs score very low.",
            "preferential_attachment_score": "Shared neighbors do not count. The score "
            "is the product of the numbers of neighbors, so edges between hubs score "
            "high.",
            "adamic_adar_index": "Each shared neighbor counts less the more neighbors it "
            "has: 1 divided by the logarithm of their number.",
            "resource_allocation_index": "Each shared neighbor counts less the more "
            "neighbors it has: 1 divided by their number.",
            "local_path_index": "Besides shared neighbors, which are ways of two steps, "
            "ways of three steps count a little (``epsilon``).",
            "ricci_curvature_backbone": "The score is how close the neighbors of one end "
            "are to those of the other. They are close inside a group and far apart "
            "across a bridge.",
            "lspar": "Each node keeps its own edges with the highest scores, so "
            "loosely connected parts keep some too.",
            "sparsify": "You choose the score, whether each node ranks its edges, and "
            "how many stay. With the Jaccard score, this is close to the drawings.",
        },
    ),
    "planar": Idea(
        "planar_maximally_filtered_graph",
        {
            "triangulated_maximally_filtered_graph": "The flat network is built from "
            "triangles: from four nodes on, the node that adds the most weight goes into "
            "one of the triangles.",
        },
    ),
    "flow": Idea(
        "effective_resistance_sparsifier",
        {
            "adaptive_flow_backbone": "Currents run between all pairs of nodes. Edges "
            "that carry much become thicker, and the others thinner until they are gone.",
            "spectral_sparsifier": "Nothing is random. Edges are added one after the other, "
            "each where the result differs most from the whole network, until a set number "
            "of steps (``edges_per_node``) is done.",
            "hodge_decomposition": "Here the flow is in the data. It is split into a part "
            "that follows a ranking of the nodes and a part that goes in circles. No "
            "edge is removed.",
            "hypergraph_resistance_sparsifier": "The same for groups of any size: the "
            "less a group could be replaced by others, the more likely it is drawn.",
        },
    ),
    "cores": Idea(
        "s_core_backbone",
        {
            "node_degree_filter": "A node stays if it has at least ``min_degree`` edges. "
            "They are counted once, and not again after others are gone.",
        },
    ),
    "groups": Idea(
        "modularity_backbone",
        {
            "link_reliability": "The nodes are put into groups in many ways. The score "
            "of an edge is how likely one is between the groups of its two ends.",
        },
    ),
    "description": Idea("mdl_backbone", {}),
    "projection": Idea(
        "sdsm",
        {
            "fdsm": "The random networks keep every number of edges exactly, not only on "
            "average. The p-value is counted in a sample of them.",
            "fixedfill": "The random networks keep only the total number of edges, so "
            "nodes with many edges pass easily.",
            "fixedrow": "The random networks keep the number of edges of the nodes that "
            "are compared, but not of the other kind.",
            "fixedcol": "The random networks keep the number of edges of the other kind "
            "of node, but not of those that are compared.",
            "simple_projection": "Only the first and the last step, without a test. The "
            "weight is the number of nodes that two nodes share.",
            "hyper_projection": "No test. Each shared node counts less the more edges it "
            "has: 1 divided by their number.",
            "probs_projection": "No test. The weight is the probability that a random "
            "walk of two steps from one node ends at the other.",
            "ycn_projection": "No test. The weight is how often a random walk that never "
            "ends goes from one node to the other.",
        },
    ),
    "clustering": Idea("transitivity_filter", {}),
    "hierarchy": Idea("hierarchical_backbone", {}),
    "hypergraph": Idea(
        "mdl_hypergraph_backbone",
        {
            "local_mdl_hypergraph_backbone": "The same for the groups of each node "
            "separately. The results are then put together.",
            "maximal_hyperedges": "A group goes only if all of its members are together "
            "in another group.",
            "order_filter": "Only the size of a group decides.",
            "statistically_validated_hypergraph": "A group stays if its members meet "
            "more often than their activity explains.",
            "statistically_validated_cores": "Any set of nodes can stay, also one "
            "that meets only as a part of larger groups, if it meets more often than the "
            "activity of its nodes explains.",
        },
    ),
    "correlations": Idea(
        "correlation_filter",
        {
            "partial_correlation_filter": "What two series share only through others "
            "goes: if A drives B and B drives C, A and C are no longer correlated.",
        },
    ),
    "time": Idea(
        "persistence",
        {
            "observation_fraction": "The score is the share of steps in which the edge "
            "is there, whether or not they follow each other.",
            "backbone_stability": "A backbone is extracted in every step. The score is "
            "the share of steps in which it has the edge.",
            "weight_trend": "The scores describe how heavy an edge is over time, how "
            "much that varies, and whether it rises or falls.",
            "increase_filter": "One step is compared with the steps before. An edge stays if it "
            "grew more than the growth of its two nodes explains.",
            "edge_persistence_hmm": "An edge is on or off, and what you see can be wrong. "
            "Short gaps are filled, and single appearances count less.",
            "kalman_backbone": "Each edge is tested in every step, and the results are "
            "smoothed over time.",
        },
    ),
    # Merging nodes instead of dropping edges.
    "neighbors_merge": Idea(
        "matching_coarsening",
        {
            "coarsen_graph": "You bring the groups. The weights are added up as in the "
            "third drawing.",
            "spectral_coarsening": "The first pairs to merge are not the heaviest, but "
            "those whose merger changes slow processes least, such as news that spreads "
            "from one part of the network to another.",
        },
    ),
    "similar": Idea(
        "structural_equivalence",
        {
            "reconstruction_coarsening": "The edges need not be equal. Again and again, the "
            "two groups with the most similar edges merge, until ``n_nodes`` are left.",
            "bipartite_coarsening": "Only nodes of the same kind merge, such as people who "
            "went to similar events.",
        },
    ),
    "position": Idea(
        "automorphic_equivalence",
        {
            "regular_equivalence": "The numbers do not matter. A manager with one worker "
            "and a manager with two are in the same class.",
        },
    ),
    "removal": Idea("kron_reduction", {}),
}


def find(method: str) -> tuple[str, str | None] | None:
    """The idea of *method* and its sentence, which is None if the drawing shows it."""
    for key, idea in IDEAS.items():
        if method == idea.method:
            return key, None
        if method in idea.others:
            return key, idea.others[method]
    return None
