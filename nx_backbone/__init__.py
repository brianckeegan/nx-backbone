"""
Backbone extraction algorithms for complex networks.

This package provides algorithms for extracting backbone structures from
networks, organized into the following submodules:

- **statistical**: Hypothesis-testing methods (disparity, noise-corrected, etc.)
- **structural**: Topology-based methods (threshold, spanning tree, salience, etc.)
- **proximity**: Neighborhood-similarity edge scoring (Jaccard, Dice, cosine, etc.)
  and link reliability
- **hybrid**: Combined statistical/structural methods (GLAB)
- **bipartite**: Bipartite projection backbones (SDSM, FDSM, fixed models, wrappers)
- **hypergraph**: Hypergraph backbones (MDL pruning, statistical validation,
  structural reduction); ingestion/interoperability helpers live in
  ``hypergraph_io`` (HIF, xgi, HyperNetX, HypergraphX, HAT)
- **unweighted**: Sparsification for unweighted graphs (LSpar, local degree)
- **filters**: Post-hoc filtering utilities (threshold, fraction, boolean, consensus)
- **measures**: Evaluation measures for comparing backbones, and simulation
  checks of null models
- **visualization**: Graph-comparison plotting helpers
- **describe**: Methods-section text and citations for a backbone
- **coarsening**: Smaller networks whose nodes are groups of nodes
- **equivalence**: Groups of nodes with the same position in a network
- **convert**: NumPy/SciPy adjacency matrices and pandas edge lists to graphs
- **datasets**: Networks to try the methods on, with citations and licenses
- **temporal**: Temporal networks as snapshots, events or spans, conversions
  between the three forms, pandas event tables, and temporal backbone scores
  (observation fraction, persistence, backbone stability, weight trend,
  hidden Markov model of edge activity); interoperability helpers live in
  ``temporal_io`` (DyNetX, teneto, pathpy)
"""

from typing import TYPE_CHECKING

from nx_backbone.bipartite import *
from nx_backbone.coarsening import *
from nx_backbone.convert import *
from nx_backbone.datasets import *
from nx_backbone.describe import *
from nx_backbone.equivalence import *
from nx_backbone.filters import *
from nx_backbone.hybrid import *
from nx_backbone.hypergraph import *
from nx_backbone.hypergraph_io import *
from nx_backbone.measures import *
from nx_backbone.proximity import *
from nx_backbone.statistical import *
from nx_backbone.structural import *
from nx_backbone.temporal import *
from nx_backbone.temporal_io import *
from nx_backbone.unweighted import *
from nx_backbone.visualization import *

if TYPE_CHECKING:
    __version__: str
else:

    def __getattr__(name):
        # Read when asked for: finding the metadata takes some milliseconds.
        if name == "__version__":
            from importlib.metadata import PackageNotFoundError, version

            try:
                return version("nx-backbone")
            except PackageNotFoundError:  # a source folder that is not installed
                return "0.0.0"
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    # Statistical
    "disparity_filter",
    "noise_corrected_filter",
    "marginal_likelihood_filter",
    "hypergeometric_filter",
    "covariate_filter",
    "ecm_filter",
    "direction_filter",
    "lans_filter",
    "multiple_linkage_analysis",
    "mdl_backbone",
    "polya_filter",
    "gloss_filter",
    # Statistical aliases
    "disparity",
    "mlf",
    "lans",
    # Structural
    "global_threshold_filter",
    "strongest_n_ties",
    "global_sparsification",
    "primary_linkage_analysis",
    "edge_betweenness_filter",
    "node_degree_filter",
    "s_core_backbone",
    "high_salience_skeleton",
    "metric_backbone",
    "ultrametric_backbone",
    "spanner_backbone",
    "doubly_stochastic_filter",
    "local_scaling_backbone",
    "effective_resistance_sparsifier",
    "spectral_sparsifier",
    "adaptive_flow_backbone",
    "edge_collapse_backbone",
    "hodge_decomposition",
    "h_backbone",
    "modularity_backbone",
    "planar_maximally_filtered_graph",
    "triangulated_maximally_filtered_graph",
    "maximum_spanning_tree_backbone",
    "orthogonal_mst_backbone",
    # Proximity
    "neighborhood_overlap",
    "jaccard_backbone",
    "dice_backbone",
    "cosine_backbone",
    "hub_promoted_index",
    "hub_depressed_index",
    "lhn_local_index",
    "preferential_attachment_score",
    "adamic_adar_index",
    "resource_allocation_index",
    "graph_distance_proximity",
    "local_path_index",
    "ricci_curvature_backbone",
    "link_reliability",
    # Hybrid
    "glab_filter",
    # Bipartite
    "simple_projection",
    "hyper_projection",
    "probs_projection",
    "ycn_projection",
    "bipartite_projection",
    "sdsm",
    "fdsm",
    "fixedfill",
    "fixedrow",
    "fixedcol",
    "transitivity_filter",
    "hierarchical_backbone",
    "bicm",
    "fastball",
    # High-level wrappers
    "backbone_from_projection",
    "backbone_from_weighted",
    "backbone_from_unweighted",
    "backbone",
    # Hypergraph
    "intersection_graph",
    "mdl_hypergraph_backbone",
    "local_mdl_hypergraph_backbone",
    "hypergraph_compression_ratio",
    "HypergraphBackbone",
    "maximal_hyperedges",
    "order_filter",
    "s_components",
    "hypergraph_resistance_sparsifier",
    "HypergraphSparsifier",
    "statistically_validated_hypergraph",
    "statistically_validated_cores",
    "ValidatedHypergraph",
    "svh",
    "svc",
    # Hypergraph interoperability
    "hypergraph_to_bipartite",
    "read_hif",
    "write_hif",
    "from_xgi",
    "to_xgi",
    "from_hypernetx",
    "to_hypernetx",
    "from_hypergraphx",
    "to_hypergraphx",
    "from_hat",
    "to_hat",
    # Unweighted
    "sparsify",
    "lspar",
    "local_degree",
    # Coarsening
    "bipartite_coarsening",
    "coarsen_graph",
    "coarsening_quality",
    "reconstruction_coarsening",
    "kron_reduction",
    "matching_coarsening",
    "spectral_coarsening",
    "uncoarsen",
    # Equivalence
    "automorphic_equivalence",
    "regular_equivalence",
    "structural_equivalence",
    # Filters
    "multigraph_to_weighted",
    "threshold_filter",
    "select_threshold",
    "fraction_filter",
    "boolean_filter",
    "consensus_backbone",
    "adjust_pvalues",
    "transform_weights",
    # Measures
    "node_fraction",
    "edge_fraction",
    "weight_fraction",
    "reachability",
    "ks_degree",
    "ks_weight",
    "compare_backbones",
    "bootstrap_support",
    "check_null",
    "qap_test",
    # Visualization
    "graph_difference",
    "compare_graphs",
    "save_graph_comparison",
    # Reporting
    "describe_backbone",
    # Conversion
    "to_graph",
    "correlation_filter",
    "partial_correlation_filter",
    # Datasets
    "dataset_info",
    "load_dataset",
    "load_events",
    "load_hypergraph",
    # Temporal networks
    "temporal_form",
    "convert_temporal",
    "flatten_temporal",
    "snapshots_from_events",
    "snapshots_from_spans",
    "events_from_snapshots",
    "spans_from_snapshots",
    "events_from_spans",
    "spans_from_events",
    "from_event_table",
    "to_event_table",
    "observation_fraction",
    "persistence",
    "backbone_stability",
    "weight_trend",
    "increase_filter",
    "edge_persistence_hmm",
    "kalman_backbone",
    "kalman_snapshots",
    # Temporal network interoperability
    "from_dynetx",
    "to_dynetx",
    "from_teneto",
    "to_teneto",
    "from_pathpy",
    "to_pathpy",
]
