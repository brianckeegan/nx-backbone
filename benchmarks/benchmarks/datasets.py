"""Scorers on the networks that ship with the package.

They have between 128 and 6,863 nodes and up to 8,848 edges, and come from
biology, society, infrastructure and language.
"""

import nx_backbone as nb

# Commits before 0.5.0 have no datasets.
INFO = nb.dataset_info() if hasattr(nb, "dataset_info") else {}


def _names(*kinds):
    return [name for name, record in INFO.items() if record["kind"] in kinds]


class WeightedDatasets:
    """Each scorer on each weighted graph."""

    params = (
        _names("graph", "directed graph"),
        [
            "disparity_filter",
            "noise_corrected_filter",
            "marginal_likelihood_filter",
            "lans_filter",
            "mdl_backbone",
            "strongest_n_ties",
            "metric_backbone",
        ],
    )
    param_names = ["dataset", "method"]
    timeout = 300

    def setup(self, dataset, method):
        self.G = nb.load_dataset(dataset)

    def time_score(self, dataset, method):
        getattr(nb, method)(self.G)


class BipartiteDatasets:
    """Each null model on each bipartite graph, projected onto side 0."""

    params = (_names("bipartite graph"), ["sdsm", "fixedrow", "fixedcol"])
    param_names = ["dataset", "method"]
    timeout = 300

    def setup(self, dataset, method):
        self.B = nb.load_dataset(dataset)
        self.agents = [n for n, side in self.B.nodes(data="bipartite") if side == 0]

    def time_score(self, dataset, method):
        getattr(nb, method)(self.B, self.agents)


class HypergraphDatasets:
    """The hypergraph backbones on each hypergraph."""

    params = _names("hypergraph")
    param_names = ["dataset"]
    timeout = 300

    def setup(self, dataset):
        self.hyperedges, self.weights = nb.load_hypergraph(dataset)

    def time_mdl(self, dataset):
        nb.mdl_hypergraph_backbone(self.hyperedges, weights=self.weights)

    def time_validated(self, dataset):
        repeated = zip(self.hyperedges, self.weights)
        nb.statistically_validated_hypergraph(
            [e for e, n in repeated for _ in range(n)]
        )
