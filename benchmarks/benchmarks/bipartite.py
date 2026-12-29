"""Bipartite projection null models on a 400 x 300 bipartite graph.

Guards the vectorized pair loops: ``sdsm`` once took 6.4 s on this size.
"""

import nx_backbone as nb

from ._data import bipartite_graph

MODELS = ["sdsm", "fdsm", "fixedfill", "fixedrow", "fixedcol", "transitivity_filter"]
MODELS += ["hierarchical_backbone"]

# The cost of these two is linear in the number of Monte Carlo samples; 100
# keeps the benchmark short while still exercising the curveball sampler.
MONTE_CARLO = {"fdsm": 100, "transitivity_filter": 100}


class BipartiteNullModels:
    """Score every agent pair of a 400 x 300 graph (density 0.05)."""

    params = MODELS
    param_names = ["model"]
    timeout = 300

    def setup(self, model):
        if not hasattr(nb, model):
            raise NotImplementedError
        self.B, self.agents = bipartite_graph(400, 300)

    def time_score(self, model):
        kwargs = {}
        if model in MONTE_CARLO:
            kwargs = {"trials": MONTE_CARLO[model], "seed": 0}
        getattr(nb, model)(self.B, self.agents, **kwargs)
