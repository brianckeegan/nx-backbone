"""Merge the example networks to half of their nodes, and store what each method keeps.

Writes ``docs/_data/coarsening_benchmark.csv``, which the figure in the guide reads
(``docs/_figures/pages/coarsening.py``).  Each network is made undirected, by adding up the
weights of both directions, and reduced to its largest component.  Networks with two kinds
of nodes are left out, and so is the power grid, where two of the methods
need more than 100 seconds for its 7,000 nodes.

Run it from the repository root.  It takes about ten seconds::

    PYTHONPATH=. python scripts/run_coarsening_benchmark.py
"""

import csv
import random
from pathlib import Path

import networkx as nx

import nx_backbone as nb

DATA = Path(__file__).resolve().parents[1] / "docs" / "_data"
NETWORKS = (
    "c_elegans", "cs_faculty_hiring", "florida_bay", "karate_club", "les_miserables",
    "shakespeare_sonnets", "us_airports",
)  # fmt: skip
MEASURES = ("internal_weight", "r_squared", "eigenvalue_error")


def network(name):
    """The largest component of an example network, undirected and without loops."""
    if name == "les_miserables":
        D = nx.les_miserables_graph()
    else:
        D = nb.load_dataset(name)
    G = nx.Graph()
    G.add_nodes_from(D)
    for u, v, w in D.edges(data="weight"):
        if u != v:
            before = G.edges[u, v]["weight"] if G.has_edge(u, v) else 0
            G.add_edge(u, v, weight=before + w)
    return G.subgraph(max(nx.connected_components(G), key=len)).copy()


def _random_pairs(G, k):
    nodes = random.Random(1).sample(list(G), len(G))
    singles = 2 * k - len(G)
    pairs = [nodes[i : i + 2] for i in range(singles, len(G), 2)]
    return nb.coarsen_graph(G, [[v] for v in nodes[:singles]] + pairs)


def _communities(G, k):
    find = nx.community.greedy_modularity_communities
    return nb.coarsen_graph(G, find(G, weight="weight", cutoff=k, best_n=k))


#: ``{method: function of a graph and a number of nodes}``.
METHODS = {
    "communities": _communities,
    "matching_coarsening": nb.matching_coarsening,
    "spectral_coarsening": nb.spectral_coarsening,
    "reconstruction_coarsening": nb.reconstruction_coarsening,
    "structural_equivalence": lambda G, k: nb.coarsen_graph(
        G, nb.structural_equivalence(G, n_groups=k, seed=1)
    ),
    "automorphic_equivalence": lambda G, k: nb.coarsen_graph(
        G, nb.automorphic_equivalence(G, n_groups=k)
    ),
    "random pairs": _random_pairs,
}


def rows(name):
    """What each method keeps of one network."""
    G = network(name)
    for method, merge in METHODS.items():
        H = merge(G, (len(G) + 1) // 2)
        quality = nb.coarsening_quality(G, H)
        largest = max(n for _, n in H.nodes(data="n_members"))
        measures = [f"{quality[m]:.4g}" for m in MEASURES]
        yield [name, method, len(G), len(H), largest, *measures]


def main():
    header = ["network", "method", "nodes", "groups", "largest", *MEASURES]
    with open(
        DATA / "coarsening_benchmark.csv", "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(header)
        for name in NETWORKS:
            writer.writerows(rows(name))


if __name__ == "__main__":
    main()
