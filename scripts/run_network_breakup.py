"""How much of each network stays in one piece as a backbone gets stricter.

Writes three files to ``docs/_data``, for ``docs/user_guide/network_breakup.rst``:

- ``breakup_curves.csv``: the share of nodes in the largest component and in
  smaller ones, by the share of edges kept;
- ``breakup_settings.csv``: the share left in the largest component, by the
  significance level or cutoff;
- ``breakup_summary.csv``: the edges it takes to keep 90% and 50% of the largest
  component, and the area under the curve.

The methods are those of ``benchmarks/benchmarks/networks.py``.  Run it from the
repository root, after ``run_network_benchmark.py``; it takes about a minute::

    PYTHONPATH=. python scripts/run_network_breakup.py
"""

import csv
import random
import warnings
from concurrent.futures import ProcessPoolExecutor
from itertools import chain
from pathlib import Path

import nx_backbone as nb
from benchmarks.benchmarks import networks as nw

DATA = Path(__file__).resolve().parents[1] / "docs" / "_data"
SHARES = [10 ** (-3 * i / 45) for i in range(46)]  # 100% to 0.1% of the edges
LEVELS = [0.5, 0.2, 0.1, 0.05, 0.02, *(10.0**-k for k in range(2, 11))]
CUTOFFS = [i / 20 for i in range(21)]
SHUFFLES = 20


def write(name, header, rows):
    with open(DATA / name, "w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)


def summary(largest):
    """Edges for 90% and 50% of the largest component, and the area, as shares.

    The area is the mean over all sizes of the backbone, from one edge to all.
    """
    m, full = len(largest), largest[-1]
    needed = [
        next(k for k, n in enumerate(largest, 1) if n >= share * full) / m
        for share in (0.9, 0.5)
    ]
    return [*needed, sum(largest) / m / full]


def curve(network, name, largest, others, n):
    """The two shares at each of :data:`SHARES`."""
    m = len(largest)
    for share in SHARES:
        k = max(1, round(share * m)) - 1
        row = [share, largest[k] / n, others[k] / n]
        yield [network, name, *(f"{x:.4f}" for x in row)]


def largest_share(edges, full):
    return nw.pieces(edges)[0][-1] / full if edges else 0.0


def settings(network, method, scores):
    """The share left in the largest component at each level or cutoff."""
    edges = nw.edge_weights(network)
    if method.name in ("high_salience_skeleton", "jaccard_backbone"):
        for cutoff in CUTOFFS:
            yield cutoff, [e for e in edges if scores[e] >= cutoff]
    elif method.name == "statistically_validated_hypergraph":
        for level in LEVELS:
            groups, counts = nb.load_hypergraph(network)
            found = nb.statistically_validated_hypergraph(
                groups, weights=counts, alpha=level
            )
            yield level, list(nw.pairs_in(found.validated))
    elif method.order > 0:
        for level in LEVELS:
            yield level, [e for e in edges if scores[e] < level]


def random_order(network, n):
    """Averages over random orders of the edges."""
    edges = list(nw.edge_weights(network))
    runs = []
    for seed in range(SHUFFLES):
        random.Random(seed).shuffle(edges)
        runs.append(nw.pieces(edges))
    largest, others = (
        [sum(at) / SHUFFLES for at in zip(*(run[i] for run in runs), strict=True)]
        for i in (0, 1)
    )
    return list(curve(network, "random", largest, others, n)), summary(largest)


def measure(network):
    """The rows of the three tables for one network."""
    warnings.simplefilter("ignore")  # weights that are not counts
    curves, levels, summaries = [], [], []
    G = nw.base_graph(network)
    n, m = len(G), G.number_of_edges()
    full = nw.pieces(nw.edge_weights(network))[0][-1]
    for method in nw.METHODS:
        if not method.takes(network):
            continue
        if (network, method.name) == ("power_grid", "high_salience_skeleton"):
            scores = nw.stored_salience()
        else:
            scores = method.scores(network)
        if not method.order:  # a single point
            kept = nw.usual_backbone(network, method, scores)
            largest, others = nw.pieces(kept)
            row = [len(kept) / m, largest[-1] / n, others[-1] / n]
            curves.append([network, method.name, *(f"{x:.4f}" for x in row)])
            continue
        largest, others = nw.pieces(nw.ranking(network, method, scores))
        curves += curve(network, method.name, largest, others, n)
        row = [f"{x:.4f}" for x in summary(largest)]
        summaries.append([network, method.name, *row])
        for setting, edges in settings(network, method, scores):
            left = f"{largest_share(edges, full):.4f}"
            levels.append([network, method.name, f"{setting:g}", left])
    rows, numbers = random_order(network, n)
    curves += rows
    summaries.append([network, "random", *(f"{x:.4f}" for x in numbers)])
    return curves, levels, summaries


def main():
    with ProcessPoolExecutor() as pool:
        parts = zip(*pool.map(measure, nb.dataset_info()), strict=True)
        curves, levels, summaries = (list(chain.from_iterable(part)) for part in parts)
    header = ["network", "method", "edges", "largest", "others"]
    write("breakup_curves.csv", header, curves)
    write("breakup_settings.csv", ["network", "method", "setting", "largest"], levels)
    header = ["network", "method", "edges90", "edges50", "area"]
    write("breakup_summary.csv", header, summaries)


if __name__ == "__main__":
    main()
