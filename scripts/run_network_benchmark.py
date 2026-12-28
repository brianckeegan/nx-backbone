"""Run the comparison in ``benchmarks/benchmarks/networks.py`` and store it.

Writes these files to ``docs/_data``, which the documentation reads, because
the positions and the largest network take a while:

- ``network_benchmark.csv``: per network, method and size, what survives;
- ``network_times.csv``: the run time of each method;
- ``network_agreement.csv``: how much the backbones of two methods overlap;
- ``network_layouts.csv``: the positions of the nodes in the drawings;
- ``power_grid_salience.csv``: in how many shortest-path trees each edge of the
  power grid is, in the order of the edges.

Run it from the repository root, on a machine that does nothing else.  It takes
about three minutes; with ``layouts`` it only computes the positions, in one::

    PYTHONPATH=. python scripts/run_network_benchmark.py [layouts]
"""

import csv
import statistics
import sys
import time
import warnings
from collections import Counter
from itertools import combinations
from math import comb
from pathlib import Path

import networkx as nx
import numpy as np

import nx_backbone as nb
from benchmarks.benchmarks import networks as nw

DATA = Path(__file__).resolve().parents[1] / "docs" / "_data"
SEEDS = range(5)


def write(name, header, rows):
    with open(DATA / name, "w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)


def clusters(G, seed):
    """``{node: cluster}`` by the Louvain method, on nodes 0, 1, 2, ..."""
    parts = nx.community.louvain_communities(G, weight="weight", seed=seed)
    return {node: i for i, part in enumerate(parts) for node in part}


def adjusted_rand(a, b):
    """1 if two partitions are the same, about 0 if they agree by chance."""
    together = sum(comb(k, 2) for k in Counter((a[n], b[n]) for n in a).values())
    in_a = sum(comb(k, 2) for k in Counter(a.values()).values())
    in_b = sum(comb(k, 2) for k in Counter(b.values()).values())
    chance = in_a * in_b / comb(len(a), 2)
    return (together - chance) / ((in_a + in_b) / 2 - chance)


def subgraph(G, edges):
    H = nx.Graph()
    H.add_nodes_from(G)
    H.add_edges_from((u, v, d) for u, v, d in G.edges(data=True) if {u, v} in edges)
    return H


def survives(G, H, reference):
    """Shares of edges, nodes, weight and connections, and the clusters."""
    found = [clusters(H, seed + len(SEEDS)) for seed in SEEDS]
    same = statistics.mean(map(adjusted_rand, reference, found))
    return [
        H.number_of_edges(),
        nb.node_fraction(G, H),
        nb.weight_fraction(G, H),
        nb.reachability(H) / nb.reachability(G),
        same,
    ]


def timed(call):
    seconds = []
    while len(seconds) < 3 and sum(seconds) < 5:
        start = time.perf_counter()
        result = call()
        seconds.append(time.perf_counter() - start)
    return result, statistics.median(seconds)


def positions(G):
    """Node positions between 0 and 1, with the separate parts side by side.

    Each part is laid out alone, in a square whose area grows with its number
    of nodes.  The squares fill rows from the largest to the smallest.
    """
    parts = sorted(nx.connected_components(G), key=lambda c: (-len(c), min(c)))
    sides = [len(part) ** 0.5 + 0.6 for part in parts]
    width = max(sides[0], sum(side**2 for side in sides) ** 0.5 * 1.1)
    pos, x, y, row = {}, 0.0, 0.0, sides[0]
    for part, side in zip(parts, sides, strict=True):
        if x + side > width * 1.001:
            x, y, row = 0.0, y + row, side
        H = G.subgraph(sorted(part))
        if len(part) > 3:
            local = nx.forceatlas2_layout(H, max_iter=600, seed=1, linlog=True)
        else:
            local = nx.circular_layout(H)
        xy = np.array([local[n] for n in H])
        # The outermost nodes may be far away: scale by most of the others.
        low, high = np.percentile(xy, [1, 99], axis=0)
        scale = max(high - low) or 1
        xy = np.clip((xy - (low + high) / 2) / scale, -0.62, 0.62) * (side - 0.5)
        for n, (dx, dy) in zip(H, xy, strict=True):
            pos[n] = ((x + side / 2 + dx) / width, -(y + side / 2 + dy) / width)
        x += side
    return pos


def write_layouts():
    """The power grid and the airports are left out: they are drawn on a map."""
    layouts = []
    for network in nb.dataset_info():
        if network not in ("power_grid", "us_airports", "shakespeare_sonnets"):
            G = nx.convert_node_labels_to_integers(nw.base_graph(network))
            pos = positions(G)
            layouts += [[network, *(f"{x:.4f}" for x in pos[n])] for n in G]
    write("network_layouts.csv", ["network", "x", "y"], layouts)


def write_results():
    results, times, agreement = [], [], []
    for network in nb.dataset_info():
        base = nw.base_graph(network)
        # The same numbers for the nodes on every run: names are hashed.
        G = nx.convert_node_labels_to_integers(base, label_attribute="name")
        index = {name: i for i, name in G.nodes(data="name")}
        size = round(nw.SHARE * G.number_of_edges())
        reference = [clusters(G, seed) for seed in SEEDS]
        full = survives(G, G, reference)
        results.append([network, "", "full", *full])
        sized = {}
        for method in nw.METHODS:
            if not method.takes(network):
                continue
            result, seconds = timed(method.call(network))
            times.append([network, method.name, f"{seconds:.3g}"])
            scores = method.read(result, network)
            kept = {"usual": nw.usual_backbone(network, method, scores)}
            if method.order:
                kept["equal"] = nw.sized_backbone(network, method, scores, size)
                sized[method.name] = kept["equal"]
            for setting, edges in kept.items():
                H = subgraph(G, {frozenset(map(index.get, e)) for e in edges})
                row = survives(G, H, reference)
                results.append([network, method.name, setting, *row])
            if (network, method.name) == ("power_grid", "high_salience_skeleton"):
                trees = [
                    [round(scores[frozenset(e)] * len(base))] for e in base.edges()
                ]
                write("power_grid_salience.csv", ["trees"], trees)
        for a, b in combinations(sized, 2):
            both = len(sized[a] & sized[b]) / len(sized[a] | sized[b])
            agreement.append([network, a, b, f"{both:.4f}"])
        print(network, flush=True)
    header = "network method size edges nodes weight connections clusters".split()
    rows = [r[:4] + [f"{x:.4f}" for x in r[4:]] for r in results]
    write("network_benchmark.csv", header, rows)
    write("network_times.csv", ["network", "method", "seconds"], times)
    write("network_agreement.csv", ["network", "a", "b", "overlap"], agreement)


if __name__ == "__main__":
    warnings.simplefilter("ignore")  # weights that are not counts
    DATA.mkdir(exist_ok=True)
    write_layouts()
    if sys.argv[1:] != ["layouts"]:
        write_results()
