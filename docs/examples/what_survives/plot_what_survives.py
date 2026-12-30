"""
What should survive?
====================

A subway map is wrong about almost everything. Distances, directions and the shape of the
city are lost, but it keeps the order of the stops and the places to change trains, because
that is what passengers need. A backbone is a simplification of the same kind. It
drops edges, and with them some properties of the network. So decide first which property
has to survive.

This page takes four of them: distances, diffusion, components and holes, and dense cores.
It pairs each with methods made for it, and measures all methods on all four. Each method is
compared with the simplest backbone, a weight cut that keeps the heaviest edges, at the same
number of edges. A method is worth using only if it preserves its property better than that.

No method here is a statistical test. An edge that survives is useful for the
property in question, but that does not make it significant.

.. admonition:: In short

   - **Distances:** :func:`~nx_backbone.metric_backbone`, or
     :func:`~nx_backbone.spanner_backbone` for a smaller backbone. Do not use the
     spanner for :ref:`dense groups <ws-result>`.
   - **Diffusion and random walks:** :func:`~nx_backbone.adaptive_flow_backbone`, but
     not for :ref:`very short times <ws-time>`. On this small network
     :func:`~nx_backbone.effective_resistance_sparsifier` gains :ref:`little over a
     weight cut <ws-result>`.
   - **Components and holes:** :func:`~nx_backbone.edge_collapse_backbone`. Do not use
     it for dense groups, which it :ref:`turns almost into trees <ws-result>`.
   - **Dense cores:** :func:`~nx_backbone.s_core_backbone`. Do not use it for anything
     about the nodes outside the core, which it :ref:`leaves without an edge
     <ws-result>`. Together with the metric backbone it :ref:`keeps distances too
     <ws-both>`.
   - The :ref:`table at the end <ws-recommendations>` goes from what you will compute
     to a method. If you want edges that are stronger than chance, see
     :doc:`/user_guide/choosing_method`.
"""

# sphinx_gallery_thumbnail_path = "_static/example_figures/what_survives/thumbnail.png"

# %%
# Six backbones of one network
# ----------------------------
#
# The network is *Les Misérables*: 77 characters, where the weight of an edge
# is the number of chapters two of them share. A larger weight means closer,
# so an edge of weight :math:`w` has length :math:`1/w`.

import random

import networkx as nx
import numpy as np
from scipy.linalg import expm

import nx_backbone as nb

# sphinx_gallery_start_ignore
# isort: split
import matplotlib.pyplot as plt
from _figures import style
from _figures.tutorial import TutorialFigures
from matplotlib.lines import Line2D

figures = TutorialFigures("what_survives")
# sphinx_gallery_end_ignore

G = nx.les_miserables_graph()
nodes = list(G)


def sparsifier(seed):
    H = nb.effective_resistance_sparsifier(G, seed=seed)
    return nb.boolean_filter(H, "resistance_keep")


backbones = {
    "Metric backbone": nb.boolean_filter(nb.metric_backbone(G), "metric_keep"),
    "Spanner": nb.boolean_filter(nb.spanner_backbone(G, stretch=2), "spanner_keep"),
    "Adaptive flow": nb.boolean_filter(
        nb.adaptive_flow_backbone(G), "adaptive_flow_keep"
    ),
    "Sparsifier": sparsifier(seed=0),
    "Edge collapse": nb.boolean_filter(
        nb.edge_collapse_backbone(G), "edge_collapse_keep"
    ),
    "s-core": nb.boolean_filter(nb.s_core_backbone(G, s=20), "s_core_keep"),
}
for name, H in backbones.items():
    print(f"{name:<16}{H.number_of_edges():>4} of {G.number_of_edges()} edges")

# %%
# **The sparsifier changes the weights.** It draws edges at random. An edge that was
# drawn has to stand for others that were not, so it gets a new and larger weight, and
# the total is right on average. The new weights are in ``"resistance_weight"``;
# ``"weight"`` still holds the old ones, which no longer add up to the original total.
# Pass the new ones to everything you compute on a sparsifier:

sparse = backbones["Sparsifier"]
for name, H, weight in [
    ("network", G, "weight"),
    ("sparsifier, old weights", sparse, "weight"),
    ("sparsifier, new weights", sparse, "resistance_weight"),
]:
    print(
        f"{name:<25}total {H.size(weight=weight):>5.0f}   "
        f"Valjean {H.degree('Valjean', weight=weight):>4.0f}"
    )

# %%
# **The s-core needs a threshold.** The *s*-core is what remains after
# removing, again and again, every character whose edges to the others still
# present add up to no more than *s*. No level is right by itself, so look
# for a gap in the scores and cut inside it:

cores = nx.get_node_attributes(nb.s_core_backbone(G), "s_core")
values, counts = np.unique(list(cores.values()), return_counts=True)
print("  score:", " ".join(f"{v:>2.0f}" for v in values[-9:]))
print("  nodes:", " ".join(f"{c:>2}" for c in counts[-9:]))
core = {v for v, c in cores.items() if c > 20}
print(f"{len(core)} characters have a score above 20")

# sphinx_gallery_start_ignore
_students = {
    "Tholomyes", "Listolier", "Fameuil", "Blacheville",
    "Favourite", "Dahlia", "Zephine", "Fantine",
}  # fmt: skip
_barricade = {
    "Enjolras", "Combeferre", "Feuilly", "Courfeyrac", "Bahorel", "Bossuet", "Joly",
}  # fmt: skip
assert list(values[-6:-4]) == [19, 24]
assert _students <= core and _barricade <= core
assert {v for v, d in backbones["s-core"].degree() if d} == core
KEPT_BY = {name: H.number_of_edges() for name, H in backbones.items()}
SHOWN = {
    "Metric backbone": "distances",
    "Adaptive flow": "diffusion",
    "Edge collapse": "components, holes",
    "s-core": "dense cores",
}


def draw_networks(mode):
    pos = style.layout(G, "les_miserables")
    fig, axes = plt.subplots(2, 2, figsize=(5.4, 4.5), layout="constrained")
    for ax, (name, purpose) in zip(axes.flat, SHOWN.items()):
        counts = style.draw_backbone(
            ax,
            G,
            backbones[name],
            pos,
            mode=mode,
            legend=False,
            node_size=20,
            kept_width=1.3,
        )
        ax.set_title(
            f"{name}: {purpose}\n{counts.edges_kept} edges, {counts.nodes_kept} nodes",
            fontsize=9.5,
        )
    fig.legend(handles=style.legend_handles(mode), loc="outside lower center", ncols=2)
    return fig


figures.show(
    draw_networks,
    "networks",
    fmt="png",
    width=None,
    thumbnail=True,
    alt=(
        "Four drawings of the Les Misérables network in the same layout, kept "
        "edges in solid blue over removed ones in light gray: "
        + "; ".join(
            f"{name.lower()}, {KEPT_BY[name]} edges, for {purpose}"
            for name, purpose in SHOWN.items()
        )
        + f". The first three reach every character, the s-core only {len(core)}."
    ),
    caption=(
        "Four backbones of one network, each for a different purpose. The first "
        "three reach every character. "
        f"The s-core drops all but {len(core)} and keeps every edge among those."
    ),
)
# sphinx_gallery_end_ignore

# %%
# The scores jump from 19 to 24, so every *s* between them gives the same
# core: the students and their girlfriends of 1817, the friends on the
# barricade, and the leading characters.
#
# Four measures
# -------------
#
# Each measure compares a backbone with the full network.
#
# **Distances kept.** For every pair of characters, divide the smaller of the two
# shortest-path lengths (before and after) by the larger, and average. If a path
# becomes twice as long, the pair counts one half. The measure is 1 if no distance
# changed. A pair that is no longer connected counts 0.


def distances(H, weight="weight"):
    K = nx.Graph()
    K.add_nodes_from(nodes)
    K.add_weighted_edges_from((u, v, 1 / w) for u, v, w in H.edges(data=weight))
    return nx.floyd_warshall_numpy(K, nodelist=nodes)[np.triu_indices(len(nodes), 1)]


before = distances(G)


def distances_kept(H, weight="weight"):
    after = distances(H, weight)
    return np.mean(np.minimum(before, after) / np.maximum(before, after))


# %%
# **Diffusion error.** Put a drop of ink on one node and let it spread along the
# edges, faster along heavier ones, for a time *t*. The matrix :math:`e^{-tL}`, with
# *L* the graph Laplacian, says where the ink is then, for every starting node. The
# error is the size of the difference between the matrices of the backbone and of the
# full network, relative to that of the full network: 0 is perfect.
#
# The weights of each backbone are scaled up to the original total, since otherwise
# everything would be slower. The unit of time is the inverse of the mean strength,
# and the time here is three units, as in the docstring of
# :func:`~nx_backbone.adaptive_flow_backbone`.

total = G.size(weight="weight")
unit_of_time = len(nodes) / (2 * total)


def spread(H, weight="weight", time=3):
    K = nx.Graph()
    K.add_nodes_from(nodes)
    K.add_weighted_edges_from(H.edges(data=weight))
    A = nx.to_numpy_array(K, nodelist=nodes)
    A *= 2 * total / A.sum()
    return expm(-time * unit_of_time * (np.diag(A.sum(axis=0)) - A))


def diffusion_error(H, weight="weight", time=3):
    full = spread(G, time=time)
    return np.linalg.norm(spread(H, weight, time) - full) / np.linalg.norm(full)


# %%
# **Components and holes changed.** If A knows B, B knows C, C knows D and D knows A,
# but nobody knows the person across, the four form a ring around a hole. A hole is a
# cycle that is not filled in by triangles. The full network has one component and
# three holes. The measure counts how many of either a backbone adds or loses. A
# character left without an edge is a component of its own.


def components_and_holes(H):
    K = nx.Graph()
    K.add_nodes_from(nodes)
    K.add_edges_from(H.edges())
    edge = {frozenset(e): i for i, e in enumerate(K.edges())}
    order = {v: i for i, v in enumerate(nodes)}
    triangles = [
        sorted(c, key=order.get) for c in nx.enumerate_all_cliques(K) if len(c) == 3
    ]
    boundary = np.zeros((len(edge), len(triangles) + 1))
    for j, (a, b, c) in enumerate(triangles):
        boundary[edge[frozenset((a, b))], j] = 1
        boundary[edge[frozenset((b, c))], j] = 1
        boundary[edge[frozenset((a, c))], j] = -1
    components = nx.number_connected_components(K)
    cycles = len(edge) - len(nodes) + components
    return components, cycles - int(np.linalg.matrix_rank(boundary))


shape = components_and_holes(G)
print("components, holes:", shape)


def shape_changed(H, weight="weight"):
    return sum(abs(a - b) for a, b in zip(components_and_holes(H), shape))


# %%
# **Core found again.** Run the same *s*-core decomposition on the backbone and
# compare its members with the 22 characters of the original core: the number
# in both, divided by the number in either. It is 1 if the core is the same.


def core_found(H, weight="weight"):
    scores = nb.s_core_backbone(H, weight=weight).nodes(data="s_core")
    found = {v for v, c in scores if c > 20}
    return len(found & core) / len(found | core)


measures = {
    "Distances kept": distances_kept,
    "Diffusion error": diffusion_error,
    "Shape changed": shape_changed,
    "Core found again": core_found,
}

# sphinx_gallery_start_ignore
assert shape == (1, 3)
assert len(core) == 22
# sphinx_gallery_end_ignore

# %%
# .. _ws-result:
#
# The result
# ----------
#
# Many edges have the same small weight, so a weight cut at an exact number of
# edges must choose among equals. The code below chooses at random and averages
# over 20 choices. The sparsifier is random too, and gets the average over 20
# seeds.


def weight_cut(k, rng):
    """The k heaviest edges, with ties broken at random."""
    edges = list(G.edges(data="weight"))
    rng.shuffle(edges)
    edges.sort(key=lambda e: -e[2])
    H = nx.Graph()
    H.add_weighted_edges_from(edges[:k])
    return H


def average(graphs, weight="weight"):
    return {m: np.mean([f(H, weight) for H in graphs]) for m, f in measures.items()}


rng = random.Random(0)
results, rivals = {}, {}
for name, H in backbones.items():
    if name == "Sparsifier":
        drawn = [sparsifier(seed) for seed in range(20)]
        results[name] = average(drawn, "resistance_weight")
        sizes = [H.number_of_edges() for H in drawn]
    else:
        results[name] = average([H])
        sizes = [H.number_of_edges()] * 20
    rivals[name] = average([weight_cut(k, rng) for k in sizes])

print(f"{'':<17}" + "".join(f"{m.split()[0]:>11}" for m in measures))
for name in backbones:
    for label, row in [(name, results[name]), ("  weight cut", rivals[name])]:
        print(f"{label:<17}" + "".join(f"{x:>11.2f}" for x in row.values()))

# sphinx_gallery_start_ignore
MADE_FOR = {
    "Distances kept": ["Metric backbone", "Spanner"],
    "Diffusion error": ["Adaptive flow", "Sparsifier"],
    "Shape changed": ["Edge collapse"],
    "Core found again": ["s-core"],
}
DIRECTION = {
    "Distances kept": "1 is best",
    "Diffusion error": "0 is best",
    "Shape changed": "0 is best",
    "Core found again": "1 is best",
}
_better = {m: (1 if DIRECTION[m].startswith("1") else -1) for m in measures}
_R = {n: {m: _better[m] * x for m, x in row.items()} for n, row in results.items()}
_C = {n: {m: _better[m] * x for m, x in row.items()} for n, row in rivals.items()}
# Every method beats the equal-sized weight cut on its own measure ...
for _m, _names in MADE_FOR.items():
    for _n in _names:
        assert _R[_n][_m] > _C[_n][_m], (_n, _m)
# ... the sparsifier only just (the text says so) ...
_gain = (
    1
    - results["Sparsifier"]["Diffusion error"]
    / (rivals["Sparsifier"]["Diffusion error"])
)
assert 0 < _gain < 0.25
# ... the five connected ones beat it on the first three measures and lose the
# core to it, and the s-core does the opposite.
for _n in backbones:
    _sign = -1 if _n == "s-core" else 1
    for _m in measures:
        _s = -_sign if _m == "Core found again" else _sign
        assert _s * _R[_n][_m] > _s * _C[_n][_m], (_n, _m)
assert results["Metric backbone"]["Distances kept"] == 1
assert results["Metric backbone"]["Core found again"] > 0.9
assert results["Adaptive flow"]["Distances kept"] > 0.99
assert results["Adaptive flow"]["Core found again"] < 0.5
assert results["Edge collapse"]["Shape changed"] == 0
assert results["Edge collapse"]["Core found again"] < 0.2
assert results["s-core"]["Core found again"] == 1
assert max(results, key=lambda n: results[n]["Diffusion error"]) == "s-core"


def draw_results(mode):
    pal = style.palette(mode)
    orange = style.categorical(2, mode)[1]
    names = list(backbones)[::-1]
    fig, axes = plt.subplots(
        2, 2, figsize=(5.4, 5.4), layout="constrained", sharey=True
    )
    for ax, m in zip(axes.flat, measures):
        for y, name in enumerate(names):
            if name in MADE_FOR[m]:
                ax.axhspan(y - 0.44, y + 0.44, color=pal.hairline, lw=0, zorder=0)
            mine, cut = results[name][m], rivals[name][m]
            ax.plot([mine, cut], [y, y], color=pal.removed, lw=1.5, zorder=1)
            ax.scatter(
                cut,
                y,
                s=38,
                marker="D",
                facecolors=pal.surface,
                edgecolors=orange,
                linewidths=1.5,
                zorder=2,
            )
            ax.scatter(
                mine,
                y,
                s=52,
                color=pal.kept,
                edgecolors=pal.surface,
                linewidths=1.0,
                zorder=3,
            )
        top = 60 if m == "Shape changed" else 1
        ax.set_xlim(-0.05 * top, 1.05 * top)
        ax.set_ylim(-0.6, len(names) - 0.4)
        ax.set_yticks(range(len(names)), names, fontsize=9)
        ax.tick_params(axis="y", length=0, labelcolor=pal.ink)
        ax.set_title(m, fontsize=10)
        ax.set_xlabel(DIRECTION[m])
        ax.grid(True, axis="x")
    from matplotlib.patches import Patch

    handles = [
        Line2D([], [], color=pal.kept, marker="o", ls="", ms=7, label="Method"),
        Line2D(
            [],
            [],
            mec=orange,
            mfc=pal.surface,
            mew=1.5,
            marker="D",
            ls="",
            ms=6,
            label="Weight cut",
        ),
        Patch(facecolor=pal.hairline, label="Made for this"),
    ]
    fig.legend(handles=handles, loc="outside lower center", ncols=3)
    return fig


figures.show(
    draw_results,
    "results",
    width=None,
    alt=(
        "Four dot plots, one per measure, each with a row per method: a filled "
        "circle for the method, a hollow diamond for the weight cut of the same "
        "size, and a shaded row for the methods made for that measure. "
        + " ".join(
            f"{m} ({DIRECTION[m]}): "
            + ", ".join(
                f"{n} {results[n][m]:.2g} against {rivals[n][m]:.2g}" for n in names
            )
            + "."
            for m, names in MADE_FOR.items()
        )
        + " The s-core is the worst of the six on the first three measures."
    ),
    caption=(
        "Each method against the weight cut with as many edges; the values are "
        "in the table above. Shaded rows are the methods made for the measure. "
        "All of them beat the weight cut there, the sparsifier by little."
    ),
)
# sphinx_gallery_end_ignore

# %%
# Every method beats the weight cut on the property it was made for, the
# sparsifier by little.
#
# **The methods that keep the network connected, or nearly so** (all but the
# *s*-core; some draws of the sparsifier fall into two pieces) beat the weight cut on distances, diffusion and shape alike, because the weight cut
# leaves the characters with only light edges without any edge, and so out of
# reach. For the same reason these methods can partly replace each other. The
# adaptive flow keeps nearly every distance, and the metric backbone keeps
# diffusion at least as well, with more edges.
#
# **The s-core** finds the core by definition and is the worst of all on the
# other three measures, because it drops everyone else. The other methods
# damage the core: inside a dense group most edges are redundant for
# distances, flow or holes, so those are the edges they remove. Edge collapse
# goes furthest and turns a dense group almost into a tree.
#
# - The **metric backbone** is not bad at anything here. It is also the
#   largest of the six, with 163 of 254 edges. The
#   :func:`~nx_backbone.spanner_backbone` keeps 86. It gives up the core and
#   exact distances for that, but no distance more than doubles, as it
#   guarantees.
# - The **weight cut finds the core too**, if it may keep enough edges. The
#   *s*-core does better only at its own, smaller size, where the weight cut
#   loses all the students of 1817: their edges weigh 3 to 5, but there are many
#   of them.
# - The **sparsifier** beats the weight cut by little. It is meant for
#   networks with many more than :math:`n \ln n` edges, which would be 334
#   here, and with 254 edges there is hardly anything to sample from. Its new
#   weights did not help either. The old ones, scaled up to the original
#   total, did slightly better:

old = np.mean([diffusion_error(H, "weight") for H in drawn])
new = np.mean([diffusion_error(H, "resistance_weight") for H in drawn])
print(f"diffusion error of the sparsifier: {new:.2f} new weights, {old:.2f} old")

# sphinx_gallery_start_ignore
assert old < new
assert int(len(nodes) * np.log(len(nodes))) == 334
assert (
    results["Metric backbone"]["Diffusion error"]
    < (results["Adaptive flow"]["Diffusion error"])
)
_longer = distances(backbones["Spanner"]) / before
assert np.isclose(_longer.max(), 2)
assert KEPT_BY["Metric backbone"] == max(KEPT_BY.values()) == 163
assert KEPT_BY["Spanner"] == 86
_circle = [w for *_, w in G.subgraph(_students).edges(data="weight")]
assert min(_circle) == 3 and max(_circle) == 5
for _ in range(20):
    _cut = weight_cut(KEPT_BY["s-core"], rng)
    _found = {v for v, c in nb.s_core_backbone(_cut).nodes(data="s_core") if c > 20}
    assert _found == core - _students
# sphinx_gallery_end_ignore

# %%
# The old weights work after scaling because the measure compares the shape of
# the spread and not its speed. For anything that depends on the weights as
# they are, such as a total, a cut or a node's strength, the new weights are
# the right ones: they are correct on average, and the old ones are too small.
#
# .. _ws-time:
#
# How much the answer depends on time
# -----------------------------------
#
# A rumor that started an hour ago has reached close friends. After a month it has
# reached everyone who can be reached. So what a backbone must keep for diffusion
# depends on the time: at first only the nearest, heavy edges count, and later whether
# the network is connected. Compare the adaptive flow with the weight cut of its size:

flow = backbones["Adaptive flow"]
cuts = [weight_cut(flow.number_of_edges(), rng) for _ in range(20)]
print(f"{'time':>5}{'adaptive flow':>15}{'weight cut':>12}")
curves = []
for time in [0.3, 1, 3, 10]:
    ours = diffusion_error(flow, time=time)
    theirs = np.mean([diffusion_error(H, time=time) for H in cuts])
    curves.append((ours, theirs))
    print(f"{time:>5}{ours:>15.2f}{theirs:>12.2f}")

# sphinx_gallery_start_ignore
assert curves[0][0] > curves[0][1]
assert abs(curves[1][0] - curves[1][1]) < 0.03
assert curves[2][1] > 1.5 * curves[2][0]
assert curves[3][1] > 2.5 * curves[3][0]
# sphinx_gallery_end_ignore

# %%
# At the shortest time the heaviest edges do better. The adaptive flow does better
# once the process has had time to leave its neighborhood.
#
# .. _ws-both:
#
# When two things must survive
# ----------------------------
#
# To preserve distances and cores together, keep an edge if either method does.
# This is safe for these two properties, because putting edges of the network back
# into the metric backbone cannot change a distance, and putting them back
# into the *s*-core cannot change the core.

both = nx.compose(backbones["Metric backbone"], backbones["s-core"])
print(f"{both.number_of_edges()} edges")
for m, value in average([both]).items():
    print(f"{m:<18}{value:.2f}")

# sphinx_gallery_start_ignore
_both = average([both])
assert _both["Distances kept"] == 1 and _both["Core found again"] == 1
assert 0 < _both["Shape changed"] < 6
# sphinx_gallery_end_ignore

# %%
# It is not safe for components and holes. An edge put back can open a new
# hole or close an old one, and this union still has holes that differ from
# the network's.
#
# .. _ws-recommendations:
#
# Recommendations
# ---------------
#
# .. list-table::
#    :header-rows: 1
#    :widths: 30 32 38
#
#    * - You will compute
#      - Use
#      - Do not use it for
#    * - Shortest paths, closeness, betweenness
#      - :func:`~nx_backbone.metric_backbone`; the
#        :func:`~nx_backbone.spanner_backbone` if a known stretch is fine
#      - A small backbone (metric), or anything about dense groups (spanner)
#    * - Random walks, spreading
#      - :func:`~nx_backbone.adaptive_flow_backbone`
#      - Very short times, dense groups, or thousands of nodes: it is slow
#    * - Cuts or diffusion on a large, dense network
#      - :func:`~nx_backbone.effective_resistance_sparsifier`, and its new
#        weights in every later step
#      - Sparse networks like this one, or a result that must not be random
#    * - Components and holes
#      - :func:`~nx_backbone.edge_collapse_backbone`, with
#        ``persistent=True`` to keep them at every weight threshold
#      - Distances, communities, clustering or degrees
#    * - Who belongs to the dense core
#      - :func:`~nx_backbone.s_core_backbone`
#      - Anything about the nodes outside it
#
# If you cannot say what you will compute, start with the metric backbone. It
# has no parameter, keeps every node, and did well on all four measures here,
# but it is the largest of the six. Check first that a larger weight means
# closer in your data (:doc:`What your weights mean
# </auto_examples/weight_meaning/plot_what_your_weights_mean>`). If you will
# compute several things, test them as this page does: write each as a
# function of the backbone, and compare it with a weight cut of the same size.
# If the method does not beat that, use the weight cut, which is easier to
# explain.
#
# None of these methods finds the edges that are stronger than chance.
# :doc:`How large should the backbone be?
# </auto_examples/backbone_size/plot_backbone_size>` shows the difference.
#
# References
# ----------
#
# - Ahmed, R., Bodwin, G., Sahneh, F. D., Hamm, K., Latifi Jebelli, M. J.,
#   Kobourov, S., & Spence, R. (2020). Graph spanners: A tutorial review.
#   *Computer Science Review*, 37, 100253.
# - Boissonnat, J.-D., & Pritam, S. (2020). Edge collapse and persistence of
#   flag complexes. *36th International Symposium on Computational Geometry
#   (SoCG 2020)*, LIPIcs 164, 19:1-19:15.
#   https://doi.org/10.4230/LIPIcs.SoCG.2020.19
# - Eidsaa, M., & Almaas, E. (2013). s-core network decomposition: A
#   generalization of k-core analysis to weighted networks. *Physical Review
#   E*, 88(6), 062819.
# - Katifori, E., Szöllősi, G. J., & Magnasco, M. O. (2010). Damage and
#   fluctuations induce loops in optimal transport networks. *Physical
#   Review Letters*, 104, 048704.
# - Simas, T., Correia, R. B., & Rocha, L. M. (2021). The distance backbone
#   of complex networks. *Journal of Complex Networks*, 9(6), cnab021.
#   https://doi.org/10.1093/comnet/cnab021
# - Spielman, D. A., & Srivastava, N. (2011). Graph sparsification by
#   effective resistances. *SIAM Journal on Computing*, 40(6), 1913-1926.
