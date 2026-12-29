"""Figures of ``docs/tutorials/bipartite_backbone.rst``."""

from __future__ import annotations

import functools
import textwrap

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
from matplotlib.colors import BoundaryNorm

import nx_backbone as nb
from _figures import style
from _figures.pages import figure


@functools.cache
def _davis():
    """Davis incidence (women x events) and the simple projection's weights."""
    B = nx.davis_southern_women_graph()
    women = [n for n, d in B.nodes(data=True) if d["bipartite"] == 0]
    events = [n for n, d in B.nodes(data=True) if d["bipartite"] == 1]
    M = nx.to_numpy_array(B, nodelist=women + events)[: len(women), len(women) :]
    G = nb.simple_projection(B, women)
    W = nx.to_numpy_array(G, nodelist=women, weight="weight")
    # The simple projection counts shared events: W = M M^T off the diagonal.
    shared = M @ M.T
    np.fill_diagonal(shared, 0)
    assert np.array_equal(W, shared)
    # The page: the four weighted projections share these edges, only the
    # weights differ.
    for project in (nb.hyper_projection, nb.probs_projection, nb.ycn_projection):
        assert {frozenset(e) for e in project(B, women).edges()} == {
            frozenset(e) for e in G.edges()
        }
    return women, events, M, G, W


def _stats() -> dict:
    women, events, M, G, W = _davis()
    n = len(women)
    pairs = n * (n - 1) // 2
    return {
        "women": n,
        "events": len(events),
        "attendances": int(M.sum()),
        "edges": G.number_of_edges(),
        "pairs": pairs,
        "density": G.number_of_edges() / pairs,
        "max_shared": int(W.max()),
    }


def _alt() -> str:
    s = _stats()
    return (
        "Two grids side by side, with the same rows: the Davis Southern Women. "
        f"Left, the incidence matrix of {s['women']} women by {s['events']} "
        f"events, a filled square for each of the {s['attendances']} "
        "attendances. Right, the simple projection onto the women, a "
        f"{s['women']} by {s['women']} grid shaded by the number of events two "
        f"women share, from 0 to {s['max_shared']}. Almost every off-diagonal "
        f"cell is shaded: {s['edges']} of the {s['pairs']} pairs share at "
        "least one event."
    )


def _caption() -> str:
    s = _stats()
    return (
        "From incidence to projection. Left, who attended what: "
        f"{s['women']} women by {s['events']} events. Right, "
        ":func:`~nx_backbone.simple_projection` counts the events each pair "
        "of women shares (the incidence times its transpose). "
        f"{s['edges']} of the {s['pairs']} pairs ({s['density']:.0%}) share at "
        "least one event, so the projection is nearly complete: the null "
        "models below test which of those counts are more than the women's "
        "and the events' degrees would produce."
    )


@figure("incidence-projection", alt=_alt, caption=_caption)
def draw_incidence_projection(mode):
    women, events, M, _, W = _davis()
    p = style.palette(mode)
    n_w, n_e = M.shape
    fig, (ax_m, ax_w) = plt.subplots(
        1,
        2,
        figsize=(7.2, 4.1),
        gridspec_kw={"width_ratios": [n_e, n_w], "wspace": 0.04},
    )

    # Incidence: one filled square per attendance, faint squares elsewhere.
    rows, cols = np.nonzero(M)
    empty_r, empty_c = np.nonzero(M == 0)
    ax_m.scatter(empty_c, empty_r, marker="s", s=44, c=p.hairline, linewidths=0)
    ax_m.scatter(cols, rows, marker="s", s=44, c=p.kept, linewidths=0)
    ax_m.set_xticks(range(n_e), events, rotation=90)
    ax_m.set_yticks(range(n_w), women)
    ax_m.set_title("Incidence: women × events")

    # Projection: shared-event counts; pairs sharing none in the empty-cell
    # gray of the incidence, the diagonal left blank.
    top = int(W.max())
    cmap = (
        style.sequential_cmap(mode)
        .resampled(top)
        .with_extremes(under=p.hairline, bad="none")
    )
    shown = np.ma.masked_where(np.eye(n_w, dtype=bool), W)
    image = ax_w.imshow(
        shown,
        cmap=cmap,
        norm=BoundaryNorm(np.arange(0.5, top + 1), top),
        interpolation="nearest",
    )
    ax_w.set_xticks(range(n_w), [w.split()[0] for w in women], rotation=90)
    ax_w.set_yticks([])
    ax_w.set_title("Projection: events shared")
    # The color bar in its own inset, so both grids keep the same row height.
    cax = ax_w.inset_axes((1.04, 0.15, 0.04, 0.7))
    bar = fig.colorbar(image, cax=cax, ticks=range(1, top + 1))
    bar.set_label("Events shared (gray: none)")
    bar.outline.set_visible(False)
    cax.tick_params(length=0)

    for ax in (ax_m, ax_w):
        ax.set_ylim(n_w - 0.5, -0.5)
        ax.set_aspect("equal")
        ax.tick_params(length=0)
        for side in ("left", "bottom"):
            ax.spines[side].set_visible(False)
    return fig


@functools.cache
def _committees():
    """The hierarchy of the committees of the 119th Congress, and the real one."""
    B = nb.load_dataset("us_senators")
    code = {
        n: d["code"]
        for n, d in B.nodes(data=True)
        if d["bipartite"] == 1 and d["congress"] == 119
    }
    members = {senator for c in code for senator in B[c]}
    H = nb.hierarchical_backbone(B.subgraph([*code, *members]), code, mtc="bh")
    backbone = nb.threshold_filter(
        H, "hierarchy", 0.1, mode="above", include_all_nodes=False
    )
    real = {(u, v) for u, v in backbone.edges if code[u] == code[v][:4]}
    below = [c for c in code if len(code[c]) > 4]
    right = 0
    for c in below:
        edges = H.in_edges(c, data="hierarchy")
        best = max(edges, key=lambda edge: edge[2], default=(c,))[0]
        right += code[best] == code[c][:4]
    same = sum(code[u][:4] == code[v][:4] for u, v in backbone.edges) - len(real)
    # The page: "47 of the 68", "all between subcommittees of the same committee",
    # "68 of 70".
    assert (backbone.size(), len(real), right, len(below)) == (68, 47, 68, 70)
    assert same == backbone.size() - len(real)
    return backbone, real, code


def _short(committee):
    name = committee.removesuffix(" (119th Congress)")
    for start in ("Senate Committee on ", "the "):
        name = name.removeprefix(start)
    return textwrap.fill(name, 18)


def _hierarchy_alt():
    backbone, real, code = _committees()
    top = sum(len(code[c]) == 4 for c in backbone)
    return (
        f"Network of {top} Senate committees (squares) and "
        f"{len(backbone) - top} subcommittees (circles) in the 119th Congress. "
        f"{len(real)} arrows run from a committee to one of its subcommittees and "
        "form a ring around it. The other "
        f"{backbone.size() - len(real)} arrows, dashed, connect subcommittees "
        "of the same committee."
    )


def _hierarchy_caption():
    backbone, real, _ = _committees()
    return (
        ":func:`~nx_backbone.hierarchical_backbone` of the committees of the 119th "
        f"Congress. Of its {backbone.size()} edges, {len(real)} run from a committee "
        "(square) to one of its own subcommittees (circle). The method does not know "
        "which subcommittee belongs to which committee."
    )


@figure("committee-hierarchy", alt=_hierarchy_alt, caption=_hierarchy_caption)
def draw_committee_hierarchy(mode):
    backbone, real, code = _committees()
    p = style.palette(mode)
    top = {code[c]: c for c in backbone if len(code[c]) == 4}
    # Each committee in the middle of a ring of its subcommittees, in rows of five.
    below = {k: sorted(c for c in backbone if code[c][:4] == k != code[c]) for k in top}
    order = sorted(top, key=lambda k: (-len(below[k]), k))
    fig, ax = plt.subplots(figsize=(7.4, 4.2))
    pos = {}
    for i, k in enumerate(order):
        x, y = 2.6 * (i % 5), -3.6 * (i // 5)
        pos[top[k]] = (x, y)
        for c, angle in zip(
            below[k],
            np.linspace(0, 2 * np.pi, len(below[k]), endpoint=False) + np.pi / 2,
            strict=True,
        ):
            pos[c] = (x + np.cos(angle), y + np.sin(angle))
        ax.text(
            x, y + 1.25, _short(top[k]), ha="center", va="bottom", fontsize=7.5,
            color=p.ink, linespacing=1.1,
        )  # fmt: skip
    others = [e for e in backbone.edges if e not in real]
    for edges, color, line, bend in (
        (others, p.muted, (0, (4, 3)), 0.25),
        (sorted(real), p.kept, "-", 0),
    ):
        nx.draw_networkx_edges(
            backbone, pos, edgelist=edges, ax=ax, edge_color=color, style=line,
            width=1.1, arrowsize=8, node_size=60, connectionstyle=f"arc3,rad={bend}",
        )  # fmt: skip
    subcommittees = [c for c in backbone if c not in top.values()]
    for nodes, shape, size in ((subcommittees, "o", 34), (top.values(), "s", 62)):
        ax.scatter(
            *zip(*(pos[c] for c in nodes), strict=True), marker=shape, s=size,
            c=p.node, edgecolors=p.surface, linewidths=1, zorder=3,
        )  # fmt: skip
    handles = [
        plt.Line2D([], [], color=p.kept, lw=1.4, label="To its own subcommittee"),
        plt.Line2D([], [], color=p.muted, lw=1.4, ls=(0, (4, 3)), label="Another edge"),
        plt.Line2D([], [], color=p.node, marker="s", ls="", label="Committee"),
        plt.Line2D([], [], color=p.node, marker="o", ms=5, ls="", label="Subcommittee"),
    ]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.02), ncols=4)
    ax.set_xlim(-1.35, 2.6 * 4 + 1.35)
    ax.set_ylim(-3.6 - 1.3, 2.3)
    ax.set_aspect("equal")
    ax.axis("off")
    return fig


@functools.cache
def _languages():
    """Clustering and p-value of every language in two or more countries."""
    B = nb.load_dataset("country_languages")
    languages = [n for n, side in B.nodes(data="bipartite") if side == 1]
    H = nb.transitivity_filter(B, languages, seed=1)
    backbone = nb.threshold_filter(H, "transitivity_pvalue", 0.05)
    passed = [n for n in languages if backbone.degree(n)]
    rows = {n: (B.degree(n), H.nodes[n]["bipartite_clustering"]) for n in languages}
    rows = {n: row for n, row in rows.items() if row[0] > 1}
    corrected = nb.threshold_filter(
        H, "transitivity_pvalue", 0.05, filter_on="nodes", mtc="bh"
    )
    # The numbers and names on the page.
    assert (backbone.size(), len(passed), len(corrected)) == (229, 52, 0)
    assert (len(rows), len(languages)) == (184, 771)
    assert {"German", "Italian"} <= set(passed)
    assert not {"English", "French", "Spanish", "Arabic"} & set(passed)
    return rows, set(passed)


def _languages_alt():
    rows, passed = _languages()
    return (
        f"Scatter plot of {len(rows)} languages: the number of countries on a "
        "logarithmic axis from 2 to about 150, and the bipartite clustering from 0 to "
        f"1. The clustering falls with the number of countries. The {len(passed)} "
        "languages that pass lie at the top for their number of countries, among them "
        "German and Italian. English, French, Spanish, Arabic and Russian lie "
        "at the bottom right and do not pass."
    )


def _languages_caption():
    rows, passed = _languages()
    return (
        f"{len(rows)} languages that are spoken in two or more countries. Blue: the "
        f"{len(passed)} that :func:`~nx_backbone.transitivity_filter` keeps. It compares "
        "a language only with languages in the same number of countries, so the limit "
        "falls from left to right."
    )


@figure("transitivity-languages", alt=_languages_alt, caption=_languages_caption)
def draw_transitivity_languages(mode):
    rows, passed = _languages()
    p = style.palette(mode)
    fig, ax = plt.subplots(figsize=(7.2, 3.9))
    wobble = np.random.default_rng(0)
    for keep, color, marker, label in (
        (False, p.node_removed, "o", "Like chance"),
        (True, p.kept, "D", "Passes"),
    ):
        some = [n for n in rows if (n in passed) == keep]
        x = np.array([rows[n][0] for n in some]) * wobble.uniform(0.96, 1.04, len(some))
        ax.scatter(
            x, [rows[n][1] for n in some], s=22 if keep else 18, marker=marker, c=color,
            edgecolors=p.surface, linewidths=0.6, label=label, zorder=3 if keep else 2,
        )  # fmt: skip
    for name in (
        "English",
        "French",
        "Spanish",
        "Arabic",
        "Russian",
        "German",
        "Italian",
    ):
        low = name in ("Arabic", "Russian")
        ax.annotate(
            name, rows[name], xytext=(0, -7 if low else 6), textcoords="offset points",
            ha="center", va="top" if low else "bottom", fontsize=8, color=p.ink,
        )  # fmt: skip
    ax.set_xscale("log")
    ax.set_xticks([2, 5, 10, 20, 50, 100], ["2", "5", "10", "20", "50", "100"])
    ax.minorticks_off()
    ax.set_xlabel("Countries in which the language is spoken")
    ax.set_ylabel("Bipartite clustering")
    ax.legend(loc="upper right")
    return fig


@functools.cache
def _similar():
    """Women and events by group, and the kept and removed edges."""
    B = nb.load_dataset("southern_women")
    H = nb.jaccard_backbone(B, sides="bipartite")
    backbone = nb.fraction_filter(H, "jaccard", 0.5, ascending=False)
    groups = [c for c in nx.connected_components(backbone) if len(c) > 1]
    # The numbers and names on the page.
    assert backbone.number_of_edges() == 44
    assert sorted(map(len, groups)) == [10, 13]
    assert not {"E8", "E9"} & set().union(*groups)
    left = next(c for c in groups if "Evelyn Jefferson" in c)
    right = next(c for c in groups if c is not left)
    rows = []
    for side in (0, 1):
        nodes = [v for v, s in B.nodes(data="bipartite") if s == side]
        place = {v: (v in right) - (v in left) for v in nodes}
        rows.append(sorted(nodes, key=lambda v: (place[v], nodes.index(v))))
    return B, backbone, rows, (left, right)


def _similar_alt():
    B, backbone, (women, events), (left, right) = _similar()
    return (
        f"The network of {len(women)} women, in a row at the top, and {len(events)} "
        f"events, in a row at the bottom, with {B.number_of_edges()} edges. The "
        f"{backbone.number_of_edges()} kept edges form two separate groups: "
        f"{len(left & set(women))} women with {len(left & set(events))} events on the "
        f"left, and {len(right & set(women))} women with {len(right & set(events))} "
        "events on the right. The nodes in the middle have only removed edges."
    )


def _similar_caption():
    B, backbone, *_ = _similar()
    return (
        f"The {backbone.number_of_edges()} of {B.number_of_edges()} edges with the most "
        "similar neighbors (blue) in ``southern_women``. The nodes are sorted by group. "
        "Gray edges are removed."
    )


@figure("similar-neighbors", alt=_similar_alt, caption=_similar_caption)
def draw_similar_neighbors(mode):
    B, backbone, (women, events), _ = _similar()
    p = style.palette(mode)
    fig, ax = plt.subplots(figsize=(7.2, 4.1))
    pos = {v: (i / (len(women) - 1), 1) for i, v in enumerate(women)}
    pos |= {v: (i / (len(events) - 1), 0) for i, v in enumerate(events)}
    for kept, color, width in ((False, p.removed, 0.7), (True, p.kept, 1.3)):
        for u, v in B.edges():
            if backbone.has_edge(u, v) == kept:
                ax.plot(
                    *zip(pos[u], pos[v], strict=True), color=color, lw=width,
                    zorder=1 + kept,
                )  # fmt: skip
    for nodes, marker in ((women, "o"), (events, "s")):
        for v in nodes:
            stays = backbone.degree(v) > 0
            ax.scatter(
                *pos[v], marker=marker, s=46, zorder=3, linewidths=1,
                c=p.node if stays else p.node_removed, edgecolors=p.surface,
            )  # fmt: skip
    for v in women:
        ax.text(
            pos[v][0], 1.05, v.split()[0], rotation=45, ha="left", va="bottom",
            fontsize=7.5, color=p.ink,
        )  # fmt: skip
    for v in events:
        ax.text(pos[v][0], -0.06, v, ha="center", va="top", fontsize=7.5, color=p.ink)
    handles = [
        plt.Line2D([], [], color=p.kept, lw=1.4, label="Kept"),
        plt.Line2D([], [], color=p.removed, lw=1.4, label="Removed"),
        plt.Line2D([], [], color=p.node, marker="o", ls="", ms=6, label="Woman"),
        plt.Line2D([], [], color=p.node, marker="s", ls="", ms=6, label="Event"),
    ]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.02), ncols=4)
    ax.set_xlim(-0.03, 1.08)
    ax.set_ylim(-0.22, 1.32)
    ax.axis("off")
    return fig
