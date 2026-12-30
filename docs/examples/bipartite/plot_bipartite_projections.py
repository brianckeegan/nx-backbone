"""
Bipartite projections and their backbones
=========================================

In the 1930s, researchers recorded which of 18 women in a Southern town attended which of
14 social events.  Nobody wrote down who was friends with whom.  To study the women, you
*project* the records onto them: two women are joined when they attended at least one
event together.  The most popular event had 14 guests.  That one evening alone joins
14 × 13 / 2 = 91 pairs, of the 153 pairs that are possible among 18 women.

Most social networks begin like this.  The records are **two-mode data**: people attend
events, legislators sponsor bills, authors write papers.  A projection of them is easy to
make and hard to read, because a single crowded event joins everyone who came.  This
tutorial works through one question on these data, which ship with NetworkX: **which
women attended together more often than you would expect by chance?**  It follows the
reasoning of Neal (2014), Neal, Domagalski & Sagan (2021) and Neal's Backbone 3.0 paper
(2026).  It goes from the raw data to a signed backbone, through edge constraints, to the
settings that match the R ``backbone`` package and a run on a large sparse matrix.

For short recipes of each call, see the how-to
tutorial :doc:`/tutorials/bipartite_backbone`.

.. admonition:: In short

   - **To start, and for large data,** use the SDSM. It has no simulation and
     :ref:`runs on sparse matrices <bp-scale>`. It is conservative: on the small Davis
     data it :ref:`keeps no pair <bp-nulls>`.
   - **If every degree must stay exact,** use the FDSM. Do not combine it with a
     multiple-testing correction unless you use enough trials or ``refine=``: its
     p-values :ref:`have a floor <bp-floor>`.
   - **Do not use the fixed models where both people and events differ in degree.**
     Each :ref:`ignores one of the two or both <bp-nulls>`.
   - **If some people could not attend some events,** pass ``prohibited=``. It
     :ref:`changes the p-values in both directions <bp-constraints>`.
   - **Do not read the raw projection as a social network.** It :ref:`links nearly
     every pair <bp-raw>`, often only through a crowded event. For data that are not
     two-mode, see :doc:`/user_guide/choosing_method`.
"""

# sphinx_gallery_thumbnail_path = "_static/example_figures/bipartite/thumbnail.png"

# %%
# Setup
# -----
#
# Every number on this page is computed when the documentation is built.
# Every figure is drawn twice, once for the light theme and once for the
# dark theme, and the page shows the one matching your theme. The plotting
# code is left out of the page and of the downloads; it is in the
# `repository
# <https://github.com/brianckeegan/nx-backbone/tree/main/docs/examples>`__.

import textwrap
import time
import warnings

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import scipy.sparse as sp
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from scipy.stats import rankdata, spearmanr

import nx_backbone as nb

# sphinx_gallery_start_ignore
# isort: split
import sys
from pathlib import Path

from nx_backbone.describe import REFERENCES


def _docs_dir():
    """The repository's ``docs/`` folder (Sphinx-Gallery runs examples there)."""
    here = Path.cwd().resolve()
    for folder in (here, *here.parents):
        if (folder / "_figures" / "style.py").is_file():
            return folder
        if (folder / "docs" / "_figures" / "style.py").is_file():
            return folder / "docs"
    raise RuntimeError("Run this example from inside the nx_backbone repository.")


DOCS = _docs_dir()
if str(DOCS) not in sys.path:
    sys.path.insert(0, str(DOCS))
from _figures import style  # noqa: E402
from _figures.tutorial import TutorialFigures  # noqa: E402

# ``figures.show(draw, name, alt=..., caption=...)`` saves the light and dark
# variants of a figure and shows the one matching your theme.
figures = TutorialFigures("bipartite")
# The reference list at the end is a reST include written next to the page.
IMAGES = DOCS / "auto_examples" / "bipartite" / "images"
IMAGES.mkdir(parents=True, exist_ok=True)

# The reference list at the end comes from the library's own bibliography,
# ``nx_backbone.describe.REFERENCES``.
REFERENCE_KEYS = [
    "benjamini1995",
    "coscia2019",
    "godard2022",
    "neal2014",
    "neal2021",
    "neal2022",
    "neal2024",
    "newman2001b",
    "yildirim2014",
    "zhou2007",
]
entries = [REFERENCES[k].text() for k in REFERENCE_KEYS]
# Backbone 3.0 is cited in the README but not (yet) in describe.REFERENCES.
entries.append(
    "Neal, Z. P. (2026). Backbone 3.0: An R package for extracting network "
    "backbones. PLoS ONE, 21(5), e0349258. "
    "https://doi.org/10.1371/journal.pone.0349258"
)
(IMAGES / "bipartite_references.inc").write_text(
    "\n".join(f"- {e}" for e in sorted(entries)) + "\n", "utf-8"
)
# sphinx_gallery_end_ignore


def bare(ax):
    """Hide the spines and tick marks of a matrix panel."""
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(length=0)


# %%
# Two-mode data
# -------------
#
# For their study *Deep South* (1941), Davis, Gardner and Gardner recorded
# which women in a Southern town attended which social events. In the language of
# the R ``backbone`` package, the women are **agents** and the events are
# **artifacts**: you want edges among agents, and artifacts are what they share.
# The data is a **bipartite graph** (edges only run between a woman and an
# event) or, equivalently, an **incidence matrix** with one row per woman, one
# column per event, and a 1 where she attended.

B = nx.davis_southern_women_graph()
women = [n for n, d in B.nodes(data=True) if d["bipartite"] == 0]
events = [n for n, d in B.nodes(data=True) if d["bipartite"] == 1]
short = {w: w.split()[0] for w in women}
A = nx.bipartite.biadjacency_matrix(B, row_order=women, column_order=events)
A = A.toarray().astype(int)
n_women, n_events = A.shape
women_degree, event_size = A.sum(axis=1), A.sum(axis=0)
print(f"{n_women} women x {n_events} events, {A.sum()} attendances")
print(f"events per woman: {women_degree.min()} to {women_degree.max()}")
print(f"women per event:  {event_size.min()} to {event_size.max()}")


# sphinx_gallery_start_ignore
def draw_incidence(mode):
    p = style.palette(mode)
    fig, (ax, gx) = plt.subplots(
        1, 2, figsize=(8.4, 5.0), gridspec_kw={"width_ratios": [1.2, 1]}
    )
    ax.pcolormesh(
        A,
        cmap=ListedColormap([p.hairline, p.kept]),
        vmin=0,
        vmax=1,
        edgecolors=p.surface,
        linewidth=1.2,
    )
    ax.set_xlim(0, n_events + 1.6)
    ax.set_ylim(n_women + 1.4, -0.1)
    ax.set_aspect("equal")
    ax.set_xticks(np.arange(n_events) + 0.5, events, rotation=90)
    ax.set_yticks(np.arange(n_women) + 0.5, [short[w] for w in women])
    ax.xaxis.tick_top()
    bare(ax)
    for i, d in enumerate(women_degree):
        ax.text(n_events + 0.3, i + 0.5, d, va="center", color=p.muted, fontsize=7.5)
    for k, d in enumerate(event_size):
        ax.text(
            k + 0.5,
            n_women + 0.4,
            d,
            ha="center",
            va="top",
            color=p.muted,
            fontsize=7.5,
        )
    ax.text(
        n_events + 0.3, n_women + 0.4, "totals", va="top", color=p.muted, fontsize=7.5
    )
    ax.set_title("Incidence matrix (blue: attended)", pad=28)

    y_w = 1 - np.arange(n_women) / (n_women - 1)
    y_e = 1 - np.arange(n_events) / (n_events - 1)
    pos = {w: (0.0, y) for w, y in zip(women, y_w)}
    pos |= {e: (1.0, y) for e, y in zip(events, y_e)}
    for u, v in B.edges():
        (x0, y0), (x1, y1) = pos[u], pos[v]
        gx.plot([x0, x1], [y0, y1], color=p.muted, lw=0.45, alpha=0.6, zorder=1)
    gx.scatter(
        [0.0] * n_women,
        y_w,
        s=36,
        c=p.node,
        edgecolors=p.surface,
        linewidths=1.2,
        zorder=3,
    )
    gx.scatter(
        [1.0] * n_events,
        y_e,
        s=36,
        marker="s",
        c=p.categorical[1],
        edgecolors=p.surface,
        linewidths=1.2,
        zorder=3,
    )
    for w, y in zip(women, y_w):
        gx.text(-0.06, y, short[w], ha="right", va="center", fontsize=7.5)
    for e, y in zip(events, y_e):
        gx.text(1.06, y, e, ha="left", va="center", fontsize=7.5)
    gx.set_xlim(-0.55, 1.3)
    gx.set_ylim(-0.12, 1.04)
    gx.set_axis_off()
    gx.set_title("Bipartite graph")
    marker = {"linestyle": "", "markersize": 6.5, "markeredgecolor": p.surface}
    gx.legend(
        handles=[
            Line2D(
                [],
                [],
                marker="o",
                markerfacecolor=p.node,
                label="Woman (agent)",
                **marker,
            ),
            Line2D(
                [],
                [],
                marker="s",
                markerfacecolor=p.categorical[1],
                label="Event (artifact)",
                **marker,
            ),
        ],
        loc="upper center",
        bbox_to_anchor=(0.5, 0.0),
        ncols=2,
    )
    return fig


figures.show(
    draw_incidence,
    "incidence",
    alt=(
        f"Left: an {n_women} by {n_events} grid, women as rows and events as "
        "columns, with a blue cell where a woman attended an event and row and "
        "column totals in the margins. Right: the same data as a bipartite "
        "graph with women as circles on the left, events as squares on the "
        "right, and a line for each attendance."
    ),
    caption=(
        "The Davis Southern Women data as an incidence matrix and as a "
        "bipartite graph. The margins give each woman's number of events and "
        "each event's number of women."
    ),
)
# sphinx_gallery_end_ignore

# %%
# .. _bp-raw:
#
# Why the raw projection overstates ties
# ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
#
# Project the matrix onto the women. The **co-occurrence** of two women is the number
# of events that both attended. (In matrix terms, these are the entries of :math:`A
# A^\top`.) The simplest projection joins every pair with a co-occurrence of at least
# one.
#
# The margins of the matrix, its row and column sums, show what is wrong with that. A
# few events drew most of the women, and a woman who goes out a lot shares events with
# nearly everyone. Neither says anything about whom she *chose* to spend time with.

C = A @ A.T
pairs = [(i, j) for i in range(n_women) for j in range(i + 1, n_women)]
k_obs = np.array([C[i, j] for i, j in pairs])
S = nb.simple_projection(B, women)
largest = int(np.argmax(event_size))
crowded = event_size >= n_women / 2
only_crowded = sum(
    1 for i, j in pairs if C[i, j] > 0 and not (A[i] & A[j] & ~crowded).any()
)
print(f"{len(pairs)} pairs of women; {S.number_of_edges()} co-attend at least once")
print(f"projection density: {nx.density(S):.2f}")
print(
    f"{events[largest]} alone ({event_size[largest]} women) links "
    f"{event_size[largest] * (event_size[largest] - 1) // 2} pairs"
)
print(f"pairs whose shared events all drew at least half the women: {only_crowded}")

# %%
# Nearly every pair is joined, and many of these edges rest only on crowded events. A
# **backbone** keeps the edges that are stronger than expected. To extract one, you
# have to decide two things: how much a shared event counts, and what "expected"
# means.
#
# Projection weights
# ------------------
#
# The **projection weight** says how much a shared artifact counts. Coscia &
# Rossi (2019) compare four weightings built from the shared events :math:`z`
# of two women :math:`u` and :math:`v`, where :math:`d(\cdot)` is a degree:
#
# - **simple**: the co-occurrence, :math:`|\Gamma(u) \cap \Gamma(v)|`;
# - **hyperbolic**: :math:`\sum_z 1/d(z)`, so a small event counts for more
#   than a crowded one; Newman's (2001) collaboration weight uses
#   :math:`1/(d(z) - 1)` instead;
# - **ProbS** (Zhou et al., 2007): the probability that a two-step random walk
#   from :math:`u` (to an event, then to a woman) ends at :math:`v`, averaged
#   over both directions;
# - **YCN** (Yildirim & Coscia, 2014): the stationary flow of that random
#   walk.
#
# The formulas and calls are in the :doc:`how-to tutorial
# </tutorials/bipartite_backbone>`; the table shows what they do to the data.

PROJECTIONS = [
    ("simple", "Simple"),
    ("hyper", "Hyperbolic"),
    ("newman", "Newman"),
    ("probs", "ProbS"),
    ("ycn", "YCN"),
]
weights = {
    key: nx.to_numpy_array(
        nb.bipartite_projection(B, women, method=key), nodelist=women, weight="weight"
    )
    for key, _ in PROJECTIONS
}
w_pairs = {key: np.array([W[i, j] for i, j in pairs]) for key, W in weights.items()}
strongest = {key: pairs[int(np.argmax(w))] for key, w in w_pairs.items()}


def pair_name(ij):
    return f"{short[women[ij[0]]]}–{short[women[ij[1]]]}"


watch = sorted({strongest["simple"], strongest["hyper"]})
co = k_obs > 0
print(
    f"{'weighting':<11} {'strongest pair':<18} {'Spearman vs simple':>18}  ranks of",
    end=" ",
)
print(", ".join(pair_name(ij) for ij in watch))
for key, label in PROJECTIONS:
    rank = rankdata(-w_pairs[key], method="min")
    rho = spearmanr(w_pairs[key][co], w_pairs["simple"][co]).statistic
    ranks = ", ".join(str(int(rank[pairs.index(ij)])) for ij in watch)
    print(f"{label:<11} {pair_name(strongest[key]):<18} {rho:>18.2f}  {ranks}")


# sphinx_gallery_start_ignore
def draw_projections(mode):
    p = style.palette(mode)
    cmap = style.sequential_cmap(mode).with_extremes(bad=p.hairline)
    fig, axes = plt.subplots(2, 3, figsize=(8.4, 6.2))
    mesh = None
    for ax, (key, label) in zip(axes.flat, PROJECTIONS):
        W = weights[key]
        Z = np.ma.masked_equal(W / W.max(), 0.0)
        mesh = ax.pcolormesh(
            Z, cmap=cmap, vmin=0, vmax=1, edgecolors=p.surface, linewidth=0.4
        )
        ax.set_ylim(n_women, 0)
        ax.set_aspect("equal")
        ax.set_xticks([])
        if ax in axes[:, 0]:
            ax.set_yticks(
                np.arange(n_women) + 0.5, [short[w] for w in women], fontsize=6.5
            )
        else:
            ax.set_yticks([])
        bare(ax)
        ax.set_title(label, pad=14)
        ax.annotate(
            f"strongest: {pair_name(strongest[key])}",
            xy=(0, 1),
            xycoords="axes fraction",
            xytext=(0, 3),
            textcoords="offset points",
            color=p.muted,
            fontsize=7.5,
        )
    key_ax = axes.flat[-1]
    key_ax.set_axis_off()
    cax = key_ax.inset_axes([0.08, 0.62, 0.84, 0.07])
    bar = fig.colorbar(mesh, cax=cax, orientation="horizontal")
    bar.outline.set_visible(False)
    bar.set_label("weight ÷ the panel's largest weight", color=p.ink, fontsize=8)
    key_ax.text(
        0.08,
        0.38,
        "Rows and columns: the women,\nin the order of the incidence matrix.\n"
        "Blank cells: the pair never co-attends\n(and the diagonal).",
        transform=key_ax.transAxes,
        va="top",
        color=p.muted,
        fontsize=8,
    )
    fig.tight_layout()
    return fig


figures.show(
    draw_projections,
    "projections",
    alt=(
        "Five matrices of pair weights for the women, one per weighting: "
        "simple, hyperbolic, Newman, ProbS and YCN, each scaled to its own "
        "largest weight on a one-hue blue scale. The hyperbolic, Newman "
        "and YCN panels look alike; ProbS emphasizes pairs of women who "
        "attended few events."
    ),
    caption=(
        "The same co-attendance data under five projection weights. Stronger "
        "edges are at the high end of the color scale; each panel's strongest "
        "pair is named above "
        "it. The table above lists the rank of the simple and hyperbolic "
        "strongest pairs under each weighting."
    ),
)
# sphinx_gallery_end_ignore

# %%
# The weightings change *which* edges look strongest. A pair that shares many crowded
# events leads the simple projection and drops under the hyperbolic weight, because a
# shared dinner for three says more than a shared ball. But none of the weightings
# shows whether an edge is stronger than chance. For that, a test compares each
# co-occurrence with the values it would take under a null model of the incidence
# matrix. In ``nx-backbone`` the projection weight is only what the returned edges
# carry (``projection=``); the test always uses the co-occurrence counts.
#
# .. _bp-nulls:
#
# Null models
# -----------
#
# Two women attended seven events together. If each went to eight of the 14 events,
# and to the popular ones, seven may be what you expect. If each went to eight of a
# thousand, seven is astonishing. So "expected" depends on how often each woman went
# out and how popular each event was.
#
# A **null model** makes this precise. It is a collection of random incidence matrices
# that keep some features of the observed one, such as the number of events of each
# woman. For each pair of women, look at how often they co-occur across all these
# random matrices. The **p-value** is the share in which they co-occur at least as
# often as they really did. Neal, Domagalski & Sagan (2021) compare five such models
# by what they hold fixed:
#
# =====================  ===================  ======================  ===============
# Model                  Women's degrees      Events' sizes           How
# =====================  ===================  ======================  ===============
# Fixed fill (FFM)       free                 free                    only the number of 1s is fixed
# Fixed row (FRM)        exact                free                    exact (hypergeometric)
# Fixed column (FCM)     free                 exact                   exact (Poisson-binomial)
# SDSM                   on average           on average              analytic (Poisson-binomial)
# FDSM                   exact                exact                   Monte Carlo
# =====================  ===================  ======================  ===============
#
# The **fixed degree sequence model** (FDSM) is the one you would probably invent
# yourself: shuffle who went where, but let every woman attend as many events as she
# did, and every event have as many guests as it had. It has no formula. Its p-values
# come from drawing many such matrices, by swapping entries again and again (a
# curveball Markov chain; Godard & Neal, 2022), which is slow.
#
# The **stochastic degree sequence model** (SDSM; Neal, 2014) gives up exactness for
# speed. Every cell of the matrix becomes an independent coin flip. The coins are
# biased so that each woman attends as many events, and each event has as many guests,
# as in the data *on average*. The probabilities come from the bipartite configuration
# model (:func:`~nx_backbone.bicm`). A co-occurrence is then a sum of independent coin
# flips, whose distribution can be computed without any simulation.
#
# Neal et al. found the BiCM probabilities both the fastest and the most accurate of
# the methods they tried, and the SDSM "a statistically conservative but close
# approximation" of the FDSM. They recommend the SDSM when the FDSM is impractical.
# The Backbone 3.0 paper calls the trade of efficiency for power the main
# consideration between the two, makes the SDSM R's default, and advises against the
# three fixed models, which "are known to perform worse".
#
# The next table compares the five on Davis, with the FDSM as the reference.

FDSM_TRIALS = 1000
t0 = time.perf_counter()
H_fdsm = nb.fdsm(B, women, trials=FDSM_TRIALS, seed=42)
seconds = {"FDSM": time.perf_counter() - t0}
scored = {"FDSM": (H_fdsm, "fdsm_pvalue")}
for label, func in [
    ("SDSM", nb.sdsm),
    ("Fixed fill", nb.fixedfill),
    ("Fixed row", nb.fixedrow),
    ("Fixed column", nb.fixedcol),
]:
    t0 = time.perf_counter()
    # The fixed models threshold at alpha themselves; alpha=1 keeps every
    # pair with p < 1, and the pairs left out have p = 1 exactly.
    H = func(B, women) if label == "SDSM" else func(B, women, alpha=1.0)
    seconds[label] = time.perf_counter() - t0
    scored[label] = (H, f"{func.__name__}_pvalue")


def pvalues(H, attr):
    """P-values of every pair, in ``pairs`` order (1 for pairs not returned)."""
    out = np.ones(len(pairs))
    for n, (i, j) in enumerate(pairs):
        if H.has_edge(women[i], women[j]):
            out[n] = H.edges[women[i], women[j]][attr]
    return out


pv = {label: pvalues(H, attr) for label, (H, attr) in scored.items()}
ALPHA = 0.05
kept = {label: set(np.flatnonzero(p < ALPHA)) for label, p in pv.items()}
print(f"{'model':<13} {'kept at 0.05':>12} {'shared with FDSM':>17} {'seconds':>8}")
for label in pv:
    shared = len(kept[label] & kept["FDSM"])
    print(f"{label:<13} {len(kept[label]):>12} {shared:>17} {seconds[label]:>8.3f}")


# sphinx_gallery_start_ignore
def draw_nulls(mode):
    p = style.palette(mode)
    others = [label for label in pv if label != "FDSM"]
    lo = min(v[v > 0].min() for v in pv.values()) / 1.8
    fig, axes = plt.subplots(2, 2, figsize=(7.0, 6.6), sharex=True, sharey=True)
    for ax, label in zip(axes.flat, others):
        ax.plot([lo, 1.4], [lo, 1.4], color=p.muted, lw=0.75, zorder=1)
        ax.axhline(ALPHA, color=p.muted, lw=0.6, ls=(0, (2, 2)), zorder=1)
        ax.axvline(ALPHA, color=p.muted, lw=0.6, ls=(0, (2, 2)), zorder=1)
        ax.scatter(
            pv["FDSM"],
            pv[label],
            s=18,
            c=p.kept,
            edgecolors=p.surface,
            linewidths=0.6,
            zorder=2,
        )
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(lo, 1.4)
        ax.set_ylim(lo, 1.4)
        ax.set_title(label, pad=14)
        shared = len(kept[label] & kept["FDSM"])
        ax.annotate(
            f"keeps {len(kept[label])} pairs, {shared} of them kept by FDSM",
            xy=(0, 1),
            xycoords="axes fraction",
            xytext=(0, 3),
            textcoords="offset points",
            color=p.muted,
            fontsize=7.5,
        )
        ax.text(lo * 1.15, ALPHA * 1.15, "α = 0.05", color=p.muted, fontsize=7.5)
    for ax in axes[1]:
        ax.set_xlabel(f"FDSM p-value ({FDSM_TRIALS} samples)")
    for ax in axes[:, 0]:
        ax.set_ylabel("p-value under the model")
    fig.tight_layout()
    return fig


figures.show(
    draw_nulls,
    "nulls",
    alt=(
        "Four log-log scatter plots, one per model (SDSM, fixed fill, fixed "
        "row, fixed column), each with one dot per pair of women: FDSM p-value "
        "across, the model's p-value up, a diagonal line of agreement and "
        f"dotted lines at {ALPHA}. SDSM dots follow the diagonal from above and "
        "fixed row dots follow it closely; fixed fill and fixed column dots "
        "scatter widely."
    ),
    caption=(
        "Each pair of women's p-value under four null models against its FDSM "
        "p-value. Dots above the diagonal are more conservative than the "
        "FDSM; the bottom-left quadrant holds pairs both models keep at "
        f"alpha = {ALPHA}. The counts above each panel match the table printed "
        "above."
    ),
)
# sphinx_gallery_end_ignore

# %%
# The SDSM tracks the FDSM closely but sits above it. On a matrix this small it keeps
# no pair at :math:`\alpha = 0.05`, an example of what Neal et al. call
# "conservative": it would rather miss a pair than keep a wrong one. The other three
# leave something out. The fixed fill and fixed column models ignore how often each
# woman went out, so they favor the women who went out more. The fixed row model
# ignores how popular each event was, so a shared crowded event counts as much as a
# shared small one.
#
# Exact tails and the refined normal approximation
# ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
#
# Under the SDSM a co-occurrence follows a **Poisson-binomial** distribution
# (a sum of independent coin flips with different probabilities). R
# ``backbone`` evaluates its tail with the refined normal approximation (RNA);
# ``nx-backbone`` computes it exactly by convolution
# (``pvalue_method="auto"``, the default), and uses the RNA when you ask for
# it with ``pvalue_method="rna"``. On Davis the difference is small but
# visible (see *Matching R* below):

H_rna = nb.sdsm(B, women, pvalue_method="rna")
p_exact, p_rna = pv["SDSM"], pvalues(H_rna, "sdsm_pvalue")
print(f"smallest p-value: exact {p_exact.min():.4f}, RNA {p_rna.min():.4f}")
print(
    f"largest difference over co-attending pairs: {np.abs(p_exact - p_rna)[co].max():.4f}"
)

# %%
# .. _bp-floor:
#
# Monte Carlo resolution: the FDSM p-value floor
# ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
#
# The FDSM draws a number of random matrices, its ``trials``, and counts in how many
# of them a pair co-occurs at least as often as in the data. The p-value is
# :math:`(\text{count} + 1) / (\text{trials} + 1)`. If you draw 1,000 matrices and
# none of them reaches the observed value, the p-value is 1/1001, or about 0.001. It
# cannot be smaller, however unusual the pair is. This smallest value is the
# **floor**.
#
# The floor matters as soon as you correct for multiple testing. With :math:`m` pairs,
# Bonferroni and Holm need a p-value below :math:`\alpha / m`. For the 153 pairs of
# women that is 0.05/153, or about 0.0003, which 1,000 trials cannot give. In general,
# with fewer than about :math:`m / \alpha` trials *no pair can pass, whatever the
# data*.
#
# The example plants a group of agents who share a block of artifacts in an
# otherwise random incidence matrix, and scores it with more and more trials.
# :func:`~nx_backbone.fdsm` records its resolution: the graph holds the number
# of trials (``"fdsm_trials"``) and the floor (``"fdsm_pvalue_floor"``), and
# each pair has its Monte Carlo standard error (``"fdsm_pvalue_se"``) and a
# 95% upper confidence bound on its exact p-value (``"fdsm_pvalue_upper"``).

rng = np.random.default_rng(2)
R = (rng.random((48, 80)) < 0.08).astype(np.int8)
R[:8, :20] = rng.random((8, 20)) < 0.95
m = R.shape[0] * (R.shape[0] - 1) // 2
H_sdsm_R = nb.sdsm(R)
sdsm_min = min(d["sdsm_pvalue"] for *_, d in H_sdsm_R.edges(data=True))
print(
    f"{R.shape[0]} agents x {R.shape[1]} artifacts, m = {m} pairs, alpha/m = {ALPHA / m:.1e}"
)
print(f"smallest SDSM p-value: {sdsm_min:.1e}")
print(
    f"{'trials':>7} {'floor':>9} {'smallest p':>11} {'pairs at floor':>15} "
    f"{'SE':>9} {'95% upper':>10} {'seconds':>8}"
)
floor_rows = []
for trials in (10, 40, 160, 640):
    t0 = time.perf_counter()
    H_fdsm_R = nb.fdsm(R, trials=trials, seed=7)
    elapsed = time.perf_counter() - t0
    floor = H_fdsm_R.graph["fdsm_pvalue_floor"]
    best = min(
        (d for *_, d in H_fdsm_R.edges(data=True)), key=lambda d: d["fdsm_pvalue"]
    )
    at_floor = sum(p == floor for *_, p in H_fdsm_R.edges(data="fdsm_pvalue"))
    floor_rows.append((trials, best["fdsm_pvalue"], at_floor))
    print(
        f"{trials:>7} {floor:>9.1e} {best['fdsm_pvalue']:>11.1e} {at_floor:>15} "
        f"{best['fdsm_pvalue_se']:>9.1e} {best['fdsm_pvalue_upper']:>10.1e} {elapsed:>8.2f}"
    )

# %%
# For the pairs at the floor, all you know is that the p-value is small. Their
# standard error is as large as the p-value itself, and the upper bound is about three
# times the floor. Correcting for the :math:`m` tests then keeps nothing, and
# :func:`~nx_backbone.threshold_filter` (like
# :func:`~nx_backbone.backbone_from_projection`) warns when the floor alone rules
# significance out, with the number of trials it would take:

print(f"kept at alpha = {ALPHA} after correcting for {m} tests ({trials} trials):")
floor_warnings = {}
for mtc in ("holm", "bh"):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        n_fdsm = nb.threshold_filter(
            H_fdsm_R, "fdsm_pvalue", ALPHA, mtc=mtc
        ).number_of_edges()
    floor_warnings[mtc] = [str(w.message) for w in caught]
    n_sdsm = nb.threshold_filter(
        H_sdsm_R, "sdsm_pvalue", ALPHA, mtc=mtc
    ).number_of_edges()
    warned = "warns" if floor_warnings[mtc] else "no warning"
    print(f"  {mtc:<5} FDSM {n_fdsm:>3} ({warned})   SDSM {n_sdsm:>3}")
print()
print(textwrap.fill(floor_warnings["holm"][0], 79))

# sphinx_gallery_start_ignore
# The figure marks the trials the warning asks for.
from nx_backbone._montecarlo import trials_needed  # noqa: E402

needed = trials_needed(m, ALPHA, "holm")
assert floor_warnings["holm"] and not floor_warnings["bh"]
assert f"trials={needed} " in floor_warnings["holm"][0]
assert all(p == 1 / (t + 1) and n > 1 for t, p, n in floor_rows)
# "SE as large as the p-value", "upper bound about three times the floor"
assert np.isclose(best["fdsm_pvalue_se"], floor)
assert 2.5 < best["fdsm_pvalue_upper"] / floor < 3.5
# sphinx_gallery_end_ignore


# sphinx_gallery_start_ignore
def draw_floor(mode):
    p = style.palette(mode)
    fdsm_color, sdsm_color = style.categorical(2, mode)
    fig, ax = plt.subplots(figsize=(6.6, 4.0))
    x = np.geomspace(10, needed * 3, 200)
    ax.plot(x, 1 / (x + 1), color=p.muted, lw=1.0, label="floor 1/(trials + 1)")
    ax.axhline(
        ALPHA / m,
        color=p.ink,
        lw=0.75,
        ls=(0, (4, 2)),
        label="Bonferroni and Holm need p < α/m",
    )
    ax.axhline(
        sdsm_min, color=sdsm_color, lw=1.5, label="smallest SDSM p-value (no floor)"
    )
    t_runs = [r[0] for r in floor_rows]
    ax.plot(
        t_runs,
        [r[1] for r in floor_rows],
        marker="o",
        color=fdsm_color,
        markeredgecolor=p.surface,
        label="smallest FDSM p-value",
    )
    for t, pmin, n in floor_rows:
        ax.annotate(
            f"{n} pairs\nat floor",
            (t, pmin),
            xytext=(6, 4),
            textcoords="offset points",
            fontsize=7,
            color=p.muted,
        )
    ax.plot([needed], [ALPHA / m], marker="o", color=p.ink, markersize=4, linestyle="")
    ax.annotate(
        f"≈ {needed:,} trials",
        (needed, ALPHA / m),
        xytext=(-4, 6),
        textcoords="offset points",
        ha="right",
        fontsize=7.5,
        color=p.ink,
    )
    ax.text(12, sdsm_min * 1.25, "SDSM", fontsize=7.5, color=p.ink)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_ylim(top=0.6)
    ax.set_xlabel("FDSM trials")
    ax.set_ylabel("p-value")
    ax.grid(True, which="major")
    ax.set_title("No FDSM p-value can go below 1/(trials + 1)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncols=2)
    return fig


figures.show(
    draw_floor,
    "floor",
    alt=(
        f"Log-log line chart of p-value against FDSM trials for a {R.shape[0]} "
        f"by {R.shape[1]} planted-block matrix. The smallest FDSM p-value is "
        "on the falling floor line 1/(trials + 1) at every trial "
        "count. A horizontal dashed line marks alpha/m, which the floor only "
        f"reaches at about {needed:,} trials; a horizontal orange line marks "
        "the smallest SDSM p-value."
    ),
    caption=(
        "The FDSM p-value floor on a planted-block matrix. Every run's "
        "smallest p-value is the floor itself, shared by the pairs labeled. "
        "With fewer trials than marked on the alpha/m line, Bonferroni and "
        "Holm cannot keep any pair."
    ),
)
# sphinx_gallery_end_ignore

# %%
# The FDSM's smallest p-value is never a measurement here: it is the floor, shared by
# a whole group of pairs at once, so a family-wise correction keeps nothing. The BH
# correction behaves differently, and not better. It compares the :math:`k`-th
# smallest p-value with :math:`k\alpha/m`, so it keeps the pairs tied at the floor all
# together or not at all. Which of the two happens depends on how many pairs are tied,
# not on how strong each pair is. BH does not warn, because enough ties could pass.
#
# You have three ways out. You can run enough trials, but the warning's count only
# lets the floor drop below :math:`\alpha/m`, and resolving the pairs near it takes
# about a hundred times more. You can refine the pairs at the floor, as below. Or you
# can use the SDSM, whose p-values come from a formula and have no floor.
#
# Refining the pairs at the floor
# ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
#
# Waiting for an event with a probability of one in a million takes about a million
# trials. Going there in small steps takes far fewer. Among random matrices in which a
# pair co-occurs five times, it is not rare to find one with six, and among those one
# with seven. Multiply the shares of all the steps, and you have the small
# probability. This is what ``refine="splitting"`` does (adaptive multilevel
# splitting) for every pair whose Monte Carlo count is at most 2, which includes all
# the pairs at the floor. Its cost grows with :math:`\log(1/p)` instead of
# :math:`1/p`. Here it works with 200 random matrices at a time, called particles,
# instead of the default 1,000, to keep the page quick to build.

t0 = time.perf_counter()
H_refined = nb.fdsm(R, trials=trials, seed=7, refine="splitting", refine_particles=200)
elapsed = time.perf_counter() - t0
refined = sorted(
    ((u, v, d) for u, v, d in H_refined.edges(data=True) if d["fdsm_refined"]),
    key=lambda e: e[2]["fdsm_pvalue"],
)
print(
    f"{H_refined.graph['fdsm_refined_pairs']} pairs refined in {elapsed:.0f} s "
    f"(floor {floor:.1e}, alpha/m = {ALPHA / m:.1e})"
)
print(f"{'pair':>8} {'refined p':>10} {'SE':>9} {'95% upper':>10} {'SDSM p':>9}")
for u, v, d in refined[:3] + refined[-2:]:
    print(
        f"{f'{u}-{v}':>8} {d['fdsm_pvalue']:>10.1e} {d['fdsm_pvalue_se']:>9.1e} "
        f"{d['fdsm_pvalue_upper']:>10.1e} {H_sdsm_R.edges[u, v]['sdsm_pvalue']:>9.1e}"
    )
refined_kept = {}
for mtc in ("holm", "bh"):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        refined_kept[mtc] = nb.threshold_filter(
            H_refined, "fdsm_pvalue", ALPHA, mtc=mtc
        ).number_of_edges()
    assert not [w for w in caught if "no pair can be significant" in str(w.message)]
    n_sdsm = nb.threshold_filter(
        H_sdsm_R, "sdsm_pvalue", ALPHA, mtc=mtc
    ).number_of_edges()
    print(f"  {mtc:<5} refined FDSM keeps {refined_kept[mtc]:>3}   SDSM {n_sdsm:>3}")

# sphinx_gallery_start_ignore
block_pairs = {(u, v) for u in range(8) for v in range(u + 1, 8)}
refined_pairs = {(min(u, v), max(u, v)) for u, v, _ in refined}
assert block_pairs <= refined_pairs
assert all(d["fdsm_pvalue"] < floor for u, v, d in refined if (u, v) in block_pairs)
assert refined[0][2]["fdsm_pvalue"] < ALPHA / m
# "most of them far below alpha/m, so Holm keeps those"
below = sum(
    d["fdsm_pvalue"] < ALPHA / m for u, v, d in refined if (u, v) in block_pairs
)
assert 2 * below > len(block_pairs) and refined_kept["holm"] >= below // 2
# "far below SDSM's" for the planted pairs
assert all(
    d["fdsm_pvalue_upper"] < H_sdsm_R.edges[u, v]["sdsm_pvalue"]
    for u, v, d in refined
    if (u, v) in block_pairs
)
# sphinx_gallery_end_ignore

# %%
# The planted pairs now have p-values below the floor, most of them far below
# :math:`\alpha/m`, so Holm keeps those. They are also far below the SDSM's, because
# the two null models differ most in the extremes. The SDSM fixes the degrees only on
# average, so in some of its random matrices two agents have more artifacts than they
# really had, and then they easily share many. In the FDSM every degree is exact, and
# there is no such room. Each refined pair needs its own run, so refinement suits the
# tens or hundreds of pairs at the floor, not all :math:`m` pairs.
#
# Signed backbones of the projection
# ----------------------------------
#
# So far each test was **one-tailed**: it checks whether two women co-attend
# *more* than expected. A **two-tailed** test also finds pairs who co-attend
# significantly *less* than expected, women who seem to avoid each other's
# events. With ``signed=True`` the stored p-value is two-sided and each edge
# gets a ``"sign"``: ``+1`` for a significantly strong edge, ``-1`` for a
# significantly weak one. A pair that never co-attends can still be
# significantly weak, so a signed backbone can contain edges the projection
# does not.

H_signed = nb.fdsm(B, women, trials=FDSM_TRIALS, seed=42, signed=True)
signed_bb = nb.threshold_filter(H_signed, "fdsm_pvalue", ALPHA)
sign = np.zeros((n_women, n_women), dtype=int)
idx = {w: i for i, w in enumerate(women)}
for u, v, d in signed_bb.edges(data=True):
    sign[idx[u], idx[v]] = sign[idx[v], idx[u]] = d["sign"]
n_pos = int((sign > 0).sum() // 2)
n_neg = int((sign < 0).sum() // 2)
print(
    f"signed FDSM backbone at alpha = {ALPHA}: {n_pos} positive, {n_neg} negative ties"
)
print(f"{'pair':<22} {'co-attend':>9} {'sign':>5} {'p':>7}")
for u, v, d in sorted(
    signed_bb.edges(data=True), key=lambda e: (-e[2]["sign"], e[2]["fdsm_pvalue"])
):
    print(
        f"{short[u] + '–' + short[v]:<22} {C[idx[u], idx[v]]:>9} {d['sign']:>+5} {d['fdsm_pvalue']:>7.3f}"
    )
# sphinx_gallery_start_ignore
pos_layout = style.layout(S, "davis_women", weight="weight")


def draw_signed(mode):
    p = style.palette(mode)
    fig, (ax, gx) = plt.subplots(
        1, 2, figsize=(8.4, 4.6), gridspec_kw={"width_ratios": [1, 1.05]}
    )
    ax.pcolormesh(
        sign,
        cmap=ListedColormap([p.negative, p.hairline, p.positive]),
        vmin=-1.5,
        vmax=1.5,
        edgecolors=p.surface,
        linewidth=0.8,
    )
    for i in range(n_women):
        for j in range(n_women):
            if sign[i, j]:
                ax.text(
                    j + 0.5,
                    i + 0.52,
                    "+" if sign[i, j] > 0 else "−",
                    ha="center",
                    va="center",
                    color=p.surface,
                    fontsize=8,
                    fontweight="bold",
                )
    ax.set_ylim(n_women, 0)
    ax.set_aspect("equal")
    ax.set_xticks(
        np.arange(n_women) + 0.5, [short[w] for w in women], rotation=90, fontsize=7
    )
    ax.set_yticks(np.arange(n_women) + 0.5, [short[w] for w in women], fontsize=7)
    bare(ax)
    ax.set_title("Sign of each significant pair")

    counts = style.draw_backbone(
        gx, H_signed, signed_bb, pos_layout, mode=mode, sign="sign"
    )
    for w, (x, y) in pos_layout.items():
        gx.annotate(
            short[w],
            (x, y),
            xytext=(0, 5),
            textcoords="offset points",
            ha="center",
            fontsize=6.5,
        )
    gx.set_title("Signed backbone over all tested pairs", pad=16)
    gx.annotate(
        counts.short,
        xy=(0, 1),
        xycoords="axes fraction",
        xytext=(0, 6),
        textcoords="offset points",
        va="bottom",
        color=p.muted,
        fontsize=7.5,
    )
    fig.tight_layout()
    return fig


figures.show(
    draw_signed,
    "signed",
    thumbnail=True,
    alt=(
        f"Left: an {n_women} by {n_women} matrix of the women with {n_pos} "
        f"pairs marked + on blue (significantly strong) and {n_neg} pairs "
        "marked − on red (significantly weak). Right: the same edges drawn as "
        "a network over faint lines for every tested pair, positive edges solid "
        "blue and negative edges dashed red."
    ),
    caption=(
        f"A signed FDSM backbone of the Davis projection at alpha = {ALPHA} "
        "(two-sided). Positive edges are blue with a + (solid lines); negative "
        "edges are red with a − (dashed lines)."
    ),
)
# sphinx_gallery_end_ignore

# %%
# The negative edges mark women who move in different circles. A one-tailed
# backbone would show only the strong edges within each circle. Signed
# backbones are available for :func:`~nx_backbone.sdsm`,
# :func:`~nx_backbone.fdsm` and the three fixed models, and through
# :func:`~nx_backbone.backbone_from_projection` with ``signed=True``.
#
# .. _bp-constraints:
#
# SDSM-EC: when some cells cannot vary
# ------------------------------------
#
# Every null model so far lets any woman attend any event. In real data, some of that
# is impossible. A person who joined an organization in May could not attend its
# meetings in March, and a host had to attend her own party. These cells of the matrix
# are **structural zeros** and **ones**: they say nothing about choice. Treating them
# as free makes the null model wrong. The **SDSM with edge constraints** (SDSM-EC;
# Neal & Neal, 2024) fixes them: ``prohibited`` cells have null probability 0 and
# ``required`` cells have probability 1, and the BiCM is fitted on the remaining
# cells.
#
# Suppose, as a thought experiment, that the women who first appear at the
# largest event or later had only then arrived in town, so they *could not*
# have attended anything earlier, and that the first two women on the list who
# attended the largest event hosted it, so they *had to* be there.

first_event = {w: min(events.index(e) for e in B[w]) for w in women}
host_event = events[largest]
late = [w for w in women if first_event[w] >= largest]
hosts = [w for w in women if B.has_edge(w, host_event)][:2]
prohibited = [(w, events[k]) for w in late for k in range(largest)]
required = [(w, host_event) for w in hosts]
print("arrived late:", ", ".join(short[w] for w in late))
print(f"hosts of {host_event}:", ", ".join(short[w] for w in hosts))
print(f"{len(prohibited)} prohibited and {len(required)} required cells")

H_ec = nb.sdsm(B, women, prohibited=prohibited, required=required)
p_ec = pvalues(H_ec, "sdsm_pvalue")
involves_late = np.array([women[i] in late or women[j] in late for i, j in pairs])
change = p_ec - p_exact
print(f"{'pair':<20} {'SDSM p':>7} {'SDSM-EC p':>10}")
for n in np.argsort(-np.abs(change))[:6]:
    print(f"{pair_name(pairs[n]):<20} {p_exact[n]:>7.3f} {p_ec[n]:>10.3f}")
print(f"smallest p-value: SDSM {p_exact.min():.3f}, SDSM-EC {p_ec.min():.3f}", end=" ")
print(f"({pair_name(pairs[int(np.argmin(p_ec))])})")


# sphinx_gallery_start_ignore
def draw_constraints(mode):
    p = style.palette(mode)
    late_color, other_color = style.categorical(2, mode)
    fig, (ax, sx) = plt.subplots(
        1, 2, figsize=(8.4, 4.4), gridspec_kw={"width_ratios": [1, 1.05]}
    )
    ax.pcolormesh(
        A,
        cmap=ListedColormap([p.hairline, p.kept]),
        vmin=0,
        vmax=1,
        edgecolors=p.surface,
        linewidth=1.0,
    )
    px = [events.index(e) + 0.5 for _, e in prohibited]
    py = [idx[w] + 0.5 for w, _ in prohibited]
    ax.scatter(
        px,
        py,
        marker="x",
        s=16,
        c=p.ink,
        linewidths=1.0,
        label="prohibited (could not attend)",
    )
    rx = [events.index(e) + 0.5 for _, e in required]
    ry = [idx[w] + 0.5 for w, _ in required]
    ax.scatter(
        rx,
        ry,
        marker="o",
        s=26,
        facecolors="none",
        edgecolors=p.surface,
        linewidths=1.6,
        label="required (had to attend)",
    )
    ax.set_ylim(n_women, 0)
    ax.set_aspect("equal")
    ax.set_xticks(np.arange(n_events) + 0.5, events, rotation=90, fontsize=7)
    ax.set_yticks(np.arange(n_women) + 0.5, [short[w] for w in women], fontsize=7)
    ax.xaxis.tick_top()
    bare(ax)
    ax.set_title("Constrained cells", pad=24)
    handles = [
        Line2D(
            [],
            [],
            marker="s",
            linestyle="",
            markerfacecolor=p.kept,
            markeredgecolor=p.kept,
            label="attended",
        ),
        Line2D(
            [],
            [],
            marker="x",
            linestyle="",
            color=p.ink,
            label="prohibited (could not attend)",
        ),
        (
            Line2D(
                [],
                [],
                marker="s",
                linestyle="",
                markersize=9,
                markerfacecolor=p.kept,
                markeredgecolor=p.kept,
            ),
            Line2D(
                [],
                [],
                marker="o",
                linestyle="",
                markersize=5,
                markerfacecolor="none",
                markeredgecolor=p.surface,
                markeredgewidth=1.4,
            ),
        ),
    ]
    labels = ["attended", "prohibited (could not attend)", "required (had to attend)"]
    ax.legend(
        handles=handles,
        labels=labels,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.02),
        ncols=1,
    )

    sx.plot([0, 1.02], [0, 1.02], color=p.muted, lw=0.75, zorder=1)
    for mask, color, marker, label in [
        (~involves_late & co, other_color, "^", "other pairs"),
        (involves_late & co, late_color, "o", "pairs with a late arrival"),
    ]:
        sx.scatter(
            p_exact[mask],
            p_ec[mask],
            s=22,
            c=color,
            marker=marker,
            edgecolors=p.surface,
            linewidths=0.6,
            label=label,
            zorder=2,
        )
    sx.set_xlim(0, 1.02)
    sx.set_ylim(0, 1.02)
    sx.set_aspect("equal")
    sx.set_xlabel("SDSM p-value")
    sx.set_ylabel("SDSM-EC p-value")
    sx.set_title("Co-attending pairs, before and after")
    sx.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncols=2)
    fig.tight_layout()
    return fig


figures.show(
    draw_constraints,
    "constraints",
    alt=(
        "Left: the incidence matrix with crosses on the cells of the women who "
        "arrived late, for every event before the largest one, and white rings "
        "on the two hosts' cells for that event. Right: a scatter of each "
        "co-attending pair's SDSM p-value across and SDSM-EC p-value up, "
        "blue circles for pairs with a late arrival and orange triangles for "
        "the others, around a diagonal line."
    ),
    caption=(
        "SDSM-EC on a thought experiment. Left: prohibited cells (crosses) and "
        "required cells (rings). Right: how each co-attending pair's p-value "
        "moves once those cells are fixed; dots on the diagonal line do not "
        "move. The pairs that move most are listed in the table above."
    ),
)
# sphinx_gallery_end_ignore

# %%
# Fixing cells moves each pair's expected co-occurrence, and the p-values move in both
# directions. Take two late arrivals. If they *could not* have gone to the early
# events, all their evenings fall on the few late ones, and meeting there is less
# surprising than it seemed. A late arrival and a woman who was free to attend
# everything can become more surprising. The hosts' attendance stops counting as
# evidence. The constraints change the question that is tested, so they must come from
# knowledge of how the data was produced, never from the data itself.
#
# Contradictory constraints
# ^^^^^^^^^^^^^^^^^^^^^^^^^
#
# A constraint must agree with the data: a prohibited cell cannot be an
# observed attendance, and a required cell must be one. A constraint that
# contradicts the data is ignored, with one ``RuntimeWarning`` that counts and
# lists the ignored pairs, and the other constraints are kept. A cell that is
# both required and prohibited is an error in the constraints themselves and
# raises :class:`~networkx.NetworkXError`.

attended, missed = women[0], women[-1]
first_of = events[first_event[attended]]
assert B.has_edge(attended, first_of) and not B.has_edge(missed, first_of)
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    H_bad = nb.sdsm(
        B, women, prohibited=[(attended, first_of)], required=[(missed, first_of)]
    )
for w in caught:
    print(f"{w.category.__name__}: {w.message}")
print(
    "same as the unconstrained SDSM:",
    np.allclose(pvalues(H_bad, "sdsm_pvalue"), p_exact),
)
try:
    nb.sdsm(
        B, women, prohibited=[(attended, first_of)], required=[(attended, first_of)]
    )
except nx.NetworkXError as err:
    print(f"NetworkXError: {err}")

# %%
# Matching R
# ----------
#
# The R package ``backbone`` (Neal, 2022) is the reference implementation of
# these models. On the Davis data the fixed fill p-values agree with R's to
# rounding error, and the SDSM's do so with ``pvalue_method="rna"``, up to the
# precision of the fitted model. Where an
# exact p-value is cheap, ``nx-backbone`` computes it exactly by default, so it
# differs from R's approximation by design: for the SDSM on Davis by at most
# 0.017, the largest difference printed under *Exact tails* above. `A design
# note <https://github.com/brianckeegan/nx-backbone/blob/main/docs/design/tutorial-checks.md#6-agreement-with-r-on-the-davis-data>`__ has the comparison.
#
# Which pairs are tested: ``missing_as_zero``
# ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
#
# Which pairs count as tests changes the result without changing any p-value.
# R ``backbone_from_projection`` by default (``missing_as_zero = FALSE``)
# tests only pairs that co-occur at least once. ``nx-backbone`` by default
# tests every pair, including those that never co-occur. Without a correction
# and without ``signed=True`` the two give the same backbone, because a pair
# that never co-occurs has an upper-tail p-value of 1. With a multiple-testing
# correction, fewer tests make the correction less strict, and with
# ``signed=True`` a pair that never co-occurs can be significantly weak. Pass
# ``missing_as_zero=False`` to reproduce R's default.
#
# The table compares the two settings at alpha = 0.06, because at 0.05 no pair
# survives a correction under either of them.

alpha_maz = 0.06
print(
    f"never co-attend: {int((k_obs == 0).sum())} of {len(pairs)} pairs; alpha = {alpha_maz}"
)
print(f"{'model':<10} {'mtc':<11} {'all pairs':>9} {'co-occurring':>13}")
maz_counts = {}
for model in ("fixedfill", "fixedrow"):
    for mtc in ("none", "bonferroni", "holm", "BH"):
        counts = [
            nb.backbone_from_projection(
                B, women, method=model, alpha=alpha_maz, mtc=mtc, missing_as_zero=flag
            ).number_of_edges()
            for flag in (True, False)
        ]
        maz_counts[model, mtc] = counts
        print(f"{model:<10} {mtc:<11} {counts[0]:>9} {counts[1]:>13}")

# sphinx_gallery_start_ignore
assert all(a == b for (_, mtc), (a, b) in maz_counts.items() if mtc == "none")
assert all(a <= b for a, b in maz_counts.values())
assert any(a < b for a, b in maz_counts.values())
for _model in ("fixedfill", "fixedrow"):  # "at 0.05 no pair survives"
    for _mtc in ("bonferroni", "holm", "BH"):
        for _flag in (True, False):
            _H = nb.backbone_from_projection(
                B, women, method=_model, mtc=_mtc, missing_as_zero=_flag
            )
            assert _H.number_of_edges() == 0
assert float(f"{np.abs(p_exact - p_rna)[co].max():.3f}") == 0.017  # quoted above
# sphinx_gallery_end_ignore

# %%
# Without a correction the two columns are equal; with one, testing only the
# pairs that co-occur keeps at least as many. Choose ``missing_as_zero=False``
# when you want R's numbers, and keep the default when a pair that never
# co-occurs is as much a test as any other.
#
# .. _bp-scale:
#
# Scale: sparse incidence matrices
# --------------------------------
#
# Every function on this page also accepts an agents x artifacts incidence
# matrix: a NumPy array, a SciPy sparse array or matrix, or a pandas
# ``DataFrame``. The matrix stays sparse, co-occurrences come from sparse
# products, and agent pairs are scored in blocks of rows.
# :func:`~nx_backbone.backbone_from_projection` turns only the
# significant pairs into edges, so memory stays bounded; :func:`~nx_backbone.sdsm`
# and :func:`~nx_backbone.fdsm` return *every* pair as an edge, which is
# only practical for a few thousand agents.
#
# The run below plants a group of agents who share a block of artifacts in
# sparse random matrices and extracts an SDSM backbone with the BH
# correction (Benjamini & Hochberg, 1995), which millions of tests make
# necessary. A matrix this sparse needs care with the tail, because each pair's
# expected co-occurrence is tiny, far from the normal shape the RNA assumes.
# Compare the default (``pvalue_method="auto"``, exact here) with the RNA
# that R ``backbone`` uses:

rng = np.random.default_rng(0)
group = 30
planted = group * (group - 1) // 2
print(
    f"{'agents':>6} {'artifacts':>9} {'pairs':>10} {'nonzeros':>9} {'tail':>6} "
    f"{'kept':>6} {'planted':>8} {'other':>6} {'seconds':>8}"
)
scale_rows = []
for n_agents in (1000, 2000):
    n_artifacts = n_agents // 4
    M = sp.random_array((n_agents, n_artifacts), density=0.01, format="lil", rng=rng)
    M[:group, :40] = (rng.random((group, 40)) < 0.5).astype(float)
    M = M.tocsr()
    M.data[:] = 1.0
    M.eliminate_zeros()
    n_pairs = n_agents * (n_agents - 1) // 2
    for tail in ("auto", "rna"):
        t0 = time.perf_counter()
        bh = nb.backbone_from_projection(
            M, method="sdsm", alpha=ALPHA, mtc="bh", pvalue_method=tail
        )
        elapsed = time.perf_counter() - t0
        found = sum(1 for u, v in bh.edges() if u < group and v < group)
        other = bh.number_of_edges() - found
        scale_rows.append((n_agents, tail, found, other))
        print(
            f"{n_agents:>6} {n_artifacts:>9} {n_pairs:>10,} {M.nnz:>9,} {tail:>6} "
            f"{bh.number_of_edges():>6,} {found:>4} of {planted} {other:>6,} {elapsed:>8.2f}"
        )

# sphinx_gallery_start_ignore
_rows = {(n, t): (f, o) for n, t, f, o in scale_rows}
for _n in (1000, 2000):
    assert _rows[_n, "auto"][1] <= 2  # "(almost) only planted pairs"
    assert _rows[_n, "rna"][1] > 10 * max(_rows[_n, "auto"][1], 1)
# "auto" is exact here: same backbone as pvalue_method="exact", no warning.
with warnings.catch_warnings():
    warnings.simplefilter("error")
    _exact = nb.backbone_from_projection(
        M, method="sdsm", alpha=ALPHA, mtc="bh", pvalue_method="exact"
    )
_found = sum(1 for u, v in _exact.edges() if u < group and v < group)
assert (_found, _exact.number_of_edges() - _found) == _rows[2000, "auto"]
# sphinx_gallery_end_ignore

# %%
# "Planted" counts the pairs inside the planted group that the backbone
# keeps; "other" counts every other pair it keeps, all of them noise here.
# The default, exact tail keeps (almost) only planted pairs. The RNA reports
# p-values far smaller than the true ones for pairs with a tiny expected
# co-occurrence, so noise pairs pass even a corrected test. Use
# ``pvalue_method="rna"`` only to reproduce R's numbers.
#
# On denser or larger data, the default uses the RNA for the pairs whose exact
# tail would be too costly, starting with the largest expected co-occurrences
# (where the RNA is accurate), and warns when it does.
#
# Where next
# ----------
#
# - :doc:`/tutorials/bipartite_backbone`: the how-to reference for every call
#   on this page (projections, SDSM, FDSM, the fixed models, signed
#   backbones, SDSM-EC, incidence-matrix input).
# - :ref:`two-mode-without-projection` and :ref:`two-mode-hierarchy`: backbones that
#   keep both kinds of nodes, and edges from general to specific nodes.
# - :doc:`/api/bipartite`: the API reference, including
#   :func:`~nx_backbone.backbone_from_projection`,
#   :func:`~nx_backbone.sdsm`, :func:`~nx_backbone.fdsm`,
#   :func:`~nx_backbone.bicm` and :func:`~nx_backbone.fastball`.
# - :doc:`/user_guide/choosing_method` and :doc:`/user_guide/workflow`: where
#   projection backbones fit among the other methods, and the
#   score-then-filter workflow.
# - :doc:`/tutorials/hypergraph_backbone`: hypergraphs project onto their
#   nodes in the same way and use the same null models.
# - :doc:`/tutorials/validating_backbones`: checking that a backbone is not an
#   artifact of the choices made here.
# - :func:`~nx_backbone.describe_backbone`: methods text and citations
#   for the backbone you report.
#
# References
# ----------
#
# .. include:: /auto_examples/bipartite/images/bipartite_references.inc
