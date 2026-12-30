"""
Coming from R backbone or netbone
=================================

You have a backbone from the R package ``backbone`` or from the Python package
``netbone``, perhaps in a published paper or in a colleague's script, and you
want the same result from ``nx-backbone``. This page puts the calls side by
side, lists the ``nx-backbone`` function for each of theirs, and says where
the results differ and which option gives R's result.

The code uses networks that come with NetworkX, so you can run it anywhere,
without R. Only the last part, `Check against R's own output`_, needs a copy of
this project's repository.
"""

# %%
# The same backbone in R and in Python
# ------------------------------------
#
# A projection
# ~~~~~~~~~~~~
#
# The Davis Southern Women data records which of 14 social events each of 18 women
# attended. It is *bipartite*: there are two kinds of node, women (the *agents*) and
# events (the *artifacts*), and edges only join a woman to an event. Its *projection*
# joins two women by the number of events they both attended, their *co-occurrence*.
# Most pairs of women share at least one event, so the projection is dense. A backbone
# of it keeps the pairs that co-occur more often than chance would give.
#
# "Chance" is a *null model*. In the *fixed row* model (Neal et al., 2021) each woman
# keeps her number of events, but which events she attends is random. The *p-value* of
# a pair is the probability of a co-occurrence at least as large as the observed one
# under the null model, and a pair is kept when it is below alpha.
#
# In R, with ``I`` the women-by-events incidence matrix (1 where a woman attended
# an event, 0 elsewhere):
#
# .. code-block:: r
#
#    library(backbone)
#    bb <- backbone_from_projection(I, model = "fixedrow", alpha = 0.05)
#
# In Python:

import json
import math
from pathlib import Path

import networkx as nx
import numpy as np

import nx_backbone as nb

B = nx.davis_southern_women_graph()
women = B.graph["top"]
bb = nb.backbone_from_projection(B, agent_nodes=women, method="fixedrow", alpha=0.05)

n_pairs = math.comb(len(women), 2)
print(f"{bb.number_of_edges()} of {n_pairs} pairs kept; the five smallest p-values:")
by_pvalue = sorted(bb.edges(data=True), key=lambda e: e[2]["fixedrow_pvalue"])
for u, v, d in by_pvalue[:5]:
    print(
        f"{d['fixedrow_pvalue']:.3f}  {u} and {v}, {d['weight']:.0f} events in common"
    )

# sphinx_gallery_start_ignore
assert bb.number_of_edges() == 17
# sphinx_gallery_end_ignore

# %%
# R keeps the same 17 pairs. If you have the matrix from R, pass it instead of
# the graph, with the names of its rows:

incidence = nx.bipartite.biadjacency_matrix(B, row_order=women)
from_matrix = nb.backbone_from_projection(
    incidence, method="fixedrow", alpha=0.05, agent_labels=women
)
print(
    "Same backbone from the matrix:", nx.utils.edges_equal(bb.edges, from_matrix.edges)
)

# sphinx_gallery_start_ignore
assert nx.utils.edges_equal(bb.edges, from_matrix.edges)
# sphinx_gallery_end_ignore

# %%
# A weighted network
# ~~~~~~~~~~~~~~~~~~
#
# In R, with ``W`` the weighted adjacency matrix of the characters of
# *Les Misérables*, first without and then with a correction for running one test
# per edge:
#
# .. code-block:: r
#
#    backbone_from_weighted(W, model = "disparity", alpha = 0.05)
#    backbone_from_weighted(W, model = "disparity", alpha = 0.05, mtc = "BH")
#
# In Python, where ``mtc`` stands for *multiple-testing correction*, as in R:

G = nx.les_miserables_graph()
plain = nb.backbone_from_weighted(G, method="disparity", alpha=0.05)
corrected = nb.backbone_from_weighted(G, method="disparity", alpha=0.05, mtc="BH")
print(f"{plain.number_of_edges()} of {G.number_of_edges()} edges without a correction")
print(f"{corrected.number_of_edges()} with the Benjamini-Hochberg correction")

# sphinx_gallery_start_ignore
assert (plain.number_of_edges(), corrected.number_of_edges()) == (9, 0)
# sphinx_gallery_end_ignore

# %%
# R keeps the same 9 edges, and none with the correction.
#
# How the arguments translate
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~
#
# - The function has the same name. Both packages have one for each type of
#   input: ``backbone_from_weighted``, ``backbone_from_unweighted`` and
#   ``backbone_from_projection``.
# - R's ``model=`` is ``method=`` here.
# - R's ``parameter=`` is ``threshold=`` (global threshold) or ``s=``
#   (sparsification).
# - ``alpha``, ``signed``, ``mtc`` and ``missing_as_zero`` have the same names and
#   meanings, but for projections ``missing_as_zero`` has another default
#   (difference 1 below). ``mtc`` takes the names of R's ``p.adjust``
#   (``"bonferroni"``, ``"holm"``, ``"BH"``, ...), except ``"hommel"``.
# - The input is a NetworkX graph or, as in R, a matrix: an adjacency matrix for
#   weighted and unweighted networks (read by :func:`~nx_backbone.to_graph`) and
#   an agents-by-artifacts incidence matrix for projections, with
#   ``agent_labels`` and ``artifact_labels`` for the names of rows and columns.

# %%
# The function map: R ``backbone`` 3.0
# ------------------------------------
#
# The last column compares the results on small test networks, for which the
# repository stores the output of R and netbone (`Check against R's own output`_).
# "Difference" and "no option" refer to `Where the results differ from R`_. The R
# package is described by Neal (2022).
#
# .. list-table::
#    :header-rows: 1
#    :widths: 34 34 32
#
#    * - R ``backbone`` 3.0
#      - nx-backbone
#      - Agreement
#    * - ``backbone_from_weighted(W, model = "disparity")``
#      - :func:`~nx_backbone.backbone_from_weighted` with
#        ``method="disparity"``, or
#        :func:`~nx_backbone.disparity_filter`
#      - Equal p-values and backbones; the signed lower tail differs
#        (no option)
#    * - ``model = "mlf"``
#      - :func:`~nx_backbone.marginal_likelihood_filter`
#      - Equal, signed or not
#    * - ``model = "lans"``
#      - :func:`~nx_backbone.lans_filter`
#      - Equal, signed or not, including the signs of ties
#    * - ``model = "global", parameter = t``
#      - :func:`~nx_backbone.global_threshold_filter`
#      - Equal with a threshold just above ``t`` (difference 4)
#    * - ``backbone_from_projection(I, model = "sdsm")``
#      - :func:`~nx_backbone.backbone_from_projection`, or
#        :func:`~nx_backbone.sdsm`
#      - Equal with ``pvalue_method="rna"`` (difference 2)
#    * - ``model = "fixedfill"``, ``"fixedrow"``
#      - :func:`~nx_backbone.fixedfill`,
#        :func:`~nx_backbone.fixedrow`
#      - Equal (both exact)
#    * - ``model = "fixedcol"``
#      - :func:`~nx_backbone.fixedcol`
#      - Different p-values, same backbones (no option)
#    * - ``model = "fdsm"``
#      - :func:`~nx_backbone.fdsm`
#      - Equal within Monte Carlo error
#    * - SDSM-EC (structural zeros and ones)
#      - ``sdsm(prohibited=..., required=...)``
#      - Different p-values, same backbones (no option)
#    * - ``backbone_from_unweighted(U, model = "lspar", parameter = s)``
#      - :func:`~nx_backbone.lspar`
#      - Equal with ``convention="r"`` (difference 3)
#    * - ``model = "degree"``
#      - :func:`~nx_backbone.local_degree`
#      - Equal
#    * - ``backbone()``, ``bicm()``, ``fastball()``
#      - :func:`~nx_backbone.backbone`,
#        :func:`~nx_backbone.bicm`,
#        :func:`~nx_backbone.fastball`
#      - ``bicm`` equal to 1e-7
#    * - ``stats::p.adjust()``
#      - :func:`~nx_backbone.adjust_pvalues`
#      - Equal
#    * - the backbone object's ``narrative``
#      - :func:`~nx_backbone.describe_backbone`
#      - Methods text and citations
#
# The function map: netbone
# -------------------------
#
# netbone (Yassin et al., 2023) is a Python package with one function per method.
# Its p-values are in a ``p_value`` column; here they are edge attributes on a
# copy of the graph (``disparity_pvalue``, ``lans_pvalue``, ...), and a filter
# such as :func:`~nx_backbone.threshold_filter` turns them into a backbone.
#
# .. list-table::
#    :header-rows: 1
#    :widths: 34 34 32
#
#    * - netbone
#      - nx-backbone
#      - Agreement
#    * - ``disparity``, ``lans``, ``marginal_likelihood``
#      - :func:`~nx_backbone.disparity_filter`,
#        :func:`~nx_backbone.lans_filter`,
#        :func:`~nx_backbone.marginal_likelihood_filter`
#      - Equal
#    * - ``metric_distance_backbone``, ``ultrametric_distance_backbone``
#      - :func:`~nx_backbone.metric_backbone`,
#        :func:`~nx_backbone.ultrametric_backbone`
#      - Equal
#    * - ``ecm``
#      - :func:`~nx_backbone.ecm_filter`
#      - Equal to about 1e-5, the solvers' tolerance
#    * - ``noise_corrected``
#      - :func:`~nx_backbone.noise_corrected_filter`
#      - Same score formulas with a different total weight.  Both default
#        to binomial p-values, but netbone's count fewer trials and give
#        :math:`P(X > w)`, so the backbones differ (see the Notes)
#    * - ``glanb``
#      - :func:`~nx_backbone.glab_filter`
#      - Equal where no shortest paths tie
#    * - ``high_salience_skeleton``
#      - :func:`~nx_backbone.high_salience_skeleton`
#      - Equal where no shortest paths tie; nx-backbone splits the credit of ties
#    * - ``h_backbone``
#      - :func:`~nx_backbone.h_backbone`
#      - Same h-strength edges; different bridge values
#    * - ``mlam``
#      - :func:`~nx_backbone.multiple_linkage_analysis`
#      - A different fitting procedure; netbone's edges are a subset of those
#        kept here
#    * - ``doubly_stochastic``
#      - :func:`~nx_backbone.doubly_stochastic_filter`
#      - Not comparable: netbone's result depends on how edges are stored
#
# Each difference, with its measured size, is in the design note
# `Convention differences from R backbone and netbone
# <https://github.com/brianckeegan/nx-backbone/blob/main/docs/design/reference-conventions.md>`__,
# and in the Notes of each function's docstring.

# %%
# Where the results differ from R
# -------------------------------
#
# Most models give R's result as they are. Where they do not, the method leaves a
# choice open and the two packages made different choices. In four cases an
# option gives you R's choice:
#
# 1. **Which pairs a projection tests.** R leaves a pair of agents that never
#    co-occur untested by default (``missing_as_zero = FALSE``), so a
#    multiple-testing correction counts fewer tests. ``nx-backbone`` tests
#    every pair. Pass ``missing_as_zero=False`` to
#    :func:`~nx_backbone.backbone_from_projection` to test only the pairs that
#    R tests.
# 2. **The p-values of the SDSM.** In the *stochastic degree sequence model*
#    (SDSM; Neal, 2014) every agent and every artifact keeps its number of edges
#    on average. R approximates the p-values of this model with the refined
#    normal approximation (RNA). :func:`~nx_backbone.sdsm` computes them exactly
#    by default, as long as that is affordable. Pass ``pvalue_method="rna"`` to
#    reproduce R, and keep the default otherwise: on sparse data, where a pair's
#    expected co-occurrence is tiny, the smallest p-values of the RNA are many
#    orders of magnitude too small, and pairs of pure noise pass even a
#    Benjamini-Hochberg correction (the section "Scale: sparse incidence
#    matrices" of :doc:`/auto_examples/bipartite/plot_bipartite_projections`
#    shows it).
# 3. **The edges of local sparsification** (``lspar``). R ranks Jaccard
#    similarities differently and keeps ``floor(d ** s)`` edges per node, with no
#    minimum of one. ``nx-backbone`` uses the rule of Satuluri et al. (2011).
#    Pass ``convention="r"`` to :func:`~nx_backbone.lspar`.
# 4. **The global threshold.** R keeps ``w > t``, ``nx-backbone`` keeps
#    ``w >= t``, like :func:`~nx_backbone.threshold_filter`. Pass
#    ``threshold=math.nextafter(t, math.inf)``, the next number above ``t``.
#
# Four more differences have no option. They change p-values but, on the test
# networks, never a backbone at alpha = 0.05:
#
# - the lower tail of the signed disparity filter: R calls an edge weak if it is
#   weak for both of its nodes, ``nx-backbone`` if it is weak for either;
# - the p-values of ``fixedcol``: exact here, the RNA in R;
# - the p-values of ``fdsm``, which come from simulated networks that the two
#   packages draw differently;
# - the p-values of ``sdsm`` with prohibited or required edges (SDSM-EC), where
#   the two packages fit the null model differently.
#
# The next cell runs the default and R's choice for each of the four options, with
# the R call as a comment.

# R: backbone_from_projection(I, model = "fixedfill", alpha = 0.06, mtc = "bonferroni")
fixedfill = {"method": "fixedfill", "alpha": 0.06, "mtc": "bonferroni"}
pairs = nb.backbone_from_projection(B, women, **fixedfill)
pairs_r = nb.backbone_from_projection(B, women, **fixedfill, missing_as_zero=False)

# R: backbone_from_projection(I, model = "sdsm", alpha = 0.05)
exact = nb.sdsm(B, women)
rna = nb.sdsm(B, women, pvalue_method="rna")
gap = max(
    abs(p - rna.edges[u, v]["sdsm_pvalue"])
    for u, v, p in exact.edges(data="sdsm_pvalue")
)

# R: backbone_from_unweighted(U, model = "lspar", parameter = 0.5)
K = nx.karate_club_graph()
lspar = nb.backbone_from_unweighted(K, method="lspar", s=0.5)
lspar_r = nb.backbone_from_unweighted(K, method="lspar", s=0.5, convention="r")

# R: backbone_from_weighted(W, model = "global", parameter = 2)
above = math.nextafter(2, math.inf)
heavy = nb.backbone_from_weighted(G, method="global", threshold=2)
heavy_r = nb.backbone_from_weighted(G, method="global", threshold=above)

print("Edges kept                     our default  R's choice")
for name, ours, like_r in (
    ("(1) Davis, fixedfill", pairs, pairs_r),
    ("(3) Karate club, lspar", lspar, lspar_r),
    ("(4) Les Misérables, global", heavy, heavy_r),
):
    print(f"{name:31}{ours.number_of_edges():11}{like_r.number_of_edges():12}")
print(f"(2) Davis, sdsm: p-values change by at most {gap:.3f}")

# sphinx_gallery_start_ignore
assert [H.number_of_edges() for H in (pairs, pairs_r)] == [0, 1]
assert [H.number_of_edges() for H in (lspar, lspar_r)] == [61, 38]
assert [H.number_of_edges() for H in (heavy, heavy_r)] == [157, 107]
# sphinx_gallery_end_ignore

# %%
# Of the 157 edges of *Les Misérables* that weigh at least 2, 50 weigh exactly 2,
# and R drops them. One pair of women passes the Bonferroni correction when only
# the pairs that co-occur count as tests, and none when all do.
#
# Signed backbones, in which each kept edge is marked significantly strong
# (``+1``) or significantly weak (``-1``), need no option for exact ties: an edge
# whose p-values for "strong" and for "weak" are equal gets ``-1`` in both packages.

# %%
# A checklist for porting an R script
# -----------------------------------
#
# 1. Pick the function by input type, as in R, and write ``model=`` as ``method=``
#    (`How the arguments translate`_).
# 2. Keep ``alpha``, ``signed`` and ``mtc`` as they are.
# 3. Go through the four options in `Where the results differ from R`_ and add
#    those that apply to your models.
# 4. Compare the sets of edges, not only their number, as the next section does.

# %%
# Check against R's own output
# ----------------------------
#
# Moving a project from one tool to another should not change its backbone. You do not
# have to take that on trust. When two programs that were written independently agree
# on every p-value of the same model, that is good evidence that both are right.
#
# R is not installed where this documentation is built. The R results come from a
# *fixture*, a file of outputs that R ``backbone`` wrote once. It is in the
# repository but not in the installed package, so **from here on the code needs a
# checkout of the repository**, installed from there:
#
# .. code-block:: text
#
#    git clone https://github.com/brianckeegan/nx-backbone
#    cd nx-backbone
#    pip install -e ".[viz]"
#
# The two figures also need the repository's ``docs`` folder on ``PYTHONPATH``.
#
# The fixture is ``tests/fixtures/r_backbone.json``, made by
# ``scripts/make_reference_fixtures.R``. The test suite compares against the same
# file on every change.

FIXTURES = Path(nb.__file__).resolve().parents[1] / "tests" / "fixtures"
R = json.loads((FIXTURES / "r_backbone.json").read_text(encoding="utf-8"))
NETBONE = json.loads((FIXTURES / "netbone.json").read_text(encoding="utf-8"))
meta = R["meta"]
print(
    f"R {meta['R']}, backbone {meta['backbone']}, fixture generated {meta['generated']}"
)
print(f"netbone {NETBONE['meta']['netbone']}")

# %%
# The same edges
# ~~~~~~~~~~~~~~
#
# For each backbone from the sections above, and for a signed one, the next cell
# compares R's set of edges with that of ``nx-backbone``, signs included.


def r_edges(entries, nodes):
    """R's retained ``[i, j, sign]`` rows as a set of (pair, sign)."""
    return {(frozenset((nodes[int(i)], nodes[int(j)])), int(s)) for i, j, s in entries}


def our_edges(H):
    return {(frozenset(e), H.edges[e].get("sign", 1)) for e in H.edges}


davis, les, karate = R["davis"], R["les_miserables"], R["karate"]
karate_nodes = [int(n) for n in karate["nodes"]]
r_fixedfill = davis["missing_as_zero"]["fixedfill"]["false"]["0.06"]["bonferroni"]
lans = nb.backbone_from_weighted(G, method="lans", alpha=0.05, signed=True)

checks = [
    ("Davis, fixedrow", davis["fixedrow"]["backbones"]["none"], women, bb),
    ("Davis, fixedfill, as R", r_fixedfill, women, pairs_r),
    ("Karate, lspar, as R", karate["unweighted"]["lspar_0.5"], karate_nodes, lspar_r),
    (
        "Les Misérables, global, as R",
        les["global"]["backbones"]["threshold_2"],
        les["nodes"],
        heavy_r,
    ),
    (
        "Les Misérables, disparity",
        les["disparity"]["backbones"]["none"],
        les["nodes"],
        plain,
    ),
    (
        "Les Misérables, disparity, BH",
        les["disparity"]["backbones"]["BH"],
        les["nodes"],
        corrected,
    ),
    (
        "Les Misérables, signed lans",
        les["lans"]["backbones"]["signed_none"],
        les["nodes"],
        lans,
    ),
]
print("Backbone                         R  ours  same edges")
for label, entries, nodes, H in checks:
    theirs, ours = r_edges(entries, nodes), our_edges(H)
    same = "yes" if theirs == ours else "NO"
    print(f"{label:30}{len(theirs):4}{len(ours):6}  {same}")

# sphinx_gallery_start_ignore
assert davis["agents"] == women
for _, _entries, _nodes, _H in checks:
    assert r_edges(_entries, _nodes) == our_edges(_H)
# sphinx_gallery_end_ignore

# %%
# The edges are the same in every row, and in the last one the signs are too.
#
# The same p-values
# ~~~~~~~~~~~~~~~~~
#
# The fixture also stores R's p-value for every one of the 153 pairs of women,
# so you can compare them one by one, for the fixed row model, which both
# packages compute exactly, and for the SDSM, with the RNA and with the default.

pair_list = [(women[i], women[j]) for i, j in davis["pairs"]]
never = np.array(davis["cooccurrence"]) == 0


def pvalues(H, attr):
    return np.array([H.edges[e][attr] for e in pair_list], dtype=float)


r_fixedrow = np.array(davis["fixedrow"]["upper"], dtype=float)
r_sdsm = np.array(davis["sdsm"]["upper"], dtype=float)
# alpha=None keeps every pair, so each one has a p-value to compare.
ours_fixedrow = pvalues(nb.fixedrow(B, women, alpha=None), "fixedrow_pvalue")
ours_rna = pvalues(rna, "sdsm_pvalue")
ours_exact = pvalues(exact, "sdsm_pvalue")

panels = [
    ("fixedrow", r_fixedrow, ours_fixedrow, slice(None)),
    ('sdsm, pvalue_method="rna"', r_sdsm, ours_rna, ~never),
    ("sdsm, default (exact)", r_sdsm, ours_exact, ~never),
]
for title, theirs, ours, which in panels:
    gap = np.max(np.abs(ours - theirs)[which])
    print(f"{title:28s} largest difference {gap:.1e}")
print(f"{never.sum()} of {len(pair_list)} pairs never co-occur.")
print(
    f"For those pairs R's RNA p-values run from {r_sdsm[never].min():.3f} to "
    f"{r_sdsm[never].max():.3f}; the exact value, ours, is "
    f"{ours_rna[never].min():.0f}."
)
print(
    f"SDSM pairs with p < 0.05: R {(r_sdsm < 0.05).sum()}, "
    f"ours (RNA) {(ours_rna < 0.05).sum()}, ours (exact) {(ours_exact < 0.05).sum()}"
)


# sphinx_gallery_start_ignore
# The figure helper is part of the documentation, not of the package, so import it
# only here: everything above runs without it.
# isort: split
import matplotlib.pyplot as plt  # noqa: E402
from _figures import style  # noqa: E402
from _figures.tutorial import TutorialFigures  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

# Figures are written as light and dark SVG pairs by the docs' tutorial
# figure helper; the page shows the one that matches the reader's theme.
figures = TutorialFigures("coming_from_r")


def draw_pvalues(mode):
    p = style.palette(mode)
    fig, axes = plt.subplots(
        1, 3, figsize=(7.4, 3.2), sharex=True, sharey=True, layout="constrained"
    )
    for ax, (title, theirs, ours, which) in zip(axes, panels):
        ax.plot([0, 1], [0, 1], color=p.muted, lw=0.75, zorder=1)
        ax.scatter(
            theirs[~never],
            ours[~never],
            s=24,
            c=p.kept,
            edgecolors=p.surface,
            linewidths=1.0,
            zorder=3,
        )
        ax.scatter(
            theirs[never],
            ours[never],
            s=30,
            facecolors="none",
            edgecolors=p.kept,
            linewidths=1.2,
            zorder=2,
        )
        gap = np.max(np.abs(ours - theirs)[which])
        ax.set_title(title, fontsize=9)
        ax.text(
            0.04,
            0.96,
            f"largest difference\n{gap:.1e}",
            transform=ax.transAxes,
            va="top",
            color=p.muted,
            fontsize=8,
        )
        ax.set_xlim(-0.03, 1.03)
        ax.set_ylim(-0.03, 1.03)
        ax.set_aspect("equal")
        ax.set_xticks([0, 0.5, 1])
        ax.set_yticks([0, 0.5, 1])
        ax.grid(True)
    axes[0].set_ylabel("nx-backbone p-value")
    axes[1].set_xlabel(f"R backbone {meta['backbone']} p-value")
    marker = {"marker": "o", "linestyle": "", "markersize": 6}
    handles = [
        Line2D(
            [],
            [],
            markerfacecolor=p.kept,
            markeredgecolor=p.surface,
            label=f"Pair that co-occurs ({(~never).sum()})",
            **marker,
        ),
        Line2D(
            [],
            [],
            markerfacecolor="none",
            markeredgecolor=p.kept,
            markeredgewidth=1.2,
            label=f"Pair that never co-occurs ({never.sum()})",
            **marker,
        ),
        Line2D([], [], color=p.muted, lw=0.75, label="Equal p-values"),
    ]
    fig.legend(handles=handles, loc="outside lower center", ncols=3)
    return fig


figures.show(
    draw_pvalues,
    "coming_from_r_pvalues",
    thumbnail=True,
    alt=(
        "Three scatter plots of nx-backbone p-values against R backbone "
        f"p-values for the {len(pair_list)} pairs of Davis women. In the fixedrow "
        "panel and "
        "the sdsm panel with the RNA, every pair that co-occurs lies on the "
        "diagonal of equal p-values. In the default exact sdsm panel they "
        "differ by at most the printed amount, too little to see at this scale. "
        "Hollow circles mark pairs that never co-occur."
    ),
    caption=(
        "Every pair of Davis women, R's p-value (horizontal) against that of "
        "nx-backbone (vertical). Points on the line are equal. The largest "
        "difference over the plotted pairs is printed in each panel; for the "
        "SDSM panels it leaves out the pairs that never co-occur (hollow circles), for which R "
        "reports an approximation and nx-backbone the exact value, "
        f"{ours_rna[never].min():.0f}."
    ),
)
# sphinx_gallery_end_ignore

# %%
# From left to right:
#
# - **fixedrow**: the p-values agree to rounding error.
# - **sdsm with the RNA**: the same approximation gives the same p-values,
#   up to how precisely each package fits the null model's probabilities.
# - **sdsm, default**: the exact p-values differ from R's approximation by the
#   printed amount. On Davis this moves no pair across alpha = 0.05 (the
#   counts of pairs below it are printed above), so the backbones are the
#   same; on other data they need not be.
#
# The backbone itself
# ~~~~~~~~~~~~~~~~~~~
#
# The figure shows the pairs that the fixed row backbone keeps, drawn over
# the full projection. R's backbone has the same pairs.

projection = nb.simple_projection(B, women)
# sphinx_gallery_start_ignore
pos = style.layout(projection, "davis_women", weight="weight")
# sphinx_gallery_end_ignore
first_name = {w: w.split()[0] for w in women}
print(
    f"Kept {bb.number_of_edges()} of {projection.number_of_edges()} pairs, "
    f"with {len({w for pair in bb.edges for w in pair})} of {len(women)} women"
)


# sphinx_gallery_start_ignore
def draw_davis(mode):
    p = style.palette(mode)
    fig, ax = plt.subplots(figsize=(6.4, 5.6))
    style.draw_backbone(
        ax,
        projection,
        bb,
        pos,
        mode=mode,
        title="Fixed row backbone of the Davis women, alpha = 0.05",
    )
    in_backbone = {n for e in bb.edges for n in e}
    for w, (x, y) in pos.items():
        ax.annotate(
            first_name[w],
            (x, y),
            xytext=(0, 7),
            textcoords="offset points",
            ha="center",
            fontsize=7.5,
            color=p.ink if w in in_backbone else p.muted,
            zorder=5,
        )
    return fig


figures.show(
    draw_davis,
    "coming_from_r_davis",
    width="85%",
    alt=(
        "The projection of the Davis women drawn as a network labeled with "
        "first names. The few backbone edges are drawn in solid blue over many "
        "faint gray edges of the full projection; women with no backbone edge "
        "are drawn smaller and in gray."
    ),
    caption=(
        "The fixed row backbone (solid blue edges) over the full co-attendance "
        "projection (faint gray edges). Women without a backbone edge are drawn "
        "in gray; the printed line above gives the counts."
    ),
)
# sphinx_gallery_end_ignore

# %%
# Where next
# ----------
#
# - :doc:`/auto_examples/r_and_scale/plot_scaling_up`, the companion guide,
#   for running these methods on large networks.
# - :doc:`/auto_examples/statistical_nulls/plot_statistical_nulls`, for what
#   the weighted null models assume, including signed backbones.
# - The how-to tutorials :doc:`/tutorials/bipartite_backbone` and
#   :doc:`/tutorials/statistical_backbone`.
# - :doc:`/user_guide/choosing_method` and :doc:`/user_guide/evaluation`.
# - The API pages :doc:`/api/bipartite`, :doc:`/api/statistical` and
#   :doc:`/api/unweighted`.
# - The reference tests, ``tests/test_reference_implementations.py``, and
#   how to regenerate the fixtures, in :ref:`contributing`.
#
# References
# ----------
#
# - Neal, Z. P. (2014). The backbone of bipartite projections: Inferring
#   relationships from co-authorship, co-sponsorship, co-attendance and
#   other co-behaviors. *Social Networks*, 39, 84-97.
#   https://doi.org/10.1016/j.socnet.2014.06.001
# - Neal, Z. P. (2022). backbone: An R package to extract network backbones.
#   *PLoS ONE*, 17(5), e0269137.
#   https://doi.org/10.1371/journal.pone.0269137
# - Neal, Z. P., Domagalski, R., & Sagan, B. (2021). Comparing alternatives
#   to the fixed degree sequence model for extracting the backbone of
#   bipartite projections. *Scientific Reports*, 11, 23929.
#   https://doi.org/10.1038/s41598-021-03238-3
# - Satuluri, V., Parthasarathy, S., & Ruan, Y. (2011). Local graph
#   sparsification for scalable clustering. *Proceedings of the ACM SIGMOD
#   International Conference on Management of Data*, 721-732.
#   https://doi.org/10.1145/1989323.1989399
# - Yassin, A., Haidar, A., Cherifi, H., Seba, H., & Togni, O. (2023). An
#   evaluation tool for backbone extraction techniques in weighted complex
#   networks. *Scientific Reports*, 13, 17000.
#   https://doi.org/10.1038/s41598-023-42076-3

# sphinx_gallery_thumbnail_path = "_static/example_figures/coming_from_r/thumbnail.png"
