"""Tests for describe_backbone and its method/citation registry."""

import inspect
import math
import re
import unicodedata
from functools import partial
from pathlib import Path

import networkx as nx
import pytest

import nx_backbone as nb
from nx_backbone import describe
from nx_backbone.describe import (
    ALIASES,
    EXCLUDED,
    HELPER_MODULES,
    METHODS,
    REFERENCES,
)
from tests.test_minimal_deps import _run

ROOT = Path(__file__).resolve().parents[1]


def _module(name):
    return getattr(nb, name).__module__.rsplit(".", 1)[-1]


def _ascii(text):
    return unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()


# ---------------------------------------------------------------------------
# Registry coverage
# ---------------------------------------------------------------------------


def test_registry_matches_public_api():
    # A new public method must be described (or explicitly excluded).
    missing = [
        name
        for name in nb.__all__
        if _module(name) not in HELPER_MODULES
        and name not in METHODS
        and name not in ALIASES
        and name not in EXCLUDED
    ]
    assert not missing, (
        f"add these to nx_backbone.describe.METHODS (or EXCLUDED): {missing}"
    )
    # Every registry name is public, and none lives in a helper module.
    public = set(nb.__all__)
    assert set(METHODS) <= public
    assert set(EXCLUDED) <= public
    assert not set(METHODS) & set(EXCLUDED)
    for alias, target in ALIASES.items():
        assert target in METHODS, alias
    for name in METHODS:
        assert _module(name) not in HELPER_MODULES, name
    # The module docstring lists every described method.
    for name in METHODS:
        assert f"nx_backbone.{name}`" in describe.__doc__, name


def test_references_exist_and_are_used():
    used = {k for entry in METHODS.values() for k in entry.refs}
    used |= {"neal2024", "holm1979", "hochberg1988", "benjamini1995"}
    used |= {"benjamini2001", "vandepol1990"}
    used |= {"brito1997"}  # strongest_n_ties, cited only with rule="both"
    used |= {"barber2007"}  # modularity_backbone, cited only with sides=
    used |= {"opsahl2009"}  # dice_backbone and cosine_backbone, only with weight=
    used |= {"zhang2008"}  # scores from shared neighbors, only with sides=
    used |= {"opsahl2010", "garas2012"}  # s_core_backbone, only with weight_exponent=
    used |= {"opsahl2013"}  # transitivity_filter, only with statistic="closure"
    # structural_equivalence, one with each method= if n_groups= is given
    used |= {"riondato2017", "breiger1975", "burt1976"}
    used |= {"valejo2020"}  # bipartite_coarsening, only with label propagation
    used |= {"holtgrewe2010", "ron2011"}  # matching_coarsening, with other scores
    used |= {"kayali2022"}  # automorphic_equivalence, only with n_groups=
    used |= {"borgatti1993"}  # regular_equivalence, only with n_groups=
    for entry in METHODS.values():  # cited only when tested with null=
        used |= {k for _, keys in entry.nulls.values() for k in keys}
    assert used <= set(REFERENCES)
    assert set(REFERENCES) <= used, set(REFERENCES) - used
    for key, ref in REFERENCES.items():
        assert ref.key == key
        assert ref.kind in {"article", "inproceedings", "book", "misc"}
        assert ref.authors and ref.year and ref.title


def test_citations_match_docstring_references():
    # The registry's references come from each function's References section.
    for name, entry in METHODS.items():
        keys = entry.refs + sum((k for _, k in entry.nulls.values()), ())
        doc = _ascii(inspect.getdoc(getattr(nb, name)) or "")
        section = doc.split("References\n----------", 1)
        if len(section) == 1:
            assert not keys, f"{name}: cites papers its docstring does not"
            continue
        refs_text = section[1]
        assert keys, f"{name}: its docstring has References; add them"
        for key in keys:
            ref = REFERENCES[key]
            surname = _ascii(ref.authors[0].split(",")[0])
            assert surname in refs_text, f"{name}: {key} not in its References"
            assert str(ref.year) in refs_text, f"{name}: {key} year mismatch"


def _render_problems(name, style):
    entry = METHODS[name]
    kwargs = {"alpha": 0.05} if entry.test else {}
    try:
        out = nb.describe_backbone(name, style=style, **kwargs)
    except Exception as err:
        return [f"raised {type(err).__name__}: {err}"]
    problems = []
    if style == "bibtex":
        n_entries = len(entry.refs) + 1 + bool(entry.builtin_mtc)
        if out.count("@") != n_entries:
            problems.append(f"{out.count('@')} BibTeX entries, expected {n_entries}")
        if "keegan_nx_backbone" not in out:
            problems.append("does not cite the package")
    else:
        if entry.label not in out:
            problems.append(f"label {entry.label!r} missing")
        if "nx-backbone version" not in out:
            problems.append("package version missing")
        problems += [
            f"citation {key!r} missing"
            for key in entry.refs
            if REFERENCES[key].cite() not in out
        ]
    return problems


def test_every_method_renders():
    # Every registered method, in every style; one line per failing pair.
    failures = [
        f"{name} ({style}): {problem}"
        for name in sorted(METHODS)
        for style in ("text", "markdown", "bibtex")
        for problem in _render_problems(name, style)
    ]
    assert not failures, "\n".join(failures)


# ---------------------------------------------------------------------------
# describe_backbone
# ---------------------------------------------------------------------------


@pytest.fixture
def les_mis():
    G = nx.les_miserables_graph()
    bb = nb.threshold_filter(nb.disparity_filter(G), "disparity_pvalue", 0.05)
    return G, bb


def test_text_reports_share_kept(les_mis):
    G, bb = les_mis
    text = nb.describe_backbone("disparity_filter", alpha=0.05, original=G, backbone=bb)
    assert "Serrano et al., 2009" in text
    assert "alpha = 0.05, without correction" in text
    assert "9 of 254 edges (3.5%)" in text
    assert "10 of 77 non-isolated nodes (13.0%)" in text
    assert "of the total edge weight" in text
    assert "https://doi.org/10.1073/pnas.0808904106" in text
    version = describe._package_version()
    assert f"version {version}" in text


def test_aliases_and_callables_resolve(les_mis):
    expected = nb.describe_backbone("disparity_filter", alpha=0.05)
    for method in ["disparity", "Disparity_Filter", nb.disparity_filter, nb.disparity]:
        assert nb.describe_backbone(method, alpha=0.05) == expected
    assert "the simple bipartite projection" in nb.describe_backbone("simple")
    assert "the SVH" not in nb.describe_backbone("svh", alpha=0.01)
    assert "(SVH)" in nb.describe_backbone("svh", alpha=0.01)


def test_mtc_wording():
    for mtc, phrase, cite in [
        ("bonferroni", "a Bonferroni correction", None),
        ("holm", "a Holm step-down correction", "Holm, 1979"),
        ("hochberg", "a Hochberg step-up correction", "Hochberg, 1988"),
        ("bh", "Benjamini-Hochberg", "Benjamini & Hochberg, 1995"),
        ("fdr", "Benjamini-Hochberg", "Benjamini & Hochberg, 1995"),
        ("BY", "Benjamini-Yekutieli", "Benjamini & Yekutieli, 2001"),
    ]:
        text = nb.describe_backbone("lans_filter", alpha=0.05, mtc=mtc)
        assert phrase in text, mtc
        assert "for multiple comparisons" in text, mtc
        bib = nb.describe_backbone("lans_filter", alpha=0.05, mtc=mtc, style="bibtex")
        if cite:
            assert cite in text, mtc
            assert bib.count("@") == 3, mtc
        else:
            assert bib.count("@") == 2, mtc


def test_alpha_none_mentions_pvalues():
    text = nb.describe_backbone("disparity_filter", mtc="holm")
    assert "P-values were computed" in text
    assert "Holm" in text


def test_markdown_style(les_mis):
    G, bb = les_mis
    md = nb.describe_backbone(
        "disparity_filter", alpha=0.05, original=G, backbone=bb, style="markdown"
    )
    assert "(`disparity_filter`; Serrano et al., 2009)" in md
    assert "`alpha = 0.05`" in md
    assert "**References**" in md
    assert "- Serrano, M. A." in md
    assert "<https://doi.org/10.1073/pnas.0808904106>" in md


def test_parameters_are_listed():
    text = nb.describe_backbone("lspar", s=0.5)
    assert "Other parameters: s=0.5." in text
    md = nb.describe_backbone("strongest_n_ties", n=2, style="markdown")
    assert "`n=2`" in md


def test_mutual_strongest_ties_are_described():
    either = nb.describe_backbone("strongest_n_ties", n=2, rule="either")
    assert "for every node, its n heaviest" in either
    assert "Brito" not in either
    both = nb.describe_backbone("strongest_n_ties", n=2, rule="both")
    assert "n heaviest of both of their endpoints" in both
    assert "for every node, its n heaviest" not in both
    assert "Brito et al., 1997" in both
    bib = nb.describe_backbone("strongest_n_ties", rule="both", style="bibtex")
    assert r"journal = {Statistics \& Probability Letters}" in bib


def test_disparity_concentration_is_described():
    G = nx.les_miserables_graph()
    scored = nb.disparity_filter(G, a="ml")
    bb = nb.threshold_filter(scored, "disparity_pvalue", 0.05)
    text = nb.describe_backbone(
        "disparity", alpha=0.05, a="ml", original=G, backbone=bb
    )
    assert (
        "symmetric Dirichlet distribution of each node's weight shares with "
        "concentration 1/a, estimated by maximum likelihood (a = 0.525)"
    ) in text
    assert "Marcaccioli & Livan, 2019" in text
    assert "Marcaccioli, R., & Livan, G. (2019)" in text  # reference list
    assert "Other parameters" not in text
    bib = nb.describe_backbone("disparity_filter", a=2, style="bibtex")
    assert "@article{marcaccioli2019" in bib
    md = nb.describe_backbone("disparity_filter", a=2, style="markdown")
    assert "concentration 1/a, `a = 2`" in md
    # Without a backbone the estimate is unknown; a = 1 is the original filter.
    assert "estimated by maximum likelihood;" in nb.describe_backbone(
        "disparity_filter", a="ml"
    )
    assert nb.describe_backbone("disparity_filter", a=1) == nb.describe_backbone(
        "disparity_filter"
    )


def test_count_unit_is_described():
    for name in (
        "marginal_likelihood_filter",
        "hypergeometric_filter",
        "covariate_filter",
        "ecm_filter",
        "direction_filter",
        "noise_corrected_filter",
    ):
        text = nb.describe_backbone(name, alpha=0.05, unit=0.25)
        assert (
            "Edge weights were converted to counts in units of unit = 0.25 "
            "(count = weight / unit) before testing."
        ) in text, name
        assert "Other parameters" not in text, name
        assert nb.describe_backbone(name, unit=1) == nb.describe_backbone(name), name
    # Other methods list unit like any other parameter.
    assert "Other parameters: unit=2." in nb.describe_backbone("lans_filter", unit=2)


def test_noise_corrected_pvalue_method_is_described():
    default = nb.describe_backbone("noise_corrected_filter", alpha=0.05)
    assert "exact binomial p-value" in default
    assert (
        nb.describe_backbone(
            "noise_corrected_filter", alpha=0.05, pvalue_method="binomial"
        )
        == default
    )
    delta = nb.describe_backbone(
        "noise_corrected_filter", alpha=0.05, pvalue_method="delta"
    )
    assert "the paper's delta rule), which is not calibrated" in delta
    assert "Other parameters" not in delta


def test_bibtex_entries():
    bib = nb.describe_backbone("fdsm", alpha=0.05, mtc="bh", style="bibtex")
    keys = re.findall(r"@\w+\{(\w+),", bib)
    assert keys == [
        "neal2021",
        "godard2022",
        "benjamini1995",
        "keegan_nx_backbone",
    ]
    assert "doi = {10.1038/s41598-021-03238-3}" in bib
    misc = nb.describe_backbone("ecm_filter", style="bibtex")
    assert "eprint = {1706.00230}" in misc
    assert "archiveprefix = {arXiv}" in misc


def test_sdsm_edge_constraints_cite_sdsm_ec():
    plain = nb.describe_backbone("sdsm", alpha=0.05)
    assert "Neal & Neal, 2024" not in plain
    ec = nb.describe_backbone("sdsm", alpha=0.05, prohibited=[("a", "b")])
    assert "Neal & Neal, 2024" in ec


def test_excluded_names_are_explained_in_any_case():
    for name in ("BICM", "HypergraphBackbone", "hypergraphbackbone"):
        with pytest.raises(ValueError, match=r"describe 'sdsm' instead|a result class"):
            nb.describe_backbone(name)


def test_signed_backbone_counts_signs():
    G = nx.les_miserables_graph()
    scored = nb.marginal_likelihood_filter(G, signed=True)
    bb = nb.threshold_filter(scored, "ml_pvalue", 0.05)
    n_neg = sum(1 for *_, d in bb.edges(data=True) if d["sign"] < 0)
    n_pos = bb.number_of_edges() - n_neg
    text = nb.describe_backbone("mlf", alpha=0.05, signed=True, original=G, backbone=bb)
    assert "two-tailed" in text
    assert f"{n_pos} are significantly strong (sign +1)" in text
    assert f"and {n_neg} significantly weak (sign -1)" in text


def test_bipartite_backbone():
    B = nx.davis_southern_women_graph()
    women = [n for n, d in B.nodes(data=True) if d["bipartite"] == 0]
    bb = nb.fixedrow(B, women, alpha=0.05)
    text = nb.describe_backbone("fixedrow", alpha=0.05, original=B, backbone=bb)
    assert "Agent pairs were kept" in text
    assert f"{bb.number_of_edges()} edges among {bb.number_of_nodes()} agents" in text
    proj = nb.describe_backbone("hyper_projection")
    assert proj.startswith("We projected the bipartite network with")


def test_hypergraph_backbone():
    H = [(1, 2, 3, 4), (1, 2, 3), (2, 3, 4), (8, 9), (8, 9)]
    kept = nb.maximal_hyperedges(H)
    text = nb.describe_backbone("maximal_hyperedges", original=H, backbone=kept)
    assert "retains 2 of 4 distinct hyperedges (50.0%)" in text
    result = nb.mdl_hypergraph_backbone(H)
    text = nb.describe_backbone("mdl_hypergraph_backbone", original=H, backbone=result)
    assert f"retains {len(result.backbone)} of 4 distinct hyperedges" in text
    assert "Kirkley et al., 2026" in text
    only = nb.describe_backbone("order_filter", backbone=kept, min_order=3)
    assert "The backbone contains 2 hyperedges." in only


def test_svh_has_builtin_correction():
    text = nb.describe_backbone("svh", alpha=0.01)
    assert "Hyperedges were kept" in text
    assert "applied within the method (Benjamini & Hochberg, 1995)" in text
    with pytest.raises(ValueError, match="applies its own"):
        nb.describe_backbone("svh", alpha=0.01, mtc="holm")


def test_exact_test_of_validated_cores():
    assert "exact distribution" in nb.describe_backbone("svc", pvalue_method="exact")
    assert "exact" not in nb.describe_backbone("svc", pvalue_method="binomial")


def test_validated_cores_are_groups_not_hyperedges():
    edges = [(1, 2, 3)] * 3 + [(1, 4), (2, 5), (4, 5)]
    result = nb.statistically_validated_cores(edges, alpha=0.5)
    text = nb.describe_backbone("svc", alpha=0.5, original=edges, backbone=result)
    assert "Groups of nodes were kept if" in text
    assert f"The method validated {len(result.validated)} groups of nodes." in text
    assert "yperedges were kept" not in text
    assert "distinct hyperedges" not in text


def test_hypergraph_methods_refuse_a_graph():
    G = nx.Graph([("ab", "bc")])
    for original, backbone in ((G, [("a", "b")]), ([("a", "b")], G)):
        with pytest.raises(TypeError, match="not graphs"):
            nb.describe_backbone(
                "mdl_hypergraph_backbone", original=original, backbone=backbone
            )


def test_backbone_without_original(les_mis):
    _, bb = les_mis
    text = nb.describe_backbone("disparity_filter", alpha=0.05, backbone=bb)
    assert "The backbone contains 9 edges among 77 nodes." in text


def test_unweighted_original_skips_weight_share():
    G = nx.karate_club_graph()
    for _, _, d in G.edges(data=True):
        d.clear()
    bb = nb.boolean_filter(nb.lspar(G), "sparsify_keep")
    text = nb.describe_backbone("lspar", original=G, backbone=bb)
    assert "of 78 edges" in text
    assert "edge weight" not in text


def test_options_that_change_the_rule_are_described():
    text = nb.describe_backbone("lspar", s=0.3, convention="r")
    assert "floor(d'_u^s)" in text and "ceil" not in text
    assert "ceil(d_u^s)" in nb.describe_backbone("lspar", s=0.3)
    text = nb.describe_backbone("sparsify", s=0.3, filter="threshold")
    assert "whose score is at least s" in text and "top-ranked" not in text
    assert "top-ranked" in nb.describe_backbone("sparsify", s=0.3)
    for kwargs in ({}, {"filter": "threshold"}):
        text = nb.describe_backbone("sparsify", s=0.3, weight="flow", **kwargs)
        assert "scores each node's edges by their attribute 'flow'" in text


def test_numpy_integer_weights_get_a_weight_share(les_mis):
    import numpy as np

    G, bb = les_mis
    H = G.copy()
    for _, _, d in H.edges(data=True):
        d["weight"] = np.int64(d["weight"])
    args = {"alpha": 0.05, "backbone": bb}
    assert nb.describe_backbone(
        "disparity_filter", original=H, **args
    ) == nb.describe_backbone("disparity_filter", original=G, **args)


def test_errors(les_mis):
    G, bb = les_mis
    with pytest.raises(ValueError, match="Unknown method"):
        nb.describe_backbone("no_such_method")
    with pytest.raises(ValueError, match="dispatch wrapper"):
        nb.describe_backbone("backbone_from_weighted")
    with pytest.raises(ValueError, match="result class"):
        nb.describe_backbone("HypergraphBackbone")
    with pytest.raises(TypeError, match="string or a function"):
        nb.describe_backbone(3)
    with pytest.raises(ValueError, match="style"):
        nb.describe_backbone("disparity", style="latex")
    with pytest.raises(ValueError, match="mtc"):
        nb.describe_backbone("disparity", alpha=0.05, mtc="sidak")
    with pytest.raises(ValueError, match="does not produce p-values"):
        nb.describe_backbone("jaccard_backbone", alpha=0.05)
    with pytest.raises(ValueError, match="does not produce p-values"):
        nb.describe_backbone("metric_backbone", mtc="bh")
    with pytest.raises(ValueError, match="no signed"):
        nb.describe_backbone("glab_filter", alpha=0.05, signed=True)
    with pytest.raises(TypeError, match="backbone must be"):
        nb.describe_backbone("disparity", alpha=0.05, original=G, backbone=[1])
    with pytest.raises(TypeError, match="original must be"):
        nb.describe_backbone("disparity", alpha=0.05, original=[1], backbone=bb)


def test_package_version_fallback(monkeypatch):
    from importlib.metadata import PackageNotFoundError

    def missing(_):
        raise PackageNotFoundError

    monkeypatch.setattr(describe, "_pkg_version", missing)
    assert "version unknown" in nb.describe_backbone("lspar")


def test_describe_without_optional_dependencies():
    _run(
        """
        import networkx as nx
        import nx_backbone as nb
        G = nx.les_miserables_graph()
        bb = nb.threshold_filter(nb.disparity_filter(G), "disparity_pvalue", 0.05)
        text = nb.describe_backbone("disparity", alpha=0.05, mtc="holm",
                                    original=G, backbone=bb)
        assert "Serrano et al., 2009" in text
        assert "@article{serrano2009," in nb.describe_backbone(
            "disparity", style="bibtex")
        """
    )


# ---------------------------------------------------------------------------
# Tutorial
# ---------------------------------------------------------------------------


def test_mixed_core_is_reported():
    text = nb.describe_backbone("s_core_backbone", s=5, weight_exponent=0.5)
    assert (
        "k^(1 - x) s^x with x = 0.5 (Opsahl et al., 2010; Garas et al., 2012)" in text
    )
    plain = nb.describe_backbone("s_core_backbone", s=5, weight_exponent=1)
    assert plain == nb.describe_backbone("s_core_backbone", s=5)
    assert "Opsahl" not in plain


def test_closure_statistic_is_reported():
    text = nb.describe_backbone("transitivity_filter", alpha=0.05, statistic="closure")
    assert "closed four-paths" in text and "Opsahl, T. (2013)" in text
    plain = nb.describe_backbone("transitivity_filter", alpha=0.05, statistic="shared")
    assert "Opsahl" not in plain and "statistic" not in plain


@pytest.mark.parametrize("name", ["dice_backbone", "cosine_backbone"])
def test_weights_of_similarity_scores_are_reported(name):
    text = nb.describe_backbone(name, weight="value")
    assert "edge weights 'value'" in text and "Opsahl & Panzarasa, 2009" in text
    assert nb.describe_backbone(name, weight=None) == nb.describe_backbone(name)


def test_a_partial_passes_on_an_option_called_method():
    """``describe_backbone(f, method="lans")`` cannot say it: *method* is f."""
    text = nb.describe_backbone(partial(nb.multiple_linkage_analysis, method="lans"))
    assert "(LANS)" in text and "Foti et al., 2011" in text
    assert "ideal distributions" not in text
    assert "p-value was at most alpha = 0.05" in text  # its default
    assert "method='lans'" in text
    with pytest.raises(ValueError, match="does not produce p-values"):
        nb.describe_backbone(nb.multiple_linkage_analysis, alpha=0.05)

    text = nb.describe_backbone(
        partial(nb.noise_corrected_filter, method="zscore", signed=True), alpha=0.01
    )
    assert "z-score form" in text and "exact binomial" not in text
    assert "alpha = 0.01" in text and "two-tailed" in text
    text = nb.describe_backbone(nb.noise_corrected_filter, pvalue_method="delta")
    assert "exact binomial" not in text

    text = nb.describe_backbone(partial(nb.kalman_backbone, method="disparity"))
    assert "In every step the edges were scored with the disparity filter" in text
    plain = partial(nb.disparity_filter)
    assert nb.describe_backbone(plain) == nb.describe_backbone(nb.disparity_filter)
    with pytest.raises(TypeError, match="keyword arguments only"):
        nb.describe_backbone(partial(nb.disparity_filter, nx.Graph()))


def test_sentences_are_true_for_the_options():
    text = nb.describe_backbone("hyper_projection")
    assert "each divided by its degree. " in text
    assert "Newman, 2001a; Newman, 2001b" in text
    assert "Newman, M. E. J. (2001b). Scientific" in text
    text = nb.describe_backbone("hyper_projection", newman=True)
    assert "each divided by its degree minus 1" in text
    assert "Coscia" not in text

    text = nb.describe_backbone("kalman_backbone", mode="filter")
    assert "moother" not in text and "Rauch" not in text
    assert "Rauch-Tung-Striebel smoother" in nb.describe_backbone("kalman_backbone")
    S = [nx.les_miserables_graph()] * 3
    H = nb.kalman_backbone(S, "disparity", half_life=2, mode="filter", n_sim=9, seed=1)
    text = nb.describe_backbone("kalman_backbone", original=H, backbone=H)
    assert "moothe" not in text
    assert "Each step's filtered estimate used only past and current steps" in text

    with pytest.raises(ValueError, match="pvalue=True"):
        nb.describe_backbone("weight_trend", alpha=0.05)
    text = nb.describe_backbone("weight_trend", alpha=0.05, pvalue=True)
    assert "p-value was below alpha = 0.05" in text


def test_a_method_without_a_null_model_is_not_given_one():
    G = nb.transform_weights(nx.les_miserables_graph(), math.log1p)
    for method, what in (
        (nb.maximum_spanning_tree_backbone, "method"),
        (nb.disparity_filter, "null model"),
    ):
        text = nb.describe_backbone(method, original=G, backbone=method(G))
        assert f"so the {what} applies to the transformed weights" in text


def test_shares_count_what_the_original_has():
    text = nb.describe_backbone(
        "maximal_hyperedges", original=[(1, 2), (), (1,)], backbone=[(1, 2)]
    )
    assert "retains 1 of 2 distinct hyperedges (50.0%)" in text
    text = nb.describe_backbone(
        "disparity_filter", original=nx.path_graph(3), backbone=nx.complete_graph(4)
    )
    assert "retains 2 of 2 edges (100.0%) and 3 of 3 non-isolated nodes" in text
