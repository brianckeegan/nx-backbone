"""Methods-section text and citations for a backbone.

:func:`~nx_backbone.describe_backbone` is the counterpart of the
``narrative`` option of Neal's *Backbone 3.0* R package: it returns a short methods paragraph naming
the method and its null model, the parameters, the multiple-testing
correction, how much of the network was kept, and the papers to cite
(including this package and its version).

The text is built from one registry, :data:`METHODS`, which maps the name of
every public scoring or extraction function to a one-sentence description and
the keys of its references in :data:`REFERENCES` (taken from the functions'
own *References* sections).  The coverage policy is:

- **Described**: every public function of the ``statistical``,
  ``structural``, ``proximity``, ``hybrid``, ``bipartite``, ``hypergraph``,
  ``unweighted`` and ``temporal`` modules that scores edges (or nodes, pairs
  or hyperedges) or extracts a backbone, including the bipartite projections.
  Short aliases such as ``disparity`` or ``svh`` and the method names
  accepted by the dispatch wrappers (``"global"``, ``"simple"``, ...) are
  resolved through :data:`ALIASES`.
- **Not described** (:data:`EXCLUDED`, with the reason for each): the
  dispatch wrappers (describe the method they dispatch to), null-model
  building blocks (``bicm``, ``fastball``), hypergraph helpers that are not
  backbones, result classes, and the temporal-network format conversions
  of ``temporal`` (that module also holds the temporal backbone methods, so
  it is not a helper module).
- The helper modules ``filters``, ``measures``, ``hypergraph_io``,
  ``temporal_io``, ``visualization``, ``describe``, ``convert`` and
  ``datasets`` are not methods and are skipped.

:data:`SCORE_KEYS` maps each static weighted or unweighted method to the
edge attribute a cut uses (its p-value, score or ``*_keep`` flag);
:func:`~nx_backbone.backbone_stability` reads it to apply the same cut
to every snapshot.

The test suite checks that every public name falls in one of these groups, so
a new method cannot be added without a registry entry.
"""

from __future__ import annotations

import inspect
from dataclasses import dataclass, field, replace
from functools import partial
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as _pkg_version
from numbers import Real
from typing import TYPE_CHECKING

import networkx as nx

from nx_backbone._params import check_alpha

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping
    from typing import Any

    from nx_backbone._typing import Hyperedges
    from nx_backbone.hypergraph import (
        HypergraphBackbone,
        HypergraphSparsifier,
        ValidatedHypergraph,
    )

__all__ = ["describe_backbone"]

PACKAGE = "nx-backbone"
REPOSITORY = "https://github.com/brianckeegan/nx-backbone"
#: Year in the citation of the package, the same as in the README.
CITATION_YEAR = 2026

#: Modules whose public functions are helpers rather than backbone methods.
HELPER_MODULES = frozenset(
    {
        "filters",
        "measures",
        "hypergraph_io",
        "temporal_io",
        "visualization",
        "describe",
        "convert",
        "datasets",
    }
)


# ---------------------------------------------------------------------------
# References
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Reference:
    """A bibliography entry, rendered as an in-text citation, text or BibTeX.

    ``kind`` is the BibTeX entry type (``"article"``, ``"inproceedings"``,
    ``"book"`` or ``"misc"``); ``venue`` is the journal, proceedings or
    publisher.  ``eprint`` is an arXiv identifier.
    """

    key: str
    kind: str
    authors: tuple
    year: int
    title: str
    venue: str = ""
    volume: str = ""
    number: str = ""
    pages: str = ""
    doi: str = ""
    eprint: str = ""

    def cite(self):
        """In-text citation such as ``"Serrano et al., 2009"``."""
        names = [a.split(",")[0] for a in self.authors]
        if len(names) == 1:
            who = names[0]
        elif len(names) == 2:
            who = f"{names[0]} & {names[1]}"
        else:
            who = f"{names[0]} et al."
        return f"{who}, {self.year}{self.suffix}"

    @property
    def suffix(self):
        """The letter that tells two works of one author and year apart."""
        return self.key[-1] if self.key[-1].isalpha() else ""

    def text(self, markdown=False):
        """Full reference in APA-like style."""
        authors = list(self.authors)
        if len(authors) > 1:
            who = ", ".join(authors[:-1]) + ", & " + authors[-1]
        else:
            who = authors[0]
        parts = [f"{who} ({self.year}{self.suffix}). {self.title}."]
        venue = f"*{self.venue}*" if markdown and self.venue else self.venue
        if self.kind == "misc" and self.eprint:
            parts.append(f"arXiv:{self.eprint}.")
        elif venue:
            detail = venue
            if self.volume:
                vol = f"*{self.volume}*" if markdown else self.volume
                detail += f", {vol}"
                if self.number:
                    detail += f"({self.number})"
            if self.pages:
                detail += f", {self.pages.replace('--', '-')}"
            parts.append(detail + ".")
        if self.doi:
            url = f"https://doi.org/{self.doi}"
            parts.append(f"<{url}>" if markdown else url)
        return " ".join(parts)

    def bibtex(self):
        """BibTeX entry."""
        field_name = {"article": "journal", "inproceedings": "booktitle"}.get(
            self.kind, "publisher"
        )
        fields = [
            ("author", " and ".join(self.authors)),
            ("title", self.title),
            (field_name, "" if self.kind == "misc" else self.venue.replace("&", r"\&")),
            ("volume", self.volume),
            ("number", self.number),
            ("pages", self.pages),
            ("year", str(self.year)),
            ("doi", self.doi),
        ]
        if self.eprint:
            fields += [("eprint", self.eprint), ("archiveprefix", "arXiv")]
        body = ",\n".join(f"  {k} = {{{v}}}" for k, v in fields if v)
        return f"@{self.kind}{{{self.key},\n{body}\n}}"


def _refs(*entries):
    return {r.key: r for r in entries}


#: Bibliography of every method in :data:`METHODS` and every correction in
#: :func:`~nx_backbone.adjust_pvalues`, keyed by BibTeX key.
REFERENCES = _refs(
    # --- statistical -------------------------------------------------------
    Reference(
        "serrano2009", "article",
        ("Serrano, M. A.", "Boguñá, M.", "Vespignani, A."), 2009,
        "Extracting the multiscale backbone of complex weighted networks",
        "Proceedings of the National Academy of Sciences", "106", "16",
        "6483--6488", doi="10.1073/pnas.0808904106",
    ),
    Reference(
        "coscia2017", "inproceedings", ("Coscia, M.", "Neffke, F. M."), 2017,
        "Network backboning with noisy data",
        "Proceedings of the IEEE International Conference on Data Engineering "
        "(ICDE)", pages="425--436", doi="10.1109/ICDE.2017.100",
        eprint="1701.07336",
    ),
    Reference(
        "coscia2019", "inproceedings", ("Coscia, M.", "Rossi, L."), 2019,
        "The impact of projection and backboning on network topologies",
        "Proceedings of the IEEE/ACM International Conference on Advances in "
        "Social Networks Analysis and Mining (ASONAM)",
        pages="286--293", doi="10.1145/3341161.3342862", eprint="1906.09081",
    ),
    Reference(
        "newman2001a", "article", ("Newman, M. E. J.",), 2001,
        "Scientific collaboration networks. I. Network construction and "
        "fundamental results", "Physical Review E", "64", pages="016131",
        doi="10.1103/PhysRevE.64.016131",
    ),
    Reference(
        "newman2001b", "article", ("Newman, M. E. J.",), 2001,
        "Scientific collaboration networks. II. Shortest paths, weighted "
        "networks, and centrality", "Physical Review E", "64", pages="016132",
        doi="10.1103/PhysRevE.64.016132",
    ),
    Reference(
        "zhou2007", "article",
        ("Zhou, T.", "Ren, J.", "Medo, M.", "Zhang, Y.-C."), 2007,
        "Bipartite network projection and personal recommendation",
        "Physical Review E", "76", pages="046115",
        doi="10.1103/PhysRevE.76.046115",
    ),
    Reference(
        "yildirim2014", "article", ("Yildirim, M. A.", "Coscia, M."), 2014,
        "Using random walks to generate associations between objects",
        "PLoS ONE", "9", "8", "e104813", doi="10.1371/journal.pone.0104813",
    ),
    Reference(
        "dianati2016", "article", ("Dianati, N.",), 2016,
        "Unwinding the hairball graph: Pruning algorithms for weighted "
        "complex networks", "Physical Review E", "93", pages="012304",
        doi="10.1103/PhysRevE.93.012304",
    ),
    Reference(
        "casiraghi2017", "inproceedings",
        ("Casiraghi, G.", "Nanumyan, V.", "Scholtes, I.", "Schweitzer, F."),
        2017,
        "From relational data to graphs: Inferring significant links using "
        "generalized hypergeometric ensembles",
        "Social Informatics (SocInfo 2017)", pages="111--120",
        doi="10.1007/978-3-319-67256-4_11",
    ),
    Reference(
        "casiraghi2021", "article", ("Casiraghi, G.", "Nanumyan, V."), 2021,
        "Configuration models as an urn problem", "Scientific Reports", "11",
        pages="13416", doi="10.1038/s41598-021-92519-y",
    ),
    Reference(
        "santossilva2006", "article",
        ("Santos Silva, J. M. C.", "Tenreyro, S."), 2006,
        "The log of gravity", "Review of Economics and Statistics", "88", "4",
        "641--658", doi="10.1162/rest.88.4.641",
    ),
    Reference(
        "krivitsky2012", "article", ("Krivitsky, P. N.",), 2012,
        "Exponential-family random graph models for valued networks",
        "Electronic Journal of Statistics", "6", pages="1100--1128",
        doi="10.1214/12-EJS696",
    ),
    Reference(
        "gemmetto2017", "misc",
        ("Gemmetto, V.", "Cardillo, A.", "Garlaschelli, D."), 2017,
        "Irreducible network backbones: unbiased graph filtering via maximum "
        "entropy", eprint="1706.00230",
    ),
    Reference(
        "marcaccioli2019", "article", ("Marcaccioli, R.", "Livan, G."), 2019,
        "A Pólya urn approach to information filtering in complex networks",
        "Nature Communications", "10", pages="745",
        doi="10.1038/s41467-019-08667-3",
    ),
    Reference(
        "foti2011", "article",
        ("Foti, N. J.", "Hughes, J. M.", "Rockmore, D. N."), 2011,
        "Nonparametric sparsification of complex multiscale networks",
        "PLoS ONE", "6", "2", "e16431", doi="10.1371/journal.pone.0016431",
    ),
    Reference(
        "radicchi2011", "article",
        ("Radicchi, F.", "Ramasco, J. J.", "Fortunato, S."), 2011,
        "Information filtering in complex weighted networks",
        "Physical Review E", "83", "4", "046101",
        doi="10.1103/PhysRevE.83.046101",
    ),
    Reference(
        "vannuffel2007", "article", ("Van Nuffel, N.",), 2007,
        "Determination of the number of significant flows in "
        "origin-destination specific analysis: the case of commuting in "
        "Flanders", "Regional Studies", "41", "4", "509--524",
        doi="10.1080/00343400701281808",
    ),
    Reference(
        "vannuffel2010", "article",
        ("Van Nuffel, N.", "Derudder, B.", "Witlox, F."), 2010,
        "Even important connections are not always meaningful: on the use "
        "of a polarisation measure in a typology of European cities in air "
        "transport networks", "Tijdschrift voor Economische en Sociale "
        "Geografie", "101", "3", "333--348",
        doi="10.1111/j.1467-9663.2009.00547.x",
    ),
    Reference(
        "weaver1954", "article", ("Weaver, J. C.",), 1954,
        "Crop-combination regions in the Middle West", "Geographical Review",
        "44", "2", "175--200", doi="10.2307/212355",
    ),
    Reference(
        "kirkley2025", "article", ("Kirkley, A.",), 2025,
        "Fast nonparametric inference of network backbones for weighted graph "
        "sparsification", "Physical Review X", "15", pages="031013",
        doi="10.1103/4pg6-mtmt",
    ),
    Reference(
        "yassin2023", "article",
        ("Yassin, A.", "Haidar, A.", "Cherifi, H.", "Seba, H.", "Togni, O."),
        2023,
        "An evaluation tool for backbone extraction techniques in weighted "
        "complex networks", "Scientific Reports", "13", pages="17000",
        doi="10.1038/s41598-023-42076-3",
    ),
    # --- structural --------------------------------------------------------
    Reference(
        "brito1997", "article",
        ("Brito, M. R.", "Chávez, E. L.", "Quiroz, A. J.", "Yukich, J. E."), 1997,
        "Connectivity of the mutual k-nearest-neighbor graph in clustering and "
        "outlier detection", "Statistics & Probability Letters", "35", "1",
        "33--42", doi="10.1016/S0167-7152(96)00213-1",
    ),
    Reference(
        "satuluri2011", "inproceedings",
        ("Satuluri, V.", "Parthasarathy, S.", "Ruan, Y."), 2011,
        "Local graph sparsification for scalable clustering",
        "Proceedings of the ACM SIGMOD International Conference on Management "
        "of Data", pages="721--732", doi="10.1145/1989323.1989399",
    ),
    Reference(
        "nystuen1961", "article", ("Nystuen, J. D.", "Dacey, M. F."), 1961,
        "A graph theory interpretation of nodal regions",
        "Papers in Regional Science", "7", "1", "29--42",
        doi="10.1111/j.1435-5597.1961.tb01769.x",
    ),
    Reference(
        "girvan2002", "article", ("Girvan, M.", "Newman, M. E. J."), 2002,
        "Community structure in social and biological networks",
        "Proceedings of the National Academy of Sciences", "99", "12",
        "7821--7826", doi="10.1073/pnas.122653799",
    ),
    Reference(
        "freeman1978", "article", ("Freeman, L. C.",), 1978,
        "Centrality in social networks: conceptual clarification",
        "Social Networks", "1", "3", "215--239",
        doi="10.1016/0378-8733(78)90021-7",
    ),
    Reference(
        "grady2012", "article",
        ("Grady, D.", "Thiemann, C.", "Brockmann, D."), 2012,
        "Robust classification of salient links in complex networks",
        "Nature Communications", "3", pages="864", doi="10.1038/ncomms1847",
    ),
    Reference(
        "simas2021", "article",
        ("Simas, T.", "Correia, R. B.", "Rocha, L. M."), 2021,
        "The distance backbone of complex networks",
        "Journal of Complex Networks", "9", "6", "cnab021",
        doi="10.1093/comnet/cnab021",
    ),
    Reference(
        "althofer1993", "article",
        ("Althöfer, I.", "Das, G.", "Dobkin, D.", "Joseph, D.", "Soares, J."), 1993,
        "On sparse spanners of weighted graphs",
        "Discrete & Computational Geometry", "9", pages="81-100",
        doi="10.1007/BF02189308",
    ),
    Reference(
        "slater2009", "article", ("Slater, P. B.",), 2009,
        "A two-stage algorithm for extracting the multiscale backbone of "
        "complex weighted networks",
        "Proceedings of the National Academy of Sciences", "106", "26", "E66",
        doi="10.1073/pnas.0904725106",
    ),
    Reference(
        "eidsaa2013", "article", ("Eidsaa, M.", "Almaas, E."), 2013,
        "s-core network decomposition: A generalization of k-core analysis to "
        "weighted networks", "Physical Review E", "88", "6", "062819",
        doi="10.1103/PhysRevE.88.062819",
    ),
    Reference(
        "katifori2010", "article",
        ("Katifori, E.", "Szöllősi, G. J.", "Magnasco, M. O."), 2010,
        "Damage and fluctuations induce loops in optimal transport networks",
        "Physical Review Letters", "104", pages="048704",
        doi="10.1103/PhysRevLett.104.048704", eprint="0906.0006",
    ),
    Reference(
        "ghosh2008", "article", ("Ghosh, A.", "Boyd, S.", "Saberi, A."), 2008,
        "Minimizing effective resistance of a graph",
        "SIAM Review", "50", "1", "37--66",
        doi="10.1137/050645452",
    ),
    Reference(
        "spielman2011", "article", ("Spielman, D. A.", "Srivastava, N."), 2011,
        "Graph sparsification by effective resistances",
        "SIAM Journal on Computing", "40", "6", "1913--1926",
        doi="10.1137/080734029",
    ),
    Reference(
        "batson2009", "inproceedings",
        ("Batson, J. D.", "Spielman, D. A.", "Srivastava, N."), 2009,
        "Twice-Ramanujan sparsifiers",
        "Proceedings of the 41st Annual ACM Symposium on Theory of Computing",
        pages="255--262", doi="10.1145/1536414.1536451",
    ),
    Reference(
        "ollivier2009", "article", ("Ollivier, Y.",), 2009,
        "Ricci curvature of Markov chains on metric spaces",
        "Journal of Functional Analysis", "256", "3", "810--864",
        doi="10.1016/j.jfa.2008.11.001",
    ),
    Reference(
        "ni2019", "article",
        ("Ni, C.-C.", "Lin, Y.-Y.", "Luo, F.", "Gao, J."), 2019,
        "Community detection on networks with Ricci flow",
        "Scientific Reports", "9", pages="9984",
        doi="10.1038/s41598-019-46380-9",
    ),
    Reference(
        "jiang2011", "article",
        ("Jiang, X.", "Lim, L.-H.", "Yao, Y.", "Ye, Y."), 2011,
        "Statistical ranking and combinatorial Hodge theory",
        "Mathematical Programming", "127", "1", "203--244",
        doi="10.1007/s10107-010-0419-x",
    ),
    Reference(
        "boissonnat2020", "inproceedings", ("Boissonnat, J.-D.", "Pritam, S."), 2020,
        "Edge collapse and persistence of flag complexes",
        "36th International Symposium on Computational Geometry (SoCG 2020)",
        pages="19:1--19:15", volume="164", doi="10.4230/LIPIcs.SoCG.2020.19",
    ),
    Reference(
        "zhang2018", "article",
        ("Zhang, R. J.", "Stanley, H. E.", "Ye, F. Y."), 2018,
        "Extracting h-backbone as a core structure in weighted networks",
        "Scientific Reports", "8", pages="14356",
        doi="10.1038/s41598-018-32430-1",
    ),
    Reference(
        "rajeh2022", "inproceedings",
        ("Rajeh, S.", "Savonnet, M.", "Leclercq, E.", "Cherifi, H."), 2022,
        "Modularity-based backbone extraction in weighted complex networks",
        "NetSci-X 2022", pages="67--79",
        volume="13197", doi="10.1007/978-3-030-97240-0_6",
    ),
    Reference(
        "barber2007", "article", ("Barber, M. J.",), 2007,
        "Modularity and community detection in bipartite networks",
        "Physical Review E", "76", "6", "066102",
        doi="10.1103/PhysRevE.76.066102",
    ),
    Reference(
        "zhang2008", "article",
        ("Zhang, P.", "Wang, J.", "Li, X.", "Li, M.", "Di, Z.", "Fan, Y."), 2008,
        "Clustering coefficient and community structure of bipartite networks",
        "Physica A", "387", "27", "6869--6875",
        doi="10.1016/j.physa.2008.09.006",
    ),
    Reference(
        "opsahl2009", "article", ("Opsahl, T.", "Panzarasa, P."), 2009,
        "Clustering in weighted networks",
        "Social Networks", "31", "2", "155--163",
        doi="10.1016/j.socnet.2009.02.002",
    ),
    Reference(
        "opsahl2010", "article",
        ("Opsahl, T.", "Agneessens, F.", "Skvoretz, J."), 2010,
        "Node centrality in weighted networks: Generalizing degree and shortest paths",
        "Social Networks", "32", "3", "245--251",
        doi="10.1016/j.socnet.2010.03.006",
    ),
    Reference(
        "garas2012", "article",
        ("Garas, A.", "Schweitzer, F.", "Havlin, S."), 2012,
        "A k-shell decomposition method for weighted networks",
        "New Journal of Physics", "14", pages="083030",
        doi="10.1088/1367-2630/14/8/083030",
    ),
    Reference(
        "magelinski2021", "article",
        ("Magelinski, T.", "Bartulovic, M.", "Carley, K. M."), 2021,
        "Measuring node contribution to community structure with modularity "
        "vitality",
        "IEEE Transactions on Network Science and Engineering", "8", "1",
        "707--723", doi="10.1109/TNSE.2020.3049068",
    ),
    Reference(
        "tumminello2005", "article",
        ("Tumminello, M.", "Aste, T.", "Di Matteo, T.", "Mantegna, R. N."),
        2005, "A tool for filtering information in complex systems",
        "Proceedings of the National Academy of Sciences", "102", "30",
        "10421--10426",
        doi="10.1073/pnas.0500298102",
    ),
    Reference(
        "berry2019", "article", ("Berry, T.", "Sauer, T."), 2019,
        "Consistent manifold representation for topological data analysis",
        "Foundations of Data Science", "1", "1", "1--38",
        doi="10.3934/fods.2019001",
    ),
    Reference(
        "dimitriadis2017", "article",
        ("Dimitriadis, S. I.", "Salis, C.", "Tarnanas, I.", "Linden, D. E."),
        2017, "Topological filtering of dynamic functional brain networks unfolds "
        "informative chronnectomics: A novel data-driven thresholding scheme based "
        "on orthogonal minimal spanning trees (OMSTs)",
        "Frontiers in Neuroinformatics", "11", pages="28",
        doi="10.3389/fninf.2017.00028",
    ),
    Reference(
        "massara2016", "article",
        ("Massara, G. P.", "Di Matteo, T.", "Aste, T."),
        2016, "Network filtering for big data: Triangulated maximally filtered graph",
        "Journal of Complex Networks", "5", "2", "161--178", "10.1093/comnet/cnw015",
    ),
    # --- proximity ---------------------------------------------------------
    Reference(
        "jaccard1901", "article", ("Jaccard, P.",), 1901,
        "Distribution de la flore alpine dans le bassin des Dranses et dans "
        "quelques regions voisines",
        "Bulletin de la Societe Vaudoise des Sciences Naturelles", "37",
        pages="241--272",
        doi="10.5169/seals-266440",
    ),
    Reference(
        "dice1945", "article", ("Dice, L. R.",), 1945,
        "Measures of the amount of ecologic association between species",
        "Ecology", "26", "3", "297--302",
        doi="10.2307/1932409",
    ),
    Reference(
        "salton1983", "book", ("Salton, G.", "McGill, M. J."), 1983,
        "Introduction to Modern Information Retrieval", "McGraw-Hill",
    ),
    Reference(
        "ravasz2002", "article",
        ("Ravasz, E.", "Somera, A. L.", "Mongru, D. A.", "Oltvai, Z. N.",
         "Barabási, A.-L."), 2002,
        "Hierarchical organization of modularity in metabolic networks",
        "Science", "297", "5586", "1551--1555",
        doi="10.1126/science.1073374",
    ),
    Reference(
        "leicht2006", "article",
        ("Leicht, E. A.", "Holme, P.", "Newman, M. E. J."), 2006,
        "Vertex similarity in networks", "Physical Review E", "73", "2",
        "026120",
        doi="10.1103/PhysRevE.73.026120",
    ),
    Reference(
        "barabasi1999", "article", ("Barabási, A.-L.", "Albert, R."), 1999,
        "Emergence of scaling in random networks", "Science", "286", "5439",
        "509--512",
        doi="10.1126/science.286.5439.509",
    ),
    Reference(
        "adamic2003", "article", ("Adamic, L. A.", "Adar, E."), 2003,
        "Friends and neighbors on the Web", "Social Networks", "25", "3",
        "211--230",
        doi="10.1016/S0378-8733(03)00009-1",
    ),
    Reference(
        "zhou2009", "article", ("Zhou, T.", "Lü, L.", "Zhang, Y.-C."), 2009,
        "Predicting missing links via local information",
        "European Physical Journal B", "71", "4", "623--630",
        doi="10.1140/epjb/e2009-00335-8",
    ),
    Reference(
        "libennowell2007", "article",
        ("Liben-Nowell, D.", "Kleinberg, J."), 2007,
        "The link-prediction problem for social networks",
        "Journal of the American Society for Information Science and "
        "Technology", "58", "7", "1019--1031",
        doi="10.1002/asi.20591",
    ),
    Reference(
        "lu2009", "article", ("Lü, L.", "Jin, C.-H.", "Zhou, T."), 2009,
        "Similarity index based on local paths for link prediction of "
        "complex networks", "Physical Review E", "80", "4", "046122",
        doi="10.1103/PhysRevE.80.046122",
    ),
    Reference(
        "guimera2009", "article", ("Guimerà, R.", "Sales-Pardo, M."), 2009,
        "Missing and spurious interactions and the reconstruction of complex "
        "networks", "Proceedings of the National Academy of Sciences", "106",
        "52", "22073--22078", "10.1073/pnas.0908366106",
    ),
    # --- hybrid ------------------------------------------------------------
    Reference(
        "zhang2014", "article",
        ("Zhang, X.", "Zhang, Z.", "Zhao, H.", "Wang, Q.", "Zhu, J."), 2014,
        "Extracting the globally and locally adaptive backbone of complex "
        "networks", "PLoS ONE", "9", "6", "e100428",
        doi="10.1371/journal.pone.0100428",
    ),
    # --- bipartite ---------------------------------------------------------
    Reference(
        "jo2020", "misc",
        ("Jo, W. S.", "Park, J.", "Luhur, A.", "Kim, B. J.", "Ahn, Y.-Y."), 2020,
        "Extracting hierarchical backbones from bipartite networks",
        doi="10.48550/arXiv.2002.07239", eprint="2002.07239",
    ),
    Reference(
        "opsahl2013", "article", ("Opsahl, T.",), 2013,
        "Triadic closure in two-mode networks: Redefining the global and local "
        "clustering coefficients",
        "Social Networks", "35", "2", "159--167",
        doi="10.1016/j.socnet.2011.07.001",
    ),
    Reference(
        "ramirez2026", "article",
        ("Ramirez, L. S.", "Aliakbarisani, R.", "Serrano, M. Á.", "Boguñá, M."),
        2026, "Extracting the transitivity backbone of bipartite networks",
        "Nature Communications", "17", pages="8111",
        doi="10.1038/s41467-026-74723-4", eprint="2509.18726",
    ),
    Reference(
        "neal2014", "article", ("Neal, Z. P.",), 2014,
        "The backbone of bipartite projections: Inferring relationships from "
        "co-authorship, co-sponsorship, co-attendance and other co-behaviors",
        "Social Networks", "39", pages="84--97",
        doi="10.1016/j.socnet.2014.06.001",
    ),
    Reference(
        "neal2024", "inproceedings", ("Neal, Z. P.", "Neal, J. W."), 2024,
        "Stochastic Degree Sequence Model with Edge Constraints (SDSM-EC) for "
        "Backbone Extraction", "Complex Networks & Their Applications XII", pages="127--136",
        doi="10.1007/978-3-031-53468-3_11",
    ),
    Reference(
        "neal2021", "article",
        ("Neal, Z. P.", "Domagalski, R.", "Sagan, B."), 2021,
        "Comparing alternatives to the fixed degree sequence model for "
        "extracting the backbone of bipartite projections",
        "Scientific Reports", "11", pages="23929",
        doi="10.1038/s41598-021-03238-3",
    ),
    Reference(
        "godard2022", "article", ("Godard, K.", "Neal, Z. P."), 2022,
        "fastball: a fast algorithm to randomly sample bipartite graphs with "
        "fixed degree sequences", "Journal of Complex Networks", "10", "6",
        "cnac049", doi="10.1093/comnet/cnac049",
    ),
    # --- hypergraph --------------------------------------------------------
    Reference(
        "kirkley2026", "misc",
        ("Kirkley, A.", "Felippe, H.", "Malizia, F.", "Battiston, F."), 2026,
        "Hypergraph backboning", eprint="2606.00893",
    ),
    Reference(
        "lee2023", "inproceedings", ("Lee, J. R.",), 2023,
        "Spectral hypergraph sparsification via chaining",
        "Proceedings of the 55th Annual ACM Symposium on Theory of Computing "
        "(STOC 2023)", pages="207--218", doi="10.1145/3564246.3585165",
        eprint="2209.04539",
    ),
    Reference(
        "musciotto2021", "article",
        ("Musciotto, F.", "Battiston, F.", "Mantegna, R. N."), 2021,
        "Detecting informative higher-order interactions in statistically "
        "validated hypergraphs", "Communications Physics", "4", pages="218",
        doi="10.1038/s42005-021-00710-4",
    ),
    # --- unweighted --------------------------------------------------------
    Reference(
        "neal2022", "article", ("Neal, Z. P.",), 2022,
        "backbone: An R package to extract network backbones", "PLoS ONE",
        "17", "5", "e0269137", doi="10.1371/journal.pone.0269137",
    ),
    Reference(
        "lindner2015", "inproceedings",
        ("Lindner, G.", "Staudt, C. L.", "Hamann, M.", "Meyerhenke, H.",
         "Wagner, D."), 2015,
        "Structure-preserving sparsification of social networks",
        "Proceedings of the 2015 IEEE/ACM International Conference on "
        "Advances in Social Networks Analysis and Mining (ASONAM)",
        pages="448--454",
        doi="10.1145/2808797.2809313",
    ),
    Reference(
        "hamann2016", "article",
        ("Hamann, M.", "Lindner, G.", "Meyerhenke, H.", "Staudt, C. L.",
         "Wagner, D."), 2016,
        "Structure-preserving sparsification methods for social networks",
        "Social Network Analysis and Mining", "6", "1", "22",
        doi="10.1007/s13278-016-0332-2",
    ),
    # --- multiple-testing corrections ---------------------------------------
    Reference(
        "holm1979", "article", ("Holm, S.",), 1979,
        "A simple sequentially rejective multiple test procedure",
        "Scandinavian Journal of Statistics", "6", "2", "65--70",
    ),
    Reference(
        "hochberg1988", "article", ("Hochberg, Y.",), 1988,
        "A sharper Bonferroni procedure for multiple tests of significance",
        "Biometrika", "75", "4", "800--802",
        doi="10.1093/biomet/75.4.800",
    ),
    Reference(
        "benjamini1995", "article", ("Benjamini, Y.", "Hochberg, Y."), 1995,
        "Controlling the false discovery rate: a practical and powerful "
        "approach to multiple testing",
        "Journal of the Royal Statistical Society: Series B", "57", "1",
        "289--300",
        doi="10.1111/j.2517-6161.1995.tb02031.x",
    ),
    Reference(
        "benjamini2001", "article", ("Benjamini, Y.", "Yekutieli, D."), 2001,
        "The control of the false discovery rate in multiple testing under "
        "dependency", "Annals of Statistics", "29", "4", "1165--1188",
        doi="10.1214/aos/1013699998",
    ),
    Reference(
        "kalman1960", "article", ("Kalman, R. E.",), 1960,
        "A new approach to linear filtering and prediction problems",
        "Journal of Basic Engineering", "82", "1", "35--45",
        doi="10.1115/1.3662552",
    ),
    Reference(
        "rabiner1989", "article", ("Rabiner, L. R.",), 1989,
        "A tutorial on hidden Markov models and selected applications in "
        "speech recognition",
        "Proceedings of the IEEE", "77", "2", "257--286",
        doi="10.1109/5.18626",
    ),
    Reference(
        "vandepol1990", "article", ("van de Pol, F.", "Langeheine, R."), 1990,
        "Mixed Markov latent class models",
        "Sociological Methodology", "20", pages="213",
        doi="10.2307/271087",
    ),
    Reference(
        "rauch1965", "article",
        ("Rauch, H. E.", "Tung, F.", "Striebel, C. T."), 1965,
        "Maximum likelihood estimates of linear dynamic systems",
        "AIAA Journal", "3", "8", "1445--1450", doi="10.2514/3.3166",
    ),
    Reference(
        "squartini2011", "article", ("Squartini, T.", "Garlaschelli, D."), 2011,
        "Analytical maximum-likelihood method to detect patterns in real "
        "networks", "New Journal of Physics", "13", pages="083001",
        doi="10.1088/1367-2630/13/8/083001",
    ),
    Reference(
        "newman2023", "article", ("Newman, M. E. J.",), 2023,
        "Efficient computation of rankings from pairwise comparisons",
        "Journal of Machine Learning Research", "24", "238", "1--25",
        eprint="2207.00076",
    ),
    Reference(
        "nadini2020", "article",
        ("Nadini, M.", "Bongiorno, C.", "Rizzo, A.", "Porfiri, M."), 2020,
        "Detecting network backbones against time variations in node properties",
        "Nonlinear Dynamics", "99", "1", "855--878",
        doi="10.1007/s11071-019-05134-y",
    ),
    Reference(
        "wald1940", "article", ("Wald, A.", "Wolfowitz, J."), 1940,
        "On a test whether two samples are from the same population",
        "The Annals of Mathematical Statistics", "11", "2", "147--162",
        doi="10.1214/aoms/1177731909",
    ),
    Reference(
        "przyborowski1940", "article", ("Przyborowski, J.", "Wilenski, H."), 1940,
        "Homogeneity of results in testing samples from Poisson series: With an "
        "application to testing clover seed for dodder",
        "Biometrika", "31", "3-4", "313--323",
        doi="10.1093/biomet/31.3-4.313",
    ),
    # --- coarsening ----------------------------------------------------------
    Reference(
        "loukas2019", "article", ("Loukas, A.",), 2019,
        "Graph reduction with spectral and cut guarantees",
        "Journal of Machine Learning Research", "20", "116", "1--42",
        eprint="1808.10650",
    ),
    Reference(
        "joly2025", "inproceedings", ("Joly, A.", "Keriven, N.", "Roumy, A."), 2025,
        "Taxonomy of reduction matrices for graph coarsening",
        "Advances in Neural Information Processing Systems", "38",
        pages="106463--106488", doi="10.52202/085713-3211",
    ),
    Reference(
        "lefevre2010", "inproceedings", ("LeFevre, K.", "Terzi, E."), 2010,
        "GraSS: Graph structure summarization",
        "Proceedings of the 2010 SIAM International Conference on Data Mining (SDM)",
        pages="454--465", doi="10.1137/1.9781611972801.40",
    ),
    Reference(
        "dorfler2013", "article", ("Dörfler, F.", "Bullo, F."), 2013,
        "Kron reduction of graphs with applications to electrical networks",
        "IEEE Transactions on Circuits and Systems I: Regular Papers",
        "60", "1", "150--163", doi="10.1109/TCSI.2012.2215780",
    ),
    Reference(
        "karypis1998", "article", ("Karypis, G.", "Kumar, V."), 1998,
        "A fast and high quality multilevel scheme for partitioning irregular graphs",
        "SIAM Journal on Scientific Computing", "20", "1", "359--392",
        doi="10.1137/S1064827595287997",
    ),
    Reference(
        "chen2022", "article", ("Chen, J.", "Saad, Y.", "Zhang, Z."), 2022,
        "Graph coarsening: From scientific computing to machine learning",
        "SeMA Journal", "79", "1", "187--223", doi="10.1007/s40324-021-00282-x",
    ),
    Reference(
        "holtgrewe2010", "inproceedings",
        ("Holtgrewe, M.", "Sanders, P.", "Schulz, C."), 2010,
        "Engineering a scalable high quality graph partitioner",
        "2010 IEEE International Symposium on Parallel & Distributed Processing (IPDPS)",
        pages="1--12", doi="10.1109/IPDPS.2010.5470485",
    ),
    Reference(
        "ron2011", "article", ("Ron, D.", "Safro, I.", "Brandt, A."), 2011,
        "Relaxation-based coarsening and multiscale graph organization",
        "Multiscale Modeling & Simulation", "9", "1", "407--423",
        doi="10.1137/100791142",
    ),
    # --- equivalence ---------------------------------------------------------
    Reference(
        "lorrain1971", "article", ("Lorrain, F.", "White, H. C."), 1971,
        "Structural equivalence of individuals in social networks",
        "The Journal of Mathematical Sociology", "1", "1", "49--80",
        doi="10.1080/0022250X.1971.9989788",
    ),
    Reference(
        "burt1976", "article", ("Burt, R. S.",), 1976,
        "Positions in networks",
        "Social Forces", "55", "1", "93--122",
        doi="10.2307/2577097",
    ),
    Reference(
        "breiger1975", "article",
        ("Breiger, R. L.", "Boorman, S. A.", "Arabie, P."), 1975,
        "An algorithm for clustering relational data with applications to social "
        "network analysis and comparison with multidimensional scaling",
        "Journal of Mathematical Psychology", "12", "3", "328--383",
        doi="10.1016/0022-2496(75)90028-0",
    ),
    Reference(
        "riondato2017", "article",
        ("Riondato, M.", "García-Soriano, D.", "Bonchi, F."), 2017,
        "Graph summarization with quality guarantees",
        "Data Mining and Knowledge Discovery", "31", "2", "314--349",
        doi="10.1007/s10618-016-0468-8",
    ),
    Reference(
        "valejo2018", "article",
        ("Valejo, A.", "Ferreira de Oliveira, M. C.", "Filho, G. P. R.", "Lopes, A. A."),
        2018,
        "Multilevel approach for combinatorial optimization in bipartite network",
        "Knowledge-Based Systems", "151", pages="45--61",
        doi="10.1016/j.knosys.2018.03.021",
    ),
    Reference(
        "valejo2020", "article",
        ("Valejo, A.", "Faleiros, T.", "Oliveira, M. C. F.", "Lopes, A. A."), 2020,
        "A coarsening method for bipartite networks via weight-constrained label "
        "propagation",
        "Knowledge-Based Systems", "195", pages="105678",
        doi="10.1016/j.knosys.2020.105678",
    ),
    Reference(
        "valejo2021", "article",
        ("Valejo, A. D. B.", "de Oliveira dos Santos, W.", "Naldi, M. C.", "Zhao, L."),
        2021,
        "A review and comparative analysis of coarsening algorithms on bipartite networks",
        "European Physical Journal Special Topics", "230", "14-15", "2801--2811",
        doi="10.1140/epjs/s11734-021-00159-0",
    ),
    Reference(
        "everett1988", "article", ("Everett, M. G.", "Borgatti, S. P."), 1988,
        "Calculating role similarities: An algorithm that helps determine the orbits "
        "of a graph",
        "Social Networks", "10", "1", "77--91",
        doi="10.1016/0378-8733(88)90011-1",
    ),
    Reference(
        "berkholz2017", "article", ("Berkholz, C.", "Bonsma, P.", "Grohe, M."), 2017,
        "Tight lower and upper bounds for the complexity of canonical colour refinement",
        "Theory of Computing Systems", "60", "4", "581--614",
        doi="10.1007/s00224-016-9686-0",
    ),
    Reference(
        "darga2008", "inproceedings",
        ("Darga, P. T.", "Sakallah, K. A.", "Markov, I. L."), 2008,
        "Faster symmetry discovery using sparsity of symmetries",
        "Proceedings of the 45th Annual Design Automation Conference",
        pages="149--154", doi="10.1145/1391469.1391509",
    ),
    Reference(
        "mckay2014", "article", ("McKay, B. D.", "Piperno, A."), 2014,
        "Practical graph isomorphism, II",
        "Journal of Symbolic Computation", "60", pages="94--112",
        doi="10.1016/j.jsc.2013.09.003",
    ),
    Reference(
        "kayali2022", "article", ("Kayali, M.", "Suciu, D."), 2022,
        "Quasi-stable coloring for graph compression: Approximating max-flow, linear "
        "programs, and centrality",
        "Proceedings of the VLDB Endowment", "16", "4", "803--815",
        doi="10.14778/3574245.3574264",
    ),
    Reference(
        "white1983", "article", ("White, D. R.", "Reitz, K. P."), 1983,
        "Graph and semigroup homomorphisms on networks of relations",
        "Social Networks", "5", "2", "193--234",
        doi="10.1016/0378-8733(83)90025-4",
    ),
    Reference(
        "borgatti1993", "article", ("Borgatti, S. P.", "Everett, M. G."), 1993,
        "Two algorithms for computing regular equivalence",
        "Social Networks", "15", "4", "361--376",
        doi="10.1016/0378-8733(93)90012-A",
    ),
    Reference(
        "everett1994", "article", ("Everett, M. G.", "Borgatti, S. P."), 1994,
        "Regular equivalence: General theory",
        "The Journal of Mathematical Sociology", "19", "1", "29--52",
        doi="10.1080/0022250X.1994.9990134",
    ),
)  # fmt: skip


# ---------------------------------------------------------------------------
# Methods
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Method:
    """Registry entry for one backbone method.

    label
        Name of the method as it reads in a sentence ("the disparity filter").
    summary
        Relative clause describing what the method scores and against which
        null model or criterion ("which tests ...").
    refs
        Keys into :data:`REFERENCES`.
    kind
        Input the method takes: ``"weighted"``, ``"unweighted"``,
        ``"bipartite"`` (agent-pair projection), ``"hypergraph"``,
        ``"temporal"`` (snapshots, events or spans) or ``"coarsening"`` (merges
        nodes; the label then follows "We coarsened the network by").
    test
        Whether the method yields p-values to compare with ``alpha``.
    builtin_mtc
        Correction the method applies itself (``"bh"`` for SVH/SVC), in
        which case *mtc* must stay ``"none"``.
    nulls
        For a score that is tested only on request, with ``null=``: maps each
        value of *null* to a sentence on the null model and its reference
        keys.
    """

    label: str
    summary: str
    refs: tuple = ()
    kind: str = "weighted"
    test: bool = False
    builtin_mtc: str | None = None
    nulls: Mapping[str, tuple[str, tuple[str, ...]]] = field(default_factory=dict)


W, U, B, H = "weighted", "unweighted", "bipartite", "hypergraph"
TEMPORAL = "temporal"
COARSENING = "coarsening"

_SHARED = "scores each edge by the number of neighbors its endpoints share"


def _overlap(normalizer):
    return f"{_SHARED}, divided by {normalizer}"


#: Registry of every described method: function name -> :class:`Method`.
METHODS = {
    # --- statistical -------------------------------------------------------
    "disparity_filter": Method(
        "the disparity filter",
        "which tests each edge's weight against a null model in which each "
        "node's strength is spread uniformly at random over its edges",
        ("serrano2009",), test=True,
    ),
    "noise_corrected_filter": Method(
        "the noise-corrected filter",
        "which compares each edge's weight with the value expected from its "
        "endpoints' strengths, using the exact binomial p-value of a null "
        "model in which each unit of weight falls on a pair of nodes in "
        "proportion to both of their strengths",
        ("coscia2017",), test=True,
    ),
    "marginal_likelihood_filter": Method(
        "the marginal likelihood filter",
        "which tests each edge's weight against a binomial null model in which "
        "unit edges choose their endpoints with probability proportional to "
        "node strength",
        ("dianati2016",), test=True,
    ),
    "hypergeometric_filter": Method(
        "the hypergeometric filter",
        "which tests each edge's weight against a hypergeometric null model "
        "in which unit edges are drawn without replacement from all pairs of "
        "edge ends that the nodes' strengths allow",
        ("casiraghi2017", "casiraghi2021"), test=True,
    ),
    "covariate_filter": Method(
        "the covariate filter of nx-backbone",
        "which tests each edge's weight against a count model whose mean "
        "depends on an effect of each endpoint and on covariates of the pair, "
        "as in a gravity model with fixed effects",
        ("santossilva2006", "krivitsky2012"), test=True,
    ),
    "ecm_filter": Method(
        "the enhanced configuration model (ECM) filter",
        "which tests each edge's weight against the maximum-entropy ensemble "
        "of weighted graphs that preserves every node's degree and strength "
        "in expectation",
        ("gemmetto2017",), test=True,
    ),
    "direction_filter": Method(
        "the direction filter",
        "which takes the total weight between two nodes as given and tests "
        "how it is split between the two directions, against a binomial null "
        "model whose odds (a Bradley-Terry model) reflect how much each node "
        "sends rather than receives",
        ("newman2023",), test=True,
    ),
    "lans_filter": Method(
        "locally adaptive network sparsification (LANS)",
        "which tests each edge's weight nonparametrically against the "
        "empirical distribution of the weights incident to its endpoints",
        ("foti2011",), test=True,
    ),
    "multiple_linkage_analysis": Method(
        "multiple linkage analysis (MLA)",
        "which decides how many of each node's links are dominant by fitting "
        "the node's sorted link weights to ideal distributions of one, two, "
        "three, ... equally strong links, and keeps those links",
        ("vannuffel2007", "vannuffel2010", "weaver1954", "yassin2023"),
    ),
    "mdl_backbone": Method(
        "the local minimum description length (MDL) backbone",
        "which splits each node's edges into a backbone and the rest so that "
        "the weights of the two parts, each with its own geometric "
        "distribution, take the fewest bits to describe, and keeps an edge "
        "that either endpoint (in a directed network, its source) puts in the "
        "backbone",
        ("kirkley2025",),
    ),
    "polya_filter": Method(
        "the Pólya filter",
        "which tests each edge's weight against a null model in which each "
        "node distributes its strength over its edges through a "
        "self-reinforcing Pólya urn process (a beta-binomial distribution "
        "with reinforcement parameter a)",
        ("marcaccioli2019",), test=True,
    ),
    "gloss_filter": Method(
        "the global statistical significance (GloSS) filter",
        "which tests each edge's weight against a global null model that keeps "
        "the topology fixed and draws every edge weight independently from the "
        "network's empirical weight distribution, conditioning on the degrees "
        "and strengths of the edge's endpoints",
        ("radicchi2011",), test=True,
    ),
    # --- structural --------------------------------------------------------
    "global_threshold_filter": Method(
        "a global weight threshold",
        "which keeps every edge whose weight is at least the threshold",
    ),
    "strongest_n_ties": Method(
        "the strongest-n-ties rule",
        "which keeps, for every node, its n heaviest edges together with "
        "any edges tied with the n-th heaviest",
    ),
    "global_sparsification": Method(
        "global sparsification",
        "which keeps the given fraction of edges with the largest weights",
        ("satuluri2011",),
    ),
    "primary_linkage_analysis": Method(
        "primary linkage analysis",
        "which keeps each node's single strongest (outgoing) edge",
        ("nystuen1961",),
    ),
    "edge_betweenness_filter": Method(
        "an edge-betweenness filter",
        "which keeps the given fraction of edges with the highest edge "
        "betweenness centrality",
        ("girvan2002",),
    ),
    "node_degree_filter": Method(
        "a node-degree filter",
        "which keeps the nodes whose degree is at least a minimum degree, "
        "together with the edges among them",
        ("freeman1978",),
    ),
    "s_core_backbone": Method(
        "the s-core decomposition",
        "which repeatedly removes the nodes whose strength among the nodes "
        "still present is not above a threshold, and scores each node by the "
        "threshold at which it is removed",
        ("eidsaa2013",),
    ),
    "high_salience_skeleton": Method(
        "the high-salience skeleton",
        "which scores each edge by the fraction of shortest-path trees that "
        "contain it",
        ("grady2012",),
    ),
    "metric_backbone": Method(
        "the metric backbone",
        "which keeps the edges that are shortest paths between their "
        "endpoints when path length is the sum of edge distances",
        ("simas2021",),
    ),
    "ultrametric_backbone": Method(
        "the ultrametric backbone",
        "which keeps the edges that are shortest paths between their "
        "endpoints when path length is the largest edge distance on the path",
        ("simas2021",),
    ),
    "spanner_backbone": Method(
        "the greedy spanner",
        "which visits the edges from the strongest to the weakest and keeps "
        "each one unless the edges kept so far connect its endpoints by a "
        "path of at most a chosen multiple of its length (the inverse of its "
        "weight), so that no distance grows by more than that factor",
        ("althofer1993",),
    ),
    "doubly_stochastic_filter": Method(
        "the doubly stochastic filter",
        "which rescales the weight matrix to be doubly stochastic with the "
        "Sinkhorn-Knopp algorithm, scores edges by their rescaled weight, "
        "and flags the strongest edges needed to connect each component",
        ("slater2009",),
    ),
    "local_scaling_backbone": Method(
        "locally scaled neighbors",
        "which divides each weight by the geometric mean of the k-th largest "
        "weights of its two endpoints and flags the edges that score at least 1",
        ("berry2019",),
    ),
    "effective_resistance_sparsifier": Method(
        "spectral sparsification by effective resistance",
        "which draws edges with replacement with probability proportional to "
        "their weight times their effective resistance, and gives each drawn "
        "edge a new weight so that the graph Laplacian is preserved in "
        "expectation",
        ("spielman2011",),
    ),
    "spectral_sparsifier": Method(
        "deterministic spectral sparsification",
        "which adds edges one at a time, each with a new weight, so that the graph "
        "Laplacian of the backbone stays within fixed factors of that of the "
        "network",
        ("batson2009",),
    ),
    "adaptive_flow_backbone": Method(
        "the adaptive flow backbone",
        "which finds the network of edges that carries flow between every "
        "pair of nodes with the least loss for a given amount of material, "
        "with edge lengths equal to inverse weights, and keeps the edges that "
        "it uses",
        ("katifori2010", "ghosh2008"),
    ),
    "edge_collapse_backbone": Method(
        "edge collapse",
        "which removes dominated edges, from weakest to strongest, until none is "
        "left; this preserves the connected components and the holes of the "
        "network's clique complex",
        ("boissonnat2020",),
    ),
    "hodge_decomposition": Method(
        "the Hodge decomposition of the net flow",
        "which splits the net flow between nodes into a gradient (hierarchy), "
        "a curl (circulation around triangles) and a harmonic part "
        "(circulation around longer cycles), and keeps the edges on which one "
        "of them, by default the gradient, exceeds half of the net flow",
        ("jiang2011",),
    ),
    "h_backbone": Method(
        "the h-backbone",
        "which keeps the union of the edges whose weight reaches the "
        "network's h-strength and the edges whose bridging score reaches its "
        "h-bridge",
        ("zhang2018",),
    ),
    "modularity_backbone": Method(
        "the modularity backbone",
        "which scores each node by its modularity vitality, the change in "
        "modularity when the node is removed from a fixed community partition, "
        "and keeps the given fraction of nodes (0.3 by default) with the "
        "largest absolute vitality, together with the edges among them",
        ("rajeh2022", "magelinski2021"),
    ),
    "planar_maximally_filtered_graph": Method(
        "the planar maximally filtered graph (PMFG)",
        "which adds edges from heaviest to lightest whenever the graph stays "
        "planar",
        ("tumminello2005",),
    ),
    "triangulated_maximally_filtered_graph": Method(
        "the triangulated maximally filtered graph (TMFG)",
        "which starts from the four nodes with the largest total weight and "
        "repeatedly inserts the node that adds the most weight into a "
        "triangular face, so that the graph stays planar",
        ("massara2016",),
    ),
    "maximum_spanning_tree_backbone": Method(
        "the maximum spanning tree",
        "which keeps the spanning tree (forest) with the largest total weight",
    ),
    "orthogonal_mst_backbone": Method(
        "orthogonal minimum spanning trees (OMST)",
        "which repeatedly removes the maximum spanning tree and keeps the "
        "union of the first trees that maximizes global efficiency, relative "
        "to the full network, minus the share of the total weight kept",
        ("dimitriadis2017",),
    ),
    # --- proximity ---------------------------------------------------------
    "neighborhood_overlap": Method(
        "neighborhood overlap", f"which {_SHARED}", kind=U
    ),
    "jaccard_backbone": Method(
        "Jaccard similarity",
        "which scores each edge by the Jaccard similarity of its endpoints' "
        "neighborhoods",
        ("jaccard1901",), U,
    ),
    "dice_backbone": Method(
        "Dice similarity",
        "which scores each edge by the Dice similarity of its endpoints' "
        "neighborhoods",
        ("dice1945",), U,
    ),
    "cosine_backbone": Method(
        "cosine (Salton) similarity",
        "which scores each edge by the cosine similarity of its endpoints' "
        "neighborhoods",
        ("salton1983",), U,
    ),
    "hub_promoted_index": Method(
        "the hub promoted index",
        f"which {_overlap('the smaller endpoint degree')}",
        ("ravasz2002",), U,
    ),
    "hub_depressed_index": Method(
        "the hub depressed index",
        f"which {_overlap('the larger endpoint degree')}",
        ("ravasz2002",), U,
    ),
    "lhn_local_index": Method(
        "the Leicht-Holme-Newman local index",
        f"which {_overlap('the product of the endpoint degrees')}",
        ("leicht2006",), U,
    ),
    "preferential_attachment_score": Method(
        "the preferential attachment index",
        "which scores each edge by the product of its endpoint degrees",
        ("barabasi1999",), U,
    ),
    "adamic_adar_index": Method(
        "the Adamic-Adar index",
        "which scores each edge by its endpoints' shared neighbors, each "
        "weighted by the inverse logarithm of its degree",
        ("adamic2003",), U,
    ),
    "resource_allocation_index": Method(
        "the resource allocation index",
        "which scores each edge by its endpoints' shared neighbors, each "
        "weighted by its inverse degree",
        ("zhou2009",), U,
    ),
    "graph_distance_proximity": Method(
        "graph-distance proximity",
        "which scores node pairs by the reciprocal of their shortest-path "
        "distance",
        ("libennowell2007",), U,
    ),
    "local_path_index": Method(
        "the local path index",
        "which scores each edge by the number of paths of length two between "
        "its endpoints plus a down-weighted count of paths of length three",
        ("lu2009",), U,
    ),
    "ricci_curvature_backbone": Method(
        "Ollivier-Ricci curvature",
        "which scores each edge by how far the neighborhood of one endpoint has "
        "to be moved to become the neighborhood of the other: high inside "
        "densely linked groups, negative on bridges between them",
        ("ollivier2009", "ni2019"), U,
    ),
    "link_reliability": Method(
        "link reliability",
        "which scores each edge by the probability that stochastic block "
        "models give it, averaged over the partitions of the nodes into groups",
        ("guimera2009",), U,
    ),
    # --- hybrid ------------------------------------------------------------
    "glab_filter": Method(
        "the globally and locally adaptive backbone (GLAB)",
        "which tests each edge's share of its endpoints' shortest paths "
        "against a null model that spreads this involvement uniformly over "
        "the endpoint's edges, with a degree-dependent exponent",
        ("zhang2014",), test=True,
    ),
    # --- bipartite ---------------------------------------------------------
    "simple_projection": Method(
        "the simple bipartite projection",
        "which weights each pair of agents by the number of artifacts they "
        "share",
        ("coscia2019",), B,
    ),
    "hyper_projection": Method(
        "the hyperbolic bipartite projection",
        "which weights each pair of agents by their shared artifacts, each "
        "divided by its degree",
        ("coscia2019", "newman2001a", "newman2001b"), B,
    ),
    "probs_projection": Method(
        "the ProbS bipartite projection",
        "which weights each pair of agents by the probability that a "
        "two-step random walk on the bipartite graph moves between them",
        ("coscia2019", "zhou2007"), B,
    ),
    "ycn_projection": Method(
        "the YCN bipartite projection",
        "which weights each pair of agents by the stationary flow of a random "
        "walk on the projection",
        ("yildirim2014", "coscia2019"), B,
    ),
    "sdsm": Method(
        "the stochastic degree sequence model (SDSM)",
        "which tests each pair of agents' co-occurrence count against a null "
        "model that preserves the bipartite graph's agent and artifact "
        "degrees in expectation (the bipartite configuration model)",
        ("neal2014",), B, test=True,
    ),
    "fdsm": Method(
        "the fixed degree sequence model (FDSM)",
        "which tests each pair of agents' co-occurrence count against "
        "bipartite graphs sampled with exactly the observed agent and "
        "artifact degrees",
        ("neal2021", "godard2022"), B, test=True,
    ),
    "fixedfill": Method(
        "the fixed fill model",
        "which tests each pair of agents' co-occurrence count against a null "
        "model that preserves only the number of edges in the bipartite graph",
        ("neal2021",), B, test=True,
    ),
    "fixedrow": Method(
        "the fixed row model",
        "which tests each pair of agents' co-occurrence count against a null "
        "model that preserves every agent's degree exactly",
        ("neal2021",), B, test=True,
    ),
    "fixedcol": Method(
        "the fixed column model",
        "which tests each pair of agents' co-occurrence count against a null "
        "model that preserves every artifact's degree exactly",
        ("neal2021",), B, test=True,
    ),
    "hierarchical_backbone": Method(
        "the hierarchical backbone",
        "which compares agents that share more artifacts than the fixed row "
        "model explains, directs each edge from the agent with more artifacts to "
        "the one with fewer, and scores it by the difference between the shares "
        "of their artifacts that they have in common, times the smaller of their "
        "numbers of such pairs relative to the largest",
        ("jo2020", "neal2021"), B, test=True,
    ),
    "transitivity_filter": Method(  # its backbone is part of the input graph
        "the transitivity filter",
        "which tests the bipartite clustering of each node on one side against "
        "nodes of the same degree in random bipartite graphs with exactly the "
        "observed degrees, and gives every edge the p-value of its node on that "
        "side",
        ("ramirez2026",), U, test=True,
    ),
    # --- hypergraph --------------------------------------------------------
    "mdl_hypergraph_backbone": Method(
        "the minimum description length (MDL) hypergraph backbone",
        "which keeps the set of hyperedges from which the others can be "
        "encoded most cheaply, a parameter-free information-theoretic "
        "criterion",
        ("kirkley2026",), H,
    ),
    "local_mdl_hypergraph_backbone": Method(
        "the local minimum description length (MDL) hypergraph backbone",
        "which finds the MDL backbone of each node's neighborhood (the "
        "hyperedges containing it) separately and keeps a hyperedge according "
        "to how many of its nodes' neighborhood backbones contain it",
        ("kirkley2026",), H,
    ),
    "maximal_hyperedges": Method(
        "inclusion (toplex) reduction",
        "which keeps only the hyperedges not contained in another hyperedge",
        kind=H,
    ),
    "order_filter": Method(
        "an order filter",
        "which keeps the hyperedges whose order (size) is in the given range "
        "or set",
        kind=H,
    ),
    "hypergraph_resistance_sparsifier": Method(
        "spectral hypergraph sparsification by effective resistance",
        "which draws hyperedges with replacement with probability proportional "
        "to their weight times the largest effective resistance between two of "
        "their nodes, in the graph that spreads each hyperedge's weight evenly "
        "over its pairs, and gives each drawn hyperedge a new weight so that "
        "the hypergraph's energy is preserved in expectation",
        ("lee2023",), H,
    ),
    "statistically_validated_hypergraph": Method(
        "the statistically validated hypergraph (SVH)",
        "which tests each hyperedge's multiplicity against a hypergeometric "
        "null model that preserves node activity within each order",
        ("musciotto2021",), H, test=True, builtin_mtc="bh",
    ),
    "statistically_validated_cores": Method(
        "statistically validated cores (SVC)",
        "which tests each group of nodes' co-occurrence across hyperedges "
        "against a binomial null model that preserves node activity",
        ("musciotto2021",), H, test=True, builtin_mtc="bh",
    ),
    # --- unweighted --------------------------------------------------------
    "sparsify": Method(
        "the score-normalize-filter sparsification pipeline",
        "which scores each node's edges, optionally rank-normalizes them "
        "within the node's neighborhood, and keeps each node's top-ranked "
        "edges",
        ("neal2022",), U,
    ),
    "lspar": Method(
        "local sparsification (L-Spar)",
        "which keeps, for every node u, the ceil(d_u^s) of its edges with the "
        "highest Jaccard similarity",
        ("satuluri2011",), U,
    ),
    "local_degree": Method(
        "the local degree backbone",
        "which keeps, for every node u, the edges to its floor(d_u^s) "
        "highest-degree neighbors",
        ("lindner2015", "hamann2016"), U,
    ),
    # --- coarsening ----------------------------------------------------------
    "coarsen_graph": Method(
        "merging given groups of nodes",
        "so that the weight between two groups is the sum of the weights between "
        "their nodes",
        ("loukas2019", "joly2025"), COARSENING,
    ),
    "reconstruction_coarsening": Method(
        "merging nodes with similar edges",
        "which repeatedly merges the two groups that raise the squared error of the "
        "weights rebuilt from the groups the least",
        ("lefevre2010",), COARSENING,
    ),
    "kron_reduction": Method(
        "Kron reduction",
        "which keeps chosen nodes and replaces the paths through all other nodes "
        "with weighted edges, so that the effective resistance between the kept "
        "nodes does not change",
        ("dorfler2013",), COARSENING,
    ),
    "bipartite_coarsening": Method(
        "merging similar nodes of the same kind",
        "which merges nodes with similar neighbors and never nodes of different kinds",
        ("valejo2018", "valejo2021"), COARSENING,
    ),
    "matching_coarsening": Method(
        "merging neighbors pair by pair",
        "in repeated passes that started with the pairs of the largest weight (heavy "
        "edge matching)",
        ("karypis1998", "chen2022"), COARSENING,
    ),
    "spectral_coarsening": Method(
        "merging neighbors by local variation",
        "in repeated passes that started with the pairs whose merger changes the "
        "eigenvectors of the smallest eigenvalues of the Laplacian least",
        ("loukas2019",), COARSENING,
    ),
    # --- equivalence ---------------------------------------------------------
    "automorphic_equivalence": Method(
        "merging automorphically equivalent nodes",
        "which some rearrangement of the nodes maps to each other without changing the "
        "network; they were found by color refinement and a search for symmetries",
        ("everett1988", "berkholz2017", "darga2008", "mckay2014"), COARSENING,
    ),
    "regular_equivalence": Method(
        "merging regularly equivalent nodes",
        "which have the same edges to the same classes of nodes, whatever their number",
        ("white1983", "everett1994"), COARSENING,
    ),
    "structural_equivalence": Method(
        "merging structurally equivalent nodes",
        "which have the same edges to the same other nodes",
        ("lorrain1971",), COARSENING,
    ),
    # --- temporal ------------------------------------------------------------
    "observation_fraction": Method(
        "the observation fraction",
        "which scores each edge by the share of its eligible steps (the steps "
        "in which both endpoints are present) in which it is observed",
        kind=TEMPORAL,
        nulls={"configuration": (
            "The number of steps in which an edge was observed was tested, "
            "given that it was observed at least once, against a null model in "
            "which every step is an independent draw from the binary "
            "configuration model with that step's degrees, which gives a "
            "Poisson-binomial count",
            ("squartini2011", "nadini2020"),
        )},
    ),
    "persistence": Method(
        "edge persistence",
        "which scores each edge by its runs of consecutive observed eligible "
        "steps and by the share of its observed steps whose next eligible "
        "step is also observed",
        kind=TEMPORAL,
        nulls={"permutation": (
            "Whether an edge has fewer runs of observed steps than chance "
            "allows was tested with an exact one-sided runs test, in which, "
            "given the number of steps the edge is observed in, every order of "
            "its eligible steps is equally likely",
            ("wald1940",),
        )},
    ),
    "backbone_stability": Method(
        "backbone stability",
        "which extracts a static backbone in every step and scores each edge "
        "by the share of its eligible steps in which that backbone keeps it",
        kind=TEMPORAL,
    ),
    "weight_trend": Method(
        "the weight trend",
        "which summarizes each edge's weight series over its eligible steps "
        "(an absent edge counting as weight 0) by its mean, standard "
        "deviation, coefficient of variation and least-squares slope",
        kind=TEMPORAL,
    ),
    "increase_filter": Method(
        "the increase filter",
        "which tests whether an edge became stronger than in the steps before, "
        "given its total count, against a binomial null model whose odds are the "
        "fitted growths of its two nodes",
        ("przyborowski1940",), TEMPORAL, test=True,
    ),
    "edge_persistence_hmm": Method(
        "a two-state hidden Markov model of edge activity",
        "in which each edge switches between an inactive and an active state "
        "as a Markov chain and is observed with false-positive and miss "
        "rates shared by the edges, and which scores "
        "each edge by its posterior probability of being active in each of "
        "its eligible steps",
        ("rabiner1989",), TEMPORAL,
    ),
    "kalman_backbone": Method(
        "Kalman smoothing of per-step edge significance",
        "which tests each edge in every step with a static backbone method, "
        "smooths the probit-transformed p-values of each edge over time with "
        "a local-level Kalman filter and Rauch-Tung-Striebel smoother, and "
        "tests the smoothed series against its null distribution",
        ("kalman1960", "rauch1965"), TEMPORAL, test=True,
    ),
}  # fmt: skip

#: Edge attribute that a cut on each static method's output uses: a p-value
#: (cut with ``threshold_filter(..., mode="below")``), another score (cut with
#: ``mode="above"``) or a ``*_keep`` flag (``boolean_filter``).
SCORE_KEYS = {
    "disparity_filter": "disparity_pvalue",
    "noise_corrected_filter": "nc_pvalue",
    "marginal_likelihood_filter": "ml_pvalue",
    "hypergeometric_filter": "hypergeometric_pvalue",
    "covariate_filter": "covariate_pvalue",
    "ecm_filter": "ecm_pvalue",
    "direction_filter": "direction_pvalue",
    "lans_filter": "lans_pvalue",
    "multiple_linkage_analysis": "mla_keep",
    "mdl_backbone": "mdl_keep",
    "polya_filter": "polya_pvalue",
    "gloss_filter": "gloss_pvalue",
    "global_threshold_filter": "global_threshold_keep",
    "strongest_n_ties": "strongest_n_ties_keep",
    "global_sparsification": "global_sparsification_keep",
    "primary_linkage_analysis": "primary_linkage_keep",
    "edge_betweenness_filter": "edge_betweenness_keep",
    "node_degree_filter": "node_degree_keep",
    "s_core_backbone": "s_core",
    "high_salience_skeleton": "salience",
    "metric_backbone": "metric_keep",
    "ultrametric_backbone": "ultrametric_keep",
    "spanner_backbone": "spanner_keep",
    "doubly_stochastic_filter": "ds_keep",
    "local_scaling_backbone": "local_scale_keep",
    "effective_resistance_sparsifier": "resistance_keep",
    "spectral_sparsifier": "spectral_keep",
    "adaptive_flow_backbone": "adaptive_flow_keep",
    "edge_collapse_backbone": "edge_collapse_keep",
    "hodge_decomposition": "hodge_keep",
    "h_backbone": "h_backbone_keep",
    "modularity_backbone": "modularity_keep",
    "planar_maximally_filtered_graph": "pmfg_keep",
    "triangulated_maximally_filtered_graph": "tmfg_keep",
    "maximum_spanning_tree_backbone": "mst_keep",
    "orthogonal_mst_backbone": "omst_keep",
    "neighborhood_overlap": "overlap",
    "jaccard_backbone": "jaccard",
    "dice_backbone": "dice",
    "cosine_backbone": "cosine",
    "hub_promoted_index": "hpi",
    "hub_depressed_index": "hdi",
    "lhn_local_index": "lhn_local",
    "preferential_attachment_score": "pa",
    "adamic_adar_index": "adamic_adar",
    "resource_allocation_index": "resource_allocation",
    "graph_distance_proximity": "dist",
    "local_path_index": "lp",
    "ricci_curvature_backbone": "ricci_curvature",
    "link_reliability": "link_reliability",
    "glab_filter": "glab_pvalue",
    "sparsify": "sparsify_keep",
    "lspar": "sparsify_keep",
    "local_degree": "sparsify_keep",
}

#: Other accepted names (short aliases and dispatch-wrapper method names).
ALIASES = {
    "disparity": "disparity_filter",
    "mlf": "marginal_likelihood_filter",
    "marginal_likelihood": "marginal_likelihood_filter",
    "lans": "lans_filter",
    "global": "global_threshold_filter",
    "global_threshold": "global_threshold_filter",
    "simple": "simple_projection",
    "hyper": "hyper_projection",
    "probs": "probs_projection",
    "ycn": "ycn_projection",
    "svh": "statistically_validated_hypergraph",
    "svc": "statistically_validated_cores",
    "localdegree": "local_degree",
}

_DISPATCH = "a dispatch wrapper; describe the method it dispatches to instead"

#: Public names in the method modules that are deliberately not described.
EXCLUDED = {
    "bipartite_projection": _DISPATCH,
    "backbone_from_projection": _DISPATCH,
    "backbone_from_weighted": _DISPATCH,
    "backbone_from_unweighted": _DISPATCH,
    "backbone": _DISPATCH,
    "bicm": "a null-model building block of sdsm; describe 'sdsm' instead",
    "fastball": "a null-model sampler used by fdsm; describe 'fdsm' instead",
    "intersection_graph": "a hypergraph representation, not a backbone",
    "s_components": "a hypergraph connectivity helper, not a backbone",
    "hypergraph_compression_ratio": "a measure of the MDL backbone",
    "coarsening_quality": "a measure of a coarse graph, not a method",
    "uncoarsen": "a step after coarsen_graph; describe 'coarsen_graph' instead",
    "HypergraphBackbone": "a result class",
    "HypergraphSparsifier": "a result class",
    "ValidatedHypergraph": "a result class",
    **dict.fromkeys(
        (
            "temporal_form",
            "convert_temporal",
            "flatten_temporal",
            "snapshots_from_events",
            "snapshots_from_spans",
            "events_from_snapshots",
            "spans_from_snapshots",
            "events_from_spans",
            "spans_from_events",
            "from_event_table",
            "to_event_table",
        ),
        "a temporal-network format conversion, not a backbone",
    ),
    "kalman_snapshots": "expands the per-step series of kalman_backbone; "
    "describe 'kalman_backbone' instead",
}

# Wording and references for each multiple-testing correction.
_MTC_TEXT = {
    "bonferroni": ("a Bonferroni correction", ()),
    "holm": ("a Holm step-down correction", ("holm1979",)),
    "hochberg": ("a Hochberg step-up correction", ("hochberg1988",)),
    "bh": ("a Benjamini-Hochberg false discovery rate correction",
           ("benjamini1995",)),
    "fdr": ("a Benjamini-Hochberg false discovery rate correction",
            ("benjamini1995",)),
    "by": ("a Benjamini-Yekutieli false discovery rate correction",
           ("benjamini2001",)),
}  # fmt: skip

_STYLES = ("text", "markdown", "bibtex")


def _registry_listing():
    """RST list of the registry, appended to the module docstring for the docs."""
    lines = ["", "Methods currently in the registry:", ""]
    for name, entry in METHODS.items():
        cites = "; ".join(REFERENCES[k].cite() for k in entry.refs)
        cites = f" ({cites})" if cites else ""
        lines.append(f"- :func:`~nx_backbone.{name}` -- {entry.label}{cites}")
    return "\n".join(lines) + "\n"


if __doc__:  # docstrings are stripped under ``python -OO``
    __doc__ += _registry_listing()


def _resolve(method):
    """Return ``(name, Method)`` for a function or a (possibly aliased) name."""
    if isinstance(method, partial):  # a scorer with its options, in a record
        method = method.func
    name = getattr(method, "__name__", method)
    if not isinstance(name, str):
        raise TypeError(f"method must be a string or a function, got {method!r}")
    key = name.strip().lower()
    key = ALIASES.get(key, key)
    if key in METHODS:
        return key, METHODS[key]
    for excluded, reason in EXCLUDED.items():
        if excluded.lower() == key:
            raise ValueError(f"{name!r} is {reason}.")
    raise ValueError(
        f"Unknown method {name!r}. See nx_backbone.describe.METHODS "
        "for the described methods."
    )


def _package_version():
    try:
        return _pkg_version(PACKAGE)
    except PackageNotFoundError:  # running from an uninstalled checkout
        return "unknown"


def _package_text(version, markdown):
    title = "nx-backbone: Backbone extraction algorithms for complex networks"
    if markdown:
        title = f"*{title}*"
    url = f"<{REPOSITORY}>" if markdown else REPOSITORY
    return (
        f"Keegan, B. C. ({CITATION_YEAR}). {title} (Version {version}) "
        f"[Python package]. {url}"
    )


def _package_bibtex(version):
    return (
        "@misc{keegan_nx_backbone,\n"
        "  author = {Keegan, Brian C.},\n"
        "  title = {nx-backbone: Backbone extraction algorithms for "
        "complex networks},\n"
        f"  year = {{{CITATION_YEAR}}},\n"
        f"  version = {{{version}}},\n"
        f"  url = {{{REPOSITORY}}},\n"
        "  note = {Python package}\n"
        "}"
    )


def _pct(x):
    return f"{100 * x:.1f}%"


def _fmt_param(name, value, markdown):
    return f"`{name}={value!r}`" if markdown else f"{name}={value!r}"


def _hyperedges(obj):
    """Distinct nonempty hyperedges of a collection or a result object.

    The methods leave out empty hyperedges.
    """
    for attr in ("backbone", "validated"):
        if hasattr(obj, attr) and not isinstance(obj, nx.Graph):
            obj = getattr(obj, attr)
            break
    return {frozenset(e) for e in obj} - {frozenset()}


def _graph_share(original, backbone, weight):
    """Edges, nodes and (unless *weight* is None) weight the backbone keeps."""
    from nx_backbone.measures import (
        edge_fraction,
        node_fraction,
        weight_fraction,
    )

    # The shares count what both graphs have, so the numbers must do so too.
    m, edges = original.number_of_edges(), edge_fraction(original, backbone)
    n = sum(1 for v in original if original.degree(v) > 0)
    nodes = node_fraction(original, backbone)
    text = (
        f"The backbone retains {round(edges * m)} of {m} edges ({_pct(edges)}) and "
        f"{round(nodes * n)} of {n} non-isolated nodes ({_pct(nodes)})"
    )
    weights = [d.get(weight) for _, _, d in original.edges(data=True)]
    if (
        weight is not None
        and weights
        and all(isinstance(w, Real) and not isinstance(w, bool) for w in weights)
    ):
        share = weight_fraction(original, backbone, weight=weight)
        text += f", and {_pct(share)} of the total edge weight"
    return text + "."


def _coarse_size(original, coarse):
    """Nodes, edges and hidden weight of a coarse network."""
    n, m = coarse.number_of_nodes(), coarse.number_of_edges()
    if original is None:
        return f"The coarse network has {n} nodes and {m} edge{'s' * (m != 1)}."
    if not isinstance(original, nx.Graph):
        raise TypeError("original must be a NetworkX graph for this method")
    text = (
        f"The coarse network has {n} nodes in place of {original.number_of_nodes()} "
        f"and {m} edge{'s' * (m != 1)} in place of {original.number_of_edges()}"
    )
    inside = [d.get("n_members", 0) for _, d in coarse.nodes(data=True)]
    if inside and all(inside):
        text += f"; the largest group has {max(inside)} members"
    return text + "."


def _size_sentence(entry, original, backbone, weight):
    if backbone is None:
        return ""
    if entry.kind == H:
        if isinstance(original, nx.Graph) or isinstance(backbone, nx.Graph):
            raise TypeError(
                "original and backbone of a hypergraph method are collections of "
                "hyperedges (or a result object), not graphs"
            )
        kept = _hyperedges(backbone)
        if entry.label == METHODS["statistically_validated_cores"].label:
            return f"The method validated {len(kept)} groups of nodes."
        if original is None:
            return f"The backbone contains {len(kept)} hyperedges."
        total = _hyperedges(original)
        share = len(kept) / len(total) if total else 0.0
        return (
            f"The backbone retains {len(kept)} of {len(total)} distinct "
            f"hyperedges ({_pct(share)})."
        )
    if not isinstance(backbone, nx.Graph):
        raise TypeError("backbone must be a NetworkX graph for this method")
    if entry.kind == TEMPORAL and original is not None:
        if not isinstance(original, nx.Graph) or original.is_multigraph():
            raise TypeError(
                "For a temporal method, original is the scored graph the "
                "method returned (the union of the observed edges)."
            )
        # Report edges and nodes only: the scores, not the summed weights
        # over steps, define a temporal backbone.
        return _graph_share(original, backbone, None)
    if entry.kind == COARSENING:
        return _coarse_size(original, backbone)
    if entry.kind == B or original is None:
        n, m = backbone.number_of_nodes(), backbone.number_of_edges()
        what = "agents" if entry.kind == B else "nodes"
        text = f"The backbone contains {m} edges among {n} {what}"
        if n > 1 and entry.kind == B:
            text += f" (density {nx.density(backbone):.3f})"
        return text + "."
    if not isinstance(original, nx.Graph):
        raise TypeError("original must be a NetworkX graph for this method")
    return _graph_share(original, backbone, weight)


def _num(x):
    return f"{x:g}" if isinstance(x, Real) else repr(x)


def _entry_for(name, entry, params):
    """The registry entry, reworded for options that change the selection rule."""
    if name == "multiple_linkage_analysis" and params.get("method") == "lans":
        return METHODS["lans_filter"]
    if name == "regular_equivalence" and params.get("n_groups") is not None:
        shares = params.get("method") == "shares"
        return replace(
            entry,
            label="merging nodes with similar roles",
            summary="which approximates regular equivalence: the group whose nodes differ "
            "most in the share of their weight that goes to another group was split at the "
            "mean, until the number of groups was reached"
            if shares
            else "which approximates regular equivalence by average linkage of the "
            "similarities from the REGE algorithm",
            refs=("white1983", "kayali2022" if shares else "borgatti1993"),
        )
    if name == "automorphic_equivalence" and params.get("n_groups") is not None:
        return replace(
            entry,
            label="merging nodes in similar positions",
            summary="which approximates automorphic equivalence by quasi-stable coloring: "
            "the group whose nodes differ most in their total weight to another group was "
            "split at the mean, until the number of groups was reached",
            refs=("everett1988", "kayali2022"),
        )
    if name == "noise_corrected_filter":
        if params.get("method") == "zscore":
            return replace(
                entry,
                label="the noise-corrected filter in its z-score form",
                summary="which standardizes the difference between each edge's "
                "weight and the value expected from its endpoints' strengths, and "
                "reads its p-value from the normal distribution",
            )
        if params.get("pvalue_method") == "delta":
            return replace(
                entry,
                summary="which compares each edge's weight with the value expected "
                "from its endpoints' strengths, and reads its p-value from the normal "
                "distribution of the score divided by its standard deviation",
            )
    if name == "hyper_projection" and params.get("newman"):
        return replace(
            entry,
            label="Newman's bipartite projection",
            summary="which weights each pair of agents by their shared artifacts, "
            "each divided by its degree minus 1",
            refs=("newman2001a", "newman2001b"),
        )
    if name == "kalman_backbone" and params.get("mode") == "filter":
        return replace(
            entry,
            label="Kalman filtering of per-step edge significance",
            summary="which tests each edge in every step with a static backbone "
            "method, filters the probit-transformed p-values of each edge over time "
            "with a local-level Kalman filter, and tests the filtered series against "
            "its null distribution",
            refs=("kalman1960",),
        )
    if name == "weight_trend" and params.get("pvalue"):
        return replace(
            entry, summary=entry.summary + ", which was tested for no trend", test=True
        )
    if name == "matching_coarsening" and params.get("score") == "strength":
        return replace(
            entry,
            summary="in repeated passes that started with the pairs of the largest "
            "weight divided by the strengths of both nodes",
            refs=("karypis1998", "chen2022", "holtgrewe2010"),
        )
    if name == "matching_coarsening" and params.get("score") == "algebraic_distance":
        return replace(
            entry,
            summary="in repeated passes that started with the pairs of the smallest "
            "algebraic distance: nodes whose values are most similar after random "
            "starting values were averaged over neighbors several times",
            refs=("karypis1998", "chen2022", "ron2011"),
        )
    if name == "lspar" and params.get("convention") == "r":
        return replace(
            entry,
            summary="which ranks, for every node u, its d'_u edges with positive "
            "Jaccard similarity (dense ranks) and keeps those of rank at most "
            "floor(d'_u^s), the conventions of the R package backbone",
        )
    if name == "sparsify":
        summary = entry.summary
        if params.get("filter") == "threshold":
            summary = (
                "which scores each node's edges, optionally rank-normalizes "
                "them within the node's neighborhood, and keeps the edges whose "
                "score is at least s at either endpoint"
            )
        if params.get("weight") is not None:
            summary = summary.replace(
                "scores each node's edges",
                f"scores each node's edges by their attribute {params['weight']!r}",
            )
        return replace(entry, summary=summary)
    if name == "mdl_backbone":
        fixed = params.get("model") == "microcanonical"
        weights = (
            "the weights of the two parts, given the total weight of each,"
            if fixed
            else "the weights of the two parts, each with its own geometric "
            "distribution,"
        )
        if params.get("scope") == "global":
            return replace(
                entry,
                label="the global minimum description length (MDL) backbone",
                summary="which splits the edges into a backbone and the rest so "
                f"that {weights} take the fewest bits to describe",
            )
        if fixed:
            return replace(
                entry,
                summary="which splits each node's edges into a backbone and the "
                f"rest so that {weights} take the fewest bits to describe, and "
                "keeps an edge that either endpoint (in a directed network, its "
                "source) puts in the backbone",
            )
    if name == "strongest_n_ties" and params.get("rule") == "both":
        return replace(
            entry,
            summary="which keeps the edges that are among the n heaviest of both "
            "of their endpoints (of the source's out-edges and the target's "
            "in-edges in a directed network), counting any edges tied with the "
            "n-th heaviest",
            refs=("brito1997",),
        )
    return entry


#: Scores from shared neighbors, which take ``sides=`` for two kinds of nodes.
_SHARED_NEIGHBORS = frozenset(
    {
        "neighborhood_overlap",
        "jaccard_backbone",
        "dice_backbone",
        "cosine_backbone",
        "hub_promoted_index",
        "hub_depressed_index",
        "lhn_local_index",
        "adamic_adar_index",
        "resource_allocation_index",
        "lspar",
    }
)

#: Scorers whose ``unit=`` converts weights to counts.
_UNIT_METHODS = frozenset(
    {
        "marginal_likelihood_filter",
        "hypergeometric_filter",
        "covariate_filter",
        "ecm_filter",
        "direction_filter",
        "noise_corrected_filter",
        "mdl_backbone",
    }
)


def _model_sentences(name, params, backbone, md):
    """Sentences for model choices that change the null (``a``, ``unit``).

    Returns ``(sentences, reference_keys, remaining_params)``; the parameters
    described here are removed from the generic "Other parameters" list.
    """
    params = dict(params)
    sentences, keys = [], []

    def code(text):
        return f"`{text}`" if md else text

    if name in ("disparity_filter", "strongest_n_ties", "node_degree_filter"):
        sides, only = params.pop("sides", "bipartite"), params.pop("only", None)
        if only is not None:
            sentences.append(
                "The network has two kinds of nodes, and the rule was applied only to "
                f"the nodes whose attribute {code(repr(sides))} is {code(repr(only))}."
            )
    if name == "s_core_backbone" and (x := params.pop("weight_exponent", 1)) != 1:
        keys += ["opsahl2010", "garas2012"]
        sentences.append(
            "In place of the strength, each node was ranked by a combination of its "
            f"degree k and strength s, k^(1 - x) s^x with {code(f'x = {_num(x)}')} "
            f"({REFERENCES['opsahl2010'].cite()}; {REFERENCES['garas2012'].cite()})."
        )
    if name == "transitivity_filter":
        if params.pop("statistic", "shared") == "closure":
            keys.append("opsahl2013")
            sentences.append(
                "Clustering was measured as the share of closed four-paths "
                "through a node: paths between two nodes of its kind that have "
                "another neighbor in common "
                f"({REFERENCES['opsahl2013'].cite()})."
            )
    if name in ("dice_backbone", "cosine_backbone"):
        weight = params.pop("weight", None)
        if weight is not None:
            keys.append("opsahl2009")
            sentences.append(
                f"Neighbors were compared by the edge weights {code(repr(weight))}, "
                "an idea from the weighted clustering coefficient of "
                f"{REFERENCES['opsahl2009'].cite()}."
            )
    if name in _SHARED_NEIGHBORS and params.pop("sides", None) is not None:
        keys.append("zhang2008")
        sentences.append(
            "The network has two kinds of nodes, so each end of an edge was "
            "compared with the other neighbors of the other end, which are nodes of "
            "the same kind, and the edge got the mean of these similarities "
            f"({REFERENCES['zhang2008'].cite()})."
        )
    if name == "modularity_backbone" and params.pop("sides", None) is not None:
        keys.append("barber2007")
        sentences.append(
            "The network has two kinds of nodes, and the modularity expected edges "
            f"only between nodes of different kinds ({REFERENCES['barber2007'].cite()})."
        )
    if name == "disparity_filter" and "a" in params:
        a = params.pop("a")
        if a == "ml":
            fitted = getattr(backbone, "graph", {}).get("disparity_a")
            value = (
                f"estimated by maximum likelihood ({code(f'a = {fitted:.3g}')})"
                if isinstance(fitted, float)
                else "estimated by maximum likelihood"
            )
        else:
            value = code(f"a = {_num(a)}")
        if a != 1:
            keys.append("marcaccioli2019")
            sentences.append(
                "The uniform null model was generalized to a symmetric "
                "Dirichlet distribution of each node's weight shares with "
                f"concentration 1/a, {value}; this is the large-strength limit "
                "of the Pólya urn null model "
                f"({REFERENCES['marcaccioli2019'].cite()})."
            )
    if name == "noise_corrected_filter" and "pvalue_method" in params:
        if params.pop("pvalue_method") == "delta":
            sentences.append(
                "Instead of the binomial tail, the p-values were the normal "
                "approximation to each edge's lift score divided by its "
                "posterior standard deviation (the paper's delta rule), which "
                "is not calibrated on low-count graphs."
            )
    if name == "statistically_validated_cores" and "pvalue_method" in params:
        if params.pop("pvalue_method") == "exact":
            sentences.append(
                "Instead of the binomial approximation, the p-values were computed "
                "with the exact distribution of the number of shared hyperedges."
            )
    if name in (
        "marginal_likelihood_filter",
        "noise_corrected_filter",
        "covariate_filter",
        "ecm_filter",
    ):
        if params.pop("sides", None) is not None:
            sentences.append(
                "The network has two kinds of nodes, and the null model joined only "
                "nodes of different kinds."
            )
    if name == "coarsen_graph" and "groups" in params:
        groups = params.pop("groups")
        if isinstance(groups, str):
            sentences.append(
                f"The groups were given by the node attribute {code(repr(groups))}."
            )
    if name == "bipartite_coarsening":
        if params.pop("method", "matching") == "label_propagation":
            keys.append("valejo2020")
            sentences.append(
                "The groups were found by label propagation, in which each node takes "
                "over the label that is most common among similar nodes "
                f"({REFERENCES['valejo2020'].cite()})."
            )
        else:
            sentences.append("The most similar pairs were merged first, in rounds.")
        how = params.pop("similarity", "cosine")
        measure = {
            "cosine": "the cosine of their edge weights",
            "jaccard": "the Jaccard index of their neighbors",
            "shared": "the number of shared neighbors",
        }[how]
        sentences.append(f"The similarity of two nodes was {measure}.")
    if name == "structural_equivalence":
        n_groups, how = params.pop("n_groups", None), params.pop("method", "kmeans")
        if n_groups is not None:
            how, key = {
                "kmeans": ("k-means on the rows", "riondato2017"),
                "correlation": ("average linkage of the correlations", "breiger1975"),
                "distance": ("average linkage of the distances", "burt1976"),
            }[how]
            how += "" if how.startswith("k") else " between the rows"
            keys.append(key)
            sentences.append(
                f"To get {code(f'n_groups = {n_groups}')} groups, nodes with similar edges "
                f"were merged too, by {how} of the adjacency matrix "
                f"({REFERENCES[key].cite()})."
            )
    if name == "regular_equivalence":
        params.pop("method", None)  # named in the summary if it was used
    if METHODS[name].kind == COARSENING and "within" in params:
        within = params.pop("within")
        if isinstance(within, str):
            sentences.append(
                "Nodes with different values of the attribute "
                f"{code(repr(within))} were never merged."
            )
        elif within is not None:
            sentences.append("Nodes from different given groups were never merged.")
    if name == "matching_coarsening":
        params.pop("score", None)  # in the summary
        if (most := params.pop("max_members", None)) is not None:
            sentences.append(f"A group could have at most {most} members.")
    if name == "hypergeometric_filter" and "groups" in params:
        groups = params.pop("groups")
        if groups is not None:
            known = (
                f"the node groups given by the attribute {code(repr(groups))}"
                if isinstance(groups, str)
                else "known node groups"
            )
            sentences.append(
                "The null model was conditioned on the total weight observed "
                f"within and between {known}."
            )
    if name == "covariate_filter":
        covariates = params.pop("covariates", None)
        if covariates:
            names = ", ".join(code(str(c)) for c in covariates)
            what = "covariate" if len(covariates) == 1 else "covariates"
            sentences.append(f"The model had the {what} {names}.")
        family = params.pop("family", "negative_binomial")
        phi = getattr(backbone, "graph", {}).get("covariate_dispersion")
        if family == "poisson":
            sentences.append("Counts were taken to be Poisson distributed.")
        else:
            value = f" ({code(f'phi = {phi:.3g}')})" if isinstance(phi, float) else ""
            sentences.append(
                "Counts were taken to be negative binomial, with one dispersion "
                f"estimated from all pairs of nodes{value}."
            )
    if name in _UNIT_METHODS and "unit" in params:
        unit = params.pop("unit")
        if unit != 1:
            step = "testing" if METHODS[name].test else "scoring"
            sentences.append(
                "Edge weights were converted to counts in units of "
                f"{code(f'unit = {_num(unit)}')} (count = weight / unit) before "
                f"{step}."
            )
    return sentences, keys, params


_INPUT_FORMS = {
    "snapshots": "snapshots",
    "events": "timestamped events",
    "spans": "contacts with a start and an end",
}


def _null(name, params, original, backbone):
    """The ``null=`` a score was tested against, or None if it was not tested.

    Taken from *params*, or else from the ``graph["temporal"]`` record of
    *backbone* or *original*.
    """
    null = params.get("null")
    for graph in (backbone, original):
        if null is None and isinstance(graph, nx.Graph):
            record = graph.graph.get("temporal")
            if isinstance(record, dict) and record.get("method") == name:
                null = record.get("parameters", {}).get("null")
    if null is not None and null not in METHODS[name].nulls:
        raise ValueError(
            f"null must be one of {tuple(METHODS[name].nulls)}, got {null!r}"
        )
    return null


def _temporal_sentences(name, params, original, backbone, md):
    """Sentences for a temporal method: the steps, eligibility, inner method.

    Reads ``graph["temporal"]`` of *backbone* (or else *original*).  Returns
    ``(sentences, reference_keys, remaining_params)``.
    """
    params = dict(params)
    meta = {}
    for graph in (backbone, original):
        if isinstance(graph, nx.Graph) and isinstance(
            graph.graph.get("temporal"), dict
        ):
            meta = graph.graph["temporal"]
            break
    sentences, keys = [], []
    if "n_steps" in meta:
        text = f"The network was observed in {meta['n_steps']} time steps"
        form = meta.get("input_form")
        if form in _INPUT_FORMS:
            text += f", given as {_INPUT_FORMS[form]}"
        if form in ("events", "spans"):
            freq = meta.get("freq")
            if freq is None:
                text += " with one step per distinct time"
            else:
                code = f"freq={freq!r}"
                text += f" binned with {f'`{code}`' if md else code}"
        sentences.append(text + ".")
    if meta.get("kalman", {}).get("absent") == "unknown":
        sentences.append(
            "An absent edge was treated as unknown, also in the steps in which "
            "both of its endpoints were present."
        )
    elif name == "increase_filter":
        baseline = params.get("baseline", meta.get("parameters", {}).get("baseline", 2))
        before = "step" if baseline == 1 else f"{baseline} steps"
        sentences.append(
            f"The last of these steps was compared with the {before} before it, and an "
            "absent edge counted as 0."
            if "n_steps" in meta
            else f"One step was compared with the {before} before it, and an absent "
            "edge counted as 0."
        )
    else:
        sentences.append(
            "An absent edge counted as an observed zero only in the steps in which "
            "both of its endpoints were present (its eligible steps); in the other "
            "steps it was treated as unknown."
        )
    stored = meta.get("parameters", {})
    null = _null(name, params, original, backbone)
    params.pop("null", None)
    if null is not None:
        text, null_keys = METHODS[name].nulls[null]
        keys += null_keys
        cites = "; ".join(REFERENCES[k].cite() for k in null_keys)
        sentences.append(f"{text} ({cites}).")
    observe = params.get("observe", stored.get("observe", "presence"))
    if name in ("backbone_stability", "kalman_backbone") or (
        name == "edge_persistence_hmm" and observe != "presence"
    ):
        inner = params.pop("method", None)
        if inner is None:
            inner = stored.get("method")
        try:
            _, entry = _resolve(inner)
        except (TypeError, ValueError):
            entry = None
        if entry is not None:
            cites = "; ".join(REFERENCES[k].cite() for k in entry.refs)
            keys += list(entry.refs)
            text = f"In every step the edges were scored with {entry.label}"
            text += f" ({cites})" if cites else ""
            if name == "kalman_backbone":
                text += "."
            elif name == "edge_persistence_hmm" and observe == "pvalue":
                text += ", and its p-values were the observations of the model."
            else:
                text += ", and the same cut was applied in each step."
            sentences.append(text)
    if name == "edge_persistence_hmm":
        sentences += _hmm_sentences(meta.get("hmm"), observe)
        if "classes" in (meta.get("hmm") or {}):
            keys.append("vandepol1990")
    if name == "kalman_backbone":
        sentences += _kalman_sentences(meta.get("kalman", {}))
    return sentences, keys, params


def _kalman_mode(*graphs):
    """The *mode* in the record of :func:`kalman_backbone`, or None."""
    for graph in graphs:
        if isinstance(graph, nx.Graph):
            record = graph.graph.get("temporal")
            if isinstance(record, dict) and record.get("method") == "kalman_backbone":
                return record.get("kalman", {}).get("mode")
    return None


def _kalman_sentences(fit):
    """Sentences on the smoothing of :func:`kalman_backbone` from its record."""
    sentences = []
    q = fit.get("q")
    if q is not None:
        how = {
            "half_life": "set from a half-life",
            "q": "set by the analyst",
            "likelihood": "estimated by maximum pooled likelihood",
        }.get(fit.get("q_source"), "")
        text = f"The process variance was q = {q:.3g} per step"
        if how:
            text += f", {how}"
        half = fit.get("half_life")
        if half is not None and half != float("inf"):
            text += f" (a smoothing half-life of {half:.3g} steps)"
        sentences.append(text + ".")
    mode = fit.get("mode")
    if mode in ("smoother", "filter"):
        used = "all steps" if mode == "smoother" else "only past and current steps"
        what = "smoothed" if mode == "smoother" else "filtered"
        sentences.append(
            f"Each step's {what} estimate used {used}; an edge's p-value tests "
            f"the largest standardized {what} score over its steps against "
            "a simulated null distribution, with a Bonferroni bound over the "
            "steps for scores beyond every simulated one."
        )
    return sentences


def _hmm_sentences(model, observe):
    """Sentences on the model that ``edge_persistence_hmm`` fitted."""
    what = {
        "keep": "whether the per-step backbone kept the edge",
        "pvalue": "the edge's p-value",
    }.get(observe, "whether the edge was present")
    sentences = [
        f"In each eligible step the model observed {what}; the other steps "
        "carried no evidence."
    ]
    if isinstance(model, dict) and "classes" in model:
        return sentences + _hmm_class_sentences(model)
    if not isinstance(model, dict) or "a01" not in model:
        return sentences
    names = ["a01", "a10", *(("a",) if "a" in model else ("alpha", "beta"))]
    values = ", ".join(f"{n} = {model[n]:.3g}" for n in names)
    fixed = set(model.get("fixed", ()))
    if fixed >= set(names):
        how = "were fixed at"
    else:
        how = "were estimated by expectation-maximization pooled over all edges"
        if fixed & set(names):
            how += f" (with {', '.join(sorted(fixed & set(names)))} fixed)"
        how += " as"
    sentences.append(
        "Its transition probabilities (a01 from inactive to active, a10 back) "
        f"and emission parameters {how} {values}."
    )
    return sentences


def _hmm_class_sentences(model):
    """Sentences on a mixture of chains (``n_classes`` above 1)."""
    names = ("a",) if "a" in model else ("alpha", "beta")
    shared = ", ".join(f"{n} = {model[n]:.3g}" for n in names)
    classes = "; ".join(
        f"class {k}: a01 = {c['a01']:.3g}, a10 = {c['a10']:.3g}, {c['n_edges']} edges"
        for k, c in enumerate(model["classes"])
    )
    fixed = [n for n in model.get("fixed", ()) if n != "pi1"]
    how = f" (with {', '.join(fixed)} fixed)" if fixed else ""
    return [
        f"The edges were assigned to {len(model['classes'])} latent classes that "
        "switch at different rates and share the emission parameters "
        f"({REFERENCES['vandepol1990'].cite()}), "
        f"estimated by expectation-maximization{how}: {shared}; {classes} (a01 "
        "is the transition probability from inactive to active, a10 back).",
        f"The Bayesian information criterion was {model['bic']:.1f}, against "
        f"{model['bic_pooled']:.1f} with one class.",
    ]


def _transform_sentences(original, backbone, md, test):
    """Sentences for weight transforms recorded by ``transform_weights``."""
    records = []
    for graph in (backbone, original):
        if isinstance(graph, nx.Graph) and graph.graph.get("weight_transforms"):
            records = graph.graph["weight_transforms"]
            break
    sentences = []
    for rec in records:
        how = f"`{rec['transform']}`" if md else rec["transform"]
        src, dst = repr(rec["weight"]), repr(rec["out"])
        into = "" if src == dst else f" into the attribute {dst}"
        sentences.append(
            f"Before scoring, the edge weights ({src}) were transformed with "
            f"{how}{into}, so the {'null model' if test else 'method'} applies to "
            "the transformed weights."
        )
    return sentences


def _sign_sentence(backbone):
    if not isinstance(backbone, nx.Graph):
        return ""
    signs = [d.get("sign") for _, _, d in backbone.edges(data=True)]
    if not signs or any(s is None for s in signs):
        return ""
    pos = sum(1 for s in signs if s > 0)
    return (
        f" Of the retained edges, {pos} are significantly strong (sign +1) "
        f"and {len(signs) - pos} significantly weak (sign -1)."
    )


def describe_backbone(
    method: str | Callable[..., Any],
    *,
    alpha: float | None = None,
    mtc: str | None = "none",
    signed: bool = False,
    original: nx.Graph | Hyperedges | None = None,
    backbone: nx.Graph
    | Hyperedges
    | HypergraphBackbone
    | HypergraphSparsifier
    | ValidatedHypergraph
    | None = None,
    style: str = "text",
    **params: Any,
) -> str:
    """Write a methods paragraph and citations for a backbone.

    The counterpart of the ``narrative`` option of Neal's *Backbone 3.0*:
    the returned text names the method and its null model (or criterion),
    lists the parameters, states the multiple-testing correction, reports
    how much of the network the backbone keeps (via
    :mod:`~nx_backbone.measures`) and cites the method's papers and
    this package, with its installed version.

    Parameters
    ----------
    method : string or callable
        Name of a backbone function such as ``"disparity_filter"``, a short
        alias such as ``"disparity"`` or ``"svh"``, a method name accepted
        by :func:`~nx_backbone.backbone` such as ``"global"``, or the
        function itself.  Every described method is listed in
        ``nx_backbone.describe.METHODS``.  A :func:`functools.partial` of the
        function passes on its options, also an option that is itself called
        ``method``: see the last example.
    alpha : float or None, optional (default=None)
        Significance level the p-values were compared with.  Only valid for
        methods that produce p-values.
    mtc : string or None, optional (default="none")
        Multiple-testing correction applied before thresholding (see
        :func:`~nx_backbone.adjust_pvalues`), as passed to
        :func:`~nx_backbone.threshold_filter`.  ``None`` and ``"none"`` apply
        no correction.
    signed : bool, optional (default=False)
        Whether a two-tailed (signed) test was run.  Only valid for methods
        that take a ``signed`` argument.
    original : graph or iterable of hyperedges, optional
        The input network.  With *backbone*, the share of edges, nodes and
        weight kept is reported.  For a temporal method, the scored graph
        the method returned; the number of steps and the binning are read
        from its ``graph["temporal"]`` record (or that of *backbone*).
    backbone : graph, iterable of hyperedges or result object, optional
        The extracted backbone.
    style : {"text", "markdown", "bibtex"}, optional (default="text")
        ``"text"`` and ``"markdown"`` return the paragraph followed by a
        reference list; ``"bibtex"`` returns only the BibTeX entries.
    **params
        Other parameters used (for example ``s=0.5`` or ``weight="weight"``);
        they are listed in the paragraph.  A ``weight`` entry also names the
        edge attribute used for the weight share.  Parameters that change the
        null model get a sentence of their own: ``a`` of
        :func:`~nx_backbone.disparity_filter` (with ``a="ml"`` the
        estimate is read from ``backbone.graph["disparity_a"]``) and ``unit``
        of the count-based scorers.  Weight transforms recorded by
        :func:`~nx_backbone.transform_weights` in the graph attributes
        of *backbone* (or else *original*) are reported too.

    Returns
    -------
    description : string
        The paragraph and reference list, or BibTeX entries.

    Raises
    ------
    ValueError
        If *method* is not described in the registry, *style* or *mtc* is
        unknown, or *alpha*, *mtc* or *signed* is given for a method that
        does not support it, or *alpha* is outside [0, 1].
    TypeError
        If *original* or *backbone* has the wrong type for the method.

    See Also
    --------
    threshold_filter : Apply *alpha* and *mtc* to a scored graph.
    compare_backbones : Compare several backbones on the same measures.

    Notes
    -----
    The package is cited with the year 2026 and the installed version, which
    identifies the code; ``CITATION.cff`` in the repository carries the same
    metadata.

    Examples
    --------
    A disparity-filter backbone of Les Misérables at ``alpha = 0.05``:

    >>> import networkx as nx
    >>> import nx_backbone as nb
    >>> G = nx.les_miserables_graph()
    >>> scored = nb.disparity_filter(G)
    >>> bb = nb.threshold_filter(scored, "disparity_pvalue", 0.05)
    >>> text = nb.describe_backbone(
    ...     "disparity_filter", alpha=0.05, original=G, backbone=bb
    ... )
    >>> print(text)  # doctest: +NORMALIZE_WHITESPACE, +ELLIPSIS
    We extracted the backbone with the disparity filter (Serrano et al.,
    2009), which tests each edge's weight against a null model in which
    each node's strength is spread uniformly at random over its edges.
    Edges were kept if their p-value was below alpha = 0.05, without
    correction for multiple comparisons. The backbone retains 9 of 254
    edges (3.5%) and 10 of 77 non-isolated nodes (13.0%), and 17.1% of the
    total edge weight. Backbones were computed with nx-backbone
    version ... (Keegan, 2026).
    <BLANKLINE>
    References
    <BLANKLINE>
    Keegan, B. C. (2026). nx-backbone: Backbone extraction algorithms
    for complex networks (Version ...) [Python package].
    https://github.com/brianckeegan/nx-backbone
    Serrano, M. A., Boguñá, M., & Vespignani, A. (2009). Extracting the
    multiscale backbone of complex weighted networks. Proceedings of the
    National Academy of Sciences, 106(16), 6483-6488.
    https://doi.org/10.1073/pnas.0808904106

    Multiple linkage analysis has an option called ``method``, which a
    :func:`functools.partial` passes on:

    >>> from functools import partial
    >>> text = nb.describe_backbone(
    ...     partial(nb.multiple_linkage_analysis, method="lans", alpha=0.05)
    ... )
    >>> print(text.split(",")[0])
    We extracted the backbone with locally adaptive network sparsification (LANS) (Foti et al.

    The BibTeX entries for an L-Spar backbone:

    >>> print(nb.describe_backbone("lspar", s=0.5, style="bibtex"))  # doctest: +ELLIPSIS
    @inproceedings{satuluri2011,
      author = {Satuluri, V. and Parthasarathy, S. and Ruan, Y.},
      title = {Local graph sparsification for scalable clustering},
      booktitle = {Proceedings of the ACM SIGMOD International Conference on Management of Data},
      pages = {721--732},
      year = {2011},
      doi = {10.1145/1989323.1989399}
    }
    <BLANKLINE>
    @misc{keegan_nx_backbone,
      author = {Keegan, Brian C.},
      title = {nx-backbone: Backbone extraction algorithms for complex networks},
      year = {2026},
      version = {...},
      url = {https://github.com/brianckeegan/nx-backbone},
      note = {Python package}
    }
    """
    if isinstance(method, partial):
        if method.args:
            raise TypeError(
                "a functools.partial for method= can have keyword arguments only"
            )
        params = {**method.keywords, **params}
        if alpha is None:
            alpha = params.pop("alpha", None)
        signed = params.pop("signed", False) or signed
        mtc = params.pop("mtc", "none") if mtc in (None, "none") else mtc
    name, entry = _resolve(method)
    options = params
    if name == "kalman_backbone":
        options = {"mode": _kalman_mode(original, backbone), **params}
    entry = _entry_for(name, entry, options)
    if name == "multiple_linkage_analysis" and entry.test and alpha is None:
        alpha = 0.05  # the default with which it chooses the edges
    if style not in _STYLES:
        raise ValueError(f"style must be one of {_STYLES}, got {style!r}")

    from nx_backbone.filters import _MTC_METHODS

    if entry.nulls and _null(name, params, original, backbone) is not None:
        entry = replace(entry, test=True)
    mtc_l = str(mtc).lower()
    if mtc_l not in _MTC_METHODS:
        raise ValueError(f"mtc must be one of {_MTC_METHODS}, got {mtc!r}")
    if alpha is not None:
        check_alpha(alpha)
    if not entry.test and (alpha is not None or mtc_l != "none"):
        hint = " (it does with null=)" if entry.nulls else ""
        hint = " (it does with pvalue=True)" if name == "weight_trend" else hint
        raise ValueError(
            f"{name} does not produce p-values{hint}, so alpha and mtc do not apply"
        )
    if entry.builtin_mtc and mtc_l != "none":
        raise ValueError(
            f"{name} applies its own {entry.builtin_mtc!r} correction; leave mtc='none'"
        )
    if signed:
        import nx_backbone as nb

        if "signed" not in inspect.signature(getattr(nb, name)).parameters:
            raise ValueError(f"{name} has no signed (two-tailed) variant")

    keys = list(entry.refs)
    if name == "sdsm" and any(
        params.get(k) is not None for k in ("prohibited", "required")
    ):
        keys.append("neal2024")
    method_cites = "; ".join(REFERENCES[k].cite() for k in keys)
    model_sentences, model_keys, params = _model_sentences(
        name, params, backbone, style == "markdown"
    )
    keys += [k for k in model_keys if k not in keys]
    if entry.kind == TEMPORAL:
        temporal_sentences, temporal_keys, params = _temporal_sentences(
            name, params, original, backbone, style == "markdown"
        )
        model_sentences += temporal_sentences
        keys += [k for k in temporal_keys if k not in keys]

    if mtc_l != "none":
        mtc_phrase, mtc_keys = _MTC_TEXT[mtc_l]
    elif entry.builtin_mtc:
        mtc_phrase, mtc_keys = _MTC_TEXT[entry.builtin_mtc]
    else:
        mtc_phrase, mtc_keys = None, ()
    keys += [k for k in mtc_keys if k not in keys]

    version = _package_version()
    if style == "bibtex":
        entries = [REFERENCES[k].bibtex() for k in keys]
        return "\n\n".join([*entries, _package_bibtex(version)])

    md = style == "markdown"
    inner = "; ".join(filter(None, [f"`{name}`" if md else "", method_cites]))
    cite = f" ({inner})" if inner else ""
    if entry.kind == B and not entry.test:
        verb = "We projected the bipartite network with"
    elif entry.kind == TEMPORAL:
        verb = "We scored the edges of the temporal network with"
    elif entry.kind == COARSENING:
        verb = "We coarsened the network by"
    else:
        verb = "We extracted the backbone with"
    sentences = [f"{verb} {entry.label}{cite}, {entry.summary}."]
    sentences += model_sentences
    sentences += _transform_sentences(original, backbone, md, entry.test)

    if signed:
        sentences.append(
            "A two-tailed test was used, so the signed backbone keeps both "
            "significantly strong and significantly weak edges, marked by a "
            "sign attribute of +1 and -1."
        )
    if entry.test:
        unit = {H: "Hyperedges", B: "Agent pairs"}.get(entry.kind, "Edges")
        if name == "statistically_validated_cores":
            unit = "Groups of nodes"
        mtc_cite = "; ".join(REFERENCES[k].cite() for k in mtc_keys)
        mtc_cite = f" ({mtc_cite})" if mtc_cite else ""
        if alpha is None:
            sentence = "P-values were computed for every candidate"
            if mtc_phrase:
                sentence += f" and adjusted with {mtc_phrase}{mtc_cite}"
        else:
            a = f"`alpha = {alpha:g}`" if md else f"alpha = {alpha:g}"
            rule = "at most" if name == "multiple_linkage_analysis" else "below"
            sentence = f"{unit} were kept if their p-value was {rule} {a}"
            if mtc_phrase and entry.builtin_mtc:
                sentence += f", with {mtc_phrase} applied within the method{mtc_cite}"
            elif mtc_phrase:
                sentence += f" after {mtc_phrase} for multiple comparisons{mtc_cite}"
            else:
                sentence += ", without correction for multiple comparisons"
        sentences.append(sentence + ".")
    if params:
        listed = ", ".join(_fmt_param(k, v, md) for k, v in params.items())
        sentences.append(f"Other parameters: {listed}.")

    size = _size_sentence(entry, original, backbone, params.get("weight", "weight"))
    if size:
        if signed:
            size += _sign_sentence(backbone)
        sentences.append(size)
    sentences.append(
        f"{'Calculations' if entry.kind == COARSENING else 'Backbones'} were "
        f"{'done' if entry.kind == COARSENING else 'computed'} with nx-backbone version {version} "
        f"(Keegan, {CITATION_YEAR})."
    )

    refs = [REFERENCES[k] for k in keys]
    entries = [(r.authors[0], r.year, r.text(markdown=md)) for r in refs]
    entries.append(("Keegan, B. C.", 0, _package_text(version, md)))
    entries.sort(key=lambda t: (t[0].lower(), t[1]))
    if md:
        reflist = "\n".join(f"- {t}" for *_, t in entries)
        return " ".join(sentences) + "\n\n**References**\n\n" + reflist
    return (
        " ".join(sentences) + "\n\nReferences\n\n" + "\n".join(t for *_, t in entries)
    )
