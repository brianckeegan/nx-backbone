"""
Networks to try the methods on, and to compare them with.

Fifteen networks from biology, society, infrastructure and language ship with the
package as CSV files, so that they load without an internet connection: seven
weighted graphs, six bipartite graphs and two hypergraphs.  Their weights are
counts, flows, capacities, shares and similarities.  None has more than 12,000
edges.

- :func:`~nx_backbone.load_dataset` returns a graph;
- :func:`~nx_backbone.load_events` returns the edits of Wikipedia with their dates;
- :func:`~nx_backbone.load_hypergraph` returns the groups of a hypergraph and
  how often each occurs;
- :func:`~nx_backbone.dataset_info` gives the citation, the license and what was
  changed.

Please cite the source of a network when you use it.  The networks have their
own licenses, listed there: the license of ``nx-backbone`` does not cover them.
"""

from __future__ import annotations

import csv
import re
from datetime import datetime
from functools import lru_cache
from importlib import resources
from typing import TYPE_CHECKING

import networkx as nx

from nx_backbone._docstrings import append_complexity_docstrings

if TYPE_CHECKING:
    from typing import Any

    from nx_backbone._typing import Hyperedge

__all__ = ["dataset_info", "load_dataset", "load_events", "load_hypergraph"]


def _rows(filename):
    """The rows of a CSV file in ``nx_backbone/data``, or None without the file."""
    path = resources.files("nx_backbone") / "data" / filename
    if not path.is_file():
        return None
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _number(text):
    """The number that *text* stands for, or *text* itself.

    ``float`` alone would also read "nan", the code of the language Min Nan.
    """
    if re.fullmatch(r"-?\d+", text):
        return int(text)
    if re.fullmatch(r"-?\d+\.?\d*(e-?\d+)?", text):
        return float(text)
    return text


@lru_cache(maxsize=1)
def _catalog():
    catalog = {}
    for row in _rows("datasets.csv"):
        row["nodes"], row["edges"] = int(row["nodes"]), int(row["edges"])
        catalog[row["name"]] = row
    return catalog


def _record(name):
    try:
        return dict(_catalog()[name])
    except KeyError:
        names = ", ".join(repr(n) for n in _catalog())
        raise ValueError(f"unknown dataset {name!r}; choose from {names}") from None


def dataset_info(name: str | None = None) -> dict[str, Any]:
    """Citations, licenses and contents of the networks in the package.

    Parameters
    ----------
    name : str or None, optional (default=None)
        One dataset, or ``None`` for all of them.

    Returns
    -------
    info : dict
        For one dataset, a dictionary with these keys:

        - ``name`` and ``title``;
        - ``domain``: ``"biological"``, ``"social"``, ``"infrastructure"`` or
          ``"information"``;
        - ``kind``: ``"graph"``, ``"directed graph"``, ``"bipartite graph"`` or
          ``"hypergraph"``;
        - ``nodes`` and ``edges``: their numbers;
        - ``sides``: in a bipartite graph, what the nodes with ``bipartite`` 0
          and those with 1 are, such as ``"senators, committees"``; in a
          hypergraph, what the nodes and the groups are; otherwise empty;
        - ``weight``: what the weights measure;
        - ``license`` and ``license_url``.  ``"none stated"`` means that we found
          no license at the source: ask its authors before you redistribute it;
        - ``source``: where the data come from;
        - ``citation`` and ``doi`` (several are separated by a space);
        - ``changes``: how the data differ from the source.

        Without *name*, a dictionary from the names to these dictionaries.

    Raises
    ------
    ValueError
        If there is no dataset called *name*.

    See Also
    --------
    load_dataset : Load a graph.
    load_hypergraph : Load a hypergraph.

    Examples
    --------
    >>> import nx_backbone as nb
    >>> for name, info in nb.dataset_info().items():
    ...     print(f"{name}: {info['kind']}, {info['edges']} edges")
    c_elegans: directed graph, 4841 edges
    florida_bay: directed graph, 2137 edges
    cs_faculty_hiring: directed graph, 5113 edges
    enron_emails: hypergraph, 1459 edges
    drug_classes: hypergraph, 1797 edges
    us_airports: graph, 4140 edges
    power_grid: graph, 9011 edges
    shakespeare_sonnets: graph, 11781 edges
    social_networks_journal: bipartite graph, 3833 edges
    wikipedia_editors: bipartite graph, 10764 edges
    us_senators: bipartite graph, 7519 edges
    sp500_boards: bipartite graph, 5435 edges
    country_languages: bipartite graph, 1579 edges
    southern_women: bipartite graph, 89 edges
    karate_club: graph, 78 edges
    >>> nb.dataset_info("us_airports")["weight"]
    'Seats on scheduled flights between two airports, both directions'
    """
    if name is None:
        return {n: dict(record) for n, record in _catalog().items()}
    return _record(name)


def load_dataset(name: str) -> nx.Graph:
    """Load one of the networks in the package as a graph.

    Parameters
    ----------
    name : str
        ``"c_elegans"``, ``"florida_bay"``, ``"cs_faculty_hiring"``,
        ``"us_airports"``, ``"power_grid"``, ``"shakespeare_sonnets"``,
        ``"social_networks_journal"``, ``"wikipedia_editors"``, ``"us_senators"``,
        ``"sp500_boards"``, ``"country_languages"``, ``"southern_women"`` or
        ``"karate_club"``.
        :func:`dataset_info` describes them.

    Returns
    -------
    G : networkx.Graph or networkx.DiGraph
        A new graph with the edge attribute ``"weight"``.  The nodes are names
        where the source has them, and integers otherwise.  What else is known
        about a node is in its attributes.  ``G.graph`` holds the result of
        :func:`dataset_info`, with the citation and the license.

        In a bipartite graph, the node attribute ``"bipartite"`` is 0 for the
        authors, articles, senators, companies, countries and women, and 1 for
        the papers, editors, committees, directors, languages and events.

    Raises
    ------
    ValueError
        If there is no dataset called *name*, or it is a hypergraph.

    See Also
    --------
    load_events : Load a network with the time of each event.
    load_hypergraph : Load a hypergraph.
    dataset_info : Citations, licenses and what the weights measure.

    Examples
    --------
    >>> import nx_backbone as nb
    >>> G = nb.load_dataset("us_airports")
    >>> G.number_of_nodes(), G.number_of_edges()
    (500, 4140)
    >>> H = nb.disparity_filter(G)
    >>> nb.threshold_filter(H, "disparity_pvalue", 0.05).number_of_edges()
    493

    A bipartite graph can be projected onto either side:

    >>> B = nb.load_dataset("us_senators")
    >>> senators = [n for n, side in B.nodes(data="bipartite") if side == 0]
    >>> nb.simple_projection(B, senators)["Ted Cruz"]["John Cornyn"]["weight"]
    26.0
    """
    record = _record(name)
    if record["kind"] == "hypergraph":
        raise ValueError(f"{name!r} is a hypergraph; use load_hypergraph({name!r})")
    G: nx.Graph = nx.DiGraph() if record["kind"] == "directed graph" else nx.Graph()
    G.graph.update(record)
    labels = {}
    for row in _rows(f"{name}_nodes.csv") or ():
        index = int(row.pop("id"))
        labels[index] = row.pop("name", index)
        G.add_node(labels[index], **{k: _number(v) for k, v in row.items() if v})
    for row in _rows(f"{name}_edges.csv"):
        u, v = int(row["source"]), int(row["target"])
        G.add_edge(labels.get(u, u), labels.get(v, v), weight=_number(row["weight"]))
    return G


def load_events(name: str) -> nx.MultiGraph:
    """Load a network in the package with the time of each event.

    Parameters
    ----------
    name : str
        ``"wikipedia_editors"``, the only one with times: who edited which
        article on which day.

    Returns
    -------
    M : networkx.MultiGraph
        The nodes of :func:`load_dataset`, and one edge per event with its date
        in the edge attribute ``"time"``, a :class:`datetime.datetime`.  The
        temporal functions take it as it is.

    Raises
    ------
    ValueError
        If there is no dataset called *name*, or it has no times.

    See Also
    --------
    load_dataset : The same network with the number of events as weights.
    snapshots_from_events : Cut the events into steps.

    Examples
    --------
    >>> import nx_backbone as nb
    >>> from datetime import timedelta
    >>> M = nb.load_events("wikipedia_editors")
    >>> M.number_of_edges()
    24744
    >>> months = nb.snapshots_from_events(M, freq=timedelta(days=30))
    >>> len(months)
    307
    """
    _record(name)
    rows = _rows(f"{name}_edges.csv")
    if "times" not in rows[0]:
        raise ValueError(f"{name!r} has no times; only 'wikipedia_editors' has")
    G = load_dataset(name)
    M: nx.MultiGraph = nx.MultiGraph(**G.graph)
    M.add_nodes_from(G.nodes(data=True))
    nodes = list(G)  # in the order of their numbers
    for row in rows:
        u, v = nodes[int(row["source"])], nodes[int(row["target"])]
        for day in row["times"].split():
            M.add_edge(u, v, time=datetime.fromisoformat(day))
    return M


def load_hypergraph(name: str) -> tuple[list[Hyperedge], list[int]]:
    """Load one of the hypergraphs in the package.

    Parameters
    ----------
    name : str
        One of

        - ``"enron_emails"``: the people on each email, sender included;
        - ``"drug_classes"``: the classes of each drug product, by name.

    Returns
    -------
    hyperedges : list of frozenset
        The distinct groups of two or more nodes.
    weights : list of int
        How often each group occurs, in the same order.

    Raises
    ------
    ValueError
        If there is no dataset called *name*, or it is a graph.

    See Also
    --------
    load_dataset : Load a graph.
    dataset_info : Citations, licenses and what the weights measure.
    read_hif : Read other hypergraphs from a file.

    Examples
    --------
    >>> import nx_backbone as nb
    >>> emails, counts = nb.load_hypergraph("enron_emails")
    >>> len(emails), sum(counts)
    (1459, 10454)

    Many small groups lie inside larger ones, so a tenth of them describe the rest:

    >>> round(nb.mdl_hypergraph_backbone(emails).fraction_kept, 2)
    0.11
    """
    record = _record(name)
    if record["kind"] != "hypergraph":
        raise ValueError(f"{name!r} is a graph; use load_dataset({name!r})")
    labels = {int(row["id"]): row["name"] for row in _rows(f"{name}_nodes.csv") or ()}
    rows = _rows(f"{name}_edges.csv")
    hyperedges: list[Hyperedge] = [
        frozenset(labels.get(i, i) for i in map(int, row["members"].split()))
        for row in rows
    ]
    return hyperedges, [int(row["weight"]) for row in rows]


_COMPLEXITY = {
    "dataset_info": {"time": "O(1)", "space": "O(1)"},
    "load_dataset": {
        "time": "O(n + m)",
        "space": "O(n + m)",
        "notes": "Reads two small files from disk; the largest dataset takes under a tenth of a second.",
    },
    "load_events": {
        "time": "O(n + m)",
        "space": "O(n + m)",
        "notes": "m counts the events.",
    },
    "load_hypergraph": {
        "time": "O(Σ_e d(e))",
        "space": "O(Σ_e d(e))",
    },
}
append_complexity_docstrings(globals(), _COMPLEXITY)
