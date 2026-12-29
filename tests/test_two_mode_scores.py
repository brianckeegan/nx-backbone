"""Scores that count shared neighbors say so if edges never close a triangle (#360)."""

import warnings

import networkx as nx
import pytest

import nx_backbone as nb

SCORES = [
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
    "sparsify",
]


@pytest.mark.parametrize("name", SCORES)
def test_warns_and_scores_are_all_the_same(name):
    B = nb.load_dataset("southern_women")
    with pytest.warns(UserWarning, match=f"{name}: .*never share a neighbor") as caught:
        H = getattr(nb, name)(B)
    assert len(caught) == 1
    assert caught[0].filename == __file__
    before = set(next(iter(B.edges(data=True)))[2])
    for key in set(next(iter(H.edges(data=True)))[2]) - before:
        assert len(set(nx.get_edge_attributes(H, key).values())) == 1


@pytest.mark.parametrize("name", SCORES)
def test_no_warning_on_other_graphs(name):
    B = nb.load_dataset("southern_women")
    unmarked = nx.Graph(B.edges())
    marked = nx.Graph([(0, 1), (1, 2), (2, 0)])  # one edge inside a kind
    nx.set_node_attributes(marked, {0: 0, 1: 1, 2: 0}, "bipartite")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        getattr(nb, name)(unmarked)
        getattr(nb, name)(marked)
        getattr(nb, name)(nx.karate_club_graph())


@pytest.mark.parametrize("escore", ["jaccard", "triangles", "degree", "quadrangles"])
def test_sparsify_warns_only_for_scores_from_shared_neighbors(escore):
    B = nb.load_dataset("southern_women")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        nb.sparsify(B, escore=escore)
    assert len(caught) == (escore in ("jaccard", "triangles"))
