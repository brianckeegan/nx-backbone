"""Tests for nx_backbone.reconstruction_coarsening."""

import networkx as nx
import numpy as np
import pytest

import nx_backbone as nb
from nx_backbone.coarsening import _reconstruction_groups


def _matrix(seed, directed, integers=False, n=14):
    rng = np.random.default_rng(seed)
    weights = rng.integers(1, 5, (n, n)) if integers else rng.random((n, n))
    A = np.where(rng.random((n, n)) < 0.3, weights, 0.0)
    np.fill_diagonal(A, 0)
    return A if directed else np.triu(A) + np.triu(A).T


def _error(A, group, power=2):
    """Error of the weights that are spread evenly over the pairs of two groups."""
    n = len(A)
    B = np.zeros((n, n))
    for g in set(group):
        for h in set(group):
            pairs = [
                (i, j)
                for i in range(n)
                for j in range(n)
                if i != j and group[i] == g and group[j] == h
            ]
            if pairs:
                mean = sum(A[p] for p in pairs) / len(pairs)
                for p in pairs:
                    B[p] = mean
    return (abs(A - B) ** power).sum()


def _parts(group):
    """The groups as sets of positions, whatever their labels are."""
    return {frozenset(np.flatnonzero(np.array(group) == g).tolist()) for g in group}


def _slow(A, n_groups):
    """The definition: try every pair, and rebuild the network each time."""
    group = list(range(len(A)))
    while len(labels := sorted(set(group))) > n_groups:
        _, group = min(
            (round(_error(A, merged), 9), merged)
            for i, g in enumerate(labels)
            for h in labels[i + 1 :]
            for merged in [[g if x == h else x for x in group]]
        )
    return group


@pytest.mark.parametrize("directed", [False, True])
def test_every_step_is_the_best_merger(directed):
    for seed in range(3):
        A = _matrix(seed, directed, n=9)  # random weights, so there are no ties
        for n_groups in (6, 3, 1):
            group, error = _reconstruction_groups(A.copy(), n_groups)
            assert _parts(group) == _parts(_slow(A, n_groups))
            assert error == pytest.approx(_error(A, group))


@pytest.mark.parametrize("directed", [False, True])
@pytest.mark.parametrize("integers", [False, True])
def test_sum_over_the_steps_is_the_error_of_coarsening_quality(directed, integers):
    A = _matrix(5, directed, integers, n=60)
    G = nx.from_numpy_array(
        A, create_using=nx.DiGraph if directed else nx.Graph, edge_attr="w"
    )
    for n_groups in (60, 40, 7, 1):
        H = nb.reconstruction_coarsening(G, n_groups, weight="w")
        _, error = _reconstruction_groups(A.copy(), n_groups)
        q = nb.coarsening_quality(G, H, weight="w")
        assert len(H) == n_groups
        assert q["reconstruction_error"] == pytest.approx(error / (A**2).sum())


def test_absolute_error_of_the_paper_is_twice_the_squared_one():
    # LeFevre & Terzi (2010) use the absolute error for undirected graphs without weights.
    for seed in range(4):
        A = (_matrix(seed, False) > 0).astype(float)
        group, error = _reconstruction_groups(A.copy(), 4)
        assert _error(A, group, power=1) == pytest.approx(2 * error)


def test_star_of_the_paper():
    # Their example 5: two groups, the center and its neighbors, lose nothing.
    G = nx.star_graph(4)
    H = nb.reconstruction_coarsening(G, 2, weight=None)
    assert list(H.nodes(data="members")) == [(0, [0]), (1, [1, 2, 3, 4])]
    assert nb.coarsening_quality(G, H, weight=None)["reconstruction_error"] == 0


def test_finds_planted_roles_and_communities():
    # Nodes connect mostly to one group: their own, or another one.
    own, other = np.eye(4), np.eye(4)[[1, 0, 3, 2]]
    group = np.repeat(range(4), 40)
    for seed, partner in enumerate([own, own, other, other]):
        rng = np.random.default_rng(seed)
        P = (0.05 + 0.4 * partner)[group][:, group]
        A = np.triu(rng.random(P.shape) < P, 1) * rng.integers(1, 6, P.shape)
        H = nb.reconstruction_coarsening(nx.from_numpy_array(A + A.T), 4)
        right = [np.bincount(group[m]).max() for _, m in H.nodes(data="members")]
        assert sum(right) >= 0.95 * len(A)


def test_nodes_with_equal_edges_merge_first():
    G = nx.complete_multipartite_graph(3, 4, 5)
    H = nb.reconstruction_coarsening(G, 3, weight=None)
    assert [len(m) for _, m in H.nodes(data="members")] == [3, 4, 5]
    assert nb.coarsening_quality(G, H, weight=None)["reconstruction_error"] == 0


def test_direction_counts():
    # Both groups have edges to the hub, but in different directions.
    G = nx.DiGraph([("a", "hub"), ("b", "hub"), ("hub", "x"), ("hub", "y")])
    H = nb.reconstruction_coarsening(G, 3, weight=None)
    assert [m for _, m in H.nodes(data="members")] == [["a", "b"], ["hub"], ["x", "y"]]


def test_result_comes_from_coarsen_graph():
    G = nx.karate_club_graph()
    H = nb.reconstruction_coarsening(G, 5)
    assert list(H) == list(range(5))
    groups = [members for _, members in H.nodes(data="members")]
    expected = nb.coarsen_graph(G, groups)
    assert nx.utils.graphs_equal(H, expected)
    again = nb.reconstruction_coarsening(G, 5)
    assert nx.utils.graphs_equal(H, again)


def test_components_self_loops_and_negative_weights():
    G = nx.Graph([(0, 1), (2, 3)])
    G.add_node(4)
    G.add_edge(4, 4)
    H = nb.reconstruction_coarsening(G, 2, weight=None)
    assert sorted(v for _, m in H.nodes(data="members") for v in m) == [0, 1, 2, 3, 4]
    A = _matrix(1, False, n=9) - _matrix(2, False, n=9)
    group, error = _reconstruction_groups(A.copy(), 4)
    assert _parts(group) == _parts(_slow(A, 4))
    assert error == pytest.approx(_error(A, group))


def test_large_and_small_weights():
    # Differences of 1 must not drown in rounding errors of the weights of 1e6.
    G = nx.Graph()
    G.add_weighted_edges_from([("p", "q", 1e6), ("a", "x", 1), ("b", "x", 1)])
    G.add_weighted_edges_from([("c", "y", 3), ("d", "y", 3)])
    H = nb.reconstruction_coarsening(G, 5)
    groups = [m for _, m in H.nodes(data="members")]
    assert ["a", "b"] in groups and ["c", "d"] in groups and ["p", "q"] in groups


def test_small_input_and_errors():
    G = nx.path_graph(1)
    assert list(nb.reconstruction_coarsening(G, 1).nodes(data="members")) == [(0, [0])]
    P = nx.path_graph(3)
    for wrong in (0, 4, -1):
        with pytest.raises(ValueError, match="between 1 and the number of nodes"):
            nb.reconstruction_coarsening(P, wrong, weight=None)
    with pytest.raises(ValueError, match="number of nodes \\(0\\)"):
        nb.reconstruction_coarsening(nx.Graph(), 1)
    for wrong in (2.0, True, "2"):
        with pytest.raises(TypeError, match="whole number"):
            nb.reconstruction_coarsening(P, wrong, weight=None)
    with pytest.raises(nx.NetworkXError, match="has no 'weight' attribute"):
        nb.reconstruction_coarsening(P, 2)
    with pytest.raises(nx.NetworkXNotImplemented):
        nb.reconstruction_coarsening(nx.MultiGraph(P), 2)
