"""Tests for nx_backbone.bipartite_coarsening."""

import itertools
import warnings
from functools import partial

import networkx as nx
import numpy as np
import pytest

import nx_backbone as nb


def _graph(X):
    """A two-mode graph from a matrix; kind 0 has the rows, kind 1 the columns."""
    rows, cols = X.shape
    G = nx.Graph()
    G.add_nodes_from((f"r{i}" for i in range(rows)), bipartite=0)
    G.add_nodes_from((f"c{j}" for j in range(cols)), bipartite=1)
    G.add_weighted_edges_from(
        (f"r{i}", f"c{j}", int(X[i, j])) for i, j in np.argwhere(X).tolist()
    )
    return G


def _planted(noise, seed, n=200, groups=10):
    """Rows with random numbers of edges, mostly to the columns of their own group."""
    rng = np.random.default_rng(seed)
    size, X = n // groups, np.zeros((n, n), dtype=int)
    for i, activity in enumerate(rng.lognormal(0, 0.8, n)):
        for _ in range(max(3, rng.poisson(10 * activity))):
            own = i // size * size + rng.integers(size)
            X[i, rng.integers(n) if rng.random() < noise else own] += 1
    return _graph(X)


def _agreement(H, size=20):
    """Share of the rows that are in a group mostly from their own planted group."""
    right = 0
    for _, d in H.nodes(data=True):
        if d["bipartite"] == 0:
            planted = [int(v[1:]) // size for v in d["members"]]
            right += max(planted.count(g) for g in set(planted))
    return right / sum(
        d["n_members"] for _, d in H.nodes(data=True) if not d["bipartite"]
    )


def _groups(H, kind=0):
    return [d["members"] for _, d in H.nodes(data=True) if d["bipartite"] == kind]


def _score(a, b, similarity):
    if similarity == "cosine":
        return a @ b / np.sqrt((a @ a) * (b @ b))
    shared = np.sum((a > 0) & (b > 0))
    return shared if similarity == "shared" else shared / np.sum((a > 0) | (b > 0))


def _slow_matching(X, target, similarity, balance):
    """The definition: rounds of the most similar pairs, a fifth of the groups at most."""
    groups = [[i] for i in range(len(X))]
    while len(groups) > target:
        rows = [X[g].sum(axis=0) for g in groups]
        pairs = [
            (-round(float(_score(rows[a], rows[b], similarity)), 12), a, b)
            for a, b in itertools.combinations(range(len(rows)), 2)
            if np.any((rows[a] > 0) & (rows[b] > 0))
            and len(groups[a]) + len(groups[b]) <= np.ceil(balance * len(X) / target)
        ]
        stop, used = max(target, int(0.8 * len(groups))), set()
        merged = list(groups)
        for _, a, b in sorted(pairs):
            if len(groups) - len(used) // 2 == stop:
                break
            if a not in used and b not in used:
                used |= {a, b}
                merged[a], merged[b] = groups[a] + groups[b], None
        if not used:
            break
        groups = [g for g in merged if g is not None]
    return {frozenset(f"r{i}" for i in g) for g in groups}


@pytest.mark.parametrize("similarity", ["cosine", "jaccard", "shared"])
def test_matching_against_a_plain_version(similarity):
    rng = np.random.default_rng(3)
    for target, balance in [(20, 3), (8, 2), (3, 2.5), (1, 3)]:
        X = np.where(rng.random((30, 12)) < 0.3, rng.integers(1, 6, (30, 12)), 0)
        X[:, 0] = np.maximum(X[:, 0], 1)  # no row without edges
        H = nb.bipartite_coarsening(
            _graph(X), {0: target}, similarity=similarity, balance=balance
        )
        expected = _slow_matching(X, target, similarity, balance)
        assert set(map(frozenset, _groups(H))) == expected
        assert len(expected) == target


@pytest.mark.filterwarnings("ignore:bipartite_coarsening")  # 11 or 12 groups, not 10
def test_cosine_finds_what_shared_neighbors_miss():
    shares = {}
    for similarity in ("cosine", "shared"):
        shares[similarity] = np.mean(
            [
                _agreement(
                    nb.bipartite_coarsening(
                        _planted(0.3, seed), {0: 10}, similarity=similarity
                    )
                )
                for seed in range(3)
            ]
        )
    assert shares["cosine"] > 0.9
    assert shares["shared"] < 0.6


def test_label_propagation_finds_the_number_only_with_little_noise():
    how = {"method": "label_propagation", "seed": 0}
    H = nb.bipartite_coarsening(_planted(0.1, 0), {0: None}, **how)
    assert len(_groups(H)) == 10
    assert _agreement(H) > 0.95
    noisy = _planted(0.5, 0)
    assert len(_groups(nb.bipartite_coarsening(noisy, {0: None}, **how))) == 1
    H = nb.bipartite_coarsening(noisy, {0: 10}, **how)
    assert len(_groups(H)) == 10
    assert max(map(len, _groups(H))) <= 60
    assert _agreement(H) < 0.6


def test_balance_limits_the_largest_group():
    G = nb.load_dataset("wikipedia_editors")  # 236 articles
    for balance, largest in [(None, 158), (3, 30), (2, 20)]:
        H = nb.bipartite_coarsening(G, {0: 24}, balance=balance)
        assert len(_groups(H)) == 24
        assert max(map(len, _groups(H))) == pytest.approx(largest, abs=2)


def test_guide_example_of_label_propagation():
    G = nb.load_dataset("southern_women")
    H = nb.bipartite_coarsening(G, {0: None}, method="label_propagation", seed=1)
    assert [len(g) for g in _groups(H)] == [18]


def test_result_is_a_two_mode_network():
    G = _planted(0.2, 1)
    H = nb.bipartite_coarsening(G, {0: 10, 1: 25})
    side = dict(H.nodes(data="bipartite"))
    assert sorted(side.values()) == [0] * 10 + [1] * 25
    assert all(side[u] != side[v] for u, v in H.edges())
    for g, members in H.nodes(data="members"):
        assert {G.nodes[v]["bipartite"] for v in members} == {side[g]}
    # No weight is inside a group, so all of it is on the edges.
    assert H.size(weight="weight") == G.size(weight="weight")
    # Methods with options for two kinds of nodes accept it without a warning.
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for method in (nb.marginal_likelihood_filter, nb.jaccard_backbone):
            assert method(H, sides="bipartite").number_of_edges() == H.number_of_edges()
        nb.strongest_n_ties(H, only=0)
        agents = [v for v in H if side[v] == 0]
        assert set(nb.simple_projection(H, agents)) == set(agents)
    assert nx.is_bipartite(H)


def test_each_kind_is_coarsened_on_its_own():
    G = _planted(0.2, 2)
    both = nb.bipartite_coarsening(G, {0: 10, 1: 25})
    for kind, number in {0: 10, 1: 25}.items():
        H = nb.bipartite_coarsening(G, {kind: number})
        assert _groups(H, kind) == _groups(both, kind)
        # The other kind keeps its names and stays as it is.
        other = {v for v, k in G.nodes(data="bipartite") if k != kind}
        assert other <= set(H)
        assert len(H) == number + len(other)


def test_numbers_avoid_the_names_of_the_other_kind():
    G = nx.Graph([(10, 0), (11, 0), (12, 2), (13, 2)])
    nx.set_node_attributes(G, {v: "event" if v < 10 else "person" for v in G}, "kind")
    H = nb.bipartite_coarsening(G, {"person": 2}, weight=None, sides="kind")
    assert dict(H.nodes(data="members")) == {1: [10, 11], 0: [0], 3: [12, 13], 2: [2]}
    assert {v: d["kind"] for v, d in H.nodes(data=True)} == {
        1: "person",
        0: "event",
        3: "person",
        2: "event",
    }


def test_nodes_without_shared_neighbors_stay_apart():
    G = nx.Graph([("a", "x"), ("b", "x"), ("c", "y"), ("d", "y")])
    G.add_node("alone")
    nx.set_node_attributes(G, {v: int(v in ("x", "y")) for v in G}, "bipartite")
    for method in ("matching", "label_propagation"):
        with pytest.warns(UserWarning, match="3 nodes with 'bipartite' = 0 are left"):
            H = nb.bipartite_coarsening(G, {0: 1}, method=method, weight=None, seed=0)
        assert _groups(H) == [["a", "b"], ["c", "d"], ["alone"]]


def test_seed_and_zero_weights():
    G = _planted(0.4, 5)
    how = {"method": "label_propagation"}
    first, again = (
        nb.bipartite_coarsening(G, {0: 10}, seed=7, **how) for _ in range(2)
    )
    assert nx.utils.graphs_equal(first, again)
    # An edge with weight 0 is no shared neighbor.
    Z = _graph(np.array([[1, 0], [1, 1], [0, 1]]))
    Z.edges["r1", "c1"]["weight"] = 0
    with pytest.warns(UserWarning, match="2 nodes"):
        H = nb.bipartite_coarsening(Z, {0: 1})
    assert _groups(H) == [["r0", "r1"], ["r2"]]


def test_errors():
    G = _graph(np.eye(3, dtype=int))
    for n_nodes, message in [
        ({0: 0}, "between 1 and"),
        ({1: 4}, "between 1 and its number of nodes \\(3\\)"),
        ({2: 1}, "No node has 'bipartite' = 2; the values are 0 and 1"),
        ({0: None}, "Only method='label_propagation'"),
    ]:
        with pytest.raises(ValueError, match=message):
            nb.bipartite_coarsening(G, n_nodes)
    for n_nodes in (2, {0: 1.5}, {0: True}):
        with pytest.raises(TypeError, match="n_nodes must"):
            nb.bipartite_coarsening(G, n_nodes)
    for option in ({"method": "x"}, {"similarity": "x"}, {"balance": 1.5}):
        with pytest.raises(ValueError, match="must be"):
            nb.bipartite_coarsening(G, {0: 2}, **option)
    with pytest.raises(TypeError, match="sides must be the name"):
        nb.bipartite_coarsening(G, {0: 2}, sides={"r0"})
    with pytest.raises(ValueError, match="the values are missing"):
        nb.bipartite_coarsening(nx.Graph(), {0: 1})
    assert len(nb.bipartite_coarsening(nx.Graph(), {})) == 0
    with pytest.raises(nx.NetworkXError, match="has no 'bipartite' attribute"):
        nb.bipartite_coarsening(nx.path_graph(3), {0: 1}, weight=None)
    G.add_edge("r0", "r1", weight=1)
    with pytest.raises(nx.NetworkXError, match="same kind"):
        nb.bipartite_coarsening(G, {0: 2})
    G.edges["r0", "r1"]["weight"] = -1
    with pytest.raises(nx.NetworkXError, match="negative"):
        nb.bipartite_coarsening(G, {0: 2})
    for other in (nx.DiGraph(G), nx.MultiGraph(G)):
        with pytest.raises(nx.NetworkXNotImplemented):
            nb.bipartite_coarsening(other, {0: 2})


def test_description():
    labels = partial(nb.bipartite_coarsening, method="label_propagation")
    text = nb.describe_backbone(labels, similarity="jaccard")
    assert "label propagation" in text and "Valejo et al., 2020" in text
    assert "Jaccard index" in text
    text = nb.describe_backbone("bipartite_coarsening", n_nodes={0: 3})
    assert "cosine" in text and "Valejo et al., 2020" not in text
