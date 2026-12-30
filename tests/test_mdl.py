"""Tests for ``mdl_backbone`` (Kirkley, 2025).

The oracle is an exhaustive search over all subsets of edges.  It evaluates
the objectives of the paper as exact integers, the inverse probabilities whose
logarithms are the description lengths, so it shares neither the search nor
the numerics of the implementation.
"""

import itertools
import math
import random

import networkx as nx
import pytest

import nx_backbone as nb
from nx_backbone.statistical import _log_binomial

MODELS = ("canonical", "microcanonical")
SCOPES = ("local", "global")


def inverse_probability(kept, dropped, model):
    """``2 ** L`` for one split: Eq. (A1) or Eq. (13), over the integers."""
    Eb, Wb = len(kept), sum(kept)
    E, W = Eb + len(dropped), Wb + sum(dropped)
    C = math.comb
    if model == "canonical":
        # (E+1) C(E, Eb) over the integrals of theta^E' (1-theta)^(W'-E'),
        # which are 1 / ((W'+1) C(W', E')).
        return (
            (E + 1) * C(E, Eb) * (Wb + 1) * C(Wb, Eb) * (W - Wb + 1) * C(W - Wb, E - Eb)
        )
    kept_weights = C(Wb - 1, Eb - 1) if kept else 1
    dropped_weights = C(W - Wb - 1, E - Eb - 1) if dropped else 1
    return (E + 1) * (W - E + 1) * C(E, Eb) * kept_weights * dropped_weights


def splits(items):
    """Every split of *items* into (kept, dropped)."""
    items = list(items)
    for mask in itertools.product((True, False), repeat=len(items)):
        yield (
            [x for x, m in zip(items, mask, strict=True) if m],
            [x for x, m in zip(items, mask, strict=True) if not m],
        )


def neighborhoods(G):
    """{node: [(edge key, weight)]}: out-edges, or every edge of the node."""
    key = (lambda u, v: (u, v)) if G.is_directed() else (lambda u, v: frozenset((u, v)))
    return {
        u: [(key(u, v), d["weight"]) for v, d in G[u].items()] for u in G if len(G[u])
    }


def exhaustive(items, model, allowed=lambda kept, everything: True):
    """Smallest ``2 ** L`` over the allowed splits, and the kept keys.

    *items* is a list of (key, weight).  A split and its mirror image have the
    same length; the backbone is then the part with the larger mean weight, or
    the empty part.
    """
    best, argmin = None, []
    for kept, dropped in splits(items):
        weights = [w for _, w in kept]
        if not allowed(weights, [w for _, w in items]):
            continue
        x = inverse_probability(weights, [w for _, w in dropped], model)
        if best is None or x < best:
            best, argmin = x, []
        if x == best:
            mean = sum(weights) / len(weights) if weights else math.inf
            argmin.append((mean, {k for k, _ in kept}))
    return best, max(argmin, key=lambda t: t[0])[1]


def kept_edges(H):
    key = (lambda u, v: (u, v)) if H.is_directed() else (lambda u, v: frozenset((u, v)))
    return {key(u, v) for u, v, keep in H.edges(data="mdl_keep") if keep}


def random_graph(rng, directed, distinct, n=5, m=8, loop=False):
    pairs = [(u, v) for u in range(n) for v in range(n) if u != v]
    if not directed:
        pairs = [(u, v) for u, v in pairs if u < v]
    G = nx.DiGraph() if directed else nx.Graph()
    G.add_nodes_from(range(n))
    top = rng.choice([12, 60, 2000])
    if distinct:
        weights = rng.sample(range(1, top), m)
    else:
        weights = [max(1, round(rng.lognormvariate(1.5, 1.3))) for _ in range(m)]
    for (u, v), w in zip(rng.sample(pairs, m), weights, strict=True):
        G.add_edge(u, v, weight=w)
    if loop:
        G.add_edge(0, 0, weight=top + 1)
    return G


def strengths_cost(G):
    """Bits of P(s) in Eq. (14); both directions of an undirected edge count."""
    weights = [w for items in neighborhoods(G).values() for _, w in items]
    N, W, E = sum(d > 0 for _, d in G.degree()), sum(weights), len(weights)
    return math.log2(math.comb(N + W - E - 1, W - E))


@pytest.mark.parametrize("model", MODELS)
def test_local_is_the_exhaustive_minimum(model):
    # Distinct weights: the search equals the best of all 2^k splits of every
    # neighborhood, in value and in the edges it keeps.
    rng = random.Random(1)
    for trial in range(60):
        directed = bool(trial % 2)
        G = random_graph(rng, directed, distinct=True, loop=trial % 5 == 0)
        H = nb.mdl_backbone(G, model=model, at_most_half=False)
        G.remove_edges_from(list(nx.selfloop_edges(G)))  # they are ignored
        best = [exhaustive(items, model) for items in neighborhoods(G).values()]
        assert kept_edges(H) == set().union(*(keys for _, keys in best))
        bits = sum(math.log2(x) for x, _ in best)
        if model == "microcanonical":
            bits += strengths_cost(G)
        assert H.graph["mdl_description_length"] == pytest.approx(bits, rel=1e-12)


@pytest.mark.parametrize("model", MODELS)
def test_global_is_the_exhaustive_minimum(model):
    rng = random.Random(2)
    for trial in range(40):
        directed = bool(trial % 2)
        G = random_graph(rng, directed, distinct=True, loop=trial % 5 == 0)
        H = nb.mdl_backbone(G, scope="global", model=model, at_most_half=False)
        # An undirected edge enters twice, a directed edge once, a self-loop never.
        edges = [
            ((u, v) if directed else frozenset((u, v)), [w] * (2 - directed))
            for u, v, w in G.edges(data="weight")
            if u != v
        ]
        lengths = [
            (
                inverse_probability(
                    [w for _, ws in kept for w in ws],
                    [w for _, ws in dropped for w in ws],
                    model,
                ),
                -sum(w for _, ws in kept for w in ws) / max(len(kept), 1)
                if kept
                else -math.inf,
                {k for k, _ in kept},
            )
            for kept, dropped in splits(edges)
        ]
        x, _, keys = min(lengths, key=lambda t: t[:2])
        assert kept_edges(H) == keys
        assert H.graph["mdl_description_length"] == pytest.approx(math.log2(x))


def test_ties():
    # Tied edges stay together: the search equals the best of the sets of
    # heaviest edges that do not split a group of ties.  For the canonical code
    # that is still optimal over all subsets; for the microcanonical code a
    # split group is sometimes shorter, by up to 3 bits.
    rng = random.Random(3)
    worse = 0
    for _ in range(250):
        weights = [max(1, round(rng.lognormvariate(1.0, 1.0))) for _ in range(8)]
        weights.sort(reverse=True)
        G = nx.DiGraph()
        G.add_weighted_edges_from(("u", i, w) for i, w in enumerate(weights))
        items = list(enumerate(weights))
        cuts = [0, *(e for e in range(1, 8) if weights[e - 1] != weights[e])]
        for model in MODELS:
            H = nb.mdl_backbone(G, model=model, at_most_half=False)
            e = min(
                cuts,
                key=lambda e: inverse_probability(weights[:e], weights[e:], model),
            )
            assert kept_edges(H) == {("u", i) for i in range(e)}
            mine = inverse_probability(weights[:e], weights[e:], model)
            best = exhaustive(items, model)[0]
            if model == "canonical":
                assert mine == best
            else:
                worse += mine > best
                assert mine < 8 * best
    assert worse  # the documented difference exists


def heavy_half(kept, everything):
    """At most half the edges, of at least the mean weight of all of them."""
    return 2 * len(kept) <= len(everything) and (
        sum(kept) * len(everything) >= sum(everything) * len(kept)
    )


def test_at_most_half():
    # Algorithm 1: the best of the sets of the heaviest edges, up to E // 2.
    rng = random.Random(4)
    differs = 0
    for _ in range(200):
        k = rng.randint(1, 9)
        weights = sorted(rng.sample(range(1, rng.choice([15, 60, 1000])), k))[::-1]
        G = nx.DiGraph()
        G.add_weighted_edges_from(("u", i, w) for i, w in enumerate(weights))
        for model in MODELS:
            H = nb.mdl_backbone(G, model=model)
            size = min(
                range(k // 2 + 1),
                key=lambda e: inverse_probability(weights[:e], weights[e:], model),
            )
            assert kept_edges(H) == {("u", i) for i in range(size)}

            # No subset of at most half the edges, at least as heavy on average
            # as all of them, is described more briefly.
            best, _ = exhaustive(list(enumerate(weights)), model, heavy_half)
            assert inverse_probability(weights[:size], weights[size:], model) == best
            free = nb.mdl_backbone(G, model=model, at_most_half=False)
            differs += kept_edges(free) != kept_edges(H)
    assert differs


def test_at_most_half_example():
    # The example of the Notes: five links of weight 10 and four of weight 1.
    G = nx.star_graph(9)
    nx.set_edge_attributes(
        G, {(0, i): 10 if i <= 5 else 1 for i in range(1, 10)}, "weight"
    )
    assert not kept_edges(nb.mdl_backbone(G))
    H = nb.mdl_backbone(G, at_most_half=False)
    assert kept_edges(H) == {frozenset((0, i)) for i in range(1, 6)}


def test_compression_ratio():
    # Eq. (20): both ratios divide by the longer empty description.
    rng = random.Random(5)
    for trial in range(20):
        G = random_graph(rng, bool(trial % 2), distinct=False)
        hoods = [[w for _, w in items] for items in neighborhoods(G).values()]
        for model in MODELS:
            empty_local = sum(
                math.log2(inverse_probability([], h, model)) for h in hoods
            )
            if model == "microcanonical":
                empty_local += strengths_cost(G)
            empty_global = math.log2(
                inverse_probability([], list(itertools.chain(*hoods)), model)
            )
            for scope in SCOPES:
                H = nb.mdl_backbone(G, scope=scope, model=model)
                expected = H.graph["mdl_description_length"] / max(
                    empty_local, empty_global
                )
                assert H.graph["mdl_compression_ratio"] == pytest.approx(expected)
                assert 0 < H.graph["mdl_compression_ratio"] <= 1


def test_edge_cases():
    for model, scope in itertools.product(MODELS, SCOPES):
        kw = {"model": model, "scope": scope}
        for G in (nx.Graph(), nx.empty_graph(3, create_using=nx.DiGraph)):
            H = nb.mdl_backbone(G, **kw)
            assert H.graph["mdl_description_length"] == 0
            assert H.graph["mdl_compression_ratio"] == 1
        # W == E, equal weights, and nodes of degree 1: nothing to keep.
        for w in (1, 7, 10**6):
            for G in (nx.path_graph(2), nx.complete_graph(5), nx.path_graph(6)):
                nx.set_edge_attributes(G, w, "weight")
                assert not kept_edges(nb.mdl_backbone(G, **kw, at_most_half=False))
        # A lone self-loop.
        G = nx.Graph()
        G.add_edge(0, 0, weight=4)
        assert not kept_edges(nb.mdl_backbone(G, **kw))
        # Isolated nodes change nothing.
        G = nx.les_miserables_graph()
        base = nb.mdl_backbone(G, **kw)
        G.add_nodes_from(range(50))
        H = nb.mdl_backbone(G, **kw)
        assert kept_edges(H) == kept_edges(base)
        assert H.graph == base.graph


def test_endpoints_and_directions():
    # The hub keeps its heavy link, which is the leaf's only one: OR rule.
    G = nx.Graph()
    G.add_weighted_edges_from([("h", "a", 500), *(("h", i, 1) for i in range(8))])
    assert kept_edges(nb.mdl_backbone(G)) == {frozenset(("h", "a"))}
    # Directed: only the source decides.
    D = nx.DiGraph((u, v, d) for u, v, d in G.edges(data=True))
    assert kept_edges(nb.mdl_backbone(D)) == {("h", "a")}
    assert not kept_edges(nb.mdl_backbone(D.reverse()))


def test_planted_backbone_is_recovered():
    # 60 nodes, each with weights of mean 3; a cycle of weights of mean 3000.
    rng = random.Random(6)
    G = nx.gnp_random_graph(60, 0.4, seed=6)
    planted = {frozenset((i, (i + 1) % 60)) for i in range(60)}
    G.add_edges_from(planted)
    for u, v, d in G.edges(data=True):
        mean = 3000 if frozenset((u, v)) in planted else 3
        d["weight"] = 1 + int(rng.expovariate(1 / mean))
    for scope in SCOPES:
        kept = kept_edges(nb.mdl_backbone(G, scope=scope))
        assert len(kept & planted) >= 57
        assert len(kept - planted) <= 3


def test_homogeneous_weights():
    # The claim behind the default model: with one geometric distribution the
    # canonical code rarely finds a backbone, the microcanonical almost always.
    rng = random.Random(7)
    D = nx.DiGraph()
    for u in range(300):
        for i in range(10):
            w = 1 + int(math.log(1 - rng.random()) / math.log(0.99))
            D.add_edge(("s", u), i, weight=w)
    nonempty = {
        model: len({u for u, _ in kept_edges(nb.mdl_backbone(D, model=model))}) / 300
        for model in MODELS
    }
    assert nonempty["canonical"] < 0.05
    assert nonempty["microcanonical"] > 0.95


def test_low_degree_thresholds():
    # The weights quoted in the Notes: when the third link is first kept.
    for other, first in ((1, 5), (10, 228), (100, 8082)):
        for w, expected in ((first - 1, False), (first, True)):
            D = nx.DiGraph()
            D.add_weighted_edges_from([(0, 1, w), (0, 2, other), (0, 3, other)])
            assert nb.mdl_backbone(D)[0][1]["mdl_keep"] is expected
    # Two links, microcanonical: the heavier one, once the total exceeds 3.
    for a, b in itertools.combinations(range(1, 15), 2):
        D = nx.DiGraph()
        D.add_weighted_edges_from([(0, 1, a), (0, 2, b)])
        H = nb.mdl_backbone(D, model="microcanonical")
        assert kept_edges(H) == ({(0, 2)} if a + b > 3 else set())


def test_unit_and_rounding():
    G = nx.les_miserables_graph()
    base = nb.mdl_backbone(G)
    scaled = nb.transform_weights(G, lambda w: 0.25 * w)
    H = nb.mdl_backbone(scaled, unit=0.25)
    assert kept_edges(H) == kept_edges(base)
    assert H.graph["mdl_description_length"] == base.graph["mdl_description_length"]
    G = nx.star_graph(3)
    nx.set_edge_attributes(G, {(0, 1): 0.2, (0, 2): 2.4, (0, 3): 90}, "weight")
    with pytest.warns(UserWarning, match="mdl_backbone: 2 of 3 weights"):
        H = nb.mdl_backbone(G)
    nx.set_edge_attributes(G, {(0, 1): 1, (0, 2): 2, (0, 3): 90}, "weight")
    assert H.graph == nb.mdl_backbone(G).graph


def test_arguments():
    G = nx.les_miserables_graph()
    for kw, match in (
        ({"scope": "node"}, "scope"),
        ({"model": "poisson"}, "model"),
        ({"unit": 0}, "unit"),
    ):
        with pytest.raises(ValueError, match=match):
            nb.mdl_backbone(G, **kw)


def test_log_binomial():
    for n in (3, 999, 1000, 1500, 2300, 10**6, 10**15, 10**20):
        for k in {0, 1, 2, min(n, 300), n}:
            exact = math.log(math.comb(n, min(k, n - k)))
            assert _log_binomial(n, k) == pytest.approx(exact, rel=1e-11, abs=1e-11)


def test_describe():
    assert "each node's edges" in nb.describe_backbone("mdl_backbone")
    text = nb.describe_backbone("mdl_backbone", scope="global", unit=2)
    assert "global minimum description length" in text
    assert "splits the edges into" in text and "before scoring" in text
    text = nb.describe_backbone("mdl_backbone", model="microcanonical")
    assert "given the total weight of each" in text
