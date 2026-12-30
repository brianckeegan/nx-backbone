Merging Nodes into Groups
=========================

A backbone keeps the nodes and drops edges. If your question is about groups of nodes, such as
departments, regions or communities, the opposite step fits better: merge every group into one node,
and add up the weights between the groups. This is called *coarsening*, and the small network is a
*coarse network*.

.. list-table::
   :header-rows: 1
   :widths: 26 37 37

   * -
     - Backbone
     - Coarse network
   * - Nodes
     - The same nodes
     - One node for each group
   * - Edges
     - Some of the edges, with their weights
     - All weight between groups, added up
   * - Good for
     - Which connections stand out?
     - How do groups relate to each other?

Groups that you already have
----------------------------

:func:`~nx_backbone.coarsen_graph` takes the groups in any form: the name of a node attribute, a
dictionary with the group of every node, or a list of communities. This example merges the
communities of *Les Misérables*, each named after its member with the largest strength:

.. code-block:: python

    import networkx as nx
    import nx_backbone as nb

    G = nx.les_miserables_graph()
    communities = nx.community.greedy_modularity_communities(G, weight="weight")
    names = {
        v: max(sorted(group), key=lambda u: G.degree(u, weight="weight"))
        for group in communities
        for v in group
    }
    H = nb.coarsen_graph(G, names)
    for name, d in H.nodes(data=True):
        print(f"{name:14}{d['n_members']:3} members, weight inside {d['internal_weight']}")

.. code-block:: none

    Myriel         10 members, weight inside 32
    Valjean        33 members, weight inside 296
    Fantine        11 members, weight inside 105
    Champmathieu    6 members, weight inside 28
    Enjolras       17 members, weight inside 252

.. code-block:: python

    for u, v, w in sorted(H.edges(data="weight"), key=lambda e: -e[2])[:3]:
        print(f"{u} - {v}: {w}")

.. code-block:: none

    Valjean - Enjolras: 56
    Valjean - Fantine: 24
    Valjean - Champmathieu: 15

.. page-figure:: coarsening/communities

Of the total weight of 820, 713 lies inside the five communities. The coarse network keeps that
weight on its nodes, so nothing is lost.

Three things to remember when you read a coarse network:

- **Large groups have more weight between them,** because they have more pairs of nodes. The edge
  attribute ``"density"`` is the share of possible pairs that have an edge, which you can compare
  between groups of different sizes.
- **Edges inside a group disappear from view.** Check ``"internal_weight"`` and
  ``"internal_density"`` before you treat a group as one unit.
- **The result can only be as good as the groups.** A coarse network of poorly chosen groups looks
  just as tidy as one of good groups.

A network of a given size
-------------------------

If you have no groups, but need a smaller network, to draw it or for a slow method,
:func:`~nx_backbone.matching_coarsening` merges neighbors, pair by pair, until the number of nodes
that you ask for is left:

.. code-block:: python

    small = nb.matching_coarsening(G, 20)
    print(small)
    for _, d in sorted(small.nodes(data=True), key=lambda x: -x[1]["n_members"])[:3]:
        print(", ".join(d["members"]))

.. code-block:: none

    Graph with 20 nodes and 40 edges
    Napoleon, Myriel, MlleBaptistine, MmeMagloire, CountessDeLo, Geborand, Champtercier, Cravatte, Count, OldMan
    Valjean, Labarre, MmeDeR, Cosette, Woman1, Woman2, Gillenormand, Marius, BaronessT, Toussaint
    MmeBurgon, Jondrette, Gavroche, Feuilly, Bahorel, Joly, Child1, Child2

The first group is Bishop Myriel with everyone who has an edge to him, except Valjean, the main
character, who is in the second.

Two things to remember:

- **These groups are a means to a size, not a finding.** Their size is limited: a
  group has at most four times the average number of members, unless the network leaves no other
  choice. ``max_members`` sets another limit. To find communities, use a function made for
  that, and merge them with :func:`~nx_backbone.coarsen_graph`.
- **The score decides which neighbors merge first.** The default starts with the largest weights.
  ``score="strength"`` divides each weight by the strengths of both nodes, so nodes with few edges
  find a partner early. Try it if a few nodes have most of the weight.
  ``score="algebraic_distance"`` looks at the wider neighborhood of both nodes, and draws random
  numbers, so set ``seed=``. The measures in *What got lost* below help to compare them.

If slow processes should stay the same
--------------------------------------

News spreads fast among people who all know each other, and slowly between parts of a network with few
edges between them. :func:`~nx_backbone.spectral_coarsening` also merges neighbors, but it chooses
them such that these slow differences change least. The measure for that is the error of the
smallest eigenvalues:

.. code-block:: python

    for method in (nb.matching_coarsening, nb.spectral_coarsening):
        coarse = method(G, 39)
        error = nb.coarsening_quality(G, coarse)["eigenvalue_error"]
        sizes = sorted((n for _, n in coarse.nodes(data="n_members")), reverse=True)
        print(f"{method.__name__}: error {error:.4f}, largest groups {sizes[:6]}")

.. code-block:: none

    matching_coarsening: error 0.0764, largest groups [4, 4, 4, 4, 4, 4]
    spectral_coarsening: error 0.0007, largest groups [12, 11, 7, 6, 4, 2]

Both results have 39 nodes instead of 77. The price for the lower error is less even groups: a few
large ones, and 31 single nodes.

- **Use it for calculations, not for a table of groups.** It suits diffusion, or spectral clustering
  on a network that is too large otherwise. For a drawing, the even groups of
  :func:`~nx_backbone.matching_coarsening` are often better.
- **Single nodes at the edge of the network stay alone on purpose.** A node with one weak edge takes
  long to adjust to the others, so it matters for the slow differences.

Nodes in the same position
--------------------------

You can also merge nodes because they have the same *position*, whether they know each other or not.
:func:`~nx_backbone.structural_equivalence` finds nodes with the same edges to the same other nodes.
Merging them loses nothing. *Les Misérables* has 77 characters, but only 52 classes if you ignore
the weights:

.. code-block:: python

    classes = nb.structural_equivalence(G, weight=None)
    small = nb.coarsen_graph(G, classes, weight=None)
    print(small.number_of_nodes(), nb.coarsening_quality(G, small, weight=None)["r_squared"])

.. code-block:: none

    52 1.0

Few classes are exactly equal in most networks. Pass ``n_groups=`` to put nodes with *similar* edges
together. Here are five such groups, next to the five communities from above. ``"r_squared"`` says how
well the groups predict who has an edge with whom:

.. code-block:: python

    positions = nb.structural_equivalence(G, n_groups=5, weight=None, seed=1)
    for label, groups in {"communities": communities, "positions": positions}.items():
        small = nb.coarsen_graph(G, groups, weight=None)
        q = nb.coarsening_quality(G, small, weight=None)
        print(f"{label}: R² {q['r_squared']:.2f}, {q['internal_weight']:.0%} of edges inside groups")

.. code-block:: none

    communities: R² 0.27, 83% of edges inside groups
    positions: R² 0.51, 68% of edges inside groups

One of the five positions is Valjean alone, because nobody else has edges to so many different
characters. The largest group holds 46 characters with few edges.

- **Equal weights are rare.** With the weights, *Les Misérables* has 63 classes. Pass ``weight=None`` if
  only the edges matter.
- **Tell the function about two kinds of nodes.** With ``within="bipartite"``, similar nodes of
  different kinds stay in different groups.

The same position among other people
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Structural equivalence compares edges to the *same* nodes. The managers of two stores have different
workers, so they are not equivalent. :func:`~nx_backbone.automorphic_equivalence` compares places in
the pattern instead. Two nodes are in one class if you can rearrange all nodes so that one takes the
place of the other and the network looks the same. An owner (A) has three managers (B, C and D), who
have two, one and two workers:

.. code-block:: python

    stores = nx.Graph(["AB", "AC", "AD", "BE", "BF", "CG", "DH", "DI"])
    for find in (nb.structural_equivalence, nb.automorphic_equivalence):
        small = nb.coarsen_graph(stores, find(stores, weight=None), weight=None)
        print(*("".join(members) for _, members in small.nodes(data="members")))

.. code-block:: none

    A B C D EF G HI
    A BD C EFHI G

With ``n_groups=``, you get nodes with *similar* places. In the karate club, the instructor (0) and the
officer (33) lead the two sides. They have 16 and 17 friends, but share only 4. They are in one group:

.. code-block:: python

    club = nx.karate_club_graph()
    positions = nb.automorphic_equivalence(club, n_groups=4, weight=None)
    small = nb.coarsen_graph(club, positions, weight=None)
    print([members for _, members in small.nodes(data="members")][:3])

.. code-block:: none

    [[0, 33], [1, 32], [2, 3, 8, 13, 23, 31]]

- **Read the block model as a pattern.** It says how many edges a leader has to each group, not to
  whom. Do not use it to predict single edges.
- **The numbers count.** A manager with one worker and a manager with ten are not equivalent.

The same role
~~~~~~~~~~~~~

If the number of neighbors should not matter, use :func:`~nx_backbone.regular_equivalence`. It puts all
managers into one class, with one worker or ten, as long as their workers have the same role too. It
needs directions. Here every edge goes from who gives an order to who gets it:

.. code-block:: python

    orders = nx.DiGraph(["AB", "AC", "AD", "BE", "BF", "CG", "DH", "DI"])
    small = nb.coarsen_graph(orders, nb.regular_equivalence(orders, weight=None), weight=None)
    print(*("".join(members) for _, members in small.nodes(data="members")))

.. code-block:: none

    A BCD EFGHI

In a food web, similar roles are places in the food chain. This example asks for six roles among the
living groups of Florida Bay:

.. code-block:: python

    bay = nb.load_dataset("florida_bay")
    web = bay.subgraph([v for v, kind in bay.nodes(data="kind") if kind == "living"])
    roles = nb.regular_equivalence(web, n_groups=6, weight=None)
    small = nb.coarsen_graph(web, roles, weight=None)
    for _, members in small.nodes(data="members"):
        print(f"{len(members):3}  {', '.join(members[:3])}")

.. code-block:: none

     14  2um Spherical Phytoplankt, Synedococcus, Oscillatoria
      1  Roots
     19  Water Flagellates, Water Cilitaes, Acartia Tonsa
     75  Sponges, Other Cnidaridae, Echinoderma
     12  Sharks, Grouper, Mackerel
      1  Green Turtle

The first group has the plants, algae and bacteria, which eat none of the others. The group of 19 has
most of the plankton, the group of 75 most consumers, and the group of 12 sharks, birds of prey and
crocodiles, but also manatees.

- **Undirected networks need a start.** Every node with an edge would be in one class, because each has
  an edge to a node of that class. Pass an attribute as ``within=``, or use
  :func:`~nx_backbone.automorphic_equivalence`.
- **Check the fit with** ``"regular_blocks"`` **in** :func:`~nx_backbone.coarsening_quality`. It is 1 if
  the groups follow the rule exactly.

Networks with two kinds of nodes
--------------------------------

In a network of people and events, a group should have only people or only events.
:func:`~nx_backbone.bipartite_coarsening` merges nodes of one kind that share neighbors, such as women
who went to the same events. You say how many nodes to keep of each kind. A kind that you leave out
stays as it is, here the 14 events:

.. code-block:: python

    women = nb.load_dataset("southern_women")
    H2 = nb.bipartite_coarsening(women, {0: 3})
    for group, d in H2.nodes(data=True):
        if d["bipartite"] == 0:
            events = {e: H2.edges[group, e]["weight"] for e in H2[group]}
            print(d["n_members"], "women:", ", ".join(d["members"][:3]))
            print("   ", events)

.. code-block:: none

    8 women: Evelyn Jefferson, Laura Mandeville, Theresa Anderson
        {'E1': 3, 'E2': 3, 'E3': 6, 'E4': 4, 'E5': 8, 'E6': 6, 'E8': 7, 'E9': 3, 'E7': 6}
    8 women: Pearl Oglethorpe, Verne Sanderson, Myra Liddel
        {'E6': 2, 'E8': 7, 'E9': 7, 'E7': 4, 'E12': 6, 'E10': 5, 'E13': 3, 'E14': 3, 'E11': 2}
    2 women: Olivia Carleton, Flora Price
        {'E9': 2, 'E11': 2}

The first group went to events 1 to 9, the second mostly to events 7 to 14, and event 8 brought both
together. The result is still a network of two kinds of nodes, so the methods for such networks work
on it. This one finds the events with the most visits from each group:

.. code-block:: python

    scored = nb.strongest_n_ties(H2, only=0)
    print(sorted(nb.boolean_filter(scored, "strongest_n_ties_keep").edges()))

.. code-block:: none

    [(0, 'E5'), (1, 'E8'), (1, 'E9'), (2, 'E11'), (2, 'E9')]

Three things to remember:

- **Do not trust small p-values on the result.** The groups were chosen because their edges go to the
  same nodes. A test on the same edges finds more than chance would explain, also in random networks.
- **Try more than one number.** With two groups instead of three, the two large groups become one,
  and the two women of the third stay apart, because they went to other events than most.
- **Do you want to know how many groups there are?** ``method="label_propagation"`` finds the number
  itself if you pass ``{0: None}``. This works only if the groups are clear. Here, with ``seed=1``,
  all 18 women end up in one group.

What got lost
-------------

:func:`~nx_backbone.coarsening_quality` compares a network with its coarse version. The numbers mean
most in a comparison, such as these communities against random groups of the same sizes:

.. code-block:: python

    import random

    nodes = random.Random(1).sample(list(G), len(G))
    mixed = [[nodes.pop() for _ in group] for group in communities]
    for label, groups in {"communities": communities, "random groups": mixed}.items():
        q = nb.coarsening_quality(G, nb.coarsen_graph(G, groups))
        inside, error = q["internal_weight"], q["eigenvalue_error"]
        print(f"{label}: {inside:.2f} inside, eigenvalue error {error:.2f}")

.. code-block:: none

    communities: 0.87 inside, eigenvalue error 2.85
    random groups: 0.23 inside, eigenvalue error 24.77

Which measure to read depends on what your groups are:

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - Your groups
     - Read
   * - Communities or regions: nodes with many edges to each other
     - ``"internal_weight"`` (high) and ``"eigenvalue_error"`` (low). The second says how well slow
       processes, such as diffusion from one community to another, survive.
   * - Roles or positions: nodes with similar edges to others
     - ``"r_squared"`` (high) and ``"regular_blocks"`` (high). The first says how well the coarse
       network predicts each single weight.

Always compare groupings with the same number of groups. More groups lose less, whatever they are.

Nodes with similar edges
------------------------

Which species eat and are eaten by the same others? Which firms buy from the same suppliers? Nodes
in such a role need no edges to each other, so methods for communities do not find them.
:func:`~nx_backbone.reconstruction_coarsening` merges nodes with similar edges, step by step, until
the number of nodes that you ask for is left. This example uses the 122 living groups of a food web,
in which an edge leads from the food to its consumer. ``weight=None`` counts every edge as 1.
With the weights, a few very heavy edges would decide which groups form:

.. code-block:: python

    F = nb.load_dataset("florida_bay")
    living = F.subgraph([v for v, kind in F.nodes(data="kind") if kind == "living"])
    roles = nb.reconstruction_coarsening(living, 4, weight=None)
    for role, d in roles.nodes(data=True):
        print(role, d["n_members"], ", ".join(d["members"][:4]))
    for u, v, density in roles.edges(data="density"):
        if density > 0.3:
            print(f"{u} -> {v}: {density:.0%} of the possible edges")

.. code-block:: none

    0 47 2um Spherical Phytoplankt, Synedococcus, Oscillatoria, Small Diatoms (<20um)
    1 22 Acartia Tonsa, Oithona nana, Paracalanus, Other Copepoda
    2 31 Sharks, Rays, Tarpon, Bonefish
    3 22 Sardines, Anchovy, Bay Anchovy, Other Killifish
    1 -> 3: 68% of the possible edges
    1 -> 2: 36% of the possible edges
    3 -> 2: 54% of the possible edges

Role 1 has invertebrates, role 3 small fish, and role 2 larger fish, birds and other predators. Edges
inside a role are rare, 5% to 7% of the possible ones. Role 0 has the plants, but also all animals
whose edges fit none of the other roles.

The roles explain more of the edges than the same number of communities do:

.. code-block:: python

    found = nx.community.greedy_modularity_communities(living)
    merged = nb.coarsen_graph(living, found, weight=None)
    for label, coarse in {"roles": roles, "communities": merged}.items():
        q = nb.coarsening_quality(living, coarse, weight=None)
        print(f"{len(coarse)} {label}: R squared {q['r_squared']:.2f}")

.. code-block:: none

    4 roles: R squared 0.24
    4 communities: R squared 0.04

Two things to remember:

- **Similar means edges to the same nodes.** The managers of two separate teams have the same
  position, but not the same neighbors, so they do not count as similar.
- **Try more than one size.** The function returns as many groups as you ask for, also if the network
  has no roles. A low ``"r_squared"`` is the sign of that.

Back to the original nodes
--------------------------

If you calculate something on the coarse network, :func:`~nx_backbone.uncoarsen` gives every original
node the value of its group:

.. code-block:: python

    sizes = nb.uncoarsen(H, "n_members")
    print(sizes["Gavroche"])

.. code-block:: none

    17

Chosen nodes, without the others
--------------------------------

Sometimes only a few nodes matter, such as the main characters or the largest airports. If you drop
all other nodes, you also lose the paths through them. :func:`~nx_backbone.kron_reduction` keeps the
nodes that you choose and turns those paths into edges. It reads weights as conductances in an
electrical network, and the resistance between the chosen nodes stays the same.

This example keeps the eight characters with the largest strength:

.. code-block:: python

    strength = dict(G.degree(weight="weight"))
    main = sorted(G, key=strength.get, reverse=True)[:8]
    K = nb.kron_reduction(G, main)
    print(G.subgraph(main).number_of_edges(), "edges between them,", K.number_of_edges(), "now")
    for u, v in [("Valjean", "Thenardier"), ("Valjean", "Marius"), ("Thenardier", "Enjolras")]:
        d = K.edges[u, v]
        print(f"{u} - {v}: {d['direct_weight']:.0f} directly, {d['weight']:.1f} in total")

.. code-block:: none

    18 edges between them, 28 now
    Valjean - Thenardier: 12 directly, 23.7 in total
    Valjean - Marius: 19 directly, 23.0 in total
    Thenardier - Enjolras: 0 directly, 2.6 in total

Valjean and Thénardier have a lighter edge than Valjean and Marius, but a heavier one once the paths
through minor characters count. Thénardier and Enjolras never appear together, and still get an
edge.

Two things to remember:

- **Nearly every pair gets an edge,** and many of these edges are weak. Continue with a backbone
  method. Here, the disparity filter keeps 6 of the 28 edges:

  .. code-block:: python

      scored = nb.disparity_filter(K)
      backbone = nb.threshold_filter(scored, "disparity_pvalue", 0.1)
      print(backbone.number_of_edges())

  .. code-block:: none

      6

- **The new weights are not counts.** Use methods for any kind of weight, such as the disparity
  filter, and not tests for counts. The measures of :func:`~nx_backbone.coarsening_quality` do not
  apply either, because no nodes were merged.
