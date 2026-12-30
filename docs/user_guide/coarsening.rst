Merging Nodes into Groups
=========================

A backbone keeps the nodes and drops edges. If your question is about groups of nodes, such as
departments, regions or communities, or if you need a smaller network, the opposite step fits better:
merge nodes into one, and add up their weights. This is called *coarsening*, and the smaller network
is a *coarse network*.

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
     - Finding the connections that stand out
     - Seeing how groups relate to each other, and slow methods

Fewer nodes hide more. The examples on this page keep at least half of the nodes, so that you can still
recognize the network. :ref:`choosing-merge` has a flow chart that leads to a method, and the tutorial
:doc:`/auto_examples/coarsening/plot_airports_to_cities` shows a whole analysis, and
:doc:`/auto_examples/coarsening/plot_merge_and_backbone` explains how to combine merging with a backbone.

Groups that you already have
----------------------------

:func:`~nx_backbone.coarsen_graph` takes the groups in any form: the name of a node attribute, a
dictionary with the group of every node, or a list of communities. This example merges 39 communities
of *Les Misérables*, which has 77 characters. ``cutoff`` and ``best_n`` tell NetworkX to stop at that
number. Each group gets the name of its member with the largest strength:

.. code-block:: python

    import networkx as nx
    import nx_backbone as nb

    G = nx.les_miserables_graph()
    communities = nx.community.greedy_modularity_communities(G, "weight", cutoff=39, best_n=39)
    names = {
        v: max(sorted(group), key=lambda u: G.degree(u, weight="weight"))
        for group in communities
        for v in group
    }
    H = nb.coarsen_graph(G, names)
    print(H)
    for name, d in sorted(H.nodes(data=True), key=lambda x: -x[1]["n_members"])[:6]:
        print(f"{name:14}{d['n_members']:3} members, weight inside {d['internal_weight']}")

.. code-block:: none

    Graph with 39 nodes and 51 edges
    Enjolras       12 members, weight inside 239
    Valjean        11 members, weight inside 189
    Fantine         8 members, weight inside 98
    Babet           6 members, weight inside 33
    Myriel          3 members, weight inside 24
    Champmathieu    3 members, weight inside 7

.. code-block:: python

    for u, v, w in sorted(H.edges(data="weight"), key=lambda e: -e[2])[:3]:
        print(f"{u} - {v}: {w}")

.. code-block:: none

    Valjean - Enjolras: 49
    Valjean - Babet: 41
    Valjean - Fantine: 19

.. page-figure:: coarsening/communities

The first groups are the students around Enjolras, Valjean with his family and the Thénardiers, Fantine
and her friends, and a gang of criminals. Of the total weight of 820, 593 lies inside the groups. The coarse
network keeps that weight on its nodes, so nothing is lost.

Three things to remember when you read a coarse network:

- **Large groups have more weight between them,** because they have more pairs of nodes. The edge
  attribute ``"density"`` is the share of possible pairs that have an edge, which you can compare
  between groups of different sizes.
- **Edges inside a group disappear from view.** Check ``"internal_weight"`` and
  ``"internal_density"`` before you treat a group as one unit.
- **The result can only be as good as the groups.** A coarse network of poorly chosen groups looks
  just as tidy as one of good groups.

Back to the original nodes
--------------------------

If you calculate something on the coarse network, :func:`~nx_backbone.uncoarsen` gives every original
node the value of its group:

.. code-block:: python

    sizes = nb.uncoarsen(H, "n_members")
    print(sizes["Gavroche"])

.. code-block:: none

    12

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

    communities: 0.72 inside, eigenvalue error 0.02
    random groups: 0.07 inside, eigenvalue error 0.79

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

Few groupings are good in both rows, see *Which method keeps what* below. Always compare groupings with
the same number of groups. More groups lose less, whatever they are.

.. _coarsening-recipes:

Communities from other packages
-------------------------------

*Communities* are groups of nodes with many or heavy edges inside. nx-backbone does not find them,
because NetworkX and other packages already do. :func:`~nx_backbone.coarsen_graph` takes what they
return.

.. list-table::
   :header-rows: 1
   :widths: 26 46 28

   * - Method
     - Good for
     - Where to find it
   * - Louvain [1]_
     - Fast, uses weights, and takes large networks. A first choice.
     - NetworkX
   * - Leiden [2]_
     - Like Louvain, but every group is connected inside. Also good for many small groups.
     - NetworkX 3.7, ``igraph``, ``leidenalg``
   * - Greedy modularity [3]_
     - No random part, so no seed. Slower.
     - NetworkX
   * - Label propagation [4]_
     - Very large networks. You cannot set the number of groups, and one can take over most nodes.
     - NetworkX
   * - Girvan–Newman [5]_
     - Small networks, and seeing how groups split step by step. Very slow.
     - NetworkX
   * - Infomap [6]_
     - Directed networks in which something moves: citations, clicks, trade.
     - ``infomap``
   * - Stochastic block model [7]_
     - Groups with *any* pattern of edges, so also roles. It can answer that there are no groups.
     - ``graph-tool``

Most of these methods find a few large groups, 5 to 10 in *Les Misérables*. That is right if the groups
are your result. If you want to keep more of the network, ask for more groups. How depends on the method.

With NetworkX
~~~~~~~~~~~~~

Greedy modularity and Girvan–Newman work step by step, so you can stop at a number of groups. Louvain has
a ``resolution``: values above 1 give more groups. Set ``seed=`` where there is one.

.. code-block:: python

    find = nx.community
    found = {
        "Greedy modularity": communities,
        "Girvan-Newman": next(c for c in find.girvan_newman(G) if len(c) == 39),
        "Louvain": find.louvain_communities(G, resolution=12, seed=1),
    }
    for label, groups in found.items():
        coarse = nb.coarsen_graph(G, groups)
        q = nb.coarsening_quality(G, coarse)
        inside, error = q["internal_weight"], q["eigenvalue_error"]
        print(f"{label}: {len(coarse)} groups, {inside:.0%} inside, eigenvalue error {error:.2f}")

.. code-block:: none

    Greedy modularity: 39 groups, 72% inside, eigenvalue error 0.02
    Girvan-Newman: 39 groups, 60% inside, eigenvalue error 0.08
    Louvain: 41 groups, 15% inside, eigenvalue error 0.54

Greedy modularity keeps most of the weight inside its groups here. A high resolution does badly, because it
also splits the groups with the heaviest edges. For fine groups, use one of the first two or Leiden, and for
the default number of groups any of them.

NetworkX 3.7 and later have Leiden. By default it does not use modularity, but the *constant Potts model*: a
group stays together if the average weight over all pairs of its members is at least ``resolution``. So this is a good
choice for many small groups. With 2, it finds 46 in this network:

.. code-block:: python

    fine = nx.community.leiden_communities(G, resolution=2, seed=1)
    by_potts = nb.coarsen_graph(G, fine)

For few large groups, as from Louvain, pass ``metric="modularity"``.

With other packages
~~~~~~~~~~~~~~~~~~~

These need their own package. We ran them in December 2026 with igraph 1.0, leidenalg 0.12, infomap 2.16
and graph-tool 4.8. Look at what comes back: some packages number the nodes, and you have to translate
the numbers into your names.

**Leiden with igraph**, which also works with older versions of NetworkX (``pip install igraph``):

.. code-block:: python

    import random
    import igraph

    random.seed(1)
    ig = igraph.Graph.from_networkx(G)
    result = ig.community_leiden("CPM", weights="weight", resolution=2, n_iterations=-1)
    leiden = dict(zip(ig.vs["_nx_name"], result.membership))
    by_leiden = nb.coarsen_graph(G, leiden)

This gives 46 groups too. Pass ``"modularity"`` instead of ``"CPM"``, without ``resolution``, for few large
groups. ``leidenalg`` has the same method as ``leidenalg.find_partition``.

**Infomap** follows the directions of the edges if the graph is directed (``pip install infomap``):

.. code-block:: python

    import infomap

    by_flow = nb.coarsen_graph(G, infomap.find_communities(G, seed=1))

It finds the number of groups itself, 10 in this network.

**A stochastic block model with graph-tool**, which you install with conda:
``conda install -c conda-forge graph-tool``. Without ``size``, it finds the number of groups
itself, 6 in this network. The weights are ignored here:

.. code-block:: python

    import graph_tool.all as gt

    gt.seed_rng(1)
    graph = gt.Graph(list(G.edges), hashed=True, directed=G.is_directed())
    size = {"B_min": 39, "B_max": 39}
    block = gt.minimize_blockmodel_dl(graph, multilevel_mcmc_args=size).get_blocks()
    block_of = {graph.vp.ids[node]: block[node] for node in graph.vertices()}
    by_block = nb.coarsen_graph(G, block_of, weight=None)

Its groups can be roles, so read ``"r_squared"`` and not ``"internal_weight"``. Nodes without edges are
missing in ``block_of``, because the graph is made from the edges; :func:`~nx_backbone.coarsen_graph`
then raises an error that names one of them.

Two kinds of nodes
~~~~~~~~~~~~~~~~~~

In a network of people and events, a community has both. Split each one by kind, so that every node of
the coarse network has one kind too:

.. code-block:: python

    women = nb.load_dataset("southern_women")
    kind = dict(women.nodes(data="bipartite"))
    mixed = nx.community.greedy_modularity_communities(women, cutoff=12, best_n=12)
    groups = {v: (i, kind[v]) for i, group in enumerate(mixed) for v in group}
    split = nb.coarsen_graph(women, groups)
    print(len(mixed), "communities,", len(split), "groups of", len(women), "nodes")

.. code-block:: none

    12 communities, 21 groups of 32 nodes

This measure of modularity does not know that women have no edges to women.
:func:`~nx_backbone.bipartite_coarsening` below is made for such networks.

A network of a given size
-------------------------

If you have no groups, but need a smaller network, to draw it or for a slow method,
:func:`~nx_backbone.matching_coarsening` merges neighbors, pair by pair, until the number of nodes
that you ask for is left.

.. method-steps:: neighbors_merge

This example reduces *Les Misérables* to 39 characters:

.. code-block:: python

    small = nb.matching_coarsening(G, 39)
    print(small)
    for _, d in sorted(small.nodes(data=True), key=lambda x: -x[1]["n_members"])[:4]:
        print(", ".join(d["members"]))

.. code-block:: none

    Graph with 39 nodes and 68 edges
    Valjean, Cosette, Gillenormand, Marius
    Listolier, Tholomyes, Fameuil, Blacheville
    Fantine, Javert, Perpetue, Simplice
    MmeThenardier, Thenardier, Gueulemer, Babet

The first group has Valjean, the main character, with his foster daughter, her later husband and the
husband's grandfather. No group has more than four members, while the largest community above has 12.

Two things to remember:

- **These groups are a means to a size, not a finding.** Their size is limited: a
  group has at most four times the average number of members, unless the network leaves no other
  choice. ``max_members`` sets another limit. To find communities, use a function made for
  that, and merge them with :func:`~nx_backbone.coarsen_graph`.
- **The score decides which neighbors merge first.** The default starts with the largest weights.
  ``score="strength"`` divides each weight by the strengths of both nodes, so nodes with few edges
  find a partner early. Try it if a few nodes have most of the weight.
  ``score="algebraic_distance"`` looks at the wider neighborhood of both nodes, and draws random
  numbers, so set ``seed=``.

Slow processes should stay the same
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

News spreads fast among people who all know each other, and slowly between parts of a network with few
edges between them. :func:`~nx_backbone.spectral_coarsening` also merges neighbors, but it chooses
them such that these slow differences change least. The error of the smallest eigenvalues measures
that:

.. code-block:: python

    for method in (nb.matching_coarsening, nb.spectral_coarsening):
        coarse = method(G, 39)
        error = nb.coarsening_quality(G, coarse)["eigenvalue_error"]
        counts = sorted((n for _, n in coarse.nodes(data="n_members")), reverse=True)
        print(f"{method.__name__}: error {error:.4f}, largest groups {counts[:6]}")

.. code-block:: none

    matching_coarsening: error 0.0764, largest groups [4, 4, 4, 4, 4, 4]
    spectral_coarsening: error 0.0007, largest groups [12, 11, 7, 6, 4, 2]

The price for the lower error is less even groups: a few large ones, and 31 single nodes.

- **Use it for calculations, not for a table of groups.** It suits diffusion, or spectral clustering
  on a network that is too large otherwise. For a drawing, the even groups of
  :func:`~nx_backbone.matching_coarsening` are often better.
- **Single nodes at the edge of the network stay alone on purpose.** A node with one weak edge takes
  long to adjust to the others, so it matters for the slow differences.

Nodes with similar edges
------------------------

Species that eat, and are eaten by, the same others have a similar role in a food web. So do firms that
buy from the same suppliers. Such nodes need no edges to each other, so methods for communities do not
find them. :func:`~nx_backbone.reconstruction_coarsening` merges nodes with similar edges, step by
step, until the number of nodes that you ask for is left. This example uses the 122 living groups of
a food web, in which an edge leads from the food to its consumer. ``weight=None`` counts every edge as 1.
With the weights, a few very heavy edges would decide which groups form:

.. code-block:: python

    bay = nb.load_dataset("florida_bay")
    web = bay.subgraph([v for v, kind in bay.nodes(data="kind") if kind == "living"])
    similar = nb.reconstruction_coarsening(web, 61, weight=None)
    for _, d in sorted(similar.nodes(data=True), key=lambda x: -x[1]["n_members"])[:3]:
        print(d["n_members"], ", ".join(d["members"][:4]))

.. code-block:: none

    6 2um Spherical Phytoplankt, Small Diatoms (<20um), Big Diatoms (>20um), Dinoflagellates
    6 Small Herons & Egrets, Ibis, Roseate Spoonbill, Gruiformes
    5 Acartia Tonsa, Oithona nana, Paracalanus, Other Copepoda

These are phytoplankton, wading birds and shorebirds, and small crustaceans. The groups explain far more of the edges than the same number of communities do:

.. code-block:: python

    found = nx.community.greedy_modularity_communities(web, cutoff=61, best_n=61)
    merged = nb.coarsen_graph(web, found, weight=None)
    for label, coarse in {"similar edges": similar, "communities": merged}.items():
        q = nb.coarsening_quality(web, coarse, weight=None)
        print(f"{len(coarse)} groups, {label}: R squared {q['r_squared']:.2f}")

.. code-block:: none

    61 groups, similar edges: R squared 0.83
    61 groups, communities: R squared 0.38

Two things to remember:

- **Similar means edges to the same nodes.** The managers of two separate teams have the same
  position, but not the same neighbors, so they do not count as similar.
- **Try more than one size.** The function returns as many groups as you ask for, also if the network
  has no roles. A low ``"r_squared"`` is the sign of that.

Positions and roles
-------------------

Social network analysis has three definitions of *the same position*, from strict to loose. Each has a
function that returns groups for :func:`~nx_backbone.coarsen_graph`:

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - Function
     - Two nodes are in one group if they have
   * - :func:`~nx_backbone.structural_equivalence`
     - edges to the *same nodes*
   * - :func:`~nx_backbone.automorphic_equivalence`
     - the *same place in the pattern*, among other nodes
   * - :func:`~nx_backbone.regular_equivalence`
     - edges to the *same kinds of nodes*, in any number

The same neighbors
~~~~~~~~~~~~~~~~~~

:func:`~nx_backbone.structural_equivalence` finds nodes with the same edges to the same other nodes.
Merging them loses nothing.

.. method-steps:: similar

*Les Misérables* has 77 characters, but only 52 classes if you ignore
the weights:

.. code-block:: python

    classes = nb.structural_equivalence(G, weight=None)
    small = nb.coarsen_graph(G, classes, weight=None)
    print(small.number_of_nodes(), nb.coarsening_quality(G, small, weight=None)["r_squared"])

.. code-block:: none

    52 1.0

In most networks, few nodes are exactly equal. Pass ``n_groups=`` to put nodes with *similar* edges
together. Here are 39 such groups, next to the 39 communities from above. ``"r_squared"`` says how
well the groups predict who has an edge with whom:

.. code-block:: python

    positions = nb.structural_equivalence(G, n_groups=39, weight=None, seed=1)
    for label, groups in {"communities": communities, "positions": positions}.items():
        small = nb.coarsen_graph(G, groups, weight=None)
        q = nb.coarsening_quality(G, small, weight=None)
        print(f"{label}: R² {q['r_squared']:.2f}, {q['internal_weight']:.0%} of edges inside groups")

.. code-block:: none

    communities: R² 0.56, 55% of edges inside groups
    positions: R² 0.95, 16% of edges inside groups

- **Equal weights are rare.** With the weights, *Les Misérables* has 63 classes. Pass ``weight=None`` if
  only the edges matter.
- **Tell the function about two kinds of nodes.** With ``within="bipartite"``, similar nodes of
  different kinds stay in different groups.

The same place among other nodes
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The managers of two stores have different workers, so they are not structurally equivalent.
:func:`~nx_backbone.automorphic_equivalence` compares places in the pattern instead. Two nodes are in
one class if you can rearrange all nodes so that one takes the place of the other and the network looks
the same.

.. method-steps:: position

In the next example, an owner (A) has three managers (B, C and D), as in the drawings. The first line has
the structural classes, and the second the automorphic ones:

.. code-block:: python

    stores = nx.Graph(["AB", "AC", "AD", "BE", "BF", "CG", "DH", "DI"])
    for find in (nb.structural_equivalence, nb.automorphic_equivalence):
        small = nb.coarsen_graph(stores, find(stores, weight=None), weight=None)
        print(*("".join(members) for _, members in small.nodes(data="members")))

.. code-block:: none

    A B C D EF G HI
    A BD C EFHI G

With ``n_groups=``, you get nodes with *similar* places. This example reduces the karate club from 34
members to 20 positions, and prints those with more than one member:

.. code-block:: python

    club = nx.karate_club_graph()
    positions = nb.automorphic_equivalence(club, n_groups=20, weight=None)
    small = nb.coarsen_graph(club, positions, weight=None)
    print([members for _, members in small.nodes(data="members") if len(members) > 1])

.. code-block:: none

    [[3, 13], [4, 10], [5, 6], [7, 14, 15, 17, 18, 19, 20, 21, 22, 30], [25, 27, 29]]

The group of ten has members on the edge of the club, who are friends with one or both leaders and with
few others. They are on both sides of the later split: members 17 and 21 are friends with the instructor
(0), and 14 and 15 with the officer (33).

- **Read the coarse network as a pattern.** It says how many edges a member of one group has to another
  group, not to whom. Do not use it to predict single edges.
- **The numbers count.** A manager with one worker and a manager with ten are not equivalent.

The same role
~~~~~~~~~~~~~

If the number of neighbors should not matter, use :func:`~nx_backbone.regular_equivalence`. It puts all
managers into one class, with one worker or ten, as long as their workers have the same role too. It
needs directions. Here every edge goes from who gives an order to who gets it, and manager B has two
workers, but C only one:

.. code-block:: python

    orders = nx.DiGraph(["AB", "AC", "BD", "BE", "CF"])
    small = nb.coarsen_graph(orders, nb.regular_equivalence(orders, weight=None), weight=None)
    print(*("".join(members) for _, members in small.nodes(data="members")))

.. code-block:: none

    A BC DEF

In a food web, similar roles are places in the food chain. These are the largest of 61 roles in Florida
Bay:

.. code-block:: python

    roles = nb.regular_equivalence(web, n_groups=61, weight=None)
    small = nb.coarsen_graph(web, roles, weight=None)
    for _, members in sorted(small.nodes(data="members"), key=lambda x: -len(x[1]))[:4]:
        print(len(members), ", ".join(members[:5]))

.. code-block:: none

    10 Rays, Snook, Spadefish, Small Herons & Egrets, Ibis
    6 Sharks, Grouper, Loon, Greeb, Predatory Ducks
    5 Acartia Tonsa, Oithona nana, Paracalanus, Other Copepoda, Benthic Crustaceans
    5 Stone Crab, Sardines, Anchovy, Filefishes, Puffer

The first two groups have predators, and both mix fish with birds. A coarse network of roles therefore says
who feeds on which kind of prey, not which species are related.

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
    H2 = nb.bipartite_coarsening(women, {0: 9})
    print(women.number_of_nodes(), "nodes before,", H2.number_of_nodes(), "now")
    for group, d in H2.nodes(data=True):
        if d["bipartite"] == 0 and d["n_members"] > 1:
            print(group, ", ".join(d["members"]))

.. code-block:: none

    32 nodes before, 23 now
    0 Evelyn Jefferson, Laura Mandeville, Theresa Anderson, Brenda Rogers, Frances Anderson
    2 Eleanor Nye, Ruth DeSand
    3 Pearl Oglethorpe, Dorothy Murchison
    5 Myra Liddel, Katherina Rogers, Sylvia Avondale
    8 Olivia Carleton, Flora Price

The weight of an edge is now the number of visits. The result is still a network of two kinds of nodes,
so the methods for such networks work on it. This one finds the events with the most visits from
each group:

.. code-block:: python

    scored = nb.strongest_n_ties(H2, only=0)
    top = nb.boolean_filter(scored, "strongest_n_ties_keep")
    print([(u, v, top.edges[u, v]["weight"]) for u, v in sorted(top.edges) if u in (0, 5)])

.. code-block:: none

    [(0, 'E3', 5), (0, 'E5', 5), (0, 'E6', 5), (0, 'E8', 5), (5, 'E10', 3), (5, 'E12', 3), (5, 'E8', 3), (5, 'E9', 3)]

Three things to remember:

- **Do not trust small p-values on the result.** The groups were chosen because their edges go to the
  same nodes. A test on the same edges finds more than chance would explain, also in random networks.
- **Try more than one number.** Groups that stay together for several numbers are safer to interpret.
- **Do not ask for the number of groups without checking it.** ``method="label_propagation"`` finds the
  number itself if you pass ``{0: None}``. This works only if the groups are clear. Here, with
  ``seed=1``, all 18 women end up in one group.

Chosen nodes, without the others
--------------------------------

Sometimes only some nodes matter, such as the main characters or the largest airports. If you drop
all other nodes, you also lose the paths through them. :func:`~nx_backbone.kron_reduction` keeps the
nodes that you choose and turns those paths into edges. It reads weights as conductances in an
electrical network, and the resistance between the chosen nodes stays the same.

.. method-steps:: removal

This example keeps the 39 characters with the largest strength:

.. code-block:: python

    strength = dict(G.degree(weight="weight"))
    main = sorted(G, key=strength.get, reverse=True)[:39]
    K = nb.kron_reduction(G, main)
    print(G.subgraph(main).number_of_edges(), "edges between them,", K.number_of_edges(), "now")
    for u, v in [("Judge", "Champmathieu"), ("Valjean", "Cosette")]:
        d = K.edges[u, v]
        print(f"{u} - {v}: {d['direct_weight']:.0f} directly, {d['weight']:.1f} in total")

.. code-block:: none

    174 edges between them, 180 now
    Judge - Champmathieu: 3 directly, 5.5 in total
    Valjean - Cosette: 31 directly, 32.1 in total

The judge and Champmathieu appear together three times, at the trial. Four other people of the trial are
not among the 39, and have edges to both, so the edge becomes much heavier. Valjean and Cosette share few
minor characters, and their edge stays almost the same.

Two things to remember:

- **You can get many more edges,** and many of them are weak, because every group of removed nodes connects
  all of its neighbors. Continue with a backbone method if the result is too dense.
  :func:`~nx_backbone.spectral_sparsifier` is the counterpart: it keeps all nodes, drops edges, and
  also tries to keep the resistances.
- **The new weights are not counts.** Use methods for any kind of weight, such as the disparity
  filter, and not tests for counts. The measures of :func:`~nx_backbone.coarsening_quality` do not
  apply either, because no nodes were merged.

Together with a backbone
------------------------

Merging nodes and dropping edges solve different problems, so you can use both. The order depends on your
question:

- **For the connections between groups, merge first.** The backbone then tests the sums.
- **For a smaller drawing, take the backbone first.** Then merge the nodes that have the same neighbors in it,
  with :func:`~nx_backbone.structural_equivalence` and ``weight=None``. The drawing loses nothing.

If the groups differ much in size, do not use :func:`~nx_backbone.disparity_filter` after merging. A large
group collects weight from many nodes, which looks like a strong connection. On a random network with one group
of 95 cells, the filter kept 95% of the edges into that group.
:func:`~nx_backbone.marginal_likelihood_filter` kept 4%, because it takes the total weight of both ends into
account.

:doc:`/auto_examples/coarsening/plot_merge_and_backbone` works through both orders, this check, and
the drawings.

Which method keeps what
-----------------------

No method keeps everything. To compare them, we merged seven of the :doc:`example networks <datasets>` to
half of their nodes with each method:

.. page-figure:: coarsening/benchmark

The methods fall into two families:

- **Merging neighbors keeps slow processes.** :func:`~nx_backbone.spectral_coarsening` had the lowest
  eigenvalue error in all seven networks. Communities and :func:`~nx_backbone.matching_coarsening` had
  low errors too, but none of the three predicts single weights well.
- **Merging similar nodes keeps single weights.** In every network, *R²* was at least 0.74. But the
  eigenvalue error was often as high as for random pairs, or higher, because similar nodes can be far
  apart.

Merging similar nodes also takes longer, because it compares all pairs of nodes. On the power grid, with
7,000 nodes, it took about a minute or more, and merging neighbors less than a second.

So decide what you need later. For diffusion, distances between regions or a drawing, merge neighbors. For
who has which kind of edges, merge similar nodes. The results are in ``docs/_data`` in the repository, and
``scripts/run_coarsening_benchmark.py`` computes them.

References
----------

.. [1] Blondel, V. D., Guillaume, J.-L., Lambiotte, R., & Lefebvre, E. (2008). Fast unfolding of
   communities in large networks. *Journal of Statistical Mechanics: Theory and Experiment*,
   2008(10), P10008. https://doi.org/10.1088/1742-5468/2008/10/P10008
.. [2] Traag, V. A., Waltman, L., & van Eck, N. J. (2019). From Louvain to Leiden: guaranteeing
   well-connected communities. *Scientific Reports*, 9, 5233.
   https://doi.org/10.1038/s41598-019-41695-z
.. [3] Clauset, A., Newman, M. E. J., & Moore, C. (2004). Finding community structure in very large
   networks. *Physical Review E*, 70(6), 066111. https://doi.org/10.1103/PhysRevE.70.066111
.. [4] Raghavan, U. N., Albert, R., & Kumara, S. (2007). Near linear time algorithm to detect
   community structures in large-scale networks. *Physical Review E*, 76(3), 036106.
   https://doi.org/10.1103/PhysRevE.76.036106
.. [5] Girvan, M., & Newman, M. E. J. (2002). Community structure in social and biological networks.
   *Proceedings of the National Academy of Sciences*, 99(12), 7821-7826.
   https://doi.org/10.1073/pnas.122653799
.. [6] Rosvall, M., & Bergstrom, C. T. (2008). Maps of random walks on complex networks reveal
   community structure. *Proceedings of the National Academy of Sciences*, 105(4), 1118-1123.
   https://doi.org/10.1073/pnas.0706851105
.. [7] Peixoto, T. P. (2017). Nonparametric Bayesian inference of the microcanonical stochastic
   block model. *Physical Review E*, 95(1), 012317. https://doi.org/10.1103/PhysRevE.95.012317
