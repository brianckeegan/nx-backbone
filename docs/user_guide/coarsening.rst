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
