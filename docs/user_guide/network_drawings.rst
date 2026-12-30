Drawings: What Each Method Keeps
================================

You can read about what a method keeps, or you can look at it. Each figure on this page shows one of the
:doc:`fifteen networks <datasets>` six times, with the nodes in the same places: first all edges, then what
five methods keep. Each method stands for one idea of what matters in a network:

- **Largest weights** (:func:`~nx_backbone.global_threshold_filter`): the strongest edges
  anywhere.
- **Statistical test**: edges that are stronger than chance explains
  (:func:`~nx_backbone.disparity_filter`; :func:`~nx_backbone.sdsm` for bipartite networks and
  :func:`~nx_backbone.statistically_validated_hypergraph` for hypergraphs).
- **Shortest paths** (:func:`~nx_backbone.high_salience_skeleton`): edges on the best routes from
  many nodes.
- **Spanning tree** (:func:`~nx_backbone.maximum_spanning_tree_backbone`): the strongest edges
  that join everything without a loop.
- **Shared neighbors** (:func:`~nx_backbone.jaccard_backbone`): edges between nodes with the same
  partners.

**All five keep the same number of edges**, as many as the spanning tree has. The drawings
therefore differ only in which edges a method picks. This is not the size that you
would get from the usual settings; :doc:`network_benchmark` has both, with numbers.

**How to look at them.** Compare the first drawing with the others and ask three things. Which nodes lost
all their edges (gray)? Do the groups stay together, or is the network now a set of stars around a few
hubs? And are the edges spread over the network, or all in one place?

Positions come from a layout of the full network that puts linked nodes near each other. Only the
airports and the power grid are drawn on a map, and the sonnets in a circle.

Weighted networks
-----------------

In the first three, the weights of the two directions are added up.

C. elegans nervous system, hermaphrodite
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. page-figure:: network_drawings/c_elegans

The group at the bottom left is the pharynx, the organ that the worm feeds with. Two neurons, RIPL and RIPR, are its only links to the rest. The paths and the tree reach most of the muscles: 97 and 101 of their edges join a motor neuron to a muscle of the body wall, against 36 of the largest weights and 4 of Jaccard.

Florida Bay food web, dry season
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. page-figure:: network_drawings/florida_bay

The largest flows run among 41 of the 128 compartments. The paths, the tree and the disparity filter show stars instead: most compartments pass carbon on to respiration or to particles in the water.

Computer science faculty hiring in the United States, 2011-2020
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. page-figure:: network_drawings/cs_faculty_hiring

The largest weights, the disparity filter and Jaccard keep to the big departments in the middle. The paths and the tree reach the small ones. Jaccard is the most extreme: its edges are all among 67 of the 623 universities.

The 500 busiest airports in the United States, 2025
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. page-figure:: network_drawings/us_airports

Below the 48 states, from the left: Alaska, Guam and its neighbors, Hawaii, American Samoa, and Puerto Rico with the Virgin Islands. They are not to scale.

The paths and the tree show the hubs of the airlines, above all Atlanta, Denver, Chicago and Dallas. They also keep 94 and 98 of the 98 airports that have flights to only one other; no other method keeps any of those. The largest weights join only 94 airports, all among the 128 busiest, and no route within Alaska is one of them. The disparity filter and Jaccard keep many routes within Alaska: they are small, but not for the airports there.

European high-voltage power grid
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. page-figure:: network_drawings/power_grid

The grid has few edges to spare, so the methods differ little at this size. The largest weights and Jaccard leave out the most nodes, above all in Spain, France and Italy.

Similarity of Shakespeare's sonnets
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. page-figure:: network_drawings/shakespeare_sonnets

The sonnets stand in a circle by their number, clockwise from the top. Every pair is linked, so the paths and Jaccard give all edges the same score, and with equal scores the larger weight comes first. Both therefore show the largest weights. Those join only 91 of the 154 sonnets, and 33 of the 153 edges are among the 28 sonnets from 127 on, the "Dark Lady" sonnets at the top left, where chance would put 5. The disparity filter spreads its edges over 107 sonnets.

Members of a karate club, 1970-1972
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. page-figure:: network_drawings/karate_club

This club split in two, and 11 of the 78 edges run between the two groups. The largest weights keep one of these 11, but join only 21 of the 34 members. The paths keep six and join 33 members, because the best routes between the groups need them. No edge is significant here, so the disparity filter shows the most unusual edges, not proof.

Bipartite networks
------------------

These networks have two kinds of nodes, and the drawings show **only one of them**: authors,
articles, senators, companies, countries or women. Two are linked if they share a paper, an
editor, a committee, a director, a language or an event, and the weight is the number they share.
The papers, editors, committees, directors, languages and events themselves are not drawn. :ref:`dataset-sides` has the numbers of
both kinds, and an example with the other one.

Authors who share papers: the journal Social Networks, 1978-2025
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. page-figure:: network_drawings/social_networks_journal

The network is in 361 pieces, drawn side by side. Of the 3,980 pairs of authors, 3,690 wrote only one paper together, so all the methods have to choose among many equal weights. The paths favor the largest piece, where an edge can be on many of them. Jaccard keeps groups in which everyone is linked to everyone, often the authors of one paper.

Wikipedia articles that share editors: network theory, 2001-2026
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. page-figure:: network_drawings/wikipedia_editors

With 65% of all pairs linked, the full network shows nothing. The largest weights join only 53 articles, the ones with the most editors: 108 in the median, against 22.5 for all. ``sdsm`` takes the number of editors into account and joins 116. Most of the paths run through *Travelling salesman problem*, which is part of 130 of the 235 edges.

US senators who share committees, 2015-2026
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. page-figure:: network_drawings/us_senators

Whoever serves longer shares more committees. The largest weights therefore join only 61 of the 152 senators, half of whom or more served in all six Congresses. ``sdsm`` compares each pair with the numbers of committees that the two sat on, and joins 110.

Companies that share directors: the S&P 500, December 2025
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. page-figure:: network_drawings/sp500_boards

Of the 1,000 pairs of companies, 971 share only one director, so the methods differ in which of these they prefer. Jaccard keeps all 179 triangles, most of them made by one person on three or four boards, and leaves out 199 companies. The paths keep nearly every company, but only one triangle. ``sdsm`` prefers small boards, on which a shared director is less likely by chance.

Countries that share languages
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. page-figure:: network_drawings/country_languages

Jaccard finds countries with the same few languages, which form solid groups. The largest weights favor countries with long lists of languages: 7 in the median, against 3 for all. The paths and the tree both make a star around Canada, which has 60 languages.

Women who went to the same social events: the American South, 1930s
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. page-figure:: network_drawings/southern_women

The smallest network. 91% of the pairs share an event, so the full network shows little. The largest weights leave two groups, of seven and three women, who went to different events. They leave out the eight women who share fewer events with anyone. ``sdsm`` joins 16 women, but none of its edges is significant: it shows the most unusual pairs, not proof.

Hypergraphs
-----------

Two people are linked if they share an email, and two classes of drugs if they share a product. The
weight is how often. The emails and products are not drawn.

People who share emails: Enron
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. page-figure:: network_drawings/enron_emails

The test and Jaccard keep tight groups and drop about half of the people. The paths and the tree keep nearly everyone, but no longer show the groups.

Classes of drugs that share products: United States, 2026
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. page-figure:: network_drawings/drug_classes

The network is in 177 pieces, drawn side by side. Only the tree has to keep an edge in each of them. The paths stay in the largest piece, where an edge can be on many paths.

Draw your own
-------------

.. code-block:: python

   import networkx as nx
   import nx_backbone as nb

   G = nb.load_dataset("us_airports")
   scored = nb.high_salience_skeleton(G)
   backbone = nb.threshold_filter(scored, "salience", 0.5, mode="above")

   pos = nx.spring_layout(G, seed=1)  # from the full network, for every drawing
   nx.draw(backbone, pos, node_size=5)

The nodes of ``us_airports`` and ``power_grid`` have a ``"longitude"`` and a ``"latitude"``, which
you can use as positions instead.

:func:`~nx_backbone.compare_graphs` draws a network and its backbone side by side.
