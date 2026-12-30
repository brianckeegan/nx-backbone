Networks to Practice On
=======================

To learn what a method does, run it on data that you can interpret. Fifteen networks ship with the
package for this purpose: airports, senators, sonnets, neurons and others. They load without an
internet connection:

>>> import nx_backbone as nb
>>> G = nb.load_dataset("us_airports")
>>> G.number_of_nodes(), G.number_of_edges()
(500, 4140)

Every edge has a ``"weight"``, so you can pass the graph to a method right away. Two of the
networks are hypergraphs, in which an edge can join more than two nodes. They have a loader of
their own, :func:`~nx_backbone.load_hypergraph`, which returns the groups and how often each occurs:

>>> emails, counts = nb.load_hypergraph("enron_emails")

The edits of Wikipedia also come with their dates, from :func:`~nx_backbone.load_events`:

>>> edits = nb.load_events("wikipedia_editors")
>>> edits.number_of_edges()
24744

Before you interpret a backbone, find out what its weights measure. ``G.graph`` tells you, along with
the source of the data and what was changed. :func:`~nx_backbone.dataset_info` has the same record for
all networks:

>>> G.graph["weight"]
'Seats on scheduled flights between two airports, both directions'

Which one to start with
-----------------------

.. list-table::
   :header-rows: 1
   :widths: 55 45

   * - If you want
     - Try
   * - a result that you can check by hand
     - ``southern_women``, ``karate_club``
   * - to see how weights change a backbone
     - ``karate_club``, with its weights and without
   * - a network that you already know something about
     - ``us_airports``, ``us_senators``
   * - edges with a direction
     - ``cs_faculty_hiring``, ``florida_bay``
   * - a table of similarities, in which everything is linked
     - ``shakespeare_sonnets``
   * - to keep distances or connections
     - ``power_grid``
   * - a network over time
     - ``wikipedia_editors``, with :func:`~nx_backbone.load_events`

:doc:`network_drawings` shows a picture of each, and :doc:`network_benchmark` runs 16 methods on all
of them.

The networks
------------

.. list-table::
   :header-rows: 1
   :widths: 32 22 22 12 12

   * - Name
     - Domain
     - Kind
     - Nodes
     - Edges
   * - ``c_elegans``
     - biological
     - directed
     - 446
     - 4,841
   * - ``florida_bay``
     - biological
     - directed
     - 128
     - 2,137
   * - ``cs_faculty_hiring``
     - social
     - directed
     - 623
     - 5,113
   * - ``enron_emails``
     - social
     - hypergraph
     - 143
     - 1,459
   * - ``drug_classes``
     - biological
     - hypergraph
     - 1,370
     - 1,797
   * - ``us_airports``
     - infrastructure
     - undirected
     - 500
     - 4,140
   * - ``power_grid``
     - infrastructure
     - undirected
     - 7,017
     - 9,011
   * - ``shakespeare_sonnets``
     - information
     - undirected
     - 154
     - 11,781
   * - ``social_networks_journal``
     - social
     - bipartite
     - 3,957
     - 3,833
   * - ``wikipedia_editors``
     - information
     - bipartite
     - 6,627
     - 10,764
   * - ``us_senators``
     - social
     - bipartite
     - 693
     - 7,519
   * - ``sp500_boards``
     - social
     - bipartite
     - 5,036
     - 5,435
   * - ``country_languages``
     - information
     - bipartite
     - 1,025
     - 1,579
   * - ``southern_women``
     - social
     - bipartite
     - 32
     - 89
   * - ``karate_club``
     - social
     - undirected
     - 34
     - 78

.. page-figure:: datasets/weights

.. _dataset-sides:

Senators or committees? Which nodes a projection keeps
------------------------------------------------------

Six of the networks have two kinds of nodes, for example senators and committees. Many methods need a
network with one kind, so you *project*: you keep the senators, link two of them if they sit on the same
committee, and leave the committees out. You could just as well keep the committees and
link two of them if they share a senator. The two results are different networks with different
meanings, and a drawing without labels does not say which one you see.

The table shows which kind the :doc:`drawings <network_drawings>`, the
:doc:`benchmark <network_benchmark>` and :doc:`network_breakup` keep. For ``wikipedia_editors`` it is
the *articles*, not the editors. The two hypergraphs work the same way.

.. list-table::
   :header-rows: 1
   :widths: 30 22 22 26

   * - Name
     - Kept (``bipartite`` 0)
     - Linked if they share
     - Left out (``bipartite`` 1)
   * - ``social_networks_journal``
     - 2,410 authors
     - a paper
     - 1,547 papers
   * - ``wikipedia_editors``
     - 236 articles
     - an editor
     - 6,391 editors
   * - ``us_senators``
     - 152 senators
     - a committee
     - 541 committees
   * - ``sp500_boards``
     - 500 companies
     - a director
     - 4,536 directors
   * - ``country_languages``
     - 254 countries
     - a language
     - 771 languages
   * - ``southern_women``
     - 18 women
     - an event
     - 14 events
   * - ``enron_emails``
     - 143 people
     - an email
     - 1,459 groups who got emails
   * - ``drug_classes``
     - 1,370 classes
     - a product
     - 1,797 groups in products

The drawings leave out the 178 authors and 41 companies that share nothing with any other.

Here are both projections of the same data. First, find out which nodes are which:

>>> B = nb.load_dataset("us_senators")
>>> B.graph["sides"]
'senators, committees'
>>> senators = [n for n, side in B.nodes(data="bipartite") if side == 0]
>>> committees = [n for n, side in B.nodes(data="bipartite") if side == 1]

Which senators share more committees than chance explains?

>>> nb.backbone_from_projection(B, senators, method="sdsm", mtc="bh").number_of_edges()
782

Which committees share more senators than chance explains?

>>> nb.backbone_from_projection(B, committees, method="sdsm", mtc="bh").number_of_edges()
2873

Keep the kind that your question is about. The other kind is then your evidence, so there should be
enough of it. A pair of senators can share dozens of committees, and a test has something to work
with. Most pairs of companies share one director at most, which is little evidence for anything.

To keep both kinds in the backbone, do not project: see :ref:`two-mode-without-projection`.

One more example is small enough to print. Which Wikipedia articles share more editors than their
popularity explains?

>>> B = nb.load_dataset("wikipedia_editors")
>>> articles = [n for n, side in B.nodes(data="bipartite") if side == 0]
>>> backbone = nb.backbone_from_projection(B, articles, method="sdsm", mtc="bh")
>>> for pair in sorted(sorted(pair) for pair in backbone.edges()):
...     print(*pair, sep=" - ")
1-center problem - Smallest-circle problem
Assortative mixing - Assortativity
Benders decomposition - Theory of two-level planning
Collective classification - Link prediction
Event chain diagram - Event chain methodology
Network science - Network theory

Of all the pairs, only six pass, and the two articles of each are about the same subject. The test
did not know what the articles are about. It found this from the editors alone.

What the methods keep
---------------------

If you try these networks yourself, you can compare your results with this table. It shows how many
edges three methods keep at 0.05. The numbers for networks with one kind of node have no correction
for multiple tests. The ``sdsm`` numbers, for bipartite graphs, have one (Benjamini-Hochberg). They
count pairs of authors, articles, senators and so on, the kind in the second column of the table above.

.. list-table::
   :header-rows: 1
   :widths: 28 24 24 24

   * - Name
     - ``disparity_filter``
     - ``lans_filter``
     - ``sdsm``
   * - ``c_elegans``
     - 452
     - 867
     -
   * - ``florida_bay``
     - 357
     - 335
     -
   * - ``cs_faculty_hiring``
     - 115
     - 2,021
     -
   * - ``us_airports``
     - 493
     - 699
     -
   * - ``power_grid``
     - 374
     - 7,166
     -
   * - ``shakespeare_sonnets``
     - 0
     - 928
     -
   * - ``karate_club``
     - 0
     - 45
     -
   * - ``social_networks_journal``
     -
     -
     - 37
   * - ``wikipedia_editors``
     -
     -
     - 6
   * - ``us_senators``
     -
     -
     - 782
   * - ``sp500_boards``
     -
     -
     - 0
   * - ``country_languages``
     -
     -
     - 0
   * - ``southern_women``
     -
     -
     - 0

Three zeros need an explanation, because each has another reason:

- ``country_languages``: once you know how many languages each country has and how many countries each
  language reaches, chance can explain what any two countries share.
- ``sp500_boards``: the closest companies share three directors. That sounds like a lot, but among
  124,750 pairs, chance alone would produce one or two like them.
- ``southern_women``: 14 events are too little evidence. No pair of women is below 0.05 even without
  the correction.

Not every method suits every network. Some tests, such as
:func:`~nx_backbone.marginal_likelihood_filter`, treat a weight as a count of independent events. Seats,
capacities, similarities and flows of carbon are not counts, so those p-values mean little: on
``power_grid`` every edge passes, and on ``shakespeare_sonnets`` none does.
:doc:`/auto_examples/weight_meaning/plot_what_your_weights_mean` explains what to do.

For the hypergraphs, this is how many groups are left with
:func:`~nx_backbone.mdl_hypergraph_backbone`, and how many
:func:`~nx_backbone.statistically_validated_hypergraph` finds at its default level of 0.01:

.. list-table::
   :header-rows: 1
   :widths: 40 30 30

   * - Name
     - Shortest description
     - Validated
   * - ``enron_emails``
     - 154
     - 342
   * - ``drug_classes``
     - 408
     - 1,132

Sources
-------

Please cite the source of a network that you use. Each has its own license, and the license
of ``nx-backbone`` does not cover it. "None stated" means that no license was found at the
source: ask its authors before you redistribute the data. If you are the author of one of
these networks and want it changed or removed, please `open an issue
<https://github.com/brianckeegan/nx-backbone/issues>`_.

.. _dataset-c_elegans:

``c_elegans``: C. elegans nervous system, hermaphrodite
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

300 neurons and the muscles and other organs that they control. Each cell has a
``type``. An edge leads from the cell that sends a signal to the cell that receives it,
so the muscles have no outgoing edges. The weights count sections, so a large synapse
weighs more than a small one.

Up to version 0.5.0, this was the map of White et al. (1986), with 297 neurons. In versions
0.6.0 and 1.0.0, all edges were the wrong way round.

- Weight: number of electron microscope sections in which the source cell has a synapse
  onto the target cell.
- License: none stated
- Citation: Cook, S. J., Jarrell, T. A., Brittin, C. A., Wang, Y., Bloniarz, A. E.,
  Yakovlev, M. A., et al. (2019). Whole-animal connectomes of both Caenorhabditis
  elegans sexes. Nature, 571, 63-71.
- DOI: `10.1038/s41586-019-1352-7 <https://doi.org/10.1038/s41586-019-1352-7>`__
- Source: https://wormwiring.org/pages/adjacency.html
- Changes: Chemical synapses, as corrected by the authors in July 2020. Read from
  https://networks.skewed.de/net/celegans_2019, whose edges are the other way round.
  Connections of a cell to itself and cells without any connection are left out.

.. _dataset-florida_bay:

``florida_bay``: Florida Bay food web, dry season
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Who eats whom. The flows differ by ten orders of magnitude, so a single cutoff keeps
only the largest.

- Weight: flow of carbon from one compartment to another.
- License: none stated
- Citation: Ulanowicz, R. E., Bondavalli, C., & Egnotovich, M. S. (1998). Network
  analysis of trophic dynamics in South Florida ecosystem, FY 97: The Florida Bay
  ecosystem. Technical Report CBL 98-123, Chesapeake Biological Laboratory.
- Source: http://vlado.fmf.uni-lj.si/pub/networks/data/bio/foodweb/foodweb.htm
- Changes: Read from https://networks.skewed.de/net/foodweb_ulanowicz.

.. _dataset-cs_faculty_hiring:

``cs_faculty_hiring``: Computer science faculty hiring in the United States, 2011-2020
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A steep hierarchy: 50 of the 594 universities that trained someone account for 65% of
the faculty. Try :func:`~nx_backbone.direction_filter` or
:func:`~nx_backbone.hodge_decomposition`.

- Weight: number of faculty at the target with a doctorate from the source.
- License: `CC BY 3.0 US <https://creativecommons.org/licenses/by/3.0/us/>`__
- Citation: Wapman, K. H., Zhang, S., Clauset, A., & Larremore, D. B. (2022).
  Quantifying hierarchy and dynamics in US faculty hiring and retention. Nature, 610,
  120-127.
- DOI: `10.1038/s41586-022-05222-x <https://doi.org/10.1038/s41586-022-05222-x>`__
- Source: https://doi.org/10.5281/zenodo.22099839
- Changes: Read from https://networks.skewed.de/net/faculty_hiring_us. Faculty hired
  by the university where they got their doctorate are left out.

.. _dataset-enron_emails:

``enron_emails``: Enron emails
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Most groups are small and lie inside larger ones, and half of them occur more than
once.

- Weight: number of emails among exactly this group of people.
- License: `CC BY 4.0 <https://creativecommons.org/licenses/by/4.0/>`__
- Citation: Benson, A. R., Abebe, R., Schaub, M. T., Jadbabaie, A., & Kleinberg, J.
  (2018). Simplicial closure and higher-order link prediction. Proceedings of the
  National Academy of Sciences, 115(48), E11221-E11230.
- DOI: `10.1073/pnas.1800683115 <https://doi.org/10.1073/pnas.1800683115>`__
- Source: https://zenodo.org/records/21909507
- Changes: Groups of one person, the times of the emails and the email addresses are
  left out. Equal groups are counted.

.. _dataset-drug_classes:

``drug_classes``: Classes of drugs in the United States, 2026
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The largest group has 42 classes. The classes describe how a drug works, what it
consists of and what it is approved for: 63% of the groups occur more than once, up to
2,482 times. The nodes are the names of the classes.

Up to version 0.5.0, this was an older version of the directory, compiled by Benson et
al. (2018).

- Weight: number of products in the National Drug Code Directory with exactly these
  classes.
- License: `CC0 1.0 <https://creativecommons.org/publicdomain/zero/1.0/>`__
- Citation: U.S. Food and Drug Administration (2026). National Drug Code Directory,
  export of December 25, 2026 [Data set]. openFDA.
- Source: https://open.fda.gov/data/ndc/
- Changes: Products with fewer than two classes and the names of the products are left
  out. Names of classes that the source splits at commas are put together again. Equal
  groups are counted.

.. _dataset-us_airports:

``us_airports``: The 500 busiest airports in the United States, 2025
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A transport network with hubs. The weights differ by five orders of magnitude. The nodes
are airport codes, and each has a name, a state and coordinates. State ``TT`` stands for the
Pacific islands. Eight airports in three small groups are not linked to the others.

- Weight: seats on scheduled flights between two airports, both directions.
- License: `public domain (US government work)
  <https://www.usa.gov/government-copyright>`__
- Citation: Bureau of Transportation Statistics (2026). T-100 Domestic Segment (U.S.
  Carriers), 2025 [Data set]. U.S. Department of Transportation.
- Source: https://www.transtats.bts.gov/Fields.asp?gnoyr_VQ=FIM
- Changes: Retrieved in December 2026. Scheduled passenger flights of US airlines, added
  up over the year. Routes flown fewer than 12 times are left out. Names and coordinates
  come from the Master Coordinate table of the same source, and coordinates are rounded
  to four decimals.

Up to version 0.5.0, this was a network of 2002 whose source does not name the airports.

.. _dataset-power_grid:

``power_grid``: European high-voltage power grid
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Sparse, with few triangles. Useful for methods that keep distances or connections.
Each node has a country, a voltage and coordinates.

- Weight: capacity in megavolt-amperes (megawatts for direct current).
- License: `ODbL 1.0 <https://opendatacommons.org/licenses/odbl/1-0/>`__
- Citation: Xiong, B., Fioriti, D., Neumann, F., Riepin, I., & Brown, T. (2025).
  Modelling the high-voltage grid using open data for Europe and beyond. Scientific
  Data, 12, 277. Contains information from OpenStreetMap, which is made available
  under the Open Database License.
- DOI: `10.1038/s41597-025-04550-7 <https://doi.org/10.1038/s41597-025-04550-7>`__
- Source: https://zenodo.org/records/23896564
- Changes: Version 0.8. The capacities of parallel lines are added up. Other
  properties of the lines are left out and coordinates are rounded to four decimals.

.. _dataset-shakespeare_sonnets:

``shakespeare_sonnets``: Similarity of Shakespeare's sonnets
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

154 sonnets, and every pair of them is linked: 11,781 edges. The similarities lie
between 0.46 and 0.92, so all of the structure is in small differences between the
weights. The most similar pair is 137 and 148, on eyes that love deceives; the next is
153 and 154, which tell the same story about Cupid. Each sonnet has its first line.
Useful for finding out what a method does with a table of similarities or
correlations.

Each sonnet is one text for the model, without its number, and its embedding is a list
of 1,024 numbers. The weight is the cosine of the angle between two of them.

- Weight: cosine similarity of the text embeddings of two sonnets.
- License: `CC BY-NC 3.0 <https://creativecommons.org/licenses/by-nc/3.0/>`__
- Citation: Shakespeare, W. (2006). Shakespeare's sonnets and poems (B. A. Mowat & P.
  Werstine, Eds.). Washington Square Press. Folger Shakespeare Library, edited for XML
  by M. Poston & R. Niles.
- Source: https://flgr.sh/txtfssSonxml
- Changes: Only the similarities and the first lines are included. The embeddings have
  1,024 dimensions and come from the model voyage-4 of Voyage AI, in December 2026.
  Similarities are rounded to six decimals.

.. _dataset-social_networks_journal:

``social_networks_journal``: Authors and papers of the journal Social Networks, 1978-2025
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

2,410 authors and 1,547 papers. Most authors, 1,885 of them, wrote one paper, and
Martin Everett and Stephen Borgatti wrote 24 together. Project the authors to get a
coauthorship network; its largest piece holds 839 of them. The papers have a year and
a DOI.

Up to version 0.5.0, the package had another coauthorship network instead,
``network_science`` by Newman (2006).

- Weight: always 1.
- License: `CC0 1.0 <https://creativecommons.org/publicdomain/zero/1.0/>`__
- Citation: Priem, J., Piwowar, H., & Orr, R. (2022). OpenAlex: A fully-open index of
  scholarly works, authors, venues, institutions, and concepts. arXiv:2205.01833.
- DOI: `10.48550/arXiv.2205.01833 <https://doi.org/10.48550/arXiv.2205.01833>`__
- Source: https://api.openalex.org/works?filter=primary_location.source.issn:0378-8733
- Changes: Retrieved in December 2026. Articles, reviews and letters; reprints,
  editorials, book reviews and works without an author are left out. Authors are told
  apart by their full names, without accents and punctuation, so a person with two
  spellings occurs twice.

.. _dataset-wikipedia_editors:

``wikipedia_editors``: Wikipedia articles on network theory and their editors, 2001-2026
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

236 articles and 6,391 people with an account. 80% of the people edited only one of
the articles, and the most active 1% made 32% of the edits. The largest weights in the
projection therefore point at popular articles: *A\* search algorithm* and *Dijkstra's
algorithm* share 74 editors. ``sdsm`` allows for that, and keeps the six pairs listed above
instead.

Articles have the day on which they were ``created``. An older article had more time
to find editors, which ``sdsm`` does not take into account. :func:`~nx_backbone.load_events` has
the date of each edit, and the :ref:`temporal guide <temporal-wikipedia>` uses it to
compare articles only in the years when both existed.

The histories of the articles are public, so the numbers of the editors do not make
them anonymous.

- Weight: number of edits that the editor made to the article.
- License: `CC BY-SA 4.0 <https://creativecommons.org/licenses/by-sa/4.0/>`__
- Citation: Wikipedia contributors (2026). Revision histories of the articles in the
  category Network theory and its direct subcategories [Data set]. English Wikipedia.
- Source: https://en.wikipedia.org/wiki/Category:Network_theory
- Changes: The articles in the category and in its direct subcategories, with all
  edits up to December 27, 2026. Edits by bots, by people without an account and by
  temporary accounts are left out. Editors have numbers instead of names, in the order
  of their first edit. Of the times, only the dates are kept. The texts of the
  articles and of the comments on edits are left out.

.. _dataset-us_senators:

``us_senators``: US senators and committees, 2015-2026
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

152 senators and the 541 committees and subcommittees of six Congresses, 126 of them
full committees. The senators have a party and a state. A committee has its
``congress``, a ``code`` that stays the same when it gets a new name, and, if it is a
subcommittee, the committee that it is ``part_of``. Use them to keep one Congress or
only full committees, or to merge a committee over the years.

Senators often keep their seats: 59% of the pairs of a senator and a committee last
for more than one Congress. A test such as ``sdsm`` counts each Congress as new
evidence, and does not take into account that some senators never served together, so its
p-values are too small. In a single Congress, hardly any pair passes a correction for multiple
tests.

Up to version 0.5.0, this was a network of the years 1993 to 2017 whose source does
not name the committees.

- Weight: always 1.
- License: `CC0 1.0 <https://creativecommons.org/publicdomain/zero/1.0/>`__
- Citation: The @unitedstates project (2026). congress-legislators: Members of the
  United States Congress and their committees [Data set].
- Source: https://github.com/unitedstates/congress-legislators
- Changes: One version of the source for each of six Congresses, the 114th to 119th:
  May or June of 2016, 2018, 2020, 2022 and 2024, and December 22, 2026. A committee
  is a new node in each Congress. A senator has the party of most of their seats.
  Members who sit on a subcommittee only because of their office (ex officio),
  committees of the House and joint committees are left out.

.. _dataset-sp500_boards:

``sp500_boards``: Companies and directors of the S&P 500, December 2025
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Two companies are linked by the directors they share, which is called a *board
interlock*. The boards have 6 to 19 members. Of the 4,536 directors, 83% sit on only
one of them, and 12 people sit on four. Still, 457 of the 500 companies are joined
through shared directors, directly or in steps. Try the :doc:`methods for bipartite
networks </api/bipartite>`.

Companies have a ``ticker``, an ``industry`` and a ``cik``, their number at the SEC.
Directors have a ``cik`` too, except 15 who are not in the data sets of the SEC.

- Weight: always 1.
- License: `public information <https://www.sec.gov/about/privacy-information>`__
- Citation: U.S. Securities and Exchange Commission (2026). Insider transactions data
  sets, 2024 to June 2026, and annual reports (Form 10-K) of 500 companies, 2025 and
  2026 [Data set].
- Source:
  https://www.sec.gov/data-research/sec-markets-data/insider-transactions-data-sets
- Changes: The companies whose shares the SPDR S&P 500 ETF Trust held on December 31,
  2025, and the people on their boards on that day. A director is someone who signed
  the annual reports around that day or reported trades as a director both before and
  after it. About 100 seats that these files do not show were added by hand, from
  signature pages and proxy statements. Companies, partnerships and honorary directors
  are left out. Names are as signed, where the signature can be matched.

.. _dataset-country_languages:

``country_languages``: Countries and languages
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

254 countries and territories and 771 languages. English is used in 153 of the places.
The nodes have a code, such as ``CH`` or ``de``.

Up to version 0.5.0, this was CLDR 27 of 2015.

- Weight: percentage of the population of the country that uses the language.
- License: `Unicode License <https://www.unicode.org/license.txt>`__
- Citation: Unicode Consortium (2026). Unicode Common Locale Data Repository (CLDR),
  version 49.1.
- Source: https://www.unicode.org/Public/cldr/49.1/
- Changes: Unknown languages and shares of 0% are left out. The names of languages
  that CLDR lists only by their code come from the IANA Language Subtag Registry.

.. _dataset-southern_women:

``southern_women``: Southern women and social events, 1930s
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

18 women in a town in the American South and 14 social events that they went to. It is the
textbook example of a two-mode network, and small enough to check a result by hand. Many
examples in this documentation use it, as ``networkx.davis_southern_women_graph()``. Here
it also has weights, all 1, so that it works like the others.

Expect few significant pairs. ``fdsm``, which allows for the exact number of events of each
woman and of guests at each event, keeps more pairs than ``sdsm``, which allows for them
only on average.

- Weight: always 1.
- License: `BSD 3-Clause (NetworkX)
  <https://github.com/networkx/networkx/blob/main/LICENSE.txt>`__
- Citation: Davis, A., Gardner, B. B., & Gardner, M. R. (1941). Deep South: A social
  anthropological study of caste and class. University of Chicago Press.
- Source:
  https://networkx.org/documentation/stable/reference/generated/networkx.generators.social.davis_southern_women_graph.html
- Changes: The same nodes and edges as in networkx.davis_southern_women_graph.

.. _dataset-karate_club:

``karate_club``: Members of a university karate club, 1970-1972
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

34 members of a karate club, and who met whom outside the club. During the study the club
split in two after a conflict between its instructor, "Mr. Hi", and its president. The node
attribute ``"club"`` says which side each member joined, so you can check whether a backbone
keeps the two groups apart: 11 of the 78 edges run between them.

It is the network to use if you want to try the same data with and without weights. Many
textbooks draw it without. The methods for networks without weights, such as
:func:`~nx_backbone.sparsify`, ignore the weights.
Some others do so with ``weight=None``, such as
:func:`~nx_backbone.edge_betweenness_filter` and :func:`~nx_backbone.modularity_backbone`.

Do not expect significant edges. Most members have few edges, so
:func:`~nx_backbone.disparity_filter` at 0.05 keeps none.

- Weight: number of settings, such as classes or a bar, in which the two members met outside
  the club.
- License: `BSD 3-Clause (NetworkX)
  <https://github.com/networkx/networkx/blob/main/LICENSE.txt>`__
- Citation: Zachary, W. W. (1977). An information flow model for conflict and fission in small
  groups. Journal of Anthropological Research, 33(4), 452-473.
  https://doi.org/10.1086/jar.33.4.3629752
- Source:
  https://networkx.org/documentation/stable/reference/generated/networkx.generators.social.karate_club_graph.html
- Changes: The same nodes, edges and weights as in networkx.karate_club_graph.

The files are plain CSV, in `nx_backbone/data
<https://github.com/brianckeegan/nx-backbone/tree/main/nx_backbone/data>`_, and
``scripts/build_datasets.py`` rebuilds them from the sources.
