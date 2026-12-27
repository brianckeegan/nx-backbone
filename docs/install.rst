Installation
============

nx-backbone needs Python 3.12 or later and NetworkX 3.4 or later. NumPy, SciPy
and the other libraries below are optional.

From PyPI
---------

With NumPy and SciPy, which some methods need (see :ref:`install-optional`)::

    pip install "nx-backbone[full]"

With NetworkX only::

    pip install nx-backbone

Keep the quotes around names with square brackets: without them, zsh, the
default shell on macOS, stops with "no matches found".

With conda
----------

The package is on the ``brianckeegan`` channel of `anaconda.org
<https://anaconda.org/brianckeegan/nx-backbone>`_. It is not on conda-forge, but
its dependencies come from there, so name both channels::

    conda install -c brianckeegan -c conda-forge nx-backbone numpy scipy

conda has no extras such as ``[full]``. The package itself brings only
NetworkX, so add the optional libraries you need by name: ``numpy`` and
``scipy`` as above, ``matplotlib`` for plotting, ``pandas`` for data frames.

From source on GitHub
---------------------

These commands need Git. The latest development version has changes that are not
in a release yet and may still change::

    pip install "nx-backbone[full] @ git+https://github.com/brianckeegan/nx-backbone.git"

To get the same code every time, for a paper or a shared project, name a
release by its tag (or install that version from PyPI, with
``"nx-backbone[full]==0.4.0"``)::

    pip install "nx-backbone[full] @ git+https://github.com/brianckeegan/nx-backbone.git@v0.4.0"

To change the code, install an editable copy with the test dependencies::

    git clone https://github.com/brianckeegan/nx-backbone.git
    cd nx-backbone
    pip install -e ".[full,test]"
    pytest

See :doc:`contributing` for the documentation and lint tools.

Upgrading from networkx-backbone
--------------------------------

Versions 0.2 and earlier were published as ``networkx-backbone`` and
imported as ``networkx_backbone``. From 0.3.0 the package is
``nx-backbone``, imported as ``nx_backbone``, with no alias for the old
name. Replace the distribution, then change the imports in your code::

    pip uninstall networkx-backbone
    pip install nx-backbone

Function names and arguments are unchanged. See the :doc:`changelog` for
the other changes in 0.3.0.

.. _install-optional:

Optional dependencies
---------------------

Most methods run with NetworkX alone: the disparity, noise-corrected,
hypergeometric and LANS filters, the shortest-path, spanning-tree and core
methods, nearly all neighborhood scores, and every filtering function. The ones
below raise :class:`ImportError` without NumPy and SciPy, which come with::

    pip install "nx-backbone[full]"

**Functions that need NumPy and SciPy**

- Significance tests: :func:`~nx_backbone.marginal_likelihood_filter`,
  :func:`~nx_backbone.covariate_filter`,
  :func:`~nx_backbone.ecm_filter`,
  :func:`~nx_backbone.direction_filter`,
  :func:`~nx_backbone.polya_filter`,
  :func:`~nx_backbone.gloss_filter`
- Structural methods that solve a matrix problem:
  :func:`~nx_backbone.doubly_stochastic_filter`,
  :func:`~nx_backbone.effective_resistance_sparsifier`,
  :func:`~nx_backbone.adaptive_flow_backbone`,
  :func:`~nx_backbone.hodge_decomposition`
- Proximity scores: :func:`~nx_backbone.local_path_index`,
  :func:`~nx_backbone.ricci_curvature_backbone`,
  :func:`~nx_backbone.link_reliability`
- Correlation matrices: :func:`~nx_backbone.correlation_filter`,
  :func:`~nx_backbone.partial_correlation_filter`
- Two-mode networks, all projections and null models:
  :func:`~nx_backbone.simple_projection`,
  :func:`~nx_backbone.hyper_projection`,
  :func:`~nx_backbone.probs_projection`,
  :func:`~nx_backbone.ycn_projection`,
  :func:`~nx_backbone.bipartite_projection`,
  :func:`~nx_backbone.sdsm`,
  :func:`~nx_backbone.fdsm`,
  :func:`~nx_backbone.fixedfill`,
  :func:`~nx_backbone.fixedrow`,
  :func:`~nx_backbone.fixedcol`,
  :func:`~nx_backbone.backbone_from_projection`,
  :func:`~nx_backbone.bicm`,
  :func:`~nx_backbone.fastball`
- Hypergraphs: :func:`~nx_backbone.hypergraph_resistance_sparsifier`,
  :func:`~nx_backbone.statistically_validated_hypergraph`,
  :func:`~nx_backbone.statistically_validated_cores`
- Networks over time: :func:`~nx_backbone.weight_trend`,
  :func:`~nx_backbone.kalman_backbone`,
  :func:`~nx_backbone.edge_persistence_hmm`
- Checks and comparisons: :func:`~nx_backbone.ks_degree`,
  :func:`~nx_backbone.ks_weight`,
  :func:`~nx_backbone.bootstrap_support`,
  :func:`~nx_backbone.check_null`,
  :func:`~nx_backbone.qap_test`

**Options that need them**

- ``disparity_filter(a=...)`` for any ``a`` other than 1;
- ``observation_fraction(null="configuration")``;
- a matrix instead of a graph, in :func:`~nx_backbone.to_graph` and the
  functions that call it.

The plotting helpers in :mod:`nx_backbone.visualization` need
Matplotlib::

    pip install "nx-backbone[viz]"

pandas is optional and imported only when used: for data-frame input to
:func:`~nx_backbone.to_graph` and the bipartite functions, for the event
tables of :func:`~nx_backbone.from_event_table` and
:func:`~nx_backbone.to_event_table`, and for frequency strings such as
``freq="1D"`` in the temporal module. Install it separately::

    pip install pandas

:func:`~nx_backbone.transform_weights` accepts scikit-learn transformers
by duck typing, so scikit-learn is never required.

Hypergraph interoperability
---------------------------

The ``from_*``/``to_*`` adapters in :mod:`nx_backbone.hypergraph_io`
import their target library lazily, so none of them is a dependency. Install
the ones you use through an extra, or all four with ``[interop]``::

    pip install "nx-backbone[xgi]"          # or [hypernetx], [hypergraphx], [hat]
    pip install "nx-backbone[interop]"      # all four

Reading and writing the HIF interchange format
(:func:`~nx_backbone.read_hif`, :func:`~nx_backbone.write_hif`) needs
only the standard library.

The version floors below are the oldest releases that pass the round-trip
tests in ``tests/test_hypergraph_interop.py``: hyperedges, weights, and node
labels survive ``from_X(to_X(h))`` and ``to_X(from_X(H))``, and each library's
own HIF reader and writer exchange files with ours. The "Interop" CI workflow
runs these tests against the latest releases on every pull request and weekly;
it is not a required check, so an upstream release cannot block unrelated
work.

.. list-table::
   :header-rows: 1
   :widths: 18 30 14 38

   * - Extra
     - PyPI distribution (import name)
     - Version
     - Notes
   * - ``[xgi]``
     - ``xgi``
     - >= 0.9.1
     - Multi-edges kept. xgi's HIF reader ignores the ``weight`` field of
       edge records, so weights read with ``xgi.read_hif`` are lost; use
       ``to_xgi(*read_hif(path, return_weights=True))``.
   * - ``[hypernetx]``
     - ``hypernetx``
     - >= 2.3.10
     - HIF support (``hnx.to_hif``/``hnx.from_hif``) first appears in 2.3.10;
       the adapters themselves also work with 2.3.2. Weights come back as
       floats.
   * - ``[hypergraphx]``
     - ``hypergraphx``
     - >= 1.7.7
     - No multi-edges: :func:`~nx_backbone.to_hypergraphx` merges a
       repeated hyperedge into one edge with the summed weight. Node labels in
       a hyperedge must be mutually comparable (HypergraphX sorts them). Its
       HIF reader relabels nodes ``0..n-1`` and ignores weights, and its HIF
       writer (1.8.0) leaves out the incidences.
   * - ``[hat]``
     - ``HypergraphAnalysisToolbox`` (``HAT``)
     - >= 1.1.18
     - Building from an incidence matrix fails in 1.1.14 and 1.1.16.
       :func:`~nx_backbone.to_hat` stores node labels in
       ``H.nodes["Names"]`` and weights in ``H.edges["weight"]``.

These ranges were tested on Python 3.13 with xgi 0.10.2, HyperNetX 2.4.3,
HypergraphX 1.8.0, and HAT 1.1.18 (the latest releases in November 2026) and
with the floors above.

.. _temporal-interop:

Temporal network interoperability
---------------------------------

The ``from_*``/``to_*`` adapters in :mod:`nx_backbone.temporal_io` work the
same way: the libraries are imported lazily, and each has an extra. All three
together are ``[temporal-interop]``, which ``[interop]`` does not include,
because teneto has had no release since 2021 and holds nilearn back::

    pip install "nx-backbone[dynetx]"            # or [teneto], [pathpy]
    pip install "nx-backbone[temporal-interop]"  # all three

``tests/test_temporal_interop.py`` checks that node labels, times, ends (DyNetX)
and weights survive ``from_X(to_X(T))``. The "Interop" CI workflow runs it in a
job of its own.

.. list-table::
   :header-rows: 1
   :widths: 18 30 14 38

   * - Extra
     - PyPI distribution (import name)
     - Version
     - Notes
   * - ``[dynetx]``
     - ``dynetx``
     - >= 0.3.2
     - The only one with ends, so the only one that takes spans. Integer times.
       Touching spans of a pair merge unless they have weights. 0.3.1 cannot
       be imported with a supported NetworkX.
   * - ``[teneto]``
     - ``teneto``, with ``nilearn < 0.14`` and ``matplotlib >= 3.10``
     - >= 0.5.3
     - ``pip install teneto`` alone cannot be imported: it needs a module that
       nilearn 0.14 removed, and Matplotlib, which it does not declare. The
       extra installs both, along with teneto's neuroimaging dependencies.
       teneto's ``volatility`` fails with SciPy 1.18, which has no
       ``distance.kulsinski``.
   * - ``[pathpy]``
     - ``pathpy``
     - >= 2.2.0, < 3
     - ``pathpy2`` on PyPI is the same code. Directed edges with integer times;
       weights are repeated edges. The pathpy 3 alpha (``pathpy3``, which
       installs under the same import name) and pathpyG (not on PyPI) have
       different classes and are not supported. **License:** pathpy 2 is
       licensed under the GNU AGPL, version 3 or later, not the BSD license of
       nx-backbone. It is optional and not bundled: it is installed only if you
       ask for it.

These are the latest releases in December 2026. They were tested on Python
3.12, 3.13, and 3.14 with the latest NetworkX, NumPy, SciPy, and pandas, on
Python 3.12 with the minimum versions listed under Requirements, and in one
environment with the hypergraph libraries. pandas event tables need no
adapter: see :func:`~nx_backbone.from_event_table`.

Requirements
------------

Supported versions follow NetworkX's: Python 3.12 or newer, and the same
minimum versions of NumPy, SciPy, and Matplotlib. CI tests these minimums
exactly, along with the latest releases.

.. list-table::
   :header-rows: 1
   :widths: 30 20 50

   * - Package
     - Version
     - Status
   * - Python
     - >= 3.12
     - Required
   * - NetworkX
     - >= 3.4
     - Required
   * - NumPy
     - >= 2.2
     - Optional (for ``[full]``)
   * - SciPy
     - >= 1.15
     - Optional (for ``[full]``)
   * - Matplotlib
     - >= 3.10
     - Optional (for ``[viz]``)
   * - pandas
     - >= 2.3
     - Optional (data-frame input, event tables, frequency strings)
