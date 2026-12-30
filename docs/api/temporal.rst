Temporal
========

Temporal networks as snapshots, timestamped events, or spans, conversions
between the three forms, and temporal backbone scores and tests. The
:doc:`../user_guide/temporal` guide walks through every conversion with
examples and a table of what each one keeps; the
:doc:`../tutorials/temporal_backbones` tutorial compares the scores on
synthetic snapshots, and :ref:`temporal-eligibility` explains how absent
edges are counted. The narrative tutorial :ref:`tutorial-temporal-backbones`
follows one case from raw records to a backbone, with figures, and compares
the methods.

.. automodule:: nx_backbone.temporal
   :no-members:

.. currentmodule:: nx_backbone

.. rubric:: Temporal backbone scores

Each takes any of the three forms (``freq=`` and ``origin=`` bin events and
spans into steps) and returns one scored static graph, filtered with
:func:`~nx_backbone.threshold_filter` and the other filters. These
scores are descriptive; with ``null=``, :func:`~nx_backbone.observation_fraction`
and :func:`~nx_backbone.persistence` also test them and add p-values (see
:ref:`temporal-null-tests`). They are not dispatchable to
NetworkX backends, because they take several graphs or a multigraph of events
rather than one graph.

.. autofunction:: observation_fraction

.. autofunction:: persistence

.. autofunction:: backbone_stability

.. autofunction:: weight_trend

.. rubric:: Model-based temporal scores and tests

These fit a model to every edge's series of observations.
:func:`~nx_backbone.increase_filter` tests which edges became stronger than the growth of their
nodes explains, and returns p-values.
:func:`~nx_backbone.edge_persistence_hmm` gives posterior activity
probabilities, which are smoothed membership scores, not p-values.
:func:`~nx_backbone.kalman_backbone` tests
every edge in every step and returns p-values.

.. autofunction:: increase_filter

.. autofunction:: edge_persistence_hmm

.. autofunction:: kalman_backbone

.. autofunction:: kalman_snapshots

.. rubric:: Method gallery

.. include:: ../_gallery/temporal.inc

.. rubric:: Forms

.. autofunction:: temporal_form

.. autofunction:: convert_temporal

.. rubric:: Collapsing to a static graph

.. autofunction:: flatten_temporal

.. rubric:: Binning events and spans into snapshots

.. autofunction:: snapshots_from_events

.. autofunction:: snapshots_from_spans

.. rubric:: Snapshots to events and spans

.. autofunction:: events_from_snapshots

.. autofunction:: spans_from_snapshots

.. rubric:: Between events and spans

.. autofunction:: events_from_spans

.. autofunction:: spans_from_events

.. rubric:: pandas event tables

.. autofunction:: from_event_table

.. autofunction:: to_event_table

.. rubric:: Interoperability

Convert to and from the temporal network classes of DyNetX, teneto, and
pathpy.  The libraries are optional and imported lazily; :ref:`temporal-interop`
lists the supported versions and the extras that install them.

.. automodule:: nx_backbone.temporal_io
   :no-members:

.. currentmodule:: nx_backbone

.. autofunction:: from_dynetx

.. autofunction:: to_dynetx

.. autofunction:: from_teneto

.. autofunction:: to_teneto

.. autofunction:: from_pathpy

.. autofunction:: to_pathpy
