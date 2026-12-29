.. _compatibility:

Versions and compatibility
==========================

nx-backbone keeps the names of its functions and arguments from version 1.0 until 2.0. The
results can change in between. So that others can reproduce yours, name the version you used
(:ref:`compat-pin`).

What stays until 2.0
--------------------

- The name of every function and class in the :doc:`API reference <api/index>`, with the
  short names such as ``disparity`` and ``svh``.
- The names and the order of the functions' arguments. A new argument comes after the
  existing ones and has a default.
- The values that an option accepts, such as the method names of
  :func:`~nx_backbone.backbone`.

If a function gets a better name in a 1.x version, the old name keeps working, with a
``DeprecationWarning``, until 2.0.

What can change in any version
------------------------------

- **Defaults.** Pass every option that matters for your result, for example ``alpha=0.05``,
  also if it is the default today.
- **The attributes in a result**, such as ``"disparity_pvalue"``, and what a function
  returns besides the graph.
- **Results.** A p-value changes when a mistake is corrected or an approximation is
  replaced by an exact test.
- **Which input gives an error or a warning**, and the text of the message.
- **The example networks.** Their data can be updated, and a network can be replaced.
- **Required versions** of Python, NetworkX, NumPy and SciPy.

Names that start with an underscore, and modules that the API reference does not show, are
not covered.

Such changes are in the :doc:`changelog` under *Changes that can affect existing code*, with
what to do about each.

How versions are numbered
-------------------------

.. list-table::
   :header-rows: 1
   :widths: 20 80

   * - Version
     - Contains
   * - 1.0.1
     - Corrections. Results can change where they were wrong.
   * - 1.1.0
     - New functions or options, other defaults, and corrections.
   * - 2.0.0
     - Functions or arguments may be removed or renamed.

.. _compat-pin:

Keep one version for a project
------------------------------

For a paper or a shared project, install one version by its number::

    pip install "nx-backbone==1.0.0"

``nx_backbone.__version__`` shows which version is installed, and
:func:`~nx_backbone.describe_backbone` adds it to the text for a methods section. To get
corrections but no new major version::

    pip install "nx-backbone>=1.0,<2"
