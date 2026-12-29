.. The three parts are in files of their own: compatibility.rst, contributing.rst and
   roadmap.rst.  Edit them there.  conf.py excludes them, so that they are not pages too,
   and docs/_redirects/ forwards their old addresses to this page.

###########
Development
###########

- **You use the package:** `Versions and compatibility`_ says what stays the same until
  2.0. The :doc:`changelog` lists what is new in each version, and what can affect your code.
- **You want to change it:** `Contributing`_ covers the tests, the documentation and
  releases.
- **You wonder what comes next:** the `Roadmap`_ has the finished and the planned work.

.. toctree::
   :hidden:

   changelog

.. include:: compatibility.rst

.. include:: contributing.rst

.. include:: roadmap.rst
