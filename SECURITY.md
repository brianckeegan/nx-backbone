# Security policy

## Supported versions

Security fixes go into the latest release on
[PyPI](https://pypi.org/project/nx-backbone/). Older releases are not patched.

## Reporting a vulnerability

Please do not open a public issue. Email the maintainer at
brian.keegan@colorado.edu with a description, the version you use, and the
steps to reproduce the problem.

## Scope

nx-backbone is a pure-Python analysis library. It opens no network
connections, runs no subprocesses, and does not unpickle or evaluate its
input. Apart from the example networks that ship with it, it reads or writes
files only where you pass a path (`read_hif`, `write_hif`,
`save_graph_comparison`). Many methods take time or memory that grows quickly with the size of the graph, so limit the input size before
running them on graphs from untrusted sources.
