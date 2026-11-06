"""Task 6a.1.1 search protocol, selection and multi-round execution engine.

A subpackage for the same reason ``abacus_core.model`` and
``abacus_core.benchmarks`` are ones: nothing here reads a file, acquires data or
writes derived data, so no module added below can stale a ``data/derived-v5``
manifest.  Importing the package does no work — the plan records, the selection
helpers and the CLI are all reached explicitly by the caller.
"""
