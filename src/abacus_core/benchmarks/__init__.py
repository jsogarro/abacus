"""Task 5.2.1: the V1 benchmark panel. First member: full-pool XGBoost (PR-14.3, A-13).

A subpackage for the same reason ``abacus_core.model`` is one: nothing here reads a
file or writes derived data, so no module added below can stale a
``data/derived-v5`` manifest.
"""
