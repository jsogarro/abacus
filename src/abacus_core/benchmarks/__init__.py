"""Task 5: the V1 benchmark panel (PR-14.1, A-13). Members: full-pool XGBoost
(Task 5.2.1) and univariate SARIMA (Task 5.1.1).

A subpackage for the same reason ``abacus_core.model`` is one: nothing here reads a
file or writes derived data, so no module added below can stale a
``data/derived-v5`` manifest.
"""
