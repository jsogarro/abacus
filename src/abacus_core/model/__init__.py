"""Phase 4 model components: tensors, datasets, the causal encoder, edge indices.

A subpackage on purpose. ``materialize._source_digest`` hashes the top-level
``abacus_core/*.py`` files only, so model code here does not stale the
``data/derived-v5`` manifests: no model file can change a derived data byte.
"""
