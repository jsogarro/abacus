"""Compatibility imports for the canonical ALFRED series declaration validator.

Only these legacy entry points discover the repository's default resource root.
"""
from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path

from abacus_core.series import (
    ResourceRoot,
    SeriesConfigError as SeriesConfigError,
    SeriesContract,
    SeriesRegistry,
    canonical_config_digest as canonical_config_digest,
    load_series_config as _load_series_config,
    selected_series as selected_series,
    validate_series_config as _validate_series_config,
)

__all__ = [
    "SeriesConfigError", "canonical_config_digest", "validate_series_config",
    "load_series_config", "selected_series",
]


def validate_series_config(
    registry: object, contract: object, *, project_root: ResourceRoot | None = None,
    evidence_documents: Mapping[str, str] | None = None,
) -> None:
    """Validate with the legacy local root, or explicit resources/evidence."""
    if project_root is None and evidence_documents is None:
        project_root = Path(__file__).resolve().parents[1]
    _validate_series_config(registry, contract, project_root=project_root,
                            evidence_documents=evidence_documents)


def load_series_config(
    project_root: ResourceRoot | None = None, *,
    evidence_documents: Mapping[str, str] | None = None,
) -> tuple[SeriesRegistry, SeriesContract]:
    """Load with the original optional project-root call shape."""
    root = project_root if project_root is not None else Path(__file__).resolve().parents[1]
    return _load_series_config(root, evidence_documents=evidence_documents)


if __name__ == "__main__":
    registry, contract = load_series_config()
    print(json.dumps({"candidates": len(registry["series"]),
                      "model_v1": contract["selection"]["model_v1"],
                      "cadence_probes": contract["selection"]["cadence_probes"],
                      "sha256": canonical_config_digest(registry, contract)}, indent=2))
