"""Read a recorded benchmark panel instead of refitting SARIMA, XGBoost and the bridge.

A recorded run holds ``panels/benchmarks-<period>/``; every panel is re-verified by ``read_panel`` and then checked
against the freeze, period and target it is meant to be scored under.
"""
import json
from collections.abc import Mapping
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd

from abacus_core.model.artefacts import PANEL_MANIFEST, read_panel

_FRAME_COLUMNS = ["fold_id", "h", "origin", "target_value", "forecast"]
_DIGEST_KEYS = ("panel_digest", "mask_digest", "target_digest", "mase_reference_digest", "freeze_digest",
                "code_commit")


class RecordedBenchmarkError(ValueError):
    """A recorded panel is absent, altered, or recorded under another freeze, period or target."""


class RecordedBenchmarks(NamedTuple):
    panel: pd.DataFrame
    digests: dict[str, dict[str, str | None]]

    def _model(self, model_id: str) -> pd.DataFrame:
        rows = self.panel[self.panel["model_id"] == model_id]
        if rows.empty:
            raise RecordedBenchmarkError(f"model_id {model_id!r} is not in the recorded panel")
        return rows

    def frame(self, model_id: str) -> pd.DataFrame:
        """The model's rows, validation then test, in the harness's ``(fold_id, h, origin, target_value, forecast)`` shape."""
        return self._model(model_id).loc[:, _FRAME_COLUMNS].reset_index(drop=True)

    def scored(self, model_id: str) -> "pd.Series[bool]":
        """Whether each row of ``frame(model_id)`` was scored when the panel was recorded."""
        return self._model(model_id)["scored"].reset_index(drop=True)

    def check_against_inline(self, frames: Mapping[str, pd.DataFrame], *, atol: float = 1e-12) -> None:
        """Require each inline frame to equal the recorded rows of its model, up to row order and ``atol``.

        The cheap benchmarks are recomputed from this tree's folds and targets, so equality is what shows the
        recorded run belongs to them.
        """
        keys = ["fold_id", "h", "origin"]
        for model_id, inline in frames.items():
            recorded = self.frame(model_id).sort_values(keys).reset_index(drop=True)
            inline = inline.loc[:, _FRAME_COLUMNS].sort_values(keys).reset_index(drop=True)
            if len(recorded) != len(inline) or not recorded[keys].equals(inline[keys]):
                raise RecordedBenchmarkError(
                    f"{model_id}: the inline rows ({len(inline)}) are not the recorded rows ({len(recorded)})")
            for column in ("target_value", "forecast"):
                if not np.allclose(recorded[column].to_numpy(float), inline[column].to_numpy(float),
                                   rtol=0.0, atol=atol, equal_nan=True):
                    raise RecordedBenchmarkError(f"{model_id}: {column} differs from the recorded panel by more than {atol}")


def load_recorded_benchmarks(
    root: Path, *, freeze_digest: str, periods: tuple[str, ...] = ("validation", "test"),
    target_digest: str | None = None,
) -> RecordedBenchmarks:
    """Verify and combine ``root/panels/benchmarks-<period>`` for each period.

    A validation panel is recorded before any freeze exists, so its manifest may hold none; any freeze it does
    name, and every test panel's, must be ``freeze_digest``. Each period has its own targets, so ``target_digest``
    pins the test period's (the last requested period when test is not requested).
    """
    pinned = "test" if "test" in periods else periods[-1]
    panels: list[pd.DataFrame] = []
    digests: dict[str, dict[str, str | None]] = {}
    for period in periods:
        path = root / "panels" / f"benchmarks-{period}"
        try:
            manifest: dict[str, str | None] = json.loads((path / PANEL_MANIFEST).read_text(encoding="utf-8"))
            if manifest["period"] != period:
                raise RecordedBenchmarkError(f"{path}: period is {manifest['period']!r}, not {period!r}")
            recorded_freeze = manifest["freeze_digest"]
            if recorded_freeze != freeze_digest and not (period == "validation" and recorded_freeze is None):
                raise RecordedBenchmarkError(
                    f"{path}: freeze_digest is {recorded_freeze}, not the {freeze_digest} this run is frozen under")
            if target_digest is not None and period == pinned and manifest["target_digest"] != target_digest:
                raise RecordedBenchmarkError(
                    f"{path}: target_digest is {manifest['target_digest']}, not {target_digest}")
            stored = read_panel(path, freeze_digest=recorded_freeze)
        except (OSError, ValueError, KeyError) as error:
            if isinstance(error, RecordedBenchmarkError):
                raise
            raise RecordedBenchmarkError(f"{period} panel at {path} does not verify: {error}") from error
        panels.append(stored.panel)
        digests[period] = {key: stored.manifest[key] for key in _DIGEST_KEYS}  # type: ignore[misc]
    panel = pd.concat(panels, ignore_index=True)
    return RecordedBenchmarks(panel, digests)
