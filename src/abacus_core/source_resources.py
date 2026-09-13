"""Explicit source-resource identities and selected-purpose bindings.

This carrier accepts only caller-supplied resource bytes in the current
five-file logical-path order. It delegates the identity calculation to the
delivery module's v1 resource projection; it never reads a directory, fetches
data, or chooses a replacement resource set.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import re
from typing import Literal

from .delivery import DeliveryError, FilePayload, RESOURCE_PATHS, resource_sha256

__all__ = [
    "SOURCE_RESOURCE_FORMAT", "SOURCE_RESOURCE_PATHS", "SourceResourceErrorCode",
    "SourceResourceError", "SourceResourceSet", "SourceResourceBinding",
    "SourceResourceCatalog",
]

SOURCE_RESOURCE_FORMAT = "abacus-source-resource-set-v1"
SOURCE_RESOURCE_PATHS = RESOURCE_PATHS
type SourceResourceErrorCode = Literal[
    "UNSUPPORTED_FORMAT", "INVALID_RESOURCE_SET", "RESOURCE_IDENTITY_MISMATCH",
    "LIMIT_EXCEEDED", "INVALID_BINDING", "UNBOUND_PURPOSE", "BINDING_MISMATCH",
]


class SourceResourceError(ValueError):
    """Fixed diagnostics for explicit resource-set and binding failures."""

    def __init__(self, code: SourceResourceErrorCode) -> None:
        self.code = code
        super().__init__("Abacus source resources: " + code)


def _format(value: object) -> None:
    if type(value) is not str or value != SOURCE_RESOURCE_FORMAT:
        raise SourceResourceError("UNSUPPORTED_FORMAT")


def _digest(value: object) -> str:
    if type(value) is not str or re.fullmatch(r"[0-9a-f]{64}", value) is None:
        raise SourceResourceError("INVALID_RESOURCE_SET")
    return value


def _purpose(value: object) -> str:
    if type(value) is not str or re.fullmatch(r"[a-z][a-z0-9_]{0,63}", value) is None:
        raise SourceResourceError("INVALID_BINDING")
    return value


def _identity(files: tuple[FilePayload, ...]) -> str:
    try:
        return resource_sha256(files)
    except DeliveryError as error:
        code: SourceResourceErrorCode = "LIMIT_EXCEEDED" if error.code == "LIMIT_EXCEEDED" else "INVALID_RESOURCE_SET"
        raise SourceResourceError(code) from None


@dataclass(frozen=True, slots=True)
class SourceResourceSet:
    """One explicitly supplied, ordered resource table and its v1 identity."""

    format: str
    files: tuple[FilePayload, ...]
    resource_sha256: str

    def __post_init__(self) -> None:
        _format(self.format)
        if type(self.files) is not tuple:
            raise SourceResourceError("INVALID_RESOURCE_SET")
        declared = _digest(self.resource_sha256)
        actual = _identity(self.files)
        if actual != declared:
            raise SourceResourceError("RESOURCE_IDENTITY_MISMATCH")

    @classmethod
    def from_files(
        cls,
        files: Sequence[FilePayload],
        *,
        format: str = SOURCE_RESOURCE_FORMAT,
    ) -> SourceResourceSet:
        _format(format)
        try:
            entries = tuple(files)
        except (TypeError, ValueError):
            raise SourceResourceError("INVALID_RESOURCE_SET") from None
        return cls(format, entries, _identity(entries))

    @property
    def logical_paths(self) -> tuple[str, ...]:
        return tuple(file.path for file in self.files)

    def file_table(self) -> dict[str, bytes]:
        """Return a detached path/byte view without consulting the filesystem."""
        return {file.path: file.content for file in self.files}


@dataclass(frozen=True, slots=True)
class SourceResourceBinding:
    """A purpose's exact resource identity; it has no default or fallback."""

    purpose: str
    resource_sha256: str

    def __post_init__(self) -> None:
        _purpose(self.purpose)
        _digest(self.resource_sha256)


@dataclass(frozen=True, slots=True)
class SourceResourceCatalog:
    """Explicit supported sets plus exact selected-purpose bindings."""

    resource_sets: tuple[SourceResourceSet, ...]
    bindings: tuple[SourceResourceBinding, ...]

    def __post_init__(self) -> None:
        if type(self.resource_sets) is not tuple or type(self.bindings) is not tuple:
            raise SourceResourceError("INVALID_RESOURCE_SET")
        if not self.resource_sets or any(type(item) is not SourceResourceSet for item in self.resource_sets):
            raise SourceResourceError("INVALID_RESOURCE_SET")
        if any(type(item) is not SourceResourceBinding for item in self.bindings):
            raise SourceResourceError("INVALID_BINDING")
        identities = tuple(item.resource_sha256 for item in self.resource_sets)
        if len(set(identities)) != len(identities):
            raise SourceResourceError("INVALID_RESOURCE_SET")
        purposes = tuple(item.purpose for item in self.bindings)
        if len(set(purposes)) != len(purposes):
            raise SourceResourceError("INVALID_BINDING")

    def resolve(self, purpose: str) -> SourceResourceSet:
        """Resolve one exact binding, rejecting absent or unavailable identities."""
        _purpose(purpose)
        selected = tuple(binding for binding in self.bindings if binding.purpose == purpose)
        if not selected:
            raise SourceResourceError("UNBOUND_PURPOSE")
        identity = selected[0].resource_sha256
        matches = tuple(item for item in self.resource_sets if item.resource_sha256 == identity)
        if len(matches) != 1:
            raise SourceResourceError("BINDING_MISMATCH")
        return matches[0]
