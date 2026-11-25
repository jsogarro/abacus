"""Task 6a.2.3/6b.2.4: the one place that resolves the Arm 1 handoff location.

Why this module exists
----------------------
Arm 1's recorded output is in this repository. The freeze file is
``verification/6a-freeze/freeze.json`` and the expect file is
``verification/6a-freeze/inputs/expect.json``. The out-of-sample root, holding
the fits, the panels and ``benchmarks/freeze.json``, is
``verification/6a-arm1-oos/root``. The source-graph digest file is not stored;
the offline preflight writes it from that root. Every reader still takes the
location as an input, and exactly one function turns those inputs into paths:

* :func:`resolve_arm1_handoff` reads ``ABACUS_6A_ARM1_ROOTS`` and
  ``ABACUS_6A_ARM1_DIGEST``, or accepts them as explicit arguments.
* Each caller states which inputs it needs.  The offline preflight needs only
  the roots; the GPU control run needs only the digest file.  So resolution is
  partial by design: an input the caller does not ask for, and that is not in
  the environment, stays ``None`` instead of being invented.
* Nothing here invents a location.  There is no default, no constant path and
  no fallback: an unset *required* value is an error, not a guess.  The paths
  above are what a caller passes. They are not filled in by this function.
* Existence is not checked.  Resolution only answers *where* the handoff is
  claimed to be; the readers that open the files report a missing path in
  their own terms.

The two inputs
--------------
``ABACUS_6A_ARM1_ROOTS``
    Arm 1's OOS root(s), separated by :data:`os.pathsep`, because Arm 1 may
    have been sharded across several roots.  Used by the offline source-graph
    preflight and by the read-only evaluation.
``ABACUS_6A_ARM1_DIGEST``
    The small Arm 1 source-graph digest file the preflight writes to an
    explicit output path and the operator uploads to the GPU box.  Read by the
    control run and by its pre-fit hard stop.

The freeze file, the ``--expect`` file and the control output root keep their
existing variables (``ABACUS_6A_FREEZE``, ``ABACUS_6A_EXPECT``,
``ABACUS_6A_ROOT``) and are not resolved here.
"""

from __future__ import annotations

import os
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

_ROOTS_VARIABLE = "ABACUS_6A_ARM1_ROOTS"
_DIGEST_VARIABLE = "ABACUS_6A_ARM1_DIGEST"


class HandoffError(ValueError):
    """A required Arm 1 handoff input is unset, empty or otherwise unusable."""


@dataclass(frozen=True)
class Arm1Handoff:
    """The resolved Arm 1 handoff: its OOS root(s) and its digest file.

    ``roots`` holds one entry per shard in the order given, and ``digest`` is
    the source-graph digest file.  A field is ``None`` when the caller did not
    ask for it and the environment does not supply it.  No path is checked for
    existence here.
    """

    roots: tuple[Path, ...] | None
    digest: Path | None


def resolve_arm1_handoff(
    *,
    roots: str | Path | Sequence[str | Path] | None = None,
    digest: str | Path | None = None,
    require_roots: bool = False,
    require_digest: bool = False,
) -> Arm1Handoff:
    """Resolve the Arm 1 handoff from explicit arguments or the environment.

    An explicit argument always wins over its environment variable, and each
    input is resolved independently, so a caller states only what it needs: the
    offline preflight passes ``require_roots=True``, the GPU control run passes
    ``require_digest=True``.  An input that is neither supplied nor required
    stays ``None``.

    ``roots`` may be a single path, an :data:`os.pathsep`-separated string
    (the same form the variable takes), or a sequence of paths.  An empty entry
    is rejected rather than skipped, because a skipped shard would silently
    narrow the handoff.

    Raises:
        HandoffError: nothing was supplied or required, a required value is
            unset, or a supplied value is empty.
    """

    if not (require_roots or require_digest or roots is not None or digest is not None
            or _env_present(_ROOTS_VARIABLE) or _env_present(_DIGEST_VARIABLE)):
        raise HandoffError(
            "nothing to resolve: pass roots= or digest=, or set "
            f"{_ROOTS_VARIABLE} or {_DIGEST_VARIABLE}, or require one of them."
        )
    return Arm1Handoff(roots=_resolve_roots(roots, required=require_roots),
                       digest=_resolve_digest(digest, required=require_digest))


def _env_present(name: str) -> bool:
    """True when ``name`` holds a value; an exported empty value counts as unset."""

    value = os.environ.get(name)
    return value is not None and bool(value.strip())


def _resolve_roots(
    roots: str | Path | Sequence[str | Path] | None, *, required: bool
) -> tuple[Path, ...] | None:
    if roots is None:
        raw = os.environ.get(_ROOTS_VARIABLE)
        if raw is None or not raw.strip():
            if required:
                raise HandoffError(
                    f"{_ROOTS_VARIABLE} is not set and no roots argument was given; "
                    "the Arm 1 OOS root(s) have no default location. Set "
                    f"{_ROOTS_VARIABLE} to root paths separated by os.pathsep, or "
                    "pass roots=."
                )
            return None
        entries: Sequence[str | Path] = raw.split(os.pathsep)
        source = _ROOTS_VARIABLE
    elif isinstance(roots, (str, Path)):
        text = os.fspath(roots)
        entries = text.split(os.pathsep)
        source = "roots"
    else:
        entries = list(roots)
        source = "roots"

    resolved: list[Path] = []
    for entry in entries:
        text = os.fspath(entry)
        if not text.strip():
            raise HandoffError(
                f"{source} contains an empty entry; every entry must be a "
                "non-empty root path."
            )
        resolved.append(Path(text))
    if not resolved:
        raise HandoffError(
            f"{source} resolved to no roots; at least one Arm 1 OOS root is required."
        )
    return tuple(resolved)


def _resolve_digest(digest: str | Path | None, *, required: bool) -> Path | None:
    if digest is None:
        raw = os.environ.get(_DIGEST_VARIABLE)
        if raw is None or not raw.strip():
            if required:
                raise HandoffError(
                    f"{_DIGEST_VARIABLE} is not set and no digest argument was given; "
                    "the Arm 1 source-graph digest file has no default location. Set "
                    f"{_DIGEST_VARIABLE} to its path, or pass digest=."
                )
            return None
        text = raw
        source = _DIGEST_VARIABLE
    else:
        text = os.fspath(digest)
        source = "digest"

    if not text.strip():
        raise HandoffError(
            f"{source} is empty; expected the Arm 1 source-graph digest file path."
        )
    return Path(text)
