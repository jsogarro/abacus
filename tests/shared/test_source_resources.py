"""Focused explicit source-resource and purpose-binding vectors."""

from __future__ import annotations

from dataclasses import replace
import hashlib
from pathlib import Path
import unittest
from unittest.case import _AssertRaisesContext

import abacus_core.delivery as delivery
import abacus_core.source_resources as source_resources


PROJECT = Path(__file__).resolve().parents[2]


def fixture(suffix: bytes = b"") -> tuple[delivery.FilePayload, ...]:
    return tuple(
        delivery.FilePayload(path, (b"fixture:" + path.encode("ascii") + b"\n" + suffix))
        for path in delivery.RESOURCE_PATHS
    )


class SourceResourceTests(unittest.TestCase):
    def error(self, code: str) -> _AssertRaisesContext[source_resources.SourceResourceError]:
        return self.assertRaisesRegex(
            source_resources.SourceResourceError,
            "Abacus source resources: " + code + "$",
        )

    def test_current_resource_set_matches_delivery_identity(self) -> None:
        current = tuple(
            delivery.FilePayload(path, (PROJECT / path).read_bytes())
            for path in delivery.RESOURCE_PATHS
        )
        resource_set = source_resources.SourceResourceSet.from_files(current)
        self.assertEqual(source_resources.SOURCE_RESOURCE_PATHS, delivery.RESOURCE_PATHS)
        self.assertEqual(resource_set.logical_paths, delivery.RESOURCE_PATHS)
        self.assertEqual(resource_set.resource_sha256, delivery.resource_sha256(current))
        self.assertEqual(resource_set.file_table(), {file.path: file.content for file in current})

    def test_bytes_path_and_order_are_explicitly_validated(self) -> None:
        base_files = fixture()
        base = source_resources.SourceResourceSet.from_files(base_files)
        altered_bytes = replace(base_files[0], content=base_files[0].content + b"altered")
        with self.error("RESOURCE_IDENTITY_MISMATCH"):
            source_resources.SourceResourceSet(
                source_resources.SOURCE_RESOURCE_FORMAT,
                (altered_bytes,) + base_files[1:],
                base.resource_sha256,
            )
        altered_path = replace(base_files[0], path="resources/evidence/other.excerpt.md")
        with self.error("INVALID_RESOURCE_SET"):
            source_resources.SourceResourceSet.from_files((altered_path,) + base_files[1:])
        with self.error("INVALID_RESOURCE_SET"):
            source_resources.SourceResourceSet.from_files(tuple(reversed(base_files)))

    def test_unknown_format_and_unknown_framing_are_distinct_from_a_valid_set(self) -> None:
        base_files = fixture()
        base = source_resources.SourceResourceSet.from_files(base_files)
        with self.error("UNSUPPORTED_FORMAT"):
            source_resources.SourceResourceSet("abacus-source-resource-set-v0", base_files, base.resource_sha256)
        unknown_framing = hashlib.sha256(b"path\0bytes").hexdigest()
        with self.error("RESOURCE_IDENTITY_MISMATCH"):
            source_resources.SourceResourceSet(
                source_resources.SOURCE_RESOURCE_FORMAT, base_files, unknown_framing,
            )

    def test_bindings_resolve_only_the_explicit_identity_without_fallback(self) -> None:
        first = source_resources.SourceResourceSet.from_files(fixture(b"A"))
        second = source_resources.SourceResourceSet.from_files(fixture(b"B"))
        catalog = source_resources.SourceResourceCatalog(
            (first, second),
            (
                source_resources.SourceResourceBinding("model_v1", first.resource_sha256),
                source_resources.SourceResourceBinding("cadence_probes", second.resource_sha256),
            ),
        )
        self.assertEqual(catalog.resolve("model_v1"), first)
        self.assertEqual(catalog.resolve("cadence_probes"), second)
        mismatched = source_resources.SourceResourceCatalog(
            (first,),
            (source_resources.SourceResourceBinding("model_v1", second.resource_sha256),),
        )
        with self.error("BINDING_MISMATCH"):
            mismatched.resolve("model_v1")
        with self.error("UNBOUND_PURPOSE"):
            catalog.resolve("unbound_purpose")


if __name__ == "__main__":
    unittest.main()
