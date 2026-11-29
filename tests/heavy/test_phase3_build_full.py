"""The full 104-fold Phase 3 build reproduces the edges digest the notebook pins (EDGES_DIGEST, 3.4.1).

Heavy tier: a real build of 416 Granger families, about ten minutes on ten cores.
"""
import unittest
from pathlib import Path

from abacus_core.model.graph_parallel import graph_workers
from abacus_core.phase3_build import build_phase3, load_phase3, write_phase3

ROOT = Path(__file__).resolve().parents[2]
EDGES_DIGEST = "ad3da7a483c2738af48bbbed962195c94a774434db8116bbf19ac43c7013c353"


class FullBuildTests(unittest.TestCase):
    def test_the_build_and_its_stored_copy_reproduce_the_pinned_edges_digest(self) -> None:
        import tempfile

        build = build_phase3(ROOT, workers=graph_workers())
        self.assertEqual(build.edges_digest, EDGES_DIGEST)
        with tempfile.TemporaryDirectory() as scratch:
            store = write_phase3(build, Path(scratch) / "store")
            loaded = load_phase3(store, ROOT)
            self.assertEqual(loaded.edges_digest, EDGES_DIGEST)
            self.assertEqual(loaded.tables_digest, build.tables_digest)
            from abacus_core import arm1_graph

            self.assertEqual(arm1_graph.edges_digest(loaded.final_edges()), EDGES_DIGEST)


if __name__ == "__main__":
    unittest.main()
