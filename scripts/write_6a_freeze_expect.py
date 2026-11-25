"""Write the expectation file the 6a freeze is built and checked against (D-108).

Run in the project image from the repository root, with the canonical input bundle:

    python scripts/write_6a_freeze_expect.py --bundle PATH --out verification/6a-freeze/inputs/expect.json

The five manifest digests are SHA-256 over files or blocks already in the repository:

- code: `tuning.bundle.code_digest`, which the bundle also records; the two must agree;
- data: the derived master CSV, the one data file the notebook reads;
- backend: `infra/vast/requirements-gpu.lock`, the pinned GPU runtime (the runtime image's lock);
- stationarity: `arm1_stationarity` in the Task 1.1.4a config, in the freeze record's canonical JSON;
- overlap pairs: `construction_overlap_pairs` in the same config and encoding.

Origin geometry and scoring masks come from the bundle's fold windows through the search engine's
PR-3.14 trim (`protocol.scoring_membership`), and must match what `bundle.scored_origins`, the
path the freeze builder uses, derives from the same windows.
"""

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

from abacus_core.model.invariants import CONSTRUCTION_OVERLAP_PAIRS
from abacus_core.tuning.bundle import LoadedBundle, code_digest, load_bundle, scored_origins
from abacus_core.tuning.freeze import OriginGeometry, OriginSet, _canonical
from abacus_core.tuning.freeze_build import assemble_expect, write_freeze_input
from abacus_core.tuning.protocol import all_cells, scoring_fold_masks, scoring_membership

ROOT = Path(__file__).resolve().parents[1]
FROZEN_CONFIG = ROOT / "config/frozen_series_config_v1.json"
CORE_SHA256 = "3bfeabbeb23d637527c2b30300892ad25a0426ada9382f93d64e2176097f76bf"   # series_config_metadata_v1.json


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def manifests() -> dict[str, str]:
    text = FROZEN_CONFIG.read_text(encoding="utf-8")
    # The 1.1.4a config must be the one frozen on 2026-10-02, or the two determinations are not the registered ones.
    assert sha256(text.rstrip("\n").encode("utf-8")) == CORE_SHA256, "frozen_series_config_v1.json changed after its freeze"
    core = json.loads(text)
    assert [tuple(pair) for pair in core["construction_overlap_pairs"]] == list(CONSTRUCTION_OVERLAP_PAIRS)
    return {
        "code_digest": code_digest(ROOT),
        "data_digest": sha256((ROOT / "data/derived-v5/master_features_source-preview-v5-monthly-native-level-v1.csv").read_bytes()),
        "backend_digest": sha256((ROOT / "infra/vast/requirements-gpu.lock").read_bytes()),
        "stationarity_digest": sha256(_canonical(core["arm1_stationarity"])),
        "overlap_pairs_digest": sha256(_canonical(core["construction_overlap_pairs"])),
    }


def scoring(bundle: LoadedBundle, horizon: int) -> tuple[OriginGeometry, str]:
    windows = tuple(sorted(bundle.inputs.folds[horizon], key=lambda window: window.fold_id))
    masks = scoring_fold_masks(scoring_membership(windows, horizon), windows)
    by_id = {window.fold_id: window for window in windows}
    evaluated: list[str] = []
    scored: list[int] = []
    for fold_id in sorted(masks):
        window = by_id[fold_id]
        for position, keep in zip(window.test_positions, masks[fold_id]):
            if keep:
                scored.append(len(evaluated))
            evaluated.append(pd.Timestamp(window.month_ends[position]).strftime("%Y-%m"))
    folds = tuple(sorted(masks))
    origins_per_fold, remainder = divmod(len(evaluated), len(folds))
    assert remainder == 0, f"h={horizon}: {len(evaluated)} origins do not split evenly over {len(folds)} folds"
    other = scored_origins(bundle, horizon)
    assert other.folds == folds and other.evaluated == tuple(evaluated), f"h={horizon}: the two trims disagree on origins"
    assert other.scored == tuple(evaluated[i] for i in scored), f"h={horizon}: the two trims disagree on the scored subset"
    origins = OriginSet(expected=tuple(evaluated), evaluated=tuple(evaluated), scored=tuple(scored))
    return OriginGeometry(folds=folds, origins_per_fold=origins_per_fold), origins.mask_digest


def main() -> None:
    parser = argparse.ArgumentParser(description="Write the expectation file the 6a freeze is built and checked against.")
    parser.add_argument("--bundle", required=True, help="the canonical input bundle the selection ran on")
    parser.add_argument("--out", required=True, help="where to write the expectation JSON")
    arguments = parser.parse_args()
    bundle = load_bundle(arguments.bundle)
    digests = manifests()
    assert digests["code_digest"] == bundle.manifest.code_digest, "this tree did not build the bundle"
    geometry: dict[str, OriginGeometry] = {}
    masks: dict[str, str] = {}
    for cell in all_cells():
        geometry[cell.cell_id], masks[cell.cell_id] = scoring(bundle, cell.horizon)
    write_freeze_input(arguments.out, assemble_expect(manifests=digests, geometry=geometry, masks=masks))
    for cell_id, item in geometry.items():
        print(f"{cell_id}: {len(item.folds)} folds x {item.origins_per_fold} origins, mask {masks[cell_id][:12]}")
    print("wrote", arguments.out)


if __name__ == "__main__":
    main()
