"""CPU-versus-CUDA forecast drift on the dumped real fold, against the seed-to-seed spread (DU-008).

Run on the GPU box inside the runtime image: python drift.py <real-fold.pkl> <out.json>
"""
import dataclasses
import json
import pickle
import sys
from pathlib import Path

import torch

from abacus_core.model.walkforward import cuda_determinism, fit_one

torch.use_deterministic_algorithms(True)
torch.set_num_threads(1)
run, data = pickle.loads(Path(sys.argv[1]).read_bytes())
scale = float(data.scale.scale[0])
SEEDS, EPOCHS = range(5), (1, 2, 5, 10, 20, 40)


def forecasts(spec, device):
    return [f.value for f in fit_one(spec, data, device=device).forecasts]


rows = []
with cuda_determinism("cuda"):
    for epochs in EPOCHS:
        for dropout in (0.0, run.dropout):
            by_seed = {}
            for seed in SEEDS:
                spec = dataclasses.replace(run, seed=seed, epochs=epochs, dropout=dropout)
                by_seed[seed] = {"cpu": forecasts(spec, "cpu"), "cuda": forecasts(spec, "cuda")}
            gap = max(abs(a - b) for s in by_seed.values() for a, b in zip(s["cpu"], s["cuda"]))
            spread = {d: max(max(v) - min(v) for v in zip(*(s[d] for s in by_seed.values()))) for d in ("cpu", "cuda")}
            means = {d: [sum(v) / len(SEEDS) for v in zip(*(s[d] for s in by_seed.values()))] for d in ("cpu", "cuda")}
            mean_gap = max(abs(a - b) for a, b in zip(means["cpu"], means["cuda"]))
            rows.append({"epochs": epochs, "dropout": dropout, "max_cpu_cuda_gap": gap, "bound": 1e-4 * scale,
                         "ratio_to_bound": gap / (1e-4 * scale), "seed_spread": spread,
                         "max_gap_of_5_seed_means": mean_gap, "forecasts": by_seed})
            print(json.dumps({k: v for k, v in rows[-1].items() if k != "forecasts"}), flush=True)
    same = forecasts(run, "cuda") == forecasts(run, "cuda")      # registered spec, dropout on

device = torch.cuda.get_device_name(0)
Path(sys.argv[2]).write_text(json.dumps({"spec": {"horizon": run.horizon, "fold_id": run.fold_id, "arm": run.arm, "case": run.case,
                                                   "hidden": run.hidden, "registered_dropout": run.dropout, "registered_epochs": run.epochs},
                                          "target_scale": scale, "gpu": device, "torch": torch.__version__,
                                          "cuda_rerun_bit_identical": same, "rows": rows}, indent=1))
print("cuda rerun bit-identical:", same)
