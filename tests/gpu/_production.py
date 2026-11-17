"""A fold at the shape the 6a run fits: about 30 nodes, dense edges over every relation, ~100 training origins.

The toy fold of ``tests/shared`` (4 nodes, 3 edges, hidden 4) has too few scatter collisions and too narrow
matmuls to show a size-dependent nondeterminism or float-order drift, which are what the GPU tier exists to catch.
Values are random, so it checks the numerics of the kernels, not the model's accuracy.
"""
import functools
import sys
from pathlib import Path

import pandas as pd
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "shared"))

from abacus_core.model.rgat import NUM_RELATIONS  # noqa: E402
from abacus_core.model.tensors import FEATURE_NAMES, OBSERVED, PanelTensor  # noqa: E402
from abacus_core.model.training import EPOCHS  # noqa: E402
from abacus_core.model.walkforward import FoldInputs, RunSpec, build_fold_inputs  # noqa: E402
from test_model_walkforward import fold  # noqa: E402

N_NODES, N_EDGES, TRAIN_ORIGINS, TEST_ORIGINS, HORIZON = 30, 400, 100, 6, 6


def production_inputs(*, head: bool = True) -> FoldInputs:
    window = fold(HORIZON, 0, train=TRAIN_ORIGINS, test=TEST_ORIGINS)
    months = len(window.month_ends)
    gen = torch.Generator().manual_seed(2026)
    nodes = tuple(f"N{i}" for i in range(N_NODES))
    features = torch.randn(months, N_NODES, len(FEATURE_NAMES), generator=gen)
    features[..., OBSERVED] = 1.0
    panel = PanelTensor(features, pd.PeriodIndex(window.month_ends, freq="M"), nodes)
    target = torch.randn(months, generator=gen)
    source = torch.randint(0, N_NODES, (N_EDGES,), generator=gen)
    destination = (source + 1 + torch.randint(0, N_NODES - 1, (N_EDGES,), generator=gen)) % N_NODES   # no self-loops
    edge_type = torch.randint(0, NUM_RELATIONS, (N_EDGES,), generator=gen)
    extra = {"make_head": functools.partial(nn.Linear, 2, 1), "head_features": torch.randn(months, 2, generator=gen)} if head else {}
    return build_fold_inputs(window, HORIZON, {p: panel for p in range(months)}, target, (0,),
                             torch.stack([source, destination]), edge_type, **extra)


def production_spec(*, seed: int = 0, dropout: float = 0.1) -> RunSpec:
    """Hidden width 16 and 20 epochs, as the run uses them (D-066); only the dropout varies."""
    return RunSpec(case="cpi_only", arm="arm1", horizon=HORIZON, fold_id=0, seed=seed, lam=0.0, hidden=16,
                   lr=3e-3, dropout=dropout, epochs=EPOCHS)
