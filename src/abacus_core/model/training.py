"""Task 4.3.2: regularisation and the fixed epoch budget (PR-3.8, PR-10.2, PR-10.5, D-057).

AdamW with decoupled decay: model weights at ``weight_decay``, every bias at 0, and
the linear heads' weights (AR head 4.2.4a, decomposition head 4.2.5a) at a strictly
lower decay, with the whole head at a lower learning rate, so the OLS start stays the
default. A head may live inside the model; its parameters move to the head groups only
if the caller lists it in ``linear_heads`` (an unlisted head gets the model's decay and
lr). The loop takes no validation data and no loss-driven scheduler, so early stopping
is not possible. Defaults are D-057's frozen starting values; only lr, width, dropout
and λ are tuned (D-051). ``DROPOUT`` is the value callers pass to both ``RGATStack``
and ``MLPDecoder``, whose own defaults stay 0 like the R-GAT's.
"""
from __future__ import annotations

from collections.abc import Callable, Sequence

import torch
from torch import Tensor, nn

DROPOUT = 0.1
LEARNING_RATE = 3e-3
LINEAR_HEAD_LR_RATIO = 0.1          # frozen as a ratio so a tuned lr cannot invert PR-10.2's ordering
WEIGHT_DECAY = 1e-1
LINEAR_HEAD_WEIGHT_DECAY = 1e-2
EPOCHS = 300


def param_groups(
    model: nn.Module,
    *,
    linear_heads: Sequence[nn.Module] = (),
    weight_decay: float = WEIGHT_DECAY,
    linear_head_weight_decay: float = LINEAR_HEAD_WEIGHT_DECAY,
    linear_head_lr: float | None = None,
) -> list[dict[str, object]]:
    named_head = [(name, p) for head in linear_heads for name, p in head.named_parameters()]
    head_params = [p for _, p in named_head]
    head_ids = {id(p) for p in head_params}
    if len(head_ids) != len(head_params):
        raise ValueError("a linear-head parameter appears twice")
    if head_params and not linear_head_weight_decay < weight_decay:
        raise ValueError("linear heads must decay less than the rest of the model (PR-10.2)")
    decay: list[nn.Parameter] = []
    no_decay: list[nn.Parameter] = []
    for name, parameter in model.named_parameters():
        if id(parameter) in head_ids:
            continue                                  # a head registered on the model: head group only
        (no_decay if name.endswith("bias") else decay).append(parameter)
    groups: list[dict[str, object]] = [
        {"params": decay, "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]
    if head_params:
        head_groups: list[dict[str, object]] = [
            {"params": [p for name, p in named_head if not name.endswith("bias")],
             "weight_decay": linear_head_weight_decay},
            {"params": [p for name, p in named_head if name.endswith("bias")], "weight_decay": 0.0},
        ]
        for group in head_groups:
            if linear_head_lr is not None:
                group["lr"] = linear_head_lr
        groups.extend(head_groups)
    return groups


def make_optimizer(
    model: nn.Module,
    *,
    linear_heads: Sequence[nn.Module] = (),
    lr: float = LEARNING_RATE,
    linear_head_lr: float | None = None,
    weight_decay: float = WEIGHT_DECAY,
    linear_head_weight_decay: float = LINEAR_HEAD_WEIGHT_DECAY,
) -> torch.optim.AdamW:
    if linear_head_lr is None:
        linear_head_lr = lr * LINEAR_HEAD_LR_RATIO
    if not linear_head_lr < lr:
        raise ValueError("linear heads must learn more slowly than the rest of the model (PR-10.2)")
    groups = param_groups(model, linear_heads=linear_heads, weight_decay=weight_decay,
                          linear_head_weight_decay=linear_head_weight_decay, linear_head_lr=linear_head_lr)
    return torch.optim.AdamW(groups, lr=lr)


def fit_fixed_epochs(
    modules: Sequence[nn.Module],
    step: Callable[[], Tensor],
    optimizer: torch.optim.Optimizer,
    epochs: int = EPOCHS,
) -> list[float]:
    """Run exactly ``epochs`` full-batch updates and return the training loss of each."""
    if type(epochs) is not int or epochs < 1:
        raise ValueError("epochs must be a positive integer")
    for module in modules:
        module.train()
    losses: list[float] = []
    for _ in range(epochs):
        optimizer.zero_grad(set_to_none=True)
        loss = step()
        if not bool(torch.isfinite(loss)):
            raise FloatingPointError("non-finite training loss")
        torch.autograd.backward(loss)          # typed call; loss.backward() is untyped under mypy strict
        optimizer.step()
        losses.append(float(loss.detach()))
    return losses
