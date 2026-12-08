"""Task 4.3.2: regularisation and the fixed epoch budget (PR-3.8, PR-10.2, PR-10.5, D-064).

AdamW with decoupled decay: model weights at ``weight_decay``, every bias at 0, and
the linear heads' weights (AR head 4.2.4a, decomposition head 4.2.5a) at a strictly
lower decay, with the whole head at a lower learning rate, so the OLS start stays the
default. A head may live inside the model; its parameters move to the head groups only
if the caller lists it in ``linear_heads`` (an unlisted head gets the model's decay and
lr). The loop takes no validation data and no loss-driven scheduler, so early stopping
is not possible. Defaults are D-064's frozen starting values; only lr, width, dropout
and λ are tuned (D-051). ``DROPOUT`` is the value callers pass to both ``RGATStack``
and ``MLPDecoder``, whose own defaults stay 0 like the R-GAT's.
"""
from __future__ import annotations

import math
from collections.abc import Callable, Sequence

import torch
from torch import Tensor, nn


class TrainingDivergence(FloatingPointError):
    """A non-finite loss or gradient at a specific epoch; the last step is not applied."""

    epoch: int
    losses: tuple[float, ...]

    def __init__(self, message: str, epoch: int, losses: Sequence[float] = ()) -> None:
        super().__init__(message)
        self.epoch = epoch
        self.losses = tuple(losses)

DROPOUT = 0.1
LEARNING_RATE = 3e-3
LINEAR_HEAD_LR_RATIO = 0.1          # frozen as a ratio so a tuned lr cannot invert PR-10.2's ordering
WEIGHT_DECAY = 1e-1
LINEAR_HEAD_WEIGHT_DECAY = 1e-2
EPOCHS = 20                         # D-066: 300 let g interpolate noise and lose to the nested OLS


def _check_rate(name: str, value: float, *, positive: bool) -> None:
    # AdamW validates only its own defaults, never per-group overrides, so check here.
    if not math.isfinite(value) or value < 0 or (positive and value == 0):
        raise ValueError(f"{name} must be finite and {'positive' if positive else 'non-negative'}")


def param_groups(
    model: nn.Module,
    *,
    linear_heads: Sequence[nn.Module] = (),
    lr: float = LEARNING_RATE,
    linear_head_lr: float | None = None,
    weight_decay: float = WEIGHT_DECAY,
    linear_head_weight_decay: float = LINEAR_HEAD_WEIGHT_DECAY,
) -> list[dict[str, object]]:
    """AdamW groups; every group carries its lr, so the head ordering holds however the optimizer is built.

    A parameter is a bias, and never decays, when its name ends in ``bias``; a linear head
    must register its intercept under such a name.
    """
    if linear_head_lr is None:
        linear_head_lr = lr * LINEAR_HEAD_LR_RATIO
    _check_rate("lr", lr, positive=True)
    _check_rate("linear_head_lr", linear_head_lr, positive=True)
    _check_rate("weight_decay", weight_decay, positive=False)
    _check_rate("linear_head_weight_decay", linear_head_weight_decay, positive=False)
    named_head = [(name, p) for head in linear_heads for name, p in head.named_parameters()]
    head_params = [p for _, p in named_head]
    head_ids = {id(p) for p in head_params}
    if len(head_ids) != len(head_params):
        raise ValueError("a linear-head parameter appears twice")
    if head_params and not linear_head_weight_decay < weight_decay:
        raise ValueError("linear heads must decay less than the rest of the model (PR-10.2)")
    if head_params and not linear_head_lr < lr:
        raise ValueError("linear heads must learn more slowly than the rest of the model (PR-10.2)")
    decay: list[nn.Parameter] = []
    no_decay: list[nn.Parameter] = []
    for name, parameter in model.named_parameters():
        if id(parameter) in head_ids:
            continue                                  # a head registered on the model: head group only
        (no_decay if name.endswith("bias") else decay).append(parameter)
    groups: list[dict[str, object]] = [
        {"params": decay, "weight_decay": weight_decay, "lr": lr},
        {"params": no_decay, "weight_decay": 0.0, "lr": lr},
    ]
    if head_params:
        groups += [
            {"params": [p for name, p in named_head if not name.endswith("bias")],
             "weight_decay": linear_head_weight_decay, "lr": linear_head_lr},
            {"params": [p for name, p in named_head if name.endswith("bias")],
             "weight_decay": 0.0, "lr": linear_head_lr},
        ]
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
    groups = param_groups(model, linear_heads=linear_heads, lr=lr, linear_head_lr=linear_head_lr,
                          weight_decay=weight_decay, linear_head_weight_decay=linear_head_weight_decay)
    return torch.optim.AdamW(groups, lr=lr)


def fit_fixed_epochs(
    modules: Sequence[nn.Module],
    step: Callable[[], Tensor],
    optimizer: torch.optim.Optimizer,
    epochs: int = EPOCHS,
    *,
    checkpoints: tuple[int, ...] = (),
    on_checkpoint: Callable[[int], None] | None = None,
) -> list[float]:
    """Run exactly ``epochs`` full-batch updates and return the training loss of each.

    Modules are left in training mode; call ``eval()`` before predicting. A non-finite
    loss or gradient raises before the optimizer steps, so the weights are never corrupted.

    ``checkpoints`` is a strictly ascending tuple whose last value equals ``epochs``.
    After the step that completes epoch ``k`` for each ``k`` in that tuple, the loop
    calls ``on_checkpoint(k)`` and then puts every module back in train mode. An empty
    tuple is today's loop: no callback.
    """
    if type(epochs) is not int or epochs < 1:
        raise ValueError("epochs must be a positive integer")
    if checkpoints:
        if any(type(k) is not int for k in checkpoints):
            raise ValueError("checkpoints must be integers")
        if checkpoints != tuple(sorted(checkpoints)) or len(set(checkpoints)) != len(checkpoints):
            raise ValueError("checkpoints must be strictly ascending")
        if checkpoints[0] < 1:
            raise ValueError("checkpoints must be positive")
        if checkpoints[-1] != epochs:
            raise ValueError("the last checkpoint must equal epochs")
    marked = set(checkpoints)
    for module in modules:
        module.train()
    losses: list[float] = []
    for completed in range(1, epochs + 1):
        optimizer.zero_grad(set_to_none=True)
        loss = step()
        if loss.requires_grad:
            torch.autograd.backward(loss)      # typed call; loss.backward() is untyped under mypy strict
        grads = [p.grad for group in optimizer.param_groups for p in group["params"] if p.grad is not None]
        loss_value = loss.detach().to(torch.float64).reshape(())
        loss_finite = torch.isfinite(loss_value).to(torch.float64)
        grads_finite = (
            torch.stack([torch.isfinite(grad).all() for grad in grads]).all().to(
                device=loss_value.device, dtype=torch.float64,
            )
            if grads
            else torch.ones_like(loss_value)
        )
        # Single device->host sync per epoch: loss value plus both finiteness flags together.
        epoch_loss, loss_ok, grads_ok = torch.stack((loss_value, loss_finite, grads_finite)).tolist()
        if not loss_ok:
            optimizer.zero_grad(set_to_none=True)  # match main: backward never left grads on a non-finite loss
            raise TrainingDivergence("non-finite training loss", completed, losses)
        if not loss.requires_grad:
            # Deferred past the finiteness check so a gradless finite loss keeps main's exact RuntimeError.
            torch.autograd.backward(loss)
        if not grads_ok:
            raise TrainingDivergence("non-finite training gradient", completed, losses)
        optimizer.step()
        losses.append(float(epoch_loss))
        if completed in marked and on_checkpoint is not None:
            on_checkpoint(completed)
            for module in modules:
                module.train()
    return losses
