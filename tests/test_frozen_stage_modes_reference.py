"""A stage freeze changes nothing a frozen layer computes beyond holding its state.

The reference is the same seeded steps over the same architecture with no wrapper at all, its
stages frozen by ``requires_grad`` alone: a model of convolutions, with dropout or without,
frozen whole, then in part, then released through ``apply_stage_freeze``, ends in exactly the
reference's state, and a dropout in a frozen stage is in training mode while the stage runs.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

pytest.importorskip("torch")

import torch  # noqa: E402
from torch import nn  # noqa: E402

from tcip_mcp.pipelines.components.backbones import BackboneWrapper  # noqa: E402
from tcip_mcp.pipelines.training.generic_trainer import (  # noqa: E402
    apply_stage_freeze,
)

if TYPE_CHECKING:
    from collections.abc import Callable

WIDTHS = [3, 8, 8, 8, 8]
"""The input bands, then each of the four stages' output channels."""
STAGES = [-1, 2, 0]
"""The stages run: the whole backbone frozen, then its first two stages, then nothing."""
STEPS = 3
"""The optimizer steps each stage takes."""


class _Stages(nn.Module):
    """Four stages of a padded 3x3 convolution and, at a nonzero rate, a dropout at that rate.

    Its forward returns every stage's output, finest first.
    """

    def __init__(self, rates: list[float]) -> None:
        super().__init__()
        self.stages = nn.ModuleList(
            nn.Sequential(
                nn.Conv2d(a, b, 3, padding=1),
                nn.Dropout(rate) if rate else nn.Identity(),
            )
            for a, b, rate in zip(WIDTHS[:-1], WIDTHS[1:], rates, strict=True)
        )

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        out = []
        for stage in self.stages:
            x = stage(x)
            out.append(x)
        return out


class _Wrapped(nn.Module):
    """:class:`_Stages` in a ``BackboneWrapper`` under a linear head, frozen by the wrapper."""

    def __init__(self, rates: list[float]) -> None:
        super().__init__()
        self.backbone = BackboneWrapper(_Stages(rates), WIDTHS[1:])
        self.head = nn.Linear(WIDTHS[-1], 1)

    def freeze_backbone(self, stage: int) -> None:
        self.backbone.freeze_to(stage)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.backbone(x)["s3"].mean((2, 3)))


class _Reference(nn.Module):
    """:class:`_Stages` under a linear head with no wrapper, frozen by ``requires_grad`` alone.

    Built under the same seed it holds :class:`_Wrapped`'s initial weights, its modules made in
    the same order.
    """

    def __init__(self, rates: list[float]) -> None:
        super().__init__()
        self.backbone = _Stages(rates)
        self.head = nn.Linear(WIDTHS[-1], 1)

    def freeze_backbone(self, stage: int) -> None:
        stages = self.backbone.stages
        frozen = len(stages) if stage < 0 else stage
        for i, module in enumerate(stages):
            for p in module.parameters():
                p.requires_grad = i >= frozen

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.backbone(x)[-1].mean((2, 3)))


def _trained(
    build: Callable[[], nn.Module],
    freeze: Callable[[nn.Module, int], object],
) -> tuple[dict[str, torch.Tensor], list[list[bool]]]:
    """Train the model ``build`` makes over :data:`STAGES`, each frozen by ``freeze``.

    Each stage takes :data:`STEPS` SGD steps on one seeded batch, the model put in training mode
    before every step as a train loop does. Returns the final state dict and, for each stage, the
    training mode of every dropout in the backbone during its last step.
    """
    torch.manual_seed(0)
    model = build()
    x, y = torch.rand(4, WIDTHS[0], 8, 8), torch.rand(4, 1)
    dropouts = [m for m in model.modules() if isinstance(m, nn.Dropout)]
    modes = []
    for stage in STAGES:
        freeze(model, stage)
        optimizer = torch.optim.SGD(
            [p for p in model.parameters() if p.requires_grad], lr=0.1
        )
        for _ in range(STEPS):
            model.train()
            optimizer.zero_grad()
            nn.functional.mse_loss(model(x), y).backward()
            optimizer.step()
        modes.append([d.training for d in dropouts])
    return model.state_dict(), modes


def _by_requires_grad(model: nn.Module, stage: int) -> None:
    """Freeze ``model`` at ``stage`` through its own ``freeze_backbone``, nothing else."""
    model.freeze_backbone(stage)  # type: ignore[operator]


@pytest.mark.parametrize(
    "rates",
    [[0.5, 0.5, 0.5, 0.5], [0.0, 0.0, 0.0, 0.0]],
    ids=["dropout_in_every_stage", "no_normalization_and_no_dropout"],
)
def test_a_frozen_stage_computes_what_a_requires_grad_freeze_computes(
    rates: list[float],
) -> None:
    """A model frozen through the platform ends where a ``requires_grad`` freeze ends it.

    The model, with dropout in every stage or with none, is frozen whole, then in its first two
    stages, then released, through ``apply_stage_freeze``; its final state equals, entry for
    entry, the state the same seeded steps give the unwrapped model frozen by ``requires_grad``
    alone, and every dropout is in training mode throughout.
    """
    state, modes = _trained(lambda: _Wrapped(rates), apply_stage_freeze)
    reference, _ = _trained(lambda: _Reference(rates), _by_requires_grad)

    assert modes == [[True] * sum(r > 0 for r in rates)] * len(STAGES)
    assert list(state) == [
        name.replace("backbone.", "backbone.model.", 1)
        if name.startswith("backbone.")
        else name
        for name in reference
    ]
    assert all(
        torch.equal(after, expected)
        for after, expected in zip(
            state.values(), reference.values(), strict=True
        )
    )
