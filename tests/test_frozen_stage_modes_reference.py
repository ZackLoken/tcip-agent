"""A frozen normalization layer normalizes with what it holds, and a frozen dropout still drops.

The reference is the same seeded steps over the same architecture with no wrapper at all, frozen
by ``requires_grad`` with each frozen normalization layer put in evaluation mode after every
``train()``: a model whose stages each hold a convolution, a normalization layer tracking running
statistics and a dropout, frozen whole and then released through ``apply_stage_freeze``, ends in
exactly the reference's state, and every dropout is in training mode while each stage runs.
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
STAGES = [-1, 0]
"""The stages run: the whole backbone frozen, then nothing."""
STEPS = 3
"""The optimizer steps each stage takes."""
RATE = 0.5
"""Every stage's dropout rate."""


def _batch_norm(width: int) -> nn.Module:
    return nn.BatchNorm2d(width)


def _instance_norm(width: int) -> nn.Module:
    return nn.InstanceNorm2d(width, affine=True, track_running_stats=True)


class _Stages(nn.Module):
    """Four stages, each a padded 3x3 convolution, the normalization ``norm`` builds and a dropout.

    Its forward returns every stage's output, finest first.
    """

    def __init__(self, norm: Callable[[int], nn.Module]) -> None:
        super().__init__()
        self.stages = nn.ModuleList(
            nn.Sequential(
                nn.Conv2d(a, b, 3, padding=1), norm(b), nn.Dropout(RATE)
            )
            for a, b in zip(WIDTHS[:-1], WIDTHS[1:], strict=True)
        )

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        out = []
        for stage in self.stages:
            x = stage(x)
            out.append(x)
        return out


class _Wrapped(nn.Module):
    """:class:`_Stages` in a ``BackboneWrapper`` under a linear head, frozen by the wrapper."""

    def __init__(self, norm: Callable[[int], nn.Module]) -> None:
        super().__init__()
        self.backbone = BackboneWrapper(_Stages(norm), WIDTHS[1:])
        self.head = nn.Linear(WIDTHS[-1], 1)

    def freeze_backbone(self, stage: int) -> None:
        self.backbone.freeze_to(stage)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.backbone(x)["s3"].mean((2, 3)))

    def hold(self) -> None:
        """Do nothing: the wrapper holds its own frozen layers."""


class _Reference(nn.Module):
    """:class:`_Stages` under a linear head with no wrapper, frozen by ``requires_grad``.

    Built under the same seed it holds :class:`_Wrapped`'s initial weights, its modules made in
    the same order. :meth:`hold` puts the normalization layer of each frozen stage in evaluation
    mode, the dropouts left as they are.
    """

    def __init__(self, norm: Callable[[int], nn.Module]) -> None:
        super().__init__()
        self.backbone = _Stages(norm)
        self.head = nn.Linear(WIDTHS[-1], 1)
        self.frozen = 0

    def freeze_backbone(self, stage: int) -> None:
        stages = self.backbone.stages
        self.frozen = len(stages) if stage < 0 else stage
        for i, module in enumerate(stages):
            for p in module.parameters():
                p.requires_grad = i >= self.frozen

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.backbone(x)[-1].mean((2, 3)))

    def hold(self) -> None:
        """Put the normalization layer, entry 1, of each frozen stage in evaluation mode."""
        for module in list(self.backbone.stages)[: self.frozen]:
            module[1].eval()


def _trained[M: (_Wrapped, _Reference)](
    model: M,
    freeze: Callable[[M, int], object],
) -> tuple[dict[str, torch.Tensor], list[list[bool]]]:
    """Train ``model`` over :data:`STAGES`, each frozen by ``freeze``.

    Each stage takes :data:`STEPS` SGD steps on one seeded batch, the model put in training mode
    before every step as a train loop does, then held by its own ``hold``. Returns the final state
    dict and, for each stage, the training mode of every dropout in the backbone during its last
    step.
    """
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
            model.hold()
            optimizer.zero_grad()
            nn.functional.mse_loss(model(x), y).backward()
            optimizer.step()
        modes.append([d.training for d in dropouts])
    return model.state_dict(), modes


def _seeded[M: nn.Module](build: Callable[[], M]) -> M:
    """Return the model ``build`` makes after seeding torch with 0."""
    torch.manual_seed(0)
    return build()


def _by_requires_grad(model: _Reference, stage: int) -> None:
    """Freeze ``model`` at ``stage`` through its own ``freeze_backbone``, nothing else."""
    model.freeze_backbone(stage)


@pytest.mark.parametrize(
    "norm",
    [_batch_norm, _instance_norm],
    ids=["batch_norm", "instance_norm_tracking"],
)
def test_a_frozen_norm_holds_its_statistics_and_a_frozen_dropout_still_drops(
    norm: Callable[[int], nn.Module],
) -> None:
    """A model frozen through the platform ends where the held reference ends it.

    The model is frozen whole, then released, through ``apply_stage_freeze``; its final state
    equals, entry for entry, the state the same seeded steps give the unwrapped model frozen by
    ``requires_grad`` with its frozen normalization layers in evaluation mode, and every dropout
    is in training mode throughout.
    """
    state, modes = _trained(
        _seeded(lambda: _Wrapped(norm)), apply_stage_freeze
    )
    reference, _ = _trained(
        _seeded(lambda: _Reference(norm)), _by_requires_grad
    )

    assert modes == [[True] * (len(WIDTHS) - 1)] * len(STAGES)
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
