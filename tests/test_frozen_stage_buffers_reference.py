"""A frozen stage leaves the whole state of the layers it freezes as it was, buffers included.

The reference is the model's own initial state dict: every entry under a frozen layer, the
batch-norm running statistics and step counts among its parameters, equals its initial tensor
after the stage, while the statistics of a layer the stage trains move.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

pytest.importorskip("torch")
pytest.importorskip("torchvision")

from tests._frozen_stage_fixtures import (  # noqa: E402
    FREEZE_BACKBONE,
    opened,
    trained,
    unequal,
    weights_of,
)
from tests._training_values import stage  # noqa: E402

if TYPE_CHECKING:
    from pathlib import Path

    import torch

STATISTICS = ("running_mean", "running_var", "num_batches_tracked")
"""The name endings of a batch-norm layer's buffers."""


def _statistics(initial: dict[str, torch.Tensor], under: str) -> list[str]:
    """Return the names in ``initial`` of the batch-norm buffers under the module ``under``."""
    return [
        n
        for n in initial
        if n.startswith(f"{under}.") and n.endswith(STATISTICS)
    ]


def test_a_stage_freezing_the_backbone_returns_its_whole_state_unchanged(
    tmp_path: Path,
) -> None:
    """A stage freezing the backbone ends with every state entry of the backbone equal to its start.

    Parameters and buffers alike: the reference is the initial state dict built apart from the run.
    """
    ctx, initial = opened(tmp_path, [stage(FREEZE_BACKBONE)])
    backbone = [n for n in initial if n.startswith("backbone.")]
    assert backbone

    trained(ctx)
    after = weights_of(ctx.run_dir / "model_final.pt")

    assert unequal(backbone, after, initial) == []


def test_a_stage_freezing_the_first_stages_holds_their_statistics_alone(
    tmp_path: Path,
) -> None:
    """A stage freezing the stem and the first two returned stages holds theirs, not the last two.

    The ResNet-18 returns ``layer1`` to ``layer4`` and its stem is ``conv1`` and ``bn1``: the
    stem, ``layer1`` and ``layer2`` are what depth 2 freezes and ``layer3`` and ``layer4`` are
    what it leaves training. After the stage every statistic under the stem, ``layer1`` and
    ``layer2`` equals its initial tensor and every ``layer3`` and ``layer4`` statistic differs
    from its own.
    """
    ctx, initial = opened(tmp_path, [stage(2)])
    frozen = [
        n
        for under in ("bn1", "layer1", "layer2")
        for n in _statistics(initial, f"backbone.model.{under}")
    ]
    training = _statistics(initial, "backbone.model.layer3") + _statistics(
        initial, "backbone.model.layer4"
    )
    assert any(".bn1." in n for n in frozen)
    assert frozen and training

    trained(ctx)
    after = weights_of(ctx.run_dir / "model_final.pt")

    assert unequal(frozen, after, initial) == []
    assert unequal(training, after, initial) == training


def test_a_stage_unfreezing_the_backbone_lets_its_statistics_move_again(
    tmp_path: Path,
) -> None:
    """The backbone's statistics hold through a stage freezing it and all move in the next.

    Stage 0 freezes the backbone and stage 1 trains everything. The checkpoint ending stage 0
    holds every initial backbone statistic; the final weights, after stage 1, hold none of the
    statistics stage 0 ended with.
    """
    ctx, initial = opened(tmp_path, [stage(FREEZE_BACKBONE), stage(0)])
    statistics = _statistics(initial, "backbone")
    assert statistics

    run = trained(ctx)
    assert [m["stage"] for m in run.metrics_history] == [0, 1]
    ended_stage_0 = weights_of(ctx.run_dir / "checkpoint_epoch_1.pt")
    final = weights_of(ctx.run_dir / "model_final.pt")

    assert unequal(statistics, ended_stage_0, initial) == []
    assert unequal(statistics, final, ended_stage_0) == statistics
