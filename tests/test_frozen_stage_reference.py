"""A frozen stage leaves the parameters it freezes exactly as they were, against a reference.

The reference is the model's own initial weights: a stage that freezes the backbone must hand back,
tensor for tensor, the backbone parameters it started from, and the head it leaves trainable must
have moved.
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


def _parameters(initial: dict[str, torch.Tensor], under: str) -> list[str]:
    """Return the names in ``initial`` of the weights and biases under the module ``under``.

    Batch-norm running statistics and step counts are buffers, never parameters, so they are left
    out.
    """
    return [
        n
        for n, t in initial.items()
        if n.startswith(f"{under}.")
        and t.is_floating_point()
        and not n.endswith(("running_mean", "running_var"))
    ]


def test_a_stage_freezing_the_backbone_returns_its_parameters_unchanged(
    tmp_path: Path,
) -> None:
    """A stage freezing the backbone ends with every backbone parameter equal to its start.

    The reference is the initial weights built apart from the run: each backbone parameter after
    the stage equals its initial tensor, and the head the stage leaves trainable differs from its
    own.
    """
    ctx, initial = opened(tmp_path, [stage(FREEZE_BACKBONE)])
    backbone = _parameters(initial, "backbone")
    heads = _parameters(initial, "heads")
    assert backbone and heads

    trained(ctx)
    after = weights_of(ctx.run_dir / "model_final.pt")

    assert unequal(backbone, after, initial) == []
    assert unequal(heads, after, initial)


def test_each_stage_of_a_progressive_unfreeze_holds_what_it_froze(
    tmp_path: Path,
) -> None:
    """The backbone is initial at the end of a stage that froze it and moved once a stage trains it.

    Stage 0 freezes the backbone and stage 1 trains everything. The checkpoint ending stage 0
    holds the initial backbone parameters; the final weights, after stage 1, hold a backbone that
    moved.
    """
    ctx, initial = opened(tmp_path, [stage(FREEZE_BACKBONE), stage(0)])
    backbone = _parameters(initial, "backbone")

    run = trained(ctx)
    assert [m["stage"] for m in run.metrics_history] == [0, 1]
    ended_stage_0 = weights_of(ctx.run_dir / "checkpoint_epoch_1.pt")
    final = weights_of(ctx.run_dir / "model_final.pt")

    assert unequal(backbone, ended_stage_0, initial) == []
    assert unequal(backbone, final, initial)
