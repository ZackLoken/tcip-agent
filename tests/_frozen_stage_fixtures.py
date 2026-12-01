"""A tiny classifier run through the trainer, and the initial weights it starts from.

The run is built through the platform's own producers (the frame writer, the run opener and the
trainer); the initial weights are built apart from the training, seeded as the trainer seeds before
it builds, so a stage's result can be held against the state the run started from.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from tcip_mcp.pipelines.model_build import (
    STATE_DICT_KEY,
    build_from_model_source,
)
from tcip_mcp.pipelines.training.generic_trainer import set_seed, train
from tests._chain_fixtures import CLASSIFIER_SOURCE, training_config
from tests._training_values import (
    adamw_optimizer,
    drawn_split,
    evaluation_block,
)
from tests.tiny_trainer_fixtures import run_context, write_regression_dataset

if TYPE_CHECKING:
    from pathlib import Path

    from tcip_mcp.pipelines.training.envelope import TrainContext
    from tcip_mcp.pipelines.training.run_registry import TrainRun

FRAMES = 6
"""The training frames written: three batches of two at the config's batch size."""
SIDE = 32
"""The frames' side in pixels."""
FREEZE_BACKBONE = -1
"""The stage's ``freeze_to`` that freezes every stage of the backbone (``apply_stage_freeze``)."""


def classifier_config(tmp_path: Path, stages: list[dict]) -> dict:
    """Return a classifier run config over ``stages`` and :data:`FRAMES` frames under ``tmp_path``.

    The frames alternate bright and dark, labeled 0 and 1, with no validation side; the optimizer
    is AdamW with no weight decay, so a frozen parameter has no decay to move it either.
    """
    images_dir, csv_path = write_regression_dataset(
        tmp_path / "ds",
        [0.8 if i % 2 == 0 else 0.2 for i in range(FRAMES)],
        [i % 2 for i in range(FRAMES)],
        height=SIDE,
        width=SIDE,
    )
    return training_config(
        tmp_path,
        dict(CLASSIFIER_SOURCE),
        {
            "images_dir": str(images_dir),
            "labels_dir": str(csv_path),
            "split": drawn_split(val_ratio=0.0),
        },
        stages=stages,
        optimizer=adamw_optimizer(
            backbone_lr=1e-3, head_lr=1e-3, weight_decay=0
        ),
        evaluation=evaluation_block(selection_metric="loss"),
    )


def opened(
    tmp_path: Path, stages: list[dict]
) -> tuple[TrainContext, dict[str, torch.Tensor]]:
    """Return the context of a run over ``stages`` and the initial weights its trainer will build.

    The weights are built from the run's own recorded layout, dims and geometry after the seeding
    the trainer does first, apart from the training: they are the state the run starts from.
    """
    ctx = run_context(tmp_path, classifier_config(tmp_path, stages))
    spec = ctx.run.spec
    set_seed(spec.seed, deterministic=spec.deterministic)
    model = build_from_model_source(
        spec.model_source,
        ctx.run.layout,
        ctx.run.evaluation_arguments["dims"],
        ctx.run.geometry,
    )
    return ctx, {
        name: tensor.detach().clone()
        for name, tensor in model.state_dict().items()
    }


def trained(ctx: TrainContext) -> TrainRun:
    """Train ``ctx``'s run through the trainer and return it; refuse a run that did not complete."""
    run = train(ctx.run, ctx.train_loader, val_loader=None)
    assert run.status == "completed", run.status_error
    return run


def weights_of(path: Path) -> dict[str, torch.Tensor]:
    """Return the state dict of the checkpoint at ``path``."""
    return torch.load(path, map_location="cpu", weights_only=False)[
        STATE_DICT_KEY
    ]


def unequal(
    names: list[str],
    after: dict[str, torch.Tensor],
    initial: dict[str, torch.Tensor],
) -> list[str]:
    """Return the names of ``names`` whose tensor in ``after`` is not equal to its ``initial``."""
    return [n for n in names if not torch.equal(after[n], initial[n])]
