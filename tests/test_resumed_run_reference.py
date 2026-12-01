"""A resumed run continues from its checkpoint, checked against a problem with a closed-form answer.

The problem is a one-weight quadratic bowl of curvature 1, so the gradient is the weight itself,
under gradient descent at rate 1/2 with momentum 1/2, one step an epoch. Worked by hand from weight
1 and a momentum buffer of 0, each step sets ``buffer = buffer / 2 + weight`` and then
``weight = weight - buffer / 2``:

    epoch 1: buffer 1,   weight 1 - 1/2 = 1/2
    epoch 2: buffer 1,   weight 1/2 - 1/2 = 0
    epoch 3: buffer 1/2, weight 0 - 1/4 = -1/4
    epoch 4: buffer 0,   weight -1/4 - 0 = -1/4

Every value is a dyadic fraction, so float64 holds each exactly. A run resumed from the epoch-2
checkpoint reaches epoch 3 at -1/4 only if it carries both the weight (0) and the momentum buffer
(1); one that lost the buffer would stay at 0.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")

from tcip_mcp.pipelines.model_build import STATE_DICT_KEY  # noqa: E402
from tcip_mcp.pipelines.training.subprocess_worker import (  # noqa: E402
    run_directory,
)
from tests._training_values import schedule, sgd_optimizer  # noqa: E402
from tests._verified_checkpoint_fixtures import (  # noqa: E402
    opened_run,
    worker_run,
)
from tests.tiny_trainer_fixtures import (  # noqa: E402
    QUADRATIC_BOWL,
    TRAIN_INTENSITIES,
    frames_data,
    regressor_config,
)

if TYPE_CHECKING:
    from pathlib import Path

    from tcip_mcp.pipelines.training.run_registry import TrainRun

EPOCHS = 4
"""The epochs the whole run takes."""
RESUMED_AT = 2
"""The epoch whose checkpoint the second run resumes from."""
RATE = 0.5
"""The gradient-descent rate, held constant across the epochs (see :func:`_config`)."""
MOMENTUM = 0.5
"""The momentum of the descent."""
CURVATURE = 1.0
"""The bowl's curvature, so the gradient at weight ``w`` is ``w``."""
START = 1.0
"""The bowl's initial weight."""
WEIGHT_AFTER_EPOCH = {1: 0.5, 2: 0.0, 3: -0.25, 4: -0.25}
"""The bowl's weight after each epoch, worked by hand in the module docstring."""


def _config(project: Path) -> dict:
    """Return a bowl run config over :data:`EPOCHS` epochs of one step each, saving every epoch.

    The six frames form one batch. The schedule is a cosine over the horizon with ``eta_min``
    equal to :data:`RATE`, which holds the rate at :data:`RATE` in every epoch.
    """
    return regressor_config(
        EPOCHS,
        data=frames_data(
            project / "ds",
            TRAIN_INTENSITIES,
            [2.0 * c for c in TRAIN_INTENSITIES],
        ),
        project=project,
        builder=QUADRATIC_BOWL,
        builder_kwargs={"init_weight": START, "curvature": CURVATURE},
        optimizer=sgd_optimizer(
            backbone_lr=RATE, head_lr=RATE, momentum=MOMENTUM
        ),
        scheduler=schedule("cosine", horizon_epochs=EPOCHS, eta_min=RATE),
        batch_size=len(TRAIN_INTENSITIES),
        checkpoint_every_n_epochs=1,
    )


def _weight(path: Path) -> float:
    """Return the bowl's weight in the checkpoint at ``path``."""
    state = torch.load(path, map_location="cpu", weights_only=False)
    return float(state[STATE_DICT_KEY]["weight"])


def _first_run(project: Path) -> Path:
    """Run the whole :data:`EPOCHS` epochs and return the run's directory."""
    return worker_run(project, _config(project), experiment_id="first")


def _resumed_run(project: Path, first: Path) -> tuple[Path, TrainRun]:
    """Return the directory and the run of a run resumed from ``first``'s epoch-2 checkpoint.

    The run is opened with that checkpoint as its ``resume_from`` and run through the child's
    entry; the epoch is :data:`RESUMED_AT`.
    """
    resumed = opened_run(
        project,
        _config(project),
        experiment_id="resumed",
        resume_from=str(first / f"checkpoint_epoch_{RESUMED_AT}.pt"),
    )
    return resumed, run_directory(resumed)


def test_an_uninterrupted_run_follows_the_closed_form_epoch_by_epoch(
    tmp_path: Path,
) -> None:
    """The uninterrupted run's checkpoint after each epoch holds the weight worked by hand.

    This is the reference the resumed run is held to: the bowl, the rate and the momentum
    reproduce the module docstring's sequence in the platform's own trainer.
    """
    first = _first_run(tmp_path)

    assert {
        epoch: _weight(first / f"checkpoint_epoch_{epoch}.pt")
        for epoch in WEIGHT_AFTER_EPOCH
    } == WEIGHT_AFTER_EPOCH


def test_a_resumed_run_continues_from_the_weights_and_momentum_of_its_checkpoint(
    tmp_path: Path,
) -> None:
    """A run resumed at epoch 2 holds the weights worked by hand for epochs 3 and 4.

    The resumed run's epoch-3 checkpoint holds -1/4 and its final weights -1/4, which needs the
    checkpoint's weight (0) and its momentum buffer (1). A resume restarting from the initial
    weight, or one dropping the buffer, would hold another value after epoch 3.
    """
    resumed, _run = _resumed_run(tmp_path, _first_run(tmp_path))

    assert _weight(resumed / "checkpoint_epoch_3.pt") == WEIGHT_AFTER_EPOCH[3]
    assert _weight(resumed / "model_final.pt") == WEIGHT_AFTER_EPOCH[EPOCHS]
    assert not (resumed / "checkpoint_epoch_2.pt").exists()


def test_a_resumed_run_takes_only_the_epochs_after_its_checkpoint(
    tmp_path: Path,
) -> None:
    """A run resumed at epoch 2 of 4 ends at epoch 4 having trained two epochs.

    Its record holds two metric rows, and its directory two periodic checkpoints, epochs 3 and 4.
    """
    resumed, run = _resumed_run(tmp_path, _first_run(tmp_path))

    assert run.status == "completed", run.status_error
    assert run.current_epoch == EPOCHS
    assert len(run.metrics_history) == EPOCHS - RESUMED_AT
    assert sorted(p.name for p in resumed.glob("checkpoint_epoch_*.pt")) == [
        "checkpoint_epoch_3.pt",
        "checkpoint_epoch_4.pt",
    ]
