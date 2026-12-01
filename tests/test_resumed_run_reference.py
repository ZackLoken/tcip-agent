"""A resumed run continues from its checkpoint, checked against a problem with a closed-form answer.

The problem is a one-weight quadratic bowl of curvature 1 under plain gradient descent at rate 1/2,
whose weight halves at every optimizer step: ``1 * (1 - 1 * 1/2) ** k`` after ``k`` steps. The run
takes one step an epoch, so the weight after epoch ``k`` is ``(1/2) ** k``, in float64 exactly.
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

EPOCHS = 4
"""The epochs the whole run takes."""
RESUMED_AT = 2
"""The epoch whose checkpoint the second run resumes from."""
RATE = 0.5
"""The gradient-descent rate, held constant across the epochs (see :func:`_config`)."""
CURVATURE = 1.0
"""The bowl's curvature, so a step multiplies the weight by ``1 - CURVATURE * RATE`` = 1/2."""
START = 1.0
"""The bowl's initial weight."""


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
        optimizer=sgd_optimizer(backbone_lr=RATE, head_lr=RATE, momentum=0.0),
        scheduler=schedule("cosine", horizon_epochs=EPOCHS, eta_min=RATE),
        batch_size=len(TRAIN_INTENSITIES),
        checkpoint_every_n_epochs=1,
    )


def _weight(path: Path) -> float:
    """Return the bowl's weight in the checkpoint at ``path``."""
    state = torch.load(path, map_location="cpu", weights_only=False)
    return float(state[STATE_DICT_KEY]["weight"])


def test_a_resumed_run_continues_from_the_weights_of_its_checkpoint(
    tmp_path: Path,
) -> None:
    """A run resumed at epoch 2 holds the halved weights of epochs 3 and 4, from its checkpoint.

    The first run's checkpoint at epoch 2 holds 1/4. The resumed run starts there: its epoch-3
    checkpoint holds 1/8 and its final weights 1/16. A resume that restarted from the initial
    weight of 1 would hold 1/2 after its first epoch.
    """
    config = _config(tmp_path)
    first = worker_run(tmp_path, config, experiment_id="first")
    at_resume = first / f"checkpoint_epoch_{RESUMED_AT}.pt"
    assert _weight(at_resume) == 1 / 4
    assert _weight(first / "model_final.pt") == 1 / 16

    resumed = opened_run(
        tmp_path, config, experiment_id="resumed", resume_from=str(at_resume)
    )
    run_directory(resumed)

    assert _weight(resumed / "checkpoint_epoch_3.pt") == 1 / 8
    assert _weight(resumed / "model_final.pt") == 1 / 16
    assert not (resumed / "checkpoint_epoch_2.pt").exists()


def test_a_resumed_run_takes_only_the_epochs_after_its_checkpoint(
    tmp_path: Path,
) -> None:
    """A run resumed at epoch 2 of 4 ends at epoch 4 having trained two epochs.

    Its record holds two metric rows, and its directory two periodic checkpoints, epochs 3 and 4.
    """
    config = _config(tmp_path)
    first = worker_run(tmp_path, config, experiment_id="first")
    at_resume = first / f"checkpoint_epoch_{RESUMED_AT}.pt"

    resumed = opened_run(
        tmp_path, config, experiment_id="resumed", resume_from=str(at_resume)
    )
    run = run_directory(resumed)

    assert run.status == "completed", run.status_error
    assert run.current_epoch == EPOCHS
    assert len(run.metrics_history) == EPOCHS - RESUMED_AT
    assert sorted(p.name for p in resumed.glob("checkpoint_epoch_*.pt")) == [
        "checkpoint_epoch_3.pt",
        "checkpoint_epoch_4.pt",
    ]
