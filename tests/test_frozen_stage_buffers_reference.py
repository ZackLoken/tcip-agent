"""A frozen stage leaves the whole state of the backbone it freezes as it was, buffers included.

The reference is the model's own initial state dict: every entry under the frozen backbone, the
batch-norm running statistics and step counts among its parameters, equals its initial tensor
after the stage.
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
