"""The uncertainty scorer refuses a detector pass whose output carries no scores."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

if TYPE_CHECKING:
    from pathlib import Path

pytest.importorskip("torch")
from tcip_mcp.pipelines.active_learning.scorer import UncertaintyScorer  # noqa: E402
from tests._producer_fixtures import write_image  # noqa: E402
from tests.scorer_models import scorer_model_source  # noqa: E402


def test_a_detection_output_with_no_scores_refuses_rather_than_ranking_as_certain(
    tmp_path: Path,
) -> None:
    """A detector answering boxes and no ``scores`` is refused naming the key, never ranked 0.0.

    The scorer reads the detections of a pass prepared at the sample floor over the registered
    checkpoint, whose own predictor it is handed.
    """
    from tcip_mcp.model_registry import load_registered_checkpoint
    from tcip_mcp.pipelines.execution import Stated, prepare
    from tests._training_values import RATIONALE
    from tests._verified_checkpoint_fixtures import (
        SAMPLE_CONF,
        registered_checkpoint,
    )

    image = write_image(tmp_path / "a.png", (64, 64), (100, 100, 100))
    checkpoint = registered_checkpoint(
        tmp_path,
        model_source=scorer_model_source("build_scoreless", "detection"),
    )
    prepared = prepare(
        load_registered_checkpoint(checkpoint, project=tmp_path),
        Stated(tile=False, conf=SAMPLE_CONF, rationale=RATIONALE),
    )
    ran = prepared.runnable()

    with pytest.raises(KeyError, match="scores"):
        UncertaintyScorer(task="detection").score(
            [image], [], prepared.predictor, ran.predict
        )
