"""The review queue's detection floor: where a detector's ranking reads its detections from.

A detector ranked by a scorer that reads detections is scored from the detections of an untiled
pass at the floor the call states, each frame capped at the object density its checkpoint
recorded, and the queue answers that pass's execution record; every other checkpoint and scorer
reads the predictor alone, and a floor stated where it governs nothing is refused.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest

from tcip_mcp.dataset_layout import UNDATED_BUCKET, image_dir
from tcip_mcp.tools.feedback_tools import ReviewQueue, prioritize_review_queue
from tests._producer_fixtures import write_image
from tests._training_values import RATIONALE
from tests.scorer_models import BRIGHTNESS, KNOWN_SCORES, scorer_model_source

if TYPE_CHECKING:
    from tcip_mcp.pipelines.active_learning.scorer import Detections
    from tcip_mcp.pipelines.data.band_groups import BandGroupRef
    from tcip_mcp.pipelines.inference.generic_predictor import (
        GenericPredictor,
    )
    from tcip_mcp.workspace import BoundProject

pytest.importorskip("torch")

UNCERTAINTY = {"name": "uncertainty"}
"""The uncertainty scorer's block, which states no value."""

DIVERSITY = {"name": "diversity"}
"""The diversity scorer's block, which states no value."""

FRAMES = {"bright": (64, 50), "mid": (64, 100), "dark": (64, 48)}
"""Each candidate's ``(width, height)``, by the brightness :data:`KNOWN_SCORES` keys: sample
sizes whose caps, at one object per 64 x 48 pixels, are 2, 3 and 1 or 2."""

TRAINED_DENSITY = 1 / (64 * 48)
"""The object density a run over ``detection_images``' frames records: one box per 64 x 48
frame (``tests._verified_checkpoint_fixtures.detection_images``)."""

CAPS = {"bright": 2, "mid": 3}
"""The cap of each frame of :data:`FRAMES` that detects, worked by hand: the ceiling of
:data:`TRAINED_DENSITY` times its pixels, 3200 / 3072 and 6400 / 3072."""

OUT_OF_BOUNDS = "conf\n  Input should be less than or equal to 1"
"""The statement's own refusal of a conf above 1 (``execution.Stated``), as pydantic words it."""

FLOAT32 = 1e-6
"""The tolerance a detection score read back from a float32 tensor holds to its decimal value."""


def _capture(where: Path) -> Path:
    """Write one gray frame per :data:`FRAMES` entry, at its brightness; return the directory."""
    images = image_dir(where, UNDATED_BUCKET)
    for brightness, size in FRAMES.items():
        level = BRIGHTNESS[brightness]
        write_image(images / f"{brightness}.png", size, (level, level, level))
    return images


def _known_detector(project: Path) -> str:
    """Return the registered checkpoint of ``scorer_models.KnownScoresDetector`` in ``project``."""
    from tests._verified_checkpoint_fixtures import registered_checkpoint

    return registered_checkpoint(
        project,
        model_source=scorer_model_source("build_known_scores", "detection"),
    )


def _ranked(
    project: Path,
    checkpoint: str,
    images: Path,
    *,
    scorer: dict,
    conf: float | None,
    subject: str | None = None,
) -> ReviewQueue | dict[str, str]:
    """Rank ``images`` under ``checkpoint`` through ``prioritize_review_queue``."""
    from tcip_mcp.pipelines.active_learning import ScorerSpec

    return prioritize_review_queue(
        project,
        checkpoint,
        str(images),
        scorer=ScorerSpec.model_validate(scorer),
        budget=10,
        rationale=RATIONALE,
        conf=conf,
        subject=subject,
    )


def _by_hand(conf: float) -> dict[str, float]:
    """Return each frame's uncertainty at the floor ``conf``, worked from :data:`KNOWN_SCORES`.

    A frame keeps the offered scores at or above ``conf``, highest first, at most its
    :data:`CAPS`; its uncertainty is one minus their mean, 0.0 when it keeps none.
    """
    worked = {}
    for brightness in FRAMES:
        kept = sorted(
            (s for s in KNOWN_SCORES[brightness] if s >= conf), reverse=True
        )[: CAPS.get(brightness, 0)]
        worked[f"{brightness}.png"] = (
            1.0 - sum(kept) / len(kept) if kept else 0.0
        )
    return worked


def test_a_detector_is_ranked_from_a_pass_at_the_stated_floor_and_its_frames_caps(
    tmp_path: Path,
) -> None:
    """Each frame's score is one minus the mean of the detections a pass at the floor keeps.

    At 0.1 the bright frame offers three detections above the floor and keeps its cap's two
    (0.25, not the 0.4333 of all three), the mid one keeps both (0.6), and the dark one has none
    (0.0); at 0.7 only the bright frame's 0.9 is kept (0.1). The model's builder left a floor of
    0.95 and a cap of one, which neither ranking reads. The queue answers the pass's record: the
    stated floor and the density the checkpoint recorded.
    """
    from tcip_mcp.model_registry import load_registered_checkpoint

    images = _capture(tmp_path / "data")
    checkpoint = _known_detector(tmp_path)
    density = load_registered_checkpoint(
        checkpoint, project=tmp_path
    ).geometry.object_density
    assert density == pytest.approx(TRAINED_DENSITY)
    assert _by_hand(0.1) == pytest.approx(
        {"bright.png": 0.25, "mid.png": 0.6, "dark.png": 0.0}
    )
    assert _by_hand(0.7) == pytest.approx(
        {"bright.png": 0.1, "mid.png": 0.0, "dark.png": 0.0}
    )

    for conf in (0.1, 0.7, 0.1):
        ranked = _ranked(
            tmp_path, checkpoint, images, scorer=UNCERTAINTY, conf=conf
        )

        assert isinstance(ranked, ReviewQueue), ranked
        assert {e.image: e.score for e in ranked.queue} == pytest.approx(
            _by_hand(conf), abs=FLOAT32
        )
        scores = [e.score for e in ranked.queue]
        assert scores == sorted(scores, reverse=True)
        assert ranked.execution is not None
        assert (ranked.execution.conf, ranked.execution.density) == (
            conf,
            density,
        )
        assert (ranked.execution.masks, ranked.execution.tiled) == (
            False,
            False,
        )


def test_each_row_of_the_routing_answers_through_the_door(
    tmp_path: Path,
) -> None:
    """A detector, by whether its scorer reads detections and whether a floor is stated.

    Reading detections with no floor is refused by the pass's own sentence for a detector
    stating no conf; a floor out of the statement's bounds is refused naming conf; a scorer
    reading none ranks with no floor and no pass, and stating a floor for it is refused naming
    the scorer and what to do instead.
    """
    images = _capture(tmp_path / "data")
    checkpoint = _known_detector(tmp_path)

    unstated = _ranked(
        tmp_path, checkpoint, images, scorer=UNCERTAINTY, conf=None
    )
    out_of_bounds = _ranked(
        tmp_path, checkpoint, images, scorer=UNCERTAINTY, conf=1.5
    )
    ignored = _ranked(tmp_path, checkpoint, images, scorer=DIVERSITY, conf=0.5)

    assert isinstance(unstated, dict)
    assert "states no conf" in unstated["error"], unstated
    assert isinstance(out_of_bounds, dict)
    assert OUT_OF_BOUNDS in out_of_bounds["error"], out_of_bounds
    assert isinstance(ignored, dict)
    assert "'diversity' reads no detection score" in ignored["error"], ignored
    assert "State conf null" in ignored["error"]


def test_a_scorer_reading_no_detections_ranks_a_detector_with_no_floor_and_no_pass(
    tmp_path: Path,
) -> None:
    """The diversity scorer ranks a detector's candidates against its finished image, no pass.

    The capture holds finished and unfinished frames; with no floor stated the queue ranks the
    unfinished ones and answers no execution record. This is the legitimate counterpart of the
    refusal of a floor stated for it.
    """
    from tests._producer_fixtures import label_image, mark_complete

    images = _capture(tmp_path / "data")
    finished = images / "dark.png"
    label_image(finished, [], *FRAMES["dark"])
    mark_complete(finished, "bud", project=tmp_path)
    checkpoint = _known_detector(tmp_path)

    ranked = _ranked(
        tmp_path,
        checkpoint,
        images,
        scorer=DIVERSITY,
        conf=None,
        subject="bud",
    )

    assert isinstance(ranked, ReviewQueue), ranked
    assert sorted(e.image for e in ranked.queue) == ["bright.png", "mid.png"]
    assert ranked.reviewed_skipped == 1
    assert ranked.execution is None


def test_a_head_ranks_with_no_floor_and_refuses_one_by_the_pass_s_sentence(
    tmp_path: Path,
) -> None:
    """A classifier reads its predictor alone, whichever scorer; a stated floor is refused.

    With no floor the uncertainty scorer ranks every frame and answers no execution record;
    with one, the uncertainty and diversity scorers alike are refused by the pass's sentence for
    a head stated a confidence threshold.
    """
    from tests._verified_checkpoint_fixtures import registered_checkpoint

    images = _capture(tmp_path / "data")
    checkpoint = registered_checkpoint(
        tmp_path,
        model_source=scorer_model_source(
            "build_quarter_classifier", "classification"
        ),
    )

    ranked = _ranked(
        tmp_path, checkpoint, images, scorer=UNCERTAINTY, conf=None
    )
    refused = [
        _ranked(tmp_path, checkpoint, images, scorer=scorer, conf=0.5)
        for scorer in (UNCERTAINTY, DIVERSITY)
    ]

    assert isinstance(ranked, ReviewQueue), ranked
    assert len(ranked.queue) == len(FRAMES)
    assert ranked.execution is None
    for refusal in refused:
        assert isinstance(refusal, dict), refusal
        governs = "a confidence threshold governs a detector's boxes"
        assert governs in refusal["error"], refusal


def test_a_detector_exposing_no_knob_is_refused_naming_it(
    tmp_path: Path,
) -> None:
    """A detector exposing no operating-point knob is refused naming ``score_thresh``."""
    from tests._chain_fixtures import BARE_NO_KNOB_DETECTOR, BUILT_DETECTOR
    from tests._verified_checkpoint_fixtures import registered_checkpoint

    images = _capture(tmp_path / "data")
    checkpoint = registered_checkpoint(
        tmp_path,
        model_source={**BUILT_DETECTOR, "builder": BARE_NO_KNOB_DETECTOR},
    )

    refused = _ranked(
        tmp_path, checkpoint, images, scorer=UNCERTAINTY, conf=0.5
    )

    assert isinstance(refused, dict), refused
    assert "exposes no score_thresh" in refused["error"]


def test_a_capture_with_no_candidate_left_answers_the_same_refusals_and_its_record(
    tmp_path: Path,
) -> None:
    """With every frame finished, each refusal still answers, and a valid call its record.

    No floor for the uncertainty scorer, a floor out of bounds, a floor for the diversity
    scorer, a detector exposing no knob and a floor for a classifier are each refused as over
    candidates; the valid call answers an empty queue with the pass's record at its floor.
    """
    from tests._chain_fixtures import BARE_NO_KNOB_DETECTOR, BUILT_DETECTOR
    from tests._producer_fixtures import label_image, mark_complete
    from tests._verified_checkpoint_fixtures import registered_checkpoint

    images = _capture(tmp_path / "data")
    for brightness, size in FRAMES.items():
        label_image(images / f"{brightness}.png", [], *size)
        mark_complete(images / f"{brightness}.png", "bud", project=tmp_path)
    checkpoint = _known_detector(tmp_path)
    knobless = registered_checkpoint(
        tmp_path,
        model_source={**BUILT_DETECTOR, "builder": BARE_NO_KNOB_DETECTOR},
    )
    head = registered_checkpoint(
        tmp_path,
        model_source=scorer_model_source(
            "build_quarter_classifier", "classification"
        ),
    )

    def ranked(
        scorer: dict, conf: float | None, under: str = checkpoint
    ) -> ReviewQueue | dict[str, str]:
        return _ranked(
            tmp_path, under, images, scorer=scorer, conf=conf, subject="bud"
        )

    refusals = {
        "states no conf": ranked(UNCERTAINTY, None),
        OUT_OF_BOUNDS: ranked(UNCERTAINTY, 1.5),
        "reads no detection score": ranked(DIVERSITY, 0.5),
        "exposes no score_thresh": ranked(UNCERTAINTY, 0.5, knobless),
        "a confidence threshold governs a detector's boxes": ranked(
            UNCERTAINTY, 0.5, head
        ),
    }
    valid = ranked(UNCERTAINTY, 0.5)

    for sentence, refusal in refusals.items():
        assert isinstance(refusal, dict), (sentence, refusal)
        assert sentence in refusal["error"], (sentence, refusal)
    assert isinstance(valid, ReviewQueue), valid
    assert (valid.queue, valid.total_candidates) == ([], 0)
    assert valid.execution is not None
    assert valid.execution.conf == 0.5


RECORDED: list[list[tuple[Path | BandGroupRef, float]]] = []
"""Each ranking :class:`_RecordedUncertainty` answered inside a combined scorer, in order."""


def recorded_combined(
    task: str, uncertainty_weight: float, diversity_weight: float
) -> object:
    """Build a combined scorer whose uncertainty component records each ranking it answers."""
    from tcip_mcp.pipelines.active_learning.scorer import (
        CombinedScorer,
        UncertaintyScorer,
    )

    class _RecordedUncertainty(UncertaintyScorer):
        def score(
            self,
            image_paths: list[Path | BandGroupRef],
            labeled: list[Path | BandGroupRef],
            predictor: GenericPredictor,
            detections: Detections | None,
        ) -> list[tuple[Path | BandGroupRef, float]]:
            ranking = super().score(
                image_paths, labeled, predictor, detections
            )
            RECORDED.append(ranking)
            return ranking

    built = CombinedScorer(task, uncertainty_weight, diversity_weight)
    built.unc = _RecordedUncertainty(task)
    return built


recorded_combined.reads_detections = True


def test_the_combined_scorer_hands_its_uncertainty_component_the_pass_at_the_floor(
    tmp_path: Path,
) -> None:
    """Inside the combined scorer, the uncertainty component ranks at the stated floor.

    Its own ranking, before the combined normalization, holds each candidate's hand-worked
    score at 0.1; the queue answers the pass's record at that floor.
    """
    from tests._producer_fixtures import label_image, mark_complete

    images = _capture(tmp_path / "data")
    finished = images / "dark.png"
    label_image(finished, [], *FRAMES["dark"])
    mark_complete(finished, "bud", project=tmp_path)
    checkpoint = _known_detector(tmp_path)
    RECORDED.clear()

    ranked = _ranked(
        tmp_path,
        checkpoint,
        images,
        scorer={
            "name": f"{__name__}:recorded_combined",
            "uncertainty_weight": 0.5,
            "diversity_weight": 0.5,
        },
        conf=0.1,
        subject="bud",
    )

    assert isinstance(ranked, ReviewQueue), ranked
    assert ranked.execution is not None and ranked.execution.conf == 0.1
    worked = _by_hand(0.1)
    (ranking,) = RECORDED
    assert {Path(p).name: s for p, s in ranking} == pytest.approx(
        {name: worked[name] for name in ("bright.png", "mid.png")}, abs=FLOAT32
    )


def test_an_instance_segmenter_ranks_from_a_pass_collecting_no_mask(
    tmp_path: Path,
) -> None:
    """An instance segmentation checkpoint built from polygon labels ranks at the floor, no mask.

    The caller states nothing of masks; the pass the scorer reads collects none, and each frame's
    one detection, scored 0.9, ranks it 0.1.
    """
    from tests._chain_fixtures import BESPOKE_MODELS, FRAME_STATISTICS
    from tests._verified_checkpoint_fixtures import registered_checkpoint

    images = _capture(tmp_path / "data")
    checkpoint = registered_checkpoint(
        tmp_path,
        model_source={
            "builder": "bespoke_models:build_fixed_mask_instance_seg",
            "builder_kwargs": {
                "regions": [[2, 2, 6, 6]],
                "value": 1.0,
                "box": [2, 2, 6, 6],
            },
            "source_files": [BESPOKE_MODELS],
            "task": "instance_seg",
            "normalization": FRAME_STATISTICS,
        },
    )

    ranked = _ranked(
        tmp_path, checkpoint, images, scorer=UNCERTAINTY, conf=0.5
    )

    assert isinstance(ranked, ReviewQueue), ranked
    assert ranked.execution is not None
    assert (ranked.execution.masks, ranked.execution.mask_cut) == (False, None)
    assert [e.score for e in ranked.queue] == pytest.approx(
        [0.1] * len(FRAMES), abs=FLOAT32
    )


def test_a_dotted_scorer_states_whether_it_reads_detections_or_is_refused_by_name(
    tmp_path: Path,
) -> None:
    """A dotted factory stating ``reads_detections`` is handed the pass; one stating none refuses.

    The one stating it ranks a detector at the floor, its uncertainty scores the hand-worked
    ones; the one stating none is refused naming ``reads_detections`` and the block's name.
    """
    images = _capture(tmp_path / "data")
    checkpoint = _known_detector(tmp_path)

    stated = _ranked(
        tmp_path,
        checkpoint,
        images,
        scorer={"name": f"{__name__}:dotted_reading"},
        conf=0.1,
    )
    unstated = _ranked(
        tmp_path,
        checkpoint,
        images,
        scorer={"name": f"{__name__}:dotted_unstating"},
        conf=0.1,
    )

    assert isinstance(stated, ReviewQueue), stated
    assert {e.image: e.score for e in stated.queue} == pytest.approx(
        _by_hand(0.1), abs=FLOAT32
    )
    assert isinstance(unstated, dict), unstated
    assert "reads_detections" in unstated["error"]
    assert "dotted_unstating" in unstated["error"]


def dotted_reading(task: str) -> object:
    """Build an uncertainty scorer for ``task``, a dotted factory stating it reads detections."""
    from tcip_mcp.pipelines.active_learning.scorer import UncertaintyScorer

    return UncertaintyScorer(task)


dotted_reading.reads_detections = True


def dotted_unstating(task: str) -> object:
    """Build an uncertainty scorer for ``task``, a dotted factory stating nothing of detections."""
    from tcip_mcp.pipelines.active_learning.scorer import UncertaintyScorer

    return UncertaintyScorer(task)


def dotted_misstating(task: str) -> object:
    """Build an uncertainty scorer for ``task``, a dotted factory stating it reads no detections."""
    from tcip_mcp.pipelines.active_learning.scorer import UncertaintyScorer

    return UncertaintyScorer(task)


dotted_misstating.reads_detections = False


def test_an_uncertainty_scorer_handed_no_detections_over_a_detector_refuses_naming_conf(
    tmp_path: Path,
) -> None:
    """A scorer stating it reads no detections, ranking a detector by them, is refused.

    It is handed no pass, and the uncertainty scorer names the floor to state rather than
    running a forward of its own; the legitimate call, at a stated floor, is the hand-worked
    ranking above.
    """
    images = _capture(tmp_path / "data")
    checkpoint = _known_detector(tmp_path)

    refused = _ranked(
        tmp_path,
        checkpoint,
        images,
        scorer={"name": f"{__name__}:dotted_misstating"},
        conf=None,
    )

    assert isinstance(refused, dict), refused
    assert "was handed none: state conf" in refused["error"]


def test_the_scorer_catalog_lists_whether_each_scorer_reads_detections() -> (
    None
):
    """Every registered scorer's entry states the registry's ``reads_detections`` for it."""
    from tcip_mcp.pipelines.active_learning import scorer_catalog
    from tcip_mcp.pipelines.active_learning.scorer import SCORER_REGISTRY
    from tests._server_calls import called_through_the_server

    served: Any = called_through_the_server("scorer_catalog", {})
    listed = {e["name"]: e["reads_detections"] for e in served["scorers"]}

    assert listed == {
        name: registered.reads_detections
        for name, registered in SCORER_REGISTRY.items()
    }
    assert listed == {
        e.name: e.reads_detections for e in scorer_catalog().scorers
    }
    assert (
        listed["uncertainty"],
        listed["diversity"],
        listed["combined"],
    ) == (True, False, True)


def test_the_tool_requires_conf_stated_and_admits_null(
    bound: BoundProject,
) -> None:
    """``prioritize_review_queue`` lists ``conf`` as required, null admitted; omitted, refused."""
    from tests._server_calls import called_through_the_server, listed_tools

    schema = listed_tools()["prioritize_review_queue"].input_schema
    refusal = called_through_the_server(
        "prioritize_review_queue",
        {
            "checkpoint_path": "model.pt",
            "images_dir": "images",
            "scorer": UNCERTAINTY,
            "budget": 1,
            "rationale": RATIONALE,
        },
        bound=bound,
    )

    assert "conf" in schema["required"]
    assert {"type": "null"} in schema["properties"]["conf"]["anyOf"]
    assert isinstance(refusal, str), refusal
    assert "conf" in refusal and "required" in refusal.lower(), refusal
