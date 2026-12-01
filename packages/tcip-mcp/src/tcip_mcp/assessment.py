"""An assessment: a run measuring how well one checkpoint reproduces a held-out reference.

The checkpoint runs under one execution record, at one delivered kind of one trait revision. An
assessment is a directory under the project's ``.tcip/assessments/``, opened once, holding
``assessment.json`` and, under ``reference/``, a copy of every reference ground truth it measured
from, label document, mask, table and physical-extent table alike. It records the reference, the
source digest of every reference sample, the disjointness and criterion evidence and the trait
revision it was judged under; one naming no failure says a number from that checkpoint, under
that execution record, is validated.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass, replace
from functools import partial
from operator import methodcaller
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any, Literal, cast

from pydantic import (
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    PositiveFloat,
    TypeAdapter,
)

from tcip_annotation.text import DatasetId
from tcip_mcp.assessment_evidence import (
    INSUFFICIENCY_FAILURES,
    REFERENCE_FLOOR,
    AssessmentEvidence,
    CountEvidence,
    DisjointnessEvidence,
    FailureName,
    ReservedRegionEvidence,
    RunOverlap,
    ScalarEvidence,
    ScaleEvidence,
)
from tcip_mcp.model_registry import Producer
from tcip_mcp.pipelines.data.selection import (
    GROUND_TRUTH_PATHS,
    SAMPLE_PATHS,
    GroundTruth,
    Sample,
    Side,
    SourceRegion,
    ground_truth_record,
)
from tcip_mcp.pipelines.execution import (
    DEFAULT_TILE_BATCH_SIZE,
    Execution,
    MaskCut,
    Stated,
)
from tcip_mcp.pipelines.raster_source import RasterIdentity
from tcip_mcp.pipelines.schemas import TraitRevisionRef
from tcip_mcp.registry_paths import (
    PathFields,
    located,
    recorded_paths,
    runtime_paths,
    within,
)
from tcip_mcp.traits import (
    COUNT_KINDS,
    DETECTOR_KINDS,
    PER_PLANT_ORDINAL_AGGREGATE,
    STATE_CROSSING_DATES,
)
from tcip_store import Key, ReadRefusedError, validated

if TYPE_CHECKING:
    from tcip_mcp.buckets import Bucket
    from tcip_mcp.pipelines.data.datasets import DocumentDataset
    from tcip_mcp.pipelines.data.selection import ClassScope, Selection
    from tcip_mcp.pipelines.execution import Pass, Preparation
    from tcip_mcp.pipelines.raster_source import RasterSource
    from tcip_mcp.pipelines.schemas import TilingSpec
    from tcip_mcp.pipelines.training.evaluation import EvaluationRecord
    from tcip_mcp.traits import TraitEntry, TraitRevision

ASSESSMENTS_DIR = Path(".tcip/assessments")
ASSESSMENT_FILE = "assessment.json"
REFERENCE_DIR = "reference"

_PATHS: PathFields = (
    ("reference", "selection_dir"),
    *within(("reference", "samples", "[]", "sample"), SAMPLE_PATHS),
    *within(
        ("reference", "ground_truth", "[]", "ground_truth"), GROUND_TRUTH_PATHS
    ),
)


class AssessmentRefusedError(ValueError):
    """An assessment that cannot run as asked.

    The causes are a selection without both reference sides, a checkpoint whose head does not
    produce what the delivered kind measures, or a reference the criterion cannot read.
    """


@dataclass(frozen=True)
class RetainedFile:
    """One reference ground truth, its digest when retained, and its copy.

    It holds the label document's key or the file's path it was read at, its
    :func:`~tcip_mcp.pipelines.data.selection.ground_truth_digest` when retained, and its copy
    under the assessment's ``reference/``.
    """

    ground_truth: GroundTruth
    digest: str
    copy: str


@dataclass(frozen=True)
class ReferenceSample:
    """One reference sample and the digest its source's pixels had when it was measured."""

    sample: Sample
    source_digest: str


@dataclass(frozen=True)
class _Reference:
    """What an assessment measured: each retained ground-truth file and every sample."""

    ground_truth: list[RetainedFile]
    samples: list[ReferenceSample]

    def moved(self, run_dir: Path) -> list[str]:
        """Return what of this reference no longer digests as recorded.

        First each retained ground truth whose original, or whose copy under ``run_dir``, no
        longer digests to the digest recorded for it, by its stored spelling, then each reference
        source whose pixels no longer digest to the source digest recorded for its sample
        (:func:`~tcip_mcp.pipelines.data.selection.source_digests`); or a source that no longer
        resolves to one logical image, by the resolver's sentence naming it; or a source file
        gone after it resolved, by its path.
        """
        from tcip_mcp.pipelines.data.selection import (
            moved_ground_truth,
            source_digests,
        )
        from tcip_mcp.pipelines.image_utils import LogicalImageError

        moved = [
            str(ground_truth_record(f.ground_truth))
            for f in self.ground_truth
            if moved_ground_truth(
                {f.ground_truth: f.digest, str(run_dir / f.copy): f.digest}
            )
        ]
        samples = {s.sample: s.source_digest for s in self.samples}
        try:
            now = source_digests(samples)
        except LogicalImageError as exc:
            return [*moved, str(exc)]
        except FileNotFoundError as exc:
            return [*moved, str(exc.filename)]
        return [
            *moved,
            *dict.fromkeys(
                sample.source
                for sample, digest in samples.items()
                if now[sample.location] != digest
            ),
        ]


@dataclass(frozen=True)
class SelectionReference(_Reference):
    """A reference drawn from the selection at ``selection_dir``.

    ``dataset_id`` is the identity id the samples' dataset root recorded when it was measured.
    """

    selection_dir: str
    dataset_id: DatasetId
    kind: Literal["selection"] = "selection"

    def covers(self, bucket: Bucket) -> bool:
        """Return whether this reference spans ``bucket``'s capture of per-image predictions.

        That is a bucket over no raster whose ``dataset_id`` is the one recorded and whose date
        is one of its samples' sources' (:func:`~tcip_mcp.dataset_layout.image_capture`).
        """
        from tcip_mcp.dataset_layout import image_capture

        dates = {image_capture(s.sample.source)[1] for s in self.samples}
        return (
            bucket.raster_identity is None
            and bucket.dataset_id == self.dataset_id
            and bucket.date in dates
        )


@dataclass(frozen=True)
class RasterReference(_Reference):
    """A reference held out as the reserved regions of the mosaic ``raster_identity`` names."""

    raster_identity: RasterIdentity
    kind: Literal["raster"] = "raster"

    def covers(self, bucket: Bucket) -> bool:
        """Return whether this reference spans ``bucket``'s capture: the same mosaic."""
        return self.raster_identity == bucket.raster_identity


type Reference = Annotated[
    SelectionReference | RasterReference, Field(discriminator="kind")
]
"""What an assessment measured, told apart by its ``kind``."""


@dataclass(frozen=True)
class _Assessment:
    """One finished assessment, as its ``assessment.json`` states it.

    ``revision`` is the trait revision it was judged under, ``disjointness`` and ``criterion``
    the evidence the failures were read from, each failure named once, and ``recorded_at`` the
    instant it was written.
    """

    assessment_id: str
    recorded_at: AwareDatetime
    revision: TraitRevisionRef
    reference: Reference
    disjointness: DisjointnessEvidence
    criterion: AssessmentEvidence
    failures: list[FailureName]
    __pydantic_config__ = ConfigDict(
        ser_json_inf_nan="constants", extra="forbid"
    )

    @property
    def passed(self) -> bool:
        """Whether the assessment names no failure."""
        return not self.failures


@dataclass(frozen=True)
class CheckpointAssessment(_Assessment):
    """An assessment of one checkpoint's numbers at one delivered kind.

    ``producer`` is the checkpoint's
    (:attr:`~tcip_mcp.model_registry.VerifiedCheckpoint.producer`), ``execution`` the record of
    the pass it ran under, and ``rationale`` why the assessment states the test settings it does.
    """

    delivery_kind: str
    producer: Producer
    execution: Execution
    rationale: str
    kind: Literal["checkpoint"] = "checkpoint"


@dataclass(frozen=True)
class ScaleAssessment(_Assessment):
    """An assessment of a physical scale: the ``scale`` it derived."""

    scale: dict[str, JsonValue]
    kind: Literal["physical_scale"] = "physical_scale"


type Assessment = Annotated[
    CheckpointAssessment | ScaleAssessment, Field(discriminator="kind")
]
"""One finished assessment, told apart by its ``kind``."""


ASSESSMENT_RECORD: TypeAdapter[Assessment] = TypeAdapter(Assessment)
"""The assessment record's validation and its JSON form."""


def assessment_dir(project: Path | str, assessment_id: str) -> Path:
    """Return one assessment's directory, refusing an id that is no ``PathSegment``."""
    from tcip_mcp.workspace import path_segment

    return Path(project) / ASSESSMENTS_DIR / path_segment(assessment_id)


def read_assessment(project: Path | str, assessment_id: str) -> Assessment:
    """Return assessment ``assessment_id`` of ``project``, its paths resolved against the project.

    An id naming no finished assessment refuses (``ValueError``) naming it, and a record that
    does not validate as an :class:`Assessment` raises ``tcip_store.ReadRefusedError`` naming
    its file and each field.
    """
    from tcip_mcp.experiments import read_record

    path = assessment_dir(project, assessment_id) / ASSESSMENT_FILE
    if not path.is_file():
        raise ValueError(
            f"no assessment {assessment_id!r} is recorded under {project}: nothing "
            "states what it measured."
        )
    return validated(
        ASSESSMENT_RECORD,
        runtime_paths(read_record(path), _PATHS, project),
        str(path),
    )


def list_assessments(project: Path | str) -> list[Assessment]:
    """Return every finished assessment recorded under ``project``, in the order recorded.

    A record that does not validate raises as :func:`read_assessment` does.
    """
    root = Path(project) / ASSESSMENTS_DIR
    if not root.is_dir():
        return []
    return sorted(
        (
            read_assessment(project, run_dir.name)
            for run_dir in root.iterdir()
            if (run_dir / ASSESSMENT_FILE).is_file()
        ),
        key=lambda assessment: assessment.recorded_at,
    )


def _open_run(project: Path) -> Path:
    """Create a fresh assessment's directory, named for its id, once, and return it.

    It holds an empty reference folder.
    """
    from tcip_mcp.experiments import create_run_directory, mint_experiment_id

    run_dir = create_run_directory(
        assessment_dir(project, mint_experiment_id("assessment"))
    )
    (run_dir / REFERENCE_DIR).mkdir()
    return run_dir


def _finish(
    project: Path,
    run_dir: Path,
    revision: TraitRevision,
    measured: Callable[..., CheckpointAssessment | ScaleAssessment],
    *,
    actor: str | None,
) -> Assessment:
    """Write the assessment judged under ``revision`` as the run's ``assessment.json`` once.

    ``measured`` builds the assessment from its id, the instant it is recorded and the revision.
    Then its one audit line, ``assessment_recorded`` by ``actor``, is written; returns it as read
    back.
    """
    from tcip_mcp.audit import append_or_raise, audit_line
    from tcip_mcp.experiments import write_once

    line = audit_line(
        "assessment_recorded",
        {"assessment_id": run_dir.name, "trait": revision.entry.name},
        actor,
        "ok",
    )
    assessment = measured(
        assessment_id=run_dir.name,
        recorded_at=line.timestamp,
        revision=revision.ref,
    )
    write_once(
        run_dir / ASSESSMENT_FILE,
        recorded_paths(
            ASSESSMENT_RECORD.dump_python(assessment, mode="json"),
            _PATHS,
            project,
        ),
    )
    append_or_raise(line, scope=project)
    return read_assessment(project, run_dir.name)


def _reference_reads(
    samples: list[Sample], extra: tuple[str, ...] = ()
) -> dict[Key | str, Any]:
    """Return what the store answered (``Versioned``) for each reference ground truth.

    These are each distinct ground truth of the admitted ``samples``, their admission's own read
    (``stored``), and each file of ``extra``, read once here; an ``extra`` file that is not there
    refuses (:class:`AssessmentRefusedError`) with the store's own ``NotFoundError`` message.
    """
    import tcip_store

    reads: dict[Key | str, Any] = {s.ground_truth: s.stored for s in samples}
    for path in extra:
        try:
            reads[path] = tcip_store.read_blob_versioned(Path(path))
        except tcip_store.NotFoundError as exc:
            raise AssessmentRefusedError(
                f"the reference cannot be read, so it cannot be assessed: "
                f"{exc}"
            ) from exc
    return reads


def _retained(
    run_dir: Path, samples: list[Sample], reads: dict[Key | str, Any]
) -> tuple[list[RetainedFile], list[Sample]]:
    """Copy each of ``reads`` once into the run's reference folder; return them and the samples.

    ``reads`` are :func:`_reference_reads`'s, copied before anything is measured, a label document
    as its stored record (:func:`tcip_store.encode_record`). The returned ``samples`` measure what
    was retained: a mask's or a table's copy, and a document's record at the retained version
    (its ``ground_truth_digest``).
    """
    import tcip_store
    from tcip_mcp.experiments import publish_once

    files: dict[Key | str, RetainedFile] = {}
    for i, (gt, stored) in enumerate(reads.items()):
        data = (
            tcip_store.encode_record(stored.value)
            if isinstance(gt, Key)
            else stored.value
        )
        name = (
            f"{i:04d}_{gt.parts[-1]}.json"
            if isinstance(gt, Key)
            else f"{i:04d}_{Path(gt).name}"
        )
        publish_once(
            run_dir / REFERENCE_DIR / name, methodcaller("write", data)
        )
        files[gt] = RetainedFile(
            ground_truth=gt,
            digest=stored.version.token,
            copy=f"{REFERENCE_DIR}/{name}",
        )
    measured = [
        replace(s, ground_truth_digest=files[s.ground_truth].digest)
        if isinstance(s.ground_truth, Key)
        else replace(s, ground_truth=str(run_dir / files[s.ground_truth].copy))
        for s in samples
    ]
    return list(files.values()), measured


def _reference_samples(
    samples: list[Sample], digest_of: dict[str, str]
) -> list[ReferenceSample]:
    """Return each of ``samples`` beside its source digest (``digest_of``)."""
    return [
        ReferenceSample(sample=s, source_digest=digest_of[s.location])
        for s in samples
    ]


def _selection_reference(
    selection_dir: str,
    samples: list[Sample],
    digest_of: dict[str, str],
    retained: list[RetainedFile],
    dataset_id: DatasetId,
) -> SelectionReference:
    """Return what an assessment measured of the selection at ``selection_dir``.

    It holds ``dataset_id``, the identity id of its samples' dataset root as
    :func:`_reference_sides` read it, every retained file, and each sample beside its source
    digest (:func:`_reference_samples`).
    """
    return SelectionReference(
        selection_dir=selection_dir,
        dataset_id=dataset_id,
        ground_truth=retained,
        samples=_reference_samples(samples, digest_of),
    )


def _reference_sides(
    project: Path, selection_dir: str
) -> tuple[Selection, list[Sample], list[Sample], DatasetId]:
    """Return the selection at ``selection_dir``, its calibration and holdout sides and dataset id.

    The id is the identity id of the one dataset root every sample of the selection lies under
    (:func:`~tcip_mcp.dataset_layout.registered_source_root`). A selection that will not read
    refuses as :func:`~tcip_mcp.pipelines.data.selection.read_selection` does, its samples under
    no dataset image tree or under two roots among it; a selection holding either side empty
    refuses (:class:`AssessmentRefusedError`); and a root never registered refuses
    (``ValueError``) naming ``register_dataset``.
    """
    from tcip_mcp.dataset_layout import registered_source_root
    from tcip_mcp.pipelines.data.selection import (
        REFERENCE_SIDES,
        read_selection,
        selection_place,
    )

    selection = read_selection(selection_dir, project=project)
    cal, hold = (selection.on(side) for side in REFERENCE_SIDES)
    empty = [
        side
        for side, samples in zip(REFERENCE_SIDES, (cal, hold))
        if not samples
    ]
    if empty:
        raise AssessmentRefusedError(
            f"{selection_place(selection_dir)} holds no {' or '.join(empty)} side: an "
            "assessment fits on the calibration side and checks on the "
            "holdout side. Draw a selection with both (draw_splits)."
        )
    _root, identity = registered_source_root(
        (s.source for s in selection.samples), what="the selection's samples"
    )
    return selection, cal, hold, identity.id


def _refuse_short_reference(counts: dict[str, Iterable[int]]) -> None:
    """Refuse a count reference whose side holds fewer bearing samples than the floor.

    ``counts`` is each reference side's per-sample foreground counts, a sample bearing ground
    truth by :func:`~tcip_mcp.pipelines.data.label_queries.ground_truth_bearing`. One
    :class:`AssessmentRefusedError` names every side below :data:`REFERENCE_FLOOR`, the bearing
    samples it holds and the floor.
    """
    from tcip_mcp.pipelines.data.label_queries import ground_truth_bearing

    held = {side: ground_truth_bearing(c) for side, c in counts.items()}
    short = [
        f"the {s} side holds {n}"
        for s, n in held.items()
        if n < REFERENCE_FLOOR
    ]
    if short:
        raise AssessmentRefusedError(
            f"{' and '.join(short)} ground-truth-bearing sample(s), fewer than the "
            f"{REFERENCE_FLOOR} each reference side needs for a count bias's dispersion to be "
            "defined: give that side more samples whose ground truth holds an object (a larger "
            "draw or reserved region, or more of it annotated) before assessing."
        )


def _prepared(
    project: Path,
    *,
    checkpoint_path: str,
    trait: str,
    delivery_kind: str,
    stated: Stated,
    device: str | None,
    tile_batch_size: int,
) -> tuple[TraitRevision, Preparation]:
    """Return ``trait``'s confirmed revision and the registered checkpoint readied for a pass.

    The revision is ``trait``'s latest confirmed one stating a ``delivery_kind``
    operationalization; the checkpoint is the registered one at ``checkpoint_path``
    (``registry_paths.located`` against ``project``), readied for a pass under ``stated``, a
    detector's at the stated conf the count fit collects at. A checkpoint whose head does not
    produce what the kind measures refuses (:class:`AssessmentRefusedError`).
    """
    from tcip_mcp.model_registry import load_registered_checkpoint
    from tcip_mcp.operationalization import confirmed_revision
    from tcip_mcp.pipelines.execution import prepare

    revision = confirmed_revision(delivery_kind, project=project, trait=trait)
    checkpoint = load_registered_checkpoint(
        located(checkpoint_path, project), project=project
    )
    from tcip_mcp.pipelines.model_contract import DETECTOR_TASKS

    expected = (
        tuple(sorted(DETECTOR_TASKS))
        if delivery_kind in DETECTOR_KINDS
        else ("ordinal",)
        if delivery_kind == PER_PLANT_ORDINAL_AGGREGATE
        else ("regression",)
    )
    if checkpoint.task not in expected:
        raise AssessmentRefusedError(
            f"{checkpoint_path} is a {checkpoint.task!r} checkpoint, and a "
            f"{delivery_kind} delivery is measured off a {expected} head."
        )
    return revision, prepare(
        checkpoint, stated, device=device, tile_batch_size=tile_batch_size
    )


def _admit_reference(samples: list[Sample], scope: ClassScope) -> list[Sample]:
    """Return ``samples`` as the platform's own admission re-admits them under ``scope``.

    The admission is :func:`~tcip_mcp.pipelines.data.label_queries.readmitted_samples`, each
    sample carrying its read; refuses a reference that admission would not admit, and one whose
    label documents only the model stands behind
    (:func:`~tcip_annotation.json_io.require_reference_ground_truth`).
    """
    from tcip_annotation.json_io import require_reference_ground_truth
    from tcip_mcp.pipelines.data.label_queries import readmitted_samples

    admitted = readmitted_samples(samples, scope)
    require_reference_ground_truth(
        [
            a
            for s in admitted
            if isinstance(s.ground_truth, Key)
            for a in s.read.annotations
        ]
    )
    return admitted


def _disjointness(
    digest_of: dict[str, str], cal: list[Sample], hold: list[Sample]
) -> tuple[DisjointnessEvidence, list[FailureName]]:
    """Return ``(evidence, failures)`` of whether the reference's two sides are disjoint.

    They are when its calibration and holdout sides share no source digest (``digest_of``).
    """
    shared = sorted(
        {digest_of[s.location] for s in cal}
        & {digest_of[s.location] for s in hold}
    )
    return (
        DisjointnessEvidence(holdout_shares_calibration=shared),
        ["holdout_shares_calibration_image"] if shared else [],
    )


def _held_out(
    digest_of: dict[str, str],
    cal: list[Sample],
    hold: list[Sample],
    run: list[Sample],
) -> tuple[DisjointnessEvidence, list[FailureName]]:
    """Return ``(evidence, failures)`` of whether the reference is held out of ``run``.

    It is when its sides are disjoint (:func:`_disjointness`) and neither shares a group key or a
    source digest with the ``train`` or ``val`` side of ``run``, the producing run's samples.
    """
    from tcip_mcp.pipelines.data.selection import source_digests

    evidence, failures = _disjointness(digest_of, cal, hold)
    groups = {s.group for s in cal + hold}
    digests = {digest_of[s.location] for s in cal + hold}

    def overlap(side: Side) -> RunOverlap:
        members = [s for s in run if s.side == side]
        return RunOverlap(
            groups=sorted(groups & {s.group for s in members}),
            source_digests=sorted(
                digests & set(source_digests(members).values())
            ),
        )

    training, selection = overlap("train"), overlap("val")
    checked: tuple[tuple[RunOverlap, FailureName], ...] = (
        (training, "reference_shares_training"),
        (selection, "reference_shares_selection"),
    )
    failures += [
        failure
        for shared, failure in checked
        if shared.groups or shared.source_digests
    ]
    return DisjointnessEvidence(
        holdout_shares_calibration=evidence.holdout_shares_calibration,
        training=training,
        selection=selection,
    ), failures


def assess(
    project: Path,
    *,
    checkpoint_path: str,
    trait: str,
    delivery_kind: str,
    selection_dir: str,
    stated: Stated,
    equivalence_z: float,
    dispersion_quantile: float,
    rationale: str,
    device: str | None = None,
    tile_batch_size: int = DEFAULT_TILE_BATCH_SIZE,
    actor: str | None,
) -> Assessment:
    """Assess ``checkpoint_path`` against a selection's sides and record a new one by ``actor``.

    The sides are the calibration and holdout sides of the selection at ``selection_dir``; the
    assessment is for a ``delivery_kind`` delivery of ``trait``'s latest confirmed revision, and
    is returned. Each path is :func:`~tcip_mcp.registry_paths.located` against ``project``.

    ``stated`` is what the caller states of the execution record, a detector's the conf its
    predictions are collected at; the rest is the checkpoint's own geometry, a derivation over
    the calibration side's ground truth (the object density, any tile geometry the checkpoint
    does not record, the merge threshold), or the operating point the trait's count objective
    fits there (the conf). A count delivery's held-out check runs at the stated ``equivalence_z``
    and ``dispersion_quantile`` (:func:`~tcip_mcp.pipelines.operating_point.count_criterion`); the
    record carries ``rationale``, why the assessment states them.

    Refuses before the revision is read or the checkpoint loads what :func:`_reference_sides`
    refuses: an unreadable selection, one holding no calibration or no holdout side, and one
    whose samples lie under no one dataset root or under a root never registered. Then refuses
    before any inference when the checkpoint's head does not produce what the kind measures, and
    when a state-crossing checkpoint classifies no positive state
    (:class:`AssessmentRefusedError`); and before any inference over it, a reference the
    admission would not admit or only the model stands behind (:func:`_admit_reference`), and,
    for a detector's kind, a reference side holding fewer ground-truth-bearing images than
    :data:`REFERENCE_FLOOR` (:func:`_refuse_short_reference`), before any run directory opens.
    """
    from tcip_mcp.pipelines.data.selection import source_digests

    selection_dir = str(located(selection_dir, project))
    _selection, cal, hold, dataset_id = _reference_sides(
        project, selection_dir
    )
    revision, prep = _prepared(
        project,
        checkpoint_path=checkpoint_path,
        trait=trait,
        delivery_kind=delivery_kind,
        stated=stated,
        device=device,
        tile_batch_size=tile_batch_size,
    )
    state = revision.entry.positive_state
    positive = (
        prep.scope.state_ids(state)
        if delivery_kind == STATE_CROSSING_DATES
        else None
    )
    if delivery_kind == STATE_CROSSING_DATES and positive is None:
        raise AssessmentRefusedError(
            f"{checkpoint_path} classifies no {state}: a state fraction is measured off a "
            "classifier of the trait's positive state."
        )
    admitted = _admit_reference(cal + hold, prep.scope)
    cal, hold = admitted[: len(cal)], admitted[len(cal) :]
    if delivery_kind in DETECTOR_KINDS:
        from tcip_mcp.pipelines.data.label_queries import foreground_counts

        _refuse_short_reference(
            {
                side: foreground_counts(
                    {s.location: s for s in samples}, prep.scope
                ).values()
                for side, samples in (("calibration", cal), ("holdout", hold))
            }
        )
    reads = _reference_reads(cal + hold)
    digest_of = source_digests(cal + hold)
    entry = prep.checkpoint.entry
    if entry.origin == "foreign":
        disjointness, failures = _disjointness(digest_of, cal, hold)
        failures.append("training_membership_unknown")
    else:
        from tcip_mcp.experiments import run_resolution

        disjointness, failures = _held_out(
            digest_of,
            cal,
            hold,
            run_resolution(entry.name, project=project).partition.samples,
        )
    run_dir = _open_run(project)
    retained, measured = _retained(run_dir, cal + hold, reads)
    m_cal, m_hold = measured[: len(cal)], measured[len(cal) :]
    if delivery_kind in DETECTOR_KINDS:
        p, criterion, criterion_failures = _detection(
            prep,
            m_cal,
            m_hold,
            revision.entry,
            positive,
            digest_of,
            equivalence_z=equivalence_z,
            dispersion_quantile=dispersion_quantile,
        )
    else:
        p = prep.runnable()
        scalar, criterion_failures = _scalar(
            p, m_hold, revision.entry, digest_of
        )
        criterion = AssessmentEvidence(scalar=scalar)
    return _finish(
        project,
        run_dir,
        revision,
        partial(
            CheckpointAssessment,
            delivery_kind=delivery_kind,
            producer=p.checkpoint.producer,
            execution=p.execution,
            rationale=rationale,
            reference=_selection_reference(
                str(selection_dir), cal + hold, digest_of, retained, dataset_id
            ),
            disjointness=disjointness,
            criterion=criterion,
            failures=[*failures, *criterion_failures],
        ),
        actor=actor,
    )


def _count_fit(
    p: Pass,
    entry: TraitEntry,
    collect: Callable[
        [Execution], tuple[list[EvaluationRecord], list[EvaluationRecord]]
    ],
    *,
    equivalence_z: float,
    dispersion_quantile: float,
) -> tuple[
    CountEvidence,
    list[FailureName],
    list[EvaluationRecord],
    list[EvaluationRecord],
]:
    """Fit the count criterion over a reference at ``equivalence_z`` and ``dispersion_quantile``.

    It reads the calibration and holdout records ``collect`` predicts under the pass's record, at
    the conf its statement carries, and writes into the pass's record the conf the count
    objective fits there, that stated conf its floor
    (:func:`~tcip_mcp.pipelines.operating_point.count_criterion`); an
    :attr:`~tcip_mcp.pipelines.execution.Execution.uncut` record then takes the mask cut its
    calibration side derives over the matching that fit made (:func:`_mask_fit`). Returns
    ``(evidence, failures, calibration records, holdout records)``.
    """
    from tcip_mcp.pipelines.operating_point import count_criterion

    cal_records, hold_records = collect(p.execution)
    held: dict = {}
    conf, evidence, failures = count_criterion(
        cal_records,
        hold_records,
        entry,
        staged_conf_floor=cast(float, p.execution.conf),
        equivalence_z=equivalence_z,
        dispersion_quantile=dispersion_quantile,
        held=held,
    )
    p.execution = replace(
        p.execution,
        conf=conf,
        sources={**p.execution.sources, "conf": evidence.conf_derived_from},
    )
    if p.execution.uncut:
        p.execution = _mask_fit(p.execution, cal_records, evidence, held)
    return evidence, failures, cal_records, hold_records


def _records(
    p: Pass,
    ds: DocumentDataset,
    digest_of: dict[str, str],
    execution: Execution,
) -> list[EvaluationRecord]:
    """Return one evaluation record per sample of the loader ``ds``, predicted under ``execution``.

    Each record is :func:`~tcip_mcp.pipelines.training.evaluation.result_record`'s, the sample's
    source digest as its ``image_id``.
    """
    from tcip_mcp.pipelines.inference.passes import DetectionPass
    from tcip_mcp.pipelines.training.evaluation import (
        gt_records,
        result_record,
    )

    results = (
        p.predict([ds.image_of(k) for k in ds.stems], execution=execution)
        if ds.stems
        else []
    )
    records = []
    for k, r in zip(ds.stems, results, strict=True):
        assert isinstance(r, DetectionPass), "a detector's pass"
        records.append(
            result_record(
                r,
                gt_records(ds.det_targets(ds.document(k))),
                image_id=digest_of[k],
                region=None,
            )
        )
    return records


def _detection(
    prep: Preparation,
    cal: list[Sample],
    hold: list[Sample],
    entry: TraitEntry,
    positive: tuple[int, int] | None,
    digest_of: dict[str, str],
    *,
    equivalence_z: float,
    dispersion_quantile: float,
) -> tuple[Pass, AssessmentEvidence, list[FailureName]]:
    """Return the runnable pass, its measured criteria and failures over the reference.

    The pass is made runnable from the calibration side's ground truth (its frames' object
    density, and its merge threshold and tile geometry where unstated and unrecorded); the count
    criterion is measured over the reference at ``equivalence_z`` and ``dispersion_quantile``
    (:func:`_count_fit`, which derives an uncut pass's mask cut), each side's loader built once,
    every fitted value from the calibration side, plus, given the positive state's
    ``(column, value id)`` for a state-fraction delivery, the classifier agreement over matched
    instances, each failure the two criteria name kept once, in the order first named.
    ``digest_of`` is keyed by each sample's location, which reading the retained copies leaves
    unchanged.
    """
    from tcip_mcp.pipelines.data.datasets import DocumentDataset
    from tcip_mcp.pipelines.data.split_construction import predictor_dataset
    from tcip_mcp.pipelines.execution import Reference

    cal_ds, hold_ds = (
        predictor_dataset(
            prep.predictor.task, side, prep.scope, prep.predictor, None
        )
        for side in (cal, hold)
    )
    assert isinstance(cal_ds, DocumentDataset) and isinstance(
        hold_ds, DocumentDataset
    ), "a detector's build over samples is one of these"
    p = prep.runnable(Reference(regions=cal_ds.regions))
    evidence, failures, cal_records, hold_records = _count_fit(
        p,
        entry,
        lambda execution: (
            _records(p, cal_ds, digest_of, execution),
            _records(p, hold_ds, digest_of, execution),
        ),
        equivalence_z=equivalence_z,
        dispersion_quantile=dispersion_quantile,
    )
    if positive is None:
        return p, AssessmentEvidence(count=evidence), failures
    from tcip_mcp.pipelines.operating_point import classifier_criterion

    classifier, classifier_failures = classifier_criterion(
        _classification_items(
            cal_records, positive, evidence.localization, evidence.conf
        ),
        _classification_items(
            hold_records, positive, evidence.localization, evidence.conf
        ),
        entry,
        equivalence_z=equivalence_z,
    )
    return (
        p,
        AssessmentEvidence(count=evidence, classifier=classifier),
        list(dict.fromkeys([*failures, *classifier_failures])),
    )


def _mask_fit(
    execution: Execution,
    cal_records: list[EvaluationRecord],
    evidence: CountEvidence,
    held: dict,
) -> Execution:
    """Return ``execution`` with its ``mask_cut`` derived over the calibration records.

    Each detection's uncut ``soft_mask`` is paired with the rings of the object it matched at the
    fitted conf, under the calibration curve's own criterion (the matching the count criterion's
    sweep made, taken from ``held``). The cut is the ``mask_binarize``
    (:func:`~tcip_mcp.pipelines.derivations.derive_mask_binarize`), then the ``vertex_spacing``
    of the masks cut at it (:func:`~tcip_mcp.pipelines.derivations.derive_vertex_spacing`), each
    field's derivation label recorded as its own ``sources`` entry.
    """
    from dataclasses import replace

    from tcip_mcp.pipelines.derivations import (
        MASK_BINARIZE_DERIVATION,
        VERTEX_SPACING_DERIVATION,
        derive_mask_binarize,
        derive_vertex_spacing,
    )
    from tcip_mcp.pipelines.training.evaluation import matched

    pairs = [
        (*rec.dt[d]["soft_mask"], rec.gt[g]["rings"])
        for rec, by_class in zip(
            cal_records,
            matched(
                cal_records,
                evidence.calibration_curve["criterion"],
                conf=evidence.conf,
                held=held,
            ),
        )
        for m in by_class.values()
        for g, d in m.pairs
    ]
    threshold = derive_mask_binarize(pairs)
    derived = {
        "mask_binarize": (threshold, MASK_BINARIZE_DERIVATION),
        "vertex_spacing": (
            derive_vertex_spacing(pairs, threshold),
            VERTEX_SPACING_DERIVATION,
        ),
    }
    return replace(
        execution,
        mask_cut=MaskCut(**{k: value for k, (value, _) in derived.items()}),
        sources=execution.sources
        | {k: label for k, (_, label) in derived.items()},
    )


def _classification_items(
    records: list[EvaluationRecord],
    state: tuple[int, int],
    criterion: dict,
    conf: float,
) -> list[dict]:
    """Return one item per reference instance assessed for the state's attribute and matched.

    ``state`` is the positive state's ``(column, value id)``
    (:meth:`~tcip_mcp.pipelines.data.selection.ClassScope.state_ids`). An instance is matched to
    one detection at ``conf`` (:func:`~tcip_mcp.pipelines.training.evaluation.attribute_pairs`
    under the trait's localization ``criterion``); its item says whether the reference's and the
    model's value id of that attribute is the positive state's.
    """
    from tcip_mcp.pipelines.training.evaluation import attribute_pairs

    column, positive = state
    return [
        {
            "image_id": image_id,
            "is_true_positive": truth == positive,
            "is_pred_positive": predicted == positive,
        }
        for image_id, truth, predicted in attribute_pairs(
            records, criterion, conf=conf, column=column
        )
    ]


def _scalar(
    p: Pass, hold: list[Sample], entry: TraitEntry, digest_of: dict[str, str]
) -> tuple[ScalarEvidence, list[FailureName]]:
    """Return the scalar criterion over the holdout side and its failures.

    Each sample's one predicted rank or value, head 0's as it emitted it under
    ``eval_output.prediction_key``, is scored against its table row
    (:func:`~tcip_mcp.pipelines.data.datasets.table_values`), the truth read as the task's own
    loader reads it (``convert``). A pass that returns other than one prediction per sample, and a
    prediction carrying nothing under that key, refuse by name; a regression delivery is scored by
    the revision's own ``regression_criterion``.
    """
    from tcip_mcp.pipelines.data.datasets import (
        OrdinalDataset,
        RegressionDataset,
        table_values,
    )
    from tcip_mcp.pipelines.eval_output import prediction_key
    from tcip_mcp.pipelines.inference.passes import HeadPass
    from tcip_mcp.pipelines.operating_point import (
        REGRESSION_CRITERIA,
        scalar_criterion,
    )
    from tcip_mcp.pipelines.training.evaluation import quadratic_weighted_kappa

    ordinal = p.checkpoint.task == "ordinal"
    key = prediction_key(p.checkpoint.task)
    loader = OrdinalDataset if ordinal else RegressionDataset
    predictions = p.predict([s.image for s in hold])
    if len(predictions) != len(hold):
        raise AssessmentRefusedError(
            f"the checkpoint returned {len(predictions)} predictions for "
            f"{len(hold)} holdout samples: the reference is scored one "
            "prediction per sample, so it cannot be scored whole."
        )
    held = []
    for sample, truth, prediction in zip(
        hold, table_values(hold), predictions, strict=True
    ):
        assert isinstance(prediction, HeadPass), "a head's pass"
        values = prediction.outputs.get(key)
        if not isinstance(values, list) or not values:
            raise AssessmentRefusedError(
                f"the prediction for {sample.source} carries no {key} output: the checkpoint "
                "produced nothing to measure for it, so the reference cannot be scored whole."
            )
        held.append(
            {
                "image_id": digest_of[sample.location],
                "true": loader.convert(truth),
                "predicted": values[0],
            }
        )
    if ordinal:
        num_ranks = p.predictor.dims["num_ranks"]
        return scalar_criterion(
            held,
            score=lambda pred, gt: quadratic_weighted_kappa(
                pred, gt, num_ranks
            ),
            floor=cast(float, entry.ordinal_agreement_floor),
            criterion="quadratic_weighted_kappa",
        )
    return scalar_criterion(
        held,
        score=REGRESSION_CRITERIA[entry.regression_criterion],
        floor=cast(float, entry.regression_skill_floor),
        criterion=entry.regression_criterion,
    )


def assess_reserved_regions(
    project: Path,
    *,
    checkpoint_path: str,
    trait: str,
    delivery_kind: str,
    k_cal: int,
    k_test: int,
    stated: Stated,
    equivalence_z: float,
    dispersion_quantile: float,
    rationale: str,
    device: str | None = None,
    tile_batch_size: int = DEFAULT_TILE_BATCH_SIZE,
    actor: str | None,
) -> Assessment:
    """Assess a checkpoint trained on one mosaic against that mosaic's own reserved regions.

    The assessment's audit line is ``actor``'s.

    The regions are its run's within-image calibration and holdout split with
    ``calibration_ratio``, cut into ``k_cal`` and ``k_test`` buffered bands, for a count delivery
    of ``trait``; the result is recorded as a new assessment, the band counts and ``rationale``
    with it, and returned.

    The bands are laid at the lattice the run trained at (its ``data.tiling``) and predicted
    through a tiled pass, the count criterion fitted as :func:`assess` fits it at
    ``equivalence_z`` and ``dispersion_quantile``, every derived value from the calibration region
    alone, the object density among them, which caps each frame a pass under it predicts at that
    frame's own pixels. Each band is a reference sample of the mosaic, its region named. The
    reference's scope is the training mosaic's recorded content identity. Refuses
    (:class:`AssessmentRefusedError`) a delivery that is not a count, a checkpoint no run of this
    project produced, a run with no reserved regions, regions not attested complete, too few
    bands carrying ground truth, a band not held out from the run's training regions, a mosaic
    that changed since the split, and a mosaic label document only the model stands behind. A
    mosaic under no dataset image tree, or whose dataset root was never registered, refuses
    (``ValueError``) once the checkpoint names it and before its reference is read
    (:func:`~tcip_mcp.dataset_layout.registered_source_root`).
    """
    import numpy as np

    from tcip_mcp.dataset_layout import registered_source_root
    from tcip_mcp.experiments import run_resolution
    from tcip_mcp.pipelines import block_calibration as blocks
    from tcip_mcp.pipelines.data.datasets import PER_BOX_KEYS, object_region
    from tcip_mcp.pipelines.data.label_queries import json_det_targets
    from tcip_mcp.pipelines.data.selection import source_digests
    from tcip_mcp.pipelines.derivations import derive_block_scale_px
    from tcip_mcp.pipelines.execution import Reference
    from tcip_mcp.pipelines.operating_point import spatial_disjointness
    from tcip_mcp.pipelines.raster_source import BandGroupRef, open_raster

    if delivery_kind not in COUNT_KINDS:
        raise AssessmentRefusedError(
            f"a mosaic's reserved regions answer for a count, not a "
            f"{delivery_kind} delivery."
        )
    revision, prep = _prepared(
        project,
        checkpoint_path=checkpoint_path,
        trait=trait,
        delivery_kind=delivery_kind,
        stated=stated.model_copy(update={"tile": True}),
        device=device,
        tile_batch_size=tile_batch_size,
    )
    entry = prep.checkpoint.entry
    if entry.origin == "foreign":
        raise AssessmentRefusedError(
            "no run of this project produced this checkpoint, so no mosaic's "
            "reserved regions are known to have been held out from it."
        )
    experiment_id = entry.name
    resolved = run_resolution(experiment_id, project=project)
    spatial = blocks.reserved_spatial_regions(resolved.partition.spatial)
    if spatial is None:
        raise AssessmentRefusedError(
            f"run {experiment_id!r} resolved no within-image spatial split with a reserved "
            "calibration and holdout region (train it with data.split.calibration_ratio set)."
        )
    (mosaic,) = resolved.partition.samples
    registered_source_root([mosaic.source], what="the run's mosaic")
    stem = mosaic.member
    lattice = cast("TilingSpec", resolved.data.tiling)
    tile_size, overlap = (
        cast(int, lattice.tile_size),
        cast(float, lattice.overlap),
    )
    scope = prep.scope
    subject = scope.document_attributes(
        f"experiment {experiment_id!r}"
    ).subject
    (mosaic,) = _admit_reference([mosaic], scope)
    document = mosaic.read
    reads = _reference_reads([mosaic])
    cal_rect, test_rect = (
        spatial.calibration_region[0],
        spatial.holdout_region[0],
    )
    blocks.check_completeness(
        document,
        f"{stem}'s label document",
        subject,
        {"calibration_region": cal_rect, "holdout_region": test_rect},
    )
    source = mosaic.image
    target = json_det_targets(document.annotations, scope)
    gt = {k: np.asarray(target[k]) for k in PER_BOX_KEYS if k in target}
    gt["boxes"] = gt["boxes"].astype(np.float32).reshape(-1, 4)
    plants = None
    if resolved.data.plant_csv_paths:
        from tcip_mcp.pipelines.postprocessing.plant_mapping import (
            read_plant_csvs,
        )

        plants = (
            read_plant_csvs([Path(c) for c in resolved.data.plant_csv_paths])
            or None
        )
    try:
        cx0, cy0, cx1, cy1 = cal_rect
        buffer_px, scale_source = derive_block_scale_px(
            tile_size=tile_size,
            plants=plants,
            objects=object_region(
                blocks.select_gt_for_band(gt, cal_rect),
                (cx1 - cx0) * (cy1 - cy0),
            ),
            raster_path=None if isinstance(source, BandGroupRef) else source,
        )
        bands: dict[Side, dict[str, tuple[int, int, int, int]]] = {
            "calibration": blocks.band_rects(
                cal_rect, k_cal, tile_size, overlap, buffer_px, "cal"
            ),
            "holdout": blocks.band_rects(
                test_rect, k_test, tile_size, overlap, buffer_px, "test"
            ),
        }
    except ValueError as exc:
        raise AssessmentRefusedError(
            f"no feasible band layout over the reserved regions "
            f"(k_cal={k_cal}, k_test={k_test}): {exc}"
        ) from exc
    leaks = spatial_disjointness(
        spatial, [r for b in bands.values() for r in b.values()]
    )
    if leaks:
        raise AssessmentRefusedError(
            f"band(s) {leaks} are not held out from run {experiment_id!r}'s "
            "training regions, so they cannot stand as its reference."
        )
    band_regions = {
        side: {
            name: object_region(
                blocks.select_gt_for_band(gt, (x0, y0, x1, y1)),
                (x1 - x0) * (y1 - y0),
            )
            for name, (x0, y0, x1, y1) in side_bands.items()
        }
        for side, side_bands in bands.items()
    }
    band_counts = {
        side: {name: len(region.boxes) for name, region in regions.items()}
        for side, regions in band_regions.items()
    }
    _refuse_short_reference(
        {side: counts.values() for side, counts in band_counts.items()}
    )
    run_dir = _open_run(project)
    retained, _measured = _retained(run_dir, [mosaic], reads)
    samples = [
        Sample(
            member=name,
            source=mosaic.source,
            ground_truth=mosaic.ground_truth,
            group=name,
            side=side,
            extent=SourceRegion(rect=rect),
            image=source,
        )
        for side, side_bands in bands.items()
        for name, rect in side_bands.items()
    ]
    digest_of = source_digests(samples)
    p = prep.runnable(
        Reference(regions=list(band_regions["calibration"].values()))
    )

    def collect(
        execution: Execution,
    ) -> tuple[list[EvaluationRecord], list[EvaluationRecord]]:
        with open_raster(source, p.predictor.in_chans) as reader:
            if (reader.width, reader.height) != (
                spatial.width,
                spatial.height,
            ):
                raise AssessmentRefusedError(
                    f"the run recorded a {spatial.width}x{spatial.height} mosaic and "
                    f"{source} now reads {reader.width}x{reader.height}; retrain or re-split "
                    "against the current file."
                )
            return (
                _band_records(
                    reader,
                    "calibration",
                    bands["calibration"],
                    p,
                    execution,
                    gt=gt,
                    digest_of=digest_of,
                    source=str(source),
                ),
                _band_records(
                    reader,
                    "holdout",
                    bands["holdout"],
                    p,
                    execution,
                    gt=gt,
                    digest_of=digest_of,
                    source=str(source),
                ),
            )

    evidence, failures, _cal, _hold = _count_fit(
        p,
        revision.entry,
        collect,
        equivalence_z=equivalence_z,
        dispersion_quantile=dispersion_quantile,
    )
    disjointness, disjoint_failures = _held_out(
        digest_of,
        [s for s in samples if s.side == "calibration"],
        [s for s in samples if s.side == "holdout"],
        resolved.partition.samples,
    )
    reserved = ReservedRegionEvidence(
        block_scale_px=buffer_px,
        block_scale_source=scale_source,
        k_cal=k_cal,
        k_test=k_test,
        band_gt_counts=band_counts,
        density_uniformity_flags=sorted(
            f
            for counts in band_counts.values()
            for f in blocks.density_uniformity_flags(counts)
        ),
    )
    return _finish(
        project,
        run_dir,
        revision,
        partial(
            CheckpointAssessment,
            delivery_kind=delivery_kind,
            producer=p.checkpoint.producer,
            execution=p.execution,
            rationale=rationale,
            reference=RasterReference(
                raster_identity=spatial.raster_content_identity,
                ground_truth=retained,
                samples=_reference_samples(samples, digest_of),
            ),
            disjointness=disjointness,
            criterion=AssessmentEvidence(
                count=evidence, reserved_region=reserved
            ),
            failures=[*disjoint_failures, *failures],
        ),
        actor=actor,
    )


def _band_records(
    reader: RasterSource,
    side: Side,
    bands: dict[str, tuple[int, int, int, int]],
    p: Pass,
    execution: Execution,
    *,
    gt: dict,
    digest_of: dict[str, str],
    source: str,
) -> list[EvaluationRecord]:
    """Return one evaluation record per band of ``side``, in band-name order.

    Each is :func:`~tcip_mcp.pipelines.training.evaluation.result_record`'s of the tiled pass
    under ``execution`` over the band widened on every side (clipped to the mosaic) by the
    overlap its lattice states between neighbors, the frame that pass ran on, the band itself in
    that frame's coordinates as its ``region``: its ``frame_count`` the pass's over the whole
    frame, its detections and ground truth those centered in the band, the band sample's source
    digest as its ``image_id``.
    """
    from tcip_mcp.pipelines import block_calibration as blocks
    from tcip_mcp.pipelines.inference.passes import DetectionPass
    from tcip_mcp.pipelines.raster_source import Rect, _RegionView
    from tcip_mcp.pipelines.slicing import slice_lattice
    from tcip_mcp.pipelines.training.evaluation import (
        gt_records,
        result_record,
    )

    tile_size = cast(int, execution.tile_size)
    halo = (
        tile_size
        - slice_lattice(
            tile_size, 2 * tile_size, tile_size, cast(float, execution.overlap)
        )[1][0]
    )
    records = []
    for name, inner in sorted(bands.items()):
        ix0, iy0, ix1, iy1 = inner
        hx0, hy0 = max(0, ix0 - halo), max(0, iy0 - halo)
        hx1, hy1 = (
            min(reader.width, ix1 + halo),
            min(reader.height, iy1 + halo),
        )
        location = Sample(
            member=name,
            source=source,
            ground_truth="",
            group=name,
            side=side,
            extent=SourceRegion(rect=inner),
        ).location
        result = p.predictor.predict_sliced(
            _RegionView(reader, Rect(hx0, hy0, hx1, hy1)),
            execution=execution,
            tile_batch_size=p.tile_batch_size,
            source_label=name,
        )
        assert isinstance(result, DetectionPass), "a detector's pass"
        region = (ix0 - hx0, iy0 - hy0, ix1 - hx0, iy1 - hy0)
        band = blocks.select_gt_for_band(gt, inner)
        band["boxes"] += [region[0], region[1], region[0], region[1]]
        records.append(
            result_record(
                result,
                gt_records(band),
                image_id=digest_of[location],
                region=region,
            )
        )
    return records


class _ReferenceRow(BaseModel):
    """One row of a breeder's reference CSV: an image's stem, its physical extent and its unit."""

    model_config = ConfigDict(str_strip_whitespace=True)

    image_stem: str
    physical_extent: PositiveFloat
    unit: str


def _read_reference_csv(
    data: bytes, csv_path: str
) -> dict[str, _ReferenceRow]:
    """Return each row of a reference CSV's bytes by its stem.

    ``data`` are the bytes of the breeder's reference CSV at ``csv_path``, each row read by its
    header's column names as a :class:`_ReferenceRow`. A row that is none (a missing column, a
    short row, a non-numeric or non-positive extent) and a repeated stem each refuse naming the
    line.
    """
    import csv
    import io

    out: dict[str, _ReferenceRow] = {}
    with io.StringIO(data.decode("utf-8"), newline="") as f:
        for line_no, raw in enumerate(csv.DictReader(f), start=2):
            try:
                row = validated(_ReferenceRow, raw, f"{csv_path}:{line_no}")
            except ReadRefusedError as exc:
                raise AssessmentRefusedError(str(exc)) from exc
            if row.image_stem in out:
                raise AssessmentRefusedError(
                    f"{csv_path}:{line_no} repeats stem {row.image_stem!r}."
                )
            out[row.image_stem] = row
    return out


def assess_physical_scale(
    project: Path,
    *,
    trait: str,
    selection_dir: str,
    reference_csv: str,
    unit: str,
    reference_subject: str,
    actor: str | None,
) -> Assessment:
    """Derive a per-pixel physical scale in ``unit`` and check it, recording a new assessment.

    The assessment's audit line is ``actor``'s.

    The scale is derived on the calibration side of the selection at ``selection_dir`` and
    checked against the holdout side, for ``trait``'s latest confirmed revision; the result is
    recorded as a new assessment and returned.

    The reference is admitted as :func:`assess` admits one, under the selection's own scope, and
    its sides must share no source digest. Each reference image carries exactly one
    ``reference_subject`` polygon or mask, whose principal-axis extent is its pixel extent;
    ``reference_csv`` (``image_stem, physical_extent, unit``) is the breeder's physical extent of
    the same object, read once, retained with the reference and measured as read; each path is
    :func:`~tcip_mcp.registry_paths.located` against ``project``. The scale is the mean implied
    scale of the calibration side; it passes when the holdout's own relative dispersion and the
    scale's relative deviation from the holdout mean are both within ``scale_tolerance_frac``.
    Refuses an unauthored tolerance, a unit that is not a linear length unit crops.yml declares, a
    selection without both reference sides or whose samples lie under no one dataset root or a
    root never registered (:func:`_reference_sides`), a reference the admission would not admit
    or only the model stands behind, a reference image with no row in the CSV, a non-positive
    extent, and a reference annotation that is not exactly one polygon.
    """
    import math
    import statistics

    from tcip_annotation.state import polygonal
    from tcip_mcp.operationalization import latest_confirmed
    from tcip_mcp.pipelines.data.selection import source_digests
    from tcip_mcp.pipelines.measurement.mask_geometry import (
        principal_axis_extent_of_points,
    )
    from tcip_mcp.traits import authored, crops_length_units

    selection_dir = str(located(selection_dir, project))
    reference_csv = str(located(reference_csv, project))
    revision = latest_confirmed(trait, project)
    authored(revision.entry, ("scale_tolerance_frac",))
    if unit not in crops_length_units():
        raise AssessmentRefusedError(
            f"a per-pixel scale is a length per pixel, and {unit!r} is not a "
            f"linear length unit crops.yml declares "
            f"({sorted(crops_length_units())})."
        )
    selection, cal, hold, dataset_id = _reference_sides(project, selection_dir)
    admitted = _admit_reference(cal + hold, selection.scope)
    cal, hold = admitted[: len(cal)], admitted[len(cal) :]
    reads = _reference_reads(cal + hold, (reference_csv,))
    digest_of = source_digests(cal + hold)
    disjointness, failures = _disjointness(digest_of, cal, hold)
    run_dir = _open_run(project)
    retained, measured = _retained(run_dir, cal + hold, reads)
    rows = _read_reference_csv(reads[reference_csv].value, reference_csv)
    implied: dict[str, dict[str, float]] = {"calibration": {}, "holdout": {}}
    for sample in measured:
        row = rows.get(sample.member)
        if row is None:
            raise AssessmentRefusedError(
                f"{reference_csv} names no physical extent for reference "
                f"image {sample.member!r}."
            )
        if row.unit != unit:
            raise AssessmentRefusedError(
                f"{reference_csv} states {sample.member!r} in "
                f"{row.unit!r}, not {unit!r}; a reference is never "
                "converted between units."
            )
        found = [
            a
            for a in sample.read.annotations
            if a.subject == reference_subject
        ]
        if len(found) != 1 or not polygonal(found[0].geometry):
            raise AssessmentRefusedError(
                f"{sample.member!r} carries {len(found)} {reference_subject!r} annotation(s); a "
                "reference image carries exactly one, as a polygon or mask, since a box's long "
                "side is its projected extent, not the object's length."
            )
        points = [
            pt for ring in cast(Any, found[0].geometry).rings for pt in ring
        ]
        pixels = principal_axis_extent_of_points(points)
        if not pixels > 0:
            raise AssessmentRefusedError(
                f"{sample.member!r}'s {reference_subject!r} polygon has no "
                "extent, so no scale is implied by it."
            )
        implied[sample.side][sample.member] = row.physical_extent / pixels
    tolerance = cast(float, revision.entry.scale_tolerance_frac)
    sides: tuple[tuple[str, FailureName], ...] = (
        ("calibration", "insufficient_calibration_references"),
        ("holdout", "insufficient_holdout_references"),
    )
    failures += [
        failure
        for side, failure in sides
        if len(implied[side]) < REFERENCE_FLOOR
    ]
    evidence = ScaleEvidence(implied_scales=implied, tolerance_frac=tolerance)
    value = None
    if INSUFFICIENCY_FAILURES.isdisjoint(failures):
        value = statistics.mean(implied["calibration"].values())
        held = list(implied["holdout"].values())
        mean = statistics.mean(held)
        dispersion = abs(statistics.stdev(held) / mean) if mean else math.inf
        deviation = abs(value - mean) / abs(mean) if mean else math.inf
        evidence = ScaleEvidence(
            implied_scales=implied,
            tolerance_frac=tolerance,
            calibration_mean=value,
            holdout_mean=mean,
            holdout_relative_dispersion=dispersion,
            relative_deviation=deviation,
        )
        checked: tuple[tuple[float, FailureName], ...] = (
            (dispersion, "holdout_dispersion_exceeds_tolerance"),
            (deviation, "holdout_mean_outside_tolerance"),
        )
        failures += [
            failure for found, failure in checked if found > tolerance
        ]
    return _finish(
        project,
        run_dir,
        revision,
        partial(
            ScaleAssessment,
            reference=_selection_reference(
                str(selection_dir), cal + hold, digest_of, retained, dataset_id
            ),
            disjointness=disjointness,
            criterion=AssessmentEvidence(scale=evidence),
            scale={
                "unit": unit,
                "value": value,
                "reference_subject": reference_subject,
            },
            failures=failures,
        ),
        actor=actor,
    )
