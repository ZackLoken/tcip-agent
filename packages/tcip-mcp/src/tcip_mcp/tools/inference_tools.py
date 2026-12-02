"""Inference MCP tools: run a checkpoint into a published bucket, and deliver its counts.

Running a checkpoint publishes its predictions as a bucket; a bucket's per-image counts are
delivered.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterator
from contextlib import ExitStack
from pathlib import Path
from typing import TYPE_CHECKING, cast

from pydantic import BaseModel, ConfigDict

from tcip_mcp.model_registry import (
    Producer,
    RegistryEntry,
    registered_bytes,
)
from tcip_mcp.pipelines.execution import (
    DEFAULT_TILE_BATCH_SIZE,
    EXECUTION_RECORD,
    Execution,
    Stated,
)
from tcip_mcp.pipelines.image_utils import (
    LogicalImageError,
    UnreadablePhotographError,
)
from tcip_mcp.pipelines.raster_source import RasterIdentity, SourceHeader
from tcip_mcp.registry_paths import located
from tcip_mcp.server import tool
from tcip_store import (
    Key,
    ReadRefusedError,
    Version,
    VersionConflictError,
    canonical_path,
    read_record,
    store,
)

if TYPE_CHECKING:
    from tcip_mcp.pipelines.data.band_groups import BandGroupRef
    from tcip_mcp.pipelines.execution import Pass
    from tcip_mcp.pipelines.image_utils import UnreadPhotograph
    from tcip_mcp.pipelines.inference.passes import DetectionPass, HeadPass
    from tcip_mcp.pipelines.raster_source import RasterSource

logger = logging.getLogger(__name__)

RASTER_PASS_PROGRESS_STORE = "raster_pass_progress"
"""One tiled raster pass's resume state under the project: an ``identity`` record naming the
pass, plus one ``batch-<index>`` record per tile batch already predicted, both keyed under the
bucket's dataset root and name."""

type Progress = Callable[[int, int], None]
"""Called with ``(done, total)`` images as a pass over images advances."""

type Canceled = Callable[[], bool]
"""Asked before each image whether the pass is to stop there."""


class RasterPassIdentity(BaseModel):
    """The ``identity`` record of one raster pass: what a resumed pass states identically.

    It names the raster's content identity, the checkpoint's ``producer``, the assessment and the
    tile batch size, and carries the pass's ``execution``.
    """

    model_config = ConfigDict(extra="forbid")

    raster_identity: RasterIdentity
    producer: Producer
    assessment_id: str | None
    tile_batch_size: int
    execution: Execution


def registered_pass_root(
    *, images_dir: str | None, raster_path: str | None
) -> Path:
    """Return the registered dataset root a pass over ``images_dir`` or ``raster_path`` reads.

    The root of a raster is :func:`~tcip_mcp.dataset_layout.registered_source_root`'s for it and
    the root of a capture directory is :func:`~tcip_mcp.dataset_layout.parse_capture_dir`'s;
    exactly one of the two is stated. A raster under no dataset image tree, a directory that is
    no capture or is readable two ways, a root never registered and an identity document that
    does not decode each raise ``ValueError`` naming the cause
    (:func:`~tcip_mcp.dataset_layout.require_dataset_identity` for the last two).
    """
    from tcip_mcp.dataset_layout import (
        parse_capture_dir,
        registered_source_root,
        require_dataset_identity,
    )

    if raster_path is not None:
        root, _identity = registered_source_root(
            [raster_path], what="the raster"
        )
        return root
    root = parse_capture_dir(cast(str, images_dir))[0]
    require_dataset_identity(root)
    return root


def admitted_pass(
    project: Path,
    *,
    checkpoint_path: Path,
    images_dir: str | None,
    raster_path: str | None,
) -> tuple[Path, bytes, RegistryEntry]:
    """Admit a pass of ``project``: its dataset root, then the checkpoint at ``checkpoint_path``.

    The root is :func:`registered_pass_root`'s for ``images_dir`` or ``raster_path``, and the
    checkpoint's bytes and the entry registering them are
    :func:`~tcip_mcp.model_registry.registered_bytes`'s; nothing is unpickled. Returns
    ``(root, bytes, entry)``. Raises the root's refusal before anything of the checkpoint is
    read, then each refusal and error ``registered_bytes`` raises.
    """
    root = registered_pass_root(images_dir=images_dir, raster_path=raster_path)
    return root, *registered_bytes(checkpoint_path, project=project)


def infer(
    project: Path,
    *,
    checkpoint_path: Path,
    images_dir: str | None,
    raster_path: str | None,
    bucket: str,
    assessment_id: str | None,
    stated: Stated,
    device: str | None,
    tile_batch_size: int,
    dry_run: bool,
    resume: bool,
    progress: Progress | None = None,
    canceled: Canceled | None = None,
    actor: str | None,
) -> dict:
    """Run the registered checkpoint's pass and publish its predictions as the bucket ``bucket``.

    The pass of the checkpoint at ``checkpoint_path`` runs over the capture ``images_dir``
    or ``raster_path``, each an established location, and its predictions are published as the
    bucket named ``bucket`` under their dataset root by ``actor``, answering the publication's
    result or the error dict naming a refusal. The pass is admitted by :func:`admitted_pass`, its
    root and then its checkpoint, a dry run and a resume included; each refusal the admission
    raises is answered as its sentence, and any other error it raises propagates. The bucket is
    published under the root :func:`~tcip_mcp.buckets.publish` reads off its sources.
    ``progress`` is called with ``(done, total)`` images once the pass is prepared and after each
    image, and ``canceled`` asked before each image: once it answers true the pass stops at that
    image boundary and publishes the documents predicted, or publishes nothing when it predicted
    none.

    Over a capture, before anything is predicted and under a dry run too, each photograph's
    header is read, ``canceled`` asked before each; every one that will not read is named in one
    error answer and nothing is predicted. A photograph whose pixels fail to decode during the
    pass answers its own sentence, and nothing is published.
    """
    from tcip_mcp.assessment import read_assessment
    from tcip_mcp.buckets import pass_documents, publish
    from tcip_mcp.dataset_layout import bucket_key
    from tcip_mcp.model_registry import unpickled_checkpoint
    from tcip_mcp.pipelines.execution import ExecutionRefusedError, prepare

    if not bucket:
        return {
            "error": "bucket is required: the name the predictions are published under"
        }
    if (images_dir is None) == (raster_path is None):
        return {"error": "Provide exactly one of images_dir or raster_path."}
    if resume and raster_path is None:
        return {
            "error": "resume applies only to a raster_path pass: a pass over images writes "
            "its whole bucket at once."
        }
    if raster_path is not None and not Path(raster_path).is_file():
        return {"error": f"raster_path not found: {raster_path}"}
    try:
        root, data, entry = admitted_pass(
            project,
            checkpoint_path=checkpoint_path,
            images_dir=images_dir,
            raster_path=raster_path,
        )
        checkpoint = unpickled_checkpoint(
            data, entry, checkpoint_path=checkpoint_path, project=project
        )
    except (FileNotFoundError, ValueError) as exc:
        return {"error": str(exc)}

    if raster_path is not None:
        stated = stated.model_copy(update={"tile": True})
    try:
        recorded = (
            read_record(
                store.read,
                _progress_key(project, root, bucket, "identity"),
                RasterPassIdentity,
                _progress_place(root, bucket, "identity"),
                default=None,
            )
            if resume
            else None
        )
        if resume and recorded is None:
            return {
                "error": f"resume=True but no raster-pass progress toward bucket {bucket!r} "
                f"under {root} is recorded."
            }
        assessed = (
            None
            if recorded is not None or assessment_id is None
            else read_assessment(project, assessment_id)
        )
        if assessed is not None and assessed.kind != "checkpoint":
            raise ValueError(
                f"assessment {assessment_id} measured a physical scale, not a checkpoint: "
                "name the checkpoint's assessment its predictions publish under."
            )
        restored = (
            recorded.execution
            if recorded is not None
            else None
            if assessed is None
            else assessed.execution
        )
        p = prepare(
            checkpoint,
            stated,
            images_dir=images_dir,
            device=device,
            tile_batch_size=tile_batch_size,
            restored=restored,
        ).runnable()
    except (ExecutionRefusedError, LogicalImageError, ValueError) as exc:
        return {"error": str(exc)}
    unreadable = _unreadable_headers(p.paths, canceled)
    if unreadable is not None:
        return {"error": str(unreadable)}

    # A raster pass reads its raster through one reader, opened at the model's count: the
    # identity it records and the predictions it publishes are of the one frame that reader serves.
    with ExitStack() as held:
        raster: tuple[RasterSource, RasterPassIdentity] | None = None
        if raster_path is not None:
            from tcip_mcp.pipelines.image_utils import resolve_image_path
            from tcip_mcp.pipelines.raster_source import (
                content_identity,
                open_raster,
            )

            try:
                reader = held.enter_context(
                    open_raster(
                        resolve_image_path(raster_path), p.predictor.in_chans
                    )
                )
                identity = RasterPassIdentity(
                    raster_identity=content_identity(reader),
                    producer=checkpoint.producer,
                    assessment_id=assessment_id,
                    tile_batch_size=tile_batch_size,
                    execution=p.execution,
                )
            except LogicalImageError as exc:
                return {"error": str(exc)}
            except (FileNotFoundError, ValueError) as exc:
                return {
                    "error": f"raster content identity could not be computed for "
                    f"{raster_path}: {exc}"
                }
            if recorded is not None:
                was, now = (
                    stated_pass.model_dump(mode="json", exclude={"execution"})
                    for stated_pass in (recorded, identity)
                )
                differing = sorted(k for k in was if was[k] != now[k])
                if differing:
                    return {
                        "error": f"resume=True but the recorded pass toward bucket "
                        f"{bucket!r} differs from this call in {differing}: a resumed "
                        "pass is the identical pass."
                    }
            raster = reader, identity
        if dry_run:
            return {
                "dry_run": True,
                "dataset_root": str(root),
                "bucket": bucket,
                "bucket_exists": store.exists(bucket_key(root, bucket)),
                "execution": EXECUTION_RECORD.dump_python(
                    p.execution, mode="json"
                ),
                "assessment_id": assessment_id,
            }

        results: list[DetectionPass | HeadPass]
        if raster is not None:
            try:
                results = [
                    _raster_pass(
                        project,
                        root,
                        bucket,
                        p,
                        *raster,
                        str(raster_path),
                        resumed=recorded is not None,
                    )
                ]
            except VersionConflictError:
                return {
                    "error": f"a raster pass toward bucket {bucket!r} is already recorded: "
                    "resume it (resume=True), or name a bucket no pass has been "
                    "recorded toward."
                }
            except ReadRefusedError as exc:
                return {"error": str(exc)}
        else:
            try:
                results = list(_image_results(p, progress, canceled))
            except UnreadablePhotographError as exc:
                return {"error": str(exc)}
            if not results and canceled is not None and canceled():
                return {
                    "dataset_root": str(root),
                    "bucket": bucket,
                    "image_count": 0,
                }
    try:
        published = publish(
            project,
            bucket,
            pass_documents(p, results),
            producer=p.checkpoint.producer,
            scope=p.scope,
            execution=p.execution,
            raster_path=raster_path,
            raster_identity=None
            if raster is None
            else raster[1].raster_identity,
            assessment_id=assessment_id,
            actor=actor,
        )
    except ValueError as exc:
        return {"error": str(exc)}
    if raster_path is not None:
        _clear_raster_pass_progress(project, root, bucket)
    from tcip_mcp.buckets import detection_rows

    rows = detection_rows(published) if p.execution.conf is not None else None
    return {
        "dataset_root": str(published.root),
        "bucket": published.name,
        "image_count": len(published.documents),
        "total_detections": sum(r["count"] for r in rows)
        if rows is not None
        else None,
        "execution": EXECUTION_RECORD.dump_python(p.execution, mode="json"),
        "assessment_id": published.assessment_id,
        "producer": published.producer.model_dump(),
        "date": published.date,
        "dropped_boxes": published.dropped_boxes,
    }


def _unreadable_headers(
    paths: list[Path | BandGroupRef], canceled: Canceled | None
) -> UnreadablePhotographError | None:
    """Return the one refusal naming every photograph among ``paths`` whose header will not read.

    ``None`` when each reads. Only a photograph's header is read; ``canceled`` is asked before
    each path and the pass stops at the first it answers true for.
    """
    unread: list[UnreadPhotograph] = []
    for path in paths:
        if canceled is not None and canceled():
            break
        header = SourceHeader(path)
        if header.kind != "photo":
            continue
        try:
            header.frame_at(header.route_channels)
        except UnreadablePhotographError as exc:
            unread.extend(exc.photographs)
    return UnreadablePhotographError(unread) if unread else None


def _image_results(
    p: Pass,
    progress: Progress | None,
    canceled: Canceled | None,
) -> Iterator[DetectionPass | HeadPass]:
    """Yield the pass's prediction per image, one image at a time.

    Reports each image's progress and stops at the image boundary a cancel is first seen at.
    """
    total = len(p.paths)
    if progress is not None:
        progress(0, total)
    for done, path in enumerate(p.paths, start=1):
        if canceled is not None and canceled():
            return
        yield p.predict([path])[0]
        if progress is not None:
            progress(done, total)


@tool()
def run_inference(
    project: Path,
    checkpoint_path: str,
    images_dir: str | None = None,
    raster_path: str | None = None,
    bucket: str = "",
    assessment_id: str | None = None,
    *,
    stated: Stated,
    device: str | None = None,
    tile_batch_size: int = DEFAULT_TILE_BATCH_SIZE,
    dry_run: bool = False,
    resume: bool = False,
    actor: str | None,
) -> dict:
    """Run a trained model over images or a raster, and publish the predictions as a bucket.

    The publication is ``actor``'s.

    Provide exactly one of ``images_dir`` (a capture directory under a dataset's ``images/``
    tree) or ``raster_path`` (a single raster there, potentially too large to decode whole, always
    tiled). The predictions are published under the dataset root those images lie under as the
    bucket named ``bucket``: one prediction document per image (one for the raster, in
    full-raster pixels) and the bucket's record of the checkpoint, class scope, execution record,
    capture and assessment behind them, in one commit. A bucket is published once: a name already
    published under that root refuses once the pass has predicted, and a new run names a new
    bucket. Images or a raster under a dataset root never registered refuse before anything is
    read, a dry run and a resume included, naming ``register_dataset``. A capture holding
    photographs whose headers will not read answers one error naming every one, before anything
    is predicted and under a dry run too; a photograph whose pixels fail to decode during the
    pass answers its own sentence, and nothing is published either way.

    With ``assessment_id`` the pass runs exactly that assessment's execution record (its conf,
    object density, mask cut, tile edge, overlap, merge and threshold)
    and the bucket names the assessment; a stated
    execution value it records differently refuses by name. Without one, the bucket is unassessed
    and the pass runs at the stated values: a detector's ``conf``, an instance segmentation
    pass's ``masks`` and, when it collects them, its ``mask_cut``, and a
    tiled pass's ``postprocess`` and ``cross_tile_nms`` are required, no reference standing
    behind any; the object density is the
    one the checkpoint recorded of the regions it trained on (frames, or tiles for a tiled run),
    and each frame keeps at most ``ceil(density x its pixels)`` detections, that cap written on its
    prediction
    document; the tile edge and overlap are the stated ones, else the checkpoint's own recorded
    geometry, and a tiled pass with neither refuses naming them.

    Args:
        checkpoint_path: A checkpoint registered in this project.
        images_dir: A capture directory, ``<root>/images/<capture>`` (exclusive with
            ``raster_path``); any other directory refuses naming it.
        raster_path: A single raster (exclusive with ``images_dir``).
        bucket: The name to publish the predictions under, e.g. ``<model>/<date>``.
        assessment_id: The assessment whose execution record the pass runs and whose id the
            bucket records.
        stated: The execution values to state rather than derive (``execution.Stated``),
            ``{}`` stating none: ``tile`` (tiled inference over ``images_dir``; unstated follows
            the checkpoint's own training regime), ``tile_size``, ``overlap``, ``postprocess``
            (one of ``execution.CROSS_TILE_MERGES``), ``cross_tile_nms``, ``conf``, ``masks``
            (whether an instance segmentation pass collects masks), ``mask_cut``
            (``execution.MaskCut``: ``mask_binarize``, the probability a mask pixel is foreground
            at, and ``vertex_spacing``, the pixels of each ring's perimeter per vertex its mask
            rings are simplified to), with the ``rationale`` for them, which the execution
            record carries.
        device: A torch device name; omitted, placed as ``model_build.placement`` places it.
        tile_batch_size: Tiles per forward batch.
        dry_run: Resolve the execution record and the bucket and report them, with whether the
            bucket already exists, predicting and publishing nothing.
        resume: ``raster_path`` only: continue a raster pass toward ``bucket`` whose progress
            the project records, under the execution record that progress recorded; a stated
            value it records differently refuses by name, and so does a different checkpoint,
            raster, assessment or tile batch size. A progress record that will not read refuses
            naming its place.

    """
    return infer(
        project,
        checkpoint_path=located(checkpoint_path, project),
        images_dir=images_dir and str(located(images_dir, project)),
        raster_path=raster_path and str(located(raster_path, project)),
        bucket=bucket,
        assessment_id=assessment_id,
        stated=stated,
        device=device,
        tile_batch_size=tile_batch_size,
        dry_run=dry_run,
        resume=resume,
        actor=actor,
    )


def _progress_key(project: Path, root: Path, bucket: str, segment: str) -> Key:
    """Return the key of one raster pass's progress record toward ``bucket`` under ``root``.

    The record is kept under ``project``: the identity (``segment="identity"``) or one flushed tile
    batch (``segment=f"batch-{index:06d}"``).
    """
    return Key(
        RASTER_PASS_PROGRESS_STORE,
        str(project),
        (canonical_path(root), bucket, segment),
    )


def _progress_place(root: Path, bucket: str, segment: str) -> str:
    """Return where the progress record ``segment`` of a pass toward ``bucket`` lives."""
    return f"the raster-pass {segment} record toward bucket {bucket!r} under {root}"


def _progress_keys(project: Path, root: Path, bucket: str) -> list[Key]:
    """Return the key of every progress record a pass toward ``bucket`` left in ``project``.

    The pass is a raster pass over the dataset ``root``.
    """
    return store.keys(
        RASTER_PASS_PROGRESS_STORE,
        str(project),
        (canonical_path(root), bucket),
    )


def _raster_pass(
    project: Path,
    root: Path,
    bucket: str,
    p: Pass,
    reader: RasterSource,
    identity: RasterPassIdentity,
    label: str,
    *,
    resumed: bool,
) -> DetectionPass | HeadPass:
    """Run the tiled pass over the open raster ``reader``, ``label`` naming it.

    The pass's ``identity`` is recorded first on a fresh pass, each flushed tile batch recorded as
    it lands, the batches already recorded fed back in on a resumed one as one
    :class:`~tcip_mcp.pipelines.inference.generic_predictor.SliceBatch`.
    """
    from tcip_mcp.pipelines.inference.generic_predictor import SliceBatch

    prior: SliceBatch | None = None
    if resumed:
        batches = [
            read_record(
                store.read,
                key,
                SliceBatch,
                _progress_place(root, bucket, key.parts[-1]),
            )
            for _index, key in sorted(
                (int(key.parts[-1][len("batch-") :]), key)
                for key in _progress_keys(project, root, bucket)
                if key.parts[-1].startswith("batch-")
            )
        ]
        prior = SliceBatch(
            slices=[s for b in batches for s in b.slices],
            predictions=[d for b in batches for d in b.predictions],
        )
    else:
        store.replace(
            _progress_key(project, root, bucket, "identity"),
            identity.model_dump(mode="json"),
            expect=Version.ABSENT,
        )

    def record(start: int, _end: int, batch: SliceBatch) -> None:
        store.replace(
            _progress_key(project, root, bucket, f"batch-{start:06d}"),
            batch.model_dump(mode="json"),
            expect=Version.ABSENT,
        )

    return p.predictor.predict_sliced(
        reader,
        execution=p.execution,
        tile_batch_size=p.tile_batch_size,
        source_label=label,
        prior=prior,
        progress=record,
    )


def _clear_raster_pass_progress(
    project: Path, root: Path, bucket: str
) -> None:
    """Delete every progress record a raster pass toward ``bucket`` under ``root`` left.

    The records go in one transaction.
    """
    keys = _progress_keys(project, root, bucket)
    if not keys:
        return
    with store.transaction(*keys) as txn:
        for key in keys:
            txn.delete(key)


@tool()
def deliver_per_image_counts(
    project: Path,
    dataset_root: str,
    bucket: str,
    output_path: str,
    *,
    trait: str,
    acknowledgment_id: str | None = None,
    actor: str | None,
) -> dict:
    """Deliver a published bucket's per-image detection counts as a CSV, by ``actor``.

    Each row is one of the bucket's documents, in stem order: its source image's file name, its
    detection count and mean confidence, and the delivery's ``validated``, ``trait_revision`` and
    ``delivery_event_id``. The bucket clears the delivery gate when the assessment it was
    published under answers for a ``per_image_count`` delivery of ``trait``'s latest confirmed
    revision; an unvalidated bucket ships only under ``acknowledgment_id``, a breeder's recorded
    acknowledgment of exactly this result, which this door executes and never records. A bucket
    recording another dataset than its root is, and a root carrying no identity, refuse. Every
    delivery appends one delivery event.

    Args:
        dataset_root: The dataset root the bucket is published under.
        bucket: The published bucket's name.
        output_path: The CSV to write.
        trait: The trait whose confirmed per-image-count operationalization this rests on.
        acknowledgment_id: A breeder's recorded acknowledgment of this unvalidated result.

    """
    from tcip_mcp.delivery import DeliveryRefusedError
    from tcip_mcp.operationalization import OperationalizationRefusedError
    from tcip_mcp.pipelines.postprocessing.export import (
        deliver_per_image_counts_csv,
    )
    from tcip_mcp.traits import TraitUnknownError

    try:
        return deliver_per_image_counts_csv(
            project,
            located(dataset_root, project),
            bucket,
            str(located(output_path, project)),
            trait=trait,
            acknowledgment_id=acknowledgment_id,
            door="deliver_per_image_counts",
            actor=actor,
        ).model_dump(mode="json")
    except (
        DeliveryRefusedError,
        OperationalizationRefusedError,
        TraitUnknownError,
        ValueError,
    ) as exc:
        return {"error": str(exc)}
