"""Image ingestion: turn a raw folder of photos into a structured TCIP project.

``ingest_images`` copies (or moves) raw images into the canonical layout
(``images/<YYYY-MM-DD>/<stem><ext>``) under the project, bucketing by the capture date each file
states. It does not annotate, split, choose a task, or write ``subjects.json`` (see
``packages/tcip-mcp/src/tcip_mcp/knowledge/project-setup.md``).
"""

from __future__ import annotations

import datetime
import errno
import io
import logging
import zipfile
from collections.abc import Iterator
from dataclasses import dataclass
from glob import glob
from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

import tcip_store
from tcip_mcp import dataset_layout
from tcip_mcp.audit import audited
from tcip_mcp.pipelines.data.band_groups import (
    MANIFEST_EXT,
    detect_and_write_band_groups,
)
from tcip_mcp.pipelines.image_utils import (
    IMAGE_EXTS,
    LogicalImageError,
    bucket_logical_identities,
    read_manifest_or_refuse,
    stem_collision_key,
)
from tcip_mcp.registry_paths import located
from tcip_mcp.server import tool
from tcip_mcp.subject_registry import SubjectRegistry
from tcip_store import Unreadable

logger = logging.getLogger(__name__)

_EXIF_DATE = "EXIF_DateTimeOriginal"
"""A file's EXIF capture time, as GDAL's EXIF metadata domain names it and as the manifest names
the date source it answered from."""
_TIFF_DATE = "TIFFTAG_DATETIME"
"""A TIFF's ``DateTime`` tag, as GDAL's default metadata domain names it."""


def _iso_date(raw: object) -> str | None:
    """Return a capture-date value as ISO ``YYYY-MM-DD``, or ``None`` if no spelling fits.

    The value may be in any spelling :func:`~tcip_mcp.pipelines.image_utils.parse_capture_time`
    reads.
    """
    from tcip_mcp.pipelines.image_utils import parse_capture_time

    parsed = parse_capture_time(raw)
    return parsed.strftime("%Y-%m-%d") if parsed is not None else None


@dataclass(frozen=True)
class Dated:
    """A file's capture date, ISO ``YYYY-MM-DD``, and the metadata item that stated it."""

    date: str
    source: str
    kind: Literal["dated"] = "dated"


@dataclass(frozen=True)
class Unstated:
    """A file whose container states no capture date, or has nowhere to state one."""

    kind: Literal["unstated"] = "unstated"


type CaptureDate = Annotated[
    Dated | Unreadable | Unstated, Field(discriminator="kind")
]
"""What a file states of its capture date, told apart by its ``kind``."""


def bucket_of(date: CaptureDate) -> str:
    """Return the capture a file stating ``date`` lands in: its date, else the undated one."""
    return date.date if date.kind == "dated" else dataset_layout.UNDATED_BUCKET


class IngestedFile(BaseModel):
    """One ingested file: its source, where it landed and what it states of its capture date.

    Its capture is :func:`bucket_of` its date.
    """

    source: str
    dest: str
    date: CaptureDate


class IngestManifest(BaseModel):
    """What one ingestion did.

    It holds the project's image root, how many files of an extension the platform reads were
    found, how many were copied and moved, each ingested file, each exact re-ingest skipped, each
    file refused and why (a photograph that will not read, a file of an extension the platform
    does not read), each source whose copy failed, and the band groups found over the touched
    buckets.
    """

    image_root: str
    found: int
    copied: int
    moved: int
    files: list[IngestedFile]
    skipped_collisions: list[dict[str, str]]
    refused: list[dict[str, str]]
    errors: list[dict[str, str]]
    band_groups: dict[str, list]


def _photographic_capture_date(path: Path) -> CaptureDate:
    """Read EXIF ``DateTimeOriginal`` from a photographic container.

    The tag is read through :func:`~tcip_mcp.pipelines.image_utils.exif_capture_time`.
    ``Image.open`` decodes the header only and never the pixels.
    """
    from PIL import Image

    from tcip_mcp.pipelines.image_utils import exif_capture_time

    try:
        with Image.open(path) as im:
            try:
                raw = exif_capture_time(im.getexif())
            except Exception as exc:
                return Unreadable(
                    message=f"EXIF block could not be read: {exc}"
                )
    except Exception as exc:
        return Unreadable(message=f"image header could not be read: {exc}")
    if raw is None:
        return Unstated()
    iso = _iso_date(raw)
    if iso is None:
        return Unreadable(
            message=f"EXIF DateTimeOriginal {str(raw)!r} is not a date this reads"
        )
    return Dated(iso, _EXIF_DATE)


def _gdal_capture_date(path: Path, date_item: str | None) -> CaptureDate:
    """Read the capture date a GDAL-readable raster's metadata states.

    Asks the TIFF ``DateTime`` tag first, then an EXIF IFD if the container exposes one, then the
    stated ``date_item`` in the default metadata domain (matched case-insensitively), where a
    stitching engine may write the day an orthomosaic was flown. Metadata only: no pixels are
    read.
    """
    import rasterio

    try:
        with rasterio.open(str(path)) as ds:
            tags = ds.tags()
            stated = {
                _TIFF_DATE: tags.get(_TIFF_DATE),
                _EXIF_DATE: ds.tags(ns="EXIF").get(_EXIF_DATE),
            }
            if date_item:
                stated[date_item] = next(
                    (
                        v
                        for k, v in tags.items()
                        if k.lower() == date_item.lower()
                    ),
                    None,
                )
    except Exception as exc:  # noqa: BLE001, rasterio raises driver-specific errors
        return Unreadable(message=f"raster metadata could not be read: {exc}")
    found = next(((k, v) for k, v in stated.items() if v), None)
    if found is None:
        return Unstated()
    item, raw = found
    iso = _iso_date(raw)
    if iso is None:
        return Unreadable(
            message=f"capture date {str(raw)!r} is not a date this reads"
        )
    return Dated(iso, item)


def _capture_iso_date(path: Path, date_item: str | None) -> CaptureDate:
    """Read what one file states of its capture date.

    A raster's ``date_item`` is asked after its own tags (:func:`_gdal_capture_date`).
    :class:`Unstated` is the undated fact: a photo with no EXIF date, a raster stating none, or an
    array file or band group, which has nowhere to put one and is not read. :class:`Unreadable` is
    the different fact that the container itself could not be read this far. The container family
    is the file's :attr:`~tcip_mcp.pipelines.raster_source.SourceHeader.kind`: EXIF in a
    photograph, raster metadata in a TIFF, nothing in any other.
    """
    from tcip_mcp.pipelines.raster_source import SourceHeader

    kind = SourceHeader(path).kind
    if kind == "photo":
        return _photographic_capture_date(path)
    if kind == "tif":
        return _gdal_capture_date(path, date_item)
    return Unstated()


def _iter_source_files(source: str, recursive: bool) -> Iterator[Path]:
    """Yield every file under ``source``: a directory or a glob pattern."""
    src = Path(source)
    found = (
        (src.rglob("*") if recursive else src.iterdir())
        if src.is_dir()
        else map(Path, glob(source, recursive=recursive))
    )
    for p in sorted(found):
        if p.is_file():
            yield p


def _unsupported(path: Path) -> dict[str, str]:
    """Return the refusal of a file whose extension is not one the platform reads."""
    return {
        "source": str(path),
        "reason": f"its extension {path.suffix.lower()!r} is not one the platform reads "
        f"({', '.join(sorted(IMAGE_EXTS))})",
    }


def _nothing_ingested(
    source: str, refused: list[dict[str, str]], errors: list[dict[str, str]]
) -> str:
    """Return the error of an ingest that placed nothing, naming every refusal and failure."""
    named = [f"{r['source']}: {r['reason']}" for r in refused] + [
        f"{e['source']} could not be copied: {e['error']}" for e in errors
    ]
    counted = f"{len(refused)} file{'' if len(refused) == 1 else 's'} refused"
    if errors:
        counted += f" and {len(errors)} that could not be copied"
    return f"Nothing under {source!r} was ingested, {counted}: " + " | ".join(
        named
    )


def _collision_refusal(
    dest_root: Path,
    resolved_sources: list[tuple[Path, str]],
) -> str | None:
    """Return the whole-call refusal naming every source that would collide on a stem key.

    A source collides when it would create a second logical image under a stem key another
    source, an existing raw file, or an existing band-group manifest already holds in its bucket;
    ``None`` when every source either names a new stem or names the same destination filename an
    existing raw identity already holds at its key.

    The carve-out tests the destination filename only, not the source bytes: such a source is left
    out of this refusal and out of ``identities``, whether or not its own bytes match that file.
    """
    buckets = sorted({bucket for _src, bucket in resolved_sources})
    collisions: dict[str, dict[str, list[Path]]] = {}
    for bucket in buckets:
        # disk_identities is a fixed pre-call snapshot for the re-ingest carve-out below, never
        # mutated: a batch-mate sharing a key must never read as one already on disk.
        disk_identities = bucket_logical_identities(
            dataset_layout.image_dir(dest_root, bucket)
        )
        identities = {
            key: list(paths) for key, paths in disk_identities.items()
        }
        for src_path, src_bucket in resolved_sources:
            if src_bucket != bucket:
                continue
            key = stem_collision_key(src_path.stem)
            dest = dataset_layout.image_path(
                dest_root, bucket, src_path.stem, src_path.suffix
            )
            disk_existing = disk_identities.get(key, [])
            if (
                len(disk_existing) == 1
                and disk_existing[0].suffix.lower() != MANIFEST_EXT
                and disk_existing[0].name == dest.name
            ):
                continue  # the exact re-ingest of a file already on disk, not a second identity
            identities.setdefault(key, []).append(src_path)
            if len(identities[key]) > 1:
                collisions.setdefault(bucket, {})[key] = identities[key]

    if not collisions:
        return None
    lines = [
        f"bucket {bucket!r}, stem {key!r}: "
        + ", ".join(str(p) for p in collisions[bucket][key])
        for bucket in sorted(collisions)
        for key in sorted(collisions[bucket])
    ]
    return (
        "stem collision, refusing the whole call before any byte is copied: "
        + "; ".join(lines)
    )


@tool()
@audited
def ingest_images(
    project: Path,
    source: str,
    copy: bool = True,
    recursive: bool = True,
    raster_date_item: str | None = None,
    *,
    actor: str | None,
) -> IngestManifest | dict[str, str]:
    """Copy raw images into the project, bucketed by the capture date each file states.

    The copy is ``actor``'s.

    Turns a raw folder (or glob) of photos into the canonical layout
    (``images/<YYYY-MM-DD>/<stem><ext>``) under the project. Copies by default; originals are left
    byte-identical; pass ``copy=False`` to move. Refuses the whole call, before anything is copied,
    when a source's destination stem would create a second logical image under a key another
    source, an existing raw file, or an existing band-group manifest already holds in that bucket;
    re-ingesting the exact same destination file is skipped instead, recorded in
    ``skipped_collisions``. Raises
    :class:`~tcip_mcp.pipelines.image_utils.UnreadableBandGroupError`, before anything is copied
    or moved, when a band-group manifest among the sources will not read. Does not annotate,
    split, choose a task, or write ``subjects.json``.

    Each photograph (any file the platform decodes through Pillow, not a TIFF, an array container
    or a band group's manifest or member) is read once and decoded before it is copied, and the
    bytes decoded are the bytes copied; one that will not read is copied nowhere and named in
    ``refused`` with its reason, before an exact re-ingest could skip it. A file whose extension
    the platform does not read is named there too and takes no part in the date read or the
    stem-collision check. When nothing is copied, moved or skipped, the call answers an error
    naming every refusal and every failed copy, and leaves no audit line; a source holding no
    file at all answers that no images were found.

    Each file's bucket is the capture date it states (a photo's EXIF ``DateTimeOriginal``, a
    raster's own date metadata), read from its header only. The capture date never gates
    ingestion: a file that states none, or whose date cannot be read, is copied like any other and
    lands in ``undated/``, its entry in ``files`` carrying why; ``state_capture_date`` moves it
    to the date known for it.

    After copying, the band-group correlation strategies (``pipelines.data.band_groups``) run over
    each touched bucket, writing a ``.bandgroup`` manifest for every sibling-single-band-file
    group found (a multispectral rig that writes one file per band instead of one multi-band file
    per capture).

    Args:
        source: Folder (or glob) of raw images, anywhere on disk.
        copy: Copy (True, default) or move (False) the source images.
        recursive: Recurse into source subfolders.
        raster_date_item: The default-domain metadata item a raster's writer states its capture
            date in (a stitching engine's own item name, matched case-insensitively), asked
            after the raster's TIFF ``DateTime`` tag and EXIF date. Omitted, a raster stating
            neither lands in ``undated/``.

    Returns the :class:`IngestManifest`, whose ``files`` hold one :class:`IngestedFile` per
    ingested file: its ``date`` is told apart by its ``kind``, ``dated`` with the date and the
    metadata item that stated it (``TIFFTAG_DATETIME``, ``EXIF_DateTimeOriginal`` or
    ``raster_date_item``) as its ``source``, ``unstated`` for a file that states none, and
    ``unreadable`` with the ``message`` its container could not be read that far; the last two land
    in ``undated/``. ``found`` counts the files of an extension the platform reads.
    ``skipped_collisions`` names only an exact re-ingest, each ``{stem, source, existing,
    bucket}``; ``refused`` each ``{source, reason}``; ``errors`` each ``{source, error}``, a file
    that could not be read or copied (missing, held, denied); ``band_groups`` is ``{formed,
    refused, manifests}`` over the touched buckets.

    """
    from tcip_mcp.pipelines.image_utils import UnreadablePhotographError
    from tcip_mcp.pipelines.raster_source import SourceHeader

    source = str(located(source, project))
    listed = list(_iter_source_files(source, recursive))
    if not listed:
        return {"error": f"No images found under {source!r}"}
    sources = [p for p in listed if p.suffix.lower() in IMAGE_EXTS]
    refused = [_unsupported(p) for p in listed if p not in sources]

    members: set[Path] = set()
    for manifest in sources:
        if manifest.suffix.lower() == MANIFEST_EXT:
            members.update(
                read_manifest_or_refuse(
                    manifest,
                    "so nothing was copied or moved: "
                    "repair the manifest and ingest again.",
                ).bands.values()
            )

    captured = {
        src_path: _capture_iso_date(src_path, raster_date_item)
        for src_path in sources
    }
    resolved_sources = [
        (src_path, bucket_of(date)) for src_path, date in captured.items()
    ]

    collision_error = _collision_refusal(project, resolved_sources)
    if collision_error is not None:
        return {"error": collision_error}

    copied = 0
    moved = 0
    files: list[IngestedFile] = []
    skipped_collisions: list[dict[str, str]] = []
    errors: list[dict[str, str]] = []
    touched_buckets: set[str] = set()

    for src_path, bucket in resolved_sources:
        date = captured[src_path]
        header = SourceHeader(src_path)
        # A bad file (locked, vanished, unreadable) must not abort the batch. A photograph's
        # bytes are read once: the bytes decoded are the bytes copied.
        data: bytes | None = None
        if header.kind == "photo" and src_path not in members:
            try:
                data = src_path.read_bytes()
                with header.decode_photograph(data):
                    pass
            except UnreadablePhotographError as exc:
                refused.append({"source": str(src_path), "reason": str(exc)})
                continue
            except OSError as exc:
                errors.append({"source": str(src_path), "error": str(exc)})
                continue
        dest = dataset_layout.image_path(
            project, bucket, src_path.stem, src_path.suffix
        )
        if dest.exists():
            # No-overwrite: the exact re-ingest of a file already placed; every other stem
            # collision was already refused above, whole-call.
            skipped_collisions.append(
                {
                    "stem": src_path.stem,
                    "source": str(src_path),
                    "existing": str(dest),
                    "bucket": bucket,
                }
            )
            continue

        # The blob becomes the image only once whole, so a crash mid-copy can't leave a torn one.
        try:
            tcip_store.put_blob(
                dest, src_path.read_bytes() if data is None else data
            )
        except OSError as exc:
            errors.append({"source": str(src_path), "error": str(exc)})
            continue

        if copy:
            copied += 1
        else:
            # Move = copy-then-unlink (works across filesystems, unlike rename). The
            # source is removed only after the destination is fully written.
            try:
                src_path.unlink()
                moved += 1
            except OSError:
                logger.warning(
                    "ingest: could not remove source after move: %s", src_path
                )
                copied += 1

        touched_buckets.add(bucket)
        files.append(
            IngestedFile(source=str(src_path), dest=str(dest), date=date)
        )

    if not files and not skipped_collisions:
        return {"error": _nothing_ingested(source, refused, errors)}
    band_groups_result: dict = {"formed": [], "refused": [], "manifests": []}
    for bucket in sorted(touched_buckets):
        bucket_dir = dataset_layout.image_dir(project, bucket)
        result = detect_and_write_band_groups(bucket_dir)
        for g in result["formed"]:
            band_groups_result["formed"].append({**g, "bucket": bucket})
        for g in result["refused"]:
            band_groups_result["refused"].append({**g, "bucket": bucket})
        band_groups_result["manifests"].extend(result["manifests"])

    return IngestManifest(
        image_root=str(dataset_layout.image_root(project)),
        found=len(sources),
        copied=copied,
        moved=moved,
        files=files,
        skipped_collisions=skipped_collisions,
        refused=refused,
        errors=errors,
        band_groups=band_groups_result,
    )


@tool()
def state_capture_date(
    project: Path,
    images: list[str],
    date: datetime.date,
    rationale: str,
    *,
    actor: str | None,
) -> dict:
    """Move images into the bucket of a capture date stated for them, the move ``actor``'s.

    The date is one their files do not state, or one correcting the date they state.

    Each of ``images`` names a logical image under one dataset's ``images/`` tree, a plain image's
    file or a grouped capture's ``.bandgroup`` manifest
    (:func:`~tcip_mcp.pipelines.image_utils.resolve_image_paths`), and moves whole into
    ``images/<date>/`` in three phases: its files copied there (a grouped capture's band files
    beside its manifest), the call making the bucket directory through the store's own route
    (:func:`tcip_store.ensure_parent`) when it is absent; then every record keyed by its capture
    and stem (its label document, its flags and every proposal run staged for it) re-keyed
    unchanged to the new capture in one transaction with the act's audit line, in the dataset
    root's log, naming
    the images, the date and the rationale; then the original files deleted. A copy or the
    transaction that raises removes what the call made (each copy with its lock file, then the
    directory it made, which stays when another writer's file sits in it) and propagates the
    cause. An image already in that bucket stays.

    Args:
        images: The images to move, each as ``ingest_images`` answers its ``dest``.
        date: The capture date, which names the bucket in ISO ``YYYY-MM-DD``.
        rationale: How the date is known.

    Refuses with nothing moved: images under more than one dataset root; an image a published
    prediction bucket names, naming the bucket, whose record states the capture the image was
    predicted under; a stem the date's bucket already holds, as ``ingest_images`` refuses it; a
    file or record already at an image's new place; and each refusal of the resolver.

    Returns ``{date, moved}``, ``moved`` holding ``{source, dest}`` per file moved.
    """
    from tcip_annotation.flags import flag_key
    from tcip_mcp.audit import audit_line, audit_log_key
    from tcip_mcp.buckets import buckets_under
    from tcip_mcp.pipelines.image_utils import (
        BandGroupRef,
        resolve_image_paths,
        stem_of,
    )
    from tcip_mcp.tools.proposal_tools import (
        PROPOSAL_STAGING_STORE,
        proposal_staging_key,
    )
    from tcip_store.file_backend import lock_file_for

    record_keys = (
        dataset_layout.label_key,
        lambda *at: flag_key(dataset_layout.label_key(*at)),
    )
    bucket = date.isoformat()
    try:
        named = [located(image, project) for image in images]
        root = dataset_layout.source_root(named, what="the images to move")
        logical = resolve_image_paths(named)
    except (LogicalImageError, ValueError) as exc:
        return {"error": str(exc)}
    files: list[Path] = []
    rekeyed: list[tuple[tcip_store.Key, tcip_store.Key]] = []
    bound = {
        (b.date, stem): b.name
        for b in buckets_under(root)
        for stem in b.documents
    }
    held = []
    for path, image in zip(named, logical):
        capture, stem = (
            dataset_layout.parse_image_path(path)[1],
            stem_of(image),
        )
        if capture == bucket:
            continue
        if (capture, stem) in bound:
            held.append(f"{capture}/{stem} (bucket {bound[capture, stem]!r})")
        files += (
            [image.manifest_path, *image.bands.values()]
            if isinstance(image, BandGroupRef)
            else [path]
        )
        rekeyed += [
            (key_of(root, capture, stem), key_of(root, bucket, stem))
            for key_of in record_keys
        ] + [
            (run, proposal_staging_key(root, bucket, stem, run.parts[-1]))
            for run in tcip_store.keys(
                PROPOSAL_STAGING_STORE, str(root), (capture, stem)
            )
        ]
    if held:
        return {
            "error": f"published prediction buckets name {held}: each bucket's record states "
            "the capture its images were predicted under, and a published record is never "
            "rewritten. Publish the predictions again after the date is stated, under a new "
            "bucket."
        }
    bucket_dir = dataset_layout.image_dir(root, bucket)
    dests = [bucket_dir / f.name for f in files]
    taken = [str(d) for d in dests if d.exists()] + [
        str(new.parts) for _old, new in rekeyed if tcip_store.exists(new)
    ]
    collision = _collision_refusal(root, [(f, bucket) for f in files])
    if collision or taken:
        return {
            "error": collision
            or f"{taken} already exist under {root}, and a move never overwrites"
        }

    if not files:
        return {"date": bucket, "moved": []}
    audit = audit_log_key(root)
    minted = bucket_dir in tcip_store.ensure_parent(dests[0])
    copied: list[Path] = []
    try:
        for path, dest in zip(files, dests):
            tcip_store.put_blob(
                dest, path.read_bytes(), expect=tcip_store.Version.ABSENT
            )
            copied.append(dest)
        with tcip_store.transaction(
            audit, *(k for pair in rekeyed for k in pair)
        ) as txn:
            for old, new in rekeyed:
                record = txn.read(old, default=None)
                if record is not None:
                    txn.write(new, record)
                    txn.delete(old)
            txn.append(
                audit,
                audit_line(
                    "state_capture_date",
                    {"images": images, "date": bucket, "rationale": rationale},
                    actor,
                    "ok",
                ).stored(),
            )
    except BaseException:
        for dest in copied:
            tcip_store.delete_blob(dest)
            lock_file_for(dest).unlink(missing_ok=True)
        if minted:
            try:
                bucket_dir.rmdir()
            except OSError as exc:
                if exc.errno != errno.ENOTEMPTY:
                    raise
        raise
    for path in files:
        tcip_store.delete_blob(path)
    return {
        "date": bucket,
        "moved": [
            {"source": str(path), "dest": str(dest)}
            for path, dest in zip(files, dests)
        ],
    }


@tool()
def import_coco(
    project: Path,
    document: str,
    dataset_root: str,
    date: str,
    vertex_spacing: float,
    rationale: str,
    *,
    actor: str | None,
) -> dict:
    """Convert an external COCO document into the dataset's per-image label documents.

    The COCO document is a dataset-level one, and the import is ``actor``'s.

    Every declared category must be a subject the dataset's registry declares, and each image is
    the capture's image of that exact file name (a ``.bandgroup`` capture by stem). Every fault
    found before writing is named together and refuses the import with nothing written: a
    malformed or unregistered category, a malformed record, a duplicate id or file name, two file
    names naming one image, an image not in the capture, or a frame that disagrees with the
    image. The documents and the import's audit line then commit as one store transaction, each
    document checked absent inside it, so a label already there refuses the whole import with
    nothing written; an import that writes no document leaves no event. A crowd region keeps its
    flag and a run-length mask becomes rings. An image with no annotations writes nothing.

    Args:
        document: Path to the COCO ``.json`` (an ``images``/``categories`` key).
        dataset_root: The dataset the images were ingested into.
        date: The capture under ``images/`` the images sit in, which the documents are keyed
            under; one ``list_dates`` does not list refuses. A COCO document states no capture,
            so it is named.
        vertex_spacing: The pixels of each ring's perimeter per vertex a run-length mask's rings
            are simplified to (``mask_contours.mask_to_polygon_rings``, zero keeping every contour
            vertex), recorded on the import's audit line.
        rationale: Why the import simplifies at ``vertex_spacing``, recorded beside it.

    Returns ``{source, vertex_spacing, rationale, written}``, ``source`` the document's path and
    ``written`` the capture's stems of every label document written, by capture.

    """
    from tcip_mcp.pipelines.data.coco_import import import_coco_document

    try:
        return import_coco_document(
            document,
            dataset_root,
            date=date,
            vertex_spacing=vertex_spacing,
            rationale=rationale,
            project=project,
            actor=actor,
        )
    except (LogicalImageError, ValueError, FileNotFoundError) as exc:
        return {"error": str(exc)}


class LabelExport(BaseModel):
    """A dataset's labels as they leave it.

    ``dataset`` is the dataset's identity record, ``subjects`` the registry its labels were made
    under, and ``images`` every image's label records as its dataset stored them, by capture and
    then by the image's file name.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    dataset: dataset_layout.DatasetRecord
    subjects: SubjectRegistry
    images: dataset_layout.CaptureLabels


LABELS_MEMBER = "labels.json"
"""The member of a labels container holding its :class:`LabelExport`."""


@tool()
@audited
def export_labels(
    project: Path, dataset_root: str, destination: str, *, actor: str | None
) -> dict:
    """Write every label document and flags record the dataset holds into a new labels container.

    The export is ``actor``'s.

    The container is a zip file holding one member, ``labels.json``: the dataset's identity
    (``dataset.json``), its subject registry, and for every label document the store holds, by
    capture and by its image's file name (a band group's manifest's), that document and the
    image's flags record, each as stored. Prediction documents and staged proposals do not
    travel. Two exports of one unchanged dataset are equal byte for byte. A label document whose
    capture holds no image of its stem refuses the export, naming it.

    Args:
        dataset_root: The dataset whose labels leave (holds ``images/`` and ``subjects.json``).
        destination: The zip file to write; one that already exists is refused, never written
            over.

    Returns ``{destination, images}``, ``images`` the count of label documents written.

    """
    from tcip_annotation.flags import flag_key
    from tcip_mcp.subject_registry import read_registry
    from tcip_mcp.tools.data_tools import _scan_dataset

    root, dest = located(dataset_root, project), located(destination, project)
    images: dataset_layout.CaptureLabels = {}
    try:
        census = _scan_dataset(str(root))
        named = {
            key: Path(image).name for image, key in census["images"].items()
        }
        for key in census["labels"]:
            capture, stem = key.parts
            if key not in named:
                raise ValueError(
                    f"{capture}/{stem} is a label document of no image of {root}, so no "
                    "file name names it; restore its image (diagnose_project lists every "
                    "such document)"
                )
            images.setdefault(capture, {})[named[key]] = (
                dataset_layout.ImageLabels.model_validate(
                    {
                        "document": tcip_store.read(key),
                        "flags": tcip_store.read(flag_key(key), default=None),
                    }
                )
            )
        exported = LabelExport(
            dataset=dataset_layout.require_dataset_identity(root),
            subjects=read_registry(root),
            images=images,
        )
        with zipfile.ZipFile(dest, "x") as container:
            container.writestr(
                zipfile.ZipInfo(LABELS_MEMBER),
                exported.model_dump_json(indent=2),
                compress_type=zipfile.ZIP_DEFLATED,
            )
    except (
        LogicalImageError,
        ValueError,
        FileExistsError,
        FileNotFoundError,
    ) as exc:
        return {"error": str(exc)}
    return {
        "destination": str(dest),
        "images": sum(len(stems) for stems in images.values()),
    }


@tool()
def import_labels(
    project: Path, container: str, dataset_root: str, *, actor: str | None
) -> dict:
    """Write the labels a container ``export_labels`` wrote into the dataset's captures, as stored.

    The import is ``actor``'s.

    Every image of the container is written for the image of its file name in its capture: its
    label document and its flags record, each as the exporting dataset stored them, so provenance
    and completion marks arrive unchanged. Any fault refuses the whole import with nothing
    written, all of them named: a file name the capture holds no image of, a document whose frame
    is not its image's, a
    subject the dataset's registry does not declare as the container's registry does, and a
    label record already present. The records and one ``labels_imported`` line, naming the
    container, the digest of its bytes and the exporting dataset's identity, commit together.

    Args:
        container: The zip file ``export_labels`` wrote.
        dataset_root: The dataset whose captures hold the same images by capture and file name.

    Returns ``{source, dataset, written}``, ``written`` each capture's stems.

    """
    root, path = located(dataset_root, project), located(container, project)
    try:
        stored = tcip_store.read_blob_versioned(path)
        with zipfile.ZipFile(io.BytesIO(stored.value)) as held:
            exported = LabelExport.model_validate_json(
                held.read(LABELS_MEMBER)
            )
        return dataset_layout.write_label_records(
            root,
            exported.images,
            registry=exported.subjects,
            faults=(),
            source=str(path),
            digest=stored.version.token,
            facts={"dataset": exported.dataset.model_dump(mode="json")},
            actor=actor,
        )
    except (
        LogicalImageError,
        ValueError,
        KeyError,
        zipfile.BadZipFile,
        tcip_store.NotFoundError,
    ) as exc:
        return {"error": str(exc)}
