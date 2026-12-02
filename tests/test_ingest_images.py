"""Ingestion: the workspace resolver and the ``ingest_images`` tool.

The fixtures are synthetic images written under a scratch ``TCIP_WORKSPACE``.
"""

from __future__ import annotations

import os
from datetime import date
from pathlib import Path
from typing import TYPE_CHECKING, NoReturn

import pytest

from tcip_mcp import dataset_layout, workspace
from tcip_mcp.dataset_layout import UNDATED_BUCKET, image_dir, image_root
from tcip_mcp.tools.ingest_tools import (
    IngestManifest,
    bucket_of,
    ingest_images,
)
from tests._audit_fixtures import audit_rows

if TYPE_CHECKING:
    from pydantic import JsonValue

    from tcip_store import Key, Version
    from tcip_store.sqlite_backend import Txn


def _make_image(path: Path, exif_date: str | None = None) -> None:
    """Write a tiny image, embedding ``exif_date`` as EXIF DateTimeOriginal when it is set.

    The date reads 'YYYY:MM:DD HH:MM:SS'.
    """
    from PIL import Image

    path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGB", (32, 24), (100, 110, 120))
    if exif_date:
        exif = Image.Exif()
        exif[0x8769] = {0x9003: exif_date}  # Exif sub-IFD → DateTimeOriginal
        img.save(path, exif=exif)
    else:
        img.save(path)


def _make_raster(path: Path, **metadata: str) -> None:
    """Write a tiny GeoTIFF carrying ``metadata`` in GDAL's default metadata domain."""
    import rasterio

    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(
        str(path),
        "w",
        driver="GTiff",
        width=8,
        height=8,
        count=3,
        dtype="uint8",
    ) as ds:
        ds.update_tags(**metadata)


def _make_tagged_tiff(path: Path, datetime_tag: str) -> None:
    """Write a tiny TIFF whose DateTime tag (306) states ``datetime_tag``."""
    import numpy as np
    import tifffile

    path.parent.mkdir(parents=True, exist_ok=True)
    tifffile.imwrite(
        str(path),
        np.zeros((8, 8, 3), np.uint8),
        extratags=[(306, "s", 0, datetime_tag, True)],
    )


# ── workspace resolver ──────────────────────────────────────────────────


def test_the_workspace_from_the_environment_is_the_one_tcip_workspace_names() -> (
    None
):
    assert (
        workspace.workspace_from_environment()
        == Path(os.environ["TCIP_WORKSPACE"]).resolve()
    )


# ── dataset_layout builders ─────────────────────────────────────────────


def test_image_path_builders(tmp_path: Path) -> None:
    assert dataset_layout.image_root(tmp_path) == tmp_path / "images"
    assert (
        dataset_layout.image_dir(tmp_path, "2026-02-11")
        == tmp_path / "images" / "2026-02-11"
    )
    assert (
        dataset_layout.image_path(tmp_path, "2026-02-11", "IMG_1", ".jpg")
        == tmp_path / "images" / "2026-02-11" / "IMG_1.jpg"
    )


def test_list_dates(tmp_path: Path) -> None:
    image_dir(tmp_path, "2026-02-11").mkdir(parents=True)
    image_dir(tmp_path, "2026-03-01").mkdir(parents=True)
    dates = dataset_layout.list_dates(tmp_path)
    assert dates == ["2026-02-11", "2026-03-01"]


# ── ingest_images ───────────────────────────────────────────────────────


def _ingested(
    project: Path, source: Path, **choices: bool | str
) -> IngestManifest:
    """Return the manifest ``ingest_images`` answers for ``source``; a refusal fails."""
    manifest = ingest_images(
        project, source=str(source), actor=None, **choices
    )
    assert isinstance(manifest, IngestManifest), manifest
    return manifest


def _refusal(project: Path, source: Path) -> str:
    """Return the refusal ``ingest_images`` answers for ``source``; a manifest fails."""
    refused = ingest_images(project, source=str(source), actor=None)
    assert isinstance(refused, dict), refused
    return refused["error"]


def _entries(manifest: IngestManifest) -> dict[str, tuple[str, str]]:
    """Return each ingested file's bucket and its date's source, else its date's kind.

    The entries are keyed by source file name.
    """
    return {
        Path(f.source).name: (
            bucket_of(f.date),
            f.date.source if f.date.kind == "dated" else f.date.kind,
        )
        for f in manifest.files
    }


def _unreadable(manifest: IngestManifest) -> list[str]:
    """Return each ingested file's reason its capture date could not be read, where it has one."""
    return [
        f.date.message for f in manifest.files if f.date.kind == "unreadable"
    ]


def test_ingest_exif_buckets_and_undated(
    project: Path, tmp_path: Path
) -> None:
    """Ingest buckets each file by its EXIF date, and a file nothing dates as undated.

    Each ingested file has one entry naming its bucket and what dated it, a file no source
    dated in the undated bucket with no source.
    """
    src = tmp_path / "raw"
    _make_image(src / "a.jpg", exif_date="2026:02:11 10:30:00")
    _make_image(src / "b.jpg", exif_date="2026:02:11 11:00:00")
    _make_image(src / "c.jpg", exif_date="2026:03:01 09:00:00")
    _make_image(src / "no_exif.png")  # no EXIF → undated

    manifest = _ingested(project, src)

    assert _entries(manifest) == {
        "a.jpg": ("2026-02-11", "EXIF_DateTimeOriginal"),
        "b.jpg": ("2026-02-11", "EXIF_DateTimeOriginal"),
        "c.jpg": ("2026-03-01", "EXIF_DateTimeOriginal"),
        "no_exif.png": (UNDATED_BUCKET, "unstated"),
    }
    assert manifest.copied == 4
    assert manifest.moved == 0
    assert Path(manifest.image_root) == image_root(project)

    assert (image_dir(project, "2026-02-11") / "a.jpg").is_file()
    assert (image_dir(project, "2026-03-01") / "c.jpg").is_file()
    assert (image_dir(project, UNDATED_BUCKET) / "no_exif.png").is_file()


def test_ingested_bytes_read_back_through_the_image_path(
    project: Path, tmp_path: Path
) -> None:
    """Ingested bytes read back byte-identical through the image path.

    The writer is the real ingest_images tool. The reader is tcip_store's blob read at
    dataset_layout.image_path(root, date, stem, ext): the bytes it hands back are byte-identical
    to the source file ingest copied from, not merely present.
    """
    import tcip_store as ts

    src = tmp_path / "raw"
    _make_image(src / "a.jpg", exif_date="2026:02:11 10:30:00")

    _ingested(project, src)

    path = dataset_layout.image_path(project, "2026-02-11", "a", ".jpg")
    stored = ts.read_blob_versioned(path).value
    assert stored == (src / "a.jpg").read_bytes()


def test_ingest_buckets_a_raster_by_the_capture_date_its_metadata_states(
    project: Path, tmp_path: Path
) -> None:
    """Ingest buckets a raster by the capture date a named metadata item states.

    A raster whose writer states its capture date in a metadata item the ingest names lands in
    that date's bucket, the manifest naming the item that answered; the same raster with no item
    named states no date the ingest reads, so it lands undated, unreported.
    """
    src = tmp_path / "raw"
    _make_raster(src / "mosaic.tif", capture_date="2025-09-16")

    manifest = _ingested(project, src, raster_date_item="capture_date")

    assert _entries(manifest) == {"mosaic.tif": ("2025-09-16", "capture_date")}
    assert _unreadable(manifest) == []
    assert (image_dir(project, "2025-09-16") / "mosaic.tif").is_file()

    unnamed = _ingested(project, src)
    assert _entries(unnamed) == {"mosaic.tif": (UNDATED_BUCKET, "unstated")}
    assert _unreadable(unnamed) == []


def test_ingest_buckets_a_tiff_by_its_own_datetime_tag(
    project: Path, tmp_path: Path
) -> None:
    src = tmp_path / "raw"
    _make_tagged_tiff(src / "plot.tif", "2026:04:05 08:00:00")

    manifest = _ingested(project, src)

    assert _entries(manifest) == {
        "plot.tif": ("2026-04-05", "TIFFTAG_DATETIME")
    }
    assert _unreadable(manifest) == []


def test_ingest_leaves_a_raster_that_states_no_date_undated_and_unreported(
    project: Path, tmp_path: Path
) -> None:
    """A raster stating no capture date ingests undated, with no unreadable-date report."""
    src = tmp_path / "raw"
    _make_raster(src / "plain.tif")

    manifest = _ingested(project, src)

    assert _entries(manifest) == {"plain.tif": (UNDATED_BUCKET, "unstated")}
    assert _unreadable(manifest) == []


def test_ingest_leaves_a_photo_without_an_exif_date_undated_and_unreported(
    project: Path, tmp_path: Path
) -> None:
    src = tmp_path / "raw"
    _make_image(src / "no_exif.png")

    manifest = _ingested(project, src)

    assert _entries(manifest) == {"no_exif.png": (UNDATED_BUCKET, "unstated")}
    assert _unreadable(manifest) == []


def test_ingest_still_ingests_a_tiff_whose_capture_date_cannot_be_read(
    project: Path, tmp_path: Path
) -> None:
    """Ingest copies a TIFF whose capture date cannot be read, and names it.

    A ``.tif`` holding no image is copied and counted with no error, buckets undated, and is
    named in the unreadable-date report.
    """
    name = "broken.tif"
    src = tmp_path / "raw"
    src.mkdir(parents=True)
    (src / name).write_bytes(b"this is not an image at all")

    manifest = _ingested(project, src)

    assert manifest.copied == 1
    assert manifest.errors == []
    assert (image_dir(project, UNDATED_BUCKET) / name).is_file()

    assert _entries(manifest) == {name: (UNDATED_BUCKET, "unreadable")}
    assert len(_unreadable(manifest)) == 1


def test_ingest_refuses_a_photograph_holding_no_image(
    project: Path, tmp_path: Path
) -> None:
    """A ``.jpg`` holding no image is refused by name and copied nowhere.

    The call copies nothing, so it answers an error naming the photograph and writes no images
    tree.
    """
    src = tmp_path / "raw"
    src.mkdir(parents=True)
    broken = src / "broken.jpg"
    broken.write_bytes(b"this is not an image at all")

    refusal = _refusal(project, src)

    assert f"The photograph at {broken} could not be read" in refusal
    assert not image_root(project).exists()


def test_ingest_reports_an_exif_date_it_cannot_read_as_a_date(
    project: Path, tmp_path: Path
) -> None:
    src = tmp_path / "raw"
    _make_image(src / "odd.jpg", exif_date="whenever")

    manifest = _ingested(project, src)

    assert _entries(manifest) == {"odd.jpg": (UNDATED_BUCKET, "unreadable")}
    (reason,) = _unreadable(manifest)
    assert "whenever" in reason


@pytest.mark.parametrize("stated", ["date_from", "detect_band_groups"])
def test_ingest_takes_no_bucket_or_detection_choice(
    project: Path, tmp_path: Path, stated: str
) -> None:
    """Ingest takes no bucket choice and no band-group detection choice.

    A call stating ``date_from`` or ``detect_band_groups`` raises ``TypeError`` naming it and
    writes no ``images`` directory.
    """
    src = tmp_path / "raw"
    _make_image(src / "a.jpg", exif_date="2026:02:11 10:30:00")

    with pytest.raises(TypeError, match=stated):
        ingest_images(project, source=str(src), **{stated: "none"}, actor=None)
    assert not image_root(project).exists()


def test_ingest_copies_leave_originals_byte_identical(
    project: Path, tmp_path: Path
) -> None:
    src = tmp_path / "raw"
    _make_image(src / "a.jpg", exif_date="2026:02:11 10:30:00")
    before = (src / "a.jpg").read_bytes()

    ingest_images(project, source=str(src), actor=None)

    assert (src / "a.jpg").is_file()  # original still there
    assert (src / "a.jpg").read_bytes() == before  # byte-identical
    dest = image_dir(project, "2026-02-11") / "a.jpg"
    assert dest.read_bytes() == before  # exact copy (EXIF preserved)


def test_ingest_move_removes_originals(project: Path, tmp_path: Path) -> None:
    src = tmp_path / "raw"
    _make_image(src / "a.jpg", exif_date="2026:02:11 10:30:00")

    manifest = _ingested(project, src, copy=False)

    assert (manifest.moved, manifest.copied) == (1, 0)
    assert not (src / "a.jpg").exists()  # original moved away
    assert (image_dir(project, "2026-02-11") / "a.jpg").is_file()


def test_ingest_two_sources_with_one_stem_refuse_the_whole_call(
    project: Path, tmp_path: Path
) -> None:
    # Two source subfolders each holding dup.png (no EXIF → both target undated/dup.png).
    src = tmp_path / "raw"
    _make_image(src / "sub1" / "dup.png")
    _make_image(src / "sub2" / "dup.png")

    refusal = _refusal(project, src)

    assert "dup.png" in refusal
    assert UNDATED_BUCKET in refusal
    assert not image_root(project).exists()


def test_ingest_same_stem_in_two_different_buckets_is_admitted(
    project: Path, tmp_path: Path
) -> None:
    """One stem ingested into two different buckets is admitted.

    foo.jpg into one date and foo.png into another land side by side: the collision key is
    scoped per bucket.
    """
    src = tmp_path / "raw"
    _make_image(src / "foo.jpg", exif_date="2026:02:11 10:00:00")
    _make_image(src / "foo.png", exif_date="2026:03:01 10:00:00")

    _ingested(project, src)

    assert (image_dir(project, "2026-02-11") / "foo.jpg").is_file()
    assert (image_dir(project, "2026-03-01") / "foo.png").is_file()


def test_ingest_same_stem_different_ext_refuses_the_whole_call(
    project: Path, tmp_path: Path
) -> None:
    # Labels pair by stem alone, so IMG_1.jpg and IMG_1.png in one bucket would share one
    # label file: neither has landed yet, so the whole call refuses rather than picking one.
    src = tmp_path / "raw"
    _make_image(src / "IMG_1.jpg", exif_date="2026:02:11 10:00:00")
    _make_image(src / "IMG_1.png", exif_date="2026:02:11 10:05:00")

    assert "IMG_1" in _refusal(project, src)
    assert not image_root(project).exists()


def test_ingest_stem_collision_across_two_calls_refuses_naming_both_files(
    project: Path, tmp_path: Path
) -> None:
    """A stem collision across two ingest calls refuses naming both files.

    One call places foo.jpg, a later call offers foo.png into the same bucket. The bucket keeps
    holding foo.jpg alone; nothing from the second call lands.
    """
    src1 = tmp_path / "raw1"
    _make_image(src1 / "foo.jpg", exif_date="2026:02:11 10:00:00")
    _ingested(project, src1)

    placed = image_dir(project, "2026-02-11") / "foo.jpg"
    original_bytes = placed.read_bytes()

    src2 = tmp_path / "raw2"
    _make_image(src2 / "foo.png", exif_date="2026:02:11 11:00:00")
    refusal = _refusal(project, src2)

    assert "foo.jpg" in refusal and "foo.png" in refusal
    assert placed.is_file()
    assert not (image_dir(project, "2026-02-11") / "foo.png").exists()
    assert placed.read_bytes() == original_bytes


def test_ingest_case_variant_stem_collision_across_two_calls_refuses(
    project: Path, tmp_path: Path
) -> None:
    """A case-variant stem collision across two ingest calls refuses naming both files.

    Foo.jpg then foo.png: different exact stems, one case-folded key.
    """
    src1 = tmp_path / "raw1"
    _make_image(src1 / "Foo.jpg", exif_date="2026:02:11 10:00:00")
    _ingested(project, src1)

    placed = image_dir(project, "2026-02-11") / "Foo.jpg"
    original_bytes = placed.read_bytes()

    src2 = tmp_path / "raw2"
    _make_image(src2 / "foo.png", exif_date="2026:02:11 11:00:00")
    refusal = _refusal(project, src2)

    assert "Foo.jpg" in refusal and "foo.png" in refusal
    assert placed.is_file()
    assert not (image_dir(project, "2026-02-11") / "foo.png").exists()
    assert placed.read_bytes() == original_bytes


def test_ingest_admits_a_source_after_a_band_group_manifest_with_a_different_stem(
    project: Path, tmp_path: Path
) -> None:
    """A manifest at one stem does not block an ordinary source at another stem in its bucket."""
    from tests._producer_fixtures import write_band_group

    src = tmp_path / "raw"
    _make_image(src / "plain.png")
    _ingested(project, src)

    bucket_dir = image_dir(project, UNDATED_BUCKET)
    band_a = bucket_dir / "cap_G.tif"
    band_b = bucket_dir / "cap_R.tif"
    band_a.write_bytes(b"a")
    band_b.write_bytes(b"b")
    write_band_group(
        bucket_dir,
        "cap",
        {"Green": band_a, "Red": band_b},
        central_wavelength_nm=None,
    )

    src2 = tmp_path / "raw2"
    _make_image(src2 / "other.png")
    _ingested(project, src2)
    assert (bucket_dir / "other.png").is_file()


def test_ingest_after_a_band_group_manifest_refuses_naming_the_manifest(
    project: Path, tmp_path: Path
) -> None:
    """Ingest at a band-group manifest's own stem refuses naming the manifest, copying nothing."""
    from tests._producer_fixtures import write_band_group

    src = tmp_path / "raw"
    _make_image(src / "plain.png")
    _ingested(project, src)

    bucket_dir = image_dir(project, UNDATED_BUCKET)
    band_a = bucket_dir / "cap_G.tif"
    band_b = bucket_dir / "cap_R.tif"
    band_a.write_bytes(b"a")
    band_b.write_bytes(b"b")
    write_band_group(
        bucket_dir,
        "cap",
        {"Green": band_a, "Red": band_b},
        central_wavelength_nm=None,
    )

    src2 = tmp_path / "raw2"
    _make_image(src2 / "cap.jpg")

    assert "cap.bandgroup" in _refusal(project, src2)
    assert not (bucket_dir / "cap.jpg").exists()


def test_ingest_survives_a_bad_file_mid_batch(
    project: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    src = tmp_path / "raw"
    _make_image(src / "good1.png")
    _make_image(src / "bad.png")
    _make_image(src / "good2.png")

    import tcip_store

    real_put = tcip_store.put_blob

    def flaky_put(
        path: Path, data: bytes, **kwargs: Version | None
    ) -> Version:
        if Path(path).stem == "bad":
            raise OSError("simulated locked file")
        return real_put(path, data, **kwargs)

    monkeypatch.setattr(tcip_store, "put_blob", flaky_put)

    manifest = _ingested(project, src)

    assert manifest.copied == 2  # the two good files still landed
    assert len(manifest.errors) == 1
    assert manifest.errors[0]["source"].endswith("bad.png")


def test_ingest_reingest_is_idempotent_via_collision_skip(
    project: Path, tmp_path: Path
) -> None:
    src = tmp_path / "raw"
    _make_image(src / "a.jpg", exif_date="2026:02:11 10:30:00")
    ingest_images(project, source=str(src), actor=None)
    # Second run: dest already exists → skipped, nothing copied.
    second = _ingested(project, src)
    assert second.copied == 0
    assert len(second.skipped_collisions) == 1


def _undated_labeled(
    project: Path, tmp_path: Path, name: str = "a.png"
) -> Path:
    """Ingest one image undated, label it with one box, and return the image's path."""
    from tests._producer_fixtures import box_annotation, label_image

    src = tmp_path / "raw"
    _make_image(src / name)
    (entry,) = _ingested(project, src).files
    assert bucket_of(entry.date) == dataset_layout.UNDATED_BUCKET
    label_image(entry.dest, [box_annotation(2, 2, 10, 10)], 32, 24)
    return Path(entry.dest)


STATED = date(2026, 5, 15)
"""The capture date the stated-date tests state."""


def _image_records(image: Path, staging_ids: list[str]) -> list:
    """Return the keys of ``image``'s label document, flags and each of its staged runs."""
    from tcip_annotation.flags import flag_key
    from tcip_mcp.tools.proposal_tools import proposal_staging_key

    label = dataset_layout.label_key_of(image)
    return [
        label,
        flag_key(label),
        *(
            proposal_staging_key(*dataset_layout.parse_image_path(image), run)
            for run in staging_ids
        ),
    ]


def test_a_stated_date_moves_an_undated_image_with_every_record_keyed_by_it(
    project: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A stated date moves an undated image with its label, flags and staged proposals.

    The label document, the flags record and the staged proposals of the moved image all
    answer at its new capture, unchanged, and none is left at the old one.
    """
    import tcip_store as ts
    from tcip_annotation.flags import FlagRequest
    from tcip_mcp.tools.ingest_tools import state_capture_date
    from tcip_mcp.tools.proposal_tools import propose_annotations
    from tests._mapping_fixtures import CROP
    from tests._producer_fixtures import (
        install_stub_proposer,
        register_dataset_at,
        saved_annotations,
    )

    image = _undated_labeled(project, tmp_path)
    register_dataset_at(project, project, crop=CROP)
    dataset_layout.save_label_document(
        project,
        dataset_layout.label_key_of(image),
        [{"subject": "bud", "bbox": [2, 2, 10, 10]}],
        width=32,
        height=24,
        author="user:tester",
        actor=None,
        gestures=dataset_layout.Gestures(
            flag=(FlagRequest(text="check", target=None),)
        ),
    )

    install_stub_proposer(
        monkeypatch,
        [
            {
                "candidate_id": 0,
                "bbox": [4.0, 4.0, 12.0, 12.0],
                "area": 64,
                "score": 0.9,
                "engine_meta": {},
                "rings": [
                    [(4.0, 4.0), (12.0, 4.0), (12.0, 12.0), (4.0, 12.0)]
                ],
            }
        ],
    )
    runs = [
        propose_annotations(
            project, image_path=str(image), engine="stub", actor=None
        ).staging_id
        for _ in range(2)
    ]
    assert None not in runs, runs
    before = saved_annotations(image)
    records = [ts.read(key) for key in _image_records(image, runs)]

    moved = state_capture_date(
        project,
        images=[str(image)],
        date=STATED,
        rationale="the field book dates this walk",
        actor=None,
    )

    dest = image_dir(project, "2026-05-15") / "a.png"
    assert moved == {
        "date": "2026-05-15",
        "moved": [{"source": str(image), "dest": str(dest)}],
    }
    assert dest.is_file() and not image.exists()
    assert saved_annotations(dest) == before
    assert [ts.read(key) for key in _image_records(dest, runs)] == records
    assert not any(ts.exists(key) for key in _image_records(image, runs))
    (line,) = audit_rows(project, "state_capture_date")
    assert line["status"] == "ok"
    assert line["arguments"] == {
        "images": [str(image)],
        "date": "2026-05-15",
        "rationale": "the field book dates this walk",
    }


def test_a_stated_date_whose_records_fail_to_commit_changes_nothing(
    project: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A stated date whose records fail to commit changes nothing.

    A records transaction that raises after the files were copied leaves no copy in the new
    bucket, the image and its label document where they were, and no audit line.
    """
    import tcip_store as ts
    from tcip_mcp.tools.ingest_tools import state_capture_date
    from tcip_store.sqlite_backend import Txn

    image = _undated_labeled(project, tmp_path)

    def refused(self: Txn, key: Key, value: JsonValue) -> NoReturn:
        raise ts.StoreBusyError(key, 0.0)

    monkeypatch.setattr(Txn, "write", refused)
    with pytest.raises(ts.StoreBusyError):
        state_capture_date(
            project,
            images=[str(image)],
            date=STATED,
            rationale="known",
            actor=None,
        )
    monkeypatch.undo()

    assert image.is_file()
    assert not image_dir(project, "2026-05-15").exists()
    assert ts.exists(dataset_layout.label_key_of(image))
    assert audit_rows(project, "state_capture_date") == []


def test_a_failed_stated_date_keeps_another_writers_file_in_the_bucket_it_made(
    project: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failed stated date keeps another writer's file in the bucket the call made.

    A file another writer lands in the bucket the call made survives the call's cleanup, and
    so does the bucket; the call's own copy is gone.
    """
    import tcip_store as ts
    from tcip_mcp.tools.ingest_tools import state_capture_date
    from tcip_store.sqlite_backend import Txn

    image = _undated_labeled(project, tmp_path)
    bucket_dir = image_dir(project, "2026-05-15")

    def refused(self: Txn, key: Key, value: JsonValue) -> NoReturn:
        (bucket_dir / "stranger.png").write_bytes(b"another writer's")
        raise ts.StoreBusyError(key, 0.0)

    monkeypatch.setattr(Txn, "write", refused)
    with pytest.raises(ts.StoreBusyError):
        state_capture_date(
            project,
            images=[str(image)],
            date=STATED,
            rationale="known",
            actor=None,
        )
    monkeypatch.undo()

    assert (bucket_dir / "stranger.png").is_file()
    assert not (bucket_dir / "a.png").exists()
    assert image.is_file()


def test_a_stated_date_makes_its_bucket_through_the_store_route(
    project: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A stated date makes its bucket through the store's parent-making route.

    The bucket directory the move needs is made by the store's parent-making route, whose
    answer names it.
    """
    import tcip_store as ts
    from tcip_mcp.tools.ingest_tools import state_capture_date

    image = _undated_labeled(project, tmp_path)
    route = ts.ensure_parent
    answers = []

    def recorded(path: Path) -> list[Path]:
        answers.append(route(path))
        return answers[-1]

    monkeypatch.setattr(ts, "ensure_parent", recorded)
    state_capture_date(
        project,
        images=[str(image)],
        date=STATED,
        rationale="known",
        actor=None,
    )

    assert answers == [[image_dir(project, "2026-05-15")]]


def test_a_failed_stated_date_leaves_the_empty_bucket_a_racer_made(
    project: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failed stated date leaves the empty bucket a racer made.

    A bucket directory another writer makes between the store route's walk and its own
    ``mkdir`` is not the call's to remove: it survives the call's failure, empty.
    """
    import tcip_store as ts
    from tcip_mcp.tools.ingest_tools import state_capture_date
    from tcip_store.sqlite_backend import Txn

    image = _undated_labeled(project, tmp_path)
    bucket_dir = image_dir(project, "2026-05-15")
    make = Path.mkdir
    raced = []

    def refused(self: Txn, key: Key, value: JsonValue) -> NoReturn:
        raise ts.StoreBusyError(key, 0.0)

    def racer_first(
        self: Path, *args: int | bool, **kwargs: int | bool
    ) -> None:
        if self == bucket_dir and not raced:
            raced.append(self)
            make(self)
        make(self, *args, **kwargs)

    monkeypatch.setattr(Txn, "write", refused)
    monkeypatch.setattr(Path, "mkdir", racer_first)
    with pytest.raises(ts.StoreBusyError):
        state_capture_date(
            project,
            images=[str(image)],
            date=STATED,
            rationale="known",
            actor=None,
        )
    monkeypatch.undo()

    assert bucket_dir.is_dir()
    assert list(bucket_dir.iterdir()) == []
    assert image.is_file()


def test_a_failed_stated_date_raises_its_cause_when_its_bucket_fills_before_removal(
    project: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failed stated date raises its own cause when its bucket fills before removal.

    Another writer's file landing in the bucket the call made just before the call removes it
    keeps the bucket and the file, and the transaction's own error propagates with no removal
    error in front of it.
    """
    import tcip_store as ts
    from tcip_mcp.tools.ingest_tools import state_capture_date
    from tcip_store.sqlite_backend import Txn

    image = _undated_labeled(project, tmp_path)
    bucket_dir = image_dir(project, "2026-05-15")
    remove = Path.rmdir

    def refused(self: Txn, key: Key, value: JsonValue) -> NoReturn:
        raise ts.StoreBusyError(key, 0.0)

    def landed_first(self: Path) -> None:
        if self == bucket_dir:
            (bucket_dir / "stranger.png").write_bytes(b"another writer's")
        remove(self)

    monkeypatch.setattr(Txn, "write", refused)
    monkeypatch.setattr(Path, "rmdir", landed_first)
    with pytest.raises(ts.StoreBusyError) as raised:
        state_capture_date(
            project,
            images=[str(image)],
            date=STATED,
            rationale="known",
            actor=None,
        )
    monkeypatch.undo()

    assert raised.value.__context__ is None
    assert (bucket_dir / "stranger.png").is_file()
    assert not (bucket_dir / "a.png").exists()


def test_a_failed_stated_date_raises_a_refused_bucket_removal(
    project: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failed stated date raises a refused removal of its bucket.

    A permission error removing the bucket the call made propagates, chained to the
    transaction's error.
    """
    import tcip_store as ts
    from tcip_mcp.tools.ingest_tools import state_capture_date
    from tcip_store.sqlite_backend import Txn

    image = _undated_labeled(project, tmp_path)

    def refused(self: Txn, key: Key, value: JsonValue) -> NoReturn:
        raise ts.StoreBusyError(key, 0.0)

    def denied(self: Path) -> NoReturn:
        raise PermissionError("access denied")

    monkeypatch.setattr(Txn, "write", refused)
    monkeypatch.setattr(Path, "rmdir", denied)
    with pytest.raises(PermissionError) as raised:
        state_capture_date(
            project,
            images=[str(image)],
            date=STATED,
            rationale="known",
            actor=None,
        )
    monkeypatch.undo()

    assert isinstance(raised.value.__context__, ts.StoreBusyError)


def test_a_stated_date_whose_first_copy_fails_raises_that_cause(
    project: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The first copy failing propagates its own error and leaves no bucket behind."""
    import tcip_store as ts
    from tcip_mcp.tools.ingest_tools import state_capture_date

    image = _undated_labeled(project, tmp_path)

    def unavailable(*args: object, **kwargs: object) -> NoReturn:
        raise OSError("disk unavailable")

    monkeypatch.setattr(ts, "put_blob", unavailable)
    with pytest.raises(OSError, match="disk unavailable"):
        state_capture_date(
            project,
            images=[str(image)],
            date=STATED,
            rationale="known",
            actor=None,
        )
    monkeypatch.undo()

    assert not image_dir(project, "2026-05-15").exists()
    assert image.is_file()


def test_a_stated_date_refuses_an_image_a_published_bucket_names(
    project: Path, tmp_path: Path
) -> None:
    from tcip_mcp.buckets import Document, Proposed, publish
    from tcip_mcp.pipelines.data.selection import ClassScope
    from tcip_mcp.pipelines.execution import NoPass
    from tcip_mcp.tools.ingest_tools import state_capture_date
    from tests._mapping_fixtures import CROP
    from tests._producer_fixtures import register_dataset_at

    image = _undated_labeled(project, tmp_path)
    register_dataset_at(project, project, crop=CROP)
    publish(
        project,
        "proposals",
        [Document(str(image), {"annotations": []})],
        producer=Proposed(proposed_by="agent:test"),
        scope=ClassScope(),
        execution=NoPass(),
        raster_path=None,
        raster_identity=None,
        assessment_id=None,
        actor=None,
    )

    refused = state_capture_date(
        project,
        images=[str(image)],
        date=STATED,
        rationale="known",
        actor=None,
    )

    assert "proposals" in refused["error"]
    assert image.is_file()
    assert not image_dir(project, "2026-05-15").exists()


def test_a_stated_date_over_images_under_two_roots_refuses_naming_both(
    project: Path, tmp_path: Path
) -> None:
    """A stated date over images ingested under two dataset roots refuses, moving nothing.

    One image is ingested into the project and one into a second root; the refusal is the one
    root reading's sentence for the images to move, both roots named, and neither image moves.
    """
    from tcip_mcp.tools.ingest_tools import state_capture_date
    from tests._producer_fixtures import (
        ingested_unregistered,
        two_roots_refusal,
    )

    here = _undated_labeled(project, tmp_path)
    _make_image(tmp_path / "raw-other" / "b.png")
    other = tmp_path / "other"
    there = ingested_unregistered(other, tmp_path / "raw-other") / "b.png"

    refused = state_capture_date(
        project,
        images=[str(here), str(there)],
        date=STATED,
        rationale="known",
        actor=None,
    )

    assert refused == {
        "error": two_roots_refusal([project, other], "the images to move")
    }, refused
    assert "bucket" not in refused["error"], refused
    assert here.is_file() and there.is_file()


def test_a_stated_date_over_an_image_under_no_image_tree_refuses_naming_it(
    project: Path, tmp_path: Path
) -> None:
    """A stated date over an image moved out of every image tree refuses, naming the image.

    An ingested image is moved by hand to a directory no dataset root's image tree holds; the
    refusal is the no-image-tree sentence for the images to move, and nothing is made.
    """
    import shutil

    from tcip_mcp.tools.ingest_tools import state_capture_date
    from tests._producer_fixtures import unrooted_refusal

    loose = tmp_path / "loose" / "a.png"
    loose.parent.mkdir()
    shutil.move(_undated_labeled(project, tmp_path), loose)

    refused = state_capture_date(
        project,
        images=[str(loose)],
        date=STATED,
        rationale="known",
        actor=None,
    )

    assert refused == {
        "error": unrooted_refusal(loose, "the images to move")
    }, refused
    assert "bucket" not in refused["error"], refused
    assert loose.is_file()
    assert not image_dir(project, "2026-05-15").exists()


def test_a_stated_date_is_refused_by_its_type_unless_it_is_a_date() -> None:
    """A stated date is refused by the parameter's type unless it is a calendar date.

    The MCP call refuses a ``date`` that is no calendar date by the parameter's own type, and
    admits an ISO date.
    """
    from tests._server_calls import called_through_the_server

    def called(stated: str) -> str:
        return called_through_the_server(
            "state_capture_date",
            {"images": ["a.png"], "date": stated, "rationale": "known"},
        )

    refused = called("../escape")
    assert "validation error" in refused
    assert "date" in refused.split("Arguments")[-1]
    assert "validation error" not in called("2026-05-15")


def test_ingest_no_images_found(project: Path, tmp_path: Path) -> None:
    empty = tmp_path / "empty"
    empty.mkdir()
    _refusal(project, empty)
    assert not image_root(project).exists()


def test_ingest_non_recursive_skips_subfolders(
    project: Path, tmp_path: Path
) -> None:
    src = tmp_path / "raw"
    _make_image(src / "top.png")
    _make_image(src / "sub" / "deep.png")

    assert list(_entries(_ingested(project, src, recursive=False))) == [
        "top.png"
    ]


def test_ingest_writes_audit_entry(project: Path, tmp_path: Path) -> None:
    src = tmp_path / "raw"
    _make_image(src / "a.png")
    ingest_images(project, source=str(src), actor=None)

    assert any(
        e["status"] == "ok" for e in audit_rows(project, "ingest_images")
    )


def test_inspect_project_counts_canonical_images(
    project: Path, tmp_path: Path
) -> None:
    from tcip_mcp.tools.project_tools import inspect_project

    src = tmp_path / "raw"
    _make_image(src / "a.jpg", exif_date="2026:02:11 10:30:00")
    _make_image(src / "b.png")
    ingest_images(project, source=str(src), actor=None)

    status = inspect_project(project)
    assert status["reading"]["kind"] == "read"
    assert status["image_count"] == 2
    assert "2026-02-11" in status["dates"]
    assert UNDATED_BUCKET in status["dates"]


def test_ingest_after_import_admits_a_second_date(tmp_path: Path) -> None:
    """A project the import door lands takes a second date's ingest, keeping its project id."""
    from tcip_mcp.project_record import read_record
    from tcip_mcp.tools.project_tools import (
        ZipBundle,
        archive_project,
        import_project,
    )
    from tests._web_fixtures import new_project

    dest = tmp_path.parent / "reopened"
    made = new_project(tmp_path)
    project = made.root
    src1 = tmp_path / "raw1"
    _make_image(src1 / "a.jpg", exif_date="2026:02:11 10:30:00")
    _ingested(project, src1)

    zip_path = tmp_path.parent / "export.zip"
    exported = archive_project(project, ZipBundle(output_path=str(zip_path)))
    assert "error" not in exported

    imported = import_project(str(zip_path), str(dest))
    assert "error" not in imported

    src2 = tmp_path / "raw2"
    _make_image(src2 / "b.jpg", exif_date="2026:03:01 10:30:00")
    _ingested(dest, src2)
    assert read_record(dest).id == made.id

    assert (image_dir(dest, "2026-03-01") / "b.jpg").is_file()
