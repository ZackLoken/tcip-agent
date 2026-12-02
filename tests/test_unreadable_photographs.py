"""A photograph that will not read is refused by name: at ingest, at inference and at each door.

The photographs are written the way a camera or a damaged copy leaves them: a readable frame, a
twelve-byte file holding a JPEG's first bytes and nothing else, and a JPEG whose header reads and
whose pixels stop halfway. A photograph that goes bad after ingest is written over its ingested
copy in place.
"""

from __future__ import annotations

import io
import json
import math
import struct
import zlib
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pytest
from PIL import Image

from tcip_mcp.dataset_layout import (
    UNDATED_BUCKET,
    bucket_key,
    image_dir,
    image_root,
)
from tcip_mcp.pipelines.execution import Stated
from tcip_mcp.pipelines.image_utils import LogicalImageError
from tcip_mcp.tools.ingest_tools import IngestManifest, ingest_images
from tests._audit_fixtures import audit_rows
from tests._mapping_fixtures import CROP
from tests._training_values import RATIONALE

if TYPE_CHECKING:
    from tcip_web.routes.inference import InferenceJob

TWELVE_BYTES = b"\xff\xd8\xff\xe0\x00\x10JFIF\x00\x01"
"""A JPEG's start-of-image marker and the first bytes of its JFIF segment, and nothing else."""
REPLACE = "replace it with a readable copy of the original."
"""How the refusal of one damaged photograph ends."""
DATE = "2025-06-01"
SIZE = 64


def _jpeg(size: int = SIZE, mode: str = "RGB", fmt: str = "JPEG") -> bytes:
    """Return the bytes of a ``size`` px square noise frame in ``mode``, encoded as ``fmt``."""
    shape = (size, size) if mode == "L" else (size, size, len(mode))
    pixels = np.random.default_rng(size).integers(
        0, 255, shape, dtype=np.uint8
    )
    buf = io.BytesIO()
    Image.fromarray(pixels, mode).save(buf, fmt)
    return buf.getvalue()


def _readable(path: Path, size: int = SIZE) -> Path:
    """Write a readable noise JPEG at ``path``, its directory made; return ``path``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(_jpeg(size))
    return path


def _twelve(path: Path) -> Path:
    """Write :data:`TWELVE_BYTES` at ``path``, its directory made; return ``path``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(TWELVE_BYTES)
    return path


def _cut(path: Path, fmt: str = "JPEG", mode: str = "RGB") -> Path:
    """Write the first half of a noise frame's bytes at ``path``; return ``path``.

    Its header reads and its pixels stop halfway.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    whole = _jpeg(SIZE, mode, fmt)
    path.write_bytes(whole[: len(whole) // 2])
    return path


def _png_chunk(kind: bytes, body: bytes) -> bytes:
    """Return one PNG chunk: its length, ``kind``, ``body`` and their CRC."""
    crc = zlib.crc32(kind + body)
    return struct.pack(">I", len(body)) + kind + body + struct.pack(">I", crc)


def _oversized(path: Path) -> Path:
    """Write at ``path`` a PNG header stating more pixels than Pillow opens; return ``path``.

    Its square side is the least whose area passes twice ``Image.MAX_IMAGE_PIXELS``, the limit
    past which ``Image.open`` raises ``DecompressionBombError``; no pixel data follows.
    """
    side = math.isqrt(2 * Image.MAX_IMAGE_PIXELS) + 1
    header = struct.pack(">IIBBBBB", side, side, 8, 0, 0, 0, 0)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", header)
        + _png_chunk(b"IEND", b"")
    )
    return path


def _broken_chunk(path: Path) -> Path:
    """Write at ``path`` a PNG whose second pixel chunk's type is zeroed; return ``path``.

    Its header reads, and Pillow's decode meets the broken chunk once the first is consumed.
    """
    whole = bytearray(_jpeg(256, "RGB", "PNG"))
    second = whole.find(b"IDAT", whole.find(b"IDAT") + 4)
    assert second > 0, "the frame was written in one pixel chunk"
    whole[second : second + 4] = bytes(4)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(bytes(whole))
    return path


PIXEL_FRAME = np.random.default_rng(256).integers(
    0, 255, (256, 256, 3), dtype=np.uint8
)
"""An RGB noise frame whose PNG Pillow writes in several pixel chunks."""
SHORT_PHYS = _png_chunk(b"pHYs", b"\x00\x00")
"""A ``pHYs`` chunk of two bytes, which Pillow refuses as shorter than nine."""


def _oversized_text() -> bytes:
    """Return a ``zTXt`` chunk of XMP that inflates past Pillow's ``MAX_TEXT_CHUNK``."""
    from PIL import PngImagePlugin

    spaces = b" " * (2 * PngImagePlugin.MAX_TEXT_CHUNK)
    return _png_chunk(
        b"zTXt", b"XML:com.adobe.xmp\x00\x00" + zlib.compress(spaces)
    )


def _frame_with_chunk(path: Path, chunk: bytes, place: str) -> Path:
    """Write at ``path`` :data:`PIXEL_FRAME`'s PNG holding ``chunk``; return ``path``.

    ``place`` puts ``chunk`` before the pixel chunks, between the first two, or after the last.
    """
    buf = io.BytesIO()
    Image.fromarray(PIXEL_FRAME, "RGB").save(buf, "PNG")
    whole = buf.getvalue()
    parts, at = [], 8
    while at < len(whole):
        (length,) = struct.unpack(">I", whole[at : at + 4])
        parts.append(whole[at : at + 12 + length])
        at += 12 + length
    pixels = [i for i, part in enumerate(parts) if part[4:8] == b"IDAT"]
    assert len(pixels) > 1, "the frame was written in one pixel chunk"
    at = {"before": pixels[0], "between": pixels[1], "after": pixels[-1] + 1}[
        place
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(
        b"\x89PNG\r\n\x1a\n" + b"".join([*parts[:at], chunk, *parts[at:]])
    )
    return path


def _damaged_pixels(path: Path, after: bytes) -> Path:
    """Write :data:`PIXEL_FRAME`'s PNG with ``after`` past its pixels and its pixels damaged.

    Sixty-four bytes of the second pixel chunk's compressed data are zeroed, its length, type and
    checksum left whole. Returns ``path``.
    """
    whole = bytearray(_frame_with_chunk(path, after, "after").read_bytes())
    data = whole.find(b"IDAT", whole.find(b"IDAT") + 4) + 4 + 1000
    whole[data : data + 64] = bytes(64)
    path.write_bytes(bytes(whole))
    return path


def _read_frame(path: Path) -> np.ndarray:
    """Return the pixels the platform's reader decodes from the photograph at ``path``."""
    from tcip_mcp.pipelines.raster_source import SourceHeader

    with SourceHeader(path).open_at_route_count() as source:
        return np.asarray(source.image)


def _beyond_the_pixel_limit() -> str:
    """Return how a refusal for a photograph past Pillow's pixel limit ends."""
    limit = 2 * Image.MAX_IMAGE_PIXELS / 1_000_000
    return f"it states more pixels than the platform opens, {limit:.1f} megapixels."


def _ingested(project: Path, source: Path) -> IngestManifest:
    """Return the manifest ``ingest_images`` answers for ``source``; an error answer fails."""
    manifest = ingest_images(project, source=str(source), actor=None)
    assert isinstance(manifest, IngestManifest), manifest
    return manifest


def _refusal(project: Path, source: Path) -> str:
    """Return the error ``ingest_images`` answers for ``source``; a manifest fails."""
    answer = ingest_images(project, source=str(source), actor=None)
    assert isinstance(answer, dict), answer
    return answer["error"]


def _placed(manifest: IngestManifest) -> set[str]:
    """Return the file names ``manifest`` names as ingested."""
    return {Path(f.dest).name for f in manifest.files}


# ── the reader ─────────────────────────────────────────────────────────


def test_a_twelve_byte_photograph_refuses_its_header_read_naming_it(
    tmp_path: Path,
) -> None:
    from tcip_mcp.pipelines.raster_source import SourceHeader

    photo = _twelve(tmp_path / "plot.jpg")

    with pytest.raises(LogicalImageError) as refused:
        SourceHeader(photo).frame_at(3)

    assert str(refused.value) == (
        f"The photograph at {photo} could not be read (Truncated File Read); {REPLACE}"
    )


def test_a_twelve_byte_photograph_refuses_its_open_naming_it(
    tmp_path: Path,
) -> None:
    from tcip_mcp.pipelines.raster_source import SourceHeader

    photo = _twelve(tmp_path / "plot.jpg")

    with pytest.raises(LogicalImageError) as refused:
        SourceHeader(photo).open_at_route_count()

    assert str(refused.value) == (
        f"The photograph at {photo} could not be read (Truncated File Read); {REPLACE}"
    )


def test_a_photograph_with_cut_pixels_reads_its_header_and_refuses_its_decode(
    tmp_path: Path,
) -> None:
    """A JPEG cut halfway answers its frame from its header and refuses its decode by name."""
    from tcip_mcp.pipelines.raster_source import SourceHeader

    photo = _cut(tmp_path / "plot.jpg")

    assert SourceHeader(photo).frame_at(3) == (SIZE, SIZE)
    with pytest.raises(LogicalImageError) as refused:
        SourceHeader(photo).open_at_route_count()

    sentence = str(refused.value)
    assert sentence.startswith(
        f"The photograph at {photo} could not be read (image file is truncated"
    ), sentence
    assert sentence.endswith(REPLACE), sentence


def test_a_band_group_with_a_member_whose_pixels_are_cut_refuses_naming_that_member(
    tmp_path: Path,
) -> None:
    """A band group whose photographic member was cut after grouping refuses naming the member.

    The group is the detector's own, formed over two single-band PNGs by an explicit grouping;
    the second member is then cut, and the open of the group names it.
    """
    from tcip_mcp.pipelines.data.band_groups import (
        detect_and_write_band_groups,
    )
    from tcip_mcp.pipelines.image_utils import list_logical_images
    from tcip_mcp.pipelines.raster_source import open_raster

    capture = image_dir(tmp_path, DATE)
    capture.mkdir(parents=True)
    for band in ("b1", "b2"):
        (capture / f"aux_{band}.png").write_bytes(_jpeg(SIZE, "L", "PNG"))
    grouped = detect_and_write_band_groups(
        capture,
        explicit_groups={"aux": {"b1": "aux_b1.png", "b2": "aux_b2.png"}},
    )
    assert grouped["formed"], grouped
    member = _cut(capture / "aux_b2.png", "PNG", "L")

    with pytest.raises(LogicalImageError) as refused:
        open_raster(list_logical_images(capture)["aux"], 2)

    assert str(refused.value).startswith(
        f"The photograph at {member} could not be read ("
    ), refused.value


# ── ingest ─────────────────────────────────────────────────────────────


def test_ingest_refuses_a_cut_photograph_and_copies_the_readable_ones_beside_it(
    project: Path, tmp_path: Path
) -> None:
    """A batch holding one photograph that will not read copies the rest and names that one.

    The refused photograph is named with its reason and copied nowhere; the call's audit line is
    written, since files were copied.
    """
    raw = tmp_path / "raw"
    _readable(raw / "a.jpg")
    cut = _cut(raw / "b.jpg")
    _readable(raw / "c.jpg")

    manifest = _ingested(project, raw)

    assert _placed(manifest) == {"a.jpg", "c.jpg"}
    assert manifest.copied == 2
    assert manifest.errors == []
    (refused,) = manifest.refused
    assert refused["source"] == str(cut)
    assert refused["reason"].startswith(
        f"The photograph at {cut} could not be read (image file is truncated"
    ), refused
    assert not list(image_root(project).rglob("b.jpg"))
    assert [row["status"] for row in audit_rows(project, "ingest_images")] == [
        "ok"
    ]


def test_ingest_of_nothing_readable_answers_every_refusal_and_writes_no_line(
    project: Path, tmp_path: Path
) -> None:
    """An ingest that copies nothing answers an error naming each refusal, with no audit line.

    The folder holds a twelve-byte photograph and a file of an extension the platform does not
    read; the error counts them and names each with its reason, nothing is copied and no line
    says an ingest happened.
    """
    raw = tmp_path / "raw"
    photo = _twelve(raw / "plot.jpg")
    notes = raw / "notes.txt"
    notes.write_bytes(b"field notes")

    error = _refusal(project, raw)

    assert "2 files refused" in error, error
    assert (
        f"The photograph at {photo} could not be read (Truncated File Read)"
        in error
    ), error
    assert str(notes) in error and "'.txt'" in error, error
    assert not image_root(project).exists()
    assert audit_rows(project, "ingest_images") == []


def test_an_empty_folder_still_answers_that_no_images_were_found(
    project: Path, tmp_path: Path
) -> None:
    empty = tmp_path / "empty"
    empty.mkdir()

    assert _refusal(project, empty) == f"No images found under {str(empty)!r}"


def test_a_file_the_platform_does_not_read_is_refused_and_its_photograph_imports(
    project: Path, tmp_path: Path
) -> None:
    """``plot.txt`` beside ``plot.jpg`` is refused by its extension and the photograph imports.

    The unsupported file takes no part in the stem-collision check.
    """
    raw = tmp_path / "raw"
    _readable(raw / "plot.jpg")
    notes = raw / "plot.txt"
    notes.write_bytes(b"field notes")

    manifest = _ingested(project, raw)

    assert _placed(manifest) == {"plot.jpg"}
    (refused,) = manifest.refused
    assert refused["source"] == str(notes)
    assert "'.txt'" in refused["reason"], refused


def test_a_corrupt_source_is_refused_rather_than_skipped_as_a_reingest(
    project: Path, tmp_path: Path
) -> None:
    """A source that went bad since its first ingest is refused, never reported as a re-ingest.

    The copy already placed keeps its bytes.
    """
    raw = tmp_path / "raw"
    source = _readable(raw / "a.jpg")
    (placed,) = _ingested(project, raw).files
    first = Path(placed.dest).read_bytes()
    _cut(source)

    error = _refusal(project, raw)

    assert f"The photograph at {source} could not be read" in error, error
    assert Path(placed.dest).read_bytes() == first


def test_a_photograph_removed_mid_ingest_is_an_error_and_the_batch_goes_on(
    project: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A photograph removed after it was listed is answered under ``errors``; the rest copy."""
    from tcip_mcp.tools import ingest_tools

    raw = tmp_path / "raw"
    _readable(raw / "a.jpg")
    gone = _readable(raw / "gone.jpg")
    dated = ingest_tools._capture_iso_date

    def removed_once_dated(
        path: Path, date_item: str | None
    ) -> ingest_tools.CaptureDate:
        date = dated(path, date_item)
        if path == gone:
            gone.unlink()
        return date

    monkeypatch.setattr(ingest_tools, "_capture_iso_date", removed_once_dated)

    manifest = _ingested(project, raw)

    (error,) = manifest.errors
    assert error["source"] == str(gone)
    assert _placed(manifest) == {"a.jpg"}
    assert manifest.refused == []


def test_a_photograph_held_open_exclusively_is_an_error_and_the_batch_goes_on(
    project: Path, tmp_path: Path
) -> None:
    """A photograph another process holds against reading is answered under ``errors``."""
    from tests._verified_checkpoint_fixtures import read_denied

    raw = tmp_path / "raw"
    _readable(raw / "a.jpg")
    held = _readable(raw / "held.jpg")

    with read_denied(held):
        manifest = _ingested(project, raw)

    (error,) = manifest.errors
    assert error["source"] == str(held)
    assert _placed(manifest) == {"a.jpg"}
    assert manifest.refused == []


def test_a_photograph_whose_exif_block_will_not_read_is_copied_saying_so(
    project: Path, tmp_path: Path
) -> None:
    """A PNG whose pixels decode and whose EXIF block will not read is copied, undated, saying so.

    Its EXIF travels as a raw-profile text chunk whose body is not hexadecimal, so Pillow's
    ``getexif`` raises on it; the date it answers names the EXIF block, not the image header.
    """
    from PIL.PngImagePlugin import PngInfo

    raw = tmp_path / "raw"
    raw.mkdir()
    info = PngInfo()
    info.add_text("Raw profile type exif", "\nexif\n      8\nzzzzzzzzzzzzzzzz")
    Image.new("RGB", (16, 16), (40, 40, 40)).save(
        raw / "odd.png", pnginfo=info
    )

    manifest = _ingested(project, raw)

    (entry,) = manifest.files
    assert entry.date.kind == "unreadable"
    assert entry.date.message.startswith("EXIF block could not be read"), entry
    assert (image_dir(project, UNDATED_BUCKET) / "odd.png").is_file()
    assert manifest.refused == []


def test_every_readable_kind_still_ingests_exactly_as_it_did(
    project: Path, tmp_path: Path
) -> None:
    """Every file that reads is copied as before, its bytes unchanged, and nothing is refused.

    The folder holds a photograph stating no date, one whose DateTimeOriginal is not a date, a
    two-band photograph, a GeoTIFF, a ``.npy``, a valid ``.npz``, readable JPEG bytes named
    ``.heic`` and a band group the platform's own writer recorded with its bands.
    """
    import rasterio

    from tests._producer_fixtures import write_grouped_capture

    raw = tmp_path / "raw"
    raw.mkdir()
    Image.new("RGB", (16, 16), (90, 90, 90)).save(raw / "plain.png")
    exif = Image.Exif()
    exif[0x8769] = {0x9003: "whenever"}
    Image.new("RGB", (16, 16), (80, 80, 80)).save(
        raw / "odd_date.jpg", exif=exif
    )
    Image.new("LA", (16, 16), (70, 255)).save(raw / "two_band.png")
    with rasterio.open(
        str(raw / "mosaic.tif"),
        "w",
        driver="GTiff",
        width=8,
        height=8,
        count=3,
        dtype="uint8",
    ):
        pass
    np.save(raw / "stack.npy", np.zeros((8, 8, 5), np.uint16))
    np.savez(raw / "stack_z.npz", np.zeros((8, 8, 5), np.uint16))
    (raw / "phone.heic").write_bytes(_jpeg(16))
    write_grouped_capture(raw, "cap", ("Green", "Red"), 8)
    sources = sorted(p for p in raw.iterdir())

    manifest = _ingested(project, raw)

    assert _placed(manifest) == {p.name for p in sources}
    for entry in manifest.files:
        assert Path(entry.dest).read_bytes() == Path(entry.source).read_bytes()
    assert manifest.errors == [] and manifest.refused == [], manifest


def test_a_heic_photograph_with_no_decoder_installed_is_refused_saying_so(
    project: Path, tmp_path: Path
) -> None:
    """A ``.heic`` that will not identify is refused naming the missing decoder, not damage."""
    if ".heic" in Image.registered_extensions():
        pytest.skip("this environment has a decoder for .heic installed")
    raw = tmp_path / "raw"
    _readable(raw / "a.jpg")
    phone = raw / "phone.heic"
    phone.write_bytes(b"ftypheic, bytes no installed decoder reads")

    manifest = _ingested(project, raw)

    assert _placed(manifest) == {"a.jpg"}
    (refused,) = manifest.refused
    assert refused == {
        "source": str(phone),
        "reason": f"The photograph at {phone} could not be read (no decoder for .heic "
        "files is installed in this environment).",
    }


def test_a_photograph_stating_more_pixels_than_pillow_opens_is_refused_and_the_rest_copy(
    project: Path, tmp_path: Path
) -> None:
    """A PNG whose header states more pixels than Pillow opens is named, the files after it copy.

    Its reason is Pillow's own refusal of its open.
    """
    raw = tmp_path / "raw"
    _readable(raw / "a.jpg")
    huge = _oversized(raw / "huge.png")
    _readable(raw / "z.jpg")
    with pytest.raises(Image.DecompressionBombError) as pillow:
        Image.open(huge)

    manifest = _ingested(project, raw)

    assert _placed(manifest) == {"a.jpg", "z.jpg"}
    assert manifest.refused == [
        {
            "source": str(huge),
            "reason": f"The photograph at {huge} could not be read ({pillow.value}); "
            f"{_beyond_the_pixel_limit()}",
        }
    ]


@pytest.mark.parametrize("place", ["before", "between"])
def test_a_truncated_chunk_before_or_among_the_pixel_chunks_is_refused_and_the_rest_copy(
    project: Path, tmp_path: Path, place: str
) -> None:
    """A PNG whose cut-short ``pHYs`` comes before or among its pixel chunks is refused by name."""
    raw = tmp_path / "raw"
    _readable(raw / "a.jpg")
    short = _frame_with_chunk(raw / "short.png", SHORT_PHYS, place)

    manifest = _ingested(project, raw)

    assert _placed(manifest) == {"a.jpg"}
    (refused,) = manifest.refused
    assert refused["source"] == str(short)
    assert refused["reason"].startswith(
        f"The photograph at {short} could not be read ("
    ), refused
    assert refused["reason"].endswith(REPLACE), refused


@pytest.mark.parametrize(
    "chunk",
    [SHORT_PHYS, _oversized_text()],
    ids=["short_phys", "oversized_xmp"],
)
def test_a_photograph_whose_pixels_decode_whole_is_copied_whatever_chunk_follows_them(
    project: Path, tmp_path: Path, chunk: bytes
) -> None:
    """A PNG whose pixel chunks decode whole is copied and read, though Pillow refuses a later one.

    The chunk after the pixels is a cut-short ``pHYs`` or XMP inflating past Pillow's text limit;
    the copy reads back as the frame written.
    """
    raw = tmp_path / "raw"
    _readable(raw / "a.jpg")
    _frame_with_chunk(raw / "tagged.png", chunk, "after")

    manifest = _ingested(project, raw)

    assert _placed(manifest) == {"a.jpg", "tagged.png"}
    assert manifest.refused == []
    (copied,) = (
        Path(f.dest) for f in manifest.files if f.dest.endswith(".png")
    )
    assert np.array_equal(_read_frame(copied), PIXEL_FRAME)


def test_damaged_pixels_are_refused_for_their_damage_whatever_chunk_follows_them(
    project: Path, tmp_path: Path
) -> None:
    """A PNG with damaged pixels is refused for that damage, though a later chunk is refused too.

    The same damage with nothing after the pixels and with XMP past Pillow's text limit after
    them gives one reason, apart from the path.
    """
    raw = tmp_path / "raw"
    _readable(raw / "a.jpg")
    _damaged_pixels(raw / "plain.png", b"")
    _damaged_pixels(raw / "tagged.png", _oversized_text())

    manifest = _ingested(project, raw)

    assert _placed(manifest) == {"a.jpg"}
    reasons = {
        Path(r["source"]).name: r["reason"].replace(
            r["source"], "<photograph>"
        )
        for r in manifest.refused
    }
    assert reasons["tagged.png"] == reasons["plain.png"], reasons


def test_a_photograph_whose_decode_meets_a_broken_chunk_is_refused_and_the_rest_copy(
    project: Path, tmp_path: Path
) -> None:
    """A PNG whose header reads and whose decode meets a broken chunk is named with its reason."""
    raw = tmp_path / "raw"
    _readable(raw / "a.jpg")
    broken = _broken_chunk(raw / "broken.png")

    manifest = _ingested(project, raw)

    assert _placed(manifest) == {"a.jpg"}
    (refused,) = manifest.refused
    assert refused["source"] == str(broken)
    assert refused["reason"].startswith(
        f"The photograph at {broken} could not be read (broken PNG file"
    ), refused
    assert refused["reason"].endswith(REPLACE), refused


# ── inference over a capture ───────────────────────────────────────────


@pytest.fixture
def checkpoint(tmp_path: Path) -> str:
    """Return a checkpoint a run under ``tmp_path`` produced and registered."""
    pytest.importorskip("torch")
    from tests._verified_checkpoint_fixtures import registered_checkpoint

    return registered_checkpoint(tmp_path)


UNTILED = Stated(tile=False, conf=0.4, rationale=RATIONALE)
"""An untiled detector pass at a sample confidence."""


def _capture(project: Path) -> Path:
    """Return the capture :data:`DATE` of the dataset ``orchard``, registered in ``project``."""
    from tests._producer_fixtures import register_dataset_at

    root = project / "orchard"
    capture = image_dir(root, DATE)
    capture.mkdir(parents=True)
    register_dataset_at(project, root, crop=CROP)
    return capture


def _inferred(
    project: Path, checkpoint: str, capture: Path, **more: object
) -> dict:
    """Return ``run_inference``'s answer over ``capture`` publishing ``out/<DATE>``."""
    from tcip_mcp.tools.inference_tools import run_inference

    return run_inference(
        project,
        checkpoint,
        str(capture),
        bucket=f"out/{DATE}",
        stated=UNTILED,
        actor=None,
        **more,
    )


def _published(capture: Path) -> bool:
    import tcip_store

    return tcip_store.exists(bucket_key(capture.parent.parent, f"out/{DATE}"))


def test_inference_names_every_photograph_whose_header_will_not_read_in_one_answer(
    tmp_path: Path, checkpoint: str
) -> None:
    """Two photographs that went bad after ingest are named in one answer, nothing published.

    A dry run answers the same sentence.
    """
    capture = _capture(tmp_path)
    _readable(capture / "a.jpg")
    b = _twelve(capture / "b.jpg")
    c = _twelve(capture / "c.jpg")
    expected = (
        f"The photographs at {b} (Truncated File Read) and {c} (Truncated File Read) "
        "could not be read; replace each with a readable copy of the original."
    )

    assert _inferred(tmp_path, checkpoint, capture) == {"error": expected}
    assert _inferred(tmp_path, checkpoint, capture, dry_run=True) == {
        "error": expected
    }
    assert not _published(capture)


def test_inference_names_a_photograph_whose_pixels_fail_mid_pass_and_publishes_nothing(
    tmp_path: Path, checkpoint: str
) -> None:
    capture = _capture(tmp_path)
    _readable(capture / "a.jpg")
    cut = _cut(capture / "b.jpg")

    answer = _inferred(tmp_path, checkpoint, capture)

    assert set(answer) == {"error"}, answer
    assert answer["error"].startswith(
        f"The photograph at {cut} could not be read (image file is truncated"
    ), answer
    assert not _published(capture)


def test_inference_names_a_photograph_stating_more_pixels_than_pillow_opens(
    tmp_path: Path, checkpoint: str
) -> None:
    """A capture holding a PNG whose header Pillow refuses as too large answers one sentence."""
    capture = _capture(tmp_path)
    _readable(capture / "a.jpg")
    huge = _oversized(capture / "huge.png")
    with pytest.raises(Image.DecompressionBombError) as pillow:
        Image.open(huge)

    assert _inferred(tmp_path, checkpoint, capture) == {
        "error": f"The photograph at {huge} could not be read ({pillow.value}); "
        f"{_beyond_the_pixel_limit()}"
    }
    assert not _published(capture)


def test_inference_reads_a_photograph_whose_pixels_decode_whole_before_a_refused_chunk(
    tmp_path: Path, checkpoint: str
) -> None:
    """A capture holding a PNG with XMP past Pillow's text limit after its pixels is inferred."""
    capture = _capture(tmp_path)
    _readable(capture / "a.jpg")
    _frame_with_chunk(capture / "tagged.png", _oversized_text(), "after")

    answer = _inferred(tmp_path, checkpoint, capture)

    assert "error" not in answer, answer
    assert _published(capture)


def test_ingest_and_inference_give_one_reason_for_one_cut_photograph(
    project: Path, tmp_path: Path, checkpoint: str
) -> None:
    """Ingest's reason for a cut photograph and inference's answer for it agree but for its path.

    The same bytes are refused at ingest from the raw folder and met mid-pass in a capture.
    """
    raw = tmp_path / "raw"
    _readable(raw / "a.jpg")
    source = _cut(raw / "b.jpg")
    capture = _capture(tmp_path)
    _readable(capture / "a.jpg")
    met = capture / "b.jpg"
    met.write_bytes(source.read_bytes())

    answer = _inferred(tmp_path, checkpoint, capture)
    (refused,) = _ingested(project, raw).refused

    assert refused["reason"].replace(str(source), "<photograph>") == answer[
        "error"
    ].replace(str(met), "<photograph>")


def test_the_web_job_ends_at_a_bad_header_before_predicting_and_at_cut_pixels_after(
    tmp_path: Path, checkpoint: str
) -> None:
    """The web job fails with the sentence: before any prediction, or after its progress moved.

    A capture whose second photograph's header will not read ends before its first prediction;
    one whose second photograph's pixels are cut ends with one image done. Neither publishes.
    """
    pytest.importorskip("fastapi")
    from tcip_web.jobstore import Failed
    from tcip_web.routes.inference import _worker
    from tests._web_fixtures import inference_job

    capture = _capture(tmp_path)
    _readable(capture / "a.jpg")
    bad = _twelve(capture / "b.jpg")

    def job() -> InferenceJob:
        return inference_job(
            capture,
            tmp_path,
            bucket=f"out/{DATE}",
            checkpoint_path=checkpoint,
            stated=UNTILED,
        )

    first = job()
    _worker(first)

    assert first.state == Failed(
        error=f"The photograph at {bad} could not be read (Truncated File Read); {REPLACE}"
    )
    assert first.done == 0
    assert not _published(capture)

    cut = _cut(bad)
    again = job()
    _worker(again)

    assert isinstance(again.state, Failed), again.state
    assert again.state.error.startswith(
        f"The photograph at {cut} could not be read (image file is truncated"
    ), again.state
    assert (again.done, again.total) == (1, 2)
    assert not _published(capture)


# ── the doors that read a photograph's frame ───────────────────────────


def _photographed(path: Path) -> tuple[Path, Path]:
    """Make ``path`` a registered project holding one ingested photograph ``a.png`` of ``bud``.

    The project is made by ``named_project``, the photograph brought in by ``ingest_images``,
    the registry written by ``write_subject_registry`` and the dataset registered by
    ``register_dataset``. Returns the root and the photograph's ingested path.
    """
    from tcip_mcp.tools.annotation_tools import write_subject_registry
    from tests._producer_fixtures import register_dataset_at
    from tests._web_fixtures import named_project

    root = named_project(path, path.name).root
    raw = path.parent / f"{path.name}-raw"
    raw.mkdir()
    Image.new("RGB", (SIZE, SIZE), (60, 70, 80)).save(raw / "a.png")
    (entry,) = _ingested(root, raw).files
    written = write_subject_registry(
        root,
        str(root),
        subjects={"bud": {"description": "one bud"}},
        actor=None,
    )
    assert "error" not in written, written
    register_dataset_at(root, root, crop=CROP)
    return root, Path(entry.dest)


def _named(answer: object, photo: Path) -> None:
    """Assert ``answer`` is an error answer whose sentence names ``photo`` as unreadable."""
    assert isinstance(answer, dict) and set(answer) == {"error"}, answer
    assert (
        f"The photograph at {photo} could not be read (Truncated File Read)"
        in answer["error"]
    ), answer


def test_a_raster_pass_over_a_photograph_that_went_bad_answers_its_sentence(
    tmp_path: Path,
) -> None:
    pytest.importorskip("torch")
    from tcip_mcp.tools.inference_tools import run_inference
    from tests._verified_checkpoint_fixtures import (
        SAMPLE_DETECTOR_PASS,
        SAMPLE_OVERLAP,
        project_checkpoint,
    )

    root, photo = _photographed(tmp_path / "proj")
    checkpoint = project_checkpoint(root)
    _twelve(photo)

    answer = run_inference(
        root,
        checkpoint,
        raster_path=str(photo),
        bucket="out/raster",
        stated=Stated(
            tile_size=32, overlap=SAMPLE_OVERLAP, **SAMPLE_DETECTOR_PASS
        ),
        actor=None,
    )

    _named(answer, photo)


def test_a_proposal_over_a_photograph_that_went_bad_answers_its_sentence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tcip_mcp.tools.proposal_tools import propose_annotations
    from tests._producer_fixtures import install_stub_proposer

    root, photo = _photographed(tmp_path / "proj")
    install_stub_proposer(monkeypatch, [])
    _twelve(photo)

    answer = propose_annotations(
        root, image_path=str(photo), engine="stub", actor=None
    )

    _named(answer, photo)


def test_a_coco_import_over_a_photograph_that_went_bad_answers_its_sentence(
    tmp_path: Path,
) -> None:
    from tcip_mcp.tools.ingest_tools import import_coco

    root, photo = _photographed(tmp_path / "proj")
    document = tmp_path / "labels.json"
    document.write_text(
        json.dumps(
            {
                "images": [
                    {
                        "id": 1,
                        "file_name": "a.png",
                        "width": SIZE,
                        "height": SIZE,
                    }
                ],
                "annotations": [
                    {
                        "id": 1,
                        "image_id": 1,
                        "category_id": 1,
                        "bbox": [2.0, 2.0, 10.0, 10.0],
                        "iscrowd": 0,
                    }
                ],
                "categories": [{"id": 1, "name": "bud"}],
            }
        ),
        encoding="utf-8",
    )
    _twelve(photo)

    answer = import_coco(
        root,
        str(document),
        str(root),
        date=photo.parent.name,
        vertex_spacing=0.0,
        rationale="a sample reason the test states",
        actor=None,
    )

    _named(answer, photo)


def test_a_label_import_over_a_photograph_that_went_bad_answers_its_sentence(
    tmp_path: Path,
) -> None:
    from tcip_mcp.tools.ingest_tools import export_labels, import_labels
    from tests._producer_fixtures import label_image

    first, labeled = _photographed(tmp_path / "first")
    label_image(
        labeled, [{"subject": "bud", "bbox": [4, 4, 20, 20]}], project=first
    )
    container = tmp_path / "labels.zip"
    exported = export_labels(first, str(first), str(container), actor=None)
    assert "error" not in exported, exported
    second, photo = _photographed(tmp_path / "second")
    _twelve(photo)

    answer = import_labels(second, str(container), str(second), actor=None)

    _named(answer, photo)


def test_scoring_a_photograph_that_went_bad_answers_its_sentence(
    tmp_path: Path,
) -> None:
    from tcip_mcp.buckets import Document, Proposed, publish
    from tcip_mcp.pipelines.data.selection import ClassScope
    from tcip_mcp.pipelines.execution import NoPass
    from tcip_mcp.tools.annotation_tools import score_predictions
    from tests._producer_fixtures import label_image

    root, photo = _photographed(tmp_path / "proj")
    label_image(
        photo, [{"subject": "bud", "bbox": [4, 4, 20, 20]}], project=root
    )
    publish(
        root,
        "proposals",
        [Document(str(photo), {"annotations": []})],
        producer=Proposed(proposed_by="agent:test"),
        scope=ClassScope(),
        execution=NoPass(),
        raster_path=None,
        raster_identity=None,
        assessment_id=None,
        actor=None,
    )
    _twelve(photo)

    answer = score_predictions(
        root, str(photo), "proposals", iou_threshold=0.5, conf_threshold=0.0
    )

    _named(answer, photo)
