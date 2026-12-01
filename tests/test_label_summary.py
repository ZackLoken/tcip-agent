"""``summarize_labels`` answers what a dataset's label documents hold, per capture and subject.

The dataset is built through the platform's own producers: a person's boxes and completion marks
through the label save, a tool's annotations through ``save_annotations``, a staged proposal
through ``stage_proposals`` accepted by a person's save, and records stating their own provenance
through ``import_coco``. Every expected count is worked by hand from those calls.
"""

from __future__ import annotations

import json
import shutil
from typing import TYPE_CHECKING

import pytest

from tcip_mcp.dataset_layout import Decisions, Gestures, image_dir, label_key
from tests._mapping_fixtures import CROP
from tests._producer_fixtures import (
    label_image,
    mark_complete,
    register_dataset_at,
    staged_box,
    write_image,
)

if TYPE_CHECKING:
    from pathlib import Path

    import mcp.types as mcp_types

    from tcip_mcp.workspace import BoundProject

FIRST, SECOND, THIRD = "2025-09-14", "2025-09-21", "2025-09-28"
SIZE = 64
CAPTURES = {
    FIRST: ("drawn", "tooled", "accepted", "negative", "blank"),
    SECOND: ("imported",),
    THIRD: ("removed",),
}
"""Each capture's images by stem."""
ATTRIBUTE = "opening"
REGISTRY = {
    "bud": {
        "description": "one bud",
        "attributes": {
            ATTRIBUTE: {"type": "categorical", "values": ["closed", "open"]}
        },
    },
    "leaf": {"description": "one leaf"},
}
"""The dataset's subject registry: one subject declaring one attribute, one declaring none."""
BREEDER = "user:breeder"
IMPORTER = "user:importer"
MODEL = "model:abc"
IMPORTED_RECORDS = [
    {"category_id": 1, "bbox": [1, 1, 8, 8]},
    {
        "category_id": 1,
        "bbox": [10, 1, 8, 8],
        "created_by": MODEL,
        "created_at": "2025-09-30T23:30:00-05:00",
    },
    {
        "category_id": 1,
        "bbox": [20, 1, 8, 8],
        "attributes": {ATTRIBUTE: "open"},
        "created_by": IMPORTER,
        "created_at": "2025-09-30T12:00:00+00:00",
    },
    {
        "category_id": 1,
        "bbox": [30, 1, 8, 8],
        "created_by": MODEL,
        "created_at": "2025-10-01T00:00:00Z",
        "accepted_by": IMPORTER,
        "accepted_at": "2025-10-02T00:00:00Z",
    },
    {
        "category_id": 2,
        "bbox": [1, 20, 8, 8],
        "created_by": MODEL,
        "created_at": "2025-09-21T10:00:00",
    },
    {
        "category_id": 2,
        "bbox": [10, 20, 8, 8],
        "created_by": MODEL,
        "created_at": "yesterday",
    },
]
"""The one imported image's records, each stating its own provenance or none.

In order: a bud with none; a bud a model made at 23:30 on 30 September five hours west of UTC,
which is October in UTC; a bud a person made in September, its attribute open; a bud a model made
in October that a person accepted; a leaf whose stamp states no zone; a leaf whose stamp is no
instant.
"""


def _image(dataset: Path, stem: str) -> Path:
    """Return the path of the image ``stem`` in ``dataset``'s capture of it."""
    (capture,) = [c for c, stems in CAPTURES.items() if stem in stems]
    return image_dir(dataset, capture) / f"{stem}.png"


def _import(project: Path, dataset: Path) -> None:
    """Import :data:`IMPORTED_RECORDS` as ``imported``'s labels through ``import_coco``."""
    from tcip_mcp.tools.ingest_tools import import_coco
    from tests._training_values import RATIONALE, VERTEX_SPACING

    coco = project / "external.json"
    coco.write_text(
        json.dumps(
            {
                "images": [
                    {
                        "id": 1,
                        "file_name": "imported.png",
                        "width": SIZE,
                        "height": SIZE,
                    }
                ],
                "annotations": [
                    {"id": i, "image_id": 1, **record}
                    for i, record in enumerate(IMPORTED_RECORDS, start=1)
                ],
                "categories": [
                    {"id": 1, "name": "bud"},
                    {"id": 2, "name": "leaf"},
                ],
            }
        ),
        encoding="utf-8",
    )
    answer = import_coco(
        project,
        str(coco),
        str(dataset),
        SECOND,
        VERTEX_SPACING,
        RATIONALE,
        actor=BREEDER,
    )
    assert "error" not in answer, answer


def labeled_dataset(project: Path, bound: BoundProject) -> Path:
    """Build and label the dataset ``<project>/ds``; return its root.

    Its images are written into their captures, its registry by ``write_subject_registry`` and
    it is registered by ``register_dataset``. In the first capture: ``drawn`` holds a person's
    buds open, closed and unset and a leaf, its buds marked done and its leaves marked over half
    the image; ``tooled`` holds what ``save_annotations`` wrote, a bud of the undeclared value
    ``ajar`` and an image-level label of the undeclared subject ``stem``; ``accepted`` holds a
    staged bud a person accepted; ``negative`` holds nothing, its buds and the undeclared subject
    ``fruit`` marked done; ``blank`` holds nothing and no mark. In the second, ``imported`` holds
    :data:`IMPORTED_RECORDS`. The third capture holds no label document.
    """
    from tcip_mcp.tools.annotation_tools import (
        save_annotations,
        write_subject_registry,
    )

    dataset = project / "ds"
    for stems in CAPTURES.values():
        for stem in stems:
            write_image(_image(dataset, stem), (SIZE, SIZE))
    written = write_subject_registry(
        project, str(dataset), subjects=REGISTRY, actor=None
    )
    assert "error" not in written, written
    register_dataset_at(project, dataset, crop=CROP)

    label_image(
        _image(dataset, "drawn"),
        [
            {
                "subject": "bud",
                "bbox": [1, 1, 9, 9],
                "attributes": {ATTRIBUTE: "open"},
            },
            {
                "subject": "bud",
                "bbox": [11, 1, 19, 9],
                "attributes": {ATTRIBUTE: "closed"},
            },
            {"subject": "bud", "bbox": [21, 1, 29, 9]},
            {"subject": "leaf", "bbox": [1, 30, 20, 50]},
        ],
        project=project,
        author=BREEDER,
        gestures=Gestures(complete={"bud": True}),
    )
    mark_complete(
        _image(dataset, "drawn"),
        "leaf",
        project=project,
        rect=(0, 0, SIZE / 2, SIZE),
        by=BREEDER,
    )
    tooled = save_annotations(
        bound,
        str(_image(dataset, "tooled")),
        [
            {
                "subject": "bud",
                "bbox": [1, 1, 9, 9],
                "attributes": {ATTRIBUTE: "ajar"},
            },
            {"subject": "stem"},
        ],
        actor=None,
    )
    assert "error" not in tooled, tooled
    accepted = _image(dataset, "accepted")
    bucket = staged_box(project, accepted, [8.0, 8.0, 24.0, 24.0])
    label_image(
        accepted,
        [],
        project=project,
        author=BREEDER,
        gestures=Gestures(
            decide=Decisions(bucket=bucket, verdicts={0: "accepted"})
        ),
    )
    label_image(
        _image(dataset, "negative"),
        [],
        project=project,
        author=BREEDER,
        gestures=Gestures(complete={"bud": True, "fruit": True}),
    )
    label_image(_image(dataset, "blank"), [], project=project, author=BREEDER)
    _import(project, dataset)
    return dataset


def _authorship(
    person: int = 0,
    tool_accepted: int = 0,
    tool: int = 0,
    unattributed: int = 0,
) -> dict[str, int]:
    """Return the four authorship counts, each zero unless stated."""
    return {
        "person": person,
        "tool_accepted": tool_accepted,
        "tool": tool,
        "unattributed": unattributed,
    }


def _subject(
    subject: str,
    *,
    declared: bool = True,
    images: int = 0,
    attributes: list | None = None,
    authorship: dict[str, int] | None = None,
    created_by: list | None = None,
    months: list | None = None,
    unreadable_stamps: int = 0,
    done: int = 0,
    done_empty: int = 0,
) -> dict:
    """Return one subject's expected answer; its annotation count is its authorship counts' sum."""
    authorship = authorship or _authorship()
    return {
        "subject": subject,
        "declared": declared,
        "images_with_annotations": images,
        "annotations": sum(authorship.values()),
        "attributes": attributes or [],
        "by_authorship": authorship,
        "by_created_by": [
            {"created_by": c, "annotations": n} for c, n in created_by or []
        ],
        "by_month": [{"month": m, "annotations": n} for m, n in months or []],
        "created_at_unreadable": unreadable_stamps,
        "images_marked_done": done,
        "images_marked_done_empty": done_empty,
    }


def _values(*counts: tuple[str | None, int]) -> list[dict]:
    """Return :data:`ATTRIBUTE`'s expected entry holding ``counts``, value by value."""
    return [
        {
            "attribute": ATTRIBUTE,
            "values": [{"value": v, "annotations": n} for v, n in counts],
        }
    ]


def expected(dataset: Path, month: str) -> dict:
    """Return the answer :func:`labeled_dataset`'s calls work out to, ``month`` the saves' month.

    First capture, five documents. ``bud``: three on ``drawn``, one on ``tooled``, one on
    ``accepted``, so five records on three images; by value open 1, closed 1, the undeclared ajar
    1 and unset 2 (``drawn``'s third and the accepted one, whose attributes the accept leaves
    unassessed); three by the person, one by the tool that saved, one by the staging model and
    accepted by the person; done on ``drawn`` and ``negative``, the second holding none. ``leaf``:
    one record on ``drawn``, its mark covering half the image, so not done. ``fruit`` is named by
    ``negative``'s mark alone, done and empty; ``stem`` is ``tooled``'s image-level label. Both
    are undeclared, listed after the declared subjects, sorted.

    Second capture, one document. ``bud``: four records, unset 3 and open 1; one by each
    authorship; ``model:abc`` made two, the importer one, no one the other; September in UTC one,
    October two (the one stamped five hours west of UTC included), one stating no time. ``leaf``:
    two records by the model, each stamp unreadable, so in no month.
    """
    return {
        "dataset_root": str(dataset),
        "captures": [
            {
                "capture": FIRST,
                "label_documents": 5,
                "unreadable": [],
                "subjects": [
                    _subject(
                        "bud",
                        images=3,
                        attributes=_values(
                            ("closed", 1), ("open", 1), ("ajar", 1), (None, 2)
                        ),
                        authorship=_authorship(
                            person=3, tool_accepted=1, tool=1
                        ),
                        created_by=[
                            ("detector", 1),
                            ("save_annotations", 1),
                            (BREEDER, 3),
                        ],
                        months=[(month, 5)],
                        done=2,
                        done_empty=1,
                    ),
                    _subject(
                        "leaf",
                        images=1,
                        authorship=_authorship(person=1),
                        created_by=[(BREEDER, 1)],
                        months=[(month, 1)],
                    ),
                    _subject("fruit", declared=False, done=1, done_empty=1),
                    _subject(
                        "stem",
                        declared=False,
                        images=1,
                        authorship=_authorship(tool=1),
                        created_by=[("save_annotations", 1)],
                        months=[(month, 1)],
                    ),
                ],
            },
            {
                "capture": SECOND,
                "label_documents": 1,
                "unreadable": [],
                "subjects": [
                    _subject(
                        "bud",
                        images=1,
                        attributes=_values(
                            ("closed", 0), ("open", 1), (None, 3)
                        ),
                        authorship=_authorship(
                            person=1, tool_accepted=1, tool=1, unattributed=1
                        ),
                        created_by=[(MODEL, 2), (IMPORTER, 1), (None, 1)],
                        months=[("2025-09", 1), ("2025-10", 2), (None, 1)],
                    ),
                    _subject(
                        "leaf",
                        images=1,
                        authorship=_authorship(tool=2),
                        created_by=[(MODEL, 2)],
                        unreadable_stamps=2,
                    ),
                ],
            },
        ],
    }


def _called(
    bound: BoundProject, dataset_root: str
) -> mcp_types.CallToolResult:
    """Return the server's result of ``summarize_labels`` for ``dataset_root``.

    The call goes through the real server's handshake, for ``bound`` and by no person.
    """
    from tests._server_calls import results_through_handshake

    (result,) = results_through_handshake(
        [("summarize_labels", {"dataset_root": dataset_root})], bound=bound
    )
    return result


def _summary(bound: BoundProject, dataset_root: str) -> dict:
    """Return ``summarize_labels``' answer for ``dataset_root`` as an MCP client reads it."""
    from tests._server_calls import body_of

    result = _called(bound, dataset_root)
    assert not result.is_error, result
    return body_of(result)


def _month_of_saves(project: Path, bound: BoundProject) -> tuple[Path, str]:
    """Build :func:`labeled_dataset`; return its root and the UTC month its saves were stamped in.

    The month is read from the platform's clock before and after the build, which agree.
    """
    from tcip_mcp.audit import now

    before = now()
    dataset = labeled_dataset(project, bound)
    after = now()
    assert (before.year, before.month) == (after.year, after.month), (
        "the build straddled a UTC month boundary; run again"
    )
    return dataset, f"{before.year:04d}-{before.month:02d}"


def test_every_count_is_the_one_worked_from_the_producers_calls(
    project: Path, bound: BoundProject
) -> None:
    dataset, month = _month_of_saves(project, bound)

    assert _summary(bound, "ds") == expected(dataset, month)


def test_a_document_that_will_not_read_is_named_and_the_rest_are_counted(
    project: Path, bound: BoundProject
) -> None:
    """A damaged document is named under its capture and counted in nothing else; no raise.

    The damage is put behind ``blank``'s key, which held nothing, so every other count stands.
    """
    from tests._record_damage_fixtures import UNDECODABLE, damage_record

    dataset, month = _month_of_saves(project, bound)
    damage_record(label_key(dataset, FIRST, "blank"), UNDECODABLE)
    answer = expected(dataset, month)
    answer["captures"][0] |= {"label_documents": 4, "unreadable": ["blank"]}

    assert _summary(bound, "ds") == answer


def test_its_documents_are_the_ones_the_census_counts(
    project: Path, bound: BoundProject
) -> None:
    """The documents read and named sum to ``scan_dataset``'s ``labels_count``.

    The dataset includes a capture whose image folder was removed after it was labeled: seven
    documents, five in the first capture, one in the second and one in the third.
    """
    from tcip_mcp.tools.data_tools import scan_dataset

    dataset = labeled_dataset(project, bound)
    label_image(
        _image(dataset, "removed"),
        [{"subject": "leaf", "bbox": [1, 1, 9, 9]}],
        project=project,
        author=BREEDER,
    )
    shutil.rmtree(image_dir(dataset, THIRD))

    answer = _summary(bound, "ds")
    census = scan_dataset(project, "ds")

    assert [c["capture"] for c in answer["captures"]] == [FIRST, SECOND, THIRD]
    documents = sum(
        c["label_documents"] + len(c["unreadable"]) for c in answer["captures"]
    )
    assert documents == census["labels_count"] == 7


def test_a_dataset_with_no_registry_is_refused_by_the_registry_reader(
    project: Path, bound: BoundProject
) -> None:
    """A dataset holding labels and no ``subjects.json`` answers the reader's own refusal.

    The agent reads its class and its sentence, the sentence the reader raises for that root.
    """
    from tcip_mcp.subject_registry import read_registry

    dataset = project / "bare"
    image = write_image(image_dir(dataset, FIRST) / "one.png", (SIZE, SIZE))
    label_image(
        image, [{"subject": "bud", "bbox": [1, 1, 9, 9]}], project=project
    )
    with pytest.raises(FileNotFoundError) as refused:
        read_registry(dataset)

    result = _called(bound, "bare")

    assert result.is_error, result
    (content,) = result.content
    assert content.text == (
        "Error executing tool summarize_labels: "
        f"FileNotFoundError: {refused.value}"
    )
