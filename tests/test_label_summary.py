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
from tests._record_damage_fixtures import UNDECODABLE, damage_record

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
    {
        "category_id": 1,
        "bbox": [40, 1, 8, 8],
        "created_by": 5,
        "created_at": "2025-09-15T00:00:00+00:00",
    },
    {
        "category_id": 1,
        "bbox": [50, 1, 8, 8],
        "created_by": MODEL,
        "created_at": "2025-10-05T00:00:00+00:00",
        "accepted_by": 7,
        "accepted_at": "2025-10-06T00:00:00+00:00",
    },
]
"""The one imported image's records, each stating its own provenance or none.

In order: a bud with none; a bud a model made at 23:30 on 30 September five hours west of UTC,
which is October in UTC; a bud a person made in September, its attribute open; a bud a model made
in October that a person accepted; a leaf whose stamp states no zone; a leaf whose stamp is no
instant; a bud made in September whose maker is a number; a bud a model made in October whose
acceptor is a number.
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
    unreadable_makers: int = 0,
    unreadable_acceptors: int = 0,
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
        "created_by_unreadable": unreadable_makers,
        "accepted_by_unreadable": unreadable_acceptors,
        "by_month": [{"month": m, "annotations": n} for m, n in months or []],
        "created_at_unreadable": unreadable_stamps,
        "images_marked_done": done,
        "images_marked_done_empty": done_empty,
    }


def _stamped_months(dataset: Path, subject: str) -> list[tuple[str, int]]:
    """Return the months the first capture's ``subject`` records were stamped in, with counts.

    Every record there was stamped by the platform's own save or staging, in UTC; each stamp is
    read back through the label document reader and its month is its first seven characters.
    The months are in order.
    """
    from collections import Counter

    from tcip_annotation.json_io import read_label_document

    months: Counter[str] = Counter()
    for stem in CAPTURES[FIRST]:
        document = read_label_document(label_key(dataset, FIRST, stem))
        for a in document.annotations:
            if a.subject == subject:
                assert a.created_at is not None, a
                assert a.created_at.endswith("+00:00"), a.created_at
                months[a.created_at[:7]] += 1
    return sorted(months.items())


def _values(*counts: tuple[str | None, int]) -> list[dict]:
    """Return :data:`ATTRIBUTE`'s expected entry holding ``counts``, value by value."""
    return [
        {
            "attribute": ATTRIBUTE,
            "values": [{"value": v, "annotations": n} for v, n in counts],
        }
    ]


def expected(dataset: Path) -> dict:
    """Return the answer :func:`labeled_dataset`'s calls work out to.

    First capture, five documents, each record stamped by the platform at the time it was made,
    so its months are the ones its stored stamps state (:func:`_stamped_months`). ``bud``: three
    on ``drawn``, one on ``tooled``, one on ``accepted``, so five records on three images; by
    value open 1, closed 1, the undeclared ajar 1 and unset 2 (``drawn``'s third and the accepted
    one, whose attributes the accept leaves unassessed); three by the person, one by the tool that
    saved, one by the staging model and accepted by the person; done on ``drawn`` and
    ``negative``, the second holding none. ``leaf``: one record on ``drawn``, its mark covering
    half the image, so not done. ``fruit`` is named by ``negative``'s mark alone, done and empty;
    ``stem`` is ``tooled``'s image-level label. Both are undeclared, listed after the declared
    subjects, sorted.

    Second capture, one document, its stamps stated by :data:`IMPORTED_RECORDS`. ``bud``: six
    records, unset 5 and open 1. By authorship: the person 1; accepted by a person 1; the model
    2, the second its record whose acceptor is a number, read as no one; no one 2, the second
    the record whose maker is a number, read as no one. By maker: ``model:abc`` 3, the importer
    1, none stated 1, and the number counted apart, 1. By UTC month: September 2 (the importer's
    and the number's), October 3 (the one stamped five hours west of UTC included), none stated
    1. ``leaf``: two records by the model, each stamp unreadable, so in no month.
    """
    return {
        "dataset_root": str(dataset),
        "captures": [
            {
                "capture": FIRST,
                "documents_read": 5,
                "documents_unreadable": [],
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
                        months=_stamped_months(dataset, "bud"),
                        done=2,
                        done_empty=1,
                    ),
                    _subject(
                        "leaf",
                        images=1,
                        authorship=_authorship(person=1),
                        created_by=[(BREEDER, 1)],
                        months=_stamped_months(dataset, "leaf"),
                    ),
                    _subject("fruit", declared=False, done=1, done_empty=1),
                    _subject(
                        "stem",
                        declared=False,
                        images=1,
                        authorship=_authorship(tool=1),
                        created_by=[("save_annotations", 1)],
                        months=_stamped_months(dataset, "stem"),
                    ),
                ],
            },
            {
                "capture": SECOND,
                "documents_read": 1,
                "documents_unreadable": [],
                "subjects": [
                    _subject(
                        "bud",
                        images=1,
                        attributes=_values(
                            ("closed", 0), ("open", 1), (None, 5)
                        ),
                        authorship=_authorship(
                            person=1, tool_accepted=1, tool=2, unattributed=2
                        ),
                        created_by=[(MODEL, 3), (IMPORTER, 1), (None, 1)],
                        unreadable_makers=1,
                        unreadable_acceptors=1,
                        months=[("2025-09", 2), ("2025-10", 3), (None, 1)],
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


def _sums_hold(answer: dict) -> None:
    """Assert each subject's annotation count is the sum of each of its three breakdowns.

    The breakdowns are its authorship counts; its producer rows with the records whose producer
    is no string; and its month rows with the records whose stamp is no instant stating its zone.
    """
    for capture in answer["captures"]:
        for subject in capture["subjects"]:
            total = subject["annotations"]
            assert sum(subject["by_authorship"].values()) == total, subject
            assert (
                sum(row["annotations"] for row in subject["by_created_by"])
                + subject["created_by_unreadable"]
                == total
            ), subject
            assert (
                sum(row["annotations"] for row in subject["by_month"])
                + subject["created_at_unreadable"]
                == total
            ), subject


def test_every_count_is_the_one_worked_from_the_producers_calls(
    project: Path, bound: BoundProject
) -> None:
    dataset = labeled_dataset(project, bound)

    answer = _summary(bound, "ds")

    assert answer == expected(dataset)
    _sums_hold(answer)


def _frame(**frame: object) -> bytes:
    """Return the stored bytes of a document holding no annotation, at ``frame``."""
    return json.dumps({"annotations": [], **frame}).encode()


UNFRAMED = {
    "width_text": _frame(width="x", height=SIZE),
    "width_list": _frame(width=[1], height=SIZE),
    "width_true": _frame(width=True, height=SIZE),
    "width_alone": _frame(width=SIZE),
}
"""Documents the reader returns whose frame is no pair of numbers and not absent whole."""

COLLAPSING_MARKED = json.dumps(
    {
        "annotations": [{"subject": "bud", "bbox": [1, 1, 0.001, 0.001]}],
        "width": SIZE,
        "height": SIZE,
        "complete": {
            "bud": [
                {
                    "rect": [0, 0, SIZE, SIZE],
                    "by": BREEDER,
                    "at": "2025-09-14T00:00:00+00:00",
                    "digest": "0000000000000000",
                    "proposals_hidden": False,
                }
            ]
        },
    }
).encode()
"""A document whose box rounds to no extent on the stored grid, beside a mark on its subject."""


@pytest.mark.parametrize(
    "damage",
    [UNDECODABLE, *UNFRAMED.values(), COLLAPSING_MARKED],
    ids=["undecodable", *UNFRAMED, "collapsing_box_marked"],
)
def test_a_document_that_will_not_read_is_named_and_the_rest_are_counted(
    project: Path, bound: BoundProject, damage: bytes
) -> None:
    """A damaged document is named under its capture and counted in nothing else; no raise.

    The damage is put behind ``blank``'s key, which held nothing, so every other count stands:
    bytes that do not decode, and documents that decode with a frame that is not two numbers.
    """
    dataset = labeled_dataset(project, bound)
    answer = expected(dataset)
    answer["captures"][0] |= {
        "documents_read": 4,
        "documents_unreadable": ["blank"],
    }
    damage_record(label_key(dataset, FIRST, "blank"), damage)

    assert _summary(bound, "ds") == answer


def test_a_document_stating_no_frame_at_all_is_counted(
    project: Path, bound: BoundProject
) -> None:
    """A document holding no ``width`` and no ``height`` reads, and is counted like any other.

    It is put behind ``blank``'s key, which held nothing, so the answer is the whole dataset's.
    """
    dataset = labeled_dataset(project, bound)
    answer = expected(dataset)
    damage_record(label_key(dataset, FIRST, "blank"), _frame())

    assert _summary(bound, "ds") == answer


def test_its_documents_are_the_ones_the_census_counts(
    project: Path, bound: BoundProject
) -> None:
    """Each capture's documents read and named are its label keys, and sum to the census's.

    The dataset includes a capture whose image folder was removed after it was labeled, and one
    document whose frame is text: seven documents, five in the first capture (one of them named),
    one in the second and one in the third, which ``scan_dataset`` counts as ``labels_count``.
    """
    from tcip_mcp.dataset_layout import capture_label_keys
    from tcip_mcp.tools.data_tools import scan_dataset

    dataset = labeled_dataset(project, bound)
    label_image(
        _image(dataset, "removed"),
        [{"subject": "leaf", "bbox": [1, 1, 9, 9]}],
        project=project,
        author=BREEDER,
    )
    shutil.rmtree(image_dir(dataset, THIRD))
    damage_record(label_key(dataset, FIRST, "blank"), UNFRAMED["width_text"])

    answer = _summary(bound, "ds")
    census = scan_dataset(project, "ds")

    held = {
        c["capture"]: c["documents_read"] + len(c["documents_unreadable"])
        for c in answer["captures"]
    }
    assert held == {
        capture: len(capture_label_keys(dataset, capture))
        for capture in (FIRST, SECOND, THIRD)
    }
    assert held == {FIRST: 5, SECOND: 1, THIRD: 1}
    assert answer["captures"][0]["documents_unreadable"] == ["blank"]
    assert sum(held.values()) == census["labels_count"] == 7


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
