"""Label summary tool: what a dataset's label documents hold, per capture and subject."""

from __future__ import annotations

from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, get_args

from pydantic import BaseModel, ConfigDict

from tcip_annotation.json_io import (
    FINISHED_STATES,
    Authorship,
    annotations_hold_subject,
    authorship_of,
)
from tcip_mcp.registry_paths import located
from tcip_mcp.server import tool

if TYPE_CHECKING:
    from tcip_annotation.json_io import LabelDocument
    from tcip_mcp.subject_registry import Subject, SubjectRegistry


class ValueCount(BaseModel):
    """The annotation records holding one ``value`` of an attribute, ``None`` the unset ones."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    value: str | None
    annotations: int


class AttributeCounts(BaseModel):
    """One declared attribute's records by value.

    The values are the declared ones in declared order, then any other value a record carries,
    sorted, then ``None`` for the records stating no value; each listed, zero counts included.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    attribute: str
    values: list[ValueCount]


class CreatorCount(BaseModel):
    """The annotation records whose ``created_by`` is this one, ``None`` for those naming none."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    created_by: str | None
    annotations: int


class MonthCount(BaseModel):
    """The annotation records created in one UTC ``month`` (``YYYY-MM``).

    ``None`` stands for the records stating no ``created_at``.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    month: str | None
    annotations: int


class SubjectLabelCounts(BaseModel):
    """What one capture's readable label documents hold of one subject.

    ``declared`` is whether the dataset's registry declares the subject. ``annotations`` counts
    annotation records, image-level labels and crowd regions included, and
    ``images_with_annotations`` the documents holding at least one. ``by_authorship`` counts the
    records under each :func:`~tcip_annotation.json_io.authorship_of` category, ``by_created_by``
    under each producer, and ``by_month`` under the UTC month of ``created_at``. A
    ``created_by`` that is present and no string is counted in ``created_by_unreadable`` and in
    no producer row, and an ``accepted_by`` that is present and no string in
    ``accepted_by_unreadable``; either is read as no one for the authorship. A ``created_at``
    that is no ISO 8601 instant stating its zone is counted in ``created_at_unreadable`` and in
    no month. So the authorship counts, the producer rows with ``created_by_unreadable``, and the
    month rows with ``created_at_unreadable`` each sum to ``annotations``.
    ``images_marked_done`` counts the documents whose
    live completion marks finish the subject over the whole image
    (``LabelDocument.state(subject)`` complete or negative), ``images_marked_done_empty`` those of
    them holding no annotation of it (negative).
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    subject: str
    declared: bool
    images_with_annotations: int
    annotations: int
    attributes: list[AttributeCounts]
    by_authorship: dict[Authorship, int]
    by_created_by: list[CreatorCount]
    created_by_unreadable: int
    accepted_by_unreadable: int
    by_month: list[MonthCount]
    created_at_unreadable: int
    images_marked_done: int
    images_marked_done_empty: int


class CaptureLabelCounts(BaseModel):
    """One capture's label documents: how many read, the stems of those that did not, by subject.

    ``documents_read`` plus the length of ``documents_unreadable`` is the number of label
    documents the capture holds.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    capture: str
    documents_read: int
    documents_unreadable: list[str]
    subjects: list[SubjectLabelCounts]


class LabelSummary(BaseModel):
    """A dataset's label documents summarized, per capture holding any, in capture order."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    dataset_root: str
    captures: list[CaptureLabelCounts]


def _utc_month(stamp: object) -> str | None:
    """Return the UTC calendar month, ``YYYY-MM``, of the ISO 8601 instant ``stamp``.

    ``None`` for a ``stamp`` that is no string, does not parse, or states no zone.
    """
    if not isinstance(stamp, str):
        return None
    try:
        instant = datetime.fromisoformat(stamp)
        if instant.utcoffset() is None:
            return None
        utc = instant.astimezone(UTC)
    except (ValueError, OverflowError):
        return None
    return f"{utc.year:04d}-{utc.month:02d}"


def _is_frame(width: object, height: object) -> bool:
    """Return whether ``width`` and ``height`` are each a number, not a bool, or both ``None``."""
    if width is None and height is None:
        return True
    return all(
        isinstance(v, int | float) and not isinstance(v, bool)
        for v in (width, height)
    )


def _identity(value: object) -> str | None:
    """Return the identity a provenance field states: ``value`` if a string, else ``None``."""
    return value if isinstance(value, str) else None


def _subject_counts(
    subject: str, declared: Subject | None, documents: list[LabelDocument]
) -> SubjectLabelCounts:
    """Return what ``documents`` hold of ``subject``, its attributes those ``declared`` states."""
    held = [
        a for d in documents for a in d.annotations if a.subject == subject
    ]
    states = [d.state(subject) for d in documents]
    months: Counter[str | None] = Counter()
    unreadable_stamps = 0
    for a in held:
        month = _utc_month(a.created_at)
        if a.created_at is not None and month is None:
            unreadable_stamps += 1
        else:
            months[month] += 1
    authorship: Counter[Authorship] = Counter()
    creators: Counter[str | None] = Counter()
    unreadable_creators = unreadable_acceptors = 0
    for a in held:
        created_by, accepted_by = (
            _identity(a.created_by),
            _identity(a.accepted_by),
        )
        authorship[authorship_of(created_by, accepted_by)] += 1
        if a.created_by is not None and created_by is None:
            unreadable_creators += 1
        else:
            creators[created_by] += 1
        if a.accepted_by is not None and accepted_by is None:
            unreadable_acceptors += 1
    attributes = []
    for attribute in declared.attributes if declared is not None else ():
        counts = Counter(a.attributes.get(attribute.name) for a in held)
        others = sorted(
            v for v in counts if v is not None and v not in attribute.values
        )
        attributes.append(
            AttributeCounts(
                attribute=attribute.name,
                values=[
                    ValueCount(value=v, annotations=counts[v])
                    for v in [*attribute.values, *others, None]
                ],
            )
        )
    return SubjectLabelCounts(
        subject=subject,
        declared=declared is not None,
        images_with_annotations=sum(
            annotations_hold_subject(d.annotations, subject) for d in documents
        ),
        annotations=len(held),
        attributes=attributes,
        by_authorship={
            a: authorship[a] for a in get_args(Authorship.__value__)
        },
        by_created_by=[
            CreatorCount(created_by=c, annotations=creators[c])
            for c in sorted(creators, key=lambda c: (c is None, c or ""))
        ],
        created_by_unreadable=unreadable_creators,
        accepted_by_unreadable=unreadable_acceptors,
        by_month=[
            MonthCount(month=m, annotations=months[m])
            for m in sorted(months, key=lambda m: (m is None, m or ""))
        ],
        created_at_unreadable=unreadable_stamps,
        images_marked_done=sum(s in FINISHED_STATES for s in states),
        images_marked_done_empty=states.count("negative"),
    )


def _capture_counts(
    capture: str, stems: list[str], root: Path, registry: SubjectRegistry
) -> CaptureLabelCounts:
    """Return what the label documents of ``stems`` in ``capture`` under ``root`` hold.

    Each document is read once; one the reader refuses or raises on while validating its
    content, or whose ``width`` and ``height`` are neither each a number nor both absent
    (:func:`_is_frame`), is named under ``documents_unreadable``. The subjects are those
    ``registry`` declares, in declared order, then any other an annotation carries or a live
    completion mark names, sorted.
    """
    from tcip_annotation.json_io import (
        UnreadableLabelDocumentError,
        read_label_document,
    )
    from tcip_mcp.dataset_layout import label_key

    documents: list[LabelDocument] = []
    unreadable: list[str] = []
    for stem in stems:
        try:
            document = read_label_document(label_key(root, capture, stem))
        except (UnreadableLabelDocumentError, ValueError):
            unreadable.append(stem)
            continue
        if _is_frame(document.width, document.height):
            documents.append(document)
        else:
            unreadable.append(stem)
    declared = [s.name for s in registry.subjects]
    found = {a.subject for d in documents for a in d.annotations} | {
        s for d in documents for s in d.marks
    }
    return CaptureLabelCounts(
        capture=capture,
        documents_read=len(documents),
        documents_unreadable=unreadable,
        subjects=[
            _subject_counts(s, registry.subject(s), documents)
            for s in [*declared, *sorted(found - set(declared))]
        ],
    )


@tool()
def summarize_labels(project: Path, dataset_root: str) -> LabelSummary:
    """Summarize what a dataset's label documents hold, per capture and subject; writes nothing.

    Every label document the dataset's store holds is read once, grouped by its capture; a
    capture holding no label document is not listed. A document the label reader will not read
    or raises on, or whose frame is not two numbers nor absent whole, is named by its stem under
    its capture's ``documents_unreadable`` and counted in nothing else, so a capture's
    ``documents_read`` plus its unreadable ones is every label document it holds. Each capture
    lists every subject the dataset's registry declares, with zeros where it holds none, and
    every other subject an annotation carries or a live completion mark names, as
    :class:`SubjectLabelCounts` counts them: annotation records, by attribute value, by
    authorship, by producer and by UTC month of creation, and the images finished for it.

    The subject registry is read by its own reader, whose refusal of a registry that is absent
    or will not decode is raised unchanged, as is the store's refusal to list the documents.

    Args:
        dataset_root: The dataset root holding ``subjects.json`` and the label documents
            (:func:`~tcip_mcp.registry_paths.located` against the project).

    """
    import tcip_store
    from tcip_mcp.dataset_layout import LABEL_DOCUMENTS, capture_order
    from tcip_mcp.subject_registry import read_registry

    root = located(dataset_root, project)
    registry = read_registry(root)
    stems: dict[str, list[str]] = {}
    for key in tcip_store.keys(LABEL_DOCUMENTS, str(Path(root))):
        capture, stem = key.parts
        stems.setdefault(capture, []).append(stem)
    return LabelSummary(
        dataset_root=str(root),
        captures=[
            _capture_counts(c, stems[c], root, registry)
            for c in capture_order(stems)
        ],
    )
