"""The key convention of a non-detector model's evaluation-mode output, and its readers.

A non-detector model's evaluation-mode output is a dict keyed ``head{i}_{key}``: ``i`` the index of
the head that produced the value and ``key`` a key of that head's decode. Head 0 is the head the
run's task is scored on, its prediction under :func:`prediction_key`. :func:`compose` is the one
producer of the keys; the values are tensors from a model and nested lists in a stored pass.
"""

from __future__ import annotations

import re
from types import MappingProxyType
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    import torch

PREDICTION_KEY: Mapping[str, str] = MappingProxyType(
    {
        "classification": "labels",
        "ordinal": "ranks",
        "regression": "values",
        "semantic_seg": "masks",
    }
)
"""Each declared task's prediction key: the key its target carries the truth under and its head's
decode the prediction under. A task outside them has no declared key."""
CONFIDENCES = "confidences"
"""The decode key of a head's per-sample confidence in its prediction."""
PROBABILITIES = "probabilities"
"""The decode key of a head's class probabilities: ``[B, C]`` or ``[B, C, H, W]``, classes on axis
1 (:data:`CLASS_AXIS`)."""
CLASS_AXIS = 1
"""The axis of :data:`PROBABILITIES` the classes run along, in either layout."""
_PROBABILITY_RANKS = (2, 4)
"""The ranks of the two layouts :data:`PROBABILITIES` holds, ``[B, C]`` and ``[B, C, H, W]``."""

_PREFIX = "head"
_KEY = re.compile(rf"{_PREFIX}(\d+)_(.+)")


def output_key(head: int, key: str) -> str:
    """Return the evaluation-output key of decode key ``key`` of head index ``head``."""
    return f"{_PREFIX}{head}_{key}"


def compose[V](decoded: Sequence[Mapping[str, V]]) -> dict[str, V]:
    """Return the evaluation output of heads whose decode outputs are ``decoded``, in head order.

    Each value is kept under :func:`output_key` of its head's index and its decode key; the head
    the run's task is scored on comes first.
    """
    return {
        output_key(i, key): value
        for i, outputs in enumerate(decoded)
        for key, value in outputs.items()
    }


def prediction_key(task: str) -> str:
    """Return the evaluation-output key of head 0's prediction for a declared ``task``.

    ``task`` is one of the :data:`PREDICTION_KEY` tasks.
    """
    return output_key(0, PREDICTION_KEY[task])


def head_values[V](outputs: Mapping[str, V], key: str) -> list[V]:
    """Return every head's value under decode key ``key`` in ``outputs``, by head index.

    A key outside the convention is not read.
    """
    found = [
        (int(match[1]), value)
        for name, value in outputs.items()
        if (match := _KEY.fullmatch(name)) and match[2] == key
    ]
    return [value for _, value in sorted(found, key=lambda pair: pair[0])]


def prediction(out: Mapping[str, object], task: str) -> torch.Tensor:
    """Return head 0's prediction for ``task`` in a model's evaluation output ``out``.

    ``task`` is one of the :data:`PREDICTION_KEY` tasks. Raises ``ValueError`` naming the key
    expected and the keys found when ``out`` holds no tensor there.
    """
    import torch

    key = prediction_key(task)
    value = out.get(key)
    if not isinstance(value, torch.Tensor):
        found = "nothing" if key not in out else type(value).__name__
        raise ValueError(
            f"a {task} model's evaluation output holds {found} under {key!r}, where its "
            f"prediction is read (keys found: {sorted(out)}): its evaluation branch returns "
            "tcip_mcp.pipelines.eval_output.compose over its heads' decode outputs, the head "
            "the task is scored on first, its prediction a tensor."
        )
    return value


def class_probabilities(out: Mapping[str, object]) -> list[torch.Tensor]:
    """Return every head's :data:`PROBABILITIES` in ``out``, by head index, classes moved last.

    Raises ``ValueError`` naming the key for a value that is not a tensor or holds neither layout.
    """
    import torch

    probabilities = []
    for value in head_values(out, PROBABILITIES):
        if (
            not isinstance(value, torch.Tensor)
            or value.dim() not in _PROBABILITY_RANKS
        ):
            shape = (
                list(value.shape)
                if isinstance(value, torch.Tensor)
                else type(value).__name__
            )
            raise ValueError(
                f"a head holds {shape} under {PROBABILITIES!r}: class "
                "probabilities are a tensor [B, C] or [B, C, H, W], the classes on axis "
                f"{CLASS_AXIS}."
            )
        probabilities.append(value.movedim(CLASS_AXIS, -1))
    return probabilities
