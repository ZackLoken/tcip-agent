"""Importable builders of small fixed-output models, and a predictor built over one.

Each builder returns a small ``nn.Module`` with fixed outputs; :func:`predictor_for` loads one
through a registered checkpoint.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import torch

from tcip_mcp.pipelines.components.heads import OrdinalHead
from tcip_mcp.pipelines.eval_output import (
    CONFIDENCES,
    PREDICTION_KEY,
    PROBABILITIES,
    compose,
)

if TYPE_CHECKING:
    from tcip_mcp.pipelines.inference.generic_predictor import (
        GenericPredictor,
    )


KNOWN_SCORES = {"bright": (0.9, 0.6, 0.2), "mid": (0.5, 0.3), "dark": ()}
"""The scores :class:`KnownScoresDetector` offers a frame, by its brightness, sample values."""

BRIGHTNESS = {"bright": 230, "mid": 120, "dark": 10}
"""The gray level of a frame of each brightness :data:`KNOWN_SCORES` keys, sample values."""

LEFT_KNOBS = {"score_thresh": 0.95, "detections_per_img": 1}
"""The knobs :class:`KnownScoresDetector`'s builder leaves set, sample values a forward of its
own would keep at most one detection scoring 0.95 or more under."""


class KnownScoresDetector(torch.nn.Module):
    """A detector offering each frame the :data:`KNOWN_SCORES` of its brightness.

    A frame whose mean is nearest a gray level of :data:`BRIGHTNESS` is offered that brightness's
    scores, each on its own two-pixel box at the frame's corner, labeled 1; its eval output keeps
    those scoring at least ``score_thresh``, at most ``detections_per_img``, highest first, both
    knobs left as :data:`LEFT_KNOBS` states. Its ``backbone`` hands the input on.
    """

    def __init__(self) -> None:
        super().__init__()
        self.backbone = torch.nn.Identity()
        self.score_thresh = LEFT_KNOBS["score_thresh"]
        self.detections_per_img = LEFT_KNOBS["detections_per_img"]

    def forward(
        self, imgs: list[torch.Tensor]
    ) -> list[dict[str, torch.Tensor]]:
        outputs = []
        for img in imgs:
            level = float(img.mean()) * 255
            brightness = min(
                BRIGHTNESS, key=lambda b: abs(BRIGHTNESS[b] - level)
            )
            offered = sorted(KNOWN_SCORES[brightness], reverse=True)
            kept = [s for s in offered if s >= self.score_thresh][
                : self.detections_per_img
            ]
            outputs.append(
                {
                    "scores": torch.tensor(kept, dtype=torch.float32),
                    "boxes": torch.tensor(
                        [[k, k, k + 2, k + 2] for k in range(len(kept))],
                        dtype=torch.float32,
                    ).reshape(-1, 4),
                    "labels": torch.ones((len(kept),), dtype=torch.int64),
                }
            )
        return outputs


def _composed_classification(
    *probabilities: list[list[float]],
) -> dict[str, torch.Tensor]:
    """Return the composed evaluation output of one classification head per ``probabilities``.

    Each head's decode carries its ``[B, C]`` probabilities, each sample's argmax label and the
    probability at it.
    """
    decoded = []
    for rows in probabilities:
        probs = torch.tensor(rows)
        decoded.append(
            {
                PREDICTION_KEY["classification"]: probs.argmax(dim=1),
                CONFIDENCES: probs.max(dim=1).values,
                PROBABILITIES: probs,
            }
        )
    return compose(decoded)


class TwoHeadClassifier(torch.nn.Module):
    """Two classification heads with fixed probabilities.

    They are the softmaxes of logits [2, 0] and [0, 0].
    """

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        return _composed_classification(
            torch.softmax(torch.tensor([[2.0, 0.0]]), dim=1).tolist(),
            [[0.5, 0.5]],
        )


class QuarterClassifier(torch.nn.Module):
    """One classification head whose fixed probabilities are ``[0.5, 0.25, 0.25]``."""

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        return _composed_classification([[0.5, 0.25, 0.25]])


SEMANTIC_PIXELS = (
    ((0.5, 0.25, 0.25), (0.25, 0.5, 0.25), (0.8, 0.1, 0.1), (0.25, 0.25, 0.5)),
    ((0.1, 0.8, 0.1), (0.5, 0.25, 0.25), (0.25, 0.5, 0.25), (0.25, 0.25, 0.5)),
)
"""The class probabilities at each pixel of a 2-high, 4-wide map over three classes, by row."""


class FixedSemanticSegmenter(torch.nn.Module):
    """One semantic head whose fixed probabilities are :data:`SEMANTIC_PIXELS`, ``[1, 3, 2, 4]``.

    Its decode also carries each pixel's argmax class, int64 ``[1, 2, 4]``.
    """

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        probs = torch.tensor(SEMANTIC_PIXELS).permute(2, 0, 1).unsqueeze(0)
        return compose(
            [
                {
                    PREDICTION_KEY["semantic_seg"]: probs.argmax(dim=1),
                    PROBABILITIES: probs,
                }
            ]
        )


ORDINAL_CONDITIONALS = (0.75, 0.75, 0.25)
"""The fixed conditionals ``P(Y > k | Y > k-1)`` of :class:`FixedOrdinal`'s four ranks."""


class FixedOrdinal(torch.nn.Module):
    """The shipped ordinal head's decode, composed, of fixed :data:`ORDINAL_CONDITIONALS`."""

    def __init__(self) -> None:
        super().__init__()
        self.head = OrdinalHead(1, len(ORDINAL_CONDITIONALS) + 1)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        logits = torch.logit(torch.tensor([ORDINAL_CONDITIONALS]))
        return compose([self.head.decode({"logits": logits})])


class FixedRegressor(torch.nn.Module):
    """One regression head whose fixed value is 0.42."""

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        return compose([{PREDICTION_KEY["regression"]: torch.tensor([0.42])}])


class ConvBackbone(torch.nn.Module):
    """A model whose ``.backbone`` is one 3-to-8-channel 3x3 convolution."""

    def __init__(self) -> None:
        super().__init__()
        self.backbone = torch.nn.Conv2d(3, 8, 3, padding=1)


class PassThroughBackbone(torch.nn.Module):
    """A model whose ``.backbone`` hands its input on, so a pooled feature is a band mean."""

    def __init__(self) -> None:
        super().__init__()
        self.backbone = torch.nn.Identity()
        self.head = torch.nn.Linear(3, 1)


class ScorelessDetector(torch.nn.Module):
    """A detector answering one box and its label and no ``scores``, whatever its knobs say."""

    def __init__(self) -> None:
        super().__init__()
        self.score_thresh = 0.0
        self.detections_per_img = 1

    def forward(
        self, imgs: list[torch.Tensor]
    ) -> list[dict[str, torch.Tensor]]:
        return [
            {
                "boxes": torch.zeros((1, 4)),
                "labels": torch.zeros((1,), dtype=torch.int64),
            }
        ]


def build_known_scores(**_: object) -> torch.nn.Module:
    return KnownScoresDetector()


def build_scoreless(**_: object) -> torch.nn.Module:
    return ScorelessDetector()


def build_two_head(**_: object) -> torch.nn.Module:
    return TwoHeadClassifier()


def build_quarter_classifier(**_: object) -> torch.nn.Module:
    return QuarterClassifier()


def build_fixed_semantic(**_: object) -> torch.nn.Module:
    return FixedSemanticSegmenter()


def build_fixed_ordinal(**_: object) -> torch.nn.Module:
    return FixedOrdinal()


def build_fixed_regressor(**_: object) -> torch.nn.Module:
    return FixedRegressor()


def build_conv_backbone(**_: object) -> torch.nn.Module:
    return ConvBackbone()


def build_pass_through_backbone(**_: object) -> torch.nn.Module:
    return PassThroughBackbone()


def build_linear(**_: object) -> torch.nn.Module:
    return torch.nn.Linear(3, 3)


def predictor_for(
    tmp_path: Path, builder: str, task: str, data: dict | None = None
) -> GenericPredictor:
    """Return a ``GenericPredictor`` over a registered checkpoint of ``scorer_models:<builder>``.

    A ``task`` run over the builder (:func:`scorer_model_source`) completes and registers the
    checkpoint, which is loaded through ``load_registered_checkpoint``; ``data`` is
    :func:`predictor_over`'s.
    """
    return predictor_over(tmp_path, scorer_model_source(builder, task), data)


def scorer_model_source(builder: str, task: str) -> dict:
    """Return the ``model_source`` of ``scorer_models:<builder>`` for ``task``.

    It names no builder keyword and normalizes by its own frames' statistics.
    """
    from tests import REPO_ROOT
    from tests._chain_fixtures import BESPOKE_MODELS, FRAME_STATISTICS

    return {
        "builder": f"scorer_models:{builder}",
        "builder_kwargs": {},
        "source_files": [
            str(REPO_ROOT / "tests" / "scorer_models.py"),
            BESPOKE_MODELS,
        ],
        "task": task,
        "normalization": FRAME_STATISTICS,
    }


def predictor_over(
    tmp_path: Path, model_source: dict, data: dict | None = None
) -> GenericPredictor:
    """Return a ``GenericPredictor`` over the checkpoint a run of ``model_source`` registers.

    The run is ``finished_run``'s under ``tmp_path``, over ``data`` when given (a semantic
    segmentation run names its masks there) and its own frames otherwise.
    """
    from tcip_mcp.model_registry import load_registered_checkpoint
    from tcip_mcp.pipelines.inference.generic_predictor import GenericPredictor
    from tests._verified_checkpoint_fixtures import registered_checkpoint

    path = registered_checkpoint(
        tmp_path, model_source=model_source, data=data
    )
    return GenericPredictor(
        load_registered_checkpoint(path, project=tmp_path), device="cpu"
    )
