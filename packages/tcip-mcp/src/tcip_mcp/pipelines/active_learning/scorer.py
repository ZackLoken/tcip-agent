"""Active learning scorers: rank unlabeled images by informativeness.

Scorers resolve from a scorer block through a small dict registry of factories taking the task
and the block's values as keywords (``resolve_scorer``), each registered beside whether the
scorers it builds read a detector pass's detections, extensible with ``register_scorer``,
composing a new acquisition function (e.g. margin, least-confidence); the registered ones, the
values each takes and whether each reads detections are ``active_learning.scorer_catalog``'s.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from statistics import fmean
from typing import TYPE_CHECKING, Any, NamedTuple, cast

import numpy as np
import torch
from scipy.spatial.distance import cdist
from torch.distributions import Categorical
from torch.nn import functional

from tcip_mcp.pipelines.eval_output import PROBABILITIES, class_probabilities
from tcip_mcp.pipelines.model_contract import DETECTOR_TASKS

if TYPE_CHECKING:
    from pathlib import Path

    from tcip_mcp.pipelines.active_learning import ScorerSpec
    from tcip_mcp.pipelines.data.band_groups import BandGroupRef
    from tcip_mcp.pipelines.inference.generic_predictor import GenericPredictor
    from tcip_mcp.pipelines.inference.passes import DetectionPass, HeadPass

type Detections = Callable[
    [list[Path | BandGroupRef]], Sequence[DetectionPass | HeadPass]
]
"""A prepared detector pass's prediction: one result per image handed, in the order handed."""


class BaseScorer(ABC):
    """Rank images by how valuable they'd be to label next."""

    @abstractmethod
    def score(
        self,
        image_paths: list[Path | BandGroupRef],
        labeled: list[Path | BandGroupRef],
        predictor: GenericPredictor,
        detections: Detections | None,
    ) -> list[tuple[Path | BandGroupRef, float]]:
        """Return (path, score) pairs of ``image_paths`` sorted descending, most valuable first.

        ``labeled`` are the images of the candidates' capture already finished, which a scorer
        measuring the candidates against what is labeled reads. Each image is read through the
        loaded checkpoint ``predictor``: its model, its device and its ``in_chans`` travel
        together. ``detections`` is the prediction of a detector pass prepared at a stated floor
        over that same predictor, for a scorer registered as reading detections over a detector,
        else ``None``.
        """
        ...


class UncertaintyScorer(BaseScorer):
    """Score by prediction uncertainty.

    For detection: one minus the mean score of a pass's detections.
    For any other model: uses the entropy of its heads' class probabilities.
    """

    def __init__(self, task: str) -> None:
        """Hold the ``task`` whose model outputs the scorer reads."""
        self.task = task

    @torch.no_grad()
    def score(
        self,
        image_paths: list[Path | BandGroupRef],
        labeled: list[Path | BandGroupRef],
        predictor: GenericPredictor,
        detections: Detections | None,
    ) -> list[tuple[Path | BandGroupRef, float]]:
        """Return (path, uncertainty) pairs sorted descending; ``labeled`` is not read.

        A detector's uncertainty is one minus the mean score of the detections ``detections``
        answers for its frame, 0.0 for a frame with none; a detector handed no ``detections``
        refuses (``ValueError``). Any other model's is the mean over its heads of each head's
        entropy over the class axis of its class probabilities
        (``eval_output.class_probabilities``), averaged over its samples and pixels. Raises
        ``ValueError`` for an output carrying no class probabilities, and propagates
        ``class_probabilities``' refusal.
        """
        if self.task in DETECTOR_TASKS:
            if detections is None:
                raise ValueError(
                    f"the uncertainty scorer ranks a {self.task} model by the detections of a "
                    "pass at a stated floor, and was handed none: state conf, the least "
                    "confidence a detection keeps for this ranking."
                )
            scored = [
                (path, detection_uncertainty(cast("DetectionPass", result)))
                for path, result in zip(
                    image_paths, detections(image_paths), strict=True
                )
            ]
            scored.sort(key=lambda x: x[1], reverse=True)
            return scored

        model = predictor.model
        model.eval()
        scored = []

        for path in image_paths:
            outputs = model(predictor.model_input(path)[0].unsqueeze(0))
            probabilities = class_probabilities(
                outputs if isinstance(outputs, dict) else {}
            )
            if not probabilities:
                raise ValueError(
                    f"the uncertainty scorer cannot score a {self.task} model: no head of "
                    f"its output carries class probabilities under {PROBABILITIES!r} to "
                    "take an entropy of."
                )
            scored.append(
                (
                    path,
                    fmean(
                        Categorical(probs=p).entropy().mean().item()
                        for p in probabilities
                    ),
                )
            )

        scored.sort(key=lambda x: x[1], reverse=True)
        return scored


def detection_uncertainty(result: DetectionPass) -> float:
    """Return one minus the mean score of ``result``'s detections, 0.0 for a frame with none.

    A frame with no detection holds no ambiguous decision, so it ranks lowest.
    """
    if not result.detections:
        return 0.0
    return 1.0 - fmean(d.score for d in result.detections)


class DiversityScorer(BaseScorer):
    """Score by embedding distance from the labeled images.

    An image's embedding is its backbone's last feature map, average-pooled; images far from
    every labeled image in that space are most valuable.
    """

    @staticmethod
    def _embeddings(
        images: list[Path | BandGroupRef], predictor: GenericPredictor
    ) -> np.ndarray:
        """Return the ``[N, D]`` embeddings of ``images`` under ``predictor``'s backbone."""
        backbone = cast(Any, predictor.model).backbone
        embeddings = []
        for path in images:
            feats = backbone(predictor.model_input(path)[0].unsqueeze(0))
            feat = (
                list(feats.values())[-1] if isinstance(feats, dict) else feats
            )
            pooled = functional.adaptive_avg_pool2d(feat, 1).flatten()
            embeddings.append(pooled.cpu().numpy())
        return np.stack(embeddings)

    @torch.no_grad()
    def score(
        self,
        image_paths: list[Path | BandGroupRef],
        labeled: list[Path | BandGroupRef],
        predictor: GenericPredictor,
        detections: Detections | None,
    ) -> list[tuple[Path | BandGroupRef, float]]:
        """Return (path, cosine distance to the nearest labeled image) pairs, descending.

        ``detections`` is not read. Raises ``ValueError`` when ``labeled`` is empty, and
        ``RuntimeError`` for a model exposing no ``backbone``.
        """
        if not labeled:
            raise ValueError(
                "diversity ranks each image by its distance to the capture's labeled images, "
                "and the capture has no image finished for the subject: name the subject, and "
                "mark the images annotated complete, or rank by 'uncertainty'."
            )
        model = predictor.model
        if not hasattr(model, "backbone"):
            raise RuntimeError(
                f"DiversityScorer embeds images through the model's .backbone attribute, a "
                f"module answering feature maps; {type(model).__name__} exposes none."
            )
        model.eval()
        nearest = cdist(
            self._embeddings(image_paths, predictor),
            self._embeddings(labeled, predictor),
            "cosine",
        ).min(axis=1)
        scored = [
            (path, float(d))
            for path, d in zip(image_paths, nearest, strict=True)
        ]
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored


class CombinedScorer(BaseScorer):
    """Weighted combination of uncertainty and diversity scores, each normalized to [0, 1]."""

    def __init__(
        self,
        task: str,
        uncertainty_weight: float,
        diversity_weight: float,
    ) -> None:
        """Combine an uncertainty scorer for ``task`` and a diversity scorer at their weights."""
        self.unc = UncertaintyScorer(task)
        self.div = DiversityScorer()
        self.uw = uncertainty_weight
        self.dw = diversity_weight

    def score(
        self,
        image_paths: list[Path | BandGroupRef],
        labeled: list[Path | BandGroupRef],
        predictor: GenericPredictor,
        detections: Detections | None,
    ) -> list[tuple[Path | BandGroupRef, float]]:
        """Return (path, weighted sum of the normalized scores) pairs sorted descending.

        Each term is min-max scaled (``sklearn.preprocessing.minmax_scale``, a constant term
        scaling to zeros). The diversity term measures against ``labeled``
        (:meth:`DiversityScorer.score`, whose refusals propagate); the uncertainty term reads
        ``detections`` (:meth:`UncertaintyScorer.score`). The two rankings are joined by each
        candidate's file (:func:`source_path_of`).
        """
        from sklearn.preprocessing import minmax_scale

        from tcip_mcp.pipelines.image_utils import source_path_of

        def _normalize(
            scored: list[tuple[Path | BandGroupRef, float]],
        ) -> dict[str, float]:
            d = {source_path_of(p): s for p, s in scored}
            return dict(zip(d, minmax_scale(list(d.values())), strict=True))

        div_norm = _normalize(
            self.div.score(image_paths, labeled, predictor, detections)
        )
        unc_norm = _normalize(
            self.unc.score(image_paths, labeled, predictor, detections)
        )

        combined = []
        for p in image_paths:
            key = source_path_of(p)
            s = self.uw * unc_norm.get(key, 0) + self.dw * div_norm.get(key, 0)
            combined.append((p, s))

        combined.sort(key=lambda x: x[1], reverse=True)
        return combined


TASK_PARAMETER = "task"
"""The keyword a scorer factory is handed the checkpoint's task under (:func:`resolve_scorer`)."""

READS_DETECTIONS = "reads_detections"
"""The attribute a dotted scorer factory states whether its scorers read detections under, and
:func:`register_scorer`'s keyword for the same."""


class RegisteredScorer(NamedTuple):
    """A registered scorer: its factory and whether the scorers it builds read detections.

    ``factory`` takes the task under :data:`TASK_PARAMETER` and a block's values as keywords;
    ``reads_detections`` is whether its scorers read the ``detections`` of a detector pass.
    """

    factory: Callable[..., object]
    reads_detections: bool


class ResolvedScorer(NamedTuple):
    """A scorer a block built, beside whether it reads the ``detections`` of a detector pass."""

    scorer: BaseScorer
    reads_detections: bool


SCORER_REGISTRY: dict[str, RegisteredScorer] = {
    "uncertainty": RegisteredScorer(UncertaintyScorer, reads_detections=True),
    "diversity": RegisteredScorer(
        lambda task: DiversityScorer(), reads_detections=False
    ),
    "combined": RegisteredScorer(CombinedScorer, reads_detections=True),
}
"""Each scorer a block may name, as its factory beside whether its scorers read detections."""


def register_scorer(
    name: str, factory: Callable[..., BaseScorer], *, reads_detections: bool
) -> None:
    """Register an acquisition-function scorer's factory under ``name``.

    The factory takes the task under :data:`TASK_PARAMETER` and the block's values as keywords;
    a scorer block naming ``name`` resolves to it. ``reads_detections`` is whether the scorers it
    builds read the ``detections`` of a detector pass. Its values model is read first
    (:func:`~tcip_mcp.pipelines.active_learning.values_model`), whose refusal of a factory naming
    no :data:`TASK_PARAMETER` propagates.
    """
    from tcip_mcp.pipelines.active_learning import values_model

    values_model(factory)
    SCORER_REGISTRY[name] = RegisteredScorer(factory, reads_detections)


def resolve_scorer(block: ScorerSpec, task: str) -> ResolvedScorer:
    """Build the scorer ``block`` names for ``task`` from the block's own values.

    The factory is the one registered under ``block.name``, or the dotted ``module:factory`` it
    names (:func:`~tcip_mcp.pipelines.model_build.resolve_named`, whose refusals propagate), and
    is called with the block's values (``ScorerSpec.model_extra``) and ``task`` under
    :data:`TASK_PARAMETER`, all as keywords. Whether it reads detections is the registry's, or
    the dotted factory's own :data:`READS_DETECTIONS` attribute; a dotted factory stating no
    boolean there refuses (``TypeError``) naming it. The call refuses (``TypeError``) a value the
    factory requires that the block leaves unstated, one the block states that the factory does
    not take, a factory taking no :data:`TASK_PARAMETER`, and a block stating one, naming each; a
    factory that builds anything but a :class:`BaseScorer` refuses (``TypeError``) naming
    ``block.name``.
    """
    from tcip_mcp.pipelines.model_build import resolve_named

    target = resolve_named(
        block.name, SCORER_REGISTRY, kind="scorer", register="register_scorer"
    )
    if not isinstance(target, RegisteredScorer):
        reads = getattr(target, READS_DETECTIONS, None)
        if not isinstance(reads, bool):
            raise TypeError(
                f"scorer {block.name!r} states no {READS_DETECTIONS}: a dotted scorer factory "
                f"states whether its scorers read a detector pass's detections as its "
                f"{READS_DETECTIONS} attribute, True or False."
            )
        target = RegisteredScorer(target, reads)
    scorer = target.factory(
        **(block.model_extra or {}), **{TASK_PARAMETER: task}
    )
    if not isinstance(scorer, BaseScorer):
        raise TypeError(
            f"scorer {block.name!r} built a {type(scorer).__name__}, not a BaseScorer: a "
            "scorer factory returns the BaseScorer it builds."
        )
    return ResolvedScorer(scorer, target.reads_detections)
