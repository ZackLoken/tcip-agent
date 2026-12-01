"""The evaluation-output key convention: the contract holds a model to it and every reader reads it.

A non-detector model's evaluation output is keyed by ``eval_output.compose``. The model contract
and a launch preflight refuse a model of a declared task that answers its heads' decode keys as
they are, naming the key; a custom task keeps its own keys. The uncertainty scorer takes the
entropy over the class axis of each head's class probabilities, worked here by hand; ``evaluate``
scores each declared task's prediction as scikit-learn does; triage scores a composed
classifier's passes.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pytest

pytest.importorskip("torch")
metrics = pytest.importorskip("sklearn.metrics")

import torch  # noqa: E402

from tcip_mcp.pipelines.eval_output import (  # noqa: E402
    CONFIDENCES,
    PREDICTION_KEY,
    PROBABILITIES,
    compose,
    head_values,
    prediction,
    prediction_key,
)
from tcip_mcp.pipelines.model_contract import check_model_contract  # noqa: E402
from tests._chain_fixtures import (  # noqa: E402
    BESPOKE_CLASSIFIER,
    BESPOKE_MODELS,
    BESPOKE_ORDINAL,
    BESPOKE_REGRESSOR,
    BESPOKE_SEMANTIC_SEG,
    FRAME_STATISTICS,
    band_statistics,
)
from tests._training_values import (  # noqa: E402
    IOU_THRESHOLD,
    RATIONALE,
    adamw_optimizer,
    drawn_split,
)

if TYPE_CHECKING:
    from tests.bespoke_models import BespokeComposed

FRAME = (64, 64)
"""The ``(width, height)`` a contract smoke synthesizes its batch at."""
CLASSES = 3
"""The class or rank count a counted task's model is built and smoked at."""
FLOAT32 = 32 * torch.finfo(torch.float32).eps
"""The relative tolerance of an entropy the scorer takes in float32 against one worked in float64:
one float32 rounding for each of the at most 32 terms an entropy here sums (eight pixels by three
classes, and their mean)."""


def _built(task: str) -> BespokeComposed:
    """Return the bespoke model of ``task`` over :func:`band_statistics`, at :data:`CLASSES`."""
    from tests import bespoke_models

    statistics = band_statistics()
    return {
        "classification": lambda: bespoke_models.build_bespoke_classifier(
            num_classes=CLASSES, **statistics
        ),
        "ordinal": lambda: bespoke_models.build_bespoke_ordinal(
            num_ranks=CLASSES, **statistics
        ),
        "regression": lambda: bespoke_models.build_bespoke_regressor(
            **statistics
        ),
        "semantic_seg": lambda: bespoke_models.build_bespoke_semantic_seg(
            num_classes=CLASSES, **statistics
        ),
    }[task]()


def _contract(model: torch.nn.Module, task: str) -> dict:
    """Return the contract report of ``model`` at ``task`` over a synthesized batch."""
    dims = {"in_chans": 3, "img_size": FRAME}
    if task != "regression":
        dims["num_classes"] = CLASSES
    return dict(
        check_model_contract(
            model, task, device=torch.device("cpu"), dims=dims
        )
    )


@pytest.mark.parametrize("task", sorted(PREDICTION_KEY))
def test_a_composed_model_passes_the_contract_and_its_uncomposed_twin_is_refused(
    task: str,
) -> None:
    """Each shipped head composed passes; the same modules answering bare decode keys refuse.

    The refusal names the key the prediction is read under and ``eval_output.compose``.
    """
    from tests.bespoke_models import uncomposed

    model = _built(task)
    report = _contract(model, task)
    assert report["ok"], report["issues"]

    refused = _contract(uncomposed(model), task)
    assert refused["ok"] is False
    (issue,) = refused["issues"]
    assert repr(prediction_key(task)) in issue
    assert "eval_output.compose" in issue


def test_a_prediction_that_is_not_a_tensor_is_refused_naming_what_it_holds() -> (
    None
):
    """A classifier whose composed prediction is a list is refused naming the key and ``list``."""

    class _ListPrediction(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.weight = torch.nn.Parameter(torch.ones(()))

        def forward(
            self, images: torch.Tensor, targets: dict | None = None
        ) -> dict:
            if self.training and targets is not None:
                return {"loss": self.weight * images.mean()}
            return compose([{PREDICTION_KEY["classification"]: [0, 1]}])

    report = _contract(_ListPrediction(), "classification")
    (issue,) = report["issues"]
    assert f"holds list under {prediction_key('classification')!r}" in issue


def _preflight(project: Path, builder: str) -> dict:
    """Return ``preflight_config``'s smoked answer for a classifier of ``builder`` on table data."""
    from tcip_mcp.tools.training_tools import preflight_config
    from tests._chain_fixtures import training_config
    from tests._verified_checkpoint_fixtures import table_images

    config = training_config(
        project,
        {
            "builder": builder,
            "source_files": [BESPOKE_MODELS],
            "task": "classification",
            "normalization": FRAME_STATISTICS,
        },
        {**table_images(project / "ds"), "split": drawn_split(val_ratio=0.0)},
        batch_size=2,
    )
    config["evaluation"]["selection_metric"] = "loss"
    return preflight_config(project, config, smoke=True)


def test_a_launch_preflight_refuses_an_uncomposed_classifier_naming_the_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A classifier answering bare decode keys fails its preflight, the issue naming the key.

    The same classifier composed passes the same preflight.
    """
    monkeypatch.chdir(tmp_path)

    refused = _preflight(
        tmp_path / "bare", "bespoke_models:build_uncomposed_classifier"
    )
    assert refused["valid"] is False
    assert any(
        issue.startswith("model contract")
        and repr(prediction_key("classification")) in issue
        and "eval_output.compose" in issue
        for issue in refused["issues"]
    ), refused["issues"]

    passed = _preflight(tmp_path / "composed", BESPOKE_CLASSIFIER)
    assert passed["valid"] is True, passed["issues"]


@pytest.mark.parametrize("task", sorted(PREDICTION_KEY))
def test_evaluate_refuses_an_uncomposed_model_naming_the_key(
    task: str,
) -> None:
    """``evaluate`` raises for a model answering bare decode keys, naming the key it reads."""
    import re

    from tcip_mcp.pipelines.model_build import ContractDims
    from tcip_mcp.pipelines.model_contract import synth_batch
    from tcip_mcp.pipelines.schemas import ModelDims
    from tcip_mcp.pipelines.training.evaluation import evaluate
    from tests.bespoke_models import uncomposed

    device = torch.device("cpu")
    smoked = ContractDims(in_chans=3, img_size=FRAME)
    dims = ModelDims(in_chans=3)
    if task != "regression":
        smoked["num_classes"] = CLASSES
        dims["num_ranks" if task == "ordinal" else "num_classes"] = CLASSES
    batch = synth_batch(task, smoked, device)
    with pytest.raises(
        ValueError, match=re.escape(repr(prediction_key(task)))
    ):
        evaluate(
            uncomposed(_built(task)),
            [batch],
            device,
            task,
            dims=dims,
            conf_threshold=None,
            iou_threshold=IOU_THRESHOLD,
            score_weights=None,
            trait=None,
            density=None,
            mask_cut=None,
        )


def test_head_zero_is_read_by_its_index_whatever_the_outputs_order() -> None:
    """Head 0's prediction is read wherever the output lists it, and heads read by index.

    Eleven heads' confidences, listed last head first, read back 0 to 10, so head 10 is not
    read as head 1; a key outside the convention is not read.
    """
    decoded = [
        {
            PREDICTION_KEY["classification"]: torch.tensor([i]),
            CONFIDENCES: [float(i)],
        }
        for i in range(11)
    ]
    out = dict(reversed(list(compose(decoded).items())))
    out[CONFIDENCES] = [99.0]

    assert prediction(out, "classification").tolist() == [0]
    assert head_values(out, CONFIDENCES) == [[float(i)] for i in range(11)]


def _scored(predictor: object, task: str, tmp_path: Path) -> float:
    """Return the uncertainty scorer's score for one 16 by 16 frame through ``predictor``."""
    from tcip_mcp.pipelines.active_learning.scorer import UncertaintyScorer
    from tests._producer_fixtures import write_image

    frame = write_image(tmp_path / "frame.png", (16, 16))
    ((_path, score),) = UncertaintyScorer(task=task).score(
        [frame], [], predictor, None
    )
    return score


def _semantic_data(tmp_path: Path) -> dict:
    """Return a three-class semantic segmentation run's images and masks directories."""
    from tests.test_mask_and_table_membership import _three_class_masks

    images_dir, masks_dir, _masks = _three_class_masks(tmp_path / "ds")
    return {"images_dir": str(images_dir), "labels_dir": str(masks_dir)}


def test_the_classification_score_is_the_entropy_of_its_class_probabilities(
    tmp_path: Path,
) -> None:
    """Probabilities [0.5, 0.25, 0.25] score -(0.5 ln 0.5 + 2 * 0.25 ln 0.25) = 1.5 ln 2."""
    from tests.scorer_models import predictor_for

    predictor = predictor_for(
        tmp_path, "build_quarter_classifier", "classification"
    )
    expected = -(0.5 * math.log(0.5) + 2 * 0.25 * math.log(0.25))
    assert expected == pytest.approx(1.5 * math.log(2))
    assert _scored(predictor, "classification", tmp_path) == pytest.approx(
        expected, rel=FLOAT32
    )


def test_the_semantic_score_is_the_mean_pixel_entropy_over_the_class_axis(
    tmp_path: Path,
) -> None:
    """A [1, 3, 2, 4] probability map scores the mean over its eight pixels of each one's entropy.

    Six pixels hold a permutation of [0.5, 0.25, 0.25], entropy 1.5 ln 2, and two one of
    [0.8, 0.1, 0.1], entropy -(0.8 ln 0.8 + 2 * 0.1 ln 0.1); the int64 class map beside them
    is not read.
    """
    from tests.scorer_models import SEMANTIC_PIXELS, predictor_for

    predictor = predictor_for(
        tmp_path,
        "build_fixed_semantic",
        "semantic_seg",
        _semantic_data(tmp_path),
    )
    quarter = 1.5 * math.log(2)
    tenth = -(0.8 * math.log(0.8) + 2 * 0.1 * math.log(0.1))
    expected = (6 * quarter + 2 * tenth) / 8
    worked = [
        -sum(p * math.log(p) for p in pixel)
        for row in SEMANTIC_PIXELS
        for pixel in row
    ]
    assert sorted(worked) == pytest.approx([tenth] * 2 + [quarter] * 6)
    assert _scored(predictor, "semantic_seg", tmp_path) == pytest.approx(
        expected, rel=FLOAT32
    )


def test_the_ordinal_score_is_the_entropy_of_its_rank_marginals(
    tmp_path: Path,
) -> None:
    """Conditionals [0.75, 0.75, 0.25] give the marginals the shipped decode answers.

    ``P(Y >= k)`` is [1, 0.75, 0.5625, 0.140625, 0], so the four ranks' marginals are the
    successive differences and the score their entropy.
    """
    from tests.scorer_models import predictor_for

    predictor = predictor_for(tmp_path, "build_fixed_ordinal", "ordinal")
    marginals = (1 - 0.75, 0.75 - 0.5625, 0.5625 - 0.140625, 0.140625)
    assert sum(marginals) == pytest.approx(1.0)
    expected = -sum(p * math.log(p) for p in marginals)
    assert _scored(predictor, "ordinal", tmp_path) == pytest.approx(
        expected, rel=FLOAT32
    )


def test_a_regression_model_is_refused_by_the_scorer_naming_the_key(
    tmp_path: Path,
) -> None:
    """A model with no class probabilities refuses, naming the key they are read under."""
    from tests.scorer_models import predictor_for

    predictor = predictor_for(tmp_path, "build_fixed_regressor", "regression")
    with pytest.raises(ValueError, match=repr(PROBABILITIES)):
        _scored(predictor, "regression", tmp_path)


@pytest.mark.parametrize(
    ("builder", "task"),
    [
        (BESPOKE_CLASSIFIER, "classification"),
        (BESPOKE_ORDINAL, "ordinal"),
        (BESPOKE_SEMANTIC_SEG, "semantic_seg"),
    ],
)
def test_a_built_shipped_head_scores_within_its_class_count(
    tmp_path: Path, builder: str, task: str
) -> None:
    """A shipped head's own probabilities, at its built weights, score between 0 and ln C."""
    from tests._verified_checkpoint_fixtures import bespoke_source
    from tests.scorer_models import predictor_over

    predictor = predictor_over(
        tmp_path,
        bespoke_source(builder, task),
        _semantic_data(tmp_path) if task == "semantic_seg" else None,
    )
    count = predictor.dims.get("num_classes") or predictor.dims["num_ranks"]
    score = _scored(predictor, task, tmp_path)
    assert 0.0 <= score <= math.log(count) + FLOAT32


def _evaluated(
    tmp_path: Path, builder: str, task: str, data: dict
) -> tuple[dict, torch.Tensor, torch.Tensor]:
    """Return ``evaluate_model``'s answer for a trained ``task`` run over ``data``.

    Beside it, the checkpoint's own predictions and targets over the same data
    (``scored_tensors``).
    """
    from tcip_mcp.pipelines.execution import Stated
    from tcip_mcp.tools.training_tools import evaluate_model
    from tests._verified_checkpoint_fixtures import (
        bespoke_source,
        scored_tensors,
        trained_run,
    )

    observation = trained_run(
        bespoke_source(builder, task),
        data,
        tmp_path,
        optimizer=adamw_optimizer(backbone_lr=1e-2, head_lr=1e-1),
    )
    answer = evaluate_model(
        tmp_path,
        observation.directory.name,
        data["images_dir"],
        data["labels_dir"],
        stated=Stated(),
        iou_threshold=IOU_THRESHOLD,
    )
    assert "error" not in answer, answer
    predicted, truth, _dims = scored_tensors(tmp_path, observation)
    return answer, predicted, truth


def _stored(value: float) -> float:
    """Return a scikit-learn figure as the platform stores it, at six places."""
    from tcip_mcp.pipelines.training.evaluation import rounded

    return rounded(float(value))


def _table(tmp_path: Path) -> dict:
    """Return eight brightening frames' images and a table of the grades 0, 1, 2 over them."""
    from tests.tiny_trainer_fixtures import write_regression_dataset

    images_dir, table = write_regression_dataset(
        tmp_path,
        [i / 8 for i in range(8)],
        [i * CLASSES // 8 for i in range(8)],
        height=48,
        width=64,
    )
    return {"images_dir": str(images_dir), "labels_dir": str(table)}


def test_evaluate_reports_classification_accuracy_as_scikit_learn(
    tmp_path: Path,
) -> None:
    answer, predicted, truth = _evaluated(
        tmp_path, BESPOKE_CLASSIFIER, "classification", _table(tmp_path)
    )
    assert answer["accuracy"] == _stored(
        metrics.accuracy_score(truth.numpy(), predicted.numpy())
    )


def test_evaluate_reports_ordinal_mae_as_scikit_learn(tmp_path: Path) -> None:
    answer, predicted, truth = _evaluated(
        tmp_path, BESPOKE_ORDINAL, "ordinal", _table(tmp_path)
    )
    assert answer["mae"] == _stored(
        metrics.mean_absolute_error(truth.numpy(), predicted.numpy())
    )


def test_evaluate_reports_regression_mae_as_scikit_learn(
    tmp_path: Path,
) -> None:
    answer, predicted, truth = _evaluated(
        tmp_path, BESPOKE_REGRESSOR, "regression", _table(tmp_path)
    )
    assert answer["mae"] == _stored(
        metrics.mean_absolute_error(truth.numpy(), predicted.numpy())
    )


def test_evaluate_reports_semantic_pixel_accuracy_as_scikit_learn(
    tmp_path: Path,
) -> None:
    """Pixel accuracy is scikit-learn's over the class map brought to the mask's frame (nearest)."""
    answer, predicted, truth = _evaluated(
        tmp_path,
        BESPOKE_SEMANTIC_SEG,
        "semantic_seg",
        _semantic_data(tmp_path),
    )
    framed = torch.nn.functional.interpolate(
        predicted.unsqueeze(1).float(), size=truth.shape[-2:], mode="nearest"
    ).long()
    assert answer["pixel_acc"] == _stored(
        metrics.accuracy_score(
            truth.reshape(-1).numpy(), framed.reshape(-1).numpy()
        )
    )


def test_triage_scores_a_composed_classifiers_passes_by_their_own_confidences(
    tmp_path: Path,
) -> None:
    """Triage lists no pass of a composed classifier unscoreable.

    Its review queue holds the frames whose confidence the model itself answers in the band, a
    band from zero up to the middle frame's confidence, so it holds some frames and not all.
    """
    from tcip_mcp.model_registry import load_registered_checkpoint
    from tcip_mcp.pipelines.execution import Stated, prepare
    from tcip_mcp.tools.feedback_tools import triage_predictions
    from tests._verified_checkpoint_fixtures import (
        bespoke_source,
        registered_checkpoint,
    )

    data = _table(tmp_path)
    path = registered_checkpoint(
        tmp_path,
        model_source=bespoke_source(BESPOKE_CLASSIFIER, "classification"),
        data={**data, "split": drawn_split(val_ratio=0.0)},
    )
    runnable = prepare(
        load_registered_checkpoint(path, project=tmp_path),
        Stated().model_copy(update={"tile": False}),
    ).runnable()
    frames = sorted(p for p in Path(data["images_dir"]).iterdir() if p.suffix)
    least = {
        Path(p.image).name: float(
            min(np.concatenate(head_values(p.outputs, CONFIDENCES)))
        )
        for p in runnable.predict(frames)
    }
    band = {
        "low": 0.0,
        "high": sorted(least.values())[len(least) // 2],
        "rationale": RATIONALE,
    }
    in_band = {
        name
        for name, conf in least.items()
        if band["low"] <= conf < band["high"]
    }
    assert 0 < len(in_band) < len(frames), least

    answer = triage_predictions(
        tmp_path, checkpoint_path=path, images_dir=data["images_dir"], **band
    )
    assert answer["unscoreable_images"] == [], answer
    assert {Path(image).name for image in answer["review_images"]} == in_band


def test_the_toolkit_inventory_states_the_convention_and_each_declared_key() -> (
    None
):
    """The served ``toolkit-inventory`` names ``compose`` and each declared task's key."""
    from tcip_mcp.tools.knowledge_tools import serve_domain_knowledge

    content = serve_domain_knowledge("toolkit-inventory")["content"]

    assert "eval_output.compose" in content
    assert "eval_output.prediction_key(task)" in content
    for task, key in PREDICTION_KEY.items():
        assert f"`{key}` for `{task}`" in content, task
    assert f"every head's `{CONFIDENCES}`" in content
    assert f"every head's `{PROBABILITIES}`" in content
