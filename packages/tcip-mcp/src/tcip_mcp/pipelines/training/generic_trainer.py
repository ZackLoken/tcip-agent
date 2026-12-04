"""Task-agnostic training loop for a bespoke ``model_source`` model.

This trainer works with any task type (detection, classification, ordinal, regression,
segmentation) because it delegates everything to the model's forward() which returns a loss dict in
train mode.

Provides: progressive unfreezing, early stopping, mixed precision, gradient accumulation,
    checkpoints; metrics leave through the ``epoch_callback`` and ``batch_callback`` it is given.
"""

from __future__ import annotations

import functools
import itertools
import logging
import math
import random
import time
from dataclasses import dataclass, fields
from pathlib import Path
from typing import TYPE_CHECKING, Any, Unpack, cast

import numpy as np
import torch
from pydantic import BaseModel
from torch.utils.data import DataLoader

from tcip_mcp.experiments import BATCH_LOSS_KEY
from tcip_mcp.pipelines.components.backbones import BackboneWrapper
from tcip_mcp.pipelines.data.datasets import (
    indexed_sample_keys,
    instance_targets,
)
from tcip_mcp.pipelines.model_build import (
    CONFIG_KEY,
    GEOMETRY_KEY,
    METRICS_KEY,
    SNAPSHOT_KEY,
    STATE_DICT_KEY,
    build_from_model_source,
    placement,
)
from tcip_mcp.pipelines.model_contract import DETECTOR_TASKS
from tcip_mcp.pipelines.schemas import (
    CENTER_MATCH_COMPARABILITY_KEYS,
    VAL_METRIC_PREFIX,
    CosineSchedule,
    DataSpec,
    DefaultTrainerRegime,
    DetectorGeometry,
    HorizonSchedule,
    OneCycleSchedule,
    PlateauSchedule,
    SchedulerSpec,
    StageSpec,
    StatedDetectorGeometry,
    StatedDirection,
    StepSchedule,
    TrainConfigSchema,
    TrainGeometry,
    TraitRevisionRef,
    run_frame,
    selection_of,
)
from tcip_mcp.pipelines.training.evaluation import (
    VAL_LOSS_KEY,
    EvaluationKeywords,
    evaluate,
)
from tcip_mcp.pipelines.training.optimizer_factory import (
    GROUPS_KEY,
    TRAINING_STATE_KEYS,
    build_optimizer,
    capture_training_state,
    captured_sources,
    compute_lr_scale,
    head_group,
    restore_training_state,
)
from tcip_mcp.pipelines.training.run_registry import TrainRun
from tcip_store import scalar_number, stored_numbers

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable

    from pydantic import JsonValue

    from tcip_mcp.pipelines.data.augmentations import Transforms
    from tcip_mcp.pipelines.data.datasets import BaseDataset
    from tcip_mcp.pipelines.training.collation import Batch
    from tcip_mcp.traits import TraitEntry

logger = logging.getLogger(__name__)

BATCH_ROWS_PER_EPOCH = 10
"""Per-batch rows an epoch emits when ``log_every_n_batches`` is unstated
(:func:`batch_row_ends`)."""


def batch_row_ends(n_batches: int) -> set[int]:
    """Return the one-based batch counts after which an epoch emits a per-batch row by default.

    For an epoch of ``n_batches`` batches they are :data:`BATCH_ROWS_PER_EPOCH` evenly spaced
    ends, the last the epoch's own, or every batch of an epoch shorter than that.
    """
    rows = min(BATCH_ROWS_PER_EPOCH, n_batches)
    return {math.ceil(k * n_batches / rows) for k in range(1, rows + 1)}


def _warmup_starts(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    captured: list[dict],
    target_lrs: list[float],
) -> list[float]:
    """Return the learning rate each of ``optimizer``'s param groups warms up from.

    Each rate is read from ``captured``, the handed-off capture's param groups (its
    :data:`GROUPS_KEY`), through their membership (``optimizer_factory.captured_sources``): the
    one rate its members' captured groups ran at, ``0.0`` for a group whose members no captured
    group held (they were not training), and its own target for an empty group. Refuses
    (``ValueError``) a group mixing held and unheld members, or members whose captured groups
    ran at different rates.
    """
    starts = []
    for index, (sources, target) in enumerate(
        zip(captured_sources(model, optimizer, captured), target_lrs)
    ):
        if not sources:
            starts.append(target)
        elif sources == {None}:
            starts.append(0.0)
        else:
            rates = {
                captured[i]["settings"]["lr"] for i in sources if i is not None
            }
            if None in sources or len(rates) != 1:
                raise ValueError(
                    f"param group {index} has no one rate to warm up from: its members ran at "
                    f"{sorted(rates)}{' and some were not training' if None in sources else ''}."
                )
            starts.append(rates.pop())
    return starts


def set_seed(seed: int, *, deterministic: bool) -> None:
    """Seed random / numpy / torch (+ cuda) for reproducible runs.

    ``deterministic`` additionally forces cuDNN deterministic algorithms
    (``cudnn.deterministic=True``, ``cudnn.benchmark=False``).
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


@dataclass(frozen=True)
class RngState:
    """Every random stream a run draws from, as :func:`capture_rng_state` captured it.

    The streams are python's, numpy's, torch's, each CUDA device's (``None`` without CUDA) and the
    generator a loader shuffles with (``None`` for a loader that has none).
    """

    python_rng_state: tuple[object, ...]
    numpy_rng_state: (
        dict[str, object] | tuple[str, np.ndarray, int, int, float]
    )
    torch_rng_state: torch.Tensor
    cuda_rng_state: list[torch.Tensor] | None
    loader_rng_state: torch.Tensor | None


def capture_rng_state(loader_generator: torch.Generator | None) -> RngState:
    """Snapshot every random stream a run draws from, ``loader_generator``'s among them."""
    return RngState(
        python_rng_state=random.getstate(),
        numpy_rng_state=np.random.get_state(),
        torch_rng_state=torch.get_rng_state(),
        cuda_rng_state=torch.cuda.get_rng_state_all()
        if torch.cuda.is_available()
        else None,
        loader_rng_state=None
        if loader_generator is None
        else loader_generator.get_state(),
    )


def restore_rng_state(
    state: RngState, loader_generator: torch.Generator | None
) -> None:
    """Restore the streams :func:`capture_rng_state` captured.

    The loader's goes into ``loader_generator``. Refuses (``ValueError``) a capture and a loader
    that disagree on whether the loader draws from a generator of its own.
    """
    if (state.loader_rng_state is None) != (loader_generator is None):
        raise ValueError(
            "the captured random state and this loader disagree on whether the loader shuffles "
            "from a generator of its own; resume with a loader built the way the run's was."
        )
    torch.set_rng_state(state.torch_rng_state)
    if state.cuda_rng_state is not None:
        torch.cuda.set_rng_state_all(state.cuda_rng_state)
    np.random.set_state(state.numpy_rng_state)
    random.setstate(state.python_rng_state)
    if loader_generator is not None and state.loader_rng_state is not None:
        loader_generator.set_state(state.loader_rng_state)


def loader_worker_init(
    worker_id: int, *, num_workers: int | None = None
) -> None:
    """Initialize one DataLoader worker process.

    It configures the platform GDAL cache budget at ``1 / num_workers`` of it per worker (the
    whole budget for ``None``), and seeds numpy and random from the seed torch gave the worker
    (``torch.initial_seed``, the loader generator's base seed plus ``worker_id``).
    """
    from tcip_mcp.pipelines.raster_source import configure_gdal_cache

    share = 1.0 / num_workers if num_workers else 1.0
    configure_gdal_cache(share=share)
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def seeded_loader_kwargs(seed: int, num_workers: int | None = None) -> dict:
    """Return DataLoader kwargs wiring a worker initializer and a ``generator`` seeded by ``seed``.

    The initializer is :func:`loader_worker_init` as the ``worker_init_fn``, scaled by
    ``num_workers`` when given.
    """
    generator = torch.Generator()
    generator.manual_seed(seed)
    return {
        "worker_init_fn": functools.partial(
            loader_worker_init, num_workers=num_workers
        ),
        "generator": generator,
    }


def run_transforms(spec: TrainConfigSchema) -> Transforms | None:
    """Return the training transforms a validated config's ``augmentation`` declares.

    The config is a ``schemas.train_config`` one; the answer is ``None`` when it declares none.
    """
    augmentation = spec.augmentation
    if augmentation is None:
        return None
    from tcip_mcp.pipelines.data.augmentations import build_augmentation

    return build_augmentation(augmentation)


def run_loaders(
    run: TrainRun, train_ds: BaseDataset, val_ds: BaseDataset | None
) -> tuple[DataLoader, DataLoader | None]:
    """Return ``run``'s train loader and, when ``val_ds`` is given, its val loader.

    Both collate for the task its config names, at the batch size the run reads
    (``TrainRun.reads``) and its config's ``num_workers``, seeded from its ``seed``; the train
    loader draws through its config's ``sampler`` when one is stated.
    """
    from tcip_mcp.pipelines.data.samplers import build_sampler
    from tcip_mcp.pipelines.training.collation import task_collate

    spec = run.spec
    task = spec.model_source.task
    batch_size, num_workers = run.reads.batch_size, spec.num_workers
    loader_kwargs = seeded_loader_kwargs(spec.seed, num_workers=num_workers)
    # Built after the loader context is known: read order depends on the worker regime too.
    sampler = (
        None
        if spec.sampler is None
        else build_sampler(
            spec.sampler,
            train_ds,
            num_workers=num_workers,
            batch_size=batch_size,
        )
    )
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=(sampler is None),
        sampler=sampler,
        collate_fn=task_collate(task),
        num_workers=num_workers,
        **loader_kwargs,
    )
    val_loader = (
        None
        if val_ds is None
        else DataLoader(
            val_ds,
            batch_size=batch_size,
            shuffle=False,
            collate_fn=task_collate(task),
            num_workers=num_workers,
            **loader_kwargs,
        )
    )
    return train_loader, val_loader


def effective_data_geometry(
    task: str,
    data: DataSpec,
    train_ds: BaseDataset,
    stated: StatedDetectorGeometry | None,
) -> TrainGeometry:
    """Return the :class:`~tcip_mcp.pipelines.schemas.TrainGeometry` of a ``task`` run.

    The run's resolved data block is ``data``, and the geometry is read off what ``train_ds``
    serves.

    A detector's ``object_density`` is derived over the ``regions`` its train dataset exposes, a
    frame or a tile each (``derivations.derive_object_density``, whose refusals propagate),
    whoever built it; one exposing no ``regions`` refuses (``ValueError``) naming that interface.
    A run the platform resolved untiled (no ``data.tiling`` over a dataset it builds) records its
    ``native_size`` when its training frames all share one size; mixed sizes record none, and so
    does a run whose dataset a ``dataset_source`` builds. Probing is header-only for the common
    containers (``image_dimensions``) and needs the dataset's source list.

    A detector's geometry is derived over those regions at its frame (``schemas.run_frame``,
    ``derivations.derive_detector_geometry``), or for a run resolving no frame taken as
    ``stated`` (``model_source.detector_geometry``). A statement beside a resolved frame refuses
    (``ValueError``) naming the derivation, and a run with neither refuses naming both.
    """
    from tcip_mcp.pipelines.derivations import (
        derive_detector_geometry,
        derive_object_density,
    )

    untiled = data.tiling is None and data.dataset_source is None
    native_size = _uniform_native_size(train_ds) if untiled else None
    if task not in DETECTOR_TASKS:
        return TrainGeometry(
            native_size=native_size, object_density=None, detector=None
        )
    regions = getattr(train_ds, "regions", None)
    if regions is None:
        raise ValueError(
            f"this {task} run's train dataset exposes no regions: a detector's per-frame cap "
            "scales by the object density of the regions it trains on, so a dataset_source "
            "builder's dataset exposes regions, a list of derivations.Region, one per frame "
            "or tile it serves."
        )
    frame = run_frame(task, data.tiling, native_size)
    if frame is not None:
        if stated is not None:
            raise ValueError(
                f"this {task} run resolves its frame {frame}, so its detector's geometry derives "
                "from it (derivations.derive_detector_geometry); a stated one would stand in "
                "for the derivation. Drop model_source.detector_geometry."
            )
        detector: DetectorGeometry = derive_detector_geometry(frame, regions)
    elif stated is None:
        raise ValueError(
            f"this {task} run resolves no one frame its detector's geometry derives at: its "
            "frames differ in size or its dataset_source builds them. Tile it (data.tiling) or "
            "state the geometry with its reason (model_source.detector_geometry)."
        )
    else:
        detector = stated
    return TrainGeometry(
        native_size=native_size,
        object_density=derive_object_density(regions),
        detector=detector,
    )


def _uniform_native_size(train_ds: BaseDataset) -> tuple[int, int] | None:
    """Return the one ``(width, height)`` every training source shares, or ``None``.

    The answer is ``None`` when sizes differ, a source cannot be probed, or the dataset exposes
    no source list to probe.
    """
    stems = sorted(indexed_sample_keys(train_ds))
    resolve = getattr(train_ds, "image_of", None)
    if not stems or resolve is None:
        return None
    from tcip_mcp.pipelines.image_utils import image_dimensions

    channels = train_ds.expected_channels
    size: tuple[int, int] | None = None
    for stem in stems:
        try:
            dims = image_dimensions(resolve(stem), channels)
        except (OSError, ValueError):
            return None
        if size is None:
            size = (int(dims[0]), int(dims[1]))
        elif (int(dims[0]), int(dims[1])) != size:
            return None
    return size


def checkpoint_path(run_dir: Path | str, name: str) -> Path:
    """Return the path of one checkpoint of the run whose directory is ``run_dir``.

    The path is ``<run_dir>/<name>.pt``, ``name`` being ``model_best``, ``model_final``, an epoch
    checkpoint or a bespoke loop's own tag. A name that is no
    :data:`~tcip_mcp.workspace.PathSegment` refuses.
    """
    from tcip_mcp.workspace import path_segment

    return Path(run_dir) / f"{path_segment(name)}.pt"


def write_checkpoint(payload: dict, path: Path) -> Path:
    """Publish one checkpoint at ``path`` once it is whole and return the path.

    The publication is ``experiments.publish_once``'s. Refuses, before anything is written, what
    ``model_registry.checkpoint_metrics`` refuses of the payload; a name already written refuses
    with ``FileExistsError``.
    """
    from tcip_mcp.experiments import publish_once
    from tcip_mcp.model_registry import checkpoint_metrics

    checkpoint_metrics(payload)
    publish_once(path, lambda handle: torch.save(payload, handle))
    return path


def checkpoint_stamp(run: TrainRun) -> dict[str, JsonValue]:
    """Return the stamp a checkpoint of ``run`` carries beside its own state, as it is stored.

    The stamp is a ``model_registry.CheckpointStamp``: under ``CONFIG_KEY`` its spec
    (``TrainRun.spec``, its source files its own snapshot copies) as it records itself
    (``TrainConfigSchema.record``) without its data locations (``experiments.DATA_PATHS``), its
    split whole, and every other path (``experiments.CONFIG_PATHS``, a bound split's selection
    directory among them) stored against the run's project; under ``SNAPSHOT_KEY`` the digest of
    the source snapshot its run took (``SourceLayout.snapshot``); under ``GEOMETRY_KEY`` its
    ``TrainRun.geometry``.
    """
    from tcip_mcp.experiments import CONFIG_PATHS, DATA_PATHS
    from tcip_mcp.model_registry import CheckpointStamp
    from tcip_mcp.registry_paths import recorded_paths

    paths: dict = {}
    for field in DATA_PATHS:
        *parents, leaf = (step for step in field if step != "[]")
        node = paths
        for parent in parents:
            node = node.setdefault(parent, {})
        node[leaf] = True
    return CheckpointStamp.model_validate(
        {
            CONFIG_KEY: recorded_paths(
                run.spec.record(exclude={"data": paths}),
                CONFIG_PATHS,
                run.project,
            ),
            SNAPSHOT_KEY: run.layout.snapshot,
            GEOMETRY_KEY: run.geometry,
        }
    ).model_dump(mode="json", by_alias=True)


@dataclass(frozen=True)
class _ResumeState(RngState):
    """The resume contract a checkpoint carries beside its training state and epoch row.

    The training state and the row sit at the checkpoint's top level
    (:func:`capture_training_state`'s keys and ``METRICS_KEY``); each field here, the random
    streams (:class:`RngState`) among them, is one more key of the checkpoint.

    ``best`` is the run's best epoch over the stages before the current one and ``stage_best``
    the current stage's, each an :func:`_epoch_state` or ``None``; ``warmup_groups`` are the
    param groups (:data:`GROUPS_KEY`) of the capture the current stage warms up from, ``None``
    for a stage with no warmup.
    """

    scheduler_state_dict: Any
    scaler_state_dict: Any
    stage: int
    stage_epoch: int
    epoch: int
    best: dict | None
    stage_best: dict | None
    warmup_groups: list[dict] | None
    es_best: float
    es_counter: int
    global_step: int


def _epoch_state(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    *,
    selection: float,
    stage: int,
    epoch: int,
    metrics: dict,
) -> dict:
    """Return one epoch's training state with the selection, stage, epoch and metrics it had.

    The state is :func:`capture_training_state`'s; ``metrics`` are the epoch's metrics in their
    stored form (:func:`stored_numbers`).
    """
    return {
        **capture_training_state(model, optimizer),
        "selection": selection,
        "stage": stage,
        "epoch": epoch,
        METRICS_KEY: metrics,
    }


def _save_checkpoint(
    path: Path,
    *,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    scaler: torch.amp.GradScaler | None,
    loader_generator: torch.Generator | None,
    stamp: dict,
    stage_idx: int,
    stage_epoch: int,
    run: TrainRun,
    best: dict | None,
    stage_best: dict | None,
    warmup_groups: list[dict] | None,
    es_best: float,
    es_counter: int,
    global_step: int,
    metrics: dict,
) -> None:
    """Write a resumable periodic checkpoint at ``path``.

    It carries the run's ``stamp`` (:func:`checkpoint_stamp`), its current training state
    (:func:`capture_training_state`), the epoch's row ``metrics`` in its stored form
    (``METRICS_KEY``) and the resume state (:class:`_ResumeState`).
    """
    state = _ResumeState(
        scheduler_state_dict=scheduler.state_dict(),
        scaler_state_dict=scaler.state_dict() if scaler is not None else None,
        stage=stage_idx,
        stage_epoch=stage_epoch,
        epoch=run.current_epoch,
        best=best,
        stage_best=stage_best,
        warmup_groups=warmup_groups,
        es_best=es_best,
        es_counter=es_counter,
        global_step=global_step,
        **vars(capture_rng_state(loader_generator)),
    )
    write_checkpoint(
        {
            **capture_training_state(model, optimizer),
            **vars(state),
            **stamp,
            METRICS_KEY: metrics,
        },
        path,
    )


# ====================================================================
# Scheduler builder
# ====================================================================


_SCHEDULER_CLASSES: dict[
    type[BaseModel],
    tuple[type[torch.optim.lr_scheduler.LRScheduler], dict[str, str]],
] = {
    CosineSchedule: (
        torch.optim.lr_scheduler.CosineAnnealingLR,
        {"horizon_epochs": "T_max"},
    ),
    PlateauSchedule: (torch.optim.lr_scheduler.ReduceLROnPlateau, {}),
    OneCycleSchedule: (
        torch.optim.lr_scheduler.OneCycleLR,
        {"horizon_epochs": "total_steps"},
    ),
    StepSchedule: (torch.optim.lr_scheduler.StepLR, {}),
}
"""Each schedule class's torch class, and the torch keyword under which each block field torch
names otherwise goes."""


def _build_scheduler(
    optimizer: torch.optim.Optimizer,
    spec: SchedulerSpec,
    *,
    direction: StatedDirection,
) -> torch.optim.lr_scheduler.LRScheduler:
    """Build the scheduler ``spec.type`` names (``schemas.SCHEDULER_TYPES``) over ``optimizer``.

    The torch class takes every field ``spec`` states but ``type`` and ``rationale``, each by
    its own name but for the ones ``_SCHEDULER_CLASSES`` renames; a plateau one also watches the
    selection value in its ``direction`` (``schemas.selection_of``).
    """
    scheduler_class, renames = _SCHEDULER_CLASSES[type(spec)]
    settings = {
        renames.get(name, name): value
        for name, value in spec.model_dump(
            exclude={"type", "rationale"}
        ).items()
    }
    if scheduler_class is torch.optim.lr_scheduler.ReduceLROnPlateau:
        settings["mode"] = "max" if direction == "higher" else "min"
    return scheduler_class(optimizer, **settings)


# ====================================================================
# Validation
# ====================================================================


@torch.no_grad()
def validate(
    model: torch.nn.Module,
    val_loader: Iterable[Batch],
    device: torch.device,
    task: str,
    **keywords: Unpack[EvaluationKeywords],
) -> dict:
    """Return ``evaluation.evaluate`` of ``model`` over ``val_loader`` at ``keywords``.

    ``keywords`` are ``evaluate``'s own keyword arguments; every key of the result is prefixed
    :data:`VAL_METRIC_PREFIX`.
    """
    metrics = evaluate(model, val_loader, device, task, **keywords)
    return {f"{VAL_METRIC_PREFIX}{k}": v for k, v in metrics.items()}


def resolve_selection_metric(trait: TraitEntry, requested: str) -> None:
    """Admit ``requested``, the stated ``evaluation.selection_metric``, over the trait ``trait``.

    ``requested`` is the bare metric key into ``val_metrics`` that drives both ``model_best.pt``
    and early stopping; ``trait`` is the trait's confirmed entry.

    Refuses (``ValueError``), when ``trait`` is a center-match trait, a metric that trait's own
    localization criterion demotes to comparability-only
    (``schemas.CENTER_MATCH_COMPARABILITY_KEYS``).
    """
    if (
        trait.localization == "center_match"
        and requested in CENTER_MATCH_COMPARABILITY_KEYS
    ):
        raise ValueError(
            f"evaluation.selection_metric={requested!r} is a comparability-only metric for "
            f"trait {trait.name!r} (localization=center_match): it does not govern this "
            "trait's phenotype count."
        )


def resolve_trait_revision(
    spec: TrainConfigSchema, *, project: Path
) -> TraitRevisionRef | None:
    """Return the latest confirmed revision of the trait ``spec``'s ``evaluation`` block names.

    The revision is read in ``project`` (refusing as ``operationalization.latest_confirmed``
    does), ``None`` when the block names none, and returned once the validated config's
    ``selection_metric`` is admitted over that revision's entry
    (:func:`resolve_selection_metric`, whose refusals propagate).
    """
    from tcip_mcp.operationalization import latest_confirmed

    name = spec.evaluation.trait
    if not name:
        return None
    revision = latest_confirmed(name, project)
    resolve_selection_metric(revision.entry, spec.evaluation.selection_metric)
    return revision.ref


def selection_value(
    task: str, val_metrics: dict, avg_loss: float, metric: str
) -> float:
    """Return a ``task`` run's selection value, ``val_metrics[f'{VAL_METRIC_PREFIX}{metric}']``.

    ``val_metrics`` is the validation row :func:`validate` returned, empty for a run with no
    validation side, for which ``metric == "loss"`` answers with the training loss ``avg_loss``.
    A present value of ``None`` (an undefined score, or a diverged metric
    ``evaluation.stored_number`` normalized to ``null``) comes back as ``nan``.

    Refuses (``ValueError``) a ``metric`` the row does not carry, naming the row's keys.
    """
    key = f"{VAL_METRIC_PREFIX}{metric}"
    if key in val_metrics:
        value = val_metrics[key]
        return value if value is not None else float("nan")
    if metric == "loss" and not val_metrics:
        return avg_loss
    raise ValueError(
        f"evaluation.selection_metric={metric!r} (key {key!r}) is not in task {task!r}'s "
        f"validation row {sorted(val_metrics)}: "
        + (
            "a run with no validation side selects on 'loss' (the training loss) alone; "
            "configure a validation split, or select 'loss'."
            if not val_metrics
            else "'objective' is reported for a detector task "
            f"({', '.join(sorted(DETECTOR_TASKS))}) stating evaluation.score_weights "
            "(schemas.ScoreWeights); select a metric the row carries."
            if metric == "objective"
            else "select a metric the row carries."
        )
    )


def _improves(
    candidate: float,
    incumbent: float,
    *,
    direction: StatedDirection,
    min_delta: float = 0.0,
) -> bool:
    """Return whether ``candidate`` beats ``incumbent`` by more than ``min_delta``.

    Both are selection values, compared in the ``direction`` the run's selection metric improves
    in.
    """
    if direction == "higher":
        return candidate > incumbent + min_delta
    return candidate < incumbent - min_delta


def trainable_parameters(model: torch.nn.Module) -> int:
    """Return how many parameter elements of ``model`` train (``requires_grad``)."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def trained_parameters(model: torch.nn.Module, subject: str) -> int:
    """Return :func:`trainable_parameters` of ``model``, the model ``subject`` names.

    Refuses (``ValueError``) a model none of whose parameters trains, naming ``subject``.
    """
    trainable = trainable_parameters(model)
    if not trainable:
        raise ValueError(
            f"{subject} trains no parameter: every parameter of this "
            f"{type(model).__name__} is frozen."
        )
    return trainable


def stage_accumulation(spec: TrainConfigSchema, stage: StageSpec) -> int:
    """Return the batches ``stage`` accumulates per optimizer step.

    That is the stage's own ``gradient_accumulation_steps``, else the config's.
    """
    if stage.gradient_accumulation_steps is None:
        return spec.gradient_accumulation_steps
    return stage.gradient_accumulation_steps


def stage_rates(
    spec: TrainConfigSchema,
    regime: DefaultTrainerRegime,
    stage: StageSpec,
    physical_batch: int,
) -> tuple[float, float]:
    """Return the backbone and head rates the default trainer trains ``stage`` of ``regime`` at.

    They are the regime's ``optimizer`` rates, scaled under the config's ``lr_scaling`` by
    ``compute_lr_scale`` of the stage's target effective batch (``physical_batch`` times
    :func:`stage_accumulation`) over the first stage's and capped at its ``max_lr`` when stated.
    """
    backbone_lr = regime.optimizer.backbone_lr
    head_lr = regime.optimizer.head_lr
    if spec.lr_scaling is None:
        return backbone_lr, head_lr
    mult = compute_lr_scale(
        physical_batch * stage_accumulation(spec, stage),
        physical_batch * stage_accumulation(spec, regime.stages[0]),
        spec.lr_scaling.scale_power,
    )
    backbone_lr, head_lr = backbone_lr * mult, head_lr * mult
    if (cap := spec.lr_scaling.max_lr) is not None:
        backbone_lr, head_lr = min(backbone_lr, cap), min(head_lr, cap)
    return backbone_lr, head_lr


def batch_loss(
    model: torch.nn.Module,
    batch: Batch,
    task: str,
    device: torch.device,
    *,
    use_amp: bool,
) -> torch.Tensor:
    """Return ``model``'s training loss on ``batch`` of a ``task`` run, on ``device``.

    The batch's images and targets are moved to ``device`` (a detector's targets as
    ``instance_targets``) and the forward runs under autocast when ``use_amp``; a loss dict is
    summed.
    """
    images: Any
    targets: Any
    images, targets = batch
    if task in DETECTOR_TASKS:
        images = [img.to(device) for img in images]
        targets = instance_targets(
            [
                {
                    k: v.to(device) if isinstance(v, torch.Tensor) else v
                    for k, v in t.items()
                }
                for t in targets
            ]
        )
    else:
        images = images.to(device)
        targets = {
            k: v.to(device) if isinstance(v, torch.Tensor) else v
            for k, v in targets.items()
        }
    with torch.amp.autocast(device.type, enabled=use_amp):
        loss_dict = model(images, targets)
        return cast(
            torch.Tensor,
            sum(loss_dict.values())
            if isinstance(loss_dict, dict)
            else loss_dict,
        )


def apply_stage_freeze(
    model: torch.nn.Module,
    freeze_to: int,
    *,
    prev_trainable: int | None = None,
) -> int:
    """Apply a stage's progressive-unfreeze policy and return the resulting trainable-param count.

    ``freeze_to``: ``0`` trains everything, releasing each ``BackboneWrapper`` in the model from
    its freeze (``freeze_to(0)``) and calling no ``freeze_backbone``; ``<0`` freezes every stage
    the model's ``backbone`` declares (``num_stages``); ``>0`` freezes to that depth, each
    through the model's own ``freeze_backbone``. Refuses (``ValueError``) a nonzero
    ``freeze_to`` over a model exposing no ``freeze_backbone``, and a negative one over a
    backbone declaring no ``num_stages``. With ``prev_trainable`` given, an unfreeze that shrinks
    the trainable set raises (``RuntimeError``).
    """
    freeze_backbone = getattr(model, "freeze_backbone", None)
    if not freeze_to:
        for module in model.modules():
            if isinstance(module, BackboneWrapper):
                module.freeze_to(0)
        for p in model.parameters():
            p.requires_grad = True
    elif freeze_backbone is None:
        raise ValueError(
            f"stage freeze_to={freeze_to} freezes through the model's freeze_backbone, which "
            f"this {type(model).__name__} does not expose; state freeze_to 0, or build a model "
            "exposing freeze_backbone(stage)."
        )
    elif freeze_to < 0:
        num_stages = getattr(
            getattr(model, "backbone", None), "num_stages", None
        )
        if num_stages is None:
            raise ValueError(
                f"stage freeze_to={freeze_to} freezes every stage of the model's backbone, and "
                f"this {type(model).__name__}'s backbone declares no num_stages; state the "
                "stage count to freeze to."
            )
        freeze_backbone(num_stages)
    else:
        freeze_backbone(freeze_to)

    trainable = trainable_parameters(model)
    if prev_trainable is not None and trainable < prev_trainable:
        raise RuntimeError(
            f"Non-decreasing unfreeze violated: {trainable} < {prev_trainable} trainable params"
        )
    return trainable


def _validate_input_channels(expected: int, loader: DataLoader) -> None:
    """Refuse a first batch whose channel count is not ``expected``.

    ``expected`` is the band count the model was built at (``data.num_channels``). An empty
    loader, or a first image with fewer than three dimensions, is not checked.
    """
    batch = next(iter(loader), None)
    if batch is None:
        return
    imgs = batch[0]
    sample = imgs[0] if isinstance(imgs, (list, tuple)) else imgs
    if not hasattr(sample, "dim") or sample.dim() < 3:
        return
    channels = int(sample.shape[-3])
    if channels != expected:
        raise ValueError(
            f"Input images have {channels} channels but this run's model is built at "
            f"data.num_channels={expected}. State data.num_channels={channels}, or hand it data "
            f"at {expected} bands."
        )


# ====================================================================
# Main train loop
# ====================================================================


type EpochCallback = Callable[[int, dict], None]


def train(
    run: TrainRun,
    train_loader: DataLoader,
    val_loader: DataLoader | None = None,
    *,
    epoch_callback: EpochCallback | None = None,
    batch_callback: Callable[[int, int, dict], None] | None = None,
    resume_from: str = "",
) -> TrainRun:
    """Execute a task-agnostic training run.

    The model is built from the validated config's ``model_source``
    (``model_build.build_from_model_source``), for the task that model source names.
    ``epoch_callback(epoch:int, epoch_metrics:dict)`` receives each epoch's row and may raise to
    abort the run (e.g. ``optuna.TrialPruned``). ``batch_callback(step:int, epoch:int,
    metrics:dict)`` receives each per-batch row.

    Every key below is read from ``run.spec``, the batch size, confidence and regime from what
    the run reads (``TrainRun.reads``; for a config naming its own loop, the regime its
    ``default_trainer_regime`` states, refusing naming whatever is unstated), and its checkpoints
    carry that spec and the run's source snapshot (:func:`checkpoint_stamp`):

    - ``device`` (str or ``None``), placed by ``model_build.placement``.
    - ``seed`` (int) and ``deterministic`` (bool), RNG seeding before model build.
    - ``mixed_precision`` (bool), AMP, only when ``device`` is cuda.
    - ``stages`` (list of ``{freeze_to, gradient_accumulation_steps}``), at least one.
    - ``optimizer`` (``schemas.OptimizerSpec``), the one source of learning rate, stated for the
      first stage's target effective batch.
    - ``scheduler`` (``schemas.SchedulerSpec``; ``type`` one of ``schemas.SCHEDULER_TYPES``): a
      stage under a ``schemas.HorizonSchedule`` ends once the scheduler has stepped its
      ``horizon_epochs`` times.
    - ``lr_scaling`` (``{scale_power, max_lr}``, absent for none): each stage's learning rates
      scaled by ``(its target effective batch / the first stage's) ** scale_power``, capped at the
      optional ``max_lr``. The target is nominal (the loader's batch size times the stage's
      accumulation), not an epoch's shorter remainder window.
    - ``stage_warmup_epochs`` (int, default 0).
    - ``gradient_accumulation_steps`` (int, default 1), and a per-stage override. The physical
      batch is the config's ``batch_size``. An epoch's last window
      may hold fewer batches than the accumulation, and its loss is averaged over the batches it
      holds.
    - ``checkpoint_every_n_epochs`` (int), periodic resumable checkpoints.
    - ``log_every_n_batches`` (int): every that many training batches of the run, the batch's
      loss reaches ``batch_callback`` once; unstated, :data:`BATCH_ROWS_PER_EPOCH` times an
      epoch at the evenly spaced batch ends :func:`batch_row_ends` derives from the loader's
      length, or after every batch of a shorter epoch.
    - ``early_stopping`` (``schemas.EarlyStoppingSpec``): a stage whose selection value has not
      improved by ``min_delta`` for ``patience`` epochs ends, and the next stage starts; the run
      ends completed with its last stage or with the first stage whose best does not improve by
      ``min_delta`` on its predecessor's, the stages after it never run.
    - ``evaluation`` (``schemas.EvaluationSpec``), passed through to
      ``validate``/``evaluate``.

    Best-model selection and early stopping read the config's ``evaluation.selection_metric`` and
    its direction (:func:`selection_of`). Each stage after the first starts from its
    predecessor's best epoch whole (:func:`_epoch_state`: weights, buffers and optimizer state
    taken at one moment), with
    a freshly built optimizer at its own learning rates. A stage that ends with no selectable
    epoch fails the run, naming the stage. The run's best epoch is held until the run ends and
    written once as ``model_best.pt`` beside ``model_final.pt``, the weights the run ended at,
    carrying the metrics of the epoch row those weights were taken at (an epoch's end, the best
    epoch a stage started from, or a resumed checkpoint's), and none once a batch ran past that
    row; a diverged run writes neither. ``run.best_metric`` is the held best epoch's selection
    value.
    """
    run.status = "running"
    run.start_time = time.time()
    selection_metric, direction = selection_of(
        run.spec.evaluation.selection_metric
    )
    # The losing-side sentinel for this run's own direction: any real value beats it.
    losing_side = float("-inf") if direction == "higher" else float("inf")
    best: dict | None = None  # the run's best epoch (_epoch_state)

    try:
        # Failable setup lives inside the try so an invalid/unwritable output_dir
        # marks the run "failed" instead of stranding it at "running" forever.
        spec = run.spec
        reads = run.reads
        # A config naming its own loop reaches here only when that loop asks for this trainer.
        regime = (
            reads.regime
            if reads.regime is not None
            else spec.default_trainer_regime()
        )
        stages, optimizer_spec, scheduler_spec, ckpt_every, stop_rule = regime
        horizon = (
            scheduler_spec.horizon_epochs
            if isinstance(scheduler_spec, HorizonSchedule)
            else None
        )
        out_dir = Path(run.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        stamp = checkpoint_stamp(run)

        device = placement(spec.device)

        # Seed before model build so pretrained=False init + shuffle are reproducible.
        set_seed(spec.seed, deterministic=spec.deterministic)

        task = spec.model_source.task
        evaluated = run.evaluation_arguments
        dims = evaluated["dims"]
        model = build_from_model_source(
            spec.model_source, run.layout, dims, run.geometry
        )
        model.to(device)
        _validate_input_channels(dims["in_chans"], train_loader)

        use_amp = spec.mixed_precision and device.type == "cuda"
        scaler = torch.amp.GradScaler(device.type) if use_amp else None

        stage_warmup_epochs = spec.stage_warmup_epochs
        physical_batch = reads.batch_size
        prev_trainable = None  # trainable param count of the previous stage
        trait = evaluated["trait"]
        loader_generator = train_loader.generator

        global_step = 0
        handoff: dict | None = (
            None  # the previous stage's best epoch, the next stage's start
        )
        diverged = canceled = False
        # The stored epoch row describing the weights the model holds, None when none does.
        final_row: dict | None = None
        # Consecutive full training passes with zero finite batch losses; reset at every stage
        # boundary and by any epoch with even one finite loss, uniform across loader shapes.
        diverged_epochs = 0

        # Resume from a periodic checkpoint (training state + scheduler + scaler + randomness).
        resume_stage = -1
        ckpt: _ResumeState | None = None
        current: dict | None = None
        if resume_from:
            # On CPU: the RNG byte tensors must stay there, and load_state_dict moves the rest.
            loaded = torch.load(
                resume_from, map_location="cpu", weights_only=False
            )
            restored = (*TRAINING_STATE_KEYS, METRICS_KEY)
            names = [*restored, *(f.name for f in fields(_ResumeState))]
            missing = [name for name in names if name not in loaded]
            if missing:
                raise ValueError(
                    f"Cannot resume from {resume_from}: checkpoint is missing {missing}. Resume "
                    "from a periodic checkpoint_epoch_*.pt, or start a fresh run."
                )
            # The contract's one read: every restore below reads these, never loaded.
            current = {name: loaded[name] for name in restored}
            ckpt = _ResumeState(
                **{f.name: loaded[f.name] for f in fields(_ResumeState)}
            )
            del loaded
            resume_stage = ckpt.stage
            run.current_epoch = ckpt.epoch
            best = ckpt.best
            global_step = ckpt.global_step
            # After the fresh set_seed() above, which also configures cudnn, so the resumed
            # streams overwrite the freshly-seeded ones.
            restore_rng_state(ckpt, loader_generator)
            logger.info(
                "Resuming from %s at stage %d, stage_epoch %d (global epoch %d)",
                resume_from,
                resume_stage,
                ckpt.stage_epoch,
                run.current_epoch,
            )

        for stage_idx, stage in enumerate(stages):
            if diverged:
                break
            # Skip stages already completed before the resume checkpoint.
            if stage_idx < resume_stage:
                continue
            run.current_stage = stage_idx
            diverged_epochs = 0

            # Progressive unfreezing (+ monotonic guard), the shared craft primitive a custom
            # train(ctx) reuses via ctx.apply_stage_freeze.
            trainable = apply_stage_freeze(
                model, stage.freeze_to, prev_trainable=prev_trainable
            )
            prev_trainable = trainable

            stage_accum = stage_accumulation(spec, stage)
            target_eff_batch = physical_batch * stage_accum
            stage_backbone_lr, stage_head_lr = stage_rates(
                spec, regime, stage, physical_batch
            )
            optimizer = build_optimizer(
                optimizer_spec,
                model,
                backbone_lr=stage_backbone_lr,
                head_lr=stage_head_lr,
            )

            target_lrs = [g["lr"] for g in optimizer.param_groups]
            stage_best: dict | None = None
            warmup_groups: list[dict] | None = None
            es_best, es_counter = losing_side, 0
            if ckpt is not None and stage_idx == resume_stage:
                stage_best, warmup_groups = ckpt.stage_best, ckpt.warmup_groups
                es_best, es_counter = ckpt.es_best, ckpt.es_counter
            elif handoff is not None:
                restore_training_state(
                    model, optimizer, handoff, group_settings=False
                )
                final_row = handoff[METRICS_KEY]
                if stage_warmup_epochs:
                    warmup_groups = handoff[GROUPS_KEY]
                logger.info(
                    "Stage %d starts from stage %d's best epoch %d",
                    stage_idx,
                    handoff["stage"],
                    handoff["epoch"],
                )
            warmup_starts = (
                []
                if warmup_groups is None
                else _warmup_starts(
                    model, optimizer, warmup_groups, target_lrs
                )
            )

            # Inter-stage LR warmup from the handed-off learning rates (default off).
            warmup_n = stage_warmup_epochs if warmup_starts else 0
            scheduler = _build_scheduler(
                optimizer, scheduler_spec, direction=direction
            )

            start_epoch = 0
            if (
                ckpt is not None
                and current is not None
                and stage_idx == resume_stage
            ):
                start_epoch = ckpt.stage_epoch
                scheduler.load_state_dict(ckpt.scheduler_state_dict)
                # After the scheduler's construction, which writes its own settings into every
                # group: the captured groups carry the scheduled values the run had reached.
                restore_training_state(
                    model, optimizer, current, group_settings=True
                )
                final_row = current[METRICS_KEY]
                if scaler is not None:
                    scaler.load_state_dict(ckpt.scaler_state_dict)
                # Restored: past the best epochs it holds, the run keeps no reference to the
                # checkpoint.
                ckpt = current = None

            for epoch in itertools.count(start_epoch):
                canceled = run.should_cancel()
                if canceled or (
                    horizon is not None and epoch - warmup_n >= horizon
                ):
                    break
                if es_counter >= stop_rule.patience:
                    logger.info(
                        "Stage %d plateaued at epoch %d",
                        stage_idx,
                        run.current_epoch,
                    )
                    break
                run.current_epoch += 1
                model.train()
                epoch_loss = 0.0
                n_batches = 0
                optimizer_steps = 0
                epoch_had_finite_loss = False
                optimizer.zero_grad()

                # Per-group linear LR warmup at the stage boundary.
                in_warmup = epoch < warmup_n
                if in_warmup:
                    alpha = (epoch + 1) / warmup_n
                    for group, start, target in zip(
                        optimizer.param_groups, warmup_starts, target_lrs
                    ):
                        group["lr"] = start + alpha * (target - start)

                n_loader = len(train_loader)
                # Batches past this index fall in the epoch's last, shorter window.
                full_windows_end = n_loader - n_loader % stage_accum
                row_ends = batch_row_ends(n_loader)
                for batch_idx, batch in enumerate(train_loader):
                    canceled = run.should_cancel()
                    if canceled:
                        break
                    final_row = None
                    window = (
                        stage_accum
                        if batch_idx < full_windows_end
                        else n_loader - full_windows_end
                    )
                    loss = batch_loss(
                        model, batch, task, device, use_amp=use_amp
                    )
                    scaled = loss / window
                    (
                        scaled if scaler is None else scaler.scale(scaled)
                    ).backward()
                    if (batch_idx + 1) % stage_accum == 0 or (
                        batch_idx + 1
                    ) == n_loader:
                        if scaler is None:
                            optimizer.step()
                        else:
                            scaler.step(optimizer)
                            scaler.update()
                        optimizer.zero_grad()
                        optimizer_steps += 1

                    loss_value = loss.item()
                    epoch_loss += loss_value
                    n_batches += 1
                    global_step += 1

                    row_due = (
                        global_step % spec.log_every_n_batches == 0
                        if spec.log_every_n_batches
                        else batch_idx + 1 in row_ends
                    )
                    if batch_callback is not None and row_due:
                        batch_callback(
                            global_step,
                            run.current_epoch,
                            {BATCH_LOSS_KEY: loss_value},
                        )

                    if math.isfinite(loss_value):
                        epoch_had_finite_loss = True

                diverged_epochs = (
                    diverged_epochs + 1
                    if n_batches and not epoch_had_finite_loss
                    else 0
                )
                if diverged_epochs >= stop_rule.nonfinite_passes:
                    run.status = "failed"
                    run.status_error = (
                        f"Training loss was non-finite for {diverged_epochs} consecutive full "
                        "training passes (no batch in any of them produced a finite loss), "
                        "early_stopping.nonfinite_passes; the run stopped as diverged."
                    )
                    diverged = True
                if diverged or canceled:
                    break  # skip this epoch's epoch-end block; stop before validation/checkpoints

                avg_loss = epoch_loss / max(n_batches, 1)
                current_lr = head_group(optimizer)["lr"]

                val_metrics = {}
                if val_loader is not None:
                    val_metrics = validate(
                        model, val_loader, device, task, **evaluated
                    )
                sel = selection_value(
                    task, val_metrics, avg_loss, selection_metric
                )

                # Suppress the scheduler during warmup epochs.
                if not in_warmup:
                    if isinstance(
                        scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau
                    ):
                        scheduler.step(sel)
                    else:
                        scheduler.step()

                epoch_metrics = {
                    "stage": stage_idx,
                    "train_loss": round(avg_loss, 6),
                    "lr": current_lr,
                    "target_eff_batch": target_eff_batch,
                    "optimizer_steps": optimizer_steps,
                    "trainable_params": trainable,
                    "selection": round(sel, 6),
                    "selection_metric": selection_metric,
                    "selection_trait": trait.name
                    if trait is not None
                    else None,
                    **val_metrics,
                }
                run.metrics_history.append(epoch_metrics)
                final_row = stored_numbers(epoch_metrics)

                if epoch_callback is not None:
                    epoch_callback(run.current_epoch, epoch_metrics)

                extra_val_metrics = " ".join(
                    f"{k}={v:.4f}"
                    for k, v in val_metrics.items()
                    if k != VAL_LOSS_KEY and scalar_number(v)
                )
                # A task whose evaluation reports no loss at all carries val_loss=None, which a
                # float format raises on: say what it is rather than print a 0 nobody measured.
                val_loss = val_metrics.get(VAL_LOSS_KEY)
                logger.info(
                    "Epoch %d stage %d loss=%.4f val_loss=%s lr=%.2e%s",
                    run.current_epoch,
                    stage_idx,
                    avg_loss,
                    f"{val_loss:.4f}" if scalar_number(val_loss) else val_loss,
                    current_lr,
                    f" {extra_val_metrics}" if extra_val_metrics else "",
                )

                # The run's best epoch is always also its stage's best, so one capture serves both.
                stage_incumbent = (
                    stage_best["selection"] if stage_best else losing_side
                )
                if _improves(sel, stage_incumbent, direction=direction):
                    stage_best = _epoch_state(
                        model,
                        optimizer,
                        selection=sel,
                        stage=stage_idx,
                        epoch=run.current_epoch,
                        metrics=final_row,
                    )

                # The stage's plateau, on the same selection objective.
                if _improves(
                    sel,
                    es_best,
                    direction=direction,
                    min_delta=stop_rule.min_delta,
                ):
                    es_best, es_counter = sel, 0
                else:
                    es_counter += 1

                if ckpt_every > 0 and run.current_epoch % ckpt_every == 0:
                    _save_checkpoint(
                        checkpoint_path(
                            out_dir, f"checkpoint_epoch_{run.current_epoch}"
                        ),
                        model=model,
                        optimizer=optimizer,
                        scheduler=scheduler,
                        scaler=scaler,
                        loader_generator=loader_generator,
                        stamp=stamp,
                        stage_idx=stage_idx,
                        stage_epoch=epoch + 1,
                        run=run,
                        best=best,
                        stage_best=stage_best,
                        warmup_groups=warmup_groups,
                        es_best=es_best,
                        es_counter=es_counter,
                        global_step=global_step,
                        metrics=final_row,
                    )

            if diverged or (stage_best is None and canceled):
                break  # stop before starting the next stage
            if stage_best is None:
                raise RuntimeError(
                    f"stage {stage_idx} produced no selectable epoch: its {selection_metric!r} "
                    "never took a value that ranks, so there is no state to start the next stage "
                    "from or to deliver."
                )
            # The run's best before this stage is the best of the stage before it.
            previous, selection = best, stage_best["selection"]
            if previous is None or _improves(
                selection,
                previous["selection"],
                direction=direction,
            ):
                best = stage_best
            if canceled:
                break
            if previous is not None and not _improves(
                selection,
                previous["selection"],
                direction=direction,
                min_delta=stop_rule.min_delta,
            ):
                logger.info(
                    "Stage %d did not improve on stage %d; the run ends",
                    stage_idx,
                    previous["stage"],
                )
                break
            handoff = stage_best

        # Saved on a normal completion or a cancellation; skipped for a diverged run (its
        # status_error is the record) and for a raised exception (caught below).
        if not diverged:
            if best is not None:
                run.saved["model_best"] = write_checkpoint(
                    {
                        **{
                            key: best[key]
                            for key in (
                                STATE_DICT_KEY,
                                METRICS_KEY,
                                "stage",
                                "epoch",
                            )
                        },
                        **stamp,
                    },
                    checkpoint_path(out_dir, "model_best"),
                )
            final: dict[str, Any] = {
                STATE_DICT_KEY: model.state_dict(),
                **stamp,
            }
            if final_row is not None:
                final[METRICS_KEY] = final_row
            run.saved["model_final"] = write_checkpoint(
                final, checkpoint_path(out_dir, "model_final")
            )

        if diverged:
            logger.info(
                "Training run %s stopped: %s", run.id, run.status_error
            )
        elif canceled:
            run.status = "canceled"
            logger.info(
                "Training run %s canceled at epoch %d",
                run.id,
                run.current_epoch,
            )
        else:
            run.status = "completed"

    except Exception as e:
        # Let HPO pruning signals propagate to Optuna (duck-typed to avoid the dep).
        if type(e).__name__ == "TrialPruned":
            raise
        run.status = "failed"
        run.status_error = str(e)
        logger.exception("Training failed: %s", e)

    finally:
        run.end_time = time.time()
        run.best_metric = (
            best["selection"] if best is not None else losing_side
        )

    return run
