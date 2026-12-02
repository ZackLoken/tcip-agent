"""``BackboneWrapper``: a uniform interface around a feature extractor.

Wrap a module that already emits a list, tuple, or dict of feature maps: timm's
``features_only=True``, torchvision's ``create_feature_extractor`` / ``IntermediateLayerGetter``,
or a staged module you wrote. The wrapper renames those to ``{"s0": ..., "sN": ...}``, carries a
declared ``out_channels``, and adds per-stage ``freeze_to`` for progressive unfreezing.

Emit finest first: stages are renamed in the order the module returns them (a dict's insertion
order), and ``s0`` must be the highest-resolution stage. Pass ``feature_keys=[...]`` to name the
stages yourself instead.

It does not turn a classifier into a feature extractor: wrapping a plain
``torchvision.models.resnet50`` yields ``{"s0": (1, 1000)}`` (the logit vector, one entry) because
that is what the module returns. Extract features first, then wrap.

Constructing the backbone, ``out_indices`` included, is the caller's choice::

    import timm
    from tcip_mcp.pipelines.components.backbones import BackboneWrapper

    m = timm.create_model(
        pretrained_weights.name,  # e.g. "resnet50.a1_in1k"
        pretrained=True,
        features_only=True,
        out_indices=(1, 2, 3, 4),
        in_chans=5,
    )
    backbone = BackboneWrapper(m, m.feature_info.channels())
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any, cast

import torch
import torch.nn as nn
from torch.nn.modules.batchnorm import _NormBase

if TYPE_CHECKING:
    from torch.utils.hooks import RemovableHandle

logger = logging.getLogger(__name__)


class BackboneWrapper(nn.Module):
    """Uniform interface around a feature extractor.

    Attributes:
        out_channels: List of channel counts per feature level
            (e.g. [256, 512, 1024, 2048] for ResNet-50).
        num_stages: Number of feature levels.

    """

    def __init__(
        self,
        model: nn.Module,
        out_channels: list[int],
        *,
        feature_keys: list[str] | None = None,
    ) -> None:
        """Wrap ``model``, whose levels carry ``out_channels``, named ``feature_keys`` if given."""
        super().__init__()
        self.model = model
        self.out_channels = out_channels
        self.num_stages = len(out_channels)
        self._feature_keys = feature_keys
        self._held: list[nn.Module] = []
        self._restorers: list[RemovableHandle] = []

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        """Extract multi-scale features.

        Returns:
            Dict mapping ``"s0"`` … ``"sN"`` to feature tensors, where
            ``s0`` is the earliest (highest-resolution) stage.

        """
        out = self.model(x)
        if isinstance(out, dict):
            # Renamed, not passed through: the necks reconstruct pyramid order from these keys
            # (``sorted(features.keys())``), so a module emitting its own names (torchvision's
            # ``feat1``/``feat4``, or a staged module's ``low``/``mid``/``high``) would be
            # consumed out of order, silently, whenever the stage widths are uniform.
            feats = list(out.values())
        elif isinstance(out, (list, tuple)):
            feats = list(out)
        else:
            feats = [out]
        keys = self._feature_keys or [f"s{i}" for i in range(len(feats))]
        if len(keys) != len(feats):
            raise ValueError(
                f"feature_keys has {len(keys)} names but the backbone emitted {len(feats)} "
                f"feature maps"
            )
        return dict(zip(keys, feats))

    def freeze_to(self, stage: int) -> None:
        """Freeze the stem and the first *stage* returned stages, their weights and statistics.

        ``stage=0`` freezes nothing; ``stage >= self.num_stages`` freezes the entire backbone.
        A backbone that names the stages it returns (timm's ``feature_info``, or the
        ``return_layers`` of torchvision's ``IntermediateLayerGetter``) freezes every module that
        runs before the ``stage``-th returned stage and that stage itself, the stem and any layer
        between two returned stages among them, with the parameters a containing module owns
        directly (a token or a position embedding). A returned stage is located by its module
        name, as the backbone spells it or beneath the module wrapping it, and a name no module
        carries raises ``ValueError``. Any other backbone freezes ``stage / num_stages`` of its
        children, or of a sole ``ModuleList``'s entries.

        Nothing stored in a frozen layer changes. Its parameters stop taking gradients; each
        frozen normalization layer that tracks running statistics (batch norm, instance norm and
        their subclasses) is held in evaluation mode, itself alone, through this call and every
        later ``train()``, so it normalizes with the statistics it holds; every other frozen
        module that directly owns a buffer keeps the mode ``train()`` gives it and has each of
        its buffers put back to its value at this call after every forward. Dropout and drop-path
        keep the mode ``train()`` gives them. The layers a previous call froze are released, and
        a layer's buffers move again from the call that releases it.
        """
        for handle in self._restorers:
            handle.remove()
        self._restorers = []
        if stage <= 0:
            frozen: list[nn.Module] = []
        elif stage >= self.num_stages:
            frozen = list(self.model.modules())
        elif hasattr(self.model, "feature_info") or hasattr(
            self.model, "return_layers"
        ):
            frozen = _modules_through_returned_stage(self.model, stage)
        else:
            frozen = _sequential_fraction_modules(
                self.model, stage, self.num_stages
            )
        for p in self.model.parameters():
            p.requires_grad = True
        for module in frozen:
            for p in module.parameters(recurse=False):
                p.requires_grad = False
        self._held = [
            module
            for module in frozen
            if isinstance(module, _NormBase) and module.track_running_stats
        ]
        self._restorers = [
            module.register_forward_hook(_BufferRestorer(module))
            for module in frozen
            if module not in self._held
            and next(module.buffers(recurse=False), None) is not None
        ]
        self.train(self.training)

    def train(self, mode: bool = True) -> BackboneWrapper:
        """Set the training mode as ``nn.Module.train`` does, the held layers kept in eval.

        Each held layer alone is set to evaluation mode; the modules beneath it keep ``mode``.
        Returns this wrapper.
        """
        super().train(mode)
        for module in self._held:
            module.training = False
        return self


class _BufferRestorer:
    """A forward hook putting a module's buffers back to the values they held when it was built.

    ``module``'s own buffers are copied at construction; after each forward, one that differs
    from its copy (in value or shape) is replaced by a fresh copy of it, and one that does not is
    left alone.
    """

    def __init__(self, module: nn.Module) -> None:
        self._held = {
            name: buffer.detach().clone()
            for name, buffer in module.named_buffers(recurse=False)
        }

    def __call__(
        self, module: nn.Module, args: tuple[object, ...], output: object
    ) -> None:
        for name, held in self._held.items():
            current = getattr(module, name)
            held = (
                held
                if current is None
                else held.to(device=current.device, dtype=current.dtype)
            )
            if (
                current is None
                or current.shape != held.shape
                or not torch.equal(current, held)
            ):
                setattr(module, name, held.clone())


def _returned_stage_names(model: nn.Module) -> list[str]:
    """Return the module names ``model`` says it returns the outputs of."""
    # feature_info and return_layers are runtime attributes nn.Module's stub cannot see.
    info = getattr(model, "feature_info", None)
    if info is not None:
        return list(cast(Any, info).module_name())
    return list(cast(Any, model).return_layers)


def _position_of(name: str, position: dict[str, int], wrapper: str) -> int:
    """Return the position in ``position`` of the module a stage's ``name`` refers to.

    A module is found by the name, then by the name with its dots written as underscores (timm's
    flattened containers), each as it stands and then beneath ``wrapper``, the sole child a model
    wraps its own in (``""`` when it wraps none). A name no module carries raises ``ValueError``.
    """
    spellings = (name, name.replace(".", "_"))
    for candidate in (
        *spellings,
        *(f"{wrapper}.{s}" for s in spellings if wrapper),
    ):
        if candidate in position:
            return position[candidate]
    raise ValueError(
        f"no module of the backbone is named {name!r}, a stage it returns"
    )


def _modules_through_returned_stage(
    model: nn.Module, stage: int
) -> list[nn.Module]:
    """Return every module of ``model`` registered up to the end of its ``stage``-th returned stage.

    Modules are taken in registration order, which is the order they run in, from the model's
    own first module through the last module of the stage; the stages are ordered by that
    position. The modules containing the stage are among them.
    """
    modules = list(model.named_modules())
    position = {name: i for i, (name, _) in enumerate(modules)}
    children = [name for name, _ in model.named_children()]
    wrapper = children[0] if len(children) == 1 else ""
    at = sorted(
        _position_of(n, position, wrapper)
        for n in _returned_stage_names(model)
    )
    target = modules[at[stage - 1]][0]
    end = max(
        i
        for i, (name, _) in enumerate(modules)
        if name == target or name.startswith(f"{target}.")
    )
    return [m for _, m in modules[: end + 1]]


def _sequential_fraction_modules(
    model: nn.Module,
    freeze_to: int,
    total: int,
) -> list[nn.Module]:
    """Return the modules under the first *freeze_to/total* of the model's named children.

    A model whose sole child is a ``ModuleList`` is read one level down, at the list's entries.
    """
    children = list(model.named_children())
    if len(children) == 1 and isinstance(children[0][1], nn.ModuleList):
        children = list(children[0][1].named_children())
    if not children:
        children = list(model.named_modules())
    n_freeze = len(children) * freeze_to // total
    return [sub for _, child in children[:n_freeze] for sub in child.modules()]
