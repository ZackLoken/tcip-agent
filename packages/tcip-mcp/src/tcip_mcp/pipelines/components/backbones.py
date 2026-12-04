"""``BackboneWrapper``: a uniform interface around a feature extractor.

Wrap a module that already emits a list, tuple, or dict of feature maps: timm's
``features_only=True``, torchvision's ``create_feature_extractor`` / ``IntermediateLayerGetter``,
or a staged module you wrote. The wrapper renames those to ``{"s0": ..., "sN": ...}``, carries a
declared ``out_channels``, and adds ``freeze_to``, which freezes a leading part of the model by
depth for progressive unfreezing and holds what it froze.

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
from typing import TYPE_CHECKING, Any, Self, cast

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
        self._hooks: list[RemovableHandle] = []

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
        """Freeze a leading part of the wrapped model by depth, and hold what its layers store.

        ``stage <= 0`` freezes nothing; ``stage >= self.num_stages`` freezes the entire model.
        Between them, a model carrying timm's ``feature_info`` freezes each parameter whose name
        starts with the module name of one of the first ``stage`` entries of ``feature_info``, an
        index over every feature the model records and not only the stages it returns, so a depth
        can freeze other layers than that many returned stages; its frozen layers are the modules
        whose own name starts with one of those names. Any other model freezes the first
        ``stage * n // num_stages`` of its ``n`` named children, or of a sole ``ModuleList``'s
        entries, each with every module beneath it.

        Nothing stored in a frozen layer changes. Its parameters stop taking gradients. Each frozen
        normalization layer tracking running statistics (batch norm, instance norm and their
        subclasses) is held in evaluation mode, itself alone, through this call and every later
        ``train()``, so it normalizes with the statistics it holds. Every other frozen module that
        directly owns a buffer keeps the mode ``train()`` gives it, so its forward computes as in
        training, and has each of those buffers put back after every forward to its value before
        that forward. Dropout and drop-path keep the mode ``train()`` gives them. Each call first
        releases what the previous one held.
        """
        for handle in self._hooks:
            handle.remove()
        if stage <= 0:
            for p in self.model.parameters():
                p.requires_grad = True
            frozen: list[nn.Module] = []
        elif stage >= self.num_stages:
            for p in self.model.parameters():
                p.requires_grad = False
            frozen = list(self.model.modules())
        elif hasattr(self.model, "feature_info"):
            frozen = _freeze_timm_stages(self.model, stage)
        else:
            frozen = _freeze_sequential_fraction(
                self.model, stage, self.num_stages
            )
        self._held = [m for m in frozen if _tracks_statistics(m)]
        self._hooks = []
        for module in frozen:
            if (
                _tracks_statistics(module)
                or next(module.buffers(recurse=False), None) is None
            ):
                continue
            hold = _BufferHold()
            self._hooks += [
                module.register_forward_pre_hook(hold.take),
                module.register_forward_hook(hold.put_back),
            ]
        self.train(self.training)

    def train(self, mode: bool = True) -> Self:
        """Set the training mode as ``nn.Module.train`` does, then put each held layer in eval.

        A held layer is a normalization layer the last ``freeze_to`` froze that tracks running
        statistics; the modules beneath it, if any, keep ``mode``. Returns this wrapper.
        """
        super().train(mode)
        for module in self._held:
            module.training = False
        return self


def _tracks_statistics(module: nn.Module) -> bool:
    """Return whether ``module`` is a batch or instance norm that tracks running statistics."""
    return isinstance(module, _NormBase) and module.track_running_stats


class _BufferHold:
    """A forward pre-hook and a forward hook keeping a forward from changing a module's buffers.

    :meth:`take` copies the module's own buffers before its forward; :meth:`put_back`, after the
    forward, sets each buffer that differs from its copy, in value or shape, back to the copy.
    """

    def __init__(self) -> None:
        self._before: dict[str, torch.Tensor] = {}

    def take(self, module: nn.Module, args: tuple[object, ...]) -> None:
        """Copy ``module``'s own buffers as they stand before its forward."""
        self._before = {
            name: buffer.detach().clone()
            for name, buffer in module.named_buffers(recurse=False)
        }

    def put_back(
        self, module: nn.Module, args: tuple[object, ...], output: object
    ) -> None:
        """Set each of ``module``'s buffers its forward changed back to the copy taken before it."""
        for name, before in self._before.items():
            current = getattr(module, name)
            if current.shape != before.shape or not torch.equal(
                current, before
            ):
                setattr(module, name, before)
        self._before = {}


def _freeze_timm_stages(model: nn.Module, freeze_to: int) -> list[nn.Module]:
    """Freeze a timm model by the first ``freeze_to`` entries of its ``feature_info``.

    Every parameter is first made trainable; then each whose name starts with the module name of
    one of those entries is frozen. Returns the modules whose own name starts with one of those
    names.
    """
    for p in model.parameters():
        p.requires_grad = True
    # timm models expose feature_info with reduction info per stage; its shape is a timm runtime
    # detail nn.Module's stub can't see.
    fi = cast(Any, model.feature_info)
    freeze_modules = set()
    for i in range(min(freeze_to, len(fi))):
        mod_name = fi[i]["module"]
        freeze_modules.add(mod_name)
    for name, param in model.named_parameters():
        for fm in freeze_modules:
            if name.startswith(fm):
                param.requires_grad = False
                break
    return [
        module
        for name, module in model.named_modules()
        if name.startswith(tuple(freeze_modules))
    ]


def _freeze_sequential_fraction(
    model: nn.Module,
    freeze_to: int,
    total: int,
) -> list[nn.Module]:
    """Freeze first *freeze_to/total* of named children; return them and every module beneath."""
    for p in model.parameters():
        p.requires_grad = True
    children = list(model.named_children())
    # A wrapper whose sole child is a ModuleList keeps its real stages one level
    # down, so descend to freeze per-stage rather than all-or-nothing. This is
    # the common shape when an agent wraps its own staged backbone.
    if len(children) == 1 and isinstance(children[0][1], nn.ModuleList):
        children = list(children[0][1].named_children())
    if not children:
        children = list(model.named_modules())
    n_freeze = len(children) * freeze_to // total
    for i, (_, module) in enumerate(children):
        if i < n_freeze:
            for p in module.parameters():
                p.requires_grad = False
    return [sub for _, child in children[:n_freeze] for sub in child.modules()]
