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
from typing import Any, cast

import torch
import torch.nn as nn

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
        A backbone that names the layers it returns in forward order (a ``return_layers``
        mapping, as timm's ``features_only`` models and torchvision's ``IntermediateLayerGetter``
        carry) freezes every child up to and including the ``stage``-th returned one, so the
        stem and any layer before a returned stage are frozen with it. Any other backbone freezes
        ``stage / num_stages`` of its children, or of a sole ``ModuleList``'s entries.

        A frozen layer's parameters stop taking gradients, and each module under it that directly
        owns a buffer is held in evaluation mode, itself alone, through this call and every later
        ``train()``, so its running statistics stay as they were; every other frozen module,
        dropout and drop-path among them, keeps the mode ``train()`` gives it. The layers a
        previous call froze are released.
        """
        if stage <= 0:
            frozen: list[nn.Module] = []
        elif stage >= self.num_stages:
            frozen = [self.model]
        elif hasattr(self.model, "return_layers"):
            frozen = _returned_stage_modules(self.model, stage)
        else:
            frozen = _sequential_fraction_modules(
                self.model, stage, self.num_stages
            )
        for p in self.model.parameters():
            p.requires_grad = True
        for module in frozen:
            for p in module.parameters():
                p.requires_grad = False
        held = {
            id(sub): sub
            for module in frozen
            for sub in module.modules()
            if next(sub.buffers(recurse=False), None) is not None
        }
        self._held = list(held.values())
        self.train(self.training)

    def train(self, mode: bool = True) -> BackboneWrapper:
        """Set the training mode as ``nn.Module.train`` does, the frozen buffer owners held in eval.

        Each held module alone is set to evaluation mode; the modules beneath it keep ``mode``.
        Returns this wrapper.
        """
        super().train(mode)
        for module in self._held:
            module.training = False
        return self


def _returned_stage_modules(model: nn.Module, stage: int) -> list[nn.Module]:
    """Return the children of ``model`` up to and including its ``stage``-th returned one.

    ``model.return_layers`` names the children whose outputs the model returns; the children are
    taken in forward order, which is the order they are registered in, so the stem and any layer
    between two returned stages come with the stage that follows them.
    """
    # return_layers is a runtime attribute of the feature extractors nn.Module's stub cannot see.
    returned = cast(Any, model).return_layers
    children = list(model.named_children())
    last = [i for i, (name, _) in enumerate(children) if name in returned][
        stage - 1
    ]
    return [module for _, module in children[: last + 1]]


def _sequential_fraction_modules(
    model: nn.Module,
    freeze_to: int,
    total: int,
) -> list[nn.Module]:
    """Return the first *freeze_to/total* of the model's named children.

    A model whose sole child is a ``ModuleList`` is read one level down, at the list's entries.
    """
    children = list(model.named_children())
    if len(children) == 1 and isinstance(children[0][1], nn.ModuleList):
        children = list(children[0][1].named_children())
    if not children:
        children = list(model.named_modules())
    n_freeze = len(children) * freeze_to // total
    return [module for _, module in children[:n_freeze]]
