"""A freeze depth names the stem and the stages a backbone returns, and holds what it froze.

The reference is each architecture's own layout: which named layers a depth freezes is stated
here from the models' structure, never read back from the platform. A wholly frozen swin and a
wholly frozen beit are held against the parameters and buffers they were built with.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import NamedTuple

import pytest

pytest.importorskip("torch")
pytest.importorskip("timm")
pytest.importorskip("torchvision")

import torch  # noqa: E402
from timm.layers import DropPath  # noqa: E402
from torch import nn  # noqa: E402

from tcip_mcp.pipelines.components.backbones import BackboneWrapper  # noqa: E402
from tcip_mcp.pipelines.training.generic_trainer import (  # noqa: E402
    apply_stage_freeze,
)
from tests._frozen_stage_fixtures import FREEZE_BACKBONE  # noqa: E402
from tests.bespoke_models import (  # noqa: E402
    intermediate_backbone,
    timm_backbone,
)


class Case(NamedTuple):
    """A backbone, how its layers are named, and the layers each partial depth freezes."""

    build: Callable[[], BackboneWrapper]
    stages: int
    """The stages the backbone returns."""
    inner: str
    """The path under the wrapped model of the module holding the layers, ``""`` for the model."""
    parts: int
    """How many leading name parts of a parameter's owning module name its layer."""
    frozen: dict[int, list[str]]
    """The layers with parameters each depth below ``stages`` freezes, in forward order."""


def _blocks(first: int, last: int, prefix: str = "blocks") -> list[str]:
    """Return ``prefix.first`` to ``prefix.last``, inclusive."""
    return [f"{prefix}.{i}" for i in range(first, last + 1)]


RESNET18 = Case(
    lambda: timm_backbone("resnet18", out_indices=(1, 2, 3, 4)),
    stages=4,
    inner="",
    parts=1,
    frozen={
        0: [],
        1: ["conv1", "bn1", "layer1"],
        2: ["conv1", "bn1", "layer1", "layer2"],
        3: ["conv1", "bn1", "layer1", "layer2", "layer3"],
    },
)
"""timm's ResNet-18 returning ``layer1`` to ``layer4``, its stem unreturned."""
CONVNEXT = Case(
    lambda: timm_backbone("convnext_atto", out_indices=(1, 2, 3)),
    stages=3,
    inner="",
    parts=1,
    frozen={
        0: [],
        1: ["stem_0", "stem_1", "stages_0", "stages_1"],
        2: ["stem_0", "stem_1", "stages_0", "stages_1", "stages_2"],
    },
)
"""timm's ConvNeXt-Atto returning ``stages_1`` to ``stages_3``: its first depth freezes the
unreturned ``stages_0`` too, which runs before the first returned stage."""
EFFICIENTNET = Case(
    lambda: timm_backbone("efficientnet_b0", out_indices=(1, 2, 3, 4)),
    stages=4,
    inner="",
    parts=2,
    frozen={
        0: [],
        1: ["conv_stem", "bn1", *_blocks(0, 1)],
        2: ["conv_stem", "bn1", *_blocks(0, 2)],
        3: ["conv_stem", "bn1", *_blocks(0, 4)],
    },
)
"""timm's EfficientNet-B0 returning the outputs of ``blocks.1``, ``blocks.2``, ``blocks.4`` and
``blocks.6``, a stage of its own being one entry of ``blocks``."""
MOBILENETV3 = Case(
    lambda: timm_backbone("mobilenetv3_small_100", out_indices=(1, 2, 3, 4)),
    stages=4,
    inner="",
    parts=2,
    frozen={
        0: [],
        1: ["conv_stem", "bn1", *_blocks(0, 0)],
        2: ["conv_stem", "bn1", *_blocks(0, 1)],
        3: ["conv_stem", "bn1", *_blocks(0, 3)],
    },
)
"""timm's MobileNetV3-Small returning the outputs of ``blocks.0``, ``blocks.1``, ``blocks.3``
and ``blocks.5``."""
VIT = Case(
    lambda: timm_backbone("vit_tiny_patch16_224", out_indices=(3, 5, 7, 11)),
    stages=4,
    inner="model",
    parts=2,
    frozen={
        0: [],
        1: ["cls_token", "pos_embed", "patch_embed.proj", *_blocks(0, 3)],
        2: ["cls_token", "pos_embed", "patch_embed.proj", *_blocks(0, 5)],
        3: ["cls_token", "pos_embed", "patch_embed.proj", *_blocks(0, 7)],
    },
)
"""timm's ViT-Tiny behind a ``FeatureGetterNet``, returning the outputs of ``blocks.3``,
``blocks.5``, ``blocks.7`` and ``blocks.11``; the token and position parameters belong to the
stem."""
PIT = Case(
    lambda: timm_backbone("pit_ti_224", out_indices=(0, 1, 2)),
    stages=3,
    inner="body",
    parts=2,
    frozen={
        0: [],
        1: ["pos_embed", "cls_token", "patch_embed.conv", "transformers.0"],
        2: [
            "pos_embed",
            "cls_token",
            "patch_embed.conv",
            "transformers.0",
            "transformers.1",
        ],
    },
)
"""timm's PiT-Tiny behind a ``FeatureHookNet``, returning ``transformers.0`` to
``transformers.2``; the final ``norm`` runs after the last returned stage."""
INTERMEDIATE = Case(
    intermediate_backbone,
    stages=4,
    inner="",
    parts=1,
    frozen={
        0: [],
        1: ["conv1", "bn1", "layer1"],
        2: ["conv1", "bn1", "layer1", "layer2"],
        3: ["conv1", "bn1", "layer1", "layer2", "layer3"],
    },
)
"""torchvision's ResNet-18 in an ``IntermediateLayerGetter`` returning ``layer1`` to
``layer4``."""
CASES = {
    "resnet18": RESNET18,
    "convnext": CONVNEXT,
    "efficientnet": EFFICIENTNET,
    "mobilenetv3": MOBILENETV3,
    "vit_getter": VIT,
    "pit_hook": PIT,
    "torchvision_getter": INTERMEDIATE,
}

SWIN = dict(
    img_size=32,
    window_size=4,
    embed_dim=8,
    depths=(2, 2, 2, 2),
    num_heads=(1, 2, 2, 2),
    drop_path_rate=0.2,
)
"""A swin small enough to build in milliseconds on CPU, its drop-path rate above zero."""
BEIT = dict(
    img_size=32,
    embed_dim=16,
    depth=4,
    num_heads=2,
    attn_drop_rate=0.5,
    drop_path_rate=0.0,
)
"""A beit small enough to build in milliseconds on CPU, its attention dropout above zero."""
STEPS = 3
"""The optimizer steps a wholly frozen model takes."""


def _layers(module: nn.Module, parts: int) -> dict[str, set[bool]]:
    """Return each layer of ``module`` with the ``requires_grad`` flags of its parameters.

    A parameter's layer is the first ``parts`` names of the module owning it, or its own name when
    the module is ``module`` itself; layers are in the order their first parameter registers.
    """
    layers: dict[str, set[bool]] = {}
    for name, p in module.named_parameters():
        owner = name.split(".")[:-1]
        layers.setdefault(".".join(owner[:parts]) or name, set()).add(
            p.requires_grad
        )
    return layers


@pytest.mark.parametrize("case", CASES.values(), ids=CASES.keys())
def test_a_depth_freezes_the_stem_and_the_stages_the_backbone_returns(
    case: Case,
) -> None:
    """Each depth freezes exactly the layers the case names and trains the rest.

    A layer is frozen or training whole, never part of each. The depth equal to the stages the
    backbone returns freezes every layer.
    """
    backbone = case.build()
    assert backbone.num_stages == case.stages
    inner = dict(backbone.model.named_modules())[case.inner]

    for depth, expected in case.frozen.items():
        backbone.freeze_to(depth)
        layers = _layers(inner, case.parts)
        assert all(len(flags) == 1 for flags in layers.values()), (
            f"depth {depth}: a layer is partly frozen"
        )
        frozen = [n for n, flags in layers.items() if flags == {False}]
        assert frozen == expected, f"depth {depth}"

    backbone.freeze_to(case.stages)
    assert set().union(*_layers(inner, case.parts).values()) == {False}


class _Headed(nn.Module):
    """A backbone under a linear head on its last stage's mean, frozen through the wrapper."""

    def __init__(self, backbone: BackboneWrapper, channels_last: bool) -> None:
        super().__init__()
        self.backbone = backbone
        self.channels_last = channels_last
        self.head = nn.Linear(backbone.out_channels[-1], 1)

    def freeze_backbone(self, stage: int) -> None:
        self.backbone.freeze_to(stage)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        last = self.backbone(x)[f"s{self.backbone.num_stages - 1}"]
        return self.head(last.mean((1, 2) if self.channels_last else (2, 3)))


def _frozen_and_stepped(model: _Headed) -> None:
    """Freeze ``model``'s whole backbone and take :data:`STEPS` SGD steps over one batch.

    The model is put in training mode before each step, as a train loop does.
    """
    apply_stage_freeze(model, FREEZE_BACKBONE)
    optimizer = torch.optim.SGD(
        [p for p in model.parameters() if p.requires_grad], lr=0.1
    )
    x, y = torch.rand(2, 3, 32, 32), torch.rand(2, 1)
    for _ in range(STEPS):
        model.train()
        optimizer.zero_grad()
        nn.functional.mse_loss(model(x), y).backward()
        optimizer.step()


def _state(backbone: BackboneWrapper) -> dict[str, torch.Tensor]:
    """Return a copy of every parameter and buffer of ``backbone``, non-persistent ones included."""
    return {
        name: tensor.detach().clone()
        for name, tensor in [
            *backbone.named_parameters(),
            *backbone.named_buffers(),
        ]
    }


def _unchanged(
    backbone: BackboneWrapper, initial: dict[str, torch.Tensor]
) -> bool:
    """Return whether ``backbone`` holds exactly the tensors of ``initial`` under its names."""
    after = _state(backbone)
    return list(after) == list(initial) and all(
        torch.equal(after[name], initial[name]) for name in initial
    )


def test_a_wholly_frozen_swin_keeps_its_drop_path_training_and_its_state() -> (
    None
):
    """Every drop-path of a frozen swin stays in training mode and the backbone's state holds.

    The mode of every drop-path is read as it runs, and every backbone parameter and buffer, the
    non-persistent window masks among them, equals the tensor the model was built with after
    :data:`STEPS` steps.
    """
    torch.manual_seed(0)
    model = _Headed(
        timm_backbone(
            "swin_tiny_patch4_window7_224", out_indices=(0, 1, 2, 3), **SWIN
        ),
        channels_last=True,
    )
    drop_paths = [
        m for m in model.backbone.modules() if isinstance(m, DropPath)
    ]
    assert drop_paths and all(d.drop_prob > 0 for d in drop_paths)
    assert list(model.backbone.named_buffers())
    initial = _state(model.backbone)
    seen: list[bool] = []
    for d in drop_paths:
        d.register_forward_pre_hook(lambda m, _args: seen.append(m.training))

    _frozen_and_stepped(model)

    assert seen == [True] * (STEPS * len(drop_paths))
    assert _unchanged(model.backbone, initial)


def test_a_wholly_frozen_beit_keeps_its_attention_dropout_and_its_state() -> (
    None
):
    """A frozen beit's attention still drops: two passes over one input differ at the head.

    Its attention modules own a bias buffer and gate their own dropout on their training mode,
    so that mode must stay as training gives it; every backbone parameter and buffer equals the
    tensor the model was built with after :data:`STEPS` steps.
    """
    torch.manual_seed(0)
    model = _Headed(
        timm_backbone("beit_base_patch16_224", out_indices=(1, 3), **BEIT),
        channels_last=False,
    )
    gated = [
        m
        for m in model.backbone.modules()
        if getattr(m, "fused_attn", False)
        and next(m.buffers(recurse=False), None) is not None
    ]
    assert gated and all(m.attn_drop.p > 0 for m in gated)
    initial = _state(model.backbone)

    _frozen_and_stepped(model)

    x = torch.rand(2, 3, 32, 32)
    with torch.no_grad():
        first, second = model.backbone(x)["s1"], model.backbone(x)["s1"]
    assert not torch.equal(first, second)
    assert _unchanged(model.backbone, initial)
