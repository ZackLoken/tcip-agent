"""A freeze depth names the stem and the stages a timm backbone returns, and holds what it froze.

The reference is each architecture's own layout: which named layers a depth freezes is stated
here from the timm models' structure, never read back from the platform, and a wholly frozen swin
is held against the weights and buffers it was built with.
"""

from __future__ import annotations

import pytest

pytest.importorskip("torch")
pytest.importorskip("timm")

import torch  # noqa: E402
from timm.layers import DropPath  # noqa: E402
from torch import nn  # noqa: E402

from tcip_mcp.pipelines.components.backbones import BackboneWrapper  # noqa: E402
from tcip_mcp.pipelines.training.generic_trainer import (  # noqa: E402
    apply_stage_freeze,
)
from tests._frozen_stage_fixtures import FREEZE_BACKBONE  # noqa: E402
from tests.bespoke_models import timm_backbone  # noqa: E402

RESNET18 = ("resnet18", (1, 2, 3, 4))
"""timm's ResNet-18 and the four stages ``layer1`` to ``layer4`` it returns, the stem unreturned."""
CONVNEXT = ("convnext_atto", (1, 2, 3))
"""timm's ConvNeXt-Atto and the stages ``stages_1`` to ``stages_3`` it returns."""
FROZEN_AT_DEPTH = {
    RESNET18: {
        0: [],
        1: ["conv1", "bn1", "layer1"],
        2: ["conv1", "bn1", "layer1", "layer2"],
        3: ["conv1", "bn1", "layer1", "layer2", "layer3"],
        4: ["conv1", "bn1", "layer1", "layer2", "layer3", "layer4"],
    },
    CONVNEXT: {
        0: [],
        1: ["stem_0", "stem_1", "stages_0", "stages_1"],
        2: ["stem_0", "stem_1", "stages_0", "stages_1", "stages_2"],
        3: [
            "stem_0",
            "stem_1",
            "stages_0",
            "stages_1",
            "stages_2",
            "stages_3",
        ],
    },
}
"""The layers with parameters each depth freezes, in forward order.

A depth freezes the stem and the first that many returned stages, and every layer that runs
before the last of them: ConvNeXt returns from its second stage on, so its first depth freezes
the first stage too.
"""

SWIN = dict(
    img_size=32,
    window_size=4,
    embed_dim=8,
    depths=(2, 2, 2, 2),
    num_heads=(1, 2, 2, 2),
    drop_path_rate=0.2,
)
"""A swin small enough to build in milliseconds on CPU, its drop-path rate above zero."""
STEPS = 3
"""The optimizer steps the wholly frozen swin takes."""


def _states(model: nn.Module) -> tuple[list[str], list[str]]:
    """Return the names of ``model``'s children with parameters, those frozen and those training.

    A child with parameters that is neither wholly frozen nor wholly training fails the call.
    """
    frozen, training = [], []
    for name, child in model.named_children():
        flags = {p.requires_grad for p in child.parameters()}
        assert len(flags) <= 1, f"{name} is partly frozen"
        if flags:
            (training if flags == {True} else frozen).append(name)
    return frozen, training


@pytest.mark.parametrize(
    "case", [RESNET18, CONVNEXT], ids=["resnet18", "convnext"]
)
def test_a_depth_freezes_the_stem_and_the_stages_the_backbone_returns(
    case: tuple[str, tuple[int, ...]],
) -> None:
    """Each depth freezes exactly the layers :data:`FROZEN_AT_DEPTH` names and trains the rest.

    The backbone is built at the stages it returns, so its ``feature_info`` lists more entries
    than it has stages; the depth counts the returned ones.
    """
    name, out_indices = case
    backbone = timm_backbone(name, out_indices=out_indices)
    assert backbone.num_stages == len(out_indices)
    with_parameters = [
        n for n, c in backbone.model.named_children() if list(c.parameters())
    ]

    for depth, expected in FROZEN_AT_DEPTH[case].items():
        backbone.freeze_to(depth)
        frozen, training = _states(backbone.model)
        assert frozen == expected, f"depth {depth}"
        assert frozen + training == with_parameters, f"depth {depth}"


class _Swin(nn.Module):
    """A tiny swin in a ``BackboneWrapper`` under a linear head, frozen through the wrapper."""

    def __init__(self) -> None:
        super().__init__()
        self.backbone: BackboneWrapper = timm_backbone(
            "swin_tiny_patch4_window7_224", out_indices=(0, 1, 2, 3), **SWIN
        )
        self.head = nn.Linear(self.backbone.out_channels[-1], 1)

    def freeze_backbone(self, stage: int) -> None:
        self.backbone.freeze_to(stage)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.backbone(x)["s3"].mean((1, 2)))


def test_a_wholly_frozen_swin_keeps_its_drop_path_training_and_its_state() -> (
    None
):
    """Every drop-path of a frozen swin stays in training mode and the backbone's state holds.

    A swin block owns a mask buffer and holds drop-paths beneath it, so the hold on the block
    must not reach them. The model is put in training mode before each of :data:`STEPS` steps, as
    a train loop does; the mode of every drop-path is read as it runs, and every backbone
    parameter and buffer equals the tensor the model was built with after the steps.
    """
    torch.manual_seed(0)
    model = _Swin()
    drop_paths = [
        m for m in model.backbone.modules() if isinstance(m, DropPath)
    ]
    owners = [
        m
        for m in model.backbone.modules()
        if next(m.buffers(recurse=False), None) is not None
    ]
    assert drop_paths and all(d.drop_prob > 0 for d in drop_paths)
    assert any(
        isinstance(sub, DropPath)
        for owner in owners
        for sub in owner.modules()
    ), "no drop-path lies beneath a module owning a buffer"
    initial = {k: v.clone() for k, v in model.backbone.state_dict().items()}
    seen: list[bool] = []
    for d in drop_paths:
        d.register_forward_pre_hook(lambda m, _args: seen.append(m.training))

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

    assert seen == [True] * (STEPS * len(drop_paths))
    assert not any(owner.training for owner in owners)
    after = model.backbone.state_dict()
    assert list(after) == list(initial)
    assert all(torch.equal(after[k], initial[k]) for k in initial)
