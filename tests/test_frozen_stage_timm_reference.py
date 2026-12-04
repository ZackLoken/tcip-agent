"""A wholly frozen timm backbone keeps its state and its dropout, and releases it when unfrozen.

The reference is each model as it was built: a wholly frozen swin and a wholly frozen beit are
held against the parameters and buffers they were built with, their drop-path and attention
dropout still dropping, and a ResNet-18 built on EvoNorm-B0, whose training-mode forward writes
its ``running_var``, keeps every buffer it held until a stage trains it again.
"""

from __future__ import annotations

import pytest

pytest.importorskip("torch")
pytest.importorskip("timm")

import torch  # noqa: E402
from timm.layers import DropPath, EvoNorm2dB0  # noqa: E402
from torch import nn  # noqa: E402

from tcip_mcp.pipelines.components.backbones import BackboneWrapper  # noqa: E402
from tcip_mcp.pipelines.training.generic_trainer import (  # noqa: E402
    apply_stage_freeze,
)
from tests._frozen_stage_fixtures import FREEZE_BACKBONE  # noqa: E402
from tests.bespoke_models import timm_backbone  # noqa: E402

SWIN = dict(
    img_size=32,
    window_size=4,
    embed_dim=8,
    num_heads=(1, 2, 2, 2),
    drop_path_rate=0.2,
)
"""A swin small enough to build in milliseconds on CPU, at swin-tiny's depths (2, 2, 6, 2) and a
drop-path rate above zero."""
SWIN_DROP_PATHS = 22
"""Two drop-paths in each of swin-tiny's 12 blocks, the first block's two at rate zero and so
none: the rate rises linearly from zero over the blocks."""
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
"""The optimizer steps a frozen model takes."""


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


def _frozen_and_stepped(model: _Headed, depth: int) -> None:
    """Freeze ``model`` to ``depth`` and take :data:`STEPS` steps (:func:`_stepped`)."""
    apply_stage_freeze(model, depth)
    _stepped(model)


def _stepped(model: _Headed) -> None:
    """Take :data:`STEPS` SGD steps over one batch on ``model``'s trainable parameters.

    The model is put in training mode before each step, as a train loop does.
    """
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

    The mode of each of the :data:`SWIN_DROP_PATHS` drop-paths is read as it runs, and every
    backbone parameter and buffer, the non-persistent window masks among them, equals the tensor
    the model was built with after :data:`STEPS` steps.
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
    assert len(drop_paths) == SWIN_DROP_PATHS
    assert all(d.drop_prob > 0 for d in drop_paths)
    assert list(model.backbone.named_buffers())
    initial = _state(model.backbone)
    seen: list[bool] = []
    for d in drop_paths:
        d.register_forward_pre_hook(lambda m, _args: seen.append(m.training))

    _frozen_and_stepped(model, FREEZE_BACKBONE)

    assert seen == [True] * (STEPS * SWIN_DROP_PATHS)
    assert _unchanged(model.backbone, initial)


def test_a_wholly_frozen_beit_keeps_its_attention_dropout_and_its_state() -> (
    None
):
    """A frozen beit's attention still drops: two passes over one input differ at the head.

    Its attention modules own buffers and gate their own dropout on their training mode, so that
    mode must stay as training gives it; every backbone parameter and buffer equals the tensor
    the model was built with after :data:`STEPS` steps.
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

    _frozen_and_stepped(model, FREEZE_BACKBONE)

    x = torch.rand(2, 3, 32, 32)
    with torch.no_grad():
        first, second = model.backbone(x)["s1"], model.backbone(x)["s1"]
    assert not torch.equal(first, second)
    assert _unchanged(model.backbone, initial)


def _evonorm_resnet() -> _Headed:
    """Return a timm ResNet-18 built on EvoNorm-B0 normalization under a linear head.

    EvoNorm-B0 is a plain module, not a batch norm, that writes its ``running_var`` in a
    training-mode forward.
    """
    return _Headed(
        timm_backbone(
            "resnet18", out_indices=(1, 2, 3, 4), norm_layer=EvoNorm2dB0
        ),
        channels_last=False,
    )


def _buffers(backbone: BackboneWrapper) -> dict[str, torch.Tensor]:
    """Return a copy of every buffer of ``backbone`` by name."""
    return {n: b.detach().clone() for n, b in backbone.named_buffers()}


def test_a_wholly_frozen_evonorm_backbone_keeps_every_buffer_it_held() -> None:
    """Training-mode steps over a wholly frozen EvoNorm-B0 backbone leave every buffer as built.

    Every buffer of this backbone is an EvoNorm ``running_var``.
    """
    torch.manual_seed(0)
    model = _evonorm_resnet()
    initial = _buffers(model.backbone)
    assert initial and all(n.endswith("running_var") for n in initial)

    _frozen_and_stepped(model, FREEZE_BACKBONE)

    after = _buffers(model.backbone)
    assert [n for n in initial if not torch.equal(after[n], initial[n])] == []


def test_a_state_loaded_after_the_freeze_is_the_state_held() -> None:
    """Buffers loaded into a wholly frozen EvoNorm-B0 backbone after its freeze hold through steps.

    The trainer loads a stage's starting state after the stage's freeze. Every ``running_var`` is
    loaded as 2.0 after the freeze, and after :data:`STEPS` training-mode steps each still holds
    2.0, the value it was loaded with, not the value it held at the freeze.
    """
    torch.manual_seed(0)
    model = _evonorm_resnet()
    apply_stage_freeze(model, FREEZE_BACKBONE)
    loaded = {
        name: torch.full_like(tensor, 2.0)
        if name.endswith("running_var")
        else tensor
        for name, tensor in model.backbone.state_dict().items()
    }
    model.backbone.load_state_dict(loaded)
    names = [n for n in loaded if n.endswith("running_var")]
    assert names

    _stepped(model)

    after = _buffers(model.backbone)
    assert [n for n in names if not torch.equal(after[n], loaded[n])] == []


def test_a_released_evonorm_backbone_updates_its_statistics_again() -> None:
    """A stage training everything releases the buffers a whole freeze held.

    The backbone is frozen whole, then released. Every ``running_var`` holds through the frozen
    steps and every one moves in the released steps, so the hold is not EvoNorm writing nothing.
    """
    torch.manual_seed(0)
    model = _evonorm_resnet()

    initial = _buffers(model.backbone)
    _frozen_and_stepped(model, FREEZE_BACKBONE)
    held = _buffers(model.backbone)
    _frozen_and_stepped(model, 0)
    released = _buffers(model.backbone)

    assert [n for n in initial if not torch.equal(held[n], initial[n])] == []
    assert [n for n in held if torch.equal(released[n], held[n])] == []
