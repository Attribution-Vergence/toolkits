"""Residual instrumentation for OpenCLIP visual backbones.

OpenCLIP uses two different residual implementations relevant here:

* ``open_clip.modified_resnet.Bottleneck`` for ModifiedResNet models.
* ``timm.models.convnext.ConvNeXtBlock`` for ConvNeXt models.

The adapter mutates already-constructed model instances. This keeps pretrained
loading unchanged and exposes each residual merge through the same
parameter-free ``ResidualAddProbe(stream, update)`` contract.
"""

from dataclasses import dataclass
from types import MethodType

import torch
import torch.nn as nn

from surrogate_models.models_code.probes import ResidualAddProbe


@dataclass(frozen=True)
class ResidualInstrumentationReport:
    modified_resnet_blocks: int = 0
    convnext_blocks: int = 0

    @property
    def total_blocks(self) -> int:
        return self.modified_resnet_blocks + self.convnext_blocks


def _modified_resnet_bottleneck_forward(self: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """OpenCLIP ModifiedResNet bottleneck with an explicit residual site."""
    stream = x

    update = self.act1(self.bn1(self.conv1(x)))
    update = self.act2(self.bn2(self.conv2(update)))
    update = self.avgpool(update)
    update = self.bn3(self.conv3(update))

    if self.downsample is not None:
        stream = self.downsample(x)

    return self.act3(self.residual_add(stream, update))


def _convnext_block_forward(self: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """timm ConvNeXt block with stream/update roles exposed at the merge."""
    shortcut_input = x
    update = self.conv_dw(x)
    if self.use_conv_mlp:
        update = self.norm(update)
        update = self.mlp(update)
    else:
        update = update.permute(0, 2, 3, 1)
        update = self.norm(update)
        update = self.mlp(update)
        update = update.permute(0, 3, 1, 2)
    if self.gamma is not None:
        update = update.mul(self.gamma.reshape(1, -1, 1, 1))

    stream = self.shortcut(shortcut_input)
    update = self.drop_path(update)
    return self.residual_add(stream, update)


def _instrument_block(block: nn.Module, forward) -> bool:
    if hasattr(block, "residual_add"):
        return False
    block.add_module("residual_add", ResidualAddProbe())
    block.forward = MethodType(forward, block)
    return True


def instrument_open_clip_residuals(model: nn.Module) -> ResidualInstrumentationReport:
    """Expose residual merges in an existing OpenCLIP model.

    The operation is idempotent. ``ResidualAddProbe`` has no parameters or
    buffers, so instrumentation does not change state-dict keys.
    """
    try:
        from open_clip.modified_resnet import Bottleneck as ModifiedResNetBottleneck
    except ImportError:
        ModifiedResNetBottleneck = ()

    try:
        from timm.models.convnext import ConvNeXtBlock
    except ImportError:
        ConvNeXtBlock = ()

    modified_resnet_count = 0
    convnext_count = 0
    for block in tuple(model.modules()):
        if ModifiedResNetBottleneck and isinstance(block, ModifiedResNetBottleneck):
            modified_resnet_count += int(
                _instrument_block(block, _modified_resnet_bottleneck_forward)
            )
        elif ConvNeXtBlock and isinstance(block, ConvNeXtBlock):
            convnext_count += int(_instrument_block(block, _convnext_block_forward))

    return ResidualInstrumentationReport(
        modified_resnet_blocks=modified_resnet_count,
        convnext_blocks=convnext_count,
    )


__all__ = ["ResidualInstrumentationReport", "instrument_open_clip_residuals"]
