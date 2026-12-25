"""Parameter-free probe modules shared by instrumented foundation models."""

import torch
import torch.nn as nn


class ResidualAddProbe(nn.Module):
    """Expose a residual merge as a regular hookable module."""

    def forward(self, stream: torch.Tensor, update: torch.Tensor) -> torch.Tensor:
        return stream + update
