"""
CFG Mode enum for GeneratorDescriptor

This module defines the CFG processing mode for generators.
"""

from enum import Enum


class CFGMode(Enum):
    """Classifier-free guidance (CFG) layouts for generators.

    STACKED: The caller doubles the batch for RAE and SiT.
        - Stack the inputs with torch.cat([z, z], 0).
        - Split the outputs with latents.chunk(2, dim=0).

    INTERNAL: The generator handles CFG internally (e.g., PixelMeanFlow).
        - Pass the original batch.
        - The output has the same batch size as the input.
    """
    STACKED = "stacked"
    INTERNAL = "internal"
