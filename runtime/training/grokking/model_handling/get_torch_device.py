"""Get the preferred torch device."""

import logging

import torch

from grokking.typing.enums import PreferredTorchBackend, Verbosity

default_logger: logging.Logger = logging.getLogger(
    name=__name__,
)


def get_torch_device(
    preferred_torch_backend: PreferredTorchBackend,
    verbosity: int = Verbosity.NORMAL,
    logger: logging.Logger = default_logger,
) -> torch.device:
    """Get the preferred torch device."""
    # Directly select 'cpu' if preferred,
    # since it is always available
    if preferred_torch_backend == PreferredTorchBackend.CPU:
        device = torch.device(device="cpu")
    # For 'cuda', check if it is the preference
    # and if it is available
    elif preferred_torch_backend == PreferredTorchBackend.CUDA and torch.cuda.is_available():
        device = torch.device(device="cuda")
    # For 'mps', check if it is the preference
    # and if it is available
    elif (
        preferred_torch_backend == PreferredTorchBackend.MPS and torch.backends.mps.is_available()
    ) or torch.backends.mps.is_available():
        device = torch.device(device="mps")
    elif torch.cuda.is_available():
        device = torch.device(device="cuda")
    else:
        device = torch.device(device="cpu")

    if verbosity >= 1:
        logger.info(
            msg=f"Selected {device = }",  # noqa: G004 - low overhead
        )

    return device
