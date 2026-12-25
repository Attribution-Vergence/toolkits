"""
Generator Builder Factory

This module provides factory functions for building different types of generators
for adversarial attack experiments.

Supported generators:
- RepAutoencoders: flow matching in RAE latent space
- PixelMeanFlow: pixel-space mean flow using pmfDiT
- SiT: scalable interpolant transformer flow matching

Usage:
    from adv_exp_excecute.factory.generators_builder import build_generator

    # Build from config dict
    gen = build_generator(config)

    # Or build with parameters
    gen = build_generator({
        "type": "pixel_mean_flow",
        "model_str": "pmfDiT_B_16",
        "ckpt_path": "/path/to/ckpt.pt"
    })

Date: 2026-03-13
"""

import sys
sys.path.insert(0, 'sources_root')
sys.path.insert(0, 'sources_root/mf_adv')
sys.path.insert(0, '.')

from typing import Tuple, Any, Optional, Dict
from pathlib import Path

import torch


# =============================================================================
# Generator Builder Factory Functions
# =============================================================================

def build_generator(
    config: Dict[str, Any],
    device: str = "cuda"
) -> Any:
    """
    Build a generator based on configuration.

    Args:
        config: Configuration dict with keys:
            - type: Generator type ("rep_autoencoders", "pixel_mean_flow", "sit")
            - Other parameters specific to each generator type
        device: Device to run generator on

    Returns:
        GeneratorDescriptor instance

    Example:
        >>> # PixelMeanFlow
        >>> config = {
        ...     "type": "pixel_mean_flow",
        ...     "model_str": "pmfDiT_B_16",
        ...     "ckpt_path": "/path/to/pMF-B-16.pt",
        ...     "total_sampling_steps": 50,
        ...     "cfg_omega": 3.0,
        ...     "t_min": 0.1,
        ...     "t_max": 0.8
        ... }
        >>> gen = build_generator(config)

        >>> # RepAutoencoders
        >>> config = {
        ...     "type": "rep_autoencoders",
        ...     "config_path": "/path/to/RAE/config.yaml",
        ...     "ode_solver": "euler"
        ... }
        >>> gen = build_generator(config)
    """
    generator_type = config.get("type", "").lower()

    if generator_type == "pixel_mean_flow" or generator_type == "pmf":
        return _build_pixel_mean_flow(config, device)
    elif generator_type == "rep_autoencoders" or generator_type == "rae":
        return _build_rep_autoencoders(config, device)
    elif generator_type == "sit" or generator_type == "scalable_interpolant":
        return _build_sit(config, device)
    else:
        raise ValueError(
            f"Unknown generator type: {generator_type}. "
            f"Supported: pixel_mean_flow (pmf), rep_autoencoders (rae), sit"
        )


def _build_pixel_mean_flow(config: Dict[str, Any], device: str):
    """Build PixelMeanFlow generator."""
    from mf_adv.generators import PixelMeanFlowGenerator

    model_str = config.get("model_str", "pmfDiT_B_16")
    ckpt_path = config.get("ckpt_path", None)
    total_sampling_steps = config.get("total_sampling_steps", 50)
    cfg_omega = config.get("cfg_omega", 3.0)
    t_min = config.get("t_min", 0.1)
    t_max = config.get("t_max", 0.8)

    # Resolve checkpoint path relative to project root if needed
    if ckpt_path and not Path(ckpt_path).is_absolute():
        # Try relative to project root
        project_root = Path(__file__).parent.parent.parent
        full_path = project_root / ckpt_path
        if full_path.exists():
            ckpt_path = str(full_path)

    print(f"[PixelMeanFlow] Loading {model_str} from {ckpt_path}")

    return PixelMeanFlowGenerator(
        model_str=model_str,
        ckpt_path=ckpt_path,
        device=device,
        total_sampling_steps=total_sampling_steps,
        cfg_omega=cfg_omega,
        t_min=t_min,
        t_max=t_max,
    )


def _build_rep_autoencoders(config: Dict[str, Any], device: str):
    """Build RepAutoencoders generator."""
    import os
    import sys

    # Add RepAutoencoders to path
    rep_autoencoders_src = os.path.join(
        Path(__file__).parent.parent.parent,
        'sources_root', 'RepAutoencoders', 'src'
    )
    if rep_autoencoders_src not in sys.path:
        sys.path.insert(0, rep_autoencoders_src)

    from mf_adv.generators import RepAutoencodersGenerator
    from RepAutoencoders.src.utils.train_utils import parse_configs

    config_path = config.get("config_path", None)
    total_sampling_steps = config.get("total_sampling_steps", 100)
    ode_solver = config.get("ode_solver", "euler")

    # Resolve config path relative to project root if needed
    if config_path and not Path(config_path).is_absolute():
        project_root = Path(__file__).parent.parent.parent
        full_path = project_root / config_path
        if full_path.exists():
            config_path = str(full_path)

    print(f"[RepAutoencoders] Loading from {config_path}")

    return RepAutoencodersGenerator(
        config_path=config_path,
        device=device,
        total_sampling_steps=total_sampling_steps,
        ode_solver=ode_solver,
    )


def _build_sit(config: Dict[str, Any], device: str):
    """Build SiT (Scalable Interpolant Transformer) generator."""
    import os
    import sys

    # Add SiT to path
    sit_src = os.path.join(
        Path(__file__).parent.parent.parent,
        'sources_root', 'SiT'
    )
    if sit_src not in sys.path:
        sys.path.insert(0, sit_src)

    from mf_adv.generators import SiTGenerator

    model_str = config.get("model_str", "SiT-XL/2")
    ckpt_path = config.get("ckpt_path", None)
    total_sampling_steps = config.get("total_sampling_steps", 50)
    cfg_scale = config.get("cfg_scale", 4.0)
    ode_solver = config.get("ode_solver", "euler")
    path_type = config.get("path_type", "Linear")
    prediction = config.get("prediction", "velocity")
    vae_model = config.get("vae_model", "mse")

    # Resolve checkpoint path relative to project root if needed
    if ckpt_path and not Path(ckpt_path).is_absolute():
        project_root = Path(__file__).parent.parent.parent
        full_path = project_root / ckpt_path
        if full_path.exists():
            ckpt_path = str(full_path)

    print(f"[SiT] Loading {model_str} from {ckpt_path}")

    return SiTGenerator(
        model_str=model_str,
        ckpt_path=ckpt_path,
        device=device,
        total_sampling_steps=total_sampling_steps,
        cfg_scale=cfg_scale,
        ode_solver=ode_solver,
        path_type=path_type,
        prediction=prediction,
        vae_model=vae_model,
    )


# =============================================================================
# Helper Functions
# =============================================================================

def get_default_config(generator_type: str) -> Dict[str, Any]:
    """
    Get default configuration for a generator type.

    Args:
        generator_type: Type of generator

    Returns:
        Default configuration dict
    """
    defaults = {
        "pixel_mean_flow": {
            "type": "pixel_mean_flow",
            "model_str": "pmfDiT_B_16",
            "ckpt_path": "./checkpoints/pixel_mean_flow/pMF-B-16.pt",
            "total_sampling_steps": 50,
            "cfg_omega": 3.0,
            "t_min": 0.1,
            "t_max": 0.8,
        },
        "rep_autoencoders": {
            "type": "rep_autoencoders",
            "config_path": "configs/generator/RAE/DiTDHXL-DINOv2-B.yaml",
            "total_sampling_steps": 100,
            "ode_solver": "euler",
        },
        "sit": {
            "type": "sit",
            "model_str": "SiT-B/2",
            "ckpt_path": "./checkpoints/SiT/d/SiT-B-2-256.pt",
            "total_sampling_steps": 50,
            "cfg_scale": 4.0,
            "ode_solver": "euler",
            "path_type": "Linear",
            "prediction": "velocity",
            "vae_model": "mse",
        },
    }

    if generator_type.lower() in defaults:
        return defaults[generator_type.lower()]
    else:
        raise ValueError(
            f"Unknown generator type: {generator_type}. "
            f"Available: {list(defaults.keys())}"
        )


def list_available_generators() -> dict:
    """
    List all available generators.

    Returns:
        Dictionary of generator names and their configurations
    """
    return {
        "pixel_mean_flow": {
            "alias": ["pmf", "pixelmeanflow"],
            "description": "Pixel-space diffusion using pmfDiT",
            "key_params": ["model_str", "ckpt_path", "cfg_omega"],
            "checkpoint": "./checkpoints/pixel_mean_flow/pMF-B-16.pt",
        },
        "rep_autoencoders": {
            "alias": ["rae", "rep_autoencoders"],
            "description": "Latent diffusion using RepAutoencoders",
            "key_params": ["config_path", "ode_solver"],
        },
        "sit": {
            "alias": ["SiT", "scalable_interpolant"],
            "description": "Latent diffusion using SiT (Scalable Interpolant Transformer)",
            "key_params": ["model_str", "ckpt_path", "cfg_scale", "ode_solver"],
            "models": ["SiT-XL/2", "SiT-L/4", "SiT-B/4", "SiT-B/2"],
            "checkpoint": "./checkpoints/SiT/d/SiT-B-2-256.pt",
        },
    }


# =============================================================================
# Context Helpers for resadv_flow
# =============================================================================

def prepare_generation_context(
    generator,
    labels: torch.Tensor = None,
    class_labels: list = None,
) -> Dict[str, Any]:
    """
    Prepare guidance context for different generator types.
    Uses the generator's prepare_imagenet_label_context method.

    Args:
        generator: Generator instance
        labels: Class labels tensor [B]
        class_labels: Alternative to labels, list of class indices

    Returns:
        Context dict for generator
    """
    # Convert to list for prepare_imagenet_label_context
    if labels is not None:
        label_list = labels.squeeze(-1).tolist()
        if isinstance(label_list, int):
            label_list = [label_list]
    elif class_labels is not None:
        label_list = class_labels
    else:
        raise ValueError("Either labels or class_labels must be provided")

    # Use generator's prepare_imagenet_label_context method
    if hasattr(generator, 'prepare_imagenet_label_context'):
        return generator.prepare_imagenet_label_context(label_list)

    # Fallback for generators without the method
    generator_class_name = generator.__class__.__name__

    if "PixelMeanFlow" in generator_class_name:
        return {"labels": torch.tensor(label_list)}
    elif "RepAutoencoders" in generator_class_name:
        return _prepare_rep_autoencoders_context_fallback(torch.tensor(label_list), generator)
    elif "SiT" in generator_class_name:
        return _prepare_sit_context_fallback(torch.tensor(label_list), generator)
    else:
        return {"labels": torch.tensor(label_list)}


def _prepare_rep_autoencoders_context_fallback(labels: torch.Tensor, generator) -> Dict[str, Any]:
    """Prepare context for RepAutoencoders (with CFG) - fallback."""
    device = generator.device if hasattr(generator, 'device') else labels.device
    num_classes = 1000

    y = labels.to(device)
    y_null = torch.tensor([num_classes], device=device).expand(len(labels))
    y = torch.cat([y, y_null], 0)

    # Get CFG config from generator
    guidance_scale = getattr(generator, 'cfg_scale', 1.0)
    t_min = getattr(generator, 't_min', 0.0)
    t_max = getattr(generator, 't_max', 1.0)

    if guidance_scale > 1.0:
        return dict(
            y=y,
            cfg_scale=guidance_scale,
            cfg_interval=(t_min, t_max)
        )
    else:
        return dict(y=y)


def _prepare_sit_context_fallback(labels: torch.Tensor, generator) -> Dict[str, Any]:
    """Prepare context for SiT (with CFG) - fallback."""
    device = generator.device if hasattr(generator, 'device') else labels.device
    batch_size = len(labels)

    # SiT uses y with null labels for CFG
    y_null = torch.tensor([1000] * batch_size, device=device)
    y = torch.cat([labels.to(device), y_null], 0)

    cfg_scale = getattr(generator, 'cfg_scale', 4.0)

    return dict(y=y, cfg_scale=cfg_scale)


# =============================================================================
# Test / Demo
# =============================================================================

if __name__ == "__main__":
    print("Testing Generator Builder Factory...")
    print()

    # List available generators
    generators = list_available_generators()
    for name, info in generators.items():
        print(f"{name}:")
        print(f"  Alias: {info['alias']}")
        print(f"  Description: {info['description']}")
        print(f"  Key params: {info['key_params']}")
        if 'checkpoint' in info:
            print(f"  Default checkpoint: {info['checkpoint']}")
        print()

    # Test building generators (config only, no actual loading)
    print("Testing config generation...")

    for name in generators.keys():
        config = get_default_config(name)
        print(f"  {name}: {config.get('type')}")
        # Don't actually build - may require large downloads
        # gen = build_generator(config)

    print()
    print("Done!")
