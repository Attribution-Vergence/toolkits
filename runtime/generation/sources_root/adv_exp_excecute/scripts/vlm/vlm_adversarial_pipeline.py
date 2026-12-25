#!/usr/bin/env python3
"""
VLM Adversarial Attack Pipeline

Generate adversarial examples for vision-language models.
Save outputs in the format expected by SweepAdversarialDatasetAdapter.

Usage:
    python vlm_adversarial_pipeline.py --image_ids 281,282 --victim clip --generator sit

Date: 2026-05-12
"""

import argparse
import os
import sys
from pathlib import Path
from typing import List, Optional, Dict, Any

import torch
import numpy as np
from PIL import Image
import torchvision

# Add paths
sys.path.append(".")
sys.path.append("../")
sys.path.append("../../")

from adv_exp_excecute.factory.vlm_attack_targets import (
    build_vlm_victim_descriptor,
    build_context,
    build_vlm_attack_target,
)
from adv_exp_excecute.factory.generators_builder import build_generator
from adv_exp import ExperimentRecorder
from mf_adv.model_flow import mf_pgd

# Import ImageNet labels
try:
    from adv_exp.imagenet_label import refined_Label
except ImportError:
    from mf_adv.evaluation.imagenet_label import refined_Label


# =============================================================================
# Configuration
# =============================================================================

IMAGENETTE_CLASS_IDS = [0, 217, 482, 491, 497, 566, 569, 571, 574, 701]

# Generator configurations


GENERATOR_CONFIGS = {
    "pixel_mean_flow": {
        "type": "pixel_mean_flow",
        "model_str": "pmfDiT_L_16",
        "ckpt_path": "sources_root/pixel_mean_flow/assets/pMF-L-16.pt",
        "cfg_omega": 3.0,
        "total_sampling_steps": 50,
    },
    "rep_autoencoders": {
        "type": "rep_autoencoders",
        "config_path": "configs/generator/RAE/DiTDHXL-DINOv2-B.yaml",
        "total_sampling_steps": 50,
        "ode_solver": "euler",
    },
    "sit": {
        "type": "sit",
        "model_str": "SiT-L/2",
        "ckpt_path": "./checkpoints/SiT/d/SiT-L-2-256.pt",
        "total_sampling_steps": 50,
        "cfg_scale": 4.0,
        "ode_solver": "euler",
        "path_type": "Linear",
        "prediction": "velocity",
        "vae_model": "mse",
    },
}

# =============================================================================
# VLM Attack Functions
# =============================================================================

def build_vlm_victim(
    victim_type: str,
    device: str,
    attack_type: str = "similarity_margin",
):
    """
    Build a victim descriptor for a vision-language model.

    Args:
        victim_type: Model identifier, such as "clip" or "convnext_large_d".
        device: Execution device.
        attack_type: Attack objective.

    Returns:
        A (task, victim) pair.
    """
    if victim_type == "clip" or victim_type == "clip_vit_b_32":
        from surrogate_models.vlm_model_loader import load_clip_vlm
        # return_logits=False returns CLIPWrapper directly (has encode_image/encode_text)
        clip = load_clip_vlm("ViT-B/32", device=device, return_logits=False)
        from surrogate_models.task_wrapper import FeatureExtractionTask
        task = FeatureExtractionTask(clip)
    elif victim_type in ("clip_vit_l_14", "cliplarge", "clip_l"):
        from surrogate_models.vlm_model_loader import load_clip_vlm
        # return_logits=False returns CLIPWrapper directly
        clip = load_clip_vlm("ViT-L/14", device=device, return_logits=False)
        from surrogate_models.task_wrapper import FeatureExtractionTask
        task = FeatureExtractionTask(clip)
    elif victim_type == "convnext_large_d":
        from surrogate_models.openclip_loader import OpenCLIPWrapper
        clip = OpenCLIPWrapper("convnext_large_d", pretrained="laion2b_s26b_b102k_augreg", device=device)
        from surrogate_models.task_wrapper import FeatureExtractionTask
        task = FeatureExtractionTask(clip)
    else:
        raise ValueError(f"Unknown victim type: {victim_type}")

    victim = build_vlm_victim_descriptor(
        task=task,
        attack_type=attack_type,
    )

    return task, victim


def compute_attack_loss(
    victim,
    clean_latents: torch.Tensor,
    adv_latents: torch.Tensor,
    context: Dict[str, Any],
    generator,
) -> torch.Tensor:
    """
    Compute the attack loss.

    Args:
        victim: VLMVictimDescriptor
        clean_latents: Clean latents [1, C, H, W].
        adv_latents: Perturbed latents [1, C, H, W].
        context: Attack context, including text embeddings.
        generator: Generator that decodes the latents.

    Returns:
        The scalar loss.
    """
    # Decode latents to images
    with torch.no_grad():
        clean_img = generator.decode(clean_latents)
        adv_img = generator.decode(adv_latents)

    # Rescale to [0, 1] if needed.
    if clean_img.max() > 1.0:
        clean_img = clean_img / 255.0 if clean_img.max() > 1 else clean_img
        adv_img = adv_img / 255.0 if adv_img.max() > 1 else adv_img

    # Extract image features.
    clean_features = victim.get_result(clean_img)
    adv_features = victim.get_result(adv_img)

    # Supply clean features for cosine_dist and l2_dist.
    context_with_clean = context.copy()
    context_with_clean["clean_features"] = clean_features

    # Compute the attack loss.
    _, loss = victim.get_results_loss(adv_img, context_with_clean)

    return loss


# =============================================================================
# Context Preparation
# =============================================================================

def prepare_context(
    task,
    labels: torch.Tensor,
    class_names: List[str],
    device: str,
    target_prompts: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """
    Build the attack context for a vision-language model.

    Args:
        task: FeatureExtractionTask
        labels: Class indices [B].
        class_names: List of class names.
        device: Execution device.
        target_prompts: Optional prompts for targeted attacks.

    Returns:
        A dictionary of attack inputs.
    """
    # The context builder calls task.extract_language_feature() for text embeddings.
    context = build_context(
        task=task,
        labels=labels,
        class_names=class_names,
        target_prompts=target_prompts,
        detach_text=True,  # Keep text embeddings fixed.
    )

    return context


def prepare_generator_context(
    generator,
    generator_type: str,
    labels: torch.Tensor,
    class_names: List[str],
    device: str,
) -> Any:
    """
    Prepare class conditioning for the flow matching generator.

    Args:
        generator: Generator instance.
        generator_type: Generator family.
        labels: Class indices.
        class_names: Class names.
        device: Execution device.

    Returns:
        The conditioning context for this generator.
    """
    label_list = labels.squeeze(-1).tolist()
    if isinstance(label_list, int):
        label_list = [label_list]
    return generator.prepare_imagenet_label_context(label_list)


# =============================================================================
# Attack Loop
# =============================================================================

def run_vlm_adversarial_attack(
    image_ids: List[int],
    generator_config: Dict[str, Any],
    victim_type: str = "clip",
    attack_type: str = "similarity_margin",
    target_prompts: Optional[List[str]] = None,
    budget_all: float = 24.0,
    steps: int = 10,
    step_size: float = 4.0,
    beta: float = 0.5,
    timestep_add_perturb: float = 0.75,
    residual_approx_step: int = 3,
    num_samples_per_class: int = 1,
    device: str = "cuda",
    recorder=None,
    verbose: bool = True,
    seed: int = 0,
    skip_existing: bool = False,
):
    """
    Run the attack on a vision-language model.

    Args:
        image_ids: List of ImageNet class IDs.
        generator_config: Generator configuration.
        victim_type: Vision-language model identifier.
        attack_type: Attack objective.
        target_prompts: Text prompts for targeted attacks.
        budget_all: Perturbation budget in generator space.
        steps: Number of optimization steps.
        step_size: Step size as a fraction of the budget.
        beta: Momentum coefficient.
        num_samples_per_class: Number of samples per class.
        device: Execution device.
        recorder: ExperimentRecorder
        verbose: Print progress.
        seed: Random seed.
    """
    device = torch.device(device if torch.cuda.is_available() else "cpu")

    if verbose:
        print("=" * 60)
        print("VLM Adversarial Attack Pipeline")
        print("=" * 60)
        print(f"Image IDs: {image_ids}")
        print(f"Generator: {generator_config.get('type', 'unknown')}")
        print(f"Victim: {victim_type}")
        print(f"Attack: {attack_type}")
        print(f"Budget: {budget_all}")
        print("=" * 60)

    # Step 1: Build Generator
    if verbose:
        print("\n[1/4] Initializing generator...")

    generator = build_generator(generator_config, device=str(device))
    generator_type = generator.__class__.__name__

    if verbose:
        print(f"   Generator: {generator_type}")

    # Step 2: Build VLM Victim
    if verbose:
        print("\n[2/4] Initializing VLM VictimDescriptor...")

    task, victim = build_vlm_victim(victim_type, str(device), attack_type)

    if verbose:
        print(f"   Task: {type(task).__name__}")
        print(f"   Victim: {type(victim).__name__}")
        print(f"   Attack: {attack_type}")

    # Step 3: Prepare output directories
    assert recorder is not None, "recorder is required"
    output_dir = recorder.get_path("dataset")
    adversarial_dir = recorder.get_path("dataset", "adversarial")
    clean_dir = recorder.get_path("dataset", "clean")

    # Create label file
    label_file_path = os.path.join(output_dir, "labels.txt")
    label_file = open(label_file_path, "w")
    label_file.write("# filename,label_id,class_name\n")

    if verbose:
        print(f"\n[3/4] Running attack...")
        print(f"   Output: {output_dir}")

    results = []

    for img_id in image_ids:
        class_name = refined_Label[img_id]
        if verbose:
            print(f"\n   Processing class {img_id}: {class_name}")

        # Prepare class names for all samples in this class
        class_names = [refined_Label[i] for i in image_ids]

        # Local index within this batch (for text_embeddings indexing)
        local_idx = image_ids.index(img_id)
        print("local_idx", local_idx)

        # Label tensor - use local_idx for text_embeddings indexing
        label = torch.tensor([local_idx], dtype=torch.long, device=device)
        label_imgid = torch.tensor([img_id], dtype=torch.long, device=device)

        # Build context for this sample
        # context = prepare_context(
        #     task=task,
        #     labels=label,
        #     class_names=class_names,
        #     device=str(device),
        #     target_prompts=target_prompts,
        # )

        # Get generator context
        gen_context = prepare_generator_context(
            generator, generator_type, label_imgid, class_names, str(device)
        )

        for sample_idx in range(num_samples_per_class):
            current_seed = seed + sample_idx if seed is not None else sample_idx

            class_name_safe = class_name.replace(' ', '_')
            filename_prefix = f"{img_id}_{class_name_safe}_s{sample_idx}"
            adv_path = os.path.join(adversarial_dir, f"{filename_prefix}_adv.png")
            clean_path = os.path.join(clean_dir, f"{filename_prefix}_clean.png")

            if skip_existing and os.path.exists(adv_path) and os.path.exists(clean_path):
                if verbose:
                    print(f"      Sample {sample_idx+1}/{num_samples_per_class} already exists, skipping generation.")
                
                # Write to label file
                label_file.write(f"{filename_prefix}_adv.png,{img_id},{class_name}\n")
                label_file.write(f"{filename_prefix}_clean.png,{img_id},{class_name}\n")
                
                # Check for existing intermediate step files and write to label file if found
                step_idx = 0
                while True:
                    step_dir = os.path.join(output_dir, f"adversarial_step{step_idx}")
                    step_file = os.path.join(step_dir, f"{filename_prefix}_step{step_idx}.png")
                    if os.path.exists(step_file):
                        label_file.write(f"{filename_prefix}_step{step_idx}.png,{img_id},{class_name}\n")
                        step_idx += 1
                    else:
                        break

                results.append({
                    "image_id": img_id,
                    "sample_idx": sample_idx,
                    "class_name": class_name,
                    "success": True,
                })
                continue

            try:
                # Generate initial latents
                if hasattr(generator, 'generate_initial_latents'):
                    clean_latents = generator.generate_initial_latents(1, seed=current_seed)
                else:
                    # For SD
                    latents_shape = (
                        1,
                        generator.pipeline.unet.config.in_channels,
                        64, 64,
                    )
                    clean_latents = torch.randn(latents_shape, device=device)

                # Clone for adversarial (not needed for mf_pgd, but kept for clarity)
                adv_latents = clean_latents.clone().detach()

                # Build VLM context with text_embeddings and clean_features
                context_vlm = build_context(
                    task=task,
                    labels=label,  # local index
                    class_names=class_names,
                    detach_text=True,
                )
                # Add clean_features for cosine_dist, l2_dist attacks
                with torch.no_grad():
                    clean_img_for_features = generator.decode(clean_latents)
                    clean_features = victim.get_result(clean_img_for_features)
                context_vlm["clean_features"] = clean_features

                # Call mf_pgd with beta parameter
                ret = mf_pgd(
                    latents=clean_latents,
                    guidance_context=gen_context,
                    generation_descriptor=generator,
                    victim_descriptor=victim,
                    budget_all=budget_all,
                    step_size=step_size,
                    steps=steps,
                    beta=beta,
                    timestep_add_perturb=timestep_add_perturb,
                    residual_approx_step=residual_approx_step,
                    context_victim=context_vlm,
                    verbose=False,
                    return_intermediate = True
                )
                latents_adv, latents_exemplar, intermediate_latents = ret[0], ret[1], ret[2]

                # Decode final results
                
                with torch.inference_mode():
                    if hasattr(generator, 'decode'):
                        adv_image = generator.decode(latents_adv)
                        clean_image = generator.decode(latents_exemplar)
                        intermediate_samples = [generator.decode(l) for l in intermediate_latents] if intermediate_latents is not None else None
                    else:
                        raise Exception("Unsupported")

                # Clamp to [0, 1]
                # clean_img = clean_img.clamp(0, 1)
                # adv_img = adv_img.clamp(0, 1)

                # # Save
                # save_adversarial(
                #     adv_img, clean_img, img_id, class_name,
                #     adversarial_dir, clean_dir, sample_idx, label_file
                # )

                save_adversarial(adv_image, clean_image, img_id, class_name, adversarial_dir, clean_dir, sample_idx=sample_idx, label_file=label_file)

                save_intermediate_samples(intermediate_samples, img_id, class_name, sample_idx, output_dir, label_file)

                results.append({
                    "image_id": img_id,
                    "sample_idx": sample_idx,
                    "class_name": class_name,
                    "success": True,
                })

                if verbose:
                    print(f"      Sample {sample_idx+1}/{num_samples_per_class} done")

            except Exception as e:
                import traceback
                if verbose:
                    print(f"      Error: {e}")
                    traceback.print_exc()
                results.append({
                    "image_id": img_id,
                    "sample_idx": sample_idx,
                    "class_name": class_name,
                    "success": False,
                    "error": str(e),
                })

    # Close label file
    label_file.close()

    # Step 4: Summary
    if verbose:
        print("\n[4/4] Summary")
        print("=" * 60)
        success_count = sum(1 for r in results if r["success"])
        print(f"Total: {len(results)}")
        print(f"Success: {success_count}")
        print(f"Failed: {len(results) - success_count}")
        print("=" * 60)

    return results


def save_adversarial(
    adv_img, clean_img, image_id, class_name,
    adversarial_dir, clean_dir, sample_idx, label_file
):
    """Save paired adversarial and clean images for SweepAdversarialDatasetAdapter."""
    class_name_safe = class_name.replace(' ', '_')
    filename_prefix = f"{image_id}_{class_name_safe}_s{sample_idx}"

    # Save adversarial
    adv_pil = torchvision.transforms.ToPILImage()(adv_img[0].cpu())
    adv_path = os.path.join(adversarial_dir, f"{filename_prefix}_adv.png")
    adv_pil.save(adv_path)

    # Save clean
    clean_pil = torchvision.transforms.ToPILImage()(clean_img[0].cpu())
    clean_path = os.path.join(clean_dir, f"{filename_prefix}_clean.png")
    clean_pil.save(clean_path)

    # Write to label file
    label_file.write(f"{filename_prefix}_adv.png,{image_id},{class_name}\n")
    label_file.write(f"{filename_prefix}_clean.png,{image_id},{class_name}\n")

def save_intermediate_samples(
    intermediate_samples,
    image_id,
    class_name,
    sample_idx,
    output_dir,
    label_file=None
):
    """Save intermediate step images to adversarial_step{x}/ folders."""
    import torchvision

    class_name_safe = class_name.replace(' ', '_')
    filename_prefix = f"{image_id}_{class_name_safe}_s{sample_idx}"
    for step_idx, img in enumerate(intermediate_samples):
        img = img.clamp(0, 1)
        step_dir = os.path.join(output_dir, f"adversarial_step{step_idx}")
        os.makedirs(step_dir, exist_ok=True)
        pil_img = torchvision.transforms.ToPILImage()(img[0].cpu())
        pil_img.save(os.path.join(step_dir, f"{filename_prefix}_step{step_idx}.png"))

        if label_file is not None:
            label_file.write(f"{filename_prefix}_step{step_idx}.png,{image_id},{class_name}\n")

# =============================================================================
# CLI
# =============================================================================

def main():
    parser = argparse.ArgumentParser(description="VLM Adversarial Attack Pipeline")

    # Image IDs
    parser.add_argument("--image_ids", type=str, default="281",
                        help="Comma-separated ImageNet class IDs")
    parser.add_argument("--imagenette", action="store_true",
                        help="Use ImageNette class IDs")

    # Generator
    parser.add_argument("--generator", type=str, default="sit",
                        choices=list(GENERATOR_CONFIGS.keys()))
    parser.add_argument("--total_steps", type=int, default=50)

    # Victim
    parser.add_argument("--victim", type=str, default="clip",
                        choices=["clip", "clip_vit_b_32", "clip_vit_l_14", "convnext_large_d", "cliplarge"])

    # Attack
    parser.add_argument("--attack", type=str, default="similarity_margin",
                        choices=[
                            "original_sim_min",
                            "max_other_sim",
                            "similarity_margin",
                            "entropy_max",
                            "cosine_dist",
                            "l2_dist",
                            "targeted_directional",
                            "targeted_with_orig",
                            "target_l2_dist",
                        ])

    # Attack params
    parser.add_argument("--budget", type=float, default=24.0)
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--step_size", type=float, default=4.0)
    parser.add_argument("--beta", type=float, default=0.5)
    parser.add_argument("--timestep_add_perturb", type=float, default=0.75)
    parser.add_argument("--n_samples", type=int, default=1)

    # Output
    parser.add_argument("--project_name", type=str, default="mf_adv")
    parser.add_argument("--experiment_type", type=str, default="vlm_attack")
    parser.add_argument("--experiment_id", type=str, default=None)
    parser.add_argument("--log_root", type=str, default="logs")
    parser.add_argument("--k", "--residual_approx_step", dest="residual_approx_step", type=int, default=5)


    # Device
    parser.add_argument("--device", type=str, default="cuda")

    # Skip existing flag
    parser.add_argument("--skip_existing", action="store_true",
                        help="Skip generating if output images already exist")

    args = parser.parse_args()

    # Parse image IDs
    if args.imagenette:
        image_ids = IMAGENETTE_CLASS_IDS
    else:
        image_ids = [int(x.strip()) for x in args.image_ids.split(",")]

    # Generator config
    generator_config = GENERATOR_CONFIGS[args.generator].copy()
    generator_config["total_sampling_steps"] = args.total_steps

    # Experiment ID
    if args.experiment_id is None:
        from datetime import datetime
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        args.experiment_id = f"vlm_{args.victim}_{args.generator}_{args.attack}_{timestamp}"

    # Build experiment config
    experiment_config = {
        "generator": generator_config,
        "victim": {
            "type": args.victim,
            "attack": args.attack,
        },
        "attack": {
            "attack_type": args.attack,
            "budget_all": args.budget,
            "steps": args.steps,
            "step_size": args.step_size,
            "beta": args.beta,
            "timestep_add_perturb": args.timestep_add_perturb,
            "residual_approx_step": args.residual_approx_step,
            "num_samples_per_class": args.n_samples,
        },
        "image_ids": image_ids,
        "num_samples_per_class": args.n_samples,
    }

    # Recorder
    recorder = ExperimentRecorder(
        project_name=args.project_name,
        experiment_type=args.experiment_type,
        experiment_id=args.experiment_id,
        log_root=args.log_root,
        enable_config=True,
        enable_source_backup=False,
        enable_dataset_registration=True,
        config=experiment_config,
    )

    print(f"\n[Recorder] Experiment: {recorder.path}")

    # Run attack
    results = run_vlm_adversarial_attack(
        image_ids=image_ids,
        generator_config=generator_config,
        victim_type=args.victim,
        attack_type=args.attack,
        budget_all=args.budget,
        steps=args.steps,
        step_size=args.step_size,
        beta=args.beta,
        timestep_add_perturb=args.timestep_add_perturb,
        num_samples_per_class=args.n_samples,
        device=args.device,
        recorder=recorder,
        verbose=True,
        residual_approx_step=args.residual_approx_step,
        skip_existing=args.skip_existing,
    )

    # Register dataset
    success_count = sum(1 for r in results if r["success"])
    dataset_path = recorder.get_path("dataset")
    recorder.register_dataset(
        dataset_name="adversarial_examples",
        dataset_path=dataset_path,
        statistics={
            "num_classes": len(image_ids),
            "num_samples_per_class": args.n_samples,
            "total_samples": len(image_ids) * args.n_samples,
            "success_count": success_count,
        },
        metadata={
            "generator": args.generator,
            "victim": args.victim,
            "attack": args.attack,
            "budget": args.budget,
        },
    )

    print(f"\n[Recorder] Dataset: {dataset_path}")
    if success_count != len(image_ids) * args.n_samples:
        raise RuntimeError("Incomplete image generation. See sample errors above.")


if __name__ == "__main__":
    main()
