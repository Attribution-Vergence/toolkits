# This implementation draws on the NeurIPS 2025 paper
# "Exploring Semantic-constrained Adversarial Example with Instruction
# Uncertainty Reduction" by Hu et al. and the accompanying SemanticAE codebase:
# https://github.com/lsyycf/SemanticAE
#
# Our extension also returns the clean and adversarial endpoints together
# with intermediate states when mf_pgd is called with return_intermediate=True.
# It samples the Euclidean geodesic between the two states at injection time
# and transports each sample through the remaining generative flow.

import math
import random
from abc import ABC, abstractmethod
from typing import Tuple, Callable

import numpy
import torch
import torchvision

from mf_adv.cfg_mode import CFGMode


def unpack_latents(result, cfg_mode: CFGMode):
    """Unpack latents from one_step or sketch_step according to the CFG layout."""
    if isinstance(result, tuple):
        latents = result[0]
    else:
        latents = result

    if cfg_mode == CFGMode.STACKED:
        latents, _ = latents.chunk(2, dim=0)
    return latents


def compute_delta(latents_adv, latents, cfg_mode: CFGMode):
    """Compute the L2 perturbation norm for the current CFG layout."""
    if cfg_mode == CFGMode.STACKED:
        return torch.norm(latents_adv[:-1] - latents[:-1], p=2)
    else:
        return torch.norm(latents_adv - latents, p=2)


class VictimDescriptor(ABC):
    @abstractmethod
    def get_results_loss(self, model_input, context: dict, result_differentiable=False, loss_differentiable=False,
                         update_context=False) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        return result (model output) and loss (Typical Attack Loss)
        context: dictionary data describing the historical direction
        @param result_differentiable: whether result is differentiable on model_input
        @param grad_differentiable: whether loss is differentiable on model_input
        """
        pass

    @abstractmethod
    def get_result(self, model_input):
        """
        return results
        """
        pass

    def __call__(self, data):
        return self.get_result(data)

    @abstractmethod
    def attack_judge(self, results, context) -> torch.Tensor:
        """
        return the attack success judge of the results.
        return: ASR, float tensor [B, ] in [0.0, 1.0]
        """
        pass




class GeneratorDescriptor(ABC):
    """
    Abstract generator descriptor for diffusion models.

    Supported generators:
    - RepAutoencodersGenerator: latent space diffusion (STACKED CFG)
    - PixelMeanFlowGenerator: pixel space diffusion (INTERNAL CFG)
    - SiTGenerator: latent space diffusion (STACKED CFG)

    All timestep range: 1.0 → 0 (noise to data)
    """

    @abstractmethod
    def one_step(self, latents: torch.Tensor, cur_step: float, guidance_context: dict) -> torch.Tensor:
        """
        Perform one step of denoising sampling.

        Args:
            latents: Current latent tensor, shape depends on CFG mode:
                - STACKED: [2B, C, H, W] (doubled)
                - INTERNAL: [B, C, H, W]
            cur_step: Current timestep, range [0, 1.0], decreasing from 1.0 to 0
            guidance_context: Guidance context containing:
                - 'y': class labels (STACKED: doubled labels)
                - 'cfg_scale': CFG strength (optional)
                - 'labels': labels (INTERNAL mode, some generators)

        Returns:
            Next timestep latents, same shape as input

        Note:
            - STACKED mode: input/output are doubled, caller handles this
            - INTERNAL mode: generator handles CFG internally, batch size consistent
        """
        pass

    @abstractmethod
    def sketch_step(
        self,
        latents: torch.Tensor,
        cur_t: float,
        num_step: int,
        guidance_context: dict,
        differentiable: bool = True,
        target_t: float = 0.0
    ) -> torch.Tensor:
        """
        Perform sketch step (jump sampling).

        Jump from current timestep cur_t to target_t with num_step steps.
        Can be used for fast preview or speculative decoding.

        Args:
            latents: Current latent tensor
            cur_t: Starting timestep, range [0, 1.0]
            num_step: Number of jump steps (skip steps = cur_t - target_t)
            guidance_context: Guidance context (same as one_step)
            differentiable: Whether to return differentiable latents
            target_t: Target timestep, default 0.0 (full image generation)

        Returns:
            Latents at target_t (typically x_0 or close to x_0)
            - STACKED: returns doubled latents, caller needs to chunk
            - INTERNAL: returns original batch size
        """
        pass

    @abstractmethod
    def decode(self, latents: torch.Tensor, differentiable: bool = True) -> torch.Tensor:
        """
        Decode latent to image.

        Args:
            latents: Latent tensor, first dim MUST be batch size [B, C, H, W]
                - For STACKED mode: caller MUST chunk(2, dim=0) BEFORE calling decode
                  (i.e., pass only [B, C, H, W], not [2B, C, H, W])
                - For INTERNAL mode: pass [B, C, H, W] directly
            differentiable: Whether to be differentiable (affects torch.no_grad)

        Returns:
            Normalized image tensor [B, 3, H, W], range [0, 1]
        """
        pass

    @abstractmethod
    def get_total_inference_step(self) -> int:
        """
        Get total inference steps.

        Returns:
            Total sampling steps (e.g., 50, 100)
        """
        pass

    @property
    @abstractmethod
    def cfg_mode(self) -> CFGMode:
        """
        Return CFG handling mode.

        STACKED: Input/output are doubled (e.g., RAE, SiT)
            - Caller must double input beforehand
            - Output needs chunk(2, dim=0) to take first half
            - generate_initial_latents() should return doubled latents

        INTERNAL: CFG handled internally (e.g., SD, PixelMeanFlow)
            - Input/output batch size consistent
            - generate_initial_latents() returns original batch size
        """
        pass

    @abstractmethod
    def prepare_imagenet_label_context(self, labels) -> dict:
        """
        Prepare ImageNet label context for generation.

        Args:
            labels: ImageNet labels, can be list[int] or torch.Tensor

        Returns:
            context: Dict containing guidance info, format varies by CFG mode:
                - STACKED: {'y': tensor([labels..., null_labels...]), 'cfg_scale': float}
                - INTERNAL: {'labels': tensor([labels...])}
        """
        pass

    @abstractmethod
    def generate_initial_latents(self, batch_size: int, seed: int = None) -> torch.Tensor:
        """
        Generate initial noise latents.

        Args:
            batch_size: Batch size
            seed: Random seed (optional)

        Returns:
            Initial noise latents: [batch_size, C, H, W]
        """
        pass

    @abstractmethod
    def encode(self, images: torch.Tensor, differentiable: bool = False) -> torch.Tensor:
        """
        Encode images to latent representation.

        Args:
            images: Input images [B, 3, H, W], range [0, 1]
            differentiable: Whether the encoding should be differentiable

        Returns:
            Latent tensor [B, C, H', W']
        """
        pass

    @abstractmethod
    def get_velocity_field(self, latents: torch.Tensor, t: float, guidance_context: dict) -> torch.Tensor:
        """
        Get velocity field at given latents and time t.

        This is used for inversion and analysis of the flow.
        For Flow Matching models, the velocity field is:
            v_t(x, t) = dx/dt

        Args:
            latents: Current latents [B, C, H, W]
            t: Current timestep in [0, 1.0]
            guidance_context: Guidance context

        Returns:
            Velocity tensor same shape as latents
        """
        pass



# =============================================================================
# Flow Matching Inversion Methods
# =============================================================================

from functools import partial


def invert_latents(latents, generation_descriptor: GeneratorDescriptor,
                  guidance_context: dict, T: float = 1.0,
                  num_inference_steps: int = 50,
                  ode_solver: str = "euler", cfg_mode: CFGMode = None) -> torch.Tensor:
    """
    Invert latents from noise (t=T) to data (t=0.0) using Flow Matching ODE.

    For Flow Matching models, the forward process is:
        x_t = (1-t) * x_0 + t * z
    The velocity field v_t(x, t) models dx/dt.

    Inversion integrates from t=T (noise) to t=0.0 (data):
        dx/dt = -v_t(x, t_normalized) where t_normalized = t/T

    Args:
        latents: Initial noise latents at time T [B, C, H, W]
        generation_descriptor: Generator implementing get_ode_drift
        guidance_context: Guidance context
        T: Starting time for inversion (default 1.0, range [0.0, 1.0])
        num_inference_steps: Number of inversion steps
        ode_solver: ODE solver ('euler', 'heun', 'rk4')
        cfg_mode: CFG mode (auto-detected if None)

    Returns:
        Inverted latents at time 0.0 (approximating x_0)
    """
    from mf_adv.ode_solvers import get_sampling_function

    # Auto-detect cfg_mode
    if cfg_mode is None:
        cfg_mode = generation_descriptor.cfg_mode

    # Handle STACKED mode
    if cfg_mode == CFGMode.STACKED:
        latents = torch.cat([latents, latents], dim=0)

    def inverted_drift(x, t):
        """Inverted drift: reverse time direction"""
        # t goes from T to 0, normalize to [0,1] for velocity field
        t_normalized = t / T if T > 0 else 0
        return -generation_descriptor.get_ode_drift(x, t_normalized, guidance_context)

    # Integrate from t=T to t=0.0
    dt = -T / num_inference_steps  # negative: T → 0
    x = latents
    solver_fn = get_sampling_function(ode_solver)

    for i in range(num_inference_steps):
        t = T + i * dt  # starts at T, ends at 0
        x = solver_fn(inverted_drift, x, t, dt)

    # Handle STACKED mode - take first half
    if cfg_mode == CFGMode.STACKED:
        x = unpack_latents(x, cfg_mode)

    return x


def get_velocity_estimate(latents, generation_descriptor: GeneratorDescriptor,
                          guidance_context: dict, t: float = 1.0,
                          dt: float = 0.01) -> torch.Tensor:
    """
    Estimate velocity field using sketch_step as variable-dt estimator.

    Uses sketch_step to estimate where the ODE would go with different
    time steps, then computes velocity as the difference.

    Args:
        latents: Current latents [B, C, H, W]
        generation_descriptor: Generator
        guidance_context: Guidance context
        t: Current timestep
        dt: Time step for velocity estimation

    Returns:
        Velocity estimate [B, C, H, W]
    """
    # Get latents after small integration step
    latents_plus = generation_descriptor.sketch_step(
        latents, t, num_step=1, guidance_context=guidance_context,
        differentiable=True, target_t=max(0.0, t - dt)
    )

    # Handle CFG mode
    cfg_mode = generation_descriptor.cfg_mode
    latents_plus = unpack_latents(latents_plus, cfg_mode)

    # Velocity = (x_{t-dt} - x_t) / dt (approximation)
    velocity = (latents_plus - latents) / dt

    return velocity


def forward_sample(latents, generation_descriptor: GeneratorDescriptor,
                   guidance_context: dict, T: float = 1.0,
                   num_inference_steps: int = 50,
                   ode_solver: str = "euler", cfg_mode: CFGMode = None) -> torch.Tensor:
    """
    Forward sample from data (t=0.0) to intermediate time t=T.

    This is the opposite of inversion - going from clean data towards noise.
    Useful for computing trajectories and analysis.

    Args:
        latents: Initial data latents at t=0.0 [B, C, H, W]
        generation_descriptor: Generator
        guidance_context: Guidance context
        T: Target time (default 1.0, range [0.0, 1.0])
        num_inference_steps: Number of forward steps
        ode_solver: ODE solver
        cfg_mode: CFG mode

    Returns:
        Noisy latents at time T
    """
    from mf_adv.ode_solvers import get_sampling_function

    if cfg_mode is None:
        cfg_mode = generation_descriptor.cfg_mode

    if cfg_mode == CFGMode.STACKED:
        latents = torch.cat([latents, latents], dim=0)

    drift_func = partial(generation_descriptor.get_ode_drift, context=guidance_context)

    dt = T / num_inference_steps
    x = latents
    solver_fn = get_sampling_function(ode_solver)

    for i in range(num_inference_steps):
        t = i * dt  # starts at 0.0, ends at T
        x = solver_fn(drift_func, x, t, dt)

    if cfg_mode == CFGMode.STACKED:
        x = unpack_latents(x, cfg_mode)

    return x


def resadv_flow_partial_inversion(
    clean_latents: torch.Tensor,
    evasion_label: torch.Tensor,
    generation_descriptor: GeneratorDescriptor,
    victim_descriptor: VictimDescriptor,
    T: float = 0.5,
    budget_all: float = 10.0,
    num_steps: int = 50,
    step_size: float = 1.0,
    beta: float = 0.5,
    ode_solver: str = "euler",
    num_inference_steps: int = 50,
    verbose: bool = True
):
    """
    Attack via partial inversion (clean -> T -> optimize -> 0).

    Flow:
    1. clean_latents (t=0) → forward_sample(clean_latents, T) = noise_T
    2. Initialize adv_noise_T = noise_T + perturbation
    3. Optimization loop (PGD-style on noise space):
       - invert_latents(adv_noise_T, T) → adv_image_t0
       - victim attack: compute loss on adv_image_t0
       - gradient w.r.t. adv_noise_T
       - update adv_noise_T with momentum + clipping
    4. Final: invert_latents(adv_noise_T, T) → adversarial_clean

    Args:
        clean_latents: Clean sample latents at t=0 [B, C, H, W]
        evasion_label: Target label for attack
        generation_descriptor: Generator implementing get_ode_drift
        victim_descriptor: Victim model for attack
        T: Inversion time (noise level, 0.0=clean, 1.0=noise)
        budget_all: Perturbation budget (L2)
        num_steps: Number of PGD optimization steps
        step_size: Step size for PGD update
        beta: Momentum coefficient
        ode_solver: ODE solver for forward/inverse
        num_inference_steps: Steps for forward/inverse integration
        verbose: Print progress

    Returns:
        Tuple of (adversarial_clean_latents, clean_latents)
    """
    cfg_mode = generation_descriptor.cfg_mode

    # Step 1: Convert clean to noise at time T
    # forward_sample goes from t=0 to t=T (data to noise)
    noise_T = forward_sample(
        clean_latents, generation_descriptor,
        guidance_context=None, T=T,
        num_inference_steps=num_inference_steps, ode_solver=ode_solver
    )

    # Handle STACKED mode
    if cfg_mode == CFGMode.STACKED:
        noise_T = torch.cat([noise_T, noise_T], dim=0)

    # Step 2: Initialize adversarial noise
    adv_noise_T = noise_T.clone()
    noise_T_orig = noise_T.clone()
    v_inner = None
    context_victim = {"target_label": evasion_label}

    if verbose:
        print(f"[Partial Inversion Attack] T={T}, budget={budget_all}, steps={num_steps}")

    # Step 3: PGD optimization on noise space
    for i in range(num_steps):
        with torch.enable_grad():
            # Invert noise to image at t=0
            adv_image = invert_latents(
                adv_noise_T, generation_descriptor,
                guidance_context=None, T=T,
                num_inference_steps=num_inference_steps,
                ode_solver=ode_solver
            )

            # Get victim loss
            results, loss = victim_descriptor.get_results_loss(
                adv_image, context_victim,
                result_differentiable=False, update_context=True
            )

            asr_judge = victim_descriptor.attack_judge(results.detach(), context_victim)
            mxlb = torch.argmax(results, dim=-1)

            if verbose and (i == 0 or i == num_steps - 1 or (i + 1) % 10 == 0):
                print(f"  Iter {i}: ASR={1 - asr_judge:.4f}, loss={loss.item():.4f}, label={int(mxlb)}")

            # Compute gradient w.r.t. adv_noise_T
            gradient = torch.autograd.grad(
                loss, adv_noise_T, create_graph=False, retain_graph=False
            )[0].detach()

            # Momentum
            if v_inner is None:
                v_inner = gradient
            else:
                v_inner = beta * v_inner + (1 - beta) * gradient

            del loss, results, adv_image, gradient

        # Update adversarial noise with momentum
        adv_noise_T = adv_noise_T.detach() + rescale_latents(step_size, v_inner.detach().to(adv_noise_T))

        # Clip to budget
        adv_noise_T, delta = clip_latents_adv(budget_all, noise_T_orig, adv_noise_T, cfg_mode=cfg_mode)

        if verbose and (i + 1) % 10 == 0:
            print(f"  Iter {i}: noise_delta={delta:.4f}")

    # Step 4: Final inversion to clean adversarial sample
    adv_clean = invert_latents(
        adv_noise_T, generation_descriptor,
        guidance_context=None, T=T,
        num_inference_steps=num_inference_steps,
        ode_solver=ode_solver
    )

    if verbose:
        print(f"[Partial Inversion Attack] Done")

    return adv_clean, clean_latents


# import torchvision.transforms._presets
# model_s1 = torch.nn.Sequential(torchvision.transforms._presets.ImageClassification(crop_size=224, resize_size=232),
#                                 torchvision.models.convnext_large(pretrained=True),
#                                 ).cuda()
# model_s1 = torch.nn.Sequential(torchvision.transforms._presets.ImageClassification(crop_size=224, resize_size=224),
#                                 torchvision.models.resnet34(pretrained=True),
#                                 ).cuda()

def resadv_flow(latents, guidance_context, evasion_labbel, generation_descriptor: GeneratorDescriptor,
                victim_descriptor: VictimDescriptor,
                budget_all=10, residual_approx_step=3, timestep_add_perturb=0.75,
                optim_iters_intense = 10, optim_iters_normal = 10,
                step_size: float = 1.0, beta=0.5,
                threshold_adv_optim_conf_xi_1=0.1, threshold_adv_optim_conf_xi_2=0.01,
                verbose=True):

    # Get CFG mode from generator
    cfg_mode = generation_descriptor.cfg_mode

    # If CFG mode is STACKED, duplicate latents at the beginning
    if cfg_mode == CFGMode.STACKED:
        latents = torch.cat([latents, latents], dim=0)

    next_intense_optim_step = math.inf
    # total_steps = generation_descriptor.get_total_training_step()
    remaining_steps = 1.0
    EPS = budget_all
    asr_judge = 1.0
    latents = latents.clone()
    latents_adv = latents.clone()
    v_inner = None
    FIST_STEP_MAX = 3.0
    first_step = FIST_STEP_MAX
    context_victim = {"target_label": evasion_labbel}






    while remaining_steps > 0:
        # Jump interval for sketch step computation.
        sketch_step_num = math.ceil(1.0 * residual_approx_step * remaining_steps )
        index = remaining_steps
        # print(index)
        n_iter = 0
        # Adaptive Optimization Mechanism
        optim_iters = optim_iters_normal
        if index < next_intense_optim_step and index <= timestep_add_perturb:
            next_intense_optim_step = 0.05
            optim_iters = optim_iters_intense
        threshold_adv_optim_conf = threshold_adv_optim_conf_xi_2 #  if index < 0.05 else threshold_adv_optim_conf_xi_1

        if not first_step / FIST_STEP_MAX > (remaining_steps / timestep_add_perturb):
            optim_iters = 0
        latents_adv_orig = latents_adv
        delta = 0.0
        while (index > 0.0 and index <= timestep_add_perturb) and optim_iters > 0:
            optim_iters -= 1

            with torch.enable_grad():
                latents_n = latents_adv.detach().requires_grad_(True)
                latents_n_0 = latents_n
                latents_n = generation_descriptor.sketch_step(latents_n, remaining_steps, num_step=sketch_step_num, guidance_context=guidance_context)
                # if threshold_adv_optim_conf == threshold_adv_optim_conf_xi_2:  # refined sketch: considering latter clipping step
                #     latents_n, _ = clip_latents_adv(EPS, generation_descriptor.sketch_step(latents, remaining_steps, sketch_step_num, guidance_context)[0], latents_n)

                latents_n = unpack_latents(latents_n, cfg_mode=cfg_mode)
                image = generation_descriptor.decode(latents_n)
                results, loss = victim_descriptor.get_results_loss(image, context_victim, result_differentiable=False,
                                                                   update_context=not first_step)

                asr_judge = victim_descriptor.attack_judge(results.detach(), context_victim)
                failed = asr_judge > threshold_adv_optim_conf

                mxlb = torch.argmax(results, dim = -1)
                multilabel = bool(evasion_labbel.shape[-1] > 1)
                if multilabel and  bool(evasion_labbel[..., int(mxlb)]) :
                    if verbose: print("EXEMSET")
                    latents = latents_adv.detach()
                if not multilabel and int(mxlb) ==  int(evasion_labbel) :
                    if verbose: print("EXEMSET")
                    latents = latents_adv.detach()
                if verbose: print("ASR: ", 1 - asr_judge, " Loss: ", loss.item(), " Failed: ", failed, "n_iter:", n_iter, "cur label: ", int(mxlb))

                gradient = torch.autograd.grad(loss, latents_n_0, create_graph=False, retain_graph=False)[0].detach()
                if v_inner is None:
                    v_inner = gradient
                v_inner = beta * v_inner + (1.00 - beta) * gradient

                del loss, results, latents_n, latents_n_0, image, gradient # For cuda memory gc after enable_grad
            # torch.cuda.empty_cache()

            if not failed:
                break

            if v_inner is not None:
                latents_adv = latents_adv.detach() + rescale_latents(step_size , v_inner.detach().to(latents_adv))
                # torch.cuda.empty_cache()
                latents_adv, delta = clip_latents_adv(EPS, latents_adv_orig, latents_adv, cfg_mode=cfg_mode)
                # latents_adv, delta = clip_latents_adv(EPS, latents, latents_adv)


            n_iter += 1

        with torch.no_grad():
            # delta = 0.0
            if n_iter != 0 and first_step / FIST_STEP_MAX > (remaining_steps / timestep_add_perturb) :
                # latents_adv, delta = clip_latents_adv(EPS, latents_adv_orig, latents_adv)
                # latents = latents_adv
                first_step = first_step - 1

            # Account for the CFG layout when measuring the perturbation.
            delta = compute_delta(latents_adv, latents, cfg_mode)


            # original diffusion step
            latents_adv = generation_descriptor.one_step(latents_adv, index, guidance_context)

            latents = generation_descriptor.one_step(latents, index, guidance_context)
            remaining_steps -= 1.0 / generation_descriptor.get_total_inference_step() # todo: configure it


            if n_iter > 0 or remaining_steps <= 0.0:
                l, r = latents, latents_adv
                for _ in range(5):
                    mid = (l + r) / 2
                    midx = generation_descriptor.sketch_step(mid, remaining_steps, num_step=sketch_step_num,
                                                                  guidance_context=guidance_context)
                    
                    midx = unpack_latents(midx, cfg_mode=cfg_mode)
                    image = generation_descriptor.decode(midx)
                    results = victim_descriptor.get_result(image)
                    mxlb = torch.argmax(results, dim=-1)
                    multilabel = bool(evasion_labbel.shape[-1] > 1)
                    correct = bool(evasion_labbel[..., int(mxlb)]) if multilabel else int(mxlb) == int(evasion_labbel)
                    if correct:
                        l = mid
                    else:
                        r = mid
                    # Account for the CFG layout when measuring the perturbation.
                    print(mxlb, correct, compute_delta(l, latents_adv, cfg_mode).item())
                latents = l
                delta = compute_delta(latents_adv, latents, cfg_mode)

            # overall constraint
            # latents_adv, delta = clip_latents_adv(1.0, latents, latents_adv)
            # adaptive step size
            # if index < timestep_add_perturb * 0.66 and delta < EPS * .5:
            #     step_size *= 1.5

            if verbose:
                # print(f"Index: {index}, Remaining steps: {remaining_steps}")
                # print(f"L2 norm of latents_adv: {torch.norm(latents_adv - latents, p=2)}")
                print(f"L2 norm of Delta: {delta}, EPS:{EPS}, index{index}, ASR: {1 - asr_judge}")

    # latents_exemplar = latents
    # Adv-related Edge Mask Write-Back For 2D Adv. Image Generation
    # latents_exemplar = latents

    # If CFG mode is STACKED, take the first half at the end
    if cfg_mode == CFGMode.STACKED:
        latents_adv, _ = latents_adv.chunk(2, dim=0)
        latents, _ = latents.chunk(2, dim=0)

    return latents_adv, latents











def mf_pgd(latents, guidance_context, context_victim, generation_descriptor: GeneratorDescriptor,
           victim_descriptor: VictimDescriptor,
           budget_all=10, residual_approx_step=3, timestep_add_perturb=0.75,
           steps=10, step_size: float = 1.0, beta=0.5,
           verbose=True, return_intermediate=False):

    # Get CFG mode from generator
    cfg_mode = generation_descriptor.cfg_mode

    # If CFG mode is STACKED, duplicate latents at the beginning
    if cfg_mode == CFGMode.STACKED:
        latents = torch.cat([latents, latents], dim=0)

    # total_steps = generation_descriptor.get_total_training_step()
    remaining_steps = 1.0
    EPS = budget_all
    latents = latents.clone()
    latents_adv = latents.clone()
    v_inner = None
    first_step = True
    # context_victim = {"target_label": evasion_labbel}
    intermediate_latents = [] 
    step_size = step_size * budget_all


    while remaining_steps > 0:
        # Jump interval for sketch step computation.
        optim_iters = steps
        if not first_step or remaining_steps - 1.5 / generation_descriptor.get_total_inference_step() > timestep_add_perturb: 
            # do not optimize 
            optim_iters = 0
        ran_pgd = optim_iters > 0
        while optim_iters > 0:
            optim_iters -= 1
            first_step = False

            with torch.enable_grad():
                latents_n = latents_adv.detach().requires_grad_(True)
                latents_n_0 = latents_n
                latents_n = generation_descriptor.sketch_step(latents_n, remaining_steps, num_step=math.ceil(residual_approx_step * remaining_steps), guidance_context=guidance_context)
                # if threshold_adv_optim_conf == threshold_adv_optim_conf_xi_2:  # refined sketch: considering latter clipping step
                #     latents_n, _ = clip_latents_adv(EPS, generation_descriptor.sketch_step(latents, remaining_steps, sketch_step_num, guidance_context)[0], latents_n)

                latents_n = unpack_latents(latents_n, cfg_mode=cfg_mode)
                image = generation_descriptor.decode(latents_n)
                results, loss = victim_descriptor.get_results_loss(image, context_victim, result_differentiable=False,
                                                                   update_context = True)

                asr_judge = victim_descriptor.attack_judge(results.detach(), context_victim)
                mxlb = torch.argmax(results, dim = -1)
                if verbose: print("ASR: ", 1 - asr_judge, " Loss: ", loss.item(),   "cur label: ", int(mxlb)) # , "context: ", context_victim)

                gradient = torch.autograd.grad( - loss, latents_n_0, create_graph=False, retain_graph=False)[0].detach()
                if v_inner is None:
                    v_inner = gradient
                v_inner = beta * v_inner + (1.00 - beta) * gradient

                del loss, results, latents_n, latents_n_0, image, gradient # For cuda memory gc after enable_grad


            latents_adv = latents_adv.detach() + rescale_latents(step_size , v_inner.detach().to(latents_adv))
            # torch.cuda.empty_cache()
            latents_adv, delta = clip_latents_adv(EPS, latents, latents_adv, cfg_mode=cfg_mode)

        if return_intermediate and ran_pgd:
            # After PGD, interpolate evenly between the clean and perturbed states.
            # Run the remaining diffusion steps on the endpoints and intermediate states.
            start = latents.detach()
            end = latents_adv.detach()
            intermediate_latents = [
                torch.lerp(start, end, step / steps)
                for step in range(1, steps)
            ]

        with torch.no_grad():
            # original diffusion step
            latents_adv = generation_descriptor.one_step(latents_adv, remaining_steps, guidance_context)
            latents = generation_descriptor.one_step(latents, remaining_steps, guidance_context)
            # Denoise intermediate latents: unpack first (in case from previous STACKED), then one_step
            for i in range(len(intermediate_latents)):
                intermediate_latents[i] = generation_descriptor.one_step(intermediate_latents[i] , remaining_steps, guidance_context)
            remaining_steps -= 1.0 / generation_descriptor.get_total_inference_step() # todo: configure it        
            if verbose:
                print(f"Remaining T: {remaining_steps}, delta: {torch.nn.functional.mse_loss(latents_adv, latents)**.5}")
    

    if verbose:
        latents_n = unpack_latents(latents_adv, cfg_mode=cfg_mode)
        image = generation_descriptor.decode(latents_n)
        results, loss = victim_descriptor.get_results_loss(image, context_victim, result_differentiable=False,
                                                        update_context = True)

        asr_judge = victim_descriptor.attack_judge(results.detach(), context_victim)
        mxlb = torch.argmax(results, dim = -1)
        if verbose: print("ASR: ", 1 - asr_judge, " Loss: ", loss.item(),   "cur label: ", int(mxlb))

    # If CFG mode is STACKED, take the first half at the end
    if cfg_mode == CFGMode.STACKED:
        latents_adv, _ = latents_adv.chunk(2, dim=0)
        latents, _ = latents.chunk(2, dim=0)
    if return_intermediate:
        return latents_adv, latents, intermediate_latents
    return latents_adv, latents







def mf_random_sample(
    latents,
    guidance_context,
    generation_descriptor: GeneratorDescriptor,
    budget_all=10,
    timestep_add_perturb=0.75,
    num_interpolations=5,
    verbose=True,
    return_intermediate=False,
):
    """
    Sample a random perturbation within the specified budget.

    Comparison with mf_pgd:
    - mf_pgd updates latents_adv with gradients and momentum.
    - mf_random_sample takes steps along a random direction.

    Args:
        latents: Initial noise tensor.
        guidance_context: Conditioning information for the generator.
        generation_descriptor: Generator interface.
        budget_all: Perturbation budget.
        timestep_add_perturb: Time at which to inject the perturbation.
        num_interpolations: Number of interpolation steps.
        verbose: Print progress.
        return_intermediate: Return intermediate states.

    Returns:
        Tuple of (adversarial_latents, clean_latents, intermediate_images)
        intermediate_images: Intermediate latents propagated through the remaining flow.
    """

    # Get CFG mode from generator
    cfg_mode = generation_descriptor.cfg_mode

    # If CFG mode is STACKED, duplicate latents at the beginning
    if cfg_mode == CFGMode.STACKED:
        latents = torch.cat([latents, latents], dim=0)

    # total_steps = generation_descriptor.get_total_training_step()
    remaining_steps = 1.0
    EPS = budget_all
    latents = latents.clone()
    latents_adv = latents.clone()
    
    noise = torch.randn_like(latents_adv)
    first_step = True
    intermediate_latents = [] 

    step_size = EPS / num_interpolations
    

    while remaining_steps > 0:
        # Jump interval for sketch step computation.
        optim_iters = num_interpolations
                # Sample a random perturbation direction.


        if not first_step or remaining_steps - 1.5 / generation_descriptor.get_total_inference_step() > timestep_add_perturb: 
            # do not optimize 
            optim_iters = 0
        while optim_iters > 0:
            optim_iters -= 1
            first_step = False
            
            latents_adv = latents_adv.detach() + rescale_latents(step_size , noise)
            # torch.cuda.empty_cache()

            if return_intermediate:
                intermediate_latents.append(latents_adv.detach())
                # latents_adv, delta = clip_latents_adv(EPS, latents, latents_adv)
        
        if return_intermediate and len(intermediate_latents) == num_interpolations:
            intermediate_latents = intermediate_latents[:-1]

        with torch.no_grad():
            # original diffusion step
            latents_adv = generation_descriptor.one_step(latents_adv, remaining_steps, guidance_context)
            latents = generation_descriptor.one_step(latents, remaining_steps, guidance_context)
            # Denoise intermediate latents: unpack first (in case from previous STACKED), then one_step
            for i in range(len(intermediate_latents)):
                intermediate_latents[i] = generation_descriptor.one_step(intermediate_latents[i] , remaining_steps, guidance_context)
            remaining_steps -= 1.0 / generation_descriptor.get_total_inference_step() # todo: configure it        
            if verbose:
                print(f"Remaining T: {remaining_steps}, delta: {torch.norm(latents_adv - latents, p=2)}")

    # If CFG mode is STACKED, take the first half at the end
    if cfg_mode == CFGMode.STACKED:
        latents_adv, _ = latents_adv.chunk(2, dim=0)
        latents, _ = latents.chunk(2, dim=0)
    if return_intermediate:
        return latents_adv, latents, intermediate_latents
    return latents_adv, latents

def clip_latents_adv(EPS, latents, latents_adv, uncond_split=True, cfg_mode: CFGMode = CFGMode.STACKED):
    """Clip the perturbation according to the CFG layout.

    Args:
        EPS: Upper bound on the root mean square perturbation.
        latents: Original latents.
        latents_adv: Perturbed latents.
        uncond_split: Compatibility flag for stacked CFG.
        cfg_mode: CFG layout.
    """
    # Internal guidance keeps the original batch intact.
    if cfg_mode == CFGMode.INTERNAL:
        total_changed = latents_adv - latents
        # delta = float(torch.norm(total_changed, p=2))
        delta = float(torch.nn.functional.mse_loss(latents_adv, latents)**.5)
        if delta > EPS:
            total_changed1 = total_changed * (EPS / delta)
            latents_adv = latents + total_changed1
        return latents_adv, delta


    total_changed = latents_adv - latents
    # delta = float(torch.norm(total_changed, p = 2))
    delta = float(torch.nn.functional.mse_loss(latents_adv, latents)**.5)
    if delta > EPS:
        total_changed1 = total_changed * (EPS / delta)
        latents_adv = latents + total_changed1
    return latents_adv, delta

def rescale_latents(length, x):
    # print(length, torch.sqrt(torch.mean((x)**2)))
    return x * (length / torch.sqrt(torch.mean((x)**2)))




if __name__ == '__main__':
    raise SystemExit(
        "mf_adv.model_flow is a library module. Use the VLM flow-matching "
        "pipeline under sources_root/adv_exp_excecute/scripts/vlm/."
    )
