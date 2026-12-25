"""
VLM Attack Target Functions

Attack objectives for FeatureExtractionTask implementing the VictimDescriptor interface.

Design:
1. Extract image and text features with FeatureExtractionTask.
2. Detach text embeddings from the gradient graph.
3. Expose the objective through VictimDescriptor.

Date: 2026-05-12
"""

import torch
import torch.nn.functional as F
from typing import Dict, Any, Optional, Tuple, List, Union, Literal
from abc import ABC, abstractmethod


# =============================================================================
# Abstract VLM Attack Target
# =============================================================================

class VLMAttackTarget(ABC):
    """
    Base class for vision-language attack objectives.

    The interface is compute_loss(adv_features, context) -> loss.
    Subclasses define the objective.
    """

    @abstractmethod
    def compute_loss(
        self,
        adv_features: torch.Tensor,
        context: Dict[str, Any],
    ) -> torch.Tensor:
        """
        Compute the attack loss.

        Args:
            adv_features: Adversarial image features [B, D].
            context: Dictionary containing the following inputs:
                - text_embeddings: Text embeddings [C, D] or [B, D].
                - target_text_embeddings: Text embeddings for targeted attacks.
                - target_label: Original class indices [B].

        Returns:
            Scalar loss.
        """
        pass


# =============================================================================
# Evasion Attacks
# ==============================================================================

class OriginalSimilarityMinimization(VLMAttackTarget):
    """Minimize original class similarity: L = <f_adv, v_orig>."""

    def compute_loss(
        self,
        adv_features: torch.Tensor,
        context: Dict[str, Any],
    ) -> torch.Tensor:
        device = adv_features.device
        text_embeddings = context["text_embeddings"]
        target_label = context["target_label"]

        if target_label.dim() > 1:
            target_label = target_label.squeeze(-1)
        target_label = target_label.to(device)

        adv_norm = F.normalize(adv_features, p=2, dim=-1)
        text_emb_norm = F.normalize(text_embeddings, p=2, dim=-1)

        orig_text = text_emb_norm[target_label]
        sim = (adv_norm * orig_text).sum(dim=-1)
        return sim.mean()


class MaxOtherSimilarity(VLMAttackTarget):
    """Maximize the strongest competing similarity: L = -max_{c != orig} <f_adv, v_c>."""

    def compute_loss(
        self,
        adv_features: torch.Tensor,
        context: Dict[str, Any],
    ) -> torch.Tensor:
        device = adv_features.device
        text_embeddings = context["text_embeddings"]
        target_label = context["target_label"]

        if target_label.dim() > 1:
            target_label = target_label.squeeze(-1)
        target_label = target_label.to(device)

        adv_norm = F.normalize(adv_features, p=2, dim=-1)
        text_emb_norm = F.normalize(text_embeddings, p=2, dim=-1)

        sim_all = adv_norm @ text_emb_norm.T
        for i in range(adv_features.shape[0]):
            sim_all[i, target_label[i]] = float('-inf')

        max_sim, _ = sim_all.max(dim=-1)
        return -max_sim.mean()


class SimilarityMarginAttack(VLMAttackTarget):
    """Similarity margin: L = <f_adv, v_orig> - max_{c != orig} <f_adv, v_c>."""

    def compute_loss(
        self,
        adv_features: torch.Tensor,
        context: Dict[str, Any],
    ) -> torch.Tensor:
        device = adv_features.device
        text_embeddings = context["text_embeddings"]
        target_label = context["target_label"]

        if target_label.dim() > 1:
            target_label = target_label.squeeze(-1)
        target_label = target_label.to(device)

        adv_norm = F.normalize(adv_features, p=2, dim=-1)
        text_emb_norm = F.normalize(text_embeddings, p=2, dim=-1)

        orig_text = text_emb_norm[target_label]
        sim_orig = (adv_norm * orig_text).sum(dim=-1)

        sim_all = adv_norm @ text_emb_norm.T
        for i in range(adv_features.shape[0]):
            sim_all[i, target_label[i]] = float('-inf')

        max_sim_other, _ = sim_all.max(dim=-1)
        return (sim_orig - max_sim_other).mean()


class EntropyMaximizationAttack(VLMAttackTarget):
    """Maximize entropy: L = -H(p)."""

    def __init__(self, temperature: float = 1.0):
        self.temperature = temperature

    def compute_loss(
        self,
        adv_features: torch.Tensor,
        context: Dict[str, Any],
    ) -> torch.Tensor:
        device = adv_features.device
        text_embeddings = context["text_embeddings"]

        adv_norm = F.normalize(adv_features, p=2, dim=-1)
        text_emb_norm = F.normalize(text_embeddings, p=2, dim=-1)

        logits = (adv_norm @ text_emb_norm.T) / self.temperature
        probs = F.softmax(logits, dim=-1)

        eps = 1e-10
        entropy = -(probs * (probs + eps).log()).sum(dim=-1)
        return -entropy.mean()


class CosineDistanceAttack(VLMAttackTarget):
    """Minimize feature similarity: L = <f_clean, f_adv>."""

    def compute_loss(
        self,
        adv_features: torch.Tensor,
        context: Dict[str, Any],
    ) -> torch.Tensor:
        clean_features = context.get("clean_features")
        if clean_features is None:
            raise ValueError("context must contain clean_features for CosineDistanceAttack")

        clean_norm = F.normalize(clean_features, p=2, dim=-1)
        adv_norm = F.normalize(adv_features, p=2, dim=-1)

        cos_sim = (clean_norm * adv_norm).sum(dim=-1)
        return cos_sim.mean()


class FeatureL2Attack(VLMAttackTarget):
    """Maximize L2 distance: L = -||f_clean - f_adv||_2."""

    def compute_loss(
        self,
        adv_features: torch.Tensor,
        context: Dict[str, Any],
    ) -> torch.Tensor:
        clean_features = context.get("clean_features")
        if clean_features is None:
            raise ValueError("context must contain clean_features for FeatureL2Attack")

        l2_dist = torch.norm(clean_features - adv_features, p=2, dim=-1)
        return -l2_dist.mean()


# =============================================================================
# Targeted Attacks
# =============================================================================

class TargetedDirectionalAttack(VLMAttackTarget):
    """Align with the target: L = -<f_adv, v_target>."""

    def compute_loss(
        self,
        adv_features: torch.Tensor,
        context: Dict[str, Any],
    ) -> torch.Tensor:
        target_text_embeddings = context["target_text_embeddings"]

        adv_norm = F.normalize(adv_features, p=2, dim=-1)
        target_emb_norm = F.normalize(target_text_embeddings, p=2, dim=-1)

        sim = (adv_norm * target_emb_norm).sum(dim=-1)
        return -sim.mean()


class TargetedDirectionalWithOrig(VLMAttackTarget):
    """Targeted margin: L = <f_adv, v_orig> - <f_adv, v_target>."""

    def compute_loss(
        self,
        adv_features: torch.Tensor,
        context: Dict[str, Any],
    ) -> torch.Tensor:
        device = adv_features.device
        text_embeddings = context["text_embeddings"]
        target_text_embeddings = context["target_text_embeddings"]
        target_label = context["target_label"]

        if target_label.dim() > 1:
            target_label = target_label.squeeze(-1)
        target_label = target_label.to(device)

        adv_norm = F.normalize(adv_features, p=2, dim=-1)
        text_emb_norm = F.normalize(text_embeddings, p=2, dim=-1)
        target_emb_norm = F.normalize(target_text_embeddings, p=2, dim=-1)

        orig_text = text_emb_norm[target_label]
        sim_orig = (adv_norm * orig_text).sum(dim=-1)

        if target_emb_norm.shape[0] == adv_features.shape[0]:
            sim_target = (adv_norm * target_emb_norm).sum(dim=-1)
        else:
            sim_target = (adv_norm @ target_emb_norm.T).mean(dim=-1)

        return (sim_orig - sim_target).mean()


class TargetL2DistanceAttack(VLMAttackTarget):
    """Minimize target L2 distance: L = ||f_adv - v_target||_2."""

    def compute_loss(
        self,
        adv_features: torch.Tensor,
        context: Dict[str, Any],
    ) -> torch.Tensor:
        target_text_embeddings = context["target_text_embeddings"]
        batch_size = adv_features.shape[0]

        target_emb_norm = F.normalize(target_text_embeddings, p=2, dim=-1)

        if target_emb_norm.shape[0] == batch_size:
            dist = torch.norm(adv_features - target_text_embeddings, p=2, dim=-1)
        else:
            dist = torch.norm(adv_features - target_emb_norm.mean(dim=0, keepdim=True), p=2, dim=-1)

        return dist.mean()


# =============================================================================
# Attack Target Registry
# =============================================================================

VLM_ATTACK_TARGETS = {
    # Evasion attacks
    "original_sim_min": OriginalSimilarityMinimization,
    "max_other_sim": MaxOtherSimilarity,
    "similarity_margin": SimilarityMarginAttack,
    "entropy_max": EntropyMaximizationAttack,
    "cosine_dist": CosineDistanceAttack,
    "l2_dist": FeatureL2Attack,
    # Targeted attacks
    "targeted_directional": TargetedDirectionalAttack,
    "targeted_with_orig": TargetedDirectionalWithOrig,
    "target_l2_dist": TargetL2DistanceAttack,
}


def build_vlm_attack_target(
    attack_type: str,
    **kwargs,
) -> VLMAttackTarget:
    """Build the requested vision-language attack objective."""
    if attack_type not in VLM_ATTACK_TARGETS:
        raise ValueError(
            f"Unknown attack type: {attack_type}. "
            f"Available types: {list(VLM_ATTACK_TARGETS.keys())}"
        )
    attack_class = VLM_ATTACK_TARGETS[attack_type]

    # Handle objective-specific parameters.
    if attack_type == "entropy_max" and "temperature" not in kwargs:
        kwargs["temperature"] = 1.0

    return attack_class(**kwargs)


# =============================================================================
# Context Builder
# =============================================================================

def build_context(
    task: Any,
    labels: torch.Tensor,
    class_names: Optional[List[str]] = None,
    target_prompts: Optional[List[str]] = None,
    text_embeddings: Optional[torch.Tensor] = None,
    target_text_embeddings: Optional[torch.Tensor] = None,
    clean_features: Optional[torch.Tensor] = None,
    detach_text: bool = True,
) -> Dict[str, Any]:
    """
    Build the attack context with FeatureExtractionTask.extract_language_feature().

    Args:
        task: A FeatureExtractionTask instance.
        labels: Original class indices [B].
        class_names: Class names for computing the original text embeddings.
        target_prompts: Text prompts for targeted attacks.
        text_embeddings: Precomputed class embeddings [C, D].
        target_text_embeddings: Precomputed target embeddings [num_targets, D].
        clean_features: Clean image features [B, D] for objectives that require them.
        detach_text: Detach text embeddings from the gradient graph.

    Returns:
        A dictionary of attack inputs.
    """
    if labels.dim() > 1:
        labels = labels.squeeze(-1)

    context = {"target_label": labels}

    # Extract the original class embeddings.
    if text_embeddings is None and class_names is not None:
        text_embs = task.extract_language_feature(class_names)
        if detach_text:
            text_embs = text_embs.detach()
        context["text_embeddings"] = text_embs
    elif text_embeddings is not None:
        context["text_embeddings"] = text_embeddings

    # Extract target embeddings for targeted attacks.
    if target_text_embeddings is None and target_prompts is not None:
        target_embs = task.extract_language_feature(target_prompts)
        if detach_text:
            target_embs = target_embs.detach()
        context["target_text_embeddings"] = target_embs
        context["target_prompts"] = target_prompts
    elif target_text_embeddings is not None:
        context["target_text_embeddings"] = target_text_embeddings

    if clean_features is not None:
        context["clean_features"] = clean_features

    return context


# =============================================================================
# VLM Victim Descriptor
# =============================================================================

class VLMVictimDescriptor:
    """
    Adapt a vision-language model to the VictimDescriptor interface.

    FeatureExtractionTask extracts image features and VLMAttackTarget computes the loss.

    Methods:
        get_results_loss(model_input, context, ...) -> (features, loss)
        get_result(model_input) -> features
        attack_judge(features, context) -> ASR
    """

    def __init__(
        self,
        task: Any,
        attack_target: Optional[VLMAttackTarget] = None,
        attack_type: Optional[str] = None,
    ):
        """
        Args:
            task: A FeatureExtractionTask instance.
            attack_target: A VLMAttackTarget instance, supplied instead of attack_type.
            attack_type: Objective name for constructing an attack target.
        """
        self.task = task

        # Initialize the objective.
        if attack_target is not None:
            self.attack_target = attack_target
        elif attack_type is not None:
            self.attack_target = build_vlm_attack_target(attack_type)
        else:
            # Default to SimilarityMarginAttack.
            self.attack_target = SimilarityMarginAttack()

    def get_result(self, model_input: torch.Tensor) -> torch.Tensor:
        """
        Return the image features before classification.

        Args:
            model_input: Input images [B, C, H, W].

        Returns:
            Image features [B, D].
        """
        return self.task.forward(model_input)

    def attack_judge(
        self,
        results: torch.Tensor,
        context: Dict[str, Any],
    ) -> torch.Tensor:
        """
        Evaluate the attack using similarity to the original class.

        Lower cosine similarity indicates a weaker match to that class.

        Args:
            results: Image features [B, D].
            context: Dictionary containing target_label and text_embeddings.

        Returns:
            Cosine similarity to the original class for each image [B].
        """
        device = results.device
        text_embeddings = context["text_embeddings"]
        target_label = context["target_label"]

        if target_label.dim() > 1:
            target_label = target_label.squeeze(-1)
        target_label = target_label.to(device)

        results_norm = F.normalize(results, p=2, dim=-1)
        text_emb_norm = F.normalize(text_embeddings, p=2, dim=-1)

        orig_text = text_emb_norm[target_label]
        sim = (results_norm * orig_text).sum(dim=-1)
        return sim

    def get_results_loss(
        self,
        model_input: torch.Tensor,
        context: Dict[str, Any],
        result_differentiable: bool = False,
        loss_differentiable: bool = True,
        update_context: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Return the image features and attack loss.

        Args:
            model_input: Input images [B, C, H, W].
            context: Class labels, text embeddings and optional target embeddings.
            result_differentiable: Retain gradients for the returned features.
            loss_differentiable: Retain gradients for the returned loss.
            update_context: Update the attack context.

        Returns:
            Tuple of (features, loss)
        """
        # Extract image features.
        features = self.get_result(model_input)

        # Compute the attack loss.
        loss = self.attack_target.compute_loss(features, context)

        return features, loss


# =============================================================================
# Factory Function
# =============================================================================

def build_vlm_victim_descriptor(
    task: Any,
    attack_type: str = "similarity_margin",
    **kwargs,
) -> VLMVictimDescriptor:
    """
    Build a VLMVictimDescriptor.

    Args:
        task: A FeatureExtractionTask instance.
        attack_type: Name of the attack objective.
        **kwargs: Additional arguments for VLMVictimDescriptor.

    Returns:
        A VLMVictimDescriptor instance.

    Example:
        >>> from adv_exp_excecute.factory.vlm_attack_targets import (
        ...     build_vlm_victim_descriptor, build_context
        ... )
        >>> from surrogate_models.task_wrapper import FeatureExtractionTask
        >>> from surrogate_models.vlm_model_loader import load_clip_vlm
        >>> clip = load_clip_vlm("ViT-B/32", device="cuda")
        >>> task = FeatureExtractionTask(clip)
        >>> victim = build_vlm_victim_descriptor(task, "similarity_margin")
        >>> context = build_context(task, labels, class_names=[...])
        >>> features, loss = victim.get_results_loss(images, context)
    """
    return VLMVictimDescriptor(
        task=task,
        attack_type=attack_type,
        **kwargs,
    )
