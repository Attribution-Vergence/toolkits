"""
Surrogate Task Module

This module provides a unified interface for different task types that output
differentiable metrics for Conductance and Entropy calculation.

The design decouples Task from specific models:
- SurrogateTask: Pure interface for target computation
- ClassificationTask: Wraps any classification model
- VQATask: Wraps AbstractVLM for similarity-based tasks
- FeatureExtractionTask: Wraps AbstractVLM for raw feature extraction

Supported tasks:
- Classification: Standard classification models (ResNet, DINOv2, CLIP+logsoftmax)
- VQA: Vision-Language Models (CLIP) with image-text similarity as logits
- Feature: VLM models that output raw image feature vectors

Date: 2026-03-06
"""

from abc import ABC, abstractmethod
from typing import List, Optional, Any, Union

import torch
from torch import Tensor
import torch.nn.functional as F

__all__ = [
    'SurrogateTask',
    'ClassificationTask',
    'VQATask',
    'FeatureExtractionTask',
]


# =============================================================================
# Abstract Base Class
# =============================================================================

class SurrogateTask(ABC):
    """
    Abstract base for surrogate tasks - pure interface for target computation.

    A SurrogateTask wraps a model to provide a unified interface for
    computing differentiable logits that can be used in conductance
    and entropy calculations.

    Note: This is NOT a torch.nn.Module - just a plain Python class.
    """

    @property
    @abstractmethod
    def attribution_objective_name(self) -> str:
        """
        Get the name of the objective used for attribution.

        This is used for plotting and logging to identify what target
        is being optimized for in conductance/IG computation.

        Returns:
            String name of the attribution objective (e.g., "logit[0]", "similarity[0]")
        """
        pass

    def create_dataloader(self, dataset, **kwargs):
        """
        Create a task-specific DataLoader wrapper.

        This method wraps the dataset to provide task-specific targets:
        - ClassificationTask: returns class indices
        - VQATask: returns class names

        Args:
            dataset: Base dataset
            **kwargs: Additional arguments for DataLoader

        Returns:
            DataLoader with task-specific targets
        """
        from torch.utils.data import DataLoader
        return DataLoader(dataset, **kwargs)

    @abstractmethod
    def forward(self, inputs: Tensor) -> Tensor:
        """
        Return differentiable logits [B, num_classes]

        Args:
            inputs: Input tensor [B, C, H, W]

        Returns:
            Logits tensor [B, num_classes]
        """
        pass

    @abstractmethod
    def get_target_logit(self, inputs: Tensor, target_class: int) -> Tensor:
        """
        Get logit for specific class

        Args:
            inputs: Input tensor [B, C, H, W]
            target_class: Target class index

        Returns:
            Logit for target class [B,]
        """
        pass

    @abstractmethod
    def get_attribution_target(self, inputs: Tensor, target: Any) -> Tensor:
        """
        Get target for attribution analysis (Conductance/IG).

        This method defines what objective to optimize for when computing
        attribution scores. It should return a differentiable scalar.

        Args:
            inputs: Input tensor [B, C, H, W]
            target: Target specification:
                - int: Use this class index for all samples
                - list: List of class indices [B,]
                - Tensor: Tensor of class indices [B,]
                - Dict: {"strategy": "predicted"|"ground_truth"|"highest", "class_id": int}

        Returns:
            Target tensor [B,] - differentiable scalar for attribution
        """
        pass

    @abstractmethod
    def get_class_names(self) -> List[str]:
        """
        Get list of class names

        Returns:
            List of class names
        """
        pass

    @property
    @abstractmethod
    def num_classes(self) -> int:
        """Number of classes"""
        pass


# =============================================================================
# Classification Task
# =============================================================================

class ClassificationTask(SurrogateTask):
    """
    Standard classification task wrapper - wraps any classification model.

    Wraps classification models (ResNet, DINOv2, etc.) to provide
    differentiable logits for conductance computation.

    Note: This is NOT a torch.nn.Module - stores model reference only.
    """

    def __init__(
        self,
        model_ref: Any,
        class_names: Optional[List[str]] = None,
        use_logsoftmax: bool = False,
    ):
        """
        Initialize classification task

        Args:
            model_ref: Classification model reference (any model that outputs logits)
            class_names: List of class names (optional)
            use_logsoftmax: Whether to apply logsoftmax to output (for CLIP)
        """
        self._model_ref = model_ref  # Store reference, not copy
        self._class_names = class_names or [f"class_{i}" for i in range(1000)]
        self._use_logsoftmax = use_logsoftmax

    @property
    def model(self) -> Any:
        """Get model reference"""
        return self._model_ref

    @property
    def attribution_objective_name(self) -> str:
        """Get the name of the attribution objective"""
        if self._use_logsoftmax:
            return "logsoftmax[target_class]"
        return "logit[target_class]"

    @property
    def num_classes(self) -> int:
        return len(self._class_names)

    def forward(self, inputs: Tensor) -> Tensor:
        """Return differentiable logits [B, num_classes]"""
        output = self._model_ref(inputs)

        # Handle different output formats
        if hasattr(output, 'logits'):
            output = output.logits
        elif isinstance(output, tuple):
            output = output[0]

        # Optionally apply logsoftmax
        if self._use_logsoftmax:
            output = F.log_softmax(output, dim=-1)

        return output

    def get_target_logit(self, inputs: Tensor, target_class: int) -> Tensor:
        """Get logit for specific class"""
        logits = self.forward(inputs)
        return logits[:, target_class]

    def get_attribution_target(self, inputs: Tensor, target: Any) -> Tensor:
        """
        Get target for attribution analysis.

        Args:
            inputs: Input tensor [B, C, H, W]
            target: Target specification:
                - int: Use this class index for all samples
                - list: List of class indices [B,]
                - Tensor: Tensor of class indices [B,]
                - Dict: {"strategy": "predicted"|"ground_truth"|"highest", "class_id": int}

        Returns:
            Target tensor [B,] - differentiable scalar
        """
        logits = self.forward(inputs)  # [B, num_classes]
        batch_size = logits.shape[0]

        if isinstance(target, int):
            # Single class index for all samples
            return logits[:, target]
        elif isinstance(target, (list, tuple)):
            # List of class indices - convert to tensor
            target_tensor = torch.tensor(target, dtype=torch.long, device=logits.device)
            return logits[torch.arange(batch_size, device=logits.device), target_tensor]
        elif isinstance(target, Tensor):
            # Tensor of class indices
            if target.dim() == 0:
                # Scalar tensor
                return logits[:, target.item()]
            target_tensor = target.long()
            return logits[torch.arange(batch_size, device=logits.device), target_tensor]
        elif isinstance(target, dict):
            strategy = target.get("strategy", "ground_truth")
            class_id = target.get("class_id", 0)

            if strategy == "predicted" or strategy == "ground_truth":
                return logits[:, class_id]
            elif strategy == "highest":
                predictions = logits.argmax(dim=1)
                return logits[range(len(predictions)), predictions]
            else:
                return logits[:, class_id]
        else:
            return logits[:, int(target)]

    def get_class_names(self) -> List[str]:
        return self._class_names


# =============================================================================
# VQA Task
# =============================================================================

class VQATask(SurrogateTask):
    """
    Vision-Language Model task wrapper for VQA/similarity tasks.

    Wraps AbstractVLM to provide image-text similarity as differentiable
    logits for conductance computation.

    Note:
    - This is NOT a torch.nn.Module - stores VLM reference only.
    - Does NOT use torch.no_grad() for gradient flow in forward pass.
    """

    def __init__(
        self,
        vlm_ref: Any,  # AbstractVLM instance
        class_names: Optional[List[str]] = None,
        prompt_template: str = "a photo of a {}",
    ):
        """
        Initialize VQA task

        Args:
            vlm_ref: AbstractVLM instance (CLIPWrapper, OpenAICLIPWrapper, etc.)
            class_names: List of class names for text prompts
            prompt_template: Template for text prompts
        """
        self._vlm_ref = vlm_ref  # Store VLM reference, not copy
        self.prompt_template = prompt_template
        self._class_names = class_names or []

        # Encode text prompts if class names provided
        self._text_features: Optional[Tensor] = None
        if self._class_names:
            self.set_class_labels(self._class_names)

    @property
    def vlm(self) -> Any:
        """Get VLM reference"""
        return self._vlm_ref

    @property
    def attribution_objective_name(self) -> str:
        """Get the name of the attribution objective"""
        return "similarity[target_class]"

    @property
    def num_classes(self) -> int:
        return len(self._class_names)

    def set_class_labels(self, class_names: List[str]) -> None:
        """
        Set class labels and encode text prompts

        Args:
            class_names: List of class names
        """
        self._class_names = class_names
        self._encode_text_prompts()

    def create_dataloader(self, dataset, **kwargs):
        """
        Create a DataLoader that returns class names for VQA task.

        Args:
            dataset: Base dataset
            **kwargs: Additional arguments for DataLoader

        Returns:
            DataLoader with class names as targets
        """
        from torch.utils.data import DataLoader

        class VQADatasetWrapper:
            """Wrapper that converts ImageNet IDs to class names"""
            def __init__(self, base_dataset, class_names, prompt_template):
                self.base_dataset = base_dataset
                self.class_names = class_names
                self.prompt_template = prompt_template
                # Build ImageNet ID to class name mapping
                self._build_mapping()

            def _build_mapping(self):
                from adv_exp.imagenet_label import refined_Label
                self.imgnet_to_name = {}
                for name in self.class_names:
                    # Find matching ImageNet ID
                    for imgnet_id, label_name in refined_Label.items():
                        if label_name == name:
                            self.imgnet_to_name[int(imgnet_id)] = name
                            break

            def __len__(self):
                return len(self.base_dataset)

            def __getitem__(self, idx):
                clean_img, adv_img, class_ids = self.base_dataset.get_pair(idx)
                # Convert ImageNet ID to class name
                if class_ids and len(class_ids) > 0:
                    imgnet_id = class_ids[0]
                    class_name = self.imgnet_to_name.get(imgnet_id, self.class_names[0] if self.class_names else "")
                else:
                    class_name = self.class_names[0] if self.class_names else ""
                return clean_img, adv_img, class_name

        wrapped_dataset = VQADatasetWrapper(dataset, self._class_names, self.prompt_template)
        return DataLoader(wrapped_dataset, **kwargs)

    def _encode_text_prompts(self) -> None:
        """Encode text prompts to features using VLM"""
        if not self._class_names:
            return

        prompts = [self.prompt_template.format(name) for name in self._class_names]

        # Use VLM's encode_text method (handles tokenization internally)
        self._text_features = self._vlm_ref.encode_text(prompts)

    def forward(self, inputs: Tensor) -> Tensor:
        """
        Return image-text similarity as logits [B, num_classes]

        Args:
            inputs: Input tensor [B, C, H, W], range [0, 1]

        Returns:
            Similarity logits [B, num_classes]
        """
        if self._text_features is None:
            raise ValueError("Class labels not set. Call set_class_labels() first.")

        # Check: Enable gradients for interpretability
        if torch.is_grad_enabled() and not inputs.requires_grad:
            import warnings
            warnings.warn(
                "requires_grad of VLM input image is not turned on. "
                "Please recheck if you are running adversarial attack / interpretability model."
            )

        # Encode images using VLM (no torch.no_grad() for gradient flow)
        image_features = self._vlm_ref.encode_image(inputs)
        image_features = image_features / image_features.norm(dim=-1, keepdim=True)

        # Text features should not have gradients (cached)
        text_features = self._text_features.detach()

        # Compute similarity (logits)
        logits = image_features @ text_features.t()

        return logits

    def get_target_logit(self, inputs: Tensor, target_class: int) -> Tensor:
        """
        Get similarity logit for target class

        Args:
            inputs: Input tensor [B, C, H, W]
            target_class: Target class index

        Returns:
            Similarity logit for target class [B,]
        """
        logits = self.forward(inputs)
        return logits[:, target_class]

    def get_attribution_target(self, inputs: Tensor, target: Any) -> Tensor:
        """
        Get target for attribution analysis (Conductance/IG).

        Args:
            inputs: Input tensor [B, C, H, W]
            target: Target specification:
                - int: Use this class index for all samples
                - list: List of class indices [B,]
                - Tensor: Tensor of class indices [B,]
                - Dict: {"strategy": "predicted"|"ground_truth"|"highest", "class_id": int}

        Returns:
            Target tensor [B,] - differentiable scalar
        """
        logits = self.forward(inputs)  # [B, num_classes]
        batch_size = logits.shape[0]

        if isinstance(target, int):
            # Single class index for all samples
            return logits[:, target]
        elif isinstance(target, (list, tuple)):
            # List of class indices - convert to tensor
            target_tensor = torch.tensor(target, dtype=torch.long, device=logits.device)
            return logits[torch.arange(batch_size, device=logits.device), target_tensor]
        elif isinstance(target, Tensor):
            # Tensor of class indices
            if target.dim() == 0:
                # Scalar tensor
                return logits[:, target.item()]
            target_tensor = target.long()
            return logits[torch.arange(batch_size, device=logits.device), target_tensor]
        elif isinstance(target, dict):
            strategy = target.get("strategy", "ground_truth")
            class_id = target.get("class_id", 0)

            if strategy == "predicted" or strategy == "ground_truth":
                return logits[:, class_id]
            elif strategy == "highest":
                predictions = logits.argmax(dim=1)
                return logits[range(len(predictions)), predictions]
            else:
                return logits[:, class_id]
        else:
            return logits[:, int(target)]

    def get_class_names(self) -> List[str]:
        return self._class_names


# =============================================================================
# Feature Extraction Task
# =============================================================================

class FeatureExtractionTask(SurrogateTask):
    """
    Vision-Language Model task wrapper that directly outputs image feature vectors.

    Unlike VQATask which computes image-text similarity, this task returns
    the raw image feature vector [B, hidden_size] from encode_image().

    This is useful when:
    - You want to use the raw image features for attribution (conductance/entropy)
    - You don't need text conditioning
    - You want to compare feature differences between images

    Note:
    - This is NOT a torch.nn.Module - stores VLM reference only.
    - Does NOT use torch.no_grad() for gradient flow in forward pass.
    """

    def __init__(self, vlm_ref: Any):
        """
        Initialize feature extraction task.

        Args:
            vlm_ref: AbstractVLM instance (CLIPWrapper, OpenAICLIPWrapper, etc.)
        """
        self._vlm_ref = vlm_ref  # Store VLM reference, not copy

    @property
    def vlm(self) -> Any:
        """Get VLM reference"""
        return self._vlm_ref

    @property
    def attribution_objective_name(self) -> str:
        """Get the name of the attribution objective"""
        return "feature_vector"

    @property
    def num_classes(self) -> int:
        """
        Number of classes is not applicable for feature extraction.
        Returns the hidden_size (feature dimension) instead.
        """
        if hasattr(self._vlm_ref, 'hidden_size'):
            return self._vlm_ref.hidden_size
        # Default fallback for CLIP models
        return 512

    def forward(self, inputs: Tensor) -> Tensor:
        """
        Return raw image features [B, hidden_size].

        Args:
            inputs: Input tensor [B, C, H, W], range [0, 1]

        Returns:
            Image features tensor [B, hidden_size]
        """
        # Check: Enable gradients for interpretability
        if torch.is_grad_enabled() and not inputs.requires_grad:
            import warnings
            warnings.warn(
                "requires_grad of VLM input image is not turned on. "
                "Please recheck if you are running adversarial attack / interpretability model."
            )

        # Encode images using VLM (no torch.no_grad() for gradient flow)
        image_features = self._vlm_ref.encode_image(inputs)

        # L2 normalize features if not already done
        if hasattr(image_features, 'norm'):
            image_features = image_features / image_features.norm(dim=-1, keepdim=True)

        return image_features

    def get_target_logit(self, inputs: Tensor, target_class: int) -> Tensor:
        """
        Not applicable for feature extraction task.
        Feature extraction does not use class indices.
        """
        raise NotImplementedError(
            "FeatureExtractionTask does not support get_target_logit. "
            "Use get_attribution_target() to get the feature vector directly."
        )

    def get_attribution_target(self, inputs: Tensor, target: Any) -> Tensor:
        """
        Get target for attribution analysis (Conductance/IG).
        For feature extraction, the target is the feature vector itself.

        Args:
            inputs: Input tensor [B, C, H, W]
            target: Not used for feature extraction (ignored)

        Returns:
            Feature vector [B, hidden_size] - differentiable
        """
        return self.forward(inputs)

    def get_class_names(self) -> List[str]:
        """
        Returns empty list - feature extraction has no class names.
        """
        return []

    def get_feature_dim(self) -> int:
        """
        Get the dimension of the feature vector.

        Returns:
            Feature dimension (hidden_size)
        """
        if hasattr(self._vlm_ref, 'hidden_size'):
            return self._vlm_ref.hidden_size
        return 512  # Default for CLIP ViT-B/32

    def extract_language_feature(self, texts: Union[str, List[str]]) -> Tensor:
        """
        Extract language (text) features using the VLM's text encoder.

        This method uses the VLM's encode_text() to convert text prompts
        into feature vectors. This is useful for computing image-text
        similarity or using text features as targets in attribution.

        Args:
            texts: Single text string or list of text strings

        Returns:
            Text features tensor [num_texts, hidden_size], L2 normalized

        Raises:
            NotImplementedError: If the VLM does not support text encoding
                               (e.g., DINOv2 vision-only models)

        Example:
            >>> task = FeatureExtractionTask(clip_vlm)
            >>> # Single text
            >>> text_feat = task.extract_language_feature("a photo of a cat")
            >>> # Multiple texts
            >>> text_feats = task.extract_language_feature(["cat", "dog", "bird"])
        """
        if not hasattr(self._vlm_ref, 'encode_text'):
            raise NotImplementedError(
                f"{type(self._vlm_ref).__name__} does not support text encoding. "
                "Language feature extraction is only available for VLM models "
                "with text encoders (e.g., CLIP). DINOv2 is vision-only."
            )

        # Handle single string input
        if isinstance(texts, str):
            texts = [texts]

        # Encode texts using VLM's text encoder
        text_features = self._vlm_ref.encode_text(texts)

        # L2 normalize if not already done
        if hasattr(text_features, 'norm'):
            text_features = text_features / text_features.norm(dim=-1, keepdim=True)

        return text_features

    def compute_text_similarity(
        self,
        image_features: Tensor,
        texts: Union[str, List[str]]
    ) -> Tensor:
        """
        Compute similarity between image features and text features.

        This is a convenience method that combines extract_language_feature()
        and cosine similarity computation.

        Args:
            image_features: Image features [B, hidden_size]
            texts: Single text string or list of text strings

        Returns:
            Similarity scores [B, num_texts]

        Example:
            >>> task = FeatureExtractionTask(clip_vlm)
            >>> images = torch.rand(2, 3, 224, 224)
            >>> img_feats = task.forward(images)  # [2, 512]
            >>> similarities = task.compute_text_similarity(img_feats, ["cat", "dog"])
            >>> # similarities shape: [2, 2]
        """
        text_features = self.extract_language_feature(texts)
        return image_features @ text_features.t()
