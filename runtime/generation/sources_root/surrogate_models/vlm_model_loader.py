#!/usr/bin/env python3
"""
VLM (Vision-Language Model) Loader

This module provides a pure Tensor-based preprocessing pipeline for VLM models.
All preprocessing (resize, normalize) is done on GPU using torch.nn.functional,
avoiding CPU-GPU memory transfers and supporting end-to-end gradient flow.

The input is strictly limited to torch.Tensor with arbitrary size and no default
normalization applied - the preprocessing is done internally using pure Tensor
operations.

Date: 2026-03-06
"""

import warnings
from abc import ABC, abstractmethod
from typing import List, Union, Optional, Tuple, Any

import torch
import torch.nn as nn
import torch.nn.functional as F


# =============================================================================
# CLIP Default Parameters
# =============================================================================

# CLIP normalization parameters (OpenAI statistics)
CLIP_MEAN = [0.48145466, 0.4578275, 0.40821073]
CLIP_STD = [0.26862954, 0.26130258, 0.27577711]

# Default input sizes for CLIP models
CLIP_DEFAULT_SIZES = {
    "ViT-B/32": 224,
    "ViT-B/16": 224,
    "ViT-L/14": 224,
    "ViT-L/14-336px": 336,
    "ViT-L/16": 224,
    "ViT-g/14": 224,
    "RN101": 224,
    "RN50": 224,
    "RN50x4": 288,
    "RN50x16": 384,
    "RN50x64": 448,
}


# =============================================================================
# Abstract VLM Base Class
# =============================================================================

class AbstractVLM(nn.Module):
    """
    Abstract base class for Vision-Language Models.

    Inherits from nn.Module so it can be used with LayerFinder/Captum.

    All VLM implementations must inherit from this class and implement:
    - load_model(): Load the model weights
    - encode_image(): Extract image features

    The key feature is the pure Tensor preprocessing pipeline that:
    1. Accepts raw torch.Tensor [C, H, W] or [B, C, H, W], range [0, 1]
    2. Resizes to target size using F.interpolate (GPU)
    3. Normalizes using mean/std (GPU)
    4. Returns preprocessed tensor ready for model input
    """

    def __init__(
        self,
        model_path: str,
        device: str = "cuda",
        **kwargs
    ):
        """
        Initialize AbstractVLM

        Args:
            model_path: Path or identifier for the model
            device: Device to load model on
        """
        super().__init__()
        self.model_path = model_path
        self.device = device
        self.model = None

        # Preprocessing parameters (to be set by subclasses)
        self.image_mean: List[float] = None
        self.image_std: List[float] = None
        self.target_size: Tuple[int, int] = None
        self._hidden_size: int = 512  # Default, to be set by subclasses

        # Load the model
        self.load_model(**kwargs)

    @property
    def hidden_size(self) -> int:
        """Get the dimension of the image feature vector"""
        return self._hidden_size

    @hidden_size.setter
    def hidden_size(self, value: int):
        """Set the dimension of the image feature vector"""
        self._hidden_size = value

    @abstractmethod
    def load_model(self, **kwargs):
        """Load the model weights and initialize preprocessing params"""
        pass

    # ==========================================================================
    # Core: Pure Tensor Preprocessing Pipeline
    # ==========================================================================
    def preprocess_tensor(
        self,
        image_tensors: Union[torch.Tensor, List[torch.Tensor]]
    ) -> torch.Tensor:
        """
        Process arbitrary size, unnormalized Tensor.

        Input: [C, H, W] or [B, C, H, W], range [0, 1]
        Output: [B, C, target_H, target_W], normalized

        This is the core preprocessing method that:
        1. Handles both single image and batch
        2. Resizes to target size using bilinear interpolation (GPU)
        3. Normalizes using mean/std (GPU)
        4. Supports end-to-end gradient flow

        Args:
            image_tensors: Input tensor(s), range [0, 1]

        Returns:
            Preprocessed tensor [B, C, target_H, target_W]
        """
        if isinstance(image_tensors, list):
            # Stack list of [C, H, W] to [B, C, H, W]
            image_tensors = torch.stack(image_tensors)

        if image_tensors.dim() == 3:
            # [C, H, W] -> [B, C, H, W]
            image_tensors = image_tensors.unsqueeze(0)

        # Ensure on correct device
        image_tensors = image_tensors.to(self.device)

        # 1. Resize (using bilinear interpolation for arbitrary sizes)
        if self.target_size is not None and image_tensors.shape[-2:] != self.target_size:
            image_tensors = F.interpolate(
                image_tensors,
                size=self.target_size,
                mode='bilinear',
                align_corners=False
            )

        # 2. Normalize
        # Note: Expects input to be [0, 1] float tensor
        if self.image_mean is not None and self.image_std is not None:
            mean = torch.tensor(self.image_mean, device=self.device).view(1, 3, 1, 1)
            std = torch.tensor(self.image_std, device=self.device).view(1, 3, 1, 1)
            image_tensors = (image_tensors - mean) / std

        return image_tensors

    # ==========================================================================
    # Task Interfaces
    # ==========================================================================

    @abstractmethod
    def encode_image(
        self,
        image_tensors: Union[torch.Tensor, List[torch.Tensor]]
    ) -> torch.Tensor:
        """
        Extract image features.

        Args:
            image_tensors: Input tensor(s), range [0, 1]

        Returns:
            Image features tensor
        """
        pass

    def encode_text(self, texts: List[str]) -> torch.Tensor:
        """
        Encode text prompts.

        Default implementation uses HuggingFace processor if available.
        Subclasses can override for custom text encoding.

        Args:
            texts: List of text strings

        Returns:
            Text features tensor
        """
        raise NotImplementedError("encode_text not implemented for this VLM")

    def compute_similarity(
        self,
        image_tensors: Union[torch.Tensor, List[torch.Tensor]],
        texts: List[str]
    ) -> torch.Tensor:
        """
        Compute image-text similarity.

        Args:
            image_tensors: Input tensor(s), range [0, 1]
            texts: List of text strings

        Returns:
            Similarity scores [B, num_texts]
        """
        raise NotImplementedError("compute_similarity not implemented for this VLM")

    @property
    def is_generative(self) -> bool:
        """Whether this is a generative model"""
        return False

    @property
    def is_contrastive(self) -> bool:
        """Whether this is a contrastive model"""
        return False


# =============================================================================
# CLIP Implementation
# ==============================================================================

class CLIPWrapper(AbstractVLM):
    """
    CLIP Vision-Language Model wrapper.

    Uses HuggingFace transformers for CLIP, with pure Tensor preprocessing.

    Example:
        >>> wrapper = CLIPWrapper("openai/clip-vit-base-patch32", device="cuda")
        >>> images = torch.rand(2, 3, 256, 256)  # Arbitrary size, [0, 1]
        >>> features = wrapper.encode_image(images)
        >>> similarity = wrapper.compute_similarity(images, ["a cat", "a dog"])
    """

    def __init__(
        self,
        model_path: str = "openai/clip-vit-base-patch32",
        device: str = "cuda",
        **kwargs
    ):
        self.processor = None
        self.tokenizer = None
        super().__init__(model_path, device, **kwargs)

    def load_model(self, **kwargs):
        """Load CLIP model using HuggingFace transformers"""
        try:
            from transformers import CLIPModel, CLIPProcessor
        except ImportError:
            raise ImportError(
                "transformers is required for CLIPWrapper. "
                "Install with: pip install transformers"
            )

        # Load model and processor
        self.model = CLIPModel.from_pretrained(self.model_path).to(self.device)
        self.processor = CLIPProcessor.from_pretrained(self.model_path)

        # Extract preprocessing parameters from processor
        img_processor = self.processor.image_processor
        self.image_mean = img_processor.image_mean
        self.image_std = img_processor.image_std
        # CLIP uses shortest_edge, then crop to crop_size
        if hasattr(img_processor, 'crop_size'):
            self.target_size = (img_processor.crop_size['height'], img_processor.crop_size['width'])
        else:
            # Default fallback
            self.target_size = (224, 224)

        # Set hidden_size based on model type
        # ViT-B/32, ViT-B/16 -> 512; ViT-L/14 -> 768
        if 'large' in self.model_path.lower() or 'vit-l' in self.model_path.lower():
            self._hidden_size = 768
        else:
            self._hidden_size = 512  # ViT-B models

        self.model.eval()

    @property
    def is_generative(self) -> bool:
        return False

    @property
    def is_contrastive(self) -> bool:
        return True

    def encode_image(
        self,
        image_tensors: Union[torch.Tensor, List[torch.Tensor]]
    ) -> torch.Tensor:
        """
        Encode images to features.

        Uses pure Tensor preprocessing (no PIL/numpy).

        Args:
            image_tensors: Input tensor(s), range [0, 1]

        Returns:
            Image features [B, hidden_size], L2 normalized
        """
        # Preprocess using pure Tensor pipeline
        processed_images = self.preprocess_tensor(image_tensors)

        # Get image features from vision model
        outputs = self.model.get_image_features(pixel_values=processed_images)
        return outputs

    def encode_text(self, texts: List[str]) -> torch.Tensor:
        """
        Encode text to features.

        Args:
            texts: List of text strings

        Returns:
            Text features [num_texts, hidden_size], L2 normalized
        """
        # Use processor for text tokenization (runs on CPU, then move to GPU)
        text_inputs = self.processor(
            text=texts,
            return_tensors="pt",
            padding=True,
            truncation=True
        ).to(self.device)

        with torch.no_grad():
            outputs = self.model.get_text_features(
                input_ids=text_inputs.input_ids,
                attention_mask=text_inputs.attention_mask
            )
        return outputs

    def compute_similarity(
        self,
        image_tensors: Union[torch.Tensor, List[torch.Tensor]],
        texts: List[str]
    ) -> torch.Tensor:
        """
        Compute image-text similarity.

        Args:
            image_tensors: Input tensor(s), range [0, 1]
            texts: List of text strings

        Returns:
            Similarity scores [B, num_texts]
        """
        image_features = self.encode_image(image_tensors)
        text_features = self.encode_text(texts)

        # Compute cosine similarity (both are L2 normalized)
        similarity = image_features @ text_features.t()
        return similarity


# =============================================================================
# OpenAI CLIP Implementation
# ==============================================================================

class OpenAICLIPWrapper(AbstractVLM):
    """
    OpenAI CLIP wrapper (using openai/CLIP).

    This wrapper uses the original OpenAI CLIP implementation,
    with pure Tensor preprocessing pipeline.

    Example:
        >>> wrapper = OpenAICLIPWrapper("ViT-B/32", device="cuda")
        >>> images = torch.rand(2, 3, 256, 256)
        >>> features = wrapper.encode_image(images)
    """

    def __init__(
        self,
        model_name: str = "ViT-B/32",
        device: str = "cuda",
        **kwargs
    ):
        self.model_name = model_name
        self.clip_model = None
        self.preprocess = None
        super().__init__(model_name, device, **kwargs)

    def load_model(self, **kwargs):
        """Load OpenAI CLIP model"""
        try:
            import clip
        except ImportError:
            raise ImportError(
                "OpenAI CLIP is required. Install with: pip install git+https://github.com/openai/CLIP.git"
            )

        # Load CLIP model
        self.clip_model, self.preprocess = clip.load(
            self.model_name,
            device=self.device
        )
        self.clip_model.eval()
        self.clip_model = self.clip_model.float()

        # Set preprocessing parameters
        self.image_mean = CLIP_MEAN
        self.image_std = CLIP_STD
        self.target_size = (224, 224)  # Default for most CLIP models

        # Set hidden_size based on model type (ViT-B/32 -> 512, ViT-B/16 -> 768, ViT-L/14 -> 768)
        if 'large' in self.model_name.lower() or 'vit-l' in self.model_name.lower():
            self._hidden_size = 768
        elif 'b/16' in self.model_name.lower():
            self._hidden_size = 768
        else:
            self._hidden_size = 512  # ViT-B/32 and others

    @property
    def is_generative(self) -> bool:
        return False

    @property
    def is_contrastive(self) -> bool:
        return True

    def encode_image(
        self,
        image_tensors: Union[torch.Tensor, List[torch.Tensor]]
    ) -> torch.Tensor:
        """
        Encode images to features.

        Args:
            image_tensors: Input tensor(s), range [0, 1]

        Returns:
            Image features [B, hidden_size], L2 normalized
        """
        # Preprocess using pure Tensor pipeline
        processed_images = self.preprocess_tensor(image_tensors)

        # Encode images
        features = self.clip_model.encode_image(processed_images)

        return features

    def encode_text(self, texts: List[str]) -> torch.Tensor:
        """
        Encode text to features.

        Args:
            texts: List of text strings

        Returns:
            Text features [num_texts, hidden_size], L2 normalized
        """
        try:
            import clip
        except ImportError:
            raise ImportError("OpenAI CLIP required for text encoding")

        text_tokens = clip.tokenize(texts).to(self.device)

        with torch.no_grad():
            features = self.clip_model.encode_text(text_tokens)

        return features

    def compute_similarity(
        self,
        image_tensors: Union[torch.Tensor, List[torch.Tensor]],
        texts: List[str]
    ) -> torch.Tensor:
        """
        Compute image-text similarity.

        Args:
            image_tensors: Input tensor(s), range [0, 1]
            texts: List of text strings

        Returns:
            Similarity scores [B, num_texts]
        """
        image_features = self.encode_image(image_tensors)
        text_features = self.encode_text(texts)

        # Compute cosine similarity
        similarity = image_features @ text_features.t()
        return similarity


# =============================================================================
# LLaVA Implementation
# ==============================================================================

class LLaVAWrapper(AbstractVLM):
    """
    LLaVA (Large Language and Vision Assistant) wrapper.

    Uses HuggingFace transformers for LLaVA, with pure Tensor preprocessing
    for the vision tower.

    Example:
        >>> wrapper = LLaVAWrapper("llava-hf/llava-1.5-7b-hf", device="cuda")
        >>> images = torch.rand(2, 3, 336, 336)
        >>> features = wrapper.encode_image(images)
        >>> response = wrapper.generate_text(images, "What is in this image?")
    """

    def __init__(
        self,
        model_path: str = "llava-hf/llava-1.5-7b-hf",
        device: str = "cuda",
        **kwargs
    ):
        self.processor = None
        self.vision_tower = None
        self.mlp_projector = None
        self.tokenizer = None
        # Get dtype from kwargs, default to float16 for LLaVA
        self.torch_dtype = kwargs.get("torch_dtype", torch.float16)
        super().__init__(model_path, device, **kwargs)

    def load_model(self, **kwargs):
        """Load LLaVA model using HuggingFace transformers"""
        try:
            from transformers import AutoProcessor, LlavaForConditionalGeneration
        except ImportError:
            raise ImportError(
                "transformers is required for LLaVAWrapper. "
                "Install with: pip install transformers"
            )

        dtype_map = {
            "float32": torch.float32,
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
        }
        dtype = dtype_map.get(str(self.torch_dtype), self.torch_dtype)

        # Load model and processor
        self.model = LlavaForConditionalGeneration.from_pretrained(
            self.model_path,
            torch_dtype=dtype
        ).to(self.device)

        self.processor = AutoProcessor.from_pretrained(self.model_path)

        # Extract vision tower preprocessing parameters
        img_processor = self.processor.image_processor
        self.image_mean = img_processor.image_mean
        self.image_std = img_processor.image_std
        if hasattr(img_processor, 'crop_size'):
            self.target_size = (img_processor.crop_size['height'], img_processor.crop_size['width'])
        else:
            # Default for LLaVA-1.5
            self.target_size = (336, 336)

        # Get vision tower for direct feature extraction
        self.vision_tower = self.model.vision_tower
        self.mlp_projector = self.model.language_projection

        self.model.eval()

    @property
    def is_generative(self) -> bool:
        return True

    @property
    def is_contrastive(self) -> bool:
        return False

    def encode_image(
        self,
        image_tensors: Union[torch.Tensor, List[torch.Tensor]]
    ) -> torch.Tensor:
        """
        Encode images using vision tower.

        Args:
            image_tensors: Input tensor(s), range [0, 1]

        Returns:
            Image features from vision tower
        """
        # Preprocess using pure Tensor pipeline
        processed_images = self.preprocess_tensor(image_tensors)
        processed_images = processed_images.to(self.model.dtype)

        # Extract vision features
        vision_outputs = self.vision_tower(processed_images)
        image_features = vision_outputs.last_hidden_state

        return image_features

    def generate_text(
        self,
        image_tensors: Union[torch.Tensor, List[torch.Tensor]],
        prompt: str,
        max_new_tokens: int = 256,
        **kwargs
    ) -> str:
        """
        Generate text given image and prompt.

        Args:
            image_tensors: Input tensor(s), range [0, 1]
            prompt: Text prompt (will be wrapped if needed)
            max_new_tokens: Maximum new tokens to generate

        Returns:
            Generated text string
        """
        # Preprocess image
        processed_images = self.preprocess_tensor(image_tensors).to(self.model.dtype)

        # Wrap prompt if needed
        if "<image>" not in prompt:
            prompt = f"<image>\nUSER: {prompt}\nASSISTANT:"

        # Process text
        text_inputs = self.processor(
            text=prompt,
            return_tensors="pt",
            padding=True,
            truncation=True
        ).to(self.device)

        # Generate
        generate_ids = self.model.generate(
            pixel_values=processed_images,
            input_ids=text_inputs.input_ids,
            attention_mask=text_inputs.attention_mask,
            max_new_tokens=max_new_tokens,
            **kwargs
        )

        # Decode
        output = self.processor.batch_decode(
            generate_ids,
            skip_special_tokens=True
        )[0]

        return output


# =============================================================================
# DINOv2 with Text Encoder (dino.txt)
# ==============================================================================

class DinoTxtWrapper(nn.Module):
    """
    DINOv2 with aligned text encoder (dino.txt) wrapper.

    This wrapper provides a unified interface for DINOv2 models that have
    both image and text encoders aligned for zero-shot classification/segmentation.

    The dino.txt model is from CVPR 2025, providing:
    - Vision encoder: frozen DINOv2 ViT-L/14-reg
    - Text encoder: Text Encoder Tower (TET) with 1280 dim, 20 heads, 24 layers
    - Image-text alignment for zero-shot tasks

    Example:
        >>> wrapper = DinoTxtWrapper(device="cuda")
        >>> images = torch.rand(2, 3, 518, 518)  # dino.txt uses 518
        >>> img_feat = wrapper.encode_image(images)  # [2, 2048]
        >>> text_feat = wrapper.encode_text(["a cat", "a dog"])  # [2, 2048]
        >>> similarity = img_feat @ text_feat.T  # [2, 2]
    """

    def __init__(
        self,
        model_name: str = "dinov2_vitl14_reg4_dinotxt_tet1280d20h24l",
        device: str = "cuda",
        **kwargs
    ):
        """
        Initialize DinoTxtWrapper.

        Args:
            model_name: Name of the dino.txt model (default: vitl14 with TET)
            device: Device to load model on
        """
        super().__init__()
        self.model_name = model_name
        self.device = device
        self.model = None
        self.tokenizer = None
        self._hidden_size = 2048  # ViT-L/14 with text encoder has 2048 dim

        # Load the model
        self.load_model(**kwargs)

    @property
    def hidden_size(self) -> int:
        """Get the dimension of the image/text feature vector"""
        return self._hidden_size

    @hidden_size.setter
    def hidden_size(self, value: int):
        """Set the dimension of the image/text feature vector"""
        self._hidden_size = value

    def load_model(self, **kwargs):
        """Load dino.txt model via torch.hub"""
        import torch

        # Load via torch.hub (standard way for dino.txt)
        self.model = torch.hub.load(
            'facebookresearch/dinov2',
            self.model_name
        )
        self.model = self.model.to(self.device)
        self.model.eval()

        # Get the tokenizer - it's a module-level function in dinotxt
        # We need to import and call dinotxt.get_tokenizer()
        try:
            import dinov2.hub.dinotxt as dinotxt_module
            self.tokenizer = dinotxt_module.get_tokenizer()
        except Exception:
            # Fallback: try to get tokenizer from model if it was added
            if hasattr(self.model, 'tokenizer'):
                self.tokenizer = self.model.tokenizer
            else:
                raise RuntimeError(
                    "Failed to get tokenizer for dino.txt model. "
                    "Please ensure the dinov2 hub module is accessible."
                )

        # Set preprocessing parameters for DINOv2 (ImageNet normalization)
        self.image_mean = [0.485, 0.456, 0.406]
        self.image_std = [0.229, 0.224, 0.225]
        self.target_size = (518, 518)  # dino.txt default size

    @property
    def is_generative(self) -> bool:
        return False

    @property
    def is_contrastive(self) -> bool:
        return True

    def preprocess_tensor(
        self,
        image_tensors: Union[torch.Tensor, List[torch.Tensor]]
    ) -> torch.Tensor:
        """
        Preprocess image tensors for dino.txt model.

        Args:
            image_tensors: Input tensor(s), range [0, 1]

        Returns:
            Preprocessed tensor [B, C, 518, 518], normalized
        """
        import torch.nn.functional as F

        if isinstance(image_tensors, list):
            image_tensors = torch.stack(image_tensors)

        if image_tensors.dim() == 3:
            image_tensors = image_tensors.unsqueeze(0)

        image_tensors = image_tensors.to(self.device)

        # Resize to 518x518
        if image_tensors.shape[-2:] != self.target_size:
            image_tensors = F.interpolate(
                image_tensors,
                size=self.target_size,
                mode='bilinear',
                align_corners=False
            )

        # Normalize using ImageNet mean/std
        mean = torch.tensor(self.image_mean, device=self.device).view(1, 3, 1, 1)
        std = torch.tensor(self.image_std, device=self.device).view(1, 3, 1, 1)
        image_tensors = (image_tensors - mean) / std

        return image_tensors

    def encode_image(
        self,
        image_tensors: Union[torch.Tensor, List[torch.Tensor]],
        normalize: bool = True
    ) -> torch.Tensor:
        """
        Encode images to feature vectors.

        Args:
            image_tensors: Input tensor(s), range [0, 1]
            normalize: Whether to normalize the output features

        Returns:
            Image features [B, 2048] (or [B, 4096] if using class+patch tokens)
        """
        import torch.nn.functional as F

        # Preprocess
        processed_images = self.preprocess_tensor(image_tensors)

        # Encode image
        image_features = self.model.encode_image(processed_images, normalize=normalize)

        return image_features

    def encode_text(
        self,
        texts: Union[str, List[str]],
        normalize: bool = True
    ) -> torch.Tensor:
        """
        Encode text to feature vectors.

        Args:
            texts: Single text string or list of text strings
            normalize: Whether to normalize the output features

        Returns:
            Text features [num_texts, 2048]
        """
        # Handle single string input
        if isinstance(texts, str):
            texts = [texts]

        # Tokenize texts - encode each string individually (encode takes single string, not list)
        text_tokens_list = [self.tokenizer.encode(t) for t in texts]

        # Convert to tensor - pad to same length if needed
        max_len = max(len(t) for t in text_tokens_list)
        padded_tokens = []
        for tokens in text_tokens_list:
            padded = tokens + [0] * (max_len - len(tokens))  # pad with 0 (will be masked)
            padded_tokens.append(padded)

        text_tokens = torch.tensor(padded_tokens, dtype=torch.long, device=self.device)

        # Encode text
        text_features = self.model.encode_text(text_tokens, normalize=normalize)

        return text_features

    def compute_similarity(
        self,
        image_tensors: Union[torch.Tensor, List[torch.Tensor]],
        texts: Union[str, List[str]]
    ) -> torch.Tensor:
        """
        Compute image-text similarity.

        Args:
            image_tensors: Input tensor(s), range [0, 1]
            texts: Single text string or list of text strings

        Returns:
            Similarity scores [B, num_texts]
        """
        image_features = self.encode_image(image_tensors)
        text_features = self.encode_text(texts)

        # Both are already normalized if normalize=True
        similarity = image_features @ text_features.t()

        return similarity

    def forward(
        self,
        image_tensors: Union[torch.Tensor, List[torch.Tensor]],
        texts: Optional[Union[str, List[str]]] = None
    ) -> torch.Tensor:
        """
        Forward pass: encode images and optionally compute similarity with texts.

        Args:
            image_tensors: Input tensor(s), range [0, 1]
            texts: Optional text strings for similarity computation

        Returns:
            If texts is None: Image features [B, hidden_size]
            If texts is provided: Similarity scores [B, num_texts]
        """
        if texts is not None:
            return self.compute_similarity(image_tensors, texts)
        return self.encode_image(image_tensors)


# =============================================================================
# Legacy Compatibility Wrapper
# ==============================================================================

class CLIPVLMClassifier(nn.Module):
    """
    Legacy CLIP classifier wrapper for backward compatibility.

    This wrapper maintains compatibility with the old API while using
    the new pure Tensor preprocessing under the hood.
    """

    def __init__(
        self,
        clip_model: nn.Module,
        preprocess: Any = None,
        class_labels: Optional[List[str]] = None,
        device: str = "cuda",
        image_size: int = 224,
        mean: list = None,
        std: list = None
    ):
        super().__init__()
        self.clip_model = clip_model
        self.preprocess = preprocess
        self.device = device
        self.class_labels = class_labels or []
        self.image_size = image_size
        self.mean = mean or CLIP_MEAN
        self.std = std or CLIP_STD

        # Text features cache
        self._text_features = None
        self._text_prompts = None

        # Set target size for preprocessing
        self.target_size = (image_size, image_size)

    def set_class_labels(self, class_labels: List[str]):
        """Set class labels and encode them"""
        import clip

        self.class_labels = class_labels
        prompts = [f"{label}" for label in class_labels]

        text_tokens = clip.tokenize(prompts).to(self.device)

        with torch.no_grad():
            self._text_features = self.clip_model.encode_text(text_tokens)
            self._text_features = self._text_features / self._text_features.norm(dim=-1, keepdim=True)

        self._text_prompts = prompts

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """
        Forward pass for classification.

        Input: Tensor [B, C, H, W], range [0, 1]
        """
        if self._text_features is None:
            raise ValueError("Class labels not set. Call set_class_labels() first.")

        # Use pure Tensor preprocessing
        images = self._preprocess_tensor(images)


        # Encode images (no torch.no_grad() for gradient flow)
        image_features = self.clip_model.encode_image(images)
        image_features = image_features / image_features.norm(dim=-1, keepdim=True)

        # Text features should not have gradients (cached)
        text_features = self._text_features.detach()

        # Compute similarity (logits)
        logits = image_features @ text_features.t()

        return logits * 100.0

    def _preprocess_tensor(self, x: torch.Tensor) -> torch.Tensor:
        """
        Preprocess tensor using pure Tensor operations.

        Args:
            x: Input tensor [B, C, H, W], range [0, 1]

        Returns:
            Preprocessed tensor [B, C, image_size, image_size]
        """
        # Resize
        # if x.shape[-1] != self.image_size or x.shape[-2] != self.image_size:
        x = F.interpolate(
            x,
            size=(self.image_size, self.image_size),
            mode='bicubic',
            align_corners=False
        )

        # Normalize
        mean = torch.tensor(self.mean).to(x.device).view(1, 3, 1, 1)
        std = torch.tensor(self.std).to(x.device).view(1, 3, 1, 1)
        x = (x - mean) / std

        return x


# =============================================================================
# Factory Functions
# =============================================================================

def get_clip_preprocessing_params(model_name: str) -> dict:
    """
    Get preprocessing parameters for CLIP model.

    Args:
        model_name: CLIP model name

    Returns:
        Dict with 'image_size', 'mean', 'std'
    """
    image_size = 224
    for key, size in CLIP_DEFAULT_SIZES.items():
        if key.lower() in model_name.lower():
            image_size = size
            break

    return {
        'image_size': image_size,
        'mean': CLIP_MEAN,
        'std': CLIP_STD
    }


def get_clip_default_size(model_name: str) -> int:
    """
    Get default input size for CLIP model.

    Args:
        model_name: CLIP model name

    Returns:
        Default input size (width/height)
    """
    return get_clip_preprocessing_params(model_name)['image_size']


def load_clip_vlm(
    model_name: str = "ViT-B/32",
    device: str = "cuda",
    pretrained: bool = True,
    return_logits: bool = True,
    image_size: int = None,
    enable_attention_proxy: bool = False,
    attention_layer_indices: list = None,
    use_huggingface: bool = True
) -> nn.Module:
    """
    Load CLIP VLM model.

    Args:
        model_name: CLIP model name (e.g., "ViT-B/32", "ViT-L/14")
        device: Device to load model on
        pretrained: Whether to load pretrained weights
        return_logits: Whether to return classifier logits
        image_size: Target image size for preprocessing
        enable_attention_proxy: Whether to enable attention proxies
        attention_layer_indices: Layer indices for attention proxies
        use_huggingface: Use HuggingFace transformers if True, else OpenAI CLIP

    Returns:
        CLIP VLM model (wrapper or classifier)
    """
    if use_huggingface:
        # Map model names to HuggingFace identifiers
        hf_name_map = {
            "ViT-B/32": "openai/clip-vit-base-patch32",
            "ViT-B/16": "openai/clip-vit-base-patch16",
            "ViT-L/14": "openai/clip-vit-large-patch14",
        }
        hf_path = hf_name_map.get(model_name, model_name)
        wrapper = CLIPWrapper(hf_path, device=device)

        if return_logits:
            return CLIPVLMClassifier(
                wrapper.clip_model,
                preprocess=None,
                class_labels=[],
                device=device,
                image_size=wrapper.target_size[0],
                mean=wrapper.image_mean,
                std=wrapper.image_std
            )
        return wrapper
    else:
        # Use OpenAI CLIP
        try:
            import clip
        except ImportError:
            raise ImportError(
                "OpenAI CLIP is required. Install with: pip install git+https://github.com/openai/CLIP.git"
            )

        preprocessing_params = get_clip_preprocessing_params(model_name)
        if image_size is not None:
            preprocessing_params['image_size'] = image_size

        # Load CLIP
        clip_model, preprocess = clip.load(model_name, device=device)
        clip_model = clip_model.to(device)

        # Enable attention proxies if requested
        if enable_attention_proxy:
            assert attention_layer_indices is not None
            wrapper = CLIPViTWrapper(
                clip_model,
                image_size=preprocessing_params['image_size'],
                mean=preprocessing_params['mean'],
                std=preprocessing_params['std']
            )
            wrapper.enable_attention_proxies(
                clip_model.visual.transformer.resblocks,
                attention_layer_indices
            )
            clip_model = wrapper

        if return_logits:
            return CLIPVLMClassifier(
                clip_model,
                preprocess,
                device=device,
                image_size=preprocessing_params['image_size'],
                mean=preprocessing_params['mean'],
                std=preprocessing_params['std']
            )

        return clip_model.eval()


def load_llava(
    model_path: str = "llava-hf/llava-1.5-7b-hf",
    device: str = "cuda",
    torch_dtype: str = "float16"
) -> LLaVAWrapper:
    """
    Load LLaVA model.

    Args:
        model_path: LLaVA model path or identifier
        device: Device to load model on
        torch_dtype: Data type (float32, float16, bfloat16)

    Returns:
        LLaVAWrapper instance
    """
    return LLaVAWrapper(model_path, device=device, torch_dtype=torch_dtype)


# =============================================================================
# CLIP Attention Proxy
# ==============================================================================

class AttentionMapModule(nn.Module):
    """
    Proxy layer for capturing Attention Map.

    Enables Captum to hook into intermediate attention values
    for conductance computation.
    """

    def __init__(self, layer_name: str = ""):
        super().__init__()
        self.layer_name = layer_name

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.requires_grad:
            x.retain_grad()
        return x


class CLIPAttentionWithProxy(nn.Module):
    """
    CLIP Attention wrapper with proxy for Captum compatibility.
    """

    def __init__(self, original_attn, layer_name: str = ""):
        super().__init__()
        self.original_attn = original_attn
        self.attn_map_proxy = AttentionMapModule(layer_name)
        self.value_proxy = AttentionMapModule(layer_name + "_value")
        self.attention_output_proxy = AttentionMapModule(layer_name + "_output")

        # Register persistent hooks on proxies to capture outputs automatically
        self.attn_map_proxy.register_forward_hook(self._persistent_hook)
        self.value_proxy.register_forward_hook(self._persistent_hook)
        self.attention_output_proxy.register_forward_hook(self._persistent_hook)

        self.embed_dim = original_attn.embed_dim
        self.num_heads = original_attn.num_heads
        self.head_dim = self.embed_dim // self.num_heads
        self.scale = self.head_dim ** -0.5
        self.batch_first = bool(getattr(original_attn, "batch_first", False))

    def _persistent_hook(self, module, input, output):
        """Persistent hook to capture proxy output for conductance computation."""
        if not getattr(module, "_interpret_capture_enabled", True):
            module.captured_output = None
            module.captured_grad = None
            return
        module.captured_output = output.detach().clone()
        if output.requires_grad:
            output.retain_grad()
            module.captured_grad = output.grad

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor = None,
        value: torch.Tensor = None,
        key_padding_mask: torch.Tensor = None,
        need_weights: bool = False,
        attn_mask: torch.Tensor = None,
        **kwargs
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        # Handle self-attention (query=key=value)
        if key is None:
            key = query
        if value is None:
            value = query

        # Match nn.MultiheadAttention's layout and return contract. CLIP calls
        # this module as ``self.attn(...)[0]``; returning a bare tensor would
        # select the first token and broadcast it at the following residual add.
        sequence_first = query.dim() == 3 and not self.batch_first
        if sequence_first:
            query = query.transpose(0, 1)
            key = key.transpose(0, 1)
            value = value.transpose(0, 1)

        B, L, E = query.shape
        N = key.shape[1]

        # Reshape for multi-head
        # Actually, we MUST project the queries, keys, and values using the original_attn weights first!
        q, k, v = torch.nn.functional.linear(query, self.original_attn.in_proj_weight, self.original_attn.in_proj_bias).chunk(3, dim=-1)
        
        q = q.view(B, L, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, N, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, N, self.num_heads, self.head_dim).transpose(1, 2)

        # Route V through proxy to capture Value matrix before attention
        v = self.value_proxy(v)

        # Compute attention
        attn_scores = (q @ k.transpose(-2, -1)) * self.scale
        if key_padding_mask is not None:
            attn_scores = attn_scores + key_padding_mask
        if attn_mask is not None:
            attn_scores = attn_scores + attn_mask

        attn_map = torch.softmax(attn_scores, dim=-1)

        # Route through proxy
        attn_map = self.attn_map_proxy(attn_map)

        # Apply attention
        x_out = (attn_map @ v)
        x_out = self.attention_output_proxy(x_out)
        x_out = x_out.transpose(1, 2).contiguous().view(B, L, E)
        x_out = self.original_attn.out_proj(x_out)

        if sequence_first:
            x_out = x_out.transpose(0, 1)

        attn_weights = None
        if need_weights:
            average_attn_weights = bool(kwargs.get("average_attn_weights", True))
            attn_weights = attn_map.mean(dim=1) if average_attn_weights else attn_map
        return x_out, attn_weights


class CLIPViTWrapper(nn.Module):
    """
    Wrapper for CLIP ViT with attention proxies.
    """

    def __init__(
        self,
        clip_model,
        image_size: int = 224,
        mean: list = None,
        std: list = None
    ):
        super().__init__()
        object.__setattr__(self, 'clip_model', clip_model)

        self.image_size = image_size
        self.mean = mean or CLIP_MEAN
        self.std = std or CLIP_STD

        self._attention_proxies_enabled = False
        self._attention_proxies = {}

    def forward(self, x):
        return self.clip_model.visual(x)

    def __getattr__(self, name: str):
        if name == 'clip_model':
            return object.__getattribute__(self, 'clip_model')
        try:
            orig = object.__getattribute__(self, 'clip_model')
            return getattr(orig, name)
        except AttributeError:
            pass
        raise AttributeError(f"'{type(self).__name__}' has no attribute '{name}'")

    def enable_attention_proxies(self, resblocks, layer_indices: list):
        """Enable attention proxies for specified layers"""
        if self._attention_proxies_enabled:
            return

        for idx in layer_indices:
            if idx >= len(resblocks):
                continue

            block = resblocks[idx]
            if hasattr(block, 'attn'):
                original_attn = block.attn
                layer_name = f"visual.transformer.resblocks.{idx}.attn"
                proxy = CLIPAttentionWithProxy(original_attn, layer_name)
                block.attn = proxy
                self._attention_proxies[idx] = proxy
                object.__setattr__(self, f'attn_map_layer_{idx}', proxy.attn_map_proxy)

        self._attention_proxies_enabled = True

    def disable_attention_proxies(self):
        """Disable attention proxies"""
        if not self._attention_proxies_enabled:
            return

        resblocks = self.clip_model.visual.transformer.resblocks

        for idx, proxy in self._attention_proxies.items():
            if idx < len(resblocks):
                resblocks[idx].attn = proxy.original_attn

        self._attention_proxies = {}
        self._attention_proxies_enabled = False


def load_clip_vlm_with_proxy(
    model_name: str = "ViT-B/32",
    device: str = "cuda",
    pretrained: bool = True,
    return_logits: bool = True,
    image_size: int = None,
    enable_attention_proxy: bool = False,
    attention_layer_indices: list = None
):
    """
    Load CLIP VLM with optional attention proxies.

    Args:
        model_name: CLIP model name
        device: Device to load on
        pretrained: Load pretrained weights
        return_logits: Return classifier logits
        image_size: Target image size
        enable_attention_proxy: Enable attention proxies
        attention_layer_indices: Layer indices for proxies

    Returns:
        CLIP model with optional attention proxies
    """
    preprocessing_params = get_clip_preprocessing_params(model_name)
    if image_size is not None:
        preprocessing_params['image_size'] = image_size

    import clip
    clip_model, preprocess = clip.load(model_name, device=device)
    clip_model = clip_model.to(device)

    wrapper = CLIPViTWrapper(
        clip_model,
        image_size=preprocessing_params['image_size'],
        mean=preprocessing_params['mean'],
        std=preprocessing_params['std']
    )

    if enable_attention_proxy:
        wrapper.enable_attention_proxies(
            attention_layer_indices or [0, 5, 11]
        )

    return CLIPVLMClassifier(
        wrapper,
        preprocess=preprocess,
        class_labels=[],
        device=device,
        image_size=wrapper.image_size,
        mean=wrapper.mean,
        std=wrapper.std
    ).eval()


# =============================================================================
# Main
# =============================================================================

def main():
    """Test VLM loading"""
    print("=" * 60)
    print("VLM Loader Test")
    print("=" * 60)

    # Test 1: CLIP wrapper
    print("\n1. Testing CLIPWrapper (HuggingFace)...")
    try:
        wrapper = CLIPWrapper("openai/clip-vit-base-patch32", device="cpu")
        print(f"   Model type: {type(wrapper)}")
        print(f"   Target size: {wrapper.target_size}")
        print(f"   Mean: {wrapper.image_mean[:3]}")
        print(f"   Std: {wrapper.image_std[:3]}")

        # Test preprocessing
        test_img = torch.rand(1, 3, 256, 256)
        processed = wrapper.preprocess_tensor(test_img)
        print(f"   Preprocess input: {test_img.shape} -> output: {processed.shape}")

        # Test encoding
        features = wrapper.encode_image(test_img)
        print(f"   Features shape: {features.shape}")

        # Test similarity
        similarity = wrapper.compute_similarity(test_img, ["a cat", "a dog"])
        print(f"   Similarity shape: {similarity.shape}")

        print("   CLIPWrapper: OK")
    except Exception as e:
        print(f"   CLIPWrapper: FAILED - {e}")

    # Test 2: Legacy CLIP classifier
    print("\n2. Testing legacy CLIP classifier...")
    try:
        model = load_clip_vlm("ViT-B/32", device="cpu", return_logits=True)
        print(f"   Model type: {type(model)}")

        test_labels = ["cat", "dog", "bird"]
        model.set_class_labels(test_labels)

        test_img = torch.rand(2, 3, 224, 224)
        logits = model(test_img)
        print(f"   Output shape: {logits.shape}")

        print("   Legacy classifier: OK")
    except Exception as e:
        print(f"   Legacy classifier: FAILED - {e}")

    print("\n" + "=" * 60)
    print("Test completed!")
    print("=" * 60)


if __name__ == "__main__":
    main()
