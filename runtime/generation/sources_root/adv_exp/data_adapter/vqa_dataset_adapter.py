"""
VQADatasetAdapter

Dataset adapter that returns class names instead of ImageNet IDs for VQA tasks.

Date: 2026-03-06
"""

from typing import Tuple, List, Optional
import torch
from pathlib import Path

from adv_exp.data_adapter import AdversarialDatasetAdapter, AdversarialDatasetConfig
from adv_exp.imagenet_label import refined_Label


class VQADatasetAdapter:
    """
    Wrapper for AdversarialDatasetAdapter that converts ImageNet IDs to class names.

    This adapter is designed for VQA/similarity tasks where we need class names
    instead of numeric ImageNet IDs.

    Usage:
        dataset = VQADatasetAdapter(base_adapter, class_names)
        clean_img, adv_img, class_name = dataset.get_pair(idx)
    """

    def __init__(
        self,
        base_adapter: AdversarialDatasetAdapter,
        class_names: List[str],
    ):
        """
        Initialize VQA dataset adapter.

        Args:
            base_adapter: Base AdversarialDatasetAdapter
            class_names: List of class names available in the task
        """
        self.base_adapter = base_adapter
        self.class_names = class_names

        # Build ImageNet ID to class name mapping
        self._build_imgnet_to_name_mapping()

    def _build_imgnet_to_name_mapping(self):
        """Build mapping from ImageNet ID to class name"""
        self.imgnet_to_name = {}
        for name in self.class_names:
            # Find matching ImageNet ID
            for imgnet_id, label_name in refined_Label.items():
                if label_name == name:
                    self.imgnet_to_name[int(imgnet_id)] = name
                    break

    @property
    def filenames(self) -> List[str]:
        """Get list of filenames"""
        return self.base_adapter.filenames

    @property
    def labels(self):
        """Get labels"""
        return self.base_adapter.labels

    def __len__(self) -> int:
        """Get dataset length"""
        return len(self.base_adapter)

    def get_pair(
        self,
        idx: int,
        apply_transform: bool = False
    ) -> Tuple[torch.Tensor, torch.Tensor, str]:
        """
        Get (clean_img, adv_img, class_name) triplet

        Args:
            idx: Index of the sample
            apply_transform: If True, apply resize

        Returns:
            Tuple of (clean_tensor, adv_tensor, class_name) - raw tensors in range [0, 1]
        """
        clean_img, adv_img, class_ids = self.base_adapter.get_pair(idx, apply_transform)

        # Convert ImageNet ID to class name
        if class_ids and len(class_ids) > 0:
            imgnet_id = class_ids[0]
            class_name = self.imgnet_to_name.get(imgnet_id, self.class_names[0] if self.class_names else "")
        else:
            class_name = self.class_names[0] if self.class_names else ""

        return clean_img, adv_img, class_name

    def parse_class_name(self, filename: str) -> str:
        """Parse class name from filename (same as base adapter)"""
        return self.base_adapter.parse_class_name(filename)

    def get_class_names(self) -> List[str]:
        """Get list of all unique class names in the dataset"""
        unique_names = set()
        for filename in self.filenames:
            class_name = self.parse_class_name(filename)
            unique_names.add(class_name)
        return list(unique_names)
