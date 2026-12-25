"""
Dataset Adapter Classes for Interpretability

This module defines DatasetAdapter abstract class and concrete implementations
for ImageNet and other datasets.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import torch
from torch.utils.data import Dataset as TorchDataset, DataLoader
from torchvision import transforms


@dataclass
class DatasetStats:
    """
    Statistics for a dataset
    """
    num_samples: int = 0
    num_classes: int = 0
    image_size: Tuple[int, int] = (224, 224)
    num_channels: int = 3
    class_names: List[str] = field(default_factory=list)
    class_distribution: Optional[Dict[str, float]] = None


@dataclass
class DatasetConfig:
    """
    Configuration for dataset loading
    """
    name: str
    root_dir: str
    split: str = "train"
    image_size: int = 224
    batch_size: int = 32
    num_workers: int = 4
    shuffle: bool = True
    drop_last: bool = False
    pin_memory: bool = True
    download: bool = False


class DatasetAdapter(ABC):
    """
    Abstract adapter for different datasets

    This class provides a unified interface for working with different datasets
    for interpretability analysis and training.

    Usage:
        adapter = ImageNetDatasetAdapter(config)
        dataset = adapter.get_dataset()
        dataloader = adapter.get_dataloader()
        stats = adapter.get_statistics()
    """

    def __init__(self, config: DatasetConfig):
        self.config = config
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.dataset: Optional[TorchDataset] = None

    @abstractmethod
    def get_dataset(self) -> TorchDataset:
        """
        Get PyTorch Dataset

        Returns:
            PyTorch Dataset object
        """
        pass

    @abstractmethod
    def get_dataloader(self) -> DataLoader:
        """
        Get a PyTorch DataLoader

        Returns:
            DataLoader object for batched data loading
        """
        pass

    @abstractmethod
    def get_statistics(self) -> DatasetStats:
        """
        Get statistics about dataset

        Returns:
            DatasetStats object with dataset metadata
        """
        pass

    @abstractmethod
    def get_class_names(self) -> Optional[List[str]]:
        """
        Get class names for dataset

        Returns:
            List of class names or None
        """
        pass

    def get_sample(self, index: int) -> Tuple[torch.Tensor, int]:
        """
        Get a single sample from dataset

        Args:
            index: Index of the sample

        Returns:
            Tuple of (image, label)
        """
        if self.dataset is not None:
            return self.dataset[index]
        raise RuntimeError("Dataset not loaded")

    def __len__(self) -> int:
        """Get dataset length"""
        if self.dataset is not None:
            return len(self.dataset)
        return 0

    def get_num_batches(self) -> int:
        """Get number of batches"""
        if self.dataset is not None:
            return (len(self.dataset) + self.config.batch_size - 1) // self.config.batch_size
        return 0


class ImageNetDatasetAdapter(DatasetAdapter):
    """
    Adapter for ImageNet dataset

    ImageNet is the standard dataset for image classification with 1000 classes.
    """

    def __init__(self, config: DatasetConfig):
        super().__init__(config)

        # Standard ImageNet class names
        self.imagenet_classes = [
            "tench", "goldfish", "great_white_shark", "tiger_shark",
            "hammerhead", "electric_ray", "stingray", "cock", "house_fly",
            "house spider", "hermit", "rock_crab", "fiddler_crab",
            "supernova", "white_sturgeon", "lesser", "common_newt",
            "hedgehog", "porcupine", "white-tailed_deer", "mule_deer",
            "zebra", "japanese_spaniel", "fox", "red_fox", "dog", "coyote",
            "wolf", "chihuahua", "japanese_spaniel", "papillon",
            "terrier", "great_white_shark", "great_pyrenees", "greyhound",
            "labrador", "saint_bernard", "collie", "pembroke",
            "corgi", "kuvasz", "miniature_pinscher", "norfolk_terrier",
            "australian_terrier", "sheepdog", "afghan_hound", "basset",
            "beagle", "bedlington_terrier", "bermese_mountain_dog",
            "bloodhound", "bluetick_coonhound", "border_collie", "borzoi",
            "boston_terrier", "bouvier_des_flandres", "boxer",
            "bracco_italiano", "brittany_spaniel", "brussels_griffon",
            "bull_terrier", "bullmastiff", "cairn_terrier", "cardigan_welsh_corgi",
            "chihuahua", "chinese_crested_dog", "chow_chow",
            "clumber_spaniel", "cocker_spaniel", "collie",
            "coonhound", "curly_coated_retriever", "dachshund",
            "dhole", "dingo", "doberman_pinscher", "english_cocker_spaniel",
            "english_foxhound", "english_setter", "english_springer_spaniel",
            "flat_coated_retriever", "fox_terrier",
            "french_bulldog", "french_spaniel", "german_pinscher",
            "german_shorthaired_pointer", "german_wirehaired_pointer",
            "german_spitz", "golden_retriever", "golden_retriever",
            "goldendoodle", "gordon_setter", "great_dane",
            "great_pyrenees", "greyhound", "groenendael",
            "havanese", "ibizan_hound", "irish_setter",
            "irish_water_spaniel", "irish_wolfhound", "italian_greyhound",
            "jack_russell_terrier", "japanese_chin", "japanese_spaniel",
            "japanese_spitz", "keeshond", "kerry_blue_terrier",
            "komondor", "kuvasz", "labrador_retriever",
            "lakeland_terrier", "leonberger", "lhasa_apso",
            "lowchen", "maltese", "maltese_dog", "mastiff",
            "miniature_schnauzer", "newfoundland", "norfolk_terrier",
            "norwegian_buhund", "norwegian_elkhound", "norwich_terrier",
            "norwegian_lundehund", "otterhound", "papillon",
            "pembroke_welsh_corgi", "pomeranian", "poodle",
            "pug", "rhodesian_ridgeback", "rottweiler",
            "saint_bernard", "saluki", "samoyed", "schipperke",
            "scottish_terrier", "sealyham_terrier", "shetland_sheepdog",
            "shiba_inu", "silky_terrier", "soft_coated_wheaten_terrier",
            "spanish_mastiff", "spinone_italiano",
            "st_bernard", "sussex_spaniel", "swedish_vallhund",
            "tibetan_mastiff", "toy_manchester_terrier", "vizsla",
            "weimaraner", "welsh_corgi", "welsh_springer_spaniel",
            "west_highland_white_terrier", "whippet", "wirehaired_fox_terrier",
            "yorkshire_terrier", "boxer", "bracco_italiano",
            "brittany_spaniel", "brittany", "brussels_griffon",
            "bull_terrier", "bullmastiff", "cairn_terrier",
            "cardigan_welsh_corgi", "chihuahua", "chinese_crested_dog",
            "chow_chow", "clumber_spaniel", "cocker_spaniel",
            "collie", "coonhound", "curly_coated_retriever", "dachshund",
            "dhole", "dingo", "doberman_pinscher", "english_cocker_spaniel",
            "english_foxhound", "english_setter", "english_springer_spaniel",
            "flat_coated_retriever", "fox_terrier",
            "french_bulldog", "french_spaniel", "german_pinscher",
            "german_shorthaired_pointer", "german_wirehaired_pointer",
            "german_spitz", "golden_retriever", "golden_retriever",
            "goldendoodle", "gordon_setter", "great_dane",
            "great_pyrenees", "greyhound", "groenendael",
            "havanese", "ibizan_hound", "irish_setter",
            "irish_water_spaniel", "irish_wolfhound", "italian_greyhound",
            "jack_russell_terrier", "japanese_chin", "japanese_spaniel",
            "japanese_spitz", "keeshond", "kerry_blue_terrier",
            "komondor", "kuvasz", "labrador_retriever",
            "lakeland_terrier", "leonberger", "lhasa_apso",
            "lowchen", "maltese", "maltese_dog", "mastiff",
            "miniature_schnauzer", "newfoundland", "norfolk_terrier",
            "norwegian_buhund", "norwegian_elkhound", "norwich_terrier",
            "norwegian_lundehund", "otterhound", "papillon",
            "pembroke_welsh_corgi", "pomeranian", "poodle",
            "pug", "rhodesian_ridgeback", "rottweiler",
            "saint_bernard", "saluki", "samoyed", "schipperke",
            "scottish_terrier", "sealyham_terrier", "shetland_sheepdog",
            "shiba_inu", "silky_terrier", "soft_coated_wheaten_terrier",
            "spanish_mastiff", "spinone_italiano",
            "st_bernard", "sussex_spaniel", "swedish_vallhund",
            "tibetan_mastiff", "toy_manchester_terrier", "vizsla",
            "weimaraner", "welsh_corgi", "welsh_springer_spaniel",
            "west_highland_white_terrier", "whippet", "wirehaired_fox_terrier",
            "yorkshire_terrier"
        ]

    def get_dataset(self) -> TorchDataset:
        """Get ImageNet dataset"""
        from torchvision import datasets, transforms

        transform = transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(self.config.image_size),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])

        # Load ImageNet
        self.dataset = datasets.ImageNet(
            root=self.config.root_dir,
            split=self.config.split,
            transform=transform,
            download=self.config.download
        )

        return self.dataset

    def get_dataloader(self) -> DataLoader:
        """Get a DataLoader for ImageNet"""
        if self.dataset is None:
            self.get_dataset()

        return DataLoader(
            self.dataset,
            batch_size=self.config.batch_size,
            shuffle=self.config.shuffle,
            num_workers=self.config.num_workers,
            pin_memory=self.config.pin_memory,
            drop_last=self.config.drop_last
        )

    def get_statistics(self) -> DatasetStats:
        """Get ImageNet statistics"""
        if self.dataset is None:
            self.get_dataset()

        # Compute class distribution
        class_counts = {}
        for _, label in self.dataset.samples:
            class_name = self.imagenet_classes[label]
            class_counts[class_name] = class_counts.get(class_name, 0) + 1

        return DatasetStats(
            num_samples=len(self.dataset),
            num_classes=1000,
            image_size=(self.config.image_size, self.config.image_size),
            num_channels=3,
            class_names=self.imagenet_classes,
            class_distribution=class_counts
        )

    def get_class_names(self) -> Optional[List[str]]:
        """Get ImageNet class names"""
        return self.imagenet_classes

    def get_sample_by_class(self, class_name: str) -> Tuple[torch.Tensor, int]:
        """
        Get a sample by class name

        Args:
            class_name: Name of the class

        Returns:
            Tuple of (image, label)
        """
        if class_name in self.imagenet_classes:
            label = self.imagenet_classes.index(class_name)
            return self.get_sample(label)
        else:
            raise ValueError(f"Class {class_name} not found in ImageNet")


class GenericImageDatasetAdapter(DatasetAdapter):
    """
    Generic adapter for image folders
    """

    def __init__(self, config: DatasetConfig):
        super().__init__(config)

    def get_dataset(self) -> TorchDataset:
        """Get a generic image folder dataset"""
        from torchvision import datasets, transforms

        transform = transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(self.config.image_size),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])

        self.dataset = datasets.ImageFolder(
            root=self.config.root_dir,
            transform=transform
        )

        return self.dataset

    def get_dataloader(self) -> DataLoader:
        """Get a DataLoader"""
        if self.dataset is None:
            self.get_dataset()

        return DataLoader(
            self.dataset,
            batch_size=self.config.batch_size,
            shuffle=self.config.shuffle,
            num_workers=self.config.num_workers,
            pin_memory=self.config.pin_memory,
            drop_last=self.config.drop_last
        )

    def get_statistics(self) -> DatasetStats:
        """Get dataset statistics"""
        if self.dataset is None:
            self.get_dataset()

        return DatasetStats(
            num_samples=len(self.dataset),
            num_classes=len(self.dataset.classes),
            image_size=(self.config.image_size, self.config.image_size),
            num_channels=3,
            class_names=self.dataset.classes,
            class_distribution=None
        )

    def get_class_names(self) -> Optional[List[str]]:
        """Get class names"""
        if self.dataset is None:
            self.get_dataset()
        return self.dataset.classes

    def get_sample_by_class(self, class_name: str) -> Tuple[torch.Tensor, int]:
        """Get a sample by class name"""
        if self.dataset is None:
            self.get_dataset()

        # Find samples for the requested class
        class_idx = self.dataset.class_to_idx[class_name]
        for idx, (_, label) in enumerate(self.dataset.samples):
            if label == class_idx:
                return self.get_sample(idx)

        raise ValueError(f"Class {class_name} not found in dataset")


# =============================================================================
# Adversarial Dataset Adapter
# =============================================================================

@dataclass
class AdversarialDatasetConfig(DatasetConfig):
    """Configuration for adversarial dataset"""
    clean_folder: str = "out_images_exemplar"  # Clean
    adv_folder: str = "out_images"              # Adv
    labels_file: str = "labels.txt"


class AdversarialDatasetAdapter(DatasetAdapter):
    """
    Adapter for adversarial dataset with paired clean/adv images

    Dataset format:
        root/
        ├── labels.txt                 # Format: 'filename', [class_ids]
        ├── out_images/               # Clean images
        │   └── filename.png
        └── out_images_exemplar/     # Adversarial images
            └── filename.png
    """

    def __init__(self, config: AdversarialDatasetConfig):
        super().__init__(config)
        self.labels: Dict[str, List[int]] = {}
        self.filenames: List[str] = []
        self._load_labels()

    def _load_labels(self) -> None:
        """Load labels.txt"""
        import ast

        labels_path = Path(self.config.root_dir) / self.config.labels_file
        if not labels_path.exists():
            raise FileNotFoundError(f"Labels file not found: {labels_path}")

        with open(labels_path, 'r') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                # Parse format: 'filename', [class_ids]
                parts = line.split(', [')
                filename = parts[0].strip("'")
                class_ids_str = '[' + parts[1].rstrip(']') + ']'
                class_ids = ast.literal_eval(class_ids_str)
                self.labels[filename] = class_ids
                self.filenames.append(filename)

    def get_dataset(self) -> TorchDataset:
        """Not applicable for adversarial dataset"""
        raise NotImplementedError("AdversarialDatasetAdapter does not use standard dataset")

    def get_dataloader(self) -> DataLoader:
        """Not applicable for adversarial dataset"""
        raise NotImplementedError("AdversarialDatasetAdapter does not use standard dataloader")

    def get_statistics(self) -> DatasetStats:
        """Get statistics about the adversarial dataset"""
        # Collect unique class names
        class_names = []
        for filename in self.filenames:
            name = filename.rsplit('_', 1)[0].replace(',', ' ')
            class_names.append(name)
        unique_classes = list(set(class_names))

        return DatasetStats(
            num_samples=len(self.filenames),
            num_classes=len(unique_classes),
            image_size=(self.config.image_size, self.config.image_size),
            num_channels=3,
            class_names=unique_classes,
            class_distribution=None
        )

    def get_class_names(self) -> Optional[List[str]]:
        """Get unique class names from filenames"""
        class_names = []
        for filename in self.filenames:
            name = filename.rsplit('_', 1)[0].replace(',', ' ')
            class_names.append(name)
        return list(set(class_names))

    def get_pair(
        self,
        idx: int,
        apply_transform: bool = False
    ) -> Tuple[torch.Tensor, torch.Tensor, List[int]]:
        """
        Get (clean_img, adv_img, class_ids) triplet

        Note: Transformation (resize + normalize) is NOT applied here.
        According to Rule 4: Transformation should be defined in surrogate model,
        not in dataset adapter. The caller (SurrogateTask) should apply its own preprocessing.

        Args:
            idx: Index of the sample
            apply_transform: If True, apply resize. Normalization should always be done by SurrogateTask.

        Returns:
            Tuple of (clean_tensor, adv_tensor, class_ids) - raw tensors in range [0, 1]
        """
        filename = self.filenames[idx]
        class_ids = self.labels[filename]

        # Paths
        clean_path = Path(self.config.root_dir) / self.config.clean_folder / filename
        adv_path = Path(self.config.root_dir) / self.config.adv_folder / filename

        if not clean_path.exists():
            raise FileNotFoundError(f"Clean image not found: {clean_path}")
        if not adv_path.exists():
            raise FileNotFoundError(f"Adv image not found: {adv_path}")

        # Load images - just PIL Image -> Tensor [0, 1], no normalization
        from PIL import Image

        clean_img = Image.open(clean_path).convert('RGB')
        adv_img = Image.open(adv_path).convert('RGB')

        # Convert to tensor (without normalization - done by SurrogateTask)
        to_tensor = transforms.ToTensor()
        clean_tensor = to_tensor(clean_img)
        adv_tensor = to_tensor(adv_img)

        # Optional resize (but NOT normalization - that's done by SurrogateTask)
        if apply_transform:
            resize = transforms.Resize((self.config.image_size, self.config.image_size))
            clean_tensor = resize(clean_tensor)
            adv_tensor = resize(adv_tensor)

        # Return raw tensors [0, 1] - normalization done by SurrogateTask
        return clean_tensor, adv_tensor, class_ids

    def __len__(self) -> int:
        return len(self.filenames)

    def parse_class_name(self, filename: str) -> str:
        """
        Parse class name from filename

        Example: "dog,Chihuahua_0.png" -> "dog Chihuahua"
        """
        # Keep only the text before the comma.
        name = filename.rsplit('_', 1)[0]
        name = name.replace(',', ' ')
        return name


def create_dataset_adapter(
    dataset_name: str,
    config: DatasetConfig
) -> DatasetAdapter:
    """
    Factory function to create appropriate dataset adapter

    Args:
        dataset_name: Name of the dataset ("imagenet", "cifar10", "cifar100", etc.)
        config: DatasetConfig object

    Returns:
        Appropriate DatasetAdapter instance
    """
    name_lower = dataset_name.lower()

    if "imagenet" in name_lower:
        return ImageNetDatasetAdapter(config)
    else:
        # Default to generic image folder adapter
        return GenericImageDatasetAdapter(config)
