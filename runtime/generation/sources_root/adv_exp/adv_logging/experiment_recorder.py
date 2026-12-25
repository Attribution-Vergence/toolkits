"""
Experiment Recorder - Unified Recording for Config, Source, and Datasets

This module provides a unified interface for recording experiment artifacts
including config snapshots, source code backups, and dataset registrations.

Also includes TensorBoard/WandB integration for progress and resource tracking.

Usage:
    from adv_exp.adv_logging import ExperimentRecorder

    recorder = ExperimentRecorder(
        project_name="mf_adv",
        experiment_type="attack",
        experiment_id="exp_001"
    )

Date: 2026-03-15
"""

import os
import json
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

# =============================================================================
# TensorBoard/WandB Integration
# =============================================================================

# Try to import TensorBoard and WandB
try:
    from torch.utils.tensorboard import SummaryWriter as TensorBoardWriter
    TENSORBOARD_AVAILABLE = True
except ImportError:
    TENSORBOARD_AVAILABLE = False
    TensorBoardWriter = None

try:
    import wandb
    WANDB_AVAILABLE = True
except ImportError:
    WANDB_AVAILABLE = False


class ProgressTracker:
    """Progress tracker using TensorBoard or WandB for logging"""

    def __init__(
        self,
        backend: str = "tensorboard",
        log_dir: Optional[str] = None,
        project: Optional[str] = None,
        entity: Optional[str] = None,
        run_name: Optional[str] = None,
        tags: Optional[List[str]] = None,
        offline: bool = False,
        wandb_api_key: Optional[str] = None
    ):
        self.backend = backend
        self.log_dir = Path(log_dir) if log_dir else Path("runs")
        self.log_dir.mkdir(parents=True, exist_ok=True)

        self.steps: Dict[str, Dict[str, Any]] = {}

        if backend == "tensorboard" and TENSORBOARD_AVAILABLE:
            self.writer = TensorBoardWriter(str(self.log_dir))
        elif backend == "wandb" and WANDB_AVAILABLE:
            if wandb_api_key:
                wandb.login(key=wandb_api_key)
            self.writer = wandb.init(
                project=project,
                entity=entity,
                name=run_name,
                tags=tags or [],
                dir=str(self.log_dir),
                mode="offline" if offline else "online"
            )
        else:
            print(f"Warning: {backend} not available, using mock logger")
            self.writer = None

    def log_step(self, step_name: str, status: str, step_num: int, metrics: Optional[Dict[str, Any]] = None):
        self.steps[step_name] = {
            "status": status,
            "step_num": step_num,
            "metrics": metrics or {},
            "timestamp": datetime.now()
        }

        if self.writer is not None:
            prefix = f"progress/{step_name}"
            status_value = 1.0 if status == "completed" else 0.0

            if self.backend == "tensorboard":
                self.writer.add_scalar(f"{prefix}/status", status_value, step_num)
                if metrics:
                    for key, value in metrics.items():
                        self.writer.add_scalar(f"{prefix}/{key}", value, step_num)
                self.writer.flush()
            elif self.backend == "wandb":
                log_data = {f"{prefix}/status": status_value}
                if metrics:
                    for key, value in metrics.items():
                        log_data[f"{prefix}/{key}"] = value
                self.writer.log(log_data, step=step_num)

    def log_metric(self, name: str, value: Any, step: Optional[int] = None):
        if self.writer is not None:
            if self.backend == "tensorboard":
                self.writer.add_scalar(name, value, step)
                self.writer.flush()
            elif self.backend == "wandb":
                self.writer.log({name: value}, step=step)

    def log_metrics(self, metrics: Dict[str, Any], step: Optional[int] = None):
        if self.writer is not None:
            if self.backend == "tensorboard":
                for name, value in metrics.items():
                    self.writer.add_scalar(name, value, step)
                self.writer.flush()
            elif self.backend == "wandb":
                self.writer.log(metrics, step=step)

    def log_image(self, tag: str, image: Any, step: Optional[int] = None):
        if self.writer is not None:
            if self.backend == "tensorboard":
                self.writer.add_image(tag, image, step)
                self.writer.flush()
            elif self.backend == "wandb":
                self.writer.log({tag: wandb.Image(image)}, step=step)

    def log_figure(self, tag: str, figure: Any, step: Optional[int] = None):
        if self.writer is not None:
            if self.backend == "tensorboard":
                self.writer.add_figure(tag, figure, step)
                self.writer.flush()
            elif self.backend == "wandb":
                self.writer.log({tag: wandb.Image(figure)}, step=step)

    def update_status(self, step_name: str, status: str, step_num: int):
        if step_name in self.steps:
            self.steps[step_name]["status"] = status
            self.log_step(step_name, status, step_num)

    def get_status(self, step_name: str) -> Optional[str]:
        return self.steps.get(step_name, {}).get("status")

    def is_complete(self) -> bool:
        return all(step.get("status") == "completed" for step in self.steps.values())

    def close(self):
        if self.writer is not None:
            if self.backend == "tensorboard":
                self.writer.close()
            elif self.backend == "wandb":
                self.writer.finish()


class ResourceTracker:
    """Resource tracker using TensorBoard or WandB for logging"""

    def __init__(self, progress_tracker: ProgressTracker, track_interval: int = 10):
        self.progress_tracker = progress_tracker
        self.track_interval = track_interval
        self.start_time: Optional[datetime] = None
        self.last_track_time: Optional[float] = None
        self.peak_memory_mb: float = 0.0
        self.gpu_memory_mb: float = 0.0
        self.step_count: int = 0

    def start(self):
        self.start_time = datetime.now()
        self.last_track_time = self.start_time.timestamp()
        self.progress_tracker.log_step("experiment", "started", 0)

    def end(self):
        if self.start_time is None:
            return
        end_time = datetime.now()
        duration = (end_time - self.start_time).total_seconds()
        self.progress_tracker.log_metric("resources/duration_seconds", duration, self.step_count)
        self.progress_tracker.log_metric("resources/peak_memory_mb", self.peak_memory_mb, self.step_count)
        self.progress_tracker.log_step("experiment", "completed", self.step_count, {
            "duration_seconds": duration,
            "peak_memory_mb": self.peak_memory_mb
        })

    def log_gpu_stats(self, step: int):
        self.step_count = step
        try:
            import torch
            if torch.cuda.is_available():
                gpu_memory_mb = torch.cuda.max_memory_allocated(0) / (1024 * 1024)
                self.gpu_memory_mb = gpu_memory_mb
                self.peak_memory_mb = max(self.peak_memory_mb, gpu_memory_mb)
                self.progress_tracker.log_metric("resources/gpu_memory_mb", gpu_memory_mb, step)
                self.progress_tracker.log_metric("resources/peak_memory_mb", self.peak_memory_mb, step)
                try:
                    import pynvml
                    pynvml.nvmlInit()
                    handle = pynvml.nvmlDeviceGetHandleByIndex(0)
                    util = pynvml.nvmlDeviceGetUtilizationRates(handle)
                    self.progress_tracker.log_metric("resources/gpu_utilization_percent", util.gpu, step)
                    pynvml.nvmlShutdown()
                except ImportError:
                    pass
        except Exception:
            pass

    def update(self, step: int):
        if self.start_time is None:
            self.start()
        current_time = datetime.now().timestamp()
        if current_time - self.last_track_time >= self.track_interval:
            self.log_gpu_stats(step)
            self.last_track_time = current_time


class ConfigFilters:
    """Filters for querying experiment logs"""
    def __init__(
        self,
        experiment_id: Optional[str] = None,
        model: Optional[str] = None,
        task: Optional[str] = None,
        status: Optional[str] = None,
        date_from: Optional[datetime] = None,
        date_to: Optional[datetime] = None
    ):
        self.experiment_id = experiment_id
        self.model = model
        self.task = task
        self.status = status
        self.date_from = date_from
        self.date_to = date_to


# =============================================================================
# Experiment Recorder
# =============================================================================

@dataclass
class ExperimentRecord:
    """Experiment record"""
    experiment_id: str
    project_name: str
    experiment_type: str
    created_at: datetime
    config_snapshot: Optional[Dict[str, Any]] = None
    source_backup_path: Optional[str] = None
    datasets: List[Dict[str, Any]] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "experiment_id": self.experiment_id,
            "project_name": self.project_name,
            "experiment_type": self.experiment_type,
            "created_at": self.created_at.isoformat(),
            "config_snapshot": self.config_snapshot,
            "source_backup_path": self.source_backup_path,
            "datasets": self.datasets,
            "metadata": self.metadata
        }


class ExperimentRecorder:
    """
    Unified recorder for experiment artifacts.

    Automatically organizes outputs in:
        log_root/project_name/experiment_type/experiment_id/

    Example:
        log/mf_adv/attack/exp_001/
        ├── config.yaml           # Config snapshot
        ├── source/               # Source code backup
        ├── datasets/             # Generated datasets
        └── record.json           # This experiment record
    """

    def __init__(
        self,
        project_name: str,
        experiment_type: str,
        experiment_id: str,
        log_root: str = "logs",
        enable_config: bool = True,
        enable_source_backup: bool = True,
        enable_dataset_registration: bool = True,
        source_dirs: Optional[List[str]] = None,
        config: Optional[Dict[str, Any]] = None,
    ):
        self.project_name = project_name
        self.experiment_type = experiment_type
        self.experiment_id = experiment_id
        self.log_root = Path(log_root)

        self.enable_config = enable_config
        self.enable_source_backup = enable_source_backup
        self.enable_dataset_registration = enable_dataset_registration
        self.source_dirs = source_dirs or [
            "sources_root/interpret",
            "sources_root/surrogate_models",
            "sources_root/adv_exp",
        ]
        self.config = config

        # Create experiment directory
        self.exp_dir = self.log_root / project_name / experiment_type / experiment_id
        self.exp_dir.mkdir(parents=True, exist_ok=True)

        # Subdirectories
        self.source_dir = self.exp_dir / "source"
        self.datasets_dir = self.exp_dir / "datasets"

        # Initialize record
        self.record = ExperimentRecord(
            experiment_id=experiment_id,
            project_name=project_name,
            experiment_type=experiment_type,
            created_at=datetime.now(),
        )

        # Auto-save if config provided
        if config and enable_config:
            self.save_config(config)

    @property
    def path(self) -> str:
        """Get experiment directory path."""
        return str(self.exp_dir)

    # =============================================================================
    # Path Management
    # =============================================================================

    # Category to subdirectory mapping
    CATEGORY_DIRS = {
        "dataset": "datasets",
        "model": "checkpoints",
        "visualization": "visualizations",
        "interpret": "interpret",
        "curve": "training_curves",
        "source": "source",
        "log": "logs",
        "output": "outputs",
        "cache": "cache",
        "temp": "temp",
    }

    def get_path(self, category: str, name: str = None, create: bool = True) -> str:
        """
        Get path for a specific category and name.

        Args:
            category: Category name (e.g., "dataset", "model", "visualization")
            name: Optional specific name within the category (e.g., "adversarial", "clean")
            create: Whether to create the directory if it doesn't exist

        Returns:
            Absolute path to the directory

        Example:
            # Get datasets directory
            datasets_path = recorder.get_path("dataset")
            # Returns: "logs/mf_adv/attack/exp_001/datasets"

            # Get adversarial examples directory within datasets
            adv_path = recorder.get_path("dataset", "adversarial")
            # Returns: "logs/mf_adv/attack/exp_001/datasets/adversarial"

            # Get clean examples directory
            clean_path = recorder.get_path("dataset", "clean")
            # Returns: "logs/mf_adv/attack/exp_001/datasets/clean"
        """
        # Get base directory for category
        base_dir = self.CATEGORY_DIRS.get(category.lower(), category.lower())

        # Build path
        if name:
            # Category + name: datasets/adversarial
            sub_path = self.exp_dir / base_dir / name
        else:
            # Category only: datasets
            sub_path = self.exp_dir / base_dir

        if create:
            sub_path.mkdir(parents=True, exist_ok=True)

        return str(sub_path)

    def get_output_path(self, category: str, name: str = None, filename: str = None, create: bool = True) -> str:
        """
        Get output file path within a category subdirectory.

        Args:
            category: Category name (e.g., "dataset", "model", "visualization")
            name: Optional specific name within the category
            filename: Optional filename (if None, returns directory path)
            create: Whether to create the directory if it doesn't exist

        Returns:
            Absolute path to the file or directory

        Example:
            # Get file path in dataset category
            output_path = recorder.get_output_path("dataset", "adversarial", "examples.pt")
            # Returns: "logs/.../datasets/adversarial/examples.pt"

            # Get directory path only
            dir_path = recorder.get_output_path("dataset", "adversarial")
            # Returns: "logs/.../datasets/adversarial"
        """
        dir_path = self.get_path(category, name, create=create)

        if filename:
            return str(Path(dir_path) / filename)
        return dir_path

    def register_artifact(
        self,
        name: str,
        path: Union[str, Path],
        artifact_type: str = "general",
        metadata: Optional[Dict[str, Any]] = None,
    ) -> str:
        """
        Register an artifact (file or directory) with the recorder.

        Args:
            name: Artifact name/identifier
            path: Path to the artifact (file or directory)
            artifact_type: Type of artifact (e.g., "dataset", "model", "image", "json")
            metadata: Optional metadata dict

        Returns:
            Artifact ID

        Example:
            # After generating adversarial examples
            recorder.register_artifact(
                name="adversarial_examples",
                path=output_dir,
                artifact_type="dataset",
                metadata={"num_samples": 100, "format": "png"}
            )
        """
        self.exp_dir.mkdir(parents=True, exist_ok=True)

        # Create artifacts directory
        artifacts_dir = self.exp_dir / "artifacts"
        artifacts_dir.mkdir(parents=True, exist_ok=True)

        # Determine subdirectory based on artifact_type
        type_dir = self.SUB_DIRS.get(artifact_type, artifact_type)
        artifact_subdir = artifacts_dir / type_dir
        artifact_subdir.mkdir(parents=True, exist_ok=True)

        # Create manifest
        artifact_id = f"{self.experiment_id}_{name}"
        artifact_entry = {
            "artifact_id": artifact_id,
            "artifact_name": name,
            "artifact_type": artifact_type,
            "artifact_path": str(path),
            "metadata": metadata or {},
            "registered_at": datetime.now().isoformat()
        }

        manifest_path = artifact_subdir / f"{name}_manifest.json"
        with open(manifest_path, "w") as f:
            json.dump(artifact_entry, f, indent=2)

        # Add to record
        if "artifacts" not in self.record.metadata:
            self.record.metadata["artifacts"] = []
        self.record.metadata["artifacts"].append(artifact_entry)

        self._save_record()
        return artifact_id

    def save_config(self, config: Dict[str, Any], filename: str = "config.yaml"):
        """Save config snapshot."""
        import yaml

        config_path = self.exp_dir / filename
        with open(config_path, "w") as f:
            yaml.dump(config, f, default_flow_style=False, sort_keys=False)

        self.record.config_snapshot = {
            "path": str(config_path),
            "config": config
        }
        self._save_record()

    def backup_source(self) -> str:
        """Backup source code."""
        if not self.enable_source_backup:
            return ""

        self.source_dir.mkdir(parents=True, exist_ok=True)

        from .source_backup import SourceBackup

        backup = SourceBackup(backup_root=str(self.source_dir))
        result = backup.backup_experiment(
            experiment_id=self.experiment_id,
            source_dirs=self.source_dirs,
        )

        self.record.source_backup_path = result.backup_path
        self._save_record()

        return result.backup_path

    def register_dataset(
        self,
        dataset_name: str,
        dataset_path: Union[str, Path],
        statistics: Optional[Dict[str, Any]] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> str:
        """Register a generated dataset."""
        if not self.enable_dataset_registration:
            return ""

        self.datasets_dir.mkdir(parents=True, exist_ok=True)

        dataset_id = f"{self.experiment_id}_{dataset_name}"
        dataset_entry = {
            "dataset_id": dataset_id,
            "dataset_name": dataset_name,
            "dataset_path": str(dataset_path),
            "statistics": statistics or {},
            "metadata": metadata or {},
            "registered_at": datetime.now().isoformat()
        }

        manifest_path = self.datasets_dir / f"{dataset_name}_manifest.json"
        with open(manifest_path, "w") as f:
            json.dump(dataset_entry, f, indent=2)

        self.record.datasets.append(dataset_entry)
        self._save_record()

        return dataset_id

    def add_metadata(self, key: str, value: Any):
        """Add metadata to record."""
        self.record.metadata[key] = value
        self._save_record()

    def register_checkpoint(
        self,
        checkpoint_name: str,
        checkpoint_path: Union[str, Path],
        metrics: Optional[Dict[str, Any]] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> str:
        """Register a model checkpoint."""
        self.exp_dir.mkdir(parents=True, exist_ok=True)

        checkpoint_id = f"{self.experiment_id}_{checkpoint_name}"
        checkpoint_entry = {
            "checkpoint_id": checkpoint_id,
            "checkpoint_name": checkpoint_name,
            "checkpoint_path": str(checkpoint_path),
            "metrics": metrics or {},
            "metadata": metadata or {},
            "registered_at": datetime.now().isoformat()
        }

        checkpoint_dir = self.exp_dir / "checkpoints"
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        manifest_path = checkpoint_dir / f"{checkpoint_name}_manifest.json"
        with open(manifest_path, "w") as f:
            json.dump(checkpoint_entry, f, indent=2)

        self.record.metadata[f"checkpoint_{checkpoint_name}"] = checkpoint_entry
        self._save_record()

        return checkpoint_id

    def register_interpret_result(
        self,
        result_name: str,
        result_type: str,
        result_data: Dict[str, Any],
        metadata: Optional[Dict[str, Any]] = None,
    ) -> str:
        """Register interpretability analysis results."""
        self.exp_dir.mkdir(parents=True, exist_ok=True)

        interpret_dir = self.exp_dir / "interpret"
        interpret_dir.mkdir(parents=True, exist_ok=True)

        result_id = f"{self.experiment_id}_{result_name}"
        result_entry = {
            "result_id": result_id,
            "result_name": result_name,
            "result_type": result_type,
            "result_data": result_data,
            "metadata": metadata or {},
            "registered_at": datetime.now().isoformat()
        }

        result_path = interpret_dir / f"{result_name}_{result_type}.json"
        with open(result_path, "w") as f:
            json.dump(result_entry, f, indent=2)

        self.record.metadata[f"interpret_{result_name}"] = result_entry
        self._save_record()

        return result_id

    def register_visualization(
        self,
        viz_name: str,
        viz_type: str,
        viz_path: Union[str, Path],
        metadata: Optional[Dict[str, Any]] = None,
    ) -> str:
        """Register visualization outputs."""
        self.exp_dir.mkdir(parents=True, exist_ok=True)

        viz_dir = self.exp_dir / "visualizations"
        viz_dir.mkdir(parents=True, exist_ok=True)

        viz_id = f"{self.experiment_id}_{viz_name}"
        viz_entry = {
            "viz_id": viz_id,
            "viz_name": viz_name,
            "viz_type": viz_type,
            "viz_path": str(viz_path),
            "metadata": metadata or {},
            "registered_at": datetime.now().isoformat()
        }

        manifest_path = viz_dir / f"{viz_name}_manifest.json"
        with open(manifest_path, "w") as f:
            json.dump(viz_entry, f, indent=2)

        self.record.metadata[f"viz_{viz_name}"] = viz_entry
        self._save_record()

        return viz_id

    def register_training_curve(
        self,
        curve_name: str,
        tensorboard_dir: str,
        metrics: Optional[List[str]] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> str:
        """Register training curves from TensorBoard event files."""
        self.exp_dir.mkdir(parents=True, exist_ok=True)

        curves_dir = self.exp_dir / "training_curves"
        curves_dir.mkdir(parents=True, exist_ok=True)

        extracted_metrics = self._read_tensorboard_events(tensorboard_dir, metrics)

        curve_id = f"{self.experiment_id}_{curve_name}"
        curve_entry = {
            "curve_id": curve_id,
            "curve_name": curve_name,
            "source": tensorboard_dir,
            "metrics": extracted_metrics,
            "metadata": metadata or {},
            "registered_at": datetime.now().isoformat()
        }

        curve_path = curves_dir / f"{curve_name}.json"
        with open(curve_path, "w") as f:
            json.dump(curve_entry, f, indent=2)

        self.record.metadata[f"curve_{curve_name}"] = curve_entry
        self._save_record()

        return curve_id

    @staticmethod
    def _read_tensorboard_events(
        tensorboard_dir: str,
        metric_names: Optional[List[str]] = None
    ) -> Dict[str, List[Dict[str, Any]]]:
        """Read scalar events from TensorBoard log directory."""
        try:
            from tensorboard.backend.event_processing import event_accumulator
        except ImportError:
            return {}

        tensorboard_dir = Path(tensorboard_dir)
        if not tensorboard_dir.exists():
            return {}

        ea = event_accumulator.EventAccumulator(
            str(tensorboard_dir),
            size_guidance={
                event_accumulator.SCALARS: 0,
                event_accumulator.IMAGES: 0,
                event_accumulator.HISTOGRAMS: 0,
            }
        )
        ea.Reload()

        available_scalars = ea.Tags().get('scalars', [])

        if metric_names:
            scalars_to_read = [m for m in metric_names if m in available_scalars]
        else:
            scalars_to_read = available_scalars

        result = {}
        for metric in scalars_to_read:
            events = ea.Scalars(metric)
            result[metric] = [
                {"step": e.step, "value": e.value, "wall_time": e.wall_time}
                for e in events
            ]

        return result

    def _save_record(self):
        """Save experiment record."""
        record_path = self.exp_dir / "record.json"
        with open(record_path, "w") as f:
            json.dump(self.record.to_dict(), f, indent=2)

    def finalize(self):
        """Finalize and save all records."""
        if self.enable_source_backup and not self.record.source_backup_path:
            self.backup_source()
        self._save_record()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.finalize()


# Convenience functions
def create_recorder(
    project_name: str,
    experiment_type: str,
    experiment_id: str,
    **kwargs
) -> ExperimentRecorder:
    """Create an experiment recorder."""
    return ExperimentRecorder(
        project_name=project_name,
        experiment_type=experiment_type,
        experiment_id=experiment_id,
        **kwargs
    )
