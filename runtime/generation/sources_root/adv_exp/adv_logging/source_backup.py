"""
Source Backup Module for Experiment Reproducibility

This module provides functionality to backup source code and configs
for experiment reproducibility.

Usage:
    from adv_exp.adv_logging.source_backup import SourceBackup

    backup = SourceBackup(backup_root="logs/backups")
    result = backup.backup_experiment(
        experiment_id="exp_001",
        source_dirs=["sources_root/interpret", "sources_root/surrogate_models"],
        config_files=["configs/experiments/full_analysis.yaml"]
    )
"""

import json
import os
import shutil
import hashlib
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Union


@dataclass
class BackupEntry:
    """Entry for a single file backup"""
    path: str
    hash: str
    size: int
    backed_up_at: datetime

    def to_dict(self) -> Dict[str, Any]:
        return {
            "path": self.path,
            "hash": self.hash,
            "size": self.size,
            "backed_up_at": self.backed_up_at.isoformat()
        }


@dataclass
class BackupResult:
    """Result of a backup operation"""
    experiment_id: str
    backup_path: str
    source_entries: List[BackupEntry]
    config_entries: List[BackupEntry]
    git_hash: Optional[str]
    backed_up_at: datetime

    def to_dict(self) -> Dict[str, Any]:
        return {
            "experiment_id": self.experiment_id,
            "backup_path": self.backup_path,
            "source_entries": [e.to_dict() for e in self.source_entries],
            "config_entries": [e.to_dict() for e in self.config_entries],
            "git_hash": self.git_hash,
            "backed_up_at": self.backed_up_at.isoformat()
        }


class SourceBackup:
    """
    Source code and config backup utility.
    """

    # File extensions to backup
    SOURCE_EXTENSIONS = [".py", ".yml", ".yaml", ".json", ".sh", ".md"]
    IGNORE_PATTERNS = ["_remote_module", "__pycache__", ".git", "node_modules"]

    def __init__(self, backup_root: str = "logs/backups"):
        """
        Initialize SourceBackup.

        Args:
            backup_root: Root directory for backups
        """
        self.backup_root = Path(backup_root)
        self.backup_root.mkdir(parents=True, exist_ok=True)

    def _compute_file_hash(self, file_path: Path) -> str:
        """Compute SHA256 hash of a file"""
        sha256 = hashlib.sha256()
        with open(file_path, "rb") as f:
            for chunk in iter(lambda: f.read(8192), b""):
                sha256.update(chunk)
        return sha256.hexdigest()[:16]  # First 16 chars

    def _should_backup(self, file_path: Path) -> bool:
        """Check if file should be backed up"""
        # Check extension
        if file_path.suffix not in self.SOURCE_EXTENSIONS:
            return False

        # Check ignore patterns
        path_str = str(file_path)
        for pattern in self.IGNORE_PATTERNS:
            if pattern in path_str:
                return False

        return True

    def _backup_directory(
        self,
        source_dir: Union[str, Path],
        backup_dir: Path,
        relative_to: Optional[Path] = None
    ) -> List[BackupEntry]:
        """
        Backup all files in a directory.

        Args:
            source_dir: Source directory to backup
            backup_dir: Backup destination directory
            relative_to: Base path for computing relative paths

        Returns:
            List of backup entries
        """
        source_dir = Path(source_dir)
        if relative_to is None:
            relative_to = source_dir.parent

        entries = []

        if not source_dir.exists():
            return entries

        for root, dirs, files in os.walk(source_dir):
            # Skip ignored directories
            dirs[:] = [d for d in dirs if not any(p in d for p in self.IGNORE_PATTERNS)]

            for file in files:
                file_path = Path(root) / file

                if not self._should_backup(file_path):
                    continue

                # Compute relative path
                rel_path = file_path.relative_to(relative_to)

                # Compute hash
                file_hash = self._compute_file_hash(file_path)

                # Destination path
                dest_path = backup_dir / rel_path
                dest_path.parent.mkdir(parents=True, exist_ok=True)

                # Copy file
                shutil.copy2(file_path, dest_path)

                # Create entry
                entry = BackupEntry(
                    path=str(rel_path),
                    hash=file_hash,
                    size=file_path.stat().st_size,
                    backed_up_at=datetime.now()
                )
                entries.append(entry)

        return entries

    def _get_git_hash(self) -> Optional[str]:
        """Get current git commit hash"""
        try:
            import subprocess
            result = subprocess.run(
                ["git", "rev-parse", "HEAD"],
                capture_output=True,
                text=True,
                cwd=os.getcwd()
            )
            if result.returncode == 0:
                return result.stdout.strip()[:16]
        except Exception:
            pass
        return None

    def backup_experiment(
        self,
        experiment_id: str,
        source_dirs: Optional[List[str]] = None,
        config_dirs: Optional[List[str]] = None,
        project_root: str = "."
    ) -> BackupResult:
        """
        Backup source code and configs for an experiment.

        Args:
            experiment_id: Unique identifier for the experiment
            source_dirs: List of source directories to backup (e.g., ["sources_root/interpret"])
            config_dirs: List of config directories to backup
            project_root: Project root directory

        Returns:
            BackupResult with backup information
        """
        project_root = Path(project_root)

        # Create backup directory for this experiment
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        backup_dir = self.backup_root / f"{experiment_id}_{timestamp}"
        backup_dir.mkdir(parents=True, exist_ok=True)

        # Default source dirs if not provided
        if source_dirs is None:
            source_dirs = [
                "sources_root/interpret",
                "sources_root/surrogate_models",
                "sources_root/adv_exp",
            ]

        # Default config dirs if not provided
        if config_dirs is None:
            config_dirs = ["configs"]

        # Backup source directories
        source_entries = []
        for source_dir in source_dirs:
            full_source = project_root / source_dir
            entries = self._backup_directory(full_source, backup_dir / "source" / source_dir, project_root)
            source_entries.extend(entries)

        # Backup config directories
        config_entries = []
        for config_dir in config_dirs:
            full_config = project_root / config_dir
            entries = self._backup_directory(full_config, backup_dir / "configs" / config_dir, project_root)
            config_entries.extend(entries)

        # Get git hash
        git_hash = self._get_git_hash()

        # Create result
        result = BackupResult(
            experiment_id=experiment_id,
            backup_path=str(backup_dir),
            source_entries=source_entries,
            config_entries=config_entries,
            git_hash=git_hash,
            backed_up_at=datetime.now()
        )

        # Save manifest
        manifest_path = backup_dir / "manifest.json"
        with open(manifest_path, "w") as f:
            json.dump(result.to_dict(), f, indent=2)

        return result

    def list_backups(self) -> List[Dict[str, Any]]:
        """List all backups"""
        backups = []
        for backup_dir in self.backup_root.iterdir():
            if backup_dir.is_dir():
                manifest_path = backup_dir / "manifest.json"
                if manifest_path.exists():
                    with open(manifest_path, "r") as f:
                        data = json.load(f)
                        backups.append(data)
        return backups


# Convenience functions
def quick_backup(
    experiment_id: str,
    source_dirs: Optional[List[str]] = None,
    backup_root: str = "logs/backups"
) -> BackupResult:
    """
    Quick backup function for an experiment.

    Args:
        experiment_id: Experiment ID
        source_dirs: Source directories to backup
        backup_root: Backup root directory

    Returns:
        BackupResult
    """
    backup = SourceBackup(backup_root=backup_root)
    return backup.backup_experiment(experiment_id, source_dirs=source_dirs)
