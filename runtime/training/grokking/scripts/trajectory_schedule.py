"""Shared trajectory measurement schedule for Grokking experiments."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping


@dataclass(frozen=True)
class TrajectoryMeasurementSchedule:
    """Measure densely at early steps and sparsely for the remaining trajectory."""

    enabled: bool = False
    dense_until_step: int = 400
    dense_every: int = 10
    sparse_every: int = 200
    schedule_evaluation: bool = False

    @classmethod
    def from_config(
        cls,
        config: Mapping[str, Any] | None,
    ) -> "TrajectoryMeasurementSchedule":
        data = dict(config or {})
        unknown = set(data) - {
            "enabled",
            "dense_until_step",
            "dense_every",
            "sparse_every",
            "schedule_evaluation",
        }
        if unknown:
            raise ValueError(
                "Unknown trajectory_analysis config keys: "
                + ", ".join(sorted(unknown))
            )
        schedule = cls(
            enabled=bool(data.get("enabled", False)),
            dense_until_step=int(data.get("dense_until_step", 400)),
            dense_every=int(data.get("dense_every", 10)),
            sparse_every=int(data.get("sparse_every", 200)),
            schedule_evaluation=bool(data.get("schedule_evaluation", False)),
        )
        if schedule.dense_until_step < 1:
            raise ValueError("trajectory_analysis.dense_until_step must be positive.")
        if schedule.dense_every < 1:
            raise ValueError("trajectory_analysis.dense_every must be positive.")
        if schedule.sparse_every < 1:
            raise ValueError("trajectory_analysis.sparse_every must be positive.")
        return schedule

    def includes(self, completed_step: int) -> bool:
        """Return whether metrics should be measured after ``completed_step``."""

        if completed_step < 1:
            return False
        if completed_step <= self.dense_until_step:
            return completed_step % self.dense_every == 0
        return (
            completed_step - self.dense_until_step
        ) % self.sparse_every == 0

    def should_measure(self, completed_step: int, fallback_every: int) -> bool:
        """Use this schedule when enabled, otherwise preserve a legacy interval."""

        if self.enabled:
            return self.includes(completed_step)
        return fallback_every > 0 and completed_step % fallback_every == 0
