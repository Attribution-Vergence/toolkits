"""One-shot training milestone used by Grokking measurement runs."""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np
import torch


def capped_val_accuracy_multiple_step(
    first_val_accuracy_step: int,
    step_multiplier: int,
    max_steps: int,
) -> int:
    """Return ``min(first Val-threshold step * multiplier, max_steps)``."""
    if first_val_accuracy_step < 1:
        raise ValueError("first_val_accuracy_step must be positive.")
    if step_multiplier < 1:
        raise ValueError("step_multiplier must be positive.")
    if max_steps < 1:
        raise ValueError("max_steps must be positive.")
    return min(first_val_accuracy_step * step_multiplier, max_steps)


@dataclass(frozen=True)
class RNGStateSnapshot:
    """Snapshot all random streams that milestone analysis may consume."""

    python_state: object
    numpy_state: tuple[Any, ...]
    torch_cpu_state: torch.Tensor
    torch_cuda_states: tuple[torch.Tensor, ...]

    @classmethod
    def capture(cls) -> "RNGStateSnapshot":
        cuda_states = (
            tuple(torch.cuda.get_rng_state_all())
            if torch.cuda.is_initialized()
            else ()
        )
        return cls(
            python_state=random.getstate(),
            numpy_state=np.random.get_state(),
            torch_cpu_state=torch.get_rng_state(),
            torch_cuda_states=cuda_states,
        )

    def restore(self) -> None:
        random.setstate(self.python_state)
        np.random.set_state(self.numpy_state)
        torch.set_rng_state(self.torch_cpu_state)
        if self.torch_cuda_states:
            torch.cuda.set_rng_state_all(list(self.torch_cuda_states))


@dataclass
class MilestoneMeasurementTrigger:
    """Schedule fixed-step and first train/validation accuracy measurements."""

    enabled: bool = False
    train_accuracy: float = 0.99
    val_accuracy: float | None = None
    min_step: int = 1
    fixed_steps: tuple[int, ...] = ()
    measure_attribution_vergence: bool = True
    measure_lid: bool = True
    save_checkpoint: bool = False
    train_accuracy_measured: bool = False
    val_accuracy_measured: bool = False
    measured_fixed_steps: set[int] = field(default_factory=set)

    @classmethod
    def from_config(
        cls,
        config: Mapping[str, Any] | None,
        *,
        measured: bool = False,
        completed_reasons: Iterable[str] = (),
    ) -> "MilestoneMeasurementTrigger":
        data = dict(config or {})
        unknown = set(data) - {
            "enabled",
            "train_accuracy",
            "val_accuracy",
            "min_step",
            "fixed_steps",
            "measure_attribution_vergence",
            "measure_lid",
            "save_checkpoint",
        }
        if unknown:
            raise ValueError(
                "Unknown milestone_analysis config keys: "
                + ", ".join(sorted(unknown))
            )
        fixed_steps = tuple(
            sorted({int(step) for step in data.get("fixed_steps", ())})
        )
        completed = set(completed_reasons)
        measured_fixed_steps = {
            int(reason.removeprefix("fixed_step:"))
            for reason in completed
            if reason.startswith("fixed_step:")
        }
        trigger = cls(
            enabled=bool(data.get("enabled", False)),
            train_accuracy=float(data.get("train_accuracy", 0.99)),
            val_accuracy=(
                None
                if data.get("val_accuracy") is None
                else float(data["val_accuracy"])
            ),
            min_step=int(data.get("min_step", 1)),
            fixed_steps=fixed_steps,
            measure_attribution_vergence=bool(
                data.get("measure_attribution_vergence", True)
            ),
            measure_lid=bool(data.get("measure_lid", True)),
            save_checkpoint=bool(data.get("save_checkpoint", False)),
            train_accuracy_measured=(
                measured or "train_accuracy_threshold" in completed
            ),
            val_accuracy_measured=(
                measured or "val_accuracy_threshold" in completed
            ),
            measured_fixed_steps=measured_fixed_steps,
        )
        if not 0.0 <= trigger.train_accuracy <= 1.0:
            raise ValueError(
                "milestone_analysis.train_accuracy must be in [0, 1]."
            )
        if (
            trigger.val_accuracy is not None
            and not 0.0 <= trigger.val_accuracy <= 1.0
        ):
            raise ValueError(
                "milestone_analysis.val_accuracy must be in [0, 1]."
            )
        if trigger.min_step < 1:
            raise ValueError(
                "milestone_analysis.min_step must be at least 1."
            )
        if any(step < 1 for step in trigger.fixed_steps):
            raise ValueError(
                "milestone_analysis.fixed_steps must contain positive steps."
            )
        if trigger.enabled and not (
            trigger.measure_attribution_vergence
            or trigger.measure_lid
            or trigger.save_checkpoint
        ):
            raise ValueError(
                "Enabled milestone_analysis must select at least one "
                "measurement."
            )
        return trigger

    def pending_reasons(
        self,
        *,
        completed_step: int,
        train_accuracy: float | None,
        val_accuracy: float | None = None,
    ) -> tuple[str, ...]:
        if not self.enabled:
            return ()
        reasons: list[str] = []
        if (
            completed_step in self.fixed_steps
            and completed_step not in self.measured_fixed_steps
        ):
            reasons.append(f"fixed_step:{completed_step}")
        if (
            not self.train_accuracy_measured
            and train_accuracy is not None
            and completed_step >= self.min_step
            and train_accuracy >= self.train_accuracy
        ):
            reasons.append("train_accuracy_threshold")
        if (
            self.val_accuracy is not None
            and not self.val_accuracy_measured
            and val_accuracy is not None
            and completed_step >= self.min_step
            and val_accuracy >= self.val_accuracy
        ):
            reasons.append("val_accuracy_threshold")
        return tuple(reasons)

    def should_trigger(
        self,
        *,
        completed_step: int,
        train_accuracy: float,
        val_accuracy: float | None = None,
    ) -> bool:
        return bool(
            self.pending_reasons(
                completed_step=completed_step,
                train_accuracy=train_accuracy,
                val_accuracy=val_accuracy,
            )
        )

    def mark_measured(
        self,
        reasons: Iterable[str] = ("train_accuracy_threshold",),
    ) -> None:
        for reason in reasons:
            if reason == "train_accuracy_threshold":
                if self.train_accuracy_measured:
                    raise RuntimeError(
                        "Train-accuracy milestone already measured."
                    )
                self.train_accuracy_measured = True
                continue
            if reason == "val_accuracy_threshold":
                if self.val_accuracy_measured:
                    raise RuntimeError(
                        "Validation-accuracy milestone already measured."
                    )
                self.val_accuracy_measured = True
                continue
            if reason.startswith("fixed_step:"):
                step = int(reason.removeprefix("fixed_step:"))
                if step in self.measured_fixed_steps:
                    raise RuntimeError(
                        f"Fixed-step milestone {step} already measured."
                    )
                self.measured_fixed_steps.add(step)
                continue
            raise ValueError(f"Unknown milestone reason: {reason}")


def milestone_checkpoint_relative_path(completed_step: int) -> Path:
    """Return the stable checkpoint path for an analyzed training state."""
    if completed_step < 1:
        raise ValueError("completed_step must be at least 1.")
    return Path("milestone_checkpoints") / f"completed_step={completed_step:09d}"
