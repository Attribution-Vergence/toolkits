"""Step-level validation-threshold refinement using resumable checkpoints."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Mapping, Sequence


DEFAULT_THRESHOLDS = tuple(value / 100 for value in range(10, 100, 10)) + (0.99,)


@dataclass(frozen=True)
class ValidationThresholdRefinementConfig:
    """Configuration for exact-step validation milestone checkpoints."""

    enabled: bool = False
    thresholds: tuple[float, ...] = DEFAULT_THRESHOLDS
    save_checkpoints: bool = True
    monotonicity_tolerance: float = 1e-12

    @classmethod
    def from_config(
        cls,
        config: Mapping[str, Any] | None,
    ) -> "ValidationThresholdRefinementConfig":
        data = dict(config or {})
        unknown = set(data) - {
            "enabled",
            "thresholds",
            "save_checkpoints",
            "monotonicity_tolerance",
        }
        if unknown:
            raise ValueError(
                "Unknown validation_threshold_refinement config keys: "
                + ", ".join(sorted(unknown))
            )
        thresholds = tuple(
            sorted({float(value) for value in data.get("thresholds", DEFAULT_THRESHOLDS)})
        )
        if not thresholds or any(not 0.0 < value <= 1.0 for value in thresholds):
            raise ValueError(
                "validation_threshold_refinement.thresholds must contain "
                "values in (0, 1]."
            )
        tolerance = float(data.get("monotonicity_tolerance", 1e-12))
        if tolerance < 0:
            raise ValueError("monotonicity_tolerance must be non-negative.")
        save_checkpoints = bool(data.get("save_checkpoints", True))
        if bool(data.get("enabled", False)) and not save_checkpoints:
            raise ValueError(
                "Enabled threshold refinement requires save_checkpoints=true "
                "because each threshold is the replay anchor for the next."
            )
        return cls(
            enabled=bool(data.get("enabled", False)),
            thresholds=thresholds,
            save_checkpoints=save_checkpoints,
            monotonicity_tolerance=tolerance,
        )


@dataclass(frozen=True)
class ThresholdProbe:
    step: int
    val_accuracy: float


@dataclass(frozen=True)
class RefinedThreshold:
    threshold: float
    completed_step: int
    val_accuracy: float
    lower_step: int
    lower_accuracy: float
    probes: tuple[ThresholdProbe, ...]
    monotonicity_violation: bool


def crossed_thresholds(
    *,
    val_accuracy: float,
    thresholds: Sequence[float],
    completed_thresholds: Sequence[float],
) -> tuple[float, ...]:
    """Return unrecorded thresholds reached by the current evaluation."""

    completed = {float(value) for value in completed_thresholds}
    return tuple(
        threshold
        for threshold in thresholds
        if threshold not in completed and val_accuracy >= threshold
    )


def bisect_threshold_step(
    *,
    threshold: float,
    left_step: int,
    left_accuracy: float,
    right_step: int,
    right_accuracy: float,
    evaluate_and_checkpoint: Callable[[int, Any], tuple[float, Any]],
    left_checkpoint: Any,
    right_checkpoint: Any,
    monotonicity_tolerance: float = 1e-12,
) -> tuple[RefinedThreshold, Any]:
    """Locate an adjacent step bracket and return the high-state checkpoint.

    ``evaluate_and_checkpoint(anchor, target)`` must replay from the checkpoint
    associated with the current lower bound, evaluate full validation at the
    target step, and return both accuracy and a resumable target checkpoint.
    Advancing the lower checkpoint makes total replay work linear in the
    bracket width rather than width times log(width).
    """

    if not left_step < right_step:
        raise ValueError("Threshold refinement requires left_step < right_step.")
    if left_accuracy >= threshold:
        raise ValueError("The lower endpoint must be below the threshold.")
    if right_accuracy < threshold:
        raise ValueError("The upper endpoint must reach the threshold.")

    low_step = int(left_step)
    low_accuracy = float(left_accuracy)
    low_checkpoint = left_checkpoint
    high_step = int(right_step)
    high_accuracy = float(right_accuracy)
    high_checkpoint = right_checkpoint
    probes = {
        low_step: low_accuracy,
        high_step: high_accuracy,
    }

    while high_step - low_step > 1:
        midpoint = (low_step + high_step) // 2
        midpoint_accuracy, midpoint_checkpoint = evaluate_and_checkpoint(
            midpoint,
            low_checkpoint,
        )
        midpoint_accuracy = float(midpoint_accuracy)
        probes[midpoint] = midpoint_accuracy
        if midpoint_accuracy >= threshold:
            high_step = midpoint
            high_accuracy = midpoint_accuracy
            high_checkpoint = midpoint_checkpoint
        else:
            low_step = midpoint
            low_accuracy = midpoint_accuracy
            low_checkpoint = midpoint_checkpoint

    ordered = tuple(
        ThresholdProbe(step=step, val_accuracy=accuracy)
        for step, accuracy in sorted(probes.items())
    )
    monotonicity_violation = any(
        right.val_accuracy + monotonicity_tolerance < left.val_accuracy
        for left, right in zip(ordered, ordered[1:])
    )
    return (
        RefinedThreshold(
            threshold=float(threshold),
            completed_step=high_step,
            val_accuracy=high_accuracy,
            lower_step=low_step,
            lower_accuracy=low_accuracy,
            probes=ordered,
            monotonicity_violation=monotonicity_violation,
        ),
        high_checkpoint,
    )
