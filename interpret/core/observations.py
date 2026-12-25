"""Shared verified kernel; provenance in migration_manifest.json."""

from dataclasses import dataclass
from enum import Enum
import math
from typing import Any, Dict, List, Mapping, MutableMapping, Optional, Sequence, Tuple
import torch


@dataclass(frozen=True)
class PathPoint:
    """Model-level path point x_j = gamma(alpha_j)."""

    step_index: int
    alpha: float
    model_input: torch.Tensor


@dataclass(frozen=True)
class ModuleSource:
    """A source group u whose module input is X^(u,j)."""

    name: str


@dataclass(frozen=True)
class SiteDependencies:
    """Runtime inputs needed to update one probed aggregation site."""

    module_source: ModuleSource
    routing_source: Optional[str] = None
    schedule_key: Optional[str] = None

    @property
    def resolved_schedule_key(self) -> str:
        return self.schedule_key or self.module_source.name


@dataclass(frozen=True)
class ProbedAggregationSite:
    """A probed aggregation site i, represented by A^(i)."""

    name: str
    source: ModuleSource


@dataclass(frozen=True)
class SiteObservation:
    """Complete site state observed at one model path point.

    A single observation has a leading dataset-sample axis. Batched path
    execution temporarily flattens explicit ``[path, sample]`` axes to the
    leading model batch and restores them with :meth:`as_path_batch` before
    adjacent transitions are formed.

    ``aggregation_output`` is required even when closure validation is disabled.
    Keeping it in every observation makes dynamic and fixed sites obey the same
    contract and prevents a caller from silently constructing an incomplete
    dynamic-routing transition.
    """

    module_input: torch.Tensor
    post_gradient: torch.Tensor
    routing_state: Any
    aggregation_output: torch.Tensor

    def __post_init__(self) -> None:
        for name in ("module_input", "post_gradient", "aggregation_output"):
            value = getattr(self, name)
            if not torch.is_tensor(value):
                raise TypeError(f"SiteObservation.{name} must be a torch.Tensor.")
            if value.ndim < 1:
                raise ValueError(
                    f"SiteObservation.{name} must include the path-time axis."
                )
        leading_sizes = {
            self.module_input.shape[0],
            self.post_gradient.shape[0],
            self.aggregation_output.shape[0],
        }
        if len(leading_sizes) != 1:
            raise ValueError(
                "SiteObservation tensors must share the same leading path-time size."
            )

    def at_time(self, index: int, width: int = 1) -> "SiteObservation":
        """Return one ordered path point, optionally retaining a sample group.

        The active dynamic-routing workflow uses ``width=1``. A larger width is
        retained for fixed/identity compatibility tests where several dataset
        samples share each alpha point.
        """
        from ..routing import RoutingState

        routing = self.routing_state
        routing_value = routing.value
        start = index * width
        stop = start + width
        if routing.kind == "dynamic":
            if not torch.is_tensor(routing_value):
                raise TypeError("Dynamic routing state must be tensor-valued.")
            routing_value = routing_value[start:stop]
        return SiteObservation(
            module_input=self.module_input[start:stop],
            post_gradient=self.post_gradient[start:stop],
            routing_state=RoutingState(
                kind=routing.kind,
                value=routing_value,
                layout=routing.layout,
                source=routing.source,
            ),
            aggregation_output=self.aggregation_output[start:stop],
        )

    def as_path_batch(self, path_points: int, sample_count: int) -> "SiteObservation":
        """Restore flattened model batching to explicit ``[T, B, ...]`` axes."""
        from ..routing import RoutingState

        path_points = int(path_points)
        sample_count = int(sample_count)
        expected = path_points * sample_count
        if path_points < 1 or sample_count < 1:
            raise ValueError("path_points and sample_count must be positive.")

        def reshape(value: torch.Tensor, name: str) -> torch.Tensor:
            if value.shape[0] != expected:
                raise ValueError(
                    f"{name} leading size must equal T*B={expected}, got {value.shape[0]}."
                )
            return value.reshape(path_points, sample_count, *value.shape[1:])

        routing = self.routing_state
        routing_value = routing.value
        if routing.kind == "dynamic":
            if not torch.is_tensor(routing_value):
                raise TypeError("Dynamic routing state must be tensor-valued.")
            routing_value = reshape(routing_value, "routing_state")
        return SiteObservation(
            module_input=reshape(self.module_input, "module_input"),
            post_gradient=reshape(self.post_gradient, "post_gradient"),
            routing_state=RoutingState(
                kind=routing.kind,
                value=routing_value,
                layout=routing.layout,
                source=routing.source,
            ),
            aggregation_output=reshape(self.aggregation_output, "aggregation_output"),
        )

    def path_point(self, index: int) -> "SiteObservation":
        """Select one point from an explicit ``[T, B, ...]`` observation batch."""
        from ..routing import RoutingState

        routing = self.routing_state
        routing_value = (
            routing.value[index] if routing.kind == "dynamic" else routing.value
        )
        return SiteObservation(
            module_input=self.module_input[index],
            post_gradient=self.post_gradient[index],
            routing_state=RoutingState(
                kind=routing.kind,
                value=routing_value,
                layout=routing.layout,
                source=routing.source,
            ),
            aggregation_output=self.aggregation_output[index],
        )


@dataclass(frozen=True)
class SiteTransition:
    """Adjacent path observations represented as one attribution update."""

    module_input: torch.Tensor
    module_input_delta: torch.Tensor
    post_gradient: torch.Tensor
    routing: Any
    aggregation_output_delta: torch.Tensor


def build_site_transition(
    previous: SiteObservation, current: SiteObservation
) -> SiteTransition:
    from ..routing import build_routing_transition

    if previous.module_input.shape != current.module_input.shape:
        raise ValueError(
            f"Module input shape changed across path steps: {tuple(previous.module_input.shape)} -> {tuple(current.module_input.shape)}."
        )
    if previous.aggregation_output.shape != current.aggregation_output.shape:
        raise ValueError("Aggregation output shape changed across path steps.")
    aggregation_output_delta = current.aggregation_output - previous.aggregation_output
    return SiteTransition(
        module_input=current.module_input,
        module_input_delta=current.module_input - previous.module_input,
        post_gradient=current.post_gradient,
        routing=build_routing_transition(previous.routing_state, current.routing_state),
        aggregation_output_delta=aggregation_output_delta,
    )


def build_site_transition_batch(
    previous_observation: Optional[SiteObservation],
    observation: SiteObservation,
    *,
    path_points: int,
    sample_count: int,
) -> Tuple[Optional[SiteTransition], SiteObservation, int]:
    """Restore a packed path batch and build its endpoint-inclusive transitions."""
    from ..routing import RoutingState, RoutingTransition

    path_batch = observation.as_path_batch(path_points, sample_count)
    last_observation = path_batch.path_point(-1)
    if previous_observation is None:
        if path_points == 1:
            return (None, last_observation, 0)
        previous_input = path_batch.module_input[:-1]
        current_input = path_batch.module_input[1:]
        current_gradient = path_batch.post_gradient[1:]
        previous_output = path_batch.aggregation_output[:-1]
        current_output = path_batch.aggregation_output[1:]
        transition_count = path_points - 1
    else:
        previous_input = torch.cat(
            (
                previous_observation.module_input.unsqueeze(0),
                path_batch.module_input[:-1],
            ),
            dim=0,
        )
        current_input = path_batch.module_input
        current_gradient = path_batch.post_gradient
        previous_output = torch.cat(
            (
                previous_observation.aggregation_output.unsqueeze(0),
                path_batch.aggregation_output[:-1],
            ),
            dim=0,
        )
        current_output = path_batch.aggregation_output
        transition_count = path_points

    def flatten_time_sample(value: torch.Tensor) -> torch.Tensor:
        return value.reshape(transition_count * sample_count, *value.shape[2:])

    routing = path_batch.routing_state
    if routing.kind == "dynamic":
        routing_values = routing.value
        if previous_observation is None:
            previous_routing = routing_values[:-1]
            current_routing = routing_values[1:]
        else:
            previous_value = previous_observation.routing_state.value
            previous_routing = torch.cat(
                (previous_value.unsqueeze(0), routing_values[:-1]), dim=0
            )
            current_routing = routing_values
        previous_state = RoutingState(
            kind="dynamic",
            value=flatten_time_sample(previous_routing),
            layout=routing.layout,
            source=routing.source,
        )
        current_state = RoutingState(
            kind="dynamic",
            value=flatten_time_sample(current_routing),
            layout=routing.layout,
            source=routing.source,
        )
        routing_transition = RoutingTransition(
            previous=previous_state,
            current=current_state,
            delta=current_state.value - previous_state.value,
        )
    else:
        fixed_state = RoutingState(
            kind="fixed",
            value=routing.value,
            layout=routing.layout,
            source=routing.source,
        )
        routing_transition = RoutingTransition(fixed_state, fixed_state, None)
    transition = SiteTransition(
        module_input=flatten_time_sample(current_input),
        module_input_delta=flatten_time_sample(current_input - previous_input),
        post_gradient=flatten_time_sample(current_gradient),
        routing=routing_transition,
        aggregation_output_delta=flatten_time_sample(current_output - previous_output),
    )
    return (transition, last_observation, transition_count)
