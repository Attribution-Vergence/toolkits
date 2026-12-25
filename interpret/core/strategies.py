"""Shared verified kernel; provenance in migration_manifest.json."""

from dataclasses import dataclass
from enum import Enum
import math
from typing import Any, Dict, List, Mapping, MutableMapping, Optional, Sequence, Tuple
import torch
from .contracts import (
    CanonicalSiteLayout,
    SourceMeasure,
    PreAggregationField,
    RenyiSpec,
    RenyiMomentState,
)
from .observations import (
    SiteObservation,
    SiteTransition,
    build_site_transition,
    build_site_transition_batch,
)
from .fields import (
    build_source_measure,
    compute_pre_statistics,
    compute_renyi_moments,
    counting_source_measure,
    divide_by_source_measure,
    finalize_pre_aggregation_field,
    integrate_source_measure,
)
from .numerics import _numeric_eps
from .increments import form_local_increment
from .final_state import FinalAttributionState


class StreamingFieldState:
    """Streaming accumulated-field strategy over adjacent site observations.

    The active scheduler keeps path time and dataset samples as separate axes,
    sums only path transitions, and preserves the sample axis for Reduction.
    ``batch_is_time`` remains only for frozen legacy comparisons.
    """

    def __init__(
        self,
        *,
        mode: str = "full_transition",
        batch_is_time: bool = False,
        active_tol: float = 0.0,
        renyi_spec: Optional[RenyiSpec] = None,
        pre_aggregation_field: Any = PreAggregationField.ROUTING_WEIGHTED,
        track_components: bool = False,
        validate_closure: bool = False,
        closure_atol: float = 1e-05,
        closure_rtol: float = 0.0001,
    ) -> None:
        from ..routing import DynamicRoutingMode

        self.mode = DynamicRoutingMode(str(mode).lower())
        self.batch_is_time = batch_is_time
        self.active_tol = active_tol
        self.renyi_spec = RenyiSpec.from_config(renyi_spec)
        self.pre_aggregation_field = PreAggregationField.from_config(
            pre_aggregation_field
        )
        self.track_components = bool(track_components)
        self.validate_closure = bool(validate_closure)
        self.closure_atol = float(closure_atol)
        self.closure_rtol = float(closure_rtol)
        self.previous_observation: Optional[SiteObservation] = None
        self.field_state: Optional[torch.Tensor] = None
        self.post_state: Optional[torch.Tensor] = None
        self.weighted_a: Optional[torch.Tensor] = None
        self.source_support: Optional[torch.Tensor] = None
        self.source_measure: Optional[SourceMeasure] = None
        self.layout: Optional[CanonicalSiteLayout] = None
        self.component_fields: Dict[str, torch.Tensor] = {}
        self.component_posts: Dict[str, torch.Tensor] = {}
        self._module_input_path_l2_sq: Optional[torch.Tensor] = None
        self._routing_path_l2_sq: Optional[torch.Tensor] = None
        self._closure_max_abs: Optional[torch.Tensor] = None
        self._source_measure_closure_max_abs: Optional[torch.Tensor] = None

    @staticmethod
    def _detach_observation(observation: SiteObservation) -> SiteObservation:
        from ..routing import RoutingState

        routing = observation.routing_state
        value = (
            routing.value.detach().clone()
            if torch.is_tensor(routing.value)
            else routing.value.detach()
        )
        routing = RoutingState(
            kind=routing.kind, value=value, layout=routing.layout, source=routing.source
        )
        return SiteObservation(
            module_input=observation.module_input.detach().clone(),
            post_gradient=observation.post_gradient.detach().clone(),
            routing_state=routing,
            aggregation_output=observation.aggregation_output.detach().clone(),
        )

    @staticmethod
    def _sum_non_batch_squares(value: torch.Tensor) -> torch.Tensor:
        dims = tuple(range(1, value.ndim))
        return value.square().sum(dim=dims) if dims else value.square()

    @staticmethod
    def _max_non_batch_abs(value: torch.Tensor) -> torch.Tensor:
        dims = tuple(range(1, value.ndim))
        return value.abs().amax(dim=dims) if dims else value.abs()

    def observe(self, observation: SiteObservation) -> bool:
        current = self._detach_observation(observation)
        if self.previous_observation is None:
            self.previous_observation = current
            return False
        transition = build_site_transition(self.previous_observation, current)
        self.update_transition(transition)
        self.previous_observation = current
        return True

    def observe_batch(
        self, observation: SiteObservation, *, path_points: int, sample_count: int
    ) -> bool:
        """Accumulate all adjacent transitions in one packed path batch.

        Model execution flattens the explicit ``[T, B]`` axes to ``T*B``.
        This method restores both axes, creates all right-endpoint transitions,
        evaluates the routing kernel once, and sums only the time axis.
        """
        transition, last_observation, transition_count = build_site_transition_batch(
            self.previous_observation,
            observation,
            path_points=path_points,
            sample_count=sample_count,
        )
        if transition is None:
            self.previous_observation = self._detach_observation(last_observation)
            return False
        self.update_transition_batch(
            transition, transition_count=transition_count, sample_count=sample_count
        )
        self.previous_observation = self._detach_observation(last_observation)
        return True

    def update_transition(self, transition: SiteTransition) -> None:
        self.update_transition_batch(
            transition,
            transition_count=1,
            sample_count=transition.module_input.shape[0],
        )

    def update_transition_batch(
        self, transition: SiteTransition, *, transition_count: int, sample_count: int
    ) -> None:
        increment = form_local_increment(
            transition, mode=self.mode.value, track_components=self.track_components
        )

        def collapse_time(value: torch.Tensor) -> torch.Tensor:
            expected = transition_count * sample_count
            if value.shape[0] != expected:
                raise ValueError(
                    f"Transition kernel leading size must equal transitions*sample={expected}, got {value.shape[0]}."
                )
            return value.reshape(transition_count, sample_count, *value.shape[1:]).sum(
                dim=0
            )

        def collapse_support(value: torch.Tensor) -> torch.Tensor:
            expected = transition_count * sample_count
            if value.shape[0] != expected:
                raise ValueError(
                    f"Source support leading size must equal transitions*sample={expected}, got {value.shape[0]}."
                )
            return value.reshape(transition_count, sample_count, *value.shape[1:]).any(
                dim=0
            )

        def collapse_static(value: torch.Tensor, name: str) -> torch.Tensor:
            expected = transition_count * sample_count
            if value.shape[0] != expected:
                raise ValueError(
                    f"{name} leading size must equal transitions*sample={expected}, got {value.shape[0]}."
                )
            path_value = value.reshape(transition_count, sample_count, *value.shape[1:])
            first = path_value[0]
            if path_value.shape[0] > 1:
                reference = first.unsqueeze(0).expand_as(path_value)
                if value.dtype == torch.bool:
                    equal = torch.equal(path_value, reference)
                else:
                    equal = torch.allclose(
                        path_value, reference, atol=1e-07, rtol=1e-06
                    )
                if not equal:
                    raise ValueError(f"Fixed {name} changed across path transitions.")
            return first

        local_increment = collapse_time(increment.field.detach())
        post_increment = collapse_time(increment.post.detach())
        if self.layout is None:
            self.layout = increment.layout
        elif self.layout != increment.layout:
            raise ValueError(
                f"Site axis layout changed across path steps: {self.layout} -> {increment.layout}."
            )
        if self.field_state is None:
            self.field_state = local_increment.clone()
            self.post_state = post_increment.clone()
        else:
            self.field_state.add_(local_increment)
            assert self.post_state is not None
            self.post_state.add_(post_increment)
        if increment.weighted_a is not None:
            weighted_a = collapse_time(increment.weighted_a.detach())
            if increment.source_support is None:
                raise ValueError(
                    "Dynamic WeightedA requires an explicit source support mask."
                )
            support = collapse_support(increment.source_support.detach())
            if self.weighted_a is None:
                self.weighted_a = weighted_a.clone()
                self.source_support = support.clone()
            else:
                self.weighted_a.add_(weighted_a)
                assert self.source_support is not None
                self.source_support.logical_or_(support)
        if increment.source_measure is not None:
            measure = SourceMeasure(
                values=collapse_static(
                    increment.source_measure.values.detach(), "source measure"
                ),
                support=collapse_static(
                    increment.source_measure.support.detach(), "source support"
                ),
                weighted_a=collapse_static(
                    increment.source_measure.weighted_a.detach(), "WeightedA"
                ),
            )
            if self.source_measure is None:
                self.source_measure = measure
            elif not torch.equal(
                self.source_measure.support, measure.support
            ) or not torch.allclose(
                self.source_measure.values, measure.values, atol=1e-07, rtol=1e-06
            ):
                raise ValueError(
                    "Fixed source measure changed across streaming updates."
                )
        if increment.components:
            for key, value in increment.components.items():
                value = collapse_time(value.detach())
                if key not in self.component_fields:
                    self.component_fields[key] = value.clone()
                else:
                    self.component_fields[key].add_(value)
        if increment.component_posts:
            for key, value in increment.component_posts.items():
                value = collapse_time(value.detach())
                if key not in self.component_posts:
                    self.component_posts[key] = value.clone()
                else:
                    self.component_posts[key].add_(value)
        module_path = self._sum_non_batch_squares(
            transition.module_input_delta.detach()
        )
        module_path = module_path.reshape(transition_count, sample_count).sum(dim=0)
        routing_delta = transition.routing.delta
        if torch.is_tensor(routing_delta):
            routing_path = self._sum_non_batch_squares(routing_delta.detach())
            routing_path = routing_path.reshape(transition_count, sample_count).sum(
                dim=0
            )
        else:
            routing_path = torch.zeros_like(module_path)
        if self._module_input_path_l2_sq is None:
            self._module_input_path_l2_sq = module_path
            self._routing_path_l2_sq = routing_path
        else:
            self._module_input_path_l2_sq.add_(module_path)
            assert self._routing_path_l2_sq is not None
            self._routing_path_l2_sq.add_(routing_path)
        if self.validate_closure:
            if increment.transport_post is None:
                raise ValueError(
                    "validate_closure=True requires a routing backend with a transport post-state."
                )
            error = increment.transport_post - transition.aggregation_output_delta.to(
                increment.transport_post
            )
            tolerance = (
                self.closure_atol
                + self.closure_rtol * transition.aggregation_output_delta.abs()
            )
            if torch.any(error.abs() > tolerance):
                raise ValueError(
                    f"Dynamic routing transition failed aggregation closure: max_abs={float(error.abs().max().item()):.6g}."
                )
            closure = self._max_non_batch_abs(error)
            closure = closure.reshape(transition_count, sample_count).amax(dim=0)
            self._closure_max_abs = (
                closure
                if self._closure_max_abs is None
                else torch.maximum(self._closure_max_abs, closure)
            )

    def final_state(self) -> FinalAttributionState:
        if self.field_state is None or self.post_state is None:
            raise ValueError("Fewer than two SiteObservation values were accumulated.")
        field_numerator = self.field_state
        direct_post_state = self.post_state
        source_measure = self.source_measure
        weighted_a = self.weighted_a
        source_support = self.source_support
        if self.batch_is_time:
            field_numerator = field_numerator.sum(dim=0, keepdim=True)
            direct_post_state = direct_post_state.sum(dim=0, keepdim=True)
            if weighted_a is not None:
                weighted_a = weighted_a.sum(dim=0, keepdim=True)
            if source_support is not None:
                source_support = source_support.any(dim=0, keepdim=True)
            if source_measure is not None:
                first = source_measure.values[:1]
                if source_measure.values.shape[0] > 1 and (
                    not torch.allclose(
                        source_measure.values,
                        first.expand_as(source_measure.values),
                        atol=1e-07,
                        rtol=1e-06,
                    )
                ):
                    raise ValueError(
                        "Fixed source measure differs along a batch_is_time axis."
                    )
                source_measure = SourceMeasure(
                    values=first,
                    support=source_measure.support[:1],
                    weighted_a=source_measure.weighted_a[:1],
                )
        if field_numerator.dtype in (torch.float16, torch.bfloat16):
            field_numerator = field_numerator.float()
            direct_post_state = direct_post_state.float()
            if weighted_a is not None:
                weighted_a = weighted_a.float()
            if source_measure is not None:
                source_measure = SourceMeasure(
                    values=source_measure.values.float(),
                    support=source_measure.support,
                    weighted_a=source_measure.weighted_a.float(),
                )
        if self.layout is None:
            raise ValueError("No site axis layout was recorded.")
        if source_measure is None:
            if weighted_a is None or source_support is None:
                raise ValueError(
                    "No dynamic WeightedA or fixed source measure was accumulated."
                )
            source_measure = build_source_measure(
                weighted_a,
                source_support,
                self.layout,
                support_tol=self.renyi_spec.support_tol,
            )
        field_state, source_measure = finalize_pre_aggregation_field(
            field_numerator,
            source_measure,
            self.layout,
            self.pre_aggregation_field,
            support_tol=self.renyi_spec.support_tol,
        )
        post_state = integrate_source_measure(field_state, source_measure, self.layout)
        self.layout.validate(field_state, post_state)
        source_measure_error = post_state - direct_post_state.to(post_state)
        source_measure_feature_dims = tuple(
            range(self.layout.metric_ndim, source_measure_error.ndim)
        )
        self._source_measure_closure_max_abs = (
            source_measure_error.abs().amax(dim=source_measure_feature_dims)
            if source_measure_feature_dims
            else source_measure_error.abs()
        )
        if self.validate_closure and (
            not torch.allclose(
                post_state,
                direct_post_state.to(post_state),
                atol=self.closure_atol,
                rtol=self.closure_rtol,
            )
        ):
            raise ValueError(
                f"Source-measure integration does not reproduce post attribution: max_abs={float(source_measure_error.abs().max().item()):.6g}."
            )
        pre_l1, pre_l2, pre_l2_sq = compute_pre_statistics(
            field_state, self.layout, source_measure
        )
        renyi_moments = (
            compute_renyi_moments(
                field_state, self.layout, self.renyi_spec, source_measure
            )
            if self.renyi_spec.extended_orders
            else None
        )
        return FinalAttributionState.from_moments(
            attribution_field=field_state,
            aggregated_attribution=post_state,
            pre_l1=pre_l1,
            source_l2_norm_sum=pre_l2,
            pre_l2_sq=pre_l2_sq,
            layout=self.layout,
            renyi_spec=self.renyi_spec,
            renyi_moments=renyi_moments,
            source_measure=source_measure,
            pre_aggregation_field=self.pre_aggregation_field,
        )

    def transition_diagnostics(self) -> Dict[str, torch.Tensor]:
        diagnostics: Dict[str, torch.Tensor] = {}
        if self._module_input_path_l2_sq is not None:
            value = self._module_input_path_l2_sq
            if self.batch_is_time:
                value = value.sum().reshape(1)
            diagnostics["transition_module_input_path_l2"] = value.sqrt()
        if self._routing_path_l2_sq is not None:
            value = self._routing_path_l2_sq
            if self.batch_is_time:
                value = value.sum().reshape(1)
            diagnostics["transition_routing_path_l2"] = value.sqrt()
        if (
            self.track_components
            and {"module_input", "routing"} <= self.component_posts.keys()
        ):
            module_post = self.component_posts["module_input"]
            routing_post = self.component_posts["routing"]
            if self.batch_is_time:
                module_post = module_post.sum(dim=0, keepdim=True)
                routing_post = routing_post.sum(dim=0, keepdim=True)
            feature_dims = (
                tuple(range(self.layout.metric_ndim, module_post.ndim))
                if self.layout
                else ()
            )
            module_l1 = (
                module_post.abs().sum(dim=feature_dims)
                if feature_dims
                else module_post.abs()
            )
            routing_l1 = (
                routing_post.abs().sum(dim=feature_dims)
                if feature_dims
                else routing_post.abs()
            )
            total_post = module_post + routing_post
            total_l1 = (
                total_post.abs().sum(dim=feature_dims)
                if feature_dims
                else total_post.abs()
            )
            denominator = (module_l1 + routing_l1).clamp_min(_numeric_eps(module_l1))
            diagnostics.update(
                {
                    "transition_module_component_l1": module_l1,
                    "transition_routing_component_l1": routing_l1,
                    "transition_routing_fraction": routing_l1 / denominator,
                    "transition_component_cancellation_ratio": total_l1 / denominator,
                }
            )
        if self._closure_max_abs is not None:
            value = self._closure_max_abs
            if self.batch_is_time:
                value = value.max().reshape(1)
            diagnostics["transition_closure_max_abs"] = value
        if self._source_measure_closure_max_abs is not None:
            value = self._source_measure_closure_max_abs
            if self.batch_is_time:
                value = value.max().reshape(1)
            diagnostics["source_measure_closure_max_abs"] = value
        return diagnostics


@dataclass(frozen=True)
class _AttentionTransitionFactors:
    """Path factors needed to reconstruct one source chunk of an Attention field."""

    module_input_delta: torch.Tensor
    post_gradient: torch.Tensor
    routing_delta: torch.Tensor


class FactorizedAttentionPathState:
    """Dynamic Attention state that never stores a ``Q x K x D`` edge field.

    Runtime updates retain path factors with native module/routing feature-map
    shapes and accumulate the post-side attribution state. Final source-fiber
    statistics are reconstructed in bounded ``K`` chunks during ``compute``.
    """

    def __init__(
        self,
        *,
        mode: str = "full_transition",
        batch_is_time: bool = False,
        active_tol: float = 0.0,
        renyi_spec: Optional[RenyiSpec] = None,
        pre_aggregation_field: Any = PreAggregationField.ROUTING_WEIGHTED,
        track_components: bool = False,
        validate_closure: bool = False,
        closure_atol: float = 1e-05,
        closure_rtol: float = 0.0001,
        source_chunk_size: int = 1,
    ) -> None:
        from ..routing import DynamicRoutingMode

        self.mode = DynamicRoutingMode(str(mode).lower())
        self.batch_is_time = bool(batch_is_time)
        self.active_tol = float(active_tol)
        self.renyi_spec = RenyiSpec.from_config(renyi_spec)
        self.pre_aggregation_field = PreAggregationField.from_config(
            pre_aggregation_field
        )
        self.track_components = bool(track_components)
        self.validate_closure = bool(validate_closure)
        self.closure_atol = float(closure_atol)
        self.closure_rtol = float(closure_rtol)
        self.source_chunk_size = int(source_chunk_size)
        if self.source_chunk_size < 1:
            raise ValueError("source_chunk_size must be at least 1.")
        self.previous_observation: Optional[SiteObservation] = None
        self.initial_module_input: Optional[torch.Tensor] = None
        self.initial_routing: Optional[torch.Tensor] = None
        self.transition_factors: List[_AttentionTransitionFactors] = []
        self.post_state: Optional[torch.Tensor] = None
        self.weighted_a: Optional[torch.Tensor] = None
        self.source_support: Optional[torch.Tensor] = None
        self.component_posts: Dict[str, torch.Tensor] = {}
        self._module_input_path_l2_sq: Optional[torch.Tensor] = None
        self._routing_path_l2_sq: Optional[torch.Tensor] = None
        self._closure_max_abs: Optional[torch.Tensor] = None
        self._source_measure_closure_max_abs: Optional[torch.Tensor] = None
        self._sample_count: Optional[int] = None
        self._shape: Optional[Tuple[int, int, int, int]] = None
        self._final_state_cache: Optional[FinalAttributionState] = None

    def observe(self, observation: SiteObservation) -> bool:
        current = StreamingFieldState._detach_observation(observation)
        if self.previous_observation is None:
            self._set_initial_observation(current)
            self.previous_observation = current
            return False
        transition = build_site_transition(self.previous_observation, current)
        self._record_transition_batch(
            transition,
            transition_count=1,
            sample_count=transition.module_input.shape[0],
        )
        self.previous_observation = current
        return True

    def observe_batch(
        self, observation: SiteObservation, *, path_points: int, sample_count: int
    ) -> bool:
        if self.previous_observation is None and self.initial_module_input is None:
            path_batch = observation.as_path_batch(path_points, sample_count)
            self._set_initial_observation(path_batch.path_point(0))
        transition, last_observation, transition_count = build_site_transition_batch(
            self.previous_observation,
            observation,
            path_points=path_points,
            sample_count=sample_count,
        )
        if transition is None:
            self.previous_observation = StreamingFieldState._detach_observation(
                last_observation
            )
            return False
        self._record_transition_batch(
            transition, transition_count=transition_count, sample_count=sample_count
        )
        self.previous_observation = StreamingFieldState._detach_observation(
            last_observation
        )
        return True

    def _set_initial_observation(self, observation: SiteObservation) -> None:
        routing = observation.routing_state
        if routing.kind != "dynamic" or not torch.is_tensor(routing.value):
            raise TypeError(
                "FactorizedAttentionPathState requires tensor-valued dynamic routing."
            )
        compute_dtype = (
            torch.float32
            if observation.module_input.dtype in (torch.float16, torch.bfloat16)
            else observation.module_input.dtype
        )
        self.initial_module_input = (
            observation.module_input.detach().to(compute_dtype).clone()
        )
        self.initial_routing = (
            routing.value.detach()
            .to(device=self.initial_module_input.device, dtype=compute_dtype)
            .clone()
        )

    @staticmethod
    def _sum_feature_squares(value: torch.Tensor) -> torch.Tensor:
        return value.square().sum(dim=tuple(range(2, value.ndim)))

    @staticmethod
    def _max_feature_abs(value: torch.Tensor) -> torch.Tensor:
        return value.abs().amax(dim=tuple(range(2, value.ndim)))

    def _record_transition_batch(
        self, transition: SiteTransition, *, transition_count: int, sample_count: int
    ) -> None:
        from ..routing import DynamicRoutingMode

        routing = transition.routing
        if routing.current.kind != "dynamic":
            raise TypeError("FactorizedAttentionPathState requires dynamic routing.")
        current = routing.current.value
        previous = routing.previous.value
        delta = routing.delta
        if not all((torch.is_tensor(value) for value in (current, previous, delta))):
            raise TypeError("Dynamic Attention routing states must be tensors.")
        if not (
            transition.module_input.ndim == 4
            and transition.module_input_delta.ndim == 4
            and (transition.post_gradient.ndim == 4)
            and (current.ndim == 4)
        ):
            raise ValueError(
                "Dynamic Attention requires module_input [T*B,H,K,D], post_gradient [T*B,H,Q,D], and routing [T*B,H,Q,K]."
            )
        expected = int(transition_count) * int(sample_count)
        if transition.module_input.shape[0] != expected:
            raise ValueError(
                f"Transition leading size must equal transitions*sample={expected}, got {transition.module_input.shape[0]}."
            )
        _, heads, keys, features = transition.module_input.shape
        queries = transition.post_gradient.shape[2]
        if transition.module_input_delta.shape != transition.module_input.shape:
            raise ValueError("Dynamic Attention module_input and delta shapes differ.")
        if transition.post_gradient.shape != (expected, heads, queries, features):
            raise ValueError(
                "Dynamic Attention gradient shape does not match module input."
            )
        if current.shape != (expected, heads, queries, keys):
            raise ValueError(
                "Dynamic Attention routing shape does not match module input/gradient."
            )
        if previous.shape != current.shape or delta.shape != current.shape:
            raise ValueError(
                "Dynamic Attention previous/current/delta routing shapes differ."
            )
        shape = (heads, queries, keys, features)
        if self._shape is None:
            self._shape = shape
            self._sample_count = int(sample_count)
        elif self._shape != shape or self._sample_count != int(sample_count):
            raise ValueError(
                "Dynamic Attention site shape changed across path batches."
            )

        def path_view(value: torch.Tensor) -> torch.Tensor:
            return value.reshape(transition_count, sample_count, *value.shape[1:])

        compute_dtype = (
            torch.float32
            if transition.module_input.dtype in (torch.float16, torch.bfloat16)
            else transition.module_input.dtype
        )
        module_input = path_view(transition.module_input).detach().to(compute_dtype)
        module_delta = (
            path_view(transition.module_input_delta).detach().to(compute_dtype).clone()
        )
        gradient = (
            path_view(transition.post_gradient)
            .detach()
            .to(device=module_input.device, dtype=compute_dtype)
            .clone()
        )
        previous_routing = (
            path_view(previous)
            .detach()
            .to(device=module_input.device, dtype=compute_dtype)
        )
        current_routing = (
            path_view(current)
            .detach()
            .to(device=module_input.device, dtype=compute_dtype)
        )
        routing_delta = (
            path_view(delta)
            .detach()
            .to(device=module_input.device, dtype=compute_dtype)
            .clone()
        )
        output_delta = (
            path_view(transition.aggregation_output_delta)
            .detach()
            .to(device=module_input.device, dtype=compute_dtype)
        )
        midpoint_routing = 0.5 * (previous_routing + current_routing)
        path_weight = (gradient * output_delta).abs().sum(dim=-1)
        weighted_a = (path_weight[..., None] * midpoint_routing.abs()).sum(dim=0)
        source_support = (midpoint_routing.abs() > 0).any(dim=0)
        if self.weighted_a is None:
            self.weighted_a = weighted_a.clone()
            self.source_support = source_support.clone()
        else:
            self.weighted_a.add_(weighted_a)
            assert self.source_support is not None
            self.source_support.logical_or_(source_support)
        module_transport_post: Optional[torch.Tensor] = None
        routing_transport_post: Optional[torch.Tensor] = None
        if self.mode == DynamicRoutingMode.MODULE_INPUT_ONLY:
            transport_post = torch.einsum(
                "tbhqk,tbhkd->tbhqd", current_routing, module_delta
            )
            factors = _AttentionTransitionFactors(
                module_input_delta=module_delta,
                post_gradient=gradient,
                routing_delta=routing_delta,
            )
        else:
            if self.track_components or self.validate_closure:
                module_transport_post = torch.einsum(
                    "tbhqk,tbhkd->tbhqd", previous_routing, module_delta
                )
                routing_transport_post = torch.einsum(
                    "tbhqk,tbhkd->tbhqd", routing_delta, module_input
                )
                transport_post = module_transport_post + routing_transport_post
            else:
                transport_post = output_delta
            factors = _AttentionTransitionFactors(
                module_input_delta=module_delta,
                post_gradient=gradient,
                routing_delta=routing_delta,
            )
        post_increment = (gradient * transport_post).sum(dim=0)
        if self.post_state is None:
            self.post_state = post_increment.clone()
        else:
            self.post_state.add_(post_increment)
        if self.track_components:
            if self.mode == DynamicRoutingMode.MODULE_INPUT_ONLY:
                module_transport_post = transport_post
                routing_transport_post = torch.zeros_like(transport_post)
            assert (
                module_transport_post is not None and routing_transport_post is not None
            )
            component_values = {
                "module_input": (gradient * module_transport_post).sum(dim=0),
                "routing": (gradient * routing_transport_post).sum(dim=0),
            }
            for key, value in component_values.items():
                if key not in self.component_posts:
                    self.component_posts[key] = value.clone()
                else:
                    self.component_posts[key].add_(value)
        module_path = self._sum_feature_squares(module_delta).sum(dim=0)
        routing_path = self._sum_feature_squares(routing_delta).sum(dim=0)
        if self._module_input_path_l2_sq is None:
            self._module_input_path_l2_sq = module_path
            self._routing_path_l2_sq = routing_path
        else:
            self._module_input_path_l2_sq.add_(module_path)
            assert self._routing_path_l2_sq is not None
            self._routing_path_l2_sq.add_(routing_path)
        if self.validate_closure:
            assert (
                module_transport_post is not None and routing_transport_post is not None
            )
            error = module_transport_post + routing_transport_post - output_delta
            tolerance = self.closure_atol + self.closure_rtol * output_delta.abs()
            if torch.any(error.abs() > tolerance):
                raise ValueError(
                    f"Dynamic routing transition failed aggregation closure: max_abs={float(error.abs().max().item()):.6g}."
                )
            closure = self._max_feature_abs(error).amax(dim=0)
            self._closure_max_abs = (
                closure
                if self._closure_max_abs is None
                else torch.maximum(self._closure_max_abs, closure)
            )
        self.transition_factors.append(factors)
        self._final_state_cache = None

    def _reconstruct_source_chunk(self, start: int, stop: int) -> torch.Tensor:
        from ..routing import DynamicRoutingMode

        if self.initial_module_input is None or self.initial_routing is None:
            raise ValueError("No initial dynamic Attention observation was recorded.")
        previous_input = self.initial_module_input[:, :, start:stop, :]
        previous_routing = self.initial_routing[:, :, :, start:stop]
        field: Optional[torch.Tensor] = None
        for factors in self.transition_factors:
            gradient = factors.post_gradient
            module_delta = factors.module_input_delta[:, :, :, start:stop, :]
            routing_delta = factors.routing_delta[:, :, :, :, start:stop]
            current_input = previous_input.unsqueeze(0) + module_delta.cumsum(dim=0)
            current_routing = previous_routing.unsqueeze(0) + routing_delta.cumsum(
                dim=0
            )
            if self.mode == DynamicRoutingMode.MODULE_INPUT_ONLY:
                contribution = torch.einsum(
                    "tbhqd,tbhqk,tbhkd->bhqkd", gradient, current_routing, module_delta
                )
            else:
                contribution = torch.einsum(
                    "tbhqd,tbhqk,tbhkd->bhqkd",
                    gradient,
                    current_routing - routing_delta,
                    module_delta,
                )
                contribution.add_(
                    torch.einsum(
                        "tbhqd,tbhqk,tbhkd->bhqkd",
                        gradient,
                        routing_delta,
                        current_input,
                    )
                )
            if field is None:
                field = contribution
            else:
                field.add_(contribution)
            previous_input = current_input[-1]
            previous_routing = current_routing[-1]
        if field is None:
            raise ValueError("No dynamic Attention transitions were recorded.")
        if self.batch_is_time:
            field = field.sum(dim=0, keepdim=True)
        return field

    def final_state(self) -> FinalAttributionState:
        if self._final_state_cache is not None:
            return self._final_state_cache
        if (
            not self.transition_factors
            or self.post_state is None
            or self._shape is None
            or (self.weighted_a is None)
            or (self.source_support is None)
        ):
            raise ValueError("Fewer than two SiteObservation values were accumulated.")
        _, _, keys, _ = self._shape
        layout = CanonicalSiteLayout(reduction_ndim=2, source_ndim=1, feature_ndim=1)
        post_state = self.post_state
        weighted_a = self.weighted_a
        source_support = self.source_support
        if self.batch_is_time:
            post_state = post_state.sum(dim=0, keepdim=True)
            weighted_a = weighted_a.sum(dim=0, keepdim=True)
            source_support = source_support.any(dim=0, keepdim=True)
        if post_state.dtype in (torch.float16, torch.bfloat16):
            post_state = post_state.float()
            weighted_a = weighted_a.float()
        routing_measure = build_source_measure(
            weighted_a, source_support, layout, support_tol=self.renyi_spec.support_tol
        )
        source_measure = (
            routing_measure
            if self.pre_aggregation_field == PreAggregationField.ORIGINAL
            else counting_source_measure(routing_measure)
        )
        pre_l1: Optional[torch.Tensor] = None
        pre_l2: Optional[torch.Tensor] = None
        pre_l2_sq: Optional[torch.Tensor] = None
        integrated_post: Optional[torch.Tensor] = None
        field_terms: Dict[float, torch.Tensor] = {}
        source_l2_terms: Dict[float, torch.Tensor] = {}
        for start in range(0, keys, self.source_chunk_size):
            stop = min(start + self.source_chunk_size, keys)
            field_numerator_chunk = self._reconstruct_source_chunk(start, stop)
            if field_numerator_chunk.dtype in (torch.float16, torch.bfloat16):
                field_numerator_chunk = field_numerator_chunk.float()
            measure_chunk = SourceMeasure(
                values=source_measure.values[..., start:stop],
                support=source_measure.support[..., start:stop],
                weighted_a=source_measure.weighted_a[..., start:stop],
            )
            if self.pre_aggregation_field == PreAggregationField.ORIGINAL:
                field_chunk = divide_by_source_measure(
                    field_numerator_chunk,
                    measure_chunk,
                    layout,
                    support_tol=self.renyi_spec.support_tol,
                )
            else:
                field_chunk = field_numerator_chunk
            chunk_post = integrate_source_measure(field_chunk, measure_chunk, layout)
            if integrated_post is None:
                integrated_post = chunk_post
            else:
                integrated_post.add_(chunk_post)
            chunk_l1, chunk_l2, chunk_l2_sq = compute_pre_statistics(
                field_chunk, layout, measure_chunk
            )
            if pre_l1 is None:
                pre_l1 = chunk_l1
                pre_l2 = chunk_l2
                pre_l2_sq = chunk_l2_sq
            else:
                pre_l1.add_(chunk_l1)
                assert pre_l2 is not None and pre_l2_sq is not None
                pre_l2.add_(chunk_l2)
                pre_l2_sq.add_(chunk_l2_sq)
            if self.renyi_spec.extended_orders:
                chunk_moments = compute_renyi_moments(
                    field_chunk, layout, self.renyi_spec, measure_chunk
                )
                for order in self.renyi_spec.extended_orders:
                    field_term = chunk_moments.field_terms[order]
                    source_term = chunk_moments.source_l2_terms[order]
                    if order not in field_terms:
                        field_terms[order] = field_term
                        source_l2_terms[order] = source_term
                    elif math.isinf(order):
                        field_terms[order] = torch.maximum(
                            field_terms[order], field_term
                        )
                        source_l2_terms[order] = torch.maximum(
                            source_l2_terms[order], source_term
                        )
                    else:
                        field_terms[order].add_(field_term)
                        source_l2_terms[order].add_(source_term)
        assert (
            pre_l1 is not None
            and pre_l2 is not None
            and (pre_l2_sq is not None)
            and (integrated_post is not None)
        )
        source_measure_error = integrated_post - post_state.to(integrated_post)
        source_measure_feature_dims = tuple(
            range(layout.metric_ndim, source_measure_error.ndim)
        )
        self._source_measure_closure_max_abs = (
            source_measure_error.abs().amax(dim=source_measure_feature_dims)
            if source_measure_feature_dims
            else source_measure_error.abs()
        )
        if self.validate_closure and (
            not torch.allclose(
                integrated_post,
                post_state.to(integrated_post),
                atol=self.closure_atol,
                rtol=self.closure_rtol,
            )
        ):
            raise ValueError(
                f"Source-measure integration does not reproduce factorized post attribution: max_abs={float(source_measure_error.abs().max().item()):.6g}."
            )
        self._final_state_cache = FinalAttributionState.from_moments(
            attribution_field=None,
            aggregated_attribution=integrated_post,
            pre_l1=pre_l1,
            source_l2_norm_sum=pre_l2,
            pre_l2_sq=pre_l2_sq,
            layout=layout,
            renyi_spec=self.renyi_spec,
            renyi_moments=(
                RenyiMomentState(
                    field_terms=field_terms, source_l2_terms=source_l2_terms
                )
                if self.renyi_spec.extended_orders
                else None
            ),
            source_measure=source_measure,
            pre_aggregation_field=self.pre_aggregation_field,
        )
        return self._final_state_cache

    def transition_diagnostics(self) -> Dict[str, torch.Tensor]:
        diagnostics: Dict[str, torch.Tensor] = {}
        if self._module_input_path_l2_sq is not None:
            value = self._module_input_path_l2_sq
            if self.batch_is_time:
                value = value.sum().reshape(1)
            diagnostics["transition_module_input_path_l2"] = value.sqrt()
        if self._routing_path_l2_sq is not None:
            value = self._routing_path_l2_sq
            if self.batch_is_time:
                value = value.sum().reshape(1)
            diagnostics["transition_routing_path_l2"] = value.sqrt()
        if (
            self.track_components
            and {"module_input", "routing"} <= self.component_posts.keys()
        ):
            module_post = self.component_posts["module_input"]
            routing_post = self.component_posts["routing"]
            if self.batch_is_time:
                module_post = module_post.sum(dim=0, keepdim=True)
                routing_post = routing_post.sum(dim=0, keepdim=True)
            module_l1 = module_post.abs().sum(dim=-1)
            routing_l1 = routing_post.abs().sum(dim=-1)
            total_l1 = (module_post + routing_post).abs().sum(dim=-1)
            denominator = (module_l1 + routing_l1).clamp_min(_numeric_eps(module_l1))
            diagnostics.update(
                {
                    "transition_module_component_l1": module_l1,
                    "transition_routing_component_l1": routing_l1,
                    "transition_routing_fraction": routing_l1 / denominator,
                    "transition_component_cancellation_ratio": total_l1 / denominator,
                }
            )
        if self._closure_max_abs is not None:
            value = self._closure_max_abs
            if self.batch_is_time:
                value = value.max().reshape(1)
            diagnostics["transition_closure_max_abs"] = value
        if self._source_measure_closure_max_abs is not None:
            value = self._source_measure_closure_max_abs
            if self.batch_is_time:
                value = value.max().reshape(1)
            diagnostics["source_measure_closure_max_abs"] = value
        return diagnostics

    def retained_factor_numel(self) -> int:
        """Return retained tensor elements for memory-contract regression tests."""
        total = 0
        for factors in self.transition_factors:
            for value in (
                factors.module_input_delta,
                factors.post_gradient,
                factors.routing_delta,
            ):
                total += value.numel()
        if self.initial_module_input is not None:
            total += self.initial_module_input.numel()
        if self.initial_routing is not None:
            total += self.initial_routing.numel()
        if self.post_state is not None:
            total += self.post_state.numel()
        if self.weighted_a is not None:
            total += self.weighted_a.numel()
        if self.source_support is not None:
            total += self.source_support.numel()
        return total
