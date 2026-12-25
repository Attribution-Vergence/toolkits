"""Canonical observation/transition/increment boundary over verified kernels."""

from dataclasses import dataclass, replace

from .core.observations import build_site_transition
from .contracts import ModuleObservation


@dataclass(frozen=True)
class PathObservationBatch:
    packed: ModuleObservation
    path_points: int
    sample_count: int

    @classmethod
    def from_packed(cls, observation, path_points, sample_count):
        if path_points < 1 or sample_count < 1:
            raise ValueError("Path and sample counts must be positive")
        if observation.module_input.shape[0] != path_points * sample_count:
            raise ValueError("Packed observation leading axis must equal path * sample")
        return cls(observation, path_points, sample_count)

    def _view(self, tensor):
        return tensor.reshape(self.path_points, self.sample_count, *tensor.shape[1:])

    @property
    def module_input(self):
        return self._view(self.packed.module_input)

    @property
    def post_gradient(self):
        return self._view(self.packed.post_gradient)

    @property
    def module_output(self):
        return self._view(self.packed.module_output)

    @property
    def aggregation_output(self):
        return self.module_output

    @property
    def routing_state(self):
        coefficients = self.packed.routing_coefficients
        # Kernel path batches have an explicit time axis, unlike point contracts.
        from .routing import RoutingState
        return RoutingState(coefficients.kind,
                            self._view(coefficients.value) if coefficients.kind == "dynamic" else coefficients.value,
                            layout=coefficients.layout, source=coefficients.source)

    def path_point(self, index):
        index = index if index >= 0 else self.path_points + index
        if not 0 <= index < self.path_points:
            raise IndexError("Path point out of range")
        return self.packed.at_time(index, width=self.sample_count)


@dataclass(frozen=True)
class ModuleTransition:
    module_input: object
    module_input_delta: object
    post_gradient: object
    routing_transition: object
    module_output_delta: object

    @property
    def routing(self):
        return self.routing_transition

    @property
    def aggregation_output_delta(self):
        return self.module_output_delta


def build_module_transition(previous, current):
    if not isinstance(previous, ModuleObservation) or not isinstance(current, ModuleObservation):
        raise TypeError("Module transitions require canonical observations")
    native = build_site_transition(previous, current)
    return ModuleTransition(native.module_input, native.module_input_delta,
                            native.post_gradient, native.routing, native.aggregation_output_delta)


@dataclass(frozen=True)
class AttributionIncrement:
    field_increment_numerator: object
    aggregated_attribution_increment: object
    layout: object
    routing_intensity: object
    source_support: object
    source_measure: object
    components: object
    component_posts: object
    transported_module_output_delta: object

    @classmethod
    def from_kernel(cls, value):
        return cls(value.field, value.post, value.layout, value.weighted_a,
                   value.source_support, value.source_measure, value.components,
                   value.component_posts, value.transport_post)


def form_attribution_increment(transition, *, mode="full_transition", track_components=False):
    from .backends import form_local_increment
    if not isinstance(transition, ModuleTransition):
        raise TypeError("Attribution increments require a ModuleTransition")
    return AttributionIncrement.from_kernel(form_local_increment(
        transition, mode=mode, track_components=track_components,
    ))
