"""Stage contracts. No model, executor, or current-runtime dependencies."""

from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Mapping
import math
import re

import torch

from .core.final_state import FieldLayout, FiberMeasure, FinalAttributionState


SCHEMA_VERSION = "interpret.runtime_v2.1"
_STATISTIC = re.compile(r"^(?:H(?:\d+(?:p\d+)?|inf)_(?:S|A|pA)|D(?:\d+(?:p\d+)?|inf)?_(?:S|A|pA)|V(?:\d+(?:p\d+)?|inf)?_A(?:_geo|_alg|_identity_error|_decomposition_error)?)$")


def is_statistic(key: str) -> bool:
    return _STATISTIC.fullmatch(key) is not None


def _tensors(values: Mapping[str, torch.Tensor], shape: tuple[int, ...]):
    copied = dict(values)
    for key, value in copied.items():
        if not torch.is_tensor(value) or tuple(value.shape) != shape:
            raise ValueError(f"{key}: expected tensor shape {shape}")
        if not torch.isfinite(value).all():
            raise ValueError(f"{key}: non-finite tensor")
    # Freeze ownership of field names; tensor storage itself is read-only by convention.
    return MappingProxyType(copied)


def _sample_ids(ids: tuple[str, ...]) -> None:
    if not isinstance(ids, tuple) or not ids or any(not isinstance(item, str) or not item for item in ids):
        raise ValueError("sample_ids must be a non-empty tuple of strings")
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate sample IDs")


@dataclass(frozen=True)
class SiteIdentity:
    site_id: str
    module: str
    layer: int | None
    token_scope: str = "all"

    def __post_init__(self):
        if not self.site_id or not self.module or not self.token_scope:
            raise ValueError("Site identity fields must not be empty")
        if self.layer is not None and self.layer < 0:
            raise ValueError("layer must be non-negative")


@dataclass(frozen=True)
class Provenance:
    objective: str
    integration_protocol: str
    transition_rule: str
    pre_aggregation_field: str
    source_measure: str
    renyi_orders: tuple[float, ...] = (2.0,)
    requested_strategy: str = "unspecified"
    resolved_strategy: str = "unspecified"
    config_json: str = "{}"
    schema_version: str = SCHEMA_VERSION

    def __post_init__(self):
        if self.schema_version != SCHEMA_VERSION:
            raise ValueError("Unsupported runtime schema version")
        if self.pre_aggregation_field not in {"original", "routing_weighted"}:
            raise ValueError("Unknown pre-aggregation representation")
        if not self.source_measure or not self.objective:
            raise ValueError("Objective and source measure must be explicit")


@dataclass(frozen=True)
class RoutingCoefficients:
    """Coefficients/descriptor at a path point, distinct from the fiber measure."""

    kind: str
    value: Any
    source: str
    layout: tuple[str, ...] = ()

    def __post_init__(self):
        if self.kind not in {"dynamic", "fixed"}:
            raise ValueError("Unknown routing coefficient kind")
        if self.kind == "dynamic" and (not torch.is_tensor(self.value) or self.value.ndim != 4):
            raise ValueError("Dynamic coefficients must be [sample, group, output, source]")


@dataclass(frozen=True)
class ModuleObservation:
    module_input: torch.Tensor
    module_output: torch.Tensor
    post_gradient: torch.Tensor
    routing_coefficients: RoutingCoefficients

    def __post_init__(self):
        tensors = (self.module_input, self.module_output, self.post_gradient)
        if any(not torch.is_tensor(value) or value.ndim < 1 for value in tensors):
            raise ValueError("Module observations must preserve a leading sample axis")
        if self.module_output.shape != self.post_gradient.shape:
            raise ValueError("Module output and post gradient shapes disagree")
        if any(value.shape[0] != tensors[0].shape[0] for value in tensors):
            raise ValueError("Module observation sample axes disagree")
        if self.routing_coefficients.kind == "dynamic":
            if self.routing_coefficients.value.shape[0] != tensors[0].shape[0]:
                raise ValueError("Routing and module sample axes disagree")

    @property
    def routing_state(self):
        """Read-only kernel protocol view, not a second state object."""
        return self.routing_coefficients

    @property
    def aggregation_output(self):
        return self.module_output

    def at_time(self, index, width=1):
        from dataclasses import replace
        start, stop = index * width, (index + 1) * width
        coefficients = self.routing_coefficients
        if coefficients.kind == "dynamic":
            coefficients = replace(coefficients, value=coefficients.value[start:stop])
        return ModuleObservation(self.module_input[start:stop], self.module_output[start:stop],
                                 self.post_gradient[start:stop], coefficients)

    def as_path_batch(self, path_points, sample_count):
        from .observations import PathObservationBatch
        return PathObservationBatch.from_packed(self, path_points, sample_count)


@dataclass(frozen=True)
class LocalResult:
    site: SiteIdentity
    provenance: Provenance
    sample_ids: tuple[str, ...]
    metrics: Mapping[str, torch.Tensor]
    moments: Mapping[str, torch.Tensor]
    local_signed_mass: torch.Tensor
    local_output_importance: torch.Tensor
    active: torch.Tensor
    sample_dim: int = 0
    transition_diagnostics: Mapping[str, torch.Tensor] = field(default_factory=dict)

    def __post_init__(self):
        _sample_ids(self.sample_ids)
        shape = tuple(self.active.shape)
        if self.active.dtype != torch.bool or not shape:
            raise ValueError("active must be a non-scalar boolean tensor")
        if not 0 <= self.sample_dim < len(shape) or shape[self.sample_dim] != len(self.sample_ids):
            raise ValueError("Local sample axis and sample IDs disagree")
        if any(not is_statistic(key) for key in self.metrics):
            raise ValueError("Local metrics must contain statistics, not reduction aliases")
        if not {"H2_S", "H2_A", "H2_pA", "V_A", "V_A_geo", "V_A_alg"}.issubset(self.metrics):
            raise ValueError("Local result is missing required statistics")
        object.__setattr__(self, "metrics", _tensors(self.metrics, shape))
        object.__setattr__(self, "moments", _tensors(self.moments, shape))
        _tensors({"local_signed_mass": self.local_signed_mass, "local_output_importance": self.local_output_importance}, shape)
        if torch.any(self.local_output_importance < 0):
            raise ValueError("Output importance must be non-negative")
        all_tensors = [*self.metrics.values(), *self.moments.values(), self.local_signed_mass, self.local_output_importance]
        if any(value.device != self.active.device for value in all_tensors):
            raise ValueError("Local tensors must share a device")
        object.__setattr__(self, "transition_diagnostics", MappingProxyType(dict(self.transition_diagnostics)))


@dataclass(frozen=True)
class ReductionPolicy:
    mode: str
    zero_mass: str
    strict: bool
    layer_operation: str | None = None
    constituent_sites: tuple[str, ...] = ()


@dataclass(frozen=True)
class PerSampleResult:
    site: SiteIdentity
    provenance: Provenance
    reduction: ReductionPolicy
    sample_ids: tuple[str, ...]
    metrics: Mapping[str, torch.Tensor]
    diagnostics: Mapping[str, torch.Tensor]

    def __post_init__(self):
        _sample_ids(self.sample_ids)
        shape = (len(self.sample_ids),)
        if any(not is_statistic(key) and key not in {"signed_attribution_mass", "output_importance"} for key in self.metrics):
            raise ValueError("Per-sample metrics contain non-canonical fields")
        object.__setattr__(self, "metrics", _tensors(self.metrics, shape))
        object.__setattr__(self, "diagnostics", _tensors(self.diagnostics, shape))


@dataclass(frozen=True)
class AggregateResult:
    site: SiteIdentity
    provenance: Provenance
    reduction: ReductionPolicy
    sample_ids: tuple[str, ...]
    metrics: Mapping[str, float]
    diagnostics: Mapping[str, float]

    def __post_init__(self):
        _sample_ids(self.sample_ids)
        if any(not is_statistic(key) and key not in {"signed_attribution_mass", "output_importance"}
               for key in self.metrics):
            raise ValueError("Aggregate metrics contain non-canonical fields")
        for name in ("metrics", "diagnostics"):
            values = dict(getattr(self, name))
            if any(not isinstance(value, (int, float)) or not math.isfinite(value)
                   for value in values.values()):
                raise ValueError("Aggregate measurements must be finite scalars")
            object.__setattr__(self, name, MappingProxyType(values))

    @property
    def n_samples(self) -> int:
        return len(self.sample_ids)
