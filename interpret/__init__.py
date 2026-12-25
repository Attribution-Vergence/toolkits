"""Typed attribution capture, execution, accumulation and measurement interfaces."""

from .contracts import (
    AggregateResult, FiberMeasure, FieldLayout, FinalAttributionState, LocalResult,
    ModuleObservation, RoutingCoefficients, PerSampleResult, Provenance,
    ReductionPolicy, SCHEMA_VERSION, SiteIdentity,
)
from .statistics import compute_local_statistics
from .reduction import aggregate_samples, combine_layers, concatenate_samples, reduce_locals
from .results import (
    to_records, write_json, write_measurement_results, read_measurement_samples,
    append_aggregate_csv, write_strategy_manifest,
)
from .capture import CaptureSession, preserve_measurement_state
from .bindings import site_from_property
from .sites import AttributionSite, AttentionAttributionSite, FixedRoutingAttributionSite, SiteSpec, TensorBinding
from .execution import run_endpoint_path
from .accumulation import AccumulationConsumer, StrategySelection, create_consumers
from .backends import BackendCapabilities, DynamicRoutingBackend, FixedRoutingBackend
from .observations import PathObservationBatch, ModuleTransition, AttributionIncrement, build_module_transition, form_attribution_increment

__all__ = [
    "preserve_measurement_state", "site_from_property", "PathObservationBatch",
    "write_measurement_results", "read_measurement_samples",
    "append_aggregate_csv", "write_strategy_manifest",
    "AggregateResult", "FiberMeasure", "FieldLayout", "FinalAttributionState", "LocalResult",
    "PerSampleResult", "Provenance", "ReductionPolicy", "SCHEMA_VERSION", "SiteIdentity",
    "compute_local_statistics", "aggregate_samples", "combine_layers", "concatenate_samples",
    "reduce_locals", "to_records", "write_json",
    "ModuleObservation", "RoutingCoefficients", "CaptureSession", "AttributionSite",
    "AttentionAttributionSite", "FixedRoutingAttributionSite", "SiteSpec", "TensorBinding",
    "run_endpoint_path",
    "AccumulationConsumer", "StrategySelection", "create_consumers",
    "BackendCapabilities", "DynamicRoutingBackend", "FixedRoutingBackend",
    "ModuleTransition", "AttributionIncrement", "build_module_transition", "form_attribution_increment",
]

from .reduction_kernel import ReductionMode, ReductionSpec, TokenGroupSelector, TokenPartitionSpec
from .site_spec import OutputTokenMode, OutputTokenSpec

__all__ += ["ReductionMode", "ReductionSpec", "TokenGroupSelector", "TokenPartitionSpec",
            "OutputTokenMode", "OutputTokenSpec"]
