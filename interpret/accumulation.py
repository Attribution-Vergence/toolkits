"""State consumers and strategy selection, separate from hooks and publication."""

from dataclasses import dataclass, replace

import torch

from .core.contracts import PreAggregationField, RenyiSpec
from .routing import DynamicRoutingSpec
from .backends import routing_backend
from .sites import AttentionAttributionSite, FixedRoutingAttributionSite
from .strategies import FactorizedAttentionPathState, StreamingFieldState


@dataclass(frozen=True)
class StrategySelection:
    requested: str
    resolved: str
    backend: str
    reason: str
    estimated_streaming_bytes: int | None = None
    estimated_factorized_bytes: int | None = None
    memory_budget_bytes: int | None = None


def normalize_strategy(value):
    aliases = {"auto": "auto", "streaming": "streaming_field", "streaming_field": "streaming_field",
               "many_site": "many_site_reconstruction", "many_site_reconstruction": "many_site_reconstruction"}
    key = str(value or "auto").lower()
    if key not in aliases:
        raise ValueError(f"Unsupported accumulation strategy: {value}")
    return aliases[key]


class AccumulationConsumer:
    """Accumulate observations, then hand final state to the statistics adapter."""

    def __init__(self, selection, config, *, path_intervals=None, memory_budget_bytes=None):
        capabilities = routing_backend(selection.backend).capabilities
        if selection.resolved not in {"streaming_field", "many_site_reconstruction"}:
            raise ValueError("Accumulation requires a resolved strategy")
        if selection.resolved == "many_site_reconstruction" and not capabilities.factorized_reconstruction:
            raise ValueError("Backend does not support bounded reconstruction")
        self.selection = selection
        self.path_intervals = path_intervals
        self.memory_budget_bytes = memory_budget_bytes
        if memory_budget_bytes is not None and memory_budget_bytes < 1:
            raise ValueError("memory_budget_bytes must be positive")
        self._memory_resolved = False
        self.vergence_strategy = selection.resolved
        self.active_tol = float(config.get("active_tol", 0.0))
        self.renyi_spec = RenyiSpec.from_config(config.get("renyi"))
        self.pre_aggregation_field = PreAggregationField.from_config(config.get("pre_aggregation_field"))
        self.return_edge = bool(config.get("return_edge", False))
        self.materialized_field_required = self.return_edge or bool(config.get("store_edge_state", False))
        self.return_post = bool(config.get("return_post", False))
        if config.get("batch_is_time", False) or config.get("per_step_vergence", False):
            raise ValueError("V2 consumers require sample-preserving final-field statistics")
        if config.get("compile_stats", False):
            raise ValueError("V2 accumulation does not yet support compile_stats")
        if selection.resolved == "many_site_reconstruction" and (self.return_edge or config.get("store_edge_state", False)):
            raise ValueError("Materialized edge requests require streaming_field")
        self.dynamic_routing = DynamicRoutingSpec.from_config(config.get("dynamic_routing"))
        self._kwargs = dict(active_tol=self.active_tol, renyi_spec=self.renyi_spec,
                            pre_aggregation_field=self.pre_aggregation_field)
        if selection.backend == "dynamic":
            spec = self.dynamic_routing
            self._kwargs.update(mode=spec.mode.value, track_components=spec.track_components,
                                validate_closure=spec.validate_closure,
                                closure_atol=spec.closure_atol, closure_rtol=spec.closure_rtol)
        self.reset()

    def reset(self):
        self._memory_resolved = False
        if self.selection.resolved == "many_site_reconstruction":
            self._state = FactorizedAttentionPathState(
                **self._kwargs, source_chunk_size=self.dynamic_routing.source_chunk_size,
            )
        else:
            self._state = StreamingFieldState(**self._kwargs)

    def _validate_kind(self, observation):
        if observation.routing_state.kind != self.selection.backend:
            raise TypeError("Observation routing kind does not match the selected backend")

    def observe_site(self, observation):
        self._validate_kind(observation)
        self._resolve_memory(observation, sample_count=observation.module_input.shape[0])
        return self._state.observe(observation)

    def observe_site_batch(self, observation, *, path_points, sample_count):
        self._validate_kind(observation)
        self._resolve_memory(observation, sample_count=sample_count)
        return self._state.observe_batch(observation, path_points=path_points, sample_count=sample_count)

    def _resolve_memory(self, observation, *, sample_count):
        if self._memory_resolved or self.memory_budget_bytes is None:
            return
        if self.selection.backend != "dynamic":
            # Fixed native kernels have backend-specific temporary shapes. Do not
            # mislabel an unbounded fixed replay as factorized reconstruction.
            self.selection = replace(self.selection, memory_budget_bytes=self.memory_budget_bytes)
            self._memory_resolved = True
            return
        if self.path_intervals is None:
            raise ValueError("Memory selection requires the complete interval count")
        _, groups, sources, features = observation.module_input.shape
        outputs = observation.post_gradient.shape[2]
        element_bytes = max(4, observation.module_input.element_size())
        local = sample_count * groups * outputs
        edge = local * sources * features * element_bytes
        post = local * features * element_bytes
        # Conservative live tensor accounting, including final double moments,
        # source measures, transport temporaries and retained path factors.
        common = post * 4 + local * sources * 8 * 4 + local * 8 * 32
        streaming = 6 * edge + common
        chunk = min(sources, self.dynamic_routing.source_chunk_size)
        path = self.path_intervals
        factors = path * sample_count * groups * (
            sources * features * 2 + outputs * sources * 3 + outputs * features * 4
        ) * element_bytes
        factorized = factors + 6 * local * chunk * features * element_bytes + common
        budget = self.memory_budget_bytes
        resolved = self.selection.resolved
        reason = "explicit strategy; estimated tensor working set"
        if self.selection.requested == "auto" and not self.materialized_field_required:
            candidates = [(streaming, "streaming_field"), (factorized, "many_site_reconstruction")]
            candidates = [item for item in candidates if item[0] <= budget]
            if not candidates:
                raise MemoryError(f"Both strategies exceed budget={budget}: streaming={streaming}, factorized={factorized}")
            _, resolved = min(candidates)
            reason = "minimum estimated live tensor bytes within budget"
        estimate = streaming if resolved == "streaming_field" else factorized
        if estimate > budget:
            raise MemoryError(f"{resolved} estimate={estimate} exceeds budget={budget}")
        old = self.selection.resolved
        self.selection = replace(self.selection, resolved=resolved, reason=reason,
                                 estimated_streaming_bytes=streaming,
                                 estimated_factorized_bytes=factorized,
                                 memory_budget_bytes=budget)
        self.vergence_strategy = resolved
        if resolved != old:
            self.reset()
        self._memory_resolved = True

    def observe_module_batch(self, observation, *, path_points, sample_count):
        from .contracts import ModuleObservation
        if not isinstance(observation, ModuleObservation):
            raise TypeError("Module capture requires a canonical observation")
        return self.observe_site_batch(observation, path_points=path_points, sample_count=sample_count)

    def local_result(self, *, site, provenance, sample_ids):
        from .statistics import compute_local_statistics
        return compute_local_statistics(
            self.final_state(), site=site, provenance=provenance, sample_ids=sample_ids,
            active_tol=self.active_tol,
            transition_diagnostics=(self._state.transition_diagnostics()
                                    if self.selection.backend == "dynamic" else {}),
        )

    def final_state(self):
        return self._state.final_state()


def create_consumers(sites, configs, *, path_intervals, strategy="auto",
                     memory_budget_bytes=256 * 1024 * 1024):
    """Resolve capabilities first, then estimate live bytes at the first observation.

    Fixed sites always use their supported streaming backend; forcing Attention
    reconstruction never labels fixed observation replay as bounded reconstruction.
    The initial token-count choice is provisional when a memory budget is set.
    """
    sites = tuple(sites)
    if path_intervals < 1 or set(configs) != {site.name for site in sites}:
        raise ValueError("Strategy selection requires a positive interval count and aligned site configs")
    requested = normalize_strategy(strategy)
    groups = {}
    forced = set()
    for site in sites:
        if isinstance(site, AttentionAttributionSite):
            key = site.spec.schedule_key
            count = site.output_tokens.explicit_count
            previous = groups.get(key, 0)
            groups[key] = None if count is None or previous is None else count + previous
            config = configs[site.name]
            if config.get("return_edge", False) or config.get("store_edge_state", False):
                forced.add(key)
        elif not isinstance(site, FixedRoutingAttributionSite):
            raise TypeError(f"No accumulation backend for site {site.name}")
    consumers = {}
    for site in sites:
        if isinstance(site, FixedRoutingAttributionSite):
            kind, resolved, reason = "fixed", "streaming_field", "fixed backend has no bounded reconstruction"
        else:
            kind = "dynamic"
            if requested == "auto":
                count = groups[site.spec.schedule_key]
                resolved = "streaming_field" if site.spec.schedule_key in forced or (count is not None and count <= path_intervals) else "many_site_reconstruction"
                reason = "materialized field required" if site.spec.schedule_key in forced else "explicit output count versus path intervals"
            else:
                resolved, reason = requested, "explicit strategy"
        capabilities = routing_backend(kind).capabilities
        if resolved == "many_site_reconstruction" and not capabilities.factorized_reconstruction:
            raise ValueError(f"Backend {kind} cannot reconstruct bounded source chunks")
        selection = StrategySelection(requested, resolved, kind, reason)
        consumers[site.name] = AccumulationConsumer(
            selection, configs[site.name], path_intervals=path_intervals,
            memory_budget_bytes=configs[site.name].get("memory_budget_bytes", memory_budget_bytes),
        )
    return consumers
