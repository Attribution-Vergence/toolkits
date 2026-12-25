"""Publish typed local statistics directly from the shared mathematical core."""

from .core.statistics import compute_final_statistics
from .contracts import FinalAttributionState, LocalResult, Provenance, SiteIdentity


def compute_local_statistics(state: FinalAttributionState, *, site: SiteIdentity,
                             provenance: Provenance, sample_ids: tuple[str, ...],
                             active_tol: float = 0.0,
                             transition_diagnostics=None) -> LocalResult:
    if not isinstance(state, FinalAttributionState):
        raise TypeError("Statistics require a canonical FinalAttributionState")
    measure_kind = "explicit" if state.source_measure is not None else "counting"
    if (provenance.pre_aggregation_field != state.pre_aggregation_field
            or provenance.renyi_orders != state.renyi_orders
            or provenance.source_measure != measure_kind):
        raise ValueError("State and provenance disagree on representation, measure, or orders")
    local = compute_final_statistics(state, active_tol=active_tol)
    return LocalResult(
        site=site, provenance=provenance, sample_ids=sample_ids,
        metrics={key: value.detach() for key, value in local.metrics.items()},
        moments={key: value.detach() for key, value in local.moments.items()},
        local_signed_mass=local.local_signed_mass,
        local_output_importance=local.local_output_importance,
        active=local.active,
        transition_diagnostics=transition_diagnostics or {},
    )
