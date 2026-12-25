"""Canonical final-state and local-statistic contracts shared by all engines."""

from dataclasses import dataclass
from types import MappingProxyType
from typing import Mapping

import torch

from .contracts import CanonicalSiteLayout, RenyiMomentState, RenyiSpec


FieldLayout = CanonicalSiteLayout


@dataclass(frozen=True)
class FiberMeasure:
    values: torch.Tensor
    support: torch.Tensor
    routing_intensity: torch.Tensor

    def __post_init__(self):
        if (
            self.values.shape != self.support.shape
            or self.values.shape != self.routing_intensity.shape
        ):
            raise ValueError("Fiber measure tensors must have identical shapes")
        if self.support.dtype != torch.bool:
            raise TypeError("Fiber support must be boolean")
        if torch.any(self.values < 0) or torch.any(self.routing_intensity < 0):
            raise ValueError("Fiber measure and routing intensity must be non-negative")


@dataclass(frozen=True)
class FinalAttributionState:
    attribution_field: torch.Tensor | None
    aggregated_attribution: torch.Tensor
    pre_l1: torch.Tensor
    source_l2_norm_sum: torch.Tensor
    pre_l2_sq: torch.Tensor
    layout: FieldLayout | None = None
    renyi_orders: tuple[float, ...] = (2.0,)
    renyi_support_tol: float = 1e-12
    field_terms: Mapping[float, torch.Tensor] | None = None
    source_l2_terms: Mapping[float, torch.Tensor] | None = None
    source_measure: FiberMeasure | None = None
    pre_aggregation_field: str = "routing_weighted"

    def __post_init__(self):
        if self.pre_aggregation_field not in {"original", "routing_weighted"}:
            raise ValueError("Unknown pre-aggregation representation")
        if (self.field_terms is None) != (self.source_l2_terms is None):
            raise ValueError("Both Renyi moment families must be supplied together")
        if (
            self.renyi_support_tol <= 0
            or not self.renyi_orders
            or 2.0 not in self.renyi_orders
        ):
            raise ValueError(
                "Final state requires Renyi order 2 and positive support tolerance"
            )
        shape = self.pre_l1.shape
        if self.source_l2_norm_sum.shape != shape or self.pre_l2_sq.shape != shape:
            raise ValueError(
                "Final sufficient moments must have identical local shapes"
            )
        tensors = [
            self.aggregated_attribution,
            self.pre_l1,
            self.source_l2_norm_sum,
            self.pre_l2_sq,
        ]
        if self.attribution_field is not None:
            tensors.append(self.attribution_field)
        if any(value.device != self.aggregated_attribution.device for value in tensors):
            raise ValueError("Final tensors must share a device")
        if self.layout is not None:
            if self.attribution_field is None:
                self.layout.validate_precomputed(self.aggregated_attribution, shape)
            else:
                self.layout.validate(
                    self.attribution_field, self.aggregated_attribution
                )
                self.layout.validate_precomputed(self.aggregated_attribution, shape)

    @property
    def renyi_spec(self):
        return RenyiSpec(self.renyi_orders, self.renyi_support_tol)

    @property
    def renyi_moments(self):
        if self.field_terms is None:
            return None
        return RenyiMomentState(self.field_terms, self.source_l2_terms)

    @classmethod
    def from_moments(
        cls,
        *,
        attribution_field,
        aggregated_attribution,
        pre_l1,
        source_l2_norm_sum,
        pre_l2_sq,
        layout=None,
        renyi_spec=RenyiSpec(),
        renyi_moments=None,
        source_measure=None,
        pre_aggregation_field="routing_weighted",
    ):
        measure = source_measure
        if measure is not None and not isinstance(measure, FiberMeasure):
            measure = FiberMeasure(measure.values, measure.support, measure.weighted_a)
        return cls(
            attribution_field,
            aggregated_attribution,
            pre_l1,
            source_l2_norm_sum,
            pre_l2_sq,
            layout=layout,
            renyi_orders=renyi_spec.orders,
            renyi_support_tol=renyi_spec.support_tol,
            field_terms=None if renyi_moments is None else renyi_moments.field_terms,
            source_l2_terms=(
                None if renyi_moments is None else renyi_moments.source_l2_terms
            ),
            source_measure=measure,
            pre_aggregation_field=getattr(
                pre_aggregation_field, "value", pre_aggregation_field
            ),
        )


@dataclass(frozen=True)
class LocalStatistics:
    metrics: Mapping[str, torch.Tensor]
    moments: Mapping[str, torch.Tensor]
    local_signed_mass: torch.Tensor
    local_output_importance: torch.Tensor
    active: torch.Tensor

    def __post_init__(self):
        object.__setattr__(self, "metrics", MappingProxyType(dict(self.metrics)))
        object.__setattr__(self, "moments", MappingProxyType(dict(self.moments)))
