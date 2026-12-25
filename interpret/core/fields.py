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
from .numerics import _stable_l1_l2_sq


def _canonical_source_dims(layout: CanonicalSiteLayout) -> tuple[int, ...]:
    return tuple(range(layout.metric_ndim, layout.metric_ndim + layout.source_ndim))


def _canonical_feature_dims(layout: CanonicalSiteLayout, ndim: int) -> tuple[int, ...]:
    return tuple(range(layout.metric_ndim + layout.source_ndim, ndim))


def build_source_measure(
    weighted_a: torch.Tensor,
    support: torch.Tensor,
    layout: CanonicalSiteLayout,
    *,
    support_tol: float = 1e-12,
) -> SourceMeasure:
    """Normalize ``WeightedA`` to ``mu`` with mass equal to valid fiber size."""
    expected_ndim = layout.metric_ndim + layout.source_ndim
    if weighted_a.ndim != expected_ndim:
        raise ValueError(
            f"WeightedA rank {weighted_a.ndim} does not match metric+source rank {expected_ndim}."
        )
    if weighted_a.shape != support.shape:
        raise ValueError("WeightedA and source support shapes differ.")
    if support.dtype != torch.bool:
        support = support.to(torch.bool)
    weighted_a = weighted_a.clamp_min(0) * support.to(weighted_a.dtype)
    source_dims = _canonical_source_dims(layout)
    valid_mass = support.to(weighted_a.dtype).sum(dim=source_dims, keepdim=True)
    if torch.any(valid_mass == 0):
        raise ValueError(
            "Every local site coordinate must have at least one valid source."
        )
    total = weighted_a.sum(dim=source_dims, keepdim=True)
    normalized = weighted_a / total.clamp_min(support_tol) * valid_mass
    values = torch.where(total > support_tol, normalized, support.to(weighted_a.dtype))
    return SourceMeasure(values=values, support=support, weighted_a=weighted_a)


def source_measure_from_strength(
    strength_field: torch.Tensor,
    support_field: torch.Tensor,
    layout: CanonicalSiteLayout,
    *,
    support_tol: float = 1e-12,
) -> SourceMeasure:
    """Reduce absolute routing strength over feature axes and construct ``mu``."""
    feature_dims = _canonical_feature_dims(layout, strength_field.ndim)
    weighted_a = (
        strength_field.sum(dim=feature_dims) if feature_dims else strength_field
    )
    support = support_field.any(dim=feature_dims) if feature_dims else support_field
    return build_source_measure(weighted_a, support, layout, support_tol=support_tol)


def counting_source_measure(source_measure: SourceMeasure) -> SourceMeasure:
    """Use structural counting measure while retaining routing-strength diagnostics."""
    return SourceMeasure(
        values=source_measure.support.to(source_measure.values.dtype),
        support=source_measure.support,
        weighted_a=source_measure.weighted_a,
    )


def finalize_pre_aggregation_field(
    field_numerator: torch.Tensor,
    routing_measure: SourceMeasure,
    layout: CanonicalSiteLayout,
    pre_aggregation_field: Any,
    *,
    support_tol: float = 1e-12,
) -> Tuple[torch.Tensor, SourceMeasure]:
    """Resolve the stored field and the measure used by source statistics."""
    resolved_field = PreAggregationField.from_config(pre_aggregation_field)
    if resolved_field == PreAggregationField.ORIGINAL:
        return (
            divide_by_source_measure(
                field_numerator, routing_measure, layout, support_tol=support_tol
            ),
            routing_measure,
        )
    return (field_numerator, counting_source_measure(routing_measure))


def _measure_for_field(
    measure: torch.Tensor, layout: CanonicalSiteLayout
) -> torch.Tensor:
    for _ in range(layout.feature_ndim):
        measure = measure.unsqueeze(-1)
    return measure


def divide_by_source_measure(
    field_numerator: torch.Tensor,
    source_measure: SourceMeasure,
    layout: CanonicalSiteLayout,
    *,
    support_tol: float = 1e-12,
) -> torch.Tensor:
    """Convert an attribution numerator to density ``S`` with safe zero support."""
    measure = _measure_for_field(source_measure.values.to(field_numerator), layout)
    positive = measure > support_tol
    unsupported = ~positive & (field_numerator.abs() > support_tol)
    if torch.any(unsupported):
        raise ValueError(
            f"Attribution numerator is non-zero on a zero-measure source; max_abs={float(field_numerator.masked_select(unsupported).abs().max().item()):.6g}."
        )
    return torch.where(
        positive,
        field_numerator / measure.clamp_min(support_tol),
        torch.zeros_like(field_numerator),
    )


def integrate_source_measure(
    field_state: torch.Tensor,
    source_measure: SourceMeasure,
    layout: CanonicalSiteLayout,
) -> torch.Tensor:
    """Compute ``A[S] = integral S dmu`` on canonical source axes."""
    measure = _measure_for_field(source_measure.values.to(field_state), layout)
    return (field_state * measure).sum(dim=_canonical_source_dims(layout))


def compute_renyi_moments(
    field_state: torch.Tensor,
    layout: CanonicalSiteLayout,
    spec: RenyiSpec,
    source_measure: Optional[SourceMeasure] = None,
) -> RenyiMomentState:
    """Compute measure-aware extra-order moments from a canonical density field."""
    expected_ndim = 1 + layout.reduction_ndim + layout.source_ndim + layout.feature_ndim
    if field_state.ndim != expected_ndim:
        raise ValueError(
            f"field_state rank {field_state.ndim} does not match canonical layout rank {expected_ndim}."
        )
    metric_ndim = layout.metric_ndim
    source_dims = _canonical_source_dims(layout)
    feature_dims = _canonical_feature_dims(layout, field_state.ndim)
    field_dims = source_dims + feature_dims
    abs_field = field_state.abs()
    _, source_l2_sq = _stable_l1_l2_sq(field_state, feature_dims)
    source_l2 = torch.sqrt(source_l2_sq)
    if source_measure is None:
        measure = torch.ones_like(source_l2)
        support = torch.ones_like(source_l2, dtype=torch.bool)
    else:
        measure = source_measure.values.to(source_l2)
        support = measure > spec.support_tol
        if measure.shape != source_l2.shape:
            raise ValueError(
                f"Source measure shape must match canonical metric/source axes, got measure={tuple(measure.shape)} and field={tuple(field_state.shape)}."
            )
    measure_field = _measure_for_field(measure, layout)
    support_field = _measure_for_field(support, layout)

    def weighted_term(
        values: torch.Tensor,
        order: float,
        dims: tuple[int, ...],
        weight: torch.Tensor,
        valid: torch.Tensor,
    ) -> torch.Tensor:
        work_dtype = (
            torch.float64
            if values.dtype in (torch.float16, torch.bfloat16, torch.float32)
            else values.dtype
        )
        values = values.to(work_dtype)
        weight = weight.to(work_dtype)
        positive_tiny = torch.finfo(work_dtype).tiny
        if order == 0.0:
            term = weight * ((values > 0) & valid).to(values.dtype)
        elif order == 1.0:
            positive = (values > 0) & valid
            term = weight * torch.where(
                positive,
                values * torch.log2(values.clamp_min(positive_tiny)),
                torch.zeros_like(values),
            )
        elif math.isinf(order):
            masked = torch.where(valid, values, torch.zeros_like(values))
            return masked.amax(dim=dims) if dims else masked
        else:
            term = weight * values.pow(order)
        return term.sum(dim=dims) if dims else term

    return RenyiMomentState(
        field_terms={
            order: weighted_term(
                abs_field, order, field_dims, measure_field, support_field
            )
            for order in spec.extended_orders
        },
        source_l2_terms={
            order: weighted_term(source_l2, order, source_dims, measure, support)
            for order in spec.extended_orders
        },
    )


def _post_norms(
    post_state: torch.Tensor,
    pre_shape: torch.Size,
    layout: Optional[CanonicalSiteLayout] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    if layout is not None:
        feature_start = layout.metric_ndim
        feature_dims = tuple(range(feature_start, post_state.ndim))
        return _stable_l1_l2_sq(post_state, feature_dims)
    if post_state.shape == pre_shape:
        return _stable_l1_l2_sq(post_state, ())
    if post_state.shape[: len(pre_shape)] == pre_shape:
        reduce_dims = tuple(range(len(pre_shape), post_state.ndim))
        return _stable_l1_l2_sq(post_state, reduce_dims)
    if post_state.ndim > 1:
        reduce_dims = tuple(range(1, post_state.ndim))
        return _stable_l1_l2_sq(post_state, reduce_dims)
    return _stable_l1_l2_sq(post_state, ())


def compute_pre_statistics(
    field_state: torch.Tensor,
    layout: Optional[CanonicalSiteLayout] = None,
    source_measure: Optional[SourceMeasure] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute ``PreL1``, ``PreL2``, and ``PreL2^2`` under ``mu``."""
    if layout is not None:
        source_dims = _canonical_source_dims(layout)
        feature_dims = _canonical_feature_dims(layout, field_state.ndim)
        source_l1, source_l2_sq = _stable_l1_l2_sq(field_state, feature_dims)
        if source_measure is None:
            measure = torch.ones_like(source_l1)
        else:
            measure = source_measure.values.to(source_l1)
            if measure.shape != source_l1.shape:
                raise ValueError(
                    f"Source measure shape must match canonical metric/source axes, got measure={tuple(measure.shape)} and source={tuple(source_l1.shape)}."
                )
        measure = measure.to(source_l1.dtype)
        pre_l1 = (measure * source_l1).sum(dim=source_dims)
        pre_l2 = (measure * torch.sqrt(source_l2_sq)).sum(dim=source_dims)
        pre_l2_sq = (measure * source_l2_sq).sum(dim=source_dims)
        return (pre_l1, pre_l2, pre_l2_sq)
    if source_measure is not None:
        raise ValueError(
            "An explicit CanonicalSiteLayout is required with source_measure."
        )
    if field_state.ndim in (4, 5):
        edge_l1, edge_l2_sq = _stable_l1_l2_sq(field_state, (-1,))
        pre_l1 = edge_l1.sum(dim=-1)
        pre_l2 = torch.sqrt(edge_l2_sq).sum(dim=-1)
        pre_l2_sq = edge_l2_sq.sum(dim=-1)
        return (pre_l1, pre_l2, pre_l2_sq)
    if field_state.ndim in (2, 3):
        edge_l1, edge_l2_sq = _stable_l1_l2_sq(field_state, ())
        pre_l1 = edge_l1.sum(dim=-1)
        pre_l2 = torch.sqrt(edge_l2_sq).sum(dim=-1)
        pre_l2_sq = edge_l2_sq.sum(dim=-1)
        return (pre_l1, pre_l2, pre_l2_sq)
    raise ValueError(f"Unsupported field_state shape: {tuple(field_state.shape)}")
