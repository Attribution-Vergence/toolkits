"""Shared verified kernel; provenance in migration_manifest.json."""

from dataclasses import dataclass
from enum import Enum
import math
from typing import Any, Dict, List, Mapping, MutableMapping, Optional, Sequence, Tuple
import torch
from .contracts import RenyiMomentState
from .final_state import FinalAttributionState, LocalStatistics
from .fields import _post_norms, compute_renyi_moments
from .numerics import (
    _moment_dtype,
    _moment_thresholds,
    _masked_log2_positive,
    _masked_exp2_entropy,
    _renyi_term,
    _renyi_entropy,
    renyi_order_label,
)


def compute_final_statistics(
    state: FinalAttributionState, *, active_tol: float = 0.0
) -> LocalStatistics:
    """Publish paper-facing metrics from final Alg_formal maintained states."""
    if not isinstance(state, FinalAttributionState):
        raise TypeError("Statistics require a canonical FinalAttributionState")
    post_state = state.aggregated_attribution
    moment_dtype = _moment_dtype(post_state)
    pre_l1 = state.pre_l1.to(moment_dtype)
    pre_l2 = state.source_l2_norm_sum.to(moment_dtype)
    pre_l2_sq = state.pre_l2_sq.to(moment_dtype)
    if state.layout is not None:
        if state.attribution_field is None:
            state.layout.validate_precomputed(post_state, pre_l1.shape)
        else:
            state.layout.validate(state.attribution_field, post_state)
    post_l1, post_l2_sq = _post_norms(post_state, pre_l1.shape, state.layout)
    post_l1 = post_l1.to(moment_dtype)
    post_l2_sq = post_l2_sq.to(moment_dtype)
    norm_floor, energy_floor = _moment_thresholds(post_state, active_tol)
    finite = (
        torch.isfinite(pre_l1)
        & torch.isfinite(pre_l2)
        & torch.isfinite(pre_l2_sq)
        & torch.isfinite(post_l1)
        & torch.isfinite(post_l2_sq)
    )
    if not torch.all(finite):
        raise ValueError(
            "Non-finite local moments cannot be used for Attribution Vergence."
        )
    if torch.any(pre_l1 < 0) or torch.any(pre_l2 < 0) or torch.any(pre_l2_sq < 0):
        raise ValueError("Pre-aggregation norm moments must be non-negative.")
    if torch.any(post_l1 < 0) or torch.any(post_l2_sq < 0):
        raise ValueError("Post-aggregation norm moments must be non-negative.")
    active = (
        (pre_l1 > norm_floor)
        & (pre_l2 > norm_floor)
        & (post_l1 > norm_floor)
        & (pre_l2_sq > energy_floor)
        & (post_l2_sq > energy_floor)
    )
    zero = torch.zeros_like(post_l1)
    pre_l1_safe = torch.where(active, pre_l1, torch.ones_like(pre_l1))
    pre_l2_safe = torch.where(active, pre_l2, torch.ones_like(pre_l2))
    pre_l2_sq_safe = torch.where(active, pre_l2_sq, torch.ones_like(pre_l2_sq))
    post_l1_safe = torch.where(active, post_l1, torch.ones_like(post_l1))
    post_l2_sq_safe = torch.where(active, post_l2_sq, torch.ones_like(post_l2_sq))
    log_pre_l1 = _masked_log2_positive(pre_l1_safe, active)
    log_pre_l2 = _masked_log2_positive(pre_l2_safe, active)
    log_pre_l2_sq = _masked_log2_positive(pre_l2_sq_safe, active)
    log_post_l1 = _masked_log2_positive(post_l1_safe, active)
    log_post_l2_sq = _masked_log2_positive(post_l2_sq_safe, active)
    h2_s = 2.0 * log_pre_l1 - log_pre_l2_sq
    h2_a = 2.0 * log_post_l1 - log_post_l2_sq
    h2_pa = 2.0 * log_pre_l2 - log_pre_l2_sq
    v_alg = 2.0 * (log_pre_l1 - log_post_l1)
    v_geo = log_post_l2_sq - log_pre_l2_sq
    v_total = v_alg + v_geo
    d_a = torch.exp2(h2_a)
    metrics: Dict[str, torch.Tensor] = {
        "H2_S": torch.where(active, h2_s, zero),
        "D_S": _masked_exp2_entropy(torch.where(active, h2_s, zero), active),
        "H2_A": torch.where(active, h2_a, zero),
        "D_A": torch.where(active, d_a, zero),
        "H2_pA": torch.where(active, h2_pa, zero),
        "D_pA": _masked_exp2_entropy(torch.where(active, h2_pa, zero), active),
        "V_A_alg": torch.where(active, v_alg, zero),
        "V_A_geo": torch.where(active, v_geo, zero),
        "V_A": torch.where(active, v_total, zero),
        "active": active,
        "weight_L1": post_l1,
        "post_l2_sq": post_l2_sq,
        "pre_l1": pre_l1,
        "pre_l2": pre_l2,
        "pre_l2_sq": pre_l2_sq,
    }
    if state.renyi_spec.extended_orders:
        moments = state.renyi_moments
        if moments is None:
            if state.attribution_field is None or state.layout is None:
                raise ValueError(
                    "Extra Renyi orders require a retained field_state; many_site_reconstruction is not supported."
                )
            moments = compute_renyi_moments(
                state.attribution_field,
                state.layout,
                state.renyi_spec,
                state.source_measure,
            )
        if state.layout is not None:
            post_feature_dims = tuple(range(state.layout.metric_ndim, post_state.ndim))
        elif post_state.shape[: pre_l1.ndim] == pre_l1.shape:
            post_feature_dims = tuple(range(pre_l1.ndim, post_state.ndim))
        else:
            raise ValueError(
                "Extra Renyi orders require an explicit layout or a post_state whose prefix matches the local metric shape."
            )
        post_abs = post_state.abs()
        for order in state.renyi_spec.extended_orders:
            label = renyi_order_label(order)
            field_term = moments.field_terms[order].to(moment_dtype)
            source_term = moments.source_l2_terms[order].to(moment_dtype)
            post_term = _renyi_term(
                post_abs, order, post_feature_dims, state.renyi_spec.support_tol
            )
            h_s = _renyi_entropy(
                pre_l1_safe, field_term, order, state.renyi_spec.support_tol
            )
            h_a = _renyi_entropy(
                post_l1_safe, post_term, order, state.renyi_spec.support_tol
            )
            h_pa = _renyi_entropy(
                pre_l2_safe, source_term, order, state.renyi_spec.support_tol
            )
            h_s = torch.where(active, h_s, zero)
            h_a = torch.where(active, h_a, zero)
            h_pa = torch.where(active, h_pa, zero)
            metrics.update(
                {
                    f"H{label}_S": h_s,
                    f"D{label}_S": _masked_exp2_entropy(h_s, active),
                    f"H{label}_A": h_a,
                    f"D{label}_A": _masked_exp2_entropy(h_a, active),
                    f"H{label}_pA": h_pa,
                    f"D{label}_pA": _masked_exp2_entropy(h_pa, active),
                    f"V{label}_A": h_s - h_a,
                }
            )
    metrics["V_A_decomposition_error"] = metrics["V_A"] - (
        metrics["V_A_alg"] + metrics["V_A_geo"]
    )
    metrics["V_A_identity_error"] = metrics["V_A"] - (metrics["H2_S"] - metrics["H2_A"])
    feature_dims = tuple(range(active.ndim, post_state.ndim))
    signed_mass = post_state.sum(dim=feature_dims) if feature_dims else post_state
    output_importance = (
        post_state.abs().sum(dim=feature_dims) if feature_dims else post_state.abs()
    )
    return LocalStatistics(
        metrics={
            key: value
            for key, value in metrics.items()
            if key
            not in {
                "active",
                "weight_L1",
                "post_l2_sq",
                "pre_l1",
                "pre_l2",
                "pre_l2_sq",
            }
        },
        moments={
            "pre_l1": pre_l1,
            "source_l2_norm_sum": pre_l2,
            "pre_l2_sq": pre_l2_sq,
            "post_l2_sq": post_l2_sq,
        },
        local_signed_mass=signed_mass.detach(),
        local_output_importance=output_importance.detach(),
        active=active.detach(),
    )
