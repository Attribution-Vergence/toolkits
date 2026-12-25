"""Shared verified kernel; provenance in migration_manifest.json."""

from dataclasses import dataclass
from enum import Enum
import math
from typing import Any, Dict, List, Mapping, MutableMapping, Optional, Sequence, Tuple
import torch


def _numeric_eps(tensor: torch.Tensor) -> torch.Tensor:
    if torch.is_floating_point(tensor):
        value = max(torch.finfo(tensor.dtype).tiny, 1e-12)
        return torch.tensor(value, device=tensor.device, dtype=tensor.dtype)
    return torch.tensor(1e-30, device=tensor.device)


def _moment_dtype(tensor: torch.Tensor) -> torch.dtype:
    """Use float64 for small sufficient moments without widening full fields."""
    if tensor.dtype in (torch.float16, torch.bfloat16, torch.float32):
        return torch.float64
    return tensor.dtype


def _stable_l1_l2_sq(
    tensor: torch.Tensor, dims: tuple[int, ...]
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute L1 and squared-L2 moments without an absolute additive floor.

    The max-rescaled squared sum avoids overflow/underflow while keeping the
    full field in its native dtype. Only the reduced sufficient moments are
    promoted to float64.
    """
    work_dtype = _moment_dtype(tensor)
    absolute = tensor.abs()
    if not dims:
        absolute_work = absolute.to(work_dtype)
        return (absolute_work, absolute_work.square())
    l1 = absolute.sum(dim=dims, dtype=work_dtype)
    scale_keepdim = absolute.amax(dim=dims, keepdim=True)
    normalized = torch.where(
        scale_keepdim > 0, absolute / scale_keepdim, torch.zeros_like(absolute)
    )
    normalized_l2_sq = normalized.square().sum(dim=dims, dtype=work_dtype)
    scale = scale_keepdim
    for dim in sorted(dims, reverse=True):
        scale = scale.squeeze(dim)
    l2_sq = normalized_l2_sq * scale.to(work_dtype).square()
    return (l1, l2_sq)


def _masked_log2_positive(value: torch.Tensor, active: torch.Tensor) -> torch.Tensor:
    """Evaluate log2 on positive active entries and return zero elsewhere."""
    work_dtype = _moment_dtype(value)
    value = value.to(work_dtype)
    safe = torch.where(active, value, torch.ones_like(value))
    return torch.where(active, torch.log2(safe), torch.zeros_like(value))


def _moment_thresholds(
    reference: torch.Tensor, active_tol: float
) -> tuple[float, float]:
    """Return norm- and squared-norm thresholds for local log statistics."""
    if active_tol < 0:
        raise ValueError("active_tol must be non-negative.")
    dtype = reference.dtype
    if dtype in (torch.float16, torch.bfloat16):
        dtype = torch.float32
    if not dtype.is_floating_point:
        dtype = torch.float32
    numerical_norm_floor = math.sqrt(torch.finfo(dtype).tiny)
    norm_floor = max(float(active_tol), numerical_norm_floor)
    return (norm_floor, norm_floor * norm_floor)


def _parse_renyi_order(value: Any) -> float:
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"inf", "+inf", "infinity", "+infinity", "\\inf"}:
            return math.inf
        value = normalized
    order = float(value)
    if math.isnan(order) or order <= 0.0:
        raise ValueError("Renyi orders must be positive numbers or 'inf'.")
    return order


def renyi_order_label(order: float) -> str:
    """Return a stable metric-key component such as ``0p5``, ``2``, or ``inf``."""
    if math.isinf(order):
        return "inf"
    if float(order).is_integer():
        return str(int(order))
    return format(float(order), ".12g").replace(".", "p")


def _renyi_term(
    values: torch.Tensor, order: float, dims: tuple[int, ...], support_tol: float
) -> torch.Tensor:
    """Reduce non-negative unnormalized masses to one Rényi sufficient term."""
    del support_tol
    work_dtype = (
        torch.float64
        if values.dtype in (torch.float16, torch.bfloat16, torch.float32)
        else values.dtype
    )
    values = values.to(work_dtype)
    positive_tiny = torch.finfo(work_dtype).tiny
    if order == 0.0:
        term = (values > 0).to(values.dtype)
        return term.sum(dim=dims) if dims else term
    if order == 1.0:
        positive = values > 0
        term = torch.where(
            positive,
            values * torch.log2(values.clamp_min(positive_tiny)),
            torch.zeros_like(values),
        )
        return term.sum(dim=dims) if dims else term
    if math.isinf(order):
        return values.amax(dim=dims) if dims else values
    term = values.pow(order)
    return term.sum(dim=dims) if dims else term


def _renyi_entropy(
    mass: torch.Tensor, term: torch.Tensor, order: float, support_tol: float
) -> torch.Tensor:
    del support_tol
    work_dtype = torch.promote_types(mass.dtype, term.dtype)
    if work_dtype in (torch.float16, torch.bfloat16, torch.float32):
        work_dtype = torch.float64
    mass = mass.to(work_dtype)
    term = term.to(work_dtype)
    positive_tiny = torch.finfo(work_dtype).tiny
    mass_safe = mass.clamp_min(positive_tiny)
    if order == 0.0:
        return torch.log2(term.clamp_min(1.0))
    if order == 1.0:
        return torch.log2(mass_safe) - term / mass_safe
    if math.isinf(order):
        return torch.log2(mass_safe) - torch.log2(term.clamp_min(positive_tiny))
    return (
        torch.log2(term.clamp_min(positive_tiny)) - order * torch.log2(mass_safe)
    ) / (1.0 - order)


def _masked_log2_dimension(
    value: torch.Tensor, active: Optional[torch.Tensor] = None
) -> torch.Tensor:
    work_dtype = _moment_dtype(value)
    value = value.to(work_dtype)
    tiny = torch.finfo(work_dtype).tiny
    result = torch.log2(value.clamp_min(tiny))
    if active is not None and torch.is_tensor(active) and (active.shape == value.shape):
        result = torch.where(active, result, torch.zeros_like(result))
    return result


def _masked_exp2_entropy(
    value: torch.Tensor, active: Optional[torch.Tensor] = None
) -> torch.Tensor:
    result = torch.exp2(value)
    if active is not None and torch.is_tensor(active) and (active.shape == value.shape):
        result = torch.where(active, result, torch.zeros_like(result))
    return result


def _safe_denominator(value: torch.Tensor, eps: torch.Tensor) -> torch.Tensor:
    return value.clamp_min(eps)
