"""Single-owner local-to-sample reduction kernel; frozen-v5 formulas."""

from __future__ import annotations
from dataclasses import dataclass
from enum import Enum
import re
from typing import Any, Dict, Mapping, Optional, Sequence
import torch

REDUCTION_CONTEXT_KEY = "_reduction_context"
TRANSITION_DIAGNOSTICS_KEY = "_transition_diagnostics"
TOKEN_GROUP_PREFIX = "token_group."

class ReductionMode(str, Enum):
    POST_L1 = "post_l1"
    POST_SIGNED_ABS = "post_signed_abs"
    UNIFORM = "uniform"


@dataclass(frozen=True)
class TokenGroupSelector:
    """Token indices or a Python-style range used to define one token subset."""

    indices: Optional[tuple[int, ...]] = None
    start: Optional[int] = None
    stop: Optional[int] = None
    step: int = 1

    @classmethod
    def from_config(cls, config: Any, *, group_name: str) -> "TokenGroupSelector":
        if isinstance(config, int):
            return cls(indices=(int(config),))
        if isinstance(config, Sequence) and not isinstance(config, (str, bytes)):
            return cls(indices=tuple(int(index) for index in config))
        if not isinstance(config, Mapping):
            raise TypeError(
                f"Token group {group_name!r} must be an index, an index list, "
                "or a {start, stop, step} range."
            )

        data = dict(config)
        unknown = set(data) - {"indices", "start", "stop", "step"}
        if unknown:
            raise ValueError(
                f"Unknown fields for token group {group_name!r}: {', '.join(sorted(unknown))}"
            )
        if "indices" in data:
            if set(data) - {"indices"}:
                raise ValueError(
                    f"Token group {group_name!r} cannot combine indices with a range."
                )
            indices = data["indices"]
            if isinstance(indices, int):
                indices = (indices,)
            if not isinstance(indices, Sequence) or isinstance(indices, (str, bytes)):
                raise TypeError(f"Token group {group_name!r}.indices must be an integer list.")
            return cls(indices=tuple(int(index) for index in indices))

        step = int(data.get("step", 1))
        if step == 0:
            raise ValueError(f"Token group {group_name!r}.step cannot be zero.")
        return cls(
            start=None if data.get("start") is None else int(data["start"]),
            stop=None if data.get("stop") is None else int(data["stop"]),
            step=step,
        )

    def resolve(self, token_count: int, *, group_name: str) -> tuple[int, ...]:
        if self.indices is not None:
            resolved = []
            for raw_index in self.indices:
                index = raw_index + token_count if raw_index < 0 else raw_index
                if index < 0 or index >= token_count:
                    raise ValueError(
                        f"Token index {raw_index} in group {group_name!r} is out of range "
                        f"for {token_count} tokens."
                    )
                resolved.append(index)
        else:
            start, stop, step = slice(self.start, self.stop, self.step).indices(token_count)
            resolved = list(range(start, stop, step))
        if not resolved:
            raise ValueError(f"Token group {group_name!r} selects no tokens.")
        if len(set(resolved)) != len(resolved):
            raise ValueError(f"Token group {group_name!r} contains duplicate token indices.")
        return tuple(resolved)


@dataclass(frozen=True)
class TokenPartitionSpec:
    """Partition one local metric axis into named token subsets."""

    token_dim: int
    groups: tuple[tuple[str, TokenGroupSelector], ...]
    strategy: str
    remainder: Optional[str] = None

    @staticmethod
    def _validate_group_name(name: Any) -> str:
        normalized = str(name).strip()
        if not normalized:
            raise ValueError("Token group names cannot be empty.")
        if "." in normalized:
            raise ValueError("Token group names cannot contain '.'.")
        if normalized == "all":
            raise ValueError("Token group name 'all' is reserved for the unpartitioned result.")
        return normalized

    @classmethod
    def from_config(cls, config: Mapping[str, Any]) -> "TokenPartitionSpec":
        data = dict(config)
        unknown = set(data) - {
            "token_dim",
            "strategy",
            "special_tokens",
            "groups",
            "remainder",
        }
        if unknown:
            raise ValueError(
                f"Unknown token_partition config keys: {', '.join(sorted(unknown))}"
            )

        strategy = str(data.get("strategy", "special_tokens")).lower()
        if strategy not in {"special_tokens", "explicit"}:
            raise ValueError(
                "reduction.token_partition.strategy must be 'special_tokens' or 'explicit'."
            )
        source_key = "special_tokens" if strategy == "special_tokens" else "groups"
        raw_groups = data.get(source_key)
        if not isinstance(raw_groups, Mapping) or not raw_groups:
            raise ValueError(
                f"reduction.token_partition.{source_key} must be a non-empty mapping."
            )
        disallowed_key = "groups" if strategy == "special_tokens" else "special_tokens"
        if data.get(disallowed_key) is not None:
            raise ValueError(
                f"reduction.token_partition.{disallowed_key} is not valid for strategy={strategy!r}."
            )

        groups = []
        used_names = set()
        for raw_name, selector_config in raw_groups.items():
            name = cls._validate_group_name(raw_name)
            if name in used_names:
                raise ValueError(f"Duplicate token group name: {name!r}.")
            used_names.add(name)
            groups.append((
                name,
                TokenGroupSelector.from_config(selector_config, group_name=name),
            ))

        raw_remainder = data.get("remainder")
        remainder = None if raw_remainder is None else cls._validate_group_name(raw_remainder)
        if remainder in used_names:
            raise ValueError(f"Token remainder name {remainder!r} duplicates an explicit group.")
        return cls(
            token_dim=int(data.get("token_dim", -1)),
            groups=tuple(groups),
            strategy=strategy,
            remainder=remainder,
        )

    def masks(self, context: "ReductionContext") -> Dict[str, torch.Tensor]:
        metric_ndim = context.active.ndim
        if metric_ndim == 0:
            raise ValueError("Token partitioning requires at least one local metric axis.")
        token_dim = self.token_dim % metric_ndim
        if context.sample_dim is not None and token_dim == context.sample_dim:
            raise ValueError(
                "reduction.token_partition.token_dim points to the dataset sample axis."
            )
        if token_dim not in context.local_dims:
            raise ValueError(
                "reduction.token_partition.token_dim must identify a local reduction axis."
            )

        token_count = context.active.shape[token_dim]
        assigned = torch.zeros(token_count, dtype=torch.bool, device=context.active.device)
        masks: Dict[str, torch.Tensor] = {}
        mask_shape = [1] * metric_ndim
        mask_shape[token_dim] = token_count
        for name, selector in self.groups:
            indices = selector.resolve(token_count, group_name=name)
            index_tensor = torch.tensor(indices, dtype=torch.long, device=context.active.device)
            if torch.any(assigned[index_tensor]):
                overlap = index_tensor[assigned[index_tensor]].tolist()
                raise ValueError(
                    f"Token group {name!r} overlaps previously defined groups at indices {overlap}."
                )
            token_mask = torch.zeros_like(assigned)
            token_mask[index_tensor] = True
            assigned |= token_mask
            masks[name] = token_mask.reshape(mask_shape).expand_as(context.active)

        if self.remainder is not None:
            token_mask = ~assigned
            if not torch.any(token_mask):
                raise ValueError(
                    f"Token remainder group {self.remainder!r} selects no tokens."
                )
            masks[self.remainder] = token_mask.reshape(mask_shape).expand_as(context.active)
        return masks


@dataclass(frozen=True)
class ReductionSpec:
    """Configuration for feature/local to sample-module reduction."""

    mode: ReductionMode = ReductionMode.POST_L1
    sample_reduction: str = "mean"
    zero_mass: str = "zero"
    strict: bool = True
    token_partition: Optional[TokenPartitionSpec] = None

    @classmethod
    def from_config(cls, config: Optional[Mapping[str, Any]]) -> "ReductionSpec":
        data = dict(config or {})
        unknown = set(data) - {
            "mode",
            "sample_reduction",
            "zero_mass",
            "strict",
            "token_partition",
        }
        if unknown:
            raise ValueError(f"Unknown reduction config keys: {', '.join(sorted(unknown))}")

        try:
            mode = ReductionMode(str(data.get("mode", ReductionMode.POST_L1.value)).lower())
        except ValueError as exc:
            available = ", ".join(mode.value for mode in ReductionMode)
            raise ValueError(f"Unknown reduction mode. Available: {available}") from exc

        sample_reduction = str(data.get("sample_reduction", "mean")).lower()
        zero_mass = str(data.get("zero_mass", "zero")).lower()
        if sample_reduction != "mean":
            raise ValueError("Only reduction.sample_reduction=mean is supported.")
        if zero_mass not in {"zero", "error"}:
            raise ValueError("reduction.zero_mass must be 'zero' or 'error'.")
        raw_token_partition = data.get("token_partition")
        if raw_token_partition is not None and not isinstance(raw_token_partition, Mapping):
            raise TypeError("reduction.token_partition must be a mapping.")
        return cls(
            mode=mode,
            sample_reduction=sample_reduction,
            zero_mass=zero_mass,
            strict=bool(data.get("strict", True)),
            token_partition=(
                None
                if raw_token_partition is None
                else TokenPartitionSpec.from_config(raw_token_partition)
            ),
        )


class ReductionContext:
    """Weight fields and axes needed to reduce local module metrics.

    ``signed_sum`` is sum_d A[S] and ``l1_weight`` is sum_d abs(A[S]).
    The metric dimensions are the prefix of ``post_state`` before feature
    dimensions. ``sample_dim=None`` means every metric dimension is local.
    """

    __slots__ = (
        "signed_sum",
        "l1_weight",
        "active",
        "sample_dim",
        "local_dims",
        "feature_dims",
        "post_state_shape",
        "legacy_reduce_batch_dim",
    )

    def __init__(
        self,
        *,
        signed_sum: torch.Tensor,
        l1_weight: torch.Tensor,
        active: torch.Tensor,
        sample_dim: Optional[int],
        local_dims: tuple[int, ...],
        feature_dims: tuple[int, ...],
        post_state_shape: tuple[int, ...],
        legacy_reduce_batch_dim: bool = False,
    ) -> None:
        self.signed_sum = signed_sum
        self.l1_weight = l1_weight
        self.active = active
        self.sample_dim = sample_dim
        self.local_dims = local_dims
        self.feature_dims = feature_dims
        self.post_state_shape = post_state_shape
        self.legacy_reduce_batch_dim = legacy_reduce_batch_dim

    @classmethod
    def from_post_state(
        cls,
        post_state: torch.Tensor,
        active: torch.Tensor,
        *,
        sample_dim: Optional[int] = 0,
        reduce_batch_dim: bool = False,
    ) -> "ReductionContext":
        if not torch.is_tensor(post_state):
            raise TypeError("post_state must be a torch.Tensor.")
        if not torch.is_tensor(active) or active.dtype != torch.bool:
            raise TypeError("active must be a boolean torch.Tensor.")
        metric_shape = tuple(active.shape)
        if post_state.ndim < active.ndim or tuple(post_state.shape[: active.ndim]) != metric_shape:
            raise ValueError(
                "post_state must start with the local metric shape: "
                f"post_state={tuple(post_state.shape)}, metric={metric_shape}."
            )

        feature_dims = tuple(range(active.ndim, post_state.ndim))
        if feature_dims:
            signed_sum = post_state.sum(dim=feature_dims)
            l1_weight = post_state.abs().sum(dim=feature_dims)
        else:
            signed_sum = post_state
            l1_weight = post_state.abs()

        if reduce_batch_dim:
            normalized_sample_dim = None
        elif active.ndim == 0:
            normalized_sample_dim = None
        else:
            normalized_sample_dim = int(sample_dim) if sample_dim is not None else None
            if normalized_sample_dim is not None:
                normalized_sample_dim %= active.ndim

        local_dims = tuple(
            dim for dim in range(active.ndim)
            if normalized_sample_dim is None or dim != normalized_sample_dim
        )
        return cls(
            signed_sum=signed_sum.detach(),
            l1_weight=l1_weight.detach(),
            active=active.detach(),
            sample_dim=normalized_sample_dim,
            local_dims=local_dims,
            feature_dims=feature_dims,
            post_state_shape=tuple(post_state.shape),
            legacy_reduce_batch_dim=bool(reduce_batch_dim),
        )

    @classmethod
    def from_weights(
        cls,
        signed_sum: torch.Tensor,
        l1_weight: torch.Tensor,
        active: torch.Tensor,
        *,
        sample_dim: Optional[int] = 0,
        reduce_batch_dim: bool = False,
        post_state_shape: tuple[int, ...] = (),
    ) -> "ReductionContext":
        """Build a context when an operator uses a non-prefix batch layout."""

        if not all(torch.is_tensor(value) for value in (signed_sum, l1_weight, active)):
            raise TypeError("signed_sum, l1_weight, and active must be tensors.")
        if signed_sum.shape != l1_weight.shape or signed_sum.shape != active.shape:
            raise ValueError(
                "Reduction weights and active mask must have the same shape: "
                f"signed={tuple(signed_sum.shape)}, l1={tuple(l1_weight.shape)}, "
                f"active={tuple(active.shape)}."
            )
        if active.dtype != torch.bool:
            raise TypeError("active must be a boolean torch.Tensor.")
        if reduce_batch_dim or active.ndim == 0:
            normalized_sample_dim = None
        else:
            normalized_sample_dim = int(sample_dim) if sample_dim is not None else None
            if normalized_sample_dim is not None:
                normalized_sample_dim %= active.ndim
        local_dims = tuple(
            dim for dim in range(active.ndim)
            if normalized_sample_dim is None or dim != normalized_sample_dim
        )
        return cls(
            signed_sum=signed_sum.detach(),
            l1_weight=l1_weight.detach(),
            active=active.detach(),
            sample_dim=normalized_sample_dim,
            local_dims=local_dims,
            feature_dims=(),
            post_state_shape=post_state_shape,
            legacy_reduce_batch_dim=bool(reduce_batch_dim),
        )

    def weights(self, mode: ReductionMode) -> torch.Tensor:
        if mode == ReductionMode.POST_L1:
            weights = self.l1_weight
        elif mode == ReductionMode.POST_SIGNED_ABS:
            weights = self.signed_sum.abs()
        elif mode == ReductionMode.UNIFORM:
            weights = torch.ones_like(self.l1_weight)
        else:  # pragma: no cover - guarded by ReductionMode
            raise ValueError(f"Unsupported reduction mode: {mode}")
        return torch.where(self.active.to(device=weights.device), weights, torch.zeros_like(weights))


@dataclass(frozen=True)
class SampleBatchModuleReduction:
    """Feature/local metrics reduced to one value per dataset sample and module."""

    values: Dict[str, torch.Tensor]
    diagnostics: Dict[str, torch.Tensor]


_DIRECT_REDUCTION_KEYS = (
    "H2_S",
    "H2_A",
    "H2_pA",
    "V_A",
    "V_A_geo",
    "V_A_alg",
    "V_A_decomposition_error",
)


_RENYI_ENTROPY_KEY = re.compile(r"^H(?P<order>(?:\d+(?:p\d+)?)|inf)_(?P<space>S|A|pA)$")


_RENYI_VERGENCE_KEY = re.compile(r"^V(?P<order>(?:\d+(?:p\d+)?)|inf)_A$")


def is_renyi_report_key(key: str) -> bool:
    """Return whether a scalar key belongs to the configurable Rényi family."""

    return bool(
        _RENYI_ENTROPY_KEY.fullmatch(key)
        or re.fullmatch(r"D(?:(?:\d+(?:p\d+)?)|inf)_(?:S|A|pA)", key)
        or _RENYI_VERGENCE_KEY.fullmatch(key)
    )


def _direct_reduction_keys(metrics: Mapping[str, Any]) -> tuple[str, ...]:
    keys = list(_DIRECT_REDUCTION_KEYS)
    for key in metrics:
        match = _RENYI_ENTROPY_KEY.fullmatch(key)
        if match is not None and match.group("order") != "2":
            keys.append(key)
    return tuple(keys)


def _numeric_eps(tensor: torch.Tensor) -> float:
    if torch.is_floating_point(tensor):
        return torch.finfo(tensor.dtype).tiny
    return 1e-30


def _exp2_scalar(value: float) -> float:
    return float(torch.exp2(torch.tensor(value, dtype=torch.float64)).item())


def _sum_dims(tensor: torch.Tensor, dims: tuple[int, ...]) -> torch.Tensor:
    return tensor.sum(dim=dims) if dims else tensor


def _mean_to_scalar(value: torch.Tensor, reduction: str) -> torch.Tensor:
    if reduction != "mean":
        raise ValueError(f"Unsupported sample reduction: {reduction}")
    return value.mean() if value.ndim > 0 else value


def _weighted_sample_scalar(
    value: torch.Tensor,
    weights: torch.Tensor,
    context: ReductionContext,
    spec: ReductionSpec,
) -> torch.Tensor:
    if value.shape != weights.shape:
        raise ValueError(
            f"Metric shape {tuple(value.shape)} does not match reduction weight shape {tuple(weights.shape)}."
        )
    dtype = value.dtype if torch.is_floating_point(value) else torch.float32
    value = value.to(device=weights.device, dtype=dtype)
    weights = weights.to(dtype=dtype)
    numerator = _sum_dims(value * weights, context.local_dims)
    denominator = _sum_dims(weights, context.local_dims)
    eps = _numeric_eps(weights)
    zero_mass = denominator <= eps
    if spec.zero_mass == "error" and torch.any(zero_mass):
        raise ValueError("Reduction encountered a sample/module with zero attribution mass.")
    safe_denominator = denominator.clamp_min(eps)
    reduced = numerator / safe_denominator
    reduced = torch.where(zero_mass, torch.zeros_like(reduced), reduced)
    return _mean_to_scalar(reduced, spec.sample_reduction)


def _weighted_sample_values(
    value: torch.Tensor,
    weights: torch.Tensor,
    context: ReductionContext,
    spec: ReductionSpec,
) -> torch.Tensor:
    if value.shape != weights.shape:
        raise ValueError(
            f"Metric shape {tuple(value.shape)} does not match reduction weight shape {tuple(weights.shape)}."
        )
    dtype = value.dtype if torch.is_floating_point(value) else torch.float32
    value = value.to(device=weights.device, dtype=dtype)
    weights = weights.to(dtype=dtype)
    numerator = _sum_dims(value * weights, context.local_dims)
    denominator = _sum_dims(weights, context.local_dims)
    eps = _numeric_eps(weights)
    zero_mass = denominator <= eps
    if spec.zero_mass == "error" and torch.any(zero_mass):
        raise ValueError("Reduction encountered a sample/module with zero attribution mass.")
    reduced = numerator / denominator.clamp_min(eps)
    reduced = torch.where(zero_mass, torch.zeros_like(reduced), reduced)
    return reduced.reshape(1) if context.sample_dim is None else reduced


def _mass_sample_scalar(
    weights: torch.Tensor,
    context: ReductionContext,
    sample_reduction: str,
) -> torch.Tensor:
    mass = _sum_dims(weights, context.local_dims)
    return _mean_to_scalar(mass, sample_reduction)


def _mass_sample_values(weights: torch.Tensor, context: ReductionContext) -> torch.Tensor:
    mass = _sum_dims(weights, context.local_dims)
    return mass.reshape(1) if context.sample_dim is None else mass


def _effective_n_sample_scalar(
    weights: torch.Tensor,
    context: ReductionContext,
    sample_reduction: str,
) -> torch.Tensor:
    mass = _sum_dims(weights, context.local_dims)
    squared_mass = _sum_dims(weights.square(), context.local_dims)
    eps = _numeric_eps(weights)
    effective_n = torch.where(
        squared_mass > eps,
        mass.square() / squared_mass.clamp_min(eps),
        torch.zeros_like(mass),
    )
    return _mean_to_scalar(effective_n, sample_reduction)


def _effective_n_sample_values(weights: torch.Tensor, context: ReductionContext) -> torch.Tensor:
    mass = _sum_dims(weights, context.local_dims)
    squared_mass = _sum_dims(weights.square(), context.local_dims)
    eps = _numeric_eps(weights)
    value = torch.where(
        squared_mass > eps,
        mass.square() / squared_mass.clamp_min(eps),
        torch.zeros_like(mass),
    )
    return value.reshape(1) if context.sample_dim is None else value


def _reduce_feature_metrics_subset(
    metrics: Mapping[str, Any],
    spec: ReductionSpec,
    context: ReductionContext,
    *,
    subset_mask: Optional[torch.Tensor],
    include_transition_diagnostics: bool,
) -> SampleBatchModuleReduction:
    weights = context.weights(spec.mode)
    if subset_mask is not None:
        if subset_mask.shape != weights.shape or subset_mask.dtype != torch.bool:
            raise ValueError("Token subset mask must be boolean and match the local metric shape.")
        subset_mask = subset_mask.to(device=weights.device)
        weights = torch.where(subset_mask, weights, torch.zeros_like(weights))
    values: Dict[str, torch.Tensor] = {}
    for key in _direct_reduction_keys(metrics):
        value = metrics.get(key)
        if not torch.is_tensor(value):
            continue
        if value.shape != weights.shape:
            if spec.strict:
                raise ValueError(
                    f"Metric {key!r} shape {tuple(value.shape)} does not match "
                    f"reduction weight shape {tuple(weights.shape)}."
                )
            continue
        values[key] = _weighted_sample_values(value, weights, context, spec)

    if "H2_S" in values:
        values["D_S"] = torch.exp2(values["H2_S"])
    if "H2_A" in values:
        values["D_A"] = torch.exp2(values["H2_A"])
    if "H2_pA" in values:
        values["D_pA"] = torch.exp2(values["H2_pA"])
    if all(key in values for key in ("V_A", "V_A_geo", "V_A_alg")):
        values["V_A_decomposition_error"] = values["V_A"] - values["V_A_geo"] - values["V_A_alg"]
    if all(key in values for key in ("V_A", "H2_S", "H2_A")):
        values["V_A_identity_error"] = values["V_A"] - (
            values["H2_S"] - values["H2_A"]
        )
    renyi_orders = {
        match.group("order")
        for key in values
        if (match := _RENYI_ENTROPY_KEY.fullmatch(key)) is not None
        and match.group("order") != "2"
    }
    for order in renyi_orders:
        for space in ("S", "A", "pA"):
            entropy_key = f"H{order}_{space}"
            if entropy_key in values:
                values[f"D{order}_{space}"] = torch.exp2(values[entropy_key])
        h_s = values.get(f"H{order}_S")
        h_a = values.get(f"H{order}_A")
        if h_s is not None and h_a is not None:
            values[f"V{order}_A"] = h_s - h_a

    signed_local = context.signed_sum.to(dtype=weights.dtype)
    if subset_mask is not None:
        signed_local = torch.where(subset_mask, signed_local, torch.zeros_like(signed_local))
    signed_value = _sum_dims(signed_local, context.local_dims)
    values["S"] = signed_value.reshape(1) if context.sample_dim is None else signed_value

    l1_weights = context.weights(ReductionMode.POST_L1)
    signed_weights = context.weights(ReductionMode.POST_SIGNED_ABS)
    if subset_mask is not None:
        l1_weights = torch.where(subset_mask, l1_weights, torch.zeros_like(l1_weights))
        signed_weights = torch.where(subset_mask, signed_weights, torch.zeros_like(signed_weights))
    selected_mass = _mass_sample_values(weights, context)
    l1_mass = _mass_sample_values(l1_weights, context)
    signed_mass = _mass_sample_values(signed_weights, context)
    cancellation_ratio = torch.where(
        l1_mass > _numeric_eps(l1_mass),
        signed_mass / l1_mass.clamp_min(_numeric_eps(l1_mass)),
        torch.zeros_like(l1_mass),
    )
    zero_mass = (_sum_dims(weights, context.local_dims) <= _numeric_eps(weights)).to(torch.float32)
    l1_effective_n = _effective_n_sample_values(l1_weights, context)
    diagnostics: Dict[str, torch.Tensor] = {
        "reduction_weight_sum": selected_mass,
        "reduction_effective_n": _effective_n_sample_values(weights, context),
        "reduction_l1_mass": l1_mass,
        "reduction_signed_mass": signed_mass,
        "reduction_cancellation_ratio": cancellation_ratio,
        "reduction_zero_mass": zero_mass,
        "attribution_weight_L1_sum": l1_mass,
        "attribution_weight_effective_n": l1_effective_n,
    }

    # Numerical audit quantities are additive over local module positions. They
    # remain sample-resolved here, before the Sample x Module -> Global x Module
    # reduction, so experiment code can persist bootstrap-ready observations.
    audit_tensors = {
        "audit_pre_l1_mass": metrics.get("pre_l1"),
        "audit_pre_l2_energy": metrics.get("pre_l2_sq"),
        "audit_post_l1_mass": context.l1_weight,
        "audit_post_l2_energy": metrics.get("post_l2_sq"),
    }
    for key, value in audit_tensors.items():
        if not torch.is_tensor(value):
            continue
        if value.shape != weights.shape:
            if spec.strict:
                raise ValueError(
                    f"Audit tensor {key!r} shape {tuple(value.shape)} does not match "
                    f"reduction weight shape {tuple(weights.shape)}."
                )
            continue
        audit_value = value.to(device=weights.device, dtype=weights.dtype)
        if subset_mask is not None:
            audit_value = torch.where(
                subset_mask,
                audit_value,
                torch.zeros_like(audit_value),
            )
        reduced_audit = _sum_dims(audit_value, context.local_dims)
        diagnostics[key] = (
            reduced_audit.reshape(1)
            if context.sample_dim is None
            else reduced_audit
        )

    active_local = context.active
    if subset_mask is not None:
        active_local = active_local & subset_mask
        selected_local = subset_mask
    else:
        selected_local = torch.ones_like(active_local, dtype=torch.bool)
    active_count = _sum_dims(active_local.to(torch.float32), context.local_dims)
    selected_count = _sum_dims(selected_local.to(torch.float32), context.local_dims)
    diagnostics["audit_active_local_count"] = (
        active_count.reshape(1) if context.sample_dim is None else active_count
    )
    degenerate_count = selected_count - active_count
    diagnostics["audit_degenerate_local_count"] = (
        degenerate_count.reshape(1)
        if context.sample_dim is None
        else degenerate_count
    )

    transition_diagnostics = (
        metrics.get(TRANSITION_DIAGNOSTICS_KEY)
        if include_transition_diagnostics
        else None
    )
    if transition_diagnostics is not None:
        if not isinstance(transition_diagnostics, Mapping):
            raise TypeError("_transition_diagnostics must be a mapping.")
        sample_count = 1 if context.sample_dim is None else weights.shape[context.sample_dim]
        for key, value in transition_diagnostics.items():
            if not torch.is_tensor(value):
                raise TypeError(f"Transition diagnostic {key!r} must be a tensor.")
            value = value.detach().to(dtype=torch.float64)
            if value.ndim == 0:
                reduced = value.expand(sample_count)
            elif value.shape[0] != sample_count:
                if spec.strict:
                    raise ValueError(
                        f"Transition diagnostic {key!r} does not preserve sample dimension: "
                        f"{tuple(value.shape)} vs B={sample_count}."
                    )
                continue
            elif value.ndim == 1:
                reduced = value
            else:
                dims = tuple(range(1, value.ndim))
                if key.endswith("_component_l1"):
                    reduced = value.sum(dim=dims)
                elif key == "transition_closure_max_abs":
                    reduced = value.amax(dim=dims)
                else:
                    reduced = value.mean(dim=dims)
            diagnostics[key] = reduced
    return SampleBatchModuleReduction(values=values, diagnostics=diagnostics)


def reduce_feature_metrics_to_samples(
    metrics: Mapping[str, Any],
    spec: ReductionSpec,
) -> SampleBatchModuleReduction:
    """Reduce feature/local metrics to ``Sample x Module`` tensors.

    The unprefixed outputs always describe all local positions. When
    ``spec.token_partition`` is configured, each named token subset emits the
    same value and reduction-diagnostic collection under
    ``token_group.<group_name>.*``.
    """

    context = metrics.get(REDUCTION_CONTEXT_KEY)
    if not isinstance(context, ReductionContext):
        raise ValueError(
            "Geometry metrics do not contain a ReductionContext. "
            "All routing backends must publish post_state through finalize_local_metrics()."
        )
    reduced = _reduce_feature_metrics_subset(
        metrics,
        spec,
        context,
        subset_mask=None,
        include_transition_diagnostics=True,
    )
    if spec.token_partition is None:
        return reduced

    values = dict(reduced.values)
    diagnostics = dict(reduced.diagnostics)
    for group_name, subset_mask in spec.token_partition.masks(context).items():
        group = _reduce_feature_metrics_subset(
            metrics,
            spec,
            context,
            subset_mask=subset_mask,
            include_transition_diagnostics=False,
        )
        prefix = f"{TOKEN_GROUP_PREFIX}{group_name}."
        values.update({f"{prefix}{key}": value for key, value in group.values.items()})
        diagnostics.update({
            f"{prefix}{key}": value
            for key, value in group.diagnostics.items()
        })
    return SampleBatchModuleReduction(values=values, diagnostics=diagnostics)

