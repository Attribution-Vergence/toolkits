"""Shared verified kernel; provenance in migration_manifest.json."""

from dataclasses import dataclass
from enum import Enum
import math
from typing import Any, Dict, List, Mapping, MutableMapping, Optional, Sequence, Tuple
import torch
from .numerics import _parse_renyi_order


@dataclass(frozen=True)
class RenyiSpec:
    """Configured Rényi orders for local Attribution Vergence statistics."""

    orders: tuple[float, ...] = (2.0,)
    support_tol: float = 1e-12

    @classmethod
    def from_config(cls, config: Optional[Any]) -> "RenyiSpec":
        if isinstance(config, cls):
            return config
        if config is None:
            return cls()
        if isinstance(config, Mapping):
            data = dict(config)
            unknown = set(data) - {"orders", "support_tol"}
            if unknown:
                raise ValueError(
                    f"Unknown renyi config keys: {', '.join(sorted(unknown))}"
                )
            raw_orders = data.get("orders", (2.0,))
            support_tol = float(data.get("support_tol", 1e-12))
        else:
            raw_orders = config
            support_tol = 1e-12
        if isinstance(raw_orders, (str, int, float)):
            raw_orders = (raw_orders,)
        if not isinstance(raw_orders, Sequence) or not raw_orders:
            raise TypeError("renyi.orders must be a non-empty sequence.")
        if support_tol <= 0.0:
            raise ValueError("renyi.support_tol must be positive.")
        orders = []
        for raw_order in (2.0, *raw_orders):
            order = _parse_renyi_order(raw_order)
            if order not in orders:
                orders.append(order)
        return cls(orders=tuple(orders), support_tol=support_tol)

    @property
    def extended_orders(self) -> tuple[float, ...]:
        return tuple((order for order in self.orders if order != 2.0))

    @property
    def requires_field_state(self) -> bool:
        return bool(self.extended_orders)


@dataclass(frozen=True)
class RenyiMomentState:
    """Sufficient statistics for field and source-L2 Rényi distributions."""

    field_terms: Mapping[float, torch.Tensor]
    source_l2_terms: Mapping[float, torch.Tensor]


@dataclass(frozen=True)
class CanonicalSiteLayout:
    """Axis counts after canonicalization.

    Canonical field tensors use ``[B, *R, *Z, *Y]`` and post tensors use
    ``[B, *R, *Y]``. ``R`` is retained for the reduction stage, ``Z`` is the
    routing/source fiber, and ``Y`` is normalized inside each site statistic.
    """

    reduction_ndim: int
    source_ndim: int
    feature_ndim: int

    def __post_init__(self) -> None:
        if min(self.reduction_ndim, self.source_ndim, self.feature_ndim) < 0:
            raise ValueError("Canonical axis counts must be non-negative.")
        if self.source_ndim < 1:
            raise ValueError(
                "A routed local field must contain at least one source axis."
            )

    @property
    def metric_ndim(self) -> int:
        return 1 + self.reduction_ndim

    def validate(self, field_state: torch.Tensor, post_state: torch.Tensor) -> None:
        expected_field_ndim = (
            1 + self.reduction_ndim + self.source_ndim + self.feature_ndim
        )
        expected_post_ndim = 1 + self.reduction_ndim + self.feature_ndim
        if field_state.ndim != expected_field_ndim:
            raise ValueError(
                f"field_state rank {field_state.ndim} does not match canonical layout rank {expected_field_ndim}."
            )
        if post_state.ndim != expected_post_ndim:
            raise ValueError(
                f"post_state rank {post_state.ndim} does not match canonical layout rank {expected_post_ndim}."
            )
        field_prefix = field_state.shape[: self.metric_ndim]
        post_prefix = post_state.shape[: self.metric_ndim]
        if field_prefix != post_prefix:
            raise ValueError(
                f"field_state and post_state must share sample/reduction dimensions, got {tuple(field_prefix)} and {tuple(post_prefix)}."
            )
        if self.feature_ndim:
            if (
                field_state.shape[-self.feature_ndim :]
                != post_state.shape[-self.feature_ndim :]
            ):
                raise ValueError(
                    "field_state and post_state feature dimensions do not match."
                )

    def validate_precomputed(
        self, post_state: torch.Tensor, pre_shape: torch.Size
    ) -> None:
        """Validate statistics reconstructed without materializing an edge field."""
        expected_post_ndim = 1 + self.reduction_ndim + self.feature_ndim
        if post_state.ndim != expected_post_ndim:
            raise ValueError(
                f"post_state rank {post_state.ndim} does not match canonical layout rank {expected_post_ndim}."
            )
        expected_pre_shape = post_state.shape[: self.metric_ndim]
        if tuple(pre_shape) != tuple(expected_pre_shape):
            raise ValueError(
                f"Precomputed source statistics must match sample/reduction dimensions, got {tuple(pre_shape)} and {tuple(expected_pre_shape)}."
            )


@dataclass(frozen=True)
class SiteAxisSpec:
    """User-facing partition of post-state axes.

    ``feature_dims`` are the internal feature coordinates ``Y`` used by each
    site's norms. ``reduction_dims`` remain in the local metric and are reduced
    only by :mod:`interpret.reduction`. Dimensions are specified on the raw
    post-state tensor before canonicalization.
    """

    sample_dim: int = 0
    feature_dims: Tuple[int, ...] = (-1,)
    reduction_dims: Optional[Tuple[int, ...]] = None

    @classmethod
    def from_config(
        cls,
        config: Optional[Mapping[str, Any]],
        *,
        default_feature_dims: Tuple[int, ...] = (-1,),
    ) -> "SiteAxisSpec":
        data = dict(config or {})
        unknown = set(data) - {"sample_dim", "feature_dims", "reduction_dims"}
        if unknown:
            raise ValueError(f"Unknown axis_spec keys: {', '.join(sorted(unknown))}")

        def as_tuple(
            value: Any, default: Optional[Tuple[int, ...]]
        ) -> Optional[Tuple[int, ...]]:
            if value is None:
                return default
            if isinstance(value, int):
                return (value,)
            return tuple((int(dim) for dim in value))

        return cls(
            sample_dim=int(data.get("sample_dim", 0)),
            feature_dims=as_tuple(data.get("feature_dims"), default_feature_dims) or (),
            reduction_dims=as_tuple(data.get("reduction_dims"), None),
        )

    @staticmethod
    def _normalize_dim(dim: int, ndim: int) -> int:
        normalized = dim if dim >= 0 else ndim + dim
        if normalized < 0 or normalized >= ndim:
            raise IndexError(f"Axis {dim} is outside tensor rank {ndim}.")
        return normalized

    def resolve(self, post_ndim: int) -> Tuple[int, Tuple[int, ...], Tuple[int, ...]]:
        sample_dim = self._normalize_dim(self.sample_dim, post_ndim)
        feature_dims = tuple(
            (self._normalize_dim(dim, post_ndim) for dim in self.feature_dims)
        )
        if len(set(feature_dims)) != len(feature_dims):
            raise ValueError("axis_spec.feature_dims contains duplicate axes.")
        if sample_dim in feature_dims:
            raise ValueError("The sample axis cannot also be an internal feature axis.")
        remaining = tuple(
            (
                dim
                for dim in range(post_ndim)
                if dim != sample_dim and dim not in feature_dims
            )
        )
        if self.reduction_dims is None:
            reduction_dims = remaining
        else:
            reduction_dims = tuple(
                (self._normalize_dim(dim, post_ndim) for dim in self.reduction_dims)
            )
            if len(set(reduction_dims)) != len(reduction_dims):
                raise ValueError("axis_spec.reduction_dims contains duplicate axes.")
            if set(reduction_dims) != set(remaining):
                raise ValueError(
                    f"sample_dim, feature_dims, and reduction_dims must partition all post-state axes. Expected reduction axes {remaining}, got {reduction_dims}."
                )
        return (sample_dim, reduction_dims, feature_dims)

    def canonicalize_post(
        self, post_state: torch.Tensor
    ) -> Tuple[torch.Tensor, CanonicalSiteLayout]:
        sample_dim, reduction_dims, feature_dims = self.resolve(post_state.ndim)
        permutation = (sample_dim,) + reduction_dims + feature_dims
        canonical = (
            post_state.permute(permutation).contiguous()
            if permutation != tuple(range(post_state.ndim))
            else post_state
        )
        return (
            canonical,
            CanonicalSiteLayout(
                reduction_ndim=len(reduction_dims),
                source_ndim=1,
                feature_ndim=len(feature_dims),
            ),
        )

    def canonicalize_field(
        self, field_state: torch.Tensor, *, post_ndim: int, source_dims: Tuple[int, ...]
    ) -> Tuple[torch.Tensor, CanonicalSiteLayout]:
        sample_dim, reduction_dims, feature_dims = self.resolve(post_ndim)
        normalized_source_dims = tuple(
            (self._normalize_dim(dim, field_state.ndim) for dim in source_dims)
        )
        if len(set(normalized_source_dims)) != len(normalized_source_dims):
            raise ValueError("source_dims contains duplicate axes.")
        if any((dim < post_ndim for dim in normalized_source_dims)):
            raise ValueError(
                "Routing backends must append source axes after the raw post-state axes."
            )
        permutation = (
            (sample_dim,) + reduction_dims + normalized_source_dims + feature_dims
        )
        if set(permutation) != set(range(field_state.ndim)):
            raise ValueError(
                f"Post axes plus source_dims must partition the local field axes, got permutation {permutation} for rank {field_state.ndim}."
            )
        canonical = (
            field_state.permute(permutation).contiguous()
            if permutation != tuple(range(field_state.ndim))
            else field_state
        )
        return (
            canonical,
            CanonicalSiteLayout(
                reduction_ndim=len(reduction_dims),
                source_ndim=len(normalized_source_dims),
                feature_ndim=len(feature_dims),
            ),
        )


@dataclass(frozen=True)
class LocalFieldIncrement:
    """One path-transition contribution before source-measure normalization.

    ``field`` is the accumulated attribution numerator. It becomes the density
    ``S`` only after finalization divides it by ``source_measure.values``.
    Dynamic routing contributes ``weighted_a`` at every transition; fixed
    routing backends provide one path-independent ``source_measure``.
    """

    field: torch.Tensor
    post: torch.Tensor
    layout: CanonicalSiteLayout
    components: Optional[Mapping[str, torch.Tensor]] = None
    component_posts: Optional[Mapping[str, torch.Tensor]] = None
    transport_post: Optional[torch.Tensor] = None
    weighted_a: Optional[torch.Tensor] = None
    source_support: Optional[torch.Tensor] = None
    source_measure: Optional["SourceMeasure"] = None


@dataclass(frozen=True)
class SourceMeasure:
    """Non-negative measure on the canonical source fiber.

    All tensors use ``[sample, *reduction, *source]``. ``weighted_a`` is the
    unnormalized absolute routing intensity named ``WeightedA`` in the
    algorithm. ``values`` is the normalized measure ``mu`` whose source-fiber
    mass equals the number of structurally valid source coordinates.
    """

    values: torch.Tensor
    support: torch.Tensor
    weighted_a: torch.Tensor

    def __post_init__(self) -> None:
        if (
            self.values.shape != self.support.shape
            or self.values.shape != self.weighted_a.shape
        ):
            raise ValueError(
                "SourceMeasure values, support, and weighted_a must have identical shapes."
            )
        if self.support.dtype != torch.bool:
            raise TypeError("SourceMeasure.support must be boolean.")
        if torch.any(self.values < 0) or torch.any(self.weighted_a < 0):
            raise ValueError(
                "SourceMeasure values and weighted_a must be non-negative."
            )

    def detach(self) -> "SourceMeasure":
        return SourceMeasure(
            values=self.values.detach(),
            support=self.support.detach(),
            weighted_a=self.weighted_a.detach(),
        )


class PreAggregationField(str, Enum):
    """Representation of the source field before aggregation.

    ``ORIGINAL`` stores the density with respect to the explicit routing
    measure. ``ROUTING_WEIGHTED`` stores the attribution numerator directly,
    matching the historical implementation where routing was absorbed into
    the field and source aggregation used counting measure.
    """

    ORIGINAL = "original"
    ROUTING_WEIGHTED = "routing_weighted"

    @classmethod
    def from_config(cls, value: Any = None) -> "PreAggregationField":
        if isinstance(value, cls):
            return value
        normalized = (
            cls.ROUTING_WEIGHTED.value if value is None else str(value).strip().lower()
        )
        try:
            return cls(normalized)
        except ValueError as exc:
            available = ", ".join((option.value for option in cls))
            raise ValueError(
                f"pre_aggregation_field must be one of: {available}; got {value!r}."
            ) from exc


@dataclass(frozen=True)
class FinalVergenceState:
    """Final maintained states used to publish Attribution Vergence metrics."""

    field_state: Optional[torch.Tensor]
    post_state: torch.Tensor
    pre_l1: torch.Tensor
    pre_l2: torch.Tensor
    pre_l2_sq: torch.Tensor
    layout: Optional[CanonicalSiteLayout] = None
    renyi_spec: RenyiSpec = RenyiSpec()
    renyi_moments: Optional[RenyiMomentState] = None
    source_measure: Optional[SourceMeasure] = None
    pre_aggregation_field: PreAggregationField = PreAggregationField.ROUTING_WEIGHTED
