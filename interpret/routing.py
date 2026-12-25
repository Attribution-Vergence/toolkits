"""Routing measure descriptors and fixed-routing builders for attribution geometry."""

from dataclasses import dataclass
from abc import ABC, abstractmethod
from enum import Enum
from typing import Any, Dict, Literal, Mapping, Optional, Tuple, Union

import torch
import torch.nn as nn

from .core.contracts import SiteAxisSpec


RoutingKind = Literal["fixed", "dynamic"]


class DynamicRoutingMode(str, Enum):
    """Discrete attribution rule for a routing state that changes on the path."""

    FULL_TRANSITION = "full_transition"
    MODULE_INPUT_ONLY = "module_input_only"


@dataclass(frozen=True)
class DynamicRoutingSpec:
    """Validated configuration for dynamic routing attribution."""

    mode: DynamicRoutingMode = DynamicRoutingMode.FULL_TRANSITION
    track_components: bool = False
    validate_closure: bool = False
    closure_atol: float = 1e-5
    closure_rtol: float = 1e-4
    source_chunk_size: int = 1

    @classmethod
    def from_config(cls, config: Optional[Mapping[str, Any]]) -> "DynamicRoutingSpec":
        data = dict(config or {})
        unknown = set(data) - {
            "mode",
            "track_components",
            "validate_closure",
            "closure_atol",
            "closure_rtol",
            "source_chunk_size",
        }
        if unknown:
            raise ValueError(f"Unknown dynamic_routing keys: {', '.join(sorted(unknown))}")
        try:
            mode = DynamicRoutingMode(str(data.get("mode", DynamicRoutingMode.FULL_TRANSITION.value)).lower())
        except ValueError as exc:
            available = ", ".join(mode.value for mode in DynamicRoutingMode)
            raise ValueError(f"Unknown dynamic routing mode. Available: {available}") from exc
        closure_atol = float(data.get("closure_atol", 1e-5))
        closure_rtol = float(data.get("closure_rtol", 1e-4))
        if closure_atol < 0 or closure_rtol < 0:
            raise ValueError("dynamic_routing closure tolerances must be non-negative.")
        source_chunk_size = int(data.get("source_chunk_size", 1))
        if source_chunk_size < 1:
            raise ValueError("dynamic_routing.source_chunk_size must be at least 1.")
        return cls(
            mode=mode,
            track_components=bool(data.get("track_components", False)),
            validate_closure=bool(data.get("validate_closure", False)),
            closure_atol=closure_atol,
            closure_rtol=closure_rtol,
            source_chunk_size=source_chunk_size,
        )


@dataclass(frozen=True)
class RoutingSpec:
    kind: RoutingKind
    routing_type: str
    source: str = "layer"


@dataclass(frozen=True)
class RoutingState:
    """Module-independent routing coefficient state at one path point."""

    kind: RoutingKind
    value: Any
    layout: Optional[str] = None
    source: str = "layer"


@dataclass(frozen=True)
class RoutingTransition:
    """Adjacent routing states and their dynamic coefficient difference."""

    previous: RoutingState
    current: RoutingState
    delta: Any = None


def build_routing_transition(previous: RoutingState, current: RoutingState) -> RoutingTransition:
    if previous.kind != current.kind:
        raise ValueError(f"Routing kind changed across path steps: {previous.kind} -> {current.kind}.")
    if previous.kind == "fixed":
        return RoutingTransition(previous=previous, current=current, delta=None)
    if not torch.is_tensor(previous.value) or not torch.is_tensor(current.value):
        raise TypeError("Dynamic routing states must contain torch.Tensor values.")
    if previous.value.shape != current.value.shape:
        raise ValueError(
            "Dynamic routing shape changed across path steps: "
            f"{tuple(previous.value.shape)} -> {tuple(current.value.shape)}."
        )
    delta = current.value.detach() - previous.value.detach()
    return RoutingTransition(previous=previous, current=current, delta=delta)


class RoutingProvider(ABC):
    """Builds or reads a routing coefficient state for a probed site."""

    @abstractmethod
    def get_routing_state(
        self,
        *,
        input_eval: Optional[torch.Tensor] = None,
        output_eval: Optional[torch.Tensor] = None,
    ) -> RoutingState:
        pass


class DynamicProxyRoutingProvider(RoutingProvider):
    """Reads dynamic routing from a proxy attribute such as captured_output."""

    def __init__(
        self,
        proxy: nn.Module,
        *,
        attrs: Tuple[str, ...] = ("captured_output", "value_buffer"),
        layout: Optional[str] = None,
    ) -> None:
        self.proxy = proxy
        self.attrs = attrs
        self.layout = layout

    def get_routing_state(
        self,
        *,
        input_eval: Optional[torch.Tensor] = None,
        output_eval: Optional[torch.Tensor] = None,
    ) -> RoutingState:
        for attr in self.attrs:
            if hasattr(self.proxy, attr):
                value = getattr(self.proxy, attr)
                if value is not None:
                    return RoutingState(kind="dynamic", value=value, layout=self.layout, source=f"proxy.{attr}")
        raise ValueError("Dynamic routing proxy has no captured routing measure.")


class FixedModuleRoutingProvider(RoutingProvider):
    """Builds fixed routing from module structure and optional input/output shapes."""

    def __init__(
        self,
        layer: nn.Module,
        routing_type: str,
        config: Dict[str, Any],
        layer_name: str,
    ) -> None:
        self.layer = layer
        self.routing_type = routing_type
        self.config = config
        self.layer_name = layer_name

    def get_routing_state(
        self,
        *,
        input_eval: Optional[torch.Tensor] = None,
        output_eval: Optional[torch.Tensor] = None,
    ) -> RoutingState:
        value = build_fixed_routing_weights(
            layer=self.layer,
            routing_type=self.routing_type,
            input_eval=input_eval,
            output_eval=output_eval,
            config=self.config,
            layer_name=self.layer_name,
        )
        if value is None:
            raise ValueError(f"Could not build fixed routing measure for '{self.layer_name}'.")
        return RoutingState(kind="fixed", value=value, source=self.routing_type)


class DepthwiseConv2dRouting:
    """Lightweight routing descriptor for depthwise Conv2d fixed-routing metrics."""

    routing_type = "depthwise_conv2d"

    def __init__(
        self,
        weight: torch.Tensor,
        stride: Tuple[int, int],
        padding: Tuple[int, int],
        dilation: Tuple[int, int],
        input_shape: Tuple[int, ...],
        output_shape: Tuple[int, ...],
    ) -> None:
        self.weight = weight.detach()
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        self.input_shape = input_shape
        self.output_shape = output_shape

    def detach(self) -> "DepthwiseConv2dRouting":
        return self


@dataclass(frozen=True)
class LinearRouting:
    """Compact token/position-wise routing for ``nn.Linear``."""

    weight: torch.Tensor
    axis_spec: SiteAxisSpec
    routing_type: str = "linear"

    def detach(self) -> "LinearRouting":
        return LinearRouting(self.weight.detach(), self.axis_spec)


@dataclass(frozen=True)
class GlobalAveragePoolRouting:
    """Compact routing over all spatial coordinates of a channel."""

    spatial_dims: Tuple[int, ...]
    axis_spec: SiteAxisSpec
    routing_type: str = "global_average_pooling"

    def detach(self) -> "GlobalAveragePoolRouting":
        return self


@dataclass(frozen=True)
class ResidualAddRouting:
    """Two-fiber identity routing for ``stream + update``."""

    axis_spec: SiteAxisSpec
    routing_type: str = "residual_add"

    def detach(self) -> "ResidualAddRouting":
        return self


@dataclass(frozen=True)
class Conv2dRouting:
    """Compact local receptive-field routing for Conv2d."""

    weight: torch.Tensor
    stride: Tuple[int, int]
    padding: Tuple[int, int]
    dilation: Tuple[int, int]
    groups: int
    input_shape: Tuple[int, ...]
    output_shape: Tuple[int, ...]
    axis_spec: SiteAxisSpec
    routing_type: str = "conv2d_compact"

    def detach(self) -> "Conv2dRouting":
        return Conv2dRouting(
            weight=self.weight.detach(),
            stride=self.stride,
            padding=self.padding,
            dilation=self.dilation,
            groups=self.groups,
            input_shape=self.input_shape,
            output_shape=self.output_shape,
            axis_spec=self.axis_spec,
        )


def fixed_routing_types() -> set[str]:
    return {
        "linear",
        "fc",
        "dense",
        "mlp",
        "conv",
        "conv2d",
        "global_pooling",
        "global_avg_pool",
        "global_average_pooling",
        "residual_add",
        "residual",
    }


def infer_routing_spec(layer: Optional[nn.Module], config: Dict[str, Any]) -> Optional[RoutingSpec]:
    routing_type = config.get("fixed_routing_type")
    if routing_type is not None:
        return RoutingSpec(kind="fixed", routing_type=str(routing_type).lower(), source="config")

    operator_type = config.get("operator_type")
    if operator_type is not None and str(operator_type).lower() in fixed_routing_types():
        return RoutingSpec(kind="fixed", routing_type=str(operator_type).lower(), source="operator_type")

    if isinstance(layer, nn.Linear):
        return RoutingSpec(kind="fixed", routing_type="linear", source="layer")
    if isinstance(layer, nn.Conv2d):
        return RoutingSpec(kind="fixed", routing_type="conv2d", source="layer")
    if isinstance(layer, (nn.AdaptiveAvgPool1d, nn.AdaptiveAvgPool2d, nn.AdaptiveAvgPool3d)):
        return RoutingSpec(kind="fixed", routing_type="global_average_pooling", source="layer")
    if type(layer).__name__ == "ResidualAddProbe":
        return RoutingSpec(kind="fixed", routing_type="residual_add", source="layer")
    if "pooling_dims" in config or "pooling_type" in config:
        return RoutingSpec(kind="fixed", routing_type="global_pooling", source="config")
    return None


def _prod(values) -> int:
    result = 1
    for value in values:
        result *= int(value)
    return int(result)


def _check_fixed_routing_size(config: Dict[str, Any], layer_name: str, q_size: int, k_size: int) -> None:
    max_elements = int(config.get("max_fixed_routing_elements", 10_000_000))
    if q_size * k_size > max_elements:
        raise ValueError(
            f"Fixed routing for layer '{layer_name}' would allocate {q_size * k_size} elements "
            f"([Q,K]=[{q_size},{k_size}]), exceeding max_fixed_routing_elements={max_elements}."
        )


def _linear_fixed_routing(
    layer: nn.Module,
    input_eval: Optional[torch.Tensor],
    output_eval: Optional[torch.Tensor],
    config: Dict[str, Any],
    layer_name: str,
) -> LinearRouting:
    if not isinstance(layer, nn.Linear):
        raise TypeError(f"Layer '{layer_name}' is not nn.Linear.")

    weight = layer.weight.detach()
    axis_spec = SiteAxisSpec.from_config(config.get("axis_spec"), default_feature_dims=(-1,))
    if input_eval is None or output_eval is None:
        return LinearRouting(weight=weight, axis_spec=axis_spec)

    input_shape = tuple(input_eval.shape[1:])
    output_shape = tuple(output_eval.shape[1:])
    in_features = layer.in_features
    out_features = layer.out_features
    if not input_shape or input_shape[-1] != in_features:
        raise ValueError(
            f"Linear fixed routing for '{layer_name}' expected input last dim {in_features}, "
            f"got shape {tuple(input_eval.shape)}."
        )
    if not output_shape or output_shape[-1] != out_features:
        raise ValueError(
            f"Linear fixed routing for '{layer_name}' expected output last dim {out_features}, "
            f"got shape {tuple(output_eval.shape)}."
        )

    input_prefix = input_shape[:-1]
    output_prefix = output_shape[:-1]
    if input_prefix != output_prefix:
        raise ValueError(
            f"Linear fixed routing for '{layer_name}' requires matching prefix dimensions, "
            f"got input {input_prefix} and output {output_prefix}."
        )

    return LinearRouting(weight=weight, axis_spec=axis_spec)


def _conv2d_fixed_routing(
    layer: nn.Module,
    input_eval: Optional[torch.Tensor],
    output_eval: Optional[torch.Tensor],
    config: Dict[str, Any],
    layer_name: str,
) -> Union[torch.Tensor, DepthwiseConv2dRouting]:
    if not isinstance(layer, nn.Conv2d):
        raise TypeError(f"Layer '{layer_name}' is not nn.Conv2d.")
    if input_eval is None or output_eval is None:
        raise ValueError(f"Conv2d fixed routing for '{layer_name}' requires input and output shapes.")
    if input_eval.ndim != 4 or output_eval.ndim != 4:
        raise ValueError(
            f"Conv2d fixed routing for '{layer_name}' expects input/output [B,C,H,W], "
            f"got {tuple(input_eval.shape)} and {tuple(output_eval.shape)}."
        )

    _, cin, hin, win = input_eval.shape
    _, cout, hout, wout = output_eval.shape
    weight = layer.weight.detach()
    kh, kw = layer.kernel_size
    sh, sw = layer.stride
    ph, pw = layer.padding
    dh, dw = layer.dilation
    groups = layer.groups
    in_per_group = cin // groups
    out_per_group = cout // groups

    q_size = cout * hout * wout
    k_size = cin * hin * win
    use_sparse = q_size * k_size > config.get("max_fixed_routing_elements", 10_000_000)

    if groups == cin and cout == cin and out_per_group == 1:
        if use_sparse:
            return DepthwiseConv2dRouting(
                weight=weight,
                stride=(sh, sw),
                padding=(ph, pw),
                dilation=(dh, dw),
                input_shape=tuple(input_eval.shape),
                output_shape=tuple(output_eval.shape),
            )

        q_chunks = []
        k_chunks = []
        v_chunks = []
        oh = torch.arange(hout, device=weight.device)
        ow = torch.arange(wout, device=weight.device)
        oh_grid, ow_grid = torch.meshgrid(oh, ow, indexing="ij")
        q_spatial = (oh_grid * wout + ow_grid).reshape(-1)
        q_channel_offsets = torch.arange(cout, device=weight.device, dtype=torch.long) * (hout * wout)
        k_channel_offsets = torch.arange(cin, device=weight.device, dtype=torch.long) * (hin * win)

        for r_h in range(kh):
            ih = oh_grid * sh - ph + r_h * dh
            valid_h = (ih >= 0) & (ih < hin)
            for r_w in range(kw):
                iw = ow_grid * sw - pw + r_w * dw
                valid = (valid_h & (iw >= 0) & (iw < win)).reshape(-1)
                if not torch.any(valid):
                    continue
                q_base = q_spatial[valid].long()
                k_base = (ih.reshape(-1)[valid].long() * win + iw.reshape(-1)[valid].long())
                q_chunks.append((q_channel_offsets[:, None] + q_base[None, :]).reshape(-1))
                k_chunks.append((k_channel_offsets[:, None] + k_base[None, :]).reshape(-1))
                v_chunks.append(weight[:, 0, r_h, r_w][:, None].expand(-1, q_base.numel()).reshape(-1))

        indices = torch.stack([torch.cat(q_chunks), torch.cat(k_chunks)], dim=0)
        values = torch.cat(v_chunks)
        routing = torch.sparse_coo_tensor(indices, values, (q_size, k_size)).coalesce()
        return routing if use_sparse else routing.to_dense()

    if use_sparse:
        q_indices = []
        k_indices = []
        v_values = []
    else:
        routing = weight.new_zeros(q_size, k_size)

    for co in range(cout):
        group = co // out_per_group
        ci_base = group * in_per_group
        for oh in range(hout):
            for ow in range(wout):
                q = (co * hout + oh) * wout + ow
                for ci_local in range(in_per_group):
                    ci = ci_base + ci_local
                    for r_h in range(kh):
                        ih = oh * sh - ph + r_h * dh
                        if ih < 0 or ih >= hin:
                            continue
                        for r_w in range(kw):
                            iw = ow * sw - pw + r_w * dw
                            if iw < 0 or iw >= win:
                                continue
                            k = (ci * hin + ih) * win + iw
                            if use_sparse:
                                q_indices.append(q)
                                k_indices.append(k)
                                v_values.append(weight[co, ci_local, r_h, r_w].item())
                            else:
                                routing[q, k] = weight[co, ci_local, r_h, r_w]

    if use_sparse:
        indices = torch.tensor([q_indices, k_indices], dtype=torch.long, device=weight.device)
        values = torch.tensor(v_values, dtype=weight.dtype, device=weight.device)
        routing = torch.sparse_coo_tensor(indices, values, (q_size, k_size)).coalesce()

    return routing


def _conv2d_compact_routing(
    layer: nn.Module,
    input_eval: Optional[torch.Tensor],
    output_eval: Optional[torch.Tensor],
    config: Dict[str, Any],
    layer_name: str,
) -> Conv2dRouting:
    if not isinstance(layer, nn.Conv2d):
        raise TypeError(f"Layer '{layer_name}' is not nn.Conv2d.")
    if input_eval is None or output_eval is None:
        raise ValueError(f"Conv2d routing for '{layer_name}' requires input and output shapes.")
    if input_eval.ndim != 4 or output_eval.ndim != 4:
        raise ValueError(
            f"Conv2d routing for '{layer_name}' expects [B,C,H,W], got "
            f"{tuple(input_eval.shape)} and {tuple(output_eval.shape)}."
        )
    if layer.padding_mode != "zeros":
        raise ValueError(
            f"Compact Conv2d routing for '{layer_name}' only supports padding_mode='zeros'."
        )
    axis_spec = SiteAxisSpec.from_config(
        config.get("axis_spec"),
        default_feature_dims=(1,),
    )
    return Conv2dRouting(
        weight=layer.weight.detach(),
        stride=tuple(layer.stride),
        padding=tuple(layer.padding),
        dilation=tuple(layer.dilation),
        groups=int(layer.groups),
        input_shape=tuple(input_eval.shape),
        output_shape=tuple(output_eval.shape),
        axis_spec=axis_spec,
    )


def _global_pooling_fixed_routing(
    input_eval: Optional[torch.Tensor],
    output_eval: Optional[torch.Tensor],
    config: Dict[str, Any],
    layer_name: str,
) -> GlobalAveragePoolRouting:
    if input_eval is None:
        raise ValueError(f"Global pooling fixed routing for '{layer_name}' requires input shape.")
    if input_eval.ndim < 3:
        raise ValueError(
            f"Global pooling fixed routing for '{layer_name}' expects [B,C,*spatial], "
            f"got {tuple(input_eval.shape)}."
        )

    pooling_type = str(config.get("pooling_type", "mean")).lower()
    if pooling_type not in {"mean", "avg"}:
        raise ValueError(f"Unsupported global pooling fixed routing type: {pooling_type}")
    spatial_dims = tuple(range(2, input_eval.ndim))
    if output_eval is not None:
        if output_eval.ndim != input_eval.ndim:
            raise ValueError(
                f"Global average pooling '{layer_name}' must preserve rank, got "
                f"input {tuple(input_eval.shape)} and output {tuple(output_eval.shape)}."
            )
        if any(output_eval.shape[dim] != 1 for dim in spatial_dims):
            raise ValueError(
                f"Global average pooling '{layer_name}' must reduce every spatial dimension to 1, "
                f"got output {tuple(output_eval.shape)}."
            )
    axis_spec = SiteAxisSpec.from_config(config.get("axis_spec"), default_feature_dims=(-1,))
    return GlobalAveragePoolRouting(spatial_dims=spatial_dims, axis_spec=axis_spec)


def _residual_add_routing(config: Dict[str, Any]) -> ResidualAddRouting:
    axis_spec = SiteAxisSpec.from_config(config.get("axis_spec"), default_feature_dims=(-1,))
    return ResidualAddRouting(axis_spec=axis_spec)


def build_fixed_routing_weights(
    layer: nn.Module,
    routing_type: str,
    input_eval: Optional[torch.Tensor],
    output_eval: Optional[torch.Tensor],
    config: Dict[str, Any],
    layer_name: str,
) -> Optional[Union[
    torch.Tensor,
    DepthwiseConv2dRouting,
    Conv2dRouting,
    LinearRouting,
    GlobalAveragePoolRouting,
    ResidualAddRouting,
]]:
    normalized_type = routing_type.lower()
    if normalized_type in {"linear", "fc", "dense", "mlp"}:
        return _linear_fixed_routing(layer, input_eval, output_eval, config, layer_name)
    if normalized_type in {"conv", "conv2d"}:
        return _conv2d_compact_routing(layer, input_eval, output_eval, config, layer_name)
    if normalized_type in {"global_pooling", "global_avg_pool", "global_average_pooling"}:
        return _global_pooling_fixed_routing(input_eval, output_eval, config, layer_name)
    if normalized_type in {"residual_add", "residual"}:
        return _residual_add_routing(config)
    return None
