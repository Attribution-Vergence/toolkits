"""Shared verified kernel; provenance in migration_manifest.json."""

from dataclasses import dataclass
from enum import Enum
import math
from typing import Any, Dict, List, Mapping, MutableMapping, Optional, Sequence, Tuple
import torch
from .contracts import CanonicalSiteLayout, LocalFieldIncrement
from .observations import SiteTransition
from .fields import build_source_measure, source_measure_from_strength


def form_local_increment(
    transition: SiteTransition,
    *,
    mode: str = "full_transition",
    track_components: bool = False,
) -> LocalFieldIncrement:
    """Form one routed attribution increment from an adjacent site transition."""
    from ..routing import DynamicRoutingMode

    resolved_mode = DynamicRoutingMode(str(mode).lower())
    routing = transition.routing
    if routing.current.kind == "fixed":
        return _form_routed_delta(
            transition.module_input_delta,
            transition.post_gradient,
            routing.current.value,
        )
    current = routing.current.value
    previous = routing.previous.value
    delta = routing.delta
    if not all((torch.is_tensor(value) for value in (current, previous, delta))):
        raise TypeError(
            "Dynamic routing transitions require tensor-valued previous/current/delta states."
        )
    if not (
        transition.module_input.ndim == 4
        and transition.module_input_delta.ndim == 4
        and (transition.post_gradient.ndim == 4)
        and (current.ndim == 4)
    ):
        raise ValueError(
            "Dynamic bilinear routing requires module_input [B,H,K,D], post_gradient [B,H,Q,D], and routing [B,H,Q,K]."
        )
    compute_dtype = (
        torch.float32
        if transition.module_input.dtype in (torch.float16, torch.bfloat16)
        else transition.module_input.dtype
    )
    source = transition.module_input.detach().to(compute_dtype)
    source_delta = transition.module_input_delta.detach().to(compute_dtype)
    gradient = transition.post_gradient.detach().to(
        device=source.device, dtype=compute_dtype
    )
    output_delta = transition.aggregation_output_delta.detach().to(
        device=source.device, dtype=source.dtype
    )
    current = current.detach().to(device=source.device, dtype=source.dtype)
    previous = previous.detach().to(device=source.device, dtype=source.dtype)
    delta = delta.detach().to(device=source.device, dtype=source.dtype)
    if source.shape != source_delta.shape:
        raise ValueError("Dynamic module_input and module_input_delta shapes differ.")
    B, H, K, D = source.shape
    if gradient.shape[:2] != (B, H) or gradient.shape[-1] != D:
        raise ValueError(
            "Dynamic post_gradient does not match module_input [B,H,D] dimensions."
        )
    Q = gradient.shape[2]
    if (
        current.shape != (B, H, Q, K)
        or previous.shape != current.shape
        or delta.shape != current.shape
    ):
        raise ValueError("Dynamic routing state does not match [B,H,Q,K] dimensions.")
    if output_delta.shape != gradient.shape:
        raise ValueError(
            "Dynamic aggregation_output_delta must match post_gradient [B,H,Q,D]."
        )
    midpoint_routing = 0.5 * (previous + current)
    path_weight = (gradient * output_delta).abs().sum(dim=-1)
    weighted_a = path_weight[..., None] * midpoint_routing.abs()
    source_support = midpoint_routing.abs() > 0
    gradient_field = gradient[:, :, :, None, :]
    components = None
    component_posts = None
    if track_components:
        if resolved_mode == DynamicRoutingMode.MODULE_INPUT_ONLY:
            module_transport = current[..., None] * source_delta[:, :, None, :, :]
            routing_transport = None
        else:
            module_transport = previous[..., None] * source_delta[:, :, None, :, :]
            routing_transport = delta[..., None] * source[:, :, None, :, :]
        transport_post = module_transport.sum(dim=-2)
        if routing_transport is not None:
            transport_post = transport_post + routing_transport.sum(dim=-2)
        module_field = gradient_field * module_transport
        routing_field = (
            torch.zeros_like(module_field)
            if routing_transport is None
            else gradient_field * routing_transport
        )
        field = module_field + routing_field
        components = {"module_input": module_field, "routing": routing_field}
        component_posts = {
            "module_input": module_field.sum(dim=-2),
            "routing": routing_field.sum(dim=-2),
        }
    else:
        if resolved_mode == DynamicRoutingMode.MODULE_INPUT_ONLY:
            field = current[..., None] * source_delta[:, :, None, :, :]
        else:
            field = previous[..., None] * source_delta[:, :, None, :, :]
            field.add_(delta[..., None] * source[:, :, None, :, :])
        transport_post = field.sum(dim=-2)
        field.mul_(gradient_field)
    post = field.sum(dim=-2)
    return LocalFieldIncrement(
        field=field,
        post=post,
        layout=CanonicalSiteLayout(reduction_ndim=2, source_ndim=1, feature_ndim=1),
        components=components,
        component_posts=component_posts,
        transport_post=transport_post,
        weighted_a=weighted_a,
        source_support=source_support,
    )


def _form_routed_delta(
    module_input_delta: torch.Tensor,
    post_gradient: torch.Tensor,
    routing_state_value: Any,
) -> LocalFieldIncrement:
    """Form Delta S_z^(i,j) and its post aggregation from abstract tensors."""
    from ..routing import (
        Conv2dRouting,
        GlobalAveragePoolRouting,
        LinearRouting,
        ResidualAddRouting,
        RoutingState,
    )

    if isinstance(routing_state_value, RoutingState):
        routing_state_value = routing_state_value.value
    source_delta = module_input_delta.detach()
    post_gradient = post_gradient.detach()
    if isinstance(routing_state_value, Conv2dRouting):
        if source_delta.ndim != 4 or post_gradient.ndim != 4:
            raise ValueError("Compact Conv2d routing requires [B,C,H,W] tensors.")
        weight = routing_state_value.weight.detach().to(
            device=source_delta.device, dtype=source_delta.dtype
        )
        batch, input_channels, _, _ = source_delta.shape
        grad_batch, output_channels, output_height, output_width = post_gradient.shape
        if grad_batch != batch:
            raise ValueError(
                "Conv2d module_input_delta and post_gradient batch sizes differ."
            )
        groups = routing_state_value.groups
        if input_channels % groups or output_channels % groups:
            raise ValueError("Conv2d channels must be divisible by groups.")
        kernel_height, kernel_width = weight.shape[-2:]
        source_size = input_channels // groups * kernel_height * kernel_width
        output_per_group = output_channels // groups
        patches = torch.nn.functional.unfold(
            source_delta,
            kernel_size=(kernel_height, kernel_width),
            dilation=routing_state_value.dilation,
            padding=routing_state_value.padding,
            stride=routing_state_value.stride,
        )
        output_positions = output_height * output_width
        if patches.shape[-1] != output_positions:
            raise ValueError(
                f"Conv2d routing output geometry does not match post_gradient: unfold positions={patches.shape[-1]}, output={output_positions}."
            )
        patches = patches.reshape(batch, groups, source_size, output_positions)
        gradient = post_gradient.reshape(
            batch, groups, output_per_group, output_positions
        )
        grouped_weight = weight.reshape(groups, output_per_group, source_size)
        grouped_field = (
            gradient[:, :, :, None, :]
            * patches[:, :, None, :, :]
            * grouped_weight[None, :, :, :, None]
        )
        field_raw = grouped_field.permute(0, 1, 2, 4, 3).reshape(
            batch, output_channels, output_height, output_width, source_size
        )
        post_raw = field_raw.sum(dim=-1)
        field, layout = routing_state_value.axis_spec.canonicalize_field(
            field_raw, post_ndim=post_raw.ndim, source_dims=(field_raw.ndim - 1,)
        )
        post, _ = routing_state_value.axis_spec.canonicalize_post(post_raw)
        valid_patches = (
            torch.nn.functional.unfold(
                torch.ones(
                    (1, input_channels, source_delta.shape[2], source_delta.shape[3]),
                    device=source_delta.device,
                    dtype=source_delta.dtype,
                ),
                kernel_size=(kernel_height, kernel_width),
                dilation=routing_state_value.dilation,
                padding=routing_state_value.padding,
                stride=routing_state_value.stride,
            ).reshape(1, groups, source_size, output_positions)
            > 0
        )
        strength_grouped = grouped_weight.abs()[None, :, :, :, None] * valid_patches[
            :, :, None, :, :
        ].to(grouped_weight.dtype)
        strength_raw = (
            strength_grouped.permute(0, 1, 2, 4, 3)
            .reshape(1, output_channels, output_height, output_width, source_size)
            .expand(batch, -1, -1, -1, -1)
        )
        support_raw = (
            valid_patches[:, :, None, :, :]
            .expand(1, groups, output_per_group, source_size, output_positions)
            .permute(0, 1, 2, 4, 3)
            .reshape(1, output_channels, output_height, output_width, source_size)
            .expand(batch, -1, -1, -1, -1)
        )
        strength, _ = routing_state_value.axis_spec.canonicalize_field(
            strength_raw, post_ndim=post_raw.ndim, source_dims=(strength_raw.ndim - 1,)
        )
        support, _ = routing_state_value.axis_spec.canonicalize_field(
            support_raw, post_ndim=post_raw.ndim, source_dims=(support_raw.ndim - 1,)
        )
        source_measure = source_measure_from_strength(strength, support, layout)
        return LocalFieldIncrement(
            field=field, post=post, layout=layout, source_measure=source_measure
        )
    if isinstance(routing_state_value, LinearRouting):
        weight = routing_state_value.weight.detach().to(
            device=source_delta.device, dtype=source_delta.dtype
        )
        if source_delta.ndim < 2 or post_gradient.ndim < 2:
            raise ValueError("Linear routing requires batch and feature dimensions.")
        if source_delta.shape[:-1] != post_gradient.shape[:-1]:
            raise ValueError(
                f"Linear module_input_delta and post_gradient must have matching leading dimensions, got {tuple(source_delta.shape)} and {tuple(post_gradient.shape)}."
            )
        if (
            source_delta.shape[-1] != weight.shape[1]
            or post_gradient.shape[-1] != weight.shape[0]
        ):
            raise ValueError(
                f"Linear routing dimensions do not match module tensors: weight={tuple(weight.shape)}, delta={tuple(source_delta.shape)}, gradient={tuple(post_gradient.shape)}."
            )
        field_raw = post_gradient.unsqueeze(-1) * source_delta.unsqueeze(-2) * weight
        post_raw = field_raw.sum(dim=-1)
        field, layout = routing_state_value.axis_spec.canonicalize_field(
            field_raw, post_ndim=post_raw.ndim, source_dims=(field_raw.ndim - 1,)
        )
        post, post_layout = routing_state_value.axis_spec.canonicalize_post(post_raw)
        if (layout.reduction_ndim, layout.feature_ndim) != (
            post_layout.reduction_ndim,
            post_layout.feature_ndim,
        ):
            raise AssertionError("Linear field/post axis canonicalization disagrees.")
        strength_raw = (
            weight.abs()
            .reshape(*(1,) * (field_raw.ndim - 2), weight.shape[0], weight.shape[1])
            .expand_as(field_raw)
        )
        support_raw = torch.ones_like(strength_raw, dtype=torch.bool)
        strength, _ = routing_state_value.axis_spec.canonicalize_field(
            strength_raw, post_ndim=post_raw.ndim, source_dims=(strength_raw.ndim - 1,)
        )
        support, _ = routing_state_value.axis_spec.canonicalize_field(
            support_raw, post_ndim=post_raw.ndim, source_dims=(support_raw.ndim - 1,)
        )
        return LocalFieldIncrement(
            field=field,
            post=post,
            layout=layout,
            source_measure=source_measure_from_strength(strength, support, layout),
        )
    if isinstance(routing_state_value, GlobalAveragePoolRouting):
        spatial_dims = tuple(routing_state_value.spatial_dims)
        if source_delta.ndim < 3:
            raise ValueError("Global average pooling requires [B, C, *spatial] input.")
        if spatial_dims != tuple(range(2, source_delta.ndim)):
            raise ValueError(
                f"Global average pooling currently requires batch-first channel-first input; got spatial_dims={spatial_dims} for shape {tuple(source_delta.shape)}."
            )
        spatial_size = 1
        for dim in spatial_dims:
            spatial_size *= int(source_delta.shape[dim])
        delta_flat = source_delta.flatten(start_dim=2)
        gradient = post_gradient
        for dim in reversed(spatial_dims):
            if dim < gradient.ndim:
                if gradient.shape[dim] != 1:
                    raise ValueError(
                        f"Global average pooling gradient must have singleton spatial dimensions, got {tuple(post_gradient.shape)}."
                    )
                gradient = gradient.squeeze(dim)
        if gradient.shape != source_delta.shape[:2]:
            raise ValueError(
                f"Global average pooling gradient shape {tuple(gradient.shape)} does not match [B,C]={tuple(source_delta.shape[:2])}."
            )
        field_raw = gradient.unsqueeze(-1) * delta_flat / float(spatial_size)
        post_raw = field_raw.sum(dim=-1)
        field, layout = routing_state_value.axis_spec.canonicalize_field(
            field_raw, post_ndim=post_raw.ndim, source_dims=(field_raw.ndim - 1,)
        )
        post, _ = routing_state_value.axis_spec.canonicalize_post(post_raw)
        strength_raw = torch.full_like(field_raw, 1.0 / float(spatial_size))
        support_raw = torch.ones_like(field_raw, dtype=torch.bool)
        strength, _ = routing_state_value.axis_spec.canonicalize_field(
            strength_raw, post_ndim=post_raw.ndim, source_dims=(strength_raw.ndim - 1,)
        )
        support, _ = routing_state_value.axis_spec.canonicalize_field(
            support_raw, post_ndim=post_raw.ndim, source_dims=(support_raw.ndim - 1,)
        )
        return LocalFieldIncrement(
            field=field,
            post=post,
            layout=layout,
            source_measure=source_measure_from_strength(strength, support, layout),
        )
    if isinstance(routing_state_value, ResidualAddRouting):
        if source_delta.ndim != post_gradient.ndim + 1 or source_delta.shape[-1] != 2:
            raise ValueError(
                f"Residual add module_input_delta must be post-gradient shaped with a final two-branch axis, got delta={tuple(source_delta.shape)}, gradient={tuple(post_gradient.shape)}."
            )
        if source_delta.shape[:-1] != post_gradient.shape:
            raise ValueError(
                "Residual add branch tensors and post gradient do not match."
            )
        field_raw = post_gradient.unsqueeze(-1) * source_delta
        post_raw = field_raw.sum(dim=-1)
        field, layout = routing_state_value.axis_spec.canonicalize_field(
            field_raw, post_ndim=post_raw.ndim, source_dims=(field_raw.ndim - 1,)
        )
        post, _ = routing_state_value.axis_spec.canonicalize_post(post_raw)
        strength = torch.ones_like(field)
        support = torch.ones_like(field, dtype=torch.bool)
        return LocalFieldIncrement(
            field=field,
            post=post,
            layout=layout,
            source_measure=source_measure_from_strength(strength, support, layout),
        )
    if not torch.is_tensor(routing_state_value):
        raise TypeError(
            "routing_state.value must be a tensor for generic strategy computation."
        )
    routing = routing_state_value.detach().to(
        device=source_delta.device, dtype=source_delta.dtype
    )
    if getattr(routing, "is_sparse", False):
        routing = routing.to_dense()
    if source_delta.ndim == 4 and post_gradient.ndim == 4 and (routing.ndim == 4):
        if (
            source_delta.shape[:2] != post_gradient.shape[:2]
            or routing.shape[:2] != source_delta.shape[:2]
        ):
            raise ValueError("Dynamic routing tensors must share [B,H] dimensions.")
        if (
            source_delta.shape[2] != routing.shape[3]
            or post_gradient.shape[2] != routing.shape[2]
        ):
            raise ValueError(
                "Dynamic routing K/Q dimensions do not match module_input_delta/post_gradient."
            )
        if source_delta.shape[3] != post_gradient.shape[3]:
            raise ValueError("Dynamic routing feature dimensions do not match.")
        local_increment = (
            routing[..., None]
            * post_gradient[:, :, :, None, :]
            * source_delta[:, :, None, :, :]
        )
        post_increment = local_increment.sum(dim=-2)
        return LocalFieldIncrement(
            field=local_increment,
            post=post_increment,
            layout=CanonicalSiteLayout(reduction_ndim=2, source_ndim=1, feature_ndim=1),
            source_measure=build_source_measure(
                routing.abs(),
                torch.ones_like(routing, dtype=torch.bool),
                CanonicalSiteLayout(reduction_ndim=2, source_ndim=1, feature_ndim=1),
            ),
        )
    if source_delta.ndim < 2 or post_gradient.ndim < 2:
        raise ValueError(
            "Fixed routing tensors must include batch and feature dimensions."
        )
    flat_source = source_delta.reshape(source_delta.shape[0], -1)
    flat_post = post_gradient.reshape(post_gradient.shape[0], -1)
    batch, k_size = flat_source.shape
    post_batch, q_size = flat_post.shape
    if post_batch != batch:
        raise ValueError(
            "module_input_delta and post_gradient batch dimensions do not match."
        )
    if routing.ndim == 2:
        if tuple(routing.shape) != (q_size, k_size):
            raise ValueError(
                f"routing_state.value must have shape [Q,K]={(q_size, k_size)}, got {tuple(routing.shape)}."
            )
        routing = routing.unsqueeze(0).expand(batch, -1, -1)
    elif routing.ndim == 3:
        if tuple(routing.shape) != (batch, q_size, k_size):
            raise ValueError(
                f"batched routing_state.value must have shape [B,Q,K]={(batch, q_size, k_size)}, got {tuple(routing.shape)}."
            )
    else:
        raise ValueError("routing_state.value must be [Q,K], [B,Q,K], or [B,H,Q,K].")
    local_increment = routing * flat_post[:, :, None] * flat_source[:, None, :]
    post_increment = local_increment.sum(dim=-1)
    return LocalFieldIncrement(
        field=local_increment,
        post=post_increment,
        layout=CanonicalSiteLayout(reduction_ndim=1, source_ndim=1, feature_ndim=0),
        source_measure=build_source_measure(
            routing.abs(),
            torch.ones_like(routing, dtype=torch.bool),
            CanonicalSiteLayout(reduction_ndim=1, source_ndim=1, feature_ndim=0),
        ),
    )
