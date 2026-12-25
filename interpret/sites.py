"""Model bindings and canonical observations, independent of metrics/executors."""

from dataclasses import dataclass, field
from typing import Any, Callable, Mapping

import torch
from torch import nn

from .site_spec import OutputTokenSpec
from .contracts import ModuleObservation, RoutingCoefficients


@dataclass(frozen=True)
class TensorBinding:
    key: str
    module: nn.Module = field(compare=False, repr=False)
    side: str = "output"
    selector: tuple[int | str, ...] = ()
    batch_dim: int = 0
    gradient: bool = False
    argument: str | None = None
    transform: Callable | None = field(default=None, compare=False, repr=False)

    def __post_init__(self):
        if not self.key or self.side not in {"input", "output"}:
            raise ValueError("Binding requires a key and input/output side")
        if self.argument is not None and self.side != "input":
            raise ValueError("Keyword argument selection is only valid for module inputs")
        if self.gradient and self.transform is not None:
            raise ValueError("Gradient bindings must select an original tensor; transform observations after differentiation")

    def extract(self, args, kwargs, output):
        value = output if self.side == "output" else (kwargs[self.argument] if self.argument else args)
        if self.transform is not None:
            value = self.transform(value)
        else:
            for index in self.selector:
                if torch.is_tensor(value):
                    break
                value = value[index]
        if not torch.is_tensor(value):
            raise TypeError(f"Capture binding {self.key!r} did not select a tensor")
        return value


@dataclass(frozen=True)
class SiteSpec:
    name: str
    source_name: str
    schedule_key: str
    bindings: tuple[TensorBinding, ...]

    def __post_init__(self):
        if not self.name or not self.bindings:
            raise ValueError("Site requires a name and capture bindings")
        if len({binding.key for binding in self.bindings}) != len(self.bindings):
            raise ValueError("A site cannot declare duplicate binding keys")


@dataclass(frozen=True)
class CapturedTensors:
    values: Mapping[str, torch.Tensor]
    gradients: Mapping[str, torch.Tensor]


class AttributionSite:
    def __init__(self, spec: SiteSpec):
        self.spec = spec

    @property
    def name(self):
        return self.spec.name

    def observe(self, captured: CapturedTensors) -> ModuleObservation:
        raise NotImplementedError


def _group_tensor(value, coefficients, *, output: bool, query_index: int | None, name: str):
    if value.ndim == 3:
        batch, length, width = value.shape
        groups = coefficients.shape[1]
        if width % groups:
            raise ValueError(f"{name}: feature width is not divisible by routing groups")
        value = value.reshape(batch, length, groups, width // groups).permute(0, 2, 1, 3).contiguous()
    if value.ndim != 4 or value.shape[:2] != coefficients.shape[:2]:
        raise ValueError(f"{name}: expected [sample, group, position, feature]")
    position_count = coefficients.shape[2 if output else 3]
    if value.shape[2] != position_count:
        if not output or position_count != 1 or query_index is None:
            raise ValueError(f"{name}: module and routing position counts disagree")
        index = query_index if query_index >= 0 else value.shape[2] + query_index
        if not 0 <= index < value.shape[2]:
            raise IndexError(f"{name}: output index {query_index} is outside the module")
        value = value[:, :, index:index + 1, :]
    return value


class AttentionAttributionSite(AttributionSite):
    """Attention-only layout mapping stays inside the model-specific adapter."""

    def __init__(self, spec, *, module_input_key, module_output_key, routing_key,
                 output_tokens: OutputTokenSpec, query_index=None):
        super().__init__(spec)
        self.module_input_key = module_input_key
        self.module_output_key = module_output_key
        self.routing_key = routing_key
        self.output_tokens = output_tokens
        self.query_index = query_index

    def observe(self, captured):
        coefficients = captured.values[self.routing_key]
        if coefficients.ndim == 3:
            coefficients = coefficients.unsqueeze(1)
        if coefficients.ndim != 4:
            raise ValueError(f"{self.name}: invalid dynamic routing layout")
        module_input = _group_tensor(captured.values[self.module_input_key], coefficients,
                                    output=False, query_index=None, name=self.name)
        module_output = _group_tensor(captured.values[self.module_output_key], coefficients,
                                     output=True, query_index=self.query_index, name=self.name)
        post_gradient = _group_tensor(captured.gradients[self.module_output_key], coefficients,
                                     output=True, query_index=self.query_index, name=self.name)
        if module_input.shape[-1] != module_output.shape[-1]:
            raise ValueError(f"{self.name}: source/output feature widths disagree")
        return ModuleObservation(
            module_input=module_input,
            module_output=self.output_tokens.select(module_output, dim=2),
            post_gradient=self.output_tokens.select(post_gradient, dim=2),
            routing_coefficients=RoutingCoefficients(
                "dynamic", self.output_tokens.select(coefficients, dim=2), self.routing_key,
            ),
        )


class FixedRoutingAttributionSite(AttributionSite):
    def __init__(self, spec, *, module_input_key, module_output_key, routing_provider):
        super().__init__(spec)
        self.module_input_key = module_input_key
        self.module_output_key = module_output_key
        self.routing_provider = routing_provider

    def observe(self, captured):
        module_input = captured.values[self.module_input_key]
        module_output = captured.values[self.module_output_key]
        return ModuleObservation(
            module_input=module_input, module_output=module_output,
            post_gradient=captured.gradients[self.module_output_key],
            routing_coefficients=self.routing_provider(module_input, module_output),
        )


def residual_operands(value):
    if not isinstance(value, (tuple, list)) or len(value) != 2:
        raise ValueError("Residual add capture requires exactly two operands")
    if not all(torch.is_tensor(item) for item in value) or value[0].shape != value[1].shape:
        raise ValueError("Residual operand tensors must have identical shapes")
    return torch.stack(tuple(value), dim=-1)
