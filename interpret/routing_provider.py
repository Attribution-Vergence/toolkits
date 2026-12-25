"""Routing coefficient providers; no metric dispatch or model forward."""

from .routing import build_fixed_routing_weights
from .contracts import RoutingCoefficients


class FixedRoutingProvider:
    def __init__(self, module, routing_type, config, name):
        self.module = module
        self.routing_type = routing_type
        self.config = dict(config)
        self.name = name

    def __call__(self, module_input, module_output):
        configured = self.config.get("fixed_routing_weights", self.config.get("routing_weights"))
        if configured is not None:
            import torch

            value = torch.as_tensor(configured, device=module_input.device).detach()
        else:
            value = build_fixed_routing_weights(
                layer=self.module, routing_type=self.routing_type,
                input_eval=module_input, output_eval=module_output,
                config=self.config, layer_name=self.name,
            )
        if value is None:
            raise ValueError(f"{self.name}: no routing provider for {self.routing_type}")
        return RoutingCoefficients("fixed", value.detach(), self.name)
