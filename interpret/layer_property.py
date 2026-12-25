"""Model/config descriptors for typed attribution sites."""
from typing import Optional, Union
import torch.nn as nn
from .routing import DynamicRoutingSpec
from .site_spec import OutputTokenSpec
from .core.contracts import PreAggregationField


class ConfigLayerAttributionProperty:
    """Describe a module and its explicit probes; owns no measurement state."""
    def __init__(self, model=None, layer_config=None, layer_finder=None, **kwargs):
        self._config = dict(layer_config or {})
        self._config.update(kwargs)
        self._name = self._config.get("name", "")
        self._capture_type = self._config.get("capture_type", "layer_output")
        self._input_index = self._config.get("input_index")
        self._output_index = self._config.get("output_index", 0)
        self._layer_module = self._config.get("layer_module")
        self._dynamic_routing_spec = DynamicRoutingSpec.from_config(self._config.get("dynamic_routing"))
        self._attribution_token_spec = OutputTokenSpec.from_config(self._config.get("attribution_tokens"))
        self._pre_aggregation_field = PreAggregationField.from_config(self._config.get("pre_aggregation_field"))
        if model is not None:
            self.bind_model(model, layer_finder)

    def bind_model(self, model, layer_finder=None):
        self.model = model
        if self._layer_module is None and self._name:
            try:
                self._layer_module = model.get_submodule(self._name)
            except AttributeError:
                from surrogate_models.layer_accessor import LayerFinder
                finder = layer_finder or LayerFinder(model)
                self._layer_module = finder.find_layer(self._name, self._capture_type)
            if self._layer_module is None:
                raise ValueError(f"Cannot bind attribution module {self._name!r}")

    def create_attribution_site(self):
        from .bindings import site_from_property
        return site_from_property(self)

    @property
    def layer(self) -> nn.Module:
        return self._layer_module

    @property
    def name(self) -> str:
        return self._name

    @property
    def source_name(self) -> str:
        return self._config.get("source_name", self._config.get("module_source", self._name))

    @property
    def schedule_key(self) -> str:
        return self._config.get("schedule_key", self.source_name)

    @property
    def dynamic_routing_spec(self) -> DynamicRoutingSpec:
        return self._dynamic_routing_spec

    @property
    def pre_aggregation_field(self) -> PreAggregationField:
        return self._pre_aggregation_field

    @property
    def attribution_token_spec(self) -> OutputTokenSpec:
        return self._attribution_token_spec

    @property
    def capture_type(self) -> str:
        return self._capture_type

    @property
    def input_index(self) -> Optional[Union[int, str]]:
        return self._input_index

    @property
    def output_index(self) -> Optional[Union[int, str]]:
        return self._output_index

    @property
    def value_proxy(self) -> Optional[nn.Module]:
        proxy = self._config.get("value_proxy")
        if proxy is not None:
            return proxy

        # Return value_proxy attribute if it exists, or check module attributes
        proxy_attr = self._config.get("value_proxy_attr", "value_proxy")
        if self._layer_module is not None and hasattr(self._layer_module, proxy_attr):
            return getattr(self._layer_module, proxy_attr)
        return None

    @property
    def attn_map_proxy(self) -> Optional[nn.Module]:
        proxy_attr = self._config.get("attn_map_proxy_attr", "attn_map_proxy")
        if self._layer_module is not None and hasattr(self._layer_module, proxy_attr):
            return getattr(self._layer_module, proxy_attr)
            
        if hasattr(self, 'model') and self.model is not None:
            from surrogate_models.layer_accessor import LayerFinder
            finder = LayerFinder(self.model)
            return finder.find_layer(self.name, capture_type="attn_map")
        return None

    @property
    def routing_proxy(self) -> Optional[nn.Module]:
        routing_proxy = self._config.get("routing_proxy")
        if routing_proxy is not None:
            return routing_proxy

        routing_proxy_attr = self._config.get("routing_proxy_attr")
        if routing_proxy_attr and self._layer_module is not None and hasattr(self._layer_module, routing_proxy_attr):
            return getattr(self._layer_module, routing_proxy_attr)

        return self.attn_map_proxy

    @property
    def attention_output_proxy(self) -> Optional[nn.Module]:
        proxy = self._config.get("attention_output_proxy")
        if proxy is not None:
            return proxy

        proxy_attr = self._config.get("attention_output_proxy_attr", "attention_output_proxy")
        if self._layer_module is not None and hasattr(self._layer_module, proxy_attr):
            return getattr(self._layer_module, proxy_attr)
        return None


def create_layer_property(model, layer_config, layer_finder=None):
    if "layer_a" in layer_config or "layer_b" in layer_config:
        raise ValueError("A residual attribution site requires an explicit residual-add probe")
    return ConfigLayerAttributionProperty(model, layer_config, layer_finder)
