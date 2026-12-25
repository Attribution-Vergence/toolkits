"""Bind model/config descriptors to typed sites without legacy metrics."""

def site_from_property(prop):
    """Read model/config descriptors only. Never construct or inspect a metric."""
    from .routing import infer_routing_spec
    from .sites import (
        AttentionAttributionSite, FixedRoutingAttributionSite, SiteSpec,
        TensorBinding, residual_operands,
    )
    from .routing_provider import FixedRoutingProvider

    config = dict(getattr(prop, "_config", {}))
    module = prop.layer
    if module is None:
        raise ValueError(f"{prop.name}: site module is not bound")
    layout = dict(config.get("capture_layout", {}))
    unknown = set(layout) - {"module_input_batch_dim", "module_output_batch_dim", "routing_batch_dim"}
    if unknown:
        raise ValueError(f"Unknown capture layout keys: {sorted(unknown)}")
    # Proxy layouts are model contracts, not axes inferred from matching sizes.
    dynamic = str(config.get("operator_type", "")).lower() == "attention" or prop.value_proxy is not None
    if dynamic:
        source, output, routing = prop.value_proxy, prop.attention_output_proxy, prop.routing_proxy
        if source is None or output is None or routing is None:
            raise ValueError(f"{prop.name}: dynamic site requires source/output/routing probes")
        source_dim = 1 if getattr(module, "batch_first", True) is False else 0
        input_key, output_key, routing_key = (f"{prop.name}.{key}" for key in ("module_input", "module_output", "routing_coefficients"))
        bindings = (
            TensorBinding(input_key, source, batch_dim=int(layout.get("module_input_batch_dim", source_dim))),
            TensorBinding(output_key, output, batch_dim=int(layout.get("module_output_batch_dim", 0)), gradient=True),
            TensorBinding(routing_key, routing, batch_dim=int(layout.get("routing_batch_dim", 0))),
        )
        spec = SiteSpec(prop.name, prop.source_name, getattr(prop, "schedule_key", prop.name), bindings)
        return AttentionAttributionSite(
            spec, module_input_key=input_key, module_output_key=output_key,
            routing_key=routing_key, output_tokens=prop.attribution_token_spec,
            query_index=getattr(routing, "query_index", None),
        )
    routing_spec = infer_routing_spec(module, config)
    if routing_spec is None:
        raise ValueError(f"{prop.name}: Typed capture does not support this module; configure an explicit supported site")
    batch_dim = int(config.get("batch_dim", 0))
    input_key, output_key = f"{prop.name}.module_input", f"{prop.name}.module_output"
    residual = routing_spec.routing_type in {"residual", "residual_add"}
    input_index = prop.input_index if prop.input_index is not None else 0
    output_index = prop.output_index if prop.output_index is not None else 0
    bindings = (
        TensorBinding(input_key, module, side="input", selector=(input_index,),
                      batch_dim=int(layout.get("module_input_batch_dim", batch_dim)),
                      transform=residual_operands if residual else None),
        TensorBinding(output_key, module, selector=(output_index,),
                      batch_dim=int(layout.get("module_output_batch_dim", batch_dim)), gradient=True),
    )
    return FixedRoutingAttributionSite(
        SiteSpec(prop.name, prop.source_name, getattr(prop, "schedule_key", prop.name), bindings),
        module_input_key=input_key, module_output_key=output_key,
        routing_provider=FixedRoutingProvider(module, routing_spec.routing_type, config, prop.name),
    )
