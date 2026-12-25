"""Measure configured sites along a complete path with explicit sample identity."""
import json
from .paths import refine_piecewise_path
from . import (Provenance, SiteIdentity, create_consumers, run_endpoint_path,
               preserve_measurement_state)


def measure_path(model, path, properties, *, objective, sample_ids, objective_name,
                 n_steps=32, method="gausslegendre", stream_batch_size=1,
                 strategy="auto", memory_budget_bytes=256 * 1024 * 1024):
    """Return local typed results and endpoint observations, restoring model state."""
    sites = [prop.create_attribution_site() for prop in properties]
    configs = {prop.name: dict(prop._config) for prop in properties}
    intervals = len(refine_piecewise_path(path, n_steps=n_steps, method=method)) - 1
    consumers = create_consumers(sites, configs, path_intervals=intervals,
                                strategy=strategy, memory_budget_bytes=memory_budget_bytes)
    results = {}
    with preserve_measurement_state(model):
        observations = run_endpoint_path(model, path, sites=sites, consumers=consumers,
                                         score_fn=objective, n_steps=n_steps, method=method,
                                         stream_batch_size=stream_batch_size)
        for prop in properties:
            consumer = consumers[prop.name]
            final = consumer.final_state()
            provenance = Provenance(
                objective=objective_name, integration_protocol="endpoint_transition",
                transition_rule=consumer.dynamic_routing.mode.value if consumer.selection.backend == "dynamic" else "fixed_routing",
                pre_aggregation_field=final.pre_aggregation_field,
                source_measure="explicit" if final.source_measure is not None else "counting",
                renyi_orders=final.renyi_orders,
                requested_strategy=consumer.selection.requested,
                resolved_strategy=consumer.selection.resolved,
                config_json=json.dumps({"n_steps": n_steps, "method": method,
                                        "site_config": configs[prop.name]}, sort_keys=True, default=str),
            )
            results[prop.name] = consumer.local_result(
                site=SiteIdentity(prop.name, str(configs[prop.name].get("operator_type", "module")), configs[prop.name].get("layer_index")),
                provenance=provenance, sample_ids=tuple(str(item) for item in sample_ids))
            consumer.reset()
    return results, observations
