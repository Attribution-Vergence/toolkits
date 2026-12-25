import json
from dataclasses import fields, is_dataclass, replace
from collections.abc import Mapping
from pathlib import Path

import pytest
import torch
from torch import nn

from interpret.core.contracts import RenyiSpec
from interpret.core.observations import SiteObservation
from interpret.routing import RoutingState
from interpret import create_consumers
from interpret.accumulation import AccumulationConsumer, StrategySelection
from interpret.strategies import FactorizedAttentionPathState, StreamingFieldState
from interpret.site_spec import OutputTokenSpec


def assert_tree_close(actual, expected):
    if torch.is_tensor(actual):
        torch.testing.assert_close(actual, expected, rtol=1e-9, atol=1e-10)
    elif is_dataclass(actual):
        assert [item.name for item in fields(actual)] == [item.name for item in fields(expected)]
        for item in fields(actual):
            assert_tree_close(getattr(actual, item.name), getattr(expected, item.name))
    elif isinstance(actual, Mapping):
        assert actual.keys() == expected.keys()
        for key in actual:
            assert_tree_close(actual[key], expected[key])
    else:
        assert actual == expected


def dynamic_path():
    generator = torch.Generator().manual_seed(930)
    result = []
    for _ in range(5):
        source = torch.randn(2, 2, 4, 3, generator=generator, dtype=torch.float64)
        routing = torch.randn(2, 2, 3, 4, generator=generator, dtype=torch.float64).softmax(-1)
        gradient = torch.randn(2, 2, 3, 3, generator=generator, dtype=torch.float64)
        post = torch.einsum("bhqk,bhkd->bhqd", routing, source)
        result.append(SiteObservation(source, gradient, RoutingState("dynamic", routing), post))
    return result


def packed(points):
    return SiteObservation(
        torch.cat([point.module_input for point in points]),
        torch.cat([point.post_gradient for point in points]),
        RoutingState("dynamic", torch.cat([point.routing_state.value for point in points])),
        torch.cat([point.aggregation_output for point in points]),
    )


@pytest.mark.parametrize("mode", ["full_transition", "module_input_only"])
@pytest.mark.parametrize("representation", ["routing_weighted", "original"])
@pytest.mark.parametrize("orders", [(2.,), (0., 1., 2., 3., float("inf"))])
@pytest.mark.parametrize("chunk_size", [1, 3])
def test_state_strategies_and_chunk_parity(mode, representation, orders, chunk_size):
    points = dynamic_path()
    options = dict(mode=mode, pre_aggregation_field=representation,
                   renyi_spec=RenyiSpec(orders=orders), track_components=True,
                   validate_closure=mode == "full_transition")
    states = []
    for cls, chunk in ((StreamingFieldState, 1), (StreamingFieldState, chunk_size),
                       (FactorizedAttentionPathState, chunk_size)):
        state = cls(**options)
        for start in range(0, len(points), chunk):
            batch = points[start:start + chunk]
            state.observe_batch(packed(batch), path_points=len(batch), sample_count=2)
        states.append(state.final_state())
    for actual in states[1:]:
        for key in ("aggregated_attribution", "pre_l1", "source_l2_norm_sum", "pre_l2_sq", "field_terms", "source_l2_terms", "source_measure"):
            assert_tree_close(getattr(actual, key), getattr(states[0], key))


def test_factorized_storage_does_not_retain_full_field():
    state = FactorizedAttentionPathState(source_chunk_size=1)
    for point in dynamic_path():
        state.observe(point)
    reconstructed_widths = []
    reconstruct = state._reconstruct_source_chunk
    def record_chunk(start, stop):
        reconstructed_widths.append(stop - start)
        return reconstruct(start, stop)
    state._reconstruct_source_chunk = record_chunk
    result = state.final_state()
    assert result.attribution_field is None
    assert state.source_chunk_size == 1
    assert all(factor.module_input_delta.ndim == 5 and factor.routing_delta.ndim == 5
               for factor in state.transition_factors)
    assert state.retained_factor_numel() > 0
    assert reconstructed_widths and max(reconstructed_widths) == 1


def test_consumer_capability_errors_and_reset():
    selection = StrategySelection("many_site_reconstruction", "many_site_reconstruction", "dynamic", "test")
    with pytest.raises(ValueError, match="Materialized"):
        AccumulationConsumer(selection, {"return_edge": True})
    with pytest.raises(ValueError, match="resolved"):
        AccumulationConsumer(replace(selection, resolved="auto"), {})
    with pytest.raises(ValueError, match="bounded"):
        AccumulationConsumer(replace(selection, backend="fixed"), {})
    with pytest.raises(ValueError, match="sample-preserving"):
        AccumulationConsumer(selection, {"batch_is_time": True})
    with pytest.raises(ValueError, match="compile_stats"):
        AccumulationConsumer(selection, {"compile_stats": True})
    consumer = AccumulationConsumer(selection, {})
    for point in dynamic_path():
        consumer.observe_site(point)
    assert consumer.final_state().attribution_field is None
    consumer.reset()
    assert not consumer._state.transition_factors


def test_auto_selection_groups_sites_and_records_resolution():
    from interpret.sites import AttentionAttributionSite, SiteSpec, TensorBinding

    def site(name, token_config, schedule="shared"):
        return AttentionAttributionSite(
            SiteSpec(name, "source", schedule, (TensorBinding("input", nn.Identity()),)),
            module_input_key="input", module_output_key="post", routing_key="routing",
            output_tokens=OutputTokenSpec.from_config(token_config),
        )
    last = {"mode": "indices", "indices": [-1]}
    first, second = site("first", last), site("second", last)
    configs = {"first": {}, "second": {}}
    consumers = create_consumers([first, second], configs, path_intervals=1)
    assert all(item.selection.requested == "auto" and item.selection.resolved == "many_site_reconstruction"
               for item in consumers.values())
    consumers = create_consumers([first, second], configs, path_intervals=2)
    assert all(item.selection.resolved == "streaming_field" for item in consumers.values())
    all_tokens = site("all", {"mode": "all"}, "other")
    consumers = create_consumers([first, all_tokens], {"first": {}, "all": {}}, path_intervals=100)
    assert consumers["first"].selection.resolved == "streaming_field"
    assert consumers["all"].selection.resolved == "many_site_reconstruction"
    consumers = create_consumers([all_tokens], {"all": {"return_edge": True}}, path_intervals=1)
    assert consumers["all"].selection.resolved == "streaming_field"
    with pytest.raises(ValueError, match="Unsupported accumulation"):
        create_consumers([first], {"first": {}}, path_intervals=1, strategy="guess")


def test_strategy_manifest_rejects_overwrite(tmp_path):
    from interpret.results import write_strategy_manifest
    selection = StrategySelection("auto", "streaming_field", "fixed", "fixed backend")
    path = tmp_path / "strategies.json"
    write_strategy_manifest({"fixed": selection}, path)
    before = path.read_bytes()
    write_strategy_manifest({"fixed": selection}, path)
    with pytest.raises(ValueError, match="changed"):
        write_strategy_manifest({"fixed": replace(selection, requested="streaming_field")}, path)
    assert path.read_bytes() == before
