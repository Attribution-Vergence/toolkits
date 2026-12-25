"""Acceptance checks for shared infrastructure and typed delivery boundaries."""

import json
import random
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pytest
import torch

from interpret import (
    PerSampleResult, Provenance, ReductionPolicy, SiteIdentity, aggregate_samples,
)
from interpret.accumulation import AccumulationConsumer, StrategySelection
from interpret.capture import preserve_measurement_state
from interpret.contracts import ModuleObservation, RoutingCoefficients
from interpret.results import (
    append_aggregate_csv, read_measurement_samples, write_measurement_results,
)


def samples():
    return PerSampleResult(
        SiteIdentity("mlp.0", "mlp", 0),
        Provenance("test", "endpoint_transition", "fixed_routing", "routing_weighted", "counting"),
        ReductionPolicy("post_l1", "zero", True), ("s0", "s1", "s2"),
        {"H2_S": torch.tensor([1., 2., 3.], dtype=torch.float64),
         "H2_A": torch.tensor([0., 1., 1.], dtype=torch.float64),
         "V_A": torch.tensor([1., 1., 2.], dtype=torch.float64)}, {},
    )


def test_measurement_roundtrip_and_stage_guards(tmp_path):
    batch = samples()
    aggregate = aggregate_samples(batch)
    path = tmp_path / "measurement.json"
    write_measurement_results(batch, aggregate, path, metadata={"step": 100})
    restored, metadata = read_measurement_samples(path)
    assert metadata == {"step": 100}
    assert restored.site == batch.site and restored.provenance == batch.provenance
    assert restored.sample_ids == batch.sample_ids
    for key in batch.metrics:
        torch.testing.assert_close(restored.metrics[key], batch.metrics[key], rtol=0, atol=0)
    with pytest.raises(FileExistsError):
        write_measurement_results(batch, aggregate, path)
    with pytest.raises(ValueError, match="different fields"):
        write_measurement_results(batch, replace(aggregate, metrics={}), tmp_path / "bad.json")
    with pytest.raises(ValueError, match="non-canonical"):
        replace(aggregate, metrics={"S": 1.})
    with pytest.raises(ValueError, match="finite"):
        replace(aggregate, metrics={"V_A": float("nan")})
    payload = json.loads(path.read_text())
    payload["aggregate"][0]["sample_ids"] = ["wrong"]
    invalid = tmp_path / "invalid.json"
    invalid.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="stages disagree"):
        read_measurement_samples(invalid)
    payload["schema_version"] = "historical"
    invalid.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="Unsupported"):
        read_measurement_samples(invalid)


def test_dense_append_validates_before_writing(tmp_path):
    batch = samples()
    row = {
        "schema_version": batch.provenance.schema_version, "step": 200,
        "sample_size": 3, "module": "mlp", "layer": 0, "token_scope": "all",
        "sample_prefix_hash": "fixed", "provenance_json": json.dumps(asdict(batch.provenance)),
        "reduction_json": json.dumps(asdict(batch.reduction)), "V_A": 1.5,
    }
    path = tmp_path / "dense.csv"
    append_aggregate_csv([row], path)
    original = path.read_bytes()
    for rows, message in (([row], "Duplicate"),
                          ([{**row, "step": 400, "sample_prefix_hash": "changed"}], "prefix"),
                          ([{**row, "step": 400, "provenance_json": "{}"}], "protocol"),
                          ([{**row, "step": 400, "schema_version": "old"}], "schema"),
                          ([{**row, "step": 400, "provenance_json": "not JSON"}], "protocol"),
                          ([{**row, "step": 400, "V_A": "nan"}], "Non-finite"),
                          ([{**row, "step": 400, "V_A": float("inf")}], "Non-finite")):
        with pytest.raises(ValueError, match=message):
            append_aggregate_csv(rows, path)
        assert path.read_bytes() == original
    append_aggregate_csv([{**row, "step": 400}], path)
    assert len(path.read_text().splitlines()) == 3


@pytest.mark.parametrize("outputs,intervals,expected", [(1, 64, "streaming_field"),
                                                       (64, 2, "many_site_reconstruction")])
def test_auto_strategy_uses_actual_bytes(outputs, intervals, expected):
    source = torch.randn(1, 2, 64, 8)
    coefficients = torch.randn(1, 2, outputs, 64).softmax(-1)
    output = coefficients @ source
    observation = ModuleObservation(source, output, torch.randn_like(output),
                                    RoutingCoefficients("dynamic", coefficients, "test"))
    selection = StrategySelection("auto", "streaming_field", "dynamic", "provisional")
    config = {"dynamic_routing": {"source_chunk_size": 2}}
    consumer = AccumulationConsumer(selection, config, path_intervals=intervals,
                                    memory_budget_bytes=100_000_000)
    consumer.observe_site(observation)
    assert consumer.selection.resolved == expected
    assert consumer.selection.estimated_streaming_bytes > 0
    assert consumer.selection.estimated_factorized_bytes > 0
    too_small = AccumulationConsumer(selection, config, path_intervals=intervals, memory_budget_bytes=1)
    with pytest.raises(MemoryError, match="exceed"):
        too_small.observe_site(observation)
    forced = AccumulationConsumer(replace(selection, requested="streaming_field"),
                                  config, path_intervals=intervals, memory_budget_bytes=1)
    with pytest.raises(MemoryError, match="exceeds"):
        forced.observe_site(observation)


def test_measurement_context_restores_state_even_on_error():
    model = torch.nn.Sequential(torch.nn.Linear(2, 3), torch.nn.Dropout(0.5))
    model.train()
    model[0].eval()
    for param in model.parameters():
        param.grad = torch.ones_like(param)
    gradients = [param.grad for param in model.parameters()]
    rng = random.getstate(), np.random.get_state(), torch.get_rng_state()
    with pytest.raises(RuntimeError, match="injected"):
        with preserve_measurement_state(model):
            model.eval()
            model.zero_grad(set_to_none=True)
            random.random(), np.random.rand(), torch.rand(3)
            raise RuntimeError("injected")
    assert model.training and not model[0].training and model[1].training
    assert all(param.grad is grad for param, grad in zip(model.parameters(), gradients))
    assert random.getstate() == rng[0]
    actual_numpy = np.random.get_state()
    assert actual_numpy[0] == rng[1][0] and np.array_equal(actual_numpy[1], rng[1][1])
    assert actual_numpy[2:] == rng[1][2:]
    assert torch.equal(torch.get_rng_state(), rng[2])
