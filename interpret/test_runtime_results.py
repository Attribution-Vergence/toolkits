import json
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
import torch

from interpret.core.contracts import CanonicalSiteLayout, PreAggregationField, RenyiSpec
from interpret.core.fields import compute_pre_statistics
from interpret import (FinalAttributionState, Provenance, SiteIdentity,
    aggregate_samples, combine_layers, compute_local_statistics, concatenate_samples,
    reduce_locals, to_records, write_json)
from interpret.reduction_kernel import ReductionSpec


def provenance(state=None):
    return Provenance(
        objective="test_target", integration_protocol="endpoint_transition",
        transition_rule="full_transition",
        pre_aggregation_field="routing_weighted" if state is None else state.pre_aggregation_field,
        source_measure="counting" if state is None or state.source_measure is None else "explicit",
        renyi_orders=(2.0,) if state is None else state.renyi_spec.orders,
        requested_strategy="streaming_field", resolved_strategy="streaming_field",
    )


def fixture(batch=3):
    field = torch.arange(1, batch * 2 * 3 * 2 + 1, dtype=torch.float64).reshape(batch, 2, 3, 2)
    field[..., 1] *= -0.4
    layout = CanonicalSiteLayout(1, 1, 1)
    moments = compute_pre_statistics(field, layout)
    return FinalAttributionState(field, field.sum(dim=2), *moments, layout=layout)


def local(state=None):
    state = fixture() if state is None else state
    return compute_local_statistics(
        state, site=SiteIdentity("attention.0", "attention", 0),
        provenance=provenance(state), sample_ids=tuple(f"s{i}" for i in range(state.pre_l1.shape[0])),
    )


def test_raw_importance_and_signed_mass_not_active_masked():
    typed = local(fixture(1))
    typed = replace(typed, active=torch.tensor([[True, False]]),
                    local_signed_mass=torch.tensor([[0., 5.]], dtype=torch.float64),
                    local_output_importance=torch.tensor([[2., 5.]], dtype=torch.float64))
    samples = reduce_locals(typed)["all"]
    assert samples.metrics["output_importance"].item() == 7.0
    assert samples.metrics["signed_attribution_mass"].item() == 5.0
    assert samples.diagnostics["effective_reduction_mass"].item() == 2.0
    torch.testing.assert_close(samples.metrics["H2_A"], typed.metrics["H2_A"][:, 0])


def test_dimension_transform_is_per_sample_not_population():
    typed = local()
    h = torch.tensor([[0.0, 0.0], [2.0, 2.0], [4.0, 4.0]], dtype=torch.float64)
    typed = replace(typed, metrics={**typed.metrics, "H2_A": h})
    samples = reduce_locals(typed)["all"]
    aggregate = aggregate_samples(samples)
    assert aggregate.metrics["H2_A"] == 2.0
    assert aggregate.metrics["D_A"] == 7.0
    assert aggregate.metrics["D_A"] != 2 ** aggregate.metrics["H2_A"]


def test_uneven_chunks_are_not_mean_of_means():
    samples = reduce_locals(local())["all"]
    samples = replace(samples, metrics={**samples.metrics, "H2_A": torch.tensor([0., 2., 10.], dtype=torch.float64)})
    def chunk(start, end):
        return replace(samples, sample_ids=samples.sample_ids[start:end],
                       metrics={key: value[start:end] for key, value in samples.metrics.items()},
                       diagnostics={key: value[start:end] for key, value in samples.diagnostics.items()})
    left, right = chunk(0, 1), chunk(1, 3)
    merged = concatenate_samples([left, right])
    assert aggregate_samples(merged).metrics["H2_A"] == 4.0
    assert aggregate_samples(merged).n_samples == 3
    with pytest.raises(ValueError, match="Duplicate sample"):
        concatenate_samples([left, left])
    with pytest.raises(ValueError, match="disagree"):
        concatenate_samples([left, replace(right, reduction=replace(right.reduction, mode="uniform"))])


@pytest.mark.parametrize("operation,scale", [("mean", 1.5), ("sum", 3.0)])
def test_explicit_aligned_layer_operations(operation, scale):
    first = reduce_locals(local())["all"]
    second = replace(first, site=SiteIdentity("attention.1", "attention", 1),
                     metrics={key: value * 2 for key, value in first.metrics.items()})
    combined = combine_layers([first, second], operation=operation, site_id="attention.layers")
    torch.testing.assert_close(combined.metrics["V_A"], first.metrics["V_A"] * scale)
    assert combined.site.layer is None
    assert combined.reduction.layer_operation == operation
    assert not combined.diagnostics
    with pytest.raises(ValueError, match="alignment"):
        combine_layers([first, replace(second, sample_ids=tuple(reversed(second.sample_ids)))], operation=operation, site_id="combined")


def test_zero_mass_and_stage_guards():
    typed = local()
    typed = replace(typed, active=torch.zeros_like(typed.active))
    samples = reduce_locals(typed)["all"]
    assert samples.metrics["H2_A"].eq(0).all()
    assert samples.metrics["D_A"].eq(1).all()  # Existing explicit zero-policy convention.
    with pytest.raises(ValueError, match="zero attribution mass"):
        reduce_locals(typed, ReductionSpec.from_config({"zero_mass": "error"}))
    with pytest.raises(TypeError):
        aggregate_samples(typed)
    with pytest.raises(TypeError):
        reduce_locals(samples)
    with pytest.raises(ValueError, match="sample axis"):
        replace(typed, sample_dim=1)
    with pytest.raises(ValueError, match="non-finite"):
        replace(typed, local_output_importance=torch.full_like(typed.local_output_importance, float("nan")))
    with pytest.raises(ValueError, match="aliases"):
        replace(typed, metrics={**typed.metrics, "H2_A_weighted": typed.metrics["H2_A"]})
    with pytest.raises(TypeError):
        typed.metrics["V_A"] = typed.metrics["V_A"]


def test_provenance_mismatch_rejected():
    state = fixture()
    with pytest.raises(ValueError, match="provenance disagree"):
        compute_local_statistics(state, site=SiteIdentity("s", "mlp", 0),
                                 sample_ids=("s0", "s1", "s2"),
                                 provenance=replace(provenance(), source_measure="explicit"))


def test_writer_is_pure_and_refuses_overwrite():
    samples = reduce_locals(local())["all"]
    rows = to_records(samples)
    assert len(rows) == 3
    assert rows[0]["sample_id"] == "s0"
    aggregate = aggregate_samples(samples)
    assert to_records(aggregate)[0]["n_samples"] == 3
    with TemporaryDirectory() as directory:
        path = Path(directory) / "result.json"
        write_json(aggregate, path)
        assert json.loads(path.read_text())[0]["metrics"] == dict(aggregate.metrics)
        with pytest.raises(FileExistsError):
            write_json(aggregate, path)


def test_infinite_renyi_order_is_serialized_as_a_label():
    samples = reduce_locals(local(replace(fixture(), renyi_orders=RenyiSpec.from_config(["inf"]).orders)))["all"]
    assert to_records(samples)[0]["provenance"]["renyi_orders"] == [2.0, "inf"]
    json.dumps(to_records(samples), allow_nan=False)
