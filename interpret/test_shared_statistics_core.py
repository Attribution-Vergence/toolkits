"""Independent numeric acceptance, without retaining executable old implementations."""
import json
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from interpret.core.contracts import RenyiSpec
from interpret.core.fields import (build_source_measure, finalize_pre_aggregation_field,
                                   integrate_source_measure, compute_pre_statistics)
from interpret import (FieldLayout, FinalAttributionState, Provenance, SiteIdentity,
                               compute_local_statistics, reduce_locals)
from interpret.reduction_kernel import ReductionSpec

REFERENCE = json.loads((Path(__file__).parent / "tests/data/statistics_reference.json").read_text())


def make_state(dtype=torch.float64, representation="routing_weighted", scale=1.0):
    field = torch.tensor([[[[1., -2.], [3., 4.], [-1., 2.]],
                           [[2., -2.], [-2., 2.], [0., 0.]]]], dtype=dtype) * scale
    layout = FieldLayout(1, 1, 1)
    measure = build_source_measure(torch.tensor([[[1., 2., 3.], [1., 1., 1.]]], dtype=dtype),
                                   torch.ones((1, 2, 3), dtype=torch.bool), layout)
    field, measure = finalize_pre_aggregation_field(field, measure, layout, representation)
    return FinalAttributionState.from_moments(
        attribution_field=field, aggregated_attribution=integrate_source_measure(field, measure, layout),
        pre_l1=compute_pre_statistics(field, layout, measure)[0],
        source_l2_norm_sum=compute_pre_statistics(field, layout, measure)[1],
        pre_l2_sq=compute_pre_statistics(field, layout, measure)[2],
        layout=layout, renyi_spec=RenyiSpec((0., 1., 2., 3., float("inf"))),
        source_measure=measure, pre_aggregation_field=representation,
    )


def local(state):
    return compute_local_statistics(
        state, site=SiteIdentity("probe", "attention", 0), sample_ids=("s0",),
        provenance=Provenance("audit_score", "endpoint_transition", "full_transition",
                              state.pre_aggregation_field, "explicit", state.renyi_orders))


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64])
@pytest.mark.parametrize("representation", ["original", "routing_weighted"])
@pytest.mark.parametrize("mode", ["post_l1", "post_signed_abs", "uniform"])
def test_statistics_and_reduction_match_recorded_reference(dtype, representation, mode):
    actual = local(make_state(dtype, representation))
    expected = REFERENCE["cases"][f"{dtype}/{representation}"]
    for key, value in actual.metrics.items():
        torch.testing.assert_close(value, torch.tensor(expected["local"][key], dtype=value.dtype), rtol=0, atol=0)
    assert not actual.active[0, 1]
    spec = ReductionSpec.from_config({"mode": mode, "token_partition": {
        "token_dim": -1, "strategy": "explicit", "groups": {"last": [-1]}}})
    for scope, samples in reduce_locals(actual, spec).items():
        prefix = "" if scope == "all" else "token_group.last."
        reference = expected["scopes"][mode]
        for key, value in samples.metrics.items():
            if key == "output_importance":
                recorded = reference["diagnostics"][prefix + "audit_post_l1_mass"]
            else:
                recorded = reference["metrics"][prefix + ("S" if key == "signed_attribution_mass" else key)]
            torch.testing.assert_close(value, torch.tensor(recorded, dtype=value.dtype), rtol=0, atol=0)


@pytest.mark.parametrize("scale", [0., 1e-20, 1e20])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_extreme_scale_statistics_remain_finite_and_preserve_identities(scale, dtype):
    result = local(make_state(dtype=dtype, scale=scale))
    assert all(torch.isfinite(value).all() for value in result.metrics.values())
    torch.testing.assert_close(result.metrics["V_A"], result.metrics["H2_S"] - result.metrics["H2_A"])
    torch.testing.assert_close(result.metrics["V_A"], result.metrics["V_A_geo"] + result.metrics["V_A_alg"])
    if scale == 0:
        assert not result.active.any()


def test_canonical_contract_rejects_inconsistent_shapes():
    state = make_state()
    with pytest.raises(ValueError, match="shapes"):
        replace(state, pre_l1=state.pre_l1[..., :1])
