"""Main-package identity and independent execution acceptance."""

import json
from pathlib import Path
import subprocess
import sys


def test_public_api_executes_without_legacy_or_experiment_imports(tmp_path):
    script = r"""
import importlib.abc
import json
import sys
from pathlib import Path

class RejectLegacy(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        forbidden = (
            "interpret.runtime", "interpret.runtime_v2", "interpret.compat", "interpret.shadow",
            "interpret._legacy_snapshot", "interpret.geometry_compat", "interpret.layer_property",
            "interpret.attributor", "interpret.attribution_geometry",
            "surrogate_models", "adv_exp_excecute", "grokking", "torchmetrics",
        )
        if any(fullname == name or fullname.startswith(name + ".") for name in forbidden):
            raise AssertionError("Main package imported compatibility/experiment: " + fullname)

sys.meta_path.insert(0, RejectLegacy())
import torch
import interpret
from interpret import (
    SiteSpec, TensorBinding, FixedRoutingAttributionSite, SiteIdentity, Provenance,
    create_consumers, run_endpoint_path, reduce_locals, aggregate_samples,
    write_measurement_results, read_measurement_samples,
)
from interpret.routing_provider import FixedRoutingProvider

model = torch.nn.Linear(3, 2, bias=False)
with torch.no_grad():
    model.weight.copy_(torch.tensor([[1., -2., 3.], [2., 1., -1.]]))
model.train()
site = FixedRoutingAttributionSite(
    SiteSpec("linear", "input", "linear", (
        TensorBinding("input", model, side="input", selector=(0,)),
        TensorBinding("output", model, gradient=True),
    )),
    module_input_key="input", module_output_key="output",
    routing_provider=FixedRoutingProvider(model, "linear", {}, "linear"),
)
x = torch.tensor([[1., 2., 4.], [2., -1., 3.], [3., 1., -2.]])
path = torch.stack((torch.zeros_like(x), x * 0.4, x))
consumers = create_consumers([site], {"linear": {}}, path_intervals=4, strategy="auto")
latest = run_endpoint_path(
    model, path, sites=[site], consumers=consumers,
    score_fn=lambda output, count, samples: output.sum(-1), n_steps=2, stream_batch_size=2,
)
assert model.training
assert isinstance(latest["linear"], interpret.ModuleObservation)
assert all(parameter.grad is None for parameter in model.parameters())
local = consumers["linear"].local_result(
    site=SiteIdentity("linear", "linear", 0),
    provenance=Provenance("sum_output", "endpoint_transition", "full_transition",
                          "routing_weighted", "explicit"),
    sample_ids=("s2", "s0", "s1"),
)
samples = reduce_locals(local)["all"]
# For a linear sum objective, signed attribution is exactly sum_j W_ij*x_j.
torch.testing.assert_close(samples.metrics["signed_attribution_mass"], model(x).sum(-1))
torch.testing.assert_close(samples.metrics["V_A"], samples.metrics["H2_S"] - samples.metrics["H2_A"])
torch.testing.assert_close(samples.metrics["V_A"], samples.metrics["V_A_geo"] + samples.metrics["V_A_alg"])
aggregate = aggregate_samples(samples)
output = Path(sys.argv[1]) / "measurement.json"
write_measurement_results(samples, aggregate, output)
restored, _ = read_measurement_samples(output)
assert restored.sample_ids == ("s2", "s0", "s1")
assert restored.provenance.schema_version == "interpret.runtime_v2.1"
assert interpret.CaptureSession.__module__ == "interpret.capture"
assert interpret.run_endpoint_path.__module__ == "interpret.execution"
assert interpret.reduce_locals.__module__ == "interpret.reduction"
assert not hasattr(interpret, "runtime")
print(json.dumps({"pass": True, "schema": restored.provenance.schema_version}))
"""
    result = subprocess.run(
        [sys.executable, "-c", script, str(tmp_path)],
        cwd=Path(__file__).resolve().parents[1], text=True, capture_output=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert json.loads(result.stdout)["pass"]


def test_old_implementation_is_absent():
    root = Path(__file__).resolve().parent
    for relative in ("runtime", "runtime_v2", "_legacy_snapshot", "tests/frozen", "attributor.py",
                     "attribution_geometry.py", "data_models.py", "geometry_compat.py",
                     "geometry_core.py", "compat.py", "shadow.py"):
        assert not (root / relative).exists(), relative
    import interpret
    for name in ("IGAttributor", "ConductanceCache", "QuadratureAttentionVergenceMetric"):
        assert not hasattr(interpret, name)
