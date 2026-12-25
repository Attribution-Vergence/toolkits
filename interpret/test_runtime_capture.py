import random
from dataclasses import replace

import numpy as np
import pytest
import torch
from torch import nn

from interpret.layer_property import ConfigLayerAttributionProperty
from interpret import CaptureSession, RoutingCoefficients, SiteSpec, TensorBinding, run_endpoint_path
from interpret.sites import FixedRoutingAttributionSite


def fixed_property(module, name="projection", **config):
    return ConfigLayerAttributionProperty(layer_module=module, name=name,
                                         operator_type="linear", **config)


class RoutingProbe(nn.Module):
    def __init__(self):
        super().__init__()
        self.captured_output = None

    def forward(self, value):
        self.captured_output = value.detach() if getattr(self, "_interpret_capture_enabled", True) else None
        return value


class DynamicModule(nn.Module):
    def __init__(self, packed=False, sequence_first=False):
        super().__init__()
        self.batch_first = not sequence_first
        self.packed = packed
        self.value_proxy = nn.Identity()
        self.routing_proxy = RoutingProbe()
        self.attention_output_proxy = nn.Identity()

    def forward(self, value):
        batch, length, width = value.shape
        raw = value.transpose(0, 1) if not self.batch_first else value
        raw = raw if self.packed else raw.reshape(batch, length, 2, width // 2).permute(0, 2, 1, 3)
        source = self.value_proxy(raw)
        if self.packed:
            source = source.transpose(0, 1) if not self.batch_first else source
            source = source.reshape(batch, length, 2, width // 2).permute(0, 2, 1, 3)
        coefficients = self.routing_proxy(source.mean(-1).unsqueeze(2).expand(-1, -1, length, -1).softmax(-1))
        output = torch.einsum("bhqk,bhkd->bhqd", coefficients, source)
        return self.attention_output_proxy(output)


def dynamic_property(module, **config):
    return ConfigLayerAttributionProperty(layer_module=module, name="dynamic", operator_type="attention",
                                         routing_proxy=module.routing_proxy, **config)


def test_factory_never_reads_metric_or_attributor_normalizer():
    class NoMetricProperty(ConfigLayerAttributionProperty):
        @property
        def metric(self):
            raise AssertionError("Site construction must not read a metric")
    module = nn.Linear(3, 2)
    prop = NoMetricProperty(layer_module=module, name="linear", operator_type="linear")
    from interpret import site_from_property
    site = site_from_property(prop)
    with CaptureSession(module, [site]) as session:
        observation = session.measure(torch.randn(2, 3), lambda output: output.sum(-1))["linear"]
    assert observation.module_input.shape == (2, 3)
    assert observation.module_output.shape == (2, 2)
    torch.testing.assert_close(observation.post_gradient, torch.ones(2, 2))
    with pytest.raises(TypeError):
        prop.create_attribution_site("typo")


@pytest.mark.parametrize("packed,sequence_first", [(False, False), (True, False), (True, True)])
def test_dynamic_layouts_preserve_sources_and_output_selection(packed, sequence_first):
    module = DynamicModule(packed, sequence_first)
    prop = dynamic_property(module, attribution_tokens={"mode": "indices", "indices": [-1]})
    site = prop.create_attribution_site()
    inputs = torch.randn(2, 4, 6)
    with CaptureSession(module, [site]) as session:
        observation = session.measure(inputs, lambda output: output.sum((1, 2, 3)))["dynamic"]
    assert observation.module_input.shape == (2, 2, 4, 3)
    assert observation.module_output.shape == (2, 2, 1, 3)
    assert observation.routing_coefficients.value.shape == (2, 2, 1, 4)
    torch.testing.assert_close(observation.post_gradient, torch.ones_like(observation.module_output))


def test_shared_capture_and_unused_output_gradient():
    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.used = nn.Linear(3, 2)
            self.unused = nn.Linear(3, 2)
        def forward(self, value):
            self.unused(value)
            return self.used(value)
    model = Model()
    first = fixed_property(model.used, "first").create_attribution_site()
    second = FixedRoutingAttributionSite(
        replace(first.spec, name="second"), module_input_key=first.module_input_key,
        module_output_key=first.module_output_key, routing_provider=first.routing_provider,
    )
    unused = fixed_property(model.unused, "unused").create_attribution_site()
    with CaptureSession(model, [first, second, unused]) as session:
        assert len(session.bindings) == 4
        observations = session.measure(torch.randn(2, 3), lambda output: output.sum(-1))
    torch.testing.assert_close(observations["first"].post_gradient, observations["second"].post_gradient)
    assert observations["unused"].post_gradient.eq(0).all()


def test_rng_mixed_modes_parameter_grads_and_proxy_state_are_restored_on_error():
    class Proxy(nn.Identity):
        def __init__(self):
            super().__init__()
            self.captured_output = torch.tensor([123.])
            self.value_buffer = self.captured_output
        def forward(self, value):
            self.captured_output = value
            self.value_buffer = value
            random.random()
            np.random.random()
            torch.rand(3)
            return value
    model = nn.Sequential(Proxy(), nn.Linear(3, 2))
    model.train()
    model[1].eval()
    sentinel = model[0].captured_output
    for parameter in model.parameters():
        parameter.grad = torch.ones_like(parameter)
    before = (random.getstate(), np.random.get_state(), torch.get_rng_state())
    inputs = torch.ones(2, 3)
    site = fixed_property(model[1]).create_attribution_site()
    original_modes = [module.training for module in model.modules()]
    with pytest.raises(RuntimeError, match="objective failure"):
        with CaptureSession(model, [site]) as session:
            session.measure(inputs, lambda output: (_ for _ in ()).throw(RuntimeError("objective failure")))
    assert [module.training for module in model.modules()] == original_modes
    assert random.getstate() == before[0]
    after_numpy = np.random.get_state()
    assert after_numpy[0] == before[1][0] and np.array_equal(after_numpy[1], before[1][1]) and after_numpy[2:] == before[1][2:]
    torch.testing.assert_close(torch.get_rng_state(), before[2], rtol=0, atol=0)
    assert model[0].captured_output is sentinel and model[0].value_buffer is sentinel
    assert not hasattr(model[0], "_interpret_capture_enabled")
    assert not model[1]._forward_hooks and not model[1]._forward_pre_hooks
    assert all(parameter.grad.eq(1).all() for parameter in model.parameters())


def test_missing_and_repeated_capture_fail_without_hooks_leaking():
    linear = nn.Linear(3, 2)
    missing = fixed_property(nn.Linear(3, 2)).create_attribution_site()
    with pytest.raises(ValueError, match="did not execute"):
        with CaptureSession(linear, [missing]) as session:
            session.measure(torch.ones(2, 3), lambda output: output.sum(-1))
    assert not missing.spec.bindings[0].module._forward_hooks
    model = nn.Sequential(linear, linear)
    site = fixed_property(linear).create_attribution_site()
    with pytest.raises(ValueError, match="more than once"):
        with CaptureSession(model, [site]) as session:
            session.measure(torch.ones(2, 3), lambda output: output.sum(-1))
    assert not linear._forward_hooks and not linear._forward_pre_hooks


@pytest.mark.parametrize("chunk_size", [1, 2, 5])
def test_endpoint_executor_strategy_and_chunk_parity(chunk_size):
    from interpret import create_consumers
    torch.manual_seed(20)
    module = DynamicModule()
    prop = dynamic_property(module, dynamic_routing={"mode": "full_transition", "validate_closure": True})
    path = torch.stack([torch.zeros(2, 4, 6), torch.randn(2, 4, 6)])
    site = prop.create_attribution_site()
    finals = []
    for strategy, chunk in (("streaming_field", 1), ("streaming_field", chunk_size),
                            ("many_site_reconstruction", chunk_size)):
        consumer = create_consumers([site], {prop.name: prop._config}, path_intervals=3, strategy=strategy)[prop.name]
        latest = run_endpoint_path(module, path, sites=[site], consumers={prop.name: consumer},
                                  score_fn=lambda output, count, samples: output.sum((1, 2, 3)),
                                  n_steps=3, stream_batch_size=chunk)
        finals.append(consumer.final_state())
        assert latest[prop.name].module_input.shape[0] == 2
    for actual in finals[1:]:
        for key in ("aggregated_attribution", "pre_l1", "source_l2_norm_sum", "pre_l2_sq"):
            torch.testing.assert_close(getattr(actual, key), getattr(finals[0], key), rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("module,shape,operator", [
    (nn.Linear(3, 2), (2, 4, 3), "linear"),
    (nn.Conv2d(2, 2, 3, padding=1, groups=2), (2, 2, 4, 4), "conv2d"),
    (nn.AdaptiveAvgPool2d(1), (2, 2, 4, 4), "global_average_pooling"),
])
def test_fixed_backend_capture_does_not_cache_stale_shapes_or_weights(module, shape, operator):
    prop = ConfigLayerAttributionProperty(layer_module=module, name="fixed", operator_type=operator)
    site = prop.create_attribution_site()
    with CaptureSession(module, [site]) as session:
        observation = session.measure(torch.randn(shape), lambda output: output.flatten(1).sum(-1))["fixed"]
    assert observation.module_input.shape == shape
    torch.testing.assert_close(observation.post_gradient, torch.ones_like(observation.module_output))
    assert observation.routing_coefficients.kind == "fixed"


def test_residual_input_is_two_fibers_not_model_input_positions():
    class ResidualAddProbe(nn.Module):
        def forward(self, stream, update):
            return stream + update
    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.merge = ResidualAddProbe()
        def forward(self, value):
            return self.merge(value, value.square())
    model = Model()
    prop = ConfigLayerAttributionProperty(layer_module=model.merge, name="merge", operator_type="residual_add")
    with CaptureSession(model, [prop.create_attribution_site()]) as session:
        observation = session.measure(torch.randn(2, 4, 3), lambda output: output.sum((1, 2)))["merge"]
    assert observation.module_input.shape == (2, 4, 3, 2)
    torch.testing.assert_close(observation.module_input.sum(-1), observation.module_output)


def test_successful_measurement_restores_rng_modes_and_existing_hooks():
    class RandomObjective(nn.Linear):
        def forward(self, value):
            random.random()
            np.random.random()
            torch.rand(3)
            return super().forward(value)
    module = RandomObjective(3, 2).train()
    marker = []
    handle = module.register_forward_hook(lambda *args: marker.append(True))
    site = fixed_property(module).create_attribution_site()
    before = (random.getstate(), np.random.get_state(), torch.get_rng_state())
    try:
        with CaptureSession(module, [site]) as session:
            session.measure(torch.ones(2, 3), lambda output: output.sum(-1))
        assert module.training
        assert len(module._forward_hooks) == 1 and len(marker) == 1
        assert random.getstate() == before[0]
        numpy_after = np.random.get_state()
        assert np.array_equal(numpy_after[1], before[1][1]) and numpy_after[2:] == before[1][2:]
        torch.testing.assert_close(torch.get_rng_state(), before[2], rtol=0, atol=0)
    finally:
        handle.remove()


def test_explicit_keyword_input_and_structured_output_bindings():
    class KeywordModule(nn.Module):
        def forward(self, *, values):
            return {"post": values * 2, "aux": values.sum(-1)}
    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.node = KeywordModule()
        def forward(self, value):
            return self.node(values=value)["post"]
    model = Model()
    spec = SiteSpec("keyword", "input", "keyword", (
        TensorBinding("input", model.node, side="input", argument="values"),
        TensorBinding("post", model.node, selector=("post",), gradient=True),
    ))
    site = FixedRoutingAttributionSite(
        spec, module_input_key="input", module_output_key="post",
        routing_provider=lambda source, post: RoutingCoefficients("fixed", torch.eye(3) * 2, "keyword"),
    )
    with CaptureSession(model, [site]) as session:
        observation = session.measure(torch.ones(2, 3), lambda output: output.sum(-1))["keyword"]
    torch.testing.assert_close(observation.module_output, observation.module_input * 2)
    torch.testing.assert_close(observation.post_gradient, torch.ones(2, 3))


@pytest.mark.parametrize("operator,shape", [("linear", (2, 4, 3)), ("conv2d", (2, 2, 4, 4)), ("global_average_pooling", (2, 2, 4, 4))])
def test_fixed_endpoint_chunk_parity(operator, shape):
    from interpret import create_consumers
    torch.manual_seed(83)
    module = (nn.Linear(3, 2) if operator == "linear" else
              nn.Conv2d(2, 2, 3, padding=1, groups=2) if operator == "conv2d" else nn.AdaptiveAvgPool2d(1))
    prop = ConfigLayerAttributionProperty(layer_module=module, name="fixed", operator_type=operator)
    site = prop.create_attribution_site()
    path = torch.stack((torch.zeros(shape), torch.randn(shape)))
    finals = []
    for chunk in (1, 2):
        consumer = create_consumers([site], {prop.name: prop._config}, path_intervals=3)[prop.name]
        run_endpoint_path(module, path, sites=[site], consumers={prop.name: consumer},
                          score_fn=lambda output, count, samples: output.flatten(1).square().sum(-1),
                          n_steps=3, stream_batch_size=chunk)
        finals.append(consumer.final_state())
    for key in ("aggregated_attribution", "pre_l1", "source_l2_norm_sum", "pre_l2_sq"):
        torch.testing.assert_close(getattr(finals[0], key), getattr(finals[1], key), rtol=1e-6, atol=1e-6)


def test_factory_rejects_incomplete_dynamic_probe_and_unknown_layout():
    module = DynamicModule()
    del module.attention_output_proxy
    with pytest.raises(ValueError, match="requires source/output/routing"):
        dynamic_property(module).create_attribution_site()
    with pytest.raises(ValueError, match="Unknown capture layout"):
        fixed_property(nn.Linear(3, 2), capture_layout={"guess_batch_size": True}).create_attribution_site()


def test_entry_failure_cleans_session_and_allows_reuse(monkeypatch):
    module = nn.Linear(3, 2).train()
    site = fixed_property(module).create_attribution_site()
    session = CaptureSession(module, [site])
    with monkeypatch.context() as patch:
        def fail_rng():
            raise RuntimeError("RNG unavailable")
        patch.setattr(torch, "get_rng_state", fail_rng)
        with pytest.raises(RuntimeError, match="RNG unavailable"):
            with session:
                pytest.fail("Session entry must fail")
    assert module.training and not session._entered
    assert not module._forward_hooks and not module._forward_pre_hooks
    with session:
        result = session.measure(torch.ones(2, 3), lambda output: output.sum(-1))
    assert result[site.name].module_output.shape == (2, 2)


def test_declared_sample_axis_is_validated_not_guessed():
    module = nn.Linear(3, 2)
    site = fixed_property(module, capture_layout={"module_input_batch_dim": 1}).create_attribution_site()
    with pytest.raises(ValueError, match="declared sample axis does not match"):
        with CaptureSession(module, [site]) as session:
            session.measure(torch.ones(2, 3), lambda output: output.sum(-1))
    assert not module._forward_hooks and not module._forward_pre_hooks


def test_gradient_binding_rejects_hook_created_tensor():
    with pytest.raises(ValueError, match="original tensor"):
        TensorBinding("post", nn.Linear(3, 2), gradient=True,
                      transform=lambda output: output.flatten(1))
