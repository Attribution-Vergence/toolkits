"""Numerical parity tests for OpenCLIP residual instrumentation."""

import copy

import pytest
import torch

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "runtime/generation/sources_root"))
try:
    from surrogate_models.models_code.modeling_open_clip import instrument_open_clip_residuals
finally:
    sys.path.pop(0)


def _assert_forward_and_gradient_parity(reference, instrumented, x):
    x_reference = x.detach().clone().requires_grad_(True)
    x_instrumented = x.detach().clone().requires_grad_(True)

    reference_output = reference(x_reference)
    instrumented_output = instrumented(x_instrumented)
    torch.testing.assert_close(instrumented_output, reference_output)

    reference_output.sum().backward()
    instrumented_output.sum().backward()
    torch.testing.assert_close(x_instrumented.grad, x_reference.grad)


def test_timm_convnext_residual_instrumentation_preserves_numerics():
    convnext = pytest.importorskip("timm.models.convnext")
    torch.manual_seed(7)
    reference = convnext.ConvNeXtBlock(
        in_chs=4,
        kernel_size=3,
        mlp_ratio=2,
        drop_path=0.0,
    ).eval()
    instrumented = copy.deepcopy(reference).eval()
    state_keys = tuple(instrumented.state_dict())

    report = instrument_open_clip_residuals(instrumented)

    assert report.convnext_blocks == 1
    assert report.modified_resnet_blocks == 0
    assert hasattr(instrumented, "residual_add")
    assert tuple(instrumented.state_dict()) == state_keys
    assert instrument_open_clip_residuals(instrumented).total_blocks == 0
    _assert_forward_and_gradient_parity(
        reference,
        instrumented,
        torch.randn(2, 4, 8, 8),
    )


def test_open_clip_modified_resnet_instrumentation_preserves_numerics():
    modified_resnet = pytest.importorskip("open_clip.modified_resnet")
    torch.manual_seed(11)
    reference = modified_resnet.Bottleneck(16, 4).eval()
    instrumented = copy.deepcopy(reference).eval()
    state_keys = tuple(instrumented.state_dict())

    report = instrument_open_clip_residuals(instrumented)

    assert report.modified_resnet_blocks == 1
    assert report.convnext_blocks == 0
    assert hasattr(instrumented, "residual_add")
    assert tuple(instrumented.state_dict()) == state_keys
    _assert_forward_and_gradient_parity(
        reference,
        instrumented,
        torch.randn(2, 16, 8, 8),
    )


def test_convnext_residual_probe_exposes_stream_then_update():
    convnext = pytest.importorskip("timm.models.convnext")
    block = convnext.ConvNeXtBlock(
        in_chs=4,
        kernel_size=3,
        mlp_ratio=2,
        drop_path=0.0,
    ).eval()
    instrument_open_clip_residuals(block)
    captured = {}

    def capture_inputs(_module, args):
        captured["stream"], captured["update"] = args

    handle = block.residual_add.register_forward_pre_hook(capture_inputs)
    x = torch.randn(2, 4, 8, 8)
    try:
        output = block(x)
    finally:
        handle.remove()

    torch.testing.assert_close(captured["stream"], x)
    torch.testing.assert_close(output, captured["stream"] + captured["update"])
