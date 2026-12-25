"""Explicit local -> sample -> population reduction and aligned layer operations."""

from dataclasses import replace
from typing import Iterable

import torch

from .reduction_kernel import ReductionContext, ReductionSpec, _reduce_feature_metrics_subset
from .contracts import AggregateResult, LocalResult, PerSampleResult, ReductionPolicy


_DIAGNOSTICS = {
    "reduction_l1_mass": "effective_reduction_mass",
    "reduction_signed_mass": "effective_signed_mass",
    "audit_pre_l1_mass": "pre_l1_mass",
    "audit_pre_l2_energy": "pre_l2_energy",
    "audit_post_l2_energy": "post_l2_energy",
    "audit_active_local_count": "active_local_count",
    "audit_degenerate_local_count": "degenerate_local_count",
}


def reduce_locals(local: LocalResult, spec: ReductionSpec | None = None) -> dict[str, PerSampleResult]:
    if not isinstance(local, LocalResult):
        raise TypeError("reduce_locals requires a LocalResult")
    spec = ReductionSpec() if spec is None else spec
    if spec.sample_reduction != "mean":
        raise ValueError("Only arithmetic sample means are supported")
    context = ReductionContext.from_weights(
        signed_sum=local.local_signed_mass, l1_weight=local.local_output_importance,
        active=local.active, sample_dim=local.sample_dim,
    )
    masks = {} if spec.token_partition is None else spec.token_partition.masks(context)
    if masks and local.site.token_scope != "all":
        raise ValueError("Cannot repartition an already scoped site")
    output = {}
    for scope, mask in [(local.site.token_scope, None), *masks.items()]:
        # Shared kernel owns the verified arithmetic; no current-runtime adapter.
        kernel_metrics = dict(local.metrics)
        kernel_metrics.update({
            "pre_l1": local.moments.get("pre_l1"),
            "pre_l2_sq": local.moments.get("pre_l2_sq"),
            "post_l2_sq": local.moments.get("post_l2_sq"),
            "_transition_diagnostics": local.transition_diagnostics,
        })
        native = _reduce_feature_metrics_subset(
            kernel_metrics, spec, context, subset_mask=mask,
            include_transition_diagnostics=mask is None,
        )
        metrics = dict(native.values)
        metrics["signed_attribution_mass"] = metrics.pop("S")
        metrics["output_importance"] = native.diagnostics["audit_post_l1_mass"]
        diagnostics = {
            _DIAGNOSTICS.get(key, key): value for key, value in native.diagnostics.items()
            if key not in {"audit_post_l1_mass", "attribution_weight_L1_sum", "attribution_weight_effective_n"}
        }
        output[scope] = PerSampleResult(
            site=replace(local.site, token_scope=scope), provenance=local.provenance,
            reduction=ReductionPolicy(spec.mode.value, spec.zero_mass, spec.strict),
            sample_ids=local.sample_ids, metrics=metrics, diagnostics=diagnostics,
        )
    return output


def concatenate_samples(chunks: Iterable[PerSampleResult]) -> PerSampleResult:
    chunks = tuple(chunks)
    if not chunks or any(not isinstance(chunk, PerSampleResult) for chunk in chunks):
        raise TypeError("Expected non-empty per-sample chunks")
    first = chunks[0]
    for chunk in chunks[1:]:
        if (chunk.site != first.site or chunk.provenance != first.provenance
                or chunk.reduction != first.reduction
                or set(chunk.metrics) != set(first.metrics)
                or set(chunk.diagnostics) != set(first.diagnostics)):
            raise ValueError("Chunk identities, protocol, reduction, or fields disagree")
        for family in ("metrics", "diagnostics"):
            for key, value in getattr(first, family).items():
                other = getattr(chunk, family)[key]
                if other.device != value.device or other.dtype != value.dtype:
                    raise ValueError("Chunk tensor devices or dtypes disagree")
    return replace(
        first, sample_ids=tuple(item for chunk in chunks for item in chunk.sample_ids),
        metrics={key: torch.cat([chunk.metrics[key] for chunk in chunks]) for key in first.metrics},
        diagnostics={key: torch.cat([chunk.diagnostics[key] for chunk in chunks]) for key in first.diagnostics},
    )


def aggregate_samples(samples: PerSampleResult) -> AggregateResult:
    if not isinstance(samples, PerSampleResult):
        raise TypeError("aggregate_samples requires a PerSampleResult")
    return AggregateResult(
        site=samples.site, provenance=samples.provenance, reduction=samples.reduction,
        sample_ids=samples.sample_ids,
        metrics={key: float(value.to(torch.float64).mean().item()) for key, value in samples.metrics.items()},
        diagnostics={key: float(value.to(torch.float64).mean().item()) for key, value in samples.diagnostics.items()},
    )


def combine_layers(layers: Iterable[PerSampleResult], *, operation: str,
                   site_id: str) -> PerSampleResult:
    layers = tuple(layers)
    if len(layers) < 2 or any(not isinstance(layer, PerSampleResult) for layer in layers):
        raise TypeError("Expected at least two per-sample layers")
    if operation not in {"mean", "sum"}:
        raise ValueError("Layer operation must be mean or sum")
    first = layers[0]
    if any(layer.site.layer is None for layer in layers) or len({layer.site.layer for layer in layers}) != len(layers):
        raise ValueError("Layers must have distinct, explicit layer indices")
    for layer in layers:
        if (layer.sample_ids != first.sample_ids or layer.provenance != first.provenance
                or layer.reduction != first.reduction or layer.site.module != first.site.module
                or layer.site.token_scope != first.site.token_scope
                or set(layer.metrics) != set(first.metrics)):
            raise ValueError("Layer sample alignment, protocol, scope, or fields disagree")
    values = {}
    for key in first.metrics:
        tensors = [layer.metrics[key] for layer in layers]
        if any(value.dtype != tensors[0].dtype or value.device != tensors[0].device for value in tensors):
            raise ValueError("Layer tensor devices or dtypes disagree")
        stack = torch.stack(tensors)
        values[key] = stack.mean(dim=0) if operation == "mean" else stack.sum(dim=0)
    # Counts, cancellation ratios and error audits have no generic layer algebra.
    return replace(
        first, site=replace(first.site, site_id=site_id, layer=None), metrics=values,
        reduction=replace(first.reduction, layer_operation=operation,
                          constituent_sites=tuple(layer.site.site_id for layer in layers)),
        diagnostics={},
    )
