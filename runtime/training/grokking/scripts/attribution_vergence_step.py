"""Attribution Vergence computation for the grokking-via-lid training loop."""

from __future__ import annotations

import csv
import json
import logging
import math
import pathlib
import sys
import time
from typing import Any, Mapping

import numpy as np
import torch
import torch.nn.functional as F

from grokking.grokk_replica.datasets import AbstractDataset
from grokking.grokk_replica.grokk_model import GrokkModel
from grokking.typing.enums import Verbosity


SOURCES_ROOT = pathlib.Path(__file__).resolve().parents[5]
if str(SOURCES_ROOT) not in sys.path:
    sys.path.insert(0, str(SOURCES_ROOT))

from interpret.layer_property import ConfigLayerAttributionProperty  # noqa: E402
from interpret.reduction_kernel import ReductionSpec  # noqa: E402


default_logger = logging.getLogger(__name__)

from grokking.scripts.attribution_reporting import reported_metric_keys


def correct_margin_target(output: Any, target: torch.Tensor) -> torch.Tensor:
    predictions = output[0] if isinstance(output, tuple) else output
    logits = predictions[:, -1, :]
    target = torch.as_tensor(target, device=logits.device, dtype=torch.long)
    row = torch.arange(logits.shape[0], device=logits.device)
    correct = logits[row, target]
    incorrect_mask = F.one_hot(target, num_classes=logits.shape[-1]).bool()
    incorrect_lse = torch.logsumexp(logits.masked_fill(incorrect_mask, -float("inf")), dim=-1)
    return correct - incorrect_lse


def deterministic_split_batch(
    dataset: AbstractDataset,
    split: str,
    batch_size: int,
    offset: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    x, y, _ = deterministic_split_batch_with_ids(
        dataset=dataset,
        split=split,
        batch_size=batch_size,
        offset=offset,
    )
    return x, y


def deterministic_split_batch_with_ids(
    dataset: AbstractDataset,
    split: str,
    batch_size: int,
    offset: int,
) -> tuple[torch.Tensor, torch.Tensor, list[Any]]:
    if split == "train":
        pair_ids = dataset.train_pairs
    elif split in {"val", "test"}:
        pair_ids = dataset.val_pairs
    else:
        raise ValueError(f"Unsupported split={split!r}; expected 'train' or 'val'.")

    if not pair_ids:
        raise ValueError(f"No examples available for split={split!r}.")

    xs: list[list[int]] = []
    ys: list[int] = []
    selected_pair_ids: list[Any] = []
    for i in range(batch_size):
        pair_id = pair_ids[(offset + i) % len(pair_ids)]
        x, y, _ = dataset.fetch_example(pair_id)
        xs.append(x)
        ys.append(y)
        selected_pair_ids.append(pair_id)

    return (
        torch.tensor(xs, dtype=torch.long),
        torch.tensor(ys, dtype=torch.long),
        selected_pair_ids,
    )


def build_masked_one_hot_path(
    x: torch.Tensor,
    vocab_size: int,
    model_input_variable_positions: list[int],
    model_input_fixed_positions: list[int],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build a model-input path without constraining module source positions."""

    sequence_positions = set(range(x.shape[1]))
    variable_positions = set(model_input_variable_positions)
    fixed_positions = set(model_input_fixed_positions)
    invalid_positions = sorted((variable_positions | fixed_positions) - sequence_positions)
    if invalid_positions:
        raise ValueError(
            "Model-input path positions are outside the sequence: "
            f"{invalid_positions}; sequence length is {x.shape[1]}."
        )
    overlap = sorted(variable_positions & fixed_positions)
    if overlap:
        raise ValueError(
            "model_input_variable_positions and model_input_fixed_positions "
            f"must be disjoint; overlap={overlap}."
        )
    missing = sorted(sequence_positions - variable_positions - fixed_positions)
    if missing:
        raise ValueError(
            "Model-input path positions must partition the sequence; "
            f"unclassified positions={missing}."
        )

    inputs = F.one_hot(x, num_classes=vocab_size).to(torch.float32)
    baseline = torch.zeros_like(inputs)
    if model_input_fixed_positions:
        baseline[:, model_input_fixed_positions, :] = inputs[
            :, model_input_fixed_positions, :
        ]
    return inputs, baseline


def build_attention_property(
    model: GrokkModel,
    layer_index: int,
    av_cfg: Mapping[str, Any],
    query_mode: str = "query",
) -> ConfigLayerAttributionProperty:
    attention_block = model.transformer.transformer_blocks[layer_index].attn
    integration_protocol = str(
        av_cfg.get("integration_protocol", "endpoint_transition")
    ).lower()
    if integration_protocol != "endpoint_transition":
        raise ValueError("Typed capture requires endpoint_transition")
    if query_mode == "all":
        routing_proxy = attention_block.attn_map_all_proxy
    elif query_mode == "query":
        routing_proxy = attention_block.attn_map_proxy
    else:
        raise ValueError(
            "attention_vergence.attention_query_mode must be 'query' or 'all'."
        )
    layer_config = {
        "name": f"layer_{layer_index}_attention",
        "layer_module": attention_block,
        "capture_type": "attention_output",
        "operator_type": "attention",
        "value_proxy": attention_block.value_proxy,
        "attention_output_proxy": attention_block.attention_output_proxy,
        "routing_proxy": routing_proxy,
        "batch_dim": 0,
        # The scheduler restores [path, sample, ...] explicitly. Each dispatched
        # observation therefore keeps dataset samples on axis 0.
        "batch_is_time": False,
        "dynamic_routing": dict(av_cfg.get("dynamic_routing", {})),
    }
    if av_cfg.get("renyi") is not None:
        layer_config["renyi"] = av_cfg["renyi"]
    return ConfigLayerAttributionProperty(model, layer_config)


def build_mlp_property(
    model: GrokkModel,
    layer_index: int,
    av_cfg: Mapping[str, Any],
) -> ConfigLayerAttributionProperty:
    """Build a fixed-routing site for one block's output MLP projection."""

    mlp_projection = str(av_cfg.get("mlp_projection", "ff2")).lower()
    if mlp_projection != "ff2":
        raise ValueError(
            "attribution_vergence.mlp_projection currently supports only 'ff2'. "
            "The ff2 input is the post-GELU/dropout hidden-neuron source and its "
            "output is the residual-stream MLP update."
        )
    block = model.transformer.transformer_blocks[layer_index]
    projection = block.ff2
    layer_config = {
        "name": f"layer_{layer_index}_mlp_ff2",
        "source_name": f"layer_{layer_index}_mlp_hidden",
        "layer_module": projection,
        "capture_type": "layer_output",
        "operator_type": "linear",
        "batch_dim": 0,
        # [B, token, hidden]. The output hidden coordinate is the internal
        # feature axis; token remains available to Reduction as a local axis.
        "axis_spec": {
            "sample_dim": 0,
            "feature_dims": [-1],
        },
    }
    if av_cfg.get("renyi") is not None:
        layer_config["renyi"] = av_cfg["renyi"]
    return ConfigLayerAttributionProperty(model, layer_config)


def effective_rank_from_matrix(x: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    centered = x - x.mean(dim=0, keepdim=True)
    singular_values = torch.linalg.svdvals(centered.float())
    mass = singular_values.sum()
    if mass <= eps:
        return torch.tensor(0.0, device=x.device)
    probabilities = singular_values / mass.clamp_min(eps)
    entropy = -(probabilities * torch.log2(probabilities.clamp_min(eps))).sum()
    return torch.exp2(entropy)


def _build_piecewise_linear_path(
    baseline: torch.Tensor,
    inputs: torch.Tensor,
    segment_steps: int,
) -> torch.Tensor:
    if segment_steps < 1:
        raise ValueError("attribution_vergence.segment_steps must be at least 1.")
    alphas = torch.linspace(
        0.0,
        1.0,
        segment_steps + 1,
        device=inputs.device,
        dtype=inputs.dtype,
    )
    shape = (segment_steps + 1,) + (1,) * inputs.ndim
    return baseline.unsqueeze(0) + (
        inputs - baseline
    ).unsqueeze(0) * alphas.reshape(shape)


def _measurement_context(av_cfg, metric, *, module, layer, query_mode,
                         pair_ids, split, step, output_dir, required=True):
    from omegaconf import OmegaConf
    final = metric.final_state()
    return {
        "site_id": f"{module}.{layer}", "module": module, "layer": layer,
        "token_scope": "all" if module == "mlp" or query_mode == "all" else "last",
        "sample_ids": tuple(f"{split}:{int(item)}" for item in pair_ids),
        "provenance": {
            "objective": "correct_margin_target",
            "integration_protocol": "endpoint_transition",
            "transition_rule": str(av_cfg.get("dynamic_routing", {}).get("mode", "full_transition")) if module == "attention" else "fixed_routing",
            "pre_aggregation_field": final.pre_aggregation_field,
            "source_measure": "explicit" if final.source_measure is not None else "counting",
            "renyi_orders": final.renyi_orders,
            "requested_strategy": metric.selection.requested,
            "resolved_strategy": metric.selection.resolved,
            "config_json": json.dumps(OmegaConf.to_container(OmegaConf.create({key: av_cfg[key] for key in ("integration_protocol", "dynamic_routing", "reduction", "renyi", "pre_aggregation_field", "ig_steps", "ig_method", "segment_steps", "model_input_variable_positions", "model_input_fixed_positions", "module_source_positions") if key in av_cfg}), resolve=True), sort_keys=True),
        },
    }


def _publish_typed_sites(av_cfg, consumers, properties, *, module_layers,
                         reduction_configs, pair_ids, split, step, output_dir,
                         query_mode, latest_observations):
    from interpret import Provenance, SiteIdentity, reduce_locals, aggregate_samples
    from interpret.results import write_measurement_results, write_strategy_manifest
    import hashlib

    result = {}
    sample_hash = hashlib.sha256(json.dumps(
        [int(item) for item in pair_ids], separators=(",", ":")
    ).encode()).hexdigest()
    for prop in properties:
        module, layer = module_layers[prop.name]
        consumer = consumers[prop.name]
        context = _measurement_context(
            av_cfg, consumer, module=module, layer=layer, query_mode=query_mode,
            pair_ids=pair_ids, split=split, step=step, output_dir=output_dir,
            required=True,
        )
        local = consumer.local_result(
            site=SiteIdentity(context["site_id"], module, layer, context["token_scope"]),
            provenance=Provenance(**context["provenance"]), sample_ids=context["sample_ids"],
        )
        scopes = reduce_locals(local, ReductionSpec.from_config(reduction_configs[module]))
        observation = latest_observations[prop.name]
        source_count = (observation.module_input.shape[2] if module == "attention"
                        else observation.module_input.shape[-1])
        for scope, samples in scopes.items():
            aggregate = aggregate_samples(samples)
            metadata = {
                "step": int(step), "split": split, "sample_size": len(pair_ids),
                "sample_prefix_hash": sample_hash,
                "sample_pair_ids": [int(item) for item in pair_ids],
                "module_source_mode": "all_contextualized_positions",
                "module_source_count": int(source_count),
                "sample_offset": int(av_cfg.get("sample_offset", 0)),
                "rotate_samples_by_step": bool(av_cfg.get("rotate_samples_by_step", True)),
            }
            target = pathlib.Path(output_dir) / "attribution_vergence" / "typed" / (
                f"{split}_{module}_layer{layer}_{scope}_step{int(step):09d}.json"
            )
            write_measurement_results(samples, aggregate, target, metadata=metadata)
            if bool(av_cfg.get("save_local_moments", False)):
                audit = {"schema_version": samples.provenance.schema_version,
                         "site_id": local.site.site_id, "sample_ids": list(local.sample_ids),
                         "local_moments": {key: value.detach().cpu().tolist() for key, value in local.moments.items()},
                         "local_signed_mass": local.local_signed_mass.detach().cpu().tolist(),
                         "local_output_importance": local.local_output_importance.detach().cpu().tolist(),
                         "active": local.active.cpu().tolist()}
                audit_path = target.with_name(target.stem + "_local_audit.json")
                with audit_path.open("x", encoding="utf-8") as handle:
                    json.dump(audit, handle, allow_nan=False, sort_keys=True)
            label = f"layer{layer}" if module == "attention" else f"mlp_layer{layer}"
            prefix = f"{label}/{scope}/"
            result.update({prefix + key: value for key, value in aggregate.metrics.items()})
            result.update({prefix + key: value for key, value in aggregate.diagnostics.items()})
    write_strategy_manifest(
        {name: consumer.selection for name, consumer in consumers.items()},
        pathlib.Path(output_dir) / "attribution_vergence" / "runtime_v2_strategy_selection.json",
    )
    return result


def _prepare_capture_output(output_dir, av_cfg, capture_engine):
    """Prevent opt-in capture from appending to historical/current recordings."""
    from omegaconf import OmegaConf

    if capture_engine != "interpret":
        raise ValueError(f"Unknown capture_engine: {capture_engine}")
    root = pathlib.Path(output_dir) / "attribution_vergence"
    manifest = root / "runtime_v2_capture_config.json"
    payload = {
        "capture_engine": capture_engine,
        "capture_contract_version": "typed_delivery_v2.1",
        "config": OmegaConf.to_container(OmegaConf.create(dict(av_cfg)), resolve=True),
    }
    if manifest.exists():
        if json.loads(manifest.read_text(encoding="utf-8")) != payload:
            raise ValueError("runtime_v2 output directory has a different measurement configuration")
        return
    if root.exists() and any(root.glob("metrics*.csv")):
        raise FileExistsError("runtime_v2 capture requires a fresh measurement directory")
    root.mkdir(parents=True, exist_ok=True)
    with manifest.open("x", encoding="utf-8") as stream:
        json.dump(payload, stream, allow_nan=False, sort_keys=True, indent=2)
        stream.write("\n")


def _do_attribution_vergence_split(
    dataset: AbstractDataset,
    model: GrokkModel,
    output_dir: str | pathlib.Path,
    av_cfg: Mapping[str, Any],
    step: int,
    split: str,
    device: torch.device,
    logger: logging.Logger = default_logger,
) -> dict[str, float | int | str | bool]:
    """Compute current-interpret Attribution Vergence for one dataset split."""

    attr_batch_size = int(av_cfg.get("attr_batch_size", 64))
    rotate_samples_by_step = bool(
        av_cfg.get("rotate_samples_by_step", True)
    )
    sample_offset = int(av_cfg.get("sample_offset", 0))
    if rotate_samples_by_step:
        sample_offset += step * attr_batch_size
    raw_layer_indices = av_cfg.get("attention_layers")
    if raw_layer_indices is None:
        raw_layer_indices = [av_cfg.get("attention_layer", 0)]
    layer_indices = [int(v) for v in raw_layer_indices]
    raw_mlp_layer_indices = av_cfg.get("mlp_layers")
    mlp_layer_indices = (
        []
        if raw_mlp_layer_indices is None
        else [int(v) for v in raw_mlp_layer_indices]
    )
    query_mode = str(av_cfg.get("attention_query_mode", "query")).lower()
    if query_mode not in {"query", "all"}:
        raise ValueError(
            "attribution_vergence.attention_query_mode must be 'query' or 'all'."
        )
    legacy_position_keys = [
        key for key in ("variable_positions", "fixed_positions") if key in av_cfg
    ]
    if legacy_position_keys:
        raise ValueError(
            "Ambiguous Attribution Vergence path keys are no longer supported: "
            f"{legacy_position_keys}. Use model_input_variable_positions and "
            "model_input_fixed_positions; these configure the model-input path, "
            "not Attention module sources."
        )
    model_input_variable_positions = [
        int(v) for v in av_cfg.get("model_input_variable_positions", [0, 2])
    ]
    model_input_fixed_positions = [
        int(v) for v in av_cfg.get("model_input_fixed_positions", [1, 3])
    ]
    module_source_positions = av_cfg.get("module_source_positions", "all")
    if module_source_positions != "all":
        raise ValueError(
            "attribution_vergence.module_source_positions must be 'all'. "
            "Module sources are contextualized hidden positions and cannot inherit "
            "the model-input variable positions."
        )

    x, y, pair_ids = deterministic_split_batch_with_ids(
        dataset=dataset,
        split=split,
        batch_size=attr_batch_size,
        offset=sample_offset,
    )
    x = x.to(device)
    y = y.to(device)
    one_hot, baseline = build_masked_one_hot_path(
        x=x,
        vocab_size=dataset.n_vocab,
        model_input_variable_positions=model_input_variable_positions,
        model_input_fixed_positions=model_input_fixed_positions,
    )

    segment_steps = int(av_cfg.get("segment_steps", 1))
    integration_protocol = str(
        av_cfg.get("integration_protocol", "endpoint_transition")
    ).lower()
    base_reduction_config = dict(av_cfg.get("reduction", {}))
    capture_engine = str(av_cfg.get("capture_engine", "interpret"))
    if capture_engine != "interpret":
        raise ValueError(f"Unknown capture_engine: {capture_engine}")
    if integration_protocol != "endpoint_transition":
        raise ValueError("Typed capture requires endpoint_transition")
    _prepare_capture_output(output_dir, av_cfg, capture_engine)
    attention_reduction_config = dict(base_reduction_config)
    if (
        query_mode == "all"
        and attention_reduction_config.get("token_partition") is None
    ):
        # The last query position (the '=' readout token) is emitted as its own
        # statistic collection under token_group.last.* alongside the all-query
        # aggregate, from a single attribution pass.
        attention_reduction_config["token_partition"] = {
            "token_dim": -1,
            "strategy": "explicit",
            "groups": {"last": [-1]},
        }
    mlp_reduction_config = dict(base_reduction_config)
    if mlp_reduction_config.get("token_partition") is None:
        # ff2 is position-wise. Preserve the all-token statistic while exposing
        # the readout-token MLP update under token_group.last.*.
        mlp_reduction_config["token_partition"] = {
            "token_dim": -1,
            "strategy": "explicit",
            "groups": {"last": [-1]},
        }

    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    measurement_started = time.perf_counter()

    attention_properties = [
        build_attention_property(
            model=model,
            layer_index=layer_index,
            av_cfg=av_cfg,
            query_mode=query_mode,
        )
        for layer_index in layer_indices
    ]
    mlp_properties = [
        build_mlp_property(
            model=model,
            layer_index=layer_index,
            av_cfg=av_cfg,
        )
        for layer_index in mlp_layer_indices
    ]
    properties = [*attention_properties, *mlp_properties]
    if not properties:
        raise ValueError(
            "At least one attention_layers or mlp_layers probing site is required."
        )
    path_samples = _build_piecewise_linear_path(
        baseline=baseline,
        inputs=one_hot,
        segment_steps=segment_steps,
    )
    from interpret import run_endpoint_path
    from interpret.accumulation import create_consumers
    from interpret.paths import refine_piecewise_path
    from interpret.results import write_strategy_manifest

    sites = [prop.create_attribution_site() for prop in properties]
    points = refine_piecewise_path(path_samples, n_steps=int(av_cfg.get("ig_steps", 32)),
                                   method=str(av_cfg.get("ig_method", "gausslegendre")))
    sample_metrics = create_consumers(
        sites, {prop.name: dict(prop._config) for prop in properties},
        path_intervals=len(points) - 1,
        strategy=str(av_cfg.get("vergence_strategy", "streaming_field")),
        memory_budget_bytes=int(av_cfg.get("memory_budget_bytes", 256 * 1024 * 1024)),
    )
    latest_observations = run_endpoint_path(
        model, path_samples, sites=sites,
        consumers=sample_metrics,
        score_fn=lambda output, count, samples: correct_margin_target(output, y.repeat(count)),
        n_steps=int(av_cfg.get("ig_steps", 32)),
        method=str(av_cfg.get("ig_method", "gausslegendre")),
        stream_batch_size=int(av_cfg.get("stream_batch_size", 1)),
    )
    return _publish_typed_sites(
        av_cfg, sample_metrics, properties,
        module_layers={**{prop.name: ("attention", layer) for layer, prop in zip(layer_indices, attention_properties)},
                       **{prop.name: ("mlp", layer) for layer, prop in zip(mlp_layer_indices, mlp_properties)}},
        reduction_configs={"attention": attention_reduction_config, "mlp": mlp_reduction_config},
        pair_ids=pair_ids, split=split, step=step, output_dir=output_dir,
        query_mode=query_mode, latest_observations=latest_observations,
    )


def _do_attribution_vergence_measurement(
    dataset: AbstractDataset,
    model: GrokkModel,
    output_dir: str | pathlib.Path,
    av_cfg: dict,
    step: int,
    device: torch.device,
    verbosity: Verbosity = Verbosity.NORMAL,
    logger: logging.Logger = default_logger,
) -> dict[str, float | int | str | bool]:
    """Compute Attribution Vergence for configured train/validation splits."""
    del verbosity

    if not bool(av_cfg.get("enabled", False)):
        return {}

    raw_splits = av_cfg.get("splits")
    if raw_splits is None:
        splits = (str(av_cfg.get("split", "train")),)
    else:
        if isinstance(raw_splits, str):
            splits = (raw_splits,)
        else:
            splits = tuple(str(split) for split in raw_splits)
        if not splits:
            raise ValueError("attribution_vergence.splits cannot be empty.")

    was_training = model.training
    model.eval()
    model.zero_grad(set_to_none=True)
    try:
        split_metrics = {
            split: _do_attribution_vergence_split(
                dataset=dataset,
                model=model,
                output_dir=output_dir,
                av_cfg=av_cfg,
                step=step,
                split=split,
                device=device,
                logger=logger,
            )
            for split in splits
        }
    finally:
        model.zero_grad(set_to_none=True)
        if was_training:
            model.train()

    if len(split_metrics) == 1:
        return next(iter(split_metrics.values()))
    return {
        f"{split}/{key}": value
        for split, metrics in split_metrics.items()
        for key, value in metrics.items()
    }


def do_attribution_vergence_step(dataset, model, output_dir, av_cfg, step, device,
                                verbosity=Verbosity.NORMAL, logger=default_logger):
    from interpret import preserve_measurement_state
    with preserve_measurement_state(model):
        return _do_attribution_vergence_measurement(
            dataset, model, output_dir, av_cfg, step, device, verbosity, logger,
        )
