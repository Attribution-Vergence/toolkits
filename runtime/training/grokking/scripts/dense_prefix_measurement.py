"""Aligned N=64/256/1024 Attribution Vergence and LID trajectories."""

from __future__ import annotations

import csv
import hashlib
import json
import logging
import os
from pathlib import Path
import tempfile
from typing import Any, Iterable

import numpy as np
import pandas as pd
import torch

from grokking.scripts.attribution_vergence_step import do_attribution_vergence_step
from grokking.scripts.attribution_reporting import reported_metric_keys
from grokking.scripts.block_residual_lid import _collect_split_states, _global_twonn
from grokking.typing.enums import TokenRestrictionMode, Verbosity


LOGGER = logging.getLogger(__name__)
SAMPLE_SIZES = (64, 256, 1024)
MAX_SAMPLE_SIZE = 1024
CHUNK_SIZE = 64
PROBES = (
    ("attention", 0, "metrics_train_layer0.csv"),
    ("attention", 1, "metrics_train_layer1.csv"),
    ("mlp", 0, "metrics_train_mlp_layer0.csv"),
    ("mlp", 1, "metrics_train_mlp_layer1.csv"),
)
SCOPES = (("all", ""), ("last", "token_group.last."))
METRICS = (
    "H2_S",
    "D_S",
    "H2_A",
    "D_A",
    "H2_pA",
    "D_pA",
    "V_A",
    "V_A_geo",
    "V_A_alg",
    "S",
)


def pair_ids_digest(pair_ids: Iterable[Any]) -> str:
    payload = json.dumps(
        list(pair_ids), ensure_ascii=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _append_rows(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0])
    write_header = not path.exists()
    if not write_header:
        with path.open(newline="", encoding="utf-8") as handle:
            existing = next(csv.reader(handle), [])
        if existing != fieldnames:
            raise ValueError(f"Dense-prefix schema changed for {path}")
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()
        writer.writerows(rows)


def _ensure_sample_contract(output_root: Path, selected_ids: list[int]) -> None:
    path = output_root / "sample_prefix_ids.csv"
    rows = [
        {
            "sample_rank": rank,
            "sample_id": sample_id,
            "prefix_64": rank < 64,
            "prefix_256": rank < 256,
            "prefix_1024": True,
        }
        for rank, sample_id in enumerate(selected_ids)
    ]
    if path.exists():
        existing = pd.read_csv(path)
        expected = pd.DataFrame(rows)
        if not existing.equals(expected):
            raise ValueError("Dense-prefix sample IDs changed across steps")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", newline="", encoding="utf-8") as handle:
        pd.DataFrame(rows).to_csv(handle, index=False)


def _chunk_config(base: dict[str, Any], offset: int) -> dict[str, Any]:
    config = dict(base)
    config.update(
        {
            "enabled": True,
            "splits": ["train"],
            "attr_batch_size": CHUNK_SIZE,
            "sample_offset": offset,
            "rotate_samples_by_step": False,
            "save_sample_metrics": False,
        }
    )
    if list(config.get("attention_layers", ())) != [0, 1]:
        raise ValueError("Dense-prefix measurement requires attention layers 0/1")
    if list(config.get("mlp_layers", ())) != [0, 1]:
        raise ValueError("Dense-prefix measurement requires MLP layers 0/1")
    return config


def _aggregate_column(rows: list[pd.Series], column: str, sample_size: int) -> object:
    values = [row[column] for row in rows]
    numeric = pd.to_numeric(pd.Series(values), errors="coerce")
    if column == "attribution_batch_size":
        return sample_size
    if column == "sample_offset":
        return 0
    if column == "rotate_samples_by_step":
        return False
    if column == "measurement_runtime_seconds" and numeric.notna().all():
        return float(numeric.sum())
    if column in {"peak_cuda_memory_bytes", "ig_completeness_max_abs_error"} and numeric.notna().all():
        return float(numeric.max())
    if column == "hidden_effective_rank":
        return float("nan")
    if numeric.notna().all():
        return float(numeric.mean())
    normalized = [str(value) for value in values]
    if len(set(normalized)) != 1:
        raise ValueError(f"Chunk metadata differs for {column}")
    return values[0]


def _aggregate_probe(
    chunk_roots: list[Path], filename: str, sample_size: int
) -> pd.Series:
    selected = chunk_roots[: sample_size // CHUNK_SIZE]
    frames = [pd.read_csv(root / "attribution_vergence" / filename) for root in selected]
    if any(len(frame) != 1 for frame in frames):
        raise ValueError(f"Invalid chunk row count for {filename}")
    rows = [frame.iloc[0] for frame in frames]
    if any(int(row["attribution_batch_size"]) != CHUNK_SIZE for row in rows):
        raise ValueError("Attribution chunks are not aligned 64-example blocks")
    columns = list(frames[0].columns)
    if any(list(frame.columns) != columns for frame in frames[1:]):
        raise ValueError(f"Chunk schemas differ for {filename}")
    return pd.Series(
        {
            column: _aggregate_column(rows, column, sample_size)
            for column in columns
        }
    )


def _attribution_rows(
    *,
    chunk_roots: list[Path],
    selected_pair_ids: list[int],
    step: int,
    preserve_local_reduced_v_a: bool = False,
    metric_keys: tuple[str, ...] = METRICS,
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for sample_size in SAMPLE_SIZES:
        sample_hash = pair_ids_digest(selected_pair_ids[:sample_size])
        for module, layer, filename in PROBES:
            source = _aggregate_probe(chunk_roots, filename, sample_size)
            for token_scope, prefix in SCOPES:
                row: dict[str, object] = {
                    "step": step,
                    "sample_size": sample_size,
                    "sample_prefix_hash": sample_hash,
                    "sampling_unit": "fixed_train_example_prefix",
                    "module": module,
                    "layer": layer,
                    "token_scope": token_scope,
                }
                for metric in metric_keys:
                    row[metric] = float(source[prefix + metric])
                for key in metric_keys:
                    if not (key.startswith("V") and key.endswith("_A")):
                        continue
                    label = "2" if key == "V_A" else key[1:-2]
                    row[f"{key}_local_reduced"] = row[key]
                    row[f"{key}_entropy_difference"] = (
                        float(row[f"H{label}_S"]) - float(row[f"H{label}_A"])
                    )
                    if not preserve_local_reduced_v_a:
                        row[key] = row[f"{key}_entropy_difference"]
                rows.append(row)
    return rows


def _typed_attribution_rows(chunk_roots, selected_pair_ids, step):
    from dataclasses import asdict
    from interpret import concatenate_samples, aggregate_samples
    from interpret.results import read_measurement_samples, to_records

    rows = []
    for sample_size in SAMPLE_SIZES:
        for module, layer, _ in PROBES:
            for scope, _ in SCOPES:
                chunks = []
                for root in chunk_roots[:sample_size // CHUNK_SIZE]:
                    path = root / "attribution_vergence" / "typed" / (
                        f"train_{module}_layer{layer}_{scope}_step{step:09d}.json"
                    )
                    samples, metadata = read_measurement_samples(path)
                    if metadata["step"] != step or metadata["split"] != "train":
                        raise ValueError("Dense measurement checkpoint/split mismatch")
                    chunks.append(samples)
                samples = concatenate_samples(chunks)
                expected_ids = tuple(f"train:{int(item)}" for item in selected_pair_ids[:sample_size])
                if samples.sample_ids != expected_ids:
                    raise ValueError("Dense typed sample prefix/order differs from dataset")
                aggregate = aggregate_samples(samples)
                rows.append({
                    "schema_version": samples.provenance.schema_version,
                    "provenance_json": json.dumps(to_records(aggregate)[0]["provenance"], sort_keys=True, allow_nan=False),
                    "reduction_json": json.dumps(asdict(samples.reduction), sort_keys=True),
                    "step": step, "sample_size": sample_size,
                    "sample_prefix_hash": pair_ids_digest(selected_pair_ids[:sample_size]),
                    "sampling_unit": "fixed_train_example_prefix",
                    "module": module, "layer": layer, "token_scope": scope,
                    **dict(aggregate.metrics), **dict(aggregate.diagnostics),
                })
    return rows


def _deduplicate(array: np.ndarray) -> np.ndarray:
    _, indices = np.unique(array, axis=0, return_index=True)
    return array[np.sort(indices)]


def _lid_rows(
    *,
    dataset: Any,
    topology_dataset: Any,
    model: torch.nn.Module,
    step: int,
    device: torch.device,
) -> list[dict[str, object]]:
    selected_ids = list(dataset.train_pairs[:MAX_SAMPLE_SIZE])
    config = {
        "max_number_of_topo_batches": 24,
        "make_copy_of_dataloader": True,
        "example_prefix_size": MAX_SAMPLE_SIZE,
    }
    collected, _ = _collect_split_states(
        model=model,
        dataset_for_topological_analysis=topology_dataset,
        topological_analysis_cfg=config,
        residual_block_indices=(0, 1),
        token_modes=(
            TokenRestrictionMode.RESTRICT_TO_OPERANDS,
            TokenRestrictionMode.TAKE_ALL,
        ),
        device=device,
    )
    rows: list[dict[str, object]] = []
    for (block, mode), source in collected.items():
        if mode == TokenRestrictionMode.RESTRICT_TO_OPERANDS:
            scope, tokens_per_example = "operand_positions", 2
        else:
            scope, tokens_per_example = "all_tokens", 4
        for sample_size in SAMPLE_SIZES:
            raw = source.hidden_states[: sample_size * tokens_per_example]
            unique = _deduplicate(raw)
            rows.append(
                {
                    "step": step,
                    "sample_size": sample_size,
                    "sample_prefix_hash": pair_ids_digest(
                        selected_ids[:sample_size]
                    ),
                    "sampling_unit": "fixed_train_example_prefix",
                    "split": "train",
                    "residual_block": block,
                    "hidden_state_source": (
                        "post_block_residual_pre_final_norm"
                    ),
                    "token_scope": scope,
                    "tokens_per_example": tokens_per_example,
                    "raw_hidden_state_count": int(raw.shape[0]),
                    "unique_hidden_state_count": int(unique.shape[0]),
                    "estimator": "TwoNN_global",
                    "global_lid_uses_k": False,
                    "lid": _global_twonn(
                        unique,
                        sample_cap=int(unique.shape[0]),
                        pointwise_k=64,
                    ),
                }
            )
    return rows


def do_dense_prefix_measurement(
    *,
    dataset: Any,
    topology_datasets: list[Any],
    model: torch.nn.Module,
    output_dir: os.PathLike,
    attribution_config: dict[str, Any],
    step: int,
    device: torch.device,
    compute_global_lid: bool = True,
    preserve_local_reduced_v_a: bool = False,
    verbosity: Verbosity = Verbosity.QUIET,
    logger: logging.Logger = LOGGER,
) -> None:
    selected_ids = list(dataset.train_pairs[:MAX_SAMPLE_SIZE])
    if len(selected_ids) != MAX_SAMPLE_SIZE or len(set(selected_ids)) != MAX_SAMPLE_SIZE:
        raise ValueError("The fixed 1024-example training prefix is incomplete")
    train_topology = [item for item in topology_datasets if item.split == "train"]
    if compute_global_lid and len(train_topology) != 1:
        raise ValueError("Expected exactly one train topology dataset")
    output_root = Path(output_dir) / "dense_prefix"
    _ensure_sample_contract(output_root, selected_ids)

    model_was_training = model.training
    model.eval()
    try:
        with tempfile.TemporaryDirectory(prefix=f"dense_prefix_{step:09d}.") as name:
            root = Path(name)
            chunks: list[Path] = []
            for index, offset in enumerate(range(0, MAX_SAMPLE_SIZE, CHUNK_SIZE)):
                chunk = root / f"chunk_{index:02d}"
                chunks.append(chunk)
                do_attribution_vergence_step(
                    dataset=dataset,
                    model=model,
                    output_dir=chunk,
                    av_cfg=_chunk_config(attribution_config, offset),
                    step=step,
                    device=device,
                    verbosity=verbosity,
                    logger=logger,
                )
            attribution_rows = _typed_attribution_rows(chunks, selected_ids, step)
        lid_rows = (
            _lid_rows(
                dataset=dataset,
                topology_dataset=train_topology[0],
                model=model,
                step=step,
                device=device,
            )
            if compute_global_lid
            else []
        )
    finally:
        model.train(model_was_training)

    from interpret.results import append_aggregate_csv
    append_aggregate_csv(attribution_rows, output_root / "attribution_metrics_v2.csv")
    if compute_global_lid:
        _append_rows(output_root / "lid_metrics.csv", lid_rows)
