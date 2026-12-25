"""Fixed-prefix mean-local TwoNN LID measurements."""

from __future__ import annotations

import csv
import hashlib
import json
import logging
import os
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import torch

from grokking.analysis.local_estimates_computation.estimator.get_estimator import (
    get_estimator_from_local_estimates_config,
)
from grokking.config_classes.local_estimates.filtering_config import (
    LocalEstimatesFilteringConfig,
)
from grokking.config_classes.local_estimates.local_estimates_config import (
    LocalEstimatesConfig,
)
from grokking.config_classes.local_estimates.pointwise_config import (
    LocalEstimatesPointwiseConfig,
)
from grokking.scripts.block_residual_lid import _collect_split_states
from grokking.typing.enums import (
    DeduplicationMode,
    NNeighborsMode,
    TokenRestrictionMode,
    Verbosity,
)


LOGGER = logging.getLogger(__name__)


def digest(ids: Iterable[Any]) -> str:
    payload = json.dumps(
        list(ids), ensure_ascii=True, separators=(",", ":")
    ).encode()
    return hashlib.sha256(payload).hexdigest()


def dedup(array: np.ndarray) -> np.ndarray:
    _, indices = np.unique(array, axis=0, return_index=True)
    return array[np.sort(indices)]


def append(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0])
    write_header = not path.exists()
    if not write_header:
        with path.open(newline="", encoding="utf-8") as handle:
            if next(csv.reader(handle), []) != fields:
                raise ValueError("mean-local schema changed")
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        if write_header:
            writer.writeheader()
        writer.writerows(rows)


def pointwise(array: np.ndarray, k: int) -> np.ndarray:
    config = LocalEstimatesConfig(
        filtering=LocalEstimatesFilteringConfig(
            num_samples=len(array),
            deduplication_mode=DeduplicationMode.ARRAY_DEDUPLICATOR,
        ),
        pointwise=LocalEstimatesPointwiseConfig(
            n_neighbors_mode=NNeighborsMode.ABSOLUTE_SIZE,
            absolute_n_neighbors=k,
            n_jobs=1,
        ),
    )
    estimator = get_estimator_from_local_estimates_config(
        config, verbosity=Verbosity.QUIET, logger=LOGGER
    )
    values = np.asarray(
        estimator.fit_pw(
            X=array,
            precomputed_knn=None,
            smooth=False,
            n_neighbors=k,
            n_jobs=1,
        ).dimension_pw_,
        dtype=np.float64,
    )
    if len(values) != len(array) or not np.isfinite(values).all():
        raise ValueError("invalid pointwise TwoNN output")
    return values


def ensure_ids(root: Path, ids: Sequence[Any]) -> None:
    path = root / "sample_prefix_ids.csv"
    payload = "sample_rank,sample_id\n" + "".join(
        f"{index},{value}\n" for index, value in enumerate(ids)
    )
    if path.exists() and path.read_text() != payload:
        raise ValueError("sample IDs changed")
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(payload)


def _normalize_sample_sizes(
    example_sample_size: int,
    example_sample_sizes: Sequence[int] | None,
) -> tuple[int, ...]:
    values = (
        (int(example_sample_size),)
        if example_sample_sizes is None
        else tuple(int(value) for value in example_sample_sizes)
    )
    sizes = tuple(sorted(set(values)))
    if not sizes or sizes[0] < 1:
        raise ValueError("example sample sizes must be positive")
    return sizes


def do_mean_local_lid_measurement(
    *,
    dataset: Any,
    topology_datasets: list[Any],
    model: torch.nn.Module,
    output_dir: os.PathLike,
    step: int,
    device: torch.device,
    example_sample_size: int = 1024,
    example_sample_sizes: Sequence[int] | None = None,
    k: int = 64,
) -> None:
    sample_sizes = _normalize_sample_sizes(example_sample_size, example_sample_sizes)
    maximum_size = sample_sizes[-1]
    selected = list(dataset.train_pairs[:maximum_size])
    if len(selected) != maximum_size or len(set(selected)) != maximum_size:
        raise ValueError(f"N={maximum_size} prefix incomplete")
    train_datasets = [dataset for dataset in topology_datasets if dataset.split == "train"]
    if len(train_datasets) != 1:
        raise ValueError("Expected one train topology dataset")

    root = Path(output_dir) / "mean_local_lid"
    ensure_ids(root, selected)
    model_was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            collected, _ = _collect_split_states(
                model=model,
                dataset_for_topological_analysis=train_datasets[0],
                topological_analysis_cfg={
                    "max_number_of_topo_batches": 24,
                    "make_copy_of_dataloader": True,
                    "example_prefix_size": maximum_size,
                },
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
            for sample_size in sample_sizes:
                raw = source.hidden_states[: sample_size * tokens_per_example]
                unique = dedup(raw)
                if len(unique) <= k:
                    raise ValueError(
                        f"Only {len(unique)} unique states for N={sample_size}, k={k}"
                    )
                values = pointwise(unique, k)
                rows.append(
                    {
                        "step": step,
                        "sample_size": sample_size,
                        "sample_prefix_hash": digest(selected[:sample_size]),
                        "sampling_unit": "fixed_train_example_prefix",
                        "split": "train",
                        "residual_block": block,
                        "hidden_state_source": "post_block_residual_pre_final_norm",
                        "token_scope": scope,
                        "tokens_per_example": tokens_per_example,
                        "raw_hidden_state_count": len(raw),
                        "unique_hidden_state_count": len(unique),
                        "estimator": "TwoNN_mean_local",
                        "k": k,
                        "smooth": False,
                        "pointwise_count": len(values),
                        "mean_local_lid": float(values.mean()),
                        "pointwise_lid_std": float(values.std()),
                        "pointwise_lid_min": float(values.min()),
                        "pointwise_lid_median": float(np.median(values)),
                        "pointwise_lid_max": float(values.max()),
                    }
                )
    finally:
        model.train(model_was_training)
    append(root / "metrics.csv", rows)
