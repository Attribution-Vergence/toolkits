"""Global TwoNN LID for post-block residual hidden states."""

from __future__ import annotations

import csv
from copy import deepcopy
import hashlib
import logging
import os
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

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
from grokking.scripts.input_and_hidden_states_array import InputAndHiddenStatesArray
from grokking.typing.enums import (
    DeduplicationMode,
    NNeighborsMode,
    TokenRestrictionMode,
    Verbosity,
)


DEFAULT_DEVICE = torch.device("cpu")
DEFAULT_LOGGER = logging.getLogger(__name__)


def _token_scope(mode: TokenRestrictionMode) -> tuple[str, tuple[int, ...]]:
    if mode == TokenRestrictionMode.RESTRICT_TO_OPERANDS:
        return "operand_positions", (0, 2)
    if mode == TokenRestrictionMode.TAKE_ALL:
        return "all_tokens", (0, 1, 2, 3)
    raise ValueError(f"Unsupported token restriction mode: {mode!r}")


def _resolved_blocks(
    requested: Iterable[int],
    hidden_state_count: int,
) -> tuple[int, ...]:
    resolved = tuple(
        index if index >= 0 else hidden_state_count + index
        for index in requested
    )
    if not resolved or len(set(resolved)) != len(resolved):
        raise ValueError("residual_block_indices must resolve to unique blocks")
    if any(index < 0 or index >= hidden_state_count for index in resolved):
        raise IndexError(
            "Residual block index is outside the model output: "
            f"requested={tuple(requested)}, hidden_state_count={hidden_state_count}"
        )
    return resolved


def _append_row(output_dir: os.PathLike, row: dict[str, object]) -> Path:
    metrics_dir = Path(output_dir) / "lid"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    path = metrics_dir / "metrics.csv"
    fieldnames = list(row)
    write_header = not path.exists()
    if not write_header:
        with path.open("r", newline="", encoding="utf-8") as handle:
            existing_header = next(csv.reader(handle), [])
        if existing_header != fieldnames:
            raise ValueError(
                f"LID metric schema changed for {path}; refusing to append"
            )
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()
        writer.writerow(row)
    return path


def _collect_split_states(
    *,
    model: torch.nn.Module,
    dataset_for_topological_analysis,
    topological_analysis_cfg: dict,
    residual_block_indices: tuple[int, ...],
    token_modes: tuple[TokenRestrictionMode, ...],
    device: torch.device,
) -> tuple[
    dict[tuple[int, TokenRestrictionMode], InputAndHiddenStatesArray],
    dict[str, object],
]:
    example_prefix_size = topological_analysis_cfg.get("example_prefix_size")
    selection_metadata: dict[str, object]
    if example_prefix_size is None:
        dataloader = dataset_for_topological_analysis.dataloader
        if bool(topological_analysis_cfg["make_copy_of_dataloader"]):
            dataloader = deepcopy(dataloader)
        selection_metadata = {
            "sampling_unit": "deduplicated_hidden_state",
            "example_sample_size": "",
            "selected_example_ids_hash": "",
            "example_selection_rule": "",
        }
    else:
        example_prefix_size = int(example_prefix_size)
        if example_prefix_size < 1:
            raise ValueError("example_prefix_size must be positive")
        group_dataset = dataset_for_topological_analysis.dataset
        source_dataset = group_dataset.dataset
        if dataset_for_topological_analysis.split == "train":
            pair_ids = list(source_dataset.train_pairs[:example_prefix_size])
        elif dataset_for_topological_analysis.split == "val":
            pair_ids = list(source_dataset.val_pairs[:example_prefix_size])
        else:
            raise ValueError(
                f"Unsupported topology split: {dataset_for_topological_analysis.split}"
            )
        if len(pair_ids) != example_prefix_size:
            raise ValueError(
                f"Requested {example_prefix_size} examples, found {len(pair_ids)}"
            )
        examples = [source_dataset.fetch_example(pair_id) for pair_id in pair_ids]
        inputs = torch.tensor(
            [example[0] for example in examples], dtype=torch.long
        )
        labels = torch.tensor(
            [example[1] for example in examples], dtype=torch.long
        )
        batch_size = min(
            example_prefix_size,
            int(dataset_for_topological_analysis.dataloader.batch_size),
        )
        dataloader = DataLoader(
            TensorDataset(inputs, labels),
            batch_size=batch_size,
            shuffle=False,
            num_workers=0,
        )
        pair_array = np.asarray(pair_ids, dtype=np.int64)
        selection_metadata = {
            "sampling_unit": f"{dataset_for_topological_analysis.split}_example_prefix",
            "example_sample_size": example_prefix_size,
            "selected_example_ids_hash": hashlib.sha256(
                pair_array.tobytes()
            ).hexdigest(),
            "example_selection_rule": (
                f"dataset.{dataset_for_topological_analysis.split}_pairs[:"
                f"{example_prefix_size}]"
            ),
        }

    state_chunks: dict[tuple[int, TokenRestrictionMode], list[np.ndarray]] = {}
    input_chunks: dict[tuple[int, TokenRestrictionMode], list[np.ndarray]] = {}
    resolved_blocks: tuple[int, ...] | None = None
    max_batches = int(topological_analysis_cfg["max_number_of_topo_batches"])

    for batch_index, (input_x, _) in enumerate(dataloader):
        if batch_index >= max_batches:
            break
        _, _, hidden_states = model(x=input_x.to(device))
        if resolved_blocks is None:
            resolved_blocks = _resolved_blocks(
                residual_block_indices,
                len(hidden_states),
            )
            for block in resolved_blocks:
                for mode in token_modes:
                    state_chunks[(block, mode)] = []
                    input_chunks[(block, mode)] = []
        elif len(hidden_states) <= max(resolved_blocks):
            raise ValueError("Model hidden-state count changed across batches")

        for block in resolved_blocks:
            block_state = hidden_states[block]
            if block_state.ndim != 3 or block_state.shape[1] < 4:
                raise ValueError(
                    "Expected residual hidden state [batch, tokens, features] "
                    f"with at least four tokens, got {tuple(block_state.shape)}"
                )
            for mode in token_modes:
                _, token_indices = _token_scope(mode)
                selected = (
                    block_state[:, token_indices, :]
                    .detach()
                    .cpu()
                    .numpy()
                    .reshape(-1, block_state.shape[-1])
                )
                selected_inputs = (
                    input_x[:, token_indices].detach().cpu().numpy().reshape(-1)
                )
                state_chunks[(block, mode)].append(selected)
                input_chunks[(block, mode)].append(selected_inputs)

    if resolved_blocks is None:
        raise ValueError("Topological-analysis dataloader produced no batches")

    collected = {
        key: InputAndHiddenStatesArray(
            input_x=np.concatenate(input_chunks[key]).tolist(),
            hidden_states=np.concatenate(state_chunks[key], axis=0),
        )
        for key in state_chunks
    }
    return collected, selection_metadata


def _prepare_states(
    source: InputAndHiddenStatesArray,
    *,
    sample_cap: int | None,
    sampling_seed: int,
    logger: logging.Logger,
) -> tuple[InputAndHiddenStatesArray, int, int, str]:
    prepared = deepcopy(source)
    raw_count = len(prepared.input_x)
    prepared.deduplicate_hidden_states()
    unique_count = len(prepared.input_x)
    if sample_cap is not None:
        prepared.subsample(
            number_of_samples=sample_cap,
            sampling_seed=sampling_seed,
            verbosity=Verbosity.QUIET,
            logger=logger,
        )
    contiguous = np.ascontiguousarray(prepared.hidden_states)
    selected_hash = hashlib.sha256(contiguous.view(np.uint8)).hexdigest()
    return prepared, raw_count, unique_count, selected_hash


def _global_twonn(
    hidden_states: np.ndarray,
    *,
    sample_cap: int,
    pointwise_k: int,
) -> float:
    # LocalEstimatesConfig selects the same estimator as the historical path.
    # The pointwise configuration is required by the config type but fit_pw is
    # deliberately not called in this global-only backend.
    config = LocalEstimatesConfig(
        filtering=LocalEstimatesFilteringConfig(
            num_samples=sample_cap,
            deduplication_mode=DeduplicationMode.ARRAY_DEDUPLICATOR,
        ),
        pointwise=LocalEstimatesPointwiseConfig(
            n_neighbors_mode=NNeighborsMode.ABSOLUTE_SIZE,
            absolute_n_neighbors=pointwise_k,
        ),
    )
    estimator = get_estimator_from_local_estimates_config(
        local_estimates_config=config,
        verbosity=Verbosity.QUIET,
        logger=DEFAULT_LOGGER,
    )
    return float(estimator.fit_transform(X=hidden_states))


def do_block_residual_lid_step(
    *,
    datasets_for_topological_analysis_list: list,
    model: torch.nn.Module,
    output_dir: os.PathLike,
    topological_analysis_cfg: dict,
    step: int,
    topological_analysis_create_projection_plot_every: int,
    use_wandb: bool = False,
    device: torch.device = DEFAULT_DEVICE,
    verbosity: Verbosity = Verbosity.NORMAL,
    logger: logging.Logger = DEFAULT_LOGGER,
) -> None:
    """Measure global TwoNN LID for configured post-block residual states."""
    if topological_analysis_create_projection_plot_every > 0:
        raise ValueError("Block-residual global-only LID does not create plots")
    if not bool(topological_analysis_cfg.get("global_only", False)):
        raise ValueError("Block-residual LID backend requires global_only=true")

    residual_blocks = tuple(
        int(index)
        for index in topological_analysis_cfg["residual_block_indices"]
    )
    token_modes = tuple(topological_analysis_cfg["token_restriction_mode_choices"])
    sample_caps = tuple(
        int(value)
        for value in topological_analysis_cfg["number_of_samples_choices"]
    )
    pointwise_choices = tuple(
        int(value)
        for value in topological_analysis_cfg["absolute_n_neighbors_choices"]
    )
    if len(pointwise_choices) != 1:
        raise ValueError("Global-only backend expects one compatibility k value")
    sampling_seed = int(topological_analysis_cfg["sampling_seed"])
    example_prefix_size = topological_analysis_cfg.get("example_prefix_size")
    measurement_splits = set(
        topological_analysis_cfg.get("measurement_splits", ("train", "val"))
    )

    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            for dataset in datasets_for_topological_analysis_list:
                if dataset.split not in measurement_splits:
                    continue
                collected, selection_metadata = _collect_split_states(
                    model=model,
                    dataset_for_topological_analysis=dataset,
                    topological_analysis_cfg=topological_analysis_cfg,
                    residual_block_indices=residual_blocks,
                    token_modes=token_modes,
                    device=device,
                )
                for (block, mode), source in collected.items():
                    scope, token_indices = _token_scope(mode)
                    for sample_cap in sample_caps:
                        hidden_state_cap = (
                            None if example_prefix_size is not None else sample_cap
                        )
                        prepared, raw_count, unique_count, selected_hash = (
                            _prepare_states(
                                source,
                                sample_cap=hidden_state_cap,
                                sampling_seed=sampling_seed,
                                logger=logger,
                            )
                        )
                        global_lid = _global_twonn(
                            prepared.hidden_states,
                            sample_cap=len(prepared.input_x),
                            pointwise_k=pointwise_choices[0],
                        )
                        row = {
                            "step": step + 1,
                            "split": dataset.split,
                            "residual_block": block,
                            "hidden_state_source": (
                                "post_block_residual_pre_final_norm"
                            ),
                            "token_restriction_mode": getattr(
                                mode, "value", str(mode)
                            ),
                            "token_scope": scope,
                            "token_indices": ",".join(map(str, token_indices)),
                            "tokens_per_example": len(token_indices),
                            "number_of_samples": sample_cap,
                            **selection_metadata,
                            "raw_hidden_state_count": raw_count,
                            "unique_hidden_state_count": unique_count,
                            "effective_sample_size": len(prepared.input_x),
                            "sampling_seed": sampling_seed,
                            "selected_state_hash": selected_hash,
                            "estimator": "TwoNN_global",
                            "global_lid_uses_k": False,
                            "global_lid": global_lid,
                        }
                        _append_row(output_dir, row)
                        if use_wandb:
                            import wandb

                            wandb.log(
                                {
                                    (
                                        "lid/"
                                        f"{dataset.split}/block_{block}/{scope}"
                                    ): global_lid,
                                    "step": step + 1,
                                }
                            )
    finally:
        model.train(was_training)

    if verbosity >= Verbosity.NORMAL:
        logger.info(
            "Completed block-residual global TwoNN LID for step %s",
            step + 1,
        )
