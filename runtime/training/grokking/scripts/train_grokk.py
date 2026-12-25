"""Training script for Grokking models."""

import json
import logging
import os
import pathlib
import pprint
import tempfile
from typing import Any

import hydra
import hydra.core
import numpy as np
import pandas as pd
import torch
from omegaconf import DictConfig, OmegaConf
from torch.optim.lr_scheduler import SequentialLR
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

import wandb
from grokking.config_classes.constants import GROKKING_REPOSITORY_BASE_PATH, default_output_dir
from grokking.config_classes.local_estimates.plot_config import LocalEstimatesPlotConfig, PlotSavingConfig
from grokking.grokk_replica.datasets import AbstractDataset
from grokking.grokk_replica.grokk_model import GrokkModel
from grokking.grokk_replica.load_objs import load_item
from grokking.grokk_replica.utils import combine_logs
from grokking.logging.create_and_configure_global_logger import create_and_configure_global_logger
from grokking.logging.log_dataframe_info import rich_table_to_string
from grokking.model_handling.get_torch_device import get_torch_device
from grokking.model_handling.set_seed import set_seed
from grokking.scripts.dataset_for_topological_analysis import DatasetForTopologicalAnalysis
from grokking.scripts.do_topological_analysis_step import do_topological_analysis_step
from grokking.scripts.generate_tsne_visualizations import generate_tsne_visualizations
from grokking.scripts.group_dataset import GroupDataset
from grokking.scripts.input_and_hidden_states_array import InputAndHiddenStatesArray
from grokking.scripts.lr_scheduler_config import LRSchedulerConfig
from grokking.scripts.milestone_measurement import (
    MilestoneMeasurementTrigger,
    RNGStateSnapshot,
    capped_val_accuracy_multiple_step,
    milestone_checkpoint_relative_path,
)
from grokking.scripts.training_loop_state import TrainingLoopState
from grokking.scripts.trajectory_schedule import TrajectoryMeasurementSchedule
from grokking.typing.constants import MODEL_CLASS, OPTIMIZER_CLASS
from grokking.typing.enums import Verbosity
from grokking.scripts.validation_analysis import (
    ValidationAnalysisConfig,
    deterministic_full_split_eval,
)
from grokking.scripts.validation_threshold_refinement import (
    RefinedThreshold,
    ThresholdProbe,
    ValidationThresholdRefinementConfig,
    bisect_threshold_step,
    crossed_thresholds,
)

# Increase the wandb service wait time to prevent errors on HPC cluster.
# https://github.com/wandb/wandb/issues/5214
os.environ["WANDB__SERVICE_WAIT"] = "300"


# Logger for this file
global_logger: logging.Logger = create_and_configure_global_logger(
    name=__name__,
    file=__file__,
)
default_logger: logging.Logger = logging.getLogger(
    name=__name__,
)
default_device: torch.device = torch.device(
    device="cpu",
)


def _checkpoint_completed_step(checkpoint_root: pathlib.Path) -> int:
    metadata_path = checkpoint_root / TrainingLoopState._CHECKPOINT_METADATA_FILE_NAME
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    return int(metadata["completed_step"])


def _save_completed_step_checkpoint(
    *,
    state: TrainingLoopState,
    checkpoint_root: pathlib.Path,
    completed_step: int,
    metadata: dict[str, Any],
    verbosity: Verbosity,
    logger: logging.Logger,
) -> pathlib.Path:
    """Save the state after ``completed_step`` using legacy resume semantics."""

    original_step = state.step
    state.step = max(completed_step - 1, 0)
    try:
        return state.save_to_folder(
            checkpoints_root_dir=checkpoint_root,
            metadata={
                "schema_version": 1,
                "completed_step": completed_step,
                "checkpoint_internal_step": state.step,
                "train_pair_count": len(state.dataset.train_pairs),
                "val_pair_count": len(state.dataset.val_pairs),
                **metadata,
            },
            refuse_existing=True,
            verbosity=verbosity,
            logger=logger,
        )
    finally:
        state.step = original_step


def _replay_checkpoint_to_step(
    *,
    anchor_checkpoint: pathlib.Path,
    target_step: int,
    checkpoint_root: pathlib.Path,
    train_cfg: dict,
    optimizer_cfg: dict,
    validation_analysis: ValidationAnalysisConfig,
    device: torch.device,
    verbosity: Verbosity,
    logger: logging.Logger,
) -> tuple[float, pathlib.Path]:
    """Replay training exactly from an anchor and checkpoint ``target_step``."""

    anchor_step = _checkpoint_completed_step(anchor_checkpoint)
    if target_step <= anchor_step:
        raise ValueError(
            f"Replay target {target_step} must follow anchor step {anchor_step}."
        )
    state = TrainingLoopState.from_checkpoints_root_dir(
        checkpoints_root_dir=anchor_checkpoint,
        output_dir=checkpoint_root.parent,
        map_location=device,
        verbosity=verbosity,
        logger=logger,
    )
    if state.train_dataloader.num_workers != 0:
        raise ValueError(
            "Threshold replay requires train.num_workers=0 so the serialized "
            "dataset RNG defines the exact next training example."
        )
    state.model.train()
    if anchor_step > 0:
        iterator_rng_state = RNGStateSnapshot.capture()
        train_iterator = iter(state.train_dataloader)
        iterator_rng_state.restore()
    else:
        train_iterator = iter(state.train_dataloader)
    for _completed_step in range(anchor_step + 1, target_step + 1):
        x, y = next(train_iterator)
        do_training_step(
            model=state.model,
            optimizer=state.optimizer,
            clip_grad_norm_max_norm=optimizer_cfg["clip_grad_norm_max_norm"],
            lr_schedule=state.lr_scheduler,
            x=x,
            y=y,
            device=device,
        )
    val_logs = do_eval_step(
        model=state.model,
        val_dataloader=state.val_dataloader,
        dataset=state.dataset,
        train_cfg=train_cfg,
        validation_analysis=validation_analysis,
        device=device,
        use_tqdm_for_eval_step=False,
        verbosity=Verbosity.QUIET,
        logger=logger,
    )
    val_accuracy = float(combine_logs(logs=val_logs)["accuracy"])
    _save_completed_step_checkpoint(
        state=state,
        checkpoint_root=checkpoint_root,
        completed_step=target_step,
        metadata={
            "checkpoint_type": "validation_threshold_probe",
            "anchor_checkpoint": str(anchor_checkpoint),
            "anchor_completed_step": anchor_step,
            "val_accuracy": val_accuracy,
        },
        verbosity=Verbosity.QUIET,
        logger=logger,
    )
    return val_accuracy, checkpoint_root


def _copy_refined_checkpoint(
    *,
    source_checkpoint: pathlib.Path,
    destination_checkpoint: pathlib.Path,
    threshold: float,
    result: Any,
    parent_checkpoint: pathlib.Path,
    device: torch.device,
    verbosity: Verbosity,
    logger: logging.Logger,
) -> pathlib.Path:
    state = TrainingLoopState.from_checkpoints_root_dir(
        checkpoints_root_dir=source_checkpoint,
        output_dir=destination_checkpoint.parent,
        map_location=device,
        verbosity=Verbosity.QUIET,
        logger=logger,
    )
    return _save_completed_step_checkpoint(
        state=state,
        checkpoint_root=destination_checkpoint,
        completed_step=int(result.completed_step),
        metadata={
            "checkpoint_type": "validation_accuracy_threshold",
            "threshold": float(threshold),
            "val_accuracy": float(result.val_accuracy),
            "lower_step": int(result.lower_step),
            "lower_accuracy": float(result.lower_accuracy),
            "parent_threshold_checkpoint": str(parent_checkpoint),
            "monotonicity_violation": bool(result.monotonicity_violation),
            "probes": [
                {
                    "step": int(probe.step),
                    "val_accuracy": float(probe.val_accuracy),
                }
                for probe in result.probes
            ],
        },
        verbosity=verbosity,
        logger=logger,
    )


def train(
    config: dict,
    output_dir: os.PathLike = default_output_dir,
    verbosity: Verbosity = Verbosity.NORMAL,
    logger: logging.Logger = default_logger,
) -> None:
    """Train the model using the provided configuration."""
    if verbosity >= Verbosity.NORMAL:
        logger.info(
            msg=f"Using config:\n{pprint.pformat(config)}",  # noqa: G004 - low overhead
        )

    train_cfg: dict = config["train"]
    max_steps: int = train_cfg["max_steps"]
    lr_scheduler_cfg: dict = train_cfg["lr_scheduler"]
    optimizer_cfg: dict = train_cfg["optimizer"]
    logging_cfg: dict = config["logging"]
    early_stop_cfg = dict(train_cfg.get("early_stop") or {})
    unknown_early_stop_keys = set(early_stop_cfg) - {
        "enabled",
        "min_step",
        "train_accuracy",
        "val_accuracy",
        "patience_evals",
        "val_accuracy_step_multiplier",
    }
    if unknown_early_stop_keys:
        raise ValueError(
            "Unknown train.early_stop config keys: "
            + ", ".join(sorted(unknown_early_stop_keys))
        )
    early_stop_enabled = bool(early_stop_cfg.get("enabled", False))
    early_stop_min_step = int(early_stop_cfg.get("min_step", 0))
    early_stop_train_accuracy = float(
        early_stop_cfg.get("train_accuracy", 0.99)
    )
    early_stop_val_accuracy = float(
        early_stop_cfg.get("val_accuracy", 0.99)
    )
    early_stop_patience_evals = int(
        early_stop_cfg.get("patience_evals", 3)
    )
    early_stop_val_accuracy_step_multiplier = (
        None
        if early_stop_cfg.get("val_accuracy_step_multiplier") is None
        else int(early_stop_cfg["val_accuracy_step_multiplier"])
    )
    if early_stop_min_step < 0:
        raise ValueError("train.early_stop.min_step must be non-negative.")
    if early_stop_patience_evals < 1:
        raise ValueError(
            "train.early_stop.patience_evals must be at least 1."
        )
    if (
        early_stop_val_accuracy_step_multiplier is not None
        and early_stop_val_accuracy_step_multiplier < 1
    ):
        raise ValueError(
            "train.early_stop.val_accuracy_step_multiplier must be positive."
        )
    if (
        early_stop_enabled
        and early_stop_val_accuracy_step_multiplier is not None
        and max_steps is None
    ):
        raise ValueError(
            "A finite train.max_steps is required for the capped "
            "Val-accuracy-multiple stop rule."
        )

    topological_analysis_cfg: dict = config["topological_analysis"]
    attribution_vergence_cfg: dict = config.get("attribution_vergence", {})
    dense_prefix_cfg: dict = config.get("dense_prefix_analysis", {})
    mean_local_lid_cfg: dict = config.get("mean_local_lid_analysis", {})
    mean_local_lid_schedule = TrajectoryMeasurementSchedule(
        enabled=bool(mean_local_lid_cfg.get("schedule_enabled", False)),
        dense_until_step=int(mean_local_lid_cfg.get("dense_until_step", 400)),
        dense_every=int(mean_local_lid_cfg.get("dense_every", 10)),
        sparse_every=int(mean_local_lid_cfg.get("sparse_every", 200)),
        schedule_evaluation=False,
    )
    trajectory_schedule = TrajectoryMeasurementSchedule.from_config(
        config.get("trajectory_analysis")
    )
    isolate_periodic_analysis_rng = bool(
        config.get("isolate_periodic_analysis_rng", False)
    )
    lid_trajectory_schedule = TrajectoryMeasurementSchedule.from_config(
        config.get("lid_trajectory_analysis", config.get("trajectory_analysis"))
    )
    validation_analysis = ValidationAnalysisConfig.from_config(
        config.get("validation_analysis")
    )
    validation_threshold_refinement = (
        ValidationThresholdRefinementConfig.from_config(
            config.get("validation_threshold_refinement")
        )
    )
    if (
        validation_threshold_refinement.enabled
        and validation_analysis.strategy != "deterministic_full_split"
    ):
        raise ValueError(
            "validation_threshold_refinement requires deterministic_full_split "
            "validation."
        )
    legacy_milestone_marker = (
        pathlib.Path(output_dir) / "milestone_measurement.json"
    )
    milestone_marker_dir = (
        pathlib.Path(output_dir) / "milestone_measurements"
    )
    completed_milestone_reasons: set[str] = set()
    first_val_accuracy_milestone_step: int | None = None
    if milestone_marker_dir.exists():
        for marker_path in milestone_marker_dir.glob("step_*.json"):
            marker = json.loads(marker_path.read_text(encoding="utf-8"))
            marker_reasons = set(marker.get("reasons", ()))
            completed_milestone_reasons.update(marker_reasons)
            if "val_accuracy_threshold" in marker_reasons:
                first_val_accuracy_milestone_step = int(marker["step"])
    milestone_trigger = MilestoneMeasurementTrigger.from_config(
        config.get("milestone_analysis"),
        measured=legacy_milestone_marker.exists(),
        completed_reasons=completed_milestone_reasons,
    )
    early_stop_target_step = None
    if (
        early_stop_enabled
        and early_stop_val_accuracy_step_multiplier is not None
        and first_val_accuracy_milestone_step is not None
    ):
        early_stop_target_step = capped_val_accuracy_multiple_step(
            first_val_accuracy_milestone_step,
            early_stop_val_accuracy_step_multiplier,
            max_steps,
        )
    wandb_cfg: dict = config["wandb"]
    use_wandb: bool = wandb_cfg["use_wandb"]
    load_checkpoint_from_dir: None | str = train_cfg["load_checkpoint_from_dir"]
    if validation_threshold_refinement.enabled and load_checkpoint_from_dir is not None:
        raise ValueError(
            "Fresh threshold-refinement runs are required; generic checkpoint "
            "resume does not reconstruct the threshold-parent index."
        )

    # Use the global seed to initialize the random number generators and torch initialization.
    global_seed: int = train_cfg["global_seed"]
    set_seed(
        seed=global_seed,
        logger=logger,
    )

    device: torch.device = get_torch_device(
        preferred_torch_backend=train_cfg["preferred_torch_backend"],
        verbosity=verbosity,
        logger=logger,
    )

    if load_checkpoint_from_dir is not None:
        if verbosity >= Verbosity.NORMAL:
            logger.info(
                msg=f"Loading from directory: {load_checkpoint_from_dir = } ...",  # noqa: G004 - low overhead
            )

        # Load the TrainingLoopState from the specified directory
        training_loop_state: TrainingLoopState = TrainingLoopState.from_checkpoints_root_dir(
            checkpoints_root_dir=pathlib.Path(
                load_checkpoint_from_dir,
            ),
            output_dir=output_dir,
            map_location=device,
            verbosity=verbosity,
            logger=logger,
        )

        # Make sure that we increase the step by 1 after loading the checkpoint,
        # because this is necessary to be consistent for the next training step iteration,
        # since the training step increments only at the end of the training loop step after the saving.
        training_loop_state.step += 1

        if verbosity >= Verbosity.NORMAL:
            logger.info(
                msg=f"Loading from directory: {load_checkpoint_from_dir = } DONE",  # noqa: G004 - low overhead
            )
    else:
        if verbosity >= Verbosity.NORMAL:
            logger.info(
                msg="Preparing to train from scratch ...",
            )

        # # # # # # # #
        # Datasets
        dataset: AbstractDataset = load_item(
            config["dataset"],
        )
        train_data = GroupDataset(
            dataset=dataset,
            split="train",
        )
        val_data = GroupDataset(
            dataset=dataset,
            split="val",
        )

        # Notes:
        # - We create new instances of the datasets for the topological analysis,
        #   so that we can consume new batches of data for each analysis step.
        #   This is important because the datasets are iterable, so we need to
        #   create new instances to get new batches.
        datasets_for_topological_analysis_list: list[DatasetForTopologicalAnalysis] = [
            DatasetForTopologicalAnalysis(
                group_dataset=GroupDataset(
                    dataset=dataset,
                    split=split,
                ),
                split=split,
                train_cfg=train_cfg,
            )
            for split in [
                "train",
                "val",
            ]
        ]

        # Notes:
        # - In the current setup without shuffling, the dataloaders will not introduce any non-determinism.
        train_dataloader = DataLoader(
            dataset=train_data,
            batch_size=train_cfg["bsize"],
            shuffle=False,
            num_workers=train_cfg["num_workers"],
        )
        val_dataloader = DataLoader(
            dataset=val_data,
            batch_size=train_cfg["bsize"],
            shuffle=False,
            num_workers=train_cfg["num_workers"],
        )

        # # # #
        # Model, Optimizer, LR Scheduler
        #
        # Notes:
        # - We collect the keyword args into separate objects,
        #   so that we can save them to the checkpoint checkpoint data.

        transformer_config = dict(config["model"]["transformer_config"])
        transformer_config.setdefault(
            "attention_query_index",
            int(attribution_vergence_cfg.get("attention_query_index", -1)),
        )
        model_init_kwargs: dict = {
            "transformer_config": transformer_config,
            "vocab_size": dataset.n_vocab,
            "output_size": dataset.n_out,
            "device": device,
        }
        model: MODEL_CLASS = MODEL_CLASS(
            **model_init_kwargs,
        )
        model.to(device=device)
        model.train()

        optimizer_init_kwargs: dict = {
            "lr": optimizer_cfg["lr"],
            "betas": optimizer_cfg["betas"],
            "eps": optimizer_cfg["eps"],
            "weight_decay": optimizer_cfg["weight_decay"],
        }
        optimizer: OPTIMIZER_CLASS = OPTIMIZER_CLASS(
            params=model.parameters(),
            **optimizer_init_kwargs,
        )

        lr_scheduler_init_kwargs: dict = {
            "lr_scheduler_type": lr_scheduler_cfg["lr_scheduler_type"],
            "warmup_steps": lr_scheduler_cfg["warmup_steps"],
            "total_steps": max_steps,
        }
        lr_schedule: SequentialLR = LRSchedulerConfig(
            **lr_scheduler_init_kwargs,
        ).build(
            optimizer=optimizer,
            last_step=-1,  # -1 means the learning rate schedule starts from the beginning
        )

        training_loop_state: TrainingLoopState = TrainingLoopState(
            model_init_kwargs=model_init_kwargs,
            model=model,
            optimizer=optimizer,
            optimizer_init_kwargs=optimizer_init_kwargs,
            lr_scheduler_init_kwargs=lr_scheduler_init_kwargs,
            lr_scheduler=lr_schedule,
            training_logs={},
            dataset=dataset,
            train_dataloader=train_dataloader,
            val_dataloader=val_dataloader,
            datasets_for_topological_analysis_list=datasets_for_topological_analysis_list,
            output_dir=output_dir,
            device=device,
            step=0,  # Set step to 0 when starting training from scratch.
        )

        if verbosity >= Verbosity.NORMAL:
            logger.info(
                msg="Preparing to train from scratch DONE",
            )

    if verbosity >= Verbosity.NORMAL:
        training_loop_state.log_info(
            logger=logger,
        )

    threshold_temp_directory: tempfile.TemporaryDirectory[str] | None = None
    threshold_checkpoint_root: pathlib.Path | None = None
    threshold_parent_checkpoint: pathlib.Path | None = None
    threshold_parent_step = 0
    threshold_parent_accuracy = 0.0
    completed_validation_thresholds: list[float] = []
    if validation_threshold_refinement.enabled:
        if training_loop_state.train_dataloader.num_workers != 0:
            raise ValueError(
                "validation_threshold_refinement requires train.num_workers=0."
            )
        threshold_checkpoint_root = (
            pathlib.Path(output_dir) / "validation_threshold_checkpoints"
        )
        threshold_checkpoint_root.mkdir(parents=True, exist_ok=False)
        threshold_temp_directory = tempfile.TemporaryDirectory(
            prefix="grokking-threshold-replay-"
        )
        initial_logs = do_eval_step(
            model=training_loop_state.model,
            val_dataloader=training_loop_state.val_dataloader,
            dataset=training_loop_state.dataset,
            train_cfg=train_cfg,
            validation_analysis=validation_analysis,
            device=training_loop_state.device,
            use_tqdm_for_eval_step=False,
            verbosity=Verbosity.QUIET,
            logger=logger,
        )
        threshold_parent_accuracy = float(
            combine_logs(logs=initial_logs)["accuracy"]
        )
        if threshold_parent_accuracy >= min(
            validation_threshold_refinement.thresholds
        ):
            raise ValueError(
                "The untrained model already reaches the first configured "
                "validation threshold; step-zero milestones are unsupported."
            )
        threshold_parent_checkpoint = _save_completed_step_checkpoint(
            state=training_loop_state,
            checkpoint_root=threshold_checkpoint_root / "initial",
            completed_step=0,
            metadata={
                "checkpoint_type": "validation_threshold_initial_state",
                "val_accuracy": threshold_parent_accuracy,
            },
            verbosity=verbosity,
            logger=logger,
        )
        policy_path = threshold_checkpoint_root / "policy.json"
        with policy_path.open("x", encoding="utf-8") as handle:
            json.dump(
                {
                    "validation_strategy": validation_analysis.strategy,
                    "validation_batch_size": (
                        validation_analysis.batch_size or int(train_cfg["bsize"])
                    ),
                    "thresholds": list(
                        validation_threshold_refinement.thresholds
                    ),
                    "algorithm": "checkpoint_advancing_step_bisection",
                    "checkpoint_state": [
                        "model",
                        "optimizer",
                        "lr_scheduler",
                        "dataset_and_dataloader",
                        "python_numpy_torch_cuda_rng",
                    ],
                    "initial_val_accuracy": threshold_parent_accuracy,
                },
                handle,
                indent=2,
                sort_keys=True,
            )
            handle.write("\n")

    if use_wandb:
        if verbosity >= Verbosity.NORMAL:
            logger.info(
                msg="Adding wandb watch of model ...",
            )

        # Make a call to wandb.log() before the call to wandb.watch() to make sure the logging works correctly.
        # https://community.wandb.ai/t/wandb-watch-not-logging-parameters/1197/14
        wandb.log(
            data={"step": training_loop_state.step},
        )

        wandb.watch(
            models=training_loop_state.model,
            log=wandb_cfg["watch"]["log"],
            log_freq=wandb_cfg["watch"]["log_freq"],
        )

        if verbosity >= Verbosity.NORMAL:
            logger.info(
                msg="Adding wandb watch of model DONE",
            )

    training_log_example_batch_every: int = logging_cfg["training"]["log_example_batch_every"]
    number_of_entries_in_example_batch: int = logging_cfg["training"]["number_of_entries_in_example_batch"]
    training_create_plot_of_model_output_parameters_every: int = logging_cfg["training"][
        "create_plot_of_model_output_parameters_every"
    ]
    save_checkpoints_every: int = train_cfg["save_checkpoints_every"]
    topological_analysis_compute_estimates_every: int = topological_analysis_cfg["compute_estimates_every"]
    topological_analysis_create_projection_plot_every: int = topological_analysis_cfg["create_projection_plot_every"]
    attribution_vergence_compute_every: int = int(attribution_vergence_cfg.get("compute_every", 0))

    # # # #
    # Training loop
    training_loop_state.model.train()

    if load_checkpoint_from_dir is not None:
        iterator_rng_state = RNGStateSnapshot.capture()
        training_iterator = iter(training_loop_state.train_dataloader)
        iterator_rng_state.restore()
    else:
        training_iterator = iter(training_loop_state.train_dataloader)
    progress_bar = tqdm(
        training_iterator,
        desc="Training loop",
        total=max_steps,
        position=0,
    )
    early_stop_streak = 0
    early_stop_triggered = False
    pending = {axis: list(validation_threshold_refinement.thresholds) for axis in ("train", "val")}

    for (
        x,
        y,
    ) in progress_bar:
        milestone_this_step = False
        milestone_reasons: tuple[str, ...] = ()
        milestone_train_accuracy = None
        milestone_val_accuracy = None
        if training_log_example_batch_every > 0 and training_loop_state.step % training_log_example_batch_every == 0:
            log_example_batch(
                x=x,
                y=y,
                dataset=training_loop_state.dataset,
                step=training_loop_state.step,
                number_of_entries_in_example_batch=number_of_entries_in_example_batch,
                verbosity=verbosity,
                logger=logger,
            )

        training_logs: dict = do_training_step(
            model=training_loop_state.model,
            optimizer=training_loop_state.optimizer,
            clip_grad_norm_max_norm=optimizer_cfg["clip_grad_norm_max_norm"],
            lr_schedule=training_loop_state.lr_scheduler,
            x=x,
            y=y,
            device=training_loop_state.device,
        )
        # Example of the `training_loop_state.training_logs` dict:
        # > {
        # >     "loss": (4.739171028137207, 512),
        # >     "accuracy": (0.00390625, 512),
        # >     "attn_entropy": (0.6624060869216919, 3072),
        # >     "param_norm": (122.12102613376149, 1),
        # > }

        progress_bar.set_postfix(
            ordered_dict=combine_logs(logs=[training_logs]),
        )

        # # # #
        # Evaluation step
        completed_step = training_loop_state.step + 1
        measure_crossing = False
        if config.get("benchmark_crossings", False) and (
            any(pending.values()) or completed_step % dense_prefix_cfg["compute_every"] == 0
        ):
            snapshot = RNGStateSnapshot.capture()
            record = {"step": completed_step}
            for axis, thresholds in pending.items():
                logs = deterministic_full_split_eval(
                    model=training_loop_state.model, dataset=training_loop_state.dataset,
                    device=training_loop_state.device, batch_size=train_cfg["bsize"], split=axis)
                accuracy = float(combine_logs(logs=logs)["accuracy"])
                record[axis] = accuracy
                record[axis + "_crossed"] = bool(thresholds and accuracy >= thresholds[0])
                while thresholds and accuracy >= thresholds[0]:
                    thresholds.pop(0)
                    measure_crossing = True
                if axis == "val" and not thresholds and first_val_accuracy_milestone_step is None:
                    first_val_accuracy_milestone_step = completed_step
                    early_stop_target_step = min(2 * completed_step, max_steps)
            snapshot.restore()
            if measure_crossing or completed_step % dense_prefix_cfg["compute_every"] == 0:
                with (pathlib.Path(output_dir) / "behavior.jsonl").open("a") as handle:
                    handle.write(json.dumps(record) + "\n")
        scheduled_evaluation = (
            trajectory_schedule.includes(completed_step)
            if (
                trajectory_schedule.enabled
                and trajectory_schedule.schedule_evaluation
            )
            else completed_step % train_cfg["eval_every"] == 0
        )
        scheduled_evaluation = scheduled_evaluation or (
            early_stop_target_step is not None
            and completed_step == early_stop_target_step
        )
        if scheduled_evaluation:
            if verbosity >= Verbosity.NORMAL:
                logger.info(
                    msg=f"Running evaluation for {training_loop_state.step + 1 = } ...",  # noqa: G004 - low overhead
                )

            all_val_logs: list[dict] = do_eval_step(
                model=training_loop_state.model,
                val_dataloader=training_loop_state.val_dataloader,
                dataset=training_loop_state.dataset,
                train_cfg=train_cfg,
                validation_analysis=validation_analysis,
                device=training_loop_state.device,
                use_tqdm_for_eval_step=False,
                verbosity=verbosity,
                logger=logger,
            )

            out_log: dict = {
                "val": combine_logs(logs=all_val_logs),
                "train": combine_logs(logs=[training_logs]),
                "step": (training_loop_state.step + 1),
                "lr": float(training_loop_state.lr_scheduler.get_last_lr()[0]),
            }
            training_loop_state.training_logs = out_log

            if verbosity >= Verbosity.NORMAL:
                logger.info(
                    msg=f"{training_loop_state.training_logs}",  # noqa: G004 - low overhead
                )

            # Minimal CSV logger
            import csv
            csv_path = pathlib.Path(training_loop_state.output_dir) / "training_metrics.csv"
            write_header = not csv_path.exists()
            with open(csv_path, "a", newline="") as f:
                writer = csv.writer(f)
                if write_header:
                    writer.writerow(["step", "train_loss", "train_accuracy", "val_loss", "val_accuracy", "lr", "train_param_norm", "val_param_norm"])
                t_logs = training_loop_state.training_logs
                writer.writerow([
                    t_logs.get("step", ""),
                    t_logs.get("train", {}).get("loss", ""),
                    t_logs.get("train", {}).get("accuracy", ""),
                    t_logs.get("val", {}).get("loss", ""),
                    t_logs.get("val", {}).get("accuracy", ""),
                    t_logs.get("lr", ""),
                    t_logs.get("train", {}).get("param_norm", ""),
                    t_logs.get("val", {}).get("param_norm", ""),
                ])

            if validation_threshold_refinement.enabled:
                if (
                    threshold_checkpoint_root is None
                    or threshold_parent_checkpoint is None
                    or threshold_temp_directory is None
                ):
                    raise RuntimeError(
                        "Threshold-refinement runtime was not initialized."
                    )
                current_val_accuracy = float(
                    t_logs.get("val", {}).get("accuracy", 0.0)
                )
                pending_thresholds = crossed_thresholds(
                    val_accuracy=current_val_accuracy,
                    thresholds=validation_threshold_refinement.thresholds,
                    completed_thresholds=completed_validation_thresholds,
                )
                if pending_thresholds:
                    replay_rng_state = RNGStateSnapshot.capture()
                    try:
                        temporary_root = pathlib.Path(
                            threshold_temp_directory.name
                        )
                        right_checkpoint = _save_completed_step_checkpoint(
                            state=training_loop_state,
                            checkpoint_root=(
                                temporary_root
                                / f"right_step_{completed_step:09d}"
                            ),
                            completed_step=completed_step,
                            metadata={
                                "checkpoint_type": "validation_threshold_right_endpoint",
                                "val_accuracy": current_val_accuracy,
                            },
                            verbosity=Verbosity.QUIET,
                            logger=logger,
                        )
                        probe_counter = 0

                        def evaluate_probe(
                            target_step: int,
                            anchor_checkpoint: pathlib.Path,
                        ) -> tuple[float, pathlib.Path]:
                            nonlocal probe_counter
                            probe_counter += 1
                            return _replay_checkpoint_to_step(
                                anchor_checkpoint=pathlib.Path(
                                    anchor_checkpoint
                                ),
                                target_step=target_step,
                                checkpoint_root=(
                                    temporary_root
                                    / (
                                        f"probe_{probe_counter:04d}_"
                                        f"step_{target_step:09d}"
                                    )
                                ),
                                train_cfg=train_cfg,
                                optimizer_cfg=optimizer_cfg,
                                validation_analysis=validation_analysis,
                                device=training_loop_state.device,
                                verbosity=verbosity,
                                logger=logger,
                            )

                        for threshold in pending_thresholds:
                            parent_for_marker = threshold_parent_checkpoint
                            if threshold_parent_accuracy >= threshold:
                                refined = RefinedThreshold(
                                    threshold=threshold,
                                    completed_step=threshold_parent_step,
                                    val_accuracy=threshold_parent_accuracy,
                                    lower_step=threshold_parent_step - 1,
                                    lower_accuracy=float("nan"),
                                    probes=(
                                        ThresholdProbe(
                                            step=threshold_parent_step,
                                            val_accuracy=threshold_parent_accuracy,
                                        ),
                                    ),
                                    monotonicity_violation=False,
                                )
                                refined_checkpoint = threshold_parent_checkpoint
                            else:
                                refined, refined_checkpoint = bisect_threshold_step(
                                    threshold=threshold,
                                    left_step=threshold_parent_step,
                                    left_accuracy=threshold_parent_accuracy,
                                    right_step=completed_step,
                                    right_accuracy=current_val_accuracy,
                                    evaluate_and_checkpoint=evaluate_probe,
                                    left_checkpoint=threshold_parent_checkpoint,
                                    right_checkpoint=right_checkpoint,
                                    monotonicity_tolerance=(
                                        validation_threshold_refinement.monotonicity_tolerance
                                    ),
                                )
                            threshold_percent = int(round(threshold * 100))
                            destination = (
                                threshold_checkpoint_root
                                / f"val_{threshold_percent:03d}"
                                / (
                                    "completed_step="
                                    f"{refined.completed_step:09d}"
                                )
                            )
                            if validation_threshold_refinement.save_checkpoints:
                                threshold_parent_checkpoint = _copy_refined_checkpoint(
                                    source_checkpoint=pathlib.Path(
                                        refined_checkpoint
                                    ),
                                    destination_checkpoint=destination,
                                    threshold=threshold,
                                    result=refined,
                                    parent_checkpoint=parent_for_marker,
                                    device=training_loop_state.device,
                                    verbosity=verbosity,
                                    logger=logger,
                                )
                            else:
                                threshold_parent_checkpoint = pathlib.Path(
                                    refined_checkpoint
                                )
                            threshold_parent_step = int(refined.completed_step)
                            threshold_parent_accuracy = float(
                                refined.val_accuracy
                            )
                            completed_validation_thresholds.append(threshold)
                            marker_path = (
                                threshold_checkpoint_root
                                / f"val_{threshold_percent:03d}.json"
                            )
                            with marker_path.open("x", encoding="utf-8") as handle:
                                json.dump(
                                    {
                                        "threshold": threshold,
                                        "completed_step": refined.completed_step,
                                        "val_accuracy": refined.val_accuracy,
                                        "lower_step": refined.lower_step,
                                        "lower_accuracy": refined.lower_accuracy,
                                        "monotonicity_violation": (
                                            refined.monotonicity_violation
                                        ),
                                        "checkpoint": str(
                                            threshold_parent_checkpoint
                                        ),
                                        "shared_step_with_previous_threshold": (
                                            refined.completed_step
                                            == _checkpoint_completed_step(
                                                parent_for_marker
                                            )
                                        ),
                                    },
                                    handle,
                                    indent=2,
                                    sort_keys=True,
                                )
                                handle.write("\n")
                            if abs(threshold - 0.99) < 1e-12:
                                first_val_accuracy_milestone_step = int(
                                    refined.completed_step
                                )
                                if (
                                    early_stop_enabled
                                    and early_stop_val_accuracy_step_multiplier
                                    is not None
                                ):
                                    early_stop_target_step = (
                                        capped_val_accuracy_multiple_step(
                                            first_val_accuracy_milestone_step,
                                            early_stop_val_accuracy_step_multiplier,
                                            max_steps,
                                        )
                                    )
                    finally:
                        replay_rng_state.restore()

            if early_stop_enabled:
                completed_step = training_loop_state.step + 1
                train_accuracy = float(
                    t_logs.get("train", {}).get("accuracy", 0.0)
                )
                val_accuracy = float(
                    t_logs.get("val", {}).get("accuracy", 0.0)
                )
                if early_stop_val_accuracy_step_multiplier is not None:
                    if (
                        first_val_accuracy_milestone_step is None
                        and completed_step >= early_stop_min_step
                        and val_accuracy >= early_stop_val_accuracy
                    ):
                        first_val_accuracy_milestone_step = completed_step
                        early_stop_target_step = (
                            capped_val_accuracy_multiple_step(
                                first_val_accuracy_milestone_step,
                                early_stop_val_accuracy_step_multiplier,
                                max_steps,
                            )
                        )
                    early_stop_triggered = (
                        early_stop_target_step is not None
                        and completed_step >= early_stop_target_step
                    )
                else:
                    converged = (
                        completed_step >= early_stop_min_step
                        and train_accuracy >= early_stop_train_accuracy
                        and val_accuracy >= early_stop_val_accuracy
                    )
                    early_stop_streak = (
                        early_stop_streak + 1 if converged else 0
                    )
                    early_stop_triggered = (
                        early_stop_streak >= early_stop_patience_evals
                    )

            milestone_train_accuracy = float(
                t_logs.get("train", {}).get("accuracy", 0.0)
            )
            milestone_val_accuracy = float(
                t_logs.get("val", {}).get("accuracy", 0.0)
            )
            if use_wandb:
                # Example of the `training_loop_state.training_logs` dict:
                #
                # > {
                # >     "val": {
                # >         "loss": 4.6041805148124695,
                # >         "accuracy": 0.00927734375,
                # >         "attn_entropy": 0.7255031652748585,
                # >         "param_norm": 121.61177041725013,
                # >     },
                # >     "train": {
                # >         "loss": 4.638635158538818,
                # >         "accuracy": 0.015625,
                # >         "attn_entropy": 0.6404158473014832,
                # >         "param_norm": 121.60770918646537,
                # >     },
                # >     "step": 10,
                # >     "lr": 0.001,
                # > }
                wandb.log(
                    data=training_loop_state.training_logs,
                )

                logger.info(
                    msg=f"Running evaluation for {training_loop_state.step + 1 = } DONE",  # noqa: G004 - low overhead
                )

        # # # #
        # Embedding space analysis step

        completed_step = training_loop_state.step + 1
        milestone_reasons_list = list(
            milestone_trigger.pending_reasons(
                completed_step=completed_step,
                train_accuracy=milestone_train_accuracy,
                val_accuracy=milestone_val_accuracy,
            )
        )
        if (
            early_stop_target_step is not None
            and completed_step == early_stop_target_step
            and "val_accuracy_multiple_target"
            not in completed_milestone_reasons
        ):
            milestone_reasons_list.append("val_accuracy_multiple_target")
        milestone_reasons = tuple(milestone_reasons_list)
        milestone_this_step = bool(milestone_reasons)
        if (
            milestone_this_step
            and milestone_trigger.measure_attribution_vergence
            and not attribution_vergence_cfg.get("enabled", False)
        ):
            raise ValueError(
                "Milestone Attribution Vergence was requested, but "
                "attribution_vergence.enabled is false."
            )
        scheduled_lid = lid_trajectory_schedule.should_measure(
            completed_step,
            topological_analysis_compute_estimates_every,
        )
        scheduled_attribution = trajectory_schedule.should_measure(
            completed_step,
            attribution_vergence_compute_every,
        )
        scheduled_dense_prefix = bool(dense_prefix_cfg.get("enabled", False)) and (
            measure_crossing or completed_step % int(dense_prefix_cfg.get("compute_every", 200)) == 0
        )
        scheduled_mean_local_lid = bool(
            mean_local_lid_cfg.get("enabled", False)
        ) and mean_local_lid_schedule.should_measure(
            completed_step,
            int(mean_local_lid_cfg.get("compute_every", 200)),
        )
        analysis_rng_state = (
            RNGStateSnapshot.capture()
            if (
                milestone_this_step
                or (
                    isolate_periodic_analysis_rng
                    and (
                        scheduled_lid
                        or scheduled_attribution
                        or scheduled_dense_prefix
                        or scheduled_mean_local_lid
                    )
                )
            )
            else None
        )
        analysis_dataset_rng_state = (
            training_loop_state.dataset.rng.getstate()
            if analysis_rng_state is not None
            else None
        )
        milestone_lid = (
            milestone_this_step and milestone_trigger.measure_lid
        )
        if scheduled_lid or milestone_lid:
            do_topological_analysis_step(
                datasets_for_topological_analysis_list=training_loop_state.datasets_for_topological_analysis_list,
                model=training_loop_state.model,
                output_dir=training_loop_state.output_dir,
                topological_analysis_cfg=topological_analysis_cfg,
                step=training_loop_state.step,
                topological_analysis_create_projection_plot_every=topological_analysis_create_projection_plot_every,
                use_wandb=use_wandb,
                device=training_loop_state.device,
                verbosity=verbosity,
                logger=logger,
            )

        # # # #
        # Attribution Vergence analysis step
        milestone_attribution = (
            milestone_this_step
            and milestone_trigger.measure_attribution_vergence
        )
        if (
            attribution_vergence_cfg.get("enabled", False)
            and (scheduled_attribution or milestone_attribution)
        ):
            from grokking.scripts.attribution_vergence_step import do_attribution_vergence_step

            av_logs = do_attribution_vergence_step(
                dataset=training_loop_state.dataset,
                model=training_loop_state.model,
                output_dir=training_loop_state.output_dir,
                av_cfg=attribution_vergence_cfg,
                step=training_loop_state.step + 1,
                device=training_loop_state.device,
                verbosity=verbosity,
                logger=logger,
            )
            if use_wandb and av_logs:
                wandb.log(
                    data={
                        **{f"attribution_vergence/{key}": value for key, value in av_logs.items()},
                        "step": training_loop_state.step + 1,
                    },
                )

        if scheduled_dense_prefix:
            from grokking.scripts.dense_prefix_measurement import (
                do_dense_prefix_measurement,
            )

            do_dense_prefix_measurement(
                dataset=training_loop_state.dataset,
                topology_datasets=(
                    training_loop_state.datasets_for_topological_analysis_list
                ),
                model=training_loop_state.model,
                output_dir=training_loop_state.output_dir,
                attribution_config=attribution_vergence_cfg,
                step=completed_step,
                device=training_loop_state.device,
                compute_global_lid=bool(
                    dense_prefix_cfg.get("compute_global_lid", True)
                ),
                verbosity=verbosity,
                logger=logger,
            )

        if scheduled_mean_local_lid:
            from grokking.scripts.mean_local_lid_measurement import (
                do_mean_local_lid_measurement,
            )

            do_mean_local_lid_measurement(
                dataset=training_loop_state.dataset,
                topology_datasets=(
                    training_loop_state.datasets_for_topological_analysis_list
                ),
                model=training_loop_state.model,
                output_dir=training_loop_state.output_dir,
                step=completed_step,
                device=training_loop_state.device,
                example_sample_size=int(
                    mean_local_lid_cfg.get("sample_size", 1024)
                ),
                example_sample_sizes=(
                    tuple(int(value) for value in mean_local_lid_cfg["sample_sizes"])
                    if mean_local_lid_cfg.get("sample_sizes") is not None
                    else None
                ),
                k=int(mean_local_lid_cfg.get("k", 64)),
            )

        # Periodic analysis must not perturb the subsequent training trajectory.
        # Restore all random streams before serializing an event checkpoint or
        # advancing to the next optimizer step.
        if analysis_rng_state is not None:
            analysis_rng_state.restore()
            if analysis_dataset_rng_state is None:
                raise RuntimeError("Dataset RNG state was not captured.")
            training_loop_state.dataset.rng.setstate(
                analysis_dataset_rng_state
            )

        if milestone_this_step:
            if analysis_rng_state is None:
                raise RuntimeError("Milestone RNG state was not captured.")
            checkpoint_relative_path: pathlib.Path | None = None
            if milestone_trigger.save_checkpoint:
                checkpoint_relative_path = milestone_checkpoint_relative_path(
                    completed_step
                )
                training_loop_state.save_to_folder(
                    checkpoints_root_dir=(
                        pathlib.Path(training_loop_state.output_dir)
                        / checkpoint_relative_path
                    ),
                    metadata={
                        "schema_version": 1,
                        "checkpoint_type": "milestone_analysis",
                        "completed_step": completed_step,
                        "training_loop_step": int(training_loop_state.step),
                        "reasons": list(milestone_reasons),
                        "train_accuracy": milestone_train_accuracy,
                        "val_accuracy": milestone_val_accuracy,
                    },
                    refuse_existing=True,
                    verbosity=verbosity,
                    logger=logger,
                )
            milestone_trigger.mark_measured(
                reason
                for reason in milestone_reasons
                if reason != "val_accuracy_multiple_target"
            )
            marker_payload = {
                "step": completed_step,
                "reasons": list(milestone_reasons),
                "train_accuracy": milestone_train_accuracy,
                "val_accuracy": milestone_val_accuracy,
                "train_accuracy_threshold": (
                    milestone_trigger.train_accuracy
                ),
                "val_accuracy_threshold": milestone_trigger.val_accuracy,
                "attribution_vergence": (
                    milestone_trigger.measure_attribution_vergence
                ),
                "lid": milestone_trigger.measure_lid,
                "checkpoint_saved": milestone_trigger.save_checkpoint,
                "checkpoint_path": (
                    checkpoint_relative_path.as_posix()
                    if checkpoint_relative_path is not None
                    else None
                ),
            }
            milestone_marker_dir.mkdir(parents=True, exist_ok=True)
            marker_path = (
                milestone_marker_dir / f"step_{completed_step:09d}.json"
            )
            with marker_path.open("x", encoding="utf-8") as handle:
                json.dump(
                    marker_payload,
                    handle,
                    indent=2,
                    sort_keys=True,
                )
                handle.write("\n")

        # # # #
        # Analyse the model parameters
        if (
            training_create_plot_of_model_output_parameters_every > 0
            and (training_loop_state.step + 1) % training_create_plot_of_model_output_parameters_every == 0
        ):
            if verbosity >= Verbosity.NORMAL:
                logger.info(
                    msg="Creating plot of output layer ...",
                )

            output_layer: torch.nn.modules.linear.Linear = training_loop_state.model.transformer.output

            # Example shapes for p=97:
            # > output_layer.weight.shape
            # > torch.Size([97, 128])
            # > output_layer.bias.shape
            # > torch.Size([97])

            output_layer_weight_np: np.ndarray = output_layer.weight.cpu().detach().numpy()
            # The vectors in the output layer correspond to the input_ids
            # in the same order.
            output_layer_input_and_hidden_states_array = InputAndHiddenStatesArray(
                input_x=list(range(0, output_layer_weight_np.shape[0])),
                hidden_states=output_layer_weight_np,
            )

            local_estimates_plot_config = LocalEstimatesPlotConfig(
                pca_n_components=None,  # Skip the PCA step
                saving=PlotSavingConfig(
                    save_html=False,  # Since the .html is quite large, we skip saving it for now
                    save_pdf=True,
                    save_csv=True,
                ),
            )

            saved_plots_output_layer_root_dir: pathlib.Path = pathlib.Path(
                output_dir,
                "plots",
                "output_layer_projection",
                f"step+1={training_loop_state.step + 1}",
            )

            generate_tsne_visualizations(
                input_and_hidden_states_array=output_layer_input_and_hidden_states_array,
                pointwise_results_array_np=None,
                local_estimates_plot_config=local_estimates_plot_config,
                saved_plots_root_dir=saved_plots_output_layer_root_dir,
                verbosity=verbosity,
                logger=logger,
            )

            if verbosity >= Verbosity.NORMAL:
                logger.info(
                    msg="Creating plot of output layer DONE",
                )

        # # # #
        # Optionally: Save the model, optimizer and dataloader
        #
        # Notes:
        # - We use `step + 1` here,
        #   because we do not want to save the model for step == 0,
        #   i.e., at the beginning of training.
        # - We save the dataloaders at the end of the training loop step,
        #   so that we can resume training from the last checkpoint,
        #   and the iterable loaders are at the correct position for the next step.
        if save_checkpoints_every > 0 and (training_loop_state.step + 1) % save_checkpoints_every == 0:
            training_loop_state.save_to_folder(
                verbosity=verbosity,
                logger=logger,
            )

        # # # #
        # Finalize training loop step
        training_loop_state.step += 1  # >>> noqa: SIM113 - we want to have manual control over the step variable

        # Break condition
        if early_stop_triggered:
            if early_stop_val_accuracy_step_multiplier is not None:
                logger.info(
                    "Training loop finished after %s steps at min(%s * first "
                    "Val-threshold step %s, max_steps=%s).",
                    training_loop_state.step,
                    early_stop_val_accuracy_step_multiplier,
                    first_val_accuracy_milestone_step,
                    max_steps,
                )
            else:
                logger.info(
                    "Training loop finished after %s steps because train and "
                    "validation accuracy met the scan early-stop thresholds "
                    "for %s consecutive evaluations.",
                    training_loop_state.step,
                    early_stop_patience_evals,
                )
            break
        if max_steps is not None and training_loop_state.step >= max_steps:
            logger.info(
                msg=f"Training loop finished after {training_loop_state.step} steps by reaching max steps.",
            )
            break

    if threshold_temp_directory is not None:
        threshold_temp_directory.cleanup()


def log_example_batch(
    x: torch.Tensor,
    y: torch.Tensor,
    dataset: AbstractDataset,
    step: int,
    number_of_entries_in_example_batch: int,
    verbosity: Verbosity = Verbosity.NORMAL,
    logger: logging.Logger = default_logger,
) -> None:
    """Log an example batch of data."""
    if verbosity >= Verbosity.NORMAL:
        logger.info(
            msg=f"Logging example batch for {step = } ...",  # noqa: G004 - low overhead
        )
        logger.info(
            msg=f"{x.shape = }; {y.shape = }",  # noqa: G004 - low overhead
        )

        # Comment about decoding:
        # `train_dataloader.dataset` is a GroupDataset, we need to go one level deeper to access the instance
        # which inherits from AbstractDataset and provides the decode method.
        # > train_dataloader.dataset.dataset.decode(x[0])
        # Here we still have access to the original dataset, so we can just use this for decoding.

    number_of_entries_to_log: int = min(
        number_of_entries_in_example_batch,
        len(x),
    )
    collected_examples_list: list = [
        batch_to_table_entry(
            x=x,
            y=y,
            index=i,
            dataset=dataset,
        )
        for i in range(number_of_entries_to_log)
    ]
    collected_examples_df: pd.DataFrame = pd.DataFrame(
        data=collected_examples_list,
    )

    table_str: str = rich_table_to_string(
        df=collected_examples_df,
        max_rows=number_of_entries_in_example_batch,
    )
    if verbosity >= Verbosity.NORMAL:
        logger.info(
            msg=f"Example batch for {step = }:\n{table_str}",  # noqa: G004 - low overhead
        )


def batch_to_table_entry(
    x: torch.Tensor,
    y: torch.Tensor,
    index: int,
    dataset: AbstractDataset,
) -> dict:
    """Convert a batch to a table entry."""
    entry: dict = {
        "x": x[index].cpu().numpy().tolist(),
        "x_decoded": dataset.decode(sequence=x[index]),
        "y": y[index].cpu().numpy().tolist(),
    }
    return entry


def do_training_step(
    model: GrokkModel,
    optimizer: torch.optim.Optimizer,
    clip_grad_norm_max_norm: float | None,
    lr_schedule: torch.optim.lr_scheduler.LRScheduler,
    x: torch.Tensor,
    y: torch.Tensor,
    device: torch.device,
) -> dict:
    (
        loss,
        logs,
    ) = model.get_loss(
        x=x.to(device=device),
        y=y.to(device=device),
    )

    optimizer.zero_grad()
    loss.backward()

    # Notes:
    # - Using instructions from here:
    #   https://stackoverflow.com/questions/54716377/how-to-do-gradient-clipping-in-pytorch
    # - The gradient norm clipping works in place
    if clip_grad_norm_max_norm is not None:
        torch.nn.utils.clip_grad_norm_(
            parameters=model.parameters(),
            max_norm=clip_grad_norm_max_norm,
        )

    optimizer.step()
    lr_schedule.step()

    return logs


def do_eval_step(
    model: GrokkModel,
    val_dataloader: DataLoader,
    dataset: AbstractDataset,
    train_cfg: dict,
    validation_analysis: ValidationAnalysisConfig,
    device: torch.device,
    *,
    use_tqdm_for_eval_step: bool = False,
    verbosity: Verbosity = Verbosity.NORMAL,
    logger: logging.Logger = default_logger,
) -> list[dict]:
    if validation_analysis.strategy == "deterministic_full_split":
        return deterministic_full_split_eval(
            model=model,
            dataset=dataset,
            device=device,
            batch_size=(
                validation_analysis.batch_size or int(train_cfg["bsize"])
            ),
            split="val",
        )

    model.eval()

    num_eval_batches = train_cfg["eval_batches"]

    eval_iterable = enumerate(
        iterable=val_dataloader,
    )
    if use_tqdm_for_eval_step:
        eval_iterable = tqdm(
            eval_iterable,
            desc="Evaluating validation data.",
            total=num_eval_batches,
        )

    with torch.no_grad():
        all_val_logs = []
        for (
            i,
            (
                val_x,
                val_y,
            ),
        ) in eval_iterable:
            if i >= num_eval_batches:
                break

            (
                _,
                val_logs,
            ) = model.get_loss(
                val_x.to(device),
                val_y.to(device),
            )
            all_val_logs.append(
                val_logs,
            )

    model.train()

    return all_val_logs


@hydra.main(
    config_path="../../config",
    config_name="train_grokk",
    version_base="1.3",
)
def main(
    cfg: DictConfig,
) -> None:
    """Train the model."""
    logger: logging.Logger = global_logger
    verbosity: Verbosity = Verbosity.NORMAL

    if verbosity >= Verbosity.NORMAL:
        logger.info(
            msg="Main function ...",
        )

    cfg_as_container = OmegaConf.to_container(
        cfg=cfg,
        resolve=True,
    )
    if not isinstance(
        cfg_as_container,
        dict,
    ):
        msg = "The configuration must be a dictionary."
        raise TypeError(
            msg,
        )
    config: dict = cfg_as_container

    cwd: pathlib.Path = pathlib.Path.cwd()
    hydra_output_dir = hydra.core.hydra_config.HydraConfig.get().runtime.output_dir  # type: ignore - problem with this import type

    if verbosity >= Verbosity.NORMAL:
        logger.info(
            msg=f"Current working directory:\n{cwd = }",  # noqa: G004 - low overhead
        )
        logger.info(
            msg=f"Hydra output directory:\n{hydra_output_dir = }",  # noqa: G004 - low overhead
        )

    wandb_cfg: dict = config["wandb"]
    use_wandb: bool = wandb_cfg["use_wandb"]

    if use_wandb:
        logger.info(
            msg=f"Initializing wandb with project name: {wandb_cfg['wandb_project']}",  # noqa: G004 - low overhead
        )

        # Save wandb files to a subdirectory with the project name
        wandb_output_dir = pathlib.Path(
            GROKKING_REPOSITORY_BASE_PATH,
            wandb_cfg["wandb_dir"],
        )
        if not wandb_output_dir.exists():
            logger.info(
                msg=f"Creating wandb output directory:\n{wandb_output_dir=}",  # noqa: G004 - low overhead
            )
            wandb_output_dir.mkdir(
                parents=True,
                exist_ok=True,
            )

        wandb.init(
            project=wandb_cfg["wandb_project"],
            dir=wandb_output_dir,
            notes=wandb_cfg["wandb_notes"],
            config=config,
        )

    if verbosity >= Verbosity.NORMAL:
        logger.info(
            msg="Calling train() function ...",
        )

    train(
        config=config,
        output_dir=hydra_output_dir,
        verbosity=verbosity,
        logger=logger,
    )

    if verbosity >= Verbosity.NORMAL:
        logger.info(
            msg="Calling train() function DONE",
        )

    if use_wandb:
        logger.info(
            msg="Finishing wandb project.",
        )
        wandb.finish()

    if verbosity >= Verbosity.NORMAL:
        logger.info(
            msg="Main function DONE",
        )


if __name__ == "__main__":
    main()
