"""Deterministic validation over an explicit dataset split."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import torch


@dataclass(frozen=True)
class ValidationAnalysisConfig:
    """Validation policy used for trajectory and threshold measurements."""

    strategy: str = "sampled_batches"
    batch_size: int | None = None

    @classmethod
    def from_config(
        cls,
        config: Mapping[str, Any] | None,
    ) -> "ValidationAnalysisConfig":
        data = dict(config or {})
        unknown = set(data) - {"strategy", "batch_size"}
        if unknown:
            raise ValueError(
                "Unknown validation_analysis config keys: "
                + ", ".join(sorted(unknown))
            )
        strategy = str(data.get("strategy", "sampled_batches"))
        if strategy not in {"sampled_batches", "deterministic_full_split"}:
            raise ValueError(
                "validation_analysis.strategy must be 'sampled_batches' or "
                "'deterministic_full_split'."
            )
        batch_size = data.get("batch_size")
        if batch_size is not None and int(batch_size) < 1:
            raise ValueError("validation_analysis.batch_size must be positive.")
        return cls(
            strategy=strategy,
            batch_size=None if batch_size is None else int(batch_size),
        )


def deterministic_full_split_eval(
    *,
    model: torch.nn.Module,
    dataset: Any,
    device: torch.device,
    batch_size: int,
    split: str = "val",
) -> list[dict[str, Any]]:
    """Evaluate every example in a split without advancing dataset RNG.

    The split order is the frozen ``train_pairs``/``val_pairs`` order created
    during dataset construction. Each example is fetched by explicit pair ID,
    so validation cannot alter the training-example stream.
    """

    if split not in {"train", "val"}:
        raise ValueError("split must be 'train' or 'val'.")
    if batch_size < 1:
        raise ValueError("batch_size must be positive.")
    pair_ids = list(getattr(dataset, f"{split}_pairs"))
    if not pair_ids:
        raise ValueError(f"The {split} split is empty.")

    was_training = model.training
    model.eval()
    logs: list[dict[str, Any]] = []
    try:
        with torch.no_grad():
            for start in range(0, len(pair_ids), batch_size):
                examples = [
                    dataset.fetch_example(pair_id)
                    for pair_id in pair_ids[start : start + batch_size]
                ]
                inputs = torch.tensor(
                    [example[0] for example in examples],
                    dtype=torch.long,
                    device=device,
                )
                labels = torch.tensor(
                    [example[1] for example in examples],
                    dtype=torch.long,
                    device=device,
                )
                _, batch_logs = model.get_loss(x=inputs, y=labels)
                logs.append(batch_logs)
    finally:
        model.train(was_training)
    return logs
