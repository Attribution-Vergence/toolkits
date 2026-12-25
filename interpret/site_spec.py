"""Module-independent specification of logical attribution sites."""

from dataclasses import dataclass
from enum import Enum
from numbers import Integral
from typing import Any, Mapping, Optional, Sequence, Tuple

import torch


class OutputTokenMode(str, Enum):
    """Selection mode for output-token sites on a query-like module axis."""

    ALL = "all"
    INDICES = "indices"


@dataclass(frozen=True)
class OutputTokenSpec:
    """Select logical output-token sites without module-specific public names.

    Explicit indices preserve config order and may be negative. They are
    resolved against the runtime output-token count.
    """

    mode: OutputTokenMode = OutputTokenMode.ALL
    indices: Tuple[int, ...] = ()

    @classmethod
    def from_config(cls, config: Optional[Mapping[str, Any]]) -> "OutputTokenSpec":
        data = dict(config or {})
        unknown = set(data) - {"mode", "indices"}
        if unknown:
            raise ValueError(f"Unknown attribution_tokens keys: {', '.join(sorted(unknown))}")
        try:
            mode = OutputTokenMode(str(data.get("mode", OutputTokenMode.ALL.value)).lower())
        except ValueError as exc:
            available = ", ".join(item.value for item in OutputTokenMode)
            raise ValueError(f"Unknown output-token mode. Available: {available}") from exc

        raw_indices = data.get("indices", ())
        if isinstance(raw_indices, (str, bytes)) or not isinstance(raw_indices, Sequence):
            raise TypeError("attribution_tokens.indices must be a sequence of integers.")
        if any(isinstance(index, bool) or not isinstance(index, Integral) for index in raw_indices):
            raise TypeError("attribution_tokens.indices must contain only integers.")
        indices = tuple(int(index) for index in raw_indices)
        if len(set(indices)) != len(indices):
            raise ValueError("attribution_tokens.indices must not contain duplicates.")
        if mode == OutputTokenMode.ALL and indices:
            raise ValueError("attribution_tokens.indices must be empty when mode='all'.")
        if mode == OutputTokenMode.INDICES and not indices:
            raise ValueError("attribution_tokens.indices must be non-empty when mode='indices'.")
        return cls(mode=mode, indices=indices)

    @property
    def explicit_count(self) -> Optional[int]:
        """Return the site count, or ``None`` when every token is selected."""

        return len(self.indices) if self.mode == OutputTokenMode.INDICES else None

    def resolve_indices(self, output_token_count: int) -> Tuple[int, ...]:
        if output_token_count < 1:
            raise ValueError("output_token_count must be positive.")
        if self.mode == OutputTokenMode.ALL:
            return tuple(range(output_token_count))

        resolved = tuple(
            index + output_token_count if index < 0 else index
            for index in self.indices
        )
        invalid = [index for index in resolved if index < 0 or index >= output_token_count]
        if invalid:
            raise IndexError(
                f"Output-token indices {invalid} are outside [0, {output_token_count})."
            )
        if len(set(resolved)) != len(resolved):
            raise ValueError(
                "attribution_tokens.indices resolve to duplicate output tokens at runtime."
            )
        return resolved

    def select(self, value: torch.Tensor, *, dim: int) -> torch.Tensor:
        """Select output-token sites along ``dim`` while preserving axis rank."""

        if self.mode == OutputTokenMode.ALL:
            return value
        normalized_dim = dim if dim >= 0 else value.ndim + dim
        if normalized_dim < 0 or normalized_dim >= value.ndim:
            raise IndexError(f"Output-token dimension {dim} is invalid for rank-{value.ndim} tensor.")
        indices = self.resolve_indices(value.shape[normalized_dim])
        index = torch.tensor(indices, device=value.device, dtype=torch.long)
        return value.index_select(normalized_dim, index)
