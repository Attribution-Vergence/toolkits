"""Population summaries of completed per-sample measurements."""
from typing import Sequence, Dict, Mapping, Any
import math
import torch

def summarize_global_values(values: Sequence[float]) -> Dict[str, float | int]:
    """Reduce sample-level values to one ``Global x Module`` summary."""

    if not values:
        return {
            "mean": 0.0,
            "std": 0.0,
            "ci95_lower": 0.0,
            "ci95_upper": 0.0,
            "ci95_width": 0.0,
            "n_samples": 0,
        }
    tensor = torch.as_tensor(values, dtype=torch.float64)
    mean = float(tensor.mean().item())
    std = float(tensor.std(unbiased=False).item())
    n = int(tensor.numel())
    ci95 = 1.96 * std / math.sqrt(n)
    return {
        "mean": mean,
        "std": std,
        "ci95_lower": mean - ci95,
        "ci95_upper": mean + ci95,
        "ci95_width": 2.0 * ci95,
        "n_samples": n,
    }

def reduce_sample_modules_to_global(
    sample_modules: Sequence[Mapping[str, Mapping[str, float]]],
) -> Dict[str, Dict[str, Dict[str, float | int]]]:
    """Reduce ``Sample x Module`` dictionaries to ``Global x Module`` stats."""

    collected: Dict[str, Dict[str, list[float]]] = {}
    for sample in sample_modules:
        for module_name, module_metrics in sample.items():
            module_store = collected.setdefault(module_name, {})
            for metric_name, value in module_metrics.items():
                if isinstance(value, (int, float)):
                    module_store.setdefault(metric_name, []).append(float(value))

    return {
        module_name: {
            metric_name: summarize_global_values(values)
            for metric_name, values in module_metrics.items()
        }
        for module_name, module_metrics in collected.items()
    }
