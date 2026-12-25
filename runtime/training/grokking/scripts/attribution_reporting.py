"""Configuration-driven public metric columns shared by attribution exporters."""

from __future__ import annotations

import math
from typing import Any, Mapping

from interpret.core.contracts import RenyiSpec
from interpret.core.numerics import renyi_order_label


def reported_metric_keys(config: Mapping[str, Any], *, diagnostics: bool = False) -> tuple[str, ...]:
    orders = sorted(
        RenyiSpec.from_config(config.get("renyi")).orders,
        key=lambda order: (math.isinf(order), order),
    )
    keys = []
    for order in orders:
        label = renyi_order_label(order)
        keys.extend((
            f"H{label}_S", "D_S" if label == "2" else f"D{label}_S",
            f"H{label}_A", "D_A" if label == "2" else f"D{label}_A",
            f"H{label}_pA", "D_pA" if label == "2" else f"D{label}_pA",
            "V_A" if label == "2" else f"V{label}_A",
        ))
    keys.extend(("V_A_geo", "V_A_alg"))
    if diagnostics:
        keys.append("V_A_decomposition_error")
    keys.append("S")
    return tuple(keys)
