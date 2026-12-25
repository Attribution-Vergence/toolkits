# Shared Mathematical Core

This package owns the endpoint-transition final-field algorithm used by
the canonical typed runtime. It does not capture models, refine model
input paths, reduce population results, or write experiment files.

| Module | Ownership |
| --- | --- |
| `numerics.py` | Stable norm moments, active floors, logarithms and Renyi terms. |
| `contracts.py` | Shared layouts, axis specifications, norm/moment and source-measure contracts. |
| `observations.py` | Adjacent-observation and explicit path/sample transition construction. |
| `fields.py` | Fiber integration, representation normalization and sufficient moments. |
| `increments.py` | Dynamic full/value-only transition and fixed routing increment formulas. |
| `strategies.py` | Streaming and bounded source-chunk accumulation; no `compute()`/publication. |
| `final_state.py` | Canonical `FinalAttributionState` and pure `LocalStatistics`. |
| `statistics.py` | Local H/D/V and raw terminal mass from the final state. |

The canonical final fields are `attribution_field`, `aggregated_attribution`,
`source_l2_norm_sum`, `pre_l1`, `pre_l2_sq`, and `source_measure`. Field layout is
`[sample, *local, *source, *feature]`; aggregated attribution omits source axes.
Rényi moments can replace a retained field in factorized accumulation.

`local_output_importance` is the L1 norm of aggregated attribution at each
node, computed in the native tensor dtype. See [Mathematical definitions](../../docs/measures.md).
It is separate from the float64 norm moment and the active reduction denominator.
Population/sample reduction remains a separate runtime stage.

The typed runtime consumes the final/local contracts directly. Mathematical
kernels have one owner.
Numeric acceptance uses `../tests/data/statistics_reference.json`, recorded before
removal of the old sources, with dtype, representation and reduction coverage.

See [Interpret](../README.md) for capture, execution and delivery.
