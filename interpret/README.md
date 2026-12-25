# Attribution runtime

Grokking and image measurements share the same PyTorch runtime. Start with [measurement.py](measurement.py) for a complete path, [bindings.py](bindings.py) for a new model, or [core](core/) for the underlying mathematics.

## Ownership And Data Flow

```text
model-input path + objective + SiteSpec/TensorBinding
  -> paths.refine_piecewise_path -> execution.run_endpoint_path
  -> capture.CaptureSession -> sites.AttributionSite.observe
  -> ModuleObservation -> PathObservationBatch / ModuleTransition
  -> backends -> AttributionIncrement -> accumulation / strategies
  -> FinalAttributionState -> statistics -> LocalResult
  -> reduction.reduce_locals -> PerSampleResult, one per token scope
  -> concatenate_samples / optional combine_layers
  -> aggregate_samples -> AggregateResult -> results serialization
```

| Module | Responsibility |
| --- | --- |
| `contracts.py` | Stage types, site/sample identity, protocol and reduction metadata. |
| `sites.py` | Explicit model bindings and conversion to module-independent observations. |
| `capture.py` | Hooks, local output gradients and scoped model/RNG restoration. |
| `routing.py` | Shared routing descriptions and coefficient builders. |
| `routing_provider.py` | Fixed-coefficient providers using the shared routing builders. |
| `execution.py` | Endpoint path scheduling, separate path and dataset sample axes. |
| `backends/` | Dynamic/fixed capabilities and canonical increment dispatch. |
| `strategies.py` | Aliases of the shared streaming/factorized state implementations. |
| `accumulation.py` | State lifecycle, strategy selection and memory estimates. |
| `statistics.py` | Typed local statistics directly from the shared final state. |
| `reduction.py` | Token scopes, per-sample reduction, chunk and layer operations. |
| `results.py` | Strict JSON/CSV serialization; no entropy or Vergence arithmetic. |
| `bindings.py` | Model descriptor frontend `site_from_property`; never reads metrics. |

Stage mappings are immutable; callers must also treat tensor storage as read-only.
`LocalResult` cannot be passed to the population aggregator. Canonical observations
and increments are shared core contracts, not conversions through metric dictionaries.
Consumers expose `final_state()` and `local_result()`. The executor delivers
`observe_module_batch`; capture and execution import no experiment packages.
`measurement.measure_path` provides a configured-site frontend and preserves
model/RNG state around the complete measurement.

## Core statistics

The first three statistics describe the local complexity of attribution organization. Module output importance measures the total attribution magnitude over the selected aggregation nodes. See [Mathematical definitions](../docs/measures.md) for the notation and a worked example.

| Module-level statistic | Report name | Output key |
|---|---| --- |
| $\mathbb V_{\mathbb A}^{(m)}(\mathbf S^F)$ | **Attribution Vergence** | `V_A` |
| $\log_2\mathrm D^{(m)}(\mathbf S^F)$ | **Pre-aggregation local complexity** | `H2_S` |
| $\log_2\mathrm D^{(m)}(\mathbb A[\mathbf S^F])$ | **Post-aggregation local complexity** | `H2_A` |
| $I^{(m)}(\mathbf S^F)$ | **Module output importance** | `output_importance` |

## Reduction and terminology

By default, `post_l1` weights each active node by its local output importance.
The three complexity statistics share these weights. Alternative modes include
`post_signed_abs` and `uniform`. For each sample, `reduce_locals` computes
module scores and exponentiates the two weighted log effective dimensionalities
to obtain `D_S` and `D_A`. Then `aggregate_samples` averages each field across samples.

*For zero total weight, the default `zero_mass` policy returns placeholders
of zero for the three complexity statistics and one for the derived effective dimensionalities.*

Unequal sample chunks are concatenated by sample ID, not averaged as chunk means.
Repeated IDs and mismatched protocol/site/reduction metadata are errors.
Layer `mean`/`sum` operates on aligned per-sample results and records constituent
sites. Combined dimensions are mean/sum of the per-layer dimensions, not exp2
of combined entropy. Non-composable count/cancellation diagnostics are omitted.

| Field | Meaning |
| --- | --- |
| `module_input` | Captured module-source activation, not the model path input. |
| `module_output` | Raw module aggregation output; not aggregated attribution. |
| `routing_coefficients` | Path-dependent coefficients used by module forward. |
| `attribution_field` | Input-edge attribution field accumulated along the path. |
| `aggregated_attribution` | Output attribution field after aggregation over routes. |
| `local_signed_mass` | Signed sum across features at each local node. |
| `local_output_importance` | Local output importance, the L1 norm of aggregated attribution at each node. |
| `signed_attribution_mass` | Selected signed sum per sample. |
| `output_importance` | Module output importance, summed over selected nodes before active masking. |
| `effective_reduction_mass` | Active-masked selected post-L1 sum. |
| `reduction_weight_sum` | Active-masked denominator for the selected mode. |
| `source_l2_norm_sum` | Measure-weighted sum of per-source L2 norms, not sqrt of total energy. |
| `routing_intensity` | Absolute source-routing intensity, not output importance. |

Token scopes are identities, not `token_group.last.*` aliases. Source positions
are module coordinates: selecting the last output does not restrict later-layer
sources to raw model-input operand positions. The public metric names remain
`H2_S/D_S/H2_A/D_A/H2_pA/D_pA/V_A/V_A_geo/V_A_alg`; no alpha/gamma/delta aliases.
`source_measure=explicit` means a descriptor exists, not that it is nonuniform.

## Experiment adapters

The [training adapter](../runtime/training/grokking/scripts/attribution_vergence_step.py) binds attention probes and MLP projections, then calls `create_consumers` and `run_endpoint_path`. The [prefix reader](../runtime/training/grokking/scripts/dense_prefix_measurement.py) combines per-sample results in fixed sample order and writes `dense_prefix/attribution_metrics_v2.csv`.

The [image adapter](../attribution_vergence/path.py) calls `interpret.measurement.measure_path` for each layer. CLIP vision attention exposes query, key and value projections and the input to the output projection. The adapter reconstructs the unmasked attention weights and checks the attention output before estimating contributions. Depthwise convolution uses the fixed routing provider. Both adapters reduce local statistics with `reduce_locals`.

## Tests

From the repository root with the experiment dependencies installed, run:

```bash
python -m pip install pytest
python -m pytest -q interpret
python check_measurement.py
python check_generation.py
```

*The numerical fixture in tests/data contains expected statistics for synthetic test cases. It contains no trained weights or benchmark observations.*
