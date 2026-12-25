# Extend and compare

Run this example after [installing the toolkit](installation.md). For comparisons, first [generate the benchmark runs](benchmarks.md).

```python
import numpy as np
from attribution_vergence import components, vergence, module_vergence

field = np.array([[[[1.0], [1.0]], [[1.0], [0.0]]]])
pre, post = components(field)
print(vergence(field))         # [[1., 0.]] bits
print(module_vergence(field))  # [0.66666667]
```

The axes are sample, optional aggregation-node indices, route and output coordinate. At each node, `components` returns pre-aggregation and post-aggregation local complexity. Their difference is local Attribution Vergence.

`module_vergence` weights the local values by local output importance. Here the two nodes have importance 2 and 1, so their module output importance is 3 and their weighted mean is 2/3 bits. See the [worked example](measures.md#worked-example).

*When local output importance is zero, local Attribution Vergence is undefined. The NumPy interface returns NaN at that node and assigns it zero weight. When total module output importance is zero, the default module score is zero as a numerical placeholder.*

For a new application, map the model's module inputs to routes and output coordinates. Check that the sum over routes recovers the corresponding output attribution before interpreting the score. For image paths, [measure_path](../attribution_vergence/path.py) includes examples for attention and depthwise convolution.

For another interpretability method, compute the candidate indicator during training or from the regenerated images. The scorer accepts scalar measurements directly. It does not require route attributions.

| Track | What to provide | Example |
|---|---|---|
| Grokking | A column named `my_score` in each training CSV, one value per measured step and site for the 1,024-example prefix across all eight sites | `python score_runs.py train --metric my_score` |
| Transfer | A `my_score` array of shape [100, sites] in each `profiles_10.npz`, aligned to `pairs` and computed from the source alone. Retain the three similarity arrays for evaluation. | `python score_runs.py generate --metric my_score` |

Keep the original tasks, seeds, sample identities and splits for direct comparisons. Report the candidate sites and any additional information your method requires. For new generators, extend [the factory](../runtime/generation/sources_root/adv_exp_excecute/factory/generators_builder.py), generator configuration and weight map.

Both launch commands accept `--output DIR`. Supply the same root to scoring. Matching completed commands are skipped. Choose a fresh root after changing a model, weight, source file or configuration. The score report lists column names, per-group estimates and equal-weight means.

[Back to the overview](../README.md)
