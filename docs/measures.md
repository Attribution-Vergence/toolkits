# Mathematical definitions

*This guide briefly summarizes the four core statistics. For the full mathematical formulation and proofs, refer to [our paper](https://arxiv.org/pdf/2612.40643).*

Attribution Vergence describes how aggregation changes the local complexity of attribution organization. Three statistics describe the distribution of attribution before, after and relative to aggregation. A fourth measures its total magnitude at the module output.

## Four module statistics

Let $F$ be the scalar attribution objective and $m$ the module under study, such as first-layer attention. The superscript $(m)$ labels the module. The superscript $F$ identifies the objective.

| Module-level statistic | Report name | Output key |
|---|---| --- |
| $\mathbb V_{\mathbb A}^{(m)}(\mathbf S^F)$ | **Attribution Vergence** | `V_A` |
| $\log_2\mathrm D^{(m)}(\mathbf S^F)$ | **Pre-aggregation local complexity** | `H2_S` |
| $\log_2\mathrm D^{(m)}(\mathbb A[\mathbf S^F])$ | **Post-aggregation local complexity** | `H2_A` |
| $I^{(m)}(\mathbf S^F)$ | **Module output importance** | `output_importance` |

The [Grokking benchmark](benchmarks.md#train-grokking-models) takes $F$ to be the log odds of the correct class. The [transfer benchmark](benchmarks.md#generate-the-transfer-benchmark) takes $F$ to be the Euclidean distance between normalized source image embeddings at the current path point and the clean endpoint.

## Aggregation Node formulation

An **Aggregation Node** $i$ combines incoming features into one output tensor $\mathbf O_i$. For example, an attention head at a query position combines values from source tokens. A depthwise convolution combines inputs from kernel offsets at each output position.

Let $y$ index output coordinates and $z$ index incoming routes. The model combines features $X_{i,y,z}$ with routing weights $w_{i,y,z}$. The attribution aggregation operator $\mathbb A_i$ sums the corresponding input-edge attributions.

$$
\mathbf O_{i,y}=\sum_z w_{i,y,z} X_{i,y,z},
\qquad
\mathbb A_i[\mathbf S_i^F]_y=\sum_z \mathbf S^F_{i,y,z}.
$$

The input-edge attribution field $\mathbf S_i^F$ already accounts for routing weights. For methods that preserve attribution across the node, summing over routes recovers the output attribution for objective $F$.

## Local measurements

For a nonzero vector $\boldsymbol v$, Rényi-2 effective dimensionality is

$$
\mathrm D(\boldsymbol v)=\frac{\lVert\boldsymbol v\rVert_1^2}{\lVert\boldsymbol v\rVert_2^2}.
$$

Flatten all $(y,z)$ entries when evaluating $\mathrm D(\mathbf S_i^F)$. The difference in log effective dimensionality measures aggregation-relative local complexity in bits. Local output importance measures absolute attribution mass after aggregation.

$$
\mathbb V_{\mathbb A_i}(\mathbf S_i^F)
=\log_2\mathrm D(\mathbf S_i^F)
-\log_2\mathrm D(\mathbb A_i[\mathbf S_i^F]).
$$

$$
I_i(\mathbf S^F)=\lVert\mathbb A_i[\mathbf S_i^F]\rVert_1
=\sum_y\left|\sum_z\mathbf S^F_{i,y,z}\right|.
$$

$I_i$ is the local `post_l1` quantity. It differs from pre-aggregation absolute mass $\sum_{y,z}|\mathbf S^F_{i,y,z}|$ and from the absolute net attribution $|\sum_y\mathbb A_i[\mathbf S_i^F]_y|$, called `post_signed_abs`.

## From nodes to modules

First consider a single sample $x$, omitting $(x)$ for readability. Let $\mathcal I_m$ contain the local sites selected for module $m$ under the evaluation protocol. Define

$$
I^{(m)}(\mathbf S^F)=\sum_{i\in\mathcal I_m}I_i(\mathbf S^F),
\qquad
\omega_i^{(m)}=\frac{I_i(\mathbf S^F)}{I^{(m)}(\mathbf S^F)}.
$$

Apply the same weights to all three complexity statistics over nodes with positive importance. Here $\mathbb A[\mathbf S^F]$ is the collection of local output attribution fields.

$$
\begin{aligned}
\mathbb V_{\mathbb A}^{(m)}(\mathbf S^F)
&:=\sum_{i\in\mathcal I_m}\omega_i^{(m)}
\mathbb V_{\mathbb A_i}(\mathbf S_i^F),\\
\log_2\mathrm D^{(m)}(\mathbf S^F)
&:=\sum_{i\in\mathcal I_m}\omega_i^{(m)}\log_2\mathrm D(\mathbf S_i^F),\\
\log_2\mathrm D^{(m)}(\mathbb A[\mathbf S^F])
&:=\sum_{i\in\mathcal I_m}\omega_i^{(m)}\log_2\mathrm D(\mathbb A_i[\mathbf S_i^F]).
\end{aligned}
$$

The notation $\log_2\mathrm D^{(m)}$ denotes a **weighted mean of local log effective dimensionalities**. Exponentiating this mean gives $\mathrm D^{(m)}$, the weighted geometric mean of local effective dimensionalities. Compute each node's effective dimensionality before combining nodes.

With the same sites and weights for all three statistics,

$$
\mathbb V_{\mathbb A}^{(m)}(\mathbf S^F)
=\log_2\mathrm D^{(m)}(\mathbf S^F)
-\log_2\mathrm D^{(m)}(\mathbb A[\mathbf S^F]).
$$

Module output importance is the sum of local output importance over the selected nodes. Its magnitude depends on the number and scope of selected nodes.

*At zero local output importance, post-aggregation local complexity and Attribution Vergence are undefined. Such nodes receive zero weight. If the entire module has zero importance, the default policy records zero as a numerical placeholder for the three complexity statistics.*

For dataset summaries, first compute each sample's module statistics, then take their arithmetic mean across samples. This gives each sample equal weight even when total attribution magnitudes differ.

## Worked example

Consider two nodes with one output coordinate each. The [NumPy example](extension.md) assigns route attributions $(1,1)$ to the first node and $(1,0)$ to the second.

| Node | Pre-aggregation local complexity | Post-aggregation local complexity | Attribution Vergence | Local output importance |
|---|---:|---:|---:|---:|
| First | 1 bit | 0 bits | 1 bit | 2 |
| Second | 0 bits | 0 bits | 0 bits | 1 |

Module output importance is $2+1=3$. The nodes receive weights $2/3$ and $1/3$. The module's pre-aggregation local complexity is $2/3$ bits, its post-aggregation local complexity is zero and its Attribution Vergence is $2/3$ bits.

## Interpreting a profile

- A positive value means aggregation reduces effective dimensionality. A negative value means it increases. Inspect both complexity terms to identify which changed across observations.
- Multiplying the entire field by a nonzero constant $c$ preserves the three complexity statistics and multiplies module output importance by $|c|$. Compare importance under the same objective scale, baseline, path and site selection.
- *Local complexity describes attribution organization. Parameter count, runtime and semantic content require separate measurements. Module output importance alone cannot establish confidence, positive evidence or a causal effect. Claims about generalization and transfer require behavioral evidence.*

[Toolkit overview](../README.md) · [PyTorch implementation](../interpret/README.md) · [Extension guide](extension.md)
