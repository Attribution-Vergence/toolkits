<h1 align="center">Attribution Vergence</h1>
<p align="center"><strong>A Mechanistic Indicator across Grokking and Adversarial Transfer</strong></p>

<p align="center">
  <a href="https://attribution-vergence.github.io/"><img alt="Project page" src="https://img.shields.io/badge/Project_Page-Website-116A8B"></a>
  <a href="https://arxiv.org/abs/2612.40643"><img alt="arXiv 2612.40643" src="https://img.shields.io/badge/arXiv-2612.40643-B31B1B"></a>
  <a href="https://openreview.net/forum?id=gKpvwexNuO"><img alt="ICLR 2027 on OpenReview" src="https://img.shields.io/badge/ICLR-2027-334E72"></a>
  <a href="LICENSE"><img alt="MIT License" src="https://img.shields.io/badge/License-MIT-287A47"></a>
</p>

<p align="center">
  Jin Hu<sup>1,2</sup> &nbsp; Jiakai Wang<sup>1</sup> &nbsp; Ke Xu<sup>1,2</sup> &nbsp; Xianglong Liu<sup>1,2</sup><br>
  <sup>1</sup> Zhongguancun Laboratory &nbsp;&nbsp; <sup>2</sup> Beihang University
</p>

<p align="center">
  <a href="docs/installation.md">Installation</a> ·
  <a href="docs/measures.md">Mathematical definitions</a> ·
  <a href="docs/benchmarks.md">Run the benchmarks</a> ·
  <a href="docs/extension.md">Evaluate your own method</a> ·
  <a href="#citation">Citation</a>
</p>

**Can the way a model combines information reveal behavior that benchmark scores miss?** A network can memorize its training set long before it generalizes. A perturbation optimized on one model can also affect another. We study both phenomena by measuring how information from different inputs contributes to individual decisions.

<p align="center">
  <img src="docs/assets/overview.png" width="760" alt="An iceberg separates observed benchmark outcomes from two properties studied through internal measurements: progress toward generalization and adversarial transferability.">
</p>

*Figure 1 from the [paper](https://arxiv.org/pdf/2612.40643). Internal measurements connect the computation behind individual decisions to patterns of behavior across training runs and models.*

## Research overview

Attribution Vergence measures how aggregation changes the **local complexity of attribution organization**. Our **Aggregation Node** formulation describes attention, convolution and MLP projections in a common way. Each node combines several incoming routes into one output tensor.

An attention head may combine both operands or specialize in one. To study this distinction, we assign credit to each route for a target score $F$. At node $i$, the operator $\mathbb A_i$ sums the input-edge attributions $\mathbf S_i^F$ over routes to recover the output attribution. We compare the **Rényi-2 effective dimensionality** before and after aggregation in bits.

$$
\mathbb V_{\mathbb A_i}(\mathbf S_i^F)
= \log_2 \mathrm D(\mathbf S_i^F) - \log_2 \mathrm D(\mathbb A_i[\mathbf S_i^F]).
$$

Within each module, we average these differences using local output importance as the weight. See [Mathematical definitions](docs/measures.md) for the four statistics and a worked example.

## What we found

- **Grokking.** Across all four tasks, Attribution Vergence serves as a **progress measure** that tracks generalization without prior knowledge of the learned circuit. At the final token of the first attention layer, the measure rose during generalization on modular addition and fell on all three permutation tasks. This contrast suggested that heads learn different roles. On modular addition, merging both operands within a head gave lower validation loss than all six ways of separating them across heads. On permutation multiplication, preserving the learned operand roles across heads gave the lowest loss among the interventions.
- **Generative adversarial transfer.** Understanding when adversarial examples transfer from a source model to a target model is a longstanding problem in the study of how vulnerabilities generalize across models. For each source encoder we studied, the same source layer showed the strongest association with transfer to both target encoders.

## Repository structure

The toolkit measures attribution in new applications. Both benchmarks include built-in support for Attribution Vergence, with predefined attribution objectives, integration paths, measurement sites and reduction rules. The benchmarks also accept other interpretability methods that produce a scalar score at each measurement site.

![Attribution Vergence connects aggregation nodes, the attribution engine, attribution geometry and structural measurement through NumPy and PyTorch interfaces. The benchmark covers reproduction and held-out evaluation for Grokking and adversarial transfer.](docs/assets/architecture.svg)

| Component | Entry points | What you can do |
|---|---|---|
| Measurement toolkit | [NumPy metrics](attribution_vergence/__init__.py) · [PyTorch paths](attribution_vergence/path.py) | Compute local and module scores, or measure attention and depthwise convolution along an image path. |
| Shared attribution runtime | [Module map](interpret/README.md) · [Capture](interpret/capture.py) · [Execution](interpret/execution.py) · [Core](interpret/core/) · [Reduction](interpret/reduction.py) | Bind a new site, follow its attribution along a path and reduce the results to one score per sample. |
| Grokking | [Training code](runtime/training/) · [Configurations](runtime/training/config/) | Construct four algorithmic tasks and train Transformers across five settings and five seeds per task. |
| Adversarial transfer | [Generators](runtime/generation/) · [Image measurements](measure_images.py) | Regenerate clean and perturbed image pairs with pMF, RAE and SiT, then measure the source model along each path. |
| Evaluation | [Experiment launcher](run.py) · [Scoring](score_runs.py) · [Statistics](scoring.py) | Select sites on one split and evaluate them on held-out seeds or images. Compare a new indicator under the same protocol. |

Start with the [installation guide](docs/installation.md), then [run an experiment](docs/benchmarks.md) or [adapt the toolkit to your model](docs/extension.md). Both benchmarks generate their inputs locally.

## Citation

Use the BibTeX entry below or [CITATION.cff](CITATION.cff).

```bibtex
@inproceedings{
hu2027attribution,
title={Attribution Vergence: A Mechanistic Indicator across Grokking and Adversarial Transfer},
author={Jin Hu and Jiakai Wang and Ke Xu and Xianglong Liu},
booktitle={The Fifteenth International Conference on Learning Representations},
year={2027},
url={https://openreview.net/forum?id=gKpvwexNuO},
}
```

## License

The original code in this repository is available under the [MIT License](LICENSE). Include the copyright and permission notices in all copies or substantial portions of the software.

## Third-party acknowledgments

The Grokking code adapts [grokking-via-lid](https://github.com/aidos-lab/grokking-via-lid), which builds on [Charlie Snell's implementation](https://github.com/Sea-Snell/grokking). The attribution implementation draws on [Captum](https://github.com/meta-pytorch/captum). See the [Grokking MIT license](LICENSES/grokking-via-lid.txt) and [Captum BSD 3-Clause license](LICENSES/Captum.txt).

The image generators build on [pMF](https://github.com/Lyy-iiis/pMF), [RAE](https://github.com/bytetriper/RAE) and SiT. The distribution includes their [pMF](LICENSES/pMF.txt), [RAE](LICENSES/RAE.txt) and [SiT](runtime/generation/sources_root/SiT/LICENSE.txt) notices, as well as the [Transformers license](LICENSES/Transformers.txt) for the adapted decoder code.

*Third-party code and pretrained weights retain their respective terms.*
