# Run the benchmarks

Follow the [installation guide](installation.md) and run all commands from the repository root.

## Reading the measurements

The Grokking CSV reports Attribution Vergence (`V_A`), pre-aggregation local complexity (`H2_S`), post-aggregation local complexity (`H2_A`) and module output importance (`output_importance`). The transfer script stores Attribution Vergence under `V` in each image profile, alongside sample identifiers and model similarities. See [Mathematical definitions](measures.md) for the shared measurement convention.

## Train Grokking models

```bash
python run.py train --task add_p97 --seed 0 --smoke
python run.py train --task s5_product --setting center --seed 0
python run.py train --full --list
python run.py train --full
python score_runs.py train
```

The smoke run takes two optimizer steps and writes to `runs/smoke`. For a paper run, omit `--smoke`. All datasets are enumerated locally. Each of `add_p97`, `s5_product`, `s5_conjugation` and `s5_sandwich` has five settings (center, low/high training fraction and low/high learning rate) and seeds 0–4. See [run.py](../run.py) and [training configurations](../runtime/training/config/). The full sweep trains 100 two-block Transformers.

For each trajectory, inspect `behavior.jsonl` and `dense_prefix/attribution_metrics_v2.csv`. The training script measures attention and MLP projections in both blocks, at all tokens and the last token. The score uses 1,024 fixed training examples, 32 integration intervals, and log odds for the correct class. It pools the 200-step grid with training and validation thresholds, weights each run equally and averages ten splits with two seeds for site selection and three for evaluation.

*The paper locates the first training and validation accuracy crossings at 10%, 20%, …, 90% and 99% by checkpoint replay and bisection. The scripts here check the same thresholds at each step until reached. These procedures can identify different steps when accuracy fluctuates.*

## Generate the transfer benchmark

Prepare the [public generator weights](installation.md#pretrained-weights-for-image-generation) before starting this track.

```bash
python run.py generate --source clip_vit_b_32 --generator pixel_mean_flow --tp 0.4 --epsilon 0.01 --beta 0
python measure_images.py runs/mf_adv/vlm_attack/clip_vit_b_32_pixel_mean_flow_tp0.4_eps0.01_beta0
python run.py generate --full --list
python run.py generate --full
python score_runs.py generate --measure
```

For each source the grid crosses three generators, five injection positions, four budgets and two momentum settings. Each configuration generates ten labels × ten seeds (0–9). The full grid contains 360 configurations and 36,000 pairs. Generation uses 50 sampling steps, ten perturbation updates with step factor 0.15 and remaining-flow approximation parameter `--k 5`. The generator propagates the two endpoints and nine interpolated injection states through the remaining flow. Each run writes PNGs under `datasets/`.

The measurement pass reads these images and refines each of the ten segments into ten intervals (101 positions). It measures displacement of the normalized source embedding, recording one profile per sample in `profiles_10.npz`. It then evaluates endpoint text similarity in the other encoders. Scoring selects a site on one half of the images and evaluates it on the other, exchanges halves, and averages 10,000 class-balanced partitions with seed 0. Both transfer statistics control for source similarity.

*Full image attribution evaluates one layer at a time to bound memory. For a short scoring check on completed profiles set `--partitions 100`.*

[Evaluate your own method](extension.md) · [Back to the overview](../README.md)
