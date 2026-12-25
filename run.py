"""Run training and image generation from the paper's experiment grid."""
import argparse
from itertools import product
import os
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parent
TRAIN = ROOT / "runtime/training"
GEN = ROOT / "runtime/generation"
PIPELINE = GEN / "sources_root/adv_exp_excecute/scripts/vlm/vlm_adversarial_pipeline.py"
TASKS = {
    "add_p97": ((.20, .35, .45), (.0005, .001, .002), .05),
    "s5_product": ((.30, .35, .40), (.0008, .001, .00125), .5),
    "s5_conjugation": ((.40, .50, .60), (.0016, .002, .0025), .3),
    "s5_sandwich": ((.40, .45, .50), (.0016, .002, .0025), .3),
}
AXES = {"center": (1, 1), "low-fraction": (0, 1), "high-fraction": (2, 1),
        "low-lr": (1, 0), "high-lr": (1, 2)}
SOURCES = ("clip_vit_b_32", "clip_vit_l_14", "convnext_large_d")
WEIGHTS = {
    "pixel_mean_flow": ["sources_root/pixel_mean_flow/assets/pMF-L-16.pt"],
    "sit": ["checkpoints/SiT/d/SiT-L-2-256.pt"],
    "rep_autoencoders": ["checkpoints/RAE/decoders/dinov2/wReg_base/ViTXL_n08/model.pt",
                         "checkpoints/RAE/stats/dinov2/wReg_base/imagenet1k/stat.pt",
                         "checkpoints/RAE/DiTs/Dinov2/wReg_base/ImageNet256/DiTDH-XL/stage2_model.pt"],
}
TIMES = (0., .2, .4, .6, .8)
BUDGETS = (.01, .025, .05, .1)
MOMENTA = (0., .5)


def generation_name(source, generator, tp, epsilon, beta):
    return f"{source}_{generator}_tp{tp:g}_eps{epsilon:g}_beta{beta:g}"


def jobs(args):
    if args.domain == "train":
        grid = product(TASKS, AXES, range(5)) if args.full else [(args.task, args.setting, args.seed)]
        for task, setting, seed in grid:
            fractions, rates, decay = TASKS[task]
            i, j = AXES[setting]
            name = f"{task}_{setting}_seed{seed}"
            config = "train_grokk" if task == "add_p97" else task
            command = ["-m", "grokking.scripts.train_grokk", "--config-name", config,
                       f"dataset.frac_train={fractions[i]}", f"train.optimizer.lr={rates[j]}",
                       f"train.optimizer.weight_decay={decay}", f"train.global_seed={seed}",
                       "train.save_checkpoints_every=0", "validation_threshold_refinement.enabled=false",
                       "+benchmark_crossings=true", "logging.training.create_plot_of_model_output_parameters_every=0",
                       "mean_local_lid_analysis.enabled=false", f"hydra.run.dir={args.output / name}"]
            if args.smoke:
                command += ["train.max_steps=2", "train.eval_every=1",
                            "dense_prefix_analysis.compute_every=2", "attribution_vergence.ig_steps=2"]
            yield name, command, []
    else:
        grid = product(SOURCES, WEIGHTS, TIMES, BUDGETS, MOMENTA) if args.full else [
            (args.source, args.generator, args.tp, args.epsilon, args.beta)]
        for source, generator, tp, epsilon, beta in grid:
            name = generation_name(source, generator, tp, epsilon, beta)
            command = [str(PIPELINE), "--imagenette", "--generator", generator, "--victim", source,
                       "--n_samples", "10", "--attack", "original_sim_min", "--steps", "10",
                       "--step_size", "0.15", "--budget", str(epsilon), "--beta", str(beta),
                       "--timestep_add_perturb", str(tp), "--k", str(args.k),
                       "--total_steps", "50", "--experiment_id", name, "--log_root", str(args.output)]
            yield name, command, [GEN / f for f in WEIGHTS[generator]]


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    domains = cli.add_subparsers(dest="domain", required=True)
    train = domains.add_parser("train")
    train.add_argument("--task", choices=TASKS, default="add_p97")
    train.add_argument("--setting", choices=AXES, default="center")
    train.add_argument("--seed", type=int, default=0)
    train.add_argument("--smoke", action="store_true")
    generate = domains.add_parser("generate")
    generate.add_argument("--source", choices=SOURCES, default=SOURCES[0])
    generate.add_argument("--generator", choices=WEIGHTS, default="pixel_mean_flow")
    generate.add_argument("--epsilon", type=float, choices=BUDGETS, default=.01)
    generate.add_argument("--beta", type=float, choices=MOMENTA, default=0.)
    generate.add_argument("--tp", type=float, choices=TIMES, default=.4)
    generate.add_argument("--k", type=int, default=5, help="Remaining-flow approximation setting")
    for parser in [train, generate]:
        parser.add_argument("--output", type=Path, default=ROOT / "runs")
        parser.add_argument("--full", action="store_true", help="Launch the full grid, overriding single-run selectors")
        parser.add_argument("--list", action="store_true", help="Print jobs without loading models")
    args = cli.parse_args()
    if args.domain == "train" and args.smoke and args.full:
        cli.error("Choose a single task for the smoke test")
    if args.domain == "generate" and args.k < 1:
        cli.error("--k must be positive")
    args.output = args.output.resolve()
    if args.domain == "train" and args.smoke:
        args.output /= "smoke"
    work = TRAIN if args.domain == "train" else GEN
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(filter(None, [
               str(ROOT), str(work), str(GEN / "sources_root"), os.getenv("PYTHONPATH")])),
               PYTHONDONTWRITEBYTECODE="1", WANDB_MODE="disabled")
    for name, command, required in jobs(args):
        if args.list:
            print(name)
            continue
        for path in required:
            if not path.is_file():
                raise FileNotFoundError(f"Supply the pretrained weights at {path}")
        folder = args.output / name if work == TRAIN else args.output / "mf_adv/vlm_attack" / name
        marker = folder / "COMPLETE"
        if marker.exists() and marker.read_text() == repr(command):
            continue
        if folder.exists():
            raise FileExistsError(f"Existing output differs or is incomplete: {folder}. Choose a fresh --output.")
        args.output.mkdir(parents=True, exist_ok=True)
        env["TMPDIR"] = str(args.output)
        subprocess.run([sys.executable, *command], cwd=work, env=env, check=True)
        if work == GEN:
            folders = ["clean", "adversarial"] + [f"adversarial_step{i}" for i in range(9)]
            for sub in folders:
                if len(list((folder / "datasets" / sub).glob("*.png"))) != 100:
                    raise ValueError(f"Incomplete {sub} in {folder}")
        elif not (folder / "dense_prefix/attribution_metrics_v2.csv").exists():
            raise ValueError(f"Missing attribution metrics in {folder}")
        marker.write_text(repr(command))


if __name__ == "__main__":
    main()
