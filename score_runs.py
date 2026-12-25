"""Evaluate newly generated experiment runs. No historical measurements are loaded."""
import argparse
from itertools import product
from pathlib import Path
import json
import subprocess
import sys

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from scoring import adversarial, grokking
from run import AXES, BUDGETS, MOMENTA, ROOT, SOURCES, TASKS, TIMES, WEIGHTS, generation_name


def training_run(folder, period=200, metric="V_A"):
    observations = pd.read_csv(folder / "dense_prefix/attribution_metrics_v2.csv")
    observations = observations[observations.sample_size == 1024].copy()
    observations["site"] = (observations.module + "/" + observations.layer.astype(str)
                            + "/" + observations.token_scope)
    values = observations.pivot(index="step", columns="site", values=metric).sort_index()
    events = pd.read_json(folder / "behavior.jsonl", lines=True).set_index("step").sort_index()
    if not values.index.equals(events.index) or values.shape[1] != 8 or values.isna().any().any():
        raise ValueError(f"Missing site or step in {folder}")
    regular = events[events.index % period == 0]
    if regular.empty:
        raise ValueError(f"No regular measurements for {folder}")
    for axis in ("train", "val"):
        interpolated = np.interp(events.index, regular.index, regular[axis])
        events[axis] = np.where(events[axis + "_crossed"], events[axis], interpolated)
    train, val = events.train.to_numpy(), events.val.to_numpy()
    phase = np.select([(train == 1) & (val == 1), (train >= .95) & (val >= .95),
                       (train >= .95) & (val < .5), train < .95],
                      ["accurate", "generalized", "memorized", "under_fitting"], "transition")
    return values.to_numpy(), train, val, phase


def train_score(root, task, metric):
    parts = []
    for setting, seed in product(AXES, range(5)):
        folder = root / f"{task}_{setting}_seed{seed}"
        if not (folder / "COMPLETE").is_file():
            raise FileNotFoundError(folder)
        values, train, val, phase = training_run(folder, metric=metric)
        parts.append((values, train, val, phase, np.full(len(train), seed),
                      np.repeat(folder.name, len(train))))
    values, train, val, phase, seed, run_id = map(np.concatenate, zip(*parts))
    return grokking(dict(train_accuracy=train, val_accuracy=val, phase=phase,
                         seed=seed, run_id=run_id), values)


def transfer_score(root, source, metric, measure, partitions):
    base = root / "mf_adv/vlm_attack"
    values, similarity, times, generators = [], [], [], []
    pairs = None
    for tp, eps, beta, generator in product(TIMES, BUDGETS, MOMENTA, WEIGHTS):
        folder = base / generation_name(source, generator, tp, eps, beta)
        path = folder / "profiles_10.npz"
        if not (folder / "COMPLETE").exists():
            raise FileNotFoundError(folder)
        if measure and not path.exists():
            subprocess.run([sys.executable, str(ROOT / "measure_images.py"), str(folder)], check=True)
        with np.load(path, allow_pickle=False) as profile:
            if pairs is None:
                pairs = profile["pairs"]
                from_labels, counts = np.unique(pairs[:, 0], return_counts=True)
                if (pairs.shape != (100, 2) or len(np.unique(pairs, axis=0)) != 100
                        or len(from_labels) != 10 or not np.all(counts == 10)):
                    raise ValueError("Expected ten distinct samples for each of ten labels")
            np.testing.assert_array_equal(profile["pairs"], pairs)
            values.append(profile[metric])
            similarity.append(np.column_stack([profile[key] for key in SOURCES]))
        times.append(tp)
        generators.append(generator)
    labels = pairs[:, 0]
    rng = np.random.default_rng(0)
    masks = np.zeros((partitions, 100), bool)
    for mask in masks:
        for label in np.unique(labels):
            mask[rng.permutation(np.flatnonzero(labels == label))[:5]] = True
    data = dict(labels=labels, models=np.array(SOURCES), similarities=np.stack(similarity),
                tp=np.array(times), generator=np.array(generators))
    return adversarial(data, source, np.stack(values), masks)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("domain", choices=["train", "generate"])
    cli.add_argument("--output", type=Path, default=ROOT / "runs", help="Root written by run.py")
    cli.add_argument("--measure", action="store_true", help="Compute missing image profiles")
    cli.add_argument("--metric", help="Site score column in CSV or key in image NPZ")
    cli.add_argument("--partitions", type=int, default=10000)
    args = cli.parse_args()
    if args.domain == "train":
        scores = {t: train_score(args.output, t, args.metric or "V_A").tolist() for t in TASKS}
    else:
        scores = {s: transfer_score(args.output, s, args.metric or "V", args.measure,
                                    args.partitions).tolist() for s in SOURCES}
    scores["mean"] = np.mean(list(scores.values()), axis=0).tolist()
    scores["columns"] = (["phase_eta2", "train_abs_rho", "train_r2", "val_abs_rho", "val_r2"]
                         if args.domain == "train" else
                         ["generator_eta2", "tp_abs_rho", "tp_r2", "transfer_abs_partial_rho", "transfer_partial_r2"])
    print(json.dumps(scores, indent=2, allow_nan=False))


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
