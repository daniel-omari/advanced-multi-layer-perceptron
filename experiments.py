"""The ablation study: every model in the README's results table, over several seeds.

    python experiments.py --jobs 4          writes results/results.json, the table and the plots

Options, models and epochs are chosen on the validation set. The test set is only used to
score the finished model.
"""
from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")  # parallel runs shouldn't fight over cores

import numpy as np

from multilayer_perceptron import (
    CLASSES,
    MLP,
    Dataset,
    load_dataset,
    plot_history,
    train,
)

BASELINE = [3072, 512, 256, 128, len(CLASSES)]
DEEP = [3072, 256, 256, 128, 128, 64, 64, 32, 32, len(CLASSES)]
WIDE = [3072, 1536, 768, len(CLASSES)]

# name -> (layer sizes, network options, training options)
SGD = {"lr": 0.01, "epochs": 100}
VARIANTS: dict[str, tuple[list[int], dict, dict]] = {
    "Baseline (3 hidden layers)": (BASELINE, {}, SGD),
    "Deep (8 hidden layers), plain": (DEEP, {}, SGD),
    "Deep + BN": (DEEP, {"batch_norm": True}, SGD),
    "Deep + BN + Dropout": (DEEP, {"batch_norm": True, "dropout": 0.2}, SGD),
    "Deep + BN + Dropout 0.5": (DEEP, {"batch_norm": True, "dropout": 0.5}, SGD),
    "Deep + BN + Dropout + WD": (DEEP, {"batch_norm": True, "dropout": 0.2, "weight_decay": 0.005}, SGD),
    "Deep + BN + Augmentation": (DEEP, {"batch_norm": True}, SGD | {"augmentation": True}),
    "Deep + BN + Dropout + WD + Augmentation": (
        DEEP, {"batch_norm": True, "dropout": 0.2, "weight_decay": 0.005}, SGD | {"augmentation": True}),
    "Tuned": (
        WIDE, {"batch_norm": True, "dropout": 0.1, "weight_decay": 5e-4, "momentum": 0.9},
        {"lr": 0.08, "epochs": 150, "cosine": True, "augmentation": True, "batch_size": 128}),
}
BEST = "Tuned"


def standardise(data: Dataset) -> Dataset:
    """Zero mean and unit variance per colour channel, measured on the training images only."""
    channels = data.X_train.reshape(len(data.X_train), 3, -1)
    mean = np.repeat(channels.mean(axis=(0, 2)), 1024)
    std = np.repeat(channels.std(axis=(0, 2)), 1024)
    return replace(data, **{k: (getattr(data, k) - mean) / std for k in ("X_train", "X_val", "X_test")})


def build(name: str, data: Dataset, seed: int) -> tuple[MLP, Dataset, dict]:
    sizes, network, training = VARIANTS[name]
    return MLP(sizes, seed=seed, **network), standardise(data), dict(training)


def run(job: tuple[str, int, str]) -> dict:
    name, seed, root = job
    model, data, options = build(name, load_dataset(root), seed)
    history = train(model, data, seed=seed, log=None, **options)
    best = history["best_epoch"] - 1
    test_acc = model.evaluate(data.X_test, data.y_test)[1]
    return {"variant": name, "seed": seed, "train_acc": history["train_acc"][best],
            "final_train_acc": history["train_acc"][-1], "val_acc": history["val_acc"][best],
            "test_acc": test_acc, "history": history}


def table(runs: list[dict]) -> str:
    lines = ["| Model | Train | Validation | Test | Best epoch |", "|---|---|---|---|---|"]
    for name in VARIANTS:
        mine = [r for r in runs if r["variant"] == name]
        if not mine:
            continue
        cells = []
        for key in ("train_acc", "val_acc", "test_acc"):
            values = np.array([r[key] for r in mine]) * 100
            cells.append(f"{values.mean():.1f}%" + (f" ± {values.std(ddof=1):.1f}" if len(values) > 1 else ""))
        epochs = ", ".join(str(r["history"]["best_epoch"]) for r in mine)
        lines.append(f"| {name} | " + " | ".join(cells) + f" | {epochs} |")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", default=".")
    parser.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--only", nargs="+", choices=list(VARIANTS), default=list(VARIANTS))
    args = parser.parse_args()

    load_dataset(args.data)  # download once, before the workers start
    jobs = [(name, seed, args.data) for name in args.only for seed in args.seeds]
    out = Path("results")
    out.mkdir(exist_ok=True)
    saved = out / "results.json"
    # Keep earlier runs, so one variant can be added or redone without repeating the rest.
    runs = json.loads(saved.read_text(encoding="utf-8")) if saved.exists() else []
    runs = [r for r in runs if r["variant"] in VARIANTS and (r["variant"], r["seed"]) not in {j[:2] for j in jobs}]
    with ProcessPoolExecutor(args.jobs) as pool:
        for r in pool.map(run, jobs):
            runs.append(r)
            print(f"{r['variant']:42s} seed {r['seed']}  val {r['val_acc']:.4f}  test {r['test_acc']:.4f}", flush=True)

    saved.write_text(json.dumps(runs) + "\n", encoding="utf-8")
    (out / "table.md").write_text(table(runs) + "\n", encoding="utf-8")
    for name in args.only:
        first = next(r for r in runs if r["variant"] == name and r["seed"] == args.seeds[0])
        slug = "".join(c if c.isalnum() else "-" for c in name.lower()).strip("-")
        while "--" in slug:
            slug = slug.replace("--", "-")
        plot_history(first["history"], out / f"{slug}.png", f"{name} (seed {first['seed']})")
    print("\n" + table(runs))


if __name__ == "__main__":
    main()
