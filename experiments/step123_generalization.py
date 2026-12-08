"""Pair epoch-end full-training and validation measurements from Step 12.3."""

import argparse
from collections import defaultdict
import gzip
import json
from math import ceil, isclose, isfinite
from pathlib import Path

from .io import write_report


_PANELS = {
    "principal": ("optimized-reference", "supervision", "support", "batch", "sign-learning",
                  "runs", "latent", "depth", "connectivity"),
    "confirmation": ("confirmation", "composition-confirmation"),
    "continuation": ("extended-reference", "continuation"),
    "conditional": ("priority", "forgetting"),
}
_LABELS = {
    "stat-deterministic": "Count reference",
    "count-exact": "Count reference",
    "raw-exact": "Raw softmax",
    "support2": "Support H=2",
    "support8": "Support H=8",
    "batch64": "Batch 64",
    "batch512": "Batch 512",
    "sign": "Sign history",
    "runs": "Random runs",
    "stat-deterministic-runs": "Random runs",
    "stat-deterministic-random": "Random receiving",
    "stat-deterministic-parity": "Parity receiving",
    "two-identity": "2-bank identity",
    "two-random": "2-bank random",
    "latent-random": "2-bank latent random",
    "latent-parity": "2-bank latent parity",
    "four-identity": "4-bank identity",
    "four-additive": "4-bank additive chain",
    "four-random": "4-bank random",
    "four-accumulating": "4-bank accumulating",
    "four-xor": "4-bank XOR",
    "four-count-additive": "4-bank count-additive",
    "four-identity-evidence": "Evidence priority",
    "four-identity-fixed-matched": "Matched stochastic",
    "four-identity-forgetting": "Forgetting",
}
_ORDER = tuple(dict.fromkeys(_LABELS.values()))
_METRICS = ("accuracy", "count_ce", "raw_ce")


def _measurements(values, examples):
    row = {key: values[key] for key in ("examples", "correct", *_METRICS)}
    if row["examples"] != examples or not 0 <= row["correct"] <= examples:
        raise ValueError("Expected scores for the complete train and validation partitions.")
    if not isclose(row["accuracy"], row["correct"] / examples, rel_tol=0, abs_tol=1e-12):
        raise ValueError("Accuracy does not match the exact number of correct examples.")
    if not all(isfinite(row[key]) and row[key] >= 0 for key in _METRICS):
        raise ValueError("Epoch accuracy and cross-entropies must be finite and nonnegative.")
    return row


def _paired_epochs(run):
    rows = []
    for epoch, point in enumerate(run["history"], 1):
        if point["epoch"] != epoch:
            raise ValueError("Epoch-end scores must be present in order from epoch one.")
        train = _measurements(point["training"], 55_000)
        validation = _measurements(point["validation"], 5_000)
        rows.append({
            "epoch": epoch, "examples": point["examples"], "updates": point["updates"],
            "training": train, "validation": validation,
            "train_minus_validation": {metric: train[metric] - validation[metric] for metric in _METRICS},
        })
    return rows


def read_runs(results):
    sources = [(group, f"step123-{source}.json.gz") for group, files in _PANELS.items() for source in files]
    sources.append(("reused_initialization", "step122-initialization.json.gz"))
    outputs = []
    histories = defaultdict(dict)
    for group, filename in sources:
        path = results / filename
        with gzip.open(path, "rt", encoding="utf-8") as stream:
            archive = json.load(stream)
        for run in archive["runs"]:
            condition = run["configuration"]
            name = condition["name"]
            family = name.rsplit("-", 1)[0]
            rows = _paired_epochs(run)
            for row in rows:
                epoch = row["epoch"]
                previous = histories[name].setdefault(epoch, row)
                if previous != row:
                    raise ValueError(f"Archives disagree on paired metrics for {name}, epoch {epoch}.")
            peak = max(rows, key=lambda row: row["validation"]["accuracy"])
            final = rows[-1]
            outputs.append({
                "group": group, "source": str(path), "configuration": condition, "label": _LABELS[family],
                "epochs": rows,
                "validation_peak_epoch": peak["epoch"],
                "peak_to_final_accuracy_change": {
                    split: final[split]["accuracy"] - peak[split]["accuracy"]
                    for split in ("training", "validation")
                },
            })
    return outputs


def _draw_trajectory(plt, runs, path):
    from matplotlib.lines import Line2D
    from matplotlib.ticker import PercentFormatter

    by_name = {}
    for run in sorted(runs, key=lambda run: len(run["epochs"])):
        by_name[run["configuration"]["name"]] = run
    names = ("stat-deterministic-42", "raw-exact-42", "support2-42", "batch512-42",
             "four-identity-42", "four-xor-42")
    selections = [by_name[name] for name in names]
    minimum = min(row[split]["accuracy"] for run in selections for row in run["epochs"]
                  for split in ("training", "validation"))
    lower = max(0, (ceil(10 * minimum) - 2) / 10)
    training, validation = "#174d72", "#ba5329"
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.5), sharex=True, sharey=True)
    fig.subplots_adjust(top=.79, bottom=.12, left=.085, right=.98, hspace=.45, wspace=.14)
    fig.suptitle("Full-training and validation accuracy", x=.085, y=.955, ha="left", fontsize=19, weight="bold")
    fig.text(.085, .891, "Same epoch-end executable · 55,000 training examples · 5,000 validation examples · Seed 42",
             fontsize=10, color="#415369")
    for axis, run in zip(axes.flat, selections, strict=True):
        epochs = run["epochs"]
        cycle = [row["epoch"] for row in epochs]
        axis.plot(cycle, [row["training"]["accuracy"] for row in epochs], "o-", lw=1.85, ms=3.5, color=training)
        axis.plot(cycle, [row["validation"]["accuracy"] for row in epochs], "s--", lw=1.45, ms=3.8,
                  color=validation, markerfacecolor="white")
        final = epochs[-1]
        axis.set_title(f"{run['label']}  ·  {final['training']['accuracy']:.1%} / {final['validation']['accuracy']:.1%}",
                       loc="left", fontsize=10.4, pad=8, weight="bold")
        axis.set_ylim(lower, 1)
        axis.set_xlim(.65, 15.4)
        axis.set_xticks((1, 5, 10, 15))
        axis.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        axis.grid(axis="y", color="#d5dfe7", linewidth=.7)
        axis.spines[["top", "right"]].set_visible(False)
        axis.set_axisbelow(True)
        axis.tick_params(labelsize=9)
    for axis in axes[1]:
        axis.set_xlabel("Epoch")
    fig.legend(handles=[Line2D([0], [0], color=training, marker="o", label="Training"),
                        Line2D([0], [0], color=validation, ls="--", marker="s",
                               markerfacecolor="white", label="Validation")],
               loc="upper right", bbox_to_anchor=(.98, .95), ncols=2, frameon=False, fontsize=9.3)
    fig.text(.085, .026, "Panel headings show the train and validation accuracies at the final measured epoch.",
             fontsize=9, color="#415369")
    fig.savefig(path, dpi=175, facecolor="white")
    plt.close(fig)


def _draw_endpoints(plt, runs, path):
    from matplotlib.lines import Line2D
    from matplotlib.ticker import PercentFormatter

    endpoints = {}
    for run in runs:
        name = run["configuration"]["name"]
        endpoints.setdefault(name, (run["label"], run["configuration"]["seed"], run["epochs"][4]))
    rows = sorted(endpoints.values(), key=lambda row: (_ORDER.index(row[0]), row[1]))
    positions = list(range(len(rows)))
    train = [row["training"]["accuracy"] * 100 for _, _, row in rows]
    validation = [row["validation"]["accuracy"] * 100 for _, _, row in rows]
    gaps = [a - b for a, b in zip(train, validation, strict=True)]
    training_color, validation_color = "#174d72", "#ba5329"
    fig, (accuracy, gap) = plt.subplots(
        1, 2, figsize=(11.5, max(8, .33 * len(rows) + 2.2)),
        sharey=True, gridspec_kw={"width_ratios": (2, 1)},
    )
    fig.subplots_adjust(top=.885, bottom=.075, left=.25, right=.967, wspace=.14)
    fig.suptitle("Accuracy gap at epoch five", x=.05, y=.979, ha="left", fontsize=19, weight="bold")
    fig.text(.05, .954, "One row per condition and seed · Full training and validation partitions",
             fontsize=10, color="#415369")
    start = 0
    while start < len(rows):
        stop = start + 1
        while stop < len(rows) and rows[stop][0] == rows[start][0]:
            stop += 1
        if start > 0:
            for ax in (accuracy, gap):
                ax.axhline(start - .5, color="#e2e9ef", lw=.7, zorder=1)
        start = stop
    accuracy.hlines(positions, train, validation, color="#9aabb9", lw=1.15, zorder=2)
    accuracy.scatter(train, positions, c=training_color, s=31, zorder=4)
    accuracy.scatter(validation, positions, color=validation_color, s=41, marker="+", linewidths=1.5, zorder=5)
    accuracy.set_yticks(positions, [f"{name} · {seed}" for name, seed, _ in rows])
    accuracy.set_ylim(len(rows) - .5, -.5)
    accuracy.xaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    low = max(0, min(min(train), min(validation)) - 4)
    accuracy.set_xlim(low, 100)
    accuracy.set_xlabel("Accuracy")
    limit = max(1, ceil(max(abs(value) for value in gaps) * 2) / 2)
    gap.axvline(0, color="#697b8c", lw=.8, zorder=2)
    gap.barh(positions, gaps, height=.5,
             color=[training_color if value >= 0 else validation_color for value in gaps], zorder=3)
    gap.set_xlim(-limit, limit)
    gap.set_xlabel("Training − validation (points)")
    for axis in (accuracy, gap):
        axis.spines[["top", "right", "left"]].set_visible(False)
        axis.grid(axis="x", color="#d5dfe7", linewidth=.7)
        axis.set_axisbelow(True)
        axis.tick_params(labelsize=8.5, length=0)
    fig.legend(handles=[Line2D([0], [0], ls="", marker="o", color=training_color, label="Training"),
                        Line2D([0], [0], ls="", marker="+", color=validation_color, label="Validation")],
               loc="upper right", bbox_to_anchor=(.967, .929), ncols=2, frameon=False, fontsize=9.25)
    fig.text(.05, .024, "A positive gap means the training accuracy is higher.",
             fontsize=9.5, color="#415369")
    fig.savefig(path, dpi=175, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("experiments/results"))
    parser.add_argument("--output", type=Path, default=Path("experiments/results/step123-generalization.json.gz"))
    parser.add_argument("--figures", type=Path, default=Path("docs/reports/figures"))
    args = parser.parse_args()

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    runs = read_runs(args.results)
    args.figures.mkdir(parents=True, exist_ok=True)
    trajectory = args.figures / "step123-training-validation.png"
    gap = args.figures / "step123-generalization-gap.png"
    _draw_trajectory(plt, runs, trajectory)
    _draw_endpoints(plt, runs, gap)
    write_report(args.output, {
        "format": "lcl-step123-generalization-v1",
        "evaluation": "Full original training and validation partitions scored with the same epoch-end executable.",
        "examples_per_partition": {"training": 55000, "validation": 5000},
        "units": {"accuracy": "fraction", "count_ce": "nats per example", "raw_ce": "nats per example"},
        "figures": [str(trajectory), str(gap)],
        "runs": runs,
    })
    print(f"Paired {sum(len(run['epochs']) for run in runs)} archived epochs across {len(runs)} run records.")


if __name__ == "__main__":
    main()
