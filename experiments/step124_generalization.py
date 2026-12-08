"""Pair full training and validation accuracy for each Step 12.4 epoch."""

import argparse
import gzip
import json
from pathlib import Path

from .io import write_report
from .step123_generalization import _paired_epochs


_GROUPS = (
    ("Shallow width", ("shallow128", "shallow256", "shallow512")),
    ("Receiving basis", ("shallow128", "threshold128", "hierarchical128", "algebraic128")),
    ("Persistent state", ("shallow128", "persistent32", "shallow512", "persistent128")),
    ("Reversible coupling", ("sequential4", "xor4", "coupling4")),
    ("Healthy stochastic commitment", ("shallow512", "shallow512-fixed", "shallow512-priority")),
    ("Healthy historical forgetting", ("shallow512", "shallow512-forgetting")),
    ("Algebraic overlap control", ("algebraic128", "algebraic128-fixed", "algebraic128-priority")),
)
_LABELS = {
    "shallow128": "Point 128", "shallow256": "Point 256", "shallow512": "Point 512",
    "threshold128": "Threshold", "hierarchical128": "Hierarchical", "algebraic128": "Algebraic",
    "persistent32": "4 × 32 persistent", "persistent128": "4 × 128 persistent",
    "sequential4": "Sequential", "xor4": "Ordinary XOR", "coupling4": "Reversible coupling",
    "shallow512-fixed": "Uniform commitment", "shallow512-priority": "Evidence priority",
    "shallow512-forgetting": "Exposure forgetting",
    "algebraic128-fixed": "Algebraic, uniform", "algebraic128-priority": "Algebraic, priority",
}


def read_archives(paths):
    output = []
    for path in paths:
        with gzip.open(path, "rt", encoding="utf-8") as stream:
            archive = json.load(stream)
        for run in archive["runs"]:
            cumulative = 0
            rows = _paired_epochs(run)
            for row, history in zip(rows, run["history"], strict=True):
                cumulative += history["training_cpu_seconds"]
                row["cumulative_training_cpu_seconds"] = cumulative
            output.append({"archive": str(path), "configuration": run["configuration"], "epochs": rows})
    return output


def render(runs, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator, PercentFormatter

    selected = {}
    for run in runs:
        case = run["configuration"]
        if case["seed"] != 42:
            continue
        name = case["name"].rsplit("-", 1)[0]
        if name not in selected or len(selected[name]["epochs"]) < len(run["epochs"]):
            selected[name] = run
    groups = [(title, [name for name in cases if name in selected]) for title, cases in _GROUPS]
    groups = [(title, cases) for title, cases in groups if cases]
    if not groups:
        raise ValueError("No matching seed-42 trajectories were archived.")
    rows = (len(groups) + 1) // 2
    figure, axes = plt.subplots(rows, 2, figsize=(12.5, 3.2 * rows + .75), squeeze=False, layout="constrained")
    figure.suptitle("LCL Step 12.4  ·  Training fit and validation", fontsize=17, weight="bold")
    for axis, (title, cases) in zip(axes.flat, groups):
        for index, name in enumerate(cases):
            points = selected[name]["epochs"]
            epochs = [row["epoch"] for row in points]
            colour = plt.get_cmap("tab10")(index)
            axis.plot(epochs, [row["training"]["accuracy"] for row in points],
                      color=colour, lw=1.7, label=_LABELS[name])
            axis.plot(epochs, [row["validation"]["accuracy"] for row in points],
                      color=colour, lw=1.4, ls="--")
        axis.set_title(title, loc="left", weight="bold", fontsize=12)
        axis.set_xlabel("Epoch")
        axis.xaxis.set_major_locator(MaxNLocator(integer=True))
        axis.yaxis.set_major_formatter(PercentFormatter(1))
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(axis="y", alpha=.22)
        axis.legend(framealpha=.9, edgecolor="none", fontsize=8, loc="best")
    legend = [
        Line2D([0], [0], color="#394b59", label="Full training, 55,000 examples"),
        Line2D([0], [0], color="#394b59", ls="--", label="Validation, 5,000 examples"),
    ]
    if len(groups) % 2:
        axes.flat[-1].axis("off")
        axes.flat[-1].legend(handles=legend, frameon=False, loc="center", fontsize=11)
    else:
        figure.legend(handles=legend, frameon=False, loc="outside lower center", ncols=2, fontsize=9)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=155, facecolor="white")
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--figure", type=Path, required=True)
    args = parser.parse_args()
    runs = read_archives(args.archive)
    render(runs, args.figure)
    write_report(args.output, {"figure": str(args.figure), "runs": runs,
                               "partition_examples": {"training": 55_000, "validation": 5_000}})


if __name__ == "__main__":
    main()
