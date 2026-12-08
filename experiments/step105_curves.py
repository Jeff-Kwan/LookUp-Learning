"""Render common-objective learning curves and export cumulative Step 10.5 data."""

import argparse
import gzip
import json
from pathlib import Path

from .step10_curves import curve_points, minibatch_points


def _measure(run):
    points = curve_points(run)
    checkpoints = [
        checkpoint for index, epoch in enumerate(run["history"])
        for checkpoint in epoch["checkpoints"] if not index or checkpoint["updates"]
    ]
    for point, checkpoint in zip(points, checkpoints, strict=True):
        for prefix, key in (("train", "training_probe"), ("validation", "validation")):
            measured = checkpoint[key]
            for field in (
                "mean_cross_entropy", "mean_scaled_cross_entropy", "mean_max_hinge",
                "mean_correct_minus_competitor", "mean_score_variance", "tie_rate",
            ):
                point[f"{prefix}_{field.removeprefix('mean_')}"] = measured[field]
        point["validation_predicted_class_counts"] = checkpoint["validation"]["predicted_class_counts"]
        point["validation_recall_by_class"] = checkpoint["validation"]["recall_by_class"]
    minibatches = minibatch_points(run)
    rows = [batch for epoch in run["history"] for batch in epoch["batches"]]
    for point, batch in zip(minibatches, rows, strict=True):
        if profile := batch.get("adaptation"):
            for family in ("mixer", "activation", "head"):
                for metric in ("eligible", "committed", "deferred", "clipped", "pressure_sum", "nonzero_evidence"):
                    point[f"{family}_{metric}"] = profile[family][metric]
    return {"configuration": run["configuration"], "points": points, "minibatches": minibatches}


def load_curves(paths):
    curves = {}
    for path in paths:
        with gzip.open(path, "rt") as stream:
            archive = json.load(stream)
        for run in archive["runs"]:
            name = run["configuration"]["name"]
            if name not in curves or run["optimizer_updates"] >= curves[name]["points"][-1]["updates"]:
                curves[name] = _measure(run)
    return curves


def _label(config):
    name = config["name"].removesuffix(f"-{config['seed']}")
    return name.replace("dense-ce-", "Dense CE · ").replace("dense-hinge-", "Dense hinge · ").replace(
        "sparse2-hinge-consensus", "Sparse 2×128 · hinge consensus",
    ).replace("sparse4-ce-", "Sparse 4×128 · CE ").replace("-top-one", " + top-one").replace(
        "-conditional", " + conditional",
    ).replace("-bounded", " · bounded")


def render(curves, *, figure, path):
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.ticker import MaxNLocator

    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(2, 2, figsize=(12.8, 8.4))
    metrics = (
        ("updates", "train_cross_entropy", "Fixed training probe", "Global updates", "Cross-entropy"),
        ("updates", "validation_cross_entropy", "Validation partition", "Global updates", "Cross-entropy"),
        ("examples", "validation_accuracy", "Validation accuracy", "Training examples processed", "Accuracy (%)"),
        ("training_cpu_seconds", "validation_max_hinge", "Validation hinge by training cost", "Training CPU (s)", "Max-rival hinge"),
    )
    colors = plt.get_cmap("tab10").colors
    families = {"frozen": 0, "activation": 1, "mixer": 2, "full": 3}
    handles, names = [], []
    for index, record in enumerate(curves):
        case = record["configuration"]
        color = colors[families[case["mode"]] if figure == "loss" else index % len(colors)]
        style = "--" if figure == "loss" and case["objective"] == "multiclass" else "-"
        points = record["points"]
        label = _label(case)
        for ax, (x, y, title, xlabel, ylabel) in zip(axes.flat, metrics, strict=True):
            factor = 100 if y == "validation_accuracy" else 1
            handle, = ax.plot([point[x] for point in points], [point[y] * factor for point in points],
                              linewidth=1.8, linestyle=style, marker="o", markersize=3, color=color)
            ax.set(title=title, xlabel=xlabel, ylabel=ylabel)
            ax.grid(alpha=0.3)
            ax.xaxis.set_major_locator(MaxNLocator(6, integer=x != "training_cpu_seconds"))
            if ax is axes[0][0]:
                handles.append(handle)
                names.append(label)
    fig.suptitle("Dense programmable learning — objective comparison" if figure == "loss"
                 else "Five-epoch learning at pressure threshold 32", fontsize=16)
    fig.legend(handles, names, loc="lower center", ncol=3, fontsize=9)
    fig.tight_layout(rect=(0, 0.11, 1, 0.96))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=165)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archives", nargs="+", type=Path)
    parser.add_argument("--figure", type=Path, required=True)
    parser.add_argument("--data-out", type=Path, required=True)
    parser.add_argument("--kind", choices=("loss", "long"), required=True)
    args = parser.parse_args()
    curves = load_curves(args.archives)
    if args.kind == "loss":
        selected = [c for c in curves.values() if c["configuration"]["name"] in {
            f"dense-{objective}-{mode}-42" for objective in ("ce", "hinge")
            for mode in ("frozen", "activation", "mixer", "full")
        }]
    else:
        selected = [c for c in curves.values()
                    if c["configuration"]["seed"] == 42 and c["points"][-1]["updates"] == 540]
    if not selected:
        parser.error("the input archives have no matching curves")
    render(selected, figure=args.kind, path=args.figure)
    args.data_out.parent.mkdir(parents=True, exist_ok=True)
    args.data_out.write_text(json.dumps(curves, separators=(",", ":")) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
