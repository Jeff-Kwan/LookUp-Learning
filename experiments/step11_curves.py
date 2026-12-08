"""Render measured Step 11 learning trajectories from the run archives."""

import argparse
from collections import defaultdict
import gzip
import json
from pathlib import Path

from .io import write_report


RESULTS = Path("experiments/results")
FIGURES = Path("docs/reports/figures")
CONDITIONS = {
    "greedy": ("Greedy", "#202a36"),
    "count-bit": ("Count · bit cost", "#23689b"),
    "count-free": ("Count · free", "#b66802"),
    "count-pending": ("Count · pending", "#805537"),
    "count-functional": ("Count · functional cost", "#137d60"),
    "threshold-functional": ("Threshold only", "#8555a1"),
    "greedy-threshold-functional": ("Greedy + threshold", "#b33949"),
    "count-threshold-functional": ("Count + threshold", "#007f98"),
}
METRICS = ("mean_cross_entropy", "accuracy")


def _measurements(evaluation):
    return {key: evaluation[key] for key in METRICS}


def run_curve(run, source):
    """Translate within-epoch evaluation coordinates to run totals."""
    config, history = run["configuration"], run["history"]
    points, epochs = [], []
    updates = examples = cpu = 0
    for number, epoch in enumerate(history, 1):
        if epoch["epoch"] != number:
            raise ValueError(f"{source}: {config['name']} has out-of-order epochs")
        for check in epoch["checkpoints"][0 if number == 1 else 1:]:
            point = {
                "updates": updates + check["updates"],
                "examples": examples + check["examples_seen"],
                "training_cpu_seconds": cpu + check["cumulative_training_cpu_seconds"],
                "training_probe": _measurements(check["training_probe"]),
                "validation": _measurements(check["validation"]),
            }
            if points and any(point[key] <= points[-1][key] for key in ("updates", "examples", "training_cpu_seconds")):
                raise ValueError(f"{source}: {config['name']} has non-increasing checkpoint coordinates")
            points.append(point)
        updates += epoch["optimizer_updates"]
        examples += epoch["examples_seen"]
        cpu += epoch["training_cpu_seconds"]
        epochs.append({
            "epoch": number,
            "updates": updates,
            "examples": examples,
            "training_cpu_seconds": cpu,
            "training_wall_seconds": epoch["training_wall_seconds"],
            "full_training": _measurements(epoch["final_train"]),
            "validation": _measurements(epoch["final_validation"]),
        })
    if not points or points[-1]["updates"] != run["optimizer_updates"] or len(epochs) != run["epochs"]:
        raise ValueError(f"{source}: {config['name']} does not have a complete trajectory")
    return {"configuration": config, "source": source.as_posix(), "points": points, "epochs": epochs}


def collect_archives(paths, *, explicit=False):
    """Group matched geometry, data order, and training-budget comparisons."""
    groups = {}
    for path in paths:
        opener = gzip.open if path.suffix == ".gz" else open
        with opener(path, "rt", encoding="utf-8") as stream:
            archive = json.load(stream)
        if "runs" not in archive:
            if explicit:
                raise ValueError(f"{path}: expected a Step 11 training archive")
            continue
        dataset = archive["dataset"]
        for row in archive["runs"]:
            run = run_curve(row, path)
            config = run["configuration"]
            geometry = (config["width"], config["depth"], config["composition"], config["initialization"])
            budget = (row["epochs"], row["optimizer_updates"], dataset["train_examples"], dataset["validation_examples"])
            dataset_order = (tuple(dataset["train_order_sha256"]), dataset["validation_order_sha256"])
            key = (geometry, budget, dataset_order)
            if key not in groups:
                groups[key] = {"dataset": dataset, "runs": []}
            groups[key]["runs"].append(run)
    if not groups:
        raise ValueError("no Step 11 training archives found")
    return groups


def _condition(config):
    name = config["name"].removesuffix(f"-{config['seed']}")
    return name.removesuffix("-wide").removesuffix("-two-identity")


def _plot(group, path, palette):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import EngFormatter, PercentFormatter

    # Keep repeated acquisitions in the data. Display the first run of each
    # condition and seed, with its measured time and provenance intact.
    unique = {}
    for run in group["runs"]:
        config = run["configuration"]
        unique.setdefault((_condition(config), config["seed"]), run)
    conditions = sorted({condition for condition, _ in unique}, key=lambda name: (
        tuple(palette).index(name) if name in palette else len(palette), name,
    ))
    seeds = sorted({seed for _, seed in unique})
    dashes = ("-", "--", "-.", ":", (0, (5, 1, 1, 1, 1, 1)))
    seed_styles = {seed: dashes[index % len(dashes)] for index, seed in enumerate(seeds)}
    alternate_colors = iter(("#725844", "#7e7954", "#654160", "#3e6581", "#596c39"))
    styles = {}
    for name in conditions:
        if name in palette:
            styles[name] = palette[name]
        else:
            styles[name] = (name.replace("-", " ").capitalize(), next(alternate_colors, "#696969"))

    figure, axes = plt.subplots(3, 2, figsize=(11.2, 10.0))
    figure.subplots_adjust(left=0.105, right=0.966, top=0.815, bottom=0.11, hspace=0.77, wspace=0.31)
    first = next(iter(unique.values()))
    config, epochs = first["configuration"], len(first["epochs"])
    epoch_label = "epoch" if epochs == 1 else "epochs"
    bank_label = "bank" if config["depth"] == 1 else "banks"
    figure.suptitle(f"MNIST learning trajectories · width {config['width']}, "
                    f"{config['depth']} {bank_label}, {epochs} {epoch_label}", y=0.97, fontsize=17, weight="bold")
    examples = group["dataset"]["train_examples"]
    held_out = group["dataset"]["validation_examples"]
    figure.text(0.5, 0.929, f"{examples:,} training examples per epoch · {held_out:,} validation examples",
                ha="center", fontsize=10, color="#46515d")

    condition_handles = [Line2D([0], [0], color=styles[name][1], lw=2, label=styles[name][0]) for name in conditions]
    seed_handles = [Line2D([0], [0], color="#384350", lw=1.6, ls=seed_styles[seed], label=f"Seed {seed}") for seed in seeds]
    figure.legend(handles=condition_handles, loc="upper center", bbox_to_anchor=(0.5, 0.915),
                  ncols=min(4, len(conditions)), frameon=False, fontsize=9)
    figure.legend(handles=seed_handles, loc="upper center", bbox_to_anchor=(0.5, 0.867), ncols=min(5, len(seeds)),
                  frameon=False, fontsize=9)

    end_times = [run["points"][-1]["training_cpu_seconds"] for run in unique.values()]
    log_cpu = max(end_times) > 5 * min(end_times)
    cpu_label = "Training CPU (s, log beyond 1 s)" if log_cpu else "Training CPU (s)"
    panels = (
        ("updates", "validation", "mean_cross_entropy", "Validation CE", "Global updates"),
        ("training_cpu_seconds", "validation", "mean_cross_entropy", "Validation CE", cpu_label),
        ("updates", "training_probe", "mean_cross_entropy", "Fixed training-probe CE", "Global updates"),
        ("training_cpu_seconds", "training_probe", "mean_cross_entropy", "Fixed training-probe CE", cpu_label),
        ("examples", "training_probe", "accuracy", "Fixed training-probe accuracy", "Examples processed"),
        ("examples", "validation", "accuracy", "Validation accuracy", "Examples processed"),
    )
    for axis, (x, split, metric, title, xlabel) in zip(axes.flat, panels, strict=True):
        for (condition, seed), run in unique.items():
            points = run["points"]
            axis.plot([p[x] for p in points], [p[split][metric] for p in points], color=styles[condition][1],
                      lw=1.55, ls=seed_styles[seed], marker="o", ms=2.0, alpha=0.90)
        axis.set(xlabel=xlabel, ylabel="Accuracy" if metric == "accuracy" else "Mean CE (nats/example)")
        axis.set_title(title, loc="left", fontsize=11)
        if metric == "accuracy":
            axis.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
            axis.set_ylim(0, 1)
        if x == "examples":
            axis.xaxis.set_major_formatter(EngFormatter(sep=""))
        if x == "training_cpu_seconds" and log_cpu:
            axis.set_xscale("symlog", linthresh=1)
        axis.tick_params(labelsize=9)
        axis.margins(x=0.025)
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(axis="y", color="#d7dfe5", lw=0.6)
        axis.set_axisbelow(True)

    sources = sorted({Path(run["source"]).name for run in unique.values()})
    figure.text(0.105, 0.028, "Run archives  " + " · ".join(sources), color="#46515d", fontsize=9, wrap=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=155)
    plt.close(figure)
    return [{"condition": condition, "seed": seed, "source": run["source"]}
            for (condition, seed), run in unique.items()]


def render_series(series, palette, *, description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("archives", nargs="*", type=Path, help="defaults to discovery in the results directory")
    parser.add_argument("--results-dir", type=Path, default=RESULTS)
    parser.add_argument("--figure-dir", type=Path, default=FIGURES)
    parser.add_argument("--data-out", type=Path)
    args = parser.parse_args()
    output = args.data_out or args.results_dir / f"{series}-curves.json.gz"
    paths = args.archives or sorted(args.results_dir.glob(f"{series}-*.json.gz"))
    paths = [path for path in paths if path.resolve() != output.resolve() and path.name != f"{series}-curves.json.gz"]
    try:
        groups = collect_archives(paths, explicit=bool(args.archives))
    except ValueError as error:
        parser.error(str(error))
    figures = []
    used_names = defaultdict(int)
    for ((width, depth, _, _), (epochs, _, _, _), _), group in sorted(groups.items()):
        name = f"{series}-curves-w{width}-d{depth}-e{epochs}"
        used_names[name] += 1
        suffix = "" if used_names[name] == 1 else f"-{used_names[name]}"
        filename = args.figure_dir / f"{name}{suffix}.png"
        selected = _plot(group, filename, palette)
        figures.append({**group, "figure": filename.as_posix(), "plotted_runs": selected})
    write_report(output, {"format": f"lrp-{series}-curves-v1", "comparisons": figures})


def main():
    render_series("step11", CONDITIONS, description=__doc__)


if __name__ == "__main__":
    main()
