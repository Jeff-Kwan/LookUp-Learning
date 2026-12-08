"""Normalize archived learning curves and render the seed-42 Step 10.6 comparisons."""

import argparse
import gzip
import json
from math import isfinite
from pathlib import Path


RESULTS = Path("experiments/results")
FIGURES = Path("docs/reports/figures")
HISTORICAL_ARCHIVES = (
    "step105-long-partial", "step105-long-combined", "step105-long-top-one",
    "step105-long-confirmation43", "step105-long-confirmation44", "step105-sparse-reference",
    "step105-credit",
)
HISTORICAL_CONDITIONS = {
    *(f"dense-ce-mixer{method}-{seed}" for seed in (42, 43, 44) for method in ("", "-top-one")),
    "dense-ce-full-42", "dense-ce-full-top-one-42", "dense-ce-full-top-one-conditional-42",
    "dense-ce-activation-42", "dense2-ce-full-42", "dense2-ce-full-bounded-42",
    "sparse2-hinge-consensus-42",
}

GREEDY_PANELS = (
    ("Mixer only", (
        ("dense-ce-mixer-42", "Independent (packed)", "independent"),
        ("dense-ce-mixer-top-one-42", "Top-one (packed)", "top-one"),
        ("q16-mixer-greedy-42", "Greedy", "greedy"),
    )),
    ("Mixer and activation", (
        ("dense-ce-full-42", "Independent (packed)", "independent"),
        ("dense-ce-full-top-one-42", "Top-one (packed)", "top-one"),
        ("dense-ce-full-top-one-conditional-42", "Top-one + conditional (packed)", "top-one-conditional"),
        ("q16-full-conditional-42", "Independent + conditional", "conditional"),
        ("q16-full-greedy-42", "Greedy", "greedy"),
        ("q16-full-greedy-conditional-42", "Greedy + conditional", "greedy-conditional"),
    )),
)

RECONCILIATION_PANELS = (
    ("Mixer only", (
        ("float64-mixer-independent-42", "Independent", "independent"),
        ("float64-mixer-top-one-42", "Top-one", "top-one"),
        ("float64-mixer-greedy-42", "Greedy", "greedy"),
        ("float64-mixer-greedy-residual-42", "Greedy + residual", "residual"),
        ("float64-mixer-greedy-invalidation-42", "Greedy + invalidation", "invalidation"),
        ("float64-mixer-independent-decay-42", "Independent + decay", "independent-decay"),
        ("float64-mixer-greedy-decay-42", "Greedy + decay", "greedy-decay"),
    )),
    ("Mixer and activation", (
        ("float64-full-independent-42", "Independent", "independent"),
        ("float64-full-top-one-42", "Top-one", "top-one"),
        ("float64-full-greedy-42", "Greedy", "greedy"),
        ("float64-full-greedy-conditional-42", "Greedy + conditional", "greedy-conditional"),
        ("float64-full-greedy-residual-42", "Greedy + residual", "residual"),
        ("float64-full-independent-decay-42", "Independent + decay", "independent-decay"),
    )),
)

STYLES = {
    "independent": ("#566270", "-", "o"),
    "top-one": ("#2166AC", "-", "s"),
    "greedy": ("#008266", "-", "^"),
    "conditional": ("#AF5318", "-", "D"),
    "top-one-conditional": ("#64499A", "-", "P"),
    "greedy-conditional": ("#A9517D", "-", "D"),
    "residual": ("#AC6800", "-", "P"),
    "invalidation": ("#973C80", "-", "D"),
    "independent-decay": ("#B34636", ":", "v"),
    "greedy-decay": ("#008492", "--", "X"),
}


def _wall_provenance(run):
    recorded = [point.get("elapsed_run_wall_seconds")
                for epoch in run["history"] for point in epoch["checkpoints"]]
    if not any(value is not None for value in recorded):
        return "not_recorded"
    worker_wall = run.get("worker_wall_seconds")
    if (any(value is None or not isfinite(value) or value < 0 for value in recorded)
            or worker_wall is None or worker_wall < recorded[-1]
            or any(later < earlier for earlier, later in zip(recorded, recorded[1:]))):
        return "incomplete_or_restarted_worker_clock"
    return "monotonic_worker_elapsed"


def _normalize(run, source):
    points, minibatches, epoch_ends = [], [], []
    prior_updates = prior_examples = 0
    prior_cpu = prior_epoch_wall = prior_training_wall = 0.0
    wall_provenance = _wall_provenance(run)
    config = run["configuration"]
    representation = config.get("representation")
    evidence_scale = 16 if representation == "q16" else run["history"][0].get("evidence_unit_scale", 1)
    batch_loss = "cross_entropy" if representation else {
        "cross_entropy": "scaled_cross_entropy",
        "multiclass": "max_rival_hinge",
        "all_rival": "all_rival_hinge",
    }[config["objective"]]
    for epoch_number, epoch in enumerate(run["history"], 1):
        batch_examples = [0]
        for update, batch in enumerate(epoch["batches"], 1):
            batch_examples.append(batch_examples[-1] + batch["examples"])
            minibatches.append({
                **batch, "epoch": epoch_number, "update_in_epoch": update,
                "batch_examples": batch["examples"], "updates": prior_updates + update,
                "examples": prior_examples + batch_examples[-1],
            })
        if (epoch["optimizer_updates"] != len(batch_examples) - 1
                or epoch["examples_seen"] != batch_examples[-1]):
            raise ValueError(f"{source}: inconsistent epoch {epoch_number} batch totals")
        for checkpoint in epoch["checkpoints"]:
            update = checkpoint["updates"]
            if checkpoint["examples_seen"] != batch_examples[update]:
                raise ValueError(f"{source}: inconsistent checkpoint examples at epoch {epoch_number}")
            if points and not update:
                continue
            point = {
                **checkpoint, "epoch": epoch_number, "update_in_epoch": update,
                "updates": prior_updates + update, "examples": prior_examples + batch_examples[update],
                "training_cpu_seconds": prior_cpu + checkpoint["cumulative_training_cpu_seconds"],
            }
            if wall_provenance == "monotonic_worker_elapsed":
                point["run_wall_seconds"] = checkpoint["elapsed_run_wall_seconds"]
            points.append(point)
        prior_updates += epoch["optimizer_updates"]
        prior_examples += epoch["examples_seen"]
        prior_cpu += epoch["training_cpu_seconds"]
        prior_training_wall += epoch["training_wall_seconds"]
        prior_epoch_wall += epoch["epoch_wall_seconds"]
        epoch_ends.append({
            **{key: value for key, value in epoch.items()
               if key not in ("checkpoints", "batches", "flip_history", "snapshot")},
            "epoch": epoch_number, "updates": prior_updates, "examples": prior_examples,
            "cumulative_training_cpu_seconds": prior_cpu,
            "cumulative_training_wall_seconds": prior_training_wall,
            "cumulative_epoch_wall_seconds": prior_epoch_wall,
        })
    if (not points or points[0]["updates"] != 0
            or any(b["updates"] <= a["updates"] for a, b in zip(points, points[1:]))
            or points[-1]["updates"] != prior_updates or run["optimizer_updates"] != prior_updates):
        raise ValueError(f"{source}: incomplete or unordered checkpoint trajectory")
    return {
        **{key: value for key, value in run.items() if key != "history"},
        "source_archive": str(source), "wall_time_provenance": wall_provenance,
        "execution": "array" if representation else "packed", "evidence_unit_scale": evidence_scale,
        "same_batch_observation_loss": f"sum_{batch_loss}",
        "points": points, "minibatches": minibatches, "epoch_ends": epoch_ends,
    }


def load_curves(paths):
    """Preserve the most complete trajectory and retain any repeated archives."""
    curves, archives, alternatives = {}, {}, {}
    for path in paths:
        with gzip.open(path, "rt", encoding="utf-8") as stream:
            archive = json.load(stream)
        historical = path.name.startswith("step105-")
        picked = [run for run in archive.get("runs", ()) if "history" in run and "configuration" in run
                  and (not historical or run["configuration"]["name"] in HISTORICAL_CONDITIONS)]
        if not picked:
            continue
        archives[str(path)] = {key: value for key, value in archive.items() if key != "runs"}
        for run in picked:
            name = run["configuration"]["name"]
            curve = _normalize(run, path)
            previous = curves.get(name)
            if previous is None:
                curves[name] = curve
            elif (curve["optimizer_updates"] > previous["optimizer_updates"]
                  or (curve["optimizer_updates"] == previous["optimizer_updates"] and not historical
                      and Path(previous["source_archive"]).name.startswith("step105-"))):
                alternatives.setdefault(name, []).append(previous)
                curves[name] = curve
            else:
                alternatives.setdefault(name, []).append(curve)
    return archives, curves, alternatives


def _plot_rows(curves, panels, title, path):
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plot
    from matplotlib.ticker import MaxNLocator, ScalarFormatter

    specs = (
        ("updates", "training_probe", "mean_cross_entropy", "Training probe", "Cross-entropy", "Global updates"),
        ("updates", "validation", "mean_cross_entropy", "Validation loss", "Cross-entropy", "Global updates"),
        ("examples", "validation", "accuracy", "Validation accuracy", "Accuracy (%)", "Training examples (thousands)"),
        ("training_cpu_seconds", "validation", "mean_max_hinge", "Validation hinge", "Max-rival hinge", "Training CPU (s)"),
    )
    with plot.rc_context({
        "figure.facecolor": "white", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "axes.axisbelow": True, "grid.color": "#E2E7ED", "grid.linewidth": 0.65,
    }):
        fig = plot.figure(figsize=(16, 8.3), layout="constrained")
        grid = fig.add_gridspec(4, 4, height_ratios=(1, 0.22, 1, 0.22))
        for row, (scope, entries) in enumerate(panels):
            selected = [(curves[name], label, styling) for name, label, styling in entries]
            cpu = [curve["points"][-1]["training_cpu_seconds"] for curve, _, _ in selected]
            max_cpu = max(cpu)
            different_cpu_scales = max_cpu > 4 * min(cpu)
            handles = []
            for index, (x, source, metric, heading, ylabel, xlabel) in enumerate(specs):
                ax = fig.add_subplot(grid[2 * row, index])
                for curve, label, styling in selected:
                    points = curve["points"]
                    color, style, marker = STYLES[styling]
                    if label.endswith("(packed)"):
                        style = "--"
                    xfactor = 1000 if x == "examples" else 1
                    yfactor = 100 if metric == "accuracy" else 1
                    handle, = ax.plot(
                        [point[x] / xfactor for point in points],
                        [point[source][metric] * yfactor for point in points],
                        color=color, linestyle=style, marker=marker, markersize=4, linewidth=1.7,
                        markevery=[0, *range(4, len(points), 4)], label=label,
                    )
                    if index == 0:
                        handles.append(handle)
                if x == "training_cpu_seconds":
                    if different_cpu_scales:
                        ax.set_xscale("symlog", linthresh=5)
                        ax.set_xticks([tick for tick in (0, 5, 15, 50, 150, 250) if tick <= max_cpu * 1.05])
                        ax.xaxis.set_major_formatter(ScalarFormatter())
                        xlabel += " · symlog"
                    else:
                        ax.xaxis.set_major_locator(MaxNLocator(5))
                    ax.set_xlim(left=0)
                else:
                    ticks = [0] + [ep[x] / xfactor for ep in selected[0][0]["epoch_ends"]]
                    ax.set_xticks(ticks)
                    ax.set_xlim(0, ticks[-1] * 1.02)
                if metric == "accuracy":
                    ax.set_ylim(0, 100)
                ax.set_xlabel(xlabel)
                ax.set_ylabel(ylabel)
                ax.set_title(f"{scope}\n{heading}" if index == 0 else heading,
                             loc="left", fontsize=10.5, fontweight="bold")
            legend = fig.add_subplot(grid[2 * row + 1, :])
            legend.set_axis_off()
            legend.legend(handles=handles, ncols=min(4, len(handles)), loc="center", frameon=False, fontsize=9)
        fig.suptitle(title, fontsize=16, fontweight="bold")
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=165)
        plot.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archives", nargs="*", type=Path, help="training archives; defaults include matched Step 10.5 controls")
    parser.add_argument("--results-dir", type=Path, default=RESULTS)
    parser.add_argument("--data-out", type=Path, default=RESULTS / "step106-curves.json.gz")
    parser.add_argument("--greedy-figure", type=Path, default=FIGURES / "step106-greedy-curves.png")
    parser.add_argument("--reconciliation-figure", type=Path, default=FIGURES / "step106-reconciliation-curves.png")
    args = parser.parse_args()
    paths = args.archives or [
        *(args.results_dir / f"{stem}.json.gz" for stem in HISTORICAL_ARCHIVES),
        *sorted(args.results_dir.glob("step106-*.json.gz")),
    ]
    paths = [path for path in paths if path.resolve() != args.data_out.resolve() and path.name != "step106-curves.json.gz"]
    archives, curves, alternatives = load_curves(paths)
    for panels in (GREEDY_PANELS, RECONCILIATION_PANELS):
        missing = [name for _, entries in panels for name, _, _ in entries
                   if name not in curves or curves[name]["optimizer_updates"] != 540]
        if missing:
            parser.error(f"the five-epoch archives are missing these figure conditions: {', '.join(missing)}")

    args.data_out.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(args.data_out, "wt", encoding="utf-8") as stream:
        json.dump({
            "format": "lrp-step106-curves-v1",
            "archives": archives, "runs": curves, "alternate_archived_runs": alternatives,
            "figures": {"greedy": GREEDY_PANELS, "reconciliation": RECONCILIATION_PANELS},
        }, stream, separators=(",", ":"), allow_nan=False)
    _plot_rows(curves, GREEDY_PANELS, "Q16 allocation and conditional fitting · seed 42", args.greedy_figure)
    _plot_rows(curves, RECONCILIATION_PANELS, "Float64 pressure reconciliation · seed 42", args.reconciliation_figure)


if __name__ == "__main__":
    main()
