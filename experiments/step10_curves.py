"""Render scientific learning curves from Step 10 experiment archives."""

import argparse
import gzip
import json
from pathlib import Path


def curve_points(run):
    """Turn epoch-local measurements into cumulative updates, examples, and CPU."""
    updates = examples = 0
    cpu_seconds = 0.0
    points = []
    for epoch_number, epoch in enumerate(run["history"], 1):
        for checkpoint in epoch["checkpoints"]:
            if points and not checkpoint["updates"]:
                continue
            validation = checkpoint["validation"]
            train_probe = checkpoint["training_probe"]
            points.append({
                "epoch": epoch_number,
                "updates": updates + checkpoint["updates"],
                "examples": examples + checkpoint["examples_seen"],
                "training_cpu_seconds": cpu_seconds + checkpoint["cumulative_training_cpu_seconds"],
                "train_probe_examples": train_probe["examples"],
                "train_probe_loss": train_probe["mean_optimized_loss"],
                "train_probe_accuracy": train_probe["accuracy"],
                "validation_loss": validation["mean_optimized_loss"],
                "validation_accuracy": validation["accuracy"],
            })
        updates += epoch["optimizer_updates"]
        examples += epoch["examples_seen"]
        cpu_seconds += epoch["training_cpu_seconds"]
    return points


def minibatch_points(run):
    """Expose turnover and sampled exact same-batch changes on the global axis."""
    arch = run["architecture"]
    head_votes = arch["classes"] * arch["votes_per_class"]
    updates = examples = 0
    points = []
    for epoch in run["history"]:
        for batch in epoch["batches"]:
            updates += 1
            examples += batch["examples"]
            point = {
                "updates": updates,
                "examples": examples,
                "parameter_flips": batch["flipped_entries"],
                "consecutive_reversals": batch["consecutive_reversals"],
            }
            if "dense_families" in batch:
                for family, stats in batch["dense_families"].items():
                    point[f"{family}_flips"] = stats.get("flipped_entries", 0)
            if observation := batch.get("observations"):
                point["same_batch_loss_before"] = observation["before_loss"] / batch["examples"]
                point["same_batch_loss_after"] = observation["after_loss"] / batch["examples"]
                if "changed_signal_fractions" in observation:
                    point["changed_output_vote_fraction"] = observation["changed_signal_fractions"]["output"]
                elif "dense_replay" in observation:
                    complete = observation["dense_replay"]["global_replays"]["complete"]
                    if "changed_head_vote_positions" in complete:
                        point["changed_output_vote_fraction"] = (
                            complete["changed_head_vote_positions"] / (head_votes * batch["examples"])
                        )
            points.append(point)
    return points


def _read_curves(paths):
    by_name = {}
    for path in paths:
        with gzip.open(path, "rt", encoding="utf-8") as stream:
            archive = json.load(stream)
        for run in archive["runs"]:
            config = run["configuration"]
            points = curve_points(run)
            existing = by_name.get(config["name"])
            curve = {"configuration": config, "points": points, "minibatches": minibatch_points(run)}
            if existing is None or points[-1]["updates"] >= existing["points"][-1]["updates"]:
                by_name[config["name"]] = curve
    return list(by_name.values())


def _attach_replayed_perturbations(curves, paths):
    rows = {
        curve["configuration"]["name"]: {point["updates"]: point for point in curve["minibatches"]}
        for curve in curves
    }
    for path in paths:
        with gzip.open(path, "rt", encoding="utf-8") as stream:
            replays = json.load(stream)["runs"]
        for replay in replays:
            condition = replay["condition"]
            if condition not in rows:
                continue
            samples = replay["samples"]
            if not replay["verified_final_executable"] or replay["verified_loss_samples"] != len(samples):
                raise ValueError(f"{condition} does not have a verified perturbation replay")
            for sample in samples:
                update = sample.get("global_update", sample["update"])
                point = rows[condition][update]
                if point["parameter_flips"] != sample["flipped_entries"]:
                    raise ValueError(f"{condition} replay flips disagree at update {update}")
                for key in ("before", "after"):
                    loss = sample[f"{key}_loss"] / sample["examples"]
                    if point.get(f"same_batch_loss_{key}") != loss:
                        raise ValueError(f"{condition} replay {key} loss disagrees at update {update}")
                changed = sample["changed_signal_fractions"]["output"]
                if point.get("changed_output_vote_fraction", changed) != changed:
                    raise ValueError(f"{condition} replay output change disagrees at update {update}")
                point["changed_output_vote_fraction"] = changed


def _plot(ax, curve, x, y, *, color, label, marker="o"):
    points = curve["points"]
    scale = 100 if y.endswith("accuracy") else 1
    return ax.plot(
        [point[x] for point in points], [point[y] * scale for point in points],
        color=color, label=label, marker=marker, markersize=3.2, linewidth=1.65,
    )[0]


def _screening_figure(curves, plot):
    fig, axes = plot.subplots(3, 2, figsize=(9.4, 8.1), sharex=True, sharey=True)
    colors = {"frozen": "#5C6770", "mixer": "#007D9E", "activation": "#BA4D28", "full": "#6648A5"}
    labels = {"frozen": "Frozen body", "mixer": "Mixer only", "activation": "Activation only", "full": "Full"}
    for row, family in enumerate(("threshold", "parity", "random")):
        panel = [curve for curve in curves if
                 curve["configuration"]["activation"] == family
                 and len(curve["configuration"]["hidden_widths"]) == 1]
        if len(panel) != 4 or {curve["configuration"]["mode"] for curve in panel} != set(labels):
            raise ValueError(f"screening figure needs the four paired {family} modes from one seed")
        for curve in panel:
            mode = curve["configuration"]["mode"]
            for ax, y in zip(axes[row], ("train_probe_loss", "validation_loss"), strict=True):
                _plot(ax, curve, "updates", y, color=colors[mode], label=labels[mode])
        axes[row][0].set_ylabel(f"{family.capitalize()}\nMean margin loss")
        for ax, y in zip(axes[row], ("train_probe_loss", "validation_loss"), strict=True):
            paths = {tuple(point[y] for point in curve["points"]) for curve in panel}
            if len(paths) == 1:
                ax.text(.98, .91, "All four curves overlap", transform=ax.transAxes, ha="right", color="#43505B")
    axes[0][0].set_title("Fixed training probe")
    axes[0][1].set_title("Validation partition")
    for ax in axes[-1]:
        ax.set_xlabel("Global updates")
    for ax in axes[:, 0]:
        ax.set_xticks((0, 27, 54, 81, 108))
    handles, legend = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, legend, loc="upper center", bbox_to_anchor=(.5, .927), ncols=4, frameon=False)
    fig.suptitle("One dense transform across activation and fitting choices", x=.112, ha="left", fontsize=15)
    fig.subplots_adjust(top=.855, bottom=.075, left=.117, right=.976, wspace=.16, hspace=.17)
    return fig


def _long_label(config, seeds):
    width = config["hidden_widths"]
    dimensions = f"{len(width)}×{width[0]}" if all(w == width[0] for w in width) else "–".join(map(str, width))
    suffix = " · Q16" if config["credit_merge"] == "signed-normalized" else ""
    if config.get("sparse"):
        title = f"Sparse {dimensions}"
    else:
        title = f"{config['composition'].capitalize()} {dimensions} · {config['activation']} {config['mode']}"
        if config.get("dense_head"):
            title += " · dense head"
    if config["threshold"] != 32:
        title += " · immediate"
    if len(seeds) > 1:
        title += f" · seed {config['seed']}"
    return title + suffix


def _long_figure(curves, plot):
    fig, axes = plot.subplots(2, 2, figsize=(11.1, 7.1))
    colors = plot.get_cmap("tab10").colors
    markers = ("o", "s", "D", "^", "v", "P", "X", "*", "<", ">")
    axes[0][1].sharey(axes[0][0])
    axes[1][1].sharey(axes[0][0])
    axes[1][0].set_ylim(0, 100)
    seeds = {curve["configuration"]["seed"] for curve in curves}
    panels = (
        (axes[0][0], "updates", "train_probe_loss", "Fixed training probe", "Mean margin loss"),
        (axes[0][1], "updates", "validation_loss", "Validation partition", "Mean margin loss"),
        (axes[1][0], "updates", "validation_accuracy", "Validation accuracy", "Accuracy (%)"),
        (axes[1][1], "training_cpu_seconds", "validation_loss", "Validation loss by training cost", "Mean margin loss"),
    )
    handles = []
    for index, curve in enumerate(curves):
        config = curve["configuration"]
        color = colors[index % len(colors)]
        label = _long_label(config, seeds)
        for panel, (ax, x, y, _, _) in enumerate(panels):
            handle = _plot(ax, curve, x, y, color=color, label=label, marker=markers[index % len(markers)])
            if panel == 0:
                handles.append(handle)
    ends = sorted({
        max(point["updates"] for point in curve["points"] if point["epoch"] == epoch)
        for curve in curves for epoch in {point["epoch"] for point in curve["points"]}
    })
    for ax, x, _, title, ylabel in panels:
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.set_xlabel("Global updates" if x == "updates" else "Cumulative training CPU (s)")
        if x == "updates":
            for update in ends[:-1]:
                ax.axvline(update, color="#D4DCE3", linewidth=.75, zorder=0)
            ax.set_xticks((0, *ends))
    rows = (len(handles) + 2) // 3
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.5, .012), ncols=3, frameon=False)
    fig.suptitle("Learning trajectories over five scheduled MNIST epochs", x=.084, ha="left", fontsize=15)
    fig.subplots_adjust(top=.895, bottom=.12 + .025 * rows, left=.084, right=.976, hspace=.39, wspace=.26)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archives", nargs="+", type=Path)
    parser.add_argument("--kind", choices=("screening", "long"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--data-out", type=Path, help="optional JSON with cumulative curves, turnover, and sampled exact updates")
    parser.add_argument("--perturbations", type=Path, action="append",
                        help="verified perturbation replay archive to merge into the optional JSON")
    args = parser.parse_args()
    curves = _read_curves(args.archives)
    if not curves:
        parser.error("the archives do not contain learning curves")
    _attach_replayed_perturbations(curves, args.perturbations or ())

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plot

    with plot.rc_context({
        "figure.facecolor": "white", "font.size": 10, "axes.spines.top": False,
        "axes.spines.right": False, "axes.grid": True, "axes.axisbelow": True,
        "grid.color": "#DCE2E7", "grid.linewidth": .63, "axes.titleweight": "bold",
        "legend.fontsize": 8.7,
    }):
        figure = (_screening_figure if args.kind == "screening" else _long_figure)(curves, plot)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(args.output, dpi=180)
        plot.close(figure)
    if args.data_out is not None:
        args.data_out.parent.mkdir(parents=True, exist_ok=True)
        args.data_out.write_text(json.dumps(curves, separators=(",", ":")) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
