"""Plot frozen intervention geometry, examined frontiers, and exact duplication."""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np


_TASKS = (("majority", "Six-bit majority"), ("teacher", "Overlapping-predicate teacher"),
          ("triangle", "Thermometer triangle"))
_WIDTHS = (8, 16, 32, 64, 128)
_COLORS = ("#256080", "#ad5b27", "#31775e", "#845887", "#626f79")


def _read(path):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        return json.load(stream)


def _style(axis):
    axis.spines[["top", "right"]].set_visible(False)
    axis.set_axisbelow(True)
    axis.grid(axis="y", color="#dce5e8", lw=.65)


def _width_axis(axis):
    _style(axis)
    axis.set_xscale("log", base=2)
    axis.set_xticks(_WIDTHS, [str(value) for value in _WIDTHS])


def _find(cases, task, width, exposure, *, seed=42):
    return next(case for case in cases if (case["task"], case["width"], case["exposure"], case["seed"]) ==
                (task, width, exposure, seed) and case["regime"] == "full")


def _small_useful(case):
    bands = case["elementary_frontier"]["cumulative_scales"]
    return next(row["beneficial"] for row in bands if row["max_displacement"] == .001)


def _natural(plt, archive, destination):
    cases = archive["cases"]
    entries = {
        (row["task"], row["width"]): row
        for row in archive["fit_matched_landmarks"] if row["seed"] == 42
    }
    metrics = (
        ("Mean smoothed score mass", lambda case: case["geometry"]["total_evidence_with_pseudocount"]["mean"]),
        ("90th percentile of mean TV", lambda case: case["geometry"]["effects"]["all"]["per_edit_mean_tv"]["p90"]),
        ("Score energy effective rank", lambda case:
         case["geometry"]["jacobians"]["scores"]["active_columns"]["energy_entropy_rank"]),
        ("Useful flips at TV ≤ 0.001", _small_useful),
    )
    figure, axes = plt.subplots(len(_TASKS), len(metrics), figsize=(13.1, 7.45),
                               sharex=True, layout="constrained")
    figure.suptitle("Natural width and the geometry of individual edits", fontsize=16, weight="bold")
    for row, (task, title) in enumerate(_TASKS):
        selected = {
            "Initialization": [_find(cases, task, width, 0) for width in _WIDTHS],
            "Exposure 100": [_find(cases, task, width, 100) for width in _WIDTHS],
            "Nearest fit landmark": [
                _find(cases, task, width, entries[task, width]["exposure"])
                if entries[task, width]["within_tolerance"] else None for width in _WIDTHS
            ],
        }
        for column, (label, value) in enumerate(metrics):
            ax = axes[row, column]
            for i, (stage, records) in enumerate(selected.items()):
                ax.plot(_WIDTHS, [value(case) if case is not None else np.nan for case in records],
                        color=_COLORS[i], ls="--" if i == 2 else "-", marker=("o", "s", "D")[i],
                        lw=1.4, ms=4, label=stage)
            _width_axis(ax)
            if row == 0:
                ax.set_title(label, fontsize=10.4)
            if column == 0:
                ax.set_ylabel(title)
            if row == len(_TASKS) - 1:
                ax.set_xlabel("Hidden width")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside lower center", ncols=3, frameon=False)
    figure.savefig(destination, dpi=155, facecolor="white")
    plt.close(figure)


def _frontier_values(frontier, scales):
    points = frontier["points"]
    motion = [point["displacement"] for point in points]
    benefit = np.asarray([point["gain"] for point in points])
    index = np.searchsorted(motion, scales, side="right") - 1
    return np.where(index >= 0, benefit[index], 0)


def _frontiers(plt, archive, destination):
    cases = archive["cases"]
    figure, axes = plt.subplots(2, 2, figsize=(11.5, 7.7), layout="constrained")
    figure.suptitle("Exact and sampled improvement frontiers", fontsize=16, weight="bold")
    scales = np.geomspace(1e-5, .22, 480)
    for axis, exposure in zip(axes[0], (0, 100), strict=True):
        axis.set_title("Teacher at initialization" if exposure == 0 else "Teacher after 100 exposures", loc="left")
        for i, width in enumerate((8, 32, 128)):
            frontier = _find(cases, "teacher", width, exposure)["elementary_frontier"]
            axis.plot(scales, _frontier_values(frontier, scales), color=_COLORS[i], lw=1.7,
                      drawstyle="steps-post", label=f"Width {width}")
        axis.legend(frameon=False)
        axis.set_xscale("log")
        axis.set_xlabel("Maximum mean total variation")
        axis.set_ylabel("Best exact single-edit loss gain (nats)")
        _style(axis)

    case = _find(cases, "teacher", 32, 20)
    named = {
        "All single edits": case["elementary_frontier"],
        "Sampled pairs": case["pairs"]["frontier_sampled_lower_bound"],
        "Same-receiver cube": case["subcubes"]["same_receiver"]["frontier"],
        "Mixed-family cube": case["subcubes"]["mixer_receiver_head"]["frontier"],
        "Distinct-receiver cube": case["subcubes"]["distinct_receivers"]["frontier"],
    }
    axis = axes[1, 0]
    axis.set_title("Teacher width 32 after 20 exposures", loc="left")
    for i, (label, frontier) in enumerate(named.items()):
        axis.plot(scales, _frontier_values(frontier, scales), lw=1.55, color=_COLORS[i],
                  ls="--" if label == "Sampled pairs" else "-", drawstyle="steps-post", label=label)
    proposal = case["proposal"]["domain"]
    if proposal["displacement"] >= scales[0]:
        axis.scatter(proposal["displacement"], proposal["gain"], marker="X", s=46,
                     c="#253b44", label="Actual proposal", zorder=4)
    axis.legend(frameon=False, fontsize=8)
    axis.set_xscale("log")
    axis.set_xlabel("Maximum mean total variation")
    axis.set_ylabel("Best examined loss gain (nats)")
    _style(axis)

    axis = axes[1, 1]
    neighborhoods = ("random", "same_receiver", "distinct_receivers", "mixer_receiver_head", "learner_subset")
    methods = ("first_abs_error_mean_multibit", "second_abs_error_mean_multibit")
    summary = {}
    for name in neighborhoods:
        records = [case["subcubes"][name]["expansion"] for case in cases if name in case.get("subcubes", {})]
        summary[name] = [np.median([record[key] for record in records]) if records else 0 for key in methods]
    index = np.arange(len(neighborhoods))
    values = np.asarray(list(summary.values()))
    for i, label in enumerate(("First order", "Second order")):
        axis.bar(index + (i - .5) * .35, values[:, i], .35, color=_COLORS[i], label=label)
    axis.set_xticks(index, ("Random", "Same\nreceiver", "Distinct\nreceivers", "Mixed\nfamilies", "Learner\nsubset"))
    axis.set_title("Collective loss prediction across exact subcubes", loc="left")
    axis.set_ylabel("Median within-cube mean absolute error (nats)")
    axis.legend(frameon=False)
    _style(axis)
    figure.savefig(destination, dpi=155, facecolor="white")
    plt.close(figure)


def _redundancy(plt, archive, destination):
    figure, axes = plt.subplots(2, 2, figsize=(11.4, 7.7), layout="constrained")
    figure.suptitle("Duplicating receivers changes resolution and preserves repeated score directions",
                    fontsize=15, weight="bold")
    titles = ("Single-copy probability displacement", "Independent score directions",
              "Scaled eligibility under fresh histories", "Frozen update outcome")
    methods = (
        ("active_one_copy_mean_tv", "Mean TV over active isolated edits"),
        ("rank", "Score Jacobian rank"),
        ("eligible", "Eligible LUT entries"),
        ("gain", "Count CE gain (nats)"),
    )
    handles, labels = [], []
    for i, panel in enumerate(archive["panels"]):
        rows = panel["replicas"]
        width = [row["width"] for row in rows]
        color = _COLORS[i]
        name = panel["label"].replace("-", " ").capitalize()
        for ax, (key, label), title in zip(axes.flat, methods, titles, strict=True):
            if key == "rank":
                values = [row["all_entry_geometry"]["jacobians"]["scores"]["all_columns"]["rank"] for row in rows]
            elif key == "gain":
                values = [row["frozen_proposal"]["actual_gain"] for row in rows]
                sum_gains = [row["frozen_proposal"]["isolated_gain_sum"] for row in rows]
                ax.plot(width, sum_gains, color=color, marker="s", ms=4, lw=1.2, ls="--")
            else:
                values = [row[key] for row in rows]
            line, = ax.plot(width, values, color=color, marker="o", ms=4, lw=1.55, label=name)
            if key == "active_one_copy_mean_tv":
                handles.append(line)
                labels.append(name)
                ax.set_yscale("log")
            ax.set_title(title, loc="left", fontsize=11)
            ax.set_ylabel(label)
            _width_axis(ax)
            ax.set_xlabel("Width after replication")
    axes[1, 1].set_title("Frozen update, joint gain (solid) and isolated sum (dashed)", loc="left", fontsize=10.7)
    figure.legend(handles, labels, loc="outside lower center", ncols=3, frameon=False)
    figure.savefig(destination, dpi=155, facecolor="white")
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--landscape", type=Path, default=Path("experiments/results/step126-landscape.json.gz"))
    parser.add_argument("--redundancy", type=Path, default=Path("experiments/results/step126-redundancy.json.gz"))
    parser.add_argument("--figures", type=Path, default=Path("docs/reports/figures"))
    args = parser.parse_args()
    args.figures.mkdir(parents=True, exist_ok=True)

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    landscape = _read(args.landscape)
    _natural(plt, landscape, args.figures / "step126-natural-geometry.png")
    _frontiers(plt, landscape, args.figures / "step126-frontiers.png")
    _redundancy(plt, _read(args.redundancy), args.figures / "step126-redundancy.png")


if __name__ == "__main__":
    main()
