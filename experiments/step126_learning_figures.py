"""Render the Step 12.6 synthetic learning trajectories from archived runs."""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from .step126_tasks import WIDTHS


_WIDTH_COLORS = dict(zip(WIDTHS, ("#596677", "#3776a8", "#129486", "#ad651c", "#a14777"), strict=True))
_TITLES = {"majority": "Strict majority", "interval": "Count interval", "parity": "Parity",
           "nonmonotonic": "Nonmonotonic count", "teacher": "Overlapping teacher",
           "triangle": "Triangle", "sinusoid": "Shifted sinusoid"}
_INPUTS = {"width": ("width-seed42", "width-confirmation"),
           "controls": ("controls-seed42", "controls-confirmation"),
           "continued": ("learning-continuation", "wide-triangle-H4")}


def _load(directory, group):
    output = []
    for name in _INPUTS[group]:
        path = directory / f"step126-{name}.json.gz"
        with gzip.open(path, "rt", encoding="utf-8") as stream:
            output.extend(json.load(stream)["runs"])
    return output


def _match(runs, **conditions):
    return [run for run in runs if all(run["configuration"][key] == value for key, value in conditions.items())]


def _curve(run, partition, metric):
    initial = run["initial"][partition][metric]
    return [initial, *(e[partition][metric] for e in run["history"])]


def _axis(run, measurement):
    return [0, *(e[measurement] for e in run["history"])]


def _plot_band(ax, runs, partition, metric, color, label=None, *, style="-"):
    axis = np.asarray(_axis(runs[0], "examples")) / 1000
    values = np.array([_curve(run, partition, metric) for run in runs])
    ax.plot(axis, values.mean(axis=0), lw=1.65, label=label, color=color, ls=style)
    if len(runs) > 1:
        ax.fill_between(axis, values.min(axis=0), values.max(axis=0), alpha=.13, color=color, linewidth=0)


def _style(ax, title="", xlabel=None, ylabel=None):
    if title:
        ax.set_title(title, loc="left", fontsize=11, weight="bold")
    if xlabel:
        ax.set_xlabel(xlabel)
    if ylabel:
        ax.set_ylabel(ylabel)
    ax.spines[["right", "top"]].set_visible(False)
    ax.grid(axis="y", color="#d8e1e7", lw=.6)
    ax.set_axisbelow(True)
    ax.tick_params(labelsize=8)


def _width_panel(plt, directory, runs):
    figure, axes = plt.subplots(2, 4, figsize=(14, 6.8), layout="constrained")
    figure.suptitle("Step 12.6 · Width and function learning on exact domains", fontsize=16, weight="bold")
    for ax, (task, name) in zip(axes.flat, _TITLES.items()):
        metric = "rmse" if task in ("triangle", "sinusoid") else "count_ce"
        for width, color in _WIDTH_COLORS.items():
            _plot_band(ax, _match(runs, task=task, width=width), "full", metric, color, str(width))
        _style(ax, name, "Examples processed (thousands)", "RMSE" if metric == "rmse" else "Count CE (nats)")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    spare = axes.flat[-1]
    spare.axis("off")
    spare.legend(handles, labels, title="Hidden width", loc="center", ncol=2, frameon=False)
    spare.text(.5, .21, "Three circuit seeds\nMean and observed range", ha="center", va="center",
               color="#536573", fontsize=9, transform=spare.transAxes)
    figure.savefig(directory / "step126-width-learning.png", dpi=155, facecolor="white")
    plt.close(figure)


def _cost_panel(plt, directory, runs):
    figure, axes = plt.subplots(3, 3, figsize=(12.6, 9.0), layout="constrained")
    figure.suptitle("Step 12.6 · Learning per update, committed edit, and CPU second", fontsize=16, weight="bold")
    for i, task in enumerate(("teacher", "parity", "triangle")):
        metric = "rmse" if task == "triangle" else "count_ce"
        for j, (measurement, xlabel) in enumerate((("updates", "Global updates"), ("committed", "Committed edits"),
                                                    ("training_cpu_seconds", "Training CPU seconds"))):
            ax = axes[i, j]
            for width, color in _WIDTH_COLORS.items():
                run, = _match(runs, task=task, width=width, seed=42)
                ax.plot(_axis(run, measurement), _curve(run, "full", metric), color=color,
                        label=str(width), lw=1.6)
            _style(ax, _TITLES[task] if j == 0 else "", xlabel if i == 2 else None,
                   ("RMSE" if metric == "rmse" else "Count CE (nats)") if j == 0 else None)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    figure.legend(handles, labels, title="Hidden width · circuit seed 42", loc="outside lower center", ncol=5,
                  frameon=False)
    figure.savefig(directory / "step126-cost-dynamics.png", dpi=155, facecolor="white")
    plt.close(figure)


def _observation_panel(plt, PercentFormatter, directory, primary, controls):
    figure, axes = plt.subplots(3, 2, figsize=(11.6, 8.8), layout="constrained")
    figure.suptitle("Step 12.6 · Full, shuffled, and incomplete observation", fontsize=16, weight="bold")
    legend = (("full", "full", "Exhaustive 64", "#3c718e", "-"),
              ("stochastic", "full", "Shuffled 16", "#0b8b68", "-"),
              ("incomplete", "observed", "Incomplete, observed", "#b16634", "-"),
              ("incomplete", "unobserved", "Incomplete, withheld", "#a34067", "--"))
    for i, task in enumerate(("teacher", "parity", "triangle")):
        for j, metric in enumerate(("rmse" if task == "triangle" else "accuracy", "count_ce")):
            ax = axes[i, j]
            for regime, part, label, color, style in legend:
                source = primary if regime == "full" else controls
                selected = _match(source, task=task, width=32, threshold=2, regime=regime)
                _plot_band(ax, selected, part, metric, color, label, style=style)
            if metric == "accuracy":
                ax.yaxis.set_major_formatter(PercentFormatter(1))
            label = {"accuracy": "Accuracy", "rmse": "RMSE", "count_ce": "Count CE (nats)"}[metric]
            _style(ax, _TITLES[task] if j == 0 else "", "Examples processed (thousands)" if i == 2 else None, label)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside lower center", ncol=4, frameon=False, fontsize=9)
    figure.savefig(directory / "step126-observation-dynamics.png", dpi=155, facecolor="white")
    plt.close(figure)


def _continuations(plt, directory, runs):
    figure, axes = plt.subplots(2, 2, figsize=(11.6, 6.6), layout="constrained")
    figure.suptitle("Step 12.6 · Targeted extensions beyond 100 exposures", fontsize=16, weight="bold")
    for ax, (task, width, seed) in zip(axes.flat, (("interval", 32, 42), ("teacher", 16, 42),
                                                 ("teacher", 128, 42), ("triangle", 64, 43)), strict=True):
        selected = _match(runs, task=task, width=width, seed=seed)
        for run in selected:
            support = run["configuration"]["threshold"]
            _plot_band(ax, [run], "full", "count_ce", "#347491" if support == 2 else "#b45b36", f"H={support}")
        ax.axvline(6.4, color="#7d8c99", lw=.75, ls=":")
        if len(selected) > 1:
            ax.legend(loc="upper right", frameon=False)
        _style(ax, f"{_TITLES[task]} · width {width} · seed {seed}", "Examples processed (thousands)", "Count CE (nats)")
    figure.savefig(directory / "step126-continuation-dynamics.png", dpi=155, facecolor="white")
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("experiments/results"))
    parser.add_argument("--figures", type=Path, default=Path("docs/reports/figures"))
    args = parser.parse_args()
    args.figures.mkdir(parents=True, exist_ok=True)

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    primary = _load(args.results, "width")
    _width_panel(plt, args.figures, primary)
    _cost_panel(plt, args.figures, primary)
    _observation_panel(plt, PercentFormatter, args.figures, primary, _load(args.results, "controls"))
    _continuations(plt, args.figures, _load(args.results, "continued"))


if __name__ == "__main__":
    main()
