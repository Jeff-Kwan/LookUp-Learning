"""Plot Step 12.2 trajectories on comparable data, update, and CPU axes."""

import argparse
import gzip
import json
from pathlib import Path

from .io import write_report


def _read(path):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        return json.load(stream)


def curves(sources):
    output = []
    for path, selected in sources:
        report = _read(path)
        for run in report["runs"]:
            name = run["configuration"]["name"].rsplit("-", 1)[0]
            if selected and name != selected:
                continue
            rows = run["history"]
            points = [point for row in rows for point in row["checkpoints"]]
            reference = dict(run["configuration"])
            output.append({
                "source": str(path), "configuration": reference, "points": points,
                "epochs": [{"epoch": row["epoch"], "training": row["training"],
                            "validation": row["validation"], "representation": row["representation"]}
                           for row in rows],
            })
    return output


def render(panel, runs, output):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import EngFormatter, PercentFormatter

    figure, axes = plt.subplots(3, 3, figsize=(13.1, 9.7), sharex="col")
    figure.subplots_adjust(left=.085, right=.975, top=.83, bottom=.10, wspace=.31, hspace=.48)
    figure.suptitle(f"Step 12.2   {panel.replace('-', ' ').title()}", y=.971, fontsize=17, weight="bold")
    figure.text(.5, .926, "LCL on binarized MNIST · within-epoch validation", ha="center", color="#465666")

    axes_meta = (("examples", "Training examples processed"), ("updates", "Optimizer updates"),
                 ("training_cpu_seconds", "Training CPU seconds"))
    measurements = (("accuracy", "Validation accuracy"), ("count_ce", "Count-normalized CE"),
                    ("raw_ce", "Raw-softmax CE"))
    palette = plt.get_cmap("tab10")
    cases = {name: i for i, name in enumerate(dict.fromkeys(
        row["configuration"]["name"].rsplit("-", 1)[0] for row in runs
    ))}
    styles = {42: "-", 43: "--", 44: "-."}

    for i, (metric, title) in enumerate(measurements):
        for j, (x, label) in enumerate(axes_meta):
            ax = axes[i, j]
            for run in runs:
                condition = run["configuration"]
                name = condition["name"].rsplit("-", 1)[0]
                points = run["points"]
                ax.plot([q[x] for q in points], [q["validation"][metric] for q in points],
                        ls=styles.get(condition["seed"], ":"), color=palette(cases[name] % 10),
                        lw=1.5, marker="o", ms=1.7, label=f"{name} · {condition['seed']}")
            if j == 0:
                ax.set_ylabel(title, fontsize=10)
            if i == 2:
                ax.set_xlabel(label, fontsize=10)
            if metric == "accuracy":
                ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
                ax.set_ylim(0, 1)
            if metric == "raw_ce" and any(q["validation"][metric] > 20 for r in runs for q in r["points"]):
                ax.set_yscale("symlog", linthresh=1)
            if x in ("examples", "updates"):
                ax.xaxis.set_major_formatter(EngFormatter(sep=""))
            ax.spines[["top", "right"]].set_visible(False)
            ax.grid(axis="y", color="#d9e0e5", lw=.65)
            ax.set_axisbelow(True)
            ax.tick_params(labelsize=8.5)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    legend = dict(zip(labels, handles, strict=True))
    figure.legend(legend.values(), legend.keys(), loc="upper center", bbox_to_anchor=(.5, .91),
                  ncols=min(4, len(legend)), frameon=False, fontsize=8.5)
    figure.text(.085, .028, "CE is mean nats per validation example. Raw CE uses a symmetric-log scale when needed.",
                fontsize=8, color="#465666")
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=145, facecolor="white")
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("experiments/results"))
    parser.add_argument("--figures", type=Path, default=Path("docs/reports/figures"))
    parser.add_argument("--panel", action="append", metavar="NAME:ARCHIVE,ARCHIVE", required=True,
                        help="omit 'step122-' and '.json.gz' from archives, optionally append '/CONDITION'")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    panels = []
    for entry in args.panel:
        name, sources = entry.split(":", 1)
        groups = [value.partition("/") for value in sources.split(",")]
        series = curves([(args.results / f"step122-{archive}.json.gz", selected)
                         for archive, _, selected in groups])
        if not series:
            parser.error(f"panel {name} has no matching runs")
        path = args.figures / f"step122-{name}.png"
        render(name, series, path)
        panels.append({"name": name, "figure": str(path), "runs": series})
    write_report(args.output, {"format": "lcl-step122-curves-v1", "panels": panels})


if __name__ == "__main__":
    main()
