"""Plot Step 12.5 collapse chronology and paired full-partition learning curves."""

import argparse
from pathlib import Path

from .io import read_gzip_report, write_report
from .step122_curves import curves, render


def _chronology(archive, output):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import EngFormatter, PercentFormatter

    rows = archive["snapshots"]
    figure, axes = plt.subplots(3, 2, figsize=(12, 8), sharex="col", layout="constrained")
    figure.suptitle("Step 12.5 · Reversible coupling collapse", fontsize=16, weight="bold")
    for column, (title, selected) in enumerate((("Full replay", rows),
                                                ("Epoch five", [r for r in rows if r["updates"] >= 432]))):
        axes[0, column].set_title(title, loc="left")
        for index, (metric, label) in enumerate((("accuracy", "Accuracy"), ("count_ce", "Count CE (nats)"),
                                                  ("margin", "Mean true-class margin"))):
            axis = axes[index, column]
            for partition, color, style in (("training", "#115c72", "-"), ("validation", "#bb572c", "--")):
                values = [row[partition][metric] for row in selected]
                if metric == "margin":
                    values = [value["mean"] for value in values]
                axis.plot([row["examples"] for row in selected], values, color=color, ls=style,
                          lw=1.6, marker="o", ms=3, label=partition.capitalize())
            for row in selected:
                if row["label"].startswith("epoch"):
                    axis.axvline(row["examples"], color="#a6b3bc", lw=.65, zorder=0)
            axis.xaxis.set_major_formatter(EngFormatter(sep=""))
            if metric == "accuracy":
                axis.yaxis.set_major_formatter(PercentFormatter(1))
            axis.set_ylabel(label)
            axis.spines[["top", "right"]].set_visible(False)
            axis.grid(axis="y", alpha=.22)
        axes[-1, column].set_xlabel("Training examples processed")
    axes[0, 0].legend(frameon=False)
    figure.savefig(output, dpi=155, facecolor="white")
    plt.close(figure)


def _paired(runs, output):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator, PercentFormatter

    figure, axes = plt.subplots(2, 2, figsize=(12, 7.8), sharex="col", layout="constrained")
    figure.suptitle("Step 12.5 · Full-training and validation trajectories", fontsize=16, weight="bold")
    names = {
        "coupling4": "Original H2 B512", "coupling-h4-b512": "H4 B512", "coupling-h8-b512": "H8 B512",
        "coupling-h2-b128": "H2 B128", "coupling-h4-b128": "H4 B128", "warm-frozen": "Frozen",
        "warm-h4": "Warm H4", "warm-acceptance": "Acceptance", "warm-alternating": "Alternating",
        "warm-synchronous-half": "Matched opportunities", "warm-substeps": "Two substeps",
        "cold-acceptance": "Cold acceptance",
    }
    def name(run):
        return run["configuration"]["name"].rsplit("-", 1)[0]

    selections = (("From initialization", [r for r in runs if not name(r).startswith("warm-")]),
                  ("From the epoch-four fork", [r for r in runs if name(r).startswith("warm-") or name(r) == "coupling4"]))
    for column, (title, selected) in enumerate(selections):
        axes[0, column].set_title(title, loc="left")
        for row_index, (metric, label) in enumerate((("accuracy", "Accuracy"), ("count_ce", "Count CE (nats)"))):
            axis = axes[row_index, column]
            for index, run in enumerate(selected):
                epochs = run["epochs"]
                if column == 1:
                    epochs = [point for point in epochs if point["epoch"] >= 4]
                colour = plt.get_cmap("tab10")(index)
                for partition, style in (("training", "-"), ("validation", "--")):
                    axis.plot([point["epoch"] for point in epochs], [point[partition][metric] for point in epochs],
                              color=colour, ls=style, lw=1.5, label=names[name(run)] if partition == "training" else None)
            if metric == "accuracy":
                axis.yaxis.set_major_formatter(PercentFormatter(1))
                axis.legend(frameon=False, fontsize=8, ncol=2)
            axis.xaxis.set_major_locator(MaxNLocator(integer=True))
            axis.set_ylabel(label)
            axis.spines[["top", "right"]].set_visible(False)
            axis.grid(axis="y", alpha=.22)
        axes[-1, column].set_xlabel("Epoch")
    figure.legend(handles=[Line2D([0], [0], color="#465666", label="Full training"),
                           Line2D([0], [0], color="#465666", ls="--", label="Validation")],
                  frameon=False, loc="outside lower center", ncols=2)
    figure.savefig(output, dpi=155, facecolor="white")
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("experiments/results"))
    parser.add_argument("--figures", type=Path, default=Path("docs/reports/figures"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    args.figures.mkdir(parents=True, exist_ok=True)
    reference = ("step125-collapse", "coupling4")
    original = ("step124-continuation", "coupling4")
    groups = {
        "global-controls": [reference, ("step125-global-controls", ""),
                            ("step125-xor-control", ""), ("step124-reversible", "xor4")],
        "confirmation": [("step124-confirmation-composition", "coupling4"), ("step124-reversible", "coupling4"),
                         ("step125-confirmation-support", ""), ("step125-global-controls", "coupling-h4-b512"),
                         ("step125-confirmation-acceptance", "")],
        "support-continuation": [("step124-confirmation-composition", "coupling4"), original,
                                 ("step125-cold-continuation", "coupling-h4-b512"),
                                 ("step125-confirmation-continuation", "")],
        "warm-controls": [reference, ("step125-warm-controls", "")],
        "continuation": [original, ("step125-warm-continuation", ""), ("step125-cold-continuation", ""),
                         ("step125-batch-continuation", "")],
    }
    panels = []
    longest = {}
    for title, sources in groups.items():
        trace = curves([(args.results / f"{file}.json.gz", name) for file, name in sources])
        path = args.figures / f"step125-{title}.png"
        render(title, trace, path, step="12.5")
        panels.append({"name": title, "figure": str(path), "runs": trace})
        for run in trace:
            case = run["configuration"]["name"]
            if run["configuration"]["seed"] == 42 and "xor" not in case:
                prior = longest.get(case)
                if prior is None or len(prior["epochs"]) < len(run["epochs"]):
                    longest[case] = run
    _chronology(read_gzip_report(args.results / "step125-chronology.json.gz"), args.figures / "step125-chronology.png")
    _paired(list(longest.values()), args.figures / "step125-training-validation.png")
    write_report(args.output or args.results / "step125-curves.json.gz", {"panels": panels})


if __name__ == "__main__":
    main()
