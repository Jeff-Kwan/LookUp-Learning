"""Plot repair-region gains against preservation-region displacement."""

import argparse
import gzip
import json
from pathlib import Path


_LABELS = {
    "teacher-mixer": "Planted mixer defect",
    "teacher-receiving": "Planted receiving defect",
    "teacher-head": "Planted output defect",
    "changed-specification": "Changed target region",
    "learned-cleared": "Learned program · cleared history",
    "learned-retained": "Learned program · retained history",
}


def render(archive, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    series = {row["configuration"]["case"]: row for row in archive["runs"]}
    figure, axes = plt.subplots(2, 3, figsize=(12.8, 7.2), layout="constrained")
    figure.suptitle("Step 12.6 · Repair and changes to preserved behavior", fontsize=16, weight="bold")
    for axis, (label, run) in zip(axes.flat, series.items(), strict=True):
        landscape = run["frozen_neighborhood"] or series["learned-cleared"]["frozen_neighborhood"]
        candidates = landscape["subcube"]["repair_frontier"]["points"]
        axis.step([p["displacement"] for p in candidates], [p["gain"] for p in candidates], where="post",
                  color="#688b9a", alpha=.85, ls="--", lw=1.5, zorder=1)
        history = [run["trajectory"][0], *(row for row in run["trajectory"][1:] if row["committed"])]
        axis.plot([p["preservation_tv"] for p in history], [p["repair_gain"] for p in history],
                  color="#299478", lw=1.4, marker=".", ms=3, zorder=2)
        for key, marker, colour, size in (("known_repair", "*", "#934f80", 110), ("final", "s", "#146552", 32)):
            point = run[key] if key == "known_repair" else run["trajectory"][-1]
            axis.scatter(point["preservation_tv"], point["repair_gain"], marker=marker, s=size,
                         color=colour, linewidth=.5, edgecolor="white", zorder=3)
        axis.set_title(_LABELS[label], fontsize=11, loc="left", weight="bold")
        axis.axhline(0, lw=.65, color="#93a6aa", zorder=0)
        axis.grid(axis="y", alpha=.20)
        axis.set_xlabel("Mean probability TV on the preservation region")
        axis.set_ylabel("Mean CE gain on the repair region")
        axis.spines[["top", "right"]].set_visible(False)
    axes[1, 2].sharex(axes[1, 1])
    axes[1, 2].sharey(axes[1, 1])
    figure.legend(handles=[
        Line2D([0], [0], color="#688b9a", ls="--", label="Exact selected subcube frontier"),
        Line2D([0], [0], color="#299478", marker=".", label="Ordinary learner"),
        Line2D([0], [0], color="#934f80", marker="*", ls="", label="Constructive edit"),
        Line2D([0], [0], color="#146552", marker="s", ls="", label="Final executable"),
    ], ncol=4, frameon=False, loc="outside lower center", fontsize=9)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=150, facecolor="white")
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=Path("experiments/results/step126-repair.json.gz"))
    parser.add_argument("--output", type=Path, default=Path("docs/reports/figures/step126-repair.png"))
    args = parser.parse_args()
    with gzip.open(args.archive, "rt", encoding="utf-8") as source:
        render(json.load(source), args.output)


if __name__ == "__main__":
    main()
