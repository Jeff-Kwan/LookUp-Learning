"""Render exercised capacity, neutral frontiers, and resumed refinement."""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np


def _read(path):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        return json.load(stream)


def render(capacity, refactor, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(2, 2, figsize=(12.3, 7.8), layout="constrained")
    figure.suptitle("Step 12.7 · Exercised capacity and neutral refactoring", fontsize=16, weight="bold")
    occupancy, correction, frontier, continuation = axes.flat

    selection = [("teacher", 128, 42, 2), ("triangle", 64, 43, 2), ("triangle", 64, 43, 4)]
    labels = ("Teacher · width 128", "Triangle · width 64, H2", "Triangle · width 64, H4")
    radii = ("Visited", "Within 1 edit", "Within 2 edits", "Nominal")
    width = .23
    positions = np.arange(len(radii))
    for index, ((task, hidden, seed, threshold), label) in enumerate(zip(selection, labels, strict=True)):
        data = next(row["aggregate"] for row in capacity["records"] if row["task"] == task
                    and row["width"] == hidden and row["seed"] == seed and row["threshold"] == threshold
                    and row["archived_exposure"] == 300)
        color = ("#256787", "#ac605f", "#258c73")[index]
        occupancy.bar(positions + (index - 1) * width,
                      [data[f"mean_reached_at_{r}"] for r in range(3)] + [data["mean_nominal_addresses"]],
                      width, color=color, label=label)
        correction.bar(np.arange(2) + (index - 1) * width,
                       [data[f"mean_distinct_beneficial_corrections_at_{r}"] for r in (1, 2)], width, color=color)
    occupancy.set_xticks(positions, radii)
    occupancy.set_ylabel("Mean addresses per receiver")
    occupancy.set_title("Address capacity after 300 passes", loc="left", fontsize=12, weight="bold")
    occupancy.legend(frameon=False, fontsize=8)
    correction.set_xticks(np.arange(2), radii[1:3])
    correction.set_ylabel("Mean distinct beneficial mixer corrections")
    correction.set_title("Useful corrections at the same states", loc="left", fontsize=12, weight="bold")

    colors = {"original": "#256787", "matched-neutral": "#9b7168", "frontier-neutral": "#258c73"}
    names = {"original": "Original", "matched-neutral": "Matched neutral", "frontier-neutral": "Frontier neutral"}
    styles = {"original": "-", "matched-neutral": "--", "frontier-neutral": "-"}
    for row in refactor["individual_state_diagnostics"]:
        arm = row["arm"]
        points = [p for p in row["elementary_frontier"]["points"] if p["displacement"] <= .006]
        frontier.step([p["displacement"] for p in points] + [.006], [p["gain"] for p in points] + [points[-1]["gain"]],
                      where="post", color=colors[arm], linestyle=styles[arm], lw=2, label=names[arm])
    frontier.axvline(.003, lw=.8, color="#a3a9ac", ls=":")
    frontier.set_title("Singleton frontier at identical current behavior", loc="left", fontsize=12, weight="bold")
    frontier.set_xlabel("Mean probability displacement (TV)")
    frontier.set_ylabel("Best one-edit gain (nats)")
    frontier.ticklabel_format(axis="y", style="sci", scilimits=(-3, -3))
    frontier.legend(frameon=False, fontsize=8)

    for run in refactor["continuations"]:
        arm = run["configuration"]["arm"]
        history = run["history"]
        continuation.plot([0] + [r["pass"] for r in history],
                          [run["initial"]["count_ce"]] + [r["full_domain"]["count_ce"] for r in history],
                          color=colors[arm], linestyle=styles[arm], lw=1.8, label=names[arm])
    continuation.set_xscale("symlog", linthresh=3)
    continuation.set_xticks((0, 1, 3, 10, 30, 100, 300),
                            labels=("0", "1", "3", "10", "30", "100", "300"))
    continuation.set_title("Ordinary H2 learning after fresh-history forks", loc="left", fontsize=12, weight="bold")
    continuation.set_xlabel("New exhaustive passes")
    continuation.set_ylabel("Count CE (nats)")
    continuation.legend(frameon=False, fontsize=8)

    for axis in axes.flat:
        axis.grid(axis="y", alpha=.24)
        axis.spines[["top", "right"]].set_visible(False)
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=150, facecolor="white")
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capacity", default=Path("experiments/results/step127-capacity.json.gz"), type=Path)
    parser.add_argument("--refactor", default=Path("experiments/results/step127-refactor.json.gz"), type=Path)
    parser.add_argument("--output", default=Path("docs/reports/figures/step127-refactor.png"), type=Path)
    args = parser.parse_args()
    render(_read(args.capacity), _read(args.refactor), args.output)


if __name__ == "__main__":
    main()
