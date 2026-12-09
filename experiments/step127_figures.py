"""Plot Step 12.7 learning, transfer, and repair trajectories."""

import argparse
import gzip
import json
from pathlib import Path


_CORE = {
    "simultaneous": ("Simultaneous", "#606c7e"),
    "serial": ("Serial supported", "#b75f32"),
    "module": ("Module composition", "#107f72"),
    "oracle": ("Elementary oracle", "#70529a"),
}
_HISTORY = {
    "parameter": ("Per-entry history", "#606c7e"),
    "module_reset": ("Receiver-wide parameter reset", "#c08727"),
    "behavior": ("Behavioral history", "#107f72"),
}


def _read(results, name):
    with gzip.open(results / f"step127-{name}.json.gz", "rt", encoding="utf-8") as stream:
        return json.load(stream)["runs"]


def _rows(run):
    baseline = {key: 0 for key in ("examples", "updates", "committed", "objective_evaluations", "training_cpu_seconds")}
    return [{**baseline, **run["initial"]}, *run["history"]]


def _finish(figure, window):
    figure.savefig(window, dpi=150, facecolor="white")


def _style(axis):
    axis.grid(axis="y", alpha=.21)
    axis.spines[["top", "right"]].set_visible(False)


def learning(plt, results, directory):
    from matplotlib.ticker import EngFormatter, FixedLocator

    access = _read(results, "access")
    modules = _read(results, "modules")
    long = _read(results, "module-continuation")
    groups = (
        ("Triangle from the recurrent pass-100 state", [r for r in access + modules
                                                       if r["configuration"]["label"] == "triangle-e100"]),
        ("Overlapping teacher from initialization", [r for r in long if r["configuration"]["label"] == "teacher-init"]),
    )
    axes_names = (("examples", "Examples after start"), ("committed", "Committed edits"),
                  ("objective_evaluations", "Explicit candidate objective evaluations"),
                  ("training_cpu_seconds", "Training CPU (s)"))
    figure, axes = plt.subplots(2, 4, figsize=(15.5, 6.8), layout="constrained")
    figure.suptitle("Step 12.7 · Refinement by exposure, edits, and computation", fontsize=16, weight="bold")
    for index, (title, runs) in enumerate(groups):
        for j, (axis_name, label) in enumerate(axes_names):
            axis = axes[index, j]
            for run in runs:
                mode = run["configuration"]["mode"]
                name, color = _CORE[mode]
                rows = _rows(run)
                axis.plot([r[axis_name] for r in rows], [r["full"]["count_ce"] for r in rows],
                          color=color, lw=1.6, label=name,
                          marker="." if axis_name == "objective_evaluations" and mode == "simultaneous" else None,
                          ms=2.0)
            if j == 0:
                axis.set_title(title, loc="left", fontsize=10.5, weight="bold")
                axis.set_ylabel("Full-domain count CE (nats)")
            if axis_name != "training_cpu_seconds":
                axis.xaxis.set_major_formatter(EngFormatter(sep=""))
            if axis_name in ("objective_evaluations", "committed"):
                axis.set_xscale("symlog", linthresh=5)
                upper = max(_rows(run)[-1][axis_name] for run in runs)
                axis.xaxis.set_major_locator(FixedLocator([mark for mark in (0, 10, 100, 1000, 10000, 100000)
                                                          if mark <= upper]))
                axis.xaxis.set_major_formatter(EngFormatter(sep=""))
                axis.set_xlim(left=0)
            axis.set_xlabel(label, fontsize=9)
            _style(axis)
    handles, names = axes[0, 0].get_legend_handles_labels()
    figure.legend(handles, names, loc="outside lower center", ncol=4, frameon=False)
    _finish(figure, directory / "step127-learning.png")
    plt.close(figure)


def observation(plt, results, directory):
    from matplotlib.ticker import PercentFormatter

    runs = _read(results, "observation")
    groups = (
        ("Teacher · shuffled", lambda c: c["task"] == "teacher" and c["regime"] == "stochastic", "accuracy"),
        ("Teacher · withheld patterns", lambda c: c["task"] == "teacher" and c["regime"] == "incomplete", "accuracy"),
        ("Warm triangle · shuffled", lambda c: c["task"] == "triangle", "rmse"),
    )
    figure, axes = plt.subplots(1, 3, figsize=(12, 4.0), layout="constrained")
    figure.suptitle("Step 12.7 · Performance under limited observations", fontsize=16, weight="bold")
    for axis, (title, choose, metric) in zip(axes, groups, strict=True):
        for run in runs:
            if not choose(run["configuration"]):
                continue
            label, color = _CORE[run["configuration"]["mode"]]
            records = _rows(run)
            for split, style in (("full", "-"), ("observed", ":"), ("unobserved", "--")):
                if split not in records[0]:
                    continue
                axis.plot([row["examples"] for row in records], [row[split][metric] for row in records],
                          color=color, ls=style, lw=1.5, label=f"{label}, {split}")
        axis.set_title(title, loc="left", fontsize=11, weight="bold")
        axis.set_xlabel("Examples processed")
        axis.set_ylabel(metric.upper() if metric == "rmse" else "Accuracy")
        if metric == "accuracy":
            axis.yaxis.set_major_formatter(PercentFormatter(1))
        _style(axis)
        axis.legend(frameon=False, fontsize=7.1)
    _finish(figure, directory / "step127-observation.png")
    plt.close(figure)


def memory(plt, results, directory):
    runs = _read(results, "memory")
    figure, axes = plt.subplots(1, 2, figsize=(9.5, 4.2), layout="constrained")
    figure.suptitle("Step 12.7 · Memory representation and reset scope", fontsize=16, weight="bold")
    for axis, label, title in zip(axes, ("triangle-e100", "teacher-e100"),
                                 ("Triangle from pass 100", "Overlapping teacher from pass 100"), strict=True):
        for run in runs:
            condition = run["configuration"]
            if condition["label"] != label:
                continue
            name, color = _HISTORY[condition["history"]]
            records = _rows(run)
            axis.plot([x["examples"] for x in records], [x["full"]["count_ce"] for x in records],
                      color=color, lw=2 if condition["history"] == "module_reset" else 1.3,
                      ls="--" if condition["history"] == "behavior" else "-", label=name)
        axis.set_title(title, loc="left", fontsize=11, weight="bold")
        axis.set_xlabel("Examples after the fresh-history fork")
        axis.set_ylabel("Full-domain count CE (nats)")
        axis.legend(frameon=False, fontsize=8)
        _style(axis)
    _finish(figure, directory / "step127-memory.png")
    plt.close(figure)


def repairs(plt, results, directory):
    from matplotlib.lines import Line2D

    runs = _read(results, "repair")
    figure, axes = plt.subplots(1, 3, figsize=(12.4, 4.6), layout="constrained")
    figure.suptitle("Step 12.7 · Repair-region gains and preservation displacement", fontsize=16, weight="bold")
    labels = (("teacher-receiving", "Planted receiving defect"),
              ("changed-specification", "Changed specification"),
              ("learned-cleared", "Planted defect in a learned program"))
    for axis, (label, title) in zip(axes, labels, strict=True):
        visible = [run for run in runs if run["configuration"]["label"] == label]
        knowledge = visible[0]["repair"]
        frontier = knowledge["frontier"]["points"]
        axis.step([value["displacement"] for value in frontier], [value["gain"] for value in frontier],
                  where="post", color="#78909e", lw=1.3, ls=":")
        for run in visible:
            rows = _rows(run)
            settings = run["configuration"]
            colour = _CORE[settings["mode"]][1]
            linestyle = "--" if settings["history"] == "behavior" else "-"
            if settings["history"] == "module_reset":
                continue  # Its exact coincident behavioral trace is shown once.
            axis.plot([r["repair"]["preservation_tv"] for r in rows],
                      [r["repair"]["repair_gain"] for r in rows], color=colour, ls=linestyle, lw=1.5)
            last = rows[-1]["repair"]
            axis.scatter(last["preservation_tv"], last["repair_gain"], color=colour, s=28)
        known = knowledge["known_repair"]
        axis.scatter(known["preservation_tv"], known["repair_gain"], color="#a23f71", marker="*", s=110,
                     edgecolor="white", linewidth=.6, zorder=4)
        axis.set_title(title, loc="left", fontsize=10.6, weight="bold")
        axis.set_xlabel("Mean probability TV on preserved patterns")
        axis.set_ylabel("Mean CE gain on repair patterns")
        _style(axis)
    handles = [Line2D([0], [0], color=color, label=label) for label, color in _CORE.values() if label != "Elementary oracle"]
    handles.extend((Line2D([0], [0], color=_CORE["module"][1], ls="--", label="Module + behavioral history"),
                    Line2D([0], [0], color="#78909e", ls=":", label="Examined exact frontier"),
                    Line2D([0], [0], color="#a23f71", ls="", marker="*", label="Constructive edit")))
    figure.legend(handles=handles, loc="outside lower center", ncol=3, frameon=False, fontsize=8)
    _finish(figure, directory / "step127-repair.png")
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("experiments/results"))
    parser.add_argument("--figures", type=Path, default=Path("docs/reports/figures"))
    args = parser.parse_args()

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    args.figures.mkdir(parents=True, exist_ok=True)
    for panel in (learning, observation, memory, repairs):
        panel(plt, args.results, args.figures)


if __name__ == "__main__":
    main()
