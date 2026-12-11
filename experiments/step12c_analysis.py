"""Verify, package, and plot the Step 12.c MNIST study."""

import argparse
from collections import Counter
from hashlib import sha256
import os
from pathlib import Path
from shutil import copyfile
from statistics import median

if __name__ == "__main__":
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
        os.environ.setdefault(name, "1")

import numpy as np

from lcl.constructive import ShallowProgram
from lcl.constructive_scale import metrics

from .io import read_gzip_report, write_report
from .step126_geometry import packed_scores
from .step12b_learning import Data, RESULTS, cache_scores
from .step12c_learning import ARCHIVE


def pack_condition(source, archive, data):
    """Audit final packed votes and both populations before packaging."""
    latest = source / "latest.json.gz"
    report = read_gzip_report(latest)
    target = archive / source.name
    target.mkdir(parents=True, exist_ok=True)
    final = ShallowProgram.from_payload(report["active"])
    scores = cache_scores(final, data.train)
    probe = data.probe[:64]
    if final.width:
        reference = packed_scores(final.to_model(), data.train[probe].astype(np.uint8))[1]
        np.testing.assert_array_equal(scores[probe], reference)
    history = report["history"]
    last = history[-1]
    for observed, wanted in (
        (metrics(scores, data.targets, "count"), last["training"]),
        (metrics(cache_scores(final, data.validation), data.val_targets, "count"), last["validation"]),
    ):
        for key in ("accuracy", "ce", "margin", "mean_score_mass"):
            np.testing.assert_allclose(observed[key], wanted[key], atol=2e-14, rtol=0)

    journal = [read_gzip_report(source / f"events-{row['epoch']:03}.json.gz") for row in history]
    totals = Counter()
    samples, assessments, deletion_rank = [], [], []
    for epoch, events in enumerate(journal, 1):
        for event in events:
            if "deletion_rank" in event:
                deletion_rank.append((epoch, event["deletion_rank"]))
            if "assessment" in event:
                totals["assessment_batches"] += 1
            txn = event.get("transaction")
            if txn is None:
                continue
            totals["added" if txn["kind"] == "add" else "removed"] += txn["size"]
            totals[txn["kind"] + "_events"] += 1
            if "assessment" in event:
                state = event["assessment"]
                cutoff = 0 if report["configuration"]["case"]["policy"] == "pooled" else 1
                if state["support"] < cutoff or state["m"] <= 0:
                    raise AssertionError("a nonqualified correction was accepted")
                assessments.append((epoch, txn["kind"], state))
            if "full" in txn:
                samples.append((epoch, {key: v for key, v in txn.items() if key not in ("modules", "removed")}))
    for key in ("added", "removed"):
        if totals[key] != report["counts"].get(key, 0):
            raise AssertionError("transaction ledger and checkpoint differ")

    (target / "README.md").write_text(
        f"# {source.name}\n\n"
        "- Epoch snapshots contain resumable active and prospective state.\n"
        "- Width snapshots record measured width crossings above the starting width.\n"
        "- [Final checkpoint](final.json.gz) and [standalone program](active.json) describe the last state.\n"
        "- [Candidate and transaction ledger](events.json.gz) stores the chronological events by epoch.\n\n"
        "See the [archive index](../README.md) and [research report](../../../../docs/reports/step12-c-independent-discovery.md).\n",
        encoding="utf-8",
    )
    for p in sorted((*source.glob("epoch-*.json.gz"), *source.glob("width-*.json.gz"))):
        if p.name.startswith("width-") and int(p.name[6:10]) <= report["initial"]["width"]:
            continue
        copyfile(p, target / p.name)
    copyfile(latest, target / "final.json.gz")
    write_report(target / "active.json", report["active"])
    write_report(target / "events.json.gz", journal)
    return {"configuration": report["configuration"], "initial": report["initial"], "history": history,
            "counts": report["counts"], "clock": report["clock"], "transactions": dict(totals),
            "stop": report["stop"], "selected_samples": samples, "assessment_publications": assessments,
            "deletion_rankings": deletion_rank,
            "median_wait": median(r["batches"] for _, _, r in assessments) if assessments else None,
            "median_support": median(r["support"] for _, _, r in assessments) if assessments else None,
            "packed_lut_bits": final.width * (3 * final.n_inputs + 1 + 2 * final.classes),
            "executable_bytes": (target / "active.json").stat().st_size,
            "final_sha256": sha256((target / "final.json.gz").read_bytes()).hexdigest(),
            "score_sha256": sha256(scores.astype("<i4", copy=False).tobytes()).hexdigest()}


def render(runs, diagnostics, figures):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import NullLocator

    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False})
    figures.mkdir(parents=True, exist_ok=True)

    def plot(ax, name, metric, color, label):
        run = runs[name]
        rows = [{"epoch": 0, **run["initial"]}, *run["history"]]
        x = [r["epoch"] for r in rows]
        if metric == "width":
            ax.plot(x, [r["width"] for r in rows], color=color, label=label)
        else:
            ax.plot(x, [r["training"][metric] for r in rows], color=color, label=label)
            ax.plot(x, [r["validation"][metric] for r in rows], color=color, ls="--", lw=1.1)

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2), layout="constrained")
    cases = (("window4", "Window 4", "#297785"), ("window16", "Window 16", "#94611f"),
             ("window64", "Window 64", "#672759"), ("ready16", "Readiness 16", "#408056"),
             ("stream16", "First positive 16", "#7d7d94"))
    for key, label, color in cases:
        if key in runs:
            for ax, metric in zip(axes, ("ce", "accuracy", "width"), strict=True):
                plot(ax, key, metric, color, label)
    for ax, title, y in zip(axes, ("Population count loss", "MNIST accuracy", "Published capacity"),
                            ("Cross-entropy", "Accuracy", "Logical width"), strict=True):
        ax.set(xlabel="Epoch", ylabel=y, title=title)
    axes[0].legend(fontsize=8)
    fig.savefig(figures / "step12c-learning.png", dpi=170)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(13.4, 4.1), layout="constrained")
    for key, label, color in (("warm-window16", "Window", "#805172"),
                               ("warm-ready16", "Readiness", "#267c75"),
                               ("warm-pooled16", "Pooled-positive", "#687399"),
                               ("warm-ready-delete16", "Readiness + deletion", "#a05f2f")):
        if key in runs:
            plot(axes[0], key, "ce", color, label)
    if "warm-window16" in runs:
        axes[0].axhline(runs["warm-window16"]["initial"]["training"]["ce"], color="#999999", lw=.7)
    for key, label, color in (("overgrown-ready16", "Growth only", "#267c75"),
                               ("overgrown-delete", "Deletion only", "#687399"),
                               ("overgrown-ready-delete16", "Growth + deletion", "#a05f2f")):
        if key in runs:
            plot(axes[1], key, "ce", color, label)
            plot(axes[2], key, "width", color, label)
    axes[0].set(title="Mature count checkpoint", xlabel="Continuation epoch", ylabel="Count cross-entropy")
    axes[1].set(title="Overgrown count checkpoint", xlabel="Continuation epoch", ylabel="Count cross-entropy")
    axes[2].set(title="Overgrown executable width", xlabel="Continuation epoch", ylabel="Logical width")
    axes[0].legend(fontsize=8)
    axes[1].legend(fontsize=8)
    fig.savefig(figures / "step12c-deletion.png", dpi=170)
    plt.close(fig)

    if not diagnostics:
        return
    fig, axes = plt.subplots(1, 2, figsize=(10.7, 4), layout="constrained")
    for name, color in (("early-window16", "#205c73"), ("overgrown", "#7c4c71"),
                        ("warm-original", "#ab5f36"), ("archived-window", "#406d41")):
        if name not in diagnostics:
            continue
        rows = [r["window"] for r in diagnostics[name]["trials"] if r["window"]]
        if not rows:
            continue
        axes[0].scatter([r["rank_gain"] for r in rows], [r["probe_gain"] for r in rows], label=name, color=color)
        scales = rows[0]["mass"]["scales"]
        x = [s["scale"] for s in scales]
        y = [median(row["mass"]["scales"][i]["gain"] for row in rows) for i in range(len(scales))]
        axes[1].plot(x, y, ".-", color=color, label=name)
    for ax in axes:
        ax.axhline(0, color="#8e8e8e", lw=.65)
    axes[0].set(xlabel="Gain on selection cohort", ylabel="Gain on independent training cohort", title="Selection and transfer")
    axes[1].set(xlabel="Background mass multiplier", ylabel="Median gain on independent cohort",
                title="Same correction at different masses", xscale="log")
    axes[1].set_xticks((.25, .5, 1, 2, 4), ("0.25", "0.5", "1", "2", "4"))
    axes[1].xaxis.set_minor_locator(NullLocator())
    axes[0].legend(fontsize=7.5)
    fig.savefig(figures / "step12c-geometry.png", dpi=170)
    plt.close(fig)


def write_study(runs, source, archive, figures, data):
    paths = {}
    for kind in ("early", "late", "deletion", "analytical", "actual-removal", "breadth"):
        src = source / f"{kind}.json.gz"
        if src.exists():
            copyfile(src, archive / src.name)
            paths[kind] = src.name
    earlier = read_gzip_report(RESULTS / "step12b/count-rotating-window4/final.json.gz")
    matched = 0
    if "window4" in runs:
        for a, b in zip(runs["window4"]["history"], earlier["history"]):
            if a["training"] != b["training"] or a["validation"] != b["validation"] or a["width"] != b["resources"]["width"]:
                raise AssertionError("Step 12.b window4 reference changed")
            matched += 1
    write_report(archive / "analysis.json.gz", {"runs": runs, "diagnostics": paths, "dataset": data.metadata,
                 "verification": {"final_score_audits": len(runs), "step12b_matched_window4_epochs": matched}})
    early = read_gzip_report(archive / paths["early"]) if "early" in paths else {}
    render(runs, early, figures)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("artifacts/step12c"))
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    parser.add_argument("--figures", type=Path, default=Path("docs/reports/figures"))
    parser.add_argument("--data-dir", type=Path, default=Path("data/mnist"))
    args = parser.parse_args()
    data = Data(args.data_dir)
    runs = {p.parent.name: pack_condition(p.parent, args.archive, data)
            for p in sorted(args.source.glob("*/latest.json.gz"))}
    write_study(runs, args.source, args.archive, args.figures, data)


if __name__ == "__main__":
    main()
