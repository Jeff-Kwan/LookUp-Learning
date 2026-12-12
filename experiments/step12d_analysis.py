"""Audit and archive shallow constructive learning trajectories."""

import argparse
from collections import Counter
from dataclasses import replace
from hashlib import sha256
import os
from pathlib import Path
from shutil import copyfile

if __name__ == "__main__":
    for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
        os.environ.setdefault(variable, "1")

import numpy as np

from lcl.constructive import CompiledBank, ShallowProgram
from lcl.constructive_scale import contributions, metrics
from lcl.plasticity import transition_gains

from .io import read_gzip_report, write_report
from .step126_geometry import packed_scores
from .step12b_learning import Data, cache_scores
from .step12d_learning import DEFAULT_DESTINATION


def histogram_quantiles(counts):
    """Nearest observed ages at the 25th, 50th, and 75th percentiles."""
    c = Counter({int(k): v for k, v in counts.items()})
    if not c.total():
        return None
    ages = sorted(c)
    cumulative = np.cumsum([c[age] for age in ages])
    return [ages[np.searchsorted(cumulative, q * cumulative[-1], side="left")] for q in (.25, .5, .75)]


def aggregate(rows, bins):
    events, concurrent, null = Counter(), Counter(), Counter()
    gains = {name: Counter() for name in ("single", "multiple")}
    ages = {name: Counter() for name in ("activation", "restart", "retirement")}
    hist = {name: np.zeros(len(bins) - 1, dtype=np.int64)
            for name in ("activation", "activation_sampled", "retirement", "retirement_sampled")}
    on_abs, off_abs, off_weight = 0., 0., 0
    for row in rows:
        obs = row["activity"]
        events.update(obs["events"])
        concurrent.update({int(k): v for k, v in obs["concurrent"].items()})
        null.update(obs["zero_readiness"])
        for name in gains:
            gains[name].update(obs["gain"][name])
        for name in ages:
            ages[name].update(obs["age_histograms"][name])
        for name in hist:
            hist[name] += obs["readiness_histograms"][name]
        steps = sum(obs["concurrent"].values())
        on_abs += steps * obs["mean_absolute_on_gain"]
        if obs["mean_absolute_off_gain"] is not None:
            off_abs += steps * obs["mean_absolute_off_gain"]
            off_weight += steps
    return {"start_epoch": rows[0]["epoch"], "end_epoch": rows[-1]["epoch"],
            "events": events, "concurrent": concurrent, "gain": gains, "age_histograms": ages,
            "age_quartiles": {k: histogram_quantiles(v) for k, v in ages.items()},
            "readiness_histograms": {k: v.tolist() for k, v in hist.items()}, "zero_readiness": null,
            "mean_absolute_on_gain": on_abs / concurrent.total(),
            "mean_absolute_off_gain": off_abs / off_weight if off_weight else None}


def prospective_endpoint(state, data, train):
    """Describe the existing candidates without adapting or nominating any."""
    bank = CompiledBank(ShallowProgram.from_payload(state["prospective"]))
    references = np.asarray(state.get("references", ()), dtype=np.int64)
    linked = references >= 0
    reference_bank = None
    if linked.any():
        active = ShallowProgram.from_payload(state["active"])
        by_id = dict(zip(state["active_ids"], active.modules, strict=True))
        modules = tuple(by_id[identity] for identity in references[linked])
        reference_bank = CompiledBank(replace(active, modules=modules))
    gain = np.zeros(bank.program.width)
    abstain = np.zeros(bank.program.width, dtype=np.int64)
    mass = np.zeros_like(abstain)
    true = np.zeros_like(abstain)
    for i in range(0, len(train), 512):
        ix = slice(i, i + 512)
        inputs = data.train[ix].astype(np.uint8)
        votes = contributions(bank, inputs, True)
        delta = votes
        if reference_bank is not None:
            delta = votes.copy()
            delta[:, linked] -= contributions(reference_bank, inputs, True)
        gain += transition_gains(train[ix], delta, data.targets[ix]).sum(axis=0)
        abstain += (~votes.any(axis=2)).sum(axis=0)
        mass += votes.sum(axis=(0, 2))
        true += votes[np.arange(len(votes)), :, data.targets[ix]].sum(axis=0)
    if "readiness" in state:
        signal = np.asarray(state["readiness"])
    else:
        # Historical reports can still be audited without resuming the old learner.
        moments = np.asarray(state["moments"])
        spread = np.sqrt(moments[:, 1])
        signal = np.divide(moments[:, 0], spread, out=np.zeros(len(spread)), where=spread > 0)
    return {"full_training_gain_per_candidate": (gain / len(train)).tolist(),
            "activation_readiness": signal.tolist(),
            "abstention_per_candidate": (abstain / len(train)).tolist(),
            "mean_vote_mass_per_candidate": (mass / len(train)).tolist(),
            "true_vote_frequency_per_candidate": (true / len(train)).tolist(),
            "threshold_receivers": int((np.diff(bank.receiving.astype(np.int8), axis=1) >= 0).all(axis=1).sum())}


def pack(case, source, archive, data):
    folder = source / case
    payload = read_gzip_report(folder / "latest.json.gz")
    history = payload["history"]
    a = payload["state"]
    active = ShallowProgram.from_payload(a["active"])
    train, validation = (cache_scores(active, x) for x in (data.train, data.validation))
    for which, scores, labels in (("training", train, data.targets), ("validation", validation, data.val_targets)):
        if metrics(scores, labels, "count") != history[-1][which] or np.any(scores < 0):
            raise AssertionError(f"{case} {which} does not reproduce the archived endpoint")
    probe = data.probe[:64]
    if active.width:
        reference = packed_scores(active.to_model(), data.train[probe].astype(np.uint8))[1]
    else:
        reference = np.zeros_like(train[probe])
    np.testing.assert_array_equal(train[probe], reference)

    initial = payload["initial"]
    width, updates = initial["width"], initial["updates"]
    for row in history:
        activity = row["activity"]
        events = activity["events"]
        added = events.get("activation", 0)
        removed = events.get("retirement", 0)
        transitions = added + removed + events.get("refinement", 0)
        width += added - removed - events.get("swap", 0)
        updates += sum(activity["concurrent"].values())
        if (row["width"] != width or row["updates"] != updates
                or transitions != sum(int(n) * v for n, v in activity["concurrent"].items())):
            raise AssertionError(f"{case} presence ledger differs from epoch {row['epoch']}")
    all_rows = aggregate(history, payload["readiness_bins"])
    events = all_rows["events"]
    if (initial["width"] or initial["updates"]
            or active.width != events["activation"] - events["retirement"] - events["swap"]
            or a["updates"] != sum(all_rows["concurrent"].values())):
        raise AssertionError("presence and update totals did not reconcile with the cold start")
    if not a["config"]["retire"] and events["retirement"]:
        raise AssertionError("the acquisition condition withdrew established modules")

    target = archive / case
    target.mkdir(parents=True, exist_ok=True)
    for snapshot in sorted(folder.glob("epoch-*.json.gz")):
        copyfile(snapshot, target / snapshot.name)
    final = target / "final.json.gz"
    copyfile(folder / "latest.json.gz", final)
    write_report(target / "active.json", a["active"])
    (target / "README.md").write_text(f"# {case.capitalize()} checkpoint files\n\n"
        "- Epoch archives record the executable, prospective bank, readiness histories, RNG state, and trajectory.\n"
        "- [Final checkpoint](final.json.gz) records the executable and training state.\n"
        "- [Executable](active.json) records the active Boolean modules.\n\n"
        "See the [audit summary](../analysis.json.gz) for trajectory and diagnostic files.\n", encoding="utf-8")
    last = a["updates"]
    age = Counter(last - birth for birth in a["birth"])
    phases = [aggregate(history[i:j], payload["readiness_bins"])
              for i, j in ((0, 5), (5, 15), (15, 30), (30, 60), (60, len(history))) if i < len(history) and i < j]
    prospective = {len(history): prospective_endpoint(a, data, train)}
    for epoch in (5, 30):
        checkpoint = folder / f"epoch-{epoch:03d}.json.gz"
        if epoch < len(history) and checkpoint.is_file():
            historical = read_gzip_report(checkpoint)["state"]
            baseline = cache_scores(ShallowProgram.from_payload(historical["active"]), data.train)
            prospective[epoch] = prospective_endpoint(historical, data, baseline)
    return {"configuration": payload["configuration"], "initial": initial, "history": history,
            "cpu": payload["cpu"], "total": all_rows, "phases": phases,
            "readiness_bins": payload["readiness_bins"],
            "surviving_age_quartiles": histogram_quantiles(age), "surviving_age_histogram": age,
            "prospective_checkpoints": prospective,
            "final_program_bytes": (target / "active.json").stat().st_size,
            "final_sha256": sha256(final.read_bytes()).hexdigest(),
            "training_score_sha256": sha256(train.astype("<i4", copy=False).tobytes()).hexdigest(),
            "validation_score_sha256": sha256(validation.astype("<i4", copy=False).tobytes()).hexdigest(),
            "score_reference": {"rows": len(probe), "method": "packed circuit" if active.width else "empty sum"}}


def plot(runs, figures):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator, PercentFormatter

    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False})
    fig, axes = plt.subplots(2, 3, figsize=(13.2, 7.0), layout="constrained")
    loss, accuracy, width, compute, activity, mass = axes.ravel()
    colors = {"acquisition": "#325574", "turnover": "#b0502c"}
    palettes = {name: colors[name] for name in runs}
    activity_styles = {"positive readiness": "--", "activation": "-", "retirement": ":", "refinement": "-."}
    plotted = set()
    for name, run in runs.items():
        zero_bin = run["readiness_bins"].index(0.)
        color = palettes[name]
        history = [dict(run["initial"], epoch=0, cpu_seconds=0.), *run["history"]]
        updates = [h["updates"] for h in history]
        seconds = [h["cpu_seconds"] for h in history]
        for partition, style in (("training", "-"), ("validation", "--")):
            ce = [h[partition]["ce"] for h in history]
            loss.plot(updates, ce, style, color=color)
            compute.plot(seconds, ce, style, color=color)
            accuracy.plot(updates, [h[partition]["accuracy"] for h in history], style, color=color)
        width.plot(updates, [h["width"] for h in history], color=color)
        mass.plot(updates, [h["training"]["mean_score_mass"] for h in history], color=color)
        positive = [sum(h["activity"]["readiness_histograms"]["activation"][zero_bin:])
                    - h["activity"]["zero_readiness"].get("activation", 0) for h in history[1:]]
        for where, style in activity_styles.items():
            if where == "retirement" and name == "acquisition":
                continue
            counts = positive if where == "positive readiness" else [
                h["activity"]["events"].get(where, 0) for h in history[1:]]
            if where == "refinement" and not any(counts):
                continue
            plotted.add(where)
            sums = np.r_[0, np.cumsum(counts)]
            i = np.arange(len(counts))
            beginning = np.maximum(0, i-4)
            activity.plot(updates[1:], (sums[i+1]-sums[beginning])/(i+1-beginning), style, color=color)
    for ax, title, label in (
        (loss, "Count cross-entropy", "CE"), (accuracy, "Classification accuracy", "Accuracy"),
        (width, "Published width", "Modules"), (compute, "Loss against compute", "CE"),
        (activity, "Presence changes per epoch", "Five-epoch mean"), (mass, "Full-training vote mass", "Votes per example"),
    ):
        ax.set(title=title, ylabel=label, xlabel="CPU seconds" if ax is compute else "Minibatch updates")
    accuracy.yaxis.set_major_formatter(PercentFormatter(1))
    accuracy.set_ylim(bottom=0, top=max(accuracy.get_ylim()[1], .2))
    width.yaxis.set_major_locator(MaxNLocator(integer=True))
    for ax in (width, mass, activity):
        ax.set_ylim(bottom=0, top=max(ax.get_ylim()[1], 1))
    loss.legend(handles=[Line2D([0], [0], color=color, label=name.capitalize()) for name, color in palettes.items()]
                + [Line2D([0], [0], color="#666666", ls="-", label="Training"),
                   Line2D([0], [0], color="#666666", ls="--", label="Validation")], fontsize=8)
    activity.legend(handles=[Line2D([0], [0], color="#666666", ls=style, label=name.capitalize())
                             for name, style in activity_styles.items() if name in plotted], fontsize=8)
    figures.mkdir(parents=True, exist_ok=True)
    fig.savefig(figures / "step12d-plasticity.png", dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_DESTINATION)
    parser.add_argument("--archive", type=Path, help="output directory (default: audit under the source)")
    parser.add_argument("--figures", type=Path, help="figure directory (default: figures under the audit directory)")
    parser.add_argument("--data-dir", type=Path, default=Path("data/mnist"))
    args = parser.parse_args()
    cases = [name for name in ("acquisition", "turnover") if (args.source / name / "latest.json.gz").is_file()]
    if not cases:
        parser.error(f"no learning checkpoints found under {args.source}")
    archive = args.archive or (args.source / "audit")
    figures = args.figures or (archive / "figures")
    data = Data(args.data_dir)
    runs = {case: pack(case, args.source, archive, data) for case in cases}
    bins = runs[cases[0]]["readiness_bins"]
    write_report(archive / "analysis.json.gz", {"runs": runs, "readiness_bins": bins,
                 "dataset": data.metadata, "verification": {"reference_score_rows_per_case": 64}})
    plot(runs, figures)
    print(f"Verified and archived {len(runs)} learning trajectories.", flush=True)


if __name__ == "__main__":
    main()
