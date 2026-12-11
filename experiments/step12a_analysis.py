"""Audit constructive archives, replay fixed-width controls, and render figures."""

import argparse
from hashlib import sha256
import os
from pathlib import Path
from statistics import median
from time import process_time

if __name__ == "__main__":
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
        os.environ.setdefault(name, "1")

import numpy as np

from lcl.constructive import CompiledBank, ShallowProgram, gain_decision

from .io import read_gzip_report, write_report
from .step122_checkpoint import load_checkpoint
from .step126_geometry import packed_scores
from .step126_learning import evaluate, losses, trainer_for
from .step126_tasks import initial_model, tasks
from .step127_policies import StudyTrainer
from .step12a_learning import Case, ROOT, _inference, _snapshot, _source, resources


def load_runs(directory):
    return {file.name.removesuffix(".json.gz"): read_gzip_report(file)
            for file in sorted(directory.glob("*-e[0-9][0-9][0-9].json.gz"))}


def _packed(program, inputs):
    if not program.width:
        return np.zeros((len(inputs), program.classes), dtype=np.int64)
    return packed_scores(program.to_model(), inputs)[1]


def audit(runs, results):
    """Re-execute chosen snapshots using the independent packed inference path."""
    from lcl.consolidation import consolidate

    counts = {"reports": len(runs), "completed_attempts": 0, "strict_incorporations": 0,
              "full_domain_gain_checks": 0, "published_prefix_checks": 0, "offline_compressions": 0,
              "online_compressions": 0, "published_example_regressions": 0}
    for report in runs.values():
        cfg = report["configuration"]
        case = Case(**cfg["case"])
        task, start, _, _, _ = _source(case, results)
        program = start
        score = _packed(program, task.inputs)
        ix = np.array(cfg["partitions"]["incorporation"])
        for attempt in report["attempts"]:
            counts["completed_attempts"] += 1
            selected = attempt["trajectory"][attempt["best"]]
            if selected["gain"] < max(row["gain"] for row in attempt["trajectory"]) - 2e-15:
                raise AssertionError("candidate selection missed the saved gain maximum")
            best = _snapshot(program, selected, attempt["width"])
            after = score + _packed(best, task.inputs)
            gain, sign = gain_decision(score[ix], after[ix], task.targets[ix])
            independent = float((losses(score[ix], task.targets[ix]) - losses(after[ix], task.targets[ix])).mean())
            np.testing.assert_allclose(gain, independent, atol=2e-15, rtol=0)
            np.testing.assert_allclose(gain, attempt["incorporation_gain"], atol=2e-15, rtol=0)
            if (sign > 0) != attempt["accepted"]:
                raise AssertionError("the archived acceptance differs from packed execution")
            if case.regime == "full":
                counts["full_domain_gain_checks"] += 1
            if sign > 0:
                counts["strict_incorporations"] += 1
                program = program.append(best)
                if case.regime == "full" and not independent > 0:
                    raise AssertionError("accepted exhaustive gain must be strictly positive")
                if not case.compress:
                    if program.modules[:start.width] != start.modules:
                        raise AssertionError("the established program was rewritten")
                    counts["published_prefix_checks"] += int(start.width > 0)
                else:
                    program, changes = consolidate(program)
                    counts["online_compressions"] += int(sum(changes.values()) > 0)
                    np.testing.assert_array_equal(_packed(program, task.inputs), after)
                counts["published_example_regressions"] += attempt["effect"]["regressed_examples"]
                score = after

        if program != ShallowProgram.from_payload(report["active"]):
            raise AssertionError("saved active program differs from the packed reconstruction")
        compressed = ShallowProgram.from_payload(report["consolidated"]["program"])
        np.testing.assert_array_equal(_packed(compressed, task.inputs), score)
        counts["offline_compressions"] += int(compressed.width < program.width)
    return counts


def _replay(reference, results, archive):
    cfg = reference["configuration"]
    task, width = tasks()[cfg["task"]], cfg["width"]
    source = cfg.get("source")
    if source:
        cp = load_checkpoint(results / "step126-checkpoints" / source)
        model, state = cp.model, cp.state
        adaptation = cp.adaptation if cfg["retain"] else None
    else:
        model, state, adaptation = initial_model(task, width, cfg["seed"]), None, None
    if "mode" in cfg:
        trainer = StudyTrainer(model, mode=cfg["mode"], state=state, adaptation=adaptation, seed=cfg["seed"])
    else:
        trainer = trainer_for(model, cfg["threshold"], seed=cfg["seed"])
    start = evaluate(trainer.forward(task.inputs).head.scores, task.targets)
    cpu = evaluations = changed = 0
    history = [{"exposure": 0, "examples": 0, "cpu_seconds": 0, "gain_evaluations": 0, "committed": 0,
                "metrics": start}]
    for passes, old in enumerate(reference["history"], 1):
        clock = process_time()
        update = trainer.step((task.inputs, task.targets))
        duration = process_time() - clock
        if "mode" in cfg:
            cpu += update.timing["study_update"]
            evaluations += update.selection["objective_evaluations"]
        else:
            cpu += duration
        changed += sum(fit.metrics["committed"] for fit in update.entries.values())
        metrics = evaluate(trainer.forward(task.inputs).head.scores, task.targets)
        np.testing.assert_allclose(metrics["count_ce"], old["full"]["count_ce"], atol=2e-14, rtol=0)
        history.append({"exposure": passes, "examples": passes * len(task.inputs), "cpu_seconds": cpu,
                        "gain_evaluations": evaluations, "committed": changed, "metrics": metrics})
    try:
        checkpoint = results / Path(reference["checkpoint"]).relative_to(ROOT)
    except ValueError:
        checkpoint = results / "step126-checkpoints" / Path(reference["checkpoint"]).name
    final = trainer.snapshot()[0]
    if final != load_checkpoint(checkpoint).model:
        raise AssertionError("archived reference replay ended at a different executable")
    program = ShallowProgram.from_model(final)
    bank = CompiledBank(program)
    optimizer = sum(a.nbytes for m in trainer.adaptation.states.values() for a in (m.signed, m.squared, m.exponent))
    return {"configuration": cfg, "archive": archive, "archived_checkpoint": str(checkpoint),
            "endpoint_sha256": sha256(repr(final).encode()).hexdigest(), "history": history,
            "resources": resources(program) | {"optimizer_bytes": optimizer,
                              "inference_cpu_seconds_per_domain": _inference(bank, task.inputs)}}


def references(results):
    """Replay the archived endpoints using the same machine and CPU clock."""
    sources = ("step126-width-seed42", "step127-access", "step127-modules", "step127-module-continuation")
    selected = {}
    for archive in sources:
        for run in read_gzip_report(results / f"{archive}.json.gz")["runs"]:
            cfg = run["configuration"]
            if archive.startswith("step126"):
                keep = cfg["task"] in ("majority", "parity", "teacher", "triangle", "sinusoid")
            else:
                keep = (cfg["label"] in ("teacher-init", "teacher-e100", "triangle-e100")
                        and cfg["mode"] in ("simultaneous", "module", "oracle"))
            key = cfg["name"]
            if keep and (key not in selected or len(run["history"]) > len(selected[key][0]["history"])):
                selected[key] = run, archive
    return {name: _replay(run, results, archive) for name, (run, archive) in selected.items()}


def compression_timings(runs):
    """Measure paired before-and-after inference with interleaved timing blocks."""
    comparisons = {}
    for name, run in runs.items():
        old = ShallowProgram.from_payload(run["active"])
        new = ShallowProgram.from_payload(run["consolidated"]["program"])
        if new.width >= old.width:
            continue
        task = tasks()[run["configuration"]["case"]["task"]]
        banks = CompiledBank(old), CompiledBank(new)
        samples = [[], []]
        for bank in banks:
            bank.scores(task.inputs)
        for trial in range(7):
            for j in ((0, 1) if trial % 2 == 0 else (1, 0)):
                started = process_time()
                for _ in range(64):
                    banks[j].scores(task.inputs)
                samples[j].append((process_time() - started) / 64)
        comparisons[name] = {"before_seconds_per_domain": median(samples[0]),
                             "after_seconds_per_domain": median(samples[1])}
    return comparisons


def matches(runs, controls):
    """Keep the exposure, capacity, and CPU comparisons explicitly distinct."""
    rows = {}
    for name, run in runs.items():
        cfg = run["configuration"]["case"]
        if cfg["repair"] or cfg["regime"] != "full":
            continue
        accepted = [a for a in run["attempts"] if a["accepted"]]
        examples = run["clock"]["fitting_examples"]
        budget = run["clock"]["growth_cpu_seconds"]
        results = []
        for key, control in controls.items():
            base = control["configuration"]
            if (base["task"], base["seed"], base.get("source")) != (cfg["task"], cfg["seed"], cfg["warm"]):
                continue
            curve = control["history"]
            exposure = next((row for row in curve if row["examples"] == examples), None)
            cost = next(row for row in reversed(curve) if row["cpu_seconds"] <= budget)
            width = next((a for a in accepted if a["published"]["resources"]["width"] == base["width"]), None)
            results.append({"reference": key, "matched_fitting_examples": exposure, "at_most_constructive_cpu": cost,
                            "reference_censored_at_cpu_budget": cost is curve[-1], "reference_end": curve[-1],
                            "first_constructive_at_reference_width": (None if width is None else {
                                "clock": width["clock"], "metrics": width["published"]["full"],
                                "fixed_width_at_same_fitting_examples": next(
                                    (row for row in curve if row["examples"] == width["clock"]["fitting_examples"]), None)
                            })})
        if results:
            rows[name] = results
    return rows


def render(runs, controls, directory):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    palette = {"sign": "#237b79", "statistical": "#a54d25", "reference": "#4c578c"}
    directory.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "legend.frameon": False})

    def get(case, exposure):
        return runs[f"{case.name}-e{exposure:03}"]

    def published(run, metric, partition="full"):
        examples = [0]
        values = [run["initial"][partition][metric]]
        for a in run["attempts"]:
            if a["accepted"]:
                examples.append(a["clock"]["fitting_examples"] / 64)
                values.append(a["published"][partition][metric])
        return [*examples, run["clock"]["fitting_examples"] / 64], [*values, values[-1]]

    def prospective(ax, run, color, label):
        for a in [*run["attempts"], *([run["pending"]] if run["pending"] else [])]:
            ax.plot([r["fitting_examples"] / 64 for r in a["trajectory"]], [r["working_ce"] for r in a["trajectory"]],
                    color=color, lw=.75, alpha=.40)
        ax.step(*published(run, "count_ce"), where="post", color=color, lw=2.0, label=label)

    figure, axes = plt.subplots(1, 3, figsize=(13.5, 4.15), layout="constrained")
    for policy, text in (("sign", "Sign"), ("statistical", "H=2 history")):
        prospective(axes[0], get(Case("teacher", bank=16, policy=policy), 100), palette[policy], text)
    axes[0].set(title="Overlapping teacher · 16-module banks", ylabel="Count cross-entropy", xlabel="Fitting passes")
    axes[0].legend()
    for size, color in zip((1, 4, 16), ("#566476", "#237b79", "#a54d25"), strict=True):
        run = get(Case("parity", bank=size), 100)
        axes[1].step(*published(run, "count_ce"), where="post", color=color, lw=2.0, label=f"k = {size}")
    axes[1].set(title="Parity · sign development", ylabel="Published count CE", xlabel="Fitting passes")
    axes[1].legend()
    warm = Case("triangle", warm="triangle-w64-s43-h2-full-e100.npz", seed=43)
    for size, color in ((1, "#237b79"), (4, "#a54d25")):
        run = get(Case("triangle", bank=size, seed=warm.seed, warm=warm.warm), 300)
        axes[2].step(*published(run, "rmse"), where="post", color=color, lw=2, label=f"Growth k={size}")
    for mode, style in (("simultaneous", ":"), ("module", "--"), ("oracle", "-.")):
        reference = next(r for r in controls.values() if r["configuration"].get("source") == warm.warm
                         and r["configuration"]["mode"] == mode)
        axes[2].plot([r["exposure"] for r in reference["history"]],
                     [r["metrics"]["rmse"] for r in reference["history"]], color=palette["reference"],
                     ls=style, label=mode.capitalize())
    floor = run["encoding_floor"]["encoding_only_minimum_rmse"]
    axes[2].axhline(floor, color="#303b40", alpha=.5, linewidth=.9, label="Encoding floor")
    axes[2].set(title="Warm triangle · fixed width versus growth", ylabel="Population RMSE", xlabel="Fitting passes after fork")
    axes[2].set_ylim(bottom=0.033)
    axes[2].legend(fontsize=8)
    figure.savefig(directory / "step12a-learning.png", dpi=170)
    plt.close(figure)

    figure, axes = plt.subplots(1, 3, figsize=(13.5, 4.05), layout="constrained")
    for size, policy, color in ((1, "sign", "#237b79"), (4, "sign", "#a54d25"), (16, "statistical", "#4c578c")):
        run = get(Case("triangle", bank=size, seed=warm.seed, warm=warm.warm, policy=policy), 300 if size < 16 else 100)
        a = [a["effect"] for a in run["attempts"] if a["accepted"]]
        axes[0].plot([e["mean_n"] for e in a], [e["mean_tv"] for e in a], marker="o", ms=3, color=color,
                     lw=.85, label=f"k={size}" + (" (H=2)" if size == 16 else ""))
    axes[0].set(title="Warm triangle · additive displacement", xlabel="Mean active smoothed votes", ylabel="Mean predictive TV")
    axes[0].legend(fontsize=8)
    online = get(Case("teacher", bank=16, policy="statistical", compress=True), 100)
    normal = get(Case("teacher", bank=16, policy="statistical"), 100)
    for r, label, color in ((normal, "Uncompressed", "#a54d25"), (online, "Compress each commit", "#237b79")):
        sequence = [(0, 0)] + [(a["clock"]["fitting_examples"] / 64, a["published"]["resources"]["width"])
                               for a in r["attempts"] if a["accepted"]]
        sequence.append((r["clock"]["fitting_examples"] / 64, sequence[-1][1]))
        axes[1].step(*zip(*sequence), where="post", lw=2, color=color, label=label)
    axes[1].set(title="Overlapping teacher · logical width", xlabel="Fitting passes", ylabel="Published width")
    axes[1].legend(fontsize=8)
    for regime, color in (("stochastic", "#237b79"), ("incomplete", "#a54d25")):
        run = get(Case("teacher", bank=4, regime=regime), 300)
        for partition, style in (("development", "-"), ("withheld", "--")):
            axes[2].step(*published(run, "accuracy", partition), where="post", color=color, ls=style, lw=1.7,
                         label=f"{regime.capitalize()} · {partition}")
    axes[2].set(title="Overlapping teacher · split observations", ylabel="Classification accuracy", xlabel="Fitting passes")
    axes[2].set_ylim(.24, 1.02)
    axes[2].legend(fontsize=7.8)
    figure.savefig(directory / "step12a-dynamics.png", dpi=170)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT)
    parser.add_argument("--archive", type=Path, default=ROOT / "step12a")
    parser.add_argument("--figures", type=Path, default=Path("docs/reports/figures"))
    args = parser.parse_args()
    runs = load_runs(args.archive)
    verification = audit(runs, args.results)
    print(verification, flush=True)
    controls = references(args.results)
    write_report(args.archive / "analysis.json.gz", {"verification": verification, "fixed_width_replays": controls,
                                                    "matched_comparisons": matches(runs, controls),
                                                    "paired_compression_inference": compression_timings(runs)})
    render(runs, controls, args.figures)


if __name__ == "__main__":
    main()
