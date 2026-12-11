"""Archive verification, frozen discovery probes, and plots for Step 12.b."""

import argparse
from collections import Counter
from hashlib import sha256
import os
from pathlib import Path
import platform
from dataclasses import replace
from statistics import median
from time import process_time
import tracemalloc

if __name__ == "__main__":
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
        os.environ.setdefault(name, "1")

import numpy as np

from lcl.constructive import CompiledBank, Module, ShallowProgram, initialize
from lcl.constructive_scale import contributions, decide, develop, metrics, packed_cache_scores
from lcl.dense import DenseReceiver
from lcl.semantic_consolidation import IncrementalConsolidator

from .io import read_gzip_report, write_report
from .step122_checkpoint import load_checkpoint
from .step126_geometry import packed_scores
from .step12a_analysis import audit as audit_12a, load_runs as load_12a
from .step12b_learning import ARCHIVE, BATCH, RESULTS, Case, Data, _best, _digest, _quality, _rows, _source, cache_scores, gauge


def _timed_forward(program, inputs):
    compiled = CompiledBank(program)
    durations = []
    for _ in range(5):
        t = process_time()
        packed_cache_scores(compiled, inputs)
        durations.append(process_time() - t)
    return median(durations)


def _probe_functions(program, inputs, objective):
    """Count distinct complete vote functions on one declared training probe."""
    functions = set()
    for start in range(0, program.width, 128):
        chunk = replace(program, modules=program.modules[start:start+128])
        votes = contributions(CompiledBank(chunk), inputs, True)
        if objective == "raw":
            votes -= votes[:, :, :1].copy()
        functions.update(module.tobytes() for module in votes.transpose(1, 0, 2))
    return len(functions)


def _workspace(data):
    result = {}
    rows = data.first[:BATCH]
    x, y = data.train[rows].astype(np.uint8), data.targets[rows]
    active = np.zeros((len(y),10), dtype=np.int32)
    for width in (1, 4, 16, 64):
        bank = CompiledBank(initialize(784, 10, width, 42))
        tracemalloc.start()
        develop(bank, x, active, y, independent=True, objective="count")
        result[str(width)] = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()
    return result


def _pack_condition(source, archive, data):
    """Merge one case's event stream, preserve milestones, and verify final scores."""
    root = archive / source.name
    checkpoint = read_gzip_report(source / "latest.json.gz")
    summary = checkpoint["history"]
    epochs = [read_gzip_report(source / f"events-{row['epoch']:03}.json.gz") for row in summary]
    case = checkpoint["configuration"]["case"]
    total = Counter()
    families = Counter()
    time_from_initial, positive_sample, probe_sample = [], [], []
    last_ids, seen = set(), {}
    for rows, epoch in zip(epochs, summary, strict=True):
        for row in rows:
            total["candidate_scores"] += row["candidate_evaluations"]
            total["comparison_example_visits"] += row["comparison_example_visits"]
            total["instantiated"] += len(set(row["ids"]) - last_ids)
            last_ids = set(row["ids"])
            for attempt, pre, post in zip(row["ids"], row["pre"], row["post"], strict=True):
                visits = seen.setdefault(attempt, {pre})
                total["prospective_returns"] += int(post != pre and post in visits)
                total["stationary_candidate_updates"] += int(post == pre)
                visits.add(post)
            total["expired"] += len(row["rejected_at_limit"])
            total["same_step_harm"] += row["same_step_harm"]
            total["same_step_lost_positive"] += row["same_step_lost_positive"]
            if row["acceptance_gain"] is None:
                continue
            total["incorporations"] += 1
            total["modules_accepted"] += len(row["published_hashes"])
            total["from_initialization"] += row.get("from_initialization", 0)
            total.update(row["compression"])
            if row["acceptance_gain"] <= 0.:
                raise AssertionError("archived acceptance omitted its positive gain")
            for selected in row["selected"]:
                time_from_initial.append(row["ages"][row["ids"].index(selected)])
            for combo in row.get("published_changed_families", []):
                families["unknown" if combo is None else "+".join(combo) or "initial"] += 1
            if "effect" in row:
                positive_sample.append((epoch["epoch"], row["effect"]))
                probe_sample.append(row["separate_gain"])
    if any(total[t] != checkpoint["counts"][key] for t, key in (
            ("incorporations", "incorporations"), ("modules_accepted", "accepted"),
            ("instantiated", "cumulative_instantiated")) if key in checkpoint["counts"]):
        raise AssertionError("per-step receipts and checkpoint counts differ")
    if total["instantiated"] != summary[-1]["cumulative_instantiated"]:
        raise AssertionError("per-step candidate IDs differ from the instantiation counter")
    if total["expired"] != checkpoint["counts"].get("discarded", 0):
        raise AssertionError("event expiration differs from the checkpoint count")
    last = summary[-1]
    program = ShallowProgram.from_payload(checkpoint["active"])
    objective = case["objective"]
    active = cache_scores(program, data.train)
    observed_fit = metrics(active, data.targets, objective)
    observed_val = metrics(cache_scores(program, data.validation), data.val_targets, objective)
    for observed, recorded in ((observed_fit, last["training"]), (observed_val, last["validation"])):
        for name in ("accuracy", "ce", "margin"):
            np.testing.assert_allclose(observed[name], recorded[name], atol=2e-14, rtol=0)
    if program.width:
        fit = data.probe[:64]
        _, packed = packed_scores(program.to_model(), data.train[fit].astype(np.uint8))
        np.testing.assert_array_equal(active[fit], packed)
    root.mkdir(parents=True, exist_ok=True)
    (root / "README.md").write_text(
        f"# {source.name}\n\n"
        "- `epoch-*.json.gz` contains resumable active and prospective checkpoints at budget and width landmarks.\n"
        "- `width-*.json.gz` contains executable and prospective state at exact measured width crossings when captured.\n"
        "- [`final.json.gz`](final.json.gz) contains the last checkpoint.\n"
        "- [`events.json.gz`](events.json.gz) records the candidate and publication history by epoch.\n"
        "- [`active.json`](active.json) stores the exported shallow executable.\n\n"
        "See the [archive index](../README.md) and [Step 12.b report](../../../../docs/reports/step12-b-constructive-mnist.md).\n",
        encoding="utf-8")
    for path in sorted((*source.glob("epoch-*.json.gz"), *source.glob("width-*.json.gz"))):
        (root / path.name).write_bytes(path.read_bytes())
    if case["warm"]:
        starting, _ = _source(Case(**case))
        manager = IncrementalConsolidator(starting, objective, semantic=case["semantic"])
        canonical = manager.program()
        for width in (128, 256, 512, 1024, 2048, 4096):
            path = root/f"width-{width:04}.json.gz"
            if canonical.width < width:
                break
            if not path.exists():
                cursor = {"epoch": 0, "batch": 0, "actual_width": canonical.width}
                checkpoint["landmarks"][str(width)] = cursor
                write_report(path, {"configuration": checkpoint["configuration"], "landmark": width,
                                    "cursor": cursor, "active": canonical.to_payload(), "layout": manager.layout()})
    write_report(root / "final.json.gz", checkpoint)
    write_report(root / "active.json", checkpoint["active"])
    write_report(root / "events.json.gz", epochs)
    return {"configuration": checkpoint["configuration"], "history": summary, "initial": checkpoint["initial"],
            "initial_width": checkpoint["initial_width"], "stop": checkpoint["stop"],
            "events": dict(total), "published_changed_families": dict(families),
            "selected_age_median": median(time_from_initial) if time_from_initial else None,
            "sampled_separate_gain_mean": float(np.mean(probe_sample)) if probe_sample else None,
            "sampled_separate_positive": sum(v > 0 for v in probe_sample), "sampled_effects": positive_sample,
            "clock": checkpoint["clock"], "landmarks": checkpoint["landmarks"],
            "score_sha256": sha256(active.astype("<i4", copy=False).tobytes()).hexdigest(),
            "validation_batch_inference_cpu": _timed_forward(program, data.validation[:BATCH]),
            "terminal_probe_functions": _probe_functions(program, data.train[data.probe].astype(np.uint8), objective),
            "mean_raw_votes_per_validation_example": float(cache_scores(program, data.validation[:BATCH]).sum(axis=1).mean()),
            "checkpoint_sha256": sha256((root / "final.json.gz").read_bytes()).hexdigest(),
            "exact_width_checkpoints": {p.stem.removesuffix(".json"): sha256(p.read_bytes()).hexdigest()
                                        for p in root.glob("width-*.json.gz")}}


def _verify_cap_prefix(runs, archive):
    """Carry exact width snapshots into the matched extension after verifying its event prefix."""
    primary, extended = "count-independent4", "count-independent4-large"
    if primary not in runs or extended not in runs:
        return None
    a = read_gzip_report(archive / primary / "events.json.gz")
    b = read_gzip_report(archive / extended / "events.json.gz")
    a = [row for epoch in a for row in epoch]
    b = [row for epoch in b for row in epoch]
    keys = ("ids", "pre", "post", "selected", "published_hashes", "width")
    matched = all(all(x[k] == y[k] for k in keys) for x, y in zip(a, b))
    if not matched:
        raise AssertionError("count cap extension changed the shared executable trajectory")
    for path in (archive / primary).glob("width-*.json.gz"):
        target = archive / extended / path.name
        if target.exists():
            continue
        snapshot = read_gzip_report(path)
        epoch, batch = (snapshot["cursor"][k] for k in ("epoch", "batch"))
        update = (epoch - 1) * int(np.ceil(55_000 / BATCH)) + batch
        if update > min(len(a), len(b)):
            continue
        snapshot["configuration"] = runs[extended]["configuration"]
        snapshot["matched_prefix_reference"] = f"{primary}/{path.name}"
        write_report(target, snapshot)
        runs[extended]["exact_width_checkpoints"][target.stem.removesuffix(".json")] = sha256(
            target.read_bytes()).hexdigest()
    return {"matched_updates": min(len(a), len(b)), "primary_updates": len(a), "extended_updates": len(b)}


def _check_references():
    files = {"count128": "step124-checkpoints/epoch15/shallow128-42.npz",
             "count512": "step124-checkpoints/epoch15/shallow512-42.npz",
             "raw128": "step123-checkpoints/epoch15/raw-exact-42.npz"}
    rows = {}
    for name, path in files.items():
        checkpoint = load_checkpoint(RESULTS / path)
        rows[name] = {"archive": path, "configuration": checkpoint.configuration,
                      "epochs": [{"epoch": row["epoch"], "training": row["training"],
                                  "validation": row["validation"], "training_cpu_seconds": row["training_cpu_seconds"]}
                                 for row in checkpoint.history]}
    return rows


def frozen_assay(data, program, objective, *, samples=16, seed=12003):
    """Compare first useful and best eight-step snapshots at a frozen baseline."""
    rng = np.random.default_rng(seed)
    before = gauge(cache_scores(program, data.train), objective)
    hold = data.rotating[0]
    other = data.rotating[1]
    selection_x = data.train[hold].astype(np.uint8)
    labels, context = data.targets[hold], before[hold]
    ordered = data.order(73)
    fitting = ordered[~np.isin(ordered, np.r_[hold, other])]
    batches = fitting[:len(fitting)//BATCH*BATCH].reshape(-1, BATCH)
    trials = []
    for attempt in range(samples):
        bank = CompiledBank(initialize(784, 10, 4, int(rng.integers(2**63))))
        first = best = None
        notes = []
        for step in range(9):
            correction = contributions(bank, selection_x, True)
            gains, signs = _quality(context, correction, labels, objective)
            top = _best(context, correction, labels, objective, gains, signs)
            notes.append({"step": step, "gains": [float(gain) for gain in gains], "useful": int((signs>0).sum()),
                          "hashes": [_digest(m) for m in bank.program.modules]})
            if top is not None:
                candidate = bank.program.modules[top]
                frame = (step, float(gains[top]), candidate, correction[:, top])
                if first is None:
                    first = frame
                if best is None or decide(context+best[3], context+frame[3], labels, objective)[1] > 0:
                    best = frame
            if step != 8:
                cohort = batches[(8*attempt + step) % len(batches)]
                bank = develop(bank, data.train[cohort].astype(np.uint8), before[cohort], data.targets[cohort],
                               independent=True, objective=objective)[0]
        row = {"attempt": attempt, "trajectory": notes}
        for name, selected in (("first", first), ("best", best)):
            if selected is not None:
                step, gain, module, _ = selected
                candidate = ShallowProgram(784, 10, (module,))
                added = packed_cache_scores(CompiledBank(candidate), data.train)
                full, sign = decide(before, before + added, data.targets, objective)
                separate, sep_sign = decide(before[other], (before+added)[other], data.targets[other], objective)
                row[name] = {"step": step, "comparison_gain": gain, "full_training_gain": float(full), "full_sign": sign,
                             "second_probe_gain": float(separate), "second_probe_sign": sep_sign, "module": _rows((module,))[0]}
        trials.append(row)

    # One explicit correct-label vote on exactly one encoded pattern.
    input_row = data.train[hold[0]]
    label = int(data.targets[hold[0]])
    mixer = sum((2 if bit else 1) << (2*i) for i, bit in enumerate(input_row))
    indicator = Module(DenseReceiver(tuple(range(784)), mixer, 1 << 784),
                       tuple(2 * int(c == label) for c in range(10)))
    one = ShallowProgram(784, 10, (indicator,))
    add = packed_cache_scores(CompiledBank(one), data.train)
    gain, sign = decide(before, before+add, data.targets, objective)
    return {"objective": objective, "seed": seed, "auxiliary_fit_order_seed": 4273,
            "comparison_seed": 12902, "trials": trials,
            "pattern_indicator_full_gain": float(gain), "pattern_indicator_sign": sign,
            "pattern_rows": int(add.any(axis=1).sum())}


def _assays(runs, archive, data):
    targets = ("count-single", "count-independent4", "count-independent64", "count-rotating-window4",
               "raw-independent4", "raw-rotating-window4", "count-warm4")
    empty = ShallowProgram(784,10)
    results = {"count-empty": frozen_assay(data, empty, "count"), "raw-empty": frozen_assay(data, empty, "raw")}
    for name in targets:
        if name not in runs:
            continue
        final = ShallowProgram.from_payload(read_gzip_report(archive/name/"final.json.gz")["active"])
        results[name] = frozen_assay(data, final, runs[name]["configuration"]["case"]["objective"])
    return results


def render(runs, references, figures):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figures.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False})
    colors = ["#177e76", "#b65732", "#505a92", "#7c3661", "#74883c"]

    def curve(ax, key, metric, color, label, *, training=True):
        rows = runs[key]["history"]
        if training:
            ax.plot([r["epoch"] for r in rows], [r["training"][metric] for r in rows],
                    color=color, lw=1.5, label=label)
        ax.plot([r["epoch"] for r in rows], [r["validation"][metric] for r in rows],
                color=color, ls="--", lw=1.3, label=label if not training else None)

    fig, ax = plt.subplots(1,3,figsize=(13.5,4.3),layout="constrained")
    count = [("count-independent4-large", "Stream k=4"), ("count-independent16", "Stream k=16"),
             ("count-independent64", "Stream k=64"), ("count-rotating-window4", "Window k=4"),
             ("count-rotating-common4", "Common first k=4")]
    for (key,label),color in zip(count,colors,strict=True):
        if key in runs:
            curve(ax[0],key,"accuracy",color,label)
            curve(ax[1],key,"ce",color,label)
    ref=references["count512"]["epochs"]
    for axis, metric, attr in ((ax[0],"accuracy","accuracy"), (ax[1],"ce","count_ce")):
        axis.plot([r["epoch"] for r in ref], [r["training"][attr] for r in ref], color="#2b2d38", linestyle=":", label="Fixed width 512")
        axis.set(xlabel="Epoch",ylabel="Accuracy" if metric=="accuracy" else "Count cross-entropy")
    ax[0].set_title("Count objective · train and validation")
    ax[1].set_title("Count objective · population loss")
    paired = ("raw-independent4", "raw-basic4")
    same = all(case in runs for case in paired) and (
        [(r["training"], r["validation"]) for r in runs[paired[0]]["history"]]
        == [(r["training"], r["validation"]) for r in runs[paired[1]]["history"]])
    raw_curves = ((paired[0], "Stream full and basic"),) if same else (
        (paired[0], "Stream full"), (paired[1], "Stream basic"))
    for (case, label), color in zip((*raw_curves, ("raw-rotating-window4", "Window full")),
                                   ("#a54d25", "#505a92", "#7c3661")):
        if case in runs:
            curve(ax[2],case,"ce",color,label)
    ref=references["raw128"]["epochs"]
    ax[2].plot([r["epoch"] for r in ref],[r["training"]["raw_ce"] for r in ref],color="#2b2d38",
               linestyle=":",label="Fixed width 128")
    ax[2].set(title="Exponential objective · population loss", xlabel="Epoch", ylabel="Raw cross-entropy")
    ax[0].legend(fontsize=8)
    ax[2].legend(fontsize=8)
    fig.savefig(figures/"step12b-learning.png",dpi=170)
    plt.close(fig)

    fig, ax = plt.subplots(1,3,figsize=(13.4,4.1),layout="constrained")
    for (case,label),color in zip((("count-independent4-large","Count stream"),("count-rotating-window4","Count window"),
                                  ("raw-independent4","Softmax stream"),("raw-rotating-window4","Softmax window")),colors):
        if case not in runs:
            continue
        points = runs[case]["sampled_effects"]
        epochs = sorted({ep for ep, _ in points})
        means = [np.median([v["mean_tv"] for ep,v in points if ep==epoch]) for epoch in epochs]
        ax[0].plot(epochs, means, label=label, color=color, lw=1.5)
        rows=runs[case]["history"]
        ax[1].plot([r["epoch"] for r in rows],[r["resources"]["width"] for r in rows], color=color,label=label)
    ax[0].set(title="Predictive movement per incorporation", xlabel="Epoch", ylabel="Median sampled mean TV", yscale="log")
    ax[1].set(title="Growth by publication schedule", xlabel="Epoch", ylabel="Logical hidden width")
    ax[0].legend(fontsize=7.5)
    ax[1].axhline(4096,color="#60646c",lw=.7,ls=":")
    labels, accuracy, width = [], [], []
    for key,label in (("count-single","Single 1"),("count-collective4","Collective 4"),("count-collective16","Collective 16"),
                      ("count-independent4","Independent 4"),("count-independent16","Independent 16"),
                      ("count-independent64","Independent 64"),("count-rotating-window4","Window 4")):
        if key in runs:
            rows=runs[key]["history"]
            r=rows[min(len(rows),5)-1]
            labels.append(label)
            width.append(r["resources"]["width"])
            accuracy.append(r["validation"]["accuracy"])
    ax[2].scatter(width,accuracy,c="#177e76")
    for w, val, label in zip(width, accuracy, labels, strict=True):
        offset = (-6, 7) if label == "Collective 4" else (5, 10) if label == "Collective 16" else (5, 4)
        ax[2].annotate(label, (w, val), fontsize=8, xytext=offset, textcoords="offset points",
                       ha="right" if label == "Collective 4" else "left")
    ax[2].set(title="Early accuracy and allocated width", xlabel="Published width", ylabel="Validation accuracy", xscale="log")
    ax[2].set_xlim(30,9500)
    fig.savefig(figures/"step12b-dynamics.png",dpi=170)
    plt.close(fig)


def write_study(runs, archive, figures, data, *, reference_replay=None, assays=None):
    refs = _check_references()
    if assays is None:
        assays = _assays(runs, archive, data)
    prior = load_12a(RESULTS / "step12a")
    verification = {"mnist_final_scores_checked": len(runs), "step12a_packed": audit_12a(prior, RESULTS),
                    "count_cap_prefix": _verify_cap_prefix(runs, archive)}
    if reference_replay:
        replayed = load_12a(reference_replay)
        def strip_timing(value):
            if isinstance(value, list):
                return [strip_timing(v) for v in value]
            if isinstance(value, dict):
                return {k: strip_timing(v) for k, v in value.items()
                        if k not in ("growth_cpu_seconds", "inference_cpu_seconds_per_domain")}
            return value
        for key, value in replayed.items():
            if strip_timing(value) != strip_timing(prior[key]):
                raise AssertionError(f"Step 12.a replay differs for {key}")
        verification["step12a_fresh_checkpoint_replays"] = sorted(replayed)
    write_report(archive/"analysis.json.gz", {"dataset": data.metadata, "encoding": data.encoded_conflicts(),
                                            "verification": verification,
                                            "environment": {"python": platform.python_version(), "numpy": np.__version__,
                                                            "machine": platform.machine(),
                                                            "blas_threads": os.environ.get("OPENBLAS_NUM_THREADS")},
                                            "runs": runs, "fixed_width_references": refs, "frozen": assays,
                                            "peak_traced_prospective_bytes_by_width": _workspace(data)})
    render(runs, refs, figures)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, action="append", required=True)
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    parser.add_argument("--figures", type=Path, default=Path("docs/reports/figures"))
    parser.add_argument("--data-dir", type=Path, default=Path("data/mnist"))
    parser.add_argument("--reference-replay", type=Path,
                        help="compare freshly replayed Step 12.a checkpoints against their numerical archive")
    args = parser.parse_args()
    locations = {p.parent.name: p.parent for root in args.source for p in sorted(root.glob("*/latest.json.gz"))}
    data = Data(args.data_dir)
    runs = {name: _pack_condition(source, args.archive, data) for name, source in sorted(locations.items())}
    write_study(runs, args.archive, args.figures, data, reference_replay=args.reference_replay)


if __name__ == "__main__":
    main()
