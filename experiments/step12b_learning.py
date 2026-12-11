"""MNIST constructive learning, publication schedules, and frozen discovery."""

import argparse
from collections import Counter
from dataclasses import asdict, dataclass, replace
from hashlib import file_digest, sha256
import json
import os
from pathlib import Path
from random import Random
from resource import RUSAGE_SELF, getrusage
from time import process_time

if __name__ == "__main__":
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
        os.environ.setdefault(name, "1")

import numpy as np

from lcl.constructive import CompiledBank, ShallowProgram, initialize
from lcl.constructive_scale import (
    contributions, decide, develop, metrics, objective_gains, packed_cache_scores, probability, summarize_gain,
)
from lcl.mnist import _SHA256, load_mnist, stratified_split
from lcl.semantic_consolidation import IncrementalConsolidator

from .epoch_data import _index_digest
from .io import read_gzip_report, write_report
from .step122_checkpoint import load_checkpoint


RESULTS = Path("experiments/results")
BATCH = 512
WINDOW = 8
SPLIT_SEED = 42
ORDER_SEED = 4201
SAVE_EPOCHS = frozenset((1, 5, 15, 30, 60, 100))
LANDMARKS = (128, 256, 512, 1024, 2048, 4096)
ARCHIVE = RESULTS / "step12b"


@dataclass(frozen=True)
class Case:
    name: str
    width: int = 1
    independent: bool = False
    policy: str = "stream"
    objective: str = "count"
    seed: int = 42
    cap: int = 4096
    semantic: bool = True
    union: bool = False
    random_start: bool = False
    warm: str | None = None
    rotating: bool = False


CASES = {case.name: case for case in (
    Case("count-single"), Case("count-collective4", 4), Case("count-independent4", 4, True),
    Case("count-window4", 4, True, "window"), Case("count-common4", 4, True, "common"),
    Case("count-rotating-window4", 4, True, "window", rotating=True),
    Case("count-rotating-window4-s43", 4, True, "window", seed=43, rotating=True),
    Case("count-rotating-window4-s44", 4, True, "window", seed=44, rotating=True),
    Case("count-rotating-common4", 4, True, "common", rotating=True),
    Case("raw-rotating-window4", 4, True, "window", objective="raw", rotating=True),
    Case("count-collective16", 16), Case("count-independent16", 16, True),
    Case("count-independent64", 64, True), Case("count-union16", 16, True, union=True),
    Case("count-random4", 4, True, random_start=True),
    Case("raw-independent4", 4, True, objective="raw"),
    Case("raw-basic4", 4, True, objective="raw", semantic=False),
    Case("count-independent4-s43", 4, True, seed=43), Case("count-independent4-s44", 4, True, seed=44),
    Case("raw-independent4-s43", 4, True, objective="raw", seed=43),
    Case("raw-independent4-s44", 4, True, objective="raw", seed=44),
    Case("count-warm4", 4, True, warm="step124-checkpoints/epoch15/shallow512-42.npz"),
    Case("count-independent4-large", 4, True, cap=8192),
)}


class Data:
    """Keep only the official training archive, split before constructing the clock."""

    def __init__(self, path):
        source = load_mnist(path, include_test=False).train
        train, val = stratified_split(source.labels, seed=SPLIT_SEED)
        pixels = np.frombuffer(source.pixels, dtype=np.uint8).reshape(-1, 784)
        labels = np.frombuffer(source.labels, dtype=np.uint8)
        self.train = (pixels[list(train)] >= 128).astype(np.float32)
        self.targets = labels[list(train)]
        self.validation = (pixels[list(val)] >= 128).astype(np.float32)
        self.val_targets = labels[list(val)]
        self.original = np.asarray(train)
        self.first = self.order(1)
        self.comparison = self.first[:BATCH]
        self.probe = self.first[BATCH:2 * BATCH]
        rotating = list(range(len(self.targets)))
        Random(12902).shuffle(rotating)
        self.rotating = np.asarray(rotating[:len(rotating)//BATCH*BATCH]).reshape(-1, BATCH)
        self.metadata = {"batch": BATCH, "input_threshold": 128, "training": len(train), "validation": len(val),
                         "split_seed": SPLIT_SEED, "first_order_seed": ORDER_SEED, "rotating_comparison_seed": 12902,
                         "training_archive_sha256": {k: v for k, v in _SHA256.items() if k.startswith("train-")},
                         "validation_order_sha256": _index_digest(val),
                         "first_train_order_sha256": _index_digest(self.original[self.first]),
                         "comparison_original_indices": self.original[self.comparison].tolist(),
                         "separate_probe_original_indices": self.original[self.probe].tolist()}

    def order(self, epoch):
        order = list(range(len(self.targets)))
        Random(ORDER_SEED + epoch - 1).shuffle(order)
        return np.asarray(order)

    def encoded_conflicts(self):
        grouped = {}
        for partition, x, y in ((0, self.train, self.targets), (1, self.validation, self.val_targets)):
            for word, target in zip(np.packbits(x.astype(np.uint8), axis=1), y, strict=True):
                found = grouped.setdefault(word.tobytes(), (Counter(), Counter()))
                found[partition][int(target)] += 1
        def summary(rows):
            duplicate = [labels for labels in rows if sum(labels.values()) > 1]
            conflict = [labels for labels in duplicate if len(labels) > 1]
            return {"distinct_codes": sum(bool(labels) for labels in rows), "duplicate_codes": len(duplicate),
                    "conflicting_codes": len(conflict), "conflicting_examples": sum(sum(row.values()) for row in conflict),
                    "minimum_errors": sum(sum(row.values()) - max(row.values()) for row in conflict),
                    "entropy_ce_lower_bound": sum(sum(-n*np.log(n/sum(row.values())) for n in row.values())
                                                  for row in conflict) / sum(sum(row.values()) for row in rows)}
        return {"training": summary([x for x, _ in grouped.values()]),
                "combined": summary([x + y for x, y in grouped.values()]),
                "shared_train_validation_codes": sum(bool(x) and bool(y) for x, y in grouped.values())}


def cache_scores(program, x):
    bank = CompiledBank(program)
    return np.concatenate(tuple(packed_cache_scores(bank, x[i:i + 2048]) for i in range(0, len(x), 2048)))


def gauge(scores, objective):
    return scores - scores[:, :1] if objective == "raw" else scores


def _rows(modules):
    return [[m.receiver.mixer, m.receiver.activation, *m.outputs] for m in modules]


def _decode(active, rows):
    return ShallowProgram.from_payload({"format": "lcl-shallow-v1", "n_inputs": active.n_inputs,
                                       "classes": active.classes, "modules": rows, "trainable": [[True, True]] * len(rows)})


def _digest(module):
    rx = module.receiver
    return sha256(rx.mixer.to_bytes((rx.mixer_bits + 7)//8, "little") +
                  rx.activation.to_bytes((rx.activation_bits + 7)//8, "little") + bytes(module.outputs)).hexdigest()[:24]


def _source(case):
    if not case.warm:
        return ShallowProgram(784, 10), None
    path = RESULTS / case.warm
    checkpoint = load_checkpoint(path)
    if checkpoint.configuration.get("objective") != case.objective:
        raise ValueError("warm start requires an archived model fitted under the same objective")
    model = ShallowProgram.from_model(checkpoint.model)
    with path.open("rb") as stream:
        return model, {"path": case.warm, "sha256": file_digest(stream, "sha256").hexdigest(),
                       "width": model.width, "objective": checkpoint.configuration["objective"]}


def _quality(active, candidates, labels, objective):
    """Compare each candidate's actual net effect in its current active context."""
    before = np.broadcast_to(active[:, None, :], candidates.shape)
    after = before + candidates
    rows = objective_gains(before, after, labels, objective)
    means, magnitude = summarize_gain(rows)
    signs = np.sign(means).astype(np.int8)
    for j in np.flatnonzero(np.abs(means) <= 64 * np.finfo(float).eps * magnitude):
        means[j], signs[j] = decide(active, after[:, j], labels, objective, rows=rows[:, j])
    return means, signs


def _best(before, candidates, y, objective, gain, sign):
    useful = np.flatnonzero(sign > 0)
    if not len(useful):
        return None
    top = int(useful[np.argmax(gain[useful])])
    margin = 64 * np.finfo(float).eps * max(abs(gain).max(initial=0), np.finfo(float).tiny)
    for i in useful:
        if i != top and abs(gain[i] - gain[top]) <= margin:
            if decide(before + candidates[:, top], before + candidates[:, i], y, objective)[1] > 0:
                top = int(i)
    return top


def _effects(scores, added, labels, objective):
    p, q = probability(scores, objective), probability(scores + added, objective)
    y = np.arange(len(labels))
    change = q[y, labels] - p[y, labels]
    tv = .5 * abs(p-q).sum(axis=1)
    rows = objective_gains(scores, scores + added, labels, objective)
    result = {"mean_tv": float(tv.mean()), "max_tv": float(tv.max()), "true_probability_change": float(change.mean()),
              "raw_max_vote_increment": int(added.max()), "max_pairwise_logit_displacement": int(np.ptp(added, axis=1).max()),
              "loss_regressions": int((rows < 0).sum()), "mean_positive_gain": float(np.maximum(rows, 0).mean()),
              "mean_regression": float(np.maximum(-rows, 0).mean()), "nonzero_vote_examples": int(added.any(axis=1).sum()),
              "mean_correct_margin_change": float((metrics(scores+added, labels, objective)["margin"]
                                                   - metrics(scores, labels, objective)["margin"])),
              "saturated_before": int((p[y, labels] >= .999).sum())}
    if objective == "count":
        n = scores.sum(axis=1) + scores.shape[1]
        m = added.sum(axis=1)
        weight = m/(n+m)
        if np.any(tv > weight + 2e-15):
            raise AssertionError("count incorporation exceeded its TV bound")
        result.update(mean_n=float(n.mean()), mean_m=float(m.mean()), mean_lambda=float(weight.mean()))
    return result


class Discovery:
    """Track independent candidate lifetimes or a shared eight-update bank."""

    def __init__(self, case, active, seed_state=None, snapshot=None):
        self.case = case
        self.interface = replace(active, modules=())
        self.rng = np.random.default_rng(case.seed)
        self.current, self.initial, self.initial_modules, self.identifiers, self.ages = [], [], [], [], []
        self.best = {}
        self.instantiated = 0
        if snapshot is not None:
            self.rng.bit_generator.state = seed_state
            self.current = list(_decode(active, snapshot["current"]).modules)
            self.initial, self.identifiers, self.ages, self.instantiated = (
                snapshot[k] for k in ("initial", "identifiers", "ages", "instantiated"))
            self.initial_modules = snapshot.get("initial_modules", [None] * len(self.current))
            self.best = {int(i): _decode(active, rows).modules for i, rows in snapshot["best"].items()}

    def state(self):
        return {"current": _rows(self.current), "initial": self.initial, "initial_modules": self.initial_modules,
                "identifiers": self.identifiers,
                "ages": self.ages, "instantiated": self.instantiated,
                "best": {i: _rows(modules) for i, modules in self.best.items()}}

    def fill(self):
        missing = self.case.width - len(self.current)
        if not missing:
            return
        bank = initialize(784, 10, missing, int(self.rng.integers(2**63)), zero=not self.case.random_start)
        self.current.extend(bank.modules)
        self.initial.extend(_digest(m) for m in bank.modules)
        self.initial_modules.extend(_rows(bank.modules))
        self.identifiers.extend(range(self.instantiated, self.instantiated + missing))
        self.ages.extend([0] * missing)
        self.instantiated += missing

    def step(self, data, scores, fit, compare):
        self.fill()
        case = self.case
        timing = Counter()
        clock = process_time()
        x, y, active = data.train[fit].astype(np.uint8), data.targets[fit], scores[fit]
        before = CompiledBank(replace(self.interface, modules=tuple(self.current)))
        after, pre_fit, development = develop(before, x, active, y, independent=case.independent, objective=case.objective)
        timing.update({k: v for k, v in development.items() if k.endswith("_cpu")})
        new = after.program.modules
        self.ages = [age + 1 for age in self.ages]
        t = process_time()
        post_fit = contributions(after, x, case.independent) if after is not before else pre_fit
        timing["prospective_execution_cpu"] += process_time() - t
        t = process_time()
        # The streaming policy uses the current fitting context. Common and
        # windowed publication share a fixed training-only comparison set.
        if case.policy == "stream":
            pre, post, base, labels = pre_fit, post_fit, active, y
        else:
            eval_x = data.train[compare].astype(np.uint8)
            pre, post = contributions(before, eval_x, case.independent), contributions(after, eval_x, case.independent)
            base, labels = scores[compare], data.targets[compare]
        gain_pre, sign_pre = _quality(base, pre, labels, case.objective)
        gain_post, sign_post = _quality(base, post, labels, case.objective)
        modules_pre = tuple((m,) for m in self.current) if case.independent else (tuple(self.current),)
        modules_post = tuple((m,) for m in new) if case.independent else (new,)
        gains, signs = gain_pre.copy(), sign_pre.copy()
        chosen = list(modules_pre)
        effects = pre.copy()
        origin = ["pre"] * len(chosen)
        for j in range(len(chosen)):
            if np.array_equal(pre[:, j], post[:, j]):
                continue
            change = gain_post[j] - gain_pre[j]
            margin = 64 * np.finfo(float).eps * (abs(gain_pre[j]) + abs(gain_post[j]))
            if abs(change) <= margin:
                change = decide(base + pre[:, j], base + post[:, j], labels, case.objective)[1]
            if change > 0:
                chosen[j], gains[j], signs[j], effects[:, j] = modules_post[j], gain_post[j], sign_post[j], post[:, j]
                origin[j] = "post"
        retained_gain = None
        num_scored = 2 * len(chosen)
        eligible = np.ones(len(chosen), dtype=bool)
        if case.policy == "window":
            eligible = (np.asarray(self.ages) >= WINDOW) if case.independent else np.array([self.ages[0] >= WINDOW])
            # Re-evaluate retained snapshots on the common cohort after any
            # change to the active baseline. A prior gain is never retained.
            ids = self.identifiers if case.independent else self.identifiers[:1]
            if self.best:
                for j, identifier in enumerate(ids):
                    prior = self.best.get(identifier)
                    if prior is None:
                        continue
                    previous = CompiledBank(replace(self.interface, modules=prior))
                    scores_prior = contributions(previous, eval_x, False)[:, 0]
                    num_scored += 1
                    if decide(base + effects[:, j], base + scores_prior, labels, case.objective)[1] >= 0:
                        chosen[j], effects[:, j] = prior, scores_prior
                        gain, sign = decide(base, base + scores_prior, labels, case.objective)
                        gains[j], signs[j], origin[j] = gain, sign, "window_snapshot"
            self.best.update(zip(ids, chosen, strict=True))
            retained_gain = [float(v) for v in gains]

        winner = _best(base, effects, labels, case.objective, gains, np.where(eligible, signs, 0))
        passed = [] if winner is None else [winner]
        accepted_effect = None
        accepted_gain = None
        union_gain = None
        if winner is not None and case.union:
            candidates = np.flatnonzero(eligible & (signs > 0)).tolist()
            if len(candidates) > 1:
                merged = effects[:, candidates].sum(axis=1)
                gain, sign = decide(base, base + merged, labels, case.objective)
                union_gain = float(gain)
                num_scored += 1
                if sign > 0:
                    passed = candidates
                    accepted_effect, accepted_gain = merged, gain
        if winner is not None and accepted_effect is None:
            accepted_effect, accepted_gain = effects[:, winner], gains[winner]
        timing["candidate_evaluation_cpu"] += process_time() - t
        accepted = tuple(m for j in passed for m in chosen[j])
        accepted_ix = set(passed) if case.independent else set(range(len(self.current))) if passed else set()
        expired = {i for i, age in enumerate(self.ages) if age >= WINDOW} - accepted_ix
        rejected = [self.identifiers[i] for i in sorted(expired)]
        g = [float(v) for v in gains]
        record = {
            "ids": self.identifiers, "ages": self.ages.copy(),
            "pre": [_digest(m) for m in self.current], "post": [_digest(m) for m in new],
            "gain_pre": [float(v) for v in gain_pre], "gain_post": [float(v) for v in gain_post],
            "sign_pre": sign_pre.tolist(), "sign_post": sign_post.tolist(), "window_gain": retained_gain,
            "selected": [self.identifiers[j] for j in passed],
            "selected_gains": [g[j] for j in passed], "origin": [origin[j] for j in passed],
            "published_hashes": [_digest(m) for m in accepted],
            "rejected_at_limit": rejected, "union_gain": union_gain,
            "same_step_harm": int((gain_post < gain_pre - 1e-15).sum()),
            "same_step_lost_positive": int(((sign_pre > 0) & (sign_post <= 0)).sum()),
            "changed_entries": development["changed_entries"], "nonzero_hiddens": development["nonzero_hiddens"],
            "numeric_rechecks": development["numeric_rechecks"],
            "candidate_evaluations": num_scored, "comparison_example_visits": num_scored * len(labels),
            "acceptance_gain": None if accepted_gain is None else float(accepted_gain),
        }
        if accepted:
            orig = [self.initial[i] for i in sorted(accepted_ix)]
            record["from_initialization"] = sum(_digest(m) == ph for m, ph in zip(accepted, orig, strict=True))
            families = []
            initial = [self.initial_modules[i] for i in sorted(accepted_ix)]
            for a, b in zip(_rows(accepted), initial, strict=True):
                families.append(None if b is None else [name for name, differs in
                                zip(("mixer", "receiving", "output"),
                                    (a[0] != b[0], a[1] != b[1], a[2:] != b[2:]), strict=True) if differs])
            record["published_changed_families"] = families
        keep = [i for i in range(len(self.current)) if i not in accepted_ix | expired]
        self.current = [new[i] for i in keep]
        self.initial = [self.initial[i] for i in keep]
        self.initial_modules = [self.initial_modules[i] for i in keep]
        self.identifiers = [self.identifiers[i] for i in keep]
        self.ages = [self.ages[i] for i in keep]
        self.best = {i: value for i, value in self.best.items() if i in self.identifiers}
        timing["prospective_other_cpu"] += process_time() - clock - sum(timing.values())
        return accepted, record, timing, (base, accepted_effect, labels)


def _resource(active, manager, state):
    n, classes = active.n_inputs, active.classes
    size = lambda v: len(json.dumps(v, separators=(",", ":")).encode())
    return {"width": active.width, "distinct_algebraic_keys": manager.distinct(),
            "active_lut_bits": active.width * (3*n+1+2*classes),
            "packed_executable_bytes": active.width * ((2*n+7)//8+(n+8)//8+(classes*2+7)//8),
            "executable_json_bytes": size(active.to_payload()), "adaptive_moment_bytes": 0,
            "pending_snapshot_json_bytes": size(state.state()),
            "editable_entries_max": state.case.width * (3*n+1+2*classes)}


def _verify_cache(program, data, score, objective, verify):
    stored = gauge(CompiledBank(program).scores(data.train[verify].astype(np.uint8)), objective)
    if not np.array_equal(score[verify], stored):
        raise AssertionError("cached active execution differs from a complete integer forward")


def run(case, data, epochs, destination, *, end_after=None):
    start, source = _source(case)
    root = destination / case.name
    latest = root / "latest.json.gz"
    article = {"case": asdict(case), "source": source, "dataset": data.metadata}
    clock = Counter()
    counts = Counter()
    history = []
    landmarks = {}
    peak_width = initial_width = start.width
    optimizer = Discovery(case, start)
    manager = IncrementalConsolidator(start, case.objective, semantic=case.semantic)
    if latest.exists():
        saved = read_gzip_report(latest)
        if saved["configuration"] != article:
            raise ValueError("incompatible checkpoint")
        history, landmarks = saved["history"], saved["landmarks"]
        peak_width, initial_width = saved["maximum_width"], saved["initial_width"]
        counts, clock = Counter(saved["counts"]), Counter(saved["clock"])
        active = ShallowProgram.from_payload(saved["active"])
        optimizer = Discovery(case, active, saved["rng"], saved["prospective"])
        manager = IncrementalConsolidator(active, case.objective, semantic=case.semantic, layout=saved["layout"])
    else:
        active = manager.program()
        initial_width = active.width
        for width in LANDMARKS:
            if initial_width < width:
                break
            landmarks[str(width)] = {"epoch": 0, "batch": 0, "actual_width": initial_width}
            write_report(root / f"width-{width:04}.json.gz",
                         {"configuration": article, "landmark": width, "cursor": landmarks[str(width)],
                          "active": active.to_payload(), "layout": manager.layout(), "prospective": optimizer.state(),
                          "rng": optimizer.rng.bit_generator.state, "counts": {}})
    t = process_time()
    score = gauge(cache_scores(active, data.train), case.objective)
    clock["cache_start_or_restore_cpu"] += process_time() - t
    baseline = metrics(score, data.targets, case.objective)
    if not history:
        print(f"{case.name}: start width {active.width} train accuracy {baseline['accuracy']:.4f}", flush=True)
    initial = saved["initial"] if latest.exists() else baseline
    pending = []
    stop = "epoch_budget"
    for epoch in range(len(history) + 1, epochs + 1):
        if manager.width >= case.cap:
            stop = "width_cap"
            break
        order = data.order(epoch)
        rows = []
        epoch_before = counts.copy()
        for batch, offset in enumerate(range(0, len(order), BATCH), 1):
            fit = order[offset:offset+BATCH]
            compare = (data.rotating[(counts["updates"] // WINDOW) % len(data.rotating)]
                       if case.rotating else data.comparison)
            accepted, row, costs, effect = optimizer.step(data, score, fit, compare)
            clock.update(costs)
            counts["fit_examples"] += len(fit)
            counts["updates"] += 1
            counts["discarded"] += len(row["rejected_at_limit"])
            counts["comparison_example_visits"] += row["comparison_example_visits"]
            counts["candidate_evaluations"] += row["candidate_evaluations"]
            counts["same_step_harm"] += row["same_step_harm"]
            counts["same_step_lost_positive"] += row["same_step_lost_positive"]
            if accepted:
                row["published_modules"] = _rows(accepted)
                t = process_time()
                counts["incorporations"] += 1
                counts["accepted"] += len(accepted)
                counts["accepted_from_initialization"] += row["from_initialization"]
                added = _decode(active, _rows(accepted))
                compiled = CompiledBank(added)
                sampled = batch in (1, 27, 54, 81, 108)
                if sampled:
                    start_diag = process_time()
                    base, small_add, labels = effect
                    row["effect"] = _effects(base, small_add, labels, case.objective)
                    if case.policy != "stream":
                        fit_added = packed_cache_scores(compiled, data.train[fit])
                        row["fitting_gain"] = float(decide(score[fit], score[fit]+fit_added,
                                                           data.targets[fit], case.objective)[0])
                    else:
                        row["fitting_gain"] = row["acceptance_gain"]
                    separate = data.probe[~np.isin(data.probe, np.r_[fit, compare])]
                    separate_added = packed_cache_scores(compiled, data.train[separate])
                    row["separate_gain"] = float(decide(score[separate], score[separate] + separate_added,
                                                        data.targets[separate], case.objective)[0])
                    clock["diagnostic_cpu"] += process_time() - start_diag
                    t = process_time()
                clock["incorporation_cpu"] += process_time() - t
                t = process_time()
                changes = manager.add(accepted)
                clock["consolidation_cpu"] += process_time() - t
                counts.update(changes)
                row["compression"] = changes
                t = process_time()
                # Score only the appended functions. A softmax cache uses a
                # class-zero gauge invariant to proven common-offset removal.
                score += gauge(packed_cache_scores(compiled, data.train), case.objective)
                clock["cache_update_cpu"] += process_time() - t
                counts["cache_row_visits"] += len(data.train)
            row["n"], row["batch"], row["width"] = counts["updates"], len(fit), manager.width
            peak_width = max(peak_width, manager.width)
            for width in LANDMARKS:
                if manager.width >= width and str(width) not in landmarks:
                    landmarks[str(width)] = {"epoch": epoch, "batch": batch, "actual_width": manager.width}
                    t = process_time()
                    write_report(root / f"width-{width:04}.json.gz",
                                 {"configuration": article, "landmark": width, "cursor": landmarks[str(width)],
                                  "active": manager.program().to_payload(), "layout": manager.layout(),
                                  "prospective": optimizer.state(), "rng": optimizer.rng.bit_generator.state,
                                  "counts": dict(counts)})
                    clock["checkpoint_cpu"] += process_time() - t
                    pending.append(width)
            rows.append(row)
            if manager.width >= case.cap:
                stop = "width_cap"
                break
        active = manager.program()
        clock_start = process_time()
        _verify_cache(active, data, score, case.objective, data.probe)
        if epoch in SAVE_EPOCHS or stop == "width_cap":
            full = gauge(cache_scores(active, data.train), case.objective)
            if not np.array_equal(score, full):
                raise AssertionError("full active score cache audit failed")
        train = metrics(score, data.targets, case.objective)
        probe = metrics(score[data.probe], data.targets[data.probe], case.objective)
        clock["diagnostic_cpu"] += process_time() - clock_start
        t = process_time()
        val_scores = cache_scores(active, data.validation)
        val = metrics(val_scores, data.val_targets, case.objective)
        clock["validation_inference_and_metrics_cpu"] += process_time() - t
        t = process_time()
        stats = _resource(active, manager, optimizer)
        clock["diagnostic_cpu"] += process_time() - t
        recurrences = sum(len(row["ids"]) - len(set(row["ids"])) for row in rows)
        seen = {}
        for row in rows:
            for identifier, a, b in zip(row["ids"], row["pre"], row["post"], strict=True):
                prior = seen.setdefault(identifier, {a})
                recurrences += int(b != a and b in prior)
                prior.add(b)
        previous_ce = history[-1]["training"]["ce"] if history else initial["ce"]
        history.append({"epoch": epoch, "training": train, "validation": val, "training_probe": probe,
                        "training_examples": counts["fit_examples"] - epoch_before["fit_examples"],
                        "order_sha256": _index_digest(data.original[order]), "examples": counts["fit_examples"],
                        "counts": dict(counts), "clock": dict(clock), "resources": stats,
                        "cache_bytes": score.nbytes, "encoded_training_bytes": data.train.nbytes,
                        "peak_rss_kib": getrusage(RUSAGE_SELF).ru_maxrss, "within_epoch_recurrences": recurrences,
                        "training_ce_regression": train["ce"] > previous_ce,
                        "pending_modules": len(optimizer.current), "cumulative_instantiated": optimizer.instantiated})
        checkpoint = {"configuration": article, "initial": initial, "initial_width": initial_width, "stop": stop,
                      "history": history, "landmarks": landmarks, "maximum_width": peak_width,
                      "counts": dict(counts), "clock": dict(clock), "active": active.to_payload(),
                      "layout": manager.layout(), "prospective": optimizer.state(), "rng": optimizer.rng.bit_generator.state}
        t = process_time()
        write_report(root / f"events-{epoch:03}.json.gz", rows)
        if pending or epoch in SAVE_EPOCHS or epoch == epochs or stop == "width_cap":
            write_report(root / f"epoch-{epoch:03}.json.gz", checkpoint)
        write_report(latest, checkpoint)
        pending = []
        clock["checkpoint_cpu"] += process_time() - t
        print(f"{case.name} e{epoch:03} fit={train['accuracy']:.4f}/{train['ce']:.5f}"
              f" val={val['accuracy']:.4f}/{val['ce']:.5f} width={manager.width} accepted={counts['accepted']}"
              f" instantiated={optimizer.instantiated} CPU={sum(clock.values()):.1f}s", flush=True)
        if stop == "width_cap" or end_after is not None and epoch >= end_after:
            break
    return read_gzip_report(latest) if latest.exists() else None


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--case", choices=tuple(CASES), action="append", default=[])
    p.add_argument("--epochs", type=int, required=True)
    p.add_argument("--destination", type=Path, default=Path("artifacts/step12b"))
    p.add_argument("--data-dir", type=Path, default=Path("data/mnist"))
    p.add_argument("--conflicts", action="store_true")
    args = p.parse_args()
    if not args.case or args.epochs < 1:
        p.error("choose a case and positive epoch budget")
    data = Data(args.data_dir)
    if args.conflicts:
        write_report(args.destination / "encoding.json", data.encoded_conflicts())
    for name in args.case:
        run(CASES[name], data, args.epochs, args.destination)


if __name__ == "__main__":
    main()
