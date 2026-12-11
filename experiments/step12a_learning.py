"""Develop and publish candidate banks on the archived shallow synthetic tasks."""

import argparse
from dataclasses import asdict, dataclass, replace
from hashlib import file_digest
import json
import os
from pathlib import Path
from statistics import median
from time import perf_counter, process_time

if __name__ == "__main__":
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
        os.environ.setdefault(name, "1")

import numpy as np

from lcl.architecture import load_model
from lcl.consolidation import consolidate, count_signature, valid_counts
from lcl.constructive import (
    CompiledBank, Prospective, ShallowProgram, gain_decision, gain_rows, initialize, mixture,
)

from .io import read_gzip_report, write_report
from .step122_checkpoint import load_checkpoint
from .step126_learning import evaluate
from .step126_redundancy import numerical_floor
from .step126_repair import _measurement, _score_outcome
from .step126_tasks import WIDTHS, tasks


ROOT = Path("experiments/results")
SPLIT_SEED, ORDER_SEED = 12001, 12002


@dataclass(frozen=True)
class Case:
    task: str
    bank: int = 1
    policy: str = "sign"
    seed: int = 42
    development: int = 8
    cap: int = 128
    regime: str = "full"
    initialization: str = "zero"
    compress: bool = False
    warm: str | None = None
    repair: str | None = None

    def __post_init__(self):
        if min(self.bank, self.development, self.cap) < 1:
            raise ValueError("bank size, development passes, and the width cap must be positive")
        if self.regime not in ("full", "stochastic", "incomplete") or self.initialization not in ("zero", "random"):
            raise ValueError("unknown observation or initialization condition")
        if self.warm is not None and self.repair is not None:
            raise ValueError("choose either a warm checkpoint or a repair start")

    @property
    def name(self):
        return "-".join((
            self.repair or self.task, f"k{self.bank}", self.policy, f"s{self.seed}", f"d{self.development}",
            self.regime, self.initialization, f"cap{self.cap}",
            *(("warm",) if self.warm else ()),
            *(("compressed",) if self.compress else ()),
        ))


def panel(name):
    triangle = Case("triangle", warm="triangle-w64-s43-h2-full-e100.npz", seed=43)
    teacher = Case("teacher", warm="teacher-w32-s42-h2-full-e100.npz")
    cold = ("majority", "parity", "teacher", "triangle")
    if name == "single":
        return [(Case(task, policy=policy), (100,)) for task in cold for policy in ("sign", "statistical")]
    if name == "growth":
        return [(Case(task, bank=k, policy=policy), (100, 300) if task in ("teacher", "triangle") else (100,))
                for task in cold for k in (1, 4, 16) for policy in ("sign", "statistical") if k > 1 or task in cold[2:]]
    if name == "warm":
        return [(replace(case, bank=k, policy=policy), (100, 300) if k < 16 else (100,))
                for case in (triangle, teacher) for k in (1, 4, 16) for policy in ("sign", "statistical")
                if case.task == "triangle" or (k == 4 and policy == "sign")]
    if name == "repair":
        names = ("teacher-mixer", "teacher-receiving", "teacher-head", "changed-specification", "learned-cleared")
        return [(Case("teacher", bank=k, repair=repair), (100,)) for repair in names for k in (1, 4)]
    if name == "confirmation":
        return ([(Case(task, bank=k, policy=policy, seed=seed), (100, 300) if k == 1 else (100,))
                 for task in ("teacher", "triangle") for k in (1, 4) for policy in ("sign", "statistical")
                 for seed in (43, 44)]
                + [(Case("sinusoid", bank=k, policy=policy), (100, 300))
                   for k in (1, 4) for policy in ("sign", "statistical")])
    if name == "observation":
        return [(Case("teacher", bank=4, regime=regime), (100, 300)) for regime in ("stochastic", "incomplete")]
    if name == "contingency":
        return [(Case("parity", policy="analytical"), (100,)),
                (replace(triangle, policy="analytical"), (100, 300)),
                (Case("teacher", bank=16, development=24), (100,)),
                (Case("teacher", bank=16, initialization="random"), (100,))]
    if name == "compression":
        return [(Case("teacher", bank=16, policy="statistical", compress=True), (100,))]
    raise ValueError(f"unknown panel {name}")


def _source(case, results):
    task = tasks()[case.task]
    region = reference = path = None
    if case.warm:
        path = results / "step126-checkpoints" / case.warm
        program = ShallowProgram.from_model(load_checkpoint(path).model)
    elif case.repair:
        records = read_gzip_report(results / "step126-repair.json.gz")["runs"]
        record = next(row for row in records if row["configuration"]["case"] == case.repair)
        folder = results / "step126-repairs"
        path = folder / Path(record["starting_model"]).name
        program = ShallowProgram.from_model(load_model(path))
        reference = ShallowProgram.from_model(load_model(folder / Path(record["constructive_model"]).name))
        region = np.isin(np.arange(len(task.targets)), record["repair_examples"])
        task = replace(task, targets=np.asarray(record["target_labels"]))
    else:
        program = ShallowProgram(task.inputs.shape[1], 2)

    if path is None:
        source = None
    else:
        with path.open("rb") as stream:
            source = {"file": path.name, "sha256": file_digest(stream, "sha256").hexdigest()}
    return task, program, region, reference, source


def partitions(task, regime):
    indices = np.arange(len(task.targets))
    if regime == "full":
        return {"development": indices, "incorporation": indices, "withheld": indices[:0],
                "unobserved": indices[:0]}
    # Split by code identity so repeated numerical encodings never cross sets.
    _, codes = np.unique(task.inputs, axis=0, return_inverse=True)
    order = np.random.default_rng(SPLIT_SEED).permutation(np.unique(codes))
    end = len(order) * 5 // 8
    test = len(order) * 13 // 16
    fit = end if regime == "stochastic" else end // 2
    return {name: indices[np.isin(codes, assigned)] for name, assigned in (
        ("development", order[:fit]), ("incorporation", order[end:test]),
        ("withheld", order[test:]), ("unobserved", order[fit:end]))}


def _fitting_indices(development, regime, update, remaining):
    if regime == "full":
        return development
    rng = np.random.default_rng(np.random.SeedSequence((ORDER_SEED, update)))
    return rng.choice(development, size=min(16, len(development), remaining), replace=False)


def _evaluate(scores, task, cohorts):
    row = {"full": evaluate(scores, task.targets)}
    row.update({name: evaluate(scores[ix], task.targets[ix]) for name, ix in cohorts.items() if len(ix)})
    return row


def _json_bytes(program):
    return len(json.dumps(program.to_payload(), separators=(",", ":")).encode())


def _inference(bank, inputs):
    blocks = []
    for _ in range(5):
        started = process_time()
        for _ in range(32):
            bank.scores(inputs)
        blocks.append((process_time() - started) / 32)
    return median(blocks)


def resources(program):
    signatures = {count_signature(m.receiver) for m in program.modules}
    receivers = set()
    functions = set()
    for module in program.modules:
        counts = count_signature(module.receiver)
        valid = sum(1 << address for address in valid_counts(counts))
        word = module.receiver.activation & valid
        if word in (0, valid):
            receivers.add(("constant", word == valid and word != 0))
            functions.add(tuple((v >> int(bool(word))) & 1 for v in module.outputs))
        else:
            canonical = min(word, word ^ valid)
            receivers.add((counts, canonical))
            output = module.outputs if word == canonical else tuple(((v & 1) << 1) | (v >> 1) for v in module.outputs)
            functions.add((counts, canonical, output))
    return {"width": program.width, "distinct_count_functions": len(signatures),
            "canonical_receiver_predicates": len(receivers), "canonical_module_functions": len(functions),
            "lut_bits": program.width * (3 * program.n_inputs + 1 + 2 * program.classes),
            "compact_json_bytes": _json_bytes(program), "mixer_entries_evaluated_per_row": program.width * program.n_inputs,
            "receiving_lookups_per_row": program.width, "vote_entries_evaluated_per_row": program.width * program.classes}


def _effects(old, contribution, width, task, region):
    n, m, weight, tv, separation = mixture(old, contribution)
    after = old + contribution
    allowed = old.shape[1] * width
    # The count-based mixture identity is independent of the learner.
    if not np.allclose(tv, np.where(m, weight * separation, 0), rtol=0, atol=2e-15):
        raise AssertionError("predictive displacement differs from the additive mixture")
    if np.any(tv > allowed / (n + allowed) + 2e-15):
        raise AssertionError("additive step exceeds the width-derived TV bound")
    rows = gain_rows(old, after, task.targets)
    result = {
        "n": n.tolist(), "m": m.tolist(), "lambda": weight.tolist(), "tv": tv.tolist(), "loss_gain": rows.tolist(),
        "mean_n": float(n.mean()), "mean_m": float(m.mean()), "mean_lambda": float(weight.mean()),
        "mean_tv": float(tv.mean()), "max_tv": float(tv.max()), "mean_width_tv_bound": float((allowed / (n + allowed)).mean()),
        "zero_contribution": int((m == 0).sum()),
        "positive_gain": float(np.maximum(rows, 0).mean()), "regression_burden": float(np.maximum(-rows, 0).mean()),
        "regressed_examples": int((rows < -1e-14).sum()),
    }
    if task.soft:
        result["rmse_change"] = evaluate(after, task.targets)["rmse"] - evaluate(old, task.targets)["rmse"]
    else:
        baseline = old.argmax(axis=1) == task.targets
        updated = after.argmax(axis=1) == task.targets
        result.update(accuracy_change=float(updated.mean() - baseline.mean()),
                      repaired_predictions=int((updated & ~baseline).sum()),
                      regressed_predictions=int((~updated & baseline).sum()))
    if region is not None:
        result["zero_contribution_outside_region"] = int(((m == 0) & ~region).sum())
    return result


def _semantics(program, task):
    """Exact module score functions on the study domain, up to its encoding."""
    if not program.width:
        return (), set(), None
    trace, head = CompiledBank(program).trace(task.inputs, np.zeros((len(task.inputs), program.classes), dtype=np.int64))
    votes = head.votes.astype(np.uint8, copy=False).reshape(len(task.inputs), program.classes, program.width).transpose(2, 0, 1)
    words = tuple(vote.tobytes() for vote in votes)
    predicates = {min(feature.tobytes(), (1 - feature).tobytes()) for feature, vote in zip(trace.outputs.T, votes)
                  if np.any(vote != vote[0])}
    return words, predicates, trace


def _annotate(attempts, active, active_scores, task, cohorts, region, origin, case):
    """Replay accepted banks for read-only diagnostics after the budget closes."""
    words, _, _ = _semantics(active, task)
    seen = set(words)
    teacher_predicates = (_semantics(ShallowProgram.from_model(task.teacher), task)[1] if task.teacher is not None else set())
    for attempt in attempts:
        if not attempt["accepted"]:
            continue
        best = _snapshot(active, attempt["trajectory"][attempt["best"]], attempt["width"])
        bank = CompiledBank(best)
        added = bank.scores(task.inputs)
        words, predicates, trace = _semantics(best, task)
        votes = np.asarray([np.frombuffer(word, dtype=np.uint8).reshape(len(task.inputs), active.classes)
                            for word in words])
        kinds = {"zero": 0, "constant": 0, "repeated_nonconstant": 0, "novel_nonconstant": 0}
        for word, patterns in zip(words, votes, strict=True):
            if not patterns.any():
                kinds["zero"] += 1
            elif np.all(patterns == patterns[0]):
                kinds["constant"] += 1
            else:
                kinds["repeated_nonconstant" if word in seen else "novel_nonconstant"] += 1
            seen.add(word)
        attempt["specialization"] = {
            "visited_count_addresses": [len(np.unique(col)) for col in trace.counts.T],
            "hidden_one_fraction": trace.outputs.mean(axis=0).tolist(),
            "nonconstant_input_mixers": np.count_nonzero(trace.u0 != trace.u1, axis=1).tolist(),
            "unique_vote_vectors": [len(np.unique(patterns, axis=0)) for patterns in votes],
            "module_kinds": kinds, "exact_teacher_predicates": len(predicates & teacher_predicates),
        }
        attempt["effect"] = _effects(active_scores, added, best.width, task, region)
        active_scores = active_scores + added
        active = active.append(best)
        if case.compress:
            active, _ = consolidate(active)
        attempt["published"] = _evaluate(active_scores, task, cohorts)
        if origin is not None:
            attempt["published"]["repair"] = _measurement(
                _score_outcome(active_scores, task.targets), origin, task.targets, region)
        active_words, _, _ = _semantics(active, task)
        attempt["published"]["resources"] = (resources(active) | {"domain_distinct_contributions": len(set(active_words)),
                "width_lower_bound": int(active_scores.max(initial=0))})
    return active, active_scores


def run(case, exposures, results, destination, *, resume=None):
    """Train by complete attempts, retaining a resumable partial attempt at a budget cut."""
    if type(exposures) is not int or exposures < 0:
        raise ValueError("the exposure budget must be a nonnegative integer")
    task, start, region, reference, source = _source(case, results)
    n = len(task.targets)
    budget = exposures * n
    cohorts = partitions(task, case.regime)
    develop, incorporate = (cohorts[k] for k in ("development", "incorporation"))
    fitting = case.development * n
    config = {"case": asdict(case), "name": case.name, "source": source, "examples_per_exposure": n,
              "split_seed": SPLIT_SEED, "order_seed": ORDER_SEED,
              "partitions": {name: ix.tolist() for name, ix in cohorts.items()}}
    active = start
    rng = np.random.default_rng(case.seed)
    clock = {"fitting_examples": 0, "selection_examples": 0, "incorporation_examples": 0,
             "gain_evaluations": 0, "gain_example_evaluations": 0, "updates": 0,
             "instantiated_modules": 0, "accepted_modules": 0, "discarded_modules": 0,
             "growth_cpu_seconds": 0.0, "peak_optimizer_bytes": 0}
    attempts, pending, optimizer = [], None, None
    if resume is not None:
        stored = read_gzip_report(resume)
        if stored["configuration"] != config:
            raise ValueError("checkpoint configuration or source differs")
        active = ShallowProgram.from_payload(stored["active"])
        attempts, pending = stored["attempts"], stored["pending"]
        optimizer = stored["prospective_optimizer"]
        rng.bit_generator.state = stored["rng"]
        clock = stored["clock"]
    if clock["fitting_examples"] > budget:
        raise ValueError("fitting budget precedes the supplied checkpoint")

    active_scores = CompiledBank(active).scores(task.inputs)
    active_scores.setflags(write=False)
    replay_base = active, active_scores, len(attempts)
    start_scores = active_scores if active == start else CompiledBank(start).scores(task.inputs)

    def compare(old, new, ix):
        clock["gain_evaluations"] += 1
        clock["gain_example_evaluations"] += len(ix)
        return gain_decision(old[ix], new[ix], task.targets[ix])

    def candidate(trainer, prior, seen, stats, step):
        counts = trainer.bank.scores(task.inputs[develop])
        work = active_scores.copy()
        work[develop] += counts
        clock["selection_examples"] += len(develop)
        gain, sign = compare(active_scores, work, develop)
        better = prior is None or compare(prior, work, develop)[1] > 0
        payload = trainer.bank.program.to_payload()["modules"]
        key = tuple(map(tuple, payload))
        row = {"step": step, "fitting_examples": clock["fitting_examples"], "gain": gain, "gain_sign": sign,
               "working_ce": evaluate(work[develop], task.targets[develop])["count_ce"],
               "evidence": stats, "modules": payload, "repeat_of": seen.get(key), "became_best": better}
        seen.setdefault(key, step)
        return row, work if better else prior

    while clock["fitting_examples"] < budget and active.width < case.cap:
        begin = process_time()
        if pending is None:
            width = min(case.bank, case.cap - active.width)
            seed = int(rng.integers(2**63))
            trainer = Prospective(initialize(active.n_inputs, active.classes, width, seed,
                                             zero=case.initialization == "zero"), case.policy)
            clock["instantiated_modules"] += width
            seen = {}
            row, best_scores = candidate(trainer, None, seen, None, 0)
            pending = {"number": len(attempts) + 1, "seed": seed, "width": width, "active_width": active.width,
                       "start_examples": clock["fitting_examples"], "best": 0, "trajectory": [row],
                       "published_before": evaluate(active_scores[develop], task.targets[develop])["count_ce"]}
        elif optimizer is not None or "current" in pending:
            trainer = Prospective(ShallowProgram.from_payload(pending.pop("current")), case.policy, optimizer=optimizer)
            optimizer = None
            trajectory = pending["trajectory"]
            seen = {}
            for row in trajectory:
                seen.setdefault(tuple(map(tuple, row["modules"])), row["step"])
            best_scores = active_scores.copy()
            best_scores[develop] += CompiledBank(_snapshot(active, trajectory[pending["best"]], pending["width"])).scores(task.inputs[develop])

        ix = _fitting_indices(develop, case.regime, clock["updates"], budget - clock["fitting_examples"])
        stats, evaluations, evaluated = trainer.step(task.inputs[ix], active_scores[ix], task.targets[ix])
        clock["gain_evaluations"] += evaluations
        clock["gain_example_evaluations"] += evaluated
        clock["updates"] += 1
        clock["fitting_examples"] += len(ix)
        clock["peak_optimizer_bytes"] = max(clock["peak_optimizer_bytes"], trainer.optimizer_bytes)
        step = len(pending["trajectory"])
        row, best_scores = candidate(trainer, best_scores, seen, stats, step)
        pending["trajectory"].append(row)
        if row["became_best"]:
            pending["best"] = step
        if clock["fitting_examples"] - pending["start_examples"] >= fitting:
            best = _snapshot(active, pending["trajectory"][pending["best"]], pending["width"])
            compiled = CompiledBank(best)
            contribution = compiled.scores(task.inputs if case.regime == "full" else task.inputs[incorporate])
            tested = active_scores.copy()
            tested[incorporate] += contribution
            clock["incorporation_examples"] += len(incorporate)
            gain, sign = compare(active_scores, tested, incorporate)
            pending.update(accepted=sign > 0, incorporation_gain=gain,
                           best_development_gain=pending["trajectory"][pending["best"]]["gain"])
            if sign > 0:
                previous = active_scores
                active = active.append(best)
                if case.regime != "full":
                    contribution = compiled.scores(task.inputs)
                active_scores = previous + contribution
                active_scores.setflags(write=False)
                clock["accepted_modules"] += best.width
                if case.compress:
                    active, savings = consolidate(active)
                    if not np.array_equal(CompiledBank(active).scores(task.inputs), active_scores):
                        raise AssertionError("compression changed the cached active scores")
                    pending["compression"] = savings
            else:
                clock["discarded_modules"] += best.width
            pending["clock"] = clock.copy()
            pending["clock"]["growth_cpu_seconds"] += process_time() - begin
            attempts.append(pending)
            pending = None
        clock["growth_cpu_seconds"] += process_time() - begin

    if pending is not None and "current" not in pending:
        pending["current"] = trainer.bank.program.to_payload()
        optimizer = trainer.optimizer_payload()
    origin = _score_outcome(start_scores, task.targets) if region is not None else None
    initial = _evaluate(start_scores, task, cohorts)
    if origin is not None:
        initial["repair"] = _measurement(origin, origin, task.targets, region)
    known = (_measurement(_score_outcome(CompiledBank(reference).scores(task.inputs), task.targets),
                          origin, task.targets, region) if reference is not None else None)
    previous, scores, offset = replay_base
    replay, replay_scores = _annotate(attempts[offset:], previous, scores, task, cohorts, region, origin, case)
    if replay != active or not np.array_equal(replay_scores, active_scores):
        raise AssertionError("read-only diagnostic replay changed the published program")
    final_bank = CompiledBank(active)
    if not np.array_equal(final_bank.scores(task.inputs), active_scores):
        raise AssertionError("cached scores differ from the complete active program")
    revised, savings = consolidate(active)
    compressed = CompiledBank(revised)
    if not np.array_equal(compressed.scores(task.inputs), active_scores):
        raise AssertionError("offline consolidation changed the integer score function")

    final = _evaluate(active_scores, task, cohorts)
    if origin is not None:
        final["repair"] = _measurement(_score_outcome(active_scores, task.targets), origin, task.targets, region)
    active_words, _, _ = _semantics(active, task)
    compressed_words, _, _ = _semantics(revised, task)
    report = {
        "configuration": config, "budget": exposures, "clock": clock,
        "initial": initial, "final": final, "attempts": attempts, "pending": pending, "known_repair": known,
        "active": active.to_payload(), "rng": rng.bit_generator.state, "prospective_optimizer": optimizer,
        "resources": resources(active) | {"inference_cpu_seconds_per_domain": _inference(final_bank, task.inputs),
                     "domain_distinct_contributions": len(set(active_words)), "width_lower_bound": int(active_scores.max(initial=0))},
        "consolidated": resources(revised) | savings | {"program": revised.to_payload(),
                         "domain_distinct_contributions": len(set(compressed_words)),
                         "inference_cpu_seconds_per_domain": _inference(compressed, task.inputs)},
        "capacity_milestones": {str(w): next((a["number"] for a in attempts
                               if a.get("published", {}).get("resources", {}).get("width") == w), None) for w in WIDTHS},
        "encoding_floor": numerical_floor(task, case.cap) if task.soft else None,
    }
    checkpoint = destination / f"{case.name}-e{exposures:03}.json.gz"
    write_report(checkpoint, report)
    write_report(destination / f"{case.name}-active.json", report["active"])
    return report, checkpoint


def _snapshot(active, row, width):
    return ShallowProgram.from_payload({"format": "lcl-shallow-v1", "n_inputs": active.n_inputs,
                                       "classes": active.classes, "modules": row["modules"],
                                       "trainable": [[True, True]] * width})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", required=True, choices=("single", "growth", "warm", "repair", "confirmation",
                                                           "observation", "contingency", "compression"))
    parser.add_argument("--results", type=Path, default=ROOT)
    parser.add_argument("--destination", type=Path, default=ROOT / "step12a")
    args = parser.parse_args()
    for case, stages in panel(args.panel):
        previous = None
        for exposure in stages:
            path = args.destination / f"{case.name}-e{exposure:03}.json.gz"
            if path.exists():
                report = read_gzip_report(path)
                if report["configuration"]["case"] != asdict(case):
                    raise ValueError(f"existing result has another configuration: {path}")
                previous = path
            else:
                report, previous = run(case, exposure, args.results, args.destination, resume=previous)
            final = report["final"]["full"]
            print(f"{case.name} | {exposure} | w={report['resources']['width']} |"
                  f" CE={final['count_ce']:.6f} | {final.get('accuracy', final.get('rmse')):.6f} |"
                  f" CPU={report['clock']['growth_cpu_seconds']:.3f}s", flush=True)


if __name__ == "__main__":
    main()
