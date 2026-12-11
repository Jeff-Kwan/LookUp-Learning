"""Train and compare Step 12.7 adaptation controls on finite synthetic domains."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, replace
from hashlib import file_digest, sha256
import json
import multiprocessing
import os
from pathlib import Path
from resource import RUSAGE_SELF, getrusage
from time import perf_counter

if __name__ == "__main__":
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
        os.environ.setdefault(name, "1")

import numpy as np

from lcl.architecture import architecture_summary, load_model, model_to_payload, save_model

from .io import read_gzip_report, write_report
from .step122_checkpoint import load_checkpoint, save_checkpoint
from .step123_diagnostics import _adaptation_fingerprint
from .step126_geometry import Interventions, flip_model, probability, total_variation
from .step126_landscape import _frontier
from .step126_learning import _domain_metrics, _phase, losses, partition, schedule
from .step126_repair import _measurement, _score_outcome
from .step126_tasks import initial_model, tasks
from .step127_behavior import equivalence, module_votes, proposal_diagnostics
from .step127_policies import StudyTrainer


_SNAPSHOTS = frozenset((1, 5, 20, 50, 100, 200, 300))
_TOLERANCE = 1e-12
_REPAIRS = ("teacher-mixer", "teacher-receiving", "teacher-head", "changed-specification", "learned-cleared")


@dataclass(frozen=True)
class Condition:
    label: str
    task: str
    width: int
    seed: int
    mode: str = "simultaneous"
    history: str = "parameter"
    threshold: int = 2
    regime: str = "full"
    source: str | None = None
    retain: bool = False
    repair: str | None = None
    policy: str = "statistical"

    @property
    def name(self):
        suffix = "-retained" if self.retain else ""
        return f"{self.label}-{self.mode}-{self.history}-h{self.threshold}-{self.regime}{suffix}"


def _source(task, width, seed, support, exposure):
    return f"{task}-w{width}-s{seed}-h{support}-full-e{exposure:03}.npz"


def _fork(label, task, width, seed, exposure, threshold=2):
    return Condition(label, task, width, seed, threshold=threshold,
                     source=_source(task, width, seed, threshold, exposure), retain=True)


def panel(name):
    triangle = _fork("triangle-e100", "triangle", 64, 43, 100)
    cycle = _fork("triangle-e300", "triangle", 64, 43, 300)
    teacher = _fork("teacher-e100", "teacher", 32, 42, 100)
    initial = Condition("teacher-init", "teacher", 32, 42)
    if name == "access":
        cases = [replace(base, mode=mode, retain=mode != "oracle") for base in (triangle, cycle, teacher)
                 for mode in ("simultaneous", "serial", "oracle")]
        cases.append(_fork("triangle-h4-e100", "triangle", 64, 43, 100, threshold=4))
        return cases
    if name == "modules":
        return [replace(base, mode="module") for base in (triangle, cycle, teacher)] + [
            replace(initial, mode=mode) for mode in ("simultaneous", "serial", "module", "oracle")]
    if name == "memory":
        return [replace(base, mode="module", history=history, retain=False)
                for base in (triangle, teacher) for history in ("parameter", "module_reset", "behavior")]
    if name == "repair":
        queue = [Condition(repair, "teacher", 64 if repair == "learned-cleared" else 8, 42, mode=mode,
                           repair=repair) for repair in _REPAIRS for mode in ("simultaneous", "serial", "module")]
        queue.extend(Condition(repair, "teacher", 64 if repair == "learned-cleared" else 8, 42,
                               mode="module", repair=repair, history=history)
                     for repair in ("changed-specification", "learned-cleared")
                     for history in ("module_reset", "behavior"))
        return queue
    if name == "confirm":
        alternate = _fork("triangle-s44-w128", "triangle", 128, 44, 100)
        teacher2 = Condition("teacher-s43-w64", "teacher", 64, 43)
        return [replace(base, mode=mode) for base in (alternate, teacher2) for mode in ("simultaneous", "module")]
    if name == "observation":
        base = Condition("teacher-init", "teacher", 32, 42)
        teacher_runs = [replace(base, regime=regime, mode=mode) for regime in ("stochastic", "incomplete")
                        for mode in ("simultaneous", "module")]
        return teacher_runs + [replace(triangle, regime="stochastic", mode=mode)
                               for mode in ("simultaneous", "module")]
    raise ValueError(f"unknown panel {name}")


def _repair_records(results):
    records = read_gzip_report(results / "step126-repair.json.gz")["runs"]
    return {row["configuration"]["case"]: row for row in records}


def _archived(results, path):
    # Stored paths are checkout-relative. Resolve the basename under the selected archive.
    return results / "step126-repairs" / Path(path).name


def _configuration(case, results, repair_record):
    config = {**asdict(case), "name": case.name}
    source = None
    if repair_record is not None:
        source = _archived(results, repair_record["starting_model"])
    elif case.source:
        source = results / "step126-checkpoints" / case.source
    if source is not None:
        with source.open("rb") as stream:
            config["source_sha256"] = file_digest(stream, "sha256").hexdigest()
    return config


def _start(case, results):
    task = tasks()[case.task]
    if case.repair:
        old = _repair_records(results)[case.repair]
        start = load_model(_archived(results, old["starting_model"]))
        target = load_model(_archived(results, old["constructive_model"]))
        region = np.zeros(len(task.targets), dtype=bool)
        region[old["repair_examples"]] = True
        targets = np.array(old["target_labels"], dtype=np.intp)
        key = tuple(old["constructive_edit"])
        if flip_model(start, [key]) != target:
            raise AssertionError("archived constructive repair differs from the expected inverse")
        return replace(task, targets=targets), start, None, None, (region, key, target, old), 0
    if case.source:
        saved = load_checkpoint(results / "step126-checkpoints" / case.source)
        if (saved.configuration["task"], saved.configuration["width"], saved.configuration["seed"]) != (
            case.task, case.width, case.seed):
            raise ValueError("source checkpoint differs from the requested task, width, or seed")
        return (task, saved.model, saved.state, saved.adaptation if case.retain else None,
                None, saved.initial["exposure"])
    return task, initial_model(task, case.width, case.seed), None, None, None, 0


def _digest(model):
    return sha256(json.dumps(model_to_payload(model), sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _payload_bytes(payload):
    if isinstance(payload, np.ndarray):
        return payload.nbytes
    if isinstance(payload, dict):
        return sum(map(_payload_bytes, payload.values()))
    return 0


def _keys(entries, field):
    return tuple((family, int(index)) for family, fit in entries.items()
                 for index in np.flatnonzero(getattr(fit, field)))


def _sample_available(trainer, task, indices):
    genesis = _adaptation_fingerprint(trainer)
    geom = Interventions(trainer, task.inputs, task.targets)
    gain = -geom.loss_jacobian.mean(axis=0)
    tv = total_variation(0, geom.probability_jacobian).mean(axis=0)
    current_gain = -geom.loss_jacobian[indices].mean(axis=0)
    scope = _frontier(np.r_[0, tv], np.r_[0, gain], [[], *geom.parameters])
    result = {
        "all_neighbors": len(gain),
        "available_beneficial_full": int((gain > _TOLERANCE).sum()),
        "available_beneficial_fitting": int((current_gain > _TOLERANCE).sum()),
        "finest_beneficial_full": float(tv[gain > _TOLERANCE].min()) if np.any(gain > _TOLERANCE) else None,
        "best_gain_full": float(gain.max()),
        "elementary_frontier": scope,
    }
    if genesis != _adaptation_fingerprint(trainer):
        raise AssertionError("the exact assay mutated optimizer state")
    return geom, result


def _actual_change(before, after, before_head, after_head, task, indices, isolated_fit, withheld):
    scores, revised = before.head.scores, after.head.scores
    g = losses(scores, task.targets) - losses(revised, task.targets)
    move = total_variation(probability(scores), probability(revised))
    after_votes = module_votes(after.head.features, after_head).astype(np.int8)
    before_votes = module_votes(before.head.features, before_head).astype(np.int8)
    votes = after_votes - before_votes
    if not np.array_equal(votes.sum(axis=1), revised - scores):
        raise AssertionError("module effects must sum to the realized score displacement")
    changed = np.any(votes, axis=(0, 2))
    if changed.any():
        targets = np.eye(scores.shape[1])[task.targets] if task.targets.ndim == 1 else task.targets
        only = probability(scores[:, None, :] + votes[:, changed, :])
        per_module = -(targets[:, None, :] * np.log(only)).sum(axis=-1)
        isolated_module = (losses(scores, task.targets)[:, None] - per_module).sum(axis=1)
    else:
        isolated_module = np.zeros(len(scores), dtype=np.float64)
    fitting = float(g[indices].mean())
    outside = np.setdiff1d(np.arange(len(g)), indices)
    result = {
        "full_gain": float(g.mean()),
        "fit_gain": fitting,
        "separate_gain": float(g[outside].mean()) if len(outside) else None,
        "positive_gain": float(np.maximum(g, 0).mean()),
        "regression_burden": float(np.maximum(-g, 0).mean()),
        "mean_tv": float(move.mean()), "max_tv": float(move.max()),
        "changed_hidden_fraction": float((before.head.features != after.head.features).mean()),
        "modules_changing_scores": int(changed.sum()),
        "isolated_fit_sum_fp32": isolated_fit,
        "module_gain_sum_fit": float(isolated_module[indices].mean()),
        "module_gain_sum_full": float(isolated_module.mean()),
        "internal_fit_gain_residual_fp32": float(isolated_module[indices].mean() - isolated_fit),
        "cross_module_fit_gain_residual": float(fitting - isolated_module[indices].mean()),
        "cross_module_full_gain_residual": float((g - isolated_module).mean()),
    }
    if len(withheld):
        result["withheld_gain"] = float(g[withheld].mean())
    return result


def run(case, exposures, results, destination, *, resume=False):
    task, start, state, adapter, repair, origin = _start(case, results)
    observed, unobserved = partition(task, case.regime)
    config = _configuration(case, results, repair[3] if repair is not None else None)
    dataset = {"domain": task.specification(), "observed": observed.tolist(), "unobserved": unobserved.tolist(),
               "schedule": "step126", "first_fitting_offset_in_exposures": origin}
    previous = max(destination.glob(f"{case.name}-e*.npz"),
                   key=lambda p: int(p.stem.rsplit("-e", 1)[1]), default=None) if resume else None
    history, last_commits, seen = [], {}, {}
    first_repair = first_structural = terminal = None
    cpu = wall = 0.
    examples = updates = edits = evaluations = evaluated_rows = 0
    if previous is not None:
        stored = load_checkpoint(previous, configuration=config)
        if stored.dataset != dataset:
            raise ValueError("checkpoint data or schedule differs from the fork")
        state, adapter, model = stored.state, stored.adaptation, stored.model
        history = list(stored.history)
        prior = stored.initial
        initial = prior["initial"]
        seen = prior["seen_programs"]
        first_repair, first_structural, terminal = (prior[k] for k in ("first_repair", "first_structural", "terminal"))
        last_commits = {k: np.array(v, dtype=np.int32) for k, v in prior["last_commits"].items()}
        if history:
            last = history[-1]
            examples, updates, edits, evaluations, evaluated_rows = (
                last[k] for k in ("examples", "updates", "committed", "objective_evaluations", "objective_example_evaluations"))
            cpu, wall = last["training_cpu_seconds"], last["training_wall_seconds"]
    else:
        model = start
    if len(history) > exposures:
        raise ValueError("checkpoint is past the requested exposure budget")
    trainer = StudyTrainer(model, mode=case.mode, history=case.history, threshold=case.threshold,
                           seed=case.seed, state=state, adaptation=adapter)
    current = trainer.forward(task.inputs)
    if previous is None:
        initial = _domain_metrics(task, current.head.scores, observed, unobserved)
        seen[_digest(model)] = 0
    if repair is not None:
        initial_scores = (current.head.scores if previous is None else
                          StudyTrainer(start, threshold=case.threshold).forward(task.inputs).head.scores)
        initial_outcome = _score_outcome(initial_scores, task.targets)
        if previous is None:
            initial["repair"] = _measurement(initial_outcome, initial_outcome, task.targets, repair[0])

    def persist(exposure):
        path = destination / f"{case.name}-e{exposure:03}.npz"
        static = {"initial": initial, "origin": origin, "exposure": exposure,
                  "seen_programs": seen, "first_repair": first_repair,
                  "first_structural": first_structural, "terminal": terminal,
                  "last_commits": {k: v.tolist() for k, v in last_commits.items()}}
        save_checkpoint(path, trainer, config, dataset, static, history)
        return path

    if previous is None:
        persist(0)
    for exposure in range(len(history) + 1, exposures + 1):
        if terminal is not None:
            break
        trace = []
        batches = schedule(task, case.regime, origin + exposure)
        for batch, indices in enumerate(batches):
            diagnostic = None
            if exposure in _SNAPSHOTS and batch == 0:
                geom, diagnostic = _sample_available(trainer, task, indices)
                diagnostic["optimizer_before_sha256"] = _adaptation_fingerprint(trainer)
                # A second immutable view keeps the full domain separate from the fitting examples.
                if case.regime != "full":
                    partition_equivalence = indices
                else:
                    partition_equivalence = None
            heads = trainer.head_bits
            clock = perf_counter()
            update = trainer.step((task.inputs[indices], task.targets[indices]))
            cpu += update.timing["study_update"]
            wall += perf_counter() - clock
            updates += 1
            next_examples = examples + len(indices)
            row = _phase(update, updates, examples, next_examples, last_commits)
            examples = next_examples
            edits += row["committed"]
            revised = trainer.forward(task.inputs)
            accepted = _keys(update.entries, "accepted")
            eligible = _keys(update.entries, "eligible")
            isolated_fit = sum(r["committed_fit_isolated_gain"] for r in row["families"].values())
            row.update(_actual_change(current, revised, heads, trainer.head_bits, task, indices, isolated_fit, unobserved))
            row["loss_after"] = float(losses(revised.head.scores, task.targets).mean())
            selected = dict(update.selection)
            objective_evaluations = selected["objective_evaluations"]
            evaluations += objective_evaluations
            evaluated_rows += objective_evaluations * len(indices)
            row["selection"] = selected
            row["proposed_keys"] = update.proposed_keys
            row["diagnostic_cpu_seconds"] = update.timing["study_diagnostics"]
            row["committed_total"] = edits
            row["training_cpu_seconds"] = cpu
            row["accepted_keys"] = accepted
            row["objective_evaluations_total"] = evaluations
            row["objective_example_evaluations_total"] = evaluated_rows
            if diagnostic is not None:
                diagnostic["eligible_exact_equivalence"] = equivalence(geom, eligible, observed=partition_equivalence)
                if accepted:
                    diagnostic["accepted_exact"] = proposal_diagnostics(geom, accepted)
                diagnostic["optimizer_after_sha256"] = _adaptation_fingerprint(trainer)
                row["diagnostic"] = diagnostic
            fingerprint = _digest(trainer.snapshot()[0])
            row["program_sha256"] = fingerprint
            previous_visit = seen.get(fingerprint)
            row["revisited_after_edit"] = previous_visit if accepted else None
            seen[fingerprint] = updates
            if repair:
                region, key, target, _ = repair
                metrics = _measurement(_score_outcome(revised.head.scores, task.targets), initial_outcome, task.targets, region)
                row["repair"] = metrics
                row["constructive_bit_committed"] = key in accepted
                if first_repair is None and not metrics["repair_errors"]:
                    first_repair = updates
                if first_structural is None and accepted and trainer.snapshot()[0] == target:
                    first_structural = updates
            current = revised
            trace.append(row)
            if case.mode == "oracle" and not accepted:
                terminal = updates
                break
        metrics = _domain_metrics(task, current.head.scores, observed, unobserved)
        if repair:
            metrics["repair"] = trace[-1]["repair"]
        history.append({
            "exposure": exposure, "examples": examples, "updates": updates, "committed": edits,
            "objective_evaluations": evaluations, "objective_example_evaluations": evaluated_rows,
            "training_cpu_seconds": cpu, "training_wall_seconds": wall, **metrics, "trajectory": trace,
        })
        if exposure in _SNAPSHOTS:
            persist(exposure)
    endpoint = persist(len(history))
    model_path = destination / f"{case.name}-final.json"
    save_model(trainer.snapshot()[0], model_path)
    final_metrics = history[-1]["full"] if history else initial["full"]
    shape = f"RMSE {final_metrics['rmse']:.5f}" if task.soft else f"accuracy {final_metrics['accuracy']:.2%}"
    print(f"{case.name} after {len(history)} passes | {shape} | CE {final_metrics['count_ce']:.6f} | {edits} edits",
          flush=True)
    record = {
        "configuration": config, "origin_exposure": origin, "initial": initial, "history": history,
        "terminal_oracle_update": terminal,
        "architecture": architecture_summary(model), "checkpoint": str(endpoint), "model_path": str(model_path),
        "optimizer_array_bytes": _payload_bytes(trainer.adaptation.to_payload(arrays=True)),
        "worker_peak_rss_kib": getrusage(RUSAGE_SELF).ru_maxrss,
    }
    if repair:
        record["repair"] = {"constructive_edit": repair[1], "region": np.flatnonzero(repair[0]).tolist(),
                            "first_behavioral_repair_update": first_repair, "first_exact_executable_update": first_structural,
                            "known_repair": repair[3]["known_repair"], "frontier": repair[3]["frozen_neighborhood"]["subcube"]["repair_frontier"],
                            "step126_case": repair[3]["configuration"]["case"]}
    return record


def _worker(options):
    return run(*options[:4], resume=options[4])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", required=True, choices=("access", "modules", "memory", "repair", "confirm", "observation"))
    parser.add_argument("--case", action="append", help="restrict to an exact case name in this panel")
    parser.add_argument("--exposures", type=int, default=100)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--results", type=Path, default=Path("experiments/results"))
    parser.add_argument("--checkpoints-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    cases = panel(args.panel)
    if args.case:
        cases = [case for case in cases if case.name in args.case]
        if set(args.case) != {case.name for case in cases}:
            parser.error("one or more --case values are absent from the selected panel")
    if not cases or args.exposures < 1 or args.workers < 1:
        parser.error("select conditions and a positive budget")
    options = [(c, args.exposures, args.results, args.checkpoints_dir, args.resume) for c in cases]
    workers = min(args.workers, len(options))
    started = perf_counter()
    if workers == 1:
        runs = list(map(_worker, options))
    else:
        method = "fork" if "fork" in multiprocessing.get_all_start_methods() else "spawn"
        with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context(method)) as pool:
            runs = list(pool.map(_worker, options))
    write_report(args.output, {"panel": args.panel, "planned_exposures": args.exposures, "workers": workers,
                               "sweep_wall_seconds": perf_counter() - started, "runs": runs})


if __name__ == "__main__":
    main()
