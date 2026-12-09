"""Measure deterministic LCL learning on the fixed Step 12.6 domains."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from hashlib import sha256
import multiprocessing as mp
import os
from pathlib import Path
import platform
from time import perf_counter, process_time
from resource import RUSAGE_SELF, getrusage

if __name__ == "__main__":
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
        os.environ.setdefault(name, "1")

import numpy as np

from lcl.architecture import architecture_summary
from lcl.learner import ArrayTrainer

from .io import write_report
from .step122_checkpoint import load_checkpoint, save_checkpoint
from .step126_tasks import EXPOSURES, SEEDS, WIDTHS, initial_model, save_tasks, tasks

_CHECKS = frozenset((1, 5, 20, 50, 100))
_SPLIT_SEED = 12600
_ORDER_SEED = 12642
_FAMILIES = ("bank0.mixer", "bank0.receiving", "head")
_PLAN = {"initial_exposures": EXPOSURES, "domain_examples": 64, "examples_per_exposure": 64,
         "primary_widths": WIDTHS, "primary_seeds": SEEDS, "observation_seeds": (_SPLIT_SEED, _ORDER_SEED),
         "first_fit_checkpoint": {"accuracy": .90, "rmse": .15}}


@dataclass(frozen=True)
class Condition:
    task: str
    width: int
    seed: int = 42
    threshold: int = 2
    regime: str = "full"
    policy: str = "statistical"
    objective: str = "count"
    backward: str = "additive"

    @property
    def name(self):
        return f"{self.task}-w{self.width}-s{self.seed}-h{self.threshold}-{self.regime}"


def trainer_for(model, threshold=2, *, state=None, adaptation=None, seed=42):
    """Build the unchanged deterministic magnitude learner with count CE."""
    return ArrayTrainer(model, state=state, optimizer_state=adaptation, seed=seed, backward="additive",
                        policy="statistical", threshold=threshold, eta=1, objective="count")


def class_probabilities(scores):
    shifted = np.asarray(scores, dtype=np.float64) + 1
    return shifted / shifted.sum(axis=1, keepdims=True)


def _loss_rows(probabilities, targets):
    if targets.ndim == 1:
        return -np.log(probabilities[np.arange(len(targets)), targets])
    return -(targets * np.log(probabilities)).sum(axis=1)


def losses(scores, targets):
    """Per-example count CE in FP64 for read-only diagnostics."""
    return _loss_rows(class_probabilities(scores), targets)


def evaluate(scores, targets):
    """Evaluate a complete synthetic partition without entering the learner."""
    probabilities = class_probabilities(scores)
    losses_by_example = _loss_rows(probabilities, targets)
    row = {"examples": len(targets), "count_ce": float(losses_by_example.mean()),
           "mean_score_mass": float(scores.sum(axis=1).mean())}
    if targets.ndim == 1:
        predictions = scores.argmax(axis=1)
        target_scores = scores[np.arange(len(scores)), targets]
        other_scores = scores[np.arange(len(scores)), 1 - targets]
        row.update(accuracy=float(np.mean(predictions == targets)),
                   margin=float(np.mean(target_scores - other_scores)),
                   tie_fraction=float(np.mean(scores[:, 0] == scores[:, 1])))
    else:
        error = np.abs(probabilities[:, 1] - targets[:, 1])
        logs = np.log(targets, where=targets > 0, out=np.zeros_like(targets))
        entropy = float(-(targets * logs).sum(axis=1).mean())
        row.update(mae=float(error.mean()), rmse=float(np.sqrt(np.mean(error ** 2))),
                   max_absolute_error=float(error.max()), target_entropy=entropy,
                   excess_ce=row["count_ce"] - entropy)
    return row


def partition(task, regime):
    """Fixed observed and unobserved indices, withholding complete thermal codes."""
    indices = np.arange(len(task.targets))
    if regime not in ("full", "stochastic", "incomplete"):
        raise ValueError("unknown observation regime")
    if regime != "incomplete":
        return indices, indices[:0]
    rng = np.random.default_rng(_SPLIT_SEED)
    if task.soft:
        codes = task.inputs.sum(axis=1)
        available = np.unique(codes)
        observed = np.isin(codes, rng.permutation(available)[:len(available) // 2])
    else:
        observed = np.isin(indices, rng.permutation(indices)[:len(indices) // 2])
    return indices[observed], indices[~observed]


def schedule(task, regime, exposure):
    """Return one complete domain-equivalent block of fitting mini-batch indices."""
    if exposure < 1:
        raise ValueError("exposures are one based")
    observed, _ = partition(task, regime)
    if regime == "full":
        return (observed,)
    rng = np.random.default_rng(np.random.SeedSequence((_ORDER_SEED, exposure)))
    order = rng.permutation(observed)
    if regime == "incomplete":
        order = np.concatenate((order, rng.permutation(observed)))
    return tuple(order[start:start + 16] for start in range(0, len(order), 16))


def cases(panel):
    if panel == "width":
        return tuple(Condition(t, w, s) for t in tasks() for w in WIDTHS for s in SEEDS)
    if panel == "continuation":
        return (Condition("interval", 32), Condition("teacher", 16), Condition("teacher", 128),
                Condition("triangle", 64, 43))
    if panel == "wide-triangle":
        return (Condition("triangle", 64, 43, threshold=4),)
    if panel != "controls":
        raise ValueError("unknown Step 12.6 learning panel")
    matched = [Condition(t, 32, s, regime=regime) for t in ("teacher", "parity", "triangle")
               for s in SEEDS for regime in ("stochastic", "incomplete")]
    support = [Condition(t, w, threshold=4) for t, w in (("teacher", 32), ("teacher", 128),
                                                       ("parity", 32), ("triangle", 32))]
    return (*matched, *support)


def _domain_metrics(task, scores, observed, unobserved):
    full = evaluate(scores, task.targets)
    if not len(unobserved):
        return {"full": full}
    return {"full": full, "observed": evaluate(scores[observed], task.targets[observed]),
            "unobserved": evaluate(scores[unobserved], task.targets[unobserved])}


def _fit_checkpoint(task, metrics):
    return metrics["rmse"] <= .15 if task.soft else metrics["accuracy"] >= .90


def _phase(update, update_number, before_examples, after_examples, last_commits):
    """Record evidence and the selected executable mask without changing training."""
    digest = sha256()
    family_stats = {}
    parts = (*update.evidence[0], update.evidence[-1])
    for name, moments in zip(_FAMILIES, parts, strict=True):
        fit = update.entries[name]
        current = np.ldexp(fit.opposing.astype(np.float64), moments.exponent)
        entry_rms = np.ldexp(np.sqrt(moments.squared.astype(np.float64)
                                    / (after_examples - before_examples)), moments.exponent)
        selected = fit.accepted
        support = fit.support[selected]
        last = last_commits.setdefault(name, np.full(selected.shape, -1, dtype=np.int32))
        earlier = last[selected]
        seen = earlier >= 0
        age = after_examples - earlier[seen]
        row = dict(fit.metrics)
        row.update(
            consecutive_reversals=int(np.count_nonzero(earlier == before_examples)),
            first_time_commits=int(np.count_nonzero(~seen)),
            minimum_commit_age_examples=int(age.min()) if age.size else None,
            maximum_commit_age_examples=int(age.max()) if age.size else None,
            mean_commit_age_examples=float(age.mean()) if age.size else None,
            support_at_commit=[float(n) for n in (support.min(), np.median(support), support.max())] if len(support) else [],
            mean_abs_current_sum=float(np.abs(current).mean()),
            mean_example_evidence_rms=float(entry_rms.mean()),
            committed_fit_isolated_gain=float(current[selected].sum() / (after_examples - before_examples)),
        )
        digest.update(np.packbits(selected, axis=None, bitorder="little").tobytes())
        last[selected] = after_examples
        family_stats[name] = row
    return {"update": update_number, "examples": after_examples, "committed_mask_sha256": digest.hexdigest(),
            "committed": sum(v["committed"] for v in family_stats.values()), "families": family_stats}


def _change(old, new, task, indices):
    probabilities, revised = (class_probabilities(f.head.scores) for f in (old, new))
    g = _loss_rows(probabilities, task.targets) - _loss_rows(revised, task.targets)
    move = .5 * np.abs(probabilities - revised).sum(axis=1)
    remaining = np.ones(len(g), dtype=bool)
    remaining[indices] = False
    return {"full_gain": float(g.mean()), "fit_gain": float(g[indices].mean()),
            "other_gain": float(g[remaining].mean()) if remaining.any() else None,
            "full_gain_positive": float(np.maximum(g, 0).mean()),
            "full_gain_negative": float(np.maximum(-g, 0).mean()),
            "loss_after": float(_loss_rows(revised, task.targets).mean()),
            "mean_tv": float(move.mean()), "max_tv": float(move.max()),
            "hidden_change": float(np.mean(old.banks[0].outputs != new.banks[0].outputs)),
            "mean_score_l1": float(np.abs(new.head.scores - old.head.scores).sum(axis=1).mean())}


def _recovery(initial_ce, history):
    rows = [row for exposure in history for row in exposure["trajectory"]]
    before = initial_ce
    results = []
    for index, row in enumerate(rows):
        if row["full_gain"] < -1e-12:
            later = next((item for item in rows[index + 1:] if item["loss_after"] <= before + 1e-12), None)
            results.append({"update": row["update"], "gain": row["full_gain"],
                            "recovery_updates": None if later is None else later["update"] - row["update"],
                            "recovery_examples": None if later is None else later["examples"] - row["examples"]})
        before = row["loss_after"]
    return results


def _checkpoint_path(directory, case, exposure):
    return directory / f"{case.name}-e{exposure:03d}.npz"


def run(case, exposures, checkpoint_dir, *, resume=False, quiet=False):
    """Run fixed-exposure synthetic learning and preserve resumable checkpoints."""
    task = tasks()[case.task]
    observed, unobserved = partition(task, case.regime)
    config = {**asdict(case), "name": case.name}
    dataset = {"domain": task.specification(), "observed": observed.tolist(), "unobserved": unobserved.tolist(),
               "split_seed": _SPLIT_SEED, "order_seed": _ORDER_SEED, "examples_per_exposure": len(task.targets)}
    candidates = checkpoint_dir.glob(f"{case.name}-e*.npz") if resume else ()
    previous = max(candidates, key=lambda p: int(p.stem.rsplit("-e", 1)[1]), default=None)
    updates = examples = edits = 0
    cpu = wall = 0.
    history, last_commits = [], {}
    first_fit = None
    if previous:
        checkpoint = load_checkpoint(previous, configuration=config, dataset=dataset)
        trainer = trainer_for(checkpoint.model, case.threshold, state=checkpoint.state, adaptation=checkpoint.adaptation)
        initial = checkpoint.initial["initial"]
        history = list(checkpoint.history)
        first_fit = checkpoint.initial["first_fit"]
        last_commits = {name: np.array(arr, dtype=np.int32) for name, arr in checkpoint.initial["last_commits"].items()}
        if history:
            last = history[-1]
            updates, examples, edits = (last[key] for key in ("updates", "examples", "committed"))
            cpu, wall = last["training_cpu_seconds"], last["training_wall_seconds"]
    else:
        trainer = trainer_for(initial_model(task, case.width, case.seed), case.threshold, seed=case.seed)
        initial = _domain_metrics(task, trainer.forward(task.inputs).head.scores, observed, unobserved)
        first_fit = 0 if _fit_checkpoint(task, initial["full"]) else None

    def snapshot(exposure):
        path = _checkpoint_path(checkpoint_dir, case, exposure)
        metadata = {"exposure": exposure, "first_fit": first_fit, "initial": initial,
                    "last_commits": {name: arr.tolist() for name, arr in last_commits.items()}}
        save_checkpoint(path, trainer, config, dataset, metadata, history)

    if not previous:
        snapshot(0)
    if len(history) > exposures:
        raise ValueError("checkpoint is past the selected training budget")
    current = trainer.forward(task.inputs)
    for exposure in range(len(history) + 1, exposures + 1):
        trace = []
        for indices in schedule(task, case.regime, exposure):
            clock, start = process_time(), perf_counter()
            update = trainer.step((task.inputs[indices], task.targets[indices]))
            cpu += process_time() - clock
            wall += perf_counter() - start
            updates += 1
            next_examples = examples + len(indices)
            row = _phase(update, updates, examples, next_examples, last_commits)
            examples = next_examples
            edits += row["committed"]
            revised = trainer.forward(task.inputs)
            row.update(_change(current, revised, task, indices))
            row["fit_isolated_sum"] = sum(p["committed_fit_isolated_gain"] for p in row["families"].values())
            row["fit_interaction_residual"] = row["fit_gain"] - row["fit_isolated_sum"]
            row["training_cpu_seconds"] = cpu
            row["committed_total"] = edits
            trace.append(row)
            current = revised
        summary = _domain_metrics(task, current.head.scores, observed, unobserved)
        new_fit = first_fit is None and _fit_checkpoint(task, summary["full"])
        if new_fit:
            first_fit = exposure
        history.append({"exposure": exposure, "examples": examples, "updates": updates, "committed": edits,
                        "training_cpu_seconds": cpu, "training_wall_seconds": wall, **summary, "trajectory": trace})
        if new_fit or exposure in _CHECKS or exposure == exposures:
            snapshot(exposure)
    peak = getrusage(RUSAGE_SELF).ru_maxrss
    if not quiet:
        final = history[-1]["full"]
        message = f"RMSE {final['rmse']:.4f}" if task.soft else f"accuracy {final['accuracy']:.2%}"
        print(f"{case.name} after {exposures} exposures | {message}, count CE {final['count_ce']:.4f}, CPU {cpu:.2f}s",
              flush=True)
    architecture = architecture_summary(trainer.model)
    return {"configuration": config, "architecture": architecture,
            "optimizer_array_bytes": sum(part.nbytes for state in trainer.adaptation.states.values()
                                         for part in (state.signed, state.squared, state.exponent)),
            "initial": initial, "history": history, "first_fit": first_fit,
            "recovery": _recovery(initial["full"]["count_ce"], history),
            "checkpoint": str(_checkpoint_path(checkpoint_dir, case, exposures)),
            "worker_peak_rss_kib": peak}


def _work(options):
    return run(*options[:3], resume=options[3])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", choices=("width", "controls", "continuation", "wide-triangle"), required=True)
    parser.add_argument("--task", choices=tasks(), action="append")
    parser.add_argument("--width", choices=WIDTHS, type=int, action="append")
    parser.add_argument("--seed", choices=SEEDS, type=int, action="append")
    parser.add_argument("--threshold", choices=(2, 4), type=int, action="append")
    parser.add_argument("--regime", choices=("full", "stochastic", "incomplete"), action="append")
    parser.add_argument("--exposures", type=int, default=EXPOSURES)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--checkpoint-dir", required=True, type=Path)
    parser.add_argument("--tasks-dir", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    selected = [condition for condition in cases(args.panel) if all(
        getattr(args, key) is None or getattr(condition, key) in getattr(args, key)
        for key in ("task", "width", "seed", "threshold", "regime"))]
    if not selected or args.exposures < 1 or args.workers < 1:
        parser.error("select at least one condition with positive exposure and worker budgets")
    if args.tasks_dir:
        save_tasks(args.tasks_dir)
    workers = min(args.workers, len(selected))
    jobs = [(case, args.exposures, args.checkpoint_dir, args.resume) for case in selected]
    start = perf_counter()
    if workers == 1:
        runs = [_work(job) for job in jobs]
    else:
        method = "fork" if "fork" in mp.get_all_start_methods() else "spawn"
        with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context(method)) as pool:
            runs = list(pool.map(_work, jobs))
    write_report(args.output, {"protocol": _PLAN, "panel": args.panel, "exposures": args.exposures, "workers": workers,
                               "environment": {"numpy": np.__version__, "python": platform.python_version()},
                               "sweep_wall_seconds": perf_counter() - start, "runs": runs})


if __name__ == "__main__":
    main()
