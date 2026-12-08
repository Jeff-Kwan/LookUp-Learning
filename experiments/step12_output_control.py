"""Replay one classwise greedy head control on frozen unary readout states."""

import argparse
import os
from pathlib import Path
from time import process_time

if __name__ == "__main__":
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
        os.environ.setdefault(name, "1")

import numpy as np

from lrp.behavior import ce_cases
from lrp.inertia import fit_head
from lrp.learner import prepare_batch
from lrp.unary_head import UnaryHead

from .epoch_data import prepare_epochs
from .io import add_data_arguments, write_report
from .step11_metrics import loss_vector
from .step12_learning import condition_from_checkpoint, trainer_for
from .training_checkpoint import load_training_checkpoint


def classwise_greedy(trace, labels, bits, pressure, eligible, *, threshold):
    """Score ordinary eligible flips with exact within-class CE marginals."""
    classes = trace.scores.shape[1]
    width = trace.features.shape[1]
    edits = np.zeros_like(bits, dtype=np.bool_).reshape(classes, width * 2)
    bits, pressure, eligible = (array.reshape(edits.shape) for array in (bits, pressure, eligible))
    marginals = 0
    for class_id in np.flatnonzero(eligible.any(axis=1)):
        # Every class starts from the same frozen vector of scores.
        scores = trace.scores.copy()
        entries = np.flatnonzero(eligible[class_id])
        rising = ~bits[class_id, entries].astype(np.bool_)
        visits = trace.features[:, entries // 2].T == (entries % 2)[:, None]
        weights = np.ascontiguousarray(visits, dtype=np.float32)
        costs = np.float32(threshold) - pressure[class_id, entries]
        remaining = np.ones(len(entries), dtype=np.bool_)
        while remaining.any():
            zero, one = ce_cases(scores, labels)
            gain = np.where(rising, weights @ zero[:, class_id], -(weights @ one[:, class_id]))
            utility = np.where(remaining, gain - costs, -np.inf)
            marginals += int(np.count_nonzero(remaining))
            index = int(np.argmax(utility))
            if utility[index] <= 0:
                break
            edits[class_id, entries[index]] = True
            scores[:, class_id] += visits[index] if rising[index] else -visits[index].astype(scores.dtype)
            remaining[index] = False
    return edits.reshape(classes * width, 2), marginals


def _effect(trainer, batch, before, bits, evidence, pressure, edits, threshold):
    _, labels = batch
    prior = loss_vector(before.scores, labels)
    tables = np.packbits(bits ^ edits, axis=1, bitorder="little").ravel()
    changed = trainer.head.trace(before.features, tables)
    joint = (prior - loss_vector(changed.scores, labels)).sum().item()
    isolated_classes = []
    replaced = before.scores.copy()
    for c in range(before.scores.shape[1]):
        replaced[:, c] = changed.scores[:, c]
        isolated_classes.append((prior - loss_vector(replaced, labels)).sum().item())
        replaced[:, c] = before.scores[:, c]
    opposing = np.where(bits, -evidence, evidence)
    isolated_contributions = opposing[edits].sum(dtype=np.float64).item() / 32
    remaining_cost = (np.float32(threshold) - pressure[edits]).sum(dtype=np.float64).item() / 32
    return {
        "accepted_entries": int(np.count_nonzero(edits)),
        "initial_class_accuracy": np.mean(before.scores.argmax(axis=1) == labels).item(),
        "resulting_class_accuracy": np.mean(changed.scores.argmax(axis=1) == labels).item(),
        "isolated_contribution_ce_gain": isolated_contributions,
        "exact_isolated_class_ce_gains": isolated_classes,
        "simultaneous_head_ce_gain": joint,
        "per_example_ce_gain": joint / len(prior),
        "remaining_inertia_cost_in_ce_units": remaining_cost,
        "joint_minus_isolated_contributions": joint - isolated_contributions,
        "joint_minus_isolated_classes": joint - sum(isolated_classes),
        "changed_contributions": int(np.count_nonzero(changed.votes != before.votes)),
        "changed_class_scores": int(np.count_nonzero(changed.scores != before.scores)),
    }


def _assay(trainer, batch, separate):
    before = trainer.snapshot()
    if not isinstance(trainer.head, UnaryHead):
        raise ValueError("the frozen control requires a dense unary readout")
    bits, pressure = trainer.head_bits.astype(np.bool_, copy=False), trainer.head_pressure
    trace, separate_trace = trainer.forward(batch[0]), trainer.forward(separate[0])
    direct, separate_direct = trainer.head_direct(trace, batch[1]), trainer.head_direct(separate_trace, separate[1])
    evidence = trainer.head.evidence(trace.head, direct)
    separate_evidence = trainer.head.evidence(separate_trace.head, separate_direct)
    start = process_time()
    ordinary = fit_head(bits, evidence, pressure, threshold=trainer.threshold)
    ordinary_cpu = process_time() - start
    start = process_time()
    greedy, marginals = classwise_greedy(trace.head, batch[1], bits, pressure, ordinary.eligible,
                                        threshold=trainer.threshold)
    greedy_cpu = process_time() - start
    measurements = {}
    for policy, chosen, cpu in (("ordinary", ordinary.accepted, ordinary_cpu), ("classwise", greedy, greedy_cpu)):
        measurements[policy] = {
            "synthesis": _effect(trainer, batch, trace.head, bits, evidence, pressure, chosen, trainer.threshold),
            "separate": _effect(trainer, separate, separate_trace.head, bits, separate_evidence,
                                pressure, chosen, trainer.threshold),
            "selection_cpu_seconds": cpu,
            "entries": np.argwhere(chosen).tolist(),
        }
    if trainer.snapshot() != before:
        raise AssertionError("frozen output analysis mutated the executable or its ordinary pressure")
    per_class = ordinary.eligible.reshape(trainer.model.classes, -1).sum(axis=1)
    return {
        "eligible_entries": int(np.count_nonzero(ordinary.eligible)),
        "eligible_by_class": per_class.tolist(),
        "greedy_marginals": marginals,
        "cases": measurements,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_data_arguments(parser)
    parser.add_argument("--early-checkpoint", type=Path, required=True)
    parser.add_argument("--late-checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    data = prepare_epochs(args.data_dir, batch_size=512, split_seed=42, order_seed=4201,
                          epochs=5, download=args.download)
    checkpoints = {}
    fixed = tuple(map(prepare_batch, data.train[0][:9]))
    matched = []
    for label, path in (("early", args.early_checkpoint), ("late", args.late_checkpoint)):
        cp = load_training_checkpoint(path, dataset=data.metadata)
        condition = condition_from_checkpoint(cp.configuration)
        checkpoints[label] = (cp, condition)
        trainer = trainer_for(condition, cp.model, cp.state, cp.optimizer_memory)
        for i in range(4):
            matched.append({
                "label": label, "checkpoint": str(path), "completed_epochs": cp.completed_epochs,
                "train_order_seed": 4201, "synthesis_batch": i + 1, "separate_batch": i + 5,
                **_assay(trainer, fixed[i], fixed[i + 4]),
            })
    # Replay the recorded largest sampled deterioration in the ordinary
    # dense-fixed trajectory. This selected case is diagnostic, not a
    # representative estimate of either policy's behavior.
    early, condition = checkpoints["early"]
    late, late_condition = checkpoints["late"]
    if (condition != late_condition or condition.name != "dense-fixed-42"
            or early.completed_epochs != 1 or late.completed_epochs != 5):
        parser.error("expected the epoch-1 and epoch-5 dense-fixed seed-42 checkpoints")
    replay = trainer_for(condition, early.model, early.state)
    for batch in (*data.train[1], *data.train[2][:26]):
        replay.step(prepare_batch(batch))
    stress = {
        "checkpoint": str(args.early_checkpoint), "replayed_updates": 134, "train_order_seed": 4203,
        "synthesis_batch": 27, "separate_order_seed": 4201, "separate_batch": 9,
        **_assay(replay, prepare_batch(data.train[2][26]), fixed[8]),
    }
    write_report(args.output, {"dataset": data.metadata, "matched": matched, "selected_stress": stress})


if __name__ == "__main__":
    main()
