"""Compare historical LUT evidence on matched frozen MNIST observations."""

import argparse
from dataclasses import replace
from hashlib import sha256
from pathlib import Path

import numpy as np

from lrp.inertia import fit_head
from lrp.kernels import activation_evidence
from lrp.learner import prepare_batch
from lrp.statistical import StatisticalState, fit_statistical

from .epoch_data import prepare_epochs
from .io import add_data_arguments, write_report
from .step11_metrics import loss_vector
from .step12_learning import build_for, catalog, condition_from_checkpoint, trainer_for
from .training_checkpoint import load_training_checkpoint


def supervised_fixtures():
    """Use explicit count targets and bounded per-example wishes on all addresses."""
    targets = {
        "threshold": (0, 0, 0, 0, 1, 1, 1),
        "interval": (0, 0, 1, 1, 1, 0, 0),
        "parity": (0, 1, 0, 1, 0, 1, 0),
        "nonmonotonic": (1, 0, 0, 1, 1, 0, 1),
    }
    cases = []
    for name, target in targets.items():
        expected = np.asarray(target, dtype=np.float32)
        initial = np.arange(expected.size)[None, :] >= 3
        for repeat in (1, 64):
            counts = np.repeat(np.arange(expected.size), repeat).astype(np.int32)[:, None]
            wish = np.repeat((2 * expected - 1) / 8, repeat)[:, None]
            evidence = activation_evidence(counts, wish, expected.size)
            state = StatisticalState.zeros(initial.shape)
            ordinary_bits = statistical_bits = initial
            pressure = np.zeros_like(state.signed)
            ordinary_history = []
            statistical_history = []
            for _ in range(4):
                ordinary = fit_head(ordinary_bits, evidence, pressure, threshold=32)
                statistical = fit_statistical(statistical_bits, evidence, state)
                ordinary_bits, pressure = ordinary.bits, ordinary.pressure
                statistical_bits, state = statistical.bits, statistical.state
                ordinary_history.append(ordinary_bits[0].astype(np.uint8).tolist())
                statistical_history.append(statistical_bits[0].astype(np.uint8).tolist())
            cases.append({
                "target_family": name, "target": list(target), "initial": initial[0].astype(np.uint8).tolist(),
                "examples_per_address_per_batch": repeat, "absolute_wish_per_example": 0.125,
                "absolute_aggregate_evidence": repeat / 8,
                "ordinary": ordinary_history, "statistical": statistical_history,
            })
    return cases


def _observe(trainer, batches):
    for inputs, labels in batches:
        frozen = trainer.forward(inputs)
        head_evidence = trainer.head_direct(frozen, labels)
        wishes, _, _ = trainer.backward_credit(frozen, head_evidence)
        counts = frozen.banks[0].counts
        activation = trainer.banks[0].activation
        yield counts, wishes[0], activation_evidence(counts, wishes[0], activation.shape[1])


def _effect(trainer, batch, before, after):
    inputs, labels = batch
    bank, = trainer.banks
    reference = trainer.forward(inputs, banks=(replace(bank, activation=before),))
    updated = trainer.forward(inputs, banks=(replace(bank, activation=after),))
    ref_scores, scores = reference.head.scores, updated.head.scores
    old_ce, new_ce = loss_vector(ref_scores, labels), loss_vector(scores, labels)
    return {
        "mean_ce_gain": (old_ce - new_ce).mean().item(),
        "accuracy_change": ((scores.argmax(axis=1) == labels).mean()
                            - (ref_scores.argmax(axis=1) == labels).mean()).item(),
        "receiver_output_changes": int(np.count_nonzero(reference.banks[0].outputs != updated.banks[0].outputs)),
        "different_class_scores": int(np.count_nonzero(ref_scores != scores)),
    }


def _sweep(trainer, batches, common, policy, scale):
    bits = trainer.banks[0].activation
    state = StatisticalState.zeros(bits.shape)
    pressure = np.zeros_like(state.signed)
    rows = []
    for n, (counts, wishes, initial_evidence) in enumerate(common, 1):
        evidence = initial_evidence * np.float32(scale)
        if policy == "statistical":
            proposed = fit_statistical(bits, evidence, state)
            state = proposed.state
        else:
            proposed = fit_head(bits, evidence, pressure, threshold=32)
            pressure = proposed.pressure
        edits = proposed.accepted
        selected = np.flatnonzero(edits).tolist()
        row = {
            "batch": n, "selected_flat_entries": selected,
            "entry_evidence_magnitude": float(np.abs(evidence).sum(dtype=np.float64)),
            "optimizer": proposed.metrics,
        }
        if selected:
            receiver = np.arange(bits.shape[0])
            old = bits[receiver, counts].astype(np.int8)
            new = proposed.bits[receiver, counts].astype(np.int8)
            row.update({
                "unscaled_frozen_local_gain": (wishes * (new - old)).sum(dtype=np.float64).item(),
                "synthesis": _effect(trainer, batches[n - 1], bits, proposed.bits),
                "next": _effect(trainer, batches[n], bits, proposed.bits),
            })
        rows.append(row)
        bits = proposed.bits
    return {
        "policy": policy, "evidence_scale": scale, "observations": rows,
        "first_commit": next((r["batch"] for r in rows if r["selected_flat_entries"]), None),
        "total_commitments": sum(len(r["selected_flat_entries"]) for r in rows),
        "changed_activation_entries": int(np.count_nonzero(bits != trainer.banks[0].activation)),
        "final_activation_sha256": sha256(np.packbits(bits).tobytes()).hexdigest(),
    }


def assess(trainer, batches, provenance):
    """Freeze supplied evidence and executable outside the tested receiving bits."""
    if len(trainer.banks) != 1 or trainer.model.metadata.get("output_head") != "dense-unary":
        raise ValueError("the frozen history probe expects a single bank and dense unary readout")
    snapshot = trainer.snapshot()
    common = tuple(_observe(trainer, batches[:-1]))
    cases = [
        _sweep(trainer, batches, common, policy, scale)
        for policy in ("ordinary", "statistical") for scale in (0.25, 1.0, 4.0)
    ]
    normalized = [case for case in cases if case["policy"] == "statistical"]
    commitments = [[row["selected_flat_entries"] for row in case["observations"]] for case in normalized]
    if trainer.snapshot() != snapshot:
        raise AssertionError("frozen evidence assay modified the fitted learner")
    return {
        "provenance": provenance,
        "statistical_scale_invariant_commitments": commitments[0] == commitments[1] == commitments[2],
        "cases": cases,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_data_arguments(parser)
    parser.add_argument("--batches", default=16, type=int, help="synthesis observations, with one extra replay batch")
    parser.add_argument("--checkpoint", action="append", type=Path, default=[])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not 1 <= args.batches <= 106:
        parser.error("the frozen assay requires between 1 and 106 full batches")
    data = prepare_epochs(
        args.data_dir, batch_size=512, split_seed=42, order_seed=4201, epochs=1, download=args.download,
        train_limit=(args.batches + 1) * 512, validation_limit=1,
    )
    batches = tuple(map(prepare_batch, data.train[0]))
    initial = catalog()["dense-lut"]
    assays = [assess(trainer_for(initial, build_for(initial)), batches, {"model": "initial", "seed": initial.seed})]
    for path in args.checkpoint:
        saved = load_training_checkpoint(path)
        condition = condition_from_checkpoint(saved.configuration)
        trainer = trainer_for(condition, saved.model, saved.state, saved.optimizer_memory)
        assays.append(assess(trainer, batches, {
            "checkpoint": str(path), "configuration": saved.configuration, "epoch": saved.completed_epochs,
        }))
    write_report(args.output, {"dataset": data.metadata, "assays": assays, "supervised": supervised_fixtures()})


if __name__ == "__main__":
    main()
