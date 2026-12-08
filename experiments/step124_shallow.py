"""Read-only utilization, evidence, and threshold assays for shallow LCL."""

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np

from lcl.adaptation import mixer_moments, output_moments, receiving_moments
from lcl.learner import prepare_batch

from .epoch_data import prepare_epochs
from .io import add_data_arguments, write_report
from .step122_checkpoint import load_checkpoint
from .step122_diagnostics import evaluate, probe_update as replay_update, representation
from .step122_learning import _prepared_window
from .step123_diagnostics import _adaptation_fingerprint, closest_threshold


def moment_statistics(moment):
    observed = moment.squared > 0
    exponent = moment.exponent[observed]
    signed = moment.signed[observed]
    mass = np.ldexp(np.abs(signed).astype(np.float64), exponent)
    energy = np.ldexp(np.sqrt(moment.squared[observed].astype(np.float64)), exponent)
    quantiles = (0, .25, .5, .75, .99, 1)
    return {
        "entries": int(observed.size), "addressed_nonzero": int(observed.sum()),
        "cancelled_signed_sum": int(np.count_nonzero(signed == 0)),
        "absolute_signed_sum_quantiles": np.quantile(mass, quantiles).tolist() if mass.size else [],
        "root_squared_sum_quantiles": np.quantile(energy, quantiles).tolist() if energy.size else [],
        "minimum_exponent": int(exponent.min()) if exponent.size else None,
        "maximum_exponent": int(exponent.max()) if exponent.size else None,
        "wide_groups": moment.broad_groups,
    }


def probe_update(trainer, before, update, batch, holdout, *, objective):
    result = replay_update(trainer, before, update, batch, holdout, objective=objective)
    result["evidence_moments"] = {}
    for i, (mixer, receiving) in enumerate(update.evidence[:-1]):
        for name, moment in (("mixer", mixer), ("receiving", receiving)):
            if moment is not None:
                result["evidence_moments"][f"bank{i}.{name}"] = moment_statistics(moment)
    result["evidence_moments"]["head"] = moment_statistics(update.evidence[-1])
    return result


def _utilization(trainer, trace, labels, reference):
    program = trainer.banks[0]
    features = trace.banks[0].outputs
    centered = features.astype(np.float32) - features.mean(axis=0, dtype=np.float32)
    covariance = centered.T @ centered / len(features)
    strength = float(np.trace(covariance))
    covariance_energy = float(np.square(covariance).sum())
    between = 0.0
    for cls in range(trace.head.scores.shape[1]):
        rows = centered[labels == cls]
        if len(rows):
            between += len(rows) / len(centered) * float(np.square(rows.mean(axis=0)).sum())
    head = trainer.head_bits.reshape(trace.head.scores.shape[1], features.shape[1], 2)
    adaptive_head = head[..., 0] != head[..., 1]
    addresses = program.activation.shape[1]
    indices = np.arange(len(program.activation)) * addresses + trace.banks[0].counts
    visits = np.bincount(indices.ravel(), minlength=features.shape[1] * addresses).reshape(-1, addresses) > 0
    adjacent = np.zeros_like(visits)
    adjacent[:, 1:] |= visits[:, :-1]
    adjacent[:, :-1] |= visits[:, 1:]
    changed = program.activation != reference.activation
    transitions = program.activation[:, 1:] != program.activation[:, :-1]
    storage = trainer.adaptation.to_payload(arrays=True)["families"]
    return {
        "head_used_features": int(adaptive_head.any(axis=0).sum()),
        "head_dependent_unary_functions": int(adaptive_head.sum()),
        "linear_participation_dimension": strength**2 / covariance_energy if covariance_energy else 0,
        "variance_explained_by_class_means": between / strength if strength else 0,
        "all_table_transitions": int(transitions.sum()),
        "transitions_between_jointly_visited_neighbors": int((transitions & visits[:, 1:] & visits[:, :-1]).sum()),
        "unvisited_neighbor_changes": int((changed & adjacent & ~visits).sum()),
        "unvisited_far_address_changes": int((changed & ~adjacent & ~visits).sum()),
        "optimizer_arrays_bytes": sum(value.nbytes for row in storage.values() for value in row.values()),
    }


def assay(trainer, initial, fitting, evidence, separate, validation):
    before = trainer.snapshot(), _adaptation_fingerprint(trainer)
    frozen = trainer.forward(fitting[0])
    labels = fitting[1]
    fitting_summary = representation(trainer, fitting, reference_banks=initial.banks)
    summary = _utilization(trainer, frozen, labels, initial.banks[0])
    local = trainer.forward(evidence[0])
    direct = trainer.head.direct(local.head, evidence[1], trainer.objective)
    wish, = trainer.backward_credit(local, trainer.head.backward(local.head, direct))
    local_bank, = local.banks
    moments = {
        "mixer": moment_statistics(mixer_moments(local_bank, wish)),
        "receiving": moment_statistics(receiving_moments(local_bank, wish, trainer.banks[0].activation.shape[1])),
        "head": moment_statistics(output_moments(local.head, direct)),
    }
    table, threshold = closest_threshold(frozen.banks[0].counts, trainer.banks[0].activation)
    banks = (replace(trainer.banks[0], activation=table),)
    threshold_effect = {}
    for name, batches in (("separate_training", (separate,)), ("validation", validation)):
        fitted, replaced = evaluate(trainer, batches), evaluate(trainer, batches, banks=banks)
        threshold_effect[name] = {key: [fitted[key], replaced[key]] for key in ("accuracy", "count_ce", "raw_ce")}
    if (trainer.snapshot(), _adaptation_fingerprint(trainer)) != before:
        raise AssertionError("The shallow assay changed the executable or moments.")
    return {"representation": fitting_summary, "utilization": summary, "first_512_moments": moments,
            "nearest_threshold": {"fit": threshold, "fitted_then_replaced": threshold_effect}}


def main():
    from .step124_learning import Condition, build_for, trainer_for

    parser = argparse.ArgumentParser(description=__doc__)
    add_data_arguments(parser)
    parser.add_argument("--checkpoint", action="append", type=Path, required=True)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    data = prepare_epochs(args.data_dir, batch_size=512, split_seed=42, order_seed=4201, epochs=1,
                          train_limit=2560, download=args.download)
    fitting = _prepared_window(data.train[0], 0, 2048)
    evidence = _prepared_window(data.train[0], 0, 512)
    separate = _prepared_window(data.train[0], 2048, 2560)
    validation = tuple(map(prepare_batch, data.validation))
    rows = []
    for path in args.checkpoint:
        saved = load_checkpoint(path)
        case = Condition(**saved.configuration)
        if case.depth != 1 or case.basis != "point":
            parser.error("checkpoints must be one-bank, point-basis controls")
        initial = trainer_for(case, build_for(case, evidence)[0])
        current = trainer_for(case, saved.model, state=saved.state, adaptation=saved.adaptation)
        rows.append({"configuration": saved.configuration, "checkpoint": str(path), "epochs": len(saved.history),
                     **assay(current, initial, fitting, evidence, separate, validation)})
    write_report(args.output, {"dataset": data.metadata, "runs": rows})


if __name__ == "__main__":
    main()
