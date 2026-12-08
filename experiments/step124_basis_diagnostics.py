"""Read-only intervention and structure measurements for Boolean receiving bases."""

import argparse
from dataclasses import asdict, replace
from hashlib import sha256
from pathlib import Path

import numpy as np

from lcl.adaptation import deterministic_eligibility, mixer_moments, receiving_moments
from lcl.receiving_basis import BASIS_NAMES, receiving_basis

from .epoch_data import prepare_epochs
from .io import add_data_arguments, write_report
from .step122_checkpoint import load_checkpoint
from .step122_diagnostics import _edit, probe_update, representation
from .step122_learning import _prepared_window
from .step123_diagnostics import _adaptation_fingerprint, restorations


def _visits(counts, width, size):
    indices = counts.astype(np.intp) + size * np.arange(width)
    return np.bincount(indices.ravel(), minlength=width * size).reshape(width, size)


def basis_representation(trainer, batch, *, reference_banks=None):
    report = representation(trainer, batch, reference_banks=reference_banks)
    frozen = trainer.forward(batch[0])
    name = getattr(trainer, "basis", "point")
    for bank, trace, row in zip(trainer.banks, frozen.banks, report["banks"], strict=True):
        width, size = bank.activation.shape
        basis = receiving_basis(name, size)
        visits = _visits(trace.counts, width, size)
        active = basis.encode(bank.activation)
        occupied = visits > 0
        reaches_fitting_counts = basis.sum_predicates(occupied.astype(np.intp)) > 0
        neighbor = occupied[:, 1:] | occupied[:, :-1]
        neighboring_transitions = (bank.activation[:, 1:] != bank.activation[:, :-1]) & neighbor
        row["receiving_basis"] = {
            "name": name,
            "active_coefficients": int(active.sum()),
            "active_coefficients_by_index": active.sum(axis=0).tolist(),
            "active_coefficients_intersecting_visited_counts": int(np.count_nonzero(active & reaches_fitting_counts)),
            "transitions_at_or_next_to_visited_counts": int(neighboring_transitions.sum()),
        }
    return report


def _local(trace, wishes, table, cover):
    width, size = table.shape
    visits = _visits(trace.counts, width, size)
    receivers = np.arange(width)
    multiplicity = cover[receivers, trace.counts]
    opposition = wishes * (1 - 2 * table[receivers, trace.counts].astype(np.int8))
    direction = getattr(trace, "receiving_direction", None)
    if direction is not None:
        opposition = opposition * direction
    toggled = multiplicity % 2 != 0
    touches = multiplicity > 0
    changed = cover % 2 != 0
    return {
        "examples": len(trace.counts),
        "prediction_sites": multiplicity.size,
        "coefficient_example_incidences": int(multiplicity.sum()),
        "example_sites_touched": int(np.count_nonzero(touches)),
        "overlapping_example_sites": int(np.count_nonzero(multiplicity > 1)),
        "pairwise_overlaps": int(np.sum(multiplicity * (multiplicity - 1) // 2)),
        "cancelled_example_sites": int(np.count_nonzero(touches & ~toggled)),
        "cancelled_example_incidences": int(multiplicity.sum() - toggled.sum()),
        "changed_example_sites": int(toggled.sum()),
        "isolated_sum": float(np.sum(opposition * multiplicity, dtype=np.float64)),
        "joint_gain": float(np.sum(opposition[toggled], dtype=np.float64)),
        "changed_lut_entries": int(changed.sum()),
        "changed_unvisited_lut_entries": int(np.count_nonzero(changed & (visits == 0))),
    }


def probe_basis_update(trainer, before, update, batch, holdout, *, objective):
    """Replay coefficient edits and measure their overlap in frozen LUT coordinates."""
    name = getattr(trainer, "basis", "point")
    bases = [receiving_basis(name, bank.activation.shape[1]) for bank in before[0]]
    families = {key: (fit.accepted, fit.eligible) for key, fit in update.entries.items()}

    def edit(base, masks):
        decoded = {}
        for key, mask in masks.items():
            receiver, _, kind = key.partition(".")
            decoded[key] = bases[int(receiver[4:])].decode(mask) if kind == "receiving" else mask
        return _edit(base, decoded)

    report = probe_update(trainer, before, update, batch, holdout, objective=objective, families=families, edit=edit)
    local = {}
    inputs, labels = holdout
    separate = trainer.forward(inputs[:64], banks=before[0], head_bits=before[1])
    direct = trainer.head.direct(separate.head, labels[:64], objective=objective)
    separate_wishes = trainer.backward_credit(separate, trainer.head.backward(separate.head, direct))
    for key, (accepted, eligible) in families.items():
        if not key.endswith(".receiving"):
            continue
        bank = int(key.split(".")[0][4:])
        table = before[0][bank].activation
        cover = bases[bank].coverage(accepted)
        local[key] = {
            "committed_coefficients": int(accepted.sum()),
            "eligible_coefficients": int(eligible.sum()),
            "update_batch": _local(update.forward.banks[bank], update.fitting[bank], table, cover),
            "holdout_batch": _local(separate.banks[bank], separate_wishes[bank], table, cover),
        }
        if not np.array_equal(table ^ (cover % 2 != 0), trainer.banks[bank].activation):
            raise AssertionError("the XOR of all committed predicates must equal the published LUT change")
    report["receiving_predicate_replay"] = local
    return report


def _physical(moments):
    exponent = moments.exponent.astype(np.int32)
    return (np.ldexp(moments.signed.astype(np.float64), exponent),
            np.ldexp(moments.squared.astype(np.float64), 2 * exponent))


def _fingerprint(*arrays):
    digest = sha256()
    for array in arrays:
        digest.update(repr((array.shape, array.dtype.str)).encode())
        digest.update(array.tobytes())
    return digest.hexdigest()


def _eligible_signatures(basis, counts, eligible):
    """Group supported masks by their effect on each receiver's visited domain."""
    # This diagnostic uses a count-domain matrix. The training kernels
    # never materialize it or an example-by-coefficient matrix.
    predicates = basis.decode(np.eye(basis.size, dtype=np.bool_))
    distinct, even = 0, 0
    for addressed, selected in zip(counts.T, eligible, strict=True):
        candidates = np.flatnonzero(selected)
        signatures = predicates[np.ix_(candidates, np.unique(addressed))]
        packed = np.packbits(signatures, axis=1)
        _, multiplicities = np.unique(packed, axis=0, return_counts=True)
        distinct += len(multiplicities)
        even += int(np.count_nonzero(multiplicities % 2 == 0))
    return {"distinct_within_receivers": distinct, "even_multiplicity": even,
            "odd_multiplicity": distinct - even}


def _matched_evidence(trainer, batch):
    before = trainer.snapshot(), _adaptation_fingerprint(trainer)
    inputs, labels = batch
    frozen = trainer.forward(inputs)
    direct = trainer.head.direct(frozen.head, labels, objective=trainer.objective)
    wishes, = trainer.backward_credit(frozen, trainer.head.backward(frozen.head, direct))
    trace, = frozen.banks
    bank, = trainer.banks
    mixer = mixer_moments(trace, wishes)
    name = getattr(trainer, "basis", "point")
    basis = receiving_basis(name, bank.activation.shape[1])
    receiving = basis.opposing_moments(trace.counts, wishes, bank.activation)
    # Construct a separate unopposed per-address history on this single frozen
    # circuit, then apply the decoded polarity and each coefficient's mask.
    point_first, point_second = _physical(receiving_moments(trace, wishes, bank.activation.shape[1]))
    reconstructed_first = basis.sum_predicates(point_first * (1 - 2 * bank.activation.astype(np.int8)))
    reconstructed_second = basis.sum_predicates(point_second)
    first, second = _physical(receiving)
    eligible = deterministic_eligibility(receiving, trainer.threshold, receiving.signed > 0)
    if (trainer.snapshot(), _adaptation_fingerprint(trainer)) != before:
        raise AssertionError("the frozen initialization assay changed model or optimizer state")
    return {
        "matched_fingerprints": {
            "decoded_tables": _fingerprint(bank.activation),
            "outputs_and_scores": _fingerprint(trace.outputs, frozen.head.scores),
            "counts": _fingerprint(trace.counts),
            "source_sensitivities": _fingerprint(trace.d0, trace.d1, trace.u0, trace.u1),
            "wishes": _fingerprint(wishes),
            "mixer_evidence": _fingerprint(mixer.signed, mixer.squared, mixer.exponent),
        },
        "coefficient_evidence": {
            "encoded_coefficients": int(np.count_nonzero(basis.encode(bank.activation))),
            "coefficient_moments_fingerprint": _fingerprint(receiving.signed, receiving.squared, receiving.exponent),
            "present_evidence": int(np.count_nonzero(receiving.squared)),
            "eligible_with_fresh_history": int(np.count_nonzero(eligible)),
            "eligible_signatures_on_occupied_addresses": _eligible_signatures(basis, trace.counts, eligible),
            "shared_address_history_max_first_abs_delta": float(np.max(np.abs(first - reconstructed_first))),
            "shared_address_history_max_second_abs_delta": float(np.max(np.abs(second - reconstructed_second))),
        },
    }


def interaction_fixtures():
    """Return exact integer checks for overlapping masks and shared history."""
    basis = receiving_basis("algebraic", 4)
    selected = np.array([False, True, True, False])
    coverage = basis.coverage(selected)
    doubled = coverage == 2
    toggled = basis.decode(selected)
    outcomes = {}
    for name, opposition in (("beneficial", [0, 32, 32, -16]), ("destructive", [0, -16, -16, 32])):
        e = np.asarray(opposition)
        isolated = basis.sum_predicates(e)[selected]
        # Weights are ±1 on |e| individual examples. Q therefore sums |e|.
        squared = basis.sum_predicates(np.abs(e))[selected]
        supported = (isolated > 0) & (np.square(isolated) >= 4 * squared)
        joint = int(e[toggled].sum())
        corrected = int(isolated.sum() - 2 * e[doubled].sum())
        if not supported.all() or joint != corrected:
            raise AssertionError("overlap fixture must have two individually supported edits and exact XOR")
        outcomes[name] = {"isolated": isolated.tolist(), "joint": joint, "closed_form": corrected}
    threshold = receiving_basis("threshold", 4)
    selected = np.array([True, True, False, False])
    occupied = 3
    identical = threshold.coverage(selected)[occupied] == 2 and not threshold.decode(selected)[occupied]
    if not identical:
        raise AssertionError("two identical predicates on the occupied count must toggle it zero times")
    raw_history, squared_history = np.array([0, 0, 0, 8]), np.array([0, 0, 0, 8])
    fixed_first = threshold.sum_predicates(raw_history)
    fixed_second = threshold.sum_predicates(squared_history)
    historical_after_independent_reset = fixed_first.copy()
    historical_after_independent_reset[0] = 0
    return {
        "interactions": outcomes,
        "identical_predicates": {"occupied_address": occupied, "same_observed_mask": True,
                                  "individually_supported_H2": bool(fixed_first[0] ** 2 >= 4 * fixed_second[0]),
                                  "joint_toggles_occupied_address": False},
        "shared_history": {
            "frozen_first": fixed_first.tolist(), "frozen_second": fixed_second.tolist(),
            "coefficient_first_after_one_independent_reset": historical_after_independent_reset.tolist(),
            "reconstructed_first_after_executable_change": threshold.sum_predicates(-raw_history).tolist(),
            "original_first_before_executable_change": fixed_first.tolist(),
        },
    }


def main():
    from lcl.learner import prepare_batch
    from .step124_learning import Condition, build_for, catalog, trainer_for

    parser = argparse.ArgumentParser(description=__doc__)
    add_data_arguments(parser)
    parser.add_argument("--checkpoint", type=Path, action="append", default=[])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    point = catalog()["shallow128"]
    data = prepare_epochs(args.data_dir, batch_size=point.batch, split_seed=42, order_seed=4201,
                          epochs=1, train_limit=2560, download=args.download)
    initial = _prepared_window(data.train[0], 0, 512)
    fitting = _prepared_window(data.train[0], 0, 2048)
    independent = _prepared_window(data.train[0], 2048, 2560)
    validation = tuple(map(prepare_batch, data.validation))
    model, _ = build_for(point, initial)
    initialization = {name: _matched_evidence(trainer_for(replace(point, basis=name), model), initial)
                      for name in BASIS_NAMES}
    anchor = initialization["point"]["matched_fingerprints"]
    if any(row["matched_fingerprints"] != anchor for row in initialization.values()):
        raise AssertionError("the matched initialization must share executable, wishes, and mixer evidence")
    endpoints = []
    for path in args.checkpoint:
        saved = load_checkpoint(path)
        config = Condition(**saved.configuration)
        trainer = trainer_for(config, saved.model, state=saved.state, adaptation=saved.adaptation)
        model, _ = build_for(config, initial)
        endpoints.append({
            "checkpoint": str(path), "configuration": asdict(config), "epoch": len(saved.history),
            "representation": basis_representation(trainer, fitting),
            "restoration": restorations(trainer, model, fitting, (independent,), validation),
        })
    write_report(args.output, {"dataset": data.metadata, "matched_initial_examples": len(initial[1]),
                               "initialization": initialization, "frozen_fixtures": interaction_fixtures(),
                               "endpoints": endpoints})


if __name__ == "__main__":
    main()
