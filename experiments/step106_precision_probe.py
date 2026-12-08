"""Read-only MNIST comparison of Q16 and float64 on matched frozen executables."""

import argparse
from decimal import Decimal, localcontext
from os import environ
from pathlib import Path
from statistics import median
from time import process_time

import numpy as np

from lrp.credit105 import propagate_graded
from lrp.credit106 import ArrayHead, dense_backward, direct_ce, fit_credit
from lrp.dense import DenseReceiver
from lrp.dense_architecture import build_dense_classifier
from lrp.graded_credit import AGREEMENT_SCALE, weight_at, weighted_entry_evidence
from lrp.kernels106 import activation_evidence, dense_bank, mixer_evidence, pack_columns, unpack_columns
from lrp.lut import _eval_lut
from lrp.objectives import classification_scores
from lrp.objectives105 import direct_supervision
from lrp.optimization import initialize_state
from lrp.program import forward

from .epoch_data import prepare_epochs
from .mnist import write_report
from .training_checkpoint import load_training_checkpoint


ORDINARY_ROUNDING_HALF = 0.5 / AGREEMENT_SCALE
COMPARISON_ATOL = 5e-14
SNAPSHOTS = {
    "initial_single_stage": (32,),
    "initial_two_stage": (32, 32),
    "mixer_epoch1": "epoch1/dense-ce-mixer-top-one-42.json.gz",
    "mixer_epoch5": "epoch5/dense-ce-mixer-top-one-42.json.gz",
    "conditional_epoch5": "epoch5/dense-ce-full-top-one-conditional-42.json.gz",
    "two_stage_epoch1": "epoch1/dense2-ce-full-42.json.gz",
}


def _stack(model, inputs):
    cells, values = model.program.cells, inputs
    start = 0
    banks = []
    for width in model.hidden_widths:
        bank = dense_bank(cells[start:start + width], values)
        banks.append(bank)
        values = bank.outputs
        start += width
    votes = cells[start:]
    end = model.program.n_inputs + start
    head = ArrayHead(votes, tuple(range(end - model.hidden_widths[-1], end)), model.classes, model.votes_per_class)
    tables = tuple(cell.table for cell in votes)
    return banks, head, tables, head.trace(values, tables)


def _fitted_banks(banks, head, trace, direct, *, fixed, mode):
    raw, mass = head.backward(trace, direct)
    result = []
    for bank in reversed(banks):
        fitted = fit_credit(raw, mass, fixed=fixed)
        result.append(fitted)
        if bank is not banks[0]:
            raw, mass = (dense_backward(bank, raw, mass) if mode == "full" else dense_backward(bank, fitted))
    return list(reversed(result))


def _differences(estimate, reference):
    error = np.abs(estimate - reference)
    opposing = ((estimate < 0) & (reference > 0)) | ((estimate > 0) & (reference < 0))
    well_separated = (np.abs(estimate) > 1e-12) & (np.abs(reference) > 1e-12)
    return {
        "positions": int(estimate.size),
        "max_abs_difference": float(error.max()),
        "mean_abs_difference": float(error.mean()),
        "estimate_mean_abs": float(np.abs(estimate).mean()),
        "reference_mean_abs": float(np.abs(reference).mean()),
        "estimate_nonzero": int(np.count_nonzero(estimate)),
        "reference_nonzero": int(np.count_nonzero(reference)),
        "reference_nonzero_estimate_zero": int(np.count_nonzero((estimate == 0) & (reference != 0))),
        "estimate_nonzero_reference_zero": int(np.count_nonzero((estimate != 0) & (reference == 0))),
        "opposing_nonzero_signs": int(np.count_nonzero(opposing)),
        "opposing_signs_both_above_1e_12": int(np.count_nonzero(opposing & well_separated)),
        "reference_mean_abs_among_opposing_signs": float(np.abs(reference[opposing]).mean())
        if opposing.any() else None,
        "reference_at_most_q16_half_bin": int(np.count_nonzero(np.abs(reference) <= ORDINARY_ROUNDING_HALF)),
        "reference_near_zero_1e_12": int(np.count_nonzero(np.abs(reference) <= 1e-12)),
    }


def _scalar_cell(cell, signals):
    if isinstance(cell, DenseReceiver):
        count = sum((cell.mixer >> (2 * i + signals[source])) & 1 for i, source in enumerate(cell.sources))
        return (cell.activation >> count) & 1
    address = sum(signals[source] << i for i, source in enumerate(cell.sources))
    return (cell.table >> address) & 1


def _decimal_rows(model, inputs, labels, mode):
    """Differentiate exact finite losses by independently forcing each distinct source."""
    program = model.program
    begin = program.n_inputs
    vote_start = program.outputs[0]
    k = model.votes_per_class
    result = []
    with localcontext() as ctx:
        ctx.prec = 52
        beta = Decimal(1) / 32
        exponent = {score: (score * beta).exp() for score in range(-1, k + 2)}
        for example, label in zip(inputs, labels, strict=True):
            trace = list(map(int, example))
            for cell in program.cells:
                trace.append(_scalar_cell(cell, trace))
            scores = [
                sum(trace[vote_start + population * k:vote_start + (population + 1) * k])
                for population in range(model.classes)
            ]
            cases = {}
            raw = [Decimal(0)] * len(trace)
            mass = [0] * len(trace)
            fitted = raw.copy()
            for vote, value in enumerate(trace[vote_start:]):
                population = vote // k
                key = population, value
                if key not in cases:
                    zero, one = scores.copy(), scores.copy()
                    zero[population] -= value
                    one[population] += 1 - value
                    loss0 = sum(exponent[score] for score in zero).ln() - zero[label] * beta
                    loss1 = sum(exponent[score] for score in one).ln() - one[label] * beta
                    cases[key] = (loss0 - loss1) / beta
                raw[vote_start + vote] = cases[key]
                mass[vote_start + vote] = 1
            for signal in range(len(trace) - 1, begin - 1, -1):
                fitted[signal] = raw[signal] / mass[signal] if mass[signal] else Decimal(0)
                cell = program.cells[signal - begin]
                for source in dict.fromkeys(cell.sources):
                    if source < begin:
                        continue
                    original = trace[source]
                    trace[source] = 0
                    low = _scalar_cell(cell, trace)
                    trace[source] = 1
                    high = _scalar_cell(cell, trace)
                    trace[source] = original
                    sensitivity = high - low
                    raw[source] += sensitivity * (fitted[signal] if mode == "bounded" else raw[signal])
                    mass[source] += abs(sensitivity) * (1 if mode == "bounded" else mass[signal])
            result.append([float(value) for value in fitted[begin:]])
    return np.asarray(result)


def _entry_families(model, state, banks, head, trace, direct, fitted):
    pressure = dict(zip(model.program.trainable_signals, state.pressures, strict=True))
    entries = {"mixer": [], "activation": [], "head": []}
    start = model.program.n_inputs
    for bank, weights in zip(banks, fitted, strict=True):
        cells = model.program.cells[start - model.program.n_inputs:start - model.program.n_inputs + bank.u0.shape[0]]
        mix = mixer_evidence(bank.inputs, bank.u0, bank.u1, bank.d0, bank.d1, weights)
        act = activation_evidence(bank.counts, weights, bank.tables.shape[1])
        for index, cell in enumerate(cells):
            offset = 0
            if cell.train_mixer:
                bits = np.column_stack((bank.u0[index], bank.u1[index])).ravel()
                old = pressure[start + index][:cell.mixer_bits]
                entries["mixer"].append((bits, np.asarray(old), mix[index].ravel()))
                offset = cell.mixer_bits
            if cell.train_activation:
                old = pressure[start + index][offset:]
                entries["activation"].append((bank.tables[index], np.asarray(old), act[index]))
        start += len(cells)
    votes = head.evidence(trace, direct)
    for index, word in enumerate(trace.tables):
        bits = (word >> np.arange(8)) & 1
        entries["head"].append((bits, np.asarray(pressure[start + index]), votes[index]))
    return {
        family: tuple(np.concatenate(columns) for columns in zip(*rows, strict=True))
        for family, rows in entries.items() if rows
    }


def _thresholds(fixed, floating):
    bits, q_pressure, q_evidence = fixed
    f_bits, f_pressure, f_evidence = floating
    np.testing.assert_array_equal(bits, f_bits)
    np.testing.assert_array_equal(q_pressure, f_pressure)
    old = q_pressure / AGREEMENT_SCALE
    q_evidence = q_evidence / AGREEMENT_SCALE
    q_next = np.maximum(0, old + np.where(bits, -q_evidence, q_evidence))
    f_next = np.maximum(0, old + np.where(bits, -f_evidence, f_evidence))
    q, f = q_next >= 32, f_next >= 32
    return {
        "evidence": _differences(q_evidence, f_evidence),
        "provisional_pressure": _differences(q_next, f_next),
        "old_pressure_nonzero": int(np.count_nonzero(old)),
        "old_pressure_at_least_31": int(np.count_nonzero(old >= 31)),
        "q16_eligible": int(np.count_nonzero(q)),
        "float64_eligible": int(np.count_nonzero(f)),
        "only_q16_eligible": int(np.count_nonzero(q & ~f)),
        "only_float64_eligible": int(np.count_nonzero(f & ~q)),
        "q16_exactly_at_threshold": int(np.count_nonzero(q_next == 32)),
        "float64_exactly_at_threshold": int(np.count_nonzero(f_next == 32)),
    }


def _time_ms(function, repeats=5):
    function()
    readings = []
    for _ in range(repeats):
        started = process_time()
        function()
        readings.append(1000 * (process_time() - started))
    return readings


def _frozen_case(model, state, packed_inputs, labels, scalar_rows):
    rows = len(labels)
    begin = model.program.n_inputs
    inputs = unpack_columns(packed_inputs, rows)
    banks, head, tables, trace = _stack(model, inputs)
    packed = forward(model.program, packed_inputs, rows)
    assert pack_columns(np.column_stack([bank.outputs for bank in banks] + [trace.votes])) == packed[begin:]
    packed_scores = classification_scores(model, packed, rows)
    q_packed, support = direct_supervision(
        model, packed, labels, rows, objective="cross_entropy", scores=packed_scores,
    )
    q_direct = direct_ce(trace.scores, labels, trace.votes, fixed=True)
    f_direct = direct_ce(trace.scores, labels, trace.votes, fixed=False)
    np.testing.assert_array_equal(q_direct, np.array([[weight_at(w, row) for w in q_packed] for row in range(rows)]))
    result = {"direct_q16_vs_float64": _differences(q_direct / AGREEMENT_SCALE, f_direct), "by_mode": {}}
    fixed_by_mode, float_by_mode = {}, {}
    for mode in ("full", "bounded"):
        reference = propagate_graded(
            model.program, packed, q_packed, support, rows, mode=mode, propagate_inputs=False,
        )
        q_fit = _fitted_banks(banks, head, trace, q_direct, fixed=True, mode=mode)
        f_fit = _fitted_banks(banks, head, trace, f_direct, fixed=False, mode=mode)
        fixed_by_mode[mode], float_by_mode[mode] = np.column_stack(q_fit), np.column_stack(f_fit)
        expected = [
            [weight_at(w, row) for w in reference.weights[begin:model.program.outputs[0]]]
            for row in range(rows)
        ]
        np.testing.assert_array_equal(fixed_by_mode[mode], expected)
        decimal = _decimal_rows(model, inputs[:scalar_rows], labels[:scalar_rows], mode)
        float_then_votes = np.column_stack((*[fit[:scalar_rows] for fit in f_fit], f_direct[:scalar_rows]))
        np.testing.assert_allclose(float_then_votes, decimal, rtol=0, atol=COMPARISON_ATOL)
        pf = _entry_families(model, state, banks, head, trace, q_direct, q_fit)
        pp = _entry_families(model, state, banks, head, trace, f_direct, f_fit)
        result["by_mode"][mode] = {
            "exact_packed_q16": True,
            "float64_max_absolute_decimal_error": float(np.abs(float_then_votes - decimal).max()),
            "by_dense_bank": [_differences(q / AGREEMENT_SCALE, f) for q, f in zip(q_fit, f_fit, strict=True)],
            "optimizer_families": {family: _thresholds(raw, pp[family]) for family, raw in pf.items()},
        }
    result["full_vs_bounded"] = {
        "q16": _differences(fixed_by_mode["bounded"] / AGREEMENT_SCALE, fixed_by_mode["full"] / AGREEMENT_SCALE),
        "float64": _differences(float_by_mode["bounded"], float_by_mode["full"]),
    }
    vote_cells = model.program.cells[model.program.outputs[0] - begin:]
    full_mask = (1 << rows) - 1

    def packed_score():
        votes = tuple(_eval_lut(cell.table, *(packed[s] for s in cell.sources), full_mask) for cell in vote_cells)
        return classification_scores(model, (*packed[:model.program.outputs[0]], *votes), rows)

    head_cpu_ms = {
        "packed_forward_and_scores": _time_ms(packed_score),
        "array_forward_and_scores": _time_ms(lambda: head.trace(banks[-1].outputs, tables)),
        "packed_direct": _time_ms(lambda: direct_supervision(
            model, packed, labels, rows, objective="cross_entropy", scores=packed_scores,
        )),
        "array_q16_direct": _time_ms(lambda: direct_ce(trace.scores, labels, trace.votes, fixed=True)),
        "array_float64_direct": _time_ms(lambda: direct_ce(trace.scores, labels, trace.votes, fixed=False)),
        "array_q16_first_merge": _time_ms(lambda: fit_credit(*head.backward(trace, q_direct), fixed=True)),
        "array_float64_first_merge": _time_ms(lambda: fit_credit(*head.backward(trace, f_direct), fixed=False)),
        "packed_head_entries": _time_ms(lambda: weighted_entry_evidence(
            model.program, packed, reference.weights, model.program.outputs, rows,
        )),
        "array_q16_head_entries": _time_ms(lambda: head.evidence(trace, q_direct)),
    }
    backward_cpu_ms = {
        "packed_q16_full": _time_ms(lambda: propagate_graded(
            model.program, packed, q_packed, support, rows, mode="full", propagate_inputs=False,
        )),
        "array_q16_full": _time_ms(lambda: _fitted_banks(
            banks, head, trace, q_direct, fixed=True, mode="full",
        )),
        "array_float64_full": _time_ms(lambda: _fitted_banks(
            banks, head, trace, f_direct, fixed=False, mode="full",
        )),
    }
    result["head_cpu_ms_repetitions"] = head_cpu_ms
    result["median_head_cpu_ms"] = {key: median(values) for key, values in head_cpu_ms.items()}
    result["trainable_signal_backward_cpu_ms_repetitions"] = backward_cpu_ms
    result["median_trainable_signal_backward_cpu_ms"] = {
        key: median(values) for key, values in backward_cpu_ms.items()
    }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/mnist"))
    parser.add_argument("--checkpoints", type=Path, default=Path("experiments/results/step105-checkpoints"))
    parser.add_argument("--scalar-rows", type=int, default=12)
    parser.add_argument("--case", action="append", choices=tuple(SNAPSHOTS),
                        help="Repeat to select a subset of frozen cases")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not 1 <= args.scalar_rows <= 512:
        parser.error("--scalar-rows must be between 1 and 512")
    data = prepare_epochs(args.data, epochs=1, batch_size=512, split_seed=42, order_seed=4201,
                          train_limit=512, validation_limit=1)
    inputs, labels = data.train[0][0]
    cases = {}
    for name in dict.fromkeys(args.case or SNAPSHOTS):
        initialization = SNAPSHOTS[name]
        if isinstance(initialization, tuple):
            model = build_dense_classifier(784, initialization, 10, 128, 42)
            state = initialize_state(model.program, model.program.trainable_signals)
            checkpoint = None
        else:
            checkpoint = args.checkpoints / initialization
            saved = load_training_checkpoint(checkpoint)
            model, state = saved.model, saved.state
        cases[name] = {"checkpoint": str(checkpoint) if checkpoint else None,
                       **_frozen_case(model, state, inputs, labels, args.scalar_rows)}
    write_report(args.output, {
        "dataset": data.metadata,
        "num_examples": len(labels),
        "decimal_digits": 52,
        "decimal_rows_per_snapshot": args.scalar_rows,
        "float64_atol_for_verification_only": COMPARISON_ATOL,
        "timing_repetitions_after_warmup": 5,
        "numpy_version": np.__version__,
        "openblas_num_threads": environ.get("OPENBLAS_NUM_THREADS"),
        "cases": cases,
    })


if __name__ == "__main__":
    main()
