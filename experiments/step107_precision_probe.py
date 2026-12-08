"""Compare complete float32 and float64 proposals from the same frozen state."""

import argparse
from dataclasses import fields, is_dataclass, replace
from os import environ
from pathlib import Path
from statistics import median
from time import process_time

import numpy as np

from lrp.dense_architecture import build_dense_classifier
from lrp.kernels106 import trace_bank
from lrp.learning106 import ArrayTrainer, prepare_batch
from lrp.optimization import initialize_state

from .epoch_data import prepare_epochs
from .mnist import write_report
from .step106_precision_probe import _decimal_rows
from .training_checkpoint import load_training_checkpoint


RESULTS = Path("experiments/results")
CASES = {
    "initial_single": (32,),
    "epoch_one_single": RESULTS / "step105-checkpoints/epoch1/dense-ce-mixer-top-one-42.json.gz",
    "epoch_five_single": RESULTS / "step106-checkpoints/epoch5/float64-mixer-greedy-42.json.gz",
    "initial_four_stage": (32,) * 4,
    "epoch_five_two_stage": RESULTS / "step106-checkpoints/epoch5/float64-full-greedy-dense2-bounded-42.json.gz",
}
PRECISIONS = ("float32", "float64")
# Float64/Decimal data is the verification reference only.
CREDIT_ATOL = 4e-7
ENTRY_ATOL = 1.5e-4


def _case(source):
    if isinstance(source, tuple):
        model = build_dense_classifier(784, source, 10, 128, 42, train_activation=False)
        state = initialize_state(model.program, model.program.trainable_signals)
        return model, state, None
    stored = load_training_checkpoint(source)
    state = stored.state
    if stored.configuration.get("representation") not in PRECISIONS:
        state = replace(state, pressures=tuple(tuple(p / 16 for p in row) for row in state.pressures))
    return stored.model, state, str(source)


def _difference(single, double):
    if single.dtype != np.float32 or double.dtype != np.float64:
        raise AssertionError(f"unexpected learning operands: {single.dtype}, {double.dtype}")
    if single.shape != double.shape:
        raise AssertionError("precision trajectories disagree on evidence shape")
    error = np.abs(single.astype(np.float64) - double)
    return {
        "positions": int(double.size),
        "maximum_abs_error": float(error.max(initial=0)),
        "mean_abs_error": float(error.mean()) if error.size else 0.0,
        "sign_disagreements_including_zero": int(np.count_nonzero(np.sign(single) != np.sign(double))),
        "opposing_nonzero_signs": int(np.count_nonzero((single * double < 0))),
    }


def _mask_counts(single, double):
    return {
        "float32_count": int(np.count_nonzero(single)),
        "float64_count": int(np.count_nonzero(double)),
        "float32_only": int(np.count_nonzero(single & ~double)),
        "float64_only": int(np.count_nonzero(double & ~single)),
        "different_slots": int(np.count_nonzero(single ^ double)),
    }


def _rank_comparison(eligibility, priority):
    rows = 0
    same = first_same = positions = reordered = 0
    for e32, e64, r32, r64 in zip(*eligibility, *priority, strict=True):
        common = np.flatnonzero(e32.ravel() & e64.ravel())
        if not len(common):
            continue
        rows += 1
        orders = [common[np.lexsort((common, -r.ravel()[common]))] for r in (r32, r64)]
        changed = int(np.count_nonzero(orders[0] != orders[1]))
        positions += len(common)
        reordered += changed
        same += changed == 0
        first_same += int(orders[0][0] == orders[1][0])
    return {
        "receivers_with_common_candidates": rows,
        "receivers_with_identical_rankings": same,
        "receivers_with_identical_first_candidate": first_same,
        "common_candidates": positions,
        "candidates_at_different_rank_positions": reordered,
    }


def _arrays_bytes(*objects):
    """Count unique backing arrays, separate from process-level working RSS."""
    found = {}

    def visit(item):
        if isinstance(item, np.ndarray):
            owner = item
            while isinstance(owner.base, np.ndarray):
                owner = owner.base
            found[id(owner)] = owner.nbytes
        elif isinstance(item, (tuple, list)):
            for entry in item:
                visit(entry)
        elif isinstance(item, dict):
            for entry in item.values():
                visit(entry)
        elif is_dataclass(item):
            for field in fields(item):
                visit(getattr(item, field.name))

    for obj in objects:
        visit(obj)
    return sum(found.values())


def _trial(model, state, precision, backward, batch, repeats):
    def trainer():
        return ArrayTrainer(model, state=state, fixed=False, precision=precision,
                            backward=backward, allocation="greedy", pressure_policy="original")

    samples = []
    trainer().step(batch)
    for _ in range(repeats):
        engine = trainer()
        start = process_time()
        update = engine.step(batch)
        samples.append(1_000 * (process_time() - start))

    engine = trainer()
    old_banks = tuple(engine.banks)
    old_head = engine.head_bits, engine.head_pressure
    update = engine.step(batch, audit=True)
    final = engine.forward(batch[0])
    return old_banks, old_head, update, final, {
        "training_step_cpu_ms": samples,
        "median_training_step_cpu_ms": median(samples),
        "resident_parameter_and_pressure_bytes": _arrays_bytes(old_banks, old_head),
        "visible_trace_and_update_bytes": _arrays_bytes(update),
    }


def _gains(bank, selected, weights, pressure):
    current = trace_bank(bank.inputs, selected.mixer, bank.tables).outputs
    utility = float(np.sum(weights * (current.astype(np.int8) - bank.outputs), dtype=np.float64))
    cost = float(np.sum(32 - pressure[selected.mixer_edits], dtype=np.float64))
    return {
        "unpenalized_gain": utility,
        "edit_cost": cost,
        "penalized_gain": utility - cost,
    }


def _ce(scores, labels):
    take = np.arange(len(labels))
    shifted = (scores - scores.max(axis=1, keepdims=True)) / 32
    return float(np.mean(np.log(np.exp(shifted).sum(axis=1)) - shifted[take, labels]))


def _matched(model, state, batch, backward, scalar_rows, repeats):
    b32, h32, fp32, final32, timing32 = _trial(model, state, PRECISIONS[0], backward, batch, repeats)
    b64, h64, fp64, final64, timing64 = _trial(model, state, PRECISIONS[1], backward, batch, repeats)
    if fp32.forward.packed() != fp64.forward.packed():
        raise AssertionError("precision changed the frozen executable forward trace")
    np.testing.assert_array_equal(fp32.forward.head.scores, fp64.forward.head.scores)
    decimal = _decimal_rows(model, batch[0][:scalar_rows], batch[1][:scalar_rows], backward)
    direct_difference = _difference(fp32.fitting[-1], fp64.fitting[-1])
    for update, tolerance in ((fp32, CREDIT_ATOL), (fp64, 6e-14)):
        np.testing.assert_allclose(np.column_stack([bank[:scalar_rows] for bank in update.fitting]),
                                   decimal, rtol=0, atol=tolerance)

    result_banks = []
    for layer in range(len(b32)):
        fit32 = fp32.dense_results[layer]
        fit64 = fp64.dense_results[layer]
        trace = fp64.forward.banks[layer]
        row = {"fitted_credit": _difference(fp32.fitting[layer], fp64.fitting[layer])}
        if fit32.mixer_pressure is not None:
            reference_q = fp64.fitting[layer]
            reference_a = b64[layer].mixer_pressure
            rank = _rank_comparison(
                (fit32.mixer_eligible, fit64.mixer_eligible),
                (fit32.audit.pre_opposition - (32 - b32[layer].mixer_pressure),
                 fit64.audit.pre_opposition - (32 - reference_a)),
            )
            row["mixer"] = {
                "evidence": _difference(fit32.mixer_evidence, fit64.mixer_evidence),
                "next_pressure": _difference(fit32.mixer_pressure, fit64.mixer_pressure),
                "eligibility": _mask_counts(fit32.mixer_eligible, fit64.mixer_eligible),
                "selected_edits": _mask_counts(fit32.mixer_edits, fit64.mixer_edits),
                "initial_rankings": rank,
                "proposal_gains_common_float64_evaluation": {
                    "float32": _gains(trace, fit32, reference_q, reference_a),
                    "float64": _gains(trace, fit64, reference_q, reference_a),
                },
            }
        if fit32.activation_pressure is not None:
            row["activation"] = {
                "evidence": _difference(fit32.activation_evidence, fit64.activation_evidence),
                "next_pressure": _difference(fit32.activation_pressure, fit64.activation_pressure),
                "eligibility": _mask_counts(fit32.activation_eligible, fit64.activation_eligible),
                "selected_edits": _mask_counts(fit32.activation_edits, fit64.activation_edits),
            }
        result_banks.append(row)

    head_evidence = _difference(fp32.evidence[-1], fp64.evidence[-1])
    evidence_errors = [head_evidence["maximum_abs_error"]]
    evidence_errors.extend(row[family]["evidence"]["maximum_abs_error"]
                           for row in result_banks for family in ("mixer", "activation") if family in row)
    if max(evidence_errors) > ENTRY_ATOL:
        raise AssertionError(f"frozen entry evidence above diagnostic FP32 tolerance: {max(evidence_errors)}")
    initial_ce = _ce(fp64.forward.head.scores, batch[1])
    return {
        "direct_credit": direct_difference,
        "dense_banks": result_banks,
        "head": {
            "evidence": head_evidence,
            "old_pressure": _difference(h32[1], h64[1]),
            "next_pressure": _difference(fp32.head_result.pressure, fp64.head_result.pressure),
            "eligibility": _mask_counts(fp32.head_result.eligible, fp64.head_result.eligible),
            "selected_edits": _mask_counts(fp32.head_result.accepted, fp64.head_result.accepted),
        },
        "float32_global_ce_change_per_example": _ce(final32.head.scores, batch[1]) - initial_ce,
        "float64_global_ce_change_per_example": _ce(final64.head.scores, batch[1]) - initial_ce,
        "float32": timing32,
        "float64": timing64,
        "independent_decimal_sample_max_abs_error": {
            precision: float(np.abs(np.column_stack([bank[:scalar_rows] for bank in update.fitting]) - decimal).max())
            for precision, update in zip(PRECISIONS, (fp32, fp64), strict=True)
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/mnist"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--case", action="append", choices=CASES)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--scalar-rows", type=int, default=12)
    args = parser.parse_args()
    if not 1 <= args.scalar_rows <= 512 or args.repeats < 1:
        parser.error("scalar rows must be between 1 and 512 and repeats positive")
    data = prepare_epochs(args.data_dir, batch_size=512, split_seed=42, order_seed=4201, epochs=1,
                          train_limit=512, validation_limit=1)
    batch = prepare_batch(data.train[0][0])
    result = {}
    for name in dict.fromkeys(args.case or CASES):
        model, state, checkpoint = _case(CASES[name])
        result[name] = {
            "checkpoint": checkpoint,
            "stages": len(model.hidden_widths),
            "backward": {
                backward: _matched(model, state, batch, backward, args.scalar_rows, args.repeats)
                for backward in ("bounded", "full") if backward == "bounded" or len(model.hidden_widths) > 1
            },
        }
        print(name, flush=True)
    write_report(args.output, {
        "dataset": data.metadata,
        "repetitions_after_warmup": args.repeats,
        "scalar_rows": args.scalar_rows,
        "numpy_version": np.__version__,
        "threads": {key: environ.get(key) for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS")},
        "verification_only_float32_credit_atol": CREDIT_ATOL,
        "verification_only_float32_entry_atol": ENTRY_ATOL,
        "cases": result,
    })


if __name__ == "__main__":
    main()
