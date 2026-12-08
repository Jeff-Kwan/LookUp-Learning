"""Profile fixed MNIST traces against the tagged Step 12.2 implementation."""

import argparse
from dataclasses import replace
from hashlib import sha256
import io
import json
import os
from pathlib import Path
import platform
import resource
from statistics import median
import subprocess
import sys
import tarfile
from tempfile import TemporaryDirectory
from time import perf_counter, process_time
import tracemalloc


_THREADS = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS")
_TAG = "step122-research"


def _measure(call, repetitions):
    rows = []
    for i in range(repetitions + 5):
        wall, cpu = perf_counter(), process_time()
        result = call()
        elapsed = process_time() - cpu, perf_counter() - wall
        if i >= 5:
            rows.append(elapsed)
        del result
    cpu, wall = zip(*rows, strict=True)
    return {"cpu_ms": 1000 * median(cpu), "wall_ms": 1000 * median(wall)}


def _temporary_bytes(call):
    tracemalloc.start()
    try:
        result = call()
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    del result
    return peak


def _families(adaptation, trainer, frozen, fitting, direct):
    banks = zip(trainer.banks, frozen.banks, fitting, strict=True)
    families = {}
    for i, (bank, trace, q) in enumerate(banks):
        families[f"bank{i}.mixer"] = bank.mixer, adaptation.mixer_moments(trace, q)
        families[f"bank{i}.receiving"] = (
            bank.activation, adaptation.receiving_moments(trace, q, bank.activation.shape[1]))
    families["head"] = trainer.head_bits, adaptation.output_moments(frozen.head, direct)
    return families


def _constant_exponents(frozen, variant):
    if variant == "direct":
        return (0,) * len(frozen.banks)
    powers = [0] * len(frozen.banks)
    for i in range(len(powers) - 2, -1, -1):
        # One fixed factor per downstream fan-out. This cancels that divisor
        # exactly for power-of-two widths and is harmless unit conversion otherwise.
        width = frozen.banks[i + 1].outputs.shape[1]
        powers[i] = powers[i + 1] - (int(width).bit_length() - 1)
    return powers


def _constant_reduction(np, adaptation, kernels, frozen, fitting, direct, exponents):
    """Read-only FP32 candidates in fixed units, following the same GEMM order."""
    def unary(inputs, cases, a, b):
        groups = kernels.unary_address_reduce(inputs, cases)
        if hasattr(adaptation, "_select_unary"):
            return (adaptation._select_unary(a, b, groups[:2]),
                    adaptation._select_unary(a, b, groups[2:]))
        bits = np.stack((a, b), axis=2)
        return np.where(bits, groups[1], groups[0]), np.where(bits, groups[3], groups[2])

    moments = {}
    for i, (bank, fitting_i, power) in enumerate(zip(frozen.banks, fitting, exponents, strict=True)):
        q = np.ldexp(fitting_i, -power) if power else fitting_i
        d0, d1 = bank.d0, bank.d1
        q2 = np.square(q)
        moments[f"bank{i}.mixer"] = (*unary(bank.inputs, (q*d0, q*d1, q2*np.abs(d0), q2*np.abs(d1)),
                                            bank.u0, bank.u1), power)
        moments[f"bank{i}.receiving"] = (*kernels.activation_moments(bank.counts, q, bank.u0.shape[1] + 1), power)
    table = frozen.head.tables.reshape(frozen.head.scores.shape[1], frozen.head.features.shape[1])
    zero, one = direct.zero, direct.one
    head = unary(frozen.head.features, (zero, one, np.square(zero), np.square(one)), table & 1, table >> 1)
    moments["head"] = (*(part.reshape(-1, 2) for part in head), 0)
    return moments


def _fixed_history(np, previous, power):
    delta = previous.exponent.astype(np.int32) - power
    return np.ldexp(previous.signed, delta), np.ldexp(previous.squared, 2 * delta)


def _constant_advance(np, bits, proposed, previous):
    signed, square, _ = proposed
    opposing = np.where(bits, -signed, signed)
    pre_signed, pre_square = opposing, square
    if previous is not None:
        pre_signed = pre_signed + previous[0]
        pre_square = pre_square + previous[1]
    return opposing, pre_signed, pre_square


def _constant_commitment(np, advanced, threshold):
    opposing, pre_signed, pre_square = advanced
    support = np.divide(pre_signed, np.sqrt(pre_square), out=np.zeros_like(pre_signed), where=pre_square > 0)
    eligible = (support >= threshold) & (opposing > 0)
    kept_signed = np.where(eligible, np.float32(0), pre_signed)
    kept_square = np.where(eligible, np.float32(0), pre_square)
    return support, eligible, (kept_signed, kept_square)


def _physical_mismatches(np, value, power, expected, expected_power):
    left = np.ldexp(value.astype(np.float64), power)
    right = np.ldexp(expected.astype(np.float64), expected_power)
    return int(np.count_nonzero(left != right))


def _constant_comparison(np, name, current, bits, proposed, advanced, fit, threshold):
    signed, square, power = proposed
    support, eligible, (kept_signed, kept_square) = _constant_commitment(np, advanced, threshold)

    def mismatches(left, a, right, b):
        return _physical_mismatches(np, left, a, right, b)

    return {
        "entries": bits.size, "fixed_exponent": power, "family": name,
        "current_first_mismatches": mismatches(signed, power, current.signed, current.exponent),
        "current_second_mismatches": mismatches(square, 2*power, current.squared, 2*current.exponent),
        "current_opposing_sign_mismatches": int(np.count_nonzero(np.sign(advanced[0]) != np.sign(fit.opposing))),
        "support_max_absolute_error": float(np.max(np.abs(support - fit.support), initial=0)),
        "eligible_and_accepted_mismatches": int(np.count_nonzero(eligible != fit.accepted)),
        "retained_first_mismatches": mismatches(kept_signed, power, fit.moments.signed, fit.moments.exponent),
        "retained_second_mismatches": mismatches(kept_square, 2*power, fit.moments.squared, 2*fit.moments.exponent),
    }


def _fixed_comparisons(np, adaptation, kernels, trainer, frozen, fitting, direct, families, update, prior, repeat):
    rows = {}
    for variant in ("direct", "fanout_shared"):
        powers = _constant_exponents(frozen, variant)

        def reduce():
            with np.errstate(under="ignore", over="raise", invalid="raise"):
                return _constant_reduction(np, adaptation, kernels, frozen, fitting, direct, powers)

        proposal = reduce()

        def advance():
            with np.errstate(under="ignore", over="raise", invalid="raise"):
                return {
                    name: _constant_advance(np, bits, proposal[name],
                                            _fixed_history(np, prior[name], proposal[name][2]) if prior else None)
                    for name, (bits, _) in families.items()
                }

        advanced = advance()
        with np.errstate(under="ignore", over="raise", invalid="raise"):
            comparisons = {
                name: _constant_comparison(np, name, moments, bits, proposal[name], advanced[name],
                                           update.entries[name], trainer.threshold)
                for name, (bits, moments) in families.items()
            }
        rows[variant] = {"reduction": _measure(reduce, repeat), "peak_temporary_bytes": _temporary_bytes(reduce),
                         "hypothetical_state_bytes": sum(a.nbytes + q.nbytes for a, q, _ in proposal.values()),
                         "families": comparisons}
        if prior:
            rows[variant]["advance_from_scaled_checkpoint"] = _measure(advance, repeat)
    return rows


def _sequence(np, adaptation, kernels, trainer, batches):
    """Replay two independent fixed-unit optimizers against the scaled trajectory."""
    initial = trainer.forward(batches[0][0])
    variants = {}
    for variant in ("direct", "fanout_shared"):
        powers = _constant_exponents(initial, variant)
        scale = {"head": 0} | {
            f"bank{i}.{family}": exponent for i, exponent in enumerate(powers) for family in ("mixer", "receiving")
        }
        variants[variant] = {
            "powers": powers, "scale": scale, "banks": trainer.banks, "head": trainer.head_bits,
            "history": {name: _fixed_history(np, old, scale[name]) for name, old in trainer.adaptation.states.items()},
            "report": {"first_executable_divergence": None, "eligibility_mismatches": 0, "commitment_mismatches": 0,
                       "opposing_sign_mismatches": 0, "max_support_absolute_error": 0.0,
                       "max_step_retained_moment_mismatches": [0, 0]},
        }

    for index, (inputs, labels) in enumerate(batches, 1):
        reference = trainer.step((inputs, labels))
        expected_supports = {name: fit.support for name, fit in reference.entries.items()}
        unchanged_direct = trainer.head.direct(reference.forward.head, labels, trainer.objective)
        for variant in variants.values():
            row = variant["report"]
            if row["first_executable_divergence"] is None:
                frozen, fitting, direct = reference.forward, reference.fitting, unchanged_direct
            else:
                frozen = trainer.forward(inputs, banks=variant["banks"], head_bits=variant["head"])
                direct = trainer.head.direct(frozen.head, labels, trainer.objective)
                terminal = trainer.head.backward(frozen.head, direct)
                fitting = trainer.backward_credit(frozen, terminal)
            bits = {"head": variant["head"]}
            for i, bank in enumerate(variant["banks"]):
                bits[f"bank{i}.mixer"], bits[f"bank{i}.receiving"] = bank.mixer, bank.activation
            proposed = _constant_reduction(np, adaptation, kernels, frozen, fitting, direct, variant["powers"])
            next_bits, next_history = {}, {}
            step_retained = [0, 0]
            for name, fit in reference.entries.items():
                advanced = _constant_advance(np, bits[name], proposed[name], variant["history"].get(name))
                support, accepted, kept = _constant_commitment(np, advanced, trainer.threshold)
                next_bits[name], next_history[name] = bits[name] ^ accepted, kept
                row["eligibility_mismatches"] += int(np.count_nonzero(accepted != fit.eligible))
                row["commitment_mismatches"] += int(np.count_nonzero(accepted != fit.accepted))
                row["opposing_sign_mismatches"] += int(np.count_nonzero(np.sign(advanced[0]) != np.sign(fit.opposing)))
                row["max_support_absolute_error"] = max(row["max_support_absolute_error"],
                                                        float(np.max(np.abs(support - expected_supports[name]))))
                if row["first_executable_divergence"] is None and not np.array_equal(next_bits[name], fit.bits):
                    row["first_executable_divergence"] = index
                saved = fit.moments
                k = variant["scale"][name]
                step_retained[0] += _physical_mismatches(np, kept[0], k, saved.signed, saved.exponent)
                step_retained[1] += _physical_mismatches(np, kept[1], 2*k, saved.squared, 2*saved.exponent)
            row["max_step_retained_moment_mismatches"] = [
                max(previous, current) for previous, current in zip(row["max_step_retained_moment_mismatches"],
                                                                   step_retained, strict=True)
            ]
            variant["banks"] = [
                replace(bank, mixer=next_bits[f"bank{i}.mixer"], activation=next_bits[f"bank{i}.receiving"])
                for i, bank in enumerate(variant["banks"])
            ]
            variant["head"], variant["history"] = next_bits["head"], next_history
    return {"updates": len(batches), "examples": sum(len(labels) for _, labels in batches),
            "variants": {name: variant["report"] for name, variant in variants.items()}}


def _digest(np, families, entries):
    def hashes(arrays):
        return {key: sha256(np.ascontiguousarray(array).view(np.uint8)).hexdigest()
                for key, array in arrays.items()}

    names = {}
    for name, fit in entries.items():
        current = families[name][1]
        names[name] = hashes({"first": current.signed, "second": current.squared, "scale": current.exponent,
                              "eligibility": fit.eligible, "accepted": fit.accepted, "bits": fit.bits,
                              "opposing": fit.opposing, "support": fit.support,
                              "retained_first": fit.moments.signed, "retained_second": fit.moments.squared,
                              "retained_scale": fit.moments.exponent})
    return names


def _measure_breakdown(np, adaptation, kernels, trainer, frozen, fitting, prior, families, update, repeat):
    bank = frozen.banks[0]
    q = adaptation._shared_scale(fitting[0][..., None])[0][..., 0]
    signed = q * bank.d0, q * bank.d1
    q2 = np.square(q)
    squared = q2 * np.abs(bank.d0), q2 * np.abs(bank.d1)

    def reduce(cases):
        return kernels.unary_address_reduce(bank.inputs, cases)

    naddresses = bank.inputs.shape[1] + 1

    def receiving_bincount():
        width = bank.counts.shape[1]
        offsets = bank.counts.astype(np.intp) + naddresses * np.arange(width, dtype=np.intp)
        return tuple(np.bincount(offsets.ravel(), weights=values.ravel(), minlength=width * naddresses)
                     .astype(np.float32).reshape(width, naddresses) for values in (q, np.square(q)))

    def align():
        return {name: prior[name].merged(opposing[name]) for name in prior}

    def eligibility():
        if not hasattr(adaptation, "deterministic_eligibility"):
            return {name: (state.support() >= trainer.adaptation.threshold) & positive[name]
                    for name, state in prepared.items()}
        return {name: adaptation.deterministic_eligibility(state, trainer.adaptation.threshold, positive[name])
                for name, state in prepared.items()}

    def reset():
        if prior and hasattr(adaptation, "deterministic_eligibility"):
            # Recreate owned arrays outside the measured region per repetition.
            return {name: state.reset(accepted[name], in_place=True) for name, state in prepared.items()}
        return {name: state.reset(accepted[name]) for name, state in prepared.items()}

    both = reduce(signed + squared)
    separate = np.concatenate((reduce(signed), reduce(squared)))
    direct_receiving = kernels.activation_moments(bank.counts, q, naddresses)
    bins = receiving_bincount()
    opposing = {
        name: adaptation.ScaledMoments(np.where(bits, -m.signed, m.signed), m.squared, m.exponent)
        for name, (bits, m) in families.items()
    }
    positive = {name: m.signed > 0 for name, m in opposing.items()}
    accepted = {name: fit.accepted for name, fit in update.entries.items()}
    advanced = align() if prior else opposing
    prepared = advanced

    def reset_setup():
        nonlocal prepared
        prepared = {name: adaptation.ScaledMoments(m.signed.copy(), m.squared.copy(), m.exponent.copy())
                    for name, m in advanced.items()}
        return reset

    rows = {
        "mixer_first_contraction": _measure(lambda: reduce(signed), repeat),
        "mixer_second_contraction": _measure(lambda: reduce(squared), repeat),
        "mixer_fused_contraction": _measure(lambda: reduce(signed + squared), repeat),
        "isolated_split_reduction_float32_difference_count": int(np.count_nonzero(both != separate)),
        "receiving_indexed_add": _measure(lambda: kernels.activation_moments(bank.counts, q, naddresses), repeat),
        "receiving_bincount": _measure(receiving_bincount, repeat),
        "receiving_bincount_float32_difference_count": [int(np.count_nonzero(a != b))
                                                       for a, b in zip(direct_receiving, bins, strict=True)],
        "eligibility_all_families": _measure(eligibility, repeat),
        "executable_commit_all_families": _measure(
            lambda: {name: bits ^ accepted[name] for name, (bits, _) in families.items()}, repeat),
    }
    if prior:
        rows["alignment_all_families"] = _measure(align, repeat)
    # Repeated in-place resets are timed only after refreshing the owned arrays.
    elapsed = []
    for _ in range(repeat + 5):
        call = reset_setup()
        clock = process_time()
        call()
        elapsed.append(process_time() - clock)
    rows["reset_all_families"] = {"cpu_ms": 1000 * median(elapsed[5:])}
    return rows


def _profile(np, adaptation, kernels, trainer, batch, variant, repeat):
    initial = trainer.banks, trainer.head_bits, trainer.adaptation.states
    prior = initial[2]

    def step():
        trainer.banks, trainer.head_bits, trainer.adaptation.states = initial
        return trainer.step(batch)

    def optimize():
        trainer.adaptation.states = prior
        return trainer.adaptation.step(families)

    frozen = trainer.forward(batch[0])
    direct = trainer.head.direct(frozen.head, batch[1], trainer.objective)
    fitting = trainer.backward_credit(frozen, trainer.head.backward(frozen.head, direct))
    families = _families(adaptation, trainer, frozen, fitting, direct)
    update = step()
    recent = []
    for i in range(repeat + 5):
        wall, cpu = perf_counter(), process_time()
        stages = step().timing
        whole_cpu, whole_wall = process_time() - cpu, perf_counter() - wall
        if i >= 5:
            recent.append((whole_cpu, whole_wall, stages))
    timing = {"complete_step": {"cpu_ms": 1000 * median(row[0] for row in recent),
                                "wall_ms": 1000 * median(row[1] for row in recent)}}
    timing.update({name: {"cpu_ms": 1000 * median(row[2][name] for row in recent)} for name in recent[0][2]})
    scale_count = sum((m.signed.nbytes + m.squared.nbytes + m.exponent.nbytes)
                      for m in trainer.adaptation.states.values())
    result = {
        "state_bytes": scale_count,
        "moments_contiguous": all(array.flags.c_contiguous for m in trainer.adaptation.states.values()
                                  for array in (m.signed, m.squared, m.exponent)),
        "one_batch_bitwise_hashes": _digest(np, families, update.entries),
        "timing_ms": timing,
        "temporary_bytes": {
            "complete_step": _temporary_bytes(step),
            "mixer_reduction": _temporary_bytes(lambda: adaptation.mixer_moments(frozen.banks[0], fitting[0])),
            "all_grouped_reductions": _temporary_bytes(
                lambda: _families(adaptation, trainer, frozen, fitting, direct)),
            "optimizer_only": _temporary_bytes(optimize),
        },
        "subkernels": _measure_breakdown(np, adaptation, kernels, trainer, frozen, fitting,
                                         prior, families, update, repeat),
        "constant_representations": _fixed_comparisons(np, adaptation, kernels, trainer, frozen, fitting, direct,
                                                       families, update, prior, repeat),
        "checkpoint_moments": bool(prior),
    }
    if variant == "mature":
        present = families["bank0.mixer"][1]
        past = prior["bank0.mixer"]
        both = (present.exponent != -512) & (past.exponent != -512)
        result["mature_mixer_alignment"] = {
            "equal_scale_or_empty_fraction": float(np.mean(~both | (present.exponent == past.exponent))),
            "maximum_live_power_gap": int(np.max(np.abs(past.exponent[both] - present.exponent[both]), initial=0)),
        }
    trainer.banks, trainer.head_bits, trainer.adaptation.states = initial
    return result


def _stress(np, adaptation, kernels):
    from types import SimpleNamespace

    features = np.array([[0], [1]], dtype=np.uint8)
    values = np.array([[2.0**-145], [2.0**90]], dtype=np.float32)
    bank = kernels.trace_bank(features, np.array([[[0, 1]]], dtype=np.uint8), np.array([[0, 1]]))
    robust = adaptation.mixer_moments(bank, values)
    with np.errstate(under="ignore", over="ignore", invalid="ignore"):
        direct_q2 = np.square(values)
        shared_q2 = np.square(np.ldexp(values, -91))
    return {
        "independent_address_values": values.ravel().tolist(),
        "scaled_support": robust.support().ravel().tolist(),
        "scaled_second_moments_preserved": [
            float(x) for x in np.ldexp(robust.squared.astype(np.float64), 2*robust.exponent).ravel()
        ],
        "direct_q2_zero": int(np.count_nonzero(direct_q2 == 0)),
        "direct_q2_overflow": int(np.count_nonzero(~np.isfinite(direct_q2))),
        "global_shared_q2_zero": int(np.count_nonzero(shared_q2 == 0)),
    }


def _worker(args):
    sys.path.insert(0, str(args.worker_path))
    import numpy as np

    from experiments.epoch_data import prepare_epochs
    from experiments.step122_checkpoint import load_checkpoint
    from experiments.step122_learning import Condition, build_for, trainer_for
    from lcl import adaptation, kernels
    from lcl.learner import prepare_batch

    checkpoint = load_checkpoint(args.checkpoint)
    condition = Condition(**checkpoint.configuration)
    run_sequences = hasattr(adaptation, "deterministic_eligibility")
    train_limit = max(256, 128 * args.continuation_updates) if run_sequences else 256
    data = prepare_epochs(args.data_dir, batch_size=128, split_seed=42, order_seed=4201,
                          epochs=1, train_limit=train_limit, validation_limit=128)
    first = prepare_batch(data.train[0][0])
    result = {}
    for label in ("fresh", "mature", "raw_mature", "deep_fresh"):
        if label == "fresh":
            model, _ = build_for(condition, first)
            trainer = trainer_for(condition, model)
        elif label == "mature":
            trainer = trainer_for(condition, checkpoint.model, state=checkpoint.state, adaptation=checkpoint.adaptation)
        elif label == "raw_mature":
            # One frozen raw-credit observation on the learned count executable.
            trainer = trainer_for(replace(condition, objective="raw"), checkpoint.model)
        else:
            deeper = replace(condition, depth=4)
            model, _ = build_for(deeper, first)
            trainer = trainer_for(deeper, model)
        result[label] = _profile(np, adaptation, kernels, trainer, first, label, args.repetitions)
        if run_sequences:
            selected = tuple(prepare_batch(batch) for batch in data.train[0][:args.continuation_updates])
            with np.errstate(under="ignore", over="raise", invalid="raise"):
                result[label]["constant_representation_replay"] = _sequence(np, adaptation, kernels, trainer, selected)
    result["stress"] = _stress(np, adaptation, kernels)
    result["worker_peak_rss_kib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    result["numpy"] = np.__version__
    result["first_batch_sha256"] = sha256(first[0].tobytes() + first[1].tobytes()).hexdigest()
    print(json.dumps(result, allow_nan=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/mnist"))
    parser.add_argument("--checkpoint", type=Path, default=Path(
        "experiments/results/step122-checkpoints/epoch5/stat-deterministic-42.npz"))
    parser.add_argument("--output", type=Path, default=Path("experiments/results/step123-profile.json"))
    parser.add_argument("--repetitions", type=int, default=23)
    parser.add_argument("--continuation-updates", type=int, default=32)
    parser.add_argument("--worker-path", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.repetitions < 5:
        parser.error("--repetitions must be at least 5")
    if not 1 <= args.continuation_updates <= 429:
        parser.error("--continuation-updates must be between 1 and 429")
    if args.worker_path is not None:
        _worker(args)
        return

    from experiments.io import write_report

    root = Path(__file__).resolve().parents[1]
    script = Path(__file__).resolve()
    environment = os.environ | {name: "1" for name in _THREADS}
    cmd = (sys.executable, str(script), "--data-dir", str(args.data_dir.resolve()),
           "--checkpoint", str(args.checkpoint.resolve()), "--repetitions", str(args.repetitions),
           "--continuation-updates", str(args.continuation_updates))
    with TemporaryDirectory(prefix="lcl-step123-reference-") as destination:
        selected = ("__init__.py", "epoch_data.py", "io.py", "training_checkpoint.py",
                    "step122_checkpoint.py", "step122_learning.py")
        archive = subprocess.check_output(
            ["git", "archive", _TAG, "lcl", *(f"experiments/{f}" for f in selected)], cwd=root)
        with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
            if hasattr(tarfile, "data_filter"):
                tar.extractall(destination, filter="data")
            else:
                # Python 3.11 can read this archive from the local research tag.
                tar.extractall(destination)
        ref = json.loads(subprocess.check_output((*cmd, "--worker-path", destination), env=environment))
        opt = json.loads(subprocess.check_output((*cmd, "--worker-path", str(root)), env=environment))

    states = ("fresh", "mature", "raw_mature", "deep_fresh")
    if ref["first_batch_sha256"] != opt["first_batch_sha256"]:
        raise AssertionError("frozen batch differs between implementations")
    for state in states:
        if ref[state]["one_batch_bitwise_hashes"] != opt[state]["one_batch_bitwise_hashes"]:
            raise AssertionError(f"eligibility, committed bits, or FP32 moment state differ for {state}")
    revision = subprocess.check_output(["git", "rev-parse", _TAG], cwd=root, text=True).strip()
    write_report(args.output, {
        "tag": _TAG, "tag_revision": revision, "repetitions": args.repetitions,
        "continuation_updates": args.continuation_updates,
        "environment": {"python": platform.python_version(), "platform": platform.platform(),
                        "thread_limits": {name: environment[name] for name in _THREADS}},
        "reference": ref, "optimized": opt,
        "bitwise_match": list(states),
        "cpu_speedup": {state: ref[state]["timing_ms"]["complete_step"]["cpu_ms"]
                        / opt[state]["timing_ms"]["complete_step"]["cpu_ms"] for state in states},
    })


if __name__ == "__main__":
    main()
