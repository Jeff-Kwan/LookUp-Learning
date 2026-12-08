"""Compare magnitude and sign histories on paired, frozen MNIST wishes."""

import argparse
from collections import Counter
from pathlib import Path
from time import process_time
from types import SimpleNamespace

import numpy as np

from lcl.adaptation import GlobalAdaptation, mixer_moments, output_moments, receiving_moments
from lcl.learner import prepare_batch
from lcl.sign_history import SignAdaptation, mixer_sign_evidence, output_sign_evidence, receiving_sign_evidence

from .epoch_data import prepare_epochs
from .io import add_data_arguments, write_report
from .step122_checkpoint import load_checkpoint
from .step122_evidence import _fingerprint
from .step122_learning import Condition, trainer_for


def _frozen_cases(trainer, batch):
    inputs, labels = batch
    frozen = trainer.forward(inputs)
    direct = trainer.head.direct(frozen.head, labels, trainer.objective)
    terminal = trainer.head.backward(frozen.head, direct)
    wishes = trainer.backward_credit(frozen, terminal)
    for index, (state, trace, fitted) in enumerate(zip(trainer.banks, frozen.banks, wishes, strict=True)):
        if state.mixer_pressure is not None:
            yield f"bank{index}.mixer", state.mixer, mixer_moments, mixer_sign_evidence, (trace, fitted), True
        if state.activation_pressure is not None:
            yield (f"bank{index}.receiving", state.activation, receiving_moments, receiving_sign_evidence,
                   (trace, fitted, state.activation.shape[1]), False)
    yield "head", trainer.head_bits, output_moments, output_sign_evidence, (frozen.head, direct), True


def _agreement(reference, candidate):
    current_positive = reference.opposing > 0
    common = reference.eligible & candidate.eligible
    return {
        "positive_graded_gate": int(np.count_nonzero(current_positive)),
        "positive_gates_agree": int(np.count_nonzero(current_positive == (candidate.opposing > 0))),
        "eligible_magnitude": int(np.count_nonzero(reference.eligible)),
        "eligible_sign": int(np.count_nonzero(candidate.eligible)),
        "eligible_both": int(np.count_nonzero(common)),
        "eligible_magnitude_only": int(np.count_nonzero(reference.eligible & ~candidate.eligible)),
        "eligible_sign_only": int(np.count_nonzero(~reference.eligible & candidate.eligible)),
    }


def _support_summary(magnitude, sign):
    observed = magnitude.squared > 0
    reference = magnitude.support()[observed].astype(np.float64)
    candidate = sign.support()[observed]
    if not len(reference):
        return {"observed_entries": 0}
    abs_difference = np.abs(reference - candidate)
    correlation = None
    if np.std(reference) > 0 and np.std(candidate) > 0:
        correlation = float(np.corrcoef(reference, candidate)[0, 1])
    eligible = (reference > 0) | (candidate > 0)
    return {
        "observed_entries": len(reference),
        "correlation": correlation,
        "signed_direction_agreement_fraction": float(np.mean(np.sign(reference) == np.sign(candidate))),
        "positive_direction_agreement_among_either_positive": (
            float(np.mean((reference[eligible] > 0) == (candidate[eligible] > 0))) if eligible.any() else None
        ),
        "absolute_difference_quantiles_50_90_99_100": np.percentile(abs_difference, (50, 90, 99, 100)).tolist(),
    }


def assay(trainer, batches):
    """Accumulate paired fresh histories without committing executable changes."""
    before = _fingerprint(trainer)
    threshold = trainer.adaptation.threshold
    reference = GlobalAdaptation(threshold=threshold, eta=0)
    candidate = SignAdaptation(threshold=threshold, eta=0)
    tallies, timings = {}, {}
    for batch in batches:
        magnitude_families, sign_families = {}, {}
        for name, bits, magnitude, signs, arguments, packed_supported in _frozen_cases(trainer, batch):
            elapsed = timings.setdefault(name, Counter())
            clock = process_time()
            current = magnitude(*arguments)
            elapsed["graded_moment_grouping"] += process_time() - clock
            clock = process_time()
            count = signs(*arguments, current=current)
            elapsed["additional_vectorized_sign_grouping"] += process_time() - clock
            if packed_supported:
                clock = process_time()
                packed = signs(*arguments, current=current, packed=True)
                elapsed["additional_packed_sign_grouping"] += process_time() - clock
                np.testing.assert_array_equal(packed.counts.positive, count.counts.positive)
                np.testing.assert_array_equal(packed.counts.negative, count.counts.negative)
            magnitude_families[name] = (bits, current)
            sign_families[name] = (bits, count)
        clock = process_time()
        fitted = reference.step(magnitude_families)
        magnitude_adapt_cpu = process_time() - clock
        clock = process_time()
        signed = candidate.step(sign_families)
        sign_adapt_cpu = process_time() - clock
        optimizer = timings.setdefault("all_families_optimizer", Counter())
        optimizer["magnitude"] += magnitude_adapt_cpu
        optimizer["sign"] += sign_adapt_cpu
        for name, fit in fitted.items():
            if not np.array_equal(fit.opposing, signed[name].opposing):
                raise AssertionError(f"The two histories received different current gates for {name}.")
            tallies.setdefault(name, Counter()).update(_agreement(fit, signed[name]))
    families = {}
    for name, tally in tallies.items():
        magnitude, sign = reference.states[name], candidate.states[name]
        union = tally["eligible_magnitude"] + tally["eligible_sign"] - tally["eligible_both"]
        families[name] = {
            "entry_batches": magnitude.signed.size * len(batches), **tally,
            "eligibility_jaccard": tally["eligible_both"] / union if union else None,
            "final_support": _support_summary(magnitude, sign),
            "state_array_bytes": {
                "magnitude": sum(array.nbytes for array in magnitude.to_payload(arrays=True).values()),
                "sign": sum(array.nbytes for array in sign.to_payload(arrays=True).values()),
            },
        }
    if before != _fingerprint(trainer):
        raise AssertionError("Frozen sign diagnostics modified the checkpoint's program or optimizer.")
    return {"families": families, "cpu_seconds": timings, "checkpoint_unchanged": True}


def _conflicting_examples():
    # Every example addresses entry zero. Positive directional agreement is
    # identical in both cases, while the negative wish changes magnitude.
    winners = np.array([[0.1, 0.1]] * 24 + [[-1, -8]], dtype=np.float32)
    trace = SimpleNamespace(features=np.zeros((len(winners), 1), dtype=np.uint8),
                            tables=np.zeros(2, dtype=np.uint8), scores=np.zeros_like(winners))
    direct = SimpleNamespace(zero=winners, one=np.zeros_like(winners))
    bits = np.zeros((2, 2), dtype=np.uint8)
    evidence = output_sign_evidence(trace, direct)
    magnitude = GlobalAdaptation(threshold=3, eta=0).step({"head": (bits, evidence.current)})["head"]
    candidate = SignAdaptation(threshold=3, eta=0).step({"head": (bits, evidence)})["head"]
    current = np.ldexp(magnitude.opposing[:, 0], evidence.current.exponent[:, 0])
    return {
        "threshold": 3, "observations": [24, 1], "positive_wish": 0.1, "negative_wish": [-1, -8],
        "graded_current_sum": current.tolist(), "positive_current_gate": (current > 0).tolist(),
        "magnitude_support": magnitude.support[:, 0].tolist(), "sign_support": candidate.support[:, 0].tolist(),
        "magnitude_eligible": magnitude.eligible[:, 0].tolist(), "sign_eligible": candidate.eligible[:, 0].tolist(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_data_arguments(parser)
    parser.add_argument("--checkpoint", action="append", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batches", type=int, default=16)
    args = parser.parse_args()
    if not 1 <= args.batches <= 128:
        parser.error("Choose between 1 and 128 frozen batches.")
    first, batch_size = 32, 128
    data = prepare_epochs(args.data_dir, batch_size=batch_size, split_seed=42, order_seed=4201, epochs=1,
                          train_limit=batch_size * (first + args.batches), validation_limit=1, download=args.download)
    batches = tuple(prepare_batch(batch) for batch in data.train[0][first:])
    snapshots = {}
    for path in args.checkpoint:
        saved = load_checkpoint(path)
        condition = Condition(**saved.configuration)
        if condition.policy != "statistical" or not saved.adaptation["families"]:
            parser.error(f"Checkpoint {path} needs nonempty statistical history.")
        trainer = trainer_for(condition, saved.model, state=saved.state, adaptation=saved.adaptation)
        snapshots[str(path)] = {"epoch": len(saved.history), "configuration": saved.configuration,
                                **assay(trainer, batches)}
    write_report(args.output, {
        "training_order_seed": 4201, "order_sha256": data.metadata["train_order_sha256"][0],
        "start_example_index": first * batch_size, "batch_size": batch_size, "batches": len(batches),
        "history": "Fresh histories from the same frozen example stream without proposals committed",
        "conflicting_examples": _conflicting_examples(), "snapshots": snapshots,
    })


if __name__ == "__main__":
    main()
