"""Analyze signed support and historical blocking on one frozen MNIST stream."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from lcl.adaptation import ScaledMoments, mixer_moments, output_moments, receiving_moments
from lcl.kernels import activation_evidence, unary_address_reduce
from lcl.learner import prepare_batch

from .epoch_data import prepare_epochs
from .io import add_data_arguments, write_report
from .step122_checkpoint import load_checkpoint
from .step122_learning import Condition, trainer_for


def _quantiles(values, mask):
    subset = values[mask]
    if not subset.size:
        return None
    return np.percentile(subset, (0, 10, 50, 90, 100)).tolist()


def _address_visits(inputs, width):
    one = inputs.sum(axis=0, dtype=np.int32)
    by_entry = np.stack((len(inputs) - one, one), axis=1)
    return np.broadcast_to(by_entry, (width, *by_entry.shape))


def _frozen_families(trainer, batch):
    inputs, labels = batch
    frozen = trainer.forward(inputs)
    direct = trainer.head.direct(frozen.head, labels, trainer.objective)
    stored_terminal = trainer.head.backward(frozen.head, direct)
    wishes = trainer.backward_credit(frozen, stored_terminal)
    for i, (state, trace, fitting) in enumerate(zip(trainer.banks, frozen.banks, wishes, strict=True)):
        absolute = np.abs(fitting)
        observed = fitting != 0
        if state.mixer_pressure is not None:
            rising, falling = np.abs(trace.d0), np.abs(trace.d1)
            grouped = unary_address_reduce(trace.inputs, (absolute * rising, absolute * falling,
                                                           observed * rising, observed * falling))
            absolute_mixer = np.where(state.mixer, grouped[1], grouped[0])
            nonzero = np.where(state.mixer, grouped[3], grouped[2])
            visits = _address_visits(trace.inputs, state.mixer.shape[0])
            yield f"bank{i}.mixer", state.mixer, mixer_moments(trace, fitting), absolute_mixer, nonzero, visits
        if state.activation_pressure is not None:
            n = state.activation.shape[-1]
            absolute_receiving = activation_evidence(trace.counts, absolute, n)
            nonzero = activation_evidence(trace.counts, observed, n)
            visits = activation_evidence(trace.counts, np.ones_like(fitting), n)
            yield f"bank{i}.receiving", state.activation, receiving_moments(trace, fitting, n), absolute_receiving, nonzero, visits

    head_bits = trainer.head_bits
    bits = head_bits.reshape(frozen.head.scores.shape[1], frozen.head.features.shape[1], 2)
    grouped = unary_address_reduce(frozen.head.features, (np.abs(direct.zero), np.abs(direct.one),
                                                          direct.zero != 0, direct.one != 0))
    absolute_head = np.where(bits, grouped[1], grouped[0]).reshape(head_bits.shape)
    nonzero = np.where(bits, grouped[3], grouped[2]).reshape(head_bits.shape)
    visits = _address_visits(frozen.head.features, bits.shape[0]).reshape(head_bits.shape)
    yield "head", head_bits, output_moments(frozen.head, direct), absolute_head, nonzero, visits


def _fingerprint(trainer):
    model, pressures = trainer.snapshot()
    payload = trainer.adaptation.to_payload(arrays=True)
    fingerprint = sha256(json.dumps(payload["rng"], sort_keys=True).encode())
    fingerprint.update(repr(model).encode())
    for row in pressures.pressures:
        fingerprint.update(np.asarray(row, dtype=np.float32).tobytes())
    for group in payload["families"].values():
        for array in group.values():
            fingerprint.update(array.tobytes())
    return fingerprint.hexdigest()


def assay(trainer, batches):
    """Compare paired frozen evidence with and without the checkpoint's history."""
    before = _fingerprint(trainer)
    fresh, continued = {}, dict(trainer.adaptation.states)
    tallies, exposure = {}, {}
    for batch in batches:
        for name, bits, unsigned, l1, count, visits in _frozen_families(trainer, batch):
            signed = np.where(bits, -unsigned.signed, unsigned.signed)
            current = ScaledMoments(signed, unsigned.squared, unsigned.exponent)
            positive = signed > 0
            previous = continued[name]
            fresh[name] = fresh[name].merged(current) if name in fresh else current
            continued[name] = previous.merged(current)
            fresh_candidate = positive & (fresh[name].support() >= trainer.adaptation.threshold)
            old_candidate = positive & (continued[name].support() >= trainer.adaptation.threshold)
            blocked = fresh_candidate & ~old_candidate
            tallies.setdefault(name, Counter()).update({
                "positive_current_entry_batches": int(positive.sum()),
                "negative_current_entry_batches": int((signed < 0).sum()),
                "fresh_supported_entry_batches": int(fresh_candidate.sum()),
                "historical_supported_entry_batches": int(old_candidate.sum()),
                "fresh_supported_blocked_by_history": int(blocked.sum()),
                "blocked_with_negative_initial_history": int(
                    np.count_nonzero(blocked & (trainer.adaptation.states[name].signed < 0))
                ),
                "blocked_with_negative_retained_history": int(
                    np.count_nonzero(blocked & (continued[name].signed < 0))
                ),
                "historical_only_supported_entry_batches": int(np.count_nonzero(old_candidate & ~fresh_candidate)),
            })
            if name not in exposure:
                exposure[name] = (l1.copy(), np.asarray(count, dtype=np.int32),
                                  np.array(visits, dtype=np.int32, copy=True))
            else:
                a, b, c = exposure[name]
                a += l1
                b += count.astype(np.int32, copy=False)
                c += visits.astype(np.int32, copy=False)
    result = {}
    for name, moments in fresh.items():
        absolute, nonzero, visits = exposure[name]
        observed = nonzero > 0
        scale = moments.exponent.astype(np.int32)
        with np.errstate(under="ignore", over="raise", invalid="raise"):
            l1_scaled = np.ldexp(absolute, -scale)
            agreement = np.divide(moments.signed, l1_scaled, out=np.zeros_like(l1_scaled), where=l1_scaled > 0)
            effective_count = np.divide(np.square(l1_scaled), moments.squared, out=np.zeros_like(l1_scaled),
                                        where=moments.squared > 0)
        result[name] = {
            **tallies[name], "entries": observed.size, "visited_entries": int(np.count_nonzero(visits)),
            "entries_with_nonzero_observations": int(observed.sum()),
            "address_visits": int(visits.sum()), "nonzero_example_observations": int(nonzero.sum()),
            "positive_agreement_example_stream": _quantiles(agreement, observed & (agreement > 0)),
            "signed_agreement_example_stream": _quantiles(agreement, observed),
            "effective_count_example_stream": _quantiles(effective_count, observed),
            "nonzero_observations_example_stream": _quantiles(nonzero, observed),
            "agreement_decomposition_absolute_error": float(np.max(np.abs(
                agreement * np.sqrt(effective_count) - moments.support()
            ), initial=0)),
        }
    if before != _fingerprint(trainer):
        raise AssertionError("Frozen evidence diagnostics modified training state.")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_data_arguments(parser)
    parser.add_argument("--checkpoint", action="append", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batches", type=int, default=8)
    args = parser.parse_args()
    if not 1 <= args.batches <= 128:
        parser.error("Choose between 1 and 128 frozen 128-example batches.")
    first = 32
    data = prepare_epochs(args.data_dir, batch_size=128, split_seed=42, order_seed=4201, epochs=1,
                          download=args.download, train_limit=128 * (first + args.batches),
                          validation_limit=1)
    batches = tuple(prepare_batch(batch) for batch in data.train[0][first:])
    snapshots = {}
    for path in args.checkpoint:
        saved = load_checkpoint(path)
        condition = Condition(**saved.configuration)
        if condition.policy != "statistical" or not saved.adaptation["families"]:
            parser.error(f"Checkpoint {path} needs nonempty statistical history.")
        trainer = trainer_for(condition, saved.model, state=saved.state, adaptation=saved.adaptation)
        snapshots[str(path)] = {"configuration": saved.configuration, "epoch": len(saved.history),
                                "families": assay(trainer, batches)}
    write_report(args.output, {"training_order_seed": 4201, "start_example_index": first * 128,
                               "batch_size": 128, "batches": len(batches), "snapshots": snapshots})


if __name__ == "__main__":
    main()
