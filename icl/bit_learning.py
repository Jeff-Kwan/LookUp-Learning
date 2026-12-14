"""Direct Boolean bit learning against a frozen ICL minibatch."""

from dataclasses import dataclass, replace
from time import process_time

import numpy as np

from .unary_count import UnaryCount


def update_bits(bits, readiness, evidence, *, threshold, decay_factor):
    """Advance the accumulators, flipping and resetting bits that reach threshold."""
    updated = decay_factor * readiness + evidence
    flips = updated >= threshold
    np.copyto(updated, 0., where=flips)
    count = int(np.count_nonzero(flips))
    return (bits ^ flips if count else bits), updated, count


@dataclass(frozen=True)
class BitStep:
    outgoing_flips: int
    receiver_flips: int
    nonzero_credit: int
    credit_entries: int


class DirectBitLearner:
    """Learn each Unary–Count and CQLUT bit from the same frozen program."""

    def __init__(self, network, *, decay_factor=.99):
        if not 0. <= decay_factor <= 1.:
            raise ValueError("bit readiness retention must be in [0, 1]")
        self.network = network
        self.decay_factor = decay_factor
        self.readiness = tuple(
            (np.zeros_like(mixer.bits, dtype=np.float32),
             None if table is None else np.zeros_like(table, dtype=np.float32))
            for mixer, table in zip(network.mixers, network.tables, strict=True)
        )

    def step(self, inputs, targets, *, threshold):
        if not np.isfinite(threshold) or threshold <= 0:
            raise ValueError("bit threshold must be positive and finite")
        start = process_time()
        trace = self.network.forward(inputs)
        forwarded = process_time()
        evidence, utilities, diagnostics = self.network.backward(trace, targets)
        backward = process_time()

        mixers, tables, readiness, events = [], [], [], []
        for mixer, table, (out, rec), (unary, receiver), utility in zip(
                self.network.mixers, self.network.tables, self.readiness, evidence, utilities, strict=True):
            bits, out, flips = update_bits(mixer.bits, out, unary, threshold=threshold, decay_factor=self.decay_factor)
            receiver_flips = 0
            if table is not None:
                table, rec, receiver_flips = update_bits(
                    table, rec, receiver, threshold=threshold, decay_factor=self.decay_factor)
            mixers.append(UnaryCount(bits) if flips else mixer)
            tables.append(table)
            readiness.append((out, rec))
            events.append(BitStep(flips, receiver_flips, int(np.count_nonzero(utility)), utility.size))

        self.readiness = tuple(readiness)
        if any(event.outgoing_flips or event.receiver_flips for event in events):
            self.network = replace(self.network, mixers=tuple(mixers), tables=tuple(tables))
        timing = dict(forward=forwarded - start, backward=backward - forwarded, bit_updates=process_time() - backward)
        return tuple(events), timing, trace, diagnostics
