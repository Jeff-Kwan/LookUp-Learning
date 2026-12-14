"""Direct Boolean bit learning against a frozen ICL minibatch."""

from dataclasses import dataclass, replace
from time import process_time

import numpy as np

from .adaptation import step_bit_readiness


class BitReadiness:
    """One signed additive accumulator per parameter bit."""

    def __init__(self, projection, *, decay_factor, slot_axis=1):
        self.decay_factor = decay_factor
        self.slot_axis = slot_axis
        self.outgoing = np.zeros(projection.bits.shape, dtype=np.float32)
        self.receiving = None if projection.tables is None else np.zeros(projection.tables.shape, dtype=np.float32)

    def develop(self, projection, evidence, *, threshold, eligible=None):
        outgoing, receiving = evidence
        unary_mask, receiver_mask = None, None
        if eligible is not None:
            unary_mask = eligible[:, None, None] if self.slot_axis == 0 else eligible[None, :, None]
            receiver_mask = eligible[:, None]

        self.outgoing, changed = step_bit_readiness(
            self.outgoing, outgoing, threshold=threshold, decay_factor=self.decay_factor, eligible=unary_mask)
        outgoing_flips = int(np.count_nonzero(changed))
        bits = projection.bits ^ changed if outgoing_flips else None
        receiver_flips, tables = 0, None
        if receiving is not None:
            self.receiving, changed = step_bit_readiness(
                self.receiving, receiving, threshold=threshold, decay_factor=self.decay_factor, eligible=receiver_mask)
            receiver_flips = int(np.count_nonzero(changed))
            tables = projection.tables ^ changed if receiver_flips else None
        if outgoing_flips or receiver_flips:
            projection = projection.revised(bits=bits, tables=tables)
        return projection, (outgoing_flips, receiver_flips)


@dataclass(frozen=True)
class BitStep:
    outgoing_flips: int
    receiver_flips: int
    nonzero_credit: int
    credit_entries: int


class DirectProjection:
    """Apply bit replacements to a published projection, with no candidate state."""

    def __init__(self, published, *, decay_factor):
        self.published = published
        self.inertia = BitReadiness(published, decay_factor=decay_factor)

    def evidence(self, trace, credit):
        return credit.direct_evidence(self.published, trace)

    def apply(self, evidence, credit, *, threshold):
        self.published, (outgoing, receiving) = self.inertia.develop(self.published, evidence, threshold=threshold)
        values = credit.backward_credit
        return BitStep(outgoing, receiving, int(np.count_nonzero(values)), values.size)


class DirectBitLearner:
    """Train all projections directly from one frozen ICL executable per step."""

    def __init__(self, network, *, decay_factor=.99):
        if not 0. <= decay_factor <= 1.:
            raise ValueError("bit readiness retention must be in [0, 1]")
        self.network = network
        self.layers = tuple(DirectProjection(layer, decay_factor=decay_factor) for layer in network.projections)

    def step(self, inputs, targets, *, threshold):
        if not np.isfinite(threshold) or threshold <= 0:
            raise ValueError("bit threshold must be positive and finite")
        start = process_time()
        trace = self.network.forward(inputs)
        forwarded = process_time()
        credits, diagnostics = self.network.backward(trace, targets)
        backward = process_time()
        evidence = tuple(layer.evidence(state, credit) for layer, state, credit in
                         zip(self.layers, trace.projections, credits, strict=True))
        prepared = process_time()
        events = tuple(layer.apply(values, credit, threshold=threshold) for layer, values, credit in
                       zip(self.layers, evidence, credits, strict=True))
        if any(event.outgoing_flips or event.receiver_flips for event in events):
            self.network = replace(self.network, projections=tuple(layer.published for layer in self.layers))
        timing = dict(forward=forwarded - start, backward=backward - forwarded,
                      bit_evidence=prepared - backward, bit_updates=process_time() - prepared)
        return events, timing, trace, diagnostics
