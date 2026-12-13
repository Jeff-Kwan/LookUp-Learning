"""Shared CountQuant LUT readers and their addressed bit credit."""

from dataclasses import dataclass

import numpy as np

from .adaptation import addressed_evidence, receiving_statistics, step_bit_readiness
from .count_quant import DEFAULT_SURROGATE_RADIUS, ENTRIES, cq_read, cq_surrogate
from .kernels import pack_words, unpack_words


@dataclass(frozen=True)
class ReaderTrace:
    counts: np.ndarray
    mass: int | np.ndarray
    indices: np.ndarray
    addresses: np.ndarray
    outputs: np.ndarray


class Reader:
    """Boolean LUTs addressed by quantized vote counts."""

    def __init__(self, tables):
        self.tables = tables

    def forward(self, counts, mass):
        indices, addresses, outputs = cq_read(self.tables, counts, mass)
        return ReaderTrace(counts, mass, indices, addresses, outputs)

    def backward(self, trace, wish, *, radius=DEFAULT_SURROGATE_RADIUS):
        slopes, differences = cq_surrogate(self.tables, trace.counts, trace.mass, radius)
        utility = wish * slopes
        weighted_counts = np.einsum("bi,bi->b", utility, trace.counts, dtype=np.float32, casting="unsafe")
        mass_utility = -weighted_counts / np.float32(trace.mass)
        return utility, mass_utility, differences

    def evidence(self, trace, wish):
        moments, visits = receiving_statistics(trace.addresses, wish, ENTRIES)
        return addressed_evidence(self.tables, moments, visits)

    def apply_evidence(self, evidence, readiness, config):
        updated, flips = step_bit_readiness(
            readiness, evidence, threshold=config.bit_threshold, decay_factor=config.bit_decay_factor)
        if flips.any():
            self.tables ^= flips
        return updated, int(np.count_nonzero(flips))

    def learn(self, trace, wish, readiness, config):
        return self.apply_evidence(self.evidence(trace, wish), readiness, config)

    @classmethod
    def midpoint(cls, width):
        tables = np.tile(np.arange(ENTRIES) >= ENTRIES // 2, (width, 1)).astype(np.uint8)
        return cls(tables)

    def to_payload(self):
        return pack_words(self.tables)

    @classmethod
    def from_payload(cls, words):
        return cls(unpack_words(words, ENTRIES))
