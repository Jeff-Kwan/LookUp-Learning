"""Immutable CQLUT–UnaryCount parameter snapshots and execution."""

from copy import copy
from dataclasses import dataclass, replace
from functools import cached_property

import numpy as np

from .count_quant import ENTRIES
from .kernels import PackedUnaryCount, pack_words, unary_counts, unpack_words
from .readers import Reader, ReaderTrace
from .unary_count import UnaryCount, affine_counts, unary_weights


def balanced_columns(rng, outputs, inputs):
    """Independently shuffle a half-one vote pattern for each column."""
    base = np.arange(outputs)[:, None] < outputs // 2
    return rng.permuted(np.broadcast_to(base, (outputs, inputs)), axis=0).astype(np.uint8)


@dataclass(frozen=True)
class ProjectionTrace:
    features: np.ndarray
    reader: ReaderTrace | None
    counts: np.ndarray


class Projection:
    """One receiver and one outgoing unary column per input position."""

    def __init__(self, bits, tables=None):
        self.bits = bits
        self.tables = tables
        self.bits.setflags(write=False)
        if tables is not None:
            tables.setflags(write=False)

    @classmethod
    def initialize(cls, rng, inputs, outputs, *, embedding=False, sparse=None):
        if sparse is None:
            sparse = embedding
        shape = (outputs, inputs)
        bits = (UnaryCount.sparse(rng, shape).bits if sparse else
                rng.integers(2, size=(*shape, 2), dtype=np.uint8))
        return cls(bits, None if embedding else Reader.midpoint(inputs).tables)

    @classmethod
    def initialize_inactive(cls, rng, inputs, outputs):
        """Pair complementary constant columns to produce uniform counts."""
        constants = np.zeros((outputs, inputs), dtype=np.uint8)
        first = balanced_columns(rng, outputs, inputs // 2)
        constants[:, :inputs - inputs % 2:2] = first
        constants[:, 1::2] = 1 - first
        return cls(np.repeat(constants[..., None], 2, axis=2), Reader.midpoint(inputs).tables)

    @property
    def input_width(self):
        return self.bits.shape[1]

    @property
    def output_width(self):
        return self.bits.shape[0]

    @property
    def logical_bits(self):
        return self.bits.size + (0 if self.tables is None else self.tables.size)

    def revised(self, *, bits=None, tables=None):
        """Replace changed arrays, sharing only immutable data and valid caches."""
        revised = copy(self)
        if bits is not None:
            bits.setflags(write=False)
            revised.bits = bits
            for cache in ("weights", "bias", "packed", "words", "vote_totals"):
                revised.__dict__.pop(cache, None)
        if tables is not None:
            tables.setflags(write=False)
            revised.tables = tables
        return revised

    @cached_property
    def weights(self):
        return unary_weights(self.bits).astype(np.float32)

    @cached_property
    def bias(self):
        return self.bits[..., 0].sum(axis=1, dtype=np.int64)

    @cached_property
    def packed(self):
        return PackedUnaryCount(self.bits[..., 0], self.bits[..., 1])

    @cached_property
    def words(self):
        return self.bits[..., 0] | (self.bits[..., 1] << 1)

    @cached_property
    def vote_totals(self):
        zero, one = self.bits.sum(axis=0, dtype=np.int64).T
        return zero, one - zero

    def read(self, counts, mass):
        return Reader(self.tables).forward(counts, mass)

    def read_again(self, trace):
        """Evaluate a different table at the same frozen addresses."""
        return replace(trace, outputs=self.tables[np.arange(self.input_width), trace.addresses])

    def subset_counts(self, features, slots):
        bits = self.bits[:, slots]
        return unary_counts(features[:, slots], bits[..., 0], bits[..., 1])

    def forward(self, counts, mass=None, *, packed=False):
        if counts.ndim != 2 or counts.shape[1] != self.input_width:
            raise ValueError("input width differs from the projection")
        reader = None if self.tables is None else self.read(counts, mass)
        features = counts if reader is None else reader.outputs
        output = (self.packed(features) if packed else
                  affine_counts(features, self.bits, self.weights, self.bias))
        return ProjectionTrace(features, reader, output.astype(np.int64, copy=False))

    def payload(self):
        return dict(inputs=self.input_width,
                    unary=pack_words(self.bits.reshape(self.output_width, -1)),
                    receivers=None if self.tables is None else pack_words(self.tables))

    @classmethod
    def from_payload(cls, payload):
        width = payload["inputs"]
        if type(width) is not int or width < 1 or not payload["unary"]:
            raise ValueError("a projection requires positive input and output widths")
        bits = unpack_words(payload["unary"], 2 * width).reshape(-1, width, 2)
        tables = None if payload["receivers"] is None else unpack_words(payload["receivers"], ENTRIES)
        if tables is not None and len(tables) != width:
            raise ValueError("a projection requires one reader per input")
        return cls(bits, tables)
