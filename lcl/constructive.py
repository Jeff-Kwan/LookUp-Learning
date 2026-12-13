"""Packed constructive banks used by Unified Deep LCL."""

from dataclasses import dataclass, replace
from functools import cached_property
from random import Random

import numpy as np

from .count_quant import cq_indices, cq_surrogate
from .kernels import PackedUnaryCount, _bit_array, unary_counts, unpack_words


ENTRIES = 16


@dataclass(frozen=True)
class Receiver:
    mixer: int
    activation: int


@dataclass(frozen=True)
class Module:
    """An ordinary dense receiver and one unary output word per class."""

    receiver: Receiver
    outputs: tuple[int, ...]


@dataclass(frozen=True)
class BankProgram:
    """Class-score executable with a fixed interface and possibly zero modules."""

    n_inputs: int
    classes: int
    modules: tuple[Module, ...] = ()
    def __post_init__(self):
        if (type(self.n_inputs) is not int or type(self.classes) is not int
                or self.n_inputs < 1 or self.classes < 2):
            raise ValueError("a bank needs inputs and at least two outputs")
        for module in self.modules:
            if (not isinstance(module, Module) or not isinstance(module.receiver, Receiver)
                    or not 0 <= module.receiver.mixer < (1 << (2 * self.n_inputs))
                    or not 0 <= module.receiver.activation < (1 << ENTRIES)
                    or len(module.outputs) != self.classes
                    or any(type(word) is not int or not 0 <= word < 4 for word in module.outputs)):
                raise ValueError("invalid constructive bank module")
        if 2 * self.classes * (self.width + 2) ** 2 > np.iinfo(np.int64).max:
            raise OverflowError("class-score intervention products must fit int64")

    @property
    def width(self):
        return len(self.modules)

    def to_payload(self):
        # Preserve the nested bank encoding of existing UD-LCL executables.
        return {"format": "lcl-shallow-v2", "n_inputs": self.n_inputs, "classes": self.classes,
                "modules": [[m.receiver.mixer, m.receiver.activation, *m.outputs] for m in self.modules],
                "trainable": [[True, True] for m in self.modules], "receiving_entries": ENTRIES}

    @classmethod
    def from_payload(cls, data):
        if data["format"] != "lcl-shallow-v2" or data.get("receiving_entries") != ENTRIES:
            raise ValueError("expected a 16-entry constructive bank")
        modules = tuple(Module(Receiver(mixer, table), tuple(outputs))
                        for mixer, table, *outputs in data["modules"])
        return cls(data["n_inputs"], data["classes"], modules)


def initialize(n_inputs, classes, width, seed):
    """Draw the ordinary random unary mixers and midpoint receivers."""
    if type(width) is not int or width < 1:
        raise ValueError("prospective width must be positive")
    mixer_rng = Random(f"dense mixer {seed}")
    output_rng = Random(f"dense unary head {seed}")
    midpoint = (1 << ENTRIES) - (1 << (ENTRIES // 2))
    outputs = [tuple(output_rng.getrandbits(2) for _ in range(width)) for _ in range(classes)]
    modules = tuple(Module(Receiver(mixer_rng.getrandbits(2 * n_inputs), midpoint), words)
                    for words in zip(*outputs, strict=True))
    return BankProgram(n_inputs, classes, modules)


def _pack(bits):
    return tuple(int.from_bytes(row, "little") for row in np.packbits(bits, axis=1, bitorder="little"))


@dataclass(frozen=True)
class CQTrace:
    inputs: np.ndarray
    counts: np.ndarray
    indices: np.ndarray
    addresses: np.ndarray
    outputs: np.ndarray


class CompiledBank:
    """Vectorized execution of an immutable program, without optimizer arrays."""

    def __init__(self, program):
        self.program = program
        width, n_inputs, classes = program.width, program.n_inputs, program.classes
        self.mixer = unpack_words([m.receiver.mixer for m in program.modules], 2 * n_inputs).reshape(width, n_inputs, 2)
        self.receiving = unpack_words([m.receiver.activation for m in program.modules], ENTRIES)
        self.head = unpack_words([m.outputs[c] for c in range(classes) for m in program.modules], 2)
        self.head_matrix = np.packbits(self.head, axis=1, bitorder="little").reshape(classes, width)
        for array in (self.mixer, self.receiving, self.head, self.head_matrix):
            array.setflags(write=False)

    @cached_property
    def cq_weights(self):
        weights = self.mixer[..., 1].astype(np.float32) - self.mixer[..., 0]
        return weights, self.mixer[..., 0].sum(axis=1, dtype=np.int32)

    @cached_property
    def cq_output_change(self):
        return (self.head_matrix >> 1).astype(np.int8) - (self.head_matrix & 1).astype(np.int8)

    @cached_property
    def cq_packed_mixer(self):
        return PackedUnaryCount(self.mixer[..., 0], self.mixer[..., 1])

    @cached_property
    def cq_packed_readout(self):
        return PackedUnaryCount(self.head_matrix & 1, self.head_matrix >> 1)

    def cq_trace(self, inputs, *, integer_only=False):
        if integer_only:
            counts = self.cq_packed_mixer(inputs)
        elif self.program.n_inputs > 2**24:
            counts = unary_counts(inputs, self.mixer[..., 0], self.mixer[..., 1])
        else:
            weights, bias = self.cq_weights
            counts = (inputs.astype(np.float32, copy=False) @ weights.T).astype(np.int32) + bias
        entries = ENTRIES
        indices = cq_indices(counts, self.program.n_inputs, entries)
        addresses = np.minimum(indices, entries - 1)
        return CQTrace(inputs, counts, indices, addresses,
                       self.receiving[np.arange(self.program.width), addresses])

    def cq_slopes(self, trace):
        slopes, _ = cq_surrogate(self.receiving, trace.counts, self.program.n_inputs)
        return slopes

    def readout(self, hidden, columns=slice(None), *, integer_only=False):
        """Sum the unary output votes from a selection of receiver columns."""
        words = self.head_matrix[:, columns]
        if integer_only or not words.shape[1]:
            return unary_counts(hidden[:, columns], words & 1, words >> 1,
                                integer_only=integer_only).astype(np.int64, copy=False)
        from .unary_count import UnaryCount
        return UnaryCount(np.stack((words & 1, words >> 1), axis=-1)).forward(hidden[:, columns])

    def scores(self, inputs):
        trace = self.cq_trace(_bit_array(inputs, ndim=2))
        return self.readout(trace.outputs)


    def revised(self, mixer, receiving, head):
        width = self.program.width
        words = _pack(head)
        modules = tuple(
            Module(replace(module.receiver, mixer=u, activation=t), tuple(words[c * width + i]
                   for c in range(self.program.classes)))
            for i, (module, u, t) in enumerate(zip(self.program.modules,
                                                   _pack(mixer.reshape(width, -1)), _pack(receiving), strict=True))
        )
        return replace(self.program, modules=modules)


def _gain_ratios(before, after, targets):
    masses = before + 1
    revised = after + 1
    numerator = masses.sum(axis=1)[:, None] * revised
    denominator = revised.sum(axis=1)[:, None] * masses
    if targets.ndim == 1:
        rows = np.arange(len(targets))
        return numerator[rows, targets], denominator[rows, targets]
    return numerator, denominator


def gain_terms(before, after, targets):
    """Stable per-class weighted terms, or one true-class term per example."""
    numerator, denominator = _gain_ratios(before, after, targets)
    terms = log_count_ratios(numerator, denominator)
    return terms if targets.ndim == 1 else terms * targets


def gain_rows(before, after, targets):
    terms = gain_terms(before, after, targets)
    return terms if targets.ndim == 1 else terms.sum(axis=1)



def log_count_ratios(numerator, denominator):
    delta = numerator - denominator
    # Evaluate the larger-to-smaller ratio so log1p's argument stays away
    # from -1 and swapping executables negates the result exactly.
    return np.sign(delta) * np.log1p(np.abs(delta) / np.minimum(numerator, denominator))
