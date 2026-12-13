"""Published bank representation and packed or affine execution."""

from dataclasses import dataclass, replace
from functools import cached_property
from random import Random

import numpy as np

from .binary_vote import binary_vote
from .count_quant import ENTRIES, cq_read, cq_surrogate
from .kernels import PackedUnaryCount, _bit_array, pack_words, unary_counts, unpack_words


@dataclass(frozen=True)
class Receiver:
    mixer: int
    activation: int | None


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
    binary_vote: bool = False

    @property
    def receiving_entries(self):
        return 0 if self.binary_vote else ENTRIES

    def __post_init__(self):
        if (type(self.n_inputs) is not int or type(self.classes) is not int
                or self.n_inputs < 1 or self.classes < 2):
            raise ValueError("a bank needs inputs and at least two outputs")
        for module in self.modules:
            if (not isinstance(module, Module) or not isinstance(module.receiver, Receiver)
                    or not 0 <= module.receiver.mixer < (1 << (2 * self.n_inputs))
                    or (module.receiver.activation is not None if self.binary_vote else
                        not isinstance(module.receiver.activation, int)
                        or not 0 <= module.receiver.activation < (1 << ENTRIES))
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
                "trainable": [[True, not self.binary_vote] for m in self.modules],
                "receiving_entries": self.receiving_entries}

    @classmethod
    def from_payload(cls, data):
        entries = data.get("receiving_entries")
        if data["format"] != "lcl-shallow-v2" or entries not in (0, ENTRIES):
            raise ValueError("unknown constructive bank encoding")
        modules = tuple(Module(Receiver(mixer, table), tuple(outputs))
                        for mixer, table, *outputs in data["modules"])
        return cls(data["n_inputs"], data["classes"], modules, binary_vote=entries == 0)


def initialize(n_inputs, classes, width, seed, *, binary_vote=False):
    """Draw the ordinary random unary mixers and midpoint receivers."""
    if type(width) is not int or width < 1:
        raise ValueError("prospective width must be positive")
    mixer_rng = Random(f"dense mixer {seed}")
    output_rng = Random(f"dense unary head {seed}")
    midpoint = None if binary_vote else (1 << ENTRIES) - (1 << (ENTRIES // 2))
    outputs = [tuple(output_rng.getrandbits(2) for _ in range(width)) for _ in range(classes)]
    modules = tuple(Module(Receiver(mixer_rng.getrandbits(2 * n_inputs), midpoint), words)
                    for words in zip(*outputs, strict=True))
    return BankProgram(n_inputs, classes, modules, binary_vote=binary_vote)


@dataclass(frozen=True)
class CQTrace:
    inputs: np.ndarray
    counts: np.ndarray
    indices: np.ndarray | None
    addresses: np.ndarray | None
    outputs: np.ndarray


class CompiledBank:
    """Vectorized execution of an immutable program, without optimizer arrays."""

    def __init__(self, program):
        self.program = program
        width, n_inputs, classes = program.width, program.n_inputs, program.classes
        self.mixer = unpack_words([m.receiver.mixer for m in program.modules], 2 * n_inputs).reshape(width, n_inputs, 2)
        self.receiving = (np.empty((width, 0), dtype=np.uint8) if program.binary_vote else
                          unpack_words([m.receiver.activation for m in program.modules], ENTRIES))
        self.head = unpack_words([m.outputs[c] for c in range(classes) for m in program.modules], 2)
        self.head_matrix = np.packbits(self.head, axis=1, bitorder="little").reshape(classes, width)
        for array in (self.mixer, self.receiving, self.head, self.head_matrix):
            array.setflags(write=False)

    @cached_property
    def cq_weights(self):
        weights = self.mixer[..., 1].astype(np.float32) - self.mixer[..., 0]
        return weights, self.mixer[..., 0].sum(axis=1, dtype=np.int32)

    @cached_property
    def cq_abs_weights(self):
        return np.abs(self.cq_weights[0])

    @cached_property
    def cq_output_change(self):
        return (self.head_matrix >> 1).astype(np.int8) - (self.head_matrix & 1).astype(np.int8)

    @cached_property
    def cq_readout_affine(self):
        weights = self.cq_output_change.astype(np.float32)
        return weights, np.abs(weights), (self.head_matrix & 1).sum(axis=1, dtype=np.int64)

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
        if self.program.binary_vote:
            return CQTrace(inputs, counts, None, None, binary_vote(counts, self.program.n_inputs))
        indices, addresses, outputs = cq_read(self.receiving, counts, self.program.n_inputs)
        return CQTrace(inputs, counts, indices, addresses, outputs)

    def cq_slopes(self, trace):
        slopes, _ = cq_surrogate(self.receiving, trace.counts, self.program.n_inputs)
        return slopes

    def readout(self, hidden, columns=slice(None), *, integer_only=False):
        """Sum the unary output votes from a selection of receiver columns."""
        if isinstance(columns, slice) and columns == slice(None):
            if integer_only:
                return self.cq_packed_readout(hidden).astype(np.int64, copy=False)
            if 0 < self.program.width <= 2**24:
                weights, _, bias = self.cq_readout_affine
                return (hidden.astype(np.float32, copy=False) @ weights.T).astype(np.int64) + bias
        words = self.head_matrix[:, columns]
        return unary_counts(hidden[:, columns], words & 1, words >> 1,
                            integer_only=integer_only).astype(np.int64, copy=False)

    def scores(self, inputs):
        trace = self.cq_trace(_bit_array(inputs, ndim=2))
        return self.readout(trace.outputs)

    def revised(self, mixer, receiving, head):
        width = self.program.width
        words = pack_words(head)
        tables = (None,) * width if self.program.binary_vote else pack_words(receiving)
        modules = tuple(
            Module(replace(module.receiver, mixer=u, activation=t), tuple(words[c * width + i]
                   for c in range(self.program.classes)))
            for i, (module, u, t) in enumerate(zip(self.program.modules,
                                                   pack_words(mixer.reshape(width, -1)), tables, strict=True))
        )
        return replace(self.program, modules=modules)
