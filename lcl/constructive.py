"""Published bank representation and packed or affine execution."""

from copy import copy
from dataclasses import dataclass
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
        _check_intervention_width(self.classes, self.width)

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


def _check_intervention_width(classes, width):
    if 2 * classes * (width + 2) ** 2 > np.iinfo(np.int64).max:
        raise OverflowError("class-score intervention products must fit int64")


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
    """Read-only array snapshot for execution and prospective development."""

    _DERIVED = {
        "mixer": ("cq_weights", "cq_abs_weights", "cq_packed_mixer"),
        "head": ("head_matrix", "cq_output_change", "cq_readout_affine", "cq_packed_readout"),
        "receiving": (),
    }

    def __init__(self, program):
        self.n_inputs = program.n_inputs
        self.classes = program.classes
        self.binary_vote = program.binary_vote
        self.receiving_entries = program.receiving_entries
        self._published_modules = program.modules
        self.program = program
        self._set_parameters(self._decode(program.modules))

    @property
    def width(self):
        return len(self.mixer)

    def _decode(self, modules):
        """Decode only the modules entering this array snapshot."""
        width = len(modules)
        mixer = unpack_words([m.receiver.mixer for m in modules], 2 * self.n_inputs)
        receiving = (np.empty((width, 0), dtype=np.uint8) if self.binary_vote else
                     unpack_words([m.receiver.activation for m in modules], self.receiving_entries))
        words = np.array([m.outputs for m in modules], dtype=np.uint8).reshape(width, self.classes).T
        head = np.stack((words & 1, words >> 1), axis=-1).reshape(-1, 2)
        return dict(mixer=mixer.reshape(width, self.n_inputs, 2), receiving=receiving, head=head)

    def _set_parameters(self, arrays):
        for name, bits in arrays.items():
            bits.setflags(write=False)
            setattr(self, name, bits)
            for cache in self._DERIVED[name]:
                self.__dict__.pop(cache, None)

    @cached_property
    def program(self):
        modules = self._published_modules
        if modules is None:
            modules = self.export_modules(np.arange(self.width))
        return BankProgram(self.n_inputs, self.classes, modules, self.binary_vote)

    def export_modules(self, slots):
        """Snapshot selected prospects for publication, refinement, or export."""
        if not len(slots):
            return ()
        mixers = pack_words(self.mixer[slots].reshape(len(slots), 2 * self.n_inputs))
        tables = (None,) * len(slots) if self.binary_vote else pack_words(self.receiving[slots])
        outputs = self.head_matrix[:, slots].T.tolist()
        return tuple(Module(Receiver(mixer, table), tuple(words))
                     for mixer, table, words in zip(mixers, tables, outputs, strict=True))

    def with_updates(self, arrays, replacements):
        """Adopt developed arrays and install only the renewed or recycled slots."""
        if not arrays and not replacements:
            return self
        updated = copy(self)
        updated.__dict__.pop("program", None)
        updated._published_modules = None
        if replacements:
            slots = list(replacements)
            incoming = self._decode(tuple(replacements.values()))
            for name, bits in incoming.items():
                if name == "receiving" and self.binary_vote:
                    continue
                if name not in arrays:
                    arrays[name] = getattr(self, name).copy()
                if name == "head":
                    arrays[name].reshape(self.classes, self.width, 2)[:, slots] = bits.reshape(self.classes, -1, 2)
                else:
                    arrays[name][slots] = bits
        updated._set_parameters(arrays)
        return updated

    def republish(self, modules):
        """Carry over existing module rows and decode only new or refined modules."""
        _check_intervention_width(self.classes, len(modules))
        positions = {id(module): i for i, module in enumerate(self._published_modules)}
        source = np.fromiter((positions.get(id(module), -1) for module in modules),
                             dtype=np.intp, count=len(modules))
        new = np.flatnonzero(source < 0)
        if self.width:
            indices = np.maximum(source, 0)
            mixer = self.mixer[indices]
            receiving = self.receiving[indices]
            head = np.take(self.head.reshape(self.classes, self.width, 2), indices, axis=1)
        else:
            mixer = np.empty((len(modules), self.n_inputs, 2), dtype=np.uint8)
            receiving = np.empty((len(modules), self.receiving_entries), dtype=np.uint8)
            head = np.empty((self.classes, len(modules), 2), dtype=np.uint8)
        if len(new):
            incoming = self._decode(tuple(modules[i] for i in new))
            mixer[new] = incoming["mixer"]
            receiving[new] = incoming["receiving"]
            head[:, new] = incoming["head"].reshape(self.classes, len(new), 2)
        updated = copy(self)
        updated.__dict__.pop("program", None)
        updated._published_modules = modules
        updated._set_parameters(dict(mixer=mixer, receiving=receiving, head=head.reshape(-1, 2)))
        return updated

    @cached_property
    def head_matrix(self):
        words = (self.head[:, 0] | (self.head[:, 1] << 1)).reshape(self.classes, self.width)
        words.setflags(write=False)
        return words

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
        elif self.n_inputs > 2**24:
            counts = unary_counts(inputs, self.mixer[..., 0], self.mixer[..., 1])
        else:
            weights, bias = self.cq_weights
            counts = (inputs.astype(np.float32, copy=False) @ weights.T).astype(np.int32) + bias
        if self.binary_vote:
            return CQTrace(inputs, counts, None, None, binary_vote(counts, self.n_inputs))
        indices, addresses, outputs = cq_read(self.receiving, counts, self.n_inputs)
        return CQTrace(inputs, counts, indices, addresses, outputs)

    def cq_slopes(self, trace):
        slopes, _ = cq_surrogate(self.receiving, trace.counts, self.n_inputs)
        return slopes

    def readout(self, hidden, columns=slice(None), *, integer_only=False):
        """Sum the unary output votes from a selection of receiver columns."""
        if isinstance(columns, slice) and columns == slice(None):
            if integer_only:
                return self.cq_packed_readout(hidden).astype(np.int64, copy=False)
            if 0 < self.width <= 2**24:
                weights, _, bias = self.cq_readout_affine
                return (hidden.astype(np.float32, copy=False) @ weights.T).astype(np.int64) + bias
        words = self.head_matrix[:, columns]
        return unary_counts(hidden[:, columns], words & 1, words >> 1,
                            integer_only=integer_only).astype(np.int64, copy=False)

    def scores(self, inputs):
        trace = self.cq_trace(_bit_array(inputs, ndim=2))
        return self.readout(trace.outputs)
