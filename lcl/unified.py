"""Single-count residual LCL with mass-aware constructive credit."""

from dataclasses import dataclass, replace
from time import process_time

import numpy as np

from .adaptation import complement_moments, receiving_moments
from .constructive import CompiledBank, ShallowProgram, _pack
from .constructive_scale import accumulate_evidence, linear_module_credit
from .count_quant import cq_indices, cq_sparse_bits, cq_surrogate
from .kernels import PackedUnaryCount, _bit_array, unpack_words
from .plasticity import LocalVoteCredit, Plasticity, PlasticityConfig
from .unary_count import UnaryCount
from .unary_head import count_feature_wish


ENTRIES = 16


@dataclass(frozen=True)
class ReaderTrace:
    counts: np.ndarray
    mass: int
    indices: np.ndarray
    addresses: np.ndarray
    outputs: np.ndarray


class Reader:
    def __init__(self, tables):
        self.tables = tables

    def forward(self, counts, mass):
        indices = cq_indices(counts, mass, ENTRIES)
        addresses = np.minimum(indices, ENTRIES - 1)
        outputs = self.tables[np.arange(self.tables.shape[0]), addresses]
        return ReaderTrace(counts, mass, indices, addresses, outputs)

    def backward(self, trace, wish):
        slopes, differences = cq_surrogate(self.tables, trace.counts, trace.mass)
        utility = wish * slopes
        mass_utility = -np.einsum("bi,bi->b", utility, trace.counts, dtype=np.float32, casting="unsafe") / np.float32(trace.mass)
        return utility, mass_utility, differences

    def learn(self, trace, wish, readiness, config):
        moments = receiving_moments(trace, wish, ENTRIES)
        width = self.tables.shape[0]
        offsets = trace.addresses + ENTRIES * np.arange(width)
        visits = np.bincount(offsets.ravel(), minlength=width * ENTRIES).reshape(self.tables.shape)
        scale = np.sqrt(moments.squared * visits.astype(np.float32))
        signed = (1 - 2 * self.tables.astype(np.int8)) * moments.signed
        evidence = np.divide(signed, scale, out=np.zeros_like(signed), where=scale > 0)
        updated = accumulate_evidence(readiness, evidence, config.bit_decay_factor)
        flips = updated >= config.bit_threshold
        if flips.any():
            self.tables ^= flips
        return np.where(flips, 0, updated), int(np.count_nonzero(flips))


@dataclass(frozen=True)
class NetworkTrace:
    readers: tuple
    receivers: tuple
    votes: tuple
    head_inputs: np.ndarray
    head_receiver: object
    scores: np.ndarray


class UnifiedProgram:
    """Published integer executable. Packed evaluation uses activity and negation masks."""

    def __init__(self, banks, readers=(), embedding=None):
        self.banks = [CompiledBank(bank) for bank in banks]
        self.readers = list(readers)
        self.embedding = embedding
        self.embedding_weights = self.embedding_bias = None
        self.masses = ()
        if embedding is not None:
            self.refresh_embedding()
            self.refresh_masses()

    def refresh_embedding(self):
        self.embedding_weights = self.embedding.weights.astype(np.float32)
        self.embedding_bias = self.embedding.bias
        self.packed_embedding = None

    def refresh_masses(self):
        if self.embedding is not None:
            start = self.embedding.bits.shape[1]
            self.masses = (start, *(start + int(width) for width in
                                   np.cumsum([bank.program.width for bank in self.banks[:-1]], dtype=np.int64)))

    def forward(self, inputs, *, packed=False):
        x = _bit_array(inputs, ndim=2)
        readers, receivers, votes = [], [], []
        if self.embedding is not None:
            if x.shape[1] != self.embedding.bits.shape[1]:
                raise ValueError("input width differs from the embedding")
            if packed:
                if self.packed_embedding is None:
                    bits = self.embedding.bits
                    self.packed_embedding = PackedUnaryCount(bits[..., 0], bits[..., 1])
                stream = self.packed_embedding(x).astype(np.int64)
            elif x.shape[1] > 2**24:
                stream = self.embedding.forward(x)
            else:
                stream = (x.astype(np.float32) @ self.embedding_weights.T).astype(np.int64) + self.embedding_bias
            for bank, reader, mass in zip(self.banks[:-1], self.readers[:-1], self.masses[:-1], strict=True):
                read = reader.forward(stream, mass)
                received = bank.cq_trace(read.outputs, integer_only=packed)
                out = bank.cq_packed_readout(received.outputs) if packed else bank.readout(received.outputs)
                readers.append(read)
                receivers.append(received)
                votes.append(out)
                stream = stream + out
            read = self.readers[-1].forward(stream, self.masses[-1])
            readers.append(read)
            x = read.outputs
        head = self.banks[-1]
        if x.shape[1] != head.program.n_inputs:
            raise ValueError("input width differs from the classifier")
        received = head.cq_trace(x, integer_only=packed)
        scores = head.cq_packed_readout(received.outputs) if packed else head.readout(received.outputs)
        return NetworkTrace(tuple(readers), tuple(receivers), tuple(votes), x, received, scores)

    def payload(self):
        return dict(format="unified-lcl-v1", banks=[bank.program.to_payload() for bank in self.banks],
                    readers=[_pack(reader.tables) for reader in self.readers],
                    embedding=None if self.embedding is None else
                    dict(inputs=self.embedding.bits.shape[1],
                         words=_pack(self.embedding.bits.reshape(len(self.embedding.bits), -1))))

    @classmethod
    def from_payload(cls, payload):
        if payload["format"] != "unified-lcl-v1":
            raise ValueError("unknown unified LCL format")
        banks = [ShallowProgram.from_payload(bank) for bank in payload["banks"]]
        readers = [Reader(unpack_words(words, ENTRIES)) for words in payload["readers"]]
        record = payload["embedding"]
        embedding = None
        if record is not None:
            n = record["inputs"]
            embedding = UnaryCount(unpack_words(record["words"], 2 * n).reshape(-1, n, 2))
        return cls(banks, readers, embedding)


class UnifiedPlasticity:
    def __init__(self, inputs, classes, depth, *, width=256, config=PlasticityConfig()):
        if min(inputs, classes, depth, width) < 1:
            raise ValueError("input, classes, depth and width must be positive")
        if config.objective != "count" or config.tanh_scale is not None or config.stochastic_presence:
            raise ValueError("unified LCL requires count CE and deterministic additive accumulators")
        self.config = replace(config, receiving_entries=ENTRIES, cq_bins=True,
                              fixed_threshold=False, surrogate_mixer_credit=None, surrogate_radius=2)
        seeds = np.random.SeedSequence(config.seed).spawn(depth + 1)
        # Keep the head's seed fixed when varying the number of residual blocks.
        interfaces = [(width, width)] * (depth - 1) + [(width, classes)]
        self.layers = [Plasticity(n, m, replace(self.config, seed=int(seed.generate_state(1)[0])))
                       for (n, m), seed in zip(interfaces, [*seeds[2:], seeds[1]], strict=True)]
        embedding = UnaryCount(cq_sparse_bits(np.random.default_rng(seeds[0]), (width, inputs)))
        self.embedding_readiness = np.zeros(embedding.bits.shape, dtype=np.float32)
        readers = []
        self.reader_readiness = []
        for _ in range(depth):
            tables = np.tile(np.arange(ENTRIES) >= ENTRIES // 2, (width, 1)).astype(np.uint8)
            readers.append(Reader(tables))
            self.reader_readiness.append(np.zeros(tables.shape, dtype=np.float32))
        self.network = UnifiedProgram([layer.program() for layer in self.layers], readers, embedding)

    def backward(self, trace, labels):
        if self.network.embedding is None:
            return (), (), None, ()
        banks = self.network.banks
        head = banks[-1]
        wish = count_feature_wish(trace.scores, trace.head_receiver.outputs,
                                  head.cq_output_change, labels)
        wish = (wish * head.cq_slopes(trace.head_receiver)) @ head.cq_weights[0]
        gs, gm, slopes = self.network.readers[-1].backward(trace.readers[-1], wish)
        wishes, credit, diagnostics = [wish], [], [(gs, gm, slopes)]
        for i in range(len(banks) - 2, -1, -1):
            bank, received = banks[i], trace.receivers[i]
            if bank.program.width:
                gains, module_wish = linear_module_credit(bank, received.outputs, gs)
            else:
                gains = module_wish = np.empty((len(gs), 0), dtype=np.float32)
            credit.append(LocalVoteCredit(bank, received.outputs, gs, gains, gm))
            wish = (module_wish * bank.cq_slopes(received)) @ bank.cq_weights[0]
            branch, mass_branch, slopes = self.network.readers[i].backward(trace.readers[i], wish)
            gs, gm = gs + branch, gm + mass_branch
            wishes.append(wish)
            diagnostics.append((gs, gm, slopes))
        return tuple(reversed(credit)), tuple(reversed(wishes)), gs, tuple(reversed(diagnostics))

    def step(self, inputs, labels):
        start = process_time()
        trace = self.network.forward(inputs)
        forwarded = process_time()
        local, wishes, gs, diagnostics = self.backward(trace, labels)
        backward = process_time()
        transitions, flips = [], []
        if gs is not None:
            projection = self.network.embedding
            x = _bit_array(inputs, ndim=2)
            evidence = projection.normalized_evidence(x, complement_moments(x, gs))
            self.embedding_readiness, changed = projection.apply_evidence(
                self.embedding_readiness, evidence, threshold=self.config.bit_threshold,
                decay_factor=self.config.bit_decay_factor)
            flips.append(int(np.count_nonzero(changed)))
            if flips[-1]:
                self.network.refresh_embedding()
            for i, (reader, state, wish) in enumerate(zip(self.network.readers, trace.readers, wishes, strict=True)):
                self.reader_readiness[i], changes = reader.learn(state, wish, self.reader_readiness[i], self.config)
                flips.append(changes)
        fixed_updates = process_time()
        for i, (layer, received, votes, credit) in enumerate(zip(
                self.layers[:-1], trace.receivers, trace.votes, local, strict=True)):
            transitions.append(layer.step(received.inputs, votes, local_credit=credit))
        transitions.append(self.layers[-1].step(trace.head_inputs, trace.scores, labels))
        changed_mass = False
        for i, event in enumerate(transitions):
            if event.added or event.removed or event.refinements:
                self.network.banks[i] = CompiledBank(self.layers[i].program())
                changed_mass |= (i < len(self.layers) - 1 and len(event.added) != len(event.removed))
        if changed_mass:
            self.network.refresh_masses()
        timing = dict(forward=forwarded - start, backward=backward - forwarded,
                      fixed_updates=fixed_updates - backward, constructive=process_time() - fixed_updates)
        return transitions, flips, timing, trace.readers, diagnostics
