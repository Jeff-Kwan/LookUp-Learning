"""Single-count residual LCL with mass-aware constructive credit."""

from dataclasses import dataclass, replace
from time import process_time

import numpy as np

from .adaptation import complement_moments
from .bank_credit import LocalVoteCredit, linear_module_credit
from .constructive import BankProgram, CompiledBank, CQTrace
from .count_loss import count_feature_wish
from .kernels import _bit_array
from .plasticity import Plasticity, PlasticityConfig
from .readers import Reader, ReaderTrace
from .unary_count import CompiledUnaryCount, UnaryCount


@dataclass(frozen=True)
class NetworkTrace:
    readers: tuple[ReaderTrace, ...]
    receivers: tuple[CQTrace, ...]
    votes: tuple[np.ndarray, ...]
    head_inputs: np.ndarray
    head_receiver: CQTrace
    scores: np.ndarray


class UnifiedProgram:
    """Published integer executable. Packed evaluation uses activity and negation masks."""

    def __init__(self, banks, readers=(), embedding=None):
        self.banks = [CompiledBank(bank) for bank in banks]
        self.readers = list(readers)
        self.embedding = embedding
        self.embedding_projection = None
        self.masses = ()
        if embedding is not None:
            self.refresh_embedding()
            self.refresh_masses()

    def refresh_embedding(self):
        self.embedding_projection = CompiledUnaryCount(self.embedding)

    def refresh_masses(self):
        if self.embedding is not None:
            start = self.embedding.bits.shape[1]
            self.masses = (start, *(start + int(width) for width in
                                   np.cumsum([bank.program.width for bank in self.banks[:-1]], dtype=np.int64)))

    def forward(self, inputs, *, packed=False):
        x = _bit_array(inputs, ndim=2)
        readers, receivers, votes = [], [], []
        if self.embedding is not None:
            stream = self.embedding_projection(x, packed=packed)
            for bank, reader, mass in zip(self.banks[:-1], self.readers[:-1], self.masses[:-1], strict=True):
                read = reader.forward(stream, mass)
                received = bank.cq_trace(read.outputs, integer_only=packed)
                out = bank.readout(received.outputs, integer_only=packed)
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
        scores = head.readout(received.outputs, integer_only=packed)
        return NetworkTrace(tuple(readers), tuple(receivers), tuple(votes), x, received, scores)

    def payload(self):
        return dict(format="unified-lcl-v1", banks=[bank.program.to_payload() for bank in self.banks],
                    readers=[reader.to_payload() for reader in self.readers],
                    embedding=None if self.embedding is None else self.embedding.to_payload())

    @classmethod
    def from_payload(cls, payload):
        if payload["format"] != "unified-lcl-v1":
            raise ValueError("unknown unified LCL format")
        banks = [BankProgram.from_payload(bank) for bank in payload["banks"]]
        readers = [Reader.from_payload(words) for words in payload["readers"]]
        record = payload["embedding"]
        embedding = None if record is None else UnaryCount.from_payload(record)
        return cls(banks, readers, embedding)


class UnifiedPlasticity:
    def __init__(self, inputs, classes, depth, *, width=256, config=PlasticityConfig()):
        if min(inputs, classes, depth, width) < 1:
            raise ValueError("input, classes, depth and width must be positive")
        self.config = config
        seeds = np.random.SeedSequence(config.seed).spawn(depth + 1)
        # Keep the head's seed fixed when varying the number of residual blocks.
        interfaces = [(width, width)] * (depth - 1) + [(width, classes)]
        self.layers = [Plasticity(n, m, replace(self.config, seed=int(seed.generate_state(1)[0])))
                       for (n, m), seed in zip(interfaces, [*seeds[2:], seeds[1]], strict=True)]
        embedding = UnaryCount.sparse(np.random.default_rng(seeds[0]), (width, inputs))
        self.embedding_readiness = np.zeros(embedding.bits.shape, dtype=np.float32)
        readers = [Reader.midpoint(width) for _ in range(depth)]
        self.reader_readiness = [np.zeros(reader.tables.shape, dtype=np.float32) for reader in readers]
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
