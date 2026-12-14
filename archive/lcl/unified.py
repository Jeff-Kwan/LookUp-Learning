"""Pre-normalized integer residual LCL with constructive credit."""

from dataclasses import dataclass, replace
from time import process_time

import numpy as np

from .adaptation import complement_moments
from .bank_credit import LocalVoteCredit, linear_module_credit
from .constructive import BankProgram, CompiledBank, CQTrace
from .kernels import _bit_array
from .plasticity import Plasticity, PlasticityConfig
from .readers import Reader, ReaderTrace
from .scheduling import run_updates
from .terminal_credit import TerminalCredit
from .unary_count import CompiledUnaryCount, UnaryCount
from .zoom_norm import ZoomNormTrace, zoom_norm, zoom_norm_backward


DEFAULT_UD_LCL_CONFIG = PlasticityConfig(population=128, module_penalty=3e-5, restart=1e-3,
                                       surrogate_radius=1 / 64)
DEFAULT_UD_LCL_DEPTH = 2


@dataclass(frozen=True)
class NetworkTrace:
    readers: tuple[ReaderTrace, ...]
    receivers: tuple[CQTrace, ...]
    votes: tuple[np.ndarray, ...]
    head_inputs: np.ndarray
    head_receiver: CQTrace
    scores: np.ndarray
    norms: tuple[ZoomNormTrace, ...]


class UnifiedProgram:
    """Published integer executable. Packed evaluation uses activity and negation masks."""

    def __init__(self, banks, readers, embedding):
        self.banks = [CompiledBank(bank) for bank in banks]
        self.readers = list(readers)
        if not self.banks or len(self.readers) != len(self.banks):
            raise ValueError("UD-LCL requires one stream reader per bank")
        self.embedding = embedding
        self.refresh_embedding()

    def refresh_embedding(self):
        self.embedding_projection = CompiledUnaryCount(self.embedding)

    def forward(self, inputs, *, packed=False):
        x = _bit_array(inputs, ndim=2)
        readers, receivers, votes, norms = [], [], [], []
        stream = self.embedding_projection(x, packed=packed)
        for bank, reader in zip(self.banks[:-1], self.readers[:-1], strict=True):
            norm = zoom_norm(stream)
            read = reader.forward(norm.counts, norm.mass)
            received = bank.cq_trace(read.outputs, integer_only=packed)
            out = bank.readout(received.outputs, integer_only=packed)
            norms.append(norm)
            readers.append(read)
            receivers.append(received)
            votes.append(out)
            stream = stream + out

        norm = zoom_norm(stream)
        read = self.readers[-1].forward(norm.counts, norm.mass)
        norms.append(norm)
        readers.append(read)
        x = read.outputs
        head = self.banks[-1]
        if x.shape[1] != head.n_inputs:
            raise ValueError("input width differs from the classifier")
        received = head.cq_trace(x, integer_only=packed)
        scores = head.readout(received.outputs, integer_only=packed)
        return NetworkTrace(tuple(readers), tuple(receivers), tuple(votes), x, received, scores, tuple(norms))

    def payload(self):
        return dict(format="unified-lcl-v2", banks=[bank.program.to_payload() for bank in self.banks],
                    readers=[reader.to_payload() for reader in self.readers],
                    embedding=self.embedding.to_payload())

    @classmethod
    def from_payload(cls, payload):
        if payload["format"] != "unified-lcl-v2":
            raise ValueError("UD-LCL requires a canonical pre-norm v2 checkpoint")
        banks = [BankProgram.from_payload(bank) for bank in payload["banks"]]
        readers = [Reader.from_payload(words) for words in payload["readers"]]
        return cls(banks, readers, UnaryCount.from_payload(payload["embedding"]))


class UnifiedPlasticity:
    def __init__(self, inputs, classes, depth=DEFAULT_UD_LCL_DEPTH, *, width=256,
                 config=DEFAULT_UD_LCL_CONFIG, ordinary_embedding=False):
        if min(inputs, classes, depth, width) < 1:
            raise ValueError("input, classes, depth and width must be positive")
        self.config = config
        seeds = np.random.SeedSequence(config.seed).spawn(depth + 1)
        # Keep the head's seed fixed when varying the number of residual blocks.
        interfaces = [(width, width)] * (depth - 1) + [(width, classes)]
        self.layers = [Plasticity(n, m, replace(self.config, seed=int(seed.generate_state(1)[0])))
                       for (n, m), seed in zip(interfaces, [*seeds[2:], seeds[1]], strict=True)]
        rng = np.random.default_rng(seeds[0])
        embedding = (UnaryCount(rng.integers(2, size=(width, inputs, 2), dtype=np.uint8)) if ordinary_embedding
                     else UnaryCount.sparse(rng, (width, inputs)))
        self.embedding_readiness = np.zeros(embedding.bits.shape, dtype=np.float32)
        readers = [Reader.midpoint(width) for _ in range(depth)]
        self.reader_readiness = [np.zeros(reader.tables.shape, dtype=np.float32) for reader in readers]
        self.network = UnifiedProgram([layer.program() for layer in self.layers], readers, embedding)

    def backward(self, trace, labels, *, terminal=None):
        banks = self.network.banks
        head = banks[-1]
        if terminal is None:
            terminal = TerminalCredit(head, trace.head_receiver.outputs, trace.scores, labels)
        radius = self.config.surrogate_radius
        wish = terminal.feature_wish()
        wish = (wish * head.cq_slopes(trace.head_receiver, radius)) @ head.cq_weights[0]
        gs, gm, slopes = self.network.readers[-1].backward(trace.readers[-1], wish, radius=radius)
        gs, _ = zoom_norm_backward(trace.norms[-1], gs, gm)
        wishes, credit, diagnostics = [wish], [], [(gs, slopes)]
        for i in range(len(banks) - 2, -1, -1):
            bank, received = banks[i], trace.receivers[i]
            if bank.width:
                gains, module_wish = linear_module_credit(bank, received.outputs, gs)
            else:
                gains = module_wish = np.empty((len(gs), 0), dtype=np.float32)
            credit.append(LocalVoteCredit(bank, received.outputs, gs, gains))
            wish = (module_wish * bank.cq_slopes(received, radius)) @ bank.cq_weights[0]
            branch, mass_branch, slopes = self.network.readers[i].backward(trace.readers[i], wish, radius=radius)
            branch, _ = zoom_norm_backward(trace.norms[i], branch, mass_branch)
            gs = gs + branch
            wishes.append(wish)
            diagnostics.append((gs, slopes))
        return tuple(reversed(credit)), tuple(reversed(wishes)), gs, tuple(reversed(diagnostics))

    def _learn_embedding(self, inputs, utility):
        projection = self.network.embedding
        x = _bit_array(inputs, ndim=2)
        evidence = projection.normalized_evidence(x, complement_moments(x, utility))
        self.embedding_readiness, changed = projection.apply_evidence(
            self.embedding_readiness, evidence, threshold=self.config.bit_threshold,
            decay_factor=self.config.bit_decay_factor)
        flips = int(np.count_nonzero(changed))
        if flips:
            self.network.refresh_embedding()
        return flips

    def _learn_reader(self, index, trace, wish):
        reader = self.network.readers[index]
        self.reader_readiness[index], flips = reader.learn(
            trace, wish, self.reader_readiness[index], self.config)
        return flips

    def _learn_bank(self, index, trace, terminal, credit):
        layer = self.layers[index]
        if index == len(self.layers) - 1:
            return layer.step(trace.head_inputs, trace.scores, terminal_credit=terminal)
        return layer.step(trace.receivers[index].inputs, trace.votes[index], local_credit=credit[index])

    def _publish_banks(self, transitions):
        for i, event in enumerate(transitions):
            if event.added or event.removed or event.refinements:
                self.network.banks[i] = self.layers[i].published_bank(self.network.banks[i])

    def step(self, inputs, labels, *, executor=None):
        start = process_time()
        trace = self.network.forward(inputs)
        forwarded = process_time()
        terminal = TerminalCredit(self.network.banks[-1], trace.head_receiver.outputs, trace.scores, labels)
        local, wishes, gs, diagnostics = self.backward(trace, labels, terminal=terminal)
        backward = process_time()

        fixed_jobs = [(self._learn_embedding, (inputs, gs))]
        fixed_jobs.extend((self._learn_reader, (i, state, wish))
                          for i, (state, wish) in enumerate(zip(trace.readers, wishes, strict=True)))
        bank_jobs = [(self._learn_bank, (i, trace, terminal, local)) for i in range(len(self.layers))]
        timing = dict(forward=forwarded - start, backward=backward - forwarded)
        if executor is None:
            flips = [update(*args) for update, args in fixed_jobs]
            fixed_updates = process_time()
            transitions = [update(*args) for update, args in bank_jobs]
            self._publish_banks(transitions)
            timing.update(fixed_updates=fixed_updates - backward, constructive=process_time() - fixed_updates)
        else:
            # Start with the classifier and collect bank events in program order.
            changes = run_updates(executor, (*reversed(bank_jobs), *fixed_jobs))
            transitions = list(reversed(changes[:len(bank_jobs)]))
            flips = changes[len(bank_jobs):]
            self._publish_banks(transitions)
            timing["parallel_updates"] = process_time() - backward
        return transitions, flips, timing, trace.readers, diagnostics
