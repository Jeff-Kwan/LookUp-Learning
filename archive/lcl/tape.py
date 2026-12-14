"""Dense Tape LCL with append-only Boolean features and exact local credit."""

from dataclasses import dataclass, replace
from time import process_time

import numpy as np

from .adaptation import complement_moments
from .bank_credit import LocalVoteCredit, linear_module_credit
from .constructive import BankProgram, CompiledBank, CQTrace, initialize
from .count_quant import ENTRIES, cq_directional, cq_surrogate
from .plasticity import Established, Plasticity, PlasticityConfig
from .readers import Reader, ReaderTrace
from .tape_credit import TapeVoteCredit
from .terminal_credit import TerminalCredit
from .unary_count import CompiledUnaryCount, UnaryCount, directional_input_wish
from .zoom_norm import ZoomNormTrace, zoom_norm, zoom_norm_backward


class _ZoomReader(Reader):
    """Normalize the embedding or a block's export counts before addressing."""

    def forward(self, counts, mass):
        normalized = zoom_norm(counts)
        return super().forward(normalized.counts, normalized.mass)

    def backward(self, trace, wish):
        count_credit, mass_credit, differences = super().backward(trace, wish)
        utility, _ = zoom_norm_backward(ZoomNormTrace(trace.counts, trace.mass), count_credit, mass_credit)
        return utility, None, differences


@dataclass(frozen=True)
class TapeTrace:
    inputs: np.ndarray
    tape: np.ndarray
    embedding: ReaderTrace
    receivers: tuple[CQTrace, ...]
    exports: tuple[ReaderTrace, ...]
    head: CQTrace
    scores: np.ndarray


class TapeProgram:
    """Published DT-LCL executable, with packed or affine integer counts."""

    def __init__(self, banks, embedding, readers, *, head_reads_embedding=True):
        self.banks = [CompiledBank(bank) for bank in banks]
        self.embedding = embedding
        self.readers = list(readers)
        self.zoom_readers = isinstance(self.readers[0], _ZoomReader) if self.readers else False
        if not banks:
            raise ValueError("DT-LCL requires a classifier")
        if len(readers) != len(banks):
            raise ValueError("DT-LCL requires an embedding reader and one reader per tape block")
        widths = [embedding.bits.shape[0], *(bank.classes for bank in banks[:-1])]
        self.prefixes = tuple(np.cumsum(widths, dtype=np.intp).tolist())
        self.head_start = 0 if head_reads_embedding else widths[0]
        if (any(reader.tables.shape != (width, ENTRIES) for reader, width in zip(readers, widths))
                or any(bank.n_inputs != prefix for bank, prefix in zip(banks[:-1], self.prefixes[:-1], strict=True))
                or banks[-1].n_inputs != self.prefixes[-1] - self.head_start):
            raise ValueError("DT-LCL bank interfaces must match the tape slices")
        self.refresh_embedding()

    def refresh_embedding(self):
        self.embedding_projection = CompiledUnaryCount(self.embedding)

    def forward(self, inputs, *, packed=False):
        x = self.embedding._inputs(inputs)
        counts = self.embedding_projection(x, packed=packed)
        tape = np.empty((len(x), self.prefixes[-1]), dtype=np.uint8)
        embedded = self.readers[0].forward(counts, x.shape[1])
        tape[:, :self.prefixes[0]] = embedded.outputs
        receivers, exports = [], []
        for i, bank in enumerate(self.banks[:-1]):
            n, next_n = self.prefixes[i:i + 2]
            received = bank.cq_trace(tape[:, :n], integer_only=packed)
            votes = bank.readout(received.outputs, integer_only=packed)
            exported = self.readers[i + 1].forward(votes, bank.width)
            tape[:, n:next_n] = exported.outputs
            receivers.append(received)
            exports.append(exported)
        head, scores = self.classify(tape, packed=packed)
        return TapeTrace(x, tape, embedded, tuple(receivers), tuple(exports), head, scores)

    def classify(self, tape, *, packed=False):
        head = self.banks[-1]
        received = head.cq_trace(tape[:, self.head_start:], integer_only=packed)
        return received, head.readout(received.outputs, integer_only=packed)

    def embedding_input_wish(self, trace, wish):
        """Project embedding wishes onto the original input bits on demand."""
        read = trace.embedding
        if self.zoom_readers:
            utility, _, _ = self.readers[0].backward(read, wish)
            return utility @ self.embedding_projection.weights
        gains = cq_directional(self.readers[0].tables, read.counts, read.mass, read.outputs, wish)
        return directional_input_wish(trace.inputs, self.embedding_projection.weights, self.embedding_projection.abs_weights, *gains)

    def payload(self):
        payload = dict(format="dense-tape-lcl-v1", banks=[b.program.to_payload() for b in self.banks],
                    readers=[reader.to_payload() for reader in self.readers],
                    embedding=self.embedding.to_payload())
        if self.head_start:
            payload["head_reads_embedding"] = False
        if self.zoom_readers:
            payload["zoom_readers"] = True
        return payload

    @classmethod
    def from_payload(cls, payload):
        if payload["format"] != "dense-tape-lcl-v1":
            raise ValueError("unknown DT-LCL format")
        banks = [BankProgram.from_payload(bank) for bank in payload["banks"]]
        reader_class = _ZoomReader if payload.get("zoom_readers") else Reader
        readers = [reader_class.from_payload(words) for words in payload["readers"]]
        embedding = UnaryCount.from_payload(payload["embedding"])
        return cls(banks, embedding, readers, head_reads_embedding=payload.get("head_reads_embedding", True))


def _coverage(*arrays):
    return sum(int(np.count_nonzero(a)) for a in arrays), sum(a.size for a in arrays)


def _bank_wish(bank, received, wish, *, smooth=False):
    if smooth:
        utility = wish * bank.cq_slopes(received)
        return utility @ bank.cq_weights[0], _coverage(utility)
    gains = cq_directional(bank.receiving, received.counts, bank.n_inputs, received.outputs, wish)
    upstream = directional_input_wish(received.inputs, bank.cq_weights[0], bank.cq_abs_weights, *gains)
    return upstream, _coverage(*gains)


class TapePlasticity:
    def __init__(self, inputs, classes, depth, *, width=256, growth=64, config=PlasticityConfig(),
                 head_reads_embedding=True, seed_intermediate=False, smooth=False, zoom_readers=False):
        if min(inputs, depth, width) < 1 or min(classes, growth) < 2:
            raise ValueError("DT-LCL needs positive input, depth and embedding, and at least two exports and classes")
        self.config = config
        self.smooth = smooth or zoom_readers
        seeds = np.random.SeedSequence(config.seed).spawn(depth + 1)
        interfaces = [(width + i * growth, growth) for i in range(depth - 1)]
        if depth == 1 and not head_reads_embedding:
            raise ValueError("an exports-only classifier requires at least one intermediate tape block")
        interfaces.append(((width if head_reads_embedding else 0) + (depth - 1) * growth, classes))
        self.layers = [Plasticity(n, m, replace(config, seed=int(seed.generate_state(1)[0])), directional=True,
                                  smooth=self.smooth)
                       for (n, m), seed in zip(interfaces, [*seeds[2:], seeds[1]], strict=True)]
        if seed_intermediate:
            for layer in self.layers[:-1]:
                program = initialize(layer.interface.n_inputs, growth, 1, f"published {layer.config.seed}")
                layer.active.append(Established(program.modules[0], birth=0, readiness=0., identity=0))
                layer.next_identity = 1
        embedding = UnaryCount.sparse(np.random.default_rng(seeds[0]), (width, inputs))
        self.embedding_readiness = np.zeros(embedding.bits.shape, dtype=np.float32)
        reader_class = _ZoomReader if zoom_readers else Reader
        readers = [reader_class.midpoint(n) for n in [width] + [growth] * (depth - 1)]
        self.reader_readiness = [np.zeros(reader.tables.shape, dtype=np.float32) for reader in readers]
        self.network = TapeProgram([layer.program() for layer in self.layers], embedding, readers,
                                   head_reads_embedding=head_reads_embedding)

    def backward(self, trace, labels, *, terminal=None):
        network = self.network
        tape_wish = np.empty(trace.tape.shape, dtype=np.float32)
        head = network.banks[-1]
        if terminal is None:
            terminal = TerminalCredit(head, trace.head.outputs, trace.scores, labels)
        hidden_wish = terminal.feature_wish()
        tape_wish[:, :network.head_start] = 0
        tape_wish[:, network.head_start:], head_coverage = _bank_wish(head, trace.head, hidden_wish,
                                                                     smooth=self.smooth)
        coverage = [dict(hidden_wish=_coverage(hidden_wish), input_directional=head_coverage)]
        block_credit = []
        for i in range(len(trace.exports) - 1, -1, -1):
            n, next_n = network.prefixes[i:i + 2]
            exported, received = trace.exports[i], trace.receivers[i]
            bank = network.banks[i]
            wish = tape_wish[:, n:next_n]
            weights, abs_weights, _ = bank.cq_readout_affine
            linear_exports = self.smooth and (network.zoom_readers or exported.mass)
            if self.smooth:
                reader = network.readers[i + 1]
                if linear_exports:
                    utility, mass_utility, _ = reader.backward(exported, wish)
                    gains, hidden_wish = linear_module_credit(bank, received.outputs, utility)
                else:
                    # No count derivative exists at zero mass. Keep exact proposals for the first admission.
                    utility = np.zeros_like(wish)
                    hidden_wish = np.zeros_like(received.outputs, dtype=np.float32)
                output_coverage = _coverage(utility)
            else:
                tables = network.readers[i + 1].tables
                gains = cq_directional(tables, exported.counts, exported.mass, exported.outputs, wish)
                hidden_wish = directional_input_wish(received.outputs, weights, abs_weights, *gains)
                output_coverage = _coverage(*gains)
            upstream, mixing_coverage = _bank_wish(bank, received, hidden_wish, smooth=self.smooth)
            tape_wish[:, :n] += upstream
            if linear_exports:
                block_credit.append(LocalVoteCredit(bank, received.outputs, utility, gains, mass_utility, wish))
            else:
                tables = network.readers[i + 1].tables
                block_credit.append(TapeVoteCredit(bank, received.outputs, tables, exported, wish))
            coverage.append(dict(export_wish=_coverage(wish), output_directional=output_coverage,
                                 hidden_wish=_coverage(hidden_wish), input_directional=mixing_coverage))
        return tuple(reversed(block_credit)), tape_wish[:, :network.prefixes[0]], tuple(reversed(coverage))

    def step(self, inputs, labels):
        start = process_time()
        network = self.network
        trace = network.forward(inputs)
        forwarded = process_time()
        terminal = TerminalCredit(network.banks[-1], trace.head.outputs, trace.scores, labels)
        local, embedding_wish, coverage = self.backward(trace, labels, terminal=terminal)
        backward = process_time()

        # Each bank uses the same published tape, counts, tables and wishes.
        events = [layer.step(received.inputs, exported.counts, local_credit=credit)
                  for layer, received, exported, credit in zip(
                      self.layers[:-1], trace.receivers, trace.exports, local, strict=True)]
        events.append(self.layers[-1].step(trace.head.inputs, trace.scores, terminal_credit=terminal))
        for i, event in enumerate(events):
            if event.added or event.removed or event.refinements:
                network.banks[i] = self.layers[i].published_bank(network.banks[i])
        constructed = process_time()

        embedding = network.embedding
        read = trace.embedding
        if network.zoom_readers:
            utility, _, _ = network.readers[0].backward(read, embedding_wish)
        elif self.smooth:
            slopes, _ = cq_surrogate(network.readers[0].tables, read.counts, read.mass)
            utility = embedding_wish * slopes
        if self.smooth:
            moments = complement_moments(trace.inputs, utility)
            embedding_coverage = _coverage(utility)
        else:
            plus, minus = cq_directional(network.readers[0].tables, read.counts, read.mass, read.outputs, embedding_wish)
            moments = complement_moments(trace.inputs, plus, minus, bits=embedding.bits)
            embedding_coverage = _coverage(plus, minus)
        evidence = embedding.normalized_evidence(trace.inputs, moments)
        self.embedding_readiness, changed = embedding.apply_evidence(
            self.embedding_readiness, evidence, threshold=self.config.bit_threshold,
            decay_factor=self.config.bit_decay_factor)
        embedding_flips = int(np.count_nonzero(changed))
        if embedding_flips:
            network.refresh_embedding()

        fixed = dict(embedding_mixer_flips=embedding_flips, embedding_mixer=_coverage(evidence),
                     embedding_wish=_coverage(embedding_wish), embedding_directional=embedding_coverage)
        for i, reader in enumerate(network.readers):
            if i == 0:
                state, wish, diagnostics = trace.embedding, embedding_wish, fixed
            else:
                state, wish, diagnostics = trace.exports[i - 1], local[i - 1].wish, coverage[i - 1]
            evidence = reader.evidence(state, wish)
            self.reader_readiness[i], flips = reader.apply_evidence(evidence, self.reader_readiness[i], self.config)
            diagnostics.update(reader_flips=flips, reader=_coverage(evidence))
        timing = dict(forward=forwarded - start, backward=backward - forwarded,
                      constructive=constructed - backward, fixed_updates=process_time() - constructed)
        return events, fixed, coverage, timing
