"""Compose integer primitives into an ICL residual network."""

from dataclasses import dataclass

import numpy as np

from . import cqlut
from .count_loss import check_intervention_width, terminal_evidence
from .kernels import _bit_array, pack_words, unpack_words
from .unary_count import UnaryCount
from .zoom_norm import ZoomNormTrace, zoom_norm, zoom_norm_backward


@dataclass(frozen=True)
class ICLTrace:
    features: tuple[np.ndarray, ...]
    readers: tuple[cqlut.CQLUTTrace | None, ...]
    counts: tuple[np.ndarray, ...]
    norms: tuple[ZoomNormTrace, ...]
    stream_masses: tuple[int, ...]

    @property
    def scores(self):
        return self.counts[-1]


@dataclass(frozen=True)
class ICLProgram:
    """A published executable in embedding, residual pairs, head order."""

    mixers: tuple[UnaryCount, ...]
    tables: tuple[np.ndarray | None, ...]

    def __post_init__(self):
        if (len(self.mixers) < 2 or len(self.mixers) % 2 or len(self.tables) != len(self.mixers)
                or self.tables[0] is not None):
            raise ValueError("ICL requires an embedding, zero or more residual pairs, and a classifier")
        for mixer, table in zip(self.mixers[1:], self.tables[1:], strict=True):
            if table is None or table.shape != (mixer.input_width, cqlut.ENTRIES):
                raise ValueError("ICL requires one CQLUT per non-embedding input")
            table.setflags(write=False)
        width = self.mixers[0].output_width
        for i in range(1, len(self.mixers) - 1, 2):
            first, second = self.mixers[i:i + 2]
            if (first.input_width != width or first.output_width != second.input_width
                    or second.output_width != width):
                raise ValueError("ICL residual widths must align")
        if self.mixers[-1].input_width != width:
            raise ValueError("ICL head must read the residual stream width")
        check_intervention_width(self.mixers[-1].output_width, width)

    @property
    def stage_bits(self):
        return tuple(mixer.bits.size + (0 if table is None else table.size)
                     for mixer, table in zip(self.mixers, self.tables, strict=True))

    @classmethod
    def initialize(cls, inputs, classes, blocks=0, *, width=256, hidden_width=128, seed=42,
                   sparse_projections=False, ordinary_embedding=False):
        if min(inputs, classes, width, hidden_width) < 1 or blocks < 0:
            raise ValueError("ICL dimensions must be positive and residual block count nonnegative")
        # Preserve embedding and classifier seeds as residual blocks are added.
        embedding_seed, head_seed, *residual_seeds = np.random.SeedSequence(seed).spawn(2 + 2 * blocks)
        seeds = (embedding_seed, *residual_seeds, head_seed)
        branch = [(width, hidden_width), (hidden_width, width)]
        interfaces = [(inputs, width), *branch * blocks, (width, classes)]
        mixers, tables = [], []
        for i, ((n, m), seed) in enumerate(zip(interfaces, seeds, strict=True)):
            embedding = i == 0
            sparse = not ordinary_embedding if embedding else sparse_projections
            mixers.append(UnaryCount.initialize(np.random.default_rng(seed), n, m, sparse=sparse))
            tables.append(None if embedding else cqlut.midpoint(n))
        return cls(tuple(mixers), tuple(tables))

    def forward(self, inputs, *, packed=False):
        inputs = _bit_array(inputs, ndim=2)
        embedding = self.mixers[0]
        stream = embedding.forward(inputs, packed=packed)
        features, readers, counts = [inputs], [None], [stream]
        norms, masses = [], [embedding.input_width]

        def read_and_count(i, votes, mass):
            reader = cqlut.forward(self.tables[i], votes, mass)
            projected = self.mixers[i].forward(reader.outputs, packed=packed)
            readers.append(reader)
            features.append(reader.outputs)
            counts.append(projected)
            return projected

        for i in range(1, len(self.mixers) - 1, 2):
            norm = zoom_norm(stream)
            norms.append(norm)
            hidden = read_and_count(i, norm.counts, norm.mass)
            residual = read_and_count(i + 1, hidden, self.mixers[i].input_width)
            stream = stream + residual
            masses.append(masses[-1] + self.mixers[i + 1].input_width)

        norm = zoom_norm(stream)
        norms.append(norm)
        read_and_count(-1, norm.counts, norm.mass)
        return ICLTrace(tuple(features), tuple(readers), tuple(counts), tuple(norms), tuple(masses))

    def backward(self, trace, targets):
        """Compute bit evidence and collect credit diagnostics from the frozen trace."""
        head = self.mixers[-1]
        wish, exact, outgoing = terminal_evidence(head, trace.features[-1], trace.scores, targets)
        bit_evidence = [(outgoing, cqlut.evidence(self.tables[-1], trace.readers[-1], exact))]
        utilities = [wish]
        gs, gm, difference = cqlut.backward(self.tables[-1], trace.readers[-1], wish)
        differences = [difference]
        stream, _ = zoom_norm_backward(trace.norms[-1], gs, gm)

        def back_through_stage(i, utility):
            mixer, table, reader = self.mixers[i], self.tables[i], trace.readers[i]
            wish = mixer.backward(utility)
            gs, gm, difference = cqlut.backward(table, reader, wish)
            bit_evidence.append((mixer.evidence(trace.features[i], utility), cqlut.evidence(table, reader, wish)))
            utilities.append(utility)
            differences.append(difference)
            return gs, gm

        for i in range(len(self.mixers) - 3, 0, -2):
            hidden, _ = back_through_stage(i + 1, stream)
            gs, gm = back_through_stage(i, hidden)
            branch, _ = zoom_norm_backward(trace.norms[(i - 1) // 2], gs, gm)
            stream = stream + branch

        bit_evidence.append((self.mixers[0].evidence(trace.features[0], stream), None))
        utilities.append(stream)
        differences.append(None)
        return tuple(reversed(bit_evidence)), tuple(reversed(utilities)), tuple(reversed(differences))

    def payload(self):
        projections = [
            dict(inputs=mixer.input_width, unary=pack_words(mixer.bits.reshape(mixer.output_width, -1)),
                 receivers=None if table is None else pack_words(table))
            for mixer, table in zip(self.mixers, self.tables, strict=True)
        ]
        return dict(format="icl-v1", projections=projections)

    @classmethod
    def from_payload(cls, payload):
        if payload["format"] != "icl-v1":
            raise ValueError("unknown ICL executable encoding")
        mixers, tables = [], []
        for layer in payload["projections"]:
            width = layer["inputs"]
            if type(width) is not int or width < 1 or not layer["unary"]:
                raise ValueError("a projection requires positive input and output widths")
            mixers.append(UnaryCount(unpack_words(layer["unary"], 2 * width).reshape(-1, width, 2)))
            receivers = layer["receivers"]
            tables.append(None if receivers is None else unpack_words(receivers, cqlut.ENTRIES))
        return cls(tuple(mixers), tuple(tables))
