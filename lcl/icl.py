"""Integer Count LookUp networks with explicit residual and refinement composition."""

from dataclasses import dataclass
from time import process_time

import numpy as np

from .kernels import _bit_array
from .projection import Projection, ProjectionTrace
from .projection_credit import ProjectionCredit, TerminalProjectionCredit, reader_backward
from .refinement import DirectEmbedding, Refinement, RefinementConfig
from .terminal_credit import check_intervention_width
from .zoom_norm import ZoomNormTrace, zoom_norm, zoom_norm_backward


DEFAULT_ICL_CONFIG = RefinementConfig(bit_threshold=1.0, functional_retirement=True, inplace_embedding=True)


@dataclass(frozen=True)
class ICLTrace:
    projections: tuple[ProjectionTrace, ...]
    norms: tuple[ZoomNormTrace, ...]
    stream_masses: tuple[int, ...]

    @property
    def scores(self):
        return self.projections[-1].counts


@dataclass(frozen=True)
class ICLProgram:
    """A published integer executable in embedding, residual pairs, head order."""

    projections: tuple[Projection, ...]

    def __post_init__(self):
        if (len(self.projections) < 2 or len(self.projections) % 2
                or self.projections[0].tables is not None
                or any(layer.tables is None for layer in self.projections[1:])):
            raise ValueError("ICL requires an embedding, zero or more projection pairs, and a classifier")
        width = self.projections[0].output_width
        for first, second in self.blocks:
            if (first.input_width != width or first.output_width != second.input_width
                    or second.output_width != width):
                raise ValueError("ICL residual projection widths must align")
        if self.head.input_width != width:
            raise ValueError("ICL head must read the residual stream width")
        check_intervention_width(self.head.output_width, width)

    @property
    def blocks(self):
        return zip(self.projections[1:-1:2], self.projections[2:-1:2], strict=True)

    @property
    def head(self):
        return self.projections[-1]

    @classmethod
    def initialize(cls, inputs, classes, blocks, *, width, hidden_width, seeds, inactive_initialization=False,
                   sparse_initialization=False, ordinary_embedding=False):
        if min(inputs, classes, width, hidden_width) < 1 or blocks < 0:
            raise ValueError("ICL dimensions must be positive and residual block count nonnegative")
        # Preserve embedding and classifier seeds as residual blocks are added.
        branch = [(width, hidden_width), (hidden_width, width)]
        interfaces = [(inputs, width), *branch * blocks, (width, classes)]
        layers = []
        for i, ((n, m), seed) in enumerate(zip(interfaces, seeds, strict=True)):
            rng = np.random.default_rng(seed)
            embedding = i == 0
            sparse = not ordinary_embedding if embedding else sparse_initialization
            layer = (Projection.initialize_inactive(rng, n, m) if i and inactive_initialization
                     else Projection.initialize(rng, n, m, embedding=embedding, sparse=sparse))
            layers.append(layer)
        return cls(tuple(layers))

    def forward(self, inputs, *, packed=False):
        embedding = self.projections[0].forward(_bit_array(inputs, ndim=2), packed=packed)
        traces, norms, masses = [embedding], [], [self.projections[0].input_width]
        stream = embedding.counts
        for first, second in self.blocks:
            norm = zoom_norm(stream)
            projected = first.forward(norm.counts, norm.mass, packed=packed)
            residual = second.forward(projected.counts, first.input_width, packed=packed)
            stream = stream + residual.counts
            masses.append(masses[-1] + second.input_width)
            traces.extend((projected, residual))
            norms.append(norm)
        norm = zoom_norm(stream)
        traces.append(self.head.forward(norm.counts, norm.mass, packed=packed))
        norms.append(norm)
        return ICLTrace(tuple(traces), tuple(norms), tuple(masses))

    def backward(self, trace, targets):
        """Build each projection's credit before any published state changes."""
        terminal = TerminalProjectionCredit(self.head, trace.projections[-1], targets)
        gs, gm, coverage = reader_backward(self.head, trace.projections[-1].reader, terminal.published_wish)
        diagnostics = [coverage]
        stream, _ = zoom_norm_backward(trace.norms[-1], gs, gm)
        credit = [terminal]
        for i in range(len(self.projections) - 3, 0, -2):
            first, second = self.projections[i:i + 2]
            credit.append(ProjectionCredit(stream))
            branch, _, coverage = reader_backward(second, trace.projections[i + 1].reader, stream @ second.weights)
            diagnostics.append(coverage)
            credit.append(ProjectionCredit(branch))
            gs, gm, coverage = reader_backward(first, trace.projections[i].reader, branch @ first.weights)
            diagnostics.append(coverage)
            branch, _ = zoom_norm_backward(trace.norms[(i - 1) // 2], gs, gm)
            stream = stream + branch
        credit.append(ProjectionCredit(stream))
        diagnostics.append(None)
        return tuple(reversed(credit)), tuple(reversed(diagnostics))

    def payload(self):
        return dict(format="icl-v1", projections=[layer.payload() for layer in self.projections])

    @classmethod
    def from_payload(cls, payload):
        if payload["format"] != "icl-v1":
            raise ValueError("unknown ICL executable encoding")
        return cls(tuple(Projection.from_payload(layer) for layer in payload["projections"]))


def projection_seeds(seed, blocks):
    if blocks < 0:
        raise ValueError("ICL residual block count must be nonnegative")
    embedding, head, *residuals = np.random.SeedSequence(seed).spawn(2 + 2 * blocks)
    return embedding, *residuals, head


class ICLLearner:
    """Update projections from one frozen published forward and backward pass."""

    def __init__(self, inputs, classes, blocks=0, *, width=256, hidden_width=128, config=DEFAULT_ICL_CONFIG):
        seeds = projection_seeds(config.seed, blocks)
        self.network = ICLProgram.initialize(inputs, classes, blocks, width=width, hidden_width=hidden_width, seeds=seeds,
                                             inactive_initialization=config.inactive_initialization,
                                             sparse_initialization=config.sparse_initialization,
                                             ordinary_embedding=config.ordinary_embedding)
        self.layers = tuple(
            DirectEmbedding(layer, config) if i == 0 and config.inplace_embedding else Refinement(layer, config, seed)
            for i, (layer, seed) in enumerate(zip(self.network.projections, seeds, strict=True))
        )

    def step(self, inputs, targets):
        start = process_time()
        trace = self.network.forward(inputs)
        forwarded = process_time()
        credit, diagnostics = self.network.backward(trace, targets)
        backward = process_time()
        events = tuple(layer.step(state, local) for layer, state, local in
                       zip(self.layers, trace.projections, credit, strict=True))
        if any(old is not layer.published for old, layer in zip(self.network.projections, self.layers, strict=True)):
            self.network = ICLProgram(tuple(layer.published for layer in self.layers))
        timing = dict(forward=forwarded - start, backward=backward - forwarded, refinement=process_time() - backward)
        return events, timing, trace, diagnostics
