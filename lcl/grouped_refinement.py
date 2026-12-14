"""Joint refinement of the incoming row, receiver, and outgoing column."""

import numpy as np

from .adaptation import step_bit_readiness
from .projection import Projection
from .projection_credit import ProjectionCredit, reader_backward
from .readers import Reader
from .refinement import BitInertia, Refinement, RefinementStep


class GroupedRefinement(Refinement):
    """Keep the stream reader direct and refine one complete hidden path per slot."""

    def __init__(self, mixer, readout, config, seed):
        super().__init__(readout, config, seed)
        self.mixer = mixer
        self.candidate_mixer = Projection(mixer.bits.copy())
        self.mixer_inertia = BitInertia(self.candidate_mixer, config, slot_axis=0)
        self.stream_inertia = np.zeros(mixer.tables.shape, dtype=np.float32)

    def _candidate_read(self, candidate, trace, source):
        counts = self.candidate_mixer.forward(source).counts
        return candidate.read(counts, self.mixer.input_width)

    def _develop(self, candidate, features, read, context, credit, survivors, source):
        counts_credit, _, _ = reader_backward(candidate, read, credit.receiver_wish(candidate))
        evidence = ProjectionCredit(counts_credit).development(self.candidate_mixer, source, None, None)
        self.candidate_mixer, (self.mixer_flips, _) = self.mixer_inertia.develop(
            self.candidate_mixer, evidence, eligible=survivors)
        return super()._develop(candidate, features, read, context, credit, survivors, source)

    def _publish(self, published, candidate, slots):
        if candidate is self.candidate:
            # Selected rows are protected from bit development in this minibatch.
            bits = self.mixer.bits.copy()
            bits[slots] = self.candidate_mixer.bits[slots]
            self.mixer = self.mixer.revised(bits=bits)
        return super()._publish(published, candidate, slots)

    def _renew_attached(self, copied, fresh, rng):
        if len(copied) or len(fresh):
            bits = self.candidate_mixer.bits.copy()
            bits[copied] = self.mixer.bits[copied]
            if len(fresh):
                bits[fresh] = rng.integers(2, size=(len(fresh), self.mixer.input_width, 2), dtype=np.uint8)
            self.candidate_mixer = self.candidate_mixer.revised(bits=bits)

    def _reset_attached(self, slots):
        self.mixer_inertia.reset(slots)

    def step_block(self, first, second, first_credit, second_credit):
        frozen_reader = Reader(self.mixer.tables)
        evidence = frozen_reader.evidence(first.reader, first_credit.receiver_wish(self.mixer))
        self.mixer_flips = 0
        event = self.step(second, second_credit, source=first.features)
        cfg = self.config
        self.stream_inertia, changed = step_bit_readiness(
            self.stream_inertia, evidence, threshold=cfg.bit_threshold, decay_factor=cfg.bit_decay_factor)
        if changed.any():
            self.mixer = self.mixer.revised(tables=self.mixer.tables ^ changed)
        stream_event = RefinementStep(
            outgoing_flips=self.mixer_flips, receiver_flips=int(np.count_nonzero(changed)),
            divergent_bits=int(np.count_nonzero(self.mixer.bits != self.candidate_mixer.bits)),
            nonzero_credit=int(np.count_nonzero(first_credit.utility)), credit_entries=first_credit.utility.size,
        )
        return stream_event, event
