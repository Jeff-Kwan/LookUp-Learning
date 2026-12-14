"""Fixed-slot publish–refinement learning for a single projection."""

from dataclasses import dataclass

import numpy as np

from .adaptation import observe_module_readiness, reflected_probability, step_bit_readiness
from .bit_learning import BitReadiness
from .projection import Projection, balanced_columns
from .readers import Reader


@dataclass(frozen=True)
class RefinementConfig:
    seed: int = 42
    bit_threshold: float = .5
    module_threshold: float = 1.
    bit_decay_factor: float = .99
    module_decay_factor: float = .99
    restart: float = 1e-3
    functional_retirement: bool = False
    inactive_initialization: bool = False
    sparse_initialization: bool = False
    inplace_receivers: bool = False
    inplace_embedding: bool = False
    inplace_output: bool = False
    inplace_output_receiver: bool = False
    ordinary_embedding: bool = False
    row_refinement: bool = False
    grouped_residuals: bool = False
    fully_inplace: bool = False

    def __post_init__(self):
        if self.fully_inplace and (self.grouped_residuals or self.row_refinement or self.inactive_initialization):
            raise ValueError("fully in-place learning uses ordinary or sparse initialization without grouped or row refinement")
        if self.grouped_residuals and (self.row_refinement or self.inplace_receivers or self.inactive_initialization):
            raise ValueError("grouped residuals require paired hidden receivers with ordinary or sparse initialization")
        if self.row_refinement and (not self.inplace_embedding or not self.inplace_receivers
                                    or self.inactive_initialization):
            raise ValueError("row refinement requires in-place embedding and receivers, with ordinary or sparse init")
        if self.inactive_initialization and self.sparse_initialization:
            raise ValueError("choose one initialization strategy")
        if any(not 0 <= x <= 1 for x in (self.bit_decay_factor, self.module_decay_factor, self.restart)):
            raise ValueError("retention factors and restart probability must be in [0, 1]")
        if any(not np.isfinite(x) or x <= 0 for x in (self.bit_threshold, self.module_threshold)):
            raise ValueError("readiness thresholds must be positive and finite")


@dataclass(frozen=True)
class RefinementStep:
    publications: int = 0
    restarts: int = 0
    reflected: int = 0
    divergent_bits: int = 0
    outgoing_flips: int = 0
    receiver_flips: int = 0
    isolated_gain: float = 0.
    joint_gain: float = 0.
    retirements: int = 0
    refinements_after_retirement: int = 0
    first_admissions: int = 0
    inactive_slots: int = 0
    nonzero_credit: int = 0
    credit_entries: int = 0


class BitInertia(BitReadiness):
    """Fixed-threshold bit readiness for prospective parameters."""

    def __init__(self, projection, config, *, slot_axis=None):
        axis = int(not config.row_refinement) if slot_axis is None else slot_axis
        super().__init__(projection, decay_factor=config.bit_decay_factor, slot_axis=axis)
        self.threshold = config.bit_threshold

    def develop(self, projection, evidence, *, eligible=None):
        return super().develop(projection, evidence, threshold=self.threshold, eligible=eligible)

    def reset(self, slots):
        np.moveaxis(self.outgoing, self.slot_axis, 0)[slots] = 0
        if self.receiving is not None:
            self.receiving[slots] = 0


class Refinement:
    """One permanent candidate per published unary column or row."""

    def __init__(self, published, config, seed):
        self.config = config
        self.published = published
        has_reader = published.tables is not None
        initially_inactive = config.inactive_initialization and has_reader
        direct_reader = config.inplace_receivers and has_reader
        renewal, null_seed, retirement_seed, fork, reflection = seed.spawn(5)
        if initially_inactive:
            rng = np.random.default_rng(seed.spawn(1)[0])
            candidate = Projection.initialize(rng, published.input_width, published.output_width)
            self.candidate = Projection(candidate.bits) if direct_reader else candidate
        else:
            tables = published.tables.copy() if has_reader and not direct_reader else None
            self.candidate = Projection(published.bits.copy(), tables)
        self.receiver_inertia = np.zeros(published.tables.shape, dtype=np.float32) if direct_reader else None
        self.slot_axis = int(not config.row_refinement)
        slot_count = published.bits.shape[self.slot_axis]
        self.readiness = np.zeros(slot_count, dtype=np.float32)
        self.inertia = BitInertia(self.candidate, config)
        self.age = np.zeros(slot_count, dtype=np.int64)
        self.inactive = np.full(slot_count, initially_inactive, dtype=bool)
        self.awaiting_admission = self.inactive.copy()
        self.retirement_readiness = np.zeros_like(self.readiness)
        self.retirement_rng = np.random.default_rng(retirement_seed)
        self.null = None
        if config.functional_retirement:
            rng = np.random.default_rng(null_seed)
            if config.row_refinement:
                constants = balanced_columns(rng, published.input_width, published.output_width).T
            else:
                constants = balanced_columns(rng, published.output_width, published.input_width)
            self.null = Projection(np.repeat(constants[..., None], 2, axis=2))
        self.renewal = np.random.default_rng(renewal)
        self.fork = np.random.default_rng(fork)
        self.reflection = np.random.default_rng(reflection)

    def _publish(self, published, candidate, slots):
        def publish(reference, developed, axis):
            if developed is None:
                return None
            old = np.moveaxis(reference, axis, 0)
            new = np.moveaxis(developed, axis, 0)[slots]
            if np.array_equal(old[slots], new):
                return None
            result = reference.copy()
            np.moveaxis(result, axis, 0)[slots] = new
            return result

        return published.revised(bits=publish(published.bits, candidate.bits, self.slot_axis),
                                 tables=publish(published.tables, candidate.tables, 0))

    def _renew(self, candidate, published, selected, retired):
        restart = ~selected & (self.renewal.random(len(selected)) < self.config.restart)
        probability = reflected_probability(np.where(restart | selected, 0., self.readiness))
        reflected = self.reflection.random(len(selected)) < probability
        renew = restart | reflected | retired
        if renew.any():
            # The copy branch can only use the slot's own published reference.
            bits = candidate.bits.copy()
            rows = np.moveaxis(bits, self.slot_axis, 0)
            reference = np.moveaxis(published.bits, self.slot_axis, 0)
            tables = None if candidate.tables is None else candidate.tables.copy()
            for slots, rng, allow_copy in ((restart, self.renewal, True),
                                           (reflected, self.reflection, True),
                                           (retired, self.retirement_rng, False)):
                positions = np.flatnonzero(slots)
                copies = (self.fork.random(len(positions)) < .5 if allow_copy else
                          np.zeros(len(positions), dtype=bool))
                copied, fresh = positions[copies], positions[~copies]
                rows[copied] = reference[copied]
                if tables is not None:
                    tables[copied] = published.tables[copied]
                if len(fresh):
                    if self.config.row_refinement:
                        draw = Projection.initialize(rng, published.input_width, len(fresh))
                    else:
                        draw = Projection.initialize(rng, len(fresh), published.output_width,
                                                     embedding=published.tables is None)
                    rows[fresh] = np.moveaxis(draw.bits, self.slot_axis, 0)
                    if tables is not None:
                        tables[fresh] = draw.tables
                self._renew_attached(copied, fresh, rng)
            candidate = candidate.revised(bits=bits, tables=tables)
            self.inertia.reset(renew)
            self._reset_attached(renew)
            self.age[renew] = 0
        self.readiness[renew | selected] = 0
        return candidate, int(restart.sum()), int(reflected.sum())

    def _renew_attached(self, copied, fresh, rng):
        pass

    def _reset_attached(self, slots):
        pass

    def _candidate_read(self, candidate, trace, source):
        return None if candidate.tables is None else candidate.read_again(trace.reader)

    def _develop(self, candidate, features, read, context, credit, survivors, source):
        evidence = (credit.row_development(candidate, features, context) if self.config.row_refinement else
                    credit.development(candidate, features, read, context))
        return self.inertia.develop(candidate, evidence, eligible=survivors)

    def step(self, trace, credit, *, source=None):
        published, candidate = self.published, self.candidate
        read = self._candidate_read(candidate, trace, source)
        features = trace.features if read is None else read.outputs
        rowwise = self.config.row_refinement
        if rowwise:
            gains, context = credit.row_proposals(trace, candidate)
        else:
            gains, context = credit.proposals(published, trace, candidate, features)
        self.readiness = observe_module_readiness(self.readiness, gains, self.config.module_decay_factor)
        selected = self.readiness >= self.config.module_threshold
        self.age += 1
        retired = np.zeros_like(selected)
        if self.null is not None:
            eligible = ~selected & ~self.inactive
            if eligible.any():
                if rowwise:
                    gains_off, _ = credit.row_proposals(trace, self.null)
                else:
                    gains_off = credit.retirement_gains(published, trace, self.null, eligible)
                updated = observe_module_readiness(
                    self.retirement_readiness, gains_off, self.config.module_decay_factor)
                self.retirement_readiness[eligible] = updated[eligible]
                retired = eligible & (updated >= self.config.module_threshold)
        transitioned = selected | retired
        admitted = int(np.count_nonzero(selected & self.awaiting_admission))
        recovered = int(np.count_nonzero(selected & self.inactive)) - admitted

        isolated = joint = 0.
        if selected.any():
            isolated = float(gains[:, selected].sum(axis=1).mean())
            if rowwise:
                delta = np.where(selected, context - trace.counts, 0)
            else:
                delta = (candidate.subset_counts(features, selected)
                         - published.subset_counts(trace.features, selected))
            joint = credit.joint_gain(delta)

        developed, flips = candidate, (0, 0)
        if not transitioned.all():
            developed, flips = self._develop(candidate, features, read, context, credit, ~transitioned, source)

        if selected.any():
            published = self._publish(published, candidate, selected)
        if retired.any():
            published = self._publish(published, self.null, retired)
        self.retirement_readiness[transitioned] = 0
        self.awaiting_admission[selected] = False
        self.inactive[selected] = False
        self.inactive[retired] = True
        developed, restarts, reflected = self._renew(developed, published, transitioned, retired)
        if self.receiver_inertia is not None:
            reader = Reader(published.tables)
            # Use the pre-transition unary column and trace for direct receiver credit.
            evidence = reader.evidence(trace.reader, credit.receiver_wish(self.published))
            self.receiver_inertia, mask = step_bit_readiness(
                self.receiver_inertia, evidence, threshold=self.config.bit_threshold,
                decay_factor=self.config.bit_decay_factor)
            if mask.any():
                published = published.revised(tables=published.tables ^ mask)
                flips = flips[0], int(np.count_nonzero(mask))
        self.published, self.candidate = published, developed
        divergent = int(np.count_nonzero(published.bits != developed.bits))
        if developed.tables is not None:
            divergent += int(np.count_nonzero(published.tables != developed.tables))
        credit_values = credit.backward_credit
        return RefinementStep(int(selected.sum()), restarts, reflected, divergent, *flips, isolated, joint,
                              int(retired.sum()), recovered, admitted, int(self.inactive.sum()),
                              int(np.count_nonzero(credit_values)), credit_values.size)
