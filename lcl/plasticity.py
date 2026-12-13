"""Reference–candidate readiness, publication, retirement, and recycling."""

from dataclasses import asdict, dataclass, field, replace

import numpy as np

from .adaptation import accumulate_evidence
from .bank_credit import develop_with_inertia, module_votes, terminal_development
from .constructive import BankProgram, CompiledBank, Module, initialize
from .count_loss import objective_gains, transition_gains


@dataclass(frozen=True)
class PlasticityConfig:
    population: int = 64
    retirement_sample: int = 64
    restart: float = 1 / 64
    seed: int = 42
    retire: bool = True
    bit_decay_factor: float = 1.
    module_decay_factor: float | None = None
    bit_threshold: float | None = None
    module_threshold: float | None = None
    retirement_budget_bits: int | None = None
    budget_admission_offset: bool = False
    reflected_replacement: bool = True

    def __post_init__(self):
        if self.module_decay_factor is None:
            object.__setattr__(self, "module_decay_factor", .99)
        if any(not 0. <= factor <= 1. for factor in (self.bit_decay_factor, self.module_decay_factor)):
            raise ValueError("decay factors must be in [0, 1]")
        if self.bit_threshold is None:
            object.__setattr__(self, "bit_threshold", .5)
        if self.module_threshold is None:
            object.__setattr__(self, "module_threshold", 1.)
        if any(not np.isfinite(k) or k <= 0 for k in (self.bit_threshold, self.module_threshold)):
            raise ValueError("bit and module thresholds must be positive and finite")

        budget = self.retirement_budget_bits
        if budget is not None and (type(budget) is not int or budget <= 0):
            raise ValueError("retirement budget must be a positive integer number of LUT bits")
        if self.budget_admission_offset and (not self.retire or budget is None):
            raise ValueError("the admission offset requires retirement and a retirement budget")

    def settings(self):
        settings = asdict(self)
        settings["reference_candidates"] = True
        if self.retirement_budget_bits is not None:
            settings["retirement_budget_rule"] = "offset"
        return settings

    def observe_readiness(self, previous, gains):
        rms = np.sqrt(np.square(gains).mean(axis=0))
        evidence = np.divide(gains.mean(axis=0), rms, out=np.zeros_like(rms), where=rms > 0)
        return accumulate_evidence(previous, evidence, self.module_decay_factor)


def reflected_probability(readiness):
    """Probability of renewing a prospect with sustained negative readiness."""
    start, full = .5, 10.
    return np.clip((-readiness - start) / (full - start), 0., 1.)


@dataclass
class Established:
    module: Module
    birth: int
    readiness: float
    identity: int


@dataclass(frozen=True)
class PresenceStep:
    added: tuple[Module, ...]
    removed: tuple[Module, ...]
    delta: np.ndarray
    on_signal: np.ndarray
    off_signal: np.ndarray
    activated: np.ndarray
    retired: np.ndarray
    activated_ages: np.ndarray
    restarted_ages: np.ndarray
    retired_ages: np.ndarray
    isolated_gain: float
    joint_gain: float
    changed_entries: tuple[int, int, int]
    on_mean_abs_gain: float
    off_mean_abs_gain: float | None
    recycled: int
    post_action: str | None
    reflected_replacements: int = 0
    refinements: tuple[tuple[Module, Module], ...] = ()
    evidence_counts: tuple[tuple[int, int], ...] = ()


@dataclass(frozen=True)
class _Retirements:
    signal: np.ndarray = field(default_factory=lambda: np.empty(0))
    selected: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=bool))
    positions: tuple[int, ...] = ()
    modules: tuple[Module, ...] = ()
    ages: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.int64))
    detached: np.ndarray | bool = False
    withdrawn_votes: np.ndarray | int = 0
    isolated_gain: float = 0.
    mean_abs_gain: float | None = None


class Plasticity:
    """Develop one prospective pool against its frozen published bank."""

    def __init__(self, inputs, classes, config, *, directional=False, binary_vote=False, smooth=False):
        self.interface = BankProgram(inputs, classes, binary_vote=binary_vote)
        self.config = config
        self.directional = directional
        self.smooth = smooth
        # These stream indices are part of the seeded initialization.
        seeds = np.random.SeedSequence(config.seed).spawn(5)
        self.renewal = np.random.default_rng(seeds[0])
        self.retirement = np.random.default_rng(seeds[2])
        self.replacement_rng = np.random.default_rng(seeds[4])
        self.fork_rng = np.random.default_rng(seeds[3])
        self.references = np.full(config.population, -1, dtype=np.int64)
        self.next_identity = 0
        self.active = []
        self.updates = 0
        self.readiness = np.zeros(config.population, dtype=np.float32 if directional else np.float64)
        self.ages = np.zeros(config.population, dtype=np.int64)
        self.recycled_slots = np.zeros(config.population, dtype=bool)
        self.retirement_tracking_start = 0
        self.retirees_readmitted = 0
        self.retirees_discarded = 0
        self.bit_readiness = {}
        self.prospective = CompiledBank(self._draw(config.population))

    def _draw(self, count, rng=None):
        # The ordinary random mixer and head use the existing midpoint threshold.
        seed = int((self.renewal if rng is None else rng).integers(2**63))
        return initialize(self.interface.n_inputs, self.interface.classes, count, seed,
                          binary_vote=self.interface.binary_vote)

    def _renew_slots(self, slots, modules, rng=None):
        self.references[slots] = -1
        linked = set(self.references)
        eligible = [entry for entry in self.active if entry.identity not in linked]
        fresh = []
        for slot in slots:
            if eligible and self.fork_rng.random() < .5:
                entry = eligible.pop(self.fork_rng.integers(len(eligible)))
                self.references[slot] = entry.identity
                modules[slot] = entry.module
            else:
                fresh.append(slot)
        if fresh:
            for slot, module in zip(fresh, self._draw(len(fresh), rng).modules, strict=True):
                modules[slot] = module

    def program(self):
        return replace(self.interface, modules=tuple(entry.module for entry in self.active))

    def published_bank(self, previous):
        return previous.republish(tuple(entry.module for entry in self.active))

    @property
    def committed_lut_bits(self):
        """Logical LUT bits in the committed program's current encoding."""
        return len(self.active) * (2 * self.interface.n_inputs + self.interface.receiving_entries
                                   + 2 * self.interface.classes)

    def retirement_fates(self):
        """Cumulative outcomes for retirement episodes since tracking began."""
        pending = int(self.recycled_slots.sum())
        return {"start_update": self.retirement_tracking_start,
                "retired": self.retirees_readmitted + self.retirees_discarded + pending,
                "readmitted": self.retirees_readmitted, "discarded": self.retirees_discarded,
                "pending": pending}

    def _sample_retirements(self, inputs, scores, labels, local_credit, published, refinements, occupancy, packed):
        cfg = self.config
        if not (cfg.retire and cfg.retirement_sample and self.active):
            return _Retirements()

        sample = self.retirement.choice(len(self.active), min(cfg.retirement_sample, len(self.active)),
                                        replace=False, shuffle=False)
        sampled = [self.active[i] for i in sample]
        if local_credit is None:
            if published is not None:
                bank, received = published
                votes = module_votes(bank, received.outputs, sample)
            else:
                bank = CompiledBank(replace(self.interface, modules=tuple(entry.module for entry in sampled)))
                votes = module_votes(bank, bank.cq_trace(inputs, integer_only=packed).outputs)
            gains = transition_gains(scores, -votes, labels)
        else:
            gains = local_credit.retirement_gains(sample)

        previous = [entry.readiness for entry in sampled]
        if self.directional:
            signal = cfg.observe_readiness(np.asarray(previous, dtype=np.float32), gains.astype(np.float32, copy=False))
        else:
            signal = cfg.observe_readiness(np.asarray(previous), gains)
        if cfg.retirement_budget_bits is None:
            selected = signal >= cfg.module_threshold
        else:
            selected = signal + occupancy > cfg.module_threshold
        if refinements:
            # A selected refinement already withdraws its reference's votes.
            selected &= [entry.identity not in refinements for entry in sampled]

        removed = []
        for entry, readiness, retire in zip(sampled, signal, selected, strict=True):
            if retire:
                removed.append(entry)
            else:
                entry.readiness = readiness
        positions = sample[selected]
        if local_credit is None:
            withdrawn = votes[:, selected].sum(axis=1, dtype=np.int32)
        else:
            withdrawn = (local_credit.bank.readout(local_credit.features, positions, integer_only=packed)
                         if len(positions) else 0)
        return _Retirements(
            signal=signal,
            selected=selected,
            positions=tuple(positions),
            modules=tuple(entry.module for entry in removed),
            ages=np.asarray([self.updates - entry.birth for entry in removed], dtype=np.int64),
            detached=np.isin(self.references, [entry.identity for entry in removed]) if removed else False,
            withdrawn_votes=withdrawn,
            isolated_gain=float(gains[:, selected].sum(axis=1).mean()),
            mean_abs_gain=float(np.abs(gains).mean()),
        )

    def _publish(self, retired_positions, refinements, active_by_id, detached, recycled, acquired_slots, additions):
        # Swap-tail deletion keeps surviving identities and histories intact.
        for i in sorted(retired_positions, reverse=True):
            last = self.active.pop()
            if i < len(self.active):
                self.active[i] = last
        replaced = []
        for identity, module in refinements.items():
            entry = active_by_id[identity]
            replaced.append((entry.module, module))
            entry.module = module
            entry.readiness = 0.
        self.references[detached | recycled] = -1
        for slot, module in zip(acquired_slots, additions, strict=True):
            self.references[slot] = self.next_identity
            self.active.append(Established(module, self.updates, 0., self.next_identity))
            self.next_identity += 1
        return tuple(replaced)

    def _finish_prospects(self, modules, readiness, activate, acquisition, protected, survivor, recycled, retired_count):
        cfg = self.config
        restart = survivor & (self.renewal.random(len(survivor)) < cfg.restart)
        renew = restart | recycled
        activated_ages, restarted_ages = self.ages[activate].copy(), self.ages[restart].copy()
        self._renew_slots(np.flatnonzero(restart), modules)
        post_action = None
        reflected_replacements = 0
        if cfg.reflected_replacement:
            slot_readiness = np.where(renew | protected, 0., readiness)
            probability = reflected_probability(slot_readiness)
            slots = np.flatnonzero(self.replacement_rng.random(len(readiness)) < probability)
            reflected_replacements = len(slots)
            post_action = "random" if reflected_replacements else "nothing"
            if reflected_replacements:
                self._renew_slots(slots, modules, self.replacement_rng)
                renew[slots] = True

        self.retirees_readmitted += int(np.count_nonzero(self.recycled_slots & acquisition))
        self.retirees_discarded += (retired_count - int(recycled.sum())
                                    + int(np.count_nonzero(self.recycled_slots & renew & ~activate)))
        replaced_slots = renew | activate
        self.recycled_slots[replaced_slots] = recycled[replaced_slots]
        self.readiness = np.where(renew | protected, 0., readiness)
        if renew.any():
            self.ages[renew] = 0
            for name, values in self.bit_readiness.items():
                slots = np.tile(renew, self.interface.classes) if name == "head" else renew
                values[slots] = 0
        return activated_ages, restarted_ages, post_action, reflected_replacements

    def step(self, x, scores, labels=None, *, local_credit=None, published=None, integer_only=False):
        cfg = self.config
        self.updates += 1
        self.ages += 1
        current = self.prospective
        active_by_id = {entry.identity: entry for entry in self.active}
        linked = self.references >= 0
        reference_votes = on_votes = local_context = None
        trace = self.prospective.cq_trace(x, integer_only=integer_only)
        if local_credit is not None or published is not None:
            positions = {entry.identity: i for i, entry in enumerate(self.active)}
            reference_columns = np.array([positions[identity] for identity in self.references[linked]], dtype=np.intp)
        if local_credit is None:
            on_votes = module_votes(self.prospective, trace.outputs)
            reference_votes = np.zeros_like(on_votes)
            if linked.any():
                if published is not None:
                    bank, received = published
                    reference_votes[:, linked] = module_votes(bank, received.outputs, reference_columns)
                else:
                    modules = tuple(active_by_id[identity].module for identity in self.references[linked])
                    bank = CompiledBank(replace(self.interface, modules=modules))
                    reference_votes[:, linked] = module_votes(
                        bank, bank.cq_trace(x, integer_only=integer_only).outputs)
            on_delta = on_votes - reference_votes
            on_gains = transition_gains(scores, on_delta, labels)
            if self.directional:
                on_gains = on_gains.astype(np.float32)
        else:
            on_gains, local_context = local_credit.proposals(self.prospective, trace, linked, reference_columns)
        on = cfg.observe_readiness(self.readiness, on_gains)
        occupancy = (self.committed_lut_bits / cfg.retirement_budget_bits
                     if cfg.retirement_budget_bits is not None else 0.)
        admission_score = on - occupancy * ~linked if cfg.budget_admission_offset else on
        activate = admission_score >= cfg.module_threshold
        acquisition = activate & ~linked
        acquired_slots = np.flatnonzero(acquisition)
        additions = current.export_modules(acquired_slots)
        refinement_slots = np.flatnonzero(activate & linked)
        replacements = dict(zip(self.references[refinement_slots], current.export_modules(refinement_slots), strict=True))
        if local_credit is None:
            delta = on_delta[:, activate].sum(axis=1, dtype=np.int32)
        elif activate.any():
            delta = current.readout(trace.outputs, activate, integer_only=integer_only)
            replaced_columns = reference_columns[activate[linked]]
            if len(replaced_columns):
                delta -= local_credit.bank.readout(local_credit.features, replaced_columns, integer_only=integer_only)
        else:
            delta = np.zeros_like(scores, dtype=np.int64)
        retirements = self._sample_retirements(
            x, scores, labels, local_credit, published, replacements, occupancy, integer_only)
        delta -= retirements.withdrawn_votes
        isolated = float(on_gains[:, activate].sum(axis=1).mean()) + retirements.isolated_gain
        removal = retirements.modules

        joint = 0.
        if activate.any() or removal:
            if np.any(scores + delta < 0):
                raise AssertionError("removed votes exceeded the active scores")
            if local_credit is None:
                joint = float(objective_gains(scores, scores + delta, labels).mean())
            else:
                joint = local_credit.joint_gain(delta, len(additions) - len(removal))

        protected = activate | retirements.detached
        survivor = ~protected
        new_modules = {}
        recycled = np.zeros(len(on), dtype=bool)
        if removal:
            eligible = np.flatnonzero(survivor)
            order = np.argsort(on[eligible], kind="stable")
            slots = eligible[order[:len(removal)]]
            recycled[slots] = True
            for i, module in zip(slots, removal[:len(slots)], strict=True):
                new_modules[i] = module
        survivor &= ~recycled
        changed = (0, 0, 0)
        coverage = ((0, 0),) * 3 if self.directional else ()
        developed = {}
        if survivor.any():
            if local_credit is None:
                wish, moments = terminal_development(self.prospective, trace, scores, labels, on_votes, reference_votes)
            else:
                wish, moments = local_credit.development(trace, local_context)
            developed, changed, coverage = develop_with_inertia(
                self.prospective, trace, wish, moments, survivor, self.bit_readiness,
                decay_factor=cfg.bit_decay_factor, threshold=cfg.bit_threshold,
                directional=self.directional, smooth=self.smooth)

        refinements = self._publish(
            retirements.positions, replacements, active_by_id, retirements.detached, recycled, acquired_slots, additions)
        activated_ages, restarted_ages, post_action, reflected_replacements = self._finish_prospects(
            new_modules, on, activate, acquisition, protected, survivor, recycled, len(removal))
        self.prospective = current.with_updates(developed, new_modules)

        return PresenceStep(
            added=additions,
            removed=removal,
            delta=delta,
            on_signal=on,
            off_signal=retirements.signal,
            activated=activate,
            retired=retirements.selected,
            activated_ages=activated_ages,
            restarted_ages=restarted_ages,
            retired_ages=retirements.ages,
            isolated_gain=isolated,
            joint_gain=joint,
            changed_entries=changed,
            on_mean_abs_gain=float(np.abs(on_gains).mean()),
            off_mean_abs_gain=retirements.mean_abs_gain,
            recycled=int(recycled.sum()),
            post_action=post_action,
            reflected_replacements=reflected_replacements,
            refinements=refinements,
            evidence_counts=coverage,
        )
