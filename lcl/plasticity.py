"""Reference–candidate learning for Unified Deep LCL banks."""

from dataclasses import asdict, dataclass, replace

import numpy as np

from .constructive import ENTRIES, BankProgram, CompiledBank, Module, initialize, log_count_ratios
from .constructive_scale import (
    accumulate_evidence, develop_with_inertia, linear_module_credit, linear_reference_gains,
    objective_gains, module_votes,
)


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


def transition_gains(scores, vote_delta, labels):
    """Per-example loss gain of independently replacing each reference."""
    if np.ndim(labels) == 2:
        before = np.broadcast_to(scores[:, None, :], vote_delta.shape)
        return objective_gains(before, before + vote_delta, labels)
    labels = np.asarray(labels, dtype=np.intp)
    a = scores[np.arange(len(scores)), labels].astype(np.int64)[:, None] + 1
    total = scores.sum(axis=1, dtype=np.int64)[:, None] + scores.shape[1]
    new_total = total + vote_delta.sum(axis=2)
    new_true = a + vote_delta[np.arange(len(scores)), :, labels]
    return log_count_ratios(total * new_true, new_total * a)


@dataclass
class Established:
    module: Module
    birth: int
    readiness: float
    identity: int


@dataclass(frozen=True)
class LocalVoteCredit:
    """Frozen output sensitivities and published module gains for one residual block."""

    bank: CompiledBank
    features: np.ndarray
    utility: np.ndarray
    gains: np.ndarray
    mass_utility: np.ndarray | None = None


@dataclass(frozen=True)
class PresenceStep:
    added: tuple
    removed: tuple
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
    changed_entries: tuple
    on_mean_abs_gain: float
    off_mean_abs_gain: float | None
    recycled: int
    post_action: str | None
    reflected_replacements: int = 0
    refinements: tuple[tuple[Module, Module], ...] = ()


class Plasticity:
    """One shared active score snapshot and a vectorized independent candidate bank."""

    def __init__(self, inputs, classes, config):
        self.interface = BankProgram(inputs, classes)
        self.config = config
        # Retain the renewal, retirement and replacement streams from the identity run.
        seeds = np.random.SeedSequence(config.seed).spawn(5)
        self.renewal = np.random.default_rng(seeds[0])
        self.retirement = np.random.default_rng(seeds[2])
        self.post_rng = np.random.default_rng(seeds[4])
        self.fork_rng = np.random.default_rng(seeds[3])
        self.references = np.full(config.population, -1, dtype=np.int64)
        self.next_identity = 0
        self.active = []
        self.updates = 0
        self.readiness = np.zeros(config.population)
        self.ages = np.zeros(config.population, dtype=np.int64)
        self.recycled_slots = np.zeros(config.population, dtype=bool)
        self.retirement_tracking_start = 0
        self.retirees_readmitted = 0
        self.retirees_discarded = 0
        self.bit_readiness = {}
        self.prospective = self._draw(config.population)

    def _draw(self, count, rng=None):
        # The ordinary random mixer and head use the existing midpoint threshold.
        seed = int((self.renewal if rng is None else rng).integers(2**63))
        return CompiledBank(initialize(self.interface.n_inputs, self.interface.classes, count, seed))

    def _initialize(self, slots, modules, rng=None):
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
            for slot, module in zip(fresh, self._draw(len(fresh), rng).program.modules, strict=True):
                modules[slot] = module

    def program(self):
        return replace(self.interface, modules=tuple(entry.module for entry in self.active))

    @property
    def committed_lut_bits(self):
        """Logical LUT bits in the committed program's current encoding."""
        return len(self.active) * (2 * self.interface.n_inputs + ENTRIES
                                   + 2 * self.interface.classes)

    def retirement_fates(self):
        """Cumulative outcomes for retirement episodes since tracking began."""
        pending = int(self.recycled_slots.sum())
        return {"start_update": self.retirement_tracking_start,
                "retired": self.retirees_readmitted + self.retirees_discarded + pending,
                "readmitted": self.retirees_readmitted, "discarded": self.retirees_discarded,
                "pending": pending}

    def step(self, x, scores, labels=None, *, local_credit=None, integer_only=False):
        cfg = self.config
        self.updates += 1
        self.ages += 1
        current = self.prospective.program
        active_by_id = {entry.identity: entry for entry in self.active}
        linked = self.references >= 0
        reference_votes = linear_credit = prepared = None
        if local_credit is None:
            trace = self.prospective.cq_trace(x, integer_only=integer_only)
            on_votes = module_votes(self.prospective, trace.outputs)
            prepared = trace, on_votes
            reference_votes = np.zeros_like(on_votes)
            if linked.any():
                modules = tuple(active_by_id[identity].module for identity in self.references[linked])
                bank = CompiledBank(replace(self.interface, modules=modules))
                reference_votes[:, linked] = module_votes(bank, bank.cq_trace(x, integer_only=integer_only).outputs)
            on_delta = on_votes - reference_votes
            on_gains = transition_gains(scores, on_delta, labels)
        else:
            positions = {entry.identity: i for i, entry in enumerate(self.active)}
            reference_columns = np.array([positions[identity] for identity in self.references[linked]], dtype=np.intp)
            trace = self.prospective.cq_trace(x, integer_only=integer_only)
            on_gains, wish = linear_module_credit(self.prospective, trace.outputs, local_credit.utility)
            if linked.any():
                on_gains[:, linked] = linear_reference_gains(
                    local_credit.utility, self.prospective.head_matrix[:, linked], trace.outputs[:, linked],
                    local_credit.bank.head_matrix[:, reference_columns], local_credit.features[:, reference_columns],
                )
            if local_credit.mass_utility is not None:
                on_gains[:, ~linked] += local_credit.mass_utility[:, None]
            linear_credit = trace, wish, local_credit.utility
        on = cfg.observe_readiness(self.readiness, on_gains)
        occupancy = (self.committed_lut_bits / cfg.retirement_budget_bits
                     if cfg.retirement_budget_bits is not None else 0.)
        admission_score = on - occupancy * ~linked if cfg.budget_admission_offset else on
        activate = admission_score >= cfg.module_threshold
        sample = np.empty(0, dtype=np.intp)
        off = np.empty(0)
        retire = np.empty(0, dtype=bool)
        retired_ages = np.empty(0, dtype=np.int64)
        off_abs = None
        acquisition = activate & ~linked
        addition = tuple(current.modules[i] for i in np.flatnonzero(acquisition))
        replacements = {self.references[i]: current.modules[i] for i in np.flatnonzero(activate & linked)}
        removal = ()
        detached = np.zeros_like(activate)
        if local_credit is None:
            delta = on_delta[:, activate].sum(axis=1, dtype=np.int32)
        else:
            delta = self.prospective.readout(trace.outputs, activate, integer_only=integer_only)
            delta -= local_credit.bank.readout(local_credit.features, reference_columns[activate[linked]],
                                               integer_only=integer_only)
        isolated = float(on_gains[:, activate].sum(axis=1).mean())
        if cfg.retire and cfg.retirement_sample and self.active:
            sample = self.retirement.choice(len(self.active), min(cfg.retirement_sample, len(self.active)),
                                            replace=False, shuffle=False)
            sampled = [self.active[i] for i in sample]
            if local_credit is None:
                bank = CompiledBank(replace(self.interface, modules=tuple(e.module for e in sampled)))
                off_votes = module_votes(bank, bank.cq_trace(x, integer_only=integer_only).outputs)
                off_gains = transition_gains(scores, -off_votes, labels)
            else:
                off_gains = -local_credit.gains[:, sample]
                if local_credit.mass_utility is not None:
                    off_gains -= local_credit.mass_utility[:, None]
            off = cfg.observe_readiness(np.asarray([entry.readiness for entry in sampled]), off_gains)
            if cfg.retirement_budget_bits is None:
                retire = off >= cfg.module_threshold
            else:
                retire = off + occupancy > cfg.module_threshold
            if replacements:
                # A selected refinement already withdraws its reference's votes.
                retire &= [entry.identity not in replacements for entry in sampled]
            removal = tuple(entry.module for entry, yes in zip(sampled, retire, strict=True) if yes)
            if removal:
                retired_ids = [entry.identity for entry, yes in zip(sampled, retire, strict=True) if yes]
                detached = np.isin(self.references, retired_ids)
            retired_ages = np.asarray([self.updates - entry.birth
                                       for entry, yes in zip(sampled, retire, strict=True) if yes], dtype=np.int64)
            off_abs = float(np.abs(off_gains).mean())
            if local_credit is None:
                delta -= off_votes[:, retire].sum(axis=1, dtype=np.int32)
            else:
                delta -= local_credit.bank.readout(local_credit.features, sample[retire], integer_only=integer_only)
            isolated += float(off_gains[:, retire].sum(axis=1).mean())
            for entry, readiness, removed in zip(sampled, off, retire, strict=True):
                if not removed:
                    entry.readiness = readiness

        joint = 0.
        if activate.any() or removal:
            if np.any(scores + delta < 0):
                raise AssertionError("removed votes exceeded the active scores")
            if local_credit is None:
                joint = float(objective_gains(scores, scores + delta, labels).mean())
            else:
                joint = float((local_credit.utility * delta).sum(axis=1).mean())
                if local_credit.mass_utility is not None:
                    joint += float(local_credit.mass_utility.mean()) * (len(addition) - len(removal))

        protected = activate | detached
        survivor = ~protected
        new_modules = list(current.modules)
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
        if survivor.any():
            developed, changed = develop_with_inertia(
                self.prospective, scores, labels, survivor, self.bit_readiness,
                decay_factor=cfg.bit_decay_factor, threshold=cfg.bit_threshold, reference_votes=reference_votes,
                linear_credit=linear_credit, prepared=prepared)
            for i in np.flatnonzero(survivor):
                new_modules[i] = developed.program.modules[i]

        # Retire old positions before additions. Swap-tail deletes without scanning
        # the established population or changing the identity of surviving histories.
        for i in sorted(sample[retire], reverse=True):
            last = self.active.pop()
            if i < len(self.active):
                self.active[i] = last
        refinements = tuple((active_by_id[identity].module, module) for identity, module in replacements.items())
        for identity, module in replacements.items():
            entry = active_by_id[identity]
            entry.module = module
            entry.readiness = 0.
        self.references[detached | recycled] = -1
        for slot, module in zip(np.flatnonzero(acquisition), addition, strict=True):
            self.references[slot] = self.next_identity
            self.active.append(Established(module, self.updates, 0., self.next_identity))
            self.next_identity += 1

        restart = survivor & (self.renewal.random(len(survivor)) < cfg.restart)
        renew = restart | recycled
        activated_ages, restarted_ages = self.ages[activate].copy(), self.ages[restart].copy()
        self._initialize(np.flatnonzero(restart), new_modules)
        post_action = None
        reflected_replacements = 0
        if cfg.reflected_replacement:
            slot_readiness = np.where(renew | protected, 0., on)
            probability = reflected_probability(slot_readiness)
            slots = np.flatnonzero(self.post_rng.random(len(on)) < probability)
            reflected_replacements = len(slots)
            post_action = "random" if reflected_replacements else "nothing"
            if reflected_replacements:
                self._initialize(slots, new_modules, self.post_rng)
                renew[slots] = True
        self.retirees_readmitted += int(np.count_nonzero(self.recycled_slots & acquisition))
        self.retirees_discarded += (len(removal) - int(recycled.sum())
                                    + int(np.count_nonzero(self.recycled_slots & renew & ~activate)))
        replaced_slots = renew | activate
        self.recycled_slots[replaced_slots] = recycled[replaced_slots]

        self.readiness = np.where(renew | protected, 0., on)
        if renew.any():
            self.ages[renew] = 0
            for name, values in self.bit_readiness.items():
                slots = np.tile(renew, self.interface.classes) if name == "head" else renew
                values[slots] = 0
        self.prospective = CompiledBank(replace(current, modules=tuple(new_modules)))
        return PresenceStep(addition, removal, delta, on, off, activate, retire,
                            activated_ages, restarted_ages, retired_ages, isolated, joint, changed,
                            float(np.abs(on_gains).mean()), off_abs, int(recycled.sum()), post_action,
                            reflected_replacements, refinements)
