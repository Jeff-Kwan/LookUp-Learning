"""Reference–candidate readiness, publication, retirement, and recycling."""

from dataclasses import asdict, dataclass, field, replace
from math import sqrt

import numpy as np

from .adaptation import accumulate_evidence
from .bank_credit import develop_with_inertia
from .constructive import BankProgram, CompiledBank, Module, initialize
from .count_quant import DEFAULT_SURROGATE_RADIUS, ENTRIES
from .terminal_credit import TerminalCredit


@dataclass(frozen=True)
class PlasticityConfig:
    population: int = 64
    restart: float = 1 / 64
    seed: int = 42
    retire: bool = True
    bit_decay_factor: float = .99
    module_decay_factor: float | None = None
    bit_threshold: float | None = None
    module_threshold: float | None = None
    reflected_replacement: bool = True
    module_penalty: float = 0.
    surrogate_radius: float = DEFAULT_SURROGATE_RADIUS

    def __post_init__(self):
        if not 0. < self.surrogate_radius <= 1.:
            raise ValueError("surrogate radius must be in (0, 1]")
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

        price = float(self.module_penalty)
        if not np.isfinite(price) or price < 0:
            raise ValueError("module penalty must be finite and nonnegative")
        object.__setattr__(self, "module_penalty", price)

    def settings(self):
        settings = asdict(self)
        settings["reference_candidates"] = True
        return settings

    def observe_readiness(self, previous, gains, *, module_delta=0):
        """Apply the structural price to task gains before RMS normalization."""
        price = self.module_penalty
        if price:
            if gains.dtype.kind != "f":
                gains = gains.astype(np.float64)
            delta = np.asarray(module_delta, dtype=gains.dtype)
            limits = np.finfo(gains.dtype)
            if price < sqrt(limits.tiny) or price > sqrt(float(limits.max) / (4 * len(gains))):
                # RMS is scale-invariant. Use safe units for extreme prices,
                # leaving refinement columns in their original units.
                peaks = np.abs(gains).max(axis=0).astype(np.float64)
                units = np.where(delta != 0, np.maximum(peaks, price), 1.)
                gains = (gains / units - (price / units) * delta).astype(gains.dtype)
            else:
                gains = gains - price * delta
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

    def __init__(self, inputs, classes, config, *, directional=False, smooth=False):
        self.interface = BankProgram(inputs, classes)
        self.config = config
        self.directional = directional
        self.smooth = smooth
        # Preserve the original stream indices. Index 2 belonged to retirement sampling.
        seeds = np.random.SeedSequence(config.seed).spawn(5)
        self.renewal = np.random.default_rng(seeds[0])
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
        return initialize(self.interface.n_inputs, self.interface.classes, count, seed)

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
        return len(self.active) * (2 * self.interface.n_inputs + ENTRIES
                                   + 2 * self.interface.classes)

    def retirement_fates(self):
        """Cumulative outcomes for retirement episodes since tracking began."""
        pending = int(self.recycled_slots.sum())
        return {"start_update": self.retirement_tracking_start,
                "retired": self.retirees_readmitted + self.retirees_discarded + pending,
                "readmitted": self.retirees_readmitted, "discarded": self.retirees_discarded,
                "pending": pending}

    def _retirements(self, credit, refinements, packed):
        cfg = self.config
        if not (cfg.retire and self.active):
            return _Retirements()

        bank, features = credit.bank, credit.features
        gains = credit.retirement_gains()

        previous = [entry.readiness for entry in self.active]
        if self.directional:
            signal = cfg.observe_readiness(
                np.asarray(previous, dtype=np.float32), gains.astype(np.float32, copy=False), module_delta=-1)
        else:
            signal = cfg.observe_readiness(np.asarray(previous), gains, module_delta=-1)
        selected = signal >= cfg.module_threshold
        if refinements:
            # A selected refinement already withdraws its reference's votes.
            selected &= [entry.identity not in refinements for entry in self.active]

        removed = []
        for entry, readiness, retire in zip(self.active, signal, selected, strict=True):
            if retire:
                removed.append(entry)
            else:
                entry.readiness = readiness
        positions = np.flatnonzero(selected)
        withdrawn = bank.readout(features, positions, integer_only=packed) if len(positions) else 0
        return _Retirements(
            signal=signal,
            selected=selected,
            positions=tuple(positions),
            modules=tuple(entry.module for entry in removed),
            ages=np.asarray([self.updates - entry.birth for entry in removed], dtype=np.int64),
            detached=np.isin(self.references, [entry.identity for entry in removed]) if removed else False,
            withdrawn_votes=withdrawn,
            isolated_gain=float(gains.sum(axis=1, where=selected).mean()) if len(positions) else 0.,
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

    def step(self, x, scores, labels=None, *, local_credit=None, terminal_credit=None, integer_only=False):
        cfg = self.config
        self.updates += 1
        self.ages += 1
        current = self.prospective
        active_by_id = {entry.identity: entry for entry in self.active}
        linked = self.references >= 0
        trace = current.cq_trace(x, integer_only=integer_only)
        credit = local_credit if local_credit is not None else terminal_credit
        if credit is None:
            bank = CompiledBank(self.program())
            published = bank.cq_trace(x, integer_only=integer_only)
            credit = TerminalCredit(bank, published.outputs, scores, labels)
        positions = {entry.identity: i for i, entry in enumerate(self.active)}
        reference_columns = np.array([positions[identity] for identity in self.references[linked]], dtype=np.intp)
        on_gains, development = credit.proposals(current, trace, linked, reference_columns)
        if local_credit is None and self.directional:
            on_gains = on_gains.astype(np.float32)
        # A linked proposal replaces its reference at equal published width.
        on = cfg.observe_readiness(self.readiness, on_gains, module_delta=~linked)
        activate = on >= cfg.module_threshold
        acquisition = activate & ~linked
        acquired_slots = np.flatnonzero(acquisition)
        additions = current.export_modules(acquired_slots)
        refinement_slots = np.flatnonzero(activate & linked)
        replacements = dict(zip(self.references[refinement_slots], current.export_modules(refinement_slots), strict=True))
        delta_dtype = np.int32 if local_credit is None else np.int64
        if activate.any():
            delta = current.readout(trace.outputs, activate, integer_only=integer_only).astype(delta_dtype, copy=False)
            replaced_columns = reference_columns[activate[linked]]
            if len(replaced_columns):
                delta -= credit.bank.readout(credit.features, replaced_columns, integer_only=integer_only)
        else:
            delta = np.zeros_like(scores, dtype=delta_dtype)
        retirements = self._retirements(credit, replacements, integer_only)
        delta -= retirements.withdrawn_votes
        isolated = float(on_gains[:, activate].sum(axis=1).mean()) + retirements.isolated_gain
        removal = retirements.modules

        joint = 0.
        if activate.any() or removal:
            if np.any(scores + delta < 0):
                raise AssertionError("removed votes exceeded the active scores")
            joint = credit.joint_gain(delta, len(additions) - len(removal))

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
                wish, moments = credit.development(current, trace, development)
            else:
                wish, moments = credit.development(trace, development)
            developed, changed, coverage = develop_with_inertia(
                self.prospective, trace, wish, moments, survivor, self.bit_readiness,
                decay_factor=cfg.bit_decay_factor, threshold=cfg.bit_threshold,
                directional=self.directional, smooth=self.smooth, surrogate_radius=cfg.surrogate_radius)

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
