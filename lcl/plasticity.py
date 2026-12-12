"""Reference–candidate learning for shallow LCL."""

from dataclasses import asdict, dataclass, replace
from typing import Literal

import numpy as np

from .constructive import CompiledBank, Module, ShallowProgram, initialize
from .constructive_scale import (
    accumulate_evidence, contributions, develop_with_inertia, linear_module_credit, linear_reference_gains,
    objective_gains, module_votes,
)
from .stability import _log_count_ratios


def legacy_tanh_scale(settings):
    """Return the stored-to-native multiplier for an old tanh checkpoint."""
    if settings.get("tanh_readiness_units") is None:
        return settings.get("tanh_scale")
    return None


@dataclass(frozen=True)
class PlasticityConfig:
    population: int = 64
    retirement_sample: int = 64
    restart: float = 1 / 64
    seed: int = 42
    retire: bool = True
    bit_decay_factor: float = 1.
    module_decay_factor: float | None = None
    tanh_scale: float | None = None
    bit_threshold: float | None = None
    module_threshold: float | None = None
    retirement_budget_bits: int | None = None
    budget_admission_offset: bool = False
    reflected_replacement: bool = True
    fixed_threshold: bool = False
    receiving_entries: int | None = None
    surrogate_mixer_credit: Literal["adaptive", "narrow"] | None = None
    surrogate_radius: int = 2
    stochastic_presence: bool = False
    cq_bins: bool = False
    objective: Literal["count", "softmax"] = "count"

    def __post_init__(self):
        if self.objective not in ("count", "softmax"):
            raise ValueError("unknown shallow learning objective")
        if type(self.surrogate_mixer_credit) is bool:
            mode = "adaptive" if self.surrogate_mixer_credit else None
            object.__setattr__(self, "surrogate_mixer_credit", mode)
        if self.surrogate_mixer_credit not in (None, "adaptive", "narrow"):
            raise ValueError("unknown surrogate mixer credit mode")
        if type(self.surrogate_radius) is not int or self.surrogate_radius < 1:
            raise ValueError("surrogate radius must be a positive integer")
        if self.surrogate_radius != 2 and self.surrogate_mixer_credit != "narrow":
            raise ValueError("configurable surrogate radius requires narrow mixer credit")
        if self.stochastic_presence and self.tanh_scale is None:
            raise ValueError("stochastic presence requires native tanh readiness")
        if self.module_decay_factor is None:
            default_factor = .99 if self.tanh_scale is None else 1.
            object.__setattr__(self, "module_decay_factor", default_factor)
        if any(not 0. <= factor <= 1. for factor in (self.bit_decay_factor, self.module_decay_factor)):
            raise ValueError("decay factors must be in [0, 1]")
        if self.tanh_scale is not None:
            if not np.isfinite(self.tanh_scale) or self.tanh_scale <= 0.:
                raise ValueError("tanh scale must be positive and finite")
            if self.bit_decay_factor != 1. or self.module_decay_factor != 1.:
                raise ValueError("tanh readiness requires decay factors of 1")
        threshold_scale = 1. if self.tanh_scale is None else self.tanh_scale
        if self.bit_threshold is None:
            object.__setattr__(self, "bit_threshold", .5 * threshold_scale)
        if self.module_threshold is None:
            object.__setattr__(self, "module_threshold", threshold_scale)
        if any(not np.isfinite(k) or k <= 0 for k in (self.bit_threshold, self.module_threshold)):
            raise ValueError("bit and module thresholds must be positive and finite")

        budget = self.retirement_budget_bits
        if budget is not None and (type(budget) is not int or budget <= 0):
            raise ValueError("retirement budget must be a positive integer number of LUT bits")
        if self.budget_admission_offset and (not self.retire or budget is None):
            raise ValueError("the admission offset requires retirement and a retirement budget")
        if self.receiving_entries is not None and (type(self.receiving_entries) is not int or self.receiving_entries < 1):
            raise ValueError("receiving entries must be a positive integer")

    def checkpoint_settings(self):
        settings = asdict(self)
        if not self.cq_bins:
            del settings["cq_bins"]
        if not self.stochastic_presence:
            del settings["stochastic_presence"]
        if self.objective == "count":
            del settings["objective"]
        settings["reference_candidates"] = True
        if self.tanh_scale is not None:
            settings["tanh_readiness_units"] = "native"
        if self.retirement_budget_bits is not None:
            settings["retirement_budget_rule"] = ("tanh_endpoint_offset"
                                                  if self.tanh_scale is not None and not self.stochastic_presence
                                                  else "offset")
        return settings

    @classmethod
    def from_checkpoint(cls, settings):
        settings = dict(settings)
        if settings.pop("reference_candidates", None) is not True:
            raise ValueError("original learning checkpoints require the historical learner for resume")
        if "decay" in settings:
            forgotten = settings.pop("decay")
            module_forgotten = settings.pop("module_decay", None)
            settings["bit_decay_factor"] = 1. - forgotten
            settings["module_decay_factor"] = 1. - (forgotten if module_forgotten is None else module_forgotten)
        for name in ("stochastic_tanh", "clip_readiness", "adaptive_threshold"):
            if settings.pop(name, False):
                raise ValueError(f"checkpoint option {name} requires the historical learner")
        rule = settings.pop("retirement_budget_rule", None)
        if rule not in (None, "offset", "tanh_endpoint_offset"):
            raise ValueError("unknown retirement budget rule")
        if (rule is None and settings.get("retirement_budget_bits") is not None
                and settings.get("module_threshold", 1.) != 1.):
            raise ValueError("the historical budget multiplier requires a module threshold of 1 to resume")
        scale = legacy_tanh_scale(settings)
        units = settings.pop("tanh_readiness_units", None)
        if units is not None and (units != "native" or settings.get("tanh_scale") is None):
            raise ValueError("unknown tanh readiness units")
        if scale is not None:
            for name in ("bit_threshold", "module_threshold"):
                if settings.get(name) is not None:
                    settings[name] *= scale
        if rule == "tanh_endpoint_offset" and (units != "native" or settings.get("stochastic_presence", False)):
            raise ValueError("the tanh endpoint budget requires native deterministic readiness")
        return cls(**settings)

    def observe_readiness(self, previous, gains):
        rms = np.sqrt(np.square(gains).mean(axis=0))
        evidence = np.divide(gains.mean(axis=0), rms, out=np.zeros_like(rms), where=rms > 0)
        return accumulate_evidence(previous, evidence, self.module_decay_factor, tanh_scale=self.tanh_scale)


def reflected_probability(readiness, tanh_scale=None):
    """Apply the same replacement curve in the accumulator's stored units."""
    scale = 1. if tanh_scale is None else tanh_scale
    start, full = .5 * scale, 10. * scale
    return np.clip((-readiness - start) / (full - start), 0., 1.)


def transition_gains(scores, vote_delta, labels, objective="count"):
    """Per-example loss gain of independently replacing each reference."""
    if objective != "count" or np.ndim(labels) == 2:
        before = np.broadcast_to(scores[:, None, :], vote_delta.shape)
        return objective_gains(before, before + vote_delta, labels, objective)
    labels = np.asarray(labels, dtype=np.intp)
    a = scores[np.arange(len(scores)), labels].astype(np.int64)[:, None] + 1
    total = scores.sum(axis=1, dtype=np.int64)[:, None] + scores.shape[1]
    new_total = total + vote_delta.sum(axis=2)
    new_true = a + vote_delta[np.arange(len(scores)), :, labels]
    return _log_count_ratios(total * new_true, new_total * a)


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

    def __init__(self, inputs, classes, config, saved=None):
        self.interface = ShallowProgram(inputs, classes, receiving_entries=config.receiving_entries)
        self.config = config
        # Retain the renewal, retirement and replacement streams from the identity run.
        seeds = np.random.SeedSequence(config.seed).spawn(5)
        self.renewal = np.random.default_rng(seeds[0])
        self.presence_rng = np.random.default_rng(seeds[1]) if config.stochastic_presence else None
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
        if saved is None:
            self.prospective = self._draw(config.population)
        else:
            if PlasticityConfig.from_checkpoint(saved["config"]) != config:
                raise ValueError("checkpoint plasticity configuration changed")
            multiplier = legacy_tanh_scale(saved["config"])

            def restore_readiness(values, dtype):
                readiness = np.asarray(values, dtype=dtype)
                if multiplier is not None:
                    return np.clip(readiness * multiplier, -1., 1.)
                return readiness

            self.updates = saved["updates"]
            self.renewal.bit_generator.state = saved["renewal"]
            if config.stochastic_presence:
                self.presence_rng.bit_generator.state = saved["presence_rng"]
            self.retirement.bit_generator.state = saved["retirement"]
            if config.reflected_replacement:
                self.post_rng.bit_generator.state = saved["post_rng"]
            self.prospective = CompiledBank(ShallowProgram.from_payload(saved["prospective"]))
            self.readiness = restore_readiness(saved["readiness"], float)
            self.bit_readiness = {
                name: restore_readiness(values, np.float32)
                for name, values in saved["bit_readiness"].items()
            }
            self.ages = np.asarray(saved["ages"], dtype=np.int64)
            active = ShallowProgram.from_payload(saved["active"])
            if any(replace(program, modules=()) != self.interface for program in (active, self.prospective.program)):
                raise ValueError("checkpoint shallow program interface changed")
            identities = saved["active_ids"]
            off_readiness = restore_readiness(saved["off_readiness"], float).tolist()
            self.active = [Established(module, born, readiness, identity)
                           for module, born, readiness, identity in zip(active.modules, saved["birth"],
                                                                        off_readiness, identities, strict=True)]
            self.references = np.asarray(saved["references"], dtype=np.int64)
            self.next_identity = saved["next_identity"]
            self.fork_rng.bit_generator.state = saved["fork_rng"]
            linked = self.references[self.references != -1].tolist()
            if (self.references.shape != (config.population,) or len(set(identities)) != active.width
                    or len(set(linked)) != len(linked) or not set(linked).issubset(identities)
                    or any(not 0 <= identity < self.next_identity for identity in identities)):
                raise ValueError("checkpoint has inconsistent candidate references")
            tracker = saved.get("retirement_tracker")
            if tracker is None:
                self.retirement_tracking_start = self.updates
            else:
                self.recycled_slots[:] = tracker["recycled_slots"]
                self.retirement_tracking_start = tracker["start_update"]
                self.retirees_readmitted = tracker["readmitted"]
                self.retirees_discarded = tracker["discarded"]

    def _draw(self, count, rng=None):
        # The ordinary random mixer and head use the existing midpoint threshold.
        seed = int((self.renewal if rng is None else rng).integers(2**63))
        entries = self.interface.receiving_entries
        # Keep legacy full-resolution executable flags compatible with its checkpoints.
        train_activation = entries is None or not self.config.fixed_threshold
        return CompiledBank(initialize(self.interface.n_inputs, self.interface.classes, count, seed, zero=False,
                                       receiving_entries=entries, train_activation=train_activation))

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
        return len(self.active) * (2 * self.interface.n_inputs + self.interface.activation_bits
                                   + 2 * self.interface.classes)

    def retirement_fates(self):
        """Cumulative outcomes for retirement episodes since tracking began."""
        pending = int(self.recycled_slots.sum())
        return {"start_update": self.retirement_tracking_start,
                "retired": self.retirees_readmitted + self.retirees_discarded + pending,
                "readmitted": self.retirees_readmitted, "discarded": self.retirees_discarded,
                "pending": pending}

    def payload(self):
        state = {"config": self.config.checkpoint_settings(), "updates": self.updates,
                 "prospective": self.prospective.program.to_payload(),
                 "readiness": self.readiness.tolist(), "ages": self.ages.tolist(),
                 "retirement_tracker": {**self.retirement_fates(),
                                        "recycled_slots": self.recycled_slots.tolist()},
                 "active": self.program().to_payload(), "birth": [e.birth for e in self.active],
                 "off_readiness": [e.readiness for e in self.active],
                 "bit_readiness": {name: values.tolist() for name, values in self.bit_readiness.items()},
                 "renewal": self.renewal.bit_generator.state,
                 "retirement": self.retirement.bit_generator.state}
        if self.config.reflected_replacement:
            state["post_rng"] = self.post_rng.bit_generator.state
        if self.config.stochastic_presence:
            state["presence_rng"] = self.presence_rng.bit_generator.state
        state.update(active_ids=[entry.identity for entry in self.active],
                     references=self.references.tolist(), next_identity=self.next_identity,
                     fork_rng=self.fork_rng.bit_generator.state)
        return state

    def _sample_presence(self, readiness):
        return self.presence_rng.random(readiness.shape) < np.clip(readiness, 0., 1.)

    def step(self, x, scores, labels=None, *, local_credit=None, integer_only=False):
        cfg = self.config
        if cfg.objective == "softmax" and (local_credit is not None or np.ndim(labels) != 1):
            raise ValueError("softmax plasticity requires shallow hard-label training")
        self.updates += 1
        self.ages += 1
        current = self.prospective.program
        active_by_id = {entry.identity: entry for entry in self.active}
        linked = self.references >= 0
        reference_votes = linear_credit = prepared = None
        if local_credit is None:
            if cfg.cq_bins:
                trace = self.prospective.cq_trace(x, integer_only=integer_only)
                on_votes = module_votes(self.prospective, trace.outputs)
                prepared = trace, on_votes
            else:
                on_votes = contributions(self.prospective, x, True, integer_only=integer_only)
            reference_votes = np.zeros_like(on_votes)
            if linked.any():
                modules = tuple(active_by_id[identity].module for identity in self.references[linked])
                bank = CompiledBank(replace(self.interface, modules=modules))
                reference_votes[:, linked] = contributions(bank, x, True, integer_only=integer_only)
            on_delta = on_votes - reference_votes
            on_gains = transition_gains(scores, on_delta, labels, cfg.objective)
        else:
            positions = {entry.identity: i for i, entry in enumerate(self.active)}
            reference_columns = np.array([positions[identity] for identity in self.references[linked]], dtype=np.intp)
            trace_fn = self.prospective.cq_trace if cfg.cq_bins else self.prospective.trace_receivers
            trace = trace_fn(x, integer_only=integer_only)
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
        if cfg.stochastic_presence:
            offset = occupancy * cfg.tanh_scale * ~linked if cfg.budget_admission_offset else 0.
            activate = self._sample_presence(on - offset)
        elif cfg.tanh_scale is not None and cfg.budget_admission_offset:
            cutoff = cfg.module_threshold + occupancy * (1. - cfg.module_threshold) * ~linked
            # Saturated +1 cannot admit new width at or above budget.
            activate = (on >= cutoff) & (linked | (occupancy < 1.))
        else:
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
                off_votes = contributions(bank, x, True, integer_only=integer_only)
                off_gains = transition_gains(scores, -off_votes, labels, cfg.objective)
            else:
                off_gains = -local_credit.gains[:, sample]
                if local_credit.mass_utility is not None:
                    off_gains -= local_credit.mass_utility[:, None]
            off = cfg.observe_readiness(np.asarray([entry.readiness for entry in sampled]), off_gains)
            if cfg.stochastic_presence:
                retire = self._sample_presence(off + occupancy * cfg.tanh_scale)
            elif cfg.retirement_budget_bits is None:
                retire = off >= cfg.module_threshold
            elif cfg.tanh_scale is not None:
                # Include saturated -1 once the budget reaches the endpoint.
                cutoff = cfg.module_threshold - occupancy * (1. + cfg.module_threshold)
                retire = (occupancy >= 1.) | (off > cutoff)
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
                joint = float(objective_gains(scores, scores + delta, labels, cfg.objective).mean())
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
                self.prospective, x, scores, labels, survivor, self.bit_readiness,
                decay_factor=cfg.bit_decay_factor, threshold=cfg.bit_threshold, fixed_threshold=cfg.fixed_threshold,
                tanh_scale=cfg.tanh_scale, reference_votes=reference_votes,
                surrogate_mixer_credit=cfg.surrogate_mixer_credit, surrogate_radius=cfg.surrogate_radius,
                linear_credit=linear_credit, integer_only=integer_only, objective=cfg.objective,
                cq_bins=cfg.cq_bins, prepared=prepared)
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
            probability = reflected_probability(slot_readiness, cfg.tanh_scale)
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
