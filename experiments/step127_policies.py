"""Controlled shallow-LCL policies for Step 12.7 behavior experiments."""

from dataclasses import dataclass, replace
from time import process_time

import numpy as np

from lcl.adaptation import AdaptedEntries, GlobalAdaptation, ScaledMoments, deterministic_eligibility
from lcl.learner import ArrayTrainer, ArrayUpdate
from lcl.stability import count_decision


_MODES = ("simultaneous", "serial", "module", "oracle")
_HISTORIES = ("parameter", "module_reset", "behavior")
_MIXER, _RECEIVING, _HEAD = "bank0.mixer", "bank0.receiving", "head"


@dataclass(frozen=True)
class BehaviorHistory:
    """Wishes and sums of observation-level squares by encoded input and module."""

    inputs: np.ndarray
    signed: np.ndarray
    squared: np.ndarray

    @classmethod
    def empty(cls, fan_in, width):
        return cls(np.empty((0, fan_in), dtype=np.uint8),
                   np.empty((0, width), dtype=np.float64), np.empty((0, width), dtype=np.float64))

    def observe(self, inputs, wishes):
        inputs = np.asarray(inputs)
        wishes = np.asarray(wishes, dtype=np.float64)
        if (inputs.ndim != 2 or wishes.ndim != 2 or inputs.shape != (len(wishes), self.inputs.shape[1])
                or np.any((inputs != 0) & (inputs != 1))
                or wishes.shape != (len(inputs), self.signed.shape[1]) or not np.isfinite(wishes).all()):
            raise ValueError("Behavior observations must use the configured input and module shapes.")
        patterns, positions = np.unique(
            np.concatenate((self.inputs, inputs.astype(np.uint8, copy=False))), axis=0, return_inverse=True,
        )
        prior, batch = positions[:len(self.inputs)], positions[len(self.inputs):]
        signed = np.zeros((len(patterns), wishes.shape[1]), dtype=np.float64)
        squared = np.zeros_like(signed)
        signed[prior], squared[prior] = self.signed, self.squared
        np.add.at(signed, batch, wishes)
        np.add.at(squared, batch, np.square(wishes))
        return BehaviorHistory(patterns, signed, squared)

    def reconstruct(self, hidden_delta, units):
        """Return opposing moments of today's Boolean correction on the observed codes."""
        return ((self.signed[:, units] * hidden_delta).sum(axis=0),
                (self.squared[:, units] * np.square(hidden_delta)).sum(axis=0))

    def reset(self, units):
        if not len(units):
            return self
        signed, squared = self.signed.copy(), self.squared.copy()
        signed[:, units] = 0
        squared[:, units] = 0
        return BehaviorHistory(self.inputs, signed, squared)

    def to_payload(self, *, arrays=False):
        values = {"inputs": self.inputs, "signed": self.signed, "squared": self.squared}
        return values if arrays else {key: data.tolist() for key, data in values.items()}

    @classmethod
    def from_payload(cls, payload, fan_in, width):
        inputs = np.asarray(payload["inputs"]).reshape(-1, fan_in)
        values = cls(inputs.astype(np.uint8),
                     np.asarray(payload["signed"], dtype=np.float64).reshape(-1, width),
                     np.asarray(payload["squared"], dtype=np.float64).reshape(-1, width))
        if (len(values.inputs) != len(values.signed) or values.signed.shape != values.squared.shape
                or np.any((inputs != 0) & (inputs != 1)) or not np.isfinite(values.signed).all()
                or not np.isfinite(values.squared).all() or np.any(values.squared < 0)
                or len(np.unique(values.inputs, axis=0)) != len(values.inputs)):
            raise ValueError("Invalid encoded-pattern behavior history.")
        return values


class _StudyAdaptation(GlobalAdaptation):
    def to_payload(self, *, arrays=False):
        payload = super().to_payload(arrays=arrays)
        if self.behavior is not None:
            payload["step127_behavior"] = self.behavior.to_payload(arrays=arrays)
        return payload


@dataclass(frozen=True)
class StudyUpdate(ArrayUpdate):
    """Ordinary update telemetry plus explicit proposal and evaluation accounting."""

    selection: dict | None = None
    proposed_keys: tuple = ()
    accepted_keys: tuple = ()
    before_scores: np.ndarray | None = None
    after_scores: np.ndarray | None = None

    @property
    def masks(self):
        return {name: fit.accepted for name, fit in self.entries.items()}


def _tables(trainer, banks=None, head_bits=None):
    bank = trainer.banks[0] if banks is None else banks[0]
    table = {}
    if bank.mixer_pressure is not None:
        table[_MIXER] = bank.mixer
    if bank.activation_pressure is not None:
        table[_RECEIVING] = bank.activation
    table[_HEAD] = trainer.head_bits if head_bits is None else head_bits
    return table


def _key_groups(keys):
    groups = {}
    for position, (family, index) in enumerate(keys):
        groups.setdefault(family, ([], []))
        positions, indices = groups[family]
        positions.append(position)
        indices.append(index)
    return {family: (np.asarray(positions, dtype=np.intp), np.asarray(indices, dtype=np.intp))
            for family, (positions, indices) in groups.items()}


def elementary_changes(trainer, trace, keys, *, banks=None, head_bits=None):
    """Selected exact integer score and hidden displacements from one frozen trace."""
    bank = trainer.banks[0] if banks is None else banks[0]
    words = trainer.head_bits if head_bits is None else head_bits
    state = trace.banks[0]
    width = state.outputs.shape[1]
    classes = trace.head.scores.shape[1]
    coefficients = words.reshape(classes, width, 2).astype(np.int8)
    coefficients = coefficients[:, :, 1] - coefficients[:, :, 0]
    hidden = np.zeros((len(state.inputs), len(keys)), dtype=np.int8)
    scores = np.zeros((*hidden.shape, classes), dtype=np.int8)
    units = np.empty(len(keys), dtype=np.intp)
    outputs = state.outputs.astype(np.int8, copy=False)
    for family, (positions, indices) in _key_groups(keys).items():
        if family == _MIXER:
            unit, source, address = np.unravel_index(indices, bank.mixer.shape)
            direction = 1 - 2 * bank.mixer.ravel()[indices].astype(np.int8)
            count = state.counts[:, unit].astype(np.int16, copy=False) + (state.inputs[:, source] == address) * direction
            hidden[:, positions] = bank.activation[unit, count].astype(np.int8) - outputs[:, unit]
        elif family == _RECEIVING:
            unit, address = np.unravel_index(indices, bank.activation.shape)
            direction = 1 - 2 * bank.activation.ravel()[indices].astype(np.int8)
            hidden[:, positions] = (state.counts[:, unit] == address) * direction
        elif family == _HEAD:
            cells, address = np.unravel_index(indices, words.shape)
            category, unit = np.divmod(cells, width)
            direction = 1 - 2 * words.ravel()[indices].astype(np.int8)
            scores[:, positions, category] = (outputs[:, unit] == address) * direction
        else:
            raise ValueError(f"Unknown module table family {family!r}.")
        units[positions] = unit
        if family != _HEAD:
            scores[:, positions] = hidden[:, positions, None] * coefficients[:, unit].T[None, :, :]
    return scores, hidden, units


def score_gains(scores, changes, targets, *, moments=False):
    """Stable finite CE reduction for each candidate integer score displacement."""
    scores = np.asarray(scores, dtype=np.int64)
    changes = np.asarray(changes, dtype=np.int64)
    targets = np.asarray(targets)
    masses = scores[:, None, :] + 1
    total = masses.sum(axis=-1, keepdims=True)
    new_masses = masses + changes
    new_total = total + changes.sum(axis=-1, keepdims=True)
    numerator, denominator = total * new_masses, masses * new_total
    difference = numerator - denominator
    ratio = difference / np.minimum(numerator, denominator)
    terms = np.sign(difference) * np.log1p(np.abs(ratio))
    if targets.ndim == 1:
        loss_gains = terms[np.arange(len(scores)), :, targets]
        gains = loss_gains.mean(axis=0)
        radius = 16 * np.finfo(np.float64).eps * np.abs(loss_gains).mean(axis=0)
        for j in np.flatnonzero((radius > 0) & (np.abs(gains) <= radius)):
            gains[j] = count_decision(scores, scores + changes[:, j], targets)[0]
    else:
        weighted = terms * targets[:, None, :]
        loss_gains = weighted.sum(axis=-1)
        gains = loss_gains.mean(axis=0)
        radius = 24 * np.finfo(np.float64).eps * np.abs(weighted).sum(axis=-1).mean(axis=0)
        ambiguous = np.flatnonzero((radius > 0) & (np.abs(gains) <= radius))
        if len(ambiguous):
            scale = np.minimum(numerator[:, ambiguous], denominator[:, ambiguous]).astype(np.longdouble)
            delta = difference[:, ambiguous].astype(np.longdouble)
            terms = np.sign(delta) * np.log1p(np.abs(delta) / scale)
            weighted = terms * targets[:, None, :].astype(np.longdouble)
            finer = weighted.sum(axis=-1).mean(axis=0)
            finer_radius = 24 * np.finfo(np.longdouble).eps * np.abs(weighted).sum(axis=-1).mean(axis=0)
            gains[ambiguous] = np.where(np.abs(finer) > finer_radius, finer, 0)
    return (gains, loss_gains.sum(axis=0), np.square(loss_gains).sum(axis=0)) if moments else gains


def _scaled_moments(signed, squared, shape):
    # Scale around the largest evidence component before storing in the shared FP32 form.
    _, exponent = np.frexp(np.maximum(np.abs(signed), np.sqrt(squared)))
    exponent = np.where(squared > 0, exponent, -512).astype(np.int16)
    shift = np.where(squared > 0, exponent, 0).astype(np.int32)
    return ScaledMoments(np.ldexp(signed, -shift).astype(np.float32).reshape(shape),
                         np.ldexp(squared, -2 * shift).astype(np.float32).reshape(shape),
                         exponent.reshape(shape))


def _edit_masks(tables, keys):
    masks = {name: np.zeros(bits.shape, dtype=bool) for name, bits in tables.items()}
    for family, index in keys:
        masks[family].flat[index] = True
    return masks


def _module_ids(keys, tables, width):
    strides = {name: bits.size // width for name, bits in tables.items() if name != _HEAD}
    return np.fromiter((index // 2 % width if family == _HEAD else index // strides[family]
                        for family, index in keys), dtype=np.intp, count=len(keys))


def _representatives(units, gains):
    """One best positive entry per module, keeping the first exact tie."""
    chosen = {}
    for index in np.flatnonzero(gains > 0):
        unit = units[index]
        if unit not in chosen or gains[index] > gains[chosen[unit]]:
            chosen[unit] = index
    return np.array(sorted(chosen.values()), dtype=np.intp)


def _correction_counts(keys, units, scores, hidden):
    score_patterns, hidden_patterns = set(), set()
    for position, (family, _) in enumerate(keys):
        score_patterns.add(scores[:, position].tobytes())
        if family != _HEAD:
            hidden_patterns.add((int(units[position]), hidden[:, position].tobytes()))
    return {"distinct_score_corrections": len(score_patterns),
            "distinct_within_module_hidden_corrections": len(hidden_patterns)}


class StudyTrainer(ArrayTrainer):
    """One-bank research controls built on the ordinary scaled magnitude learner."""

    def __init__(self, model, *, mode="module", history="parameter", threshold=2, state=None, adaptation=None,
                 behavior=None, seed=42):
        if mode not in _MODES or history not in _HISTORIES:
            raise ValueError("Unknown Step 12.7 study mode or history.")
        if len(model.hidden_widths) != 1 or model.connectivity != "sequential":
            raise ValueError("The study policies require one ordinary LCL bank.")
        if mode == "oracle" and history != "parameter":
            raise ValueError("Elementary descent does not use statistical history.")
        self.mode, self.history = mode, history
        super().__init__(model, state=state, optimizer_state=adaptation, threshold=threshold, seed=seed,
                         objective="count", policy="statistical", backward="additive", eta=1)
        adapter = _StudyAdaptation.from_payload(self.adaptation.to_payload(arrays=True))
        saved = None if adaptation is None else adaptation.get("step127_behavior")
        if saved is not None and behavior is not None:
            raise ValueError("Supply behavior memory through either the checkpoint or the explicit argument.")
        behavior = saved if behavior is None else behavior
        if history == "behavior":
            if adapter.states.keys() - {_HEAD}:
                raise ValueError("Independent hidden moments cannot initialize behavioral history.")
            width, = model.hidden_widths
            fan_in = model.program.n_inputs
            adapter.behavior = (BehaviorHistory.empty(fan_in, width) if behavior is None
                                else BehaviorHistory.from_payload(behavior, fan_in, width)
                                if isinstance(behavior, dict) else behavior)
        elif behavior is not None:
            raise ValueError("A parameter-history policy cannot load behavioral history.")
        else:
            adapter.behavior = None
        self.adaptation = adapter

    @property
    def behavior_history(self):
        return self.adaptation.behavior

    def behavior_payload(self, *, arrays=True):
        return None if self.behavior_history is None else self.behavior_history.to_payload(arrays=arrays)

    def _observe(self, inputs, fitting, families):
        fits = {}
        advanced_history = self.behavior_history
        extra_forwards = 0
        if advanced_history is not None:
            advanced_history = advanced_history.observe(inputs, fitting[0])
            stored = self.forward(advanced_history.inputs)
            extra_forwards = 1
        for name, (bits, observation) in families.items():
            previous = self.adaptation.states.get(name)
            fit, _ = self.adaptation._propose(bits, observation, previous, 1, reset=False)
            if advanced_history is not None and name != _HEAD:
                keys = tuple((name, index) for index in range(bits.size))
                _, corrections, units = elementary_changes(self, stored, keys)
                signed, squared = advanced_history.reconstruct(corrections, units)
                updated = _scaled_moments(signed, squared, bits.shape)
                eligible = deterministic_eligibility(updated, self.threshold, fit.opposing > 0)
                metrics = {**fit.metrics, "historical_negative": int((signed < 0).sum()),
                           "eligible": int(eligible.sum())}
                fit = replace(fit, eligible=eligible, moments=updated, metrics=metrics)
            fits[name] = fit
        return fits, advanced_history, extra_forwards

    def _settle(self, tables, fits, masks, touched):
        entries, retained, resets = {}, {}, 0
        for name, fit in fits.items():
            mask = masks[name]
            support = fit.support
            reset = mask
            if self.history == "module_reset" and name != _HEAD and len(touched):
                reset = np.zeros_like(mask)
                reset[touched] = True
            moments = fit.moments
            if moments is not None:
                if self.history == "behavior" and name != _HEAD:
                    moments = None
                else:
                    moments = fit.moments.reset(reset)
                    retained[name] = moments
                    resets += int(reset.sum())
            metrics = {**fit.metrics, "committed": int(mask.sum()),
                       "deferred": int((fit.eligible & ~mask).sum()), "history_resets": int(reset.sum())}
            entries[name] = replace(fit, bits=tables[name] ^ mask, accepted=mask, moments=moments,
                                    _support=support, metrics=metrics)
        return entries, retained, resets

    def _oracle_fits(self, tables, gains, signed, squared):
        fits, evidence = {}, {}
        offset = 0
        for name, bits in tables.items():
            window = slice(offset, offset + bits.size)
            offset += bits.size
            moments = _scaled_moments(signed[window], squared[window], bits.shape)
            evidence[name] = moments
            eligible = (gains[window] > 0).reshape(bits.shape)
            fits[name] = AdaptedEntries(bits, np.zeros_like(eligible), eligible, np.zeros_like(moments.signed),
                                        moments.signed, None,
                                        {"entries": int(bits.size), "eligible": int(eligible.sum())})
        return fits, ((evidence.get(_MIXER), evidence.get(_RECEIVING)), evidence[_HEAD])

    def step(self, batch, *, eta=None):
        if eta not in (None, 1):
            raise ValueError("The study policies commit deterministically.")
        inputs, targets = batch
        tables = _tables(self)
        oracle = self.mode == "oracle"
        start = process_time()
        if oracle:
            trace, fitting, evidence, timing = self.forward(inputs), (), ((None, None), None), {}
            keys = tuple((name, index) for name, bits in tables.items() for index in range(bits.size))
            fits, behavior, extra_forwards = None, None, 0
        else:
            trace, fitting, direct, timing = self._learning_trace(batch)
            families, evidence = self._global_evidence(trace, fitting, direct, timing)
            fits, behavior, extra_forwards = self._observe(inputs, fitting, families)
            keys = tuple((name, int(index)) for name, fit in fits.items() for index in np.flatnonzero(fit.eligible))
        scores = trace.head.scores
        fallback = False
        simultaneous = self.mode == "simultaneous"
        if simultaneous:
            # These choices do not require scoring any proposal. Keep the
            # frozen tables and measure their effects after the timed update.
            prior_banks, prior_head = tuple(self.banks), self.head_bits
            units = _module_ids(keys, tables, self.model.hidden_widths[0])
            candidate, accepted = np.arange(len(keys)), np.arange(len(keys))
        else:
            delta, hidden, units = elementary_changes(self, trace, keys)
            evaluated = score_gains(scores, delta, targets, moments=oracle)
            if oracle:
                gains, signed, squared = evaluated
                fits, evidence = self._oracle_fits(tables, gains, signed, squared)
            else:
                gains = evaluated
            beneficial = np.flatnonzero(gains > 0)
            if self.mode == "module":
                candidate = _representatives(units, gains)
                accepted = candidate
                if len(candidate) > 1:
                    joint_gain = score_gains(scores, delta[:, candidate].sum(axis=1)[:, None, :], targets)[0]
                    if joint_gain <= 0:
                        accepted, fallback = candidate[[int(np.argmax(gains[candidate]))]], True
            else:
                candidate = (np.asarray([beneficial[np.argmax(gains[beneficial])]], dtype=np.intp)
                             if len(beneficial) else beneficial)
                accepted = candidate
        proposed_keys = tuple(keys[j] for j in candidate)
        accepted_keys = tuple(keys[j] for j in accepted)
        masks = _edit_masks(tables, accepted_keys)
        touched = np.unique(units[accepted])
        entries, retained, resets = self._settle(tables, fits, masks, touched)
        banks, head = self._proposed_executable(self.banks, self.head_bits, entries)
        continued = behavior.reset(touched) if behavior is not None else None
        end_training = process_time()
        extra_forward = 0
        if simultaneous:
            delta, hidden, _ = elementary_changes(self, trace, keys, banks=prior_banks, head_bits=prior_head)
            gains = score_gains(scores, delta, targets)
            beneficial = np.flatnonzero(gains > 0)
        if simultaneous and len(accepted):
            new = self.forward(inputs, banks=banks, head_bits=head)
            extra_forward = 1
            after_scores = new.head.scores
            old_votes = trace.head.votes.astype(np.int8).reshape(len(scores), scores.shape[1], -1)
            new_votes = new.head.votes.astype(np.int8).reshape(old_votes.shape)
            actual = (new_votes - old_votes).transpose(0, 2, 1)
            module_gains = score_gains(scores, actual[:, touched], targets).sum()
        else:
            after_scores = scores + delta[:, accepted].sum(axis=1)
            module_gains = gains[accepted].sum()
        actual_fit_gain = score_gains(scores, (after_scores - scores)[:, None, :], targets)[0]
        proposed_gain = actual_fit_gain
        if fallback:
            proposed_gain = joint_gain
        if not simultaneous and accepted_keys and actual_fit_gain <= 0:
            raise AssertionError("A strict fitting-loss policy attempted to publish a non-improving proposal.")
        self.banks, self.head_bits = banks, head
        if not oracle:
            self.adaptation.states = retained
            self.adaptation.behavior = continued
        timing["study_update"] = end_training - start
        timing["study_diagnostics"] = process_time() - end_training
        active = len(keys) if not oracle else len(beneficial)
        isolated_sum = float(gains[accepted].sum())
        selection = {
            "eligible": active, "positive_selected_pool": len(beneficial), "proposed": len(candidate),
            "accepted": len(accepted), "support_history_resets": resets,
            "hidden_history_reset_modules": (touched.tolist() if self.history != "parameter" else []),
            "proposed_fitting_gain": float(proposed_gain), "accepted_fitting_gain": float(actual_fit_gain),
            "accepted_isolated_gain_sum": isolated_sum,
            "internal_module_interference": float(module_gains - isolated_sum),
            "cross_module_interference": float(actual_fit_gain - module_gains),
            "touched_modules": touched.tolist(), "fallback": fallback,
            "objective_evaluations": (len(keys) + int(self.mode == "module" and len(candidate) > 1)
                                      if not simultaneous else 0),
            "diagnostic_evaluations": (len(keys) + len(touched) + 1 if simultaneous else 1),
            "complete_forward_evaluations": 1 + extra_forwards,
            "diagnostic_complete_forward_evaluations": extra_forward,
            "terminal": oracle and not accepted_keys,
            **_correction_counts(keys, units, delta, hidden),
        }
        return StudyUpdate(trace, fitting, evidence, (), entries[_HEAD], timing, entries, selection=selection,
                           proposed_keys=proposed_keys, accepted_keys=accepted_keys, before_scores=scores,
                           after_scores=after_scores)
