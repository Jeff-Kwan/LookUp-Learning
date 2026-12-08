"""FP32 historical evidence and baseline analytical/greedy proposals."""

from dataclasses import dataclass
from time import process_time

import numpy as np

from .kernels import activation_evidence as fit_activation
from .kernels import adjacent, mixer_evidence as fit_mixer
from .program import Program
from .statistical import StatisticalFit, StatisticalState, fit_statistical


@dataclass(frozen=True)
class OptimizerState:
    """Portable executable and ordinary pressure in trainable-signal order."""

    program: Program
    pressures: tuple[tuple[float, ...], ...]

    def fingerprint(self):
        cells = (self.program.cells[index - self.program.n_inputs] for index in self.program.trainable_signals)
        return tuple(cell.table for cell in cells), self.pressures


@dataclass(frozen=True)
class EntryFit:
    """Proposed executable bits and pressure over the same array dimensions."""

    bits: np.ndarray
    pressure: np.ndarray
    eligible: np.ndarray
    accepted: np.ndarray
    metrics: dict


@dataclass(frozen=True)
class DenseAudit:
    """Matched local counterfactuals on unchanged fitting wishes and source rows."""

    old_pressure: np.ndarray
    pre_opposition: np.ndarray
    residual_opposition: np.ndarray
    reference_retained_pressure: np.ndarray
    receiver_changed: np.ndarray
    accepted: np.ndarray
    eligible: np.ndarray


@dataclass(frozen=True)
class DenseFit:
    """One bank's complete proposal, derived from its frozen batch arrays."""

    mixer: np.ndarray
    activation: np.ndarray
    mixer_pressure: np.ndarray | None
    activation_pressure: np.ndarray | None
    mixer_evidence: np.ndarray | None
    activation_evidence: np.ndarray | None
    mixer_edits: np.ndarray | None
    activation_edits: np.ndarray | None
    mixer_eligible: np.ndarray | None
    activation_eligible: np.ndarray | None
    metrics: dict
    audit: DenseAudit | None
    activation_counts: np.ndarray | None = None
    activation_statistics: StatisticalFit | None = None


def _family(evidence, pressure, eligible, accepted, clipped, threshold):
    """Report counts and evidence in the caller's native numerical units."""
    if evidence is None:
        return dict.fromkeys(
            ("entries", "nonzero_evidence", "absolute_evidence_sum", "eligible", "committed", "deferred",
             "clipped", "pressure_sum", "positive_pressure_entries", "near_threshold_pressure_entries",
             "pressure_max"), 0,
        )
    eligible_count = int(np.count_nonzero(eligible))
    committed = int(np.count_nonzero(accepted))
    return {
        "entries": evidence.size,
        "nonzero_evidence": int(np.count_nonzero(evidence)),
        "absolute_evidence_sum": np.abs(evidence).sum().item(),
        "eligible": eligible_count,
        "committed": committed,
        "deferred": eligible_count - committed,
        "clipped": int(np.count_nonzero(clipped)),
        "pressure_sum": pressure.sum().item(),
        "positive_pressure_entries": int(np.count_nonzero(pressure)),
        "near_threshold_pressure_entries": int(np.count_nonzero(pressure >= 0.75 * threshold)),
        "pressure_max": pressure.max(initial=0).item(),
    }


def _working_arrays(bits, evidence, pressure, threshold):
    evidence, pressure = np.asarray(evidence, dtype=np.float32), np.asarray(pressure, dtype=np.float32)
    if bits.shape != evidence.shape or bits.shape != pressure.shape:
        raise ValueError("executable, evidence and pressure shapes must match")
    if threshold <= 0 or not np.isfinite(threshold):
        raise ValueError("threshold must be positive and finite")
    if not np.isfinite(evidence).all() or not np.isfinite(pressure).all() or (pressure < 0).any() or (
        pressure >= threshold
    ).any():
        raise ValueError("evidence must be finite and pressure finite and below threshold")
    return evidence, pressure


def _opposition(bits, evidence):
    return np.where(bits, -evidence, evidence)


def _cap_and_reset(provisional, edits, threshold, ceiling):
    clipped = (provisional >= threshold) & ~edits
    return np.where(edits, 0, np.where(clipped, ceiling, provisional)), clipped


def fit_head(bits, evidence, pressure, *, threshold):
    """Analytically fit a bank of Boolean LUT entries and retain ordinary pressure."""
    bits = np.asarray(bits, dtype=np.bool_)
    evidence, old = _working_arrays(bits, evidence, pressure, threshold)
    provisional = np.maximum(0, old + _opposition(bits, evidence))
    accepted = provisional >= threshold
    new_pressure = np.where(accepted, 0, provisional)
    metrics = _family(evidence, new_pressure, accepted, accepted, None, threshold)
    return EntryFit(bits ^ accepted, new_pressure, accepted, accepted, metrics)


def _marginals(counts, activation, fitting, visits, rising):
    """Evaluate all surviving local gains from shared adjacent-count cases."""
    current = activation[counts]
    maximum = len(activation) - 1
    output_up = activation[np.minimum(counts + 1, maximum)]
    output_down = activation[np.maximum(counts - 1, 0)]
    signed = current.astype(np.int8)
    rising_evidence = fitting * (output_up.astype(np.int8) - signed)
    falling_evidence = fitting * (output_down.astype(np.int8) - signed)
    add_gain = visits @ rising_evidence
    remove_gain = visits @ falling_evidence
    return np.where(rising, add_gain, remove_gain)


def _greedy_receiver(inputs, counts, activation, fitting, bits, opposing, old, eligible, threshold):
    """Synthesize a greedy proposal, breaking score ties at the first flat index."""
    candidates = np.flatnonzero(eligible)
    if candidates.size == 0:
        return candidates, counts, 0
    bits = bits[candidates]
    edit_cost = threshold - old[candidates]
    current = counts.copy()
    remaining = np.ones(candidates.size, dtype=np.bool_)
    accepted = []
    visits = None
    gains = opposing[candidates] - edit_cost
    reconsidered = 0
    while remaining.any():
        reconsidered += int(np.count_nonzero(remaining))
        best = int(np.argmax(gains))
        if not gains[best] > 0:
            break
        entry = int(candidates[best])
        accepted.append(entry)
        affected = inputs[:, entry // 2] == bool(entry % 2)
        current += affected if not bits[best] else -affected.astype(current.dtype)
        remaining[best] = False
        if not remaining.any():
            break
        if visits is None:
            # Use one receiver-local mask matrix, not a bank-wide edge tensor.
            visit_mask = inputs[:, candidates // 2].T == (candidates % 2)[:, None]
            visits = np.ascontiguousarray(visit_mask, dtype=np.float32)
        gains = _marginals(current, activation, fitting, visits, ~bits) - edit_cost
        gains[~remaining] = -1
    return np.asarray(accepted, dtype=np.intp), current, reconsidered


@dataclass(frozen=True)
class GreedyProposal:
    """Candidate flips and the associated counts for a frozen receiver bank."""

    edits: np.ndarray
    counts: np.ndarray
    marginals: int
    sequential_max: int
    cpu_seconds: float


def greedy_proposal(inputs, counts, mixer, activation, fitting, opposition, old, eligible, threshold):
    started = process_time()
    flat_eligible = eligible.reshape(len(mixer), -1)
    selected = np.zeros_like(flat_eligible)
    marginals = sequential = 0
    after = counts.copy()
    for receiver in np.flatnonzero(flat_eligible.any(axis=1)):
        indices, receiver_counts, examined = _greedy_receiver(
            inputs, counts[:, receiver], activation[receiver], fitting[:, receiver], mixer[receiver].ravel(),
            opposition[receiver].ravel(), old[receiver].ravel(), flat_eligible[receiver], threshold,
        )
        selected[receiver, indices] = True
        after[:, receiver] = receiver_counts
        marginals += examined
        sequential = max(sequential, len(indices))
    return GreedyProposal(selected.reshape(mixer.shape), after, marginals, sequential, process_time() - started)


def fit_dense(
    inputs, counts, mixer, activation, fitting, mixer_evidence, activation_evidence, mixer_pressure, activation_pressure,
    *, threshold, unit_scale=1, allocation="greedy", conditional=False, pressure_policy="original", audit=False,
    activation_statistics: StatisticalState | None = None,
):
    """Prepare a baseline layer transition without changing any frozen arrays."""
    started = process_time()
    if (unit_scale, allocation, pressure_policy) != (1, "greedy", "original"):
        raise ValueError("the active learner supports ordinary FP32 greedy adaptation")
    if (mixer_pressure is None) != (mixer_evidence is None) or (
        (activation_pressure is None) != (activation_evidence is None)
    ):
        raise ValueError("each trainable family must have both evidence and pressure")
    if activation_statistics is not None and activation_pressure is None:
        raise ValueError("statistical activation evidence requires trainable LUTs")
    inputs, counts, fitting = map(np.asarray, (inputs, counts, fitting))
    mixer, activation = np.asarray(mixer, dtype=np.bool_), np.asarray(activation, dtype=np.bool_)
    receivers, fan_in = activation.shape[0], inputs.shape[1]
    if mixer.shape != (receivers, fan_in, 2) or activation.shape != (receivers, fan_in + 1) or (
        counts.shape != (len(inputs), receivers) or fitting.shape != counts.shape
    ):
        raise ValueError("dense bank dimensions do not match")

    selection_cpu = conditional_cpu = audit_cpu = inertia_cpu = activation_memory_cpu = 0.0
    conditional_count = 0
    mix_edits = act_edits = mix_eligible = act_eligible = mix_clipped = trace_audit = None
    after_counts = proposal = activation_counts = statistical_fit = None
    new_mix, new_activation = mixer, activation
    changed_mixer = np.zeros(receivers, dtype=np.bool_)

    if mixer_pressure is not None:
        clock = process_time()
        mixer_evidence, old = _working_arrays(mixer, mixer_evidence, mixer_pressure, threshold)
        pre = _opposition(mixer, mixer_evidence)
        pending = np.maximum(0, old + pre)
        mix_eligible = pending >= threshold
        inertia_cpu += process_time() - clock
        clock = process_time()
        proposal = greedy_proposal(inputs, counts, mixer, activation, fitting, pre, old, mix_eligible, threshold)
        mix_edits, after_counts = proposal.edits, proposal.counts
        selection_cpu = process_time() - clock
        new_mix = mixer ^ mix_edits
        changed_mixer = mix_edits.any(axis=(1, 2))

    if activation_pressure is not None:
        activation_counts = after_counts if conditional and after_counts is not None else counts
        if conditional and changed_mixer.any():
            clock = process_time()
            activation_evidence = np.array(activation_evidence, copy=True)
            activation_evidence[changed_mixer] = fit_activation(
                after_counts[:, changed_mixer], fitting[:, changed_mixer], fan_in + 1,
            )
            conditional_cpu = process_time() - clock
            conditional_count = int(np.count_nonzero(changed_mixer))
        clock = process_time()
        if activation_statistics is None:
            activation_evidence, activation_old = _working_arrays(
                activation, activation_evidence, activation_pressure, threshold,
            )
            activation_pending = np.maximum(0, activation_old + _opposition(activation, activation_evidence))
            act_eligible = act_edits = activation_pending >= threshold
            activation_pressure = np.where(act_edits, 0, activation_pending)
            new_activation = activation ^ act_edits
            activation_memory_cpu = process_time() - clock
        else:
            statistical_fit = fit_statistical(
                activation, activation_evidence, activation_statistics, ordinary_threshold=threshold,
            )
            act_eligible = act_edits = statistical_fit.accepted
            new_activation = statistical_fit.bits
            activation_memory_cpu = statistical_fit.metrics["transition_cpu_seconds"]
        inertia_cpu += activation_memory_cpu

    if mixer_pressure is not None:
        clock = process_time()
        mixer_pressure, mix_clipped = _cap_and_reset(pending, mix_edits, threshold, threshold - 1 / 16)
        inertia_cpu += process_time() - clock
        if audit:
            clock = process_time()
            changed = changed_mixer if act_edits is None else changed_mixer | act_edits.any(axis=1)
            residual = pre
            if changed.any():
                _, d0, d1 = adjacent(after_counts[:, changed], new_activation[changed])
                updated = new_mix[changed]
                refit = fit_mixer(inputs, updated[:, :, 0], updated[:, :, 1], d0, d1, fitting[:, changed])
                residual = pre.copy()
                residual[changed] = _opposition(updated, refit)
            trace_audit = DenseAudit(old, pre, residual, mixer_pressure, changed, mix_edits, mix_eligible)
            audit_cpu = process_time() - clock

    metrics = {
        "mixer": _family(mixer_evidence, mixer_pressure, mix_eligible, mix_edits, mix_clipped, threshold),
        "activation": _family(activation_evidence, activation_pressure, act_eligible, act_edits, None, threshold),
        "optimizer_cpu_seconds": process_time() - started,
        "inertia_cpu_seconds": inertia_cpu,
        "selection_cpu_seconds": selection_cpu,
        "reconsideration_cpu_seconds": proposal.cpu_seconds if proposal is not None else 0.0,
        "conditional_cpu_seconds": conditional_cpu,
        "activation_memory_cpu_seconds": activation_memory_cpu,
        "conditional_receivers": conditional_count,
        "marginal_evaluations": proposal.marginals if proposal is not None else 0,
        "sequential_edits_max": proposal.sequential_max if proposal is not None else 0,
        "audit_cpu_seconds": audit_cpu,
    }
    if statistical_fit is not None:
        metrics["statistical"] = statistical_fit.metrics
    return DenseFit(
        new_mix, new_activation, mixer_pressure, activation_pressure, mixer_evidence, activation_evidence,
        mix_edits, act_edits, mix_eligible, act_eligible, metrics, trace_audit, activation_counts, statistical_fit,
    )
