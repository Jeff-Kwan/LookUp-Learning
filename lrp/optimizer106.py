"""Array-based executable proposals with separate pressure reconciliation."""

from __future__ import annotations

from dataclasses import dataclass
from time import process_time

import numpy as np

from .kernels106 import activation_evidence as fit_activation
from .kernels106 import adjacent, exact_matmul, mixer_evidence as fit_mixer
from .prefix107 import ranked_prefix_receiver

ALLOCATION_POLICIES = ("independent", "top-one", "greedy", "ranked-prefix")
PRESSURE_POLICIES = ("original", "residual", "invalidation", "decay")
DECAY_FACTOR = 2.0 ** (-1.0 / 108)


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


def _working_arrays(bits, evidence, pressure, threshold, policy):
    evidence, pressure = np.asarray(evidence), np.asarray(pressure)
    if bits.shape != evidence.shape or bits.shape != pressure.shape:
        raise ValueError("executable, evidence and pressure shapes must match")
    if evidence.dtype.kind not in "biuf" or pressure.dtype.kind not in "biuf":
        raise ValueError("evidence and pressure must be real numerical arrays")
    dtype = np.float64 if evidence.dtype.kind == "f" or pressure.dtype.kind == "f" else np.int64
    if evidence.dtype == pressure.dtype == np.float32:
        dtype = np.float32
    if threshold <= 0 or not np.isfinite(threshold):
        raise ValueError("threshold must be positive and finite")
    # The study's Q16 evidence and pressure fit comfortably in the signed
    # accumulator. Reject unsupported ranges before either negation or addition.
    if dtype == np.int64:
        limit = np.iinfo(np.int64).max // 2
        if (evidence < -limit).any() or (evidence > limit).any() or (pressure > limit).any():
            raise ValueError("integer evidence or pressure exceeds the signed accumulator range")
    evidence, pressure = evidence.astype(dtype, copy=False), pressure.astype(dtype, copy=False)
    if not np.isfinite(evidence).all() or not np.isfinite(pressure).all() or (pressure < 0).any() or (
        pressure >= threshold
    ).any():
        raise ValueError("evidence must be finite and pressure finite and below threshold")
    if policy == "decay" and dtype != np.float64:
        raise ValueError("unquantized pressure is required for predetermined decay")
    working_pressure = pressure * DECAY_FACTOR if policy == "decay" else pressure
    return evidence, working_pressure, (pressure.sum() - working_pressure.sum()).item()


def _opposition(bits, evidence):
    return np.where(bits, -evidence, evidence)


def _cap_and_reset(provisional, edits, threshold, ceiling):
    clipped = (provisional >= threshold) & ~edits
    return np.where(edits, 0, np.where(clipped, ceiling, provisional)), clipped


def fit_head(bits, evidence, pressure, *, threshold, pressure_policy="original"):
    """Apply ordinary inertia to all table entries with optional global decay."""
    if pressure_policy not in PRESSURE_POLICIES:
        raise ValueError("unsupported pressure policy")
    bits = np.asarray(bits, dtype=np.bool_)
    evidence, old, decay_removed = _working_arrays(bits, evidence, pressure, threshold, pressure_policy)
    provisional = np.maximum(0, old + _opposition(bits, evidence))
    accepted = provisional >= threshold
    new_pressure = np.where(accepted, 0, provisional)
    metrics = _family(evidence, new_pressure, accepted, accepted, None, threshold)
    metrics["decay_removed"] = decay_removed
    return EntryFit(bits ^ accepted, new_pressure, accepted, accepted, metrics)


def _top_one(opposition, pressure, eligible):
    """Rank by opposition, original pressure, then first flat mixer index."""
    width = opposition.shape[0]
    opposition, pressure, eligible = (
        item.reshape(width, -1) for item in (opposition, pressure, eligible)
    )
    highest = np.where(eligible, opposition, 0).max(axis=1, keepdims=True)
    opted = eligible & (opposition == highest)
    finest = np.where(opted, pressure, 0).max(axis=1, keepdims=True)
    best = np.argmax(opted & (pressure == finest), axis=1)
    selected = np.zeros_like(eligible)
    selected[np.arange(width), best] = eligible.any(axis=1)
    return selected


def _marginals(counts, activation, fitting, visits, rising):
    """Evaluate all surviving local gains from shared adjacent-count cases."""
    current = activation[counts]
    maximum = len(activation) - 1
    output_up = activation[np.minimum(counts + 1, maximum)]
    output_down = activation[np.maximum(counts - 1, 0)]
    signed = current.astype(np.int8)
    rising_evidence = fitting * (output_up.astype(np.int8) - signed)
    falling_evidence = fitting * (output_down.astype(np.int8) - signed)
    # Integer encoded weights are at most 16 per row. For such a dot product,
    # float64 represents every possible integral partial sum exactly.
    add_gain = visits @ rising_evidence
    remove_gain = visits @ falling_evidence
    return np.where(rising, add_gain, remove_gain)


def _greedy_receiver(inputs, counts, activation, fitting, bits, opposing, old, eligible, threshold):
    """Select exact Q16 local marginals with smallest index winning score ties."""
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
            # A shared mask matrix for this receiver only, never batch × bank ×
            # input. BLAS evaluates two exact integer contractions in float64.
            visit_mask = inputs[:, candidates // 2].T == (candidates % 2)[:, None]
            numeric_max = int(np.abs(fitting).max(initial=0)) * len(fitting)
            if fitting.dtype.kind == "f":
                dtype = fitting.dtype
            else:
                dtype = np.float64 if numeric_max <= 2**53 else np.int64
            visits = np.ascontiguousarray(visit_mask, dtype=dtype)
        gains = _marginals(current, activation, fitting, visits, ~bits) - edit_cost
        gains[~remaining] = -1
    return np.asarray(accepted, dtype=np.intp), current, reconsidered


def _adjusted_counts(inputs, counts, edits, mixer):
    """Apply the selected unary table entries to one count-column bank."""
    changed = edits * np.where(mixer, -1, 1)
    zero, one = changed[:, :, 0], changed[:, :, 1]
    offset = zero.sum(axis=1)
    shifts = exact_matmul(inputs, (one - zero).T) + offset
    return counts + shifts.astype(counts.dtype)


@dataclass(frozen=True)
class AllocationWork:
    marginal_evaluations: int = 0
    prefix_evaluations: int = 0
    sequential_edits_max: int = 0
    prefix_peak_working_bytes: int = 0
    cpu_seconds: float = 0.0


def _eligible_bank(inputs, counts, mixer, activation, fitting, opposition, old, eligible, threshold, allocation):
    """Choose mixer proposals without modifying the frozen trace or optimizer state."""
    if allocation == "independent":
        return eligible, None, AllocationWork()
    if allocation == "top-one":
        return _top_one(opposition, old, eligible).reshape(mixer.shape), None, AllocationWork()
    started = process_time()
    flat_eligible = eligible.reshape(len(mixer), -1)
    selected = np.zeros_like(flat_eligible)
    marginals = prefixes = sequential = working_bytes = 0
    after = counts.copy()
    for receiver in np.flatnonzero(flat_eligible.any(axis=1)):
        arguments = (
            inputs, counts[:, receiver], activation[receiver], fitting[:, receiver], mixer[receiver].ravel(),
            opposition[receiver].ravel(), old[receiver].ravel(), flat_eligible[receiver], threshold,
        )
        if allocation == "ranked-prefix":
            proposal = ranked_prefix_receiver(*arguments)
            indices, receiver_counts = proposal.indices, proposal.counts
            prefixes += proposal.evaluations
            working_bytes = max(working_bytes, proposal.peak_working_bytes)
        else:
            indices, receiver_counts, examined = _greedy_receiver(*arguments)
            marginals += examined
            sequential = max(sequential, len(indices))
        selected[receiver, indices] = True
        after[:, receiver] = receiver_counts
    work = AllocationWork(marginals, prefixes, sequential, working_bytes, process_time() - started)
    return selected.reshape(mixer.shape), after, work


def fit_dense(
    inputs, counts, mixer, activation, fitting, mixer_evidence, activation_evidence, mixer_pressure, activation_pressure,
    *, threshold, unit_scale=16, allocation="independent", conditional=False, pressure_policy="original", audit=False,
):
    """Fit one bank from frozen rows and wishes, then reconcile pressure once.

    The input, count and wish matrices are B×F, B×R and B×R. The mixer bank is
    R×F×2 in unary zero/one entry order and activation is R×(F+1). A frozen
    family uses None for both its pressure and its evidence. Supplied evidence
    and the threshold use Q16 encoded units or ordinary float64 evidence units.
    """
    started = process_time()
    if allocation not in ALLOCATION_POLICIES or pressure_policy not in PRESSURE_POLICIES:
        raise ValueError("unsupported allocation or pressure policy")
    if (mixer_pressure is None) != (mixer_evidence is None) or (
        (activation_pressure is None) != (activation_evidence is None)
    ):
        raise ValueError("each trainable family must have both evidence and pressure")
    inputs, counts, fitting = map(np.asarray, (inputs, counts, fitting))
    mixer, activation = np.asarray(mixer, dtype=np.bool_), np.asarray(activation, dtype=np.bool_)
    receivers, fan_in = activation.shape[0], inputs.shape[1]
    if mixer.shape != (receivers, fan_in, 2) or activation.shape != (receivers, fan_in + 1) or (
        counts.shape != (len(inputs), receivers) or fitting.shape != counts.shape
    ):
        raise ValueError("dense bank dimensions do not match")
    clock = process_time()
    inertia_cpu = selection_cpu = conditional_cpu = residual_cpu = 0.0
    work = AllocationWork()
    conditional_count = changed_receivers = 0
    invalidated_count = invalidated_pressure = invalidated_old_pressure = mixer_decay = activation_decay = 0
    residual_newly_eligible = 0
    mix_edits = act_edits = mix_eligible = act_eligible = mix_clipped = act_clipped = residual_audit = None
    after_counts = new_mix = new_activation = None
    if mixer_pressure is not None:
        mixer_evidence, mixer_old, mixer_decay = _working_arrays(
            mixer, mixer_evidence, mixer_pressure, threshold, pressure_policy,
        )
        pre = _opposition(mixer, mixer_evidence)
        provisional = np.maximum(0, mixer_old + pre)
        mix_eligible = provisional >= threshold
        selected_start = process_time()
        inertia_cpu += selected_start - clock
        mix_edits, after_counts, work = _eligible_bank(
            inputs, counts, mixer, activation, fitting, pre, mixer_old, mix_eligible, threshold, allocation,
        )
        selection_cpu = process_time() - selected_start
        new_mix = mixer ^ mix_edits
        changed_mixer = mix_edits.any(axis=(1, 2))
    else:
        new_mix = mixer
        changed_mixer = np.zeros(receivers, dtype=np.bool_)

    if activation_pressure is not None:
        if conditional and changed_mixer.any():
            clock = process_time()
            if after_counts is None:
                after_counts = _adjusted_counts(inputs, counts, mix_edits, mixer)
            activation_evidence = np.array(activation_evidence, copy=True)
            activation_evidence[changed_mixer] = fit_activation(
                after_counts[:, changed_mixer], fitting[:, changed_mixer], fan_in + 1,
            )
            conditional_cpu = process_time() - clock
            conditional_count = int(np.count_nonzero(changed_mixer))
        clock = process_time()
        activation_evidence, activation_old, activation_decay = _working_arrays(
            activation, activation_evidence, activation_pressure, threshold, pressure_policy,
        )
        activation_pending = np.maximum(0, activation_old + _opposition(activation, activation_evidence))
        act_eligible = act_edits = activation_pending >= threshold
        activation_pressure = np.where(act_edits, 0, activation_pending)
        new_activation = activation ^ act_edits
        inertia_cpu += process_time() - clock
    else:
        new_activation = activation

    if mixer_pressure is not None:
        clock = process_time()
        ceiling = threshold - (1 if np.issubdtype(mixer_evidence.dtype, np.integer) else unit_scale / 16)
        residual_mode = pressure_policy in ("residual", "invalidation")
        changed = changed_mixer if act_edits is None else changed_mixer | act_edits.any(axis=1)
        changed_receivers = int(np.count_nonzero(changed))
        residual = pre
        if (residual_mode or audit) and changed_receivers:
            if after_counts is None:
                after_counts = _adjusted_counts(inputs, counts, mix_edits, mixer)
            _, d0, d1 = adjacent(after_counts[:, changed], new_activation[changed])
            updated_mix = new_mix[changed]
            fitted = fit_mixer(inputs, updated_mix[:, :, 0], updated_mix[:, :, 1], d0, d1, fitting[:, changed])
            residual = pre.copy()
            residual[changed] = _opposition(updated_mix, fitted)
        if audit:
            reference, _ = _cap_and_reset(provisional, mix_edits, threshold, ceiling)
            residual_audit = DenseAudit(mixer_old, pre, residual, reference, changed, mix_edits, mix_eligible)
        if residual_mode:
            reconciled = np.maximum(0, mixer_old + residual) if residual is not pre else provisional
            residual_newly_eligible = int(np.count_nonzero((reconciled >= threshold) & ~mix_eligible & ~mix_edits))
        else:
            reconciled = provisional
        new_mixer_pressure, mix_clipped = _cap_and_reset(reconciled, mix_edits, threshold, ceiling)
        if pressure_policy == "invalidation" and changed_receivers:
            obsolete = changed[:, None, None] & ~mix_edits & (pre > 0) & (residual <= 0)
            invalidated_count = int(np.count_nonzero(obsolete))
            invalidated_pressure = new_mixer_pressure[obsolete].sum().item()
            invalidated_old_pressure = mixer_old[obsolete].sum().item()
            new_mixer_pressure[obsolete] = 0
        mixer_pressure = new_mixer_pressure
        elapsed = process_time() - clock
        if residual_mode or audit:
            residual_cpu += elapsed
        else:
            inertia_cpu += elapsed

    mixer_metrics = _family(mixer_evidence, mixer_pressure, mix_eligible, mix_edits, mix_clipped, threshold)
    activation_metrics = _family(
        activation_evidence, activation_pressure, act_eligible, act_edits, act_clipped, threshold,
    )
    mixer_metrics["decay_removed"] = mixer_decay
    activation_metrics["decay_removed"] = activation_decay
    metrics = {
        "mixer": mixer_metrics, "activation": activation_metrics,
        "optimizer_cpu_seconds": process_time() - started,
        "inertia_cpu_seconds": inertia_cpu,
        "selection_cpu_seconds": selection_cpu,
        "allocation_cpu_seconds": selection_cpu - work.cpu_seconds,
        "reconsideration_cpu_seconds": work.cpu_seconds if allocation == "greedy" else 0.0,
        "prefix_cpu_seconds": work.cpu_seconds if allocation == "ranked-prefix" else 0.0,
        "conditional_cpu_seconds": conditional_cpu,
        "residual_cpu_seconds": residual_cpu,
        "marginal_evaluations": work.marginal_evaluations,
        "prefix_evaluations": work.prefix_evaluations,
        "sequential_edits_max": work.sequential_edits_max,
        "prefix_peak_working_bytes": work.prefix_peak_working_bytes,
        "conditional_receivers": conditional_count,
        "residual_receivers": changed_receivers if pressure_policy in ("residual", "invalidation") or audit else 0,
        "invalidated_entries": invalidated_count,
        "invalidated_pressure": invalidated_pressure,
        "invalidated_old_pressure": invalidated_old_pressure,
        "newly_eligible_after_residual": residual_newly_eligible,
    }
    return DenseFit(
        new_mix, new_activation, mixer_pressure, activation_pressure, mixer_evidence, activation_evidence,
        mix_edits, act_edits, mix_eligible, act_eligible, metrics, residual_audit,
    )
