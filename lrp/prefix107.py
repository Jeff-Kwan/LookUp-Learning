"""Deterministic ranked-prefix adaptation on one frozen dense receiver."""

from dataclasses import dataclass

import numpy as np


_WORKING_BYTES = 2 * 1024**2


@dataclass(frozen=True)
class PrefixProposal:
    indices: np.ndarray
    counts: np.ndarray
    evaluations: int
    peak_working_bytes: int
    gain: float | int
    edit_cost: float | int
    objective_improvement: float | int


def ranked_prefix_receiver(inputs, counts, activation, fitting, bits, opposing, old, eligible, threshold,
                           *, max_working_bytes=_WORKING_BYTES):
    """Choose strictly improving prefixes of independently eligible edits.

    Inputs are example by source; bits, evidence, pressure and eligibility
    follow flat U(0), U(1) entry order. Counts and fitting are aligned with
    the frozen input rows. Upstream inputs, bits, and pressures are read-only.
    The budget bounds the chunk buffers except for the required one-prefix
    minimum. The reported bound includes the ranking and count scratch arrays.
    """
    if max_working_bytes <= 0:
        raise ValueError("prefix workspace must be positive")
    candidates = np.flatnonzero(eligible)
    if not len(candidates):
        return PrefixProposal(candidates, counts, 1, 0, 0, 0, 0)

    evidence_dtype = np.dtype(np.result_type(fitting.dtype, opposing.dtype, old.dtype))
    if evidence_dtype.kind in "iu":
        evidence_dtype = np.dtype(np.int64)
        # Avoid wrapping an edit-cost prefix or a weighted batch reduction.
        if len(candidates) * int(threshold) > 2**63 - 1 or (
            max(abs(int(fitting.min(initial=0))), abs(int(fitting.max(initial=0)))) * len(fitting) > 2**63 - 1
        ):
            raise ValueError("prefix objective is outside the signed accumulator range")
    costs = evidence_dtype.type(threshold) - old[candidates].astype(evidence_dtype, copy=False)
    scores = opposing[candidates].astype(evidence_dtype, copy=False) - costs
    # flatnonzero emits the smallest index first, as does greedy argmax.
    order = np.argsort(-scores, kind="stable")
    ranked = candidates[order]
    cumulative_cost = np.cumsum(costs[order], dtype=evidence_dtype)
    del order, costs, scores
    weights = fitting.astype(evidence_dtype, copy=False)

    fan_in = inputs.shape[1]
    count_dtype = np.dtype(np.int32 if fan_in <= 2**31 - 1 else np.int64)
    table = activation.astype(np.int8, copy=False)
    carry = counts.astype(count_dtype, copy=True)
    base_output = table[counts]
    best_counts = counts
    best_size = 0
    best_gain = best_cost = best_improvement = evidence_dtype.type(0)

    # One receiver at a time. The per-row bound covers gathered inputs,
    # visit masks, signed count work, output changes, and weighted changes.
    count_width = count_dtype.itemsize
    evidence_width = evidence_dtype.itemsize
    index_width = ranked.dtype.itemsize
    bytes_per_prefix = max(1, len(counts) * (4 + count_width + evidence_width)
                           + 3 * index_width + 4 * evidence_width + count_width)
    chunk_size = min(len(ranked), max(1, max_working_bytes // bytes_per_prefix))
    for start in range(0, len(ranked), chunk_size):
        stop = min(start + chunk_size, len(ranked))
        entries = ranked[start:stop]
        visits = inputs[:, entries // 2].T == (entries % 2)[:, None]
        proposed_counts = visits.astype(count_dtype)
        del visits
        proposed_counts *= (1 - 2 * bits[entries].astype(count_dtype))[:, None]
        np.cumsum(proposed_counts, axis=0, dtype=count_dtype, out=proposed_counts)
        proposed_counts += carry
        carry = proposed_counts[-1].copy()
        output_change = table[proposed_counts]
        output_change -= base_output
        # Work with signed output change rather than subtracting two sums
        # of disagreement. The comparison to the empty prefix is still exact
        # mathematically, without an extra cancellation of matched outcomes.
        gains = (output_change * weights).sum(axis=1, dtype=evidence_dtype)
        improvement = gains - cumulative_cost[start:stop]
        winner = int(np.argmax(improvement))
        if improvement[winner] > best_improvement:
            best_size = start + winner + 1
            best_counts = proposed_counts[winner].copy()
            best_gain = gains[winner]
            best_cost = cumulative_cost[best_size - 1]
            best_improvement = improvement[winner]
        del proposed_counts, output_change, gains, improvement

    ranking_bound = len(ranked) * (4 * index_width + 5 * evidence_width)
    row_bound = len(counts) * (3 * count_width + 1 + evidence_width)
    peak_working_bytes = ranking_bound + row_bound + len(table) + chunk_size * bytes_per_prefix
    return PrefixProposal(ranked[:best_size], best_counts, len(ranked) + 1, peak_working_bytes,
                          best_gain.item(), best_cost.item(), best_improvement.item())
