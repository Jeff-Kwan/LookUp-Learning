"""Read-only diagnostics for actual graded dense proposals."""

from bisect import bisect_left
from itertools import combinations
from statistics import fmean, pvariance

from .aggregation import count_planes, decode_counts
from .bitvectors import batch_mask
from .dense import DenseReceiver, dense_sensitivities, dense_trace
from .graded_credit import AGREEMENT_SCALE, weight_at, weight_difference
from .objectives import classification_scores, predict_classes
from .objectives105 import common_scores
from .program import forward

_OBJECTIVE_KEY = {"multiclass": "max_hinge", "cross_entropy": "scaled_cross_entropy", "all_rival": "all_rival_hinge"}


def score_update(model, update, inputs, labels, *, objective):
    """Score the installed program and the exact frozen pre-update program on the same rows."""
    size = len(labels)
    old_trace = update.trace
    new_trace = forward(update.state.program, inputs, size)
    old_scores = classification_scores(model, old_trace, size)
    new_scores = classification_scores(model, new_trace, size)
    old = common_scores(old_scores, labels)
    new = common_scores(new_scores, labels)
    key = _OBJECTIVE_KEY[objective]
    stages = {}
    start = update.state.program.n_inputs
    for label, width in zip(model.layer_names, model.layer_widths, strict=True):
        stages[label] = sum((old_trace[s] ^ new_trace[s]).bit_count()
                            for s in range(start, start + width)) / (width * size)
        start += width
    stages["output"] = sum(
        (old_trace[s] ^ new_trace[s]).bit_count() for s in model.program.outputs
    ) / (len(model.program.outputs) * size)
    return {
        "examples": size, "before_loss": old[key], "after_loss": new[key], "delta": new[key] - old[key],
        "common_metric_deltas": {key: value - old[key] for key, value in new.items()},
        "changed_predictions": sum(a != b for a, b in zip(
            predict_classes(old_scores), predict_classes(new_scores), strict=True,
        )),
        "changed_signal_fractions": stages,
    }


def _one_bit_masks(cell, index, trace, frozen, full, wished):
    state = (cell.mixer >> index) & 1
    rows = trace[cell.sources[index // 2]]
    if index % 2 == 0:
        rows ^= full
    complement = full ^ rows if cell.centered_offset is not None else 0
    up_rows, down_rows = (complement, rows) if state else (rows, complement)
    up, down = (negative | positive for negative, positive in frozen.adjacent)
    changed = ((up_rows & up) | (down_rows & down)) & wished
    return changed, up_rows, down_rows


def count_correction_targets(table, fan_in, counts, values):
    """Nearest valid address of each desired output, breaking equal distances downward."""
    pools = tuple(tuple(i for i in range(fan_in + 1) if (table >> i) & 1 == wish) for wish in (0, 1))
    targets, ambiguous, unreachable = [], 0, 0
    for score, weight in zip(counts, values, strict=True):
        if not weight:
            targets.append(None)
            continue
        pool = pools[weight > 0]
        if not pool:
            unreachable += 1
            targets.append(None)
            continue
        slot = bisect_left(pool, score)
        left = pool[slot - 1] if slot else None
        right = pool[slot] if slot < len(pool) else None
        if left is None:
            targets.append(right)
        elif right is None:
            targets.append(left)
        else:
            ambiguous += score - left == right - score
            targets.append(left if score - left <= right - score else right)
    return tuple(targets), ambiguous, unreachable


def offset_displacement(old, new, old_counts, new_counts):
    """Decompose each bipolar count shift into its constant and input-dependent parts."""
    if old.centered_offset is None:
        offset = new.mixer.bit_count() - old.mixer.bit_count()
        multiplier = 2
    else:
        offset = new.centered_offset - old.centered_offset
        multiplier = 1
    total = tuple(multiplier * (b - a) for a, b in zip(old_counts, new_counts, strict=True))
    input_change = tuple(value - offset for value in total)
    size = len(total)
    power_offset = offset * offset
    power_input = fmean(value * value for value in input_change)
    power = fmean(value * value for value in total)
    absolute_input = sum(map(abs, input_change))
    return {
        "bipolar_offset": offset, "mean_input_dependent_shift": fmean(input_change),
        "sum_absolute_input_dependent_shift": absolute_input, "sum_absolute_offset_shift": abs(offset) * size,
        "offset_share_of_component_absolute_shift": abs(offset) * size / (abs(offset) * size + absolute_input)
            if abs(offset) * size + absolute_input else None,
        "mean_squared_offset": power_offset, "mean_squared_input_dependent_shift": power_input,
        "mean_squared_total_shift": power,
        "mean_squared_cross_term": power - power_offset - power_input,
        "frozen_count_variance": pvariance(old_counts), "proposed_count_variance": pvariance(new_counts),
    }


def _receiver_probe(signal, cell, updated, evidence, pressures, trace, wishes, weight, size, threshold):
    full = batch_mask(size)
    frozen = dense_trace(cell, trace, full)
    proposed = dense_trace(updated, trace, full)
    old_counts = decode_counts(frozen.planes, size)
    new_counts = decode_counts(proposed.planes, size)
    zero, one = wishes
    wished = zero | one
    old_right = (frozen.output & one) | ((full ^ frozen.output) & zero)
    changes = cell.mixer ^ updated.mixer
    positive_masks, selected, eligible, effect = [], [], [], {}
    total_independent = 0
    ranks = []
    for index in range(cell.mixer_bits):
        bit = (cell.mixer >> index) & 1
        vote = (1 - 2 * bit) * evidence[index]
        changed, up_rows, down_rows = _one_bit_masks(cell, index, trace, frozen, full, wished)
        help_rows, harm_rows = changed & ~old_right, changed & old_right
        if help_rows:
            positive_masks.append(help_rows)
        if vote > 0 and pressures[index] + vote >= threshold:
            ranks.append((vote, pressures[index], -index))
        if changes >> index & 1:
            total_independent += vote
            selected.append(index)
        effect[index] = help_rows, harm_rows, up_rows, down_rows
    for vote, _, negative_index in sorted(ranks, reverse=True)[:6]:
        eligible.append(-negative_index)
    old_table_on_new_counts = sum(rows for count, rows in proposed.occupied if cell.activation >> count & 1)
    joint_gain = weight_difference(frozen.output, old_table_on_new_counts, weight, full)
    pair_rows = []
    for left, right in combinations(eligible[:4], 2):
        first = dense_trace(cell.with_table(cell.table ^ (1 << left)), trace, full).output
        both = dense_trace(cell.with_table(cell.table ^ (1 << left) ^ (1 << right)), trace, full).output
        hl, nl, _, _ = effect[left]
        hr, nr, _, _ = effect[right]
        pair_rows.append({
            "edits": (left, right), "help": (hl.bit_count(), hr.bit_count()),
            "harm": (nl.bit_count(), nr.bit_count()), "help_overlap": (hl & hr).bit_count(),
            "harm_overlap": (nl & nr).bit_count(),
            "second_gain_after_first": weight_difference(first, both, weight, full) / AGREEMENT_SCALE,
        })
    values = tuple(weight_at(weight, row) for row in range(size))
    targets, ties, unreachable = count_correction_targets(cell.activation, cell.activation_bits - 1, old_counts, values)
    with_target = [(a, b, t, abs(v)) for a, b, t, v in zip(old_counts, new_counts, targets, values, strict=True)
                   if t is not None]
    before_error = sum(v * (a - t) ** 2 for a, _, t, v in with_target)
    after_error = sum(v * (b - t) ** 2 for _, b, t, v in with_target)
    count_edits = []
    for index in eligible:
        _, _, up_rows, down_rows = effect[index]
        affected = up_rows | down_rows
        count_edits.append((index, sum(
            abs(value) * (2 * (1 if up_rows >> row & 1 else -1) * (score - target) + 1)
            for row, (score, target, value) in enumerate(zip(old_counts, targets, values, strict=True))
            if target is not None and affected >> row & 1
        ) / AGREEMENT_SCALE))
    alternative_counts = decode_counts(count_planes(positive_masks), size)
    activated = [source for source, old_code, new_code in zip(cell.sources, cell.mixer_codes, updated.mixer_codes, strict=True)
                 if old_code in (0, 3) and new_code in (1, 2)]
    active_new = set(activated)
    activated_sensitive = sum(
        bool(negative or positive) for source, negative, positive in dense_sensitivities(updated, trace, proposed, full)
        if source in active_new
    ) if active_new else 0
    return {
        "signal": signal, "mixer_flips": len(selected), "eligible_mixer_bits": len(ranks),
        "sum_isolated_gain": total_independent / AGREEMENT_SCALE, "joint_gain": joint_gain / AGREEMENT_SCALE,
        "redundant_or_destructive_gain": (total_independent - joint_gain) / AGREEMENT_SCALE,
        "joint_disagreement_increased": joint_gain < 0,
        "count_rows_crossing_original_activation": (frozen.output ^ old_table_on_new_counts).bit_count(),
        "potential_benefit_per_wished_row": sum(alternative_counts) / wished.bit_count() if wished else 0,
        "largest_beneficial_alternatives": max(alternative_counts),
        "eligible_pair_intersections": pair_rows,
        "offset": offset_displacement(cell, updated, old_counts, new_counts),
        "new_dependencies": len(activated), "new_dependencies_sensitive_on_batch": activated_sensitive,
        "count_correction": {
            "ambiguous_rows": ties, "unreachable_rows": unreachable,
            "before_weighted_squared_error": before_error / AGREEMENT_SCALE,
            "after_weighted_squared_error": after_error / AGREEMENT_SCALE,
            "overshot_rows": sum((a < t < b) or (b < t < a) or (a == t and b != t) for a, b, t, _ in with_target),
            "top_eligible_count_cost_deltas": sorted(count_edits, key=lambda pair: (pair[1], pair[0])),
        },
    }


def mixer_probe(before, update, size, *, threshold=32, max_receivers=4):
    """Inspect actual edits and the highest independently eligible alternatives."""
    if update.fitting_weights is None:
        return []
    threshold *= AGREEMENT_SCALE
    program = before.program
    candidates = []
    for row, signal in enumerate(program.trainable_signals):
        offset = signal - program.n_inputs
        cell = program.cells[offset]
        if isinstance(cell, DenseReceiver) and cell.train_mixer:
            installed = update.state.program.cells[offset]
            flips = (cell.mixer ^ installed.mixer).bit_count()
            candidates.append((flips, row, signal, cell, installed))
    candidates.sort(key=lambda item: (-item[0], item[1]))
    return [
        _receiver_probe(
            signal, cell, installed, update.evidence[row], before.pressures[row], update.trace,
            update.preferences[signal], update.fitting_weights[signal], size, threshold,
        ) for _, row, signal, cell, installed in candidates[:max_receivers]
    ]
