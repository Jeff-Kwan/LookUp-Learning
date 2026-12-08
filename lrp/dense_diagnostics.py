"""Frozen geometry, credit, and executable edit measurements for dense receivers."""

from collections import Counter, defaultdict
from dataclasses import replace
from math import log2
from random import Random
from statistics import fmean, pvariance
from time import process_time

from .aggregation import count_planes, decode_counts
from .bitvectors import batch_mask
from .credit import _local_sensitivities, consensus_credit
from .dense import DenseReceiver, dense_sensitivities, dense_trace
from .graded_credit import (
    AGREEMENT_SCALE, GRADED_MODES, GradedCreditMetrics, _weighted_popcount, graded_credit, mass_at,
    unit_weight, weight_at, weight_difference,
)
from .interventions import _graph_context, _loss_deltas, _score_signs, _summarize, example_losses
from .objectives import classification_credit, classification_scores, predict_classes
from .optimization import _advance
from .program import forward


def _activation_output(table, occupied):
    return sum(mask for count, mask in occupied if (table >> count) & 1)


def _nearest_shapes(table, occupied, size):
    """Exact minimum empirical disagreements against a few descriptive families."""
    ones = sum(mask.bit_count() for count, mask in occupied if (table >> count) & 1)
    constant = min(ones, size - ones)
    prefix = highest = lowest = increasing = decreasing = 0
    parity = 0
    for count, mask in occupied:
        bit = (table >> count) & 1
        rows = mask.bit_count()
        parity += rows * (bit != (count & 1))
        prefix += (2 * bit - 1) * rows
        increasing = max(increasing, prefix - lowest)
        decreasing = max(decreasing, highest - prefix)
        highest = max(highest, prefix)
        lowest = min(lowest, prefix)
    return {
        "constant": constant,
        "threshold": min(size - ones + lowest, ones - highest),
        "parity": min(parity, size - parity),
        "interval_or_complement": min(ones - increasing, size - ones - decreasing),
    }


def _entropy(fraction):
    return 0.0 if fraction in (0.0, 1.0) else (
        -fraction * log2(fraction) - (1 - fraction) * log2(1 - fraction)
    )


def _representation(values, size, full):
    width = len(values)
    pairs = width * (width - 1) // 2
    counts = Counter(values)
    per_row = decode_counts(count_planes(values), size)
    disagreements = sum(ones * (width - ones) for ones in per_row)
    return {
        "width": width,
        "distinct_examples": len({tuple((value >> row) & 1 for value in values) for row in range(size)}),
        "constant_features": counts[0] + counts[full],
        "duplicate_feature_pairs": sum(n * (n - 1) // 2 for n in counts.values()),
        "complementary_feature_pairs": sum(n * counts[value ^ full] for value, n in counts.items()) // 2,
        "mean_pair_agreement": 1 - disagreements / (pairs * size) if pairs else None,
        "mean_entropy_bits": fmean(_entropy(value.bit_count() / size) for value in values),
    }



def _functional_context(model, trace, frozen, full):
    """Measure a union of feasible local paths and actual row-aligned path sensitivity."""
    cells, start = model.program.cells, model.program.n_inputs
    outputs = set(model.program.outputs)
    output_paths = [0] * len(trace)
    local_consumers = [0] * len(trace)
    output_path_consumers = [0] * len(trace)
    active_depth = [0] * len(trace)
    sensitivities = {}
    cache = {}
    for signal, cell in enumerate(cells, start):
        if signal in frozen:
            edges = tuple(dense_sensitivities(cell, trace, frozen[signal], full))
            sensitivities[signal] = edges
        else:
            edges = tuple(_local_sensitivities(cell, trace, trace[signal], full, cache))
            sensitivities[signal] = edges
        for source, negative, positive in edges:
            if negative or positive:
                local_consumers[source] += 1
                active_depth[signal] = max(active_depth[signal], 1 + active_depth[source])
    for signal in range(len(trace) - 1, start - 1, -1):
        if signal in outputs:
            output_paths[signal] = full
        if not output_paths[signal]:
            continue
        for source, negative, positive in sensitivities[signal]:
            reachable = output_paths[signal] & (negative | positive)
            if reachable:
                output_paths[source] |= reachable
                output_path_consumers[source] += 1
    return sensitivities, local_consumers, output_path_consumers, active_depth


def _receiver_geometry(cell, frozen, edges, stages, size, original):
    fan_in = len(cell.sources)
    occupied = frozen.occupied
    counts = [count for count, _ in occupied]
    codes = cell.mixer_codes
    kinds = Counter(codes)
    kind_names = ("constant_zero", "negation", "identity", "constant_one")
    count_limit = cell.activation_bits - 1
    transitions = (cell.activation ^ (cell.activation >> 1)) & ((1 << count_limit) - 1)
    possible = set(counts)
    reachable_transitions = sum((transitions >> k) & 1 for k in range(min(counts), max(counts)))
    both_visited_variation = sum((transitions >> k) & 1 for k in counts if k + 1 in possible)
    source_banks = Counter(stages[source] for source in cell.sources)
    dependent_banks = Counter(stages[source] for source, code in zip(cell.sources, codes, strict=True) if code in (1, 2))
    effective = Counter(stages[source] for source, negative, positive in edges if negative or positive)
    adjacent_changes = sum(
        mask.bit_count() * (((transitions >> count) & 1) + (bool(count) and ((transitions >> (count - 1)) & 1)))
        for count, mask in occupied
    )
    adjacent_possible = sum(mask.bit_count() * (int(count < count_limit) + int(count > 0)) for count, mask in occupied)
    ones = frozen.output.bit_count()
    shape_errors = _nearest_shapes(cell.activation, occupied, size)
    changed = Counter()
    if original is not None:
        for old, new in zip(original.mixer_codes, codes, strict=True):
            changed[kind_names[old] + "_to_" + kind_names[new]] += 1
    return {
        "fan_in": fan_in, "valid_count_addresses": cell.activation_bits,
        "arithmetically_unreachable_addresses": count_limit - kinds[1] - kinds[2],
        **({"centered_offset": cell.centered_offset} if cell.centered_offset is not None else {}),
        "count_histogram": [[k, h.bit_count()] for k, h in occupied],
        "visited_count_addresses": len(counts), "count_min": min(counts), "count_max": max(counts),
        "full_activation_transitions": transitions.bit_count(),
        "normalized_full_activation_variation": transitions.bit_count() / count_limit,
        "visited_interval_transitions": reachable_transitions,
        "occupied_adjacent_transitions": both_visited_variation,
        "adjacent_sensitivity_fraction": adjacent_changes / adjacent_possible if adjacent_possible else 0.0,
        "activation_output_ones": ones, "activation_output_entropy_bits": _entropy(ones / size),
        "shape_disagreements": shape_errors,
        "closest_empirical_shape": min(shape_errors, key=shape_errors.__getitem__),
        "mixer_states": {kind: kinds[i] for i, kind in enumerate(kind_names)},
        "mixer_state_transitions": dict(changed),
        **({
            "mixer_bit_distance_from_initial": (original.mixer ^ cell.mixer).bit_count(),
            "activation_bit_distance_from_initial": (original.activation ^ cell.activation).bit_count(),
        } if original is not None else {}),
        "dependencies_activated": sum(changed[old + "_to_" + new] for old in (kind_names[0], kind_names[3])
                                      for new in kind_names[1:3]),
        "dependencies_removed": sum(changed[old + "_to_" + new] for old in kind_names[1:3]
                                    for new in (kind_names[0], kind_names[3])),
        "potential_connections_by_source": dict(source_banks),
        "nonconstant_connections_by_source": dict(dependent_banks),
        "locally_sensitive_connections_by_source": dict(effective),
        "nonconstant_connection_fraction": sum(dependent_banks.values()) / fan_in,
        "locally_sensitive_connection_fraction": sum(effective.values()) / fan_in,
    }


def _credit(model, trace, labels, cache, mode, *, path_metrics=False):
    started = process_time()
    targets, masks = classification_credit(model, trace, labels, len(labels))
    if mode in GRADED_MODES:
        metrics = GradedCreditMetrics(capture_paths=True) if path_metrics else None
        result = graded_credit(model.program, trace, targets, len(labels), masks,
                               aggregation_cache=cache, mode=mode, metrics=metrics)
        return result.preferences, result.weights, result.unit_scale, metrics, process_time() - started
    return (consensus_credit(model.program, trace, targets, len(labels), masks, merge=mode, aggregation_cache=cache),
            None, 1, None, process_time() - started)


def _exact_masks(deltas):
    zero = sum(1 << row for row, value in enumerate(deltas) if value < 0)
    one = sum(1 << row for row, value in enumerate(deltas) if value > 0)
    return zero, one


def _path_statistics(paths, exact, wishes, observed, size):
    totals = Counter()
    for row in range(size):
        if not (observed >> row) & 1:
            continue
        mask = 1 << row
        credit = weight_at(paths, row)
        mass = mass_at(paths, row)
        if not mass:
            continue
        sign_zero, sign_one = (bool(wish & mask) for wish in wishes)
        correct = ((sign_zero and exact[0] & mask) or (sign_one and exact[1] & mask))
        direction = "correct" if correct else "nonzero_other" if sign_one or sign_zero else "abstain"
        totals["path_mass_total"] += mass
        totals["signed_absolute_total"] += abs(credit)
        totals["paths_with_mass"] += 1
        totals["net_cancellation_rows"] += credit == 0
        totals["peak_path_mass"] = max(totals["peak_path_mass"], mass)
        totals["peak_abs_credit"] = max(totals["peak_abs_credit"], abs(credit))
        totals["agreement_sum_" + direction] += abs(credit) / mass
        totals["agreement_rows_" + direction] += 1
    return dict(totals)


def _receiver_interventions(model, inputs, labels, signal, full):
    forced_zero = forward(model.program, inputs, len(labels), overrides={signal: 0})
    forced_one = forward(model.program, inputs, len(labels), overrides={signal: full})
    baseline = _loss_deltas(model, (forced_zero, forced_one), labels, "multiclass", None, full)
    changed_votes = tuple(forced_zero[index] ^ forced_one[index] for index in model.program.outputs)
    return baseline, changed_votes


def _take_per_stage(signals, stages, count, rng):
    grouped = defaultdict(list)
    for signal in sorted(signals):
        grouped[stages[signal]].append(signal)
    return [signal for group in grouped.values() for signal in rng.sample(group, min(count, len(group)))]


def _probe_signs(sample, sample_type, modes, signal_index, exact, negative, positive, eligible, changed,
                 changed_votes, size, totals, **labels):
    """Compose a local contribution derivative with a true downstream intervention."""
    exact_parameter = tuple(
        value if (positive >> row) & 1 else -value if (negative >> row) & 1 else 0
        for row, value in enumerate(exact)
    )
    exact_zero, exact_one = _exact_masks(exact_parameter)
    record = {
        "kind": sample_type, **labels, "observed_rows": eligible.bit_count(),
        "exact_loss_zero_minus_one": sum(exact_parameter),
        "changed_receiver_rows": changed.bit_count(),
        "changed_head_vote_positions": sum((value & changed).bit_count() for value in changed_votes),
        "modes": {},
    }
    for mode, (preferences, weights, scale, metrics, _) in modes.items():
        zero, one = preferences[signal_index]
        zero, one = (zero & positive) | (one & negative), (one & positive) | (zero & negative)
        scores = _score_signs((zero, one), exact_zero, exact_one, eligible)
        totals[(mode, sample_type)].update(scores)
        weight = unit_weight(*preferences[signal_index]) if weights is None else weights[signal_index]
        evidence = weight_difference(negative, positive, weight, batch_mask(size)) / scale
        evidence_sign = (evidence > 0) - (evidence < 0)
        exact_evidence = sum(exact_parameter)
        exact_sign = (exact_evidence > 0) - (exact_evidence < 0)
        report = _summarize(scores)
        report.update({
            "local_evidence": evidence, "entry_direction_matches": evidence_sign == exact_sign,
            "mean_abs_evidence_correct": (
                fmean(abs(weight_at(weight, row)) / scale for row in range(size)
                      if ((zero & exact_zero) | (one & exact_one)) >> row & 1)
                if scores["agree"] else None
            ),
        })
        if metrics is not None:
            report.update(_path_statistics(metrics.path_counts[signal_index], (exact_zero, exact_one),
                                           (zero, one), eligible, size))
        record["modes"][mode] = report
    sample.append(record)


def _credit_probes(model, inputs, labels, trace, frozen, cache, stages, modes, samples_per_layer, seed):
    full = batch_mask(len(labels))
    start = model.program.n_inputs
    outputs = set(model.program.outputs)
    rng = Random(seed)
    sampled_receivers = _take_per_stage(frozen, stages, samples_per_layer, rng)
    # Include transforms such as residual XOR outputs when they supply later receivers.
    upstream = {source for signal in sampled_receivers for source in model.program.cells[signal - start].sources
                if source >= start and source not in outputs}
    upstream = _take_per_stage(upstream, stages, samples_per_layer, rng)
    probes = {mode: _credit(model, trace, labels, cache, mode, path_metrics=True) for mode in modes}
    samples, totals = [], defaultdict(Counter)
    for signal in sorted(set(sampled_receivers) | set(upstream)):
        exact, votes = _receiver_interventions(model, inputs, labels, signal, full)
        _probe_signs(samples, "upstream_or_receiver_signal", probes, signal, exact, 0, full, full, full,
                     votes, len(labels), totals, signal=signal, layer=stages[signal])
        if signal not in sampled_receivers:
            continue
        cell = model.program.cells[signal - start]
        frozen_receiver = frozen[signal]
        adjacent_zero, adjacent_one = frozen_receiver.adjacent
        codes = cell.mixer_codes
        active = [j for j, code in enumerate(codes) if code in (1, 2)]
        inactive = [j for j, code in enumerate(codes) if code in (0, 3)]
        for candidates in (active, inactive):
            if not candidates:
                continue
            j = rng.choice(candidates)
            source = cell.sources[j]
            x = trace[source]
            code = codes[j]
            current = ((full ^ x) if code & 1 else 0) | (x if code & 2 else 0)
            negative, positive = ((a & ~current) | (b & current) for a, b in zip(adjacent_zero, adjacent_one, strict=True))
            context = {"signal": signal, "layer": stages[signal], "source": source, "mixer_code": code}
            _probe_signs(samples, "contribution_value", probes, signal, exact, negative, positive, full,
                         negative | positive, votes, len(labels), totals, **context)
            for entry, mask in enumerate((full ^ x, x)):
                neg_part, pos_part = negative & mask, positive & mask
                _probe_signs(samples, "mixer_entry", probes, signal, exact, neg_part, pos_part, mask,
                             neg_part | pos_part, votes, len(labels), totals, entry=entry, **context)
        count, mask = rng.choice(frozen_receiver.occupied)
        _probe_signs(samples, "activation_entry", probes, signal, exact, 0, mask, mask, mask,
                     votes, len(labels), totals, signal=signal, layer=stages[signal], address=count)
    return {
        "probes": samples,
        "totals": {mode: {kind: _summarize(counts) for (key, kind), counts in totals.items() if key == mode}
                   for mode in modes},
        "timing": {mode: {"backward_with_instrumentation_cpu_seconds": probe[-1],
                          **({"signed_direction_peak": probe[3].peak_abs_credit,
                              "path_mass_peak": probe[3].peak_path_mass} if probe[3] is not None else {})}
                   for mode, probe in probes.items()},
    }


def dense_snapshot(model, inputs, labels, *, initial=None, credit_merge=None, samples_per_layer=2, seed=1002):
    """Read-only specialization and optional exact probes on a fixed training batch."""
    size = len(labels)
    if not size or samples_per_layer < 1:
        raise ValueError("snapshot needs a nonempty batch and positive sample count")
    program = model.program
    initial_program = initial.program if initial is not None else None
    if initial_program is not None and len(initial_program.cells) != len(program.cells):
        raise ValueError("the initial executable must use the same receiver architecture")
    full = batch_mask(size)
    cache = {}
    trace = forward(program, inputs, size, aggregation_cache=cache)
    _, potential_depth, stages = _graph_context(model)
    frozen = {signal: dense_trace(cell, trace, full) for signal, cell in enumerate(program.cells, program.n_inputs)
              if isinstance(cell, DenseReceiver)}
    edges, consumers, path_consumers, depth = _functional_context(model, trace, frozen, full)
    grouped = defaultdict(list)
    for signal in range(program.n_inputs, len(trace)):
        grouped[stages[signal]].append(signal)
    layers = {}
    for name, signals in grouped.items():
        receivers = {}
        for signal in signals:
            if signal not in frozen:
                continue
            offset = signal - program.n_inputs
            cell = program.cells[offset]
            old = initial_program.cells[offset] if initial_program is not None else None
            if old is not None and (not isinstance(old, DenseReceiver) or old.sources != cell.sources):
                raise ValueError("the initial executable must use the same dense source graph")
            receivers[signal] = _receiver_geometry(cell, frozen[signal], edges[signal], stages, size, old)
        layers[name] = {
            "receivers": receivers, "representation": _representation([trace[signal] for signal in signals], size, full),
            "potential_depth_histogram": dict(Counter(potential_depth[signal] for signal in signals)),
            "locally_sensitive_union_depth_histogram": dict(Counter(depth[signal] for signal in signals)),
            "local_sensitive_consumer_histogram": dict(Counter(consumers[signal] for signal in signals)),
            "row_aligned_sensitive_consumer_histogram": dict(Counter(path_consumers[signal] for signal in signals)),
        }
    result = {"examples": size, "layers": layers}
    if credit_merge and frozen:
        modes = (credit_merge,) if isinstance(credit_merge, str) else tuple(credit_merge)
        result["credit"] = _credit_probes(
            model, inputs, labels, trace, frozen, cache, stages, modes, samples_per_layer, seed,
        )
    return result


def _count_displacement(old, new, trace, full, size, frozen_counts):
    rise_masks, fall_masks = [], []
    component_variance = 0.0
    changed_vectors = 0
    for source, old_code, new_code in zip(old.sources, old.mixer_codes, new.mixer_codes, strict=True):
        changed = old_code ^ new_code
        if not changed:
            continue
        one = trace[source]
        zero = full ^ one
        if old.centered_offset is None:
            stride = 1
            rise = (zero if changed & new_code & 1 else 0) | (one if changed & new_code & 2 else 0)
            fall = (zero if changed & old_code & 1 else 0) | (one if changed & old_code & 2 else 0)
        else:
            change = (new_code >> 1) - (new_code & 1) - (old_code >> 1) + (old_code & 1)
            if not change:
                continue
            stride = abs(change)
            rise, fall = (one, zero) if change > 0 else (zero, one)
        increases, decreases = rise.bit_count(), fall.bit_count()
        component_variance += stride * stride * ((increases + decreases) / size - ((increases - decreases) / size) ** 2)
        if rise or fall:
            changed_vectors += 1
            rise_masks.extend((rise,) * stride)
            fall_masks.extend((fall,) * stride)
    rises = decode_counts(count_planes(rise_masks), size)
    falls = decode_counts(count_planes(fall_masks), size)
    affected = tuple(a + b for a, b in zip(rises, falls, strict=True))
    net = tuple(a - b for a, b in zip(rises, falls, strict=True))
    absolute = tuple(map(abs, net))
    per_row_ratios = [displacement / count for displacement, count in zip(absolute, affected, strict=True) if count]
    pairs = changed_vectors * (changed_vectors - 1) // 2
    net_variance = pvariance(net)
    count_variance = pvariance(frozen_counts)
    signed_total = sum(net)
    affected_total, displacement_total = sum(affected), sum(absolute)
    return {
        "changed_values": affected_total,
        "positive_changes": sum(rises), "negative_changes": sum(falls),
        "net_signed_count_displacement": signed_total, "absolute_count_displacement": displacement_total,
        "peak_absolute_count_displacement": max(absolute),
        "retained_fraction_of_changes": displacement_total / affected_total if affected_total else None,
        "mean_retained_fraction_across_changed_rows": fmean(per_row_ratios) if per_row_ratios else None,
        "changed_rows_with_exact_cancellation": sum(a != 0 and d == 0 for a, d in zip(affected, net, strict=True)),
        "mean_displacement_per_row_over_fan_in": displacement_total / (size * len(old.sources)),
        "mean_displacement_over_frozen_count_sd": (
            displacement_total / (size * count_variance ** 0.5) if count_variance else None
        ),
        "changed_contribution_vectors": changed_vectors,
        **({"count_coordinate": "centered_bipolar"} if old.centered_offset is not None else {}),
        "net_displacement_variance": net_variance,
        "sum_individual_change_variance": component_variance,
        "sum_pair_covariance": (net_variance - component_variance) / 2,
        "mean_pair_covariance": (net_variance - component_variance) / (2 * pairs) if pairs else None,
        "signed_displacement_histogram": dict(Counter(net)),
    }


def _local_replay(old, new, signal, trace, size, full, weight, pressure, threshold, scale):
    original = dense_trace(old, trace, full)
    proposed_mixer = dense_trace(new, trace, full) if old.mixer != new.mixer else original
    old_output = original.output
    output_u = _activation_output(old.activation, proposed_mixer.occupied)
    output_t = _activation_output(new.activation, original.occupied)
    output_ut = _activation_output(new.activation, proposed_mixer.occupied)
    variants = {"mixer": output_u, "activation": output_t, "mixer_activation": output_ut}
    costs = {key: -weight_difference(old_output, output, weight, full) / scale for key, output in variants.items()}
    original_counts = decode_counts(original.planes, size)
    result = {
        "signal": signal, "mixer_bits_changed": (old.mixer ^ new.mixer).bit_count(),
        "activation_bits_changed": (old.activation ^ new.activation).bit_count(),
        "local_weighted_disagreement_delta": costs,
        "local_interaction": costs["mixer_activation"] - costs["mixer"] - costs["activation"],
        "changed_receiver_rows": {key: (output ^ old_output).bit_count() for key, output in variants.items()},
        "count_displacement": _count_displacement(old, new, trace, full, size, original_counts),
    }
    if old.train_activation and old.mixer != new.mixer:
        votes = [0] * (len(old.sources) + 1)
        for k, m in proposed_mixer.occupied:
            votes[k] = _weighted_popcount(m, weight.positive) - _weighted_popcount(m, weight.negative)
        ideal = old.activation
        for k, vote in enumerate(votes):
            if vote > 0:
                ideal |= 1 << k
            elif vote < 0:
                ideal &= ~(1 << k)
        inertia_fit, _ = _advance(old.activation, votes, pressure[-len(votes):], threshold)
        result["conditional_activation_fit"] = {
            "relative_to_independent_ideal_delta": -weight_difference(
                output_ut, _activation_output(ideal, proposed_mixer.occupied), weight, full,
            ) / scale,
            "relative_to_independent_inertia_delta": -weight_difference(
                output_ut, _activation_output(inertia_fit, proposed_mixer.occupied), weight, full,
            ) / scale,
            "ideal_activation_edits": (ideal ^ old.activation).bit_count(),
            "inertia_activation_edits": (inertia_fit ^ old.activation).bit_count(),
        }
    return result


def _global_replay(model, inputs, labels, size, old_trace, old_loss, old_predictions, program,
                   *, objective="multiclass", common_baseline=None):
    trace = forward(program, inputs, size)
    scores = classification_scores(model, trace, size)
    common_delta = {}
    if common_baseline is not None:
        from .objectives105 import common_scores

        common_delta = {key: value - common_baseline[key] for key, value in common_scores(scores, labels).items()}
        loss_delta = common_delta[_OBJECTIVE_SCORE_KEYS[objective]]
    else:
        loss_delta = sum(example_losses(model, trace, labels)) - old_loss
    output_differences = tuple(old_trace[signal] ^ trace[signal] for signal in program.outputs)
    predictions = predict_classes(scores)
    return {
        "loss_delta": loss_delta,
        **({"common_metric_deltas": common_delta} if common_delta else {}),
        "changed_head_vote_positions": sum(mask.bit_count() for mask in output_differences),
        "changed_prediction_rows": sum(a != b for a, b in zip(old_predictions, predictions, strict=True)),
    }


_OBJECTIVE_SCORE_KEYS = {
    "multiclass": "max_hinge",
    "cross_entropy": "scaled_cross_entropy",
    "all_rival": "all_rival_hinge",
}


def _select_changed_receivers(changed, before, after, stages, limit, seed):
    rng = Random(seed)
    ranked = sorted(changed)
    rng.shuffle(ranked)
    # Prioritize observed dual edits, then other edits. Within each priority,
    # take one receiver per stage first to sample cross-stage interactions.
    selected = []
    categorized = defaultdict(list)
    for signal in ranked:
        offset = signal - before.n_inputs
        old, new = before.cells[offset], after.cells[offset]
        categorized[(not (old.mixer != new.mixer and old.activation != new.activation), stages[signal])].append(signal)
    for rank in (False, True):
        groups = [items for (priority, _), items in categorized.items() if priority == rank]
        while groups and len(selected) < limit:
            for group in groups:
                if len(selected) == limit:
                    break
                selected.append(group.pop())
            groups = [items for items in groups if items]
    return selected


def dense_update_probe(model, before, after, inputs, labels, *, preferences=None, weights=None,
                       credit_merge="consensus", threshold=32, sample_limit=8, seed=1003,
                       objective="multiclass", compare_metrics=False):
    """Cross-score actual simultaneous edits without changing the program or optimizer."""
    size = len(labels)
    if not size or sample_limit < 0:
        raise ValueError("replay needs a nonempty batch and a nonnegative sample limit")
    old_program, new_program = before.program, after.program
    if old_program.n_inputs != new_program.n_inputs or old_program.outputs != new_program.outputs:
        raise ValueError("replay requires the same program architecture")
    full = batch_mask(size)
    cache = {}
    trace = forward(old_program, inputs, size, aggregation_cache=cache)
    scores = classification_scores(model, trace, size)
    old_predictions = predict_classes(scores)
    baseline = None
    if compare_metrics or objective != "multiclass":
        from .objectives105 import common_scores

        baseline = common_scores(scores, labels)
        old_loss = baseline[_OBJECTIVE_SCORE_KEYS[objective]]
    else:
        old_loss = sum(example_losses(model, trace, labels))
    old_model = replace(model, program=old_program)
    _, _, stages = _graph_context(old_model)

    mixer, activation, body, head = [], [], [], []
    changed = []
    outputs = set(old_program.outputs)
    for signal, (old, new) in enumerate(zip(old_program.cells, new_program.cells, strict=True), old_program.n_inputs):
        if signal in outputs:
            mixer.append(old)
            activation.append(old)
            body.append(old)
            head.append(new)
        elif isinstance(old, DenseReceiver):
            mixer.append(replace(old, mixer=new.mixer))
            activation.append(replace(old, activation=new.activation))
            body.append(new)
            head.append(old)
            if old != new:
                changed.append(signal)
        else:
            mixer.append(old)
            activation.append(old)
            body.append(old)
            head.append(old)
    variants = {
        "mixer": replace(old_program, cells=tuple(mixer)),
        "activation": replace(old_program, cells=tuple(activation)),
        "mixer_activation": replace(old_program, cells=tuple(body)),
        "head": replace(old_program, cells=tuple(head)),
        "complete": new_program,
    }
    def replay(program):
        return _global_replay(
            old_model, inputs, labels, size, trace, old_loss, old_predictions, program,
            objective=objective, common_baseline=baseline,
        )

    replays = {key: replay(program) for key, program in variants.items()}
    deltas = {name: value["loss_delta"] for name, value in replays.items()}
    samples = _select_changed_receivers(changed, old_program, new_program, stages, sample_limit, seed)
    scale = AGREEMENT_SCALE if credit_merge.endswith("-normalized") else 1
    if samples and preferences is None and weights is None:
        preferences, weights, scale, _, _ = _credit(old_model, trace, labels, cache, credit_merge)
    if credit_merge == "signed-sign":
        weights = None
    pressure = dict(zip(old_program.trainable_signals, before.pressures, strict=True))
    local, isolated_losses = {}, {}
    isolated_cells = list(old_program.cells)
    for signal in samples:
        offset = signal - old_program.n_inputs
        old, new = old_program.cells[offset], new_program.cells[offset]
        weight = weights[signal] if weights is not None else unit_weight(*preferences[signal])
        row = _local_replay(old, new, signal, trace, size, full, weight, pressure[signal], threshold * scale, scale)
        row["layer"] = stages[signal]
        local[signal] = row
        isolated_cells[offset] = new
        program = replace(old_program, cells=tuple(new if i == offset else cell for i, cell in enumerate(old_program.cells)))
        isolated_losses[signal] = replay(program)["loss_delta"]
    group_program = replace(old_program, cells=tuple(isolated_cells))
    group_delta = replay(group_program)["loss_delta"] if samples else 0
    return {
        "examples": size,
        "frozen_classification_loss": old_loss,
        "global_replays": replays,
        "mixer_activation_interaction": deltas["mixer_activation"] - deltas["mixer"] - deltas["activation"],
        "body_head_interaction": deltas["complete"] - deltas["mixer_activation"] - deltas["head"],
        "changed_body_receivers": len(changed),
        "sampled_local_replays": local,
        "sampled_between_receivers": {
            "isolated_loss_deltas": isolated_losses, "joint_loss_delta": group_delta,
            "interaction": group_delta - sum(isolated_losses.values()),
        },
    }
