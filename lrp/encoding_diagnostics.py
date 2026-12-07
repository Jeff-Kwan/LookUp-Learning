"""Read-only diagnostics for fixed encoders of dense vote groups."""

from collections import Counter
from statistics import fmean, pvariance

from .aggregation import count_bit_pivots, count_planes, decode_counts, pivotal_mask, threshold_boundary
from .program import CountBit, Threshold, Xor


def _scalar_encode(score, nodes):
    output = 0
    for index, node in enumerate(nodes):
        if isinstance(node, Threshold):
            value = int(score >= node.threshold)
        elif isinstance(node, CountBit):
            code = score ^ (score >> 1) if node.encoding == "gray" else score
            value = (code >> node.bit) & 1
        else:
            value = score & 1
        output |= value << index
    return output


def _boundaries(node, planes, full):
    if isinstance(node, Threshold):
        return threshold_boundary(planes, node.threshold, full)
    if isinstance(node, CountBit):
        return count_bit_pivots(planes, node.bit, node.encoding, full)
    return full, full


def _correlation(first, second, size):
    p, q = first.bit_count() / size, second.bit_count() / size
    if not 0 < p < 1 or not 0 < q < 1:
        return None
    return ((first & second).bit_count() / size - p * q) / (p * (1 - p) * q * (1 - q)) ** 0.5


def encoding_metrics(nodes, signal_indices, trace, planes_by_group, preferences, full, size):
    """Measure information and local sensitivity on one frozen diagnostic batch.

    Preferences are the complete trace-aligned consensus results. Encoded
    preferences are checked before several coordinates can conflict at a vote.
    """
    groups = {}
    for node, signal in zip(nodes, signal_indices, strict=True):
        groups.setdefault(node.sources, []).append((node, signal))

    count_columns = []
    histogram = Counter()
    transitions = Counter()
    occupancies = [[] for _ in range(max(map(len, groups.values())))]
    correlations = []
    positions = slots = changed = credited = 0
    any_changed = any_credited = survived = 0
    for sources, encoded in groups.items():
        planes = planes_by_group.get(sources)
        if planes is None:
            planes = count_planes(trace[index] for index in sources)
        counts = decode_counts(planes, size)
        count_columns.append(counts)
        histogram.update(counts)
        group_nodes = [node for node, _ in encoded]
        previous = _scalar_encode(0, group_nodes)
        for score in range(1, len(sources) + 1):
            new = _scalar_encode(score, group_nodes)
            transitions[(previous ^ new).bit_count()] += 1
            previous = new

        boundaries = []
        for index, (node, signal) in enumerate(encoded):
            occupancies[index].append(trace[signal].bit_count() / size)
            zero, one = preferences[signal]
            boundaries.append((_boundaries(node, planes, full), zero | one))
            for _, other in encoded[index + 1:]:
                correlation = _correlation(trace[signal], trace[other], size)
                if correlation is not None:
                    correlations.append(correlation)
        for index in sources:
            vote = trace[index]
            touched = supervised = 0
            for boundary, informative in boundaries:
                sensitive = pivotal_mask(vote, boundary)
                with_credit = sensitive & informative
                touched |= sensitive
                supervised |= with_credit
                changed += sensitive.bit_count()
                credited += with_credit.bit_count()
            any_changed += touched.bit_count()
            any_credited += supervised.bit_count()
            zero, one = preferences[index]
            survived += (supervised & (zero | one)).bit_count()
        positions += len(sources) * size
        slots += len(sources) * len(encoded) * size

    distinct_counts = len(set(zip(*count_columns, strict=True)))
    packed_encoding = [trace[signal] for signal in signal_indices]
    distinct_embeddings = len({tuple((signal >> row) & 1 for signal in packed_encoding) for row in range(size)})
    return {
        "units": len(groups),
        "score_histogram": dict(sorted(histogram.items())),
        "mean_score_variance": fmean(map(pvariance, count_columns)),
        "distinct_count_vectors": distinct_counts,
        "distinct_embeddings": distinct_embeddings,
        "distinct_count_vectors_lost_by_encoding": distinct_counts - distinct_embeddings,
        "coordinate_occupancy_by_rank": [fmean(values) for values in occupancies],
        "mean_nonconstant_coordinate_pair_correlation": fmean(correlations) if correlations else None,
        "nonconstant_coordinate_pairs": len(correlations),
        "adjacent_hamming_histogram": dict(sorted(transitions.items())),
        "adjacent_hamming_mean": sum(bits * n for bits, n in transitions.items()) / transitions.total(),
        "adjacent_hamming_max": max(transitions),
        "contribution_example_pairs": positions,
        "fraction_sensitive_for_any_coordinate": any_changed / positions,
        "fraction_receiving_any_encoding_credit": any_credited / positions,
        "fraction_with_post_consensus_credit": survived / positions,
        "fraction_sensitive_per_coordinate": changed / slots,
        "fraction_credited_per_coordinate": credited / slots,
    }


def _any_difference(first, second):
    changed = 0
    for left, right in zip(first, second, strict=True):
        changed |= left ^ right
    return changed


def encoding_update_metrics(model, previous_trace, current_trace, size):
    """Count how often joint vote changes cancel in scores or encoded features."""
    result = {}
    start = model.program.n_inputs
    for name, width in zip(model.layer_names, model.layer_widths, strict=True):
        stop = start + width
        if name.startswith("mix_") and name.endswith(("_thresholds", "_binary", "_gray", "_xor")):
            groups = {}
            for signal in range(start, stop):
                node = model.program.cells[signal - model.program.n_inputs]
                groups.setdefault(node.sources, []).append(signal)
            changed = canceled_counts = canceled_encodings = lost_counts = 0
            for sources, encoded in groups.items():
                previous = [previous_trace[signal] for signal in sources]
                current = [current_trace[signal] for signal in sources]
                vote_change = _any_difference(previous, current)
                previous_count, current_count = count_planes(previous), count_planes(current)
                q = len(sources).bit_length()
                previous_count += (0,) * (q - len(previous_count))
                current_count += (0,) * (q - len(current_count))
                count_change = _any_difference(previous_count, current_count)
                encoding_change = _any_difference(
                    (previous_trace[signal] for signal in encoded), (current_trace[signal] for signal in encoded),
                )
                changed += vote_change.bit_count()
                canceled_counts += (vote_change & ~count_change).bit_count()
                canceled_encodings += (vote_change & ~encoding_change).bit_count()
                lost_counts += (count_change & ~encoding_change).bit_count()

            result[name] = {
                "group_example_positions": len(groups) * size,
                "vote_change_positions": changed,
                "vote_changes_without_count_change": canceled_counts,
                "vote_changes_without_encoding_change": canceled_encodings,
                "count_changes_without_encoding_change": lost_counts,
            }
        start = stop
    return result
