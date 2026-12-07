"""Read-only measurements of representations, frozen evidence, and update loss."""

from collections import Counter
from math import log2
from statistics import fmean, pvariance

from .aggregation import decode_counts, pivotal_mask, threshold_boundary
from .bitvectors import batch_mask
from .credit import consensus_credit
from .objectives import classification_credit, classification_scores, evaluate_predictions, predict_classes
from .optimization import entry_evidence
from .program import Threshold, forward


def _evidence_agreement(vectors):
    n_batches = len(vectors)
    entries = agreeing = conflicting = missing = conflicting_entries = magnitude = 0
    for values in zip(*vectors, strict=True):
        positive = sum(value > 0 for value in values)
        negative = sum(value < 0 for value in values)
        agreeing += (positive * (positive - 1) + negative * (negative - 1)) // 2
        conflicting += positive * negative
        conflicting_entries += bool(positive and negative)
        missing += n_batches - positive - negative
        magnitude += sum(map(abs, values))
        entries += 1
    informative_pairs = agreeing + conflicting
    return {
        "batches": n_batches,
        "entries": entries,
        "agreeing_nonzero_pairs": agreeing,
        "contradictory_nonzero_pairs": conflicting,
        "nonzero_sign_agreement": agreeing / informative_pairs if informative_pairs else None,
        "fraction_entries_with_both_signs": conflicting_entries / entries,
        "missing_evidence_fraction": missing / (entries * n_batches),
        "mean_absolute_evidence": magnitude / (entries * n_batches),
    }


def _entropy(ones, size):
    if ones in (0, size):
        return 0.0
    probability = ones / size
    return -probability * log2(probability) - (1 - probability) * log2(1 - probability)


def _correlation(a, b, size):
    pa, pb = a.bit_count() / size, b.bit_count() / size
    if not 0 < pa < 1 or not 0 < pb < 1:
        return None
    return ((a & b).bit_count() / size - pa * pb) / (
        pa * (1 - pa) * pb * (1 - pb)
    ) ** 0.5


def _aggregate_metrics(nodes, signals, trace, planes_by_group, preferences, full, size):
    groups = {}
    for node, signal, preference in zip(nodes, signals, preferences, strict=True):
        groups.setdefault(node.sources, []).append((node.threshold, signal, preference))
    histogram = Counter()
    variances = []
    occupancies = [[] for _ in range(max(map(len, groups.values())))]
    correlations = []
    pivotal = credited = positions = 0
    at_least_one_pivot = at_least_one_credit = 0
    for sources, encoded in groups.items():
        planes = planes_by_group[sources]
        counts = decode_counts(planes, size)
        histogram.update(counts)
        variances.append(pvariance(counts))
        thresholds = []
        for index, (cutoff, signal, (zero, one)) in enumerate(encoded):
            occupancies[index].append(signal.bit_count() / size)
            thresholds.append((threshold_boundary(planes, cutoff, full), zero | one))
        for index, (_, signal, _) in enumerate(encoded):
            for _, rival, _ in encoded[index + 1:]:
                correlation = _correlation(signal, rival, size)
                if correlation is not None:
                    correlations.append(correlation)
        for index in sources:
            vote = trace[index]
            any_pivot = any_credit = 0
            for boundary, informative in thresholds:
                pivots = pivotal_mask(vote, boundary)
                any_pivot |= pivots
                any_credit |= pivots & informative
                pivotal += pivots.bit_count()
                credited += (pivots & informative).bit_count()
            at_least_one_pivot += any_pivot.bit_count()
            at_least_one_credit += any_credit.bit_count()
        positions += size * len(sources)
    # Each row is its full Boolean embedding, measured over this diagnostic batch.
    distinct = len({tuple((signal >> row) & 1 for signal in signals) for row in range(size)})
    slots = sum(len(sources) * len(encoded) * size for sources, encoded in groups.items())
    return {
        "units": len(groups),
        "score_histogram": dict(sorted(histogram.items())),
        "mean_score_variance": fmean(variances),
        "threshold_occupancy_by_rank": [fmean(values) for values in occupancies],
        "mean_nonconstant_threshold_pair_correlation": fmean(correlations) if correlations else None,
        "nonconstant_threshold_pairs": len(correlations),
        "distinct_embeddings": distinct,
        "contribution_example_pairs": positions,
        "fraction_pivotal_for_any_threshold": at_least_one_pivot / positions,
        "fraction_receiving_any_threshold_credit": at_least_one_credit / positions,
        "fraction_pivotal_per_threshold": pivotal / slots,
        "fraction_credited_per_threshold": credited / slots,
    }


def _representation(model, trace, planes, preferences, size):
    full = batch_mask(size)
    offset = 0
    layers = {}
    for name, width in zip(model.layer_names, model.layer_widths, strict=True):
        start = model.program.n_inputs + offset
        signals = trace[start:start + width]
        counts = [signal.bit_count() for signal in signals]
        layer = {
            "signals": width,
            "ones_count_histogram": dict(sorted(Counter(counts).items())),
            "mean_binary_entropy": fmean(_entropy(ones, size) for ones in counts),
            "constant_signals": counts.count(0) + counts.count(size),
            "duplicate_signals": width - len(set(signals)),
        }
        stage = model.program.cells[offset:offset + width]
        if all(isinstance(node, Threshold) for node in stage):
            layer.update(_aggregate_metrics(
                stage, signals, trace, planes, preferences[start:start + width], full, size,
            ))
        layers[name] = layer
        offset += width
    return layers


def _input_influence(model, inputs, original_scores, size):
    program = model.program
    full = batch_mask(size)
    # Equally spaced coordinates are chosen before seeing validation labels.
    count = min(program.n_inputs, 8)
    pixels = [i * (program.n_inputs - 1) // max(1, count - 1) for i in range(count)]
    basis = predict_classes(original_scores)
    details = []
    for pixel in pixels:
        changed_inputs = list(inputs)
        changed_inputs[pixel] ^= full
        trace = forward(program, changed_inputs, size)
        scores = classification_scores(model, trace, size)
        changed_prediction = sum(old != new for old, new in zip(basis, predict_classes(scores), strict=True))
        change = sum(abs(a - b) for x, y in zip(original_scores, scores, strict=True)
                     for a, b in zip(x, y, strict=True))
        details.append({
            "pixel": pixel, "changed_predictions": changed_prediction,
            "mean_absolute_score_change": change / (size * model.classes),
        })
    return details


def frozen_snapshot(model, batches, *, objective="multiclass", margin=None, probe_input=False):
    """Compare evidence across fixed batches without an optimizer update."""
    program = model.program
    signals = program.trainable_signals
    vectors = []
    representation = influence = None
    for index, (inputs, labels) in enumerate(batches):
        size = len(labels)
        planes = {}
        trace = forward(program, inputs, size, aggregation_cache=planes)
        scores = classification_scores(model, trace, size)
        targets, masks = classification_credit(
            model, trace, labels, size, scores=scores, objective=objective, margin=margin,
        )
        preferences = consensus_credit(program, trace, targets, size, masks, aggregation_cache=planes)
        evidence = entry_evidence(program, trace, preferences, signals, size)
        vectors.append(tuple(value for cell in evidence for value in cell))
        if index == 0:
            representation = {
                "examples": size, "layers": _representation(model, trace, planes, preferences, size),
            }
            if probe_input:
                influence = _input_influence(model, inputs, scores, size)
    return {
        "representation": representation,
        "evidence": _evidence_agreement(vectors),
        "sampled_pixel_influence": influence,
    }


def update_loss_change(model, current, previous_trace, inputs, labels, objective, margin):
    """Score the frozen and installed executables on the same training batch."""
    size = len(labels)
    scores_before = classification_scores(model, previous_trace, size)
    current_trace = forward(current.program, inputs, size)
    scores_after = classification_scores(current, current_trace, size)
    losses = [
        evaluate_predictions(
            scores, labels, votes_per_class=model.votes_per_class, objective=objective, margin=margin,
        ).loss
        for scores in (scores_before, scores_after)
    ]
    before, after = losses
    return {"examples": size, "before_loss": before, "after_loss": after, "delta": after - before}
