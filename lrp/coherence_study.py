"""Read-only frozen credit, instruction, and selected-graph probes for Step 9."""

from collections import Counter
from statistics import fmean, median
from time import process_time

from .bitvectors import batch_mask
from .composition import composition_summary
from .credit import consensus_credit
from .graded_credit import (
    GradedCreditMetrics, graded_credit, mass_at, weight_at, weighted_entry_evidence,
)
from .interventions import _graph_context, _sample_signals, exact_intervention_deltas
from .objectives import classification_credit, classification_scores
from .optimization import entry_evidence
from .program import forward

GRADED = ("signed-sign", "signed-raw", "signed-normalized", "local-normalized")
ALL_CREDIT = ("consensus", "supermajority", "majority", *GRADED)


def _prepare(model, inputs, labels, objective, margin):
    cache = {}
    trace = forward(model.program, inputs, len(labels), aggregation_cache=cache)
    scores = classification_scores(model, trace, len(labels))
    targets, masks = classification_credit(
        model, trace, labels, len(labels), objective=objective, margin=margin, scores=scores,
    )
    return cache, trace, targets, masks


def _credit(model, trace, targets, masks, size, cache, mode, metrics=None):
    if mode in GRADED:
        result = graded_credit(
            model.program, trace, targets, size, masks, mode=mode, aggregation_cache=cache,
            metrics=metrics,
        )
        return result.preferences, result.weights, result.unit_scale
    return consensus_credit(
        model.program, trace, targets, size, masks, merge=mode, aggregation_cache=cache,
    ), None, 1


def _sample_scores(model, inputs, labels, probes, *, objective, margin):
    fanout, depth, stages = _graph_context(model)
    sampled = []
    for signal in _sample_signals(model, fanout, stages, 3, 902):
        size = len(labels)
        deltas = exact_intervention_deltas(model, inputs, labels, signal, objective=objective, margin=margin)
        sample = {
            "signal": signal, "stage": stages[signal], "depth": depth[signal],
            "fanout": fanout[signal], "positions": size, "modes": {},
        }
        for name, (preferences, weights, scale, metrics) in probes.items():
            zero, one = preferences[signal]
            quality = Counter()
            totals = Counter()
            for row, delta in enumerate(deltas):
                w = ((one >> row) & 1) - ((zero >> row) & 1)
                sign = (delta > 0) - (delta < 0)
                classification = "correct" if w and w == sign else (
                    "wrong" if w and sign else "false" if w else "missing" if sign else "empty"
                )
                quality[classification] += 1
                if weights is not None:
                    weighted = weight_at(weights[signal], row)
                    totals["fitting_absolute_weight_units"] += abs(weighted)
                    if metrics.path_counts:
                        paths = metrics.path_counts[signal]
                        credit = weight_at(paths, row)
                        mass = mass_at(paths, row)
                        assert abs(credit) <= mass
                        totals["absolute_signed_credit"] += abs(credit)
                        totals["path_mass"] += mass
                        totals["net_cancellation"] += mass > 0 and credit == 0
                        totals["quantized_away"] += credit != 0 and weighted == 0
                        totals["peak_abs_credit"] = max(totals["peak_abs_credit"], abs(credit))
                        if mass:
                            agreement = abs(credit) / mass
                            totals["agreement_by_direction_" + classification] += agreement
                            totals["agreement_positions_" + classification] += 1
                            totals["agreement_level_sum"] += agreement
                            totals[f"agreement_bin_{min(10, int(10 * agreement))}"] += 1
                            if name.endswith("-normalized"):
                                totals["absolute_quantization_error"] += abs(agreement - abs(weighted) / scale)
                                totals["quantization_rows"] += 1
            sample["modes"][name] = dict(quality | totals)
        sampled.append(sample)
    totals = {}
    for name in probes:
        report = Counter()
        for item in sampled:
            for key, value in item["modes"][name].items():
                if key == "peak_abs_credit":
                    report[key] = max(report[key], value)
                else:
                    report[key] += value
        positions = sum(item["positions"] for item in sampled)
        sent = report["correct"] + report["wrong"] + report["false"]
        exact = report["correct"] + report["wrong"] + report["missing"]
        totals[name] = {
            **report, "positions": positions, "exact_positions": exact,
            "coverage": sent / positions if positions else None,
            "direction_agreement_given_exact": report["correct"] / exact if exact else None,
            "precision": report["correct"] / sent if sent else None,
        }
    return {"samples": sampled, "totals": totals}


def compare_frozen_credit(model, inputs, labels, *, modes=ALL_CREDIT, objective="multiclass", margin=None):
    """Use one trace for time, weighted evidence, and exact direction comparisons."""
    size = len(labels)
    cache, trace, targets, masks = _prepare(model, inputs, labels, objective, margin)
    profiles = {}
    probes = {}
    for mode in modes:
        durations = []
        for _ in range(3):
            started = process_time()
            _credit(model, trace, targets, masks, size, cache, mode)
            durations.append(process_time() - started)
        metrics = GradedCreditMetrics(capture_paths=True) if mode in GRADED else None
        preferences, weights, scale = _credit(model, trace, targets, masks, size, cache, mode, metrics)
        started = process_time()
        trainable = model.program.trainable_signals
        evidence = (
            weighted_entry_evidence(model.program, trace, weights, trainable, size)
            if weights is not None and mode != "signed-sign"
            else entry_evidence(model.program, trace, preferences, trainable, size)
        )
        evidence_cpu = process_time() - started
        fields = {}
        if metrics is not None:
            fields = {
                key: getattr(metrics, key) for key in (
                    "aggregation_cpu_seconds", "sensitivity_cpu_seconds", "normalization_cpu_seconds",
                    "peak_count_planes", "peak_frontier_planes", "peak_output_weight_planes",
                    "peak_path_mass", "peak_abs_credit", "conflicting_positions", "cancelling_positions",
                    "rounded_to_zero", "consumer_requests",
                )
            }
        profiles[mode] = {
            "backward_cpu_seconds": median(durations), "evidence_cpu_seconds": evidence_cpu, "unit_scale": scale,
            "mean_absolute_evidence": fmean(abs(value) / scale for row in evidence for value in row),
            **fields,
        }
        probes[mode] = preferences, weights, scale, metrics
    return {
        "examples": size, "profiles": profiles,
        **_sample_scores(model, inputs, labels, probes, objective=objective, margin=margin),
    }


def learning_snapshot(
    model, state, inputs, labels, *, mode, threshold, objective, margin,
    intervention_probe, invalidate_pressure=False,
):
    """Checkpoint diagnostics do not modify the executable or its pressures."""
    graph = composition_summary(model)
    result = {"graph": graph}
    if intervention_probe:
        # A fixed 64-image prefix keeps the repeated full-program interventions small.
        count = min(len(labels), 64)
        inputs_probe = tuple(value & batch_mask(count) for value in inputs)
        result["backward"] = compare_frozen_credit(
            model, inputs_probe, labels[:count], modes=(mode,), objective=objective, margin=margin,
        )
    if model.program.has_trainable_routes:
        from .coherent_diagnostics import compare_coherent_proposals, conditional_opportunities

        count = len(labels)
        cache, trace, targets, masks = _prepare(model, inputs, labels, objective, margin)
        preferences, weights, scale = _credit(model, trace, targets, masks, count, cache, mode)
        result["conditional_opportunities"] = conditional_opportunities(
            state, trace, preferences, count, scale * threshold, weights=weights,
            max_instructions=96, seed=903, invalidate_pressure=invalidate_pressure,
        )
        if intervention_probe:
            result["compared_proposals"] = compare_coherent_proposals(
                model, state, inputs, labels, trace, preferences, scale * threshold, weights=weights,
                objective=objective, margin=margin, max_isolated=6, seed=905,
                invalidate_pressure=invalidate_pressure,
            )
    return result
