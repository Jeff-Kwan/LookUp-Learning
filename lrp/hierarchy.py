"""Packed, read-only measures of selected dependencies and functional reuse."""

from collections import Counter
from collections.abc import Sequence

from .architecture import Model
from .bitvectors import batch_mask
from .credit import _local_sensitivities
from .interventions import _graph_context, _intervention_pair, _loss_deltas, _sample_signals
from .program import forward


def hierarchy_probe(
    model: Model, inputs: Sequence[int], labels: Sequence[int], *,
    sample_per_stage: int = 4, seed: int = 904, objective: str = "multiclass", margin: int | None = None,
) -> dict:
    """Count row-sensitive paths and replay sampled intermediate interventions.

    An active consumer is a distinct selected downstream instruction with a
    structural path to an output. Its edge is path-sensitive on rows where
    moving its input changes that consumer and a row-sensitive path continues
    downstream. Reconverging paths can cancel, so exact net output and loss
    changes are measured separately by forcing each sampled signal.
    """
    if sample_per_stage < 1:
        raise ValueError("sample_per_stage must be positive")
    program = model.program
    size = len(labels)
    full = batch_mask(size)
    cache = {}
    trace = forward(program, inputs, size, aggregation_cache=cache)
    outputs = set(program.outputs)
    structural_active = outputs.copy()
    active_consumers = [0] * len(trace)
    sensitive_consumers = [0] * len(trace)
    sensitive_rows = [0] * len(trace)
    multiple_consumer_rows = [0] * len(trace)

    for signal in range(len(trace) - 1, program.n_inputs - 1, -1):
        if signal not in structural_active:
            continue
        cell = program.cells[signal - program.n_inputs]
        sources = set(cell.sources)
        structural_active.update(sources)
        for source in sources:
            active_consumers[source] += 1
        downstream_rows = full if signal in outputs else sensitive_rows[signal]
        if downstream_rows:
            for source, negative, positive in _local_sensitivities(cell, trace, trace[signal], full, cache):
                rows = downstream_rows & (negative | positive)
                if rows:
                    sensitive_consumers[source] += 1
                    multiple_consumer_rows[source] |= sensitive_rows[source] & rows
                    sensitive_rows[source] |= rows

    _, depth, stages = _graph_context(model)
    hidden = set(program.trainable_signals) - outputs
    per_stage = {}
    for stage in dict.fromkeys(stages[signal] for signal in sorted(hidden)):
        signals = [signal for signal in hidden if stages[signal] == stage]
        per_stage[stage] = {
            "hidden_instructions": len(signals),
            "structurally_active_hidden": sum(signal in structural_active for signal in signals),
            "path_sensitive_hidden": sum(bool(sensitive_rows[signal]) for signal in signals),
            "structurally_reused_hidden": sum(active_consumers[signal] >= 2 for signal in signals),
            "path_sensitive_reused_hidden": sum(sensitive_consumers[signal] >= 2 for signal in signals),
            "varying_path_sensitive_reused_hidden": sum(
                sensitive_consumers[signal] >= 2
                and 0 < (trace[signal] & sensitive_rows[signal]) < sensitive_rows[signal]
                for signal in signals
            ),
            "hidden_with_multiple_sensitive_consumers_on_same_row": sum(
                bool(multiple_consumer_rows[signal]) for signal in signals
            ),
            "active_consumer_histogram": dict(sorted(Counter(active_consumers[signal] for signal in signals).items())),
            "path_sensitive_consumer_histogram": dict(
                sorted(Counter(sensitive_consumers[signal] for signal in signals).items())
            ),
        }

    samples = []
    for signal in _sample_signals(model, active_consumers, stages, sample_per_stage, seed):
        forced_zero, forced_one = _intervention_pair(model, inputs, size, signal)
        changed_by_stage = Counter()
        changed_output_rows = 0
        changed_output_positions = 0
        for downstream in range(signal + 1, len(trace)):
            changed = forced_zero[downstream] ^ forced_one[downstream]
            if downstream in outputs:
                changed_output_rows |= changed
                changed_output_positions += changed.bit_count()
            elif changed:
                changed_by_stage[stages[downstream]] += changed.bit_count()
        deltas = _loss_deltas(model, (forced_zero, forced_one), labels, objective, margin, full)
        samples.append({
            "signal": signal,
            "stage": stages[signal],
            "selected_depth": depth[signal],
            "active_consumers": active_consumers[signal],
            "path_sensitive_consumers": sensitive_consumers[signal],
            "examples_with_sensitive_path": sensitive_rows[signal].bit_count(),
            "examples_with_multiple_path_sensitive_consumers": multiple_consumer_rows[signal].bit_count(),
            "changed_downstream_positions_by_stage": dict(changed_by_stage),
            "changed_output_vote_positions": changed_output_positions,
            "examples_with_changed_output_votes": changed_output_rows.bit_count(),
            "examples_with_changed_margin_loss": sum(delta != 0 for delta in deltas),
            "absolute_margin_loss_difference": sum(map(abs, deltas)),
        })

    return {
        "examples": size,
        "sample_per_stage": sample_per_stage,
        "sample_seed": seed,
        "stages": per_stage,
        "interventions": samples,
    }
