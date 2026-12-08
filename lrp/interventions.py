"""Read-only comparisons of propagated credit with isolated interventions."""

from collections import Counter, defaultdict
from collections.abc import Sequence
from random import Random
from statistics import median
from time import process_time

from .architecture import Model
from .bitvectors import _require_int, batch_mask
from .credit import CreditMetrics, _positions, consensus_credit
from .loss import _observed_bits
from .objectives import (
    _check_labels_and_scores,
    _required_margin,
    classification_credit,
    classification_scores,
)
from .program import forward


def example_losses(
    model: Model, trace: Sequence[int], labels: Sequence[int], *,
    objective: str = "multiclass", margin: int | None = None,
) -> tuple[int, ...]:
    """Return the existing integer margin objective per example on a fixed trace."""
    k = model.votes_per_class
    required = _required_margin(objective, margin, k)
    scores = classification_scores(model, trace, len(labels))
    _check_labels_and_scores(scores, labels, model.classes, len(labels))
    losses = []
    for label, row in zip(labels, zip(*scores, strict=True), strict=True):
        if objective == "multiclass":
            rival = max(score for class_id, score in enumerate(row) if class_id != label)
            losses.append(max(0, required + rival - row[label]))
        else:
            losses.append(sum(
                max(0, required - (score if class_id == label else k - score))
                for class_id, score in enumerate(row)
            ))
    return tuple(losses)


def exact_intervention_deltas(
    model: Model, inputs: Sequence[int], labels: Sequence[int], signal: int, *,
    objective: str = "multiclass", margin: int | None = None,
    observation_mask: int | None = None,
) -> tuple[int, ...]:
    """Score forcing one signal across all its uses. Positive loss change favors one."""
    size = len(labels)
    observed = _observed_bits(observation_mask, batch_mask(size))
    forced = _intervention_pair(model, inputs, size, signal)
    return _loss_deltas(model, forced, labels, objective, margin, observed)


def _intervention_pair(model, inputs, size, signal):
    return tuple(forward(model.program, inputs, size, overrides={signal: value})
                 for value in (0, batch_mask(size)))


def _loss_deltas(model, forced, labels, objective, margin, observed):
    zero, one = (example_losses(model, trace, labels, objective=objective, margin=margin)
                 for trace in forced)
    return tuple(a - b if observed & (1 << row) else 0
                 for row, (a, b) in enumerate(zip(zero, one, strict=True)))


def _graph_context(model: Model) -> tuple[list[int], list[int], list[str]]:
    program = model.program
    fanout = [0] * (program.n_inputs + len(program.cells))
    depth = [0] * program.n_inputs
    for cell in program.cells:
        sources = set(cell.sources)
        for source in sources:
            fanout[source] += 1
        depth.append(1 + max((depth[source] for source in sources), default=-1))
    stages = ["input"] * program.n_inputs
    if sum(model.layer_widths) == len(program.cells):
        for name, width in zip(model.layer_names, model.layer_widths, strict=True):
            stages.extend([name] * width)
    else:
        stages.extend(["body"] * len(program.cells))
    return fanout, depth, stages


def _sample_signals(
    model: Model, fanout: Sequence[int], stages: Sequence[str], per_stage: int, seed: int,
) -> list[int]:
    """Sample each intermediate bank, splitting at the median selected-route fan-out."""
    rng = Random(seed)
    outputs = set(model.program.outputs)
    groups = defaultdict(list)
    for signal in range(model.program.n_inputs, len(stages)):
        if signal not in outputs:
            groups[stages[signal]].append(signal)
    selected = []
    for group in groups.values():
        if len(group) <= per_stage:
            selected.extend(group)
        elif per_stage == 1:
            selected.append(rng.choice(group))
        else:
            group.sort(key=fanout.__getitem__)
            split = len(group) // 2
            low, high = group[:split], group[split:]
            chosen = rng.sample(low, per_stage // 2)
            chosen.extend(rng.sample(high, per_stage - len(chosen)))
            selected.extend(chosen)
    return sorted(selected)


def _score_signs(wishes, exact_zero, exact_one, observed):
    zero, one = (mask & observed for mask in wishes)
    approximate = zero | one
    exact = exact_zero | exact_one
    return {
        "positions": observed.bit_count(),
        "exact_nonzero": exact.bit_count(),
        "approximate_nonzero": approximate.bit_count(),
        "agree": ((zero & exact_zero) | (one & exact_one)).bit_count(),
        "incorrect_direction": ((zero & exact_one) | (one & exact_zero)).bit_count(),
        "false_credit": (approximate & ~exact).bit_count(),
        "missing_credit": (exact & ~approximate).bit_count(),
    }


def _summarize(counts):
    counts = _score_signs((0, 0), 0, 0, 0) | counts

    def fraction(num, denom):
        return counts[num] / counts[denom] if counts[denom] else None

    return {
        **counts,
        "coverage": fraction("approximate_nonzero", "positions"),
        "direction_agreement_given_exact": fraction("agree", "exact_nonzero"),
        "precision": fraction("agree", "approximate_nonzero"),
    }


def compare_intervention_credit(
    model: Model, inputs: Sequence[int], labels: Sequence[int], *,
    sample_per_stage: int = 2, seed: int = 805, objective: str = "multiclass",
    margin: int | None = None, observation_mask: int | None = None,
    rules: Sequence[str] = ("consensus", "majority"),
) -> dict:
    """Compare backward merges on the same model and observed training examples."""
    _require_int(sample_per_stage, "sample_per_stage")
    if sample_per_stage < 1:
        raise ValueError("sample_per_stage must be positive")
    size = len(labels)
    observed = _observed_bits(observation_mask, batch_mask(size))
    cache = {}
    trace = forward(model.program, inputs, size, aggregation_cache=cache)
    targets, masks = classification_credit(
        model, trace, labels, size, objective=objective, margin=margin, observation_mask=observed,
    )
    preferences = {}
    merge_profiles = {}
    groups = tuple(rules)
    if not groups or len(set(groups)) != len(groups):
        raise ValueError("rules must be nonempty and distinct")
    for rule in groups:
        times = []
        for _ in range(3):
            started = process_time()
            preferences[rule] = consensus_credit(
                model.program, trace, targets, size, masks, merge=rule, aggregation_cache=cache,
            )
            times.append(process_time() - started)
        metrics = CreditMetrics()
        conflicts = []
        consensus_credit(
            model.program, trace, targets, size, masks, merge=rule,
            aggregation_cache=cache, metrics=metrics, conflicts=conflicts,
        )
        merge_profiles[rule] = {
            "backward_cpu_seconds": median(times),
            "aggregation_cpu_seconds": metrics.aggregation_cpu_seconds,
            "consumer_requests": metrics.consumer_requests,
            "direct_requests": metrics.direct_requests,
            "multiplicity_signals": metrics.multiplicity_signals,
            "peak_count_planes": metrics.peak_count_planes,
            "peak_packed_plane_bytes": metrics.peak_count_planes * ((size + 7) // 8),
            "incoming_zero_positions": sum(metrics.incoming_zero),
            "incoming_one_positions": sum(metrics.incoming_one),
            "conflicted_positions": sum(mask.bit_count() for mask in conflicts),
            "tie_positions": sum(metrics.ties),
            "recovered_positions": sum(metrics.recovered),
            **({"abstained_conflict_positions": sum(metrics.abstained_conflicts)}
               if "supermajority" in groups else {}),
        }

    fanout, depth, stages = _graph_context(model)
    samples = []
    axes = {key: defaultdict(lambda: {name: Counter() for name in groups})
            for key in ("stage", "fanout", "depth")}
    totals = {name: Counter() for name in groups}
    histogram = Counter()
    for index in _sample_signals(model, fanout, stages, sample_per_stage, seed):
        forced = _intervention_pair(model, inputs, size, index)
        deltas = _loss_deltas(model, forced, labels, objective, margin, observed)
        exact_zero = exact_one = 0
        for row in _positions(observed):
            delta = deltas[row]
            if delta > 0:
                exact_one |= 1 << row
            elif delta < 0:
                exact_zero |= 1 << row
            histogram[abs(delta)] += 1
        context = {"stage": stages[index], "fanout": fanout[index], "depth": depth[index]}
        sample = {"signal": index, **context}
        changed = Counter({"output": 0})
        changed_output_rows = 0
        outputs = set(model.program.outputs)
        for signal in range(index + 1, len(trace)):
            difference = (forced[0][signal] ^ forced[1][signal]) & observed
            if signal in outputs:
                changed_output_rows |= difference
                changed["output"] += difference.bit_count()
            elif difference:
                changed[stages[signal]] += difference.bit_count()
        sample["changed_downstream_positions_by_stage"] = dict(changed)
        sample["changed_output_vote_positions"] = changed["output"]
        sample["examples_with_changed_output_votes"] = changed_output_rows.bit_count()
        for name in groups:
            report = _score_signs(preferences[name][index], exact_zero, exact_one, observed)
            totals[name].update(report)
            for axis, value in context.items():
                axes[axis][value][name].update(report)
            sample[name] = _summarize(report)
        samples.append(sample)
    return {
        "examples": observed.bit_count(),
        "sample_per_stage": sample_per_stage,
        "seed": seed,
        "profiles": merge_profiles,
        "all": {name: _summarize(counts) for name, counts in totals.items()},
        **{f"by_{axis}": {
            value: {name: _summarize(counts) for name, counts in rules.items()}
            for value, rules in sorted(buckets.items())
        } for axis, buckets in axes.items()},
        "per_signal": samples,
        "absolute_delta_histogram": dict(sorted(histogram.items())),
    }
