"""Exact joint interventions and relational inference over an activation cut."""

from collections.abc import Sequence
from dataclasses import dataclass
from itertools import product
from math import prod

from .bitvectors import _require_int, _validate_signal, batch_mask
from .credit import _single_output, intervention_forward
from .loss import _observed_bits
from .program import Program, forward


@dataclass(frozen=True)
class JointCredit:
    """Observed joint optimum and packed supervision in the given cut order.

    Loss and distance sum over observed rows. Unobserved rows retain current
    activations and have an optimal count of zero. Counts include ties on
    both objectives, before deterministic tie-breaking.
    """

    cut: tuple[int, ...]
    target_signals: tuple[int, ...]
    wants_zero: tuple[int, ...]
    wants_one: tuple[int, ...]
    loss: int
    distance: int
    optimal_counts: tuple[int, ...]
    evaluated_assignments: int
    cost_masks: tuple[int, ...]
    packed_lut_evaluations: int
    relational_patterns: int


@dataclass(frozen=True)
class _Cut:
    signals: tuple[int, ...]
    affected: tuple[bool, ...]


def _validate_cut(program: Program, cut: Sequence[int]) -> _Cut:
    signals = tuple(cut)
    selected = set()
    size = program.n_inputs + len(program.cells)
    for signal in signals:
        _require_int(signal, "cut signal")
        if not program.n_inputs <= signal < size:
            raise ValueError("cut signals must be cell output indices")
        if signal in selected:
            raise ValueError("cut signals must be distinct")
        selected.add(signal)

    affected = [False] * program.n_inputs
    for signal, cell in enumerate(program.cells, program.n_inputs):
        has_cut_ancestor = any(affected[source] for source in cell.sources)
        if has_cut_ancestor and signal in selected:
            raise ValueError("cut signals must be mutually non-ancestral")
        affected.append(has_cut_ancestor or signal in selected)
    return _Cut(signals, tuple(affected))


def _current_assignment(cut: tuple[int, ...], trace: tuple[int, ...], row: int) -> int:
    return sum(((trace[signal] >> row) & 1) << position for position, signal in enumerate(cut))


def _pack_targets(
    cut: tuple[int, ...],
    trace: tuple[int, ...],
    observed: int,
    chosen: dict[int, int],
) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]:
    # Build each packed column from indices chosen to be one.
    wants_one = tuple(
        sum(1 << row for row, assignment in chosen.items() if (assignment >> position) & 1)
        for position in range(len(cut))
    )
    wants_zero = tuple(observed ^ column for column in wants_one)
    targets = tuple(
        (trace[signal] ^ (trace[signal] & observed)) | column
        for signal, column in zip(cut, wants_one, strict=True)
    )
    return targets, wants_zero, wants_one


def joint_credit(
    program: Program,
    packed_inputs: Sequence[int],
    target: int,
    batch_size: int,
    cut: Sequence[int],
    observation_mask: int | None = None,
    *,
    assignment_budget: int = 256,
) -> JointCredit:
    """Enumerate packed joint interventions, choosing a minimum per example.

    Assignment integers use cut order, with the first signal as the low bit.
    Cost masks are retained in that order. Ties in loss and distance select
    the smallest assignment integer.
    """
    output = _single_output(program)
    intervention_cut = _validate_cut(program, cut).signals
    _require_int(assignment_budget, "assignment_budget")
    if assignment_budget < 1:
        raise ValueError("assignment_budget must be positive")
    if len(intervention_cut) >= assignment_budget.bit_length():
        raise ValueError("joint assignments exceed assignment_budget")
    evaluated = 1 << len(intervention_cut)

    full_mask = batch_mask(batch_size)
    _validate_signal(target, full_mask, "target")
    observed = _observed_bits(observation_mask, full_mask)
    trace = forward(program, packed_inputs, batch_size)
    current = {
        row: _current_assignment(intervention_cut, trace, row)
        for row in range(batch_size)
        if observed & (1 << row)
    }
    costs = []
    chosen: dict[int, int] = {}
    best: dict[int, tuple[int, int]] = {}
    counts = [0] * batch_size

    for assignment in range(evaluated):
        overrides = {
            signal: full_mask if (assignment >> position) & 1 else 0
            for position, signal in enumerate(intervention_cut)
        }
        signals = intervention_forward(program, packed_inputs, batch_size, overrides)
        errors = (signals[output] ^ target) & observed
        costs.append(errors)
        for row, original in current.items():
            objective = ((errors >> row) & 1, (assignment ^ original).bit_count())
            if row not in best or objective < best[row]:
                best[row] = objective
                chosen[row] = assignment
                counts[row] = 1
            elif objective == best[row]:
                counts[row] += 1

    targets, wants_zero, wants_one = _pack_targets(intervention_cut, trace, observed, chosen)
    return JointCredit(
        cut=intervention_cut,
        target_signals=targets,
        wants_zero=wants_zero,
        wants_one=wants_one,
        loss=sum(loss for loss, _ in best.values()),
        distance=sum(distance for _, distance in best.values()),
        optimal_counts=tuple(counts),
        evaluated_assignments=evaluated,
        cost_masks=tuple(costs),
        packed_lut_evaluations=len(program.cells) + evaluated * (len(program.cells) - len(intervention_cut)),
        relational_patterns=0,
    )


@dataclass(frozen=True)
class _State:
    distance: int
    count: int
    choices: tuple[tuple[int, int], ...] = ()


def _relational_children(
    program: Program, output: int, cut: _Cut
) -> dict[int, tuple[int, ...]]:
    """Collect cut-affected factors reaching the output, stopping at the cut."""
    if not cut.affected[output]:
        return {}
    selected = set(cut.signals)
    active = {output}
    children = {}
    for signal in range(output, program.n_inputs - 1, -1):
        if signal not in active or signal in selected:
            continue
        slots = program.cells[signal - program.n_inputs].sources
        dynamic = tuple(dict.fromkeys(source for source in slots if cut.affected[source]))
        for source in dynamic:
            if source in active:
                raise ValueError(
                    f"cut-dependent downstream topology is not a tree: signal {source} "
                    "has distinct consumers"
                )
            active.add(source)
        children[signal] = dynamic
    return dict(reversed(tuple(children.items())))


def _solve_relational_row(
    program: Program,
    output: int,
    desired: int,
    cut: _Cut,
    children: dict[int, tuple[int, ...]],
    trace: tuple[int, ...],
    row: int,
) -> tuple[int, int, int, int, int]:
    """Return the assignment, loss, distance, tie count, and LUT pattern count."""
    initial = _current_assignment(cut.signals, trace, row)
    if not cut.affected[output]:
        return initial, ((trace[output] >> row) & 1) ^ desired, 0, 1, 0

    states: dict[int, dict[int, _State]] = {}
    positions = {signal: position for position, signal in enumerate(cut.signals)}
    for signal, position in positions.items():
        current = (initial >> position) & 1
        states[signal] = {bit: _State(int(bit != current), 1) for bit in (0, 1)}

    patterns = 0
    for signal, dynamic in children.items():
        cell = program.cells[signal - program.n_inputs]
        fixed = {
            source: (trace[source] >> row) & 1 for source in cell.sources if source not in dynamic
        }
        available = [states[source].items() for source in dynamic]
        choices_by_output: dict[int, _State] = {}
        for options in product(*available):
            bits = fixed | {source: bit for source, (bit, _) in zip(dynamic, options, strict=True)}
            pattern = sum(bits[source] << slot for slot, source in enumerate(cell.sources))
            value = (cell.table >> pattern) & 1
            patterns += 1

            distance = sum(state.distance for _, state in options)
            best = choices_by_output.get(value)
            if best is None or distance < best.distance:
                count = prod(state.count for _, state in options)
                choices = tuple((source, bit) for source, (bit, _) in zip(dynamic, options, strict=True))
                choices_by_output[value] = _State(distance, count, choices)
            elif distance == best.distance:
                count = prod(state.count for _, state in options)
                choices_by_output[value] = _State(distance, best.count + count, best.choices)
        states[signal] = choices_by_output

    weight = len(cut.signals) + 1
    output_bit = min(
        states[output],
        key=lambda bit: (bit ^ desired) * weight + states[output][bit].distance,
    )
    optimum = states[output][output_bit]
    assignment = initial
    pending = [(output, output_bit)]
    while pending:
        signal, bit = pending.pop()
        if signal in positions:
            marker = 1 << positions[signal]
            assignment ^= (assignment & marker) ^ (bit * marker)
        else:
            pending.extend(states[signal][bit].choices)
    return assignment, output_bit ^ desired, optimum.distance, optimum.count, patterns


def relational_credit(
    program: Program,
    packed_inputs: Sequence[int],
    target: int,
    batch_size: int,
    cut: Sequence[int],
    observation_mask: int | None = None,
) -> JointCredit:
    """Infer an exact joint activation optimum using tree min-sum and backtracking.

    Only cut-dependent factors that reach the output are optimized. Unaffected
    signals are boundary constants from the forward trace. A repeated source
    within a LUT is one variable, and cut-dependent reconvergent fan-out to
    distinct consumers is rejected. Deterministic ties follow local pattern
    iteration, so assignments can differ from full enumeration.
    """
    output = _single_output(program)
    validated_cut = _validate_cut(program, cut)
    children = _relational_children(program, output, validated_cut)
    full_mask = batch_mask(batch_size)
    _validate_signal(target, full_mask, "target")
    observed = _observed_bits(observation_mask, full_mask)
    trace = forward(program, packed_inputs, batch_size)
    chosen = {}
    counts = [0] * batch_size
    total_loss = 0
    total_distance = 0
    total_patterns = 0
    for row in range(batch_size):
        if not observed & (1 << row):
            continue
        assignment, loss, distance, count, patterns = _solve_relational_row(
            program, output, (target >> row) & 1, validated_cut, children, trace, row
        )
        chosen[row] = assignment
        counts[row] = count
        total_loss += loss
        total_distance += distance
        total_patterns += patterns

    targets, wants_zero, wants_one = _pack_targets(validated_cut.signals, trace, observed, chosen)
    return JointCredit(
        cut=validated_cut.signals,
        target_signals=targets,
        wants_zero=wants_zero,
        wants_one=wants_one,
        loss=total_loss,
        distance=total_distance,
        optimal_counts=tuple(counts),
        evaluated_assignments=0,
        cost_masks=(),
        packed_lut_evaluations=len(program.cells),
        relational_patterns=total_patterns,
    )
