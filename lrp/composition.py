"""Staged operand pools, paired routing controls, and selected-graph accounting."""

from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import replace
from itertools import accumulate
from random import Random

from .architecture import Model, build_network
from .program import Cell, Node


def _stages(model: Model) -> tuple[range, ...]:
    stops = tuple(accumulate((model.program.n_inputs, *model.layer_widths), initial=0))
    return tuple(range(first, last) for first, last in zip(stops[:-1], stops[1:], strict=True))


def _operand_pool(stages: tuple[range, ...], stage: int, state: str) -> range:
    if state == "all" or state == "body" and stage < len(stages) - 1:
        return range(stages[stage].start)
    return stages[stage - 1]


def _operand_banks(stages: tuple[range, ...], stage: int, pool: range) -> tuple[range, ...]:
    return tuple(bank for bank in stages[:stage] if bank.start in pool)


def _bank_draw(banks: tuple[range, ...], rng: Random, excluded: Sequence[int]) -> int:
    eligible = []
    for bank in banks:
        unavailable = sorted(signal for signal in excluded if signal in bank)
        if len(unavailable) < len(bank):
            eligible.append((bank, unavailable))
    bank, unavailable = rng.choice(eligible)
    signal = rng.randrange(bank.start, bank.stop - len(unavailable))
    for skipped in unavailable:
        signal += signal >= skipped
    return signal


def _bank_routes(banks: tuple[range, ...], arity: int, rng: Random) -> tuple[int, ...]:
    sources = []
    capacity = sum(map(len, banks))
    for _ in range(arity):
        sources.append(_bank_draw(banks, rng, sources if len(sources) < capacity else ()))
    return tuple(sources)


def _routes(pool: range, arity: int, rng: Random) -> tuple[int, ...]:
    distinct = rng.sample(pool, min(len(pool), arity))
    return (*distinct, *rng.choices(pool, k=arity - len(distinct)))


def _candidate_pairs(
    sources: tuple[int, ...], pool: range, rng: Random, *,
    route_ports: str = "all", banks: tuple[range, ...] = (),
) -> tuple[tuple[int, int] | None, ...]:
    if len(pool) < 2:
        return ()
    pairs = []
    for port, source in enumerate(sources):
        if route_ports == "first" and port != 0:
            pairs.append(None)
            continue
        if banks:
            alternative = _bank_draw(banks, rng, (source,))
        else:
            alternative = rng.randrange(pool.start, pool.stop - 1)
            alternative += alternative >= source
        pairs.append((source, alternative))
    return tuple(pairs)


def build_composition(
    input_bits: int,
    widths: Sequence[int],
    classes: int,
    votes_per_class: int,
    seed: int,
    *,
    state: str = "layered",
    routing: str = "off",
    arity: int = 5,
    head_arity: int = 3,
    operand_policy: str = "signals",
    route_ports: str = "all",
) -> Model:
    """Build staged LUTs with layered or accumulating absolute operand references.

    The three state controls draw the same tables. Where the admissible pool
    has not changed, they also keep the existing baseline's balanced wiring.
    Newly accessible pools sample distinct slots where possible. The
    signals policy samples uniformly over the pool. The banks policy
    chooses an eligible source bank uniformly before selecting a signal.
    Frozen and adaptive controls have identical candidate banks and
    select candidate zero on each enabled port. The first-port policy
    exposes one selector per instruction in pools with two or more signals.
    """
    if state not in ("layered", "body", "all"):
        raise ValueError("state must be layered, body, or all")
    if routing not in ("off", "frozen", "adaptive"):
        raise ValueError("routing must be off, frozen, or adaptive")
    if operand_policy not in ("signals", "banks"):
        raise ValueError("operand_policy must be signals or banks")
    if route_ports not in ("all", "first"):
        raise ValueError("route_ports must be all or first")

    model = build_network(
        input_bits, widths, classes, votes_per_class, seed, arity=arity, head_arity=head_arity,
    )
    if state == "layered" and routing == "off" and operand_policy == "signals" and route_ports == "all":
        return model

    # Independent streams keep sampling new candidate ports from changing
    # the initial executable or the tables that the controls share.
    route_rng = Random(f"composition selected operands {seed}")
    candidate_rng = Random(f"composition alternative operands {seed}")
    bank_candidate_rng = Random(f"composition alternative bank operands {seed}")
    stages = _stages(model)
    cells = list(model.program.cells)
    for stage, signals in enumerate(stages[1:], 1):
        pool = _operand_pool(stages, stage, state)
        expanded = pool != stages[stage - 1]
        banks = _operand_banks(stages, stage, pool) if operand_policy == "banks" and expanded else ()
        for signal in signals:
            offset = signal - input_bits
            original = cells[offset]
            if not expanded:
                sources = original.sources
            elif banks:
                sources = _bank_routes(banks, len(original.sources), route_rng)
            else:
                sources = _routes(pool, len(original.sources), route_rng)
            pairs = ()
            if routing != "off":
                # Preserve first-stage and final-stage routes when only banks in
                # the body differ. Consume matching uniform candidate draws.
                pairs = _candidate_pairs(sources, pool, candidate_rng, route_ports=route_ports)
                if banks:
                    pairs = _candidate_pairs(
                        sources, pool, bank_candidate_rng, route_ports=route_ports, banks=banks,
                    )
            if pairs:
                cells[offset] = Cell(
                    original.table, sources, candidate_pairs=pairs,
                    routing_trainable=routing == "adaptive",
                )
            elif sources != original.sources:
                cells[offset] = Cell(original.table, sources)

    metadata = {"composition": True, "state": state, "routing": routing}
    if operand_policy != "signals":
        metadata["operand_policy"] = operand_policy
    if route_ports != "all":
        metadata["route_ports"] = route_ports
    return replace(model, program=replace(model.program, cells=tuple(cells)), metadata=metadata)


def _histogram(values: Iterable[int]) -> dict[int, int]:
    return dict(sorted(Counter(values).items()))


def _potential_sources(cell: Node) -> tuple[int, ...]:
    if isinstance(cell, Cell) and cell.candidate_pairs:
        return tuple(dict.fromkeys(
            source
            for chosen, pair in zip(cell.sources, cell.candidate_pairs, strict=True)
            for source in (pair if pair is not None else (chosen,))
        ))
    return cell.sources


def composition_summary(model: Model) -> dict:
    """Account for selected paths, fixed candidate banks, and information access.

    Capacities count LUT instructions unless labeled as slots or signals.
    Active consumers are distinct instructions with a selected path to a
    declared output. This avoids treating repeated input slots as reuse.
    """
    program = model.program
    start = program.n_inputs
    stages = _stages(model)
    if stages[-1].stop != start + len(program.cells):
        raise ValueError("composition accounting requires the model's complete stage widths")
    names = ("input", *model.layer_names)
    stage_of = tuple(index for index, stage in enumerate(stages) for _ in stage)

    metadata = model.metadata or {}
    state = metadata.get("state", "layered")
    routing = metadata.get("routing", "off")
    # For unrelated mixed architectures the graph is still measurable,
    # but a permitted sampling pool is only declared for staged LUTs.
    has_pools = bool(metadata.get("composition")) or (
        not metadata and not model.layer_labels
        and all(
            isinstance(cell, Cell) and all(stage_of[source] == stage_of[signal] - 1 for source in cell.sources)
            for signal, cell in enumerate(program.cells, start)
        )
    )

    trainable = set(program.trainable_signals)
    active = set(program.outputs)
    potential_active = active.copy()
    candidate_sources = [_potential_sources(cell) for cell in program.cells]
    active_consumers: Counter[int] = Counter()
    for signal in range(start + len(program.cells) - 1, start - 1, -1):
        offset = signal - start
        if signal in active:
            sources = set(program.cells[offset].sources)
            active.update(sources)
            active_consumers.update(sources)
        if signal in potential_active:
            potential_active.update(candidate_sources[offset])

    depths = [0] * start
    for cell in program.cells:
        depths.append(1 + max((depths[source] for source in cell.sources), default=-1))

    layers = []
    accessible = set()
    candidate_accessible = set()
    for stage, signals in enumerate(stages[1:], 1):
        selected_counts: Counter[int] = Counter()
        candidate_counts: Counter[int] = Counter()
        alternative_counts: Counter[int] = Counter()
        lengths: Counter[int] = Counter()
        skipped_instructions = skipped_learned = 0
        candidate_pairs = selector_ones = trainable_selectors = 0
        stage_candidates = set()
        stage_trainable = trainable.intersection(signals)
        stage_active = active.intersection(stage_trainable)
        for signal in signals:
            cell = program.cells[signal - start]
            sources = tuple(stage_of[source] for source in cell.sources)
            selected_counts.update(sources)
            lengths.update(stage - source for source in sources)
            if signal in trainable:
                skipped_instructions += any(source < stage - 1 for source in sources)
                skipped_learned += any(0 < source < stage - 1 for source in sources)
            stage_candidates.update(candidate_sources[signal - start])
            if isinstance(cell, Cell) and cell.candidate_pairs:
                pairs = 0
                for chosen, pair in zip(cell.sources, cell.candidate_pairs, strict=True):
                    if pair is not None:
                        pairs += 1
                        candidate_counts.update(stage_of[source] for source in pair)
                        alternative_counts[stage_of[pair[0] if pair[1] == chosen else pair[1]]] += 1
                candidate_pairs += pairs
                selector_ones += cell.selectors.bit_count()
                trainable_selectors += pairs if cell.routing_trainable else 0

        pool = _operand_pool(stages, stage, state) if has_pools else ()
        available_inputs = sum(source < start for source in pool)
        available_previous = sum(stage_of[source] == stage - 1 and source >= start for source in pool)
        available_earlier = len(pool) - available_inputs - available_previous
        accessible.update(pool)
        candidate_accessible.update(stage_candidates)
        layers.append({
            "name": names[stage],
            "instructions": len(stage_trainable),
            "structurally_active_instructions": len(stage_active),
            "potentially_active_instructions": len(potential_active.intersection(stage_trainable)),
            "operand_pool_size": len(pool) if has_pools else None,
            "available_bank_sizes": {
                names[origin]: len(bank)
                for origin, bank in enumerate(stages[:stage]) if bank.start in pool
            } if has_pools else None,
            "available_raw_inputs": available_inputs if has_pools else None,
            "available_previous_learned_signals": available_previous if has_pools else None,
            "available_earlier_learned_signals": available_earlier if has_pools else None,
            "candidate_source_signals": len(stage_candidates),
            "selected_slots_by_source_stage": {
                names[origin]: selected_counts[origin] for origin in range(stage + 1)
            },
            "raw_selected_slots": selected_counts[0],
            "previous_learned_selected_slots": selected_counts[stage - 1] if stage > 1 else 0,
            "nonadjacent_learned_selected_slots": sum(selected_counts[i] for i in range(1, stage - 1)),
            "instructions_with_nonadjacent_dependencies": skipped_instructions,
            "instructions_with_nonadjacent_learned_dependencies": skipped_learned,
            "dependency_length_histogram": dict(sorted(lengths.items())),
            "selected_depth_histogram": _histogram(depths[signal] for signal in stage_trainable),
            "active_depth_histogram": _histogram(depths[signal] for signal in stage_active),
            "candidate_pairs": candidate_pairs,
            "candidate_slots_by_source_stage": {
                names[origin]: candidate_counts[origin] for origin in range(stage)
            },
            "alternate_slots_by_source_stage": {
                names[origin]: alternative_counts[origin] for origin in range(stage)
            },
            "trainable_selectors": trainable_selectors,
            "selector_ones": selector_ones,
        })

    output_set = set(program.outputs)
    body_trainable = trainable.difference(output_set)
    learned_head_slots = sum(
        source in body_trainable
        for signal in program.outputs if signal >= start
        for source in program.cells[signal - start].sources
    )
    head_slots = sum(
        len(program.cells[signal - start].sources) for signal in program.outputs if signal >= start
    )
    return {
        "state": state if has_pools else None,
        "routing": routing,
        "operand_policy": metadata.get("operand_policy", "signals") if has_pools else None,
        "route_ports": metadata.get("route_ports", "all") if has_pools else None,
        "layers": layers,
        "available_instructions": len(trainable),
        "available_body_instructions": len(body_trainable),
        "accessible_instructions": len(accessible.intersection(trainable)) if has_pools else None,
        "candidate_accessible_instructions": len(candidate_accessible.intersection(trainable)),
        "structurally_active_instructions": len(active.intersection(trainable)),
        "potentially_active_instructions": len(potential_active.intersection(trainable)),
        "reused_instructions": sum(active_consumers[signal] > 1 for signal in body_trainable),
        "active_consumer_histogram": _histogram(active_consumers[signal] for signal in body_trainable),
        "longest_active_chain": max((depths[signal] for signal in program.outputs), default=0),
        "selected_depth_histogram": _histogram(depths[signal] for signal in active.intersection(trainable)),
        "head_selected_learned_fraction": learned_head_slots / head_slots if head_slots else None,
    }
